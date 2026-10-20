#!/usr/bin/env python3
"""What an M-row verify costs a model's Linears, per shape, against M=1.

An MTP verify forward runs every trunk Linear at M = k+1 rows (k drafts plus
the last token); the serial decode step runs them at M=1. On the pack, M=1
is radix_ops.gemv_fused and 2 <= M <= MC_MAX is radix_ops.gemv_mc, which
decodes each block once for all M rows (codec/swap.py's header); on the BF16
checkpoint both are F.linear. This times each route on the model's REAL
resident layers, through the module's own forward (what the verify pays,
the epilogue included), and for the pack also the bare kernels.

ROTATION, not do_bench. Every layer of a shape is called in turn, one event
pair per call, back to back, so each call reads weights the previous call
did not (the 27B's 64 layers of one MLP shape are far past any cache on the
box) — the served access pattern. do_bench's cache eviction distorts
bandwidth-bound kernels on this box. The first round of each (shape, M) is
a warm-up and is dropped; the median of the remaining calls is reported,
and the per-token sum over every layer of every shape.

    # the 27B pack (GPU, ~1 min after the load)
    PYTHONPATH=src python bench/verify_rows_linear.py --model Qwen/Qwen3.8-27B \\
        --revision 1d4bf0f2ff60 --pack ~/.cache/drinkme/packs/Qwen--Qwen3.8-27B@1d4bf0f2ff60 \\
        --rows 1,2,3,4,5,6,8 --json /tmp/vrl_pack.json
    # the BF16 checkpoint
    PYTHONPATH=src python bench/verify_rows_linear.py --model Qwen/Qwen3.8-27B \\
        --revision 1d4bf0f2ff60 --stock --json /tmp/vrl_bf16.json

KERNEL ARMS (--kernel-arms, the pack only): the bare radix kernels again,
per shape and M, at a forced decoder, launch shape and accumulator, so a
decoder or schedule change is measured against the served one in one
session. An arm is `<decoder>:<tiles>/w<warps>[:scalar]`:

  decoder   sched (radix_ops' scheduled decoder) | lean (the lean decoder
            radix_ops._decoder picks under DRINKME_RADIX_DECODER=lean) |
            served (whatever this build selects)
  tiles     t<n> blocks per program, or row (the whole row, no split-K)
  scalar    the multi-column kernel's scalar accumulators
            (radix_ops._gemv_mc SCALAR, launch key mc_scalar); M=1 ignores it

M=1 times gemv_fused at the arm's gemv schedule, M >= 2 gemv_mc at its mc
schedule. Each arm's fp32 output on the shape's first tensor is compared
with the first arm's (bitwise, recorded) and with a float64 oracle over its
first 2048 rows (2e-6 * |x|.|W| + 1e-7, bench/radix_mc_bitpin.py's bound:
an arm outside it is a FAIL).

    PYTHONPATH=src python bench/verify_rows_linear.py --pack DIR --rows 1,2,5 \\
        --kernel-arms sched:row/w1,sched:t1/w1,lean:row/w1,lean:t1/w1,lean:row/w1:scalar

SUBSET (--subset K,...): radix_ops.gemv_rows on lm_head for the K lowest
token ids, under each kernel arm's decoder at the tensor's gemv schedule,
timed beside gemv_fused and compared with its rows bit for bit.

Verdict is in the output, never in $?: TheRock torch _exit(0)s on atexit.
"""

import argparse
import json
import os
import statistics as st
import sys
import time


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pack", default=os.path.expanduser(
        "~/.cache/drinkme/packs/Qwen--Qwen3.8-27B@1d4bf0f2ff60"))
    ap.add_argument("--stock", action="store_true", help="the BF16 checkpoint, not the pack")
    ap.add_argument("--rows", default="1,5", help="the M values to time")
    ap.add_argument("--rounds", type=int, default=6,
                    help="rotations over each shape's layers (the first is dropped)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--json", default=None)
    ap.add_argument("--kernel-arms", default="",
                    help="decoder:tiles/wN[:scalar],... (module docstring, KERNEL ARMS)")
    ap.add_argument("--subset", default="", help="K,... lowest-id lm_head subsets for gemv_rows")
    ap.add_argument("--no-forward", action="store_true",
                    help="skip the module-forward timing (the kernel arms only)")
    return ap.parse_args()


def parse_arm(spec: str) -> dict:
    """`lean:row/w1:scalar` -> {label, decoder, tiles, warps, scalar}."""
    parts = spec.split(":")
    if len(parts) not in (2, 3) or parts[0] not in ("sched", "lean", "served"):
        raise SystemExit(f"--kernel-arms: {spec!r} is not decoder:tiles/wN[:scalar]")
    t, w = parts[1].split("/")
    if not w.startswith("w"):
        raise SystemExit(f"--kernel-arms: {spec!r}: warps are w1, w2, w4 or w8")
    tiles = 0 if t == "row" else int(t.lstrip("t"))
    scalar = len(parts) == 3
    if scalar and parts[2] != "scalar":
        raise SystemExit(f"--kernel-arms: {spec!r}: the third field is `scalar`")
    return {"label": spec, "decoder": parts[0], "tiles": tiles, "warps": int(w[1:]), "scalar": scalar}


def force_decoder(name: str) -> None:
    """Point radix_ops._decoder at an arm's decoder: the env override it
    reads, its cache cleared (it reads the env once per widths)."""
    from drinkme.codec import radix_ops

    if name == "served":
        os.environ.pop(radix_ops.DECODER_ENV, None)
    else:
        os.environ[radix_ops.DECODER_ENV] = {"sched": "scheduled", "lean": "lean"}[name]
    radix_ops._decoder.cache_clear()


def arm_dict(p: dict, arm: dict) -> dict:
    """The runtime dict at the arm's launch shape: both arms' fields, so
    M=1 and M>1 read the same (tiles, warps)."""
    launch = dict(p.get("rx_launch") or {})
    launch.update(gemv_tiles=arm["tiles"], gemv_warps=arm["warps"], mc_tiles=arm["tiles"],
                  mc_warps=arm["warps"], mc_scalar=arm["scalar"])
    return {**p, "rx_launch": launch}


ORACLE_ROWS = 2048


def oracle(p: dict, x):
    """(ref, bound) over the first ORACLE_ROWS rows: ref the float64 dot of
    the decoded weight, bound 2e-6 * |x|.|W| + 1e-7."""
    from drinkme.codec import radix_ops

    W = radix_ops.decode_weight(p)[:ORACLE_ROWS].double()
    xd = x.double()
    return xd @ W.T, 2e-6 * (xd.abs() @ W.abs().T) + 1e-7


def oracle_ok(ref_bound, y):
    """(max |y - ref| / bound, within the bound everywhere)."""
    import torch

    ref, bound = ref_bound
    yy = y[:, :ref.shape[1]]
    worst = float(((yy.double() - ref).abs() / bound).max())
    return round(worst, 4), bool(worst <= 1.0 and torch.isfinite(yy).all())


def groups(model):
    """{(class, R, C): [modules]} over the model's Linears, compressed or not."""
    import torch

    from drinkme.codec.swap import CompressedLinear

    out = {}
    for name, m in model.named_modules():
        if isinstance(m, CompressedLinear):
            R, C = m.R, m.C
        elif isinstance(m, torch.nn.Linear):
            R, C = m.out_features, m.in_features
        else:
            continue
        out.setdefault((type(m).__name__, R, C), []).append((name, m))
    return out


def time_rotation(mods, call, rounds):
    """Event pair per call, back to back over `mods`, `rounds` times; the
    first round dropped. -> per-call ms list."""
    import torch

    evs = []
    for r in range(rounds):
        for m in mods:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            call(m)
            e1.record()
            evs.append((r, e0, e1))
    torch.cuda.synchronize()
    return [e0.elapsed_time(e1) for r, e0, e1 in evs if r > 0]


def resident_bytes(m) -> int | None:
    """The bytes one call reads from its weights: the runtime dict's tensors
    for a compressed module, the weight for a plain Linear."""
    import torch

    p = getattr(m, "p", None)
    if isinstance(p, dict):
        return sum(v.numel() * v.element_size() for v in p.values() if torch.is_tensor(v))
    w = getattr(m, "weight", None)
    return w.numel() * w.element_size() if w is not None else None


def main() -> int:
    args = parse()
    os.environ.setdefault("DRINKME_PREFIX_SLOTS", "0")
    os.environ["DRINKME_SPEC"] = "off"  # no head: this times the trunk's Linears only
    import torch

    from drinkme.serve import build_engine

    t0 = time.time()
    engine = build_engine(args.model, args.revision, None if args.stock else args.pack,
                          stock=args.stock, ctx=args.ctx)
    model = engine.model
    dev = next(model.parameters()).device if any(True for _ in model.parameters()) else "cuda"
    rows = [int(x) for x in args.rows.split(",")]
    radix_ops = None
    if not args.stock:
        from drinkme.codec import radix_ops
    torch.manual_seed(0)
    receipt = {"model": args.model, "revision": args.revision,
               "pack": None if args.stock else args.pack, "stock": args.stock,
               "gpu": torch.cuda.get_device_name(0), "rows": rows, "rounds": args.rounds,
               "date": time.strftime("%Y-%m-%d %H:%M %Z"), "shapes": []}
    totals = {M: 0.0 for M in rows}
    kernel_totals = {M: 0.0 for M in rows}
    arms = [parse_arm(a) for a in args.kernel_arms.split(",") if a]
    with torch.inference_mode():
        for (cls, R, C), named in ([] if args.no_forward else
                                   sorted(groups(model).items(), key=lambda kv: -kv[0][1] * kv[0][2])):
            mods = [m for _, m in named]
            nbytes = resident_bytes(mods[0])
            rec = {"class": cls, "R": R, "C": C, "count": len(mods),
                   "example": named[0][0], "bytes_per_call": nbytes, "forward": {}, "kernel": {}}
            for M in rows:
                x = torch.randn(1, M, C, device=dev, dtype=torch.bfloat16)
                ms = time_rotation(mods, lambda m: m(x), args.rounds)
                med = st.median(ms)
                rec["forward"][M] = {"median_ms": round(med, 4), "min_ms": round(min(ms), 4),
                                     "gb_s": round(nbytes / med / 1e6, 1) if nbytes else None}
                totals[M] += med * len(mods)
                if radix_ops is not None and cls == "RadixCompressedLinear":
                    xf = x.reshape(M, C)
                    if M == 1:
                        call = lambda m: radix_ops.gemv_fused(m.p, xf[0], m.bias, torch.bfloat16)  # noqa: E731
                    else:
                        call = lambda m: radix_ops.gemv_mc(m.p, xf)  # noqa: E731
                    km = st.median(time_rotation(mods, call, args.rounds))
                    rec["kernel"][M] = {"median_ms": round(km, 4),
                                        "gb_s": round(nbytes / km / 1e6, 1) if nbytes else None}
                    kernel_totals[M] += km * len(mods)
            base = rec["forward"].get(1, {}).get("median_ms")
            rec["forward_over_m1"] = {M: round(v["median_ms"] / base, 3) for M, v in rec["forward"].items()} if base else None
            receipt["shapes"].append(rec)
            print(f"[vrl] {cls:24s} {R:6d}x{C:<6d} x{len(mods):3d}  " + "  ".join(
                f"M={M}: {v['median_ms']:.3f} ms ({v['gb_s']} GB/s)" for M, v in rec["forward"].items())
                + (f"  | kernel " + "  ".join(f"M={M}: {v['median_ms']:.3f}" for M, v in rec["kernel"].items())
                   if rec["kernel"] else ""), flush=True)
        if arms and radix_ops is not None:
            receipt["kernel_arms"] = run_kernel_arms(model, arms, rows, args.rounds, dev)
        if args.subset and radix_ops is not None:
            receipt["subset"] = run_subset(model, [int(k) for k in args.subset.split(",")],
                                           arms or [parse_arm("served:row/w1")], args.rounds, dev)
    force_decoder("served")
    receipt["per_token_linear_ms"] = {M: round(v, 2) for M, v in totals.items()}
    receipt["per_token_kernel_ms"] = {M: round(v, 2) for M, v in kernel_totals.items()} if radix_ops else None
    receipt["elapsed_s"] = round(time.time() - t0, 1)
    print("=== PER TOKEN (sum over every Linear of its median call, ms) ===")
    print("  forward: " + "  ".join(f"M={M}: {v:.2f}" for M, v in receipt["per_token_linear_ms"].items()))
    if radix_ops:
        print("  radix kernels only: " + "  ".join(f"M={M}: {v:.2f}" for M, v in receipt["per_token_kernel_ms"].items()))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(receipt, f, indent=1)
        print(f"wrote {args.json}")
    fails = [f for f in receipt.get("kernel_arms", {}).get("fails", [])] + \
        [f for f in receipt.get("subset", {}).get("fails", [])]
    for f in fails:
        print(f"  FAIL: {f}")
    measured = receipt["shapes"] or receipt.get("kernel_arms") or receipt.get("subset")
    print(f"VERDICT: FAIL {len(fails)}" if fails else
          ("VERDICT: measured" if measured else "VERDICT: nothing measured"))
    return 1 if fails else 0


def run_kernel_arms(model, arms, rows, rounds, dev):
    """Every radix shape x M x arm: the bare kernel at the arm's decoder and
    launch shape, rotation-timed; per-token totals per (arm, M); the first
    tensor's output against the first arm's and the float64 oracle."""
    import torch

    from drinkme.codec import radix_ops

    out = {"arms": [a["label"] for a in arms], "rows": rows, "shapes": [], "per_token_ms": {},
           "fails": []}
    totals = {(a["label"], M): 0.0 for a in arms for M in rows}
    shapes = [(k, v) for k, v in sorted(groups(model).items(), key=lambda kv: -kv[0][1] * kv[0][2])
              if k[0] == "RadixCompressedLinear"]
    torch.manual_seed(1)
    for (cls, R, C), named in shapes:
        mods = [m for _, m in named]
        nbytes = radix_ops.read_bytes(mods[0].p)
        rec = {"R": R, "C": C, "count": len(mods), "example": named[0][0], "read_bytes": nbytes, "arms": {}}
        for M in rows:
            x = torch.randn(M, C, device=dev, dtype=torch.bfloat16)
            force_decoder("served")
            ref_bound = oracle(mods[0].p, x)
            first = None
            for a in arms:
                force_decoder(a["decoder"])
                ps = [arm_dict(m.p, a) for m in mods]
                if M == 1:
                    call = lambda p: radix_ops.gemv_fused(p, x[0], None, torch.float32)  # noqa: E731
                else:
                    call = lambda p: radix_ops.gemv_mc(p, x)  # noqa: E731
                y = call(ps[0]).reshape(M, R)
                worst, ok = oracle_ok(ref_bound, y)
                same = None if first is None else bool(torch.equal(y.view(torch.int32), first.view(torch.int32)))
                if first is None:
                    first = y
                if not ok:
                    out["fails"].append(f"{named[0][0]} M={M} arm {a['label']}: oracle {worst}x the bound")
                ms = time_rotation(ps, call, rounds)
                med = st.median(ms)
                totals[(a["label"], M)] += med * len(mods)
                rec["arms"].setdefault(a["label"], {})[M] = {
                    "median_ms": round(med, 4), "min_ms": round(min(ms), 4),
                    "gb_s": round(nbytes / med / 1e6, 1), "oracle_worst": worst,
                    "bitwise_vs_first_arm": same, "decoder": radix_ops._args(ps[0])[-1]}
        out["shapes"].append(rec)
        print(f"[vrl-arms] {R:6d}x{C:<6d} x{len(mods):3d}  " + "  |  ".join(
            f"M={M}: " + " ".join(f"{a['label']}={rec['arms'][a['label']][M]['median_ms']:.3f}" for a in arms)
            for M in rows), flush=True)
    for a in arms:
        out["per_token_ms"][a["label"]] = {M: round(totals[(a["label"], M)], 2) for M in rows}
    print("=== KERNEL ARMS: PER TOKEN (sum over every radix Linear of its median call, ms) ===")
    for a in arms:
        print(f"  {a['label']:24s} " + "  ".join(f"M={M}: {out['per_token_ms'][a['label']][M]:.2f}" for M in rows))
    return out


def run_subset(model, ks, arms, rounds, dev):
    """gemv_rows on lm_head over the K lowest ids, per decoder of `arms`
    (at the tensor's own gemv schedule): timed against gemv_fused over the
    whole head, and its K outputs compared bitwise with the full rows."""
    import torch

    from drinkme.codec import radix_ops
    from drinkme.codec.swap import CompressedLinear

    head = model.get_output_embeddings()
    if not isinstance(head, CompressedLinear):
        return {"skipped": f"lm_head is a {type(head).__name__}"}
    p, R, C = head.p, head.R, head.C
    out = {"R": R, "C": C, "launch": p.get("rx_launch"), "cases": [], "fails": []}
    x = torch.randn(C, device=dev, dtype=torch.bfloat16)
    reps = max(rounds * 4, 12)
    for dec in dict.fromkeys(a["decoder"] for a in arms):
        force_decoder(dec)
        full = radix_ops.gemv_fused(p, x, None, torch.bfloat16)
        fms = st.median(time_rotation([p] * reps, lambda q: radix_ops.gemv_fused(q, x, None, torch.bfloat16), 2))
        for K in ks:
            rows = torch.arange(K, device=dev, dtype=torch.int32)
            sub = radix_ops.gemv_rows(p, x, rows, None, torch.bfloat16)
            same = bool(torch.equal(sub.view(torch.int16), full[:, :K].view(torch.int16)))
            # a scattered subset too: every third row, the same count
            scat = torch.arange(0, 3 * K, 3, device=dev, dtype=torch.int32) % R
            same_scat = bool(torch.equal(radix_ops.gemv_rows(p, x, scat, None, torch.bfloat16).view(torch.int16),
                                         full[:, scat.long()].view(torch.int16)))
            sms = st.median(time_rotation([p] * reps, lambda q: radix_ops.gemv_rows(q, x, rows, None,
                                                                                    torch.bfloat16), 2))
            case = {"decoder": dec, "K": K, "full_ms": round(fms, 4), "subset_ms": round(sms, 4),
                    "ratio": round(sms / fms, 4), "k_over_r": round(K / R, 4),
                    "bitwise_vs_full": same, "bitwise_vs_full_scattered": same_scat}
            out["cases"].append(case)
            if not (same and same_scat):
                out["fails"].append(f"gemv_rows K={K} decoder {dec}: not the full GEMV's rows bit for bit")
            print(f"[vrl-subset] {dec:6s} K={K:6d} ({K / R:.3f} of R)  full {fms:.3f} ms  subset {sms:.3f} ms "
                  f"({sms / fms:.3f}x)  bitwise {same}/{same_scat}", flush=True)
    return out


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception:
        import traceback

        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
