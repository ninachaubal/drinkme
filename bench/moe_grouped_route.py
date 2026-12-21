#!/usr/bin/env python3
"""THE GROUPED EXPERTS ROUTE, ONE LAYER: CompressedExperts' grouped
route (codec/swap_experts.py, THE GROUPED ROUTE; radix_ops.grouped_plan /
gemv_grouped / experts_grouped) against the per-pair route and the transient
route on one real MoE layer of a pack, at the routes bench/moe_prefill_scope.py
recorded for that layer (real text), per token count T.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_grouped_route.py \\
        --pack-dir <pack> --scope <moe_prefill_scope out dir> [--layer-index 11] --json out.json

The records are installed through the loader's constructor (swap.make_experts
over the skeleton's experts module), so each runs at its served launch row
and decoder, and a module the "moe" fusion would fuse (CompressedExperts.
fusable) is fused, as served. ARMS, per T (the module's whole experts call:
plan, GEMVs, gate and combine):

  pair        the per-pair route as served (CompressedExperts._decode)
  transient   both records decoded to a transient + transformers' forward
  grouped     _decode_grouped at each --maxm x --warps (the most pairs a
              chunk holds; the GEMVs' warps, 0 = the records' launch row)
  plan        radix_ops.grouped_plan alone (the sort and the chunk table)

Timing: one CUDA event pair around --steps back-to-back calls, median of
--passes passes, the arms rotating their order every pass (the layer's
records are 1-2.6 GB, past the last-level cache, so no call re-reads the
previous one's weights from it). CHECKS at every T: each grouped config's
twin (the decoded records read raw through the same launches, RAW=True) is
bitwise the compressed module's output, and the grouped output's distance
to the per-pair route's and to the transient route's (transformers'
forward over the same weights) at the output's scale.

The last line is `VERDICT: PASS <json>` (every twin bitwise) or
`VERDICT: FAIL: <why>`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import traceback

import numpy as np
import torch

TOKENS = (2, 4, 5, 8, 16, 32, 64, 128, 256, 512, 1024)


def timed(fns: dict, steps: int, passes: int) -> dict:
    """{name: median ms per call}: each fn() launched `steps` times back to
    back between one event pair per pass, the arms rotating every pass."""
    names = list(fns)
    out = {n: [] for n in names}
    for n in names:  # warm (compile, first use)
        fns[n]()
    torch.cuda.synchronize()
    for p in range(passes):
        order = names[p % len(names):] + names[:p % len(names)]
        for n in order:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(steps):
                fns[n]()
            e.record()
            e.synchronize()
            out[n].append(s.elapsed_time(e) / steps)
    return {n: statistics.median(v) for n, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--scope", required=True, help="bench/moe_prefill_scope.py's out dir (routes.npz, scope.json)")
    ap.add_argument("--layer-index", type=int, default=None, help="index among the experts modules (default: middle)")
    ap.add_argument("--seq", default="concat-0")
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--maxm", default="8,16,32")
    ap.add_argument("--warps", default="0", help="the GEMVs' warps (0: the records' launch row)")
    ap.add_argument("--two", default="1", help="a plain record's program holds two rows (1) or one (0)")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--no-transient", action="store_true")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    import drinkme
    import triton
    from transformers import AutoConfig

    from drinkme.arms import skeleton
    from drinkme.codec import radix_ops as ro
    from drinkme.codec.experts import module_params
    from drinkme.codec.pack import read_pack_tensor
    from drinkme.codec.swap import make_experts
    from drinkme.codec.swap_experts import make_experts_twin
    from drinkme.serving.checkpoint import resolve_source

    print(f"drinkme {drinkme.__file__}", flush=True)
    rec = {"bench": "moe_grouped_route", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "triton": triton.__version__, "device": torch.cuda.get_device_name(0), "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), "load1_start": os.getloadavg()[0]}
    bad = []
    try:
        scope = json.load(open(os.path.join(a.scope, "scope.json")))
        names = scope["names"]
        li = a.layer_index if a.layer_index is not None else len(names) // 2
        module_path = names[li]
        routes = np.load(os.path.join(a.scope, "routes.npz"))
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        snap, _ = resolve_source(meta["hfRepo"], meta["revision"], a.pack_dir)
        cfg = AutoConfig.from_pretrained(snap)
        model = skeleton(cfg)
        skel = model.get_submodule(module_path)
        twin_skel = skeleton(cfg).get_submodule(module_path)
        params = module_params(skel)
        packs = {p: read_pack_tensor(a.pack_dir, meta, f"{module_path}.{p}") for p in params}
        with torch.inference_mode():
            ex = make_experts(skel, packs, "cuda")
            del packs
            ex.fused = ex.fusable()
            recs = {p: getattr(ex, p) for p in params}
            dense = {p: ro.decode_weight(r).view(ex._shape(p)) for p, r in recs.items()}
            tw = make_experts_twin(twin_skel, dense, recs[params[0]]["widths"],
                                   {p: r["rx_launch"] for p, r in recs.items()}, "cuda")
            tw.fused = ex.fused
            del dense, model
            torch.cuda.empty_cache()
            E, H, I = ex.num_experts, ex.H, ex.I
            k = int(routes[a.seq].shape[2])
            rec.update(module=module_path, layer_index=li, E=E, H=H, I=I, k=k, params=list(params),
                       fused=bool(ex.fused), launch={p: r["rx_launch"] for p, r in recs.items()},
                       decoder={p: ro._args(r)[-1] for p, r in recs.items()})
            print(f"{module_path}: E {E}, H {H}, I {I}, k {k}, fused {ex.fused}; "
                  + ", ".join(f"{p} [{r['R']}, {r['C']}] decoder {ro._args(r)[-1]} launch {r['rx_launch']}"
                              for p, r in recs.items()), flush=True)
            maxms = [int(v) for v in a.maxm.split(",") if v]
            warps = [int(v) for v in a.warps.split(",") if v]
            twos = [int(v) for v in a.two.split(",") if v]
            rows = []
            g = torch.Generator(device="cuda").manual_seed(239)
            for T in (int(v) for v in a.tokens.split(",") if v):
                r_np = routes[a.seq][li, :T].astype(np.int64)
                idx = torch.from_numpy(r_np).cuda()
                x = (torch.randn(T, H, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
                w = torch.softmax(torch.randn(T, k, device="cuda", generator=g), -1).to(torch.bfloat16)
                cnt = np.bincount(r_np.reshape(-1), minlength=E)
                touched = int((cnt > 0).sum())
                fns = {"pair": lambda: ex._decode(x, idx, w)}
                if not a.no_transient:
                    fns["transient"] = lambda: ex._forward(x, idx, w, "prefill")
                cfgs = [(m, wp, tw_) for m in maxms for wp in warps for tw_ in twos]
                for m, wp, tw_ in cfgs:
                    fns[f"grouped m{m} w{wp} r{1 + tw_}"] = (lambda m, wp, tw_: lambda: ex._decode_grouped(
                        x, idx, w, None, m, wp or None, bool(tw_)))(m, wp, tw_)
                fns["plan"] = lambda: ro.grouped_plan(idx, E, maxms[0])
                t = timed(fns, a.steps, a.passes)
                pair = ex._decode(x, idx, w).float()
                trans = ex._forward(x, idx, w, "prefill").float()
                scale = trans.abs().amax(-1, keepdim=True).clamp_min(1e-30)
                checks = {}
                for m, wp, tw_ in cfgs:
                    got = ex._decode_grouped(x, idx, w, None, m, wp or None, bool(tw_))
                    twin = tw._decode_grouped(x, idx, w, None, m, wp or None, bool(tw_))
                    eq = bool(torch.equal(got, twin))
                    if not eq:
                        bad.append(f"T {T} m{m} w{wp} r{1 + tw_}: the twin is not bitwise the compressed route")
                    checks[f"m{m} w{wp} r{1 + tw_}"] = {
                        "twin_bitwise": eq,
                        "vs_pair_rel": float(((got.float() - pair).abs() / scale).max()),
                        "vs_transient_rel": float(((got.float() - trans).abs() / scale).max()),
                        "equal_pair": bool(torch.equal(got.float(), pair))}
                pair_rel = float(((pair - trans).abs() / scale).max())
                chunks = {m: int(sum(-(-c // m) for c in cnt if c)) for m in maxms}
                row = {"T": T, "touched": touched, "m_mean": round(T * k / max(touched, 1), 2),
                       "m_max": int(cnt.max()), "chunks": chunks,
                       "chunk_bound": {m: ro.grouped_chunks_bound(T * k, E, m) for m in maxms},
                       "ms": {kk: round(v, 4) for kk, v in t.items()}, "checks": checks,
                       "pair_vs_transient_rel": pair_rel}
                rows.append(row)
                best = min((kk for kk in t if kk.startswith("grouped")), key=t.get)
                print(f"T {T:5d}: touched {touched}, m mean {row['m_mean']} max {row['m_max']}; pair "
                      f"{t['pair']:.3f} ms" + (f", transient {t['transient']:.3f}" if "transient" in t else "")
                      + f", plan {t['plan']:.3f}; " + ", ".join(f"{kk[8:]} {t[kk]:.3f}" for kk in t
                                                                 if kk.startswith("grouped"))
                      + f"; best {best[8:]} ({t['pair'] / t[best]:.2f}x pair"
                      + (f", {t['transient'] / t[best]:.2f}x transient" if "transient" in t else "") + ")"
                      + f"; twin bitwise {all(c['twin_bitwise'] for c in checks.values())}, vs pair "
                      f"{max(c['vs_pair_rel'] for c in checks.values()):.2e}, pair vs transient {pair_rel:.2e}",
                      flush=True)
            rec["rows"] = rows
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        bad.append(f"{type(e).__name__}: {e}")
    rec["load1_end"] = os.getloadavg()[0]
    rec["verdict"] = "FAIL" if bad else "PASS"
    rec["failures"] = bad
    with open(a.json, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"wrote {a.json}", flush=True)
    print(f"VERDICT: {'FAIL: ' + '; '.join(bad) if bad else 'PASS'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
