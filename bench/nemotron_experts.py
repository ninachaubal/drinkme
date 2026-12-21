"""NEMOTRON-H's EXPERT AND RAGGED-ROW GEMVs ON THE GPU: the
codec's decode-step kernels at Lightning-30B-A3B's and Bolt-74B-A9B's
shapes, over real weights, lean against scheduled decoder and codec against
the order-matched twin, at every warp count. A scoping instrument; changes
no code path.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/nemotron_experts.py \\
        --lightning model-00001-of-00014.safetensors [--lightning more.safetensors ...] \\
        --bolt model-00001-of-00063.safetensors --bolt model-00002-of-00063.safetensors \\
        --bolt samples-bolt.safetensors --json verification/nemotron_experts.json

THE RECORDS. nemotron_h's experts are non-gated (relu^2 between up and
down) and stored per expert in 2D; transformers fuses them to up_proj
[E, I, Hin] and down_proj [E, Hin, I] (MergeModulelist, numeric order), so
the A1 records (docs/pack-format.md#expert-records) are up [E*I, Hin] and
down [E*Hin, I], each packed here through pack._pack_one(w, "sip"), the
call `drinkme pack` makes (its CPU round trip included):

  lightning L1      E 128, I 1856, Hin 2688 (H), k 6: all 128 experts
  bolt L1           E 240, I 2048, Hin 1024 (moe_latent_size), k 9: all 240
  bolt L3 / L8 / L48  I 1536 / 2304 / 2560: the --bolt files' experts of that
                    layer (a range-read sample: 7 of each layer's), repeated
                    in order up to --cycle-experts slots, so each slot is its
                    own memory with real bits (L3 is N0's dead-neuron layer,
                    0.99 of bf16 at sip: the near-raw row)

and the dense Linears at the ragged widths (C % 1024 != 0) the two models
serve: Lightning's in_proj [10304, 2688], shared expert up [3712, 2688] and
down [2688, 3712], Bolt's shared expert down [4096, 5376], with whole-block
controls (Lightning out_proj, Bolt in_proj, shared up, latent projections).

WHAT IS TIMED. As bench/moe_expert_twin_rows.py times it (T5): per
projection one radix_ops.gemv_groups launch at the whole row per program
(tiles 0) and 1, 2, 4 or 8 warps, as the decode route makes it: up over
the step's k experts' I rows against the one x (xg 0), down over their Hin
rows with each pair's own activation row (xg = Hin); k routed ids drawn
uniformly without replacement, a fresh draw each step from a pool on the
device. The dense tensors: one radix_ops.gemv_fused (M = 1). Arms: the
codec under the scheduled decoder (`sched`, what radix_ops._decoder serves
a ragged row on ROCm today), under the lean sip decoder (`lean`, forced, as
DRINKME_RADIX_DECODER=lean would), and the raw twin (`twin`, RAW=True).
Device time a launch from one event pair around --steps launches after
--warmup, median of --passes passes, the arms rotating within a pass; a
dense tensor's launches rotate through device copies of it totalling at
least --rotate-mb, so each launch reads memory (one tensor launched back
to back sits in the last-level cache). The decode `step` (up, relu^2, down, the weighted combine) is timed at each
decoder's served row and the twin's best.

THE CHECKS (VERDICT: PASS needs all): every record and dense tensor
decoded on the device under both decoders equals the source bits; at every
(decoder, warps) launch the codec's output equals the twin's bit for bit
(the twin bench's contract; a mismatch under `lean` says the lean decoder
cannot serve that width yet, and fails the run).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# (model, layer, I, Hin, k, E of the layer) — the routed-expert shapes
EXPERT_SETS = (("lightning", 1, 1856, 2688, 6, 128),
               ("bolt", 1, 2048, 1024, 9, 240),
               ("bolt", 3, 1536, 1024, 9, 240),
               ("bolt", 8, 2304, 1024, 9, 304),
               ("bolt", 48, 2560, 1024, 9, 496))
PREFIX = {"lightning": "backbone.", "bolt": "language_model.backbone."}
# (model, tensor name under the prefix) — dense Linears, ragged C first
DENSE = (("lightning", "layers.0.mixer.in_proj.weight"),
         ("lightning", "layers.1.mixer.shared_experts.up_proj.weight"),
         ("lightning", "layers.1.mixer.shared_experts.down_proj.weight"),
         ("lightning", "layers.0.mixer.out_proj.weight"),
         ("bolt", "layers.1.mixer.shared_experts.down_proj.weight"),
         ("bolt", "layers.1.mixer.shared_experts.up_proj.weight"),
         ("bolt", "layers.0.mixer.in_proj.weight"),
         ("bolt", "layers.1.mixer.fc1_latent_proj.weight"),
         ("bolt", "layers.1.mixer.fc2_latent_proj.weight"))
WARPS = (1, 2, 4, 8)


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def index_files(files: list[str]) -> dict:
    from safetensors import safe_open

    idx = {}
    for fn in files:
        with safe_open(fn, "pt") as f:
            for k in f.keys():
                idx.setdefault(k, fn)
    return idx


def load(idx: dict, name: str):
    from safetensors import safe_open

    with safe_open(idx[name], "pt") as f:
        return f.get_tensor(name)


def expert_stack(idx: dict, model: str, layer: int, part: str, E_layer: int, cycle: int):
    """The layer's experts of `part` stacked in numeric order: every expert
    when the files hold all E_layer, else the ones they hold, repeated in
    order up to `cycle` slots. Returns (tensor [slots * R, C], ids used)."""
    import torch

    pat = re.compile(rf"^{re.escape(PREFIX[model])}layers\.{layer}\.mixer\.experts\.(\d+)\.{part}\.weight$")
    have = sorted(int(m.group(1)) for k in idx for m in [pat.match(k)] if m)
    if not have:
        raise SystemExit(f"{model} L{layer} {part}: no experts in the files")
    ids = have if len(have) == E_layer else [have[i % len(have)] for i in range(cycle)]
    ts = [load(idx, f"{PREFIX[model]}layers.{layer}.mixer.experts.{e}.{part}.weight") for e in ids]
    return torch.cat(ts, 0).contiguous(), ids, len(have)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lightning", action="append", default=[])
    ap.add_argument("--bolt", action="append", default=[])
    ap.add_argument("--cycle-experts", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--rotate-mb", type=int, default=256,
                    help="dense tensors: rotate through copies totalling at least this much")
    ap.add_argument("--only", default=None, help="run only the sets / tensors whose label holds this text")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    receipt: dict = {"argv": [os.path.basename(x) if os.sep in x else x for x in sys.argv[1:]], "checks": {}}
    failed: list[str] = []
    try:
        run(a, receipt, failed)
    except Exception:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        receipt["error"] = traceback.format_exc()
        failed.append("exception")
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(sorted(set(failed)))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1, default=str)
        print(f"receipt: {a.json}")
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not failed else 1


def run(a, receipt: dict, failed: list) -> None:
    import torch
    import triton

    import drinkme
    from drinkme.codec import pack as packmod
    from drinkme.codec import radix_ops as ro
    from drinkme.codec.radix_schedule import box_arch, box_class, select, select_twin, select_twin_expert
    from drinkme.codec.swap import to_device_radix, to_device_twin

    torch.set_grad_enabled(False)

    def check(name, ok, detail=""):
        receipt["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            print(f"check {name}: FAIL — {detail}", flush=True)
            failed.append(name)

    receipt["environment"] = {"drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
                              "git_head": _git_head(), "torch": torch.__version__, "triton": triton.__version__,
                              "device": torch.cuda.get_device_name(0), "arch": box_arch(),
                              "box_class": box_class(), "python": platform.python_version(),
                              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                              "lean_ragged_rocm": sorted(ro.LEAN_RAGGED_ROCM)}
    print(f"drinkme {drinkme.__version__} from {drinkme.__file__}; {receipt['environment']['device']}", flush=True)
    from drinkme.probe import measure_bandwidth

    walls = [measure_bandwidth(device="cuda")["read_bytes_s"] / 1e9 for _ in range(3)]
    receipt["wall_read_GBps"] = [round(w_, 1) for w_ in walls]
    print(f"wall (drinkme.probe.measure_bandwidth read_bytes_s): {receipt['wall_read_GBps']} GB/s", flush=True)
    idx = {"lightning": index_files(a.lightning), "bolt": index_files(a.bolt)}
    DEC = {"sched": ro.DECODER_SCHEDULED, "lean": ro.DECODER_SIP_LEAN}

    def set_decoder(mode):
        if mode:
            os.environ[ro.DECODER_ENV] = mode
        else:
            os.environ.pop(ro.DECODER_ENV, None)
        ro._decoder.cache_clear()

    def decoded_ok(p, raw_bits) -> dict:
        out = {}
        for mode in ("scheduled", "lean"):
            set_decoder(mode)
            out[mode] = bool(torch.equal(ro.decode_bits(p), raw_bits))
        set_decoder(None)
        return out

    def time_pass(arms: dict, call, n_steps: int) -> dict:
        times = {k: [] for k in arms}
        keys = list(arms)
        for ps in range(a.passes):
            order = keys[ps % len(keys):] + keys[:ps % len(keys)]
            for key in order:
                for s in range(a.warmup):
                    call(key, s)
                torch.cuda.synchronize()
                t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0.record()
                for s in range(a.warmup, a.warmup + n_steps):
                    call(key, s)
                t1.record()
                torch.cuda.synchronize()
                times[key].append(t0.elapsed_time(t1) * 1000 / n_steps)
        return {k: {"median": statistics.median(v), "min": min(v), "max": max(v)} for k, v in times.items()}

    def with_warps(p, w):
        return dict(p, rx_launch=dict(p["rx_launch"], gemv_tiles=0, gemv_warps=int(w)))

    g = torch.Generator(device="cuda").manual_seed(228)
    receipt["experts"] = []
    for model, layer, I, Hin, k, E_layer in EXPERT_SETS:
        label = f"{model} L{layer} I{I}"
        if a.only and a.only not in label:
            continue
        t0 = time.time()
        rec = {"label": label, "model": model, "layer": layer, "I": I, "Hin": Hin, "k": k, "E_layer": E_layer}
        parts = {}
        for part, R, C in (("up_proj", I, Hin), ("down_proj", Hin, I)):
            w, ids, have = expert_stack(idx[model], model, layer, part, E_layer, a.cycle_experts)
            assert w.shape == (len(ids) * R, C), (w.shape, len(ids), R, C)
            pk = packmod._pack_one(w, "sip", name=f"{label} {part}")
            parts[part] = (w, pk, R, C)
            rec[part] = {"record": [int(w.shape[0]), C], "slots": len(ids), "experts_in_files": have,
                         "cycled": len(ids) != have, "codec": pk.get("codec"),
                         "ratio": (float(pk["bpw"]) / 16 if pk.get("codec") == "radix" else 1.0)}
        print(f"{label}: records built in {time.time() - t0:.1f}s: "
              f"{ {p: (rec[p]['record'], rec[p]['slots'], round(rec[p]['ratio'], 4)) for p in parts} }", flush=True)
        slots = rec["up_proj"]["slots"]
        pool = a.warmup + a.steps
        ids = torch.stack([torch.randperm(slots, generator=g, device="cuda")[:k] for _ in range(pool)]).contiguous()
        x = (torch.randn(Hin, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        hk = (torch.randn(k, I, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        dev = {}
        for part, (w, pk, R, C) in parts.items():
            if pk.get("codec") != "radix":
                dev[part] = None
                continue
            p = to_device_radix(pk, "cuda")
            widths = tuple(int(v) for v in p["widths"])
            p["rx_launch"] = select(R, C, int(p["block_size"]), widths).as_dict()
            raw = w.to("cuda")
            tw = to_device_twin(raw, widths, "cuda")
            tw["rx_launch"] = select_twin_expert(R, C, 1024, widths).as_dict()
            dok = decoded_ok(p, raw.view(torch.uint16) if raw.dtype == torch.bfloat16 else raw)
            check(f"decode {label} {part}", all(dok.values()), str(dok))
            rec[part]["decoded_equal"] = dok
            rec[part]["served_launch"] = p["rx_launch"]
            rec[part]["twin_class_launch"] = select_twin(R, C, 1024, widths).as_dict()
            rec[part]["twin_expert_launch"] = tw["rx_launch"]
            set_decoder(None)
            rec[part]["served_decoder"] = ("lean" if ro._args(p)[-1] == ro.DECODER_SIP_LEAN else "sched")
            dev[part] = (p, tw, R, C)
            del raw

        def launch(pd, part, s, decoder=None):
            p, tw, R, C = dev[part]
            if part == "up_proj":
                return ro.gemv_groups(pd, x, ids[s], R, 0, torch.bfloat16, decoder=decoder)
            return ro.gemv_groups(pd, hk, ids[s], R, R, torch.bfloat16, decoder=decoder)

        for part in parts:
            if dev[part] is None:
                rec[part]["note"] = "raw fallback: no radix kernel"
                continue
            p, tw, R, C = dev[part]
            arms = {}
            bit = {}
            for wv in WARPS:
                pw, tww = with_warps(p, wv), with_warps(tw, wv)
                ref = launch(tww, part, 0)
                for dname, dcode in DEC.items():
                    arms[(dname, wv)] = (pw, dcode)
                    bit[f"{dname}/w{wv}"] = bool(torch.equal(launch(pw, part, 0, dcode), ref))
                arms[("twin", wv)] = (tww, None)
            rec[part]["bitwise_vs_twin"] = bit
            for kk, ok in bit.items():
                check(f"bitwise {label} {part} {kk}", ok, "codec != twin at the same launch")

            def call(key, s, part=part, arms=arms):
                pd, dcode = arms[key]
                return launch(pd, part, s, dcode)

            tm = time_pass(arms, call, a.steps)
            rec[part]["us"] = {f"{d}/w{wv}": round(v["median"], 2) for (d, wv), v in tm.items()}
            rec[part]["us_range"] = {f"{d}/w{wv}": [round(v["min"], 2), round(v["max"], 2)] for (d, wv), v in tm.items()}
            served_w = int(p["rx_launch"]["gemv_warps"])
            best = {d: min(WARPS, key=lambda wv: tm[(d, wv)]["median"]) for d in ("sched", "lean", "twin")}
            rec[part]["best_warps"] = best
            twin_cls_w = int(rec[part]["twin_class_launch"]["gemv_warps"])
            rec[part]["summary"] = {
                "served_warps": served_w,
                "sched_at_served_us": round(tm[("sched", served_w)]["median"], 2),
                "lean_at_served_us": round(tm[("lean", served_w)]["median"], 2),
                "lean_over_sched_at_served": round(tm[("lean", served_w)]["median"] / tm[("sched", served_w)]["median"], 4),
                "sched_best_us": round(tm[("sched", best["sched"])]["median"], 2),
                "lean_best_us": round(tm[("lean", best["lean"])]["median"], 2),
                "twin_best_warps": best["twin"], "twin_best_us": round(tm[("twin", best["twin"])]["median"], 2),
                "twin_class_row_warps": twin_cls_w,
                "twin_class_row_us": round(tm[("twin", twin_cls_w)]["median"], 2),
                "twin_class_row_slow": round(tm[("twin", twin_cls_w)]["median"] / tm[("twin", best["twin"])]["median"] - 1, 4),
            }
            # bytes a launch reads: k experts' share of the payload and directory; the twin's k * R * C bf16
            nbytes = ro.read_bytes(p) / slots * k
            raw_bytes = k * R * C * 2
            s_ = rec[part]["summary"]
            s_["GBps_served"] = round(nbytes / (min(s_["sched_at_served_us"], s_["lean_at_served_us"]) * 1e3), 1)
            s_["GBps_twin_best"] = round(raw_bytes / (s_["twin_best_us"] * 1e3), 1)
            print(f"  {part:9s} [{R}, {C}] served w{served_w} ({rec[part]['served_decoder']}): sched "
                  f"{s_['sched_at_served_us']:.1f} us, lean {s_['lean_at_served_us']:.1f} us "
                  f"(lean/sched {s_['lean_over_sched_at_served']:.3f}); best sched w{best['sched']} "
                  f"{s_['sched_best_us']:.1f}, lean w{best['lean']} {s_['lean_best_us']:.1f}; twin best w{best['twin']} "
                  f"{s_['twin_best_us']:.1f} us, class row w{twin_cls_w} {s_['twin_class_row_us']:.1f} "
                  f"(+{100 * s_['twin_class_row_slow']:.1f}%); {s_['GBps_served']} / {s_['GBps_twin_best']} GB/s; "
                  f"bitwise {all(bit.values())}", flush=True)
        # the decode step: up, relu^2, down, the weighted combine (fp32 weights)
        if all(dev[p_] is not None for p_ in parts):
            wts = torch.rand(k, generator=g, device="cuda", dtype=torch.float32)
            pu, tu, Ru, Cu = dev["up_proj"]
            pdn, tdn, Rd, Cd = dev["down_proj"]
            bu, bd = rec["up_proj"]["best_warps"], rec["down_proj"]["best_warps"]
            step_arms = {"sched": (pu, pdn, DEC["sched"], DEC["sched"]),
                         "lean": (pu, pdn, DEC["lean"], DEC["lean"]),
                         "served": (pu, pdn, None, None),
                         "twin@best": (with_warps(tu, bu["twin"]), with_warps(tdn, bd["twin"]), None, None),
                         "twin@expert-row": (tu, tdn, None, None)}

            def step_call(key, s):
                up_p, dn_p, du, dd = step_arms[key]
                h = ro.gemv_groups(up_p, x, ids[s], Ru, 0, torch.bfloat16, decoder=du).view(k, Ru)
                h = torch.square(torch.relu(h))
                y = ro.gemv_groups(dn_p, h, ids[s], Rd, Rd, torch.bfloat16, decoder=dd).view(k, Rd)
                return (y.float() * wts[:, None]).sum(0)

            tm = time_pass(step_arms, step_call, a.steps)
            rec["step_us"] = {kk: round(v["median"], 2) for kk, v in tm.items()}
            rec["step_compressed_over_twin"] = round(tm["twin@best"]["median"] / min(tm["sched"]["median"],
                                                                                      tm["lean"]["median"]), 4)
            print(f"  step (up, relu^2, down, combine): {rec['step_us']}; twin@best / best codec "
                  f"{rec['step_compressed_over_twin']:.3f}", flush=True)
        receipt["experts"].append(rec)
        del parts, dev
        torch.cuda.empty_cache()

    # dense Linears at the models' ragged widths, M = 1
    receipt["dense"] = []
    xs = {}
    for model, name in DENSE:
        label = f"{model} {name}"
        if a.only and a.only not in label:
            continue
        full = PREFIX[model] + name
        if full not in idx[model]:
            receipt["dense"].append({"label": label, "note": "not in the files"})
            continue
        w = load(idx[model], full)
        R, C = int(w.shape[0]), int(w.shape[1])
        pk = packmod._pack_one(w, "sip", name=label)
        rec = {"label": label, "shape": [R, C], "ragged": C % 1024 != 0, "codec": pk.get("codec")}
        if pk.get("codec") != "radix":
            rec["note"] = "raw fallback"
            receipt["dense"].append(rec)
            continue
        rec["ratio"] = float(pk["bpw"]) / 16
        p = to_device_radix(pk, "cuda")
        widths = tuple(int(v) for v in p["widths"])
        raw = w.to("cuda")
        tw = to_device_twin(raw, widths, "cuda")
        dok = decoded_ok(p, raw.view(torch.uint16))
        check(f"decode {label}", all(dok.values()), str(dok))
        rec["decoded_equal"] = dok
        rec["served_launch"] = p["rx_launch"]
        rec["twin_launch"] = tw["rx_launch"]
        set_decoder(None)
        rec["served_decoder"] = "lean" if ro._args(p)[-1] == ro.DECODER_SIP_LEAN else "sched"
        xv = xs.setdefault(C, (torch.randn(C, generator=g, device="cuda") * 0.5).to(torch.bfloat16))
        # copies to rotate through, so consecutive launches read different
        # memory (a tensor read back to back sits in the last-level cache)
        ncopy = max(1, -(-a.rotate_mb * 2 ** 20 // (R * C * 2)))
        pcopies = [p] + [dict(p, **{kk: p[kk].clone() for kk in ("rx_data", "rx_offsets", "rx_palette", "rx_schedule")
                                    if kk in p}) for _ in range(ncopy - 1)]
        tcopies = [tw] + [dict(tw, weight=tw["weight"].clone()) for _ in range(ncopy - 1)]
        rec["rotated_copies"] = ncopy
        arms, bit = {}, {}
        for wv in WARPS:
            pw, tww = with_warps(p, wv), with_warps(tw, wv)
            ref = ro.gemv_fused(tww, xv, None, torch.bfloat16)
            for dname, mode in (("sched", "scheduled"), ("lean", "lean")):
                set_decoder(mode)
                bit[f"{dname}/w{wv}"] = bool(torch.equal(ro.gemv_fused(pw, xv, None, torch.bfloat16), ref))
                arms[(dname, wv)] = (pw, mode)
            set_decoder(None)
            arms[("twin", wv)] = (tww, None)
        rec["bitwise_vs_twin"] = bit
        for kk, ok in bit.items():
            check(f"bitwise {label} {kk}", ok, "codec != twin at the same launch")
        # the decoder is chosen when the kernel's args are built, so switch it per arm
        cur = {"mode": None}

        rot = {key: [dict(c, rx_launch=pd["rx_launch"]) for c in (tcopies if key[0] == "twin" else pcopies)]
               for key, (pd, mode) in arms.items()}

        def call(key, s, arms=arms, xv=xv, rot=rot):
            mode = arms[key][1]
            if mode != cur["mode"]:
                set_decoder(mode)
                cur["mode"] = mode
            return ro.gemv_fused(rot[key][s % len(rot[key])], xv, None, torch.bfloat16)

        tm = time_pass(arms, call, a.steps)
        set_decoder(None)
        rec["us"] = {f"{d}/w{wv}": round(v["median"], 2) for (d, wv), v in tm.items()}
        rec["us_range"] = {f"{d}/w{wv}": [round(v["min"], 2), round(v["max"], 2)] for (d, wv), v in tm.items()}
        sw = int(p["rx_launch"]["gemv_warps"])
        tw_w = int(tw["rx_launch"]["gemv_warps"])
        rec["summary"] = {"served_warps": sw, "sched_us": round(tm[("sched", sw)]["median"], 2),
                          "lean_us": round(tm[("lean", sw)]["median"], 2),
                          "lean_over_sched": round(tm[("lean", sw)]["median"] / tm[("sched", sw)]["median"], 4),
                          "twin_row_warps": tw_w, "twin_us": round(tm[("twin", tw_w)]["median"], 2),
                          "best": {d: min(WARPS, key=lambda wv: tm[(d, wv)]["median"]) for d in ("sched", "lean", "twin")}}
        s_ = rec["summary"]
        print(f"dense {label:58s} [{R}, {C}] ratio {rec['ratio']:.4f} served w{sw} ({rec['served_decoder']}): "
              f"sched {s_['sched_us']:.1f} us, lean {s_['lean_us']:.1f} us (lean/sched {s_['lean_over_sched']:.3f}); "
              f"twin w{tw_w} {s_['twin_us']:.1f} us; best {s_['best']}; bitwise {all(bit.values())}", flush=True)
        receipt["dense"].append(rec)
        del p, tw, raw, w, pcopies, tcopies, rot
        torch.cuda.empty_cache()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
