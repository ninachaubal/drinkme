#!/usr/bin/env python3
"""The expert twin rows for a pack's per-expert shapes, timed on
one real layer of an MoE pack: the bench's twin reads an expert record raw
at radix_schedule.EXPERT_TWIN_ROWS' row for its per-expert shape [R, C],
else the twin's class row (the whole row at eight warps on gfx1151), which
T1 found 22% slow on a ragged down row. This times the raw read and the
codec at every warp count, over the layer's records off the pack, at
decode (T = 1) with the routes a decode step makes, so a row can be added
from a measurement.

    flock -n /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_expert_twin_rows.py \\
        --pack-dir <pack> --layer 20 --json verification/moe_expert_twin_rows_<model>.json

WHAT IS TIMED. Per projection, one radix_ops.gemv_groups launch at the
whole row per program (tiles 0) and `--warps` warps, as CompressedExperts'
decode route makes it: gate_up over the step's experts' rows against the
one x (xg = 0), down over theirs with each pair's own activation row (xg =
H). A step's experts are k routed ids drawn uniformly without replacement
(and, where the records carry the block's shared expert, its last slot:
slot k+1), a fresh draw each step from a pool generated up front on the
device, so consecutive steps read different experts as decode does. Device
time per launch from CUDA events over `--steps` steps after `--warmup`,
median and p10/p90 over `--passes` passes; the arms rotate within a pass.
The raw arm (`twin`) reads the record decoded to bf16 once
(radix_ops.decode_weight); the codec arm (`radix`) the record as served.
At each warp count the two are checked bitwise on one step: the twin of a
radix record at the same launch is the codec bit for bit.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--warps", default="1,2,4,8")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    import torch

    from drinkme.codec import radix_ops as ro
    from drinkme.codec.experts import records_of_block, top_k
    from drinkme.codec.pack import read_pack_tensor
    from drinkme.codec.radix_schedule import box_arch, select, select_twin_expert
    from drinkme.codec.swap import to_device_radix, to_device_twin

    torch.set_grad_enabled(False)
    with open(os.path.join(a.pack_dir, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(a.pack_dir, "checkpoint", "config.json")) as f:
        cfg = json.load(f)
    k = top_k(cfg.get("text_config") or cfg)
    records = records_of_block(meta.get("experts"), a.pack_dir)
    module = next(r.module for r in records.values() if r.module.split(".")[2] == str(a.layer))
    want = {f"{module}.gate_up_proj", f"{module}.down_proj"}
    rt, twin, rec = {}, {}, {}
    for name in sorted(want):
        pack = read_pack_tensor(a.pack_dir, meta, name)
        param = name.rpartition(".")[2]
        r = records[name]
        rec[param] = r
        p = to_device_radix(pack, "cuda")
        p["rx_launch"] = select(r.rows, r.cols, int(p["block_size"]), tuple(int(w) for w in p["widths"])).as_dict()
        rt[param] = p
        w = ro.decode_weight(p)
        twin[param] = to_device_twin(w, tuple(int(x) for x in p["widths"]), "cuda")
        del w, pack
    E, slots = rec["gate_up_proj"].experts, rec["gate_up_proj"].slots
    R_gu, H = rec["gate_up_proj"].rows, rec["gate_up_proj"].cols
    R_dn, I = rec["down_proj"].rows, rec["down_proj"].cols
    K = k + (slots - E)
    g = torch.Generator(device="cuda").manual_seed(5)
    pool = a.warmup + a.steps
    ids = torch.stack([torch.randperm(E, generator=g, device="cuda")[:k] for _ in range(pool)])
    if slots > E:
        ids = torch.cat([ids, torch.full((pool, 1), E, device="cuda", dtype=ids.dtype)], 1)
    ids = ids.contiguous()
    x = (torch.randn(H, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    h = (torch.randn(K, I, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    warps = [int(w) for w in a.warps.split(",")]

    def with_warps(p, w):
        return dict(p, rx_launch=dict(p["rx_launch"], gemv_tiles=0, gemv_warps=int(w)))

    def launch(p, proj, step):
        if proj == "gate_up":
            return ro.gemv_groups(p, x, ids[step], R_gu, 0, torch.bfloat16)
        return ro.gemv_groups(p, h, ids[step], R_dn, R_dn, torch.bfloat16)

    arms = {}
    bitwise = {}
    for proj, param in (("gate_up", "gate_up_proj"), ("down", "down_proj")):
        for w in warps:
            for kind, src in (("radix", rt), ("twin", twin)):
                arms[(proj, kind, w)] = with_warps(src[param], w)
            same = torch.equal(launch(arms[(proj, "radix", w)], proj, 0), launch(arms[(proj, "twin", w)], proj, 0))
            bitwise[f"{proj}/w{w}"] = bool(same)
    times = {key: [] for key in arms}
    for _ in range(a.passes):
        for key, p in arms.items():
            proj = key[0]
            for s in range(a.warmup):
                launch(p, proj, s)
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            for s in range(a.warmup, pool):
                launch(p, proj, s)
            t1.record()
            torch.cuda.synchronize()
            times[key].append(t0.elapsed_time(t1) * 1000 / a.steps)
    out = {"what": "expert record GEMV per launch, by warps (whole row per program), T = 1 decode routes",
           "pack": meta.get("hfRepo"), "revision": (meta.get("source") or {}).get("revision"),
           "layer": a.layer, "module": module, "experts": E, "slots": slots, "k": k, "pairs": K,
           "gate_up": [R_gu, H], "down": [R_dn, I], "device": torch.cuda.get_device_name(0),
           "arch": box_arch(), "torch": torch.__version__, "steps": a.steps, "passes": a.passes,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "bitwise_twin_vs_radix": bitwise,
           "class_rows": {proj: {"radix": rt[param]["rx_launch"],
                                 "twin_expert": select_twin_expert(r.rows, r.cols, 1024, (3, 8)).as_dict()}
                          for proj, param, r in (("gate_up", "gate_up_proj", rec["gate_up_proj"]),
                                                 ("down", "down_proj", rec["down_proj"]))},
           "us": {}}
    for (proj, kind, w), v in times.items():
        out["us"][f"{proj}/{kind}/w{w}"] = {"median": statistics.median(v), "min": min(v), "max": max(v)}
    best = {}
    for proj in ("gate_up", "down"):
        for kind in ("radix", "twin"):
            cand = {w: out["us"][f"{proj}/{kind}/w{w}"]["median"] for w in warps}
            best[f"{proj}/{kind}"] = min(cand, key=cand.get)
    out["best_warps"] = best
    for key in sorted(out["us"]):
        print(f"{key:20s} {out['us'][key]['median']:8.1f} us  (min {out['us'][key]['min']:.1f})")
    print("best warps:", best, "bitwise:", bitwise)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0 if all(bitwise.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
