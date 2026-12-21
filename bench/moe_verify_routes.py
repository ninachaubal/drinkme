"""THE VERIFY'S EXPERTS ROUTE: which of a CompressedExperts' routes
(codec/swap_experts.py) a speculative verify's M = 1..8 rows should take,
timed on one real layer of an MoE pack.

    # on a GPU (hold the GPU lock; ROCm torch can exit 0 after a failure,
    # so read the verdict line):
    PYTHONPATH=src flock /tmp/drinkme-gpu.lock .venv/bin/python bench/moe_verify_routes.py \\
        --pack-dir <pack> --layer 20 [--routes-npz routes.npz] [--json out.json]

One layer's two expert records are installed through the loader's own
constructor (swap.make_experts, the shared expert as the records' last
slot where the pack's `experts` block names it), and each route is timed
over the module's whole decode-side forward, as a verify calls it:

  pair      the fused per-pair route (CompressedExperts._decode_fused:
            radix_ops.experts_gate_up / experts_down, one expert read per
            (token, slot) pair)
  union     radix_ops.experts_union as served: the per-block scalar
            accumulators (UNION_SCALAR) at the records' launch-row warps, in
            token groups of at most UNION_CHUNK
  union-c8  the same in one group of up to 8 tokens; union-c3 groups of 3
  union-w2  the served union at two warps
  union-2d  experts_union with [MT, B] vector accumulators at a warp per
            token row, one group
  unfused   the unfused decode route (two row-group GEMVs, the gate and
            the combine as torch ops)
  prefill   both records decoded to a transient and transformers' block
            forward over it (the prefill route)

Routes: `--routes-npz` replays real ones, an npz of `M<m>` arrays
[samples, layers, m, k] of the routers' top-k ids recorded over a real
verify (the scratch that times a verify writes it), this layer's taken; else
each token's k experts drawn uniformly without replacement (the most
distinct experts a verify can meet). The routing weights and the shared
gate are random (they do not move the reads).

Timing: wall clock per call with a device synchronize after it, median of
--reps calls after --warmup, routes rotated call by call. The receipt holds
each M's medians and the distinct experts the rows routed to; the verdict
names the fastest route per M.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUTES = ("pair", "union", "union-c8", "union-c3", "union-w2", "union-2d", "unfused", "prefill")


def _records(pack_dir: str, layer: int) -> tuple[dict, str, dict]:
    """{fused parameter: pack dict} of `layer`'s experts module, its module
    path and its meta.json `experts` entry."""
    from drinkme.codec.experts import FUSED_PARAMS
    from drinkme.codec.pack import read_pack_tensor

    with open(os.path.join(pack_dir, "meta.json")) as f:
        meta = json.load(f)
    want = [n for n in meta["tensors"] if f".layers.{layer}." in n and n.rsplit(".", 1)[-1] in FUSED_PARAMS
            and ".experts." in n]
    if len(want) != 2:
        raise SystemExit(f"{pack_dir}: layer {layer} has {len(want)} expert records, not 2")
    module = want[0].rsplit(".", 1)[0]
    entry = (meta.get("experts") or {}).get("modules", {}).get(module, {})
    return {n.rsplit(".", 1)[-1]: read_pack_tensor(pack_dir, meta, n) for n in want}, module, entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--ms", default="1,2,3,4,5,6,8")
    ap.add_argument("--routes", default=",".join(ROUTES))
    ap.add_argument("--routes-npz", default=None)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoConfig

    sys.path.insert(0, os.path.join(ROOT, "src"))
    import drinkme
    from drinkme.arms import skeleton
    from drinkme.codec import radix_ops
    from drinkme.codec.pack import embedded_dir
    from drinkme.codec.swap import make_experts
    from drinkme.codec.swap_experts import install_shared_slot

    torch.set_grad_enabled(False)
    receipt = {"bench": "moe_verify_routes", "drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
               "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "pack_dir": a.pack_dir,
               "layer": a.layer, "reps": a.reps, "warmup": a.warmup, "argv": sys.argv[1:]}
    try:
        cfg = AutoConfig.from_pretrained(embedded_dir(a.pack_dir))
        model = skeleton(cfg)
        packs, module, entry = _records(a.pack_dir, a.layer)
        skel = model.get_submodule(module)
        block_path = module.rpartition(".")[0]
        block = model.get_submodule(block_path)
        shared = model.get_submodule(entry["shared"]) if entry.get("shared") else None
        ex = make_experts(skel, packs, "cuda", shared=shared, shared_path=entry.get("shared"))
        setattr(block, module.rpartition(".")[2], ex)
        if shared is not None:
            install_shared_slot(block, ex)
        del packs
        E, H, I = ex.num_experts, ex.H, ex.I
        k = int(cfg.get_text_config().num_experts_per_tok)
        receipt.update(module=module, E=E, k=k, H=H, I=I, shared=bool(ex.shared))
        print(f"device {receipt['device']}, torch {torch.__version__}, {module}: E {E} (+{ex.shared} shared), "
              f"k {k}, H {H}, I {I}", flush=True)
        recorded = np.load(a.routes_npz) if a.routes_npz else None
        receipt["routes_from"] = a.routes_npz or "uniform"
        g = torch.Generator().manual_seed(235)

        def inputs(M, i):
            x = (torch.randn(M, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
            if recorded is not None and f"M{M}" in recorded:
                arr = recorded[f"M{M}"]
                idx = torch.from_numpy(arr[i % arr.shape[0], a.layer].astype(np.int64)).cuda()
            else:
                idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(M)]).cuda()
            w = torch.softmax(torch.randn(M, k, generator=g), -1).to(torch.bfloat16).cuda()
            sg = (torch.randn(M, 1, generator=g)).to(torch.bfloat16).cuda()
            return x, idx.contiguous(), w, sg

        def run(route, x, idx, w, sg):
            if route == "pair":
                return ex._decode_fused(x, idx, w, sg if ex.shared else None)
            if route.startswith("union"):
                kw = {"union": {}, "union-c8": {"chunk": 8}, "union-c3": {"chunk": 3}, "union-w2": {"warps": 2},
                      "union-2d": {"scalar": False, "chunk": 8}}[route]
                return radix_ops.experts_union(ex.gate_up_proj, ex.down_proj, x, idx, w,
                                               sg.reshape(-1) if ex.shared else None, k, I, H, E, x.dtype, **kw)
            if route == "unfused":
                if ex.shared:
                    return ex.forward_with_shared(x, idx, w, sg) if not ex.fused else None
                return ex._forward(x, idx, w, "decode")
            # prefill: transformers' block over the decoded records
            if ex.shared:
                with ex.stock_block(block, "prefill") as b:
                    return type(b).forward(b, x.view(1, *x.shape))
            return ex._forward(x, idx, w, "prefill")

        routes = a.routes.split(",")
        rows = []
        for M in (int(m) for m in a.ms.split(",")):
            pool = [inputs(M, i) for i in range(8)]
            distinct = statistics.mean(int(p[1].unique().numel()) for p in pool)
            times = {r: [] for r in routes}
            for i in range(a.warmup + a.reps):
                order = routes if i % 2 == 0 else list(reversed(routes))
                for r in order:
                    if M == 1 and r.startswith("union"):
                        continue
                    x, idx, w, sg = pool[i % len(pool)]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    run(r, x, idx, w, sg)
                    torch.cuda.synchronize()
                    if i >= a.warmup:
                        times[r].append((time.perf_counter() - t0) * 1e3)
            med = {r: round(statistics.median(v), 4) for r, v in times.items() if v}
            best = min(med, key=med.get)
            rows.append({"M": M, "distinct_routed": round(distinct, 2), "median_ms": med, "fastest": best})
            print(f"  M {M}: distinct {distinct:5.1f}  " + "  ".join(f"{r} {t:8.3f}" for r, t in med.items())
                  + f"   -> {best}", flush=True)
        receipt["rows"] = rows
        receipt["verdict"] = "fastest: " + ", ".join(f"M={r['M']} {r['fastest']}" for r in rows)
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        receipt["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not receipt["verdict"].startswith("FAIL") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
