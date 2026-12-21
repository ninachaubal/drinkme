"""THE EXPERTS' PREFILL SWITCH: at how many tokens a CompressedExperts
forward (codec/swap_experts.py) should stop running the per-pair row-subset
GEMVs and decode both records to a transient for transformers' own forward.

    # on a GPU (hold the GPU lock; ROCm torch can exit 0 after a failure,
    # so read the verdict line):
    PYTHONPATH=src flock /tmp/drinkme-gpu.lock .venv/bin/python bench/moe_experts_threshold.py \\
        --pack-dir <pack or two-record dir> --layer 24 --config <config.json> [--json out.json]

One real experts module's two records (a served pack's, or bench/
moe_expert_microbench.py's two-record directory) are installed through the
loader's own constructor (swap.make_experts), and each route is timed per
token count T over the module's whole forward, as a model layer calls it:

  decode   CompressedExperts._forward(..., "decode"): the two row-group
           GEMVs over the T * k routed pairs, the gate, the combine
  prefill  CompressedExperts._forward(..., "prefill"): both records
           decoded to a transient bf16 [E, R, C], transformers' experts
           forward over it (config._experts_implementation: transformers'
           default unless --impl says otherwise), the transient dropped

Routes are drawn per call, each token's k experts without replacement:
`--routes uniform` (every expert alike), or `--routes skewed`, in
proportion to the per-expert pick weights bench/moe_expert_microbench.py
fitted to a real layer's measured coverage (`p` in its routes file,
verification/moe_expert_microbench_routes.npz: the hottest expert takes 35%
of tokens). Skew leaves the decode route's reads alone (they follow the
pairs, not their overlap) and spares the prefill route's GEMMs the experts
no token picked.

Timing: wall clock per call with a device synchronize after it (the
prefill route syncs inside transformers' grouped_mm anyway), median of
--reps calls after --warmup, routes alternated call by call. The switch is
the smallest T from which the prefill route is at least as fast at every
larger T measured; the receipt holds every T's medians and the
CompressedExperts constant it suggests (PREFILL_MIN_TOKENS). Run with no
other heavy job on the box: a host-bound route's time includes the host.
The last line is `VERDICT: switch at T = <n>` or `VERDICT: FAIL: <why>`.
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
TOKENS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)


def _records(pack_dir: str, layer: int) -> tuple[dict, str]:
    """{fused parameter: pack dict} of `layer`'s experts module, read one
    tensor at a time through the pack's own gates (codec/pack.read_pack_tensor)."""
    from drinkme.codec.experts import FUSED_PARAMS
    from drinkme.codec.pack import read_pack_tensor

    with open(os.path.join(pack_dir, "meta.json")) as f:
        meta = json.load(f)
    want = [n for n in meta["tensors"] if f".layers.{layer}." in n and n.rsplit(".", 1)[-1] in FUSED_PARAMS]
    if len(want) != 2:
        raise SystemExit(f"{pack_dir}: layer {layer} has {len(want)} expert records, not 2")
    module = want[0].rsplit(".", 1)[0]
    return {n.rsplit(".", 1)[-1]: read_pack_tensor(pack_dir, meta, n) for n in want}, module


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--config", required=True, help="the checkpoint's config.json")
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--impl", default=None, help="config._experts_implementation (default: transformers')")
    ap.add_argument("--routes", choices=("uniform", "skewed"), default="uniform")
    ap.add_argument("--routes-file", default=os.path.join(ROOT, "verification", "moe_expert_microbench_routes.npz"),
                    help="the routes file bench/moe_expert_microbench.py wrote (--routes skewed only; "
                         "verification/ is not tracked)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoConfig

    sys.path.insert(0, os.path.join(ROOT, "src"))
    import drinkme
    from drinkme.arms import skeleton
    from drinkme.codec.swap import make_experts
    from drinkme.codec.swap_experts import PREFILL_MIN_TOKENS

    receipt = {"bench": "moe_experts_threshold", "drinkme": drinkme.__version__,
               "drinkme_file": drinkme.__file__, "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0), "pack_dir": a.pack_dir, "layer": a.layer,
               "reps": a.reps, "warmup": a.warmup, "argv": sys.argv[1:]}
    try:
        with open(a.config) as f:
            d = json.load(f)
        cfg = AutoConfig.for_model(d.pop("model_type"), **d)
        model = skeleton(cfg)  # the loader's meta tree (drinkme.arms.skeleton)
        if a.impl:
            model.set_experts_implementation(a.impl)
        impl = model.config._experts_implementation
        packs, module = _records(a.pack_dir, a.layer)
        skel = model.get_submodule(module)
        ex = make_experts(skel, packs, "cuda")
        del packs, model
        E, k, H = ex.num_experts, int(cfg.num_experts_per_tok), ex.H
        receipt.update(module=module, experts_implementation=impl, E=E, k=k, H=H, I=ex.I)
        print(f"device {receipt['device']}, torch {torch.__version__}, {module}: E {E}, k {k}, H {H}, "
              f"I {ex.I}; prefill forward: transformers' {impl}", flush=True)
        g = torch.Generator().manual_seed(215)
        rng = np.random.default_rng(215)
        logp = None
        if a.routes == "skewed":
            if not os.path.exists(a.routes_file):
                ap.error(f"--routes skewed needs a routes file, {a.routes_file} is missing: "
                         "write one with bench/moe_expert_microbench.py --out")
            logp = np.log(np.load(a.routes_file)["p"])
            receipt["routes_file"] = a.routes_file
        receipt["routes"] = a.routes

        def inputs(T):
            x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
            if logp is None:
                idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).cuda()
            else:  # Gumbel-top-k: k draws without replacement in proportion to p
                keys = logp[None, :] + rng.gumbel(size=(T, E))
                idx = torch.from_numpy(np.argsort(-keys, axis=1)[:, :k].copy()).cuda()
            w = torch.softmax(torch.randn(T, k, generator=g), -1).to(torch.bfloat16).cuda()
            return x, idx, w

        rows = []
        with torch.no_grad():
            for T in (int(t) for t in a.tokens.split(",")):
                times = {"decode": [], "prefill": []}
                pool = [inputs(T) for _ in range(4)]
                for i in range(a.warmup + a.reps):
                    for route in (("decode", "prefill") if i % 2 == 0 else ("prefill", "decode")):
                        x, idx, w = pool[i % len(pool)]
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        ex._forward(x, idx, w, route)
                        torch.cuda.synchronize()
                        if i >= a.warmup:
                            times[route].append((time.perf_counter() - t0) * 1e3)
                d, p = statistics.median(times["decode"]), statistics.median(times["prefill"])
                rows.append({"T": T, "decode_ms": round(d, 4), "prefill_ms": round(p, 4),
                             "decode_p10_p90": [round(sorted(times["decode"])[len(times["decode"]) // 10], 4),
                                                round(sorted(times["decode"])[-1 - len(times["decode"]) // 10], 4)],
                             "prefill_p10_p90": [round(sorted(times["prefill"])[len(times["prefill"]) // 10], 4),
                                                 round(sorted(times["prefill"])[-1 - len(times["prefill"]) // 10], 4)],
                             "faster": "prefill" if p <= d else "decode"})
                print(f"  T {T:5d}: decode {d:9.3f} ms   prefill {p:9.3f} ms   -> {rows[-1]['faster']}", flush=True)
        receipt["rows"] = rows
        switch = None
        for i, r in enumerate(rows):
            if all(q["faster"] == "prefill" for q in rows[i:]):
                switch = r["T"]
                break
        receipt["switch_T"] = switch
        receipt["PREFILL_MIN_TOKENS_now"] = PREFILL_MIN_TOKENS
        if switch is None:
            receipt["verdict"] = "FAIL: the prefill route never stays faster in the T measured"
        else:
            receipt["verdict"] = f"switch at T = {switch}"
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
