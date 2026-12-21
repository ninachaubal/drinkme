#!/usr/bin/env python3
"""WHERE THE GROUPED EXPERTS ROUTE MEETS THE TRANSIENT: whole
forwards of a compressed MoE pack's served tree at each prompt length T,
with every CompressedExperts forced onto the grouped route (codec/
swap_experts.py, THE GROUPED ROUTE) and onto the transient route, over real
chat text; the crossover per sequence is the family's GROUPED_PREFILL_MIN.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_grouped_switch.py \\
        --pack-dir <pack> --tokens 256,512,768,1024,1536,2048 --json out.json

One process, the compressed arm through the bench's pack loader
(arms.load_pack_compressed) and route_kernels, as served (the fusions, the
Mamba2 prefill route and the grouped route at their defaults), under
torch.inference_mode(). The prompts are bench/moe_agreement_prompts.json's
32 prompts through the chat template (tools included, as moe_agreement
encodes them), concatenated from prompt 4 * i (bench/moe_prefill_scope.py's
concat-i), cut at T: every token real text. --bench adds arms.
build_prefill_ids (the bench's own prefill prompt, a passage repeated).

The routes are forced through swap_experts' own switch, never by editing
it: grouped is _PREFILL_MIN = 10**9 with the served `grouped` flags (every
T >= GROUPED_MIN_TOKENS on the grouped route), transient is _PREFILL_MIN =
1, pair (up to --pair-max) is _PREFILL_MIN = 10**9 with every module's
`grouped` cleared. Each forward is logits_to_keep=1 with no cache, timed
by the wall clock around a synchronize; per (T, sequence) one untimed
forward per route, then --reps rounds, the routes alternating within a
round; the median per route.

The last line is `VERDICT: DONE <json>` (with each sequence's crossover:
the first T where the transient route's median is at or under the grouped
route's, linearly interpolated from the grid point before) or
`VERDICT: FAIL: <why>`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def crossover(rows: list[dict], seq: str) -> float | None:
    """The first T where transient <= grouped for `seq`, interpolated
    linearly in the two routes' difference from the grid point before; None
    when the grouped route is faster at every T measured."""
    pts = sorted((r["T"], r["ms"]["grouped"] - r["ms"]["transient"]) for r in rows
                 if r["seq"] == seq and "transient" in r["ms"] and "grouped" in r["ms"])
    prev = None
    for T, d in pts:
        if d >= 0:
            if prev is None or prev[1] >= 0:
                return float(T)
            (t0, d0) = prev
            return round(t0 + (T - t0) * (-d0) / (d - d0), 1)
        prev = (T, d)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tokens", default="256,512,768,1024,1536,2048")
    ap.add_argument("--seqs", type=int, default=4, help="concat-0 .. concat-<n-1>")
    ap.add_argument("--bench", action="store_true", help="the bench's prefill prompt too")
    ap.add_argument("--pair-max", type=int, default=0, help="time the per-pair route up to this T (0: never)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    import torch

    import drinkme
    from drinkme import arms
    from drinkme.codec import swap_experts as sx
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels
    from moe_prefill_scope import chat_ids, concat

    print(f"drinkme {drinkme.__file__}", flush=True)
    rec = {"bench": "moe_grouped_switch", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "pack_dir": a.pack_dir, "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
           "load1_start": os.getloadavg()[0]}
    try:
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        repo, rev = meta["hfRepo"], meta["revision"]
        snap, _ = resolve_source(repo, rev, a.pack_dir)
        tok = tokenizer(snap, None)
        tokens = [int(x) for x in a.tokens.split(",") if x]
        prompts = chat_ids(tok)
        seqs = {f"concat-{i}": concat(prompts, 4 * i, max(tokens)) for i in range(a.seqs)}
        if a.bench:
            seqs["bench"] = arms.build_prefill_ids(tok, max(tokens))
        with torch.inference_mode():
            t0 = time.time()
            model, _stats, _ = arms.load_pack_compressed(repo, rev, a.pack_dir, "cuda", snap=snap)
            rec["load_s"] = round(time.time() - t0, 1)
            route = route_kernels(model, "cuda")
            rec["routing"] = route
            print(f"loaded in {rec['load_s']} s; {describe(route)}", flush=True)
            exps = [m for m in model.modules() if isinstance(m, sx.CompressedExperts)]
            flags = [m.grouped for m in exps]
            if not all(flags):
                raise SystemExit("the served tree's experts are not on the grouped route (DRINKME_EXPERTS_GROUPED?)")
            mt = getattr(exps[0].config, "model_type", None)
            rec.update(layers=len(exps), model_type=mt, fused=bool(exps[0].fused), maxm=None,
                       grouped_prefill_min_now=sx.GROUPED_PREFILL_MIN.get(mt))
            from drinkme.codec import radix_ops

            rec["maxm"] = radix_ops.GROUPED_MAXM

            def fwd(ids):
                torch.cuda.synchronize()
                t = time.perf_counter()
                model(ids, logits_to_keep=1)
                torch.cuda.synchronize()
                return time.perf_counter() - t

            def use(rname):
                sx._PREFILL_MIN = 1 if rname == "transient" else 10 ** 9
                for m, f in zip(exps, flags):
                    m.grouped = f if rname == "grouped" else False

            rows = []
            for T in tokens:
                for sname, sids in seqs.items():
                    ids = torch.tensor([sids[:T]], device="cuda")
                    routes = ["grouped", "transient"] + (["pair"] if T <= a.pair_max else [])
                    for rname in routes:
                        use(rname)
                        fwd(ids)  # untimed: first use of the shapes
                    walls = {r: [] for r in routes}
                    for i in range(a.reps):
                        for rname in routes[i % len(routes):] + routes[:i % len(routes)]:
                            use(rname)
                            walls[rname].append(fwd(ids))
                    ms = {r: round(1e3 * statistics.median(v), 2) for r, v in walls.items()}
                    rows.append({"T": T, "seq": sname, "ms": ms,
                                 "walls_ms": {r: [round(1e3 * w, 2) for w in v] for r, v in walls.items()}})
                    print(f"T {T:5d} {sname:9s}: " + ", ".join(f"{r} {v:.1f} ms" for r, v in ms.items())
                          + f"; grouped / transient {ms['grouped'] / ms['transient']:.3f}; prefill tok/s grouped "
                          f"{T / ms['grouped'] * 1e3:.0f}, transient {T / ms['transient'] * 1e3:.0f}", flush=True)
                    json.dump({**rec, "rows": rows}, open(a.json, "w"), indent=1)
            sx._PREFILL_MIN = None
            for m, f in zip(exps, flags):
                m.grouped = f
            rec["rows"] = rows
            cross = {s: crossover(rows, s) for s in seqs}
            rec["crossover"] = cross
            known = [v for v in cross.values() if v is not None]
            rec["crossover_median"] = statistics.median(known) if known else None
            print(f"crossover per sequence (transient <= grouped from T): {cross}; median {rec['crossover_median']}",
                  flush=True)
        rec["load1_end"] = os.getloadavg()[0]
        rec["verdict"] = f"DONE {a.json}"
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        rec["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    with open(a.json, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"VERDICT: {rec['verdict']}", flush=True)
    return 0 if rec["verdict"].startswith("DONE") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
