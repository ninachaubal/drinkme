#!/usr/bin/env python3
"""MX3's switch on the mlx runtime: an MoE model's prefill with the experts'
grouped route on against off (the transient at every T >= 2), over the same
resident pack in one process, at prompt lengths T; and stock mlx-lm's prefill
at the same lengths (--stock, its own process: the arms do not fit together on
a 32 GB Mac). bench/moe_experts_threshold.py's question, on Metal: from which
T does the transient (both records decoded whole, gather_mm) beat the grouped
program (the pairs sorted by expert, each expert's rows decoded once per chunk)?
That T is metal/route.EXPERTS_TRANSIENT_MIN's entry for the family.

    PYTHONPATH=src python bench/moe_grouped_switch_mlx.py --repo ATH-MaaS/Marco-Nano-Instruct \\
        --revision <sha> --pack <pack> [--lengths 32,64,...] [--reps 3] --json out.json
    PYTHONPATH=src python bench/moe_grouped_switch_mlx.py --stock --repo ... --revision <sha> --json stock.json

Each length: arms_mlx.build_prefill_ids' prompt (the bench's passage, cut to
T tokens), one forward through engine_mlx.last_row_logits over a fresh cache
(serve's prefill: the head over the last row only), mx.eval; one untimed
warm-up per arm and length, then --reps timed reps with the arms alternating
(on, off, off, on, ...). Prefill tok/s = T / seconds, min and median of the
reps. Also: every experts module's route at T, and whether the two arms'
last-row argmax agree (a sanity read, not a gate: the two routes sum in
different orders). Prints the crossing: the first T where off's min beats on's.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

LENGTHS = (32, 64, 128, 256, 512, 1024, 2048, 3072, 4096)


def _time(eng, ids: list[int]) -> tuple[float, int]:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving.engine_mlx import last_row_logits

    cache = make_prompt_cache(eng.model)
    t0 = time.perf_counter()
    lg = last_row_logits(eng.model, ids, cache)
    nxt = mx.argmax(lg)
    mx.eval(nxt)
    dt = time.perf_counter() - t0
    del cache, lg
    mx.clear_cache()
    return dt, int(nxt)


def _set_grouped(eng, on: bool, switch: int) -> None:
    from drinkme.serving.engine_mlx import experts_modules

    for m in experts_modules(eng.model):
        m._grouped = on
        m._switch = switch if on else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default="ATH-MaaS/Marco-Nano-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pack", default=None)
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", default=None)
    ap.add_argument("--lgps", default=None,
                    help="comma list of experts_radix.LGPS values to time as extra grouped arms "
                         "(0: chunks of 32 on the tile program; 1, 2: the long program's chunks of 128, 256)")
    ap.add_argument("--no-off", action="store_true", help="skip the transient arm")
    args = ap.parse_args()
    import mlx.core as mx

    from drinkme.metal import experts_radix

    from drinkme.arms_mlx import build_prefill_ids
    from drinkme.serving import checkpoint
    from drinkme.serving.engine_mlx import experts_modules, load_compressed_mlx, load_stock_mlx

    lengths = [int(v) for v in args.lengths.split(",")]
    ctx = max(lengths) + 64
    if args.stock:
        eng = load_stock_mlx(args.repo, args.revision, ctx=ctx, prefix_slots=0,
                             snap=checkpoint.snapshot_dir(args.repo, args.revision))
    else:
        eng = load_compressed_mlx(args.repo, args.revision, args.pack, ctx=ctx, prefix_slots=0)
    mods = experts_modules(eng.model)
    switch = mods[0]._switch if mods else None
    out = {"repo": args.repo, "revision": args.revision, "arm": "stock" if args.stock else "compressed",
           "device": mx.device_info().get("device_name"), "mlx": mx.__version__, "reps": args.reps,
           "switch_as_loaded": switch, "lengths": {}}
    lg = [int(v) for v in args.lgps.split(",")] if args.lgps else []
    arms = ["stock"] if args.stock else (["on"] + [f"on-lgps{v}" for v in lg] + ([] if args.no_off else ["off"]))
    out["lgps_default"] = experts_radix.LGPS
    big = 10 ** 9   # the switch for "on": every T >= 2 grouped
    default_lgps = experts_radix.LGPS

    def _arm(a):
        if a == "stock":
            return
        experts_radix.LGPS = int(a.split("lgps")[1]) if "lgps" in a else default_lgps
        _set_grouped(eng, a.startswith("on"), big)
    for T in lengths:
        ids = build_prefill_ids(eng.tok, T)
        ids = ids[:T]
        row = {"T": len(ids)}
        samples = {a: [] for a in arms}
        picks = {}
        order = []
        for r in range(args.reps):
            order += arms if r % 2 == 0 else arms[::-1]
        for a in arms:   # warm-up
            _arm(a)
            _time(eng, ids)
        for a in order:
            _arm(a)
            dt, pk = _time(eng, ids)
            samples[a].append(dt)
            picks[a] = pk
        for a in arms:
            s = samples[a]
            row[a] = {"samples_s": [round(v, 5) for v in s], "min_s": round(min(s), 5),
                      "tok_s_best": round(len(ids) / min(s), 1), "tok_s_median": round(len(ids) / float(np.median(s)), 1)}
        if not args.stock and "off" in arms:
            row["routes"] = {"on": "grouped", "off": "transient"}
            row["last_row_argmax_equal"] = picks["on"] == picks["off"]
            row["off_over_on"] = round(row["on"]["min_s"] / row["off"]["min_s"], 3)
        if len(arms) > 1:
            row["argmax_all_equal"] = len(set(picks.values())) == 1
        out["lengths"][str(T)] = row
        line = "  ".join(f"{a} {row[a]['tok_s_best']:8.1f} tok/s" for a in arms)
        print(f"T={len(ids):5d}  {line}" + (f"  on/off time {row['on']['min_s'] / row['off']['min_s']:.3f}"
                                            if "off" in arms else ""), flush=True)
    experts_radix.LGPS = default_lgps
    if "off" in arms:
        cross = next((int(T) for T, r in out["lengths"].items() if r["off"]["min_s"] < r["on"]["min_s"]), None)
        out["crossing_T"] = cross
        print(f"crossing: the transient's best beats the grouped route's first at T = {cross}")
    out["peak_memory_bytes"] = int(mx.get_peak_memory())
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
