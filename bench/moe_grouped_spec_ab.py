#!/usr/bin/env python3
"""The grouped experts route's A/B on speculative decode: an MTP
pack's compressed arm (the bench's pack loader, arms.load_pack_compressed,
routed by route_kernels as every arm is) through the bench's own
speculation pass (arms.time_speculation: the head serve loads, the agent /
chat / code prompts, greedy, spec_pass.TOKENS a rep, one untimed rep then
--reps), with the grouped route off (every CompressedExperts' `grouped`
cleared, the head's routed with DRINKME_EXPERTS_GROUPED=0: a verify's 5..8
rows on the per-pair route) and on (as served: from GROUPED_MIN_TOKENS rows,
the union keeping 2..4), alternating --rounds times. Plain decode (one row)
takes neither route.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_grouped_spec_ab.py \\
        --pack-dir <pack> --json out.json

The last lines are SUMMARY lines: per prompt and route the median tok/s and
the drafts accepted per verify step."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    import torch

    import drinkme
    from drinkme import arms
    from drinkme.codec import swap_experts as sx
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    print(f"drinkme {drinkme.__file__}", flush=True)
    out = {"bench": "moe_grouped_spec_ab", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
           "load1_start": os.getloadavg()[0]}
    try:
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        repo, rev = meta["hfRepo"], meta["revision"]
        snap, resolved = resolve_source(repo, rev, a.pack_dir)
        tok = tokenizer(snap, None)
        with torch.inference_mode():
            t0 = time.time()
            model, _stats, _ = arms.load_pack_compressed(repo, rev, a.pack_dir, "cuda", snap=snap)
            out["load_s"] = round(time.time() - t0, 1)
            route = route_kernels(model, "cuda")
            out["routing"] = route
            print(f"loaded in {out['load_s']} s; {describe(route)}", flush=True)
            exps = [m for m in model.modules() if isinstance(m, sx.CompressedExperts)]
            if not all(m.grouped for m in exps):
                raise SystemExit("the served tree's experts are not on the grouped route (DRINKME_EXPERTS_GROUPED?)")
            runs = []
            for rnd in range(a.rounds):
                for rname in (("off", "on") if rnd % 2 == 0 else ("on", "off")):
                    for m in exps:
                        m.grouped = rname == "on"
                    if rname == "off":
                        os.environ[sx.GROUPED_ENV] = "0"  # the head's experts, routed as it loads
                    else:
                        os.environ.pop(sx.GROUPED_ENV, None)
                    res = arms.time_speculation(model, "compressed", repo, tok, snap, a.pack_dir, a.reps)
                    runs.append({"round": rnd, "route": rname, **res})
                    print(f"round {rnd} {rname}: " + ", ".join(
                        f"{p} {statistics.median(v['samples']):.2f} tok/s ({v['accepted_per_step']} acc/step)"
                        for p, v in res.get("timed", {}).items()), flush=True)
            os.environ.pop(sx.GROUPED_ENV, None)
            for m in exps:
                m.grouped = True
            out["runs"] = runs
        prompts = sorted({p for r in runs for p in r.get("timed", {})})
        summary = {}
        for p in prompts:
            for rname in ("off", "on"):
                s = [x for r in runs if r["route"] == rname for x in r["timed"][p]["samples"]]
                acc = [r["timed"][p]["accepted_per_step"] for r in runs if r["route"] == rname]
                summary[f"{p} {rname}"] = {"tok_s": statistics.median(s), "samples": s, "accepted_per_step": acc}
                print(f"SUMMARY {p} grouped {rname}: {statistics.median(s):.2f} tok/s {s}; accepted/step {acc}",
                      flush=True)
        out["summary"] = summary
        out["load1_end"] = os.getloadavg()[0]
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
        print(f"FAIL: {out['error']}", flush=True)
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"wrote {a.json}", flush=True)
    return 1 if "error" in out else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
