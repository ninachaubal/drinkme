#!/usr/bin/env python3
"""The grouped experts route's prefill A/B on an MoE pack: the
compressed arm (the bench's pack loader, arms.load_pack_compressed, routed
by route_kernels as every arm is) with the route off (every CompressedExperts'
`grouped` cleared: the per-pair GEMVs below 128 tokens, the transient from
there) and on (as served: codec/swap_experts.py THE
GROUPED ROUTE, the family's switch), per prompt length T:

  - arms.timed_prefill (the bench's own: one untimed rep + --reps, tok/s,
    logits_to_keep=1) on the bench's prompt (arms.build_prefill_ids, the
    passage the published prefill tok/s uses) and on real chat text
    (bench/moe_prefill_scope.py's concat-0: the agreement prompts through
    the chat template, concatenated)
  - arms.timed_ttft at --ttft-tokens on the bench prompt

The two routes alternate per T (off first on even T indices, on first on
odd), in one process, under torch.inference_mode().

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_grouped_prefill_ab.py \\
        --pack-dir <pack> --tokens 32,64,128,256,512 --json out.json

The last lines are SUMMARY lines, one per route and prompt: prefill tok/s
(median) per T, and the TTFT."""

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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tokens", default="32,64,128,256,512")
    ap.add_argument("--ttft-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5)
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
    out = {"bench": "moe_grouped_prefill_ab", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
           "load1_start": os.getloadavg()[0]}
    try:
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        repo, rev = meta["hfRepo"], meta["revision"]
        snap, resolved = resolve_source(repo, rev, a.pack_dir)
        tok = tokenizer(snap, None)
        tokens = [int(x) for x in a.tokens.split(",") if x]
        top = max(tokens + [a.ttft_tokens])
        prompts = {"bench": arms.build_prefill_ids(tok, top), "concat-0": concat(chat_ids(tok), 0, top)}
        out.update(repo=repo, revision=resolved, tokens=tokens)
        with torch.inference_mode():
            t0 = time.time()
            model, _stats, _ = arms.load_pack_compressed(repo, rev, a.pack_dir, "cuda", snap=snap)
            out["load_s"] = round(time.time() - t0, 1)
            route = route_kernels(model, "cuda")
            out["routing"] = route
            print(f"loaded in {out['load_s']} s; {describe(route)}", flush=True)
            exps = [m for m in model.modules() if isinstance(m, sx.CompressedExperts)]
            flags = [m.grouped for m in exps]
            if not all(flags):
                raise SystemExit("the served tree's experts are not on the grouped route (DRINKME_EXPERTS_GROUPED?)")
            out["switch_on"] = exps[0].switch()

            def use(route_name):
                for m, f in zip(exps, flags):
                    m.grouped = f if route_name == "on" else False

            use("off")
            out["switch_off"] = exps[0].switch()
            rows = []
            for i, T in enumerate(tokens):
                order = ["off", "on"] if i % 2 == 0 else ["on", "off"]
                for pname, pids in prompts.items():
                    ids = torch.tensor([pids[:T]], device="cuda")
                    for rname in order:
                        use(rname)
                        s = arms.timed_prefill(model, ids, a.reps)
                        rows.append({"T": T, "prompt": pname, "route": rname, "tok_s": statistics.median(s),
                                     "samples": s})
                        print(f"T {T:5d} {pname:8s} {rname:3s}: prefill {statistics.median(s):8.1f} tok/s {s}",
                              flush=True)
            ttft = {}
            ids = torch.tensor([prompts["bench"][:a.ttft_tokens]], device="cuda")
            for rname in ("off", "on"):
                use(rname)
                s = arms.timed_ttft(model, ids, a.reps)
                ttft[rname] = {"median_s": statistics.median(s), "samples": s}
                print(f"TTFT {a.ttft_tokens} bench {rname}: {statistics.median(s):.4f} s {s}", flush=True)
            use("on")
            out["rows"], out["ttft"] = rows, ttft
        for pname in prompts:
            for rname in ("off", "on"):
                cells = [f"{r['T']}: {r['tok_s']:.1f}" for r in rows if r["prompt"] == pname and r["route"] == rname]
                print(f"SUMMARY {pname} route {rname}: prefill tok/s " + ", ".join(cells)
                      + (f"; TTFT {a.ttft_tokens} {ttft[rname]['median_s']:.4f} s" if pname == "bench" else ""),
                      flush=True)
        out["load1_end"] = os.getloadavg()[0]
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
        print(f"FAIL: {out['error']}", flush=True)
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.json}", flush=True)
    return 1 if "error" in out else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
