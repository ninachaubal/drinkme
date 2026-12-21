#!/usr/bin/env python3
"""MoE decode on CUDA, rung by rung: ONE arm per process, loaded and routed
as `drinkme bench` loads and routes it (decode_step_profile.load_arm), then
the bench's own decode (arms.timed_decode: bench.PROMPT, N_NEW new tokens,
DECODE_REPS timed reps after one untimed, tok/s = N_NEW over the wall of the
whole greedy run, its prompt's prefill included) at each rung of

  eager-unfused   transformers' forwards, the eager step: the CUDA MoE
                  decode before this branch (10-27: 16.1-16.4 tok/s)
  eager-fused     every fusion the tree has bound (serving/fusion.py: norm,
                  attn, moe, and deltanet or mamba on a hybrid)
  graph-unfused   the captured step (arms.GraphDecode, serving/cudagraph.py)
                  over transformers' forwards
  graph-fused     the captured step with the fusions bound. The fused
                  attention step does not run inside a static step (its
                  cache layer hands out the whole allocation there): the
                  class's forward does, through the marker's flash call

with the rungs alternated --rounds times, so drift lands on every rung
alike. Once per rung: for an eager rung the launch census of eager steps
(decode_launches.census: kernels, host us and GPU busy us a step); for a
graph rung cuda_graph_gate.graph_vs_eager's bitwise check (the replay
against the eager static step from the same state: tokens and final
logits). Each rung's greedy tokens are compared with the first rung's;
where they part is informational (the rungs differ in summation order and
attention kernel, docs/method.md#numerical-behavior), never a gate.

--stock-experts-gemv (the stock arm, whose experts take transformers'
forward on CUDA): after the rungs, swap.install_stock_experts(model,
"cuda", "gemv") swaps them to the twin's row-group GEMV over their own
parameters (gfx1151's stock experts route), and the rungs run again,
suffixed "+gemv".

--sweep-expert-warps 1,2,4,8: after each pass's rungs, the graph-fused
rung again with every experts record's launch row at each warp count (its
rx_launch's gemv_warps; the whole row per program as the cuda rows have it,
so the fused experts kernels still apply), the records' own rows put back
after: rows "graph-fused@w<n>". A retune probe, not a route: a row moves
each GEMV's summation order, so a new row is gated as any route is.

    python bench/moe_cuda_ladder.py --model Qwen3-30B-A3B-Instruct-2507 \\
        --arm compressed --pack-dir /vol/packs/<pack> --json out/ladder_compressed.json

Read the LADDER lines, never the exit status.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# every fusion (serving/fusion.FUSIONS): a rung binds those the tree has, so
# deltanet and mamba bind nothing on qwen3_moe and run on the Qwen3.5 MoE's
# DeltaNet and nemotron_h's Mamba2 layers (cuda-families)
LADDER_FUSIONS = ("norm", "attn", "moe", "deltanet", "mamba")
# rung -> (fusions bound, the decode step arms.timed_decode runs)
RUNGS = {"eager-unfused": (False, "eager"), "eager-fused": (True, "eager"),
         "graph-unfused": (False, "cudagraph"), "graph-fused": (True, "cudagraph")}


def fusion_env(fused: bool) -> dict:
    """The knobs a rung sets: every LADDER_FUSIONS knob 1 or 0."""
    from drinkme.serving import fusion

    return {fusion.ENV[n]: "1" if fused else "0" for n in LADDER_FUSIONS}


def first_part(a: list, b: list):
    """The first index where two token lists differ, None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def expert_records(model) -> list:
    """Every experts record dict (radix or raw) of the tree's
    CompressedExperts modules, the stock arm's included."""
    from drinkme.codec.swap_experts import CompressedExperts

    return [p for m in model.modules() if isinstance(m, CompressedExperts) for p in m.records().values()]


def set_warps(records: list, warps: int | None, saved: list | None = None) -> list:
    """Each record's launch row with gemv_warps = `warps` (a new dict, so a
    row shared between records is not edited in place); None puts back
    `saved`. Returns the rows as they were."""
    before = [p.get("rx_launch") for p in records]
    for i, p in enumerate(records):
        if warps is None:
            p["rx_launch"] = saved[i]
        else:
            p["rx_launch"] = dict(p.get("rx_launch") or {}, gemv_warps=int(warps))
    return before


def summarize(rows: list) -> dict:
    """{rung: median tok/s over every sample of every round}."""
    by: dict = {}
    for r in rows:
        by.setdefault(r["rung"], []).extend(r["samples"])
    return {k: round(statistics.median(v), 2) for k, v in by.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--arm", choices=("stock", "compressed"), required=True)
    ap.add_argument("--pack-dir", default=None)
    ap.add_argument("--json", required=True)
    ap.add_argument("--rungs", default=",".join(RUNGS))
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--census-steps", type=int, default=8)
    ap.add_argument("--stock-experts-gemv", action="store_true")
    ap.add_argument("--sweep-expert-warps", default="", help="e.g. 1,2,4,8 (module docstring)")
    args = ap.parse_args()
    rungs = [r for r in args.rungs.split(",") if r]
    bad = [r for r in rungs if r not in RUNGS]
    if bad:
        raise SystemExit(f"no rung {bad}; rungs: {list(RUNGS)}")

    import torch

    import drinkme
    from drinkme import arms
    from drinkme.bench import PROMPT
    from drinkme.serving import fusion
    from drinkme.serving.checkpoint import resolve_source, tokenizer as load_tokenizer
    from drinkme.serving.kernel_route import describe
    from drinkme.serving.kvcache import LiveStaticCache

    from cuda_graph_gate import graph_vs_eager
    from decode_launches import census
    from decode_step_profile import load_arm, menu_model

    print(f"drinkme {drinkme.__file__}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
    out = {"bench": "moe_cuda_ladder", "arm": args.arm, "model": args.model, "drinkme_file": drinkme.__file__,
           "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "prompt": PROMPT,
           "n_new": arms.N_NEW, "reps": arms.DECODE_REPS, "warmup_rep": arms.WARMUP_REP, "rounds": args.rounds,
           "rows": [], "census": {}, "bitwise": {}, "bound": {},
           "env": {k: v for k, v in os.environ.items() if k.startswith("DRINKME_")}}

    def save():
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)

    m = menu_model(args.model)
    snap, resolved = resolve_source(m.hf_repo, m.revision, args.pack_dir)
    tok = load_tokenizer(snap, None)
    ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()
    out.update(repo=m.hf_repo, revision=resolved, prompt_tokens=int(ids.shape[1]))
    passes = [""] + (["+gemv"] if args.stock_experts_gemv and args.arm == "stock" else [])
    try:
        with torch.inference_mode():
            model, route = load_arm(args.arm, m.hf_repo, m.revision, args.pack_dir, snap)
            out["routing"] = route
            for suffix in passes:
                if suffix == "+gemv":
                    from drinkme.codec.swap import install_stock_experts

                    n = install_stock_experts(model, "cuda", "gemv")
                    torch.cuda.empty_cache()
                    out["stock_experts_gemv_modules"] = n
                    print(f"LADDER {args.arm}: {n} experts modules now on the row-group GEMV", flush=True)
                base = None
                for rnd in range(args.rounds):
                    for rung in rungs:
                        name = rung + suffix
                        fused, step = RUNGS[rung]
                        os.environ.update(fusion_env(fused))
                        bound = fusion.route(model, "cuda")
                        out["bound"][name] = bound
                        if rnd == 0 and step == "eager" and args.census_steps:
                            try:
                                out["census"][name] = census(model, ids, args.census_steps,
                                                             f"/tmp/ladder_{args.arm}_{name}.json", False)
                                c = out["census"][name]
                                print(f"LADDER {args.arm} {name}: census {c['kernels']} kernels/step, host "
                                      f"{c['host_us']} us, GPU busy {c['busy_us']} us", flush=True)
                            except Exception as e:  # noqa: BLE001 — the census is a side measurement
                                out["census"][name] = {"error": f"{type(e).__name__}: {e}"}
                            arms.free_all()
                        if rnd == 0 and step == "cudagraph":
                            try:
                                cache = LiveStaticCache(config=model.config,
                                                        max_cache_len=ids.shape[1] + arms.N_NEW + 16)
                                r, _step = graph_vs_eager(model, cache, ids, 1, arms.N_NEW)
                                out["bitwise"][name] = {k: v for k, v in r.items() if k != "margins"}
                                print(f"LADDER {args.arm} {name}: graph==eager-static tokens "
                                      f"{r.get('tokens_equal')}, final logits bitwise "
                                      f"{r.get('final_logits_bitwise')}, live==counter "
                                      f"{r.get('live_and_counter_agree')}", flush=True)
                                del cache, _step
                            except Exception as e:  # noqa: BLE001
                                out["bitwise"][name] = {"error": f"{type(e).__name__}: {e}",
                                                        "traceback": traceback.format_exc()[-3000:]}
                                print(f"LADDER {args.arm} {name}: bitwise check ERROR {type(e).__name__}: {e}",
                                      flush=True)
                            arms.free_all()
                        ran = {}
                        toks, samples = arms.timed_decode(model, ids, step=step, ran=ran)
                        toks = toks[0].tolist()
                        base = toks if base is None else base
                        row = {"rung": name, "round": rnd, "fused": bound, "step": ran.get("step"),
                               "samples": samples, "tok_s": statistics.median(samples),
                               "parts_from_first_rung_at": first_part(base, toks)}
                        out["rows"].append(row)
                        print(f"LADDER {args.arm} {name} round {rnd}: {row['tok_s']:.2f} tok/s {samples} "
                              f"(step {row['step']}, fused {'+'.join(bound) or 'none'}; parts from the first "
                              f"rung at {row['parts_from_first_rung_at']})", flush=True)
                        arms.free_all()
                        save()
                sweep = [int(w) for w in args.sweep_expert_warps.split(",") if w]
                recs = expert_records(model) if sweep else []
                if sweep:
                    os.environ.update(fusion_env(True))
                    out["bound"]["sweep" + suffix] = fusion.route(model, "cuda")
                    out.setdefault("expert_rows", {})[suffix or "pass"] = sorted(
                        {json.dumps(p.get("rx_launch"), sort_keys=True) for p in recs})
                for w in sweep:
                    name = f"graph-fused@w{w}{suffix}"
                    saved = set_warps(recs, w)
                    try:
                        ran = {}
                        toks, samples = arms.timed_decode(model, ids, step="cudagraph", ran=ran)
                        toks = toks[0].tolist()
                        row = {"rung": name, "round": 0, "fused": out["bound"]["sweep" + suffix],
                               "step": ran.get("step"), "samples": samples, "tok_s": statistics.median(samples),
                               "expert_warps": w, "records": len(recs),
                               "parts_from_first_rung_at": first_part(base, toks) if base else None}
                        out["rows"].append(row)
                        print(f"LADDER {args.arm} {name}: {row['tok_s']:.2f} tok/s {samples} (step {row['step']}, "
                              f"{len(recs)} expert records at {w} warps)", flush=True)
                    finally:
                        set_warps(recs, None, saved)
                        arms.free_all()
                        save()
            out["summary"] = summarize(out["rows"])
            print(f"LADDER {args.arm} SUMMARY median tok/s: {json.dumps(out['summary'])} ({describe(route)})",
                  flush=True)
    except BaseException as e:  # noqa: BLE001 — the receipt is written whatever happened
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
        print(f"LADDER {args.arm}: FAIL {out['error']}", flush=True)
    save()
    sys.stdout.flush()
    os._exit(1 if "error" in out else 0)


if __name__ == "__main__":
    sys.exit(main())
