#!/usr/bin/env python3
"""MoE PREFILL, THE EXPERTS' TRANSIENT (a scoping instrument): how a
compressed MoE pack's prefill spends its experts time, on the served tree,
over real routes. Changes no code path; the routes are forced through
swap_experts' own switch (_PREFILL_MIN), never by editing it.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_prefill_scope.py \\
        --pack-dir <pack> --out <dir> [--insitu-tokens 32,64,...] [--decode-max 1024]

One process, the compressed arm through the bench's pack loader
(arms.load_pack_compressed) and route_kernels, as served (the Mamba2 prefill
route and the fusions at their defaults), everything under
torch.inference_mode():

ROUTES. A forward pre-hook on every CompressedExperts records its
top_k_index ([T, k], the stable router's selection) for:
  bench    arms.build_prefill_ids(tok, 4096): the bench's own prefill prompt
           (the passage repeated), the one the prefill tok/s yardsticks use
  concat-i bench/moe_agreement_prompts.json's 32 prompts, each through the
           chat template (tools included) as moe_agreement encodes them,
           concatenated starting at prompt 4*i, wrapping, cut at 4096 ids:
           every token real chat text
  single-j each of the 32 prompts alone, at its own length
A causal model's first T tokens route the same in a T-token prefill as in
the 4096 one (up to kernel-order near-ties), so a sequence's T-prefix is the
T-token prompt's routes. Saved to <out>/routes.npz ([layers, T, k] int16 per
sequence) with each record's per-expert payload words off its directory, for
the coverage table (the `coverage` subcommand, CPU, reads them back).

IN SITU. For each T in --insitu-tokens, on the bench prompt's and concat-0's
T-prefixes: whole forwards (logits_to_keep=1, no cache) on the transient
route (prefill_min forced to 1) and, up to --decode-max, the per-pair GEMV
route (forced past T): --reps unprofiled forwards for the wall (median), then
one profiled forward with synchronized hooks giving each layer's experts
forward time and, on the transient route, its record decode
(CompressedExperts._weights: the two decode_weight launches) apart from
transformers' forward over the transient. The default switch is restored
after.

The last line is `VERDICT: DONE <out>` or `VERDICT: FAIL: <why>`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "moe_agreement_prompts.json")
SEQ_LEN = 4096
CONCATS = 8
TOKENS = (32, 64, 128, 256, 512, 1024, 2048, 4096)


def chat_ids(tok) -> list[tuple[str, list[int]]]:
    """The agreement prompts' ids, encoded as bench/moe_agreement.py does."""
    with open(PROMPTS) as f:
        spec = json.load(f)
    out = []
    for p in spec["prompts"]:
        kw = {"tools": p["tools"]} if p.get("tools") else {}
        ids = tok.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=True, **kw)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        out.append((p["id"], [int(t) for t in ids]))
    return out


def concat(prompts, start: int, n: int) -> list[int]:
    ids, i = [], start
    while len(ids) < n:
        ids += prompts[i % len(prompts)][1]
        i += 1
    return ids[:n]


def expert_words(p: dict, slots: int) -> list[int]:
    """Each expert's payload words in a radix record: its rows' directory
    span (rows [e*R, (e+1)*R) are a contiguous run of blocks)."""
    import torch

    off =p["rx_offsets"].view(torch.int32).cpu().numpy().astype(np.int64) & 0xFFFFFFFF
    nbk = off.shape[0] - 1
    per = nbk // slots
    return [int(off[(e + 1) * per] - off[e * per]) for e in range(slots)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--insitu-tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--decode-max", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-insitu", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch

    import drinkme
    from drinkme import arms
    from drinkme.codec import swap_experts as sx
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    print(f"drinkme {drinkme.__file__}", flush=True)
    rec = {"bench": "moe_prefill_scope", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "pack_dir": a.pack_dir, "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
           "load1_start": os.getloadavg()[0]}
    try:
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        repo, rev = meta["hfRepo"], meta["revision"]
        snap, _ = resolve_source(repo, rev, a.pack_dir)
        tok = tokenizer(snap, None)
        with torch.inference_mode():
            t0 = time.time()
            model, _stats, _ = arms.load_pack_compressed(repo, rev, a.pack_dir, "cuda", snap=snap)
            rec["load_s"] = round(time.time() - t0, 1)
            route = route_kernels(model, "cuda")
            rec["routing"] = route
            # the per-pair and transient routes this instrument times, never the
            # grouped route (codec/swap_experts.py, bench/moe_grouped_switch.py)
            for m in model.modules():
                if isinstance(m, sx.CompressedExperts):
                    m.grouped = False
            rec["allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
            print(f"loaded in {rec['load_s']} s; {describe(route)}; allocated {rec['allocated_gb']} GB", flush=True)
            for line in sx.describe_routes(model, "cuda"):
                print(line, flush=True)
            exps = [(n, m) for n, m in model.named_modules() if isinstance(m, sx.CompressedExperts)]
            names = [n for n, _ in exps]
            m0 = exps[0][1]
            rec.update(layers=len(exps), names=names, E=m0.num_experts, H=m0.H, I=m0.I, R_gu=m0.R_gu,
                       R_dn=m0.R_dn, params=list(m0.params), fused=bool(m0.fused),
                       prefill_min_default=sx.prefill_min(),
                       impl=getattr(m0.config, "_experts_implementation", None))
            words = {n: {p: expert_words(getattr(m, p), m.slots) for p in m.params} for n, m in exps}
            with open(os.path.join(a.out, "expert_words.json"), "w") as f:
                json.dump(words, f)

            # ---- routes ----
            cap, on = {}, [False]

            def hook(name):
                def f(mod, args, kwargs):
                    if on[0]:
                        idx = args[1] if len(args) > 1 else kwargs["top_k_index"]
                        cap[name] = idx.to(torch.int16).cpu().numpy()
                return f

            hs = [m.register_forward_pre_hook(hook(n), with_kwargs=True) for n, m in exps]
            prompts = chat_ids(tok)
            seqs = {"bench": arms.build_prefill_ids(tok, SEQ_LEN)}
            for i in range(CONCATS):
                seqs[f"concat-{i}"] = concat(prompts, 4 * i, SEQ_LEN)
            for pid, ids in prompts:
                seqs[f"single-{pid}"] = ids
            routes = {}
            for sname, ids in seqs.items():
                on[0] = True
                cap.clear()
                torch.cuda.synchronize()
                t = time.perf_counter()
                model(torch.tensor([ids], device="cuda"), logits_to_keep=1)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t
                on[0] = False
                routes[sname] = np.stack([cap[n] for n in names])
                print(f"routes {sname}: T {len(ids)}, {dt:.2f} s", flush=True)
            for h in hs:
                h.remove()
            np.savez_compressed(os.path.join(a.out, "routes.npz"), **routes)
            rec["sequences"] = {k: len(v) for k, v in seqs.items()}

            # ---- in situ ----
            if not a.no_insitu:
                acc, starts, prof = defaultdict(float), {}, [False]

                def pre(name):
                    def f(mod, args, kwargs):
                        if prof[0]:
                            torch.cuda.synchronize()
                            starts[name] = time.perf_counter()
                    return f

                def post(name):
                    def f(mod, args, kwargs, res):
                        if prof[0]:
                            torch.cuda.synchronize()
                            acc[(name, "experts")] += time.perf_counter() - starts[name]
                    return f

                for n, m in exps:
                    m.register_forward_pre_hook(pre(n), with_kwargs=True)
                    m.register_forward_hook(post(n), with_kwargs=True)
                    orig = m._weights

                    def timed(route, _orig=orig, _n=n):
                        if not prof[0]:
                            return _orig(route)
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        w = _orig(route)
                        torch.cuda.synchronize()
                        acc[(_n, "decode")] += time.perf_counter() - t
                        return w

                    m._weights = timed

                def fwd(ids):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    model(ids, logits_to_keep=1)
                    torch.cuda.synchronize()
                    return time.perf_counter() - t

                rows = []
                for T in (int(x) for x in a.insitu_tokens.split(",")):
                    for sname in ("bench", "concat-0"):
                        ids = torch.tensor([seqs[sname][:T]], device="cuda")
                        for rname in ("prefill", "decode"):
                            if rname == "decode" and T > a.decode_max:
                                continue
                            sx._PREFILL_MIN = 1 if rname == "prefill" else 10 ** 9
                            fwd(ids)  # warm (and Triton / MIOpen first use)
                            walls = [fwd(ids) for _ in range(a.reps)]
                            acc.clear()
                            prof[0] = True
                            pw = fwd(ids)
                            prof[0] = False
                            ex = [acc[(n, "experts")] for n in names]
                            dec = [acc[(n, "decode")] for n in names]
                            row = {"T": T, "seq": sname, "route": rname, "wall_s": round(statistics.median(walls), 4),
                                   "walls": [round(w, 4) for w in walls], "profiled_wall_s": round(pw, 4),
                                   "experts_s": round(sum(ex), 4), "decode_s": round(sum(dec), 4),
                                   "per_layer_experts_ms": [round(1e3 * v, 3) for v in ex],
                                   "per_layer_decode_ms": [round(1e3 * v, 3) for v in dec]}
                            rows.append(row)
                            print(f"insitu T {T:5d} {sname:8s} {rname:7s}: wall {row['wall_s']:.3f} s "
                                  f"(prof {pw:.3f}); experts {row['experts_s']:.3f} s, of which record decode "
                                  f"{row['decode_s']:.3f} s", flush=True)
                            json.dump({**rec, "insitu": rows}, open(os.path.join(a.out, "scope.json"), "w"), indent=1)
                sx._PREFILL_MIN = None
                rec["insitu"] = rows
        rec["load1_end"] = os.getloadavg()[0]
        rec["verdict"] = f"DONE {a.out}"
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        rec["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    with open(os.path.join(a.out, "scope.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"VERDICT: {rec['verdict']}", flush=True)
    return 0 if rec["verdict"].startswith("DONE") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
