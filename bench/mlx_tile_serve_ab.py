#!/usr/bin/env python3
"""The tile route through the MLX engine on a real model: speculation speed
and semantic agreement, the tile route against the routes before it. Needs
Metal and a compressed pack whose model has an MTP head (Qwen3.5-9B). Loads
the model once; both arms run in that process over the same resident weights,
by setting every RadixLinear's tile route (the flag DRINKME_MLX_TILE resolves
at construction) on or off. Off is e6ed94f's routes, kernel for kernel
(tests/test_metal_tile.py pins it; bench/mlx_route_identity.py checks it
against an e6ed94f tree).

    PYTHONPATH=src python bench/mlx_tile_serve_ab.py mtp --repo Qwen/Qwen3.5-9B --pack <pack> \\
        [--depths 2] [--reps 3] --json out.json
    PYTHONPATH=src python bench/mlx_tile_serve_ab.py agree --repo Qwen/Qwen3.5-9B --pack <pack> \\
        [--tokens 48] --json out.json

mtp    DRINKME_SPEC=mtp at each --depths (DRINKME_MTP_DEPTH; 2 is the
       engine's default, a 3-row verify), thinking off, the bench's
       speculation prompts (spec_pass.BENCH_PROMPTS, 256 greedy tokens), timed
       by the bench's own speculation timer (arms_mlx._spec_rep: decode tok/s
       after the first token, prefill excluded): per prompt one untimed rep per
       arm, then --reps timed reps per arm, the arms alternating (off-on,
       on-off, ...). Plain decode (speculation off) once per arm too, which
       the tile route must leave alone (one row is the GEMV's either way).
       Records whether the two arms' greedy texts are the same.

agree  20 fixed prompts, thinking off. For each, the pre-change engine's own
       greedy continuation (--tokens tokens, one row at a time) is the teacher;
       then the continuation's next-token distributions are taken under:

         serial   off, one row per forward (the M = 1 GEMV): the decode path
         full     off, the whole sequence in one forward (the dense arm; the
                  head over the continuation's rows only): the prefill path
         off_k    off, the continuation fed k rows per forward inside
                  engine_mlx.multi_column() (the verify's scope): k = 3 is
                  the multi-column GEMV (each row the M = 1 kernel's bits),
                  k = 16 / 32 the dense arm
         on_k     the same with the tile route on: the tile kernel

       and compared pairwise: top-1 agreement and KL(p || q) (nats) per row.
       The NOISE FLOOR is serial vs full — the decode and prefill paths the
       pre-change engine already serves the same tokens through; the change
       is on_k vs off_k. off_3 == serial bitwise is checked (the multi-column
       claim) and recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
import mlx.core as mx  # noqa: E402

AGREE_PROMPTS = [
    "Explain how a hash map handles collisions, with a short example in Python.",
    "Summarise the causes of the French Revolution in five bullet points.",
    "Write a haiku about debugging at 3 a.m., then explain its imagery.",
    "What is the difference between TCP and UDP? Give two use cases for each.",
    "Translate into French: 'The library opens at nine, but the reading room stays closed until noon.'",
    "A train leaves at 14:05 and arrives at 17:50. How long is the journey? Show your working.",
    "Write a SQL query that returns the three customers with the highest total order value.",
    "Describe the water cycle to a ten-year-old.",
    "Refactor this into a list comprehension: result = []\nfor x in range(20):\n    if x % 3 == 0:\n        result.append(x * x)",
    "Give me a packing list for a three-day hiking trip in the rain.",
    "What does the `git rebase --onto` command do? Show an example.",
    "Compose a polite email declining a meeting invitation and proposing another time.",
    "List the planets of the solar system with one distinctive fact about each.",
    "Explain gradient descent and why the learning rate matters.",
    "Write a bash one-liner that counts the lines of every .py file under the current directory.",
    "Why do onions make people cry? Explain the chemistry.",
    "Draft a short product description for a stainless-steel water bottle.",
]


def _load(a):
    from drinkme import spec_pass
    from drinkme.serving.engine_mlx import load_compressed_mlx

    with spec_pass.spec_mode(spec_pass.MODE):
        eng = load_compressed_mlx(a.repo, a.revision, a.pack, ctx=a.ctx, path="fused")
    return eng


def _radix_linears(eng):
    from drinkme.serving.engine_mlx import RadixLinear

    mods = [m for _, m in eng.model.named_modules() if isinstance(m, RadixLinear)]
    if eng.mtp_head is not None:
        mods += [m for _, m in eng.mtp_head.named_modules() if isinstance(m, RadixLinear)]
    return mods


def _set_tile(mods, on: bool):
    for m in mods:
        m._tile = on


def _header(eng, mods, a) -> dict:
    from drinkme.metal import tile_radix

    dev = mx.device_info()
    return {"device": dev.get("device_name"), "architecture": dev.get("architecture"), "mlx": mx.__version__,
            "repo": a.repo, "pack": a.pack, "ctx": eng.ctx, "backend": tile_radix.mma_kind(),
            "radix_linears": len(mods), "tile_route_default": bool(mods and mods[0]._tile)}


def run_mtp(a) -> dict:
    from drinkme import arms_mlx, spec_pass
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    eng = _load(a)
    mods = _radix_linears(eng)
    rec = _header(eng, mods, a)
    rec.update({"reps": a.reps, "tokens": spec_pass.TOKENS, "depths": {}, "plain": {}})
    kwargs = eng.template_kwargs
    eng.template_kwargs = {**(kwargs or {}), "enable_thinking": False}
    arms = (("off", False), ("on", True))

    def text_of(text, n):
        req = GenerationRequest([{"role": "user", "content": text}], SampleParams(temperature=0.0, max_tokens=n))
        return complete(eng, req, lambda _t: True).text

    # plain decode: speculation off, one rep per arm per prompt (the tile route must not touch it)
    with spec_pass.spec_mode("off"):
        eng._spec_plan = None
        for name, key in spec_pass.BENCH_PROMPTS.items():
            row = {}
            for arm, on in arms:
                _set_tile(mods, on)
                req = GenerationRequest([{"role": "user", "content": spec_pass.PROMPTS[key]}],
                                        SampleParams(temperature=0.0, max_tokens=128))
                first = None

                def on_delta(_t):
                    nonlocal first
                    if first is None:
                        first = time.perf_counter()
                    return True
                mx.synchronize()
                r = complete(eng, req, on_delta)
                mx.synchronize()
                row[arm] = {"tok_s": round((r.completion_tokens - 1) / (time.perf_counter() - first), 2),
                            "text": r.text}
            row["same_text"] = row["off"].pop("text") == row["on"].pop("text")
            rec["plain"][name] = row
            print(f"plain {name}: off {row['off']['tok_s']} on {row['on']['tok_s']} tok/s, same text {row['same_text']}",
                  flush=True)
    for depth in a.depths:
        os.environ["DRINKME_MTP_DEPTH"] = str(depth)
        drec = {}
        with spec_pass.spec_mode(spec_pass.MODE):
            eng._spec_plan = None
            plan = eng.spec_plan()
            assert plan.mode == spec_pass.MODE and plan.depth == depth, (plan.mode, plan.depth)
            for name, key in spec_pass.BENCH_PROMPTS.items():
                text = spec_pass.PROMPTS[key]
                samples = {arm: [] for arm, _ in arms}
                acc = {arm: [0, 0] for arm, _ in arms}
                texts = {}
                for arm, on in arms:                      # untimed: kernels built, first touch
                    _set_tile(mods, on)
                    arms_mlx._spec_rep(eng, text, spec_pass.TOKENS)
                    texts[arm] = text_of(text, spec_pass.TOKENS)
                for rep in range(a.reps):
                    order = arms if rep % 2 == 0 else arms[::-1]
                    for arm, on in order:
                        _set_tile(mods, on)
                        r = arms_mlx._spec_rep(eng, text, spec_pass.TOKENS)
                        samples[arm].append(r["tok_s"])
                        acc[arm][0] += r["accepted"]
                        acc[arm][1] += r["cycles"]
                med = {arm: float(np.median(v)) for arm, v in samples.items()}
                drec[name] = {"samples": samples, "median": med, "x_on_over_off": round(med["on"] / med["off"], 4),
                              "accepted_per_step": {arm: round(v[0] / v[1], 3) if v[1] else 0.0 for arm, v in acc.items()},
                              "same_text": texts["off"] == texts["on"]}
                print(f"depth {depth} {name}: off {samples['off']} on {samples['on']} tok/s -> x{drec[name]['x_on_over_off']}"
                      f"  accepted/step {drec[name]['accepted_per_step']}  same text {drec[name]['same_text']}", flush=True)
        rec["depths"][depth] = drec
    eng.template_kwargs = kwargs
    os.environ.pop("DRINKME_MTP_DEPTH", None)
    _set_tile(mods, rec["tile_route_default"])
    return rec


def _logprobs(rows: mx.array) -> np.ndarray:
    lp = rows.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    mx.eval(lp)
    return np.array(lp)


def _compare(p: np.ndarray, q: np.ndarray) -> dict:
    """Rows of log-probs: top-1 agreement, KL(p || q) per row (nats), bitwise rows."""
    kl = np.sum(np.exp(p) * (p - q), axis=-1, dtype=np.float64)
    return {"top1": float(np.mean(p.argmax(-1) == q.argmax(-1))), "kl_mean": float(kl.mean()),
            "kl_max": float(kl.max()), "rows_bitwise": float(np.mean(np.all(p == q, axis=-1))),
            "rows": int(p.shape[0])}


def run_agree(a) -> dict:
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme import spec_pass
    from drinkme.serving import engine_mlx as E
    from drinkme.serving.engine import GenerationRequest, SampleParams

    eng = _load(a)
    mods = _radix_linears(eng)
    rec = _header(eng, mods, a)
    model = eng.model
    prompts = [spec_pass.PROMPTS[k] for k in spec_pass.BENCH_PROMPTS.values()] + AGREE_PROMPTS
    rec.update({"tokens": a.tokens, "prompts": len(prompts), "per_prompt": [], "chunks": a.chunks})
    kwargs = eng.template_kwargs
    eng.template_kwargs = {**(kwargs or {}), "enable_thinking": False}

    def fwd(ids, cache, rows=None):
        """The rows' next-token logits ([T, V]) of a forward over `ids`: the
        backbone, then the head only over `rows` (a slice; default all) — the
        engine's own shape (last_row_logits heads the last row only), so a long
        prompt never sends a [T, vocab] head through the dense arm."""
        h = E.forward_hidden(model, mx.array([ids], dtype=mx.int32), cache)
        return E._head(model, h[:, rows if rows is not None else slice(None), :])[0]

    pairs = {"floor_serial_vs_full": ("serial", "full")}
    for k in a.chunks:
        pairs[f"tile_on{k}_vs_off{k}"] = (f"off{k}", f"on{k}")
    if 3 in a.chunks:
        pairs["off3_vs_serial"] = ("serial", "off3")
    agg = {k: [] for k in pairs}
    t0 = time.time()
    for pi, text in enumerate(prompts):
        ids = eng._render(GenerationRequest([{"role": "user", "content": text}],
                                            SampleParams(temperature=0.0))).ids
        _set_tile(mods, False)
        # the teacher: the pre-change engine's own greedy continuation, one row at a time
        cache = make_prompt_cache(model)
        rows = [fwd(ids, cache, slice(-1, None))]
        cont = []
        for _ in range(a.tokens):
            cont.append(int(mx.argmax(rows[-1][-1]).item()))
            rows.append(fwd([cont[-1]], cache)[-1:])
        dists = {"serial": _logprobs(mx.concatenate(rows[:-1], axis=0))}   # rows predicting cont[0..T-1]
        full = fwd(ids + cont, make_prompt_cache(model), slice(len(ids) - 1, len(ids) - 1 + a.tokens))
        dists["full"] = _logprobs(full)
        for on in (False, True):
            _set_tile(mods, on)
            for k in a.chunks:
                cache = make_prompt_cache(model)
                got = [fwd(ids, cache, slice(-1, None))]     # the prompt as served (its own route)
                with E.multi_column():
                    for j in range(0, a.tokens - 1, k):
                        got.append(fwd(cont[j:j + k], cache))
                dists[f"{'on' if on else 'off'}{k}"] = _logprobs(mx.concatenate(got, axis=0)[:a.tokens])
        _set_tile(mods, False)
        row = {"prompt_tokens": len(ids), "pairs": {}}
        for name, (x, y) in pairs.items():
            c = _compare(dists[x], dists[y])
            row["pairs"][name] = c
            agg[name].append(c)
        rec["per_prompt"].append(row)
        print(f"[{pi + 1}/{len(prompts)}] {len(ids)}-token prompt  " + "  ".join(
            f"{n}: top1 {c['top1']:.3f} kl {c['kl_mean']:.2e}" for n, c in row["pairs"].items()) +
            f"  ({time.time() - t0:.0f} s)", flush=True)
    rec["summary"] = {}
    for name, cs in agg.items():
        n = sum(c["rows"] for c in cs)
        rec["summary"][name] = {
            "rows": n, "top1": round(sum(c["top1"] * c["rows"] for c in cs) / n, 5),
            "kl_mean": sum(c["kl_mean"] * c["rows"] for c in cs) / n,
            "kl_max": max(c["kl_max"] for c in cs),
            "rows_bitwise": round(sum(c["rows_bitwise"] * c["rows"] for c in cs) / n, 5)}
        s = rec["summary"][name]
        print(f"SUMMARY {name}: {n} rows, top-1 {s['top1']:.4f}, mean KL {s['kl_mean']:.3e} nats, "
              f"max KL {s['kl_max']:.3e}, bitwise rows {s['rows_bitwise']:.4f}", flush=True)
    eng.template_kwargs = kwargs
    _set_tile(mods, rec["tile_route_default"])
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("mtp", "agree"))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--json", default=None)
    ap.add_argument("--depths", default="2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--chunks", default="3,16,32")
    ap.add_argument("--cache-limit-gb", type=float, default=2.0,
                    help="mx.set_cache_limit: MLX's freed-buffer cache (it counts in the process footprint)")
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("MLX_TILE_SERVE_AB FAIL: no Metal")
        return 2
    mx.set_cache_limit(int(a.cache_limit_gb * 2 ** 30))
    a.depths = [int(v) for v in a.depths.split(",")]
    a.chunks = [int(v) for v in a.chunks.split(",")]
    t0 = time.time()
    rec = run_mtp(a) if a.what == "mtp" else run_agree(a)
    rec["seconds"] = round(time.time() - t0, 1)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"MLX_TILE_SERVE_AB {a.what} DONE ({rec['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
