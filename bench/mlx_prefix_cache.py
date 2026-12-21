#!/usr/bin/env python3
"""THE MLX PREFIX CACHE ON A REAL PACK (serving/engine_mlx.py's PREFIX
CACHE): three measurements over one compressed engine, each a
separate invocation (one model load, one heavy-lock hold on a shared Mac).

    PYTHONPATH=src python bench/mlx_prefix_cache.py flagoff --repo R --pack P --out a.json
    PYTHONPATH=src python bench/mlx_prefix_cache.py agree   --repo R --pack P --out b.json
    PYTHONPATH=src python bench/mlx_prefix_cache.py ttft    --repo R --pack P --out c.json [--slots 0|1]
    python bench/mlx_prefix_cache.py compare base.json new.json

The prompts are built from this tree's docs/*.md (--text-root; a fixed
list of files, so two runs over one tree see the same text), rendered by
the model's own chat template.

flagoff  the regression guard for --prefix-slots 0: a fixed set of
         greedy requests through engine.generate, served as `drinkme
         serve` serves them (speculation at its default), with every
         sampler call recorded — the pick and a digest of the logits row
         it was decided from, in call order. The process sets
         DRINKME_PREFIX_SLOTS=0, which a tree from before the prefix cache
         ignores, so the SAME script run over the old tree and the new one
         gives two files `compare` holds byte for byte (text, picks, row
         digests).
agree    warm vs cold, speculation off (its agreement is its own gates').
         Each case warms the one slot with a request, then measures another
         that reuses it — a shared system prompt with a new question, a
         turn that resends the history with the reply in it, a regenerate,
         a long user turn edited at its end:
           information: the greedy continuation through engine.generate
           (warm) against the cold loop (a fresh cache, ONE forward over the
           prompt, greedy M = 1 steps: the slots-off engine's serial loop) —
           token match and the first divergence;
           the gate: teacher-forced over the cold continuation C, the
           next-token rows at the prompt's last position and over C[:-1]
           from the warm slot (reused to the point generate() would reuse,
           the rest one forward) against the cold full forward: top-1
           agreement and KL(cold || warm) per row. Beside them, the noise:
           cold against cold (a second fresh forward), and cold against
           cold SPLIT at the warm reuse point (a fresh cache, [0, r) then
           [r, end)) — the reduction-order difference a reuse point makes
           with nothing reused.
ttft     time to the first token, cold and warm, for a repeated
         ~--prefix-tokens system prompt and a new ~--suffix-tokens user
         message per run (a new conversation over the same system prompt:
         dense Qwen3 rewinds by length, the hybrid restores the checkpoint at
         the user message), --runs each; then decode tok/s cold and warm
         over --decode-tokens, at the served speculation default and with
         DRINKME_SPEC=off. Cold = reset_prefix_cache() before each request
         (with --slots 0 there is nothing to reset).

The verdict lines are the result; the exit status is printed beside them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")

TEXT_FILES = ("method.md", "serve.md", "metal.md", "architecture.md", "pack-format.md",
              "serve-prefix-slots.md", "serve-speculation.md", "bench.md", "hardware.md",
              "cli.md", "models.md", "dev-environment.md")
QUESTIONS = ("What is the one claim this document makes about weights?",
             "Summarize the section on memory in two sentences.",
             "Which flag turns the prefix cache off?",
             "Name three things the mlx runtime does not do.",
             "What does a context checkpoint hold?",
             "Explain the fit check to a new contributor.")


def _text(root: str) -> str:
    parts = []
    for name in TEXT_FILES:
        p = os.path.join(root, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                parts.append(f.read())
    if not parts:
        raise SystemExit(f"no docs under {root}")
    return "\n\n".join(parts)


class Text:
    """The docs as token windows: window(start, n) is n tokens of the text
    from token `start`, decoded back to a string (a re-encode may differ
    by a token at the seams; the requests are rendered from the strings)."""

    def __init__(self, tok, root: str):
        self.tok = tok
        self.ids = tok.encode(_text(root))
        while len(self.ids) < 40000:
            self.ids = self.ids + self.ids

    shrink = 1  # --shrink: every window n // shrink tokens (a toy's small context)

    def window(self, start: int, n: int) -> str:
        n = max(1, n // self.shrink)
        start //= self.shrink
        return self.tok.decode(self.ids[start:start + n])


def load(args, slots: int | None):
    from drinkme.serving import engine_mlx as E

    if slots is not None:
        os.environ["DRINKME_PREFIX_SLOTS"] = str(slots)
    t0 = time.perf_counter()
    kw = {"snap": args.snap} if args.snap else {}
    eng = E.load_compressed_mlx(args.repo, None, args.pack, **kw)
    Text.shrink = args.shrink
    print(f"[bench] loaded {args.repo} in {time.perf_counter() - t0:.1f}s", flush=True)
    return E, eng


def meta(args, eng) -> dict:
    import mlx.core as mx

    shipped = None
    try:
        shipped = open(".shipped-from").read().strip()
    except OSError:
        pass
    return {"repo": args.repo, "pack": args.pack, "device": eng.device, "mlx": mx.__version__,
            "path": eng.path, "ctx": eng.ctx, "shipped_from": shipped,
            "engine_file": sys.modules[type(eng).__module__].__file__,
            "prefix_cache": (eng.prefix_cache_state() if hasattr(eng, "prefix_cache_state")
                             else "absent (a tree before the prefix cache)"),
            "spec_env": os.environ.get("DRINKME_SPEC"),
            "prefix_slots_env": os.environ.get("DRINKME_PREFIX_SLOTS")}


def sys_user(system: str, *turns: str) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    for i, t in enumerate(turns):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
    return msgs


# ---------------------------------------------------------------- flagoff --


def flagoff(args) -> int:
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    E, eng = load(args, 0)
    tx = Text(eng.tok, args.text_root)
    cases = [sys_user("", QUESTIONS[0]),
             sys_user(tx.window(0, 300), QUESTIONS[1]),
             sys_user(tx.window(1000, 2000), QUESTIONS[2]),
             sys_user(tx.window(4000, 8000), QUESTIONS[3]),
             sys_user(tx.window(0, 300), QUESTIONS[1], "It says the weights are exact.",
                      QUESTIONS[4]),
             sys_user(tx.window(12000, 2000), tx.window(20000, 200), "Noted.", QUESTIONS[5])]
    calls: list = []
    real = E.sample_next

    def rec(logits, params, rng, prev_ids=None, gen_ids=None):
        t = real(logits, params, rng, prev_ids=prev_ids, gen_ids=gen_ids)
        row = np.ascontiguousarray(np.asarray(logits, dtype=np.float32))
        calls.append((len(gen_ids or ()), int(t), hashlib.sha256(row.tobytes()).hexdigest()))
        return t

    E.sample_next = rec
    out = {"meta": meta(args, eng), "cases": []}
    for i, msgs in enumerate(cases):
        calls.clear()
        t0 = time.perf_counter()
        res = complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0,
                                                                 max_tokens=args.tokens)))
        out["cases"].append({"i": i, "prompt_tokens": res.prompt_tokens,
                             "completion_tokens": res.completion_tokens,
                             "cached_tokens": res.cached_tokens, "finish": res.finish_reason,
                             "text": res.text, "calls": list(calls),
                             "seconds": round(time.perf_counter() - t0, 2)})
        print(f"[bench] flagoff case {i}: {res.prompt_tokens} prompt tokens, "
              f"{res.completion_tokens} generated, cached {res.cached_tokens}, "
              f"{len(calls)} sampler calls", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[bench] wrote {args.out}")
    return 0


def compare(a_path: str, b_path: str) -> int:
    a, b = json.load(open(a_path)), json.load(open(b_path))
    bad = 0
    for ca, cb in zip(a["cases"], b["cases"]):
        same = {k: ca[k] == cb[k] for k in ("text", "calls", "prompt_tokens",
                                            "completion_tokens", "finish")}
        ok = all(same.values()) and cb["cached_tokens"] == 0
        bad += not ok
        print(f"case {ca['i']}: {'IDENTICAL' if ok else 'DIFFERENT ' + str(same)} "
              f"({ca['prompt_tokens']} prompt tokens, {ca['completion_tokens']} generated, "
              f"{len(ca['calls'])} sampler calls)")
    n = len(a["cases"])
    if len(b["cases"]) != n:
        bad += 1
    print(f"VERDICT: {'PASS' if not bad else 'FAIL'} — {n - bad}/{n} cases byte-identical "
          f"(text, every pick, every logits row's sha256) [exit {0 if not bad else 1}]")
    return 0 if not bad else 1


# ------------------------------------------------------------------ agree --


def _kl_top1(cold: np.ndarray, warm: np.ndarray):
    """Per row: KL(softmax(cold) || softmax(warm)) in float64, and whether
    the argmaxes agree."""
    c = cold.astype(np.float64)
    w = warm.astype(np.float64)
    lc = c - c.max(axis=1, keepdims=True)
    lc -= np.log(np.exp(lc).sum(axis=1, keepdims=True))
    lw = w - w.max(axis=1, keepdims=True)
    lw -= np.log(np.exp(lw).sum(axis=1, keepdims=True))
    kl = (np.exp(lc) * (lc - lw)).sum(axis=1)
    return np.maximum(kl, 0.0), cold.argmax(axis=1) == warm.argmax(axis=1)


def ctx_positions(eng, msgs, ids):
    """Where the engine's prefill of `msgs` ended a span (ctx_checkpoints.positions)."""
    from drinkme.serving import ctx_checkpoints
    from drinkme.serving.engine import GenerationRequest, SampleParams

    req = GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=1))
    return ctx_checkpoints.positions(len(ids), 0, user=eng._last_user_start(req, ids))


def agree(args) -> int:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    os.environ["DRINKME_SPEC"] = "off"
    E, eng = load(args, 1)
    eng._spec_plan = None
    model, tok = eng.model, eng.tok
    tx = Text(tok, args.text_root)
    L = args.tokens
    eos = set(eng.eos_ids)

    def rows_from(cache, seq, start, first, last):
        h = E.forward_hidden(model, mx.array([seq[start:]], dtype=mx.int32), cache)
        lg = E._head(model, h[:, first - start:last - start, :])[0].astype(mx.float32)
        mx.eval(lg)
        out = np.array(lg)
        del h, lg
        return out

    def cold_rows(seq, first, last, split=None):
        cache = make_prompt_cache(model)
        start = 0
        if split:
            E.forward_hidden(model, mx.array([seq[:split]], dtype=mx.int32), cache)
            mx.eval([c.state for c in cache])
            start = split
        out = rows_from(cache, seq, start, first, last)
        del cache
        mx.clear_cache()
        return out

    def cold_greedy(ids):
        """The slots-off serial loop: one forward, greedy M = 1 steps; its
        picks and the rows it decided from."""
        cache = make_prompt_cache(model)
        row = np.array(E.last_row_logits(model, ids, cache))
        picks, rows = [], []
        for _ in range(L):
            rows.append(row)
            t = int(np.argmax(row))
            picks.append(t)
            if t in eos or len(picks) == L:
                break
            row = E.last_row_logits(model, [t], cache)
            mx.eval(row)
            row = np.array(row)
        del cache
        mx.clear_cache()
        return picks, np.stack(rows)

    def rebuilt(warm_ids, warm_stops, gen, r):
        """The warm slot at r recomputed on a fresh cache with none of the
        prefix cache's code: the warm-up's prefill in its spans (to the span
        ending at r, its GatedDeltaNet states kept there), its generated
        tokens one M = 1 step each up to r, the full layers cut to r."""
        cache = make_prompt_cache(model)
        nw, a, snap = len(warm_ids), 0, None
        for b in sorted({p for p in warm_stops if 0 < p < nw} | {nw}):
            E.forward_hidden(model, mx.array([warm_ids[a:b]], dtype=mx.int32), cache)
            mx.eval([c.state for c in cache])
            if b == r:
                snap = {i: list(c.cache) for i, c in enumerate(cache) if hasattr(c, "cache")}
            a = b
            if b >= r:
                break
        for t in gen[:max(0, r - nw)]:
            mx.eval(E.last_row_logits(model, [t], cache))
        for i, c in enumerate(cache):
            if hasattr(c, "trim") and hasattr(c, "offset"):
                c.trim(c.offset - r)
            elif snap is not None:
                c.cache = list(snap[i])
        return cache

    def ask(msgs, n):
        got = []
        real = E.sample_next

        def rec(logits, params, rng, prev_ids=None, gen_ids=None):
            t = real(logits, params, rng, prev_ids=prev_ids, gen_ids=gen_ids)
            got.append(int(t))
            return t

        E.sample_next = rec
        try:
            res = complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0,
                                                                     max_tokens=n)))
        finally:
            E.sample_next = real
        return res, got

    # the longest system prompt leaves a 200-token user turn and the
    # continuation inside the default 8192-token window
    S = {"s300": tx.window(0, 300), "s2k": tx.window(2000, 2000), "s8k": tx.window(6000, 7700)}
    U = [tx.window(16000 + 400 * i, 200) for i in range(4)]
    cases = []
    for k, (name, s) in enumerate(S.items()):
        cases.append((f"system {name}, new question", sys_user(s, QUESTIONS[0]),
                      sys_user(s, QUESTIONS[1 + k])))
        cases.append((f"system {name}, new 200-token user turn", sys_user(s, U[0]),
                      sys_user(s, U[1 + k])))
        cases.append((f"system {name}, the next turn", sys_user(s, QUESTIONS[2]), "TURN"))
        cases.append((f"system {name}, regenerate", sys_user(s, QUESTIONS[3]),
                      sys_user(s, QUESTIONS[3])))
        cases.append((f"system {name}, a third turn",
                      sys_user(s, QUESTIONS[4], "Context checkpoints.", QUESTIONS[5]), "TURN"))
    for n in (50, 500, 1000, 2000, 4000):
        body = tx.window(24000, n)
        cases.append((f"user {n} tokens, edited ending",
                      sys_user("", body + "\n\n" + QUESTIONS[0]),
                      sys_user("", body + "\n\n" + QUESTIONS[2])))
    out = {"meta": meta(args, eng), "L": L, "cases": []}
    for name, warmup, measured in cases:
        eng.reset_prefix_cache()
        r0, _ = ask(warmup, args.warmup_tokens)
        if measured == "TURN":
            measured = warmup + [{"role": "assistant", "content": r0.text},
                                 {"role": "user", "content": QUESTIONS[1]}]
        ids = eng.tokenize(messages=measured)
        n = len(ids)
        if n + L > eng.ctx:
            raise SystemExit(f"case {name!r}: {n} prompt tokens + {L} do not fit ctx {eng.ctx}")
        held = list(eng._slots[0].ids)
        warm_ids = eng.tokenize(messages=warmup)
        warm_stops = (ctx_positions(eng, warmup, warm_ids) if eng._ckpt_take else ())
        # information: warm greedy through the engine, cold greedy loop
        warm_res, warm_picks = ask(measured, L)
        cold_picks, cold_greedy_rows = cold_greedy(ids)
        m = min(len(warm_picks), len(cold_picks))
        div = next((i for i in range(m) if warm_picks[i] != cold_picks[i]), None)
        # the gate: teacher-forced over the cold continuation
        cont = cold_picks[:L]
        seq = ids + cont[:-1]
        first, last = n - 1, n - 1 + len(cont)
        eng.reset_prefix_cache()
        ask(warmup, args.warmup_tokens)  # the same slot state again
        assert eng._slots[0].ids == held, "the warm-up is not deterministic"
        # generate()'s own ask: the prompt plus max_tokens clipped to the window
        slot, r, _ck, _hk, _w = eng._take_slot(ids, n, n + min(L, eng.ctx - n))
        warm = rows_from(slot.cache, seq, r, first, last)
        eng.reset_prefix_cache()
        mx.clear_cache()
        cold = cold_rows(seq, first, last)
        cold2 = cold_rows(seq, first, last)
        split = cold_rows(seq, first, last, split=r) if r else cold
        cache = rebuilt(warm_ids, warm_stops, held[len(warm_ids):], r) if r else None
        stepped = rows_from(cache, seq, r, first, last) if r else cold
        del cache
        mx.clear_cache()
        kl, top1 = _kl_top1(cold, warm)
        kl2, top2 = _kl_top1(cold, cold2)
        kls, tops = _kl_top1(cold, split)
        # the serial loop's own rows against the teacher-forced prefill of
        # its tokens: the decode-written KV every engine's generation carries
        kld, topd = _kl_top1(cold[:len(cold_greedy_rows)], cold_greedy_rows)
        same = bool(np.array_equal(warm.view(np.uint32), stepped.view(np.uint32)))
        rec = {"name": name, "prompt_tokens": n, "warmup_held": len(held),
               "cached_tokens": warm_res.cached_tokens, "reuse_point": r,
               "greedy": {"warm": warm_picks, "cold": cold_picks, "compared": m,
                          "first_divergence": div,
                          "match_rate": (sum(a == b for a, b in zip(warm_picks, cold_picks)) / m
                                         if m else None)},
               "tf": {"rows": len(cont), "top1_warm": float(top1.mean()),
                      "kl_warm_mean": float(kl.mean()), "kl_warm_max": float(kl.max()),
                      "top1_cold2": float(top2.mean()), "kl_cold2_mean": float(kl2.mean()),
                      "kl_cold2_max": float(kl2.max()),
                      "top1_split": float(tops.mean()), "kl_split_mean": float(kls.mean()),
                      "kl_split_max": float(kls.max()),
                      "top1_decode": float(topd.mean()), "kl_decode_mean": float(kld.mean()),
                      "kl_decode_max": float(kld.max()),
                      "warm_is_rebuilt_bitwise": same,
                      "decode_written_reused": max(0, r - len(warm_ids)),
                      "top1_misses_warm": [int(i) for i in np.nonzero(~top1)[0]]}}
        out["cases"].append(rec)
        print(f"[bench] {name}: {n} tokens, reuse {r} (cached {warm_res.cached_tokens}); "
              f"greedy {('identical' if div is None else f'diverges at {div}')} over {m}; "
              f"tf top1 {top1.mean():.3f} KL mean {kl.mean():.2e} max {kl.max():.2e} | "
              f"cold2 KL {kl2.max():.2e} | split KL mean {kls.mean():.2e} max {kls.max():.2e} | "
              f"decode KL mean {kld.mean():.2e} max {kld.max():.2e} | "
              f"warm == rebuilt: {same}", flush=True)
        del warm, cold, cold2, split, stepped
        mx.clear_cache()
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    rows = sum(c["tf"]["rows"] for c in out["cases"])
    top1 = sum(c["tf"]["top1_warm"] * c["tf"]["rows"] for c in out["cases"]) / rows
    # THE GATE. cold-vs-cold is the run-to-run noise; where it is 0 (Metal is
    # deterministic) the bound comes from the reduction-order noise serving
    # already carries: the largest per-prompt mean KL between the slots-off
    # serial loop's own rows (decode-written KV) and a teacher-forced prefill
    # of the same tokens — what a reused decode-written row injects
    bound = max([c["tf"]["kl_decode_mean"] for c in out["cases"]]
                + [c["tf"]["kl_cold2_mean"] for c in out["cases"]])
    over = [c["name"] for c in out["cases"] if c["tf"]["kl_warm_mean"] > bound]
    rebuilt_ok = all(c["tf"]["warm_is_rebuilt_bitwise"] for c in out["cases"])
    ok = top1 >= 0.99 and not over
    out["gate"] = {"top1": top1, "rows": rows, "kl_bound": bound, "over_bound": over,
                   "warm_is_rebuilt_bitwise_everywhere": rebuilt_ok, "pass": ok}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[bench] VERDICT: {'PASS' if ok else 'FAIL'} — teacher-forced top-1 {top1:.4f} over "
          f"{rows} rows (gate 0.99); per-prompt mean KL bound {bound:.2e} (the largest "
          f"decode-vs-prefill noise of the run), {len(over)} prompt(s) over it {over}; "
          f"warm state == independent rebuild bit for bit in every case: {rebuilt_ok}; "
          f"wrote {args.out}")
    return 0


# ------------------------------------------------------------------- ttft --


def ttft(args) -> int:
    import mlx.core as mx

    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    E, eng = load(args, args.slots)
    tx = Text(eng.tok, args.text_root)
    system = tx.window(6000, args.prefix_tokens)
    # a new user message per request: 200-token windows the system prompt does not hold
    nxt = (tx.window(16000 + 300 * i, args.suffix_tokens) for i in range(10 ** 6))

    def req(n, spec):
        os.environ["DRINKME_SPEC"] = spec
        eng._spec_plan = None
        msgs = sys_user(system, next(nxt))
        first = []

        def on_delta(_d):
            if not first:
                first.append(time.perf_counter())
            return True

        mx.synchronize()
        t0 = time.perf_counter()
        res = complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n)),
                       on_delta)
        mx.synchronize()
        end = time.perf_counter()
        t1 = first[0] if first else end
        if res.completion_tokens < min(n, 2) or res.prompt_tokens + n > eng.ctx:
            raise SystemExit(f"a {res.prompt_tokens}-token prompt and {n} new tokens do not fit "
                             f"ctx {eng.ctx} (generated {res.completion_tokens})")
        dec = ((res.completion_tokens - 1) / (end - t1)
               if res.completion_tokens > 1 and end > t1 else None)
        return {"ttft_s": round(t1 - t0, 4), "total_s": round(end - t0, 3),
                "prompt_tokens": res.prompt_tokens, "cached_tokens": res.cached_tokens,
                "tokens": res.completion_tokens,
                "decode_tok_s": None if dec is None else round(dec, 2),
                "spec": (eng.last_spec_stats or {}).get("mode", "off")}

    def reset():
        if hasattr(eng, "reset_prefix_cache"):
            eng.reset_prefix_cache()
        mx.clear_cache()

    spec0 = os.environ.get("DRINKME_SPEC", "")
    served = spec0 or "auto"
    # kernels and allocator warmed, as serve's warmup does
    complete(eng, GenerationRequest([{"role": "user", "content": "hi"}],
                                    SampleParams(temperature=0.0, max_tokens=8)))
    out = {"meta": meta(args, eng), "runs": args.runs, "cold": [], "warm": [],
           "decode": {}}
    for _ in range(args.runs):
        reset()
        out["cold"].append(req(args.ttft_tokens, served))
        print(f"[bench] cold {out['cold'][-1]}", flush=True)
    reset()
    out["prime"] = req(args.ttft_tokens, served)
    for _ in range(args.runs):
        out["warm"].append(req(args.ttft_tokens, served))
        print(f"[bench] warm {out['warm'][-1]}", flush=True)
    for spec in (served, "off"):
        cold, warm = [], []
        for _ in range(args.decode_runs):
            reset()
            cold.append(req(args.decode_tokens, spec))
        reset()
        req(args.ttft_tokens, spec)  # the slot primed with the system prompt
        for _ in range(args.decode_runs):
            warm.append(req(args.decode_tokens, spec))
        out["decode"][spec] = {"cold": cold, "warm": warm}
        print(f"[bench] decode spec={spec}: cold {[r['decode_tok_s'] for r in cold]} "
              f"warm {[r['decode_tok_s'] for r in warm]}", flush=True)
    os.environ["DRINKME_SPEC"] = spec0
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    med = lambda xs: float(np.median(xs))  # noqa: E731
    c = [r["ttft_s"] for r in out["cold"]]
    w = [r["ttft_s"] for r in out["warm"]]
    print(f"[bench] TTFT cold median {med(c):.3f}s {c}; warm median {med(w):.3f}s {w}; "
          f"x{med(c) / med(w):.1f}; wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("flagoff", "agree", "ttft"):
        p = sub.add_parser(mode)
        p.add_argument("--repo", required=True)
        p.add_argument("--pack", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--text-root", default="docs")
        p.add_argument("--snap", default=None, help="the checkpoint dir (a toy's)")
        p.add_argument("--shrink", type=int, default=1,
                       help="divide every prompt window by this (a toy's context)")
        if mode == "flagoff":
            p.add_argument("--tokens", type=int, default=64)
        if mode == "agree":
            p.add_argument("--tokens", type=int, default=64)
            p.add_argument("--warmup-tokens", type=int, default=48)
        if mode == "ttft":
            p.add_argument("--slots", type=int, default=None)
            p.add_argument("--runs", type=int, default=5)
            p.add_argument("--decode-runs", type=int, default=5)
            # ~8k inside the default 8192-token window with the turn and 128 new tokens
            p.add_argument("--prefix-tokens", type=int, default=7700)
            p.add_argument("--suffix-tokens", type=int, default=200)
            p.add_argument("--ttft-tokens", type=int, default=4)
            p.add_argument("--decode-tokens", type=int, default=128)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    args = ap.parse_args()
    if args.mode == "compare":
        return compare(args.base, args.new)
    return {"flagoff": flagoff, "agree": agree, "ttft": ttft}[args.mode](args)


if __name__ == "__main__":
    rc = main()
    print(f"[bench] exit {rc}")
    sys.exit(rc)
