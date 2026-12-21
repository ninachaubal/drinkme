"""What one ~100k-token prompt costs to turn into ids, cold, on one thread,
through each engine of serving/tokenizer_engine.py: the HF tokenizer object
and toks, loaded as the engine loads it (tokenizer_engine.toks_for).

Two shapes per tokenizer directory: the raw prompt (encode with special
tokens, as /tokenize's `prompt` and the bench arms encode) and the same text
as a chat (template.render_prompt: alternating user and assistant turns of
9,000 characters behind one system turn), the template rendered by
transformers either way. The text: this tree's docs/**/*.md, src/**/*.py,
tests/*.py and bench/*.py in sorted order, cut where the HF tokenizer counts
--tokens. Each timing builds a fresh tokenizer first (cold: no cache of an
earlier encode) and times the encode or the render alone, --reps times; the
median is reported, with the load beside it, and whether both engines gave
the same ids.

  taskset -c 2 python bench/tokenizer_engine_speed.py --dir <tokenizer dir> [--dir ...] \\
      --out receipt.json

It pins tokenizers' and toks' pools to one thread itself; taskset pins the
process. CPU only, offline; reads tokenizer files, never weights.
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def source_text() -> str:
    files = sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True)
                   + glob.glob(os.path.join(ROOT, "src", "**", "*.py"), recursive=True)
                   + glob.glob(os.path.join(ROOT, "tests", "*.py"))
                   + glob.glob(os.path.join(ROOT, "bench", "*.py")))
    out = []
    for p in files:
        with open(p, encoding="utf-8", errors="replace") as f:
            out.append(f.read())
    return "\n\n".join(out)


def cut(tok, text: str, tokens: int) -> str:
    """The prefix of `text` the HF tokenizer counts as about `tokens` ids."""
    lo, hi = 0, len(text)
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if len(tok.encode(text[:mid], add_special_tokens=False)) < tokens:
            lo = mid
        else:
            hi = mid
    return text[:hi]


def as_chat(text: str) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a careful assistant."}]
    for i in range(0, len(text), 9000):
        msgs.append({"role": "user" if (len(msgs) - 1) % 2 == 0 else "assistant",
                     "content": text[i:i + 9000]})
    if msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "And then?"})
    return msgs


def one(d: str, text: str, target: int, reps: int) -> dict:
    from transformers import AutoTokenizer

    from drinkme.serving import template, tokenizer_engine

    probe = AutoTokenizer.from_pretrained(d)
    prompt = cut(probe, text, target)
    msgs = as_chat(prompt)
    res: dict = {"dir": d, "chars": len(prompt), "messages": len(msgs)}
    ids: dict = {}
    for engine in ("hf", "toks"):
        why = tokenizer_engine.toks_for(probe, d)[1] if engine == "toks" else None
        if why is not None:
            res[engine] = {"notRun": why}
            continue
        loads, raws, chats = [], [], []
        for _ in range(reps):
            for shape, sink in (("raw", raws), ("chat", chats)):
                t0 = time.perf_counter()
                tok = AutoTokenizer.from_pretrained(d)
                enc = (tokenizer_engine.ToksEncoder(tokenizer_engine.toks_for(tok, d)[0], tok,
                                                    tokenizer_engine.toks_version())
                       if engine == "toks" else tokenizer_engine.HFEncoder(tok))
                setattr(tok, tokenizer_engine.ATTR, enc)
                t1 = time.perf_counter()
                out = enc.encode(prompt) if shape == "raw" else template.render_prompt(tok, msgs).ids
                sink.append(time.perf_counter() - t1)
                if shape == "raw":
                    loads.append(t1 - t0)
                ids[engine, shape] = out
        res[engine] = {"raw_tokens": len(ids[engine, "raw"]), "chat_tokens": len(ids[engine, "chat"]),
                       "raw_ms_median": round(statistics.median(raws) * 1e3, 2),
                       "chat_ms_median": round(statistics.median(chats) * 1e3, 2),
                       "raw_ms": [round(x * 1e3, 2) for x in raws],
                       "chat_ms": [round(x * 1e3, 2) for x in chats],
                       "load_s_median": round(statistics.median(loads), 3)}
        print(f"{os.path.basename(d.rstrip('/'))} {engine}: {json.dumps(res[engine])}", flush=True)
    if ("toks", "raw") in ids:
        res["raw_equal"] = ids["hf", "raw"] == ids["toks", "raw"]
        res["chat_equal"] = ids["hf", "chat"] == ids["toks", "chat"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", action="append", required=True, help="a tokenizer directory")
    ap.add_argument("--tokens", type=int, default=100_000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    text = source_text()
    res = {"cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "tokenizers": [one(d, text, a.tokens, a.reps) for d in a.dir]}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
