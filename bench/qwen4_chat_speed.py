"""What one long Qwen4-35B-A3B request costs to render into ids, cold, on one
thread: today's path (the compat tokenizer's Jinja template, the string
tokenized whole by HF tokenizers) against the model's chat encoder
(serving/qwen4_chat.py) over HF tokenizers and over toks.

The request: distinct chunks of a source tree's docs and code as alternating
user and assistant turns behind one system turn, until 400,000 characters
(the first 9,000 characters of each file, files in sorted order: docs/**/*.md,
src/**/*.py, tests/*.py, bench/*.py). Each timing builds a fresh tokenizer
first (cold: no cache of an earlier encode) and times the render alone, three
times; the median is reported, and the load beside it. The encoder's own
Python cost is measured apart: building the segments with no tokenizing,
per message.

  python bench/qwen4_chat_speed.py --snapshot <Qwen4-35B-A3B snapshot dir> \\
      --text-root <a source tree> --out receipt.json

Run it with one thread visible (taskset -c N); it pins tokenizers' and
toks' pools to one thread itself. CPU only, offline.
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


def request(root: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(root, "docs", "**", "*.md"), recursive=True)
                   + glob.glob(os.path.join(root, "src", "**", "*.py"), recursive=True)
                   + glob.glob(os.path.join(root, "tests", "*.py"))
                   + glob.glob(os.path.join(root, "bench", "*.py")))
    msgs, total = [{"role": "system", "content": "You are a careful assistant."}], 0
    for i, path in enumerate(files):
        if total > 400_000:
            break
        with open(path, encoding="utf-8", errors="replace") as f:
            chunk = f.read()[:9000]
        msgs.append({"role": "user" if (len(msgs) - 1) % 2 == 0 else "assistant", "content": chunk})
        total += len(chunk)
    if msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "And then?"})
    return msgs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--text-root", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from drinkme.serving import qwen4_chat, template

    msgs = request(a.text_root)
    compat = os.path.join(a.snapshot, qwen4_chat.SUBFOLDER)
    res: dict = {"messages": len(msgs), "chars": sum(len(m["content"]) for m in msgs),
                 "cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}

    def load(path):
        if path == "jinja":
            return AutoTokenizer.from_pretrained(compat)
        return qwen4_chat.load_tokenizer(a.snapshot, choice=path, log=lambda _m: None)

    ids = {}
    for path in ("jinja", "hf", "toks"):
        loads, renders = [], []
        try:
            for _ in range(a.reps):
                t0 = time.perf_counter()
                tok = load(path)
                t1 = time.perf_counter()
                p = template.render_prompt(tok, msgs)
                t2 = time.perf_counter()
                loads.append(t1 - t0)
                renders.append(t2 - t1)
        except Exception as e:  # noqa: BLE001 — toks absent is a result
            res[path] = {"notRun": f"{type(e).__name__}: {e}"}
            continue
        ids[path] = p.ids
        res[path] = {"tokens": len(p.ids), "render_ms": [round(x * 1e3, 2) for x in renders],
                     "render_ms_median": round(statistics.median(renders) * 1e3, 2),
                     "load_s_median": round(statistics.median(loads), 3)}
        if path != "jinja":
            res[path]["line"] = getattr(tok, qwen4_chat.CHAT_ATTR).line
        print(f"{path}: {json.dumps(res[path])}", flush=True)
    if "hf" in ids and "toks" in ids:
        res["hfEqualToks"] = ids["hf"] == ids["toks"]
    if "hf" in ids:
        res["jinjaEqualEncoder"] = ids.get("jinja") == ids["hf"]

    # the encoder's own Python: segments only, no tokenizing
    from drinkme.serving.vendor.qwen4.encoding_qwen4 import Qwen4ChatEncoder

    class _Null:
        def tokenize_segment(self, text, *, allow_special=False):
            return []

        def decode(self, ids, **kw):
            return ""

    enc = Qwen4ChatEncoder(_Null())
    segs, ts = None, []
    for _ in range(max(a.reps, 5)):
        t0 = time.perf_counter()
        segs = enc.encode(msgs, None, add_generation_prompt=True)
        ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    res["encoderSegments"] = {"segments": len(segs), "ms_median": round(med * 1e3, 3),
                              "us_per_message": round(med * 1e6 / len(msgs), 2)}
    print(f"encoder segments: {json.dumps(res['encoderSegments'])}", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
