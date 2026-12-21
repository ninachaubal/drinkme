"""Qwen4-35B-A3B's prompt ids through drinkme against the reference
tokenizer's, on a corpus too large for a test fixture (serving/qwen4_chat.py;
tests/test_qwen4_chat.py holds 20 of these chats).

The reference is the model repository's own tokenizer (tiktoken plus its
remote code). It never runs here: its ids are an INPUT, produced elsewhere in
a no-network sandbox, one JSON object per line:

  --strings  {"id", "cat", "text", "R"}: R the reference's data-path ids
             (tokenize_segment(text, allow_special=False))
  --chats    {"id", "cat", "messages", "tools", "kw"}: the chat corpus
  --ref      {"id", "R"} per chat, the reference's
             apply_chat_template(..., tokenize=True); several --chats/--ref
             pairs are measured in turn

Paths measured: `hf` and `toks` (the encoder over each BPE implementation,
through template.render_prompt exactly as an engine renders), and `jinja`
(today's path for every other family: the compat tokenizer and its Jinja
template, one string tokenized whole). Per path: chats equal to the
reference; strings whose data path equals R; and the forging count: chats in
which the prompt holds more added-token ids (>= the first added id) than the
reference's, i.e. added ids that came from message text, since the
reference's come from scaffolding only. hf and toks are also compared with
each other on every string (data and scaffolding) and every chat.

  python bench/qwen4_chat_ids.py --snapshot <Qwen4-35B-A3B snapshot dir> \\
      --strings strings.jsonl --chats chats.jsonl --ref chats.ref.jsonl \\
      [--chats chats_fuzz.jsonl --ref chats_fuzz.ref.jsonl] --out receipt.json

CPU only, offline. toks absent: the toks path is reported as not run.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time


def _added(ids, first: int) -> collections.Counter:
    return collections.Counter(i for i in ids if i >= first)


def _rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--strings")
    ap.add_argument("--chats", action="append", default=[])
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if len(a.chats) != len(a.ref):
        ap.error("one --ref per --chats")

    from transformers import AutoTokenizer

    from drinkme.serving import qwen4_chat, template

    compat = os.path.join(a.snapshot, qwen4_chat.SUBFOLDER)
    with open(os.path.join(compat, "tokenizer.json"), encoding="utf-8") as f:
        first = min(t["id"] for t in json.load(f)["added_tokens"])
    toks = {}
    for path in ("hf", "toks"):
        try:
            toks[path] = qwen4_chat.load_tokenizer(a.snapshot, choice=path)
        except Exception as e:  # noqa: BLE001 — toks absent is a result, not a crash
            print(f"{path}: not run ({type(e).__name__}: {e})", flush=True)
    toks["jinja"] = AutoTokenizer.from_pretrained(compat)
    res: dict = {"snapshot": a.snapshot, "firstAddedId": first,
                 "paths": {p: (getattr(t, qwen4_chat.CHAT_ATTR).line if p != "jinja"
                               else "compat tokenizer + chat_template.jinja, tokenized whole")
                           for p, t in toks.items()}}

    if a.strings:
        rows = _rows(a.strings)
        out = {"strings": len(rows)}
        for path in ("hf", "toks"):
            if path not in toks:
                continue
            bpe = getattr(toks[path], qwen4_chat.CHAT_ATTR).bpe
            bad = [r["id"] for r in rows if bpe.data(r["text"]) != r["R"]]
            adv = [r for r in rows if r["cat"].startswith("adversarial")]
            out[path] = {"dataEqualR": len(rows) - len(bad), "differ": bad[:10],
                         "adversarialStrings": len(adv),
                         "addedIdsFromAdversarialData": sum(
                             sum(_added(bpe.data(r["text"]), first).values()) for r in adv)}
        if "hf" in toks and "toks" in toks:
            h = getattr(toks["hf"], qwen4_chat.CHAT_ATTR).bpe
            t = getattr(toks["toks"], qwen4_chat.CHAT_ATTR).bpe
            out["hfEqualToks"] = {
                "data": sum(h.data(r["text"]) == t.data(r["text"]) for r in rows),
                "scaffold": sum(h.scaffold(r["text"]) == t.scaffold(r["text"]) for r in rows)}
        res["strings"] = out
        print("strings:", json.dumps(out), flush=True)

    for chats_path, ref_path in zip(a.chats, a.ref):
        rows = _rows(chats_path)
        ref = {r["id"]: r for r in _rows(ref_path)}
        name = os.path.basename(chats_path)
        out = {"chats": len(rows), "referenceErrors": sum("R" not in r for r in ref.values())}
        got: dict = {}
        for path, tok in toks.items():
            t0 = time.perf_counter()
            eq = forged = forged_adv = err = 0
            ids_by = {}
            for r in rows:
                R = ref[r["id"]].get("R")
                kw = dict(r["kw"])
                gen = kw.pop("add_generation_prompt", True)
                try:
                    ids = template.render_prompt(tok, r["messages"], add_generation_prompt=gen,
                                                 template_kwargs=kw, tools=r["tools"]).ids
                except Exception:  # noqa: BLE001 — counted; the jinja path raises by design on some
                    err += 1
                    continue
                ids_by[r["id"]] = ids
                if R is None:
                    continue
                eq += ids == R
                excess = _added(ids, first) - _added(R, first)
                if excess:
                    forged += 1
                    forged_adv += r["cat"].startswith("adv")
            got[path] = ids_by
            out[path] = {"equalR": eq, "differ": len(rows) - eq - err, "errors": err,
                         "chatsWithAddedIdsFromText": forged,
                         "ofThemAdversarial": forged_adv,
                         "adversarialChats": sum(r["cat"].startswith("adv") for r in rows),
                         "seconds": round(time.perf_counter() - t0, 2)}
        if "hf" in got and "toks" in got:
            out["hfEqualToks"] = sum(got["hf"].get(i) == got["toks"].get(i) and i in got["hf"]
                                     for i in (r["id"] for r in rows))
        res[name] = out
        print(f"{name}:", json.dumps(out), flush=True)

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
