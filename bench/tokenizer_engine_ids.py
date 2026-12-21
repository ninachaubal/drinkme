"""Does toks give every tokenizer on this machine the ids its HF tokenizer
gives? The acceptance measurement of serving/tokenizer_engine.py: for each
distinct tokenizer directory (Hugging Face cache snapshots and pack
`checkpoint/` directories holding a tokenizer.json, Qwen4-35B-A3B's
`tokenizer-compat/` where drinkme loads it, no remote code, one run per
distinct set of tokenizer files), toks against the HF tokenizer object on

  (a) a corpus of at least --tokens tokens (HF's count, no special tokens):
      strings of log-uniform length (1 to 20,000 characters) cut at seeded
      offsets from this tree's text (bench/qwen4_agreement_corpus.txt, docs,
      README, CHANGELOG, src, bench and tests, the tests' multilingual and
      adversarial fixtures among them); one string in eight has one to three
      of this tokenizer's added tokens spliced in, one in eight is seeded
      random characters across scripts, marks, emoji and whitespace. Each
      string is encoded with and without special tokens, as drinkme's call
      sites encode (the raw prompt adds them, everything else does not).
  (b) every chat in tests/qwen4_reference_chats.json and
      bench/moe_agreement_prompts.json, through template.render_prompt
      twice: today's apply_chat_template(tokenize=True), and the template's
      string encoded by toks. A chat the template refuses is counted, and
      must be refused both ways.

VERDICT: PASS when no tokenizer that `auto` puts on toks differs anywhere
(one that differs must be on hf); the count of each.

One JSON line per tokenizer: the directories and model names sharing it,
strings, tokens, chats, the number of differences and the smallest string
that shows the first one (shrunk), and the engine `auto` chooses for it
(tokenizer_engine.choose) with its boot line. A directory not run is a line
with `skipped` and why.

`--toks-from engine` (the default) loads toks as the engine does
(tokenizer_engine.toks_for: the HF tokenizer object's own serialization,
`backend_tokenizer.to_str()`, truncation and padding null). `--toks-from
file` loads the directory's tokenizer.json instead, which transformers may
extend (added tokens from tokenizer_config.json) or override (a tokenizer
class's own pre-tokenizer pattern) at load: it reproduces the differences
that kept nine tokenizers on hf when the engine loaded the file.

  python bench/tokenizer_engine_ids.py --out ids.jsonl

CPU only, offline; reads tokenizer files, never weights. Needs toks
importable (pyproject's default dependency, or its unpacked wheel on
PYTHONPATH).
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the files an HF tokenizer reads from its directory: one run per distinct set
FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "added_tokens.json", "chat_template.jinja", "chat_template.json")
CHAT_FIXTURES = ("tests/qwen4_reference_chats.json", "bench/moe_agreement_prompts.json")
# the synthetic strings' alphabet: scripts, marks, emoji parts, digits and
# every whitespace a pre-tokenizer splits on differently
SYNTH = ("abcXYZ 0123456789.,;:!?'\"()[]{}<>/\\|_-+=*&^%$#@~`"
         "éüñçøåßœ ÆÐÞ"
         "ไทย สวัสดี ภาษา"
         "नमस्ते दुनिया क्षत्रिय"
         "مرحبا بالعالم"
         "今天天气很好我们使用相同的词表"
         "こんにちはカタカナ"
         "안녕하세요"
         "Привет мир"
         "👩🏻‍❤️‍💋‍👨🏼❤️🇯🇵👍🏽"
         "́̈​‌‍﻿ 　 "
         "\t\n\r\n\n\n    ")


def model_name(d: str) -> str:
    m = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{7})", d)
    if m:
        return f"{m.group(1)}/{m.group(2)}@{m.group(3)}"
    m = re.search(r"/packs/([^/]+)/checkpoint", d)
    return f"pack:{m.group(1)}" if m else d


def discover(hf_cache: str, packs: str) -> tuple[list[str], list[dict]]:
    """(tokenizer directories, skipped directories with why)."""
    from drinkme.serving import qwen4_chat

    roots = sorted(glob.glob(os.path.join(hf_cache, "models--*", "snapshots", "*")))
    roots += sorted(glob.glob(os.path.join(packs, "*", "checkpoint")))
    dirs, skipped = [], []
    for d in roots:
        t = os.path.join(d, qwen4_chat.SUBFOLDER) if qwen4_chat.serves(d) else d
        if not os.path.isfile(os.path.join(t, "tokenizer.json")):
            if os.path.isfile(os.path.join(d, "tokenizer_config.json")):
                skipped.append({"dir": d, "skipped": "no tokenizer.json"})
            continue
        try:
            with open(os.path.join(t, "tokenizer_config.json"), encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            cfg = {}
        if "AutoTokenizer" in json.dumps(cfg.get("auto_map", {})):
            skipped.append({"dir": t, "skipped": "remote code (tokenizer_config.json auto_map)"})
            continue
        dirs.append(t)
    return dirs, skipped


def files_hash(d: str) -> tuple[str, str]:
    """(sha256 over FILES present, sha256 of tokenizer.json)."""
    h = hashlib.sha256()
    tj = ""
    for name in FILES:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                blob = f.read()
            h.update(name.encode() + b"\0" + hashlib.sha256(blob).digest())
            if name == "tokenizer.json":
                tj = hashlib.sha256(blob).hexdigest()
    return h.hexdigest(), tj


def text_pool() -> str:
    pats = ["bench/qwen4_agreement_corpus.txt", "README.md", "CHANGELOG.md", "docs/**/*.md",
            "src/**/*.py", "bench/*.py", "bench/*.json", "tests/**/*.py", "tests/**/*.json",
            "tests/**/*.jinja"]
    paths = []
    for p in pats:
        paths += sorted(glob.glob(os.path.join(ROOT, p), recursive=True))
    out = []
    for p in dict.fromkeys(paths):
        if "/vendor/" in p:
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            out.append(f.read())
    return "\n\n".join(out)


def strings(pool: str, added: list[str], seed: int):
    """The endless, seeded stream of corpus strings (kind, text)."""
    rng = random.Random(seed)
    n = 0
    while True:
        n += 1
        if n % 8 == 0:
            k = int(math.exp(rng.uniform(0, math.log(2000))))
            yield "synthetic", "".join(rng.choice(SYNTH) for _ in range(k))
            continue
        k = int(math.exp(rng.uniform(0, math.log(20000))))
        i = rng.randrange(0, max(1, len(pool) - k))
        text = pool[i:i + k]
        if n % 8 == 4 and added:
            for _ in range(rng.randint(1, 3)):
                at = rng.randrange(0, len(text) + 1)
                text = text[:at] + rng.choice(added) + text[at:]
            yield "salted", text
        else:
            yield "window", text


def shrink(text: str, differs) -> str:
    """The smallest string still showing the difference that `differs`
    tests, by deleting ever smaller chunks (ddmin)."""
    n = 2
    while len(text) > 1:
        chunk = max(1, len(text) // n)
        for i in range(0, len(text), chunk):
            cand = text[:i] + text[i + chunk:]
            if cand and differs(cand):
                text, n = cand, max(n - 1, 2)
                break
        else:
            if chunk == 1:
                break
            n = min(len(text), n * 2)
    return text


def chats() -> list[dict]:
    out = []
    for rel in CHAT_FIXTURES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            data = json.load(f)
        for c in data.get("chats") or data.get("prompts"):
            kw = dict(c.get("kw") or {})
            gen = kw.pop("add_generation_prompt", True)
            out.append({"id": f"{os.path.basename(rel)}:{c['id']}", "messages": c["messages"],
                        "tools": c.get("tools") or None, "kw": kw, "gen": gen})
    return out


def run_one(d: str, members: list[str], pool: str, target: int, seed: int,
            toks_from: str = "engine") -> dict:
    from transformers import AutoTokenizer

    from drinkme.serving import template, tokenizer_engine

    t0 = time.perf_counter()
    files, tj_sha = files_hash(d)
    rec: dict = {"tokenizer": model_name(members[0]), "families": [model_name(m) for m in members],
                 "dirs": members, "tokenizer_json_sha256": tj_sha, "files_sha256": files}
    tok = AutoTokenizer.from_pretrained(d)
    rec["hf_class"] = type(tok).__name__
    enc, line = tokenizer_engine.choose(tok, d, "auto")
    rec["auto"] = {"engine": enc.name, "line": line}
    rec["toks_from"] = toks_from
    if toks_from == "file":
        t, why = tokenizer_engine.load_toks(os.path.join(d, "tokenizer.json"))
    else:
        t, why = tokenizer_engine.toks_for(tok, d)
    if t is None:
        rec["skipped"] = why
        return rec
    rec["algorithm"] = t.info().get("algorithm")
    added = [a.content for _, a in sorted(tok.added_tokens_decoder.items())]

    def differs(text: str, asp: bool) -> bool:
        return list(tok.encode(text, add_special_tokens=asp)) != list(t.encode(text, add_special_tokens=asp))

    n_str = n_tok = n_chars = 0
    kinds: dict = {}
    diffs, first = 0, None
    for kind, text in strings(pool, added, seed):
        if n_tok >= target:
            break
        n_str += 1
        n_chars += len(text)
        kinds[kind] = kinds.get(kind, 0) + 1
        for asp in (False, True):
            a = list(tok.encode(text, add_special_tokens=asp))
            b = list(t.encode(text, add_special_tokens=asp))
            if not asp:
                n_tok += len(a)
            if a != b:
                diffs += 1
                if first is None:
                    small = shrink(text, lambda s, asp=asp: differs(s, asp))
                    first = {"kind": kind, "add_special_tokens": asp, "text": small,
                             "hf": list(tok.encode(small, add_special_tokens=asp)),
                             "toks": list(t.encode(small, add_special_tokens=asp)),
                             "original_chars": len(text)}
    rec.update(strings=n_str, kinds=kinds, tokens=n_tok, chars=n_chars, encodes=2 * n_str)

    fast = tokenizer_engine.ToksEncoder(t, tok, tokenizer_engine.toks_version())
    n_chats = refused = chat_diffs = 0
    first_chat = None
    for c in chats():
        out = []
        for engine in (None, fast):
            setattr(tok, tokenizer_engine.ATTR, engine)
            try:
                out.append(("ids", template.render_prompt(
                    tok, c["messages"], add_generation_prompt=c["gen"], template_kwargs=c["kw"],
                    tools=c["tools"]).ids))
            except Exception as e:  # noqa: BLE001 — a template refusing a chat is a result
                out.append(("raised", type(e).__name__))
        setattr(tok, tokenizer_engine.ATTR, None)
        if out[0][0] == "raised" and out[0] == out[1]:
            refused += 1
            continue
        n_chats += 1
        if out[0] != out[1]:
            chat_diffs += 1
            first_chat = first_chat or {"id": c["id"], "hf": str(out[0])[:400], "toks": str(out[1])[:400]}
    rec.update(chats=n_chats, chats_refused=refused, differences=diffs + chat_diffs,
               string_differences=diffs, chat_differences=chat_diffs,
               first_difference=first, first_chat_difference=first_chat,
               seconds=round(time.perf_counter() - t0, 1))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf-cache", default=os.path.expanduser("~/.cache/huggingface/hub"))
    ap.add_argument("--packs", default=os.path.expanduser("~/.cache/drinkme/packs"))
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=1206)
    ap.add_argument("--only", default="", help="run only directories containing this substring")
    ap.add_argument("--toks-from", choices=("engine", "file"), default="engine",
                    help="toks as the engine loads it (the HF object's own serialization) or "
                         "from the directory's tokenizer.json (the first engine's rule)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # the over-max-length warning, per long string
    dirs, skipped = discover(a.hf_cache, a.packs)
    groups: dict = {}
    for d in dirs:
        if a.only and a.only not in d:
            continue
        groups.setdefault(files_hash(d)[0], []).append(d)
    pool = text_pool()
    print(f"{len(groups)} distinct tokenizers in {sum(map(len, groups.values()))} directories; "
          f"{len(skipped)} skipped; a pool of {len(pool):,} characters", file=sys.stderr, flush=True)
    on_toks = on_hf = 0
    bad, differ = [], []
    with open(a.out, "w", encoding="utf-8") as out:
        for s in skipped:
            if not a.only or a.only in s["dir"]:
                out.write(json.dumps(s) + "\n")
        for members in groups.values():
            try:
                rec = run_one(members[0], members, pool, a.tokens, a.seed, a.toks_from)
            except Exception as e:  # noqa: BLE001 — one tokenizer failing to load is a line
                rec = {"tokenizer": model_name(members[0]), "dirs": members,
                       "skipped": f"{type(e).__name__}: {e}"}
            engine = (rec.get("auto") or {}).get("engine")
            on_toks += engine == "toks"
            on_hf += engine == "hf" and bool(rec.get("differences"))
            if engine == "toks" and rec.get("differences"):
                bad.append(rec["tokenizer"])
            if rec.get("differences"):
                differ.append(rec["tokenizer"])
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(json.dumps({k: rec.get(k) for k in ("tokenizer", "strings", "tokens", "chats",
                                                     "differences", "auto", "seconds", "skipped")},
                             ensure_ascii=False), file=sys.stderr, flush=True)
    if a.toks_from == "file":
        # a diagnostic: auto's choice is the engine's, which no longer runs the file
        print(f"FILE MODE (not the engine's acceptance): {len(differ)} tokenizer(s) whose "
              f"tokenizer.json differs from the HF object: {', '.join(differ) or 'none'}", flush=True)
        return 0
    # the engine's acceptance: a tokenizer auto puts on toks shows no
    # difference anywhere; one that differs must be on hf
    if bad:
        print(f"VERDICT: FAIL — auto chose toks for {len(bad)} tokenizer(s) that differ: "
              f"{', '.join(bad)}", flush=True)
    else:
        print(f"VERDICT: PASS — {on_toks} tokenizer(s) on toks with no difference; {on_hf} differ "
              "and auto keeps them on hf", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
