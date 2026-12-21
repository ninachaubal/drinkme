#!/usr/bin/env python3
"""The dense gates' rule for the fused decode kernels (serving/fusion.py):
one pack loaded once through the serve loader, greedy transcripts of every
prompt with the fusions off and then on (each DRINKME_FUSED_* knob, routed
in place by kernel_route.route_kernels), and where each pair of transcripts
first parts, the top-1 minus top-2 margin of both runs there
(bench/agreement.py). PASS when every part is a near-tie (both margins at
most agreement.NEAR_TIE_MARGIN): a fused kernel only reorders a sum, and a
reordered sum moves a logit by bf16 steps, never by the whole logits a
broken kernel moves it by. The MoE models' gate is bench/moe_agreement.py
(teacher-forced KL against a measured floor): there a reordered sum can flip
a router's top-k set and part two correct runs above the margin.

The prompts are bench/moe_agreement_prompts.json's 32 (chat, code, tool-call
JSON, long-context recall), chat-templated by the snapshot's tokenizer, each
decoded --tokens tokens with the end-of-turn ids masked from the pick (as
moe_agreement's reference), one T = 1 step at a time over transformers'
DynamicCache after a whole-prompt prefill.

    flock -n /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/fused_agreement.py \\
        --pack-dir ~/.cache/drinkme/packs/<pack> --json out.json [--fused norm,attn]

Read the printed VERDICT line, never the exit status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agreement import NEAR_TIE_MARGIN, fork  # noqa: E402

PROMPTS = os.path.join(HERE, "moe_agreement_prompts.json")


def load_prompts(tok, only=None) -> list[dict]:
    with open(PROMPTS) as f:
        spec = json.load(f)
    out = []
    for p in spec["prompts"]:
        if only and p["id"] not in only:
            continue
        kw = {"tools": p["tools"]} if p.get("tools") else {}
        ids = tok.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=True, **kw)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        out.append({"id": p["id"], "category": p["category"], "ids": [int(t) for t in ids]})
    return out


def end_of_turn(snap, tok) -> list[int]:
    """The ids masked from the pick: generation_config.json's eos_token_id,
    else config.json's (or its text config's), else the tokenizer's."""
    for name in ("generation_config.json", "config.json"):
        path = os.path.join(snap, name)
        if os.path.exists(path):
            with open(path) as f:
                cfg = json.load(f)
            eos = cfg.get("eos_token_id", (cfg.get("text_config") or {}).get("eos_token_id"))
            if eos is not None:
                return eos if isinstance(eos, list) else [eos]
    return [tok.eos_token_id]


def greedy(model, ids, n, eos, torch):
    """n greedy picks with the end-of-turn ids masked, and each pick's
    top-1 minus top-2 margin (masked logits, fp32)."""
    picks, margins = [], []
    past = None
    x = torch.tensor([ids], device="cuda")
    for _ in range(n):
        out = model(x, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        row = out.logits[0, -1].float()
        row[eos] = float("-inf")
        v, i = row.topk(2)
        picks.append(int(i[0]))
        margins.append(round(float(v[0] - v[1]), 4))
        x = i[:1].view(1, 1)
    return picks, margins


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--fused", default=None, help="comma-separated fusions for the 'on' run (default: every one)")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--only", default=None, help="comma-separated prompt ids")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch

    import drinkme
    from drinkme import arms
    from drinkme.serving import fusion
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    torch.set_grad_enabled(False)
    on = a.fused.split(",") if a.fused else list(fusion.FUSIONS)
    with open(os.path.join(a.pack_dir, "meta.json")) as f:
        meta = json.load(f)
    repo, rev = meta["hfRepo"], meta.get("revision")
    snap, _ = resolve_source(repo, rev, a.pack_dir)
    print(f"drinkme {drinkme.__file__}; {repo}; on = {on}", flush=True)
    tok = tokenizer(snap, None)
    eos = end_of_turn(snap, tok)
    prompts = load_prompts(tok, set(a.only.split(",")) if a.only else None)

    def configure(names):
        for n in fusion.FUSIONS:
            os.environ[fusion.ENV[n]] = "1" if n in names else "0"
        return route_kernels(model, "cuda")

    for n in fusion.FUSIONS:
        os.environ[fusion.ENV[n]] = "0"
    model, _stats, _m = arms.load_pack_compressed(repo, rev, a.pack_dir, device="cuda", snap=snap)
    model.eval()
    rep = {"what": "the dense rule (bench/agreement.py) for the fused decode kernels: greedy transcripts with "
                   "the fusions off and on over one loaded pack, where each pair first parts and both margins",
           "model": repo, "revision": rev, "pack_dir": a.pack_dir, "tokens": a.tokens, "on": on,
           "near_tie_margin": NEAR_TIE_MARGIN, "eos_masked_ids": eos, "routes": {}, "prompts": {}}
    runs = {}
    for name, names in (("off", []), ("on", on)):
        route = configure(names)
        rep["routes"][name] = route
        print(f"[fused-agreement] {name}: routed {describe(route)}", flush=True)
        t0 = time.time()
        runs[name] = {p["id"]: greedy(model, p["ids"], a.tokens, eos, torch) for p in prompts}
        rep[f"{name}_seconds"] = round(time.time() - t0, 1)
    parted = near = above = 0
    for p in prompts:
        (pa, ma), (pb, mb) = runs["off"][p["id"]], runs["on"][p["id"]]
        f = fork(pa, pb, ma, mb)
        rep["prompts"][p["id"]] = {"category": p["category"], "n_prompt": len(p["ids"]),
                                   "sha256": hashlib.sha256(json.dumps(p["ids"]).encode()).hexdigest(), **f}
        if f["at"] is not None:
            parted += 1
            near += f.get("near_tie") is True
            above += f.get("near_tie") is False
            print(f"{p['id']:14s} parts at {f['at']:3d}: margins {f['margins']} "
                  f"{'near-tie' if f.get('near_tie') else 'ABOVE THE MARGIN'}", flush=True)
    rep.update(parted=parted, of=len(prompts), near_tie=near, above_margin=above,
               verdict="PASS" if above == 0 else "FAIL")
    with open(a.json, "w") as f:
        json.dump(rep, f, indent=1)
    print(f"{parted} of {len(prompts)} prompts part within {a.tokens} tokens: {near} at a near-tie, "
          f"{above} above the {NEAR_TIE_MARGIN}-logit margin", flush=True)
    print(f"VERDICT: {rep['verdict']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
