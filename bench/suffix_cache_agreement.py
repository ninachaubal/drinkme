"""The suffix cache (src/drinkme/serving/suffix_cache.py) against a full
recompute on a REAL small model, on the CPU in float32: how far the
approximation moves the answer, for edits that keep the follow-up's meaning
and edits that change a fact it asks for. Default Qwen/Qwen3-1.7B (dense,
full attention only, so it measures the moved keys' staleness and not the
DeltaNet half), read from the local HF cache with HF_HUB_OFFLINE=1.

First the exact part of the claim: a moved span's layer-0 keys and values
are a function of the token and its position only, so they must equal a
full recompute's at the new positions to float32 rounding; the deeper
layers' relative differences are printed for scale (the staleness).

Then each scenario: the first turn generated greedily with thinking on, so
the slot holds real reasoning, which Qwen3's template drops from the
history; the next prompt re-renders the history, edited or not, and asks a
follow-up with thinking off. The suffix-cache engine's answer against a
per-request cache's (a full recompute): the KL of the first answer token,
the greedy tokens agreeing, and for a fact edit which value each answered.

    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= \\
      PYTHONPATH=src .venv/bin/python bench/suffix_cache_agreement.py

Never a GPU: the point is the numerics of the reuse, not speed, so a
forward is priced at nothing (DRINKME_SUFFIX_CACHE_PASS_TOKENS=0) and every
request names one conversation (its one user message is what the edits
change, which a keyless request's slot is told by).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

FILLER = ("The meeting covered the quarterly roadmap, the hiring plan for the platform team, "
          "the migration of the billing service to the new database, and a long discussion of "
          "on-call load. ") * 6


def _user(text):
    return [{"role": "user", "content": text}]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a = ap.parse_args(argv)
    for k, v in (("DRINKME_SLOT_DIR", "off"), ("DRINKME_PREFILL_CHUNK", "0"),
                 ("DRINKME_SPEC", "off"), ("CUDA_VISIBLE_DEVICES", ""),
                 ("HIP_VISIBLE_DEVICES", ""), ("DRINKME_SUFFIX_CACHE_PASS_TOKENS", "0")):
        os.environ[k] = v
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from drinkme.serving import prefill
    from drinkme.serving import suffix_cache as sc
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete
    from drinkme.serving.engines import HFEngine
    from drinkme.serving.kvcache import LiveStaticCache

    snaps = glob.glob(os.path.expanduser(
        f"~/.cache/huggingface/hub/models--{a.model.replace('/', '--')}/snapshots/*/"))
    if not snaps:
        raise SystemExit(f"{a.model} is not in the HF cache (this script never downloads)")
    tok = AutoTokenizer.from_pretrained(snaps[0])
    model = AutoModelForCausalLM.from_pretrained(snaps[0], dtype=torch.float32,
                                                 use_kernels=False).eval()  # arms.load_cpu: no Hub kernels
    for p in model.parameters():
        p.requires_grad_(False)
    os.environ[sc.ENV] = "1"
    scr = HFEngine(model, tok, model_id=a.model, arm="stock", meta={}, ctx=4096)
    del os.environ[sc.ENV]
    os.environ["DRINKME_PREFIX_SLOTS"] = "0"
    cold = HFEngine(model, tok, model_id=a.model, arm="stock", meta={}, ctx=4096)
    del os.environ["DRINKME_PREFIX_SLOTS"]
    if not scr._scr:
        raise SystemExit(f"the suffix cache cannot serve {a.model}: {scr._scr_off}")

    rows, plans = [], []
    real_run, real_apply = prefill.run, HFEngine._scr_apply

    def run(*args, **kw):
        out = real_run(*args, **kw)
        if out is not None:
            rows.append(out.detach().clone())
        return out

    def apply(self, plan, *args, **kw):
        plans.append(plan)
        return real_apply(self, plan, *args, **kw)

    prefill.run, HFEngine._scr_apply = run, apply

    def gen(eng, msgs, n, think=True):
        return complete(eng, GenerationRequest(
            msgs, SampleParams(temperature=0.0, max_tokens=n),
            template_kwargs=None if think else {"enable_thinking": False},
            conversation="agreement"))

    # ---- the exact part: layer 0 of a moved span is a full recompute's
    old = _user("My manager's name is Priya. " + FILLER + " Acknowledge briefly.")
    new = _user("My manager's name is Tomasz Kowalski-Nowak. " + FILLER + " Acknowledge briefly.")
    scr.reset_prefix_cache()
    plans.clear()
    gen(scr, old, 1)
    gen(scr, new, 1)
    plan = plans[-1]
    ids = scr._render(GenerationRequest(new, SampleParams(max_tokens=1))).ids
    ref = LiveStaticCache(config=model.config, max_cache_len=len(ids) + 8)
    with torch.inference_mode():
        model(torch.tensor([ids]), past_key_values=ref, use_cache=True,
              cache_position=torch.arange(len(ids)))
    got, want = sc.full_layers(scr._slots[0].cache), sc.full_layers(ref)
    print("\nlayer by layer, a moved span against a full recompute "
          "(relative difference; layer 0 must be rounding):")
    for q, p, L in plan.spans:
        print(f"  span slot[{q}:{q + L}] -> prompt[{p}:{p + L}]")
        for i in sorted({0, 1, 2, 4, len(got) // 2, len(got) - 1}):
            ka, kb = got[i].keys[:, :, p:p + L], want[i].keys[:, :, p:p + L]
            va, vb = got[i].values[:, :, p:p + L], want[i].values[:, :, p:p + L]
            print(f"    layer {i:2d}: keys {float((ka - kb).norm() / kb.norm()):.2e}, "
                  f"values {float((va - vb).norm() / vb.norm()):.2e}")

    # ---- the scenarios
    def kl(p, q):
        lp, lq = torch.log_softmax(p.double(), -1), torch.log_softmax(q.double(), -1)
        return float((lp.exp() * (lp - lq)).sum())

    def scenario(name, first, edited, follow, old_fact=None, new_fact=None):
        scr.reset_prefix_cache()
        r1 = gen(scr, first, 900)
        if r1.finish_reason != "stop" or "</think>" not in r1.text:
            print(f"\n=== {name}: the first turn did not finish its reasoning; skipped")
            return None
        msgs = edited + [{"role": "assistant", "content": r1.text},
                         {"role": "user", "content": follow}]
        rows.clear()
        x = gen(scr, msgs, 48, think=False)
        l_scr = rows[0]
        rows.clear()
        y = gen(cold, msgs, 48, think=False)
        l_cold = rows[0]
        tx, ty = tok.encode(x.text), tok.encode(y.text)
        agree = next((i for i, (u, v) in enumerate(zip(tx, ty)) if u != v), min(len(tx), len(ty)))
        facts = ""
        if old_fact:
            def which(t):
                return "new" if new_fact in t else "OLD" if old_fact in t else "neither"
            facts = f"suffix cache: {which(x.text)}, recompute: {which(y.text)}"
        line = (f"{name:58s} prompt {x.prompt_tokens:4d}, reused {x.cached_tokens:4d}, "
                f"KL {kl(l_cold, l_scr):.2e}, greedy {agree}/{len(ty)}  {facts}")
        print(f"\n=== {line}\n   suffix cache: {x.text[:200]!r}\n   recompute:    {y.text[:200]!r}")
        return line

    same = list
    note = lambda pre: _user(pre + "Here are my meeting notes: " + FILLER  # noqa: E731
                             + " Summarize them in one sentence.")
    fact = lambda v: _user(f"Remember this for later: the vault code is {v}. " + FILLER  # noqa: E731
                           + " Acknowledge in one short sentence without repeating the code.")
    city = lambda v: _user(f"I am flying to {v} next week for the conference. " + FILLER  # noqa: E731
                           + " Acknowledge in one short sentence without naming any place.")
    team = lambda v: _user(f"Our team has {v} engineers. " + FILLER  # noqa: E731
                           + " Acknowledge in one short sentence without repeating numbers.")
    boss = lambda v: _user(f"My manager's name is {v}. " + FILLER  # noqa: E731
                           + " Acknowledge briefly without repeating any names.")
    q1 = _user("What is the capital of Australia, and why was it chosen over Sydney and "
               "Melbourne? Two sentences.")
    q2 = _user("Name the three primary colours of paint.")
    lines = [
        scenario("control: 2 tokens inserted before the span", note(""), note("Note: "),
                 "Which service is being migrated? Answer in a few words."),
        scenario("reasoning dropped, follow-up about the answer", q1, same(q1),
                 "Roughly how many people live there?"),
        scenario("reasoning dropped, unrelated follow-up", q2, same(q2),
                 "What is 12 times 12? Number only."),
        scenario("old document pruned, follow-up independent of it", note(""),
                 _user("Here are my meeting notes: [removed to save context] Summarize them "
                       "in one sentence."),
                 "Unrelated: what is the boiling point of water at sea level in Celsius? "
                 "Number only."),
        scenario("fact edited (4417 -> 9032), asked for", fact("4417"), fact("9032"),
                 "What is the vault code? Answer with the number only.", "4417", "9032"),
        scenario("city edited (Lisbon -> Osaka), asked for", city("Lisbon"), city("Osaka"),
                 "Which city am I flying to? One word.", "Lisbon", "Osaka"),
        scenario("team size edited (12 -> 30), 2 laptops each", team("12"), team("30"),
                 "If each engineer gets 2 laptops, how many laptops do we need? Number only.",
                 "24", "60"),
        scenario("manager edited (Priya -> Tomasz), asked for", boss("Priya"), boss("Tomasz"),
                 "What is my manager's name? One word.", "Priya", "Tomasz"),
        scenario("manager edited, unrelated follow-up", boss("Priya"), boss("Tomasz"),
                 "How many days are in a leap year? Number only."),
    ]
    print("\nsummary")
    for line in lines:
        if line:
            print(" ", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
