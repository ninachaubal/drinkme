"""Where Qwen3.8-27B agent conversations part from the slot, and what the
suffix cache (src/drinkme/serving/suffix_cache.py) would reuse there, on the
CPU with no weights: the REAL tokenizer and chat template, drinkme's own
render (serving/template.render_prompt) and its own checkpoint rules for
plain prefix reuse (ctx_checkpoints.positions over the previous request, the last
user message's start as engines._last_user_start finds it).

Each case scripts one previous request (its prompt, then the tokens the
model wrote: reasoning, `</think>`, the answer and its tool call in the
template's own XML) and the next request as a client sends it. Per case:
the slot and prompt lengths, the common prefix, what prefix reuse alone keeps
(the newest of the previous request's checkpoints at or below it), and the
suffix cache's plan (spans, reused, prefilled) or the reason it declines.

    HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python bench/suffix_cache_probe.py [MODEL_DIR]

Needs Qwen3.8-27B's tokenizer and template (no weights): MODEL_DIR, or the
HF cache. A forward is priced at suffix_cache.PASS_TOKENS and each middle
widened by suffix_cache.MARGIN, as the server plans for a hybrid by default. bench/suffix_cache_gate.py --probe does the same for
the gate's edit scenarios.
"""

from __future__ import annotations

import glob
import os
import sys

from drinkme.serving import ctx_checkpoints, suffix_cache
from drinkme.serving.template import render_prompt

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]
SYS = {"role": "system", "content": "You are a coding agent. Work carefully."}
U1 = {"role": "user", "content": "Find the bug in src/app.py and explain it."}
U2 = {"role": "user", "content": "Fix it."}
U3 = {"role": "user", "content": "Thanks. Now add a test."}
REASON1 = ("The user wants me to find a bug. I should read the file first. " * 20).strip()
REASON2 = ("Now I see it. The function adds one but should add two. " * 15).strip()
TOOLRES = "def f(x):\n    return x + 1\n" * 40
CALL = {"id": "c1", "type": "function",
        "function": {"name": "read_file", "arguments": {"path": "src/app.py"}}}
CALL_XML = ("<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n"
            "</function>\n</tool_call>")
ANS1 = "Let me read the file."
ANS2 = "The bug: f adds 1 where the spec says 2."
ANS3 = "Done: f now adds 2 and the test passes."


def _tokenizer():
    from transformers import AutoTokenizer

    if len(sys.argv) > 1:
        return AutoTokenizer.from_pretrained(sys.argv[1])
    snaps = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/*/"))
    if not snaps:
        raise SystemExit("Qwen3.8-27B's tokenizer is not in the HF cache")
    return AutoTokenizer.from_pretrained(snaps[0])


def main() -> int:
    tok = _tokenizer()

    def render(msgs, gen=True, **kw):
        return render_prompt(tok, msgs, add_generation_prompt=gen, template_kwargs=kw or None,
                             tools=TOOLS).ids

    def wrote(text):
        return tok.encode(text, add_special_tokens=False)

    def user_start(msgs, **kw):
        """engines._last_user_start: the history before the last user
        message, when the template renders it alone and it prefixes the
        prompt; else None (no checkpoint there)."""
        k = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=0)
        if k == 0:
            return None
        try:
            head = render(msgs[:k], gen=False, **kw)
        except Exception:  # noqa: BLE001 — the engine's own posture
            return None
        return len(head) if render(msgs, **kw)[:len(head)] == head else None

    def case(name, prev_msgs, wrote_text, new_ids, **kw):
        prompt = render(prev_msgs, **kw)
        slot = prompt + wrote(wrote_text)
        stops = ctx_checkpoints.positions(len(prompt), 0, user=user_start(prev_msgs, **kw))
        common = 0
        for a, b in zip(slot, new_ids):
            if a != b:
                break
            common += 1
        if common >= len(slot):
            print(f"{name}\n  slot {len(slot)}, prompt {len(new_ids)}: extends the slot "
                  "(prefix reuse keeps all of it)")
            return
        exact = max([c for c in stops if c <= min(common, len(new_ids) - 1)], default=0)
        plan, why = suffix_cache.plan(slot, new_ids, len(new_ids), common, exact, linear=True,
                                      pass_tokens=suffix_cache.PASS_TOKENS,
                                      margin=suffix_cache.MARGIN)  # the hybrid default, carry
        print(f"{name}\n  slot {len(slot)}, prompt {len(new_ids)}, common prefix {common}; "
              f"prefix reuse alone keeps {exact}, prefills {len(new_ids) - exact}")
        if plan is None:
            print(f"  suffix cache: declines — {why}")
            return
        print(f"  suffix cache: reuses {plan.reused} ({plan.surviving} moved in "
              f"{len(plan.spans)} span{'' if len(plan.spans) == 1 else 's'}), prefills "
              f"{plan.prefilled}; {plan.dropped} slot tokens past the anchor")
        for q, p, L in plan.spans:
            print(f"    slot[{q}:{q + L}] -> prompt[{p}:{p + L}], shift {p - q:+d}: "
                  f"{tok.decode(slot[q:q + 5])!r} .. {tok.decode(slot[q + L - 4:q + L])!r}")

    a1 = {"role": "assistant", "content": ANS1, "tool_calls": [CALL]}
    a1r = dict(a1, reasoning_content=REASON1)
    tool = {"role": "tool", "tool_call_id": "c1", "content": TOOLRES}
    gen1 = REASON1 + "\n</think>\n\n" + ANS1 + "\n\n" + CALL_XML
    gen2 = REASON2 + "\n</think>\n\n" + ANS2
    a2 = {"role": "assistant", "content": ANS2}
    a2r = dict(a2, reasoning_content=REASON2)

    case("A. tool loop, the client drops reasoning_content",
         [SYS, U1], gen1, render([SYS, U1, a1, tool]))
    case("B. tool loop, the client sends reasoning_content back",
         [SYS, U1], gen1, render([SYS, U1, a1r, tool]))
    case("C. a new user turn, the client drops reasoning_content",
         [SYS, U1, a1, tool], gen2, render([SYS, U1, a1, tool, a2, U2]))
    case("D. a new user turn, reasoning sent back, preserve_thinking false",
         [SYS, U1, a1r, tool], gen2,
         render([SYS, U1, a1r, tool, a2r, U2], preserve_thinking=False), preserve_thinking=False)
    gen3 = "Fixing.\n</think>\n\n" + ANS3
    history = [SYS, U1, a1, tool, a2, U2]
    case("E. the harness prunes the old tool result, reasoning dropped",
         history, gen3,
         render([SYS, U1, a1, dict(tool, content="[pruned]"), a2, U2,
                 {"role": "assistant", "content": ANS3}, U3]))
    case("F. a regenerated reply (the same prompt again)",
         [SYS, U1], gen1, render([SYS, U1]))
    case("G. the last user message edited",
         [SYS, U1], gen1,
         render([SYS, {"role": "user", "content": U1["content"] + " Be brief."}]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
