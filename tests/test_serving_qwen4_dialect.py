"""Qwen4-35B-A3B's served dialect, end to end on the CPU: the answer in
`content`, the thinking in `reasoning_content`, a tool call in `tool_calls`.

THE BUG (the first GPU run of the real model, bench/serve_dialect_smoke.py):
every probe came back with the whole output in `reasoning_content` — the
reasoning and the answer run together ("17 * 23 = 391.391"), a tool call's
`<function=get_weather>` markup with no `tool_calls` — because Qwen4's
`<think>`, `</think>`, `<tool_call>` and `</tool_call>` are SPECIAL ids in its
vocab (Qwen3.x adds the same strings as plain-text tokens), the model is
served under the `qwen-xml` row, and the serve loop's
`decode(skip_special_tokens=True)` erased the markers before the think
splitter and the tool scanner looked. The row now declares them as control
tokens (serving/control.py), so they reach the scanners as text.

What runs here is the real serving path: the HTTP handlers of all three
reply shapes (OpenAI chat, streamed and not; Anthropic messages) over a real
HFEngine and its generate loop (the control decode, the detok, the tool
scanner, the close-marker stop). Only two things are stand-ins: the logits
come from a two-layer toy Llama, and `engines.sample_next` is replaced by a
script of the ids the model would emit — built from the encoder's own
segments with the family's real control ids, as the reference renders an
assistant turn. Two tokenizers: the toy byte-level BPE of
tests/test_qwen4_chat.py (always runs) and the real `tokenizer-compat/` from
the local HF cache (skipped by name when absent; never downloaded).

The vendored encoder's `parse_assistant_response_ids` is the format's spec:
every reply is checked against what it parses out of the same ids.
"""

from __future__ import annotations

import http.client
import json
import pathlib
import shutil

import pytest

from drinkme.serving import control, engines, qwen4_chat, tool_formats as tf
from drinkme.serving.vendor.qwen4 import encoding_qwen4 as spec
from test_qwen4_chat import SPECIAL, _load, real, toy  # noqa: F401 — the two tokenizers' fixtures

FIXTURE = pathlib.Path(__file__).resolve().parent / "qwen4_reference_dialect.json"
CHATS = {c["id"]: c for c in json.loads(FIXTURE.read_text(encoding="utf-8"))["chats"]}
WEATHER_TOOL = CHATS["tool_out"]["tools"][0]
ANTHROPIC_TOOL = {"name": "get_weather", "description": "Current weather for a city.",
                  "input_schema": WEATHER_TOOL["function"]["parameters"]}
CONTROL = (spec.THINK_O, spec.THINK_C, spec.TOOL_CALL_O, spec.TOOL_CALL_C, spec.IM_END)
# what the smoke counts as a leak, and every control tag the family has
MARKERS = sorted(set(CONTROL) | {"<function=", "<parameter=", "<tool_response>", "<|im_start|>"})

REASONING = "The user is asking about the weather in Hilo. I'll call get_weather."
MAX = 256


@pytest.fixture(scope="module")
def toy_listed(toy, tmp_path_factory):
    """tests/test_qwen4_chat.py's toy with its tokenizer_config.json naming
    the control tokens in `additional_special_tokens`, as the real compat
    config does: transformers' `all_special_ids` (what control.resolve
    reads) lists only what the config names."""
    root = tmp_path_factory.mktemp("qwen4-dialect-toy")
    shutil.copytree(toy, root, dirs_exist_ok=True)
    cfg = root / qwen4_chat.SUBFOLDER / "tokenizer_config.json"
    d = json.loads(cfg.read_text(encoding="utf-8"))
    d["additional_special_tokens"] = [t for t in SPECIAL if t not in ("<|im_end|>", "<|endoftext|>")]
    cfg.write_text(json.dumps(d), encoding="utf-8")
    return str(root)


@pytest.fixture(scope="module", params=["toy", "real"])
def tok(request):
    return _load(request.getfixturevalue("toy_listed" if request.param == "toy" else "real"), "hf")


def ctl(tok, tag: str) -> int:
    return tok.convert_tokens_to_ids(tag)


def data(tok, text: str) -> list[int]:
    """Message text as the encoder tokenizes it (no control token can form)."""
    return getattr(tok, qwen4_chat.CHAT_ATTR).bpe.data(text)


def emission(tok, reasoning: str | None = None, answer: str = "",
             calls: tuple = (), end: bool = True) -> list[int]:
    """The ids the model generates after a prompt that opened `<think>`: the
    reasoning, `</think>`, the answer, then each call exactly as the encoder
    writes one (`<tool_call>\\n` scaffolding, the XML body as data,
    `</tool_call>`), then `<|im_end|>`."""
    ids = [] if reasoning is None else data(tok, reasoning) + [ctl(tok, spec.THINK_C)]
    ids += data(tok, answer) if answer else []
    for name, args in calls:
        body = f"<function={name}>\n" + "".join(
            f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items()) + "</function>\n"
        ids += (getattr(tok, qwen4_chat.CHAT_ATTR).bpe.scaffold(f"{spec.TOOL_CALL_O}\n")
                + data(tok, body) + [ctl(tok, spec.TOOL_CALL_C)])
    return ids + ([ctl(tok, spec.IM_END)] if end else [])


def by_spec(tok, prefill: list[str], ids: list[int]) -> dict:
    """The vendored parser over the prompt's think prefill + the emission."""
    seg = qwen4_chat._Segments(getattr(tok, qwen4_chat.CHAT_ATTR).bpe, tok)
    return spec.parse_assistant_response_ids([ctl(tok, t) for t in prefill] + ids, seg)


class Script:
    """engines.sample_next, scripted: the next queued id, logits ignored."""

    def __init__(self):
        self.ids: list[int] = []

    def __call__(self, logits, params, generator=None, **kw):
        assert self.ids, "the engine sampled past the script"
        return self.ids.pop(0)


@pytest.fixture
def served(tok, monkeypatch):
    """(post, script, prompts) over a fresh HFEngine and a server on an
    OS-picked loopback port. `prompts` records every prompt the engine
    prefilled (engines.pick_slot's ids)."""
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM

    from drinkme.serving.http import start_server

    im_end = ctl(tok, spec.IM_END)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=8, max_position_embeddings=8192, tie_word_embeddings=True,
                      eos_token_id=[im_end], pad_token_id=None)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval().to(torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)
    eng = engines.HFEngine(model, tok, model_id="toy-qwen4", arm="test", meta={}, ctx=8192)
    assert (eng.capability.thinking, eng.capability.tool_format) == ("open", "qwen-xml")
    assert im_end in eng.eos_ids
    script, prompts = Script(), []
    real_pick = engines.pick_slot

    def pick(slots, ids, *a, **k):
        prompts.append(list(ids))
        return real_pick(slots, ids, *a, **k)

    monkeypatch.setattr(engines, "sample_next", script)
    monkeypatch.setattr(engines, "pick_slot", pick)
    srv = start_server(eng, "127.0.0.1", 0)
    port = srv.server_address[1]

    def post(path, body):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        assert r.status == 200, raw
        if body.get("stream"):
            return [json.loads(line[len("data: "):]) for line in raw.decode().split("\n")
                    if line.startswith("data: ") and line != "data: [DONE]"]
        return json.loads(raw)

    yield post, script, prompts
    srv.shutdown()


def chat(post, script, ids, *, stream=False, chat_id="plain", **extra):
    c = CHATS[chat_id]
    body = {"model": "toy-qwen4", "messages": c["messages"], "max_tokens": MAX,
            "temperature": 0, "stream": stream, **extra}
    if c["tools"]:
        body["tools"] = c["tools"]
    script.ids = list(ids)
    out = post("/v1/chat/completions", body)
    assert script.ids == [], "the turn ended before the script did"
    if not stream:
        m = out["choices"][0]["message"]
        return {"content": m.get("content"), "reasoning_content": m.get("reasoning_content"),
                "tool_calls": m.get("tool_calls") or [],
                "finish_reason": out["choices"][0]["finish_reason"]}, 1
    content, reasoning, calls, finish, n = [], [], [], None, 0
    for ch in out:
        for choice in ch.get("choices", []):
            d = choice.get("delta", {})
            n += bool(d.get("content") or d.get("reasoning_content"))
            content.append(d.get("content") or "")
            reasoning.append(d.get("reasoning_content") or "")
            calls += d.get("tool_calls") or []
            finish = choice.get("finish_reason") or finish
    return {"content": "".join(content) or None, "reasoning_content": "".join(reasoning) or None,
            "tool_calls": calls, "finish_reason": finish}, n


def no_leak(*fields):
    for f in fields:
        for m in MARKERS:
            assert m not in (f or ""), (m, f)


def same_as_spec(got: dict, want: dict):
    """The reply's three fields are the vendored parser's."""
    assert (got["reasoning_content"] or None) == (want["reasoning_content"] or None)
    assert (got["content"] or None) == want["content"]
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in got["tool_calls"]] == [(c["name"], c["arguments"]) for c in want["tool_calls"]]


# ------------------------------------------------------------- the cause --


def test_the_families_tags_are_special_ids_the_plain_decode_erases(tok):
    """The premise, on the tokenizer itself: each tag is ONE special id, and
    `decode(skip_special_tokens=True)` — the serve loop's decode before the
    fix — runs the reasoning and the answer together, as the GPU receipt
    showed ("17 * 23 = 391.391")."""
    for tag in CONTROL:
        i = ctl(tok, tag)
        assert tok.convert_ids_to_tokens(i) == tag and i in tok.all_special_ids, tag
    ids = emission(tok, "17 * 23 = 391.", "391", end=False)
    assert tok.decode(ids, skip_special_tokens=True) == "17 * 23 = 391.391"


def test_the_row_keeps_the_four_tags_and_stops_after_a_call(tok):
    got = control.resolve(tok, "qwen-xml")
    assert got.ids == {ctl(tok, t): t for t in (spec.THINK_O, spec.THINK_C,
                                                spec.TOOL_CALL_O, spec.TOOL_CALL_C)}
    assert got.stop_after == {ctl(tok, spec.TOOL_CALL_C)}
    assert got.reopen == {ctl(tok, spec.TOOL_CALL_O)}
    ids = emission(tok, "17 * 23 = 391.", "391")
    # every other special (here `<|im_end|>`) is still stripped
    assert got.decoder(tok)(ids) == "17 * 23 = 391.</think>391"


# ----------------------------------------------------- OpenAI chat, both --


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_thinking_then_the_answer(served, tok, stream):
    post, script, _ = served
    ids = emission(tok, "17 * 23 = 391.", "391")
    got, n = chat(post, script, ids, stream=stream)
    assert got == {"content": "391", "reasoning_content": "17 * 23 = 391.", "tool_calls": [],
                   "finish_reason": "stop"}
    same_as_spec(got, by_spec(tok, [spec.THINK_O], ids))
    no_leak(got["content"], got["reasoning_content"])
    if stream:  # one token at a time: the deltas arrive as the loop decodes them
        assert n >= 3


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_thinking_then_a_tool_call(served, tok, stream):
    post, script, _ = served
    ids = emission(tok, REASONING, calls=[("get_weather", {"city": "Hilo"})])
    got, n = chat(post, script, ids, stream=stream, chat_id="tool_out")
    assert got["finish_reason"] == "tool_calls"
    assert got["content"] is None and got["reasoning_content"] == REASONING
    [call] = got["tool_calls"]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Hilo"}
    same_as_spec(got, by_spec(tok, [spec.THINK_O], ids))
    no_leak(got["content"], got["reasoning_content"], call["function"]["arguments"])
    if stream:
        assert n >= 3


def test_two_calls_back_to_back_and_text_before_them(served, tok):
    """Parallel calls as the encoder renders them (no separator), after a
    sentence of content: both calls, the sentence as content."""
    post, script, _ = served
    ids = emission(tok, REASONING, "Checking both.",
                   calls=[("get_weather", {"city": "Hilo"}), ("get_weather", {"city": "Kona"})])
    got, _ = chat(post, script, ids, chat_id="tool_out")
    assert got["finish_reason"] == "tool_calls" and got["content"] == "Checking both."
    assert [json.loads(c["function"]["arguments"])["city"] for c in got["tool_calls"]] == [
        "Hilo", "Kona"]
    same_as_spec(got, by_spec(tok, [spec.THINK_O], ids))


def test_prose_after_a_call_ends_the_turn_unemitted(served, tok):
    """`</tool_call>` is the row's close and now a control id, so it ends the
    turn unless `<tool_call>` follows (control.py's one-token lookahead):
    an answer hallucinated after the call is never generated. The spec's
    parser drops it too."""
    post, script, _ = served
    ids = emission(tok, REASONING, calls=[("get_weather", {"city": "Hilo"})], end=False)
    tail = data(tok, "It is sunny.")
    got, _ = chat(post, script, ids + tail[:1], chat_id="tool_out")
    assert got["finish_reason"] == "tool_calls" and got["content"] is None
    same_as_spec(got, by_spec(tok, [spec.THINK_O], ids + tail))


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_thinking_off_the_whole_output_is_the_answer(served, tok, stream):
    """`enable_thinking: false`: the generation prompt ends `<think></think>`
    and the model writes only the answer."""
    post, script, prompts = served
    ids = emission(tok, None, "391")
    got, _ = chat(post, script, ids, stream=stream, chat_id="plain_no_think",
                  chat_template_kwargs={"enable_thinking": False})
    assert prompts[-1][-2:] == [ctl(tok, spec.THINK_O), ctl(tok, spec.THINK_C)]
    assert got == {"content": "391", "reasoning_content": None, "tool_calls": [],
                   "finish_reason": "stop"}
    same_as_spec(got, by_spec(tok, [spec.THINK_O, spec.THINK_C], ids))


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_thinking_cut_off_by_max_tokens_is_all_reasoning(served, tok, stream):
    """What the repo does for every family whose prompt opens the block
    (think.py, "never closed = the turn was truncated mid-think"): the
    reasoning so far in `reasoning_content`, `content` empty, finish
    `length`. The spec's parser refuses an unclosed block outright."""
    post, script, _ = served
    ids = data(tok, REASONING)
    got, _ = chat(post, script, ids[:8], stream=stream, max_tokens=8)
    assert got["finish_reason"] == "length"
    assert not got["content"] and not got["tool_calls"]
    assert got["reasoning_content"] == tok.decode(ids[:8])
    with pytest.raises(ValueError, match="incomplete"):
        by_spec(tok, [spec.THINK_O], ids[:8])


# ------------------------------------------------------ Anthropic messages --


def test_messages_thinking_text_and_tool_use_blocks(served, tok):
    post, script, _ = served
    body = {"model": "toy-qwen4", "max_tokens": MAX, "temperature": 0,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]}
    script.ids = emission(tok, "17 * 23 = 391.", "391")
    r = post("/v1/messages", body)
    assert [(b["type"], b.get("thinking") or b.get("text")) for b in r["content"]] == [
        ("thinking", "17 * 23 = 391."), ("text", "391")]
    assert r["stop_reason"] == "end_turn"

    script.ids = emission(tok, REASONING, calls=[("get_weather", {"city": "Hilo"})])
    r = post("/v1/messages", dict(body, tools=[ANTHROPIC_TOOL], messages=[
        {"role": "user", "content": "What's the weather in Hilo right now? Use the tool."}]))
    assert [b["type"] for b in r["content"]] == ["thinking", "tool_use"]
    assert r["content"][0]["thinking"] == REASONING
    assert (r["content"][1]["name"], r["content"][1]["input"]) == ("get_weather", {"city": "Hilo"})
    assert r["stop_reason"] == "tool_use"
    no_leak(json.dumps(r["content"]))


def test_messages_stream_carries_the_same_blocks(served, tok):
    post, script, _ = served
    script.ids = emission(tok, REASONING, calls=[("get_weather", {"city": "Hilo"})])
    events = post("/v1/messages", {
        "model": "toy-qwen4", "max_tokens": MAX, "temperature": 0, "stream": True,
        "tools": [ANTHROPIC_TOOL],
        "messages": [{"role": "user", "content": "What's the weather in Hilo right now? Use the tool."}]})
    kinds = [e["content_block"]["type"] for e in events if e["type"] == "content_block_start"]
    thinking = "".join(e["delta"].get("thinking", "") for e in events
                       if e["type"] == "content_block_delta")
    stop = [e["delta"]["stop_reason"] for e in events if e["type"] == "message_delta"]
    assert kinds == ["thinking", "tool_use"] and thinking == REASONING and stop == ["tool_use"]


# ---------------------------------------------- the tool result, rendered --


@pytest.mark.parametrize("tok", ["real"], indirect=True)
@pytest.mark.parametrize("chat_id", ["plain", "plain_no_think", "tool_out", "tool_in",
                                     "tool_in_reasoning"])
def test_the_smokes_prompts_are_the_references_ids(served, tok, chat_id):
    """The smoke's requests — the tool result fed back (`tool in`) among
    them — prefilled as the reference tokenizer renders them (its ids for
    these conversations, produced outside drinkme, are the fixture). The real
    tokenizer only: the toy's ids are its own."""
    post, script, prompts = served
    c = CHATS[chat_id]
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if chat_id.endswith(
        "no_think") else {}
    chat(post, script, emission(tok, None, "ok"), chat_id=chat_id, **extra)
    assert prompts[-1] == c["ids"]


# ---------------------------------------------------- everyone else's rows --


def test_a_vocab_whose_tags_are_plain_text_resolves_the_row_to_nothing(tmp_path):
    """Qwen3.x's shape (the strings as added tokens with special=False): the
    qwen-xml row's control set is empty, so its decode is the identical
    `decode(ids, skip_special_tokens=True)` call and nothing stops early.
    The real cached Qwen3.8-27B and Qwen3-8B vocabularies are checked in
    tests/test_serving_control.py."""
    pytest.importorskip("tokenizers")
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(["hello world"], trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    t.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    t.add_tokens([AddedToken(s, special=False, normalized=False)
                  for s in ("<think>", "</think>", "<tool_call>", "</tool_call>")])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>")
    got = control.resolve(tok, "qwen-xml")
    assert got.ids == {} and got.stop_after == frozenset() and got.reopen == frozenset()
    ids = tok.encode("<think>a</think>b<tool_call>c</tool_call><|im_end|>")
    assert got.decoder(tok)(ids) == tok.decode(ids, skip_special_tokens=True)


# Every row's control tokens as they were before qwen-xml declared its own:
# the fix touches one row.
BEFORE = {"gemma": ("<|tool_call>", "<tool_call|>", "<|channel>", "<channel|>", '<|"|>'),
          "atem": ("<|start|>", "<|message|>", "<|eom|>"),
          "kimi-k2": (), "minimax": (), "mistral": (), "glm": (), "json": ()}


def test_no_other_row_changed():
    assert {r.name: r.control_tokens for r in tf.ROWS if r.name != "qwen-xml"} == BEFORE
    assert tf.row("qwen-xml").control_tokens == (spec.TOOL_CALL_O, spec.TOOL_CALL_C,
                                                 spec.THINK_O, spec.THINK_C)
