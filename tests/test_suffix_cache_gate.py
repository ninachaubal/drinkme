"""bench/suffix_cache_gate.py, the suffix cache's real-model gate, on the CPU:
its scenarios (one conversation, one edit each, a keyless scenario keeping
its first user message), the right-answer rubric, the comparison's verdicts
(mechanics gated, agreement reported), the requests an arm sends, and its
SSE reader against an in-process server over the toy engine."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from drinkme.serving.engine import GenerationRequest, SampleParams
from drinkme.serving.engines import HFEngine
from test_serving_mtp import _torch_chunk_on_cpu  # noqa: F401 — fixture by name
from test_serving_prefill_bound import env

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

_PATH = pathlib.Path(__file__).resolve().parents[1] / "bench" / "suffix_cache_gate.py"
_spec = importlib.util.spec_from_file_location("suffix_cache_gate", _PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules["suffix_cache_gate"] = gate  # its dataclass looks its module up there
_spec.loader.exec_module(gate)


def _opening(msgs):
    from drinkme.serving.http import _normalize_messages

    return HFEngine._opening(GenerationRequest(_normalize_messages(msgs)[0], SampleParams()))


def test_every_scenario_is_one_conversation_with_one_edit():
    scs = gate.scenarios()
    assert len({sc.name for sc in scs}) == len(scs) == 11
    for sc in scs:
        assert sc.warm[-1]["role"] == "user" and sc.edited[-1]["role"] == "user", sc.name
        # the edited request: the edited history, the warm question, its canned answer, a question
        history = sc.edited[:-3]
        assert sc.edited[-3]["content"] == sc.warm[-1]["content"], sc.name
        assert sc.edited[-2]["role"] == "assistant", sc.name
        assert history != sc.warm[:-1], f"{sc.name}: no edit"
        assert sc.expect, sc.name
        if sc.key:
            # a keyed client: its first user message changed, which a keyless one could not do
            assert _opening(sc.warm) != _opening(sc.edited), sc.name
        else:
            assert _opening(sc.warm) == _opening(sc.edited) is not None, sc.name


def test_the_texts_are_the_gates_own():
    """Synthetic: the facts the questions ask for are in the texts the gate
    writes, where the scenarios put them."""
    assert "MAX_RETRIES = 7" in gate.export_py(7) and "MAX_RETRIES = 3" in gate.export_py(3)
    log = gate.nightly_log()
    assert "part-0003.parquet (role export-writer-v2)" in log and "export-writer-v1 only" in log
    assert "eu-west:" in gate.regions_yaml()
    assert "owner: platform-security" in gate.regions_yaml("platform-security")
    assert "platform-security" not in gate.regions_yaml()
    assert "017 | Rotterdam | 24 |" in gate.store_list()
    env_file = gate.ledger_env()
    assert "PROD_POOL_MIN=20" in env_file and "PROD_POOL_MAX=25" in env_file
    assert "Preferred programming language: Rust." in gate.planner_history("Rust")[0]["content"]


def test_a_right_answer_matches_every_pattern_and_no_forbidden_one():
    by = {sc.name: sc for sc in gate.scenarios()}
    sc = by["agent-replace-asked"]
    assert gate.right("MAX_RETRIES is 3.", sc)
    assert not gate.right("It was 7 and is now 3.", sc)  # the stale value
    assert not gate.right("Three retries.", sc)
    sc = by["memory-edit-asked"]
    assert gate.right("Rust.\n09:00 UTC is 04:00 for you.", sc)
    assert gate.right("Use Rust. That is 4 am in UTC-5.", sc)
    assert not gate.right("Python.\n04:00.", sc)
    sc = by["system-rule-added"]
    assert gate.right("L'ingénieur d'astreinte est appelé à 06:30 si le chargement n'est pas "
                      "terminé.", sc)
    assert gate.right("À 6 h 30, heure locale.", sc)
    assert not gate.right("At 06:30 local time, if the load is late.", sc)
    sc = by["first-message-corrected"]
    assert gate.right("Port 9090, PostgreSQL 16.", sc)
    assert not gate.right("Port 8080, PostgreSQL 16.", sc)


def _rec(name, prompt, cached, ttft, text, right):
    return {"name": name, "edit": "", "right": right, "server": [],
            "warm": {}, "edited": {"prompt_tokens": prompt, "cached_tokens": cached,
                                   "ttft_s": ttft, "content": text}}


def test_the_verdict_is_on_the_mechanics_and_agreement_is_reported():
    exact = [_rec("a", 3000, 0, 9.0, "MAX_RETRIES is 3.", True),
             _rec("b", 1000, 0, 3.0, "Port 9090.", True)]
    scr = [_rec("a", 3000, 2900, 1.0, "It is 3.", True),
           _rec("b", 1000, 950, 1.5, "Port 8080.", False)]
    ok, lines = gate.compare(exact, scr)
    assert ok and lines[-1] == "MECHANICS PASS"
    assert "time to first token saved: 9.50 s over 2 edited requests" in lines[-3]
    assert "geometric mean speed-up 4.24x" in lines[-3]
    assert lines[-2].startswith("semantic: right on 1/2 with the suffix cache, 2/2 with a full "
                                "re-prefill; the two agree (both right or both wrong) on 1/2; "
                                "identical text on 0/2")
    # an edited request the suffix cache did not reuse more of
    ok, _ = gate.compare(exact, [scr[0], _rec("b", 1000, 0, 3.0, "Port 9090.", True)])
    assert not ok
    ok, lines = gate.compare(exact, [scr[0], _rec("b", 999, 950, 1.5, "x", True)])
    assert not ok and "not the same prompt" in "\n".join(lines)


def test_an_arm_sends_warm_then_edited_for_each_scenario():
    sent = []

    def send(port, body):
        sent.append(body)
        return {"content": "MAX_RETRIES is 3. 9090 16 Rust 04:00 06:30",
                "reasoning": "", "finish": "stop", "prompt_tokens": 100, "cached_tokens": 50,
                "completion_tokens": 5, "ttft_s": 0.5, "wall_s": 1.0}

    out = gate.run_arm(3299, "toy", 200, send_fn=send)
    scs = gate.scenarios()
    assert [r["name"] for r in out] == [sc.name for sc in scs]
    assert len(sent) == 2 * (len(scs) + 1)  # the rehearsal first, not reported
    for k, sc in enumerate(scs, 1):
        warm, edited = sent[2 * k], sent[2 * k + 1]
        assert warm["messages"] == sc.warm and warm["max_tokens"] == 1
        assert edited["messages"] == sc.edited and edited["max_tokens"] == 200
        for body in (warm, edited):
            assert body["temperature"] == 0
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            assert body.get("prompt_cache_key", "") == sc.key
            assert ("tools" in body) == sc.tools
    assert out[1]["right"] is True  # agent-replace-asked: the reply says 3 and not 7


def test_send_reads_a_live_servers_stream():
    """The SSE reader against drinkme's own HTTP layer over the toy engine
    with the suffix cache on: usage, the cached count, a time to first
    token, and /health saying the suffix cache is on."""
    import torch
    from drinkme.serving.http import start_server
    from test_serving_suffix_cache import TOK, _cfg
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(_cfg()).eval().float()
    with env(DRINKME_SLOT_DIR="off", DRINKME_PREFILL_CHUNK=0, DRINKME_SPEC="off",
             DRINKME_SUFFIX_CACHE="1"):
        eng = HFEngine(model, TOK, model_id="toy", arm="test", meta={}, ctx=256)
    srv = start_server(eng, "127.0.0.1", 0)
    try:
        port = srv.server_address[1]
        sc = gate.Scenario("t", "", [], [], expect=[r"."], key="k")
        msgs = [{"role": "user", "content": " ".join(f"t{i}" for i in range(3, 40))}]
        with env(DRINKME_SPEC="off"):
            first = gate.send(port, gate.body_for("toy", sc, msgs, 4))
            again = gate.send(port, gate.body_for("toy", sc, msgs + [
                {"role": "user", "content": "t5 t6 t7"}], 4))
        assert first["prompt_tokens"] == 37 and first["completion_tokens"] == 4
        assert first["ttft_s"] is not None and first["finish"] == "length"
        assert again["cached_tokens"] == 37  # restored at the first prompt's end
        assert gate.health(port)["prefix_cache"] == {"slots": 1, "suffix_cache": True}
    finally:
        srv.shutdown()
