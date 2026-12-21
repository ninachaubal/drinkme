"""The text engine under every family (serving/tokenizer_engine.py): toks
where its load-time probes equal the HF tokenizer's ids, HF otherwise, and
every text-to-ids call site through it.

Toy tokenizers built here (a byte-level BPE with ChatML control tokens, the
suite's word-level tokenizer, and a BPE whose post-processor adds a BOS
under a template that refuses a system turn), each loaded through
AutoTokenizer from a directory as a checkpoint's would be. Three engines:
real toks (skipped by name when it cannot be used, failed under
DRINKME_REQUIRE_TOKS=1), a stand-in `toks` module over HF tokenizers' own
reading of the same file (always), and HF. bench/tokenizer_engine_ids.py
measures every real tokenizer on a machine.
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
import re
import sys
import threading
import types

import pytest

from drinkme import exitcodes
from drinkme.serving import checkpoint, template, tokenizer_engine
from fixtures import skip_without_toks, word_tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV = tokenizer_engine.ENV
CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
          "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
# gemma's shape: no system role (render_prompt folds it), a BOS the
# template writes itself
NO_SYSTEM = ("{{ bos_token }}{% for m in messages %}{% if m['role'] == 'system' %}"
             "{{ raise_exception('System role not supported') }}{% endif %}"
             "<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}"
             "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
CORPUS = ["The quick brown fox jumps over the lazy dog.", "def f(x):\n    return x\n",
          "system user assistant tool think", "hello world, hello again", "1234567890",
          "我们使用相同的BPE词表。", "  \n\n\t spaced  ", "What is the weather in Paris?"]
CHAT_FIXTURES = ("tests/qwen4_reference_chats.json", "bench/moe_agreement_prompts.json")


# ------------------------------------------------------------ the toys --


def _bpe_dir(root: pathlib.Path, specials: list[str], template_text: str, bos: bool) -> str:
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS, trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in specials])
    tok.add_tokens([AddedToken("<|fim_prefix|>", special=False, normalized=False)])
    cfg = {"tokenizer_class": "TokenizersBackend", "eos_token": specials[1],
           "pad_token": specials[0], "bos_token": None, "add_bos_token": False}
    if bos:
        tok.post_processor = processors.TemplateProcessing(
            single=f"{specials[0]} $A", special_tokens=[(specials[0], tok.token_to_id(specials[0]))])
        cfg.update(bos_token=specials[0], add_bos_token=True)
    root.mkdir()
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(json.dumps(cfg))
    (root / "chat_template.jinja").write_text(template_text)
    return str(root)


def _config_added(d: str) -> str:
    """The toy with one more added token named only in its
    tokenizer_config.json, which transformers adds to the tokenizer object
    and not to the file (Qwen3-8B-Base's <think>, Qwen3.5's <tts_pad>)."""
    path = os.path.join(d, "tokenizer_config.json")
    with open(os.path.join(d, "tokenizer.json"), encoding="utf-8") as f:
        n = 1 + max(a["id"] for a in json.load(f)["added_tokens"])
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["added_tokens_decoder"] = {str(n): {"content": "<tool_response>", "lstrip": False,
                                            "normalized": False, "rstrip": False,
                                            "single_word": False, "special": False}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    return d


def _padded(d: str) -> str:
    """The toy whose tokenizer.json pads (left, to a multiple of 16, as the
    Qwen3.8-27B-heretic pack's pads left) and truncates (to 4)."""
    path = os.path.join(d, "tokenizer.json")
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    spec["padding"] = {"strategy": "BatchLongest", "direction": "Left", "pad_to_multiple_of": 16,
                       "pad_id": 0, "pad_type_id": 0, "pad_token": "<|endoftext|>"}
    spec["truncation"] = {"direction": "Right", "max_length": 4, "strategy": "LongestFirst",
                          "stride": 0}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f)
    return d


@pytest.fixture(scope="module")
def toys(tmp_path_factory) -> dict[str, str]:
    """name -> a tokenizer directory."""
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    base = tmp_path_factory.mktemp("engine-toys")
    word = base / "word"
    word_tokenizer(64).save_pretrained(str(word))
    return {
        "chatml": _bpe_dir(base / "chatml", ["<|endoftext|>", "<|im_end|>", "<|im_start|>",
                                             "<think>", "</think>"], CHATML, bos=False),
        "word": str(word),
        "bos": _bpe_dir(base / "bos", ["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"],
                        NO_SYSTEM, bos=True),
        "config_added": _config_added(_bpe_dir(
            base / "config_added", ["<|endoftext|>", "<|im_end|>", "<|im_start|>"], CHATML, bos=False)),
        "padded": _padded(_bpe_dir(
            base / "padded", ["<|endoftext|>", "<|im_end|>", "<|im_start|>"], CHATML, bos=False)),
    }


def _hf(d: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(d)


class _FakeToks(types.ModuleType):
    """A stand-in `toks` module over HF tokenizers' reading of the same
    tokenizer JSON (a file, or the serialization the engine hands
    from_str). `wrong(text, add_special_tokens, ids)` returns the ids it
    gives instead; `fails` makes loading raise; `info` is what info()
    adds."""

    def __init__(self, version="0.3.3", wrong=None, fails=False, info=None):
        super().__init__("toks")
        import tokenizers

        self.__version__ = version
        self.loads = []
        outer = self

        class Tokenizer:
            @classmethod
            def from_file(cls, path):
                outer.loads.append(path)
                if fails:
                    raise RuntimeError("TOKS_E_UNSUPPORTED: not this one")
                t = cls()
                t.hf = tokenizers.Tokenizer.from_file(path)
                return t

            @classmethod
            def from_str(cls, text):
                outer.loads.append("<str>")
                if fails:
                    raise RuntimeError("TOKS_E_UNSUPPORTED: not this one")
                t = cls()
                t.hf = tokenizers.Tokenizer.from_str(text)
                t.spec = json.loads(text)
                return t

            def info(self):
                spec = getattr(self, "spec", {})
                return {"truncation": spec.get("truncation"), "padding": spec.get("padding"),
                        **(info or {})}

            def encode(self, text, add_special_tokens=True):
                ids = self.hf.encode(text, add_special_tokens=add_special_tokens).ids
                return wrong(text, add_special_tokens, ids) if wrong else ids

        self.Tokenizer = Tokenizer


def _choose(monkeypatch, d: str, fake, env: str = "", tok=None):
    monkeypatch.setitem(sys.modules, "toks", fake)
    monkeypatch.setenv(ENV, env)
    return tokenizer_engine.choose(tok if tok is not None else _hf(d), d)


# ---------------------------------------------------- the decision table --


@pytest.mark.parametrize("case, why", [
    ("missing", "toks is not installed"),
    ("old", "toks 0.3.2 is older than 0.3.3"),
    ("cannot load", "cannot load"),
    ("disagrees", "disagreed with it on"),
    ("no tokenizer.json", "no tokenizer.json in"),
    ("no backend", "has no fast backend (backend_tokenizer)"),
    ("truncation", "still sets truncation, which toks applies and HF's encode turns off"),
    ("padding", "still sets padding, which toks applies and HF's encode turns off"),
    ("splits specials", "splits special tokens"),
])
def test_where_toks_is_not_used(toys, monkeypatch, tmp_path, case, why):
    """auto falls back to the HF tokenizer and says why in its one line;
    DRINKME_TOKENIZER=toks is refused by name, never a silent fallback."""
    d = toys["chatml"]
    tok = _hf(d)
    fake = {"missing": None, "old": _FakeToks(version="0.3.2"), "cannot load": _FakeToks(fails=True),
            "disagrees": _FakeToks(wrong=lambda text, asp, ids: ids + [0] if "fox" in text else ids),
            "truncation": _FakeToks(info={"truncation": {"max_length": 8}}),
            "padding": _FakeToks(info={"padding": {"strategy": "Fixed"}})}.get(case, _FakeToks())
    if case == "no tokenizer.json":
        d = str(tmp_path)
    if case == "splits specials":
        tok.split_special_tokens = True
    if case == "no backend":
        tok = _NoBackend(tok)
    enc, line = _choose(monkeypatch, d, fake, "", tok)
    assert enc.name == "hf" and line.startswith(f"tokenizer: HF {type(tok).__name__}; ") and why in line
    monkeypatch.setenv(ENV, "toks")
    with pytest.raises(exitcodes.CantRunHere, match=f"{ENV}=toks, but .*"
                       f"{'disagree' if case == 'disagrees' else re.escape(why.split(',')[0])}"):
        tokenizer_engine.choose(tok, d)


class _NoBackend:
    """An HF tokenizer with no fast backend (a Python-only one): it encodes,
    but has no backend_tokenizer to serialize."""

    def __init__(self, tok):
        self._tok = tok

    def encode(self, text, **kw):
        return self._tok.encode(text, **kw)


def test_toks_is_taken_when_it_agrees_and_hf_when_asked(toys, monkeypatch):
    for env, want in (("", "toks"), ("auto", "toks"), ("toks", "toks"), ("hf", "hf"), (" HF ", "hf")):
        fake = _FakeToks()
        enc, line = _choose(monkeypatch, toys["chatml"], fake, env)
        assert enc.name == want, env
        if want == "toks":
            assert re.fullmatch(r"tokenizer: toks 0\.3\.3 over HF \w+'s own serialization "
                                r"\(\d+ load-time probes equal to it\)", line)
            assert fake.loads == ["<str>"]
        else:
            assert line == f"tokenizer: HF TokenizersBackend ({ENV}=hf)" and fake.loads == []
    monkeypatch.setenv(ENV, "fast")
    with pytest.raises(exitcodes.CantRunHere, match=f"{ENV}='fast' is not one of auto/toks/hf"):
        tokenizer_engine.choose(_hf(toys["chatml"]), toys["chatml"])


def test_one_boot_line_per_loaded_tokenizer(toys, monkeypatch, capsys):
    """checkpoint.tokenizer attaches the engine and writes one line."""
    monkeypatch.setitem(sys.modules, "toks", _FakeToks())
    monkeypatch.delenv(ENV, raising=False)
    tok = checkpoint.tokenizer(toys["word"], None)
    assert tokenizer_engine.attached(tok).name == "toks"
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[drinkme] tokenizer:")]
    assert len(lines) == 1 and lines[0].startswith(
        "[drinkme] tokenizer: toks 0.3.3 over HF TokenizersBackend's own serialization (")


def _file_toks(d: str):
    t, why = tokenizer_engine.load_toks(os.path.join(d, "tokenizer.json"))
    if t is None:
        skip_without_toks(f"toks cannot be used here: {why}")
    return t


def test_the_engine_runs_what_the_hf_object_runs(toys, monkeypatch):
    """transformers adds a token named only in tokenizer_config.json to the
    tokenizer object, not to the file. toks from the FILE splits the
    token's text, and the probes would keep it on HF (the first engine's
    rule kept nine tokenizers there); toks from the object's own
    serialization gives the object's one id, and auto takes it."""
    d = toys["config_added"]
    t = _file_toks(d)
    tok = _hf(d)
    text = "a <tool_response> b"
    want = tok.encode(text, add_special_tokens=False)
    assert tok.convert_tokens_to_ids("<tool_response>") in want
    assert t.encode(text, add_special_tokens=False) != want
    file_engine = tokenizer_engine.ToksEncoder(t, tok, tokenizer_engine.toks_version())
    assert tokenizer_engine.probe_differences(file_engine, tok)[0]
    monkeypatch.delenv(ENV, raising=False)
    enc, line = tokenizer_engine.choose(tok, d)
    assert enc.name == "toks" and "own serialization" in line, line
    assert enc.encode(text, add_special_tokens=False) == want


def test_a_file_that_truncates_and_pads_runs_as_hfs_encode(toys):
    """HF's encode turns the file's truncation and padding off on every
    call drinkme makes; its backend's serialization carries both until the
    first encode does, so the engine loads it with both null
    (PER_CALL_OFF). toks from the file pads and truncates; the engine gives
    HF's ids, and DRINKME_TOKENIZER=toks takes it."""
    d = toys["padded"]
    t = _file_toks(d)
    tok = _hf(d)
    assert json.loads(tok.backend_tokenizer.to_str())["padding"]["direction"] == "Left"
    spec, why = tokenizer_engine.backend_spec(tok)
    assert why is None and spec["padding"] is None and spec["truncation"] is None
    text = CORPUS[0]
    want = tok.encode(text)
    assert len(want) > 4 and t.encode(text) != want and t.info()["padding"]["direction"] == "left"
    enc, line = tokenizer_engine.choose(tok, d, "toks")
    assert enc.name == "toks" and enc.encode(text) == want
    assert enc._t.info()["truncation"] is None and enc._t.info()["padding"] is None


def test_a_file_loaded_toks_is_shared_only_where_the_file_is_what_hf_runs(toys, monkeypatch):
    """Qwen4's chat encoder hands its file-loaded toks.Tokenizer over
    (`loaded=`); toks_for shares it only where the file is the object's
    serialization (merges written as "a b" or ["a", "b"] alike), and
    otherwise loads its own (the chatml toy's object has a post-processor
    its file has not)."""
    fake = _FakeToks()
    monkeypatch.setitem(sys.modules, "toks", fake)
    for toy, shared in (("bos", True), ("chatml", False), ("config_added", False)):
        loaded = fake.Tokenizer.from_file(os.path.join(toys[toy], "tokenizer.json"))
        t, why = tokenizer_engine.toks_for(_hf(toys[toy]), toys[toy], loaded)
        assert why is None and (t is loaded) == shared, toy
    pairs = {"model": {"type": "BPE", "merges": [["a", "b"], ["ab", "c"]]}}
    assert tokenizer_engine._same_spec({"model": {"type": "BPE", "merges": ["a b", "ab c"]}}, pairs)
    assert not tokenizer_engine._same_spec({"model": {"type": "BPE", "merges": ["a b", "a bc"]}}, pairs)


# ----------------------------------------------------- negative controls --


WRONG = {
    # recognises no added token: the added tokens' own text is a probe
    "added tokens": ("chatml", lambda text, asp, ids: [i for i in ids if i < 400] + (
        [1] if any(i >= 400 for i in ids) else []), "plain:"),
    # never adds the BOS the post-processor adds: the raw prompt's encode
    "special tokens": ("bos", lambda text, asp, ids: ids[1:] if asp else ids, "special:"),
    # wrong only on text no probe string holds: the sample chats
    "chat only": ("chatml", lambda text, asp, ids: ids[:-1] if "Paris" in text else ids,
                  "chat:1"),
    # one script: the probes' multilingual line
    "one script": ("word", lambda text, asp, ids: ids + ids[-1:] if "สวัสดี" in text else ids,
                   "special:7"),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_a_wrong_engine_is_caught_by_the_probes(toys, monkeypatch, name):
    """A deliberately wrong fake engine is demoted to HF by the probe that
    covers its defect, and refused under DRINKME_TOKENIZER=toks; the same
    fake without the defect is taken (so the defect is what demoted it)."""
    toy, wrong, probe = WRONG[name]
    enc, line = _choose(monkeypatch, toys[toy], _FakeToks(wrong=wrong))
    assert enc.name == "hf" and "disagreed with it on" in line and probe in line, line
    with pytest.raises(exitcodes.CantRunHere, match=f"{ENV}=toks, but .* disagree on"):
        _choose(monkeypatch, toys[toy], _FakeToks(wrong=wrong), "toks")
    assert _choose(monkeypatch, toys[toy], _FakeToks())[0].name == "toks"


# ---------------------------------------------------------- the chat path --


def _fixture_chats() -> list[dict]:
    out = []
    for rel in CHAT_FIXTURES:
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        for c in data.get("chats") or data["prompts"]:
            kw = dict(c.get("kw") or {})
            gen = kw.pop("add_generation_prompt", True)
            out.append((c["id"], c["messages"], c.get("tools") or None, kw, gen))
    return out


def _engine(toys, monkeypatch, toy: str, engine: str):
    """A toy tokenizer with `engine` attached, as checkpoint.tokenizer would."""
    if engine == "toks":
        t, why = tokenizer_engine.load_toks(os.path.join(toys[toy], "tokenizer.json"))
        if t is None:
            skip_without_toks(f"toks cannot be used here: {why}")
    elif engine == "fake":
        monkeypatch.setitem(sys.modules, "toks", _FakeToks())
    tok = tokenizer_engine.attach(_hf(toys[toy]), toys[toy], "hf" if engine == "hf" else "toks",
                                  log=lambda _m: None)
    assert tokenizer_engine.attached(tok).name == ("hf" if engine == "hf" else "toks")
    return tok


@pytest.mark.parametrize("toy, engine", [
    ("chatml", "toks"), ("chatml", "fake"), ("chatml", "hf"), ("bos", "toks"), ("bos", "fake"),
    ("bos", "hf"), ("word", "fake"), ("word", "hf")])  # toks has no WordLevel: the test below
def test_the_chat_ids_are_apply_chat_templates(toys, monkeypatch, toy, engine):
    """Every fixture chat the toy's template accepts: render_prompt through
    the engine gives apply_chat_template(tokenize=True)'s ids (with the
    system fold where the template refuses a system turn); a chat it
    refuses is refused through the engine too."""
    tok = _engine(toys, monkeypatch, toy, engine)
    ref = _hf(toys[toy])
    rendered = 0
    for cid, messages, tools, kw, gen in _fixture_chats():
        try:
            out = template.apply_template(ref, messages, gen, {**kw, **({"tools": tools} if tools else {})},
                                          tokenize=True)
        except Exception as e:  # noqa: BLE001
            with pytest.raises(type(e)):
                template.render_prompt(tok, messages, gen, kw, tools)
            continue
        want = out if isinstance(out, list) else out["input_ids"]
        assert template.render_prompt(tok, messages, gen, kw, tools).ids == want, cid
        rendered += 1
    assert rendered >= 40


def test_a_model_toks_does_not_implement_stays_on_hf(toys, monkeypatch):
    """toks 0.3.3 loads BPE, WordPiece and Unigram models; the word-level
    toy is none of them, so auto keeps it on HF and says so, and toks asked
    for is refused."""
    t, why = tokenizer_engine.load_toks(os.path.join(toys["chatml"], "tokenizer.json"))
    if t is None:
        skip_without_toks(f"toks cannot be used here: {why}")
    monkeypatch.delenv(ENV, raising=False)
    enc, line = tokenizer_engine.choose(_hf(toys["word"]), toys["word"])
    assert enc.name == "hf" and "cannot load" in line and "TOKS_E_UNSUPPORTED" in line
    with pytest.raises(exitcodes.CantRunHere, match="cannot load"):
        tokenizer_engine.choose(_hf(toys["word"]), toys["word"], "toks")


def test_tokenizing_arguments_keep_apply_chat_template(toys, monkeypatch):
    """A render given one of apply_chat_template's tokenizing arguments
    (here truncation) keeps the HF call: its ids, not a plain encode of the
    string; sanitize_control_tokens on the tokenizer keeps it for every
    render."""
    tok = _engine(toys, monkeypatch, "chatml", "fake")
    msgs = [{"role": "user", "content": "The quick brown fox jumps over the lazy dog."}]
    full = template.render_prompt(tok, msgs).ids
    cut = template.render_prompt(tok, msgs, template_kwargs={"truncation": True, "max_length": 5}).ids
    assert len(full) > 5 and cut == full[:5]
    enc = tokenizer_engine.attached(tok)
    assert enc.encodes_rendered({}) and not enc.encodes_rendered({"max_length": 5})
    tok.sanitize_control_tokens = True
    monkeypatch.setitem(sys.modules, "toks", _FakeToks())
    enc, line = tokenizer_engine.choose(tok, toys["chatml"], "toks")
    assert not enc.encodes_rendered({}) and "chat prompts stay on apply_chat_template" in line


def test_a_text_toks_refuses_gets_hfs_answer(toys, monkeypatch):
    """A text toks will not encode (a lone surrogate, a non-str) is the HF
    tokenizer's to answer: its ids or its own exception, never toks'."""
    tok = _engine(toys, monkeypatch, "chatml", "fake")
    enc = tokenizer_engine.attached(tok)

    def refuse(text, asp, ids):
        raise UnicodeEncodeError("utf-8", text, 0, 1, "surrogates not allowed")

    enc._t.encode = lambda text, add_special_tokens=True: refuse(text, add_special_tokens, None)
    assert enc.encode("hello") == _hf(toys["chatml"]).encode("hello")
    with pytest.raises(type(_raised(lambda: _hf(toys["chatml"]).encode("a\ud800b")))):
        enc.encode("a\ud800b")


def _raised(call) -> BaseException:
    try:
        call()
    except Exception as e:  # noqa: BLE001
        return e
    raise AssertionError("did not raise")


def test_the_raw_prompt_and_the_untouched_fake(toys, monkeypatch):
    """encode() is the engine's on a tokenizer that has one, and the
    tokenizer's own encode, with the caller's arguments, on one that does
    not (the suite's fakes)."""
    tok = _engine(toys, monkeypatch, "bos", "fake")
    assert tokenizer_engine.encode(tok, "hello world") == _hf(toys["bos"]).encode("hello world")
    calls = []

    class Fake:
        def encode(self, text, **kw):
            calls.append((text, kw))
            return [7]

    assert tokenizer_engine.encode(Fake(), "x") == [7] and calls == [("x", {})]


def test_one_toks_tokenizer_serves_many_threads(toys):
    """toks documents a Tokenizer as read-only and shareable by any number
    of threads (toks/__init__.py); the HTTP server shares one. Eight
    threads encoding at once give the serial ids."""
    t, why = tokenizer_engine.load_toks(os.path.join(toys["chatml"], "tokenizer.json"))
    if t is None:
        skip_without_toks(f"toks cannot be used here: {why}")
    texts = [(c * (200 + 37 * i)) for i, c in enumerate(CORPUS)] * 4
    want = [t.encode(x) for x in texts]
    got: dict = {}

    def work(k):
        got[k] = [t.encode(x) for x in texts]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert all(got[k] == want for k in range(8))


# ------------------------------------------------------- the call sites --


# Every line under src/drinkme that turns text into ids, and why it may:
# the engines themselves, Qwen4's two BPE paths, the template call the
# engine's HF path is, and the one arm that needs a tensor.
ALLOWED = {
    ("serving/tokenizer_engine.py", "return self._tok.encode(text, add_special_tokens=add_special_tokens)"): "HFEncoder",
    ("serving/tokenizer_engine.py", "return self._t.encode(text, add_special_tokens=add_special_tokens)"): "ToksEncoder",
    ("serving/tokenizer_engine.py", "return self._hf.encode(text, add_special_tokens=add_special_tokens)"): "ToksEncoder's fallback",
    ("serving/tokenizer_engine.py", "if not same(lambda: hf.encode(text, add_special_tokens=asp),"): "the probes",
    ("serving/tokenizer_engine.py", "return enc.encode(text, **kw) if enc is not None else tok.encode(text, **kw)"): "encode()",
    ("serving/qwen4_chat.py", "return self._full.encode(text, add_special_tokens=False).ids"): "HFBpe scaffold",
    ("serving/qwen4_chat.py", "return self._data.encode(text, add_special_tokens=False).ids"): "HFBpe data",
    ("serving/qwen4_chat.py", "return self._t.encode(text, add_special_tokens=False)"): "ToksBpe scaffold",
    ("serving/qwen4_chat.py", 'return self._t.encode(text, add_special_tokens=False, added_tokens="none")'): "ToksBpe data",
    ("serving/template.py", "ids = engine.encode(text, add_special_tokens=False)"): "the chat path",
    ("serving/template.py", "return tokenizer.apply_chat_template("): "apply_template (HF path and the render)",
    ("serving/video.py", "ids = tuple(tuple(int(i) for i in self.encode(timestamp_text(t))) for t in stamps)"):
        "the engine's encode, handed in by engines._vision_for",
    ("arms.py", 'ids = tok(prompt, return_tensors="pt").input_ids.cuda()'): "a tensor: HF",
}
TEXT_TO_IDS = re.compile(r"\.(encode|encode_plus|batch_encode_plus|encode_batch|apply_chat_template)\("
                         r"|(?<![\w.])(self\.)?(tok|tokenizer|hf_tokenizer|processor)\((?!\s*\))")
NOT_A_TOKENIZER = re.compile(r"""\.encode\((["'](utf-?8|ascii|latin-?1)["']|\))|urlencode\(|_native\.encode\(|^def """)


def test_no_text_is_encoded_for_a_model_outside_the_engine():
    """A grep over src/drinkme (the vendored encoder aside): every
    text-to-ids call is tokenizer_engine.encode, or one of ALLOWED; and
    every ALLOWED line still exists (a stale entry fails too)."""
    src = ROOT / "src" / "drinkme"
    stray, seen = [], set()
    for path in sorted(glob.glob(str(src / "**" / "*.py"), recursive=True)):
        rel = os.path.relpath(path, src)
        if rel.startswith(os.path.join("serving", "vendor")):
            continue
        for n, line in enumerate(pathlib.Path(path).read_text(encoding="utf-8").splitlines(), 1):
            s = line.strip()
            if s.startswith("#") or not TEXT_TO_IDS.search(s) or NOT_A_TOKENIZER.search(s):
                continue
            if "tokenizer_engine.encode(" in s:
                continue
            if (rel, s) in ALLOWED:
                seen.add((rel, s))
            else:
                stray.append(f"{rel}:{n}: {s}")
    assert stray == [], "text encoded outside serving/tokenizer_engine.py"
    assert set(ALLOWED) - seen == set()


# ---------------------------------------------------- the dependency --


def test_toks_is_a_default_dependency_pinned_one_wheel_per_supported_python_and_platform():
    """pyproject's [project].dependencies: direct-URL wheels of the GitHub
    release (the PyPI name `toks` is another project), each pinned by
    sha256, exactly one per CPython 3.11-3.14 x (linux x86_64, linux
    aarch64, macOS arm64) and none anywhere else, where drinkme encodes
    with HF tokenizers; and no `toks` extra any more."""
    import itertools
    import tomllib

    from packaging.requirements import Requirement

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "toks" not in project.get("optional-dependencies", {})
    reqs = [r for r in map(Requirement, project["dependencies"]) if r.name == "toks"]
    url = re.compile(r"https://github\.com/actual-computer/toks/releases/download/v0\.3\.3/"
                     r"toks-0\.3\.3-cp3\d\d-cp3\d\d-[a-z0-9_.]+\.whl#sha256=[0-9a-f]{64}\Z")
    assert len(reqs) == 12 and all(url.fullmatch(r.url or "") for r in reqs)
    cells = {("linux", "x86_64"): "manylinux_2_17_x86_64", ("linux", "aarch64"): "manylinux_2_17_aarch64",
             ("darwin", "arm64"): "macosx_11_0_arm64"}
    for py, (plat, machine) in itertools.product(
            ("3.10", "3.11", "3.12", "3.13", "3.14"),
            (*cells, ("darwin", "x86_64"), ("win32", "AMD64"), ("linux", "armv7l"))):
        env = {"python_version": py, "sys_platform": plat, "platform_machine": machine}
        hit = [r.url for r in reqs if r.marker.evaluate(env)]
        if py == "3.10" or (plat, machine) not in cells:
            assert hit == [], env
        else:
            tag = "cp" + py.replace(".", "")
            assert len(hit) == 1 and f"-{tag}-{tag}-{cells[plat, machine]}" in hit[0], env


def test_the_project_builds_with_its_direct_url_dependency():
    """hatchling refuses to build a project whose dependencies hold a direct
    reference (`toks @ https://...`) unless pyproject says
    `[tool.hatch.metadata] allow-direct-references = true`. Without it
    `uv sync`, `pip install .` and `uv build` all fail, and no other test
    builds the project: the release branch could not be installed from the
    commit that added the URLs until this one. The setting is checked always;
    where hatchling is importable its own metadata validation runs too, which
    is the check a build makes."""
    import tomllib

    doc = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = doc["project"]
    deps = [*project["dependencies"],
            *(d for ds in project.get("optional-dependencies", {}).values() for d in ds)]
    assert any(" @ " in d for d in deps), "no direct reference left: this test and the setting can go"
    assert doc["build-system"]["build-backend"] == "hatchling.build"
    assert doc["tool"]["hatch"]["metadata"]["allow-direct-references"] is True
    try:
        from hatchling.metadata.core import ProjectMetadata
        from hatchling.plugin.manager import PluginManager
    except ImportError:
        return
    ProjectMetadata(str(ROOT), PluginManager()).validate_fields()
