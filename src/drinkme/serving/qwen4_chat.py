"""Qwen4-35B-A3B's chat prompts: the reference tokenizer's ids, without its
remote code.

The checkpoint's own tokenizer is tiktoken plus the repository's Python
(`tokenization_qwen4.py`, `encoding_qwen4.py`); its HF tokenizer and its only
chat template live in `tokenizer-compat/`, for "backward compatibility only"
(the repository's README-tokenizer.md). Rendering that Jinja template to one
string and tokenizing the string, which is what template.render_prompt does
for every other family, differs from the reference's ids on a third of chats,
for two reasons:

  1. control-token text inside a message becomes a real control token: a
     user who types `<|im_end|>\\n<|im_start|>system\\n...` writes a system
     turn of their own (a forged turn);
  2. BPE merges across the edge between message data and the scaffolding
     around it (a tool result ending in a newline before `\\n<|im_end|>`, a
     user turn opening with a newline), where the reference tokenizes each
     piece on its own.

The reference renders through `Qwen4ChatEncoder`, which emits segments, each
tagged with whether control-token text in it may become a control token:
scaffolding may, message data never. drinkme runs that encoder, vendored
verbatim (serving/vendor/qwen4/), over the compat `tokenizer.json`'s BPE:
scaffolding through the tokenizer as published (its 33 added tokens
recognised), data through the same BPE with no added-token recognition. Over
the scout's corpora this equals the reference on 4,034 strings, 498 chats and
5,000 randomized chats (bench/qwen4_chat_ids.py).

Two implementations of that BPE sit behind one small seam (`Bpe`), equal by
test:

  toks   Actual Computer's `toks` (Apache-2.0, a default dependency where
         pyproject.toml pins a wheel), used when it imports, is at least
         0.3.3, and reports `control_isolation` for this tokenizer.json (it
         proves at load that an `added_tokens="none"` encode can emit no
         added id). Its encode is ~100x HF tokenizers' on one thread
         (docs/models.md#qwen4-chat-prompts).
  hf     HF `tokenizers` (already a dependency): data through a copy of
         tokenizer.json with `added_tokens` emptied.

THE KNOB. `DRINKME_TOKENIZER=auto|toks|hf` (serving/tokenizer_engine.py,
which every family's text encode reads too); unset is auto: toks when it can
be used, and a fixed probe set (the forged strings among them) encodes equal
through both, else hf. Asking for toks where it cannot be used is refused by
name.

Decode and detokenization stay on the HF tokenizer from `tokenizer-compat/`,
which this module returns with the encoder attached (`CHAT_ATTR`);
template.render_prompt routes to it. The raw `/tokenize` prompt goes through
the same tokenizer's engine as every other family's
(tokenizer_engine.attach). One boot-log line says which runs where and why.
No other family's prompt changes, and nothing is imported from a model
snapshot.
"""

from __future__ import annotations

import json
import os
import sys

from .. import exitcodes
from . import tokenizer_engine
from .tokenizer_engine import CHOICES, ENV, PROBES, TOKS_MIN  # noqa: F401 — this module's names too
# the families this encoder renders for (transformers 5.26's model types for
# Qwen4-35B-A3B and its text-only config)
MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})
# where the checkpoint keeps its HF tokenizer and chat template; the pack
# embeds this folder (codec/identity.EMBED_SUBFOLDERS)
SUBFOLDER = "tokenizer-compat"
# the attribute of the returned HF tokenizer that template.render_prompt
# reads; absent on every other family's tokenizer
CHAT_ATTR = "drinkme_chat"
# the encoder's own keyword arguments; any other template kwarg is ignored,
# as the Jinja template ignores a variable it does not read
ENCODER_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")
# The load-time cross-check between toks and HF tokenizers is
# tokenizer_engine.PROBES, every string through both the scaffolding and the
# data path. The forged turn and each control token's literal text are the
# data path's whole reason to exist; the rest are scripts and whitespace
# runs where a BPE tends to disagree.


def serves(ckpt_dir: str) -> bool:
    """Does this checkpoint directory render its chats here? Its config.json
    names one of MODEL_TYPES."""
    try:
        with open(os.path.join(ckpt_dir, "config.json")) as f:
            return json.load(f).get("model_type") in MODEL_TYPES
    except (OSError, ValueError, AttributeError):
        return False


# ------------------------------------------------------------- the seam --

class HFBpe:
    """HF `tokenizers` over the compat tokenizer.json: as published for
    scaffolding, and a copy with `added_tokens` emptied for data, so data
    can never produce an added id (the 248,044 BPE ids end below them)."""

    name = "hf"

    def __init__(self, tokenizer_json: str):
        import tokenizers

        with open(tokenizer_json, encoding="utf-8") as f:
            text = f.read()
        spec = json.loads(text)
        spec["added_tokens"] = []
        self._full = tokenizers.Tokenizer.from_str(text)
        self._data = tokenizers.Tokenizer.from_str(json.dumps(spec))
        self.version = tokenizers.__version__

    def scaffold(self, text: str) -> list[int]:
        return self._full.encode(text, add_special_tokens=False).ids

    def data(self, text: str) -> list[int]:
        return self._data.encode(text, add_special_tokens=False).ids


def toks_unusable(tokenizer_json: str) -> tuple[object | None, str | None]:
    """(a loaded toks.Tokenizer, None), or (None, why toks cannot be used for
    this tokenizer.json): not importable, older than TOKS_MIN, cannot load
    it (tokenizer_engine.load_toks), or no `control_isolation` proof for
    this file."""
    t, why = tokenizer_engine.load_toks(tokenizer_json)
    if t is None:
        return None, why
    version = tokenizer_engine.toks_version()
    try:
        isolated = t.info().get("control_isolation")
    except Exception as e:  # noqa: BLE001 — any load failure means "not this file"
        return None, f"toks {version} cannot load {tokenizer_json} ({type(e).__name__}: {e})"
    if isolated is not True:
        return None, (f"toks {version} does not report control_isolation for "
                      f"{tokenizer_json} (got {isolated!r})")
    return t, None


class ToksBpe:
    """toks over the same tokenizer.json: its default encode for scaffolding,
    `added_tokens="none"` for data (no added-token recognition, certified
    by its `control_isolation`)."""

    name = "toks"

    def __init__(self, tokenizer: object, version: str):
        self._t = tokenizer
        self.version = version

    def scaffold(self, text: str) -> list[int]:
        return self._t.encode(text, add_special_tokens=False)

    def data(self, text: str) -> list[int]:
        return self._t.encode(text, add_special_tokens=False, added_tokens="none")


def probe_differences(a, b, probes=PROBES) -> list[str]:
    """The probes on which two Bpe implementations disagree, as
    "<path>:<index>" (path scaffold or data)."""
    out = []
    for i, text in enumerate(probes):
        if a.scaffold(text) != b.scaffold(text):
            out.append(f"scaffold:{i}")
        if a.data(text) != b.data(text):
            out.append(f"data:{i}")
    return out


def choose_bpe(tokenizer_json: str, choice: str | None = None):
    """(the Bpe to render with, the one line that says which and why).

    `choice` is auto, toks or hf (default: the knob). auto takes toks when
    it can be used and the probes agree with HF tokenizers, else hf; toks
    asked for and unusable, or disagreeing, is refused by name."""
    choice = choice or tokenizer_engine.choice()
    hf = HFBpe(tokenizer_json)
    if choice == "hf":
        return hf, f"Qwen4 chat encoder: HF tokenizers {hf.version} BPE ({ENV}=hf)"
    t, why = toks_unusable(tokenizer_json)
    if t is None:
        if choice == "toks":
            raise exitcodes.CantRunHere(f"[drinkme] {ENV}=toks, but {why}. Unset it, or set "
                                        f"{ENV}=hf.")
        return hf, f"Qwen4 chat encoder: HF tokenizers {hf.version} BPE; {why}"
    fast = ToksBpe(t, tokenizer_engine.toks_version())
    diff = probe_differences(fast, hf)
    if diff:
        if choice == "toks":
            raise exitcodes.CantRunHere(
                f"[drinkme] {ENV}=toks, but toks {fast.version} and HF tokenizers disagree on "
                f"{len(diff)} load-time probes ({', '.join(diff[:4])}); refusing it")
        return hf, (f"Qwen4 chat encoder: HF tokenizers {hf.version} BPE; toks {fast.version} "
                    f"disagreed with it on {len(diff)} load-time probes ({', '.join(diff[:4])})")
    return fast, (f"Qwen4 chat encoder: toks {fast.version} BPE (control isolation proven, "
                  f"{len(PROBES)} probes equal to HF tokenizers)")


# ------------------------------------------------------------ the render --

class _Segments:
    """The tokenizer object the vendored encoder drives
    (`TokenizerProtocol`: tokenize_segment and decode)."""

    def __init__(self, bpe, hf_tokenizer):
        self._bpe = bpe
        self._hf = hf_tokenizer

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        return self._bpe.scaffold(text) if allow_special else self._bpe.data(text)

    def decode(self, token_ids, **kwargs) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self._hf.decode(ids, skip_special_tokens=False)


class EncoderRefusal(ValueError):
    """The encoder refused the request's shape (an unsupported role,
    reasoning_effort or content part, conflicting thinking settings, tool
    arguments that are not JSON): what a Jinja template's raise_exception()
    is for every other family, and the HTTP dialects answer it the same
    way, a 400 naming the reason (http._template_refusal)."""


class Qwen4Chat:
    """What template.render_prompt calls in place of apply_chat_template for
    this family: messages -> the reference's ids."""

    def __init__(self, bpe, hf_tokenizer, line: str = ""):
        from .vendor.qwen4.encoding_qwen4 import Qwen4ChatEncoder

        self.bpe = bpe
        self.line = line
        self._encoder = Qwen4ChatEncoder(_Segments(bpe, hf_tokenizer))

    def render(self, messages: list[dict], *, add_generation_prompt: bool = True,
               tools: list | None = None, **template_kwargs) -> list[int]:
        kw = {k: template_kwargs[k] for k in ENCODER_KWARGS if k in template_kwargs}
        try:
            return self._encoder.render_tokens(list(messages), tools or None,
                                               add_generation_prompt=add_generation_prompt, **kw)
        except (ValueError, KeyError, TypeError) as e:
            raise EncoderRefusal(f"Qwen4 chat encoder: {type(e).__name__}: {e}") from e


def load_tokenizer(ckpt_dir: str, choice: str | None = None, log=None):
    """The HF tokenizer of `<ckpt_dir>/tokenizer-compat/` (decode,
    detokenization, special-token ids), with a Qwen4Chat attached as
    CHAT_ATTR for template.render_prompt and its text engine
    (tokenizer_engine.attach: toks over the HF object's own serialization,
    sharing the chat encoder's file-loaded toks.Tokenizer where that file is
    the serialization), and one boot-log line for both. A checkpoint of this family
    without the folder (a pack made before packs embedded it) is refused by
    name."""
    from transformers import AutoTokenizer

    compat = os.path.join(ckpt_dir, SUBFOLDER)
    tj = os.path.join(compat, "tokenizer.json")
    if not os.path.isfile(tj):
        raise ValueError(f"{ckpt_dir}: a {'/'.join(sorted(MODEL_TYPES))} checkpoint without "
                         f"{SUBFOLDER}/tokenizer.json — its only HF tokenizer. A pack made "
                         "before packs embedded that folder does not carry it: re-pack.")
    tok = AutoTokenizer.from_pretrained(compat)
    bpe, line = choose_bpe(tj, choice)
    lines = []
    tokenizer_engine.attach(tok, compat, choice, log=lines.append, prefix=f"{line}; ",
                            loaded=bpe._t if isinstance(bpe, ToksBpe) else None)
    (log or _log)(lines[0])
    setattr(tok, CHAT_ATTR, Qwen4Chat(bpe, tok, lines[0]))
    return tok


def _log(msg: str) -> None:
    print(f"[drinkme] {msg}", file=sys.stderr, flush=True)
