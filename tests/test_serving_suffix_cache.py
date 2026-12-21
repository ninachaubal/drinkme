"""Suffix cache reuse (serving/suffix_cache.py), off unless asked for. CPU, float32, no downloads: a tiny random-weight hybrid
Qwen3_5ForCausalLM (gated-DeltaNet and full-attention layers, the 27B's
classes), a tokenizer whose chat template is the messages' text, so each
test writes the exact token sequence a slot holds and a prompt parts from,
and tests/test_serving_video_prompt.py's vision toy for images.

The pins:
  * the matching rule: one anchored span for dropped reasoning, one per
    turn when every turn's reasoning goes, the minimum lengths, the anchor
    and its slack, the cap of six, and the refusals (an edited last
    message, a regeneration, another conversation, nothing to gain);
    Ratcliff/Obershelp's blocks, as difflib finds them;
  * the RoPE shift: a shifted key is the model's own rotation at the new
    position (text, arbitrary M-RoPE rows, a dense rotary with YaRN's
    scaling), a forward at shifted positions caches the shifted keys, for
    text and for an image's three rows, and `relocate` moves spans both
    ways without overwriting a row before it is read;
  * the engine: off, nothing plans and every request is plain prefix reuse;
    on, the reuse counts, the line, the moved keys in the slot, the
    linear-attention state the tail starts from, the draft head, images in
    a span (no tower run), the fit charge, the cold tier and the bench
    never seeing it, and the toy's agreement with a full recompute.
"""

from __future__ import annotations

import difflib
import random

import numpy as np
import pytest
import torch

from drinkme.serving import ctx_checkpoints as cc
from drinkme.serving import metrics, prefill, suffix_cache as sc
from drinkme.serving.engine import GenerationRequest, SampleParams, complete
from drinkme.serving.engines import HFEngine

from test_serving_mtp import _fill_random, _torch_chunk_on_cpu  # noqa: F401 — fixture by name
from test_serving_prefill_bound import env

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

V = 96


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    for k in (sc.ENV, cc.ENV, cc.MEDIA_ENV, "DRINKME_PREFIX_SLOTS", "DRINKME_SPEC"):
        monkeypatch.delenv(k, raising=False)


def _cfg(layers=("linear_attention", "full_attention", "linear_attention", "full_attention")):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=len(layers),
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_conv_kernel_dim=4, layer_types=list(layers), max_position_embeddings=1024,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True,
                         "partial_rotary_factor": 0.25},
        tie_word_embeddings=False, eos_token_id=None, pad_token_id=None)


def _tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({f"t{i}": i for i in range(V)}, unk_token="t0"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="t0")
    # the prompt IS the messages' text: a test writes the exact ids
    tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    return tok


TOK = _tokenizer()


@pytest.fixture(scope="module")
def toy():
    """(model, head): a 4-layer hybrid, and an MTP head over it."""
    from drinkme.serving import mtp
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cfg = _cfg()
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval().float()
    for p in model.parameters():
        p.requires_grad_(False)
    head = _fill_random(mtp.MTPHead(cfg, model), seed=1).eval()
    mtp.install_deltanet_capture(model)
    return model, head


@pytest.fixture(scope="module")
def sharp():
    """An 8-layer hybrid in the 27B's 3:1 linear:full pattern, its matrices
    scaled 8x so a random toy's next-token distribution is not near
    uniform: the agreement measurement's model."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cfg = _cfg(("linear_attention",) * 3 + ("full_attention",)
               + ("linear_attention",) * 3 + ("full_attention",))
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval().float()
    with torch.no_grad():
        for p in model.parameters():
            p.requires_grad_(False)
            if p.dim() == 2:
                p.mul_(8)
    return model


def engine(model, *, on=True, slots=1, chunk=0, head=None, ctx=1024, pass_tokens=0,
           linear="snapshot", **kw):
    """An engine over the toy. A forward is priced at nothing by default
    (DRINKME_SUFFIX_CACHE_PASS_TOKENS=0): the toy's spans are tens of
    tokens, and the rule tests pin the price on its own. The linear layers
    take the paper's snapshot by default (DRINKME_SUFFIX_CACHE_LINEAR): the
    mechanics tests pin it, and carry's 32-token margin would eat the toy's
    spans; THE LINEAR LAYERS, CARRY below tests the default."""
    with env(DRINKME_PREFILL_CHUNK=chunk, DRINKME_PREFIX_SLOTS=slots, DRINKME_SLOT_DIR="off",
             DRINKME_SUFFIX_CACHE="1" if on else None,
             DRINKME_SUFFIX_CACHE_PASS_TOKENS=pass_tokens,
             DRINKME_SUFFIX_CACHE_LINEAR=linear):
        return HFEngine(model, TOK, model_id="toy", arm="test", meta={}, ctx=ctx,
                        mtp_head=head, **kw)


def text(ids) -> str:
    return " ".join(f"t{i}" for i in ids)


def ask(eng, ids, n=1, spec="off", key="c"):
    """One request whose prompt is `ids`, as one user message. It names its
    conversation (`key`) because its one message is the whole prompt: an
    edit changes its first user message, which a keyless request's slot is
    told by (suffix_cache.py, WHOSE SLOT)."""
    with env(DRINKME_SPEC=spec):
        return complete(eng, GenerationRequest([{"role": "user", "content": text(ids)}],
                                               SampleParams(temperature=0.0, max_tokens=n),
                                               conversation=key))


def seq(rnd, n):
    return [rnd.randrange(3, V) for _ in range(n)]


class Logits:
    """Every prefill's last-row logits (a middle's prefill returns none)."""

    def __init__(self, monkeypatch):
        self.rows = []
        real = prefill.run

        def wrapped(*a, **kw):
            out = real(*a, **kw)
            if out is not None:
                self.rows.append(out.detach().clone())
            return out

        monkeypatch.setattr(prefill, "run", wrapped)


def suffix_lines(err: str) -> list[str]:
    return [x for x in err.splitlines() if "suffix cache" in x and "[drinkme.engine]" in x]


# ------------------------------------------------------- THE MATCHING RULE --

R = random.Random(5)
P, REASON, ANSWER, TAIL = seq(R, 40), seq(R, 120), seq(R, 30), seq(R, 12)


def test_dropped_reasoning_leaves_one_anchored_span():
    """A client that drops `reasoning_content`: the slot is the prompt, the
    reasoning and the answer; the next prompt has the answer right after
    the prompt, then a new turn. One span, the answer, at the slot's end,
    shifted left by the reasoning's length; the tail is prefilled."""
    old, new = P + REASON + ANSWER, P + ANSWER + TAIL
    p, why = sc.plan(old, new, len(new), 40, 36, linear=True)
    assert why == "" and p.spans == [(160, 40, 30)]
    assert (p.prefix, p.surviving, p.reused, p.prefilled, p.tail) == (40, 30, 70, 12, 70)
    assert p.anchored and p.dropped == 0 and p.middles() == []
    assert list(p.segments()) == [("span", 160, 40, 30)]


def test_every_turns_reasoning_dropped_gives_a_span_per_turn():
    """preserve_thinking false at a new user turn: each assistant turn of
    the finished tool loop loses its reasoning at once."""
    r = random.Random(6)
    t1, t2, ans = seq(r, 50), seq(r, 70), seq(r, 20)
    r1, r2 = seq(r, 90), seq(r, 60)
    gap = seq(r, 3)  # what the template writes where the reasoning was
    old = P + r1 + t1 + r2 + t2 + r2[:5] + ans
    new = P + gap + t1 + t2 + ans + TAIL
    p, _ = sc.plan(old, new, len(new), 40, 0, linear=True)
    assert [(q, pp, L) for q, pp, L in p.spans] == [
        (130, 43, 50), (240, 93, 70), (315, 163, 20)]
    assert p.middles() == [(40, 43)] and p.tail == 183 and p.prefilled == 3 + 12


def test_a_span_needs_sixteen_tokens_and_the_anchor_eight():
    r = random.Random(7)
    keep = seq(r, 60)
    for n, found in ((15, False), (16, True)):
        mid = seq(r, n)
        old = P + seq(r, 30) + mid + seq(r, 30) + keep
        new = P + mid + seq(r, 7) + keep + TAIL
        p, _ = sc.plan(old, new, len(new), 40, 0, linear=True)
        assert any(L == n for _q, _p, L in p.spans) == found
    for n, ok in ((7, False), (8, True)):
        end = seq(r, n)
        old = P + seq(r, 50) + keep + seq(r, 40) + end
        new = P + keep + seq(r, 3) + end + TAIL
        p, why = sc.plan(old, new, len(new), 40, 0, linear=True)
        assert (p is not None) == ok, why
        if ok:
            assert p.spans[-1] == (len(old) - n, 40 + 60 + 3, n)


def test_the_anchor_may_stop_short_of_the_slot_end_by_the_slack_only():
    """A trimmed trailing newline: the slot's last tokens (up to
    TAIL_SLACK) may be missing from the prompt, and they stay in the
    linear state (`dropped`); one more and the plan is refused."""
    for cut, ok in ((sc.TAIL_SLACK, True), (sc.TAIL_SLACK + 1, False)):
        old = P + REASON + ANSWER
        new = P + ANSWER[:30 - cut] + TAIL
        p, why = sc.plan(old, new, len(new), 40, 0, linear=True)
        assert (p is not None) == ok, why
        if ok:
            assert p.dropped == cut and p.spans == [(160, 40, 30 - cut)]
        else:
            assert "last 8 tokens are not in the prompt" in why


def test_an_edited_last_message_or_a_regeneration_is_refused():
    """The slot ends in the old reply; a prompt without it would be
    answered with the old reply in the recurrent state. A pure
    full-attention model has no such state: the span is used there."""
    msg, gen, reply = seq(R, 60), seq(R, 4), seq(R, 40)
    old = P + msg + gen + reply
    edited = P + seq(R, 5) + msg + gen
    p, why = sc.plan(old, edited, len(edited), 40, 0, linear=True)
    assert p is None and "linear-attention state" in why
    p, why = sc.plan(old, edited, len(edited), 40, 0, linear=False)
    # the prompt's last token is always prefilled, so its logits are computed
    assert p is not None and p.spans == [(40, 45, 63)] and not p.anchored
    regen = P + msg + gen
    p, why = sc.plan(old, regen, len(regen), len(regen), 0, linear=True)
    assert p is None and why == "the prompt ends inside the slot's common prefix"


def test_at_most_six_spans_the_anchor_and_the_longest():
    r = random.Random(8)
    pieces = [seq(r, 16 + 3 * k) for k in range(8)]
    old, new = list(P), list(P)
    for piece in pieces:
        old += seq(r, 5) + piece
        new += seq(r, 2) + piece
    new += TAIL
    p, _ = sc.plan(old, new, len(new), 40, 0, linear=True)
    lengths = sorted(L for _q, _p, L in p.spans)
    assert len(p.spans) == sc.MAX_SPANS
    # the anchor (the last, 37 long) and the five longest of the rest
    assert lengths == [22, 25, 28, 31, 34, 37]
    q, pp, L = p.spans[-1]
    assert q + L == len(old)
    # the one dropped from the middle is prefilled
    assert p.prefilled == len(new) - p.reused


@pytest.mark.parametrize("case", ["extends", "nothing to gain", "a tenth of the cost"])
def test_refusals(case):
    if case == "extends":
        old = P + ANSWER
        p, why = sc.plan(old, old + TAIL, len(old) + 12, len(old), len(old), linear=True)
        assert why == "the prompt extends the slot"
    elif case == "nothing to gain":
        old, new = P + REASON + ANSWER, P + ANSWER + TAIL
        p, why = sc.plan(old, new, len(new), 40, 70 - sc.MIN_GAIN + 1, linear=True)
        assert why.startswith("not worth it: 12 tokens to prefill in 1 forward, against "
                              "prefix reuse's 27 in 1, at 0 tokens a forward")
    else:
        # 34 tokens' worth saved of the plain path's 546: under a tenth
        old = P[:4] + REASON + ANSWER
        new = P[:4] + seq(R, 500) + ANSWER + TAIL
        p, why = sc.plan(old, new, len(new), 4, 0, linear=True)
        assert why == ("not worth it: 512 tokens to prefill in 2 forwards, against prefix "
                       "reuse's 546 in 1, at 0 tokens a forward")
    assert p is None


def test_images_match_only_their_own_key():
    """An image's run is its content key (negative), so a span never
    crosses into another image of the same size."""
    img_a, img_b = [-11] * 24, [-12] * 24
    old = P + REASON + img_a + ANSWER
    p, _ = sc.plan(old, P + img_a + ANSWER + TAIL, 106, 40, 0, linear=True)
    assert p.spans == [(160, 40, 54)]
    p, _ = sc.plan(old, P + img_b + ANSWER + TAIL, 106, 40, 0, linear=True)
    assert p.spans == [(184, 64, 30)]


@pytest.mark.parametrize("seed", range(6))
def test_the_blocks_are_ratcliff_obershelps(seed):
    """Every common run of 16 or more tokens difflib's matcher finds, in
    the same places: the longest first, then each side of it."""
    r = random.Random(seed)
    base = seq(r, 400)
    a, b = list(base), list(base)
    for _ in range(6):  # deletions, insertions and replacements
        i = r.randrange(len(a))
        a[i:i + r.randrange(1, 30)] = seq(r, r.randrange(0, 30))
        j = r.randrange(len(b))
        b[j:j + r.randrange(1, 30)] = seq(r, r.randrange(0, 30))
    big = [x + 1000 * k for k, x in enumerate(a)]  # an alphabet with no ties
    big_b = []
    for x in b:
        big_b.append(big[a.index(x)] if x in a else x + 10 ** 6)
    want = [tuple(m) for m in difflib.SequenceMatcher(None, big, big_b, autojunk=False)
            .get_matching_blocks() if m.size >= sc.MIN_SPAN]
    assert sc.matching_blocks(big, big_b, 0, len(big), 0, len(big_b)) == want


def test_matching_scales_to_a_long_slot():
    r = random.Random(9)
    old = seq(r, 60_000)
    new = old[:20_000] + seq(r, 50) + old[20_400:] + seq(r, 300)
    p, why = sc.plan(old, new, len(new), 20_000, 20_000, linear=True)
    assert p.spans == [(20_400, 20_050, 39_600)] and p.prefilled == 350


# ------------------------------------------------------------- THE SHIFT --


def _attn(model):
    """The first full-attention layer's attention module and its index."""
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn"):
            return i, layer.self_attn
    raise AssertionError("no full-attention layer")


def _model_keys(model, h, pos):
    """The keys the model's own attention caches for hidden states h
    [1, n, H] at rotary positions pos ([R, n] numpy)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    _i, attn = _attn(model)
    shape = (*h.shape[:-1], -1, attn.head_dim)
    k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
    t = torch.from_numpy(pos)
    pid = t if t.shape[0] == 1 else t.view(t.shape[0], 1, -1)
    cos, sin = model.model.rotary_emb(h, pid)
    _q, k = apply_rotary_pos_emb(k, k, cos, sin)
    return k


def test_a_shifted_key_is_the_models_own_rotation_at_the_new_position(toy):
    """Text (one row, the same shift on t/h/w) and arbitrary M-RoPE rows
    with a different shift on each axis, as a vision token's are: the
    shifted key equals the model's own key at the new rows to float32
    rounding, the partial rotary's untouched dims bit for bit."""
    model, _ = toy
    torch.manual_seed(3)
    h = torch.randn(1, 37, model.config.hidden_size)
    rot = model.model.rotary_emb
    old = np.arange(5, 42, dtype=np.int64)[None]
    for new in (old + 300, old - 5):
        cd, sd = sc.shift_trig(rot, old, new, "cpu")
        got = sc.shift_keys(_model_keys(model, h, old), cd, sd)
        want = _model_keys(model, h, new)
        torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-5)
    rng = np.random.default_rng(0)
    old3 = rng.integers(0, 400, size=(3, 37))
    new3 = old3 + np.array([[17], [-3], [250]])
    cd, sd = sc.shift_trig(rot, old3, new3, "cpu")
    got = sc.shift_keys(_model_keys(model, h, old3), cd, sd)
    want = _model_keys(model, h, new3)
    torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-5)
    rd = cd.shape[-1]
    assert rd == 8  # head_dim 32 x partial_rotary_factor 0.25
    assert torch.equal(got[..., rd:], _model_keys(model, h, old3)[..., rd:])


def test_a_dense_rotary_with_yarn_scaling_shifts_too():
    """Qwen3's one-row rotary, with YaRN's attention_scaling != 1 folded
    into cos and sin (divided back out of the shift)."""
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import (Qwen3RotaryEmbedding,
                                                          apply_rotary_pos_emb)

    cfg = Qwen3Config(hidden_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                      max_position_embeddings=4096,
                      rope_parameters={"rope_type": "yarn", "factor": 4.0, "rope_theta": 10000.0,
                                       "original_max_position_embeddings": 1024})
    rot = Qwen3RotaryEmbedding(cfg)
    assert rot.attention_scaling != 1.0
    k = torch.randn(1, 1, 20, 32)
    x = torch.empty(0)

    def at(pos):
        cos, sin = rot(x, torch.from_numpy(pos))
        return apply_rotary_pos_emb(k, k, cos, sin)[1]

    old = np.arange(100, 120, dtype=np.int64)[None]
    new = old + 2000
    cd, sd = sc.shift_trig(rot, old, new, "cpu")
    torch.testing.assert_close(sc.shift_keys(at(old), cd, sd), at(new), atol=2e-5, rtol=1e-4)


def _first_full_keys(model, cache):
    i, _ = _attn(model)
    layer = cache.layers[i]
    return layer.keys[:, :, :layer.live].clone()


def test_a_forward_at_shifted_positions_caches_the_shifted_keys(toy):
    """The whole sequence moved by d: attention under RoPE sees only
    relative positions, so every hidden state is the same and each cached
    key is the old one rotated by d. The engine's cache, the model's
    forward, nothing else."""
    from drinkme.serving.kvcache import LiveStaticCache

    model, _ = toy
    ids = torch.tensor([seq(random.Random(1), 30)])
    n, d = 30, 211
    keys = []
    for off in (0, d):
        cache = LiveStaticCache(config=model.config, max_cache_len=64)
        pos = torch.arange(off, off + n).view(1, 1, -1).expand(4, 1, -1).clone()
        pos[0] = torch.arange(n)  # row 0: the sequence index the mask reads
        with torch.inference_mode():
            model(ids, past_key_values=cache, use_cache=True, position_ids=pos,
                  cache_position=torch.arange(n))
        keys.append(_first_full_keys(model, cache))
    old = np.arange(n, dtype=np.int64)[None]
    cd, sd = sc.shift_trig(model.model.rotary_emb, old, old + d, "cpu")
    torch.testing.assert_close(sc.shift_keys(keys[0], cd, sd), keys[1], atol=1e-5, rtol=1e-4)


@pytest.fixture(scope="module")
def vmodel():
    """tests/test_serving_video_prompt.py's served vision toy (text model
    with the tower attached), built the same way."""
    from test_serving_video_prompt import config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration)

    cfg = config()
    torch.manual_seed(0)
    ref = Qwen3_5ForConditionalGeneration(cfg).eval().float()
    model = Qwen3_5ForCausalLM(cfg.text_config).eval().float()
    model.load_state_dict({k.replace("model.language_model.", "model."): v
                           for k, v in ref.state_dict().items()
                           if not k.startswith("model.visual.")}, strict=True)
    model.model.visual = ref.model.visual
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@pytest.fixture(scope="module")
def vmodel_first_full():
    """The vision toy with its layers reordered, full attention first (and a
    second full layer after the linear one), so the first layer's keys are
    context-free."""
    from test_serving_video_prompt import config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration)

    cfg = config()
    cfg.text_config.layer_types = ["full_attention", "linear_attention", "full_attention"]
    cfg.text_config.num_hidden_layers = 3
    torch.manual_seed(0)
    ref = Qwen3_5ForConditionalGeneration(cfg).eval().float()
    model = Qwen3_5ForCausalLM(cfg.text_config).eval().float()
    model.load_state_dict({k.replace("model.language_model.", "model."): v
                           for k, v in ref.state_dict().items()
                           if not k.startswith("model.visual.")}, strict=True)
    model.model.visual = ref.model.visual
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_an_images_tokens_shift_on_all_three_rows(vmodel):
    """An image prompt moved by d on every M-RoPE row (what moving the
    image does: its start s moves, its (t, h, w) offsets do not): each
    vision token's cached key is the old one rotated per axis."""
    from drinkme.serving.image_prompt import ImagePrompt
    from drinkme.serving.kvcache import LiveStaticCache
    from test_serving_video_prompt import TOWER, image, rendered, user

    model = vmodel
    ip = ImagePrompt(rendered([user("hello", "I", "the quick brown fox")]),
                     (image(24, 16, 3),), TOWER, model)
    s, e, _img = ip.runs[0]
    assert len({tuple(ip.pos4[1:, k]) for k in range(s, e)}) == e - s  # 3-D, distinct
    n, d = ip.n, 97
    keys = []
    with torch.inference_mode():
        x = ip.embeds(model.model, 0, n, "cpu")
        for off in (0, d):
            cache = LiveStaticCache(config=model.config, max_cache_len=64)
            pos = torch.from_numpy(ip.pos4.copy()).view(4, 1, n)
            pos[1:] += off
            model(inputs_embeds=x, past_key_values=cache, use_cache=True, position_ids=pos,
                  cache_position=torch.arange(n))
            keys.append(_first_full_keys(model, cache))
    old = ip.pos4[1:]
    cd, sd = sc.shift_trig(model.model.rotary_emb, old, old + d, "cpu")
    torch.testing.assert_close(sc.shift_keys(keys[0], cd, sd), keys[1], atol=1e-5, rtol=1e-4)


def test_relocate_moves_spans_both_ways_without_overwriting_a_row_unread(toy):
    """Overlapping moves left and right, a span that stays put but whose
    rows change, in copies of 3 rows: each moved row is the old row
    shifted, every value row is copied, the full layers are rewound to the
    prefix and `advance` takes the rows in."""
    from drinkme.serving.kvcache import LiveStaticCache

    model, _ = toy
    cache = LiveStaticCache(config=model.config, max_cache_len=128)
    with torch.inference_mode():
        model(torch.tensor([seq(random.Random(2), 100)]), past_key_values=cache,
              use_cache=True, cache_position=torch.arange(100))
    full = sc.full_layers(cache)
    before = [(layer.keys.clone(), layer.values.clone()) for layer in full]
    # (q, p, L): right by 7 over itself, left by 9 over itself, left far
    spans = [(10, 17, 20), (50, 41, 25), (90, 70, 10)]
    old_rows = sc.Rows(np.stack([np.arange(100)] * 3) + np.array([[0], [1], [2]]), 2)
    rot = model.model.rotary_emb
    with torch.inference_mode():  # where the engine runs it: the cache is an inference tensor
        sc.relocate(cache, spans, old_rows, None, rot, prefix=5, three=True, rows=3)
    for (k0, v0), layer in zip(before, full):
        assert layer.live == 5 and int(layer.cumulative_length) == 5
        for q, p, L in spans:
            op = sc.rows_of(old_rows, q, L, True)
            np_ = sc.rows_of(None, p, L, True)
            cd, sd = sc.shift_trig(rot, op, np_, "cpu")
            assert torch.equal(layer.values[:, :, p:p + L], v0[:, :, q:q + L])
            torch.testing.assert_close(layer.keys[:, :, p:p + L],
                                       sc.shift_keys(k0[:, :, q:q + L], cd, sd),
                                       atol=0, rtol=0)
        assert torch.equal(layer.keys[:, :, :5], k0[:, :, :5])
    sc.advance(cache, 12)
    assert all(layer.live == 17 == int(layer.cumulative_length) for layer in full)


def test_the_linear_layers_count_where_the_full_layers_stand_through_a_reuse(toy):
    """transformers 5.26 takes the text positions from Cache.get_seq_length,
    which reads layer 0: a linear layer here, counting its tokens in
    cumulative_length_linear. Each step of a reuse that moves the full
    layers (relocate's rewind to the prefix, advance, restore_linear) moves
    every linear layer's count to where they stand: the middles and the
    tail are prefilled at their own positions, as 5.19's cache_position
    put them."""
    from drinkme.serving.kvcache import LiveStaticCache

    model, _ = toy
    cache = LiveStaticCache(config=model.config, max_cache_len=128)
    with torch.inference_mode():
        model(torch.tensor([seq(random.Random(2), 60)]), past_key_values=cache,
              use_cache=True, cache_position=torch.arange(60))
        snap = cc.snapshot(cache, -1)
        sc.relocate(cache, [(30, 34, 20)], None, None, model.model.rotary_emb, prefix=10,
                    three=False)
    linear = [layer for layer, k in zip(cache.layers, cc.kinds(cache)) if k == cc.LINEAR]
    assert linear and cc.kinds(cache)[0] == cc.LINEAR

    def counts():
        return {int(layer.cumulative_length_linear) for layer in linear} | {int(cache.get_seq_length())}

    assert counts() == {10}
    sc.advance(cache, 24)
    assert counts() == {34} and cc.length(cache) == 34
    with torch.inference_mode():
        sc.restore_linear(cache, snap)
    assert counts() == {34}


# ------------------------------------------------------------ THE ENGINE --


def conversation(seed=11):
    """(old, new): a slot of prompt + reasoning + answer, and the next
    prompt with the reasoning gone and a new turn after the answer."""
    r = random.Random(seed)
    p, reason, answer, tail = seq(r, 40), seq(r, 60), seq(r, 50), seq(r, 10)
    return p + reason + answer, p + answer + tail


def test_off_nothing_plans_and_every_request_is_the_exact_path(toy, monkeypatch, capsys):
    """With the flag off the planner is never reached, the boot and
    request lines say nothing, /health has no new key, and the parted
    prompt is served by plain prefix reuse."""
    model, _ = toy

    def boom(*a, **kw):
        raise AssertionError("the suffix cache planned with the flag off")

    monkeypatch.setattr(sc, "plan", boom)
    monkeypatch.setattr(sc, "relocate", boom)
    eng = engine(model, on=False)
    old, new = conversation()
    ask(eng, old)
    r = ask(eng, new, n=4)
    out = capsys.readouterr()
    assert "suffix cache" not in out.out + out.err
    assert eng.prefix_cache_state() == {"slots": 1}
    assert not eng._scr and eng._scr_bytes == 0
    assert r.cached_tokens == 0  # no checkpoint at or below the 40-token prefix
    with env(DRINKME_SUFFIX_CACHE="garbage", DRINKME_SLOT_DIR="off"):
        assert not HFEngine(model, TOK, model_id="toy", arm="test", meta={}, ctx=256)._scr
    assert "is not 1 or 0 — the suffix cache stays off" in capsys.readouterr().err


def test_requests_it_does_not_serve_are_bit_for_bit_the_exact_paths(toy, monkeypatch):
    """With the flag on, a request it declines (an extension, a first
    turn) runs exactly what the flag-off engine runs: the same logits."""
    model, _ = toy
    seen = {}
    for on in (False, True):
        logits = Logits(monkeypatch)
        eng = engine(model, on=on)
        old, new = conversation()
        ask(eng, old)
        ask(eng, old + seq(random.Random(4), 9), n=3)
        seen[on] = logits.rows
        monkeypatch.undo()
    assert len(seen[True]) == len(seen[False]) == 2
    assert all(torch.equal(a, b) for a, b in zip(seen[True], seen[False]))


def test_dropped_reasoning_reuses_the_answer_and_prefills_the_rest(toy, capsys):
    model, _ = toy
    eng = engine(model)
    old, new = conversation()
    ask(eng, old)
    key = metrics._key({"event": "suffix"})
    before = metrics.SLOT_EVENTS.snapshot().get(key, 0)
    r = ask(eng, new, n=4)
    assert r.cached_tokens == 40 + 50 and r.prompt_tokens == 100
    err = capsys.readouterr().err
    line, = [x for x in suffix_lines(err) if "reused" in x]
    assert line.startswith("[drinkme.engine] suffix cache: reused 50 surviving tokens in 1 span, "
                           "prefilled 10 in 1 forward (common prefix 40 of 100")
    assert "prefix reuse alone would have reused 0" in line and line.endswith(")")
    assert "prefix cache: reused" not in err
    slot = eng._slots[0]
    assert slot.approx_at == 40 and slot.ids[:100] == new
    assert metrics.SLOT_EVENTS.snapshot()[key] == before + 1
    # one line per request: the next turn extends it
    ask(eng, slot.ids + seq(random.Random(3), 5))
    lines = suffix_lines(capsys.readouterr().err)
    assert lines == ["[drinkme.engine] suffix cache: not used — the prompt extends the slot"]


def test_the_slot_holds_the_moved_keys_and_the_tail_starts_from_the_old_end_state(
        toy, monkeypatch):
    """After the move the full layers hold each span's old keys rotated to
    the new rows, and its values as they were; every middle and the tail
    start from the linear-attention state the slot had at its end, so the
    middles' writes into it are discarded."""
    model, _ = toy
    eng = engine(model)
    r = random.Random(12)
    p, r1, s1, r2, s2, tail = seq(r, 30), seq(r, 40), seq(r, 30), seq(r, 20), seq(r, 40), seq(r, 8)
    old = p + r1 + s1 + r2 + s2
    gap1, gap2 = seq(r, 6), seq(r, 9)
    new = p + gap1 + s1 + gap2 + s2 + tail
    ask(eng, old)
    cache = eng._slots[0].cache
    full = sc.full_layers(cache)
    kept = [(layer.keys.clone(), layer.values.clone()) for layer in full]
    end_state = cc.snapshot(cache, -1)
    starts = []
    real = prefill.run

    def spy(model_, ids, start, cache_, *a, **kw):
        lin = [layer for layer, k in zip(cache_.layers, cc.kinds(cache_)) if k == cc.LINEAR]
        starts.append((start, kw.get("end"), [layer.recurrent_states[0].clone() for layer in lin],
                       [layer.conv_states[0].clone() for layer in lin]))
        return real(model_, ids, start, cache_, *a, **kw)

    monkeypatch.setattr(prefill, "run", spy)
    res = ask(eng, new)
    assert res.cached_tokens == 30 + 30 + 40
    # two middles and the tail, each from the slot's end state
    assert [(a, b) for a, b, _r, _c in starts] == [(30, 36), (66, 75), (115, None)]
    want = [st for _i, st in sorted(end_state.layers.items())]
    for _a, _b, recs, convs in starts:
        for rec, conv, st in zip(recs, convs, want):
            assert torch.equal(rec, st[0][1]) and torch.equal(conv, st[0][0])
    rot = model.model.rotary_emb
    for (k0, v0), layer in zip(kept, full):
        for q, pp, L in ((70, 36, 30), (120, 75, 40)):
            cd, sd = sc.shift_trig(rot, sc.rows_of(None, q, L, True),
                                   sc.rows_of(None, pp, L, True), "cpu")
            assert torch.equal(layer.values[:, :, pp:pp + L], v0[:, :, q:q + L])
            assert torch.equal(layer.keys[:, :, pp:pp + L], sc.shift_keys(k0[:, :, q:q + L], cd, sd))


@pytest.mark.parametrize("chunk", [0, 7])
def test_a_draft_head_speculates_over_a_suffix_served_prompt(toy, chunk):
    """MTP after a suffix-cache reuse: the head is seeded from the middles
    and the tail (the moved spans are holes in its history, which cost
    acceptance only), and the transcript is the serial one, or parts from
    it at a near-tie (tests/spec_agree.py)."""
    import spec_agree
    from drinkme.serving import engines as engines_mod

    model, head = toy
    r = random.Random(13)
    p, r1, s1, r2, s2, tail = seq(r, 30), seq(r, 40), seq(r, 30), seq(r, 20), seq(r, 40), seq(r, 8)
    old, new = p + r1 + s1 + r2 + s2, p + seq(r, 4) + s1 + s2 + tail
    out = {}
    for spec in ("off", "mtp"):
        eng = engine(model, head=head, chunk=chunk)
        ask(eng, old, spec=spec)
        picks, rows, restore = spec_agree.capture(engines_mod)
        try:
            res = ask(eng, new, n=12, spec=spec)
        finally:
            restore()
        assert res.cached_tokens == 30 + 30 + 40
        out[spec] = (spec_agree.ordered_ids(picks), rows)
    spec_agree.assert_agrees_or_forks_at_a_near_tie(out["off"][0], out["mtp"][0],
                                                    out["off"][1], out["mtp"][1])


def _cold_slot(model, msgs, images=(), **kw):
    """A fresh engine's slot after prefilling `msgs` cold: the full
    recompute the suffix cache approximates."""
    from test_serving_video_prompt import TOWER, VIS

    with env(DRINKME_PREFILL_CHUNK=0, DRINKME_PREFIX_SLOTS=1, DRINKME_SLOT_DIR="off"):
        eng = HFEngine(model, kw.pop("tok"), model_id="toy", arm="test", meta={}, ctx=256,
                       **({"vision": VIS, "tower": TOWER} if images else {}))
    complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=1),
                                    images=tuple(images)))
    return eng._slots[0].cache


@pytest.mark.parametrize("kind", ["text", "image", "dense"])
def test_the_first_layers_moved_keys_and_values_are_a_full_recomputes(vmodel_first_full, kind):
    """End to end, the exact part of the claim: the first layer's keys and
    values are a function of the token and its position alone, so when it
    is a full-attention layer the moved span's rows there must equal a cold
    prefill's of the new prompt, to float32 rounding. Text on a hybrid
    whose first layer is full attention, an image inside the span on the
    same layout (its M-RoPE rows), and a dense Qwen3. Deeper layers differ:
    that is the staleness the approximation accepts."""
    from test_serving_video_prompt import TOK as VTOK, image, user

    long_text = " ".join([VWORDS] * 3)
    if kind == "dense":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        cfg = Qwen3Config(vocab_size=V, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=32, max_position_embeddings=1024, tie_word_embeddings=False)
        torch.manual_seed(0)
        model, tok, imgs = Qwen3ForCausalLM(cfg).eval().float(), TOK, ()
        r = random.Random(19)
        p, reason, keep = seq(r, 20), seq(r, 40), seq(r, 60)
        old = [{"role": "user", "content": text(p + reason + keep)}]
        new = [{"role": "user", "content": text(p + keep + seq(r, 6))}]
    else:
        model, tok = vmodel_first_full, VTOK
        imgs = (image(24, 16, 3),) if kind == "image" else ()
        parts = ("I",) if imgs else ()
        old = [user("hello world " + " ".join(["seconds"] * 30), *parts, long_text)]
        new = [user("hello world", *parts, long_text), {"role": "assistant", "content": "the fox"}]
    from test_serving_video_prompt import TOWER, VIS

    with env(DRINKME_PREFILL_CHUNK=0, DRINKME_PREFIX_SLOTS=1, DRINKME_SLOT_DIR="off",
             DRINKME_SUFFIX_CACHE="1", DRINKME_SUFFIX_CACHE_PASS_TOKENS=0,
             DRINKME_SUFFIX_CACHE_LINEAR="snapshot"):
        eng = HFEngine(model, tok, model_id="toy", arm="test", meta={}, ctx=256,
                       **({"vision": VIS, "tower": TOWER} if imgs else {}))

    def go(msgs):
        return complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=1),
                                               images=tuple(image(24, 16, 3) for _ in imgs),
                                               conversation="c"))

    go(old)
    plans = []
    real = HFEngine._scr_apply

    def spy(self, plan, *a, **kw):
        plans.append(plan)
        return real(self, plan, *a, **kw)

    HFEngine._scr_apply = spy
    try:
        go(new)
    finally:
        HFEngine._scr_apply = real
    plan, = plans
    assert plan.surviving >= 40
    got = sc.full_layers(eng._slots[0].cache)
    want = sc.full_layers(_cold_slot(model, new, tuple(image(24, 16, 3) for _ in imgs), tok=tok))
    first = [i for i, layer in enumerate(model.model.layers) if hasattr(layer, "self_attn")]
    assert first[0] == 0
    for q, p, L in plan.spans:
        torch.testing.assert_close(got[0].keys[:, :, p:p + L], want[0].keys[:, :, p:p + L],
                                   atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(got[0].values[:, :, p:p + L], want[0].values[:, :, p:p + L],
                                   atol=2e-6, rtol=1e-5)
        if len(got) > 1:  # a deeper full layer: stale, as the approximation says
            assert not torch.allclose(got[1].keys[:, :, p:p + L], want[1].keys[:, :, p:p + L],
                                      atol=1e-4)


def test_a_dense_model_moves_spans_with_one_row_and_no_anchor(capsys):
    """A tiny Qwen3 (full attention only): no linear-attention state, so no
    snapshot and no anchor; plain prefix reuse rewinds by length to the common
    prefix, and the suffix cache adds the span after an edited message,
    each key rotated on Qwen3's one position row."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                      max_position_embeddings=1024, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).eval().float()
    eng = engine(model)
    assert eng._scr and not eng._scr_linear and eng._scr_bytes == 0
    r = random.Random(18)
    p, msg, gen, reply, tail = seq(r, 30), seq(r, 50), seq(r, 4), seq(r, 40), seq(r, 6)
    old = p + msg + gen + reply
    new = p + seq(r, 7) + msg + gen + tail  # an edited earlier message, the reply gone
    ask(eng, old)
    full = sc.full_layers(eng._slots[0].cache)
    kept = [(layer.keys.clone(), layer.values.clone()) for layer in full]
    res = ask(eng, new)
    assert res.cached_tokens == 30 + 54
    assert ("suffix cache: reused 54 surviving tokens in 1 span, prefilled 13 in 2 forwards (common prefix 30 "
            "of 97, kept in place; prefix reuse alone would have reused 30; moved in ") \
        in capsys.readouterr().err
    cd, sd = sc.shift_trig(model.model.rotary_emb, sc.rows_of(None, 30, 54, False),
                           sc.rows_of(None, 37, 54, False), "cpu")
    assert cd.shape == (1, 1, 54, 32)  # full rotary: every dim
    for (k0, v0), layer in zip(kept, full):
        assert torch.equal(layer.values[:, :, 37:91], v0[:, :, 30:84])
        assert torch.equal(layer.keys[:, :, 37:91], sc.shift_keys(k0[:, :, 30:84], cd, sd))


def test_a_chunked_prefill_serves_the_same_plan(toy, monkeypatch):
    """Middles and the tail cut into chunks of 7 give the plan's counts and
    the unchunked logits to reduction order."""
    model, _ = toy
    rows = {}
    for chunk in (0, 7):
        logits = Logits(monkeypatch)
        eng = engine(model, chunk=chunk)
        old, new = conversation(14)
        ask(eng, old)
        assert ask(eng, new).cached_tokens == 90
        rows[chunk] = logits.rows[-1]
        monkeypatch.undo()
    torch.testing.assert_close(rows[7], rows[0], atol=2e-5, rtol=1e-5)


def test_a_plan_keeping_under_half_of_its_own_slot_is_used_while_one_is_free(toy, capsys):
    """pick_slot's rule against taking a slot that would keep under half
    while one is free guards ANOTHER conversation's slot. The suffix cache
    only plans on a slot holding this conversation, so the rule is not
    applied: the free slot would mean a full prefill, to keep this
    conversation's own older state."""
    model, _ = toy
    r = random.Random(17)
    p, reason, answer, tail = seq(r, 30), seq(r, 120), seq(r, 40), seq(r, 8)
    old, new = p + reason + answer, p + answer + tail
    two = engine(model, slots=2)
    ask(two, old)
    assert ask(two, new).cached_tokens == 70
    assert "suffix cache [slot 0]: reused 40 surviving tokens" in capsys.readouterr().err


def test_a_request_that_reuses_below_the_edit_makes_the_slot_exact_again(toy):
    model, _ = toy
    eng = engine(model)
    old, new = conversation()
    ask(eng, old)
    ask(eng, new)
    slot = eng._slots[0]
    assert slot.approx_at == 40
    # the prompt parts below the edit, at a checkpoint the first request took
    ask(eng, old[:30] + seq(random.Random(15), 20))
    assert slot.approx_at is None


class FakeCold:
    """A cold tier that records what it is asked to write and for, and
    finds nothing."""

    def __init__(self):
        self.puts = []
        self.lookups = []
        self.misses = 0

    def put(self, ids, alloc, cache, ckpts):
        self.puts.append(list(ids))
        return None

    def lookup(self, ids, need, ctx, **kw):
        self.lookups.append(kw.get("floor"))
        return None

    def flush(self, timeout):
        return True


def test_a_slot_holding_suffix_reuse_never_reaches_the_cold_tier(toy, capsys):
    """Not on eviction, not on SIGTERM's persist: an exact server (or this
    one after a restart) could restore it as exact."""
    model, _ = toy
    eng = engine(model)
    eng._cold = FakeCold()
    old, new = conversation()
    ask(eng, old)
    ask(eng, new)
    assert eng._slots[0].approx_at == 40
    assert eng.persist_slots(1.0) == 0 and eng._cold.puts == []
    assert "1 slot(s) holding suffix-cache reuse not written" in capsys.readouterr().err
    ask(eng, seq(random.Random(16), 300))  # another conversation evicts it
    err = capsys.readouterr().err
    assert eng._cold.puts == []
    assert "not writing the slot's 100 tokens — it holds suffix-cache reuse past 40" in err
    # the exact slot that replaced it is written
    eng.persist_slots(1.0)
    assert len(eng._cold.puts) == 1


def test_an_exact_slot_it_mostly_overwrites_is_saved_to_disk_first(toy):
    """As plain prefix reuse saves a slot it is about to keep less than half of
    (llama.cpp's update_cache): the suffix cache, taking the only slot and
    keeping 70 of its 190 tokens, writes it to the cold tier first, as it
    stood, checkpoints and all, and asks the cold tier for an exact slot
    serving at least the plan's 70 tokens (none here)."""
    model, _ = toy
    eng = engine(model)
    cold = eng._cold = FakeCold()
    r = random.Random(20)
    p, reason, answer, tail = seq(r, 30), seq(r, 120), seq(r, 40), seq(r, 8)
    old = p + reason + answer
    ask(eng, old)
    assert ask(eng, p + answer + tail).cached_tokens == 70
    # the first request's lookup found nothing live (floor 0); the second is the plan's
    assert cold.puts == [old] and cold.lookups == [0, 69]
    # keeping more than half is not saved
    cold.puts.clear()
    eng2 = engine(model)
    eng2._cold = cold
    ask(eng2, p + seq(r, 20) + answer)
    assert ask(eng2, p + answer + tail).cached_tokens == 70 and cold.puts == []


def test_a_slot_back_from_disk_with_images_is_not_used(toy, capsys):
    model, _ = toy
    eng = engine(model)
    assert eng._restored_rope([5, 6, -3, -3, 7]) == sc.UNKNOWN
    assert eng._restored_rope([5, 6, 7]) is None
    old, new = conversation()
    ask(eng, old)
    eng._slots[0].rope = sc.UNKNOWN
    r = ask(eng, new)
    assert r.cached_tokens == 0
    assert ("suffix cache: not used — the slot came back from disk with images in it"
            in capsys.readouterr().err)


def test_the_fit_check_charges_the_snapshot_once(toy, monkeypatch, capsys):
    """One checkpoint's worth of linear-attention state, once for all
    slots; nothing when the flag is off. The boot line states the trade-off."""
    model, _ = toy
    seen = []
    monkeypatch.setattr(HFEngine, "_check_slot_residency",
                        lambda self, total, n: seen.append(total))
    off = engine(model, on=False, slots=2)
    on = engine(model, slots=2)
    one = on.checkpoint_bytes()
    assert one > 0 and on._scr_bytes == one and off._scr_bytes == 0
    assert seen[1] - seen[0] == one
    out = capsys.readouterr().out
    assert ("[drinkme] suffix cache: on (--suffix-cache). A prompt that parts from a slot "
            "holding the same conversation reuses up to 6 surviving spans of 16+ tokens at "
            "their new positions instead of prefilling them, when that saves time at 0 "
            "tokens a forward (DRINKME_SUFFIX_CACHE_PASS_TOKENS)") in out
    assert "The trade-off: their keys and values were computed under the old context" in out
    assert ("The linear-attention layers continue from the slot's state, without the edit's "
            "new tokens (the paper's snapshot) (DRINKME_SUFFIX_CACHE_LINEAR); the snapshot it "
            f"takes is {one:,} B") in out
    assert on.prefix_cache_state() == {"slots": 2, "suffix_cache": True}


def test_the_picker_charges_the_snapshot_once():
    from drinkme import packs

    cfg = _cfg().to_dict()
    one = cc.config_bytes(cfg, 2, 8192)
    base = packs.checkpoint_gib(cfg, 8192, 2, 32)
    assert packs.checkpoint_gib(cfg, 8192, 2, 32, suffix=True) - base == pytest.approx(
        one / packs.GIB)
    assert packs.checkpoint_gib(cfg, 8192, 0, 32, suffix=True) == 0
    with env(DRINKME_SUFFIX_CACHE="1"):
        assert packs.suffix_estimate(None) is True
    assert packs.suffix_estimate(None) is False and packs.suffix_estimate(True) is True


@pytest.mark.parametrize("why", ["prefix cache off", "family", "explicit off"])
def test_it_refuses_what_it_cannot_serve(toy, monkeypatch, capsys, why):
    model, _ = toy
    if why == "prefix cache off":
        eng = engine(model, slots=0)
        reason = "the prefix cache is off (--prefix-slots 0)"
    elif why == "family":
        monkeypatch.setattr(sc, "FAMILIES", frozenset({"qwen3"}))
        eng = engine(model)
        reason = "not checked for the qwen3_5_text family's attention"
    else:
        # what drinkme bench's arms pass: the environment does not reach it
        eng = engine(model, suffix_reuse=False)
        assert not eng._scr and "suffix cache" not in capsys.readouterr().out
        return
    assert not eng._scr
    assert f"[drinkme] suffix cache: off — {reason}" in capsys.readouterr().out


def test_a_sliding_window_cache_is_refused():
    class Sliding:
        cumulative_length_int = 0
        cumulative_length = 0

    class Cache:
        layers = [Sliding()]

    assert sc.unsupported(None, Cache()).startswith("a cache layer whose rows cannot be relocated")


def test_the_bench_builds_its_engine_with_the_suffix_cache_off(monkeypatch):
    """`drinkme bench`'s speculation pass is the one place the arms build
    an HFEngine: it passes suffix_reuse=False whatever the environment."""
    from drinkme import arms, spec_pass
    from drinkme.serving import engines as engines_mod, ngram

    got = {}

    class Stop(Exception):
        pass

    def fake_engine(*a, **kw):
        got.update(kw)
        raise Stop

    monkeypatch.setattr(engines_mod, "_mtp_head", lambda *a, **kw: object())
    monkeypatch.setattr(ngram, "resolve_mode", lambda *a, **kw: spec_pass.MODE)
    monkeypatch.setattr(engines_mod, "HFEngine", fake_engine)
    monkeypatch.setattr(engines_mod, "_ctx", lambda *a: 64)
    monkeypatch.setattr("drinkme.serving.gen_config.load", lambda *a: None)
    model = torch.nn.Linear(1, 1)
    model.config = None
    with env(DRINKME_SUFFIX_CACHE="1"), pytest.raises(Stop):
        arms.time_speculation(model, "stock", "toy", TOK, "snap")
    assert got["suffix_reuse"] is False


def test_serve_drive_refuses_a_suffix_cache_server():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "bench" / "serve_drive.py"
    spec = importlib.util.spec_from_file_location("serve_drive_scr", path)
    drive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drive)
    h = {"prefix_cache": {"slots": 1, "suffix_cache": True}}
    for shipped in (True, False):
        with pytest.raises(SystemExit, match="suffix cache"):
            drive.check_shipped(h, "x", require_shipped=shipped, allow_cache_off=True)
    assert drive.check_shipped({"prefix_cache": {"slots": 1}}, "x", True, False) == "x"


def test_the_flag_reaches_the_engine_through_the_environment(monkeypatch):
    """--suffix-cache reaches serve.run, which writes DRINKME_SUFFIX_CACHE=1
    before the engine (or a level-2 wake's) reads it; no flag leaves the
    environment alone; the MLX runtime refuses it by name."""
    import os

    from drinkme import cli, exitcodes, serve
    from drinkme.bootstrap import BootstrapOutcome

    seen = {}
    monkeypatch.setattr(serve, "run", lambda *a, **kw: seen.update(kw) or 0)
    monkeypatch.setattr("drinkme.bootstrap.ensure_accelerator", lambda: BootstrapOutcome("ok"))
    assert cli.main(["serve", "--model", "Qwen3-8B", "--suffix-cache"]) == 0
    assert seen["suffix_cache"] is True
    cli.main(["serve", "--model", "Qwen3-8B"])
    assert seen["suffix_cache"] is None
    monkeypatch.undo()
    # setenv first, so the teardown restores what serve.run overwrites
    monkeypatch.setenv(sc.ENV, "0")
    monkeypatch.setenv("DRINKME_FAKE_ENGINE", "1")
    monkeypatch.setattr(serve, "_serve", lambda *a, **kw: 0)
    serve.run("Qwen/Qwen3-8B", None, port=0)
    assert os.environ[sc.ENV] == "0"
    serve.run("Qwen/Qwen3-8B", None, port=0, suffix_cache=True)
    assert os.environ[sc.ENV] == "1" and sc.enabled_from_env()
    with pytest.raises(exitcodes.Usage, match="--suffix-cache is not implemented on the MLX"):
        serve._build_engine_mlx("Qwen/Qwen3-8B", None, None, stock=True)


# ---------------------------------------------------------- IMAGES --


VWORDS = "the quick brown fox what happens in this video and picture hello world"


def _vision_engine(model):
    from test_serving_video_prompt import TOK as VTOK, TOWER, VIS

    with env(DRINKME_PREFILL_CHUNK=0, DRINKME_PREFIX_SLOTS=1, DRINKME_SLOT_DIR="off",
             DRINKME_SUFFIX_CACHE="1", DRINKME_SUFFIX_CACHE_PASS_TOKENS=0,
             DRINKME_SUFFIX_CACHE_LINEAR="snapshot"):
        return HFEngine(model, VTOK, model_id="toy", arm="test", meta={}, ctx=256,
                        vision=VIS, tower=TOWER)


@pytest.mark.parametrize("edit", ["reasoning before the image dropped",
                                  "an earlier image replaced by a larger one"])
def test_a_surviving_span_after_or_with_an_image_moves_on_its_three_rows(vmodel, edit):
    """The vision toy. Dropped text before an image: the image and the text
    after it survive and the tower does not run. An earlier image replaced
    by one of another size: the text after it survives, its M-RoPE rows
    moved by the new image's extent as well as its length, and the tower
    runs once, for the new image. Either way every moved key is its old
    key rotated from the old prompt's rows (as the slot recorded them) to
    the new prompt's, and every value is copied."""
    from drinkme.serving.image_prompt import ImagePrompt
    from test_serving_video_prompt import TOWER, TowerCalls, image, rendered, user

    model = vmodel
    eng = _vision_engine(model)
    long_text = " ".join([VWORDS] * 3)
    if edit.startswith("reasoning"):
        old_msgs = [user("hello world " + " ".join(["seconds"] * 30), "I", long_text)]
        new_msgs = [user("hello world", "I", long_text),
                    {"role": "assistant", "content": "the fox"}]
        old_img, new_img = (24, 16, 3), (24, 16, 3)
    else:
        old_msgs = [user("hello world", "I", long_text)]
        new_msgs = old_msgs + [{"role": "assistant", "content": "the fox"}]
        old_img, new_img = (24, 16, 3), (40, 32, 4)

    def go(msgs, img, n=1):
        return complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n),
                                               images=(image(*img),), conversation="c"))

    go(old_msgs, old_img)
    rows_old = eng._slots[0].rope
    old_ip = ImagePrompt(rendered(old_msgs), (image(*old_img),), TOWER, model)
    new_ip = ImagePrompt(rendered(new_msgs), (image(*new_img),), TOWER, model)
    assert isinstance(rows_old, sc.Rows) and np.array_equal(rows_old.pos3, old_ip.pos4[1:])
    full = sc.full_layers(eng._slots[0].cache)
    kept = [(layer.keys.clone(), layer.values.clone()) for layer in full]
    plans = []
    real = HFEngine._scr_apply

    def spy(self, plan, *a, **kw):
        plans.append(plan)
        return real(self, plan, *a, **kw)

    HFEngine._scr_apply = spy
    try:
        with TowerCalls(model) as calls:
            res = go(new_msgs, new_img)
    finally:
        HFEngine._scr_apply = real
    plan, = plans
    slot = eng._slots[0]
    assert slot.approx_at == plan.prefix and res.cached_tokens == plan.reused
    (os_, oe, _), (ns, ne, _) = old_ip.runs[0], new_ip.runs[0]
    if edit.startswith("reasoning"):
        # the span runs from <|vision_start|> to the slot's end: the image is in it
        assert calls.n == 0
        assert plan.spans == [(os_ - 1, ns - 1, len(old_ip.ids) - os_ + 1)]
        # and its rows are three distinct rows, not one repeated
        assert not np.array_equal(old_ip.pos4[2, os_:oe], old_ip.pos4[3, os_:oe])
    else:
        # the span runs from <|vision_end|>: the new image is prefilled
        assert calls.n == 1
        assert plan.spans == [(oe, ne, len(old_ip.ids) - oe)]
        assert old_ip.delta != new_ip.delta  # the extent moved the rows past the index
    rows_new = sc.Rows(new_ip.pos4[1:], new_ip.delta)
    for q, p, L in plan.spans:
        op, np_ = sc.rows_of(rows_old, q, L, True), sc.rows_of(rows_new, p, L, True)
        if not edit.startswith("reasoning"):
            # the rows moved by more than the index did
            assert not np.array_equal(np_ - op, np.full_like(op, p - q))
        cd, sd = sc.shift_trig(model.model.rotary_emb, op, np_, "cpu")
        for (k0, v0), layer in zip(kept, full):
            assert torch.equal(layer.values[:, :, p:p + L], v0[:, :, q:q + L])
            assert torch.equal(layer.keys[:, :, p:p + L],
                               sc.shift_keys(k0[:, :, q:q + L], cd, sd))
    # the slot records the new prompt's rows for the next reuse
    assert isinstance(slot.rope, sc.Rows) and np.array_equal(slot.rope.pos3, new_ip.pos4[1:])


# ---------------------------------------------------- AGREEMENT ON THE TOY --


EDITS = {
    # the edit keeps what precedes the suffix nearly as it was
    "delete 4 tokens of B": lambda r, A, B, S: A + B[:58] + B[62:] + S,
    # the suffix's context is changed: B deleted (dropped reasoning) or replaced
    "delete B": lambda r, A, B, S: A + S,
    "replace B (same length)": lambda r, A, B, S: A + seq(r, 120) + S,
    "insert 40 into B": lambda r, A, B, S: A + B[:60] + seq(r, 40) + B[60:] + S,
}


def _kl(p_logits, q_logits) -> float:
    lp = torch.log_softmax(p_logits.double(), -1)
    lq = torch.log_softmax(q_logits.double(), -1)
    return float((lp.exp() * (lp - lq)).sum())


def test_agreement_with_a_full_recompute_on_the_toy(sharp, monkeypatch, capsys):
    """THE MEASUREMENT, in the paper's snapshot mode: old = A + B + S, then a
    prompt with B edited and a new tail T. For each edit: KL(full recompute
    || suffix cache) of the next token, whether the argmax agrees, and how
    many of 24 greedy tokens agree before the first fork. The baseline is
    the edit ignored (A + B + S + T recomputed): the suffix cache must land
    nearer the full recompute than that, on every case, since the edit is
    reflected in the full-attention layers. Random weights: no meaning, no
    claim about a real model."""
    rnd = random.Random(7)
    scr = engine(sharp)
    cold = engine(sharp, on=False, slots=0)
    logits = Logits(monkeypatch)
    table = []
    for _trial in range(3):
        A, B, S, T = seq(rnd, 60), seq(rnd, 120), seq(rnd, 200), seq(rnd, 12)
        for name, edit in EDITS.items():
            old, new = A + B + S, edit(rnd, A, B, S) + T
            scr.reset_prefix_cache()
            ask(scr, old)
            got = ask(scr, new, n=24)
            l_scr = logits.rows[-1]
            want = ask(cold, new, n=24)
            l_cold = logits.rows[-1]
            ask(cold, old + T)
            l_stale = logits.rows[-1]
            assert got.cached_tokens >= 260
            kl, stale = _kl(l_cold, l_scr), _kl(l_cold, l_stale)
            a, b = got.text.split(), want.text.split()
            agree = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(b))
            table.append((name, got.cached_tokens, kl, stale,
                          int(l_scr.argmax() == l_cold.argmax()), agree))
            assert 0 <= kl < stale, (name, kl, stale)
    with capsys.disabled():
        print("\nsuffix cache vs full recompute on the toy (KL of the next token; "
              "greedy tokens agreeing of 24)")
        for name, cached, kl, stale, top, agree in table:
            print(f"  {name:26s} reused {cached:3d}  KL {kl:.2e}  (edit ignored {stale:.2e})"
                  f"  top-1 {'=' if top else 'x'}  greedy {agree}/24")


# ------------------------------------------------------- WHEN IT PAYS --


def test_forwards_and_the_plain_paths_cost():
    assert [sc.forwards(n, c) for n, c in ((0, 0), (1, 0), (100, 0), (100, 30), (0, 30))] == [
        0, 1, 1, 4, 0]
    assert sc.exact_cost(1000, 400, 128) == 600 + 128
    assert sc.exact_cost(1000, 400, 128, chunk=256) == 600 + 3 * 128
    assert sc.exact_cost(1000, 1000, 128) == 0


def test_a_forward_is_priced_so_a_short_move_with_a_middle_is_refused():
    """The 27B gate's losing shape: the
    client dropped the reasoning, so 29 tokens of answer survive after a
    4-token middle, before a 100-token tool result. Moving them saves 32
    tokens and costs a forward: at 128 tokens a forward that is a loss; at
    0 it is taken. A large edit near the top pays at 128."""
    r = random.Random(21)
    p, reason, answer, gap, tool = seq(r, 472), seq(r, 60), seq(r, 29), seq(r, 4), seq(r, 100)
    old, new = p + reason + answer, p + gap + answer + tool
    q, why = sc.plan(old, new, len(new), 472, 469, linear=True, pass_tokens=128)
    assert q is None and why == ("not worth it: 104 tokens to prefill in 2 forwards, against "
                                 "prefix reuse's 136 in 1, at 128 tokens a forward")
    q, _ = sc.plan(old, new, len(new), 472, 469, linear=True, pass_tokens=0)
    assert q is not None and q.reused == 501
    # a system prompt edit: 60 new tokens in place of 50, 2,000 surviving
    head, edit, rest, turn = seq(r, 100), seq(r, 50), seq(r, 2000), seq(r, 30)
    old, new = head + edit + rest, head + seq(r, 60) + rest + turn
    q, why = sc.plan(old, new, len(new), 100, 100, linear=True, pass_tokens=128)
    assert why == "" and q.spans == [(150, 160, 2000)] and q.forwards() == 2
    assert q.cost(128) == 60 + 30 + 2 * 128
    assert sc.exact_cost(len(new), 100, 128) - q.cost(128) == 2090 + 128 - 346


def test_a_deletion_with_no_middle_adds_no_forward():
    """The reasoning deleted: the span starts at the prefix, so the plan
    runs one forward, as the plain path does, and saves its tokens. The
    tenth is of the plain path's whole cost, forward included: at a price
    that makes the forward nearly all of it, 90 tokens saved is not worth
    the approximation."""
    old, new = conversation()
    q, _ = sc.plan(old, new, len(new), 40, 0, linear=True, pass_tokens=128)
    assert q is not None and q.middles() == [] and q.forwards() == 1
    q, why = sc.plan(old, new, len(new), 40, 0, linear=True, pass_tokens=10_000)
    assert q is None and why.startswith("not worth it")


def test_a_span_cheaper_to_prefill_than_its_forward_is_dropped():
    """A 20-token span between two 5-token middles splits them into two
    forwards; at 128 tokens a forward, prefilling its 20 tokens is cheaper,
    so the middles merge. Priced at nothing, both spans move."""
    r = random.Random(22)
    p, x1, s1, x2, s2, tail = seq(r, 40), seq(r, 40), seq(r, 20), seq(r, 40), seq(r, 500), seq(r, 8)
    old = p + x1 + s1 + x2 + s2
    new = p + seq(r, 5) + s1 + seq(r, 5) + s2 + tail
    q, _ = sc.plan(old, new, len(new), 40, 0, linear=True, pass_tokens=0)
    assert [L for _q, _p, L in q.spans] == [20, 500] and len(q.middles()) == 2
    q, _ = sc.plan(old, new, len(new), 40, 0, linear=True, pass_tokens=128)
    assert q.spans == [(140, 70, 500)] and q.middles() == [(40, 70)]
    assert q.cost(128) == 30 + 8 + 2 * 128


def test_chunks_are_forwards_too():
    r = random.Random(23)
    head, rest, turn = seq(r, 50), seq(r, 400), seq(r, 100)
    old, new = head + seq(r, 30) + rest, head + seq(r, 30) + rest + turn
    q, _ = sc.plan(old, new, len(new), 50, 50, linear=True, pass_tokens=10, chunk=16)
    # a 30-token middle in 2 chunks, a 100-token tail in 7
    assert q.forwards(16) == 9 and q.cost(10, 16) == 130 + 9 * 10


def test_the_price_of_a_forward_comes_from_the_environment(monkeypatch, capsys):
    monkeypatch.delenv(sc.PASS_ENV, raising=False)
    assert sc.pass_tokens_from_env() == sc.PASS_TOKENS
    monkeypatch.setenv(sc.PASS_ENV, "0")
    assert sc.pass_tokens_from_env() == 0
    monkeypatch.setenv(sc.PASS_ENV, "300")
    assert sc.pass_tokens_from_env() == 300
    monkeypatch.setenv(sc.PASS_ENV, "lots")
    assert sc.pass_tokens_from_env() == sc.PASS_TOKENS
    assert "is not a whole number of tokens" in capsys.readouterr().err


def test_the_engine_prices_forwards(toy, capsys):
    """At 128 tokens a forward, the toy's 30-token span behind a 6-token
    middle is not worth it and the request is served by plain prefix reuse;
    a deletion (no middle) still is."""
    model, _ = toy
    r = random.Random(24)
    p, x, s1, tail = seq(r, 30), seq(r, 40), seq(r, 30), seq(r, 8)
    eng = engine(model, pass_tokens=128)
    assert eng._scr_pass == 128
    ask(eng, p + x + s1)
    res = ask(eng, p + seq(r, 6) + s1 + tail)
    assert res.cached_tokens == 0
    assert ("suffix cache: not used — not worth it: 14 tokens to prefill in 2 forwards, against "
            "prefix reuse's 74 in 1, at 128 tokens a forward") in capsys.readouterr().err
    eng = engine(model, pass_tokens=128)
    old, new = conversation()
    ask(eng, old)
    assert ask(eng, new).cached_tokens == 90


# ------------------------------------------------------ THE SEARCH'S BOUND --


@pytest.mark.parametrize("run", ["identical", "period 8"])
def test_a_repeated_run_does_not_make_the_search_quadratic(run):
    """The review's D7 shape: a long run of one token (or of one 8-token
    line) in an old tool result that survives an edit. Its windows are in
    the slot thousands of times, so only the first window of the stretch
    seeds, against MAX_CANDIDATES places; the run is extended once. The
    steps the search takes grow linearly with the run (they grew 4x per
    doubling): 4x the run, under 6x the steps."""
    r = random.Random(25)
    line = seq(r, 8)
    used = {}
    for n in (4000, 16000):
        rep = [15] * n if run == "identical" else (line * (n // 8 + 1))[:n]
        P, X, Y, T, after = seq(r, 300), seq(r, 200), seq(r, 150), seq(r, 50), seq(r, 100)
        old, new = P + X + rep + after, P + Y + rep + after + T
        budget = [10 ** 12]
        blocks = sc.matching_blocks(old, new, 300, len(old), 300, len(new) - 1, budget=budget)
        used[n] = 10 ** 12 - budget[0]
        assert used[n] < (sc.MAX_CANDIDATES + 8) * (len(old) + len(new)), (n, used)
        # the run and what follows it survive as one span
        assert (500, 450, n + 100) in blocks
    assert used[16000] < 6 * used[4000], used


def test_a_search_out_of_budget_keeps_the_spans_it_found():
    r = random.Random(26)
    a = seq(r, 3000)
    b = a[:1000] + seq(r, 20) + a[1000:2000] + seq(r, 20) + a[2000:]
    full = sc.matching_blocks(a, b, 0, len(a), 0, len(b))
    assert len(full) == 3
    part = sc.matching_blocks(a, b, 0, len(a), 0, len(b), budget=[len(a) + len(b) + 10])
    assert 1 <= len(part) < 3 and set(part) <= set(full)


# ----------------------------------------------------- NOTHING TO MOVE --


def test_a_plan_that_moves_nothing_is_refused():
    """The review's D5 shape: the common prefix reaches within the slack of
    the slot's end (a trimmed trailing newline) and nothing else survives.
    Moving nothing would serve the request from a state holding a token
    the prompt does not; the plain path serves the same tokens exactly."""
    r = random.Random(27)
    a = seq(r, 240)
    old, new = a + [5], a + seq(r, 20)
    q, why = sc.plan(old, new, len(new), 240, 200, linear=True)
    assert q is None and why == "the common prefix reaches the slot's end: nothing to move"


# --------------------------------------------------- WHOLE IMAGE RUNS --


def test_a_span_is_cut_to_whole_image_runs():
    """Every row of an image's run has the image's one key, so equal keys
    do not mean the same patch: a span that starts or ends inside a run is
    cut back to the run's edge in both sequences."""
    old = [1, 2] + [-7] * 6 + [3, 4, 5, 6]
    new = [9] + [-7] * 4 + [3, 4, 5, 6]
    assert sc.whole_runs((4, 1, 8), old, new) == (8, 5, 4)
    # an end inside a run
    old2 = [3, 4, 5] + [-7] * 6
    new2 = [8, 3, 4, 5] + [-7] * 2
    assert sc.whole_runs((0, 1, 5), old2, new2) == (0, 1, 3)
    # a whole run inside the span stays
    old3 = [1, 3] + [-7] * 4 + [4, 5]
    new3 = [2, 3] + [-7] * 4 + [4, 5]
    assert sc.whole_runs((1, 1, 7), old3, new3) == (1, 1, 7)


# ----------------------------------------------------------- WHOSE SLOT --


def chat(eng, msgs, n=1, key=""):
    return complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n),
                                           conversation=key))


def turns(*contents):
    """system, user, assistant, user, ... as the toy template's messages."""
    roles = ["system"] + ["user", "assistant"] * len(contents)
    return [{"role": role, "content": text(c)} for role, c in zip(roles, contents)]


def test_another_conversations_slot_is_never_used(sharp, monkeypatch, capsys):
    """The review's F1 (its D2): two sessions of one harness share the
    system prompt and a tool call. With one slot, B's slot ends with that
    call, and A's next prompt holds it after A's own message. Before the
    fix A was served from B's linear-attention state (A's logits depended
    on what B's user wrote). Now B's slot is refused, without a key by the
    first user message and with keys by the key, and A runs the exact path:
    the same logits as the flag-off engine, whatever B wrote."""
    r = random.Random(3)
    system, call = seq(r, 60), seq(r, 24)
    user_a, result_a, gen = seq(r, 30), seq(r, 30), seq(r, 3)
    a_msgs = [{"role": "system", "content": text(system)},
              {"role": "user", "content": text(user_a + call + result_a + gen)}]
    rows = {}
    for on, key_a, key_b in ((False, "", ""), (True, "", ""), (True, "a", "b")):
        for b in ("B1", "B2"):
            rb = random.Random(b)
            b_msgs = [{"role": "system", "content": text(system)},
                      {"role": "user", "content": text(seq(rb, 30) + seq(rb, 50) + call)}]
            logits = Logits(monkeypatch)
            eng = engine(sharp, on=on)
            chat(eng, b_msgs, key=key_b)
            capsys.readouterr()
            res = chat(eng, a_msgs, n=4, key=key_a)
            rows[on, key_a, b] = logits.rows[-1]
            monkeypatch.undo()
            assert res.cached_tokens == 60  # the system prompt, by plain prefix reuse
            if on:
                line, = suffix_lines(capsys.readouterr().err)
                assert line.endswith("the slot holds another conversation (its first user "
                                     "message differs)" if not key_a else
                                     "the slot was written under another conversation key")
    want = rows[False, "", "B1"]
    assert torch.equal(want, rows[False, "", "B2"])
    for k in (("", "B1"), ("", "B2"), ("a", "B1"), ("a", "B2")):
        assert torch.equal(rows[(True,) + k], want)


def test_a_system_prompt_edit_is_served_without_a_key(toy, capsys):
    """A memory block rewritten in the system prompt: the first user
    message is the same message, so the slot is this conversation's and the
    rest of it (the first user message, the reply, the next question)
    moves. An edit to the first user message itself is another
    conversation as far as a keyless request can tell: refused, and served
    when the request names its conversation."""
    model, _ = toy
    r = random.Random(28)
    common, block, block2 = seq(r, 20), seq(r, 30), seq(r, 34)
    u1, a1, u2, a2, u3 = seq(r, 40), seq(r, 40), seq(r, 30), seq(r, 20), seq(r, 10)
    eng = engine(model)
    chat(eng, turns(common + block, u1, a1, u2))
    capsys.readouterr()
    res = chat(eng, turns(common + block2, u1, a1, u2, a2, u3))
    line, = suffix_lines(capsys.readouterr().err)
    assert line.startswith("[drinkme.engine] suffix cache: reused 110 surviving tokens in 1 span")
    assert res.cached_tokens == 20 + 110
    assert eng._slots[0].scope == "" and eng._slots[0].opening == HFEngine._opening(
        GenerationRequest(turns(common, u1), SampleParams()))
    for key, served in (("", False), ("k", True)):
        eng = engine(model)
        chat(eng, turns(common + block, u1, a1, u2), key=key)
        capsys.readouterr()
        res = chat(eng, turns(common + block, seq(r, 4) + u1, a1, u2, a2, u3), key=key)
        line, = suffix_lines(capsys.readouterr().err)
        if served:
            assert "reused 110 surviving tokens" in line and res.cached_tokens == 50 + 110
        else:
            assert line.endswith("the slot holds another conversation (its first user "
                                 "message differs)")
            assert res.cached_tokens == 0


@pytest.mark.parametrize("slot_key,req_key,why", [
    ("a", "b", "the slot was written under another conversation key"),
    ("a", "", "the slot was written under a conversation key and this request has none"),
    ("", "a", "the slot was written without a conversation key"),
])
def test_conversation_keys_keep_slots_apart(toy, capsys, slot_key, req_key, why):
    model, _ = toy
    eng = engine(model)
    old, new = conversation()
    ask(eng, old, key=slot_key)
    capsys.readouterr()
    assert ask(eng, new, key=req_key).cached_tokens == 0
    line, = suffix_lines(capsys.readouterr().err)
    assert line.endswith(why)


def test_a_slot_back_from_the_cold_tier_is_used_once_rewritten(toy, capsys):
    """The slot store keeps no conversation key or first user message, so
    a restored slot's conversation is not known: refused, until a request
    of its conversation has written it."""
    model, _ = toy
    eng = engine(model)
    old, new = conversation()
    ask(eng, old)
    eng._slots[0].scope = eng._slots[0].opening = None  # what a restore leaves
    capsys.readouterr()
    assert ask(eng, new).cached_tokens == 0
    assert suffix_lines(capsys.readouterr().err)[-1].endswith(
        "the slot came back from the cold tier; whose conversation it holds is known once "
        "its next request has written it")


def test_the_opening_digest_reads_the_first_user_message_and_its_images():
    from types import SimpleNamespace

    def req(msgs, images=()):
        return GenerationRequest(msgs, SampleParams(), images=images)

    sys_a = {"role": "system", "content": "you are a"}
    sys_b = {"role": "system", "content": "you are b"}
    u = {"role": "user", "content": "read the file"}
    assert HFEngine._opening(req([sys_a, u])) == HFEngine._opening(req([sys_b, u]))
    assert HFEngine._opening(req([sys_a, u])) != HFEngine._opening(
        req([sys_a, {"role": "user", "content": "read the files"}]))
    assert HFEngine._opening(req([sys_a])) is None
    parts = {"role": "user", "content": [{"type": "text", "text": "this"}, {"type": "image"}]}
    one, two = SimpleNamespace(digest="d1"), SimpleNamespace(digest="d2")
    assert HFEngine._opening(req([parts], (one,))) != HFEngine._opening(req([parts], (two,)))
    assert HFEngine._opening(req([parts], (one,))) == HFEngine._opening(req([parts], (one, two)))


# ------------------------------------------------------ THE COLD TIER FIRST --


def _dense():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                      max_position_embeddings=2048, tie_word_embeddings=False)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval().float()


@pytest.mark.parametrize("keys", ["two conversations", "one key for both"])
def test_a_conversations_exact_slot_on_disk_wins_over_a_plan(tmp_path, capsys, keys):
    """The review's F2 (its D1), on a dense family with the real cold tier:
    A and B share a system prompt and a document; B's request evicts A's
    slot to disk; A's next turn extends A's stored slot. With A and B told
    apart, B's live slot is refused and A's slot comes back from disk,
    exact. Under one key (a client that sent one key for both), the plan on
    B's slot keeps under half of it, so the cold tier is asked first and
    A's exact slot, serving more, wins."""
    model = _dense()
    r = random.Random(1)
    sys_, doc = seq(r, 40), seq(r, 100)
    a1, b1 = sys_ + doc + seq(r, 160), sys_ + seq(r, 90) + doc + seq(r, 70)
    ka, kb = ("a", "b") if keys == "two conversations" else ("k", "k")
    with env(DRINKME_PREFILL_CHUNK=0, DRINKME_PREFIX_SLOTS=1, DRINKME_SLOT_DIR=str(tmp_path),
             DRINKME_SUFFIX_CACHE="1", DRINKME_SUFFIX_CACHE_PASS_TOKENS=0,
             DRINKME_SUFFIX_CACHE_LINEAR="snapshot"):
        eng = HFEngine(model, TOK, model_id="toy", arm="test", ctx=2048,
                       meta={"resolvedRevision": "toyrev" + "0" * 34})
    ask(eng, a1, n=4, key=ka)
    a_slot = list(eng._slots[0].ids)
    ask(eng, b1, n=4, key=kb)
    assert eng._cold.flush(30)
    capsys.readouterr()
    res = ask(eng, a_slot + seq(r, 20), n=4, key=ka)
    err = capsys.readouterr().err
    assert res.cached_tokens == len(a_slot) and eng._slots[0].approx_at is None
    assert "restored" in err and "from the cold tier" in err
    line, = suffix_lines(err)
    assert line.endswith("the slot was written under another conversation key"
                         if keys == "two conversations" else
                         f"an exact slot from the cold tier serves {len(a_slot)} tokens")


# ------------------------------------------- THE CONVERSATION KEY ON THE WIRE --


def test_each_dialect_carries_its_conversation_key():
    from drinkme.serving import messages, responses

    m = messages.parse_request({"model": "x", "max_tokens": 8, "metadata": {"user_id": "u-1"},
                                "messages": [{"role": "user", "content": "hi"}]}, "x")
    assert m.request.conversation == "u-1"
    m = messages.parse_request({"model": "x", "max_tokens": 8, "metadata": {"user_id": 5},
                                "messages": [{"role": "user", "content": "hi"}]}, "x")
    assert m.request.conversation == ""
    r_ = responses.parse_request({"model": "x", "input": "hi", "prompt_cache_key": "c-9"}, "x")
    assert r_.request.conversation == "c-9"
    r_ = responses.parse_request({"model": "x", "input": "hi"}, "x")
    assert r_.request.conversation == ""


def test_chat_completions_carries_prompt_cache_key():
    import http.client
    import json as json_

    from drinkme.serving.engine import FakeEngine
    from drinkme.serving.http import start_server

    seen = []

    class Capture(FakeEngine):
        def generate(self, req):
            seen.append(req.conversation)
            return super().generate(req)

    eng = Capture(reply="ok")
    srv = start_server(eng, "127.0.0.1", 0)
    try:
        port = srv.server_address[1]
        for body in ({"prompt_cache_key": "conv-7"}, {}, {"prompt_cache_key": None}):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request("POST", "/v1/chat/completions", json_.dumps(
                {"model": eng.model_id, "messages": [{"role": "user", "content": "hi"}],
                 **body}), {"Content-Type": "application/json"})
            assert c.getresponse().status == 200
            c.close()
    finally:
        srv.shutdown()
    assert seen == ["conv-7", "", ""]


# --------------------------------------------------------------- FLAG OFF --


def test_off_the_conversation_key_changes_nothing(toy, monkeypatch):
    """The flag-off regression guard for this change: a request's key is
    never read, the slot records no conversation, and the logits are the
    same bit for bit with and without one."""
    model, _ = toy
    seen = {}
    for key in ("", "some-key"):
        logits = Logits(monkeypatch)
        eng = engine(model, on=False)
        old, new = conversation()
        ask(eng, old, key=key)
        ask(eng, new, n=3, key=key)
        assert eng._slots[0].scope is None and eng._slots[0].opening is None
        seen[key] = logits.rows
        monkeypatch.undo()
    assert len(seen[""]) == 2 and all(torch.equal(a, b) for a, b in zip(seen[""], seen["some-key"]))


# ------------------------------------------------- THE LINEAR LAYERS, CARRY --


def test_widen_gives_each_middle_its_context():
    """A middle after the common prefix takes `margin` tokens from the
    prefix and from the span after it; a middle between spans takes them
    from both spans; a span cut under 16 joins the middle; the anchor (the
    last span) keeps its end."""
    a1, a2, last = (100, 60, 40), (150, 110, 30), (190, 140, 60)
    prefix, spans = sc.widen(50, [a1, a2, last], last, 8)
    assert prefix == 42
    # middles [50, 60) and [100, 110): a1 cut 8 at each end, a2 at its start;
    # a2 and the anchor are adjacent in the prompt (a deletion): no middle there
    assert spans == [(108, 68, 24), (158, 118, 22), (190, 140, 60)]
    prefix, spans = sc.widen(50, [a1, (150, 110, 20), (180, 130, 70)], None, 8)
    assert spans == [(108, 68, 24), (180, 130, 70)]  # 20 - 8 = 12: under 16, prefilled
    # a middle before the anchor cuts its start, never its end, and never under 8
    assert sc.widen(50, [a1, (160, 120, 40)], (160, 120, 40), 8)[1] == [
        (108, 68, 24), (168, 128, 32)]
    assert sc.widen(50, [a1, (160, 120, 12)], (160, 120, 12), 8)[1] == [
        (108, 68, 24), (164, 124, 8)]
    # no middle (the span starts at the prefix): nothing moves
    assert sc.widen(50, [(80, 50, 40)], None, 8) == (50, [(80, 50, 40)])
    assert sc.widen(50, [a1], None, 0) == (50, [a1])


def test_a_plan_with_a_margin_prefills_the_edits_context():
    r = random.Random(29)
    head, edit, rest, turn = seq(r, 100), seq(r, 5), seq(r, 400), seq(r, 20)
    old, new = head + edit + rest, head + seq(r, 5) + rest + turn
    q, _ = sc.plan(old, new, len(new), 100, 100, linear=True, margin=32)
    assert q.prefix == 68 and q.spans == [(137, 137, 368)]
    assert q.middles() == [(68, 137)] and q.prefilled == 5 + 64 + 20
    # a second edit just before a short anchor: the anchor keeps 8 tokens, the
    # slot's end stays in the prompt
    end = seq(r, 20)
    old2 = head + edit + rest + seq(r, 20) + end
    new2 = head + seq(r, 5) + rest + seq(r, 6) + end + turn
    q, _ = sc.plan(old2, new2, len(new2), 100, 100, linear=True, margin=32)
    assert q.spans == [(137, 137, 336), (537, 523, 8)]
    assert q.middles() == [(68, 137), (473, 523)] and q.anchored and q.dropped == 0


def test_carry_keeps_the_new_tokens_writes_and_puts_the_conv_state_back(toy, monkeypatch):
    """Carry: the first middle runs from the slot's end state, the next
    middle and the tail from the recurrent state the middles wrote, with
    the conv state put back to the slot's end each time (the tail follows
    the slot's end in the prompt)."""
    model, _ = toy
    monkeypatch.setattr(sc, "MARGIN", 4)
    eng = engine(model, linear="carry")
    assert eng._scr_carry
    r = random.Random(12)
    p, r1, s1, r2, s2, tail = seq(r, 30), seq(r, 40), seq(r, 30), seq(r, 20), seq(r, 40), seq(r, 8)
    old, new = p + r1 + s1 + r2 + s2, p + seq(r, 6) + s1 + seq(r, 9) + s2 + tail
    ask(eng, old)
    end_state = cc.snapshot(eng._slots[0].cache, -1)
    starts, after = [], []
    real = prefill.run

    def lin(cache_):
        return [layer for layer, k in zip(cache_.layers, cc.kinds(cache_)) if k == cc.LINEAR]

    def spy(model_, ids, start, cache_, *a, **kw):
        starts.append((start, kw.get("end"), [x.recurrent_states[0].clone() for x in lin(cache_)],
                       [x.conv_states[0].clone() for x in lin(cache_)]))
        out = real(model_, ids, start, cache_, *a, **kw)
        after.append([x.recurrent_states[0].clone() for x in lin(cache_)])
        return out

    monkeypatch.setattr(prefill, "run", spy)
    res = ask(eng, new)
    # each middle widened by 4: [26, 40) and [62, 79); spans 30 - 8 and 40 - 4 moved
    assert [(a, b) for a, b, _r, _c in starts] == [(26, 40), (62, 79), (115, None)]
    assert res.cached_tokens == 26 + 22 + 36
    want = [st for _i, st in sorted(end_state.layers.items())]
    for rec, conv, st in zip(starts[0][2], starts[0][3], want):
        assert torch.equal(rec, st[0][1]) and torch.equal(conv, st[0][0])
    for k in (1, 2):  # the middles' writes kept, the conv state the slot's end's
        for rec, conv, prev, st in zip(starts[k][2], starts[k][3], after[k - 1], want):
            assert torch.equal(rec, prev) and not torch.equal(rec, st[0][1])
            assert torch.equal(conv, st[0][0])


def test_carry_is_the_default_on_a_hybrid_and_says_so(toy, capsys):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    model, _ = toy
    eng = engine(model, linear=None)
    assert eng._scr_carry
    assert ("The linear-attention layers continue from the slot's state, with the edit's new "
            "tokens written in (DRINKME_SUFFIX_CACHE_LINEAR)") in capsys.readouterr().out
    torch.manual_seed(0)
    dense = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        max_position_embeddings=1024, tie_word_embeddings=False)).eval().float()
    assert not engine(dense, linear=None)._scr_carry  # nothing to carry: no margin either
    q = sc.Plan(10, [(40, 20, 30)], 60, 70, 0, 0, True)
    assert sc.describe(q, carry=True).endswith("slot's end with the new tokens written in)")
    assert sc.describe(q, carry=False).endswith("slot's end)")


def test_the_linear_mode_comes_from_the_environment(monkeypatch, capsys):
    monkeypatch.delenv(sc.LINEAR_ENV, raising=False)
    assert sc.linear_mode_from_env() == "carry"
    monkeypatch.setenv(sc.LINEAR_ENV, "snapshot")
    assert sc.linear_mode_from_env() == "snapshot"
    monkeypatch.setenv(sc.LINEAR_ENV, "both")
    assert sc.linear_mode_from_env() == "carry"
    assert "is not one of carry, snapshot" in capsys.readouterr().err


@pytest.mark.parametrize("chunk", [0, 7])
def test_a_draft_head_speculates_over_a_carried_prompt(toy, monkeypatch, chunk):
    import spec_agree
    from drinkme.serving import engines as engines_mod

    model, head = toy
    monkeypatch.setattr(sc, "MARGIN", 4)
    r = random.Random(13)
    p, r1, s1, r2, s2, tail = seq(r, 30), seq(r, 40), seq(r, 30), seq(r, 20), seq(r, 40), seq(r, 8)
    old, new = p + r1 + s1 + r2 + s2, p + seq(r, 4) + s1 + s2 + tail
    out = {}
    for spec in ("off", "mtp"):
        eng = engine(model, head=head, chunk=chunk, linear="carry")
        ask(eng, old, spec=spec)
        picks, rows, restore = spec_agree.capture(engines_mod)
        try:
            res = ask(eng, new, n=12, spec=spec)
        finally:
            restore()
        assert res.cached_tokens == 26 + 26 + 40  # one middle, widened by 4
        out[spec] = (spec_agree.ordered_ids(picks), rows)
    spec_agree.assert_agrees_or_forks_at_a_near_tie(out["off"][0], out["mtp"][0],
                                                    out["off"][1], out["mtp"][1])
