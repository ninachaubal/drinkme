"""The Qwen4 preview architecture (model_type qwen4_exp: Qwen3.8-Flash-Next's
family, transformers 5.26 Qwen4Exp*): its checkpoints packed, verified,
rebuilt upstream byte for byte, loaded, and served. Qwen4-35B-A3B
(qwen4_moe, transformers 5.26 Qwen4Moe*: the same modeling code under other
class names) is held to the same tests: the toys in both layouts, and a
`..._on_qwen4_moe` test beside each that drives the model's own classes.

The checkpoints are tests/qwen4_toys.write_qwen4_exp_toy's, in both layouts
a real checkpoint of the family ships: Flash-Next's composite
(model.language_model.*, a vision tower, the PLE n-gram table split into
12 `shard_{k}` pieces across two safetensors files, three I64 buffers, an
MTP head under mtp.*) and Clay's text export (model.* at the root, one
unsharded table, `qwen_sparse_attention` labels, no head).

  pack     every tensor byte for byte: the codec's (the trunk's big
           Linears, PLE's key / value projections, the experts as records
           with the shared expert as their last slot) by `drinkme verify`,
           and every source shard rebuilt to its sha256 by `verify
           --upstream` — the n-gram pieces, the I64 buffers and the MTP head
           among the raw remainder
  load     the n-gram table joined in numeric piece order (shard_10 after
           shard_9), as transformers' Concatenate joins it; the compressed
           tree's and the streamed stock arm's logits bitwise
           from_pretrained's on the CPU (every route there is stock's
           arithmetic); a missing piece refused by name
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.qwen4_toys import FAMILIES, QWEN4, write_qwen4_exp_toy  # noqa: E402
from tests.test_moe_pack import COMMIT, REPO, _meta, _pack, _resolver, _snapshot  # noqa: E402
from tests.test_upstream import hub_listing_of  # noqa: E402
from tests.torch_refs import torch_reference  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

IDS = torch.tensor([[3, 17, 5, 30, 22, 9, 41, 2, 33, 11, 7, 50, 1, 4, 55, 28] * 3])
DELTA_RULES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
TABLE = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
LAYOUTS = ("composite", "text")
# (family, layout): qwen4_exp's keep their layout as their id
TOYS = ([pytest.param(("qwen4_exp", layout), id=layout) for layout in LAYOUTS]
        + [pytest.param(("qwen4_moe", layout), id=f"qwen4_moe-{layout}") for layout in LAYOUTS])


@pytest.fixture(scope="module", autouse=True)
def _torch_delta_rules():
    """The GatedDeltaNet recurrences as the pure-torch references (the
    modeling module binds fla's Triton kernels at import, which a CPU tensor
    cannot reach, and with `kernels` installed each global is kernels' Func
    module around them: tests/torch_refs.py; tests/test_moe_qwen3_5.py does
    the same)."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    saved = {(mod, name): getattr(mod, name) for mod in (modeling_qwen4_exp, modeling_qwen4_moe)
             for name in DELTA_RULES}
    for (mod, name), fn in saved.items():
        setattr(mod, name, torch_reference(fn))
    yield
    for (mod, name), fn in saved.items():
        setattr(mod, name, fn)


def test_the_delta_rules_are_the_torch_references():
    """The fixture above binds the bare torch functions, not a hub wrapper
    or kernels' Func (which keeps the function only in a closure), in both
    families' modeling modules."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    for mod in (modeling_qwen4_exp, modeling_qwen4_moe):
        for name in DELTA_RULES:
            fn = getattr(mod, name)
            assert not isinstance(fn, torch.nn.Module) and fn.__name__ == name, (mod.__name__, name)
            assert getattr(fn, "__wrapped__", None) is None, (mod.__name__, name)


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).numpy().view(np.uint16)


@pytest.fixture(scope="module", params=TOYS)
def toy(request, tmp_path_factory):
    """(layout, snapshot, pack dir, {checkpoint name: the array written});
    the family is the snapshot's model_type."""
    family, layout = request.param
    root = str(tmp_path_factory.mktemp(f"{family}-{layout}"))
    snap = _snapshot(root)
    written = write_qwen4_exp_toy(snap, composite=layout == "composite", family=family)
    return layout, snap, _pack(snap, os.path.join(root, "pack")), written


def _compressed(snap: str, pack_dir: str, device: str = "cpu"):
    from drinkme.serving import checkpoint
    from drinkme.serving.engines import build_compressed_model

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        model, *_ = build_compressed_model(REPO, COMMIT, pack_dir, device=device)
    return model


def _stock(snap: str, device: str = "cpu"):
    from drinkme import arms

    return arms.load_stock_streaming(REPO, COMMIT, device=device, snap=snap)


def _reference(snap: str):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()


# ------------------------------------------------------------ the tables ---

def test_the_family_is_in_every_table(toy):
    """The served tree is transformers' Qwen4ExpForCausalLM (qwen4_moe's:
    Qwen4MoeForCausalLM), its vision tower attached at model.visual for the
    composite; model.language_model.* is renamed model.* (arms._TEXT_WRAP,
    upstream._TEXT_WRAP) and mtp.* is skipped (arms._NON_TEXT_TOWERS); its
    experts pack as records with the shared expert (codec/experts.py); the
    n-gram pieces are a split parameter (arms._SPLIT_PARAMS); the class-keyed
    tables name classes the tree has (the stable router, the QSA indexer
    route, the verify's DeltaNet and PLE captures); mlx refuses it by name."""
    from transformers import AutoConfig

    from drinkme import arms, runtimes, upstream
    from drinkme.codec import experts as ex
    from drinkme.serving import moe_router, mtp, qsa

    layout, snap, _pack_dir, _w = toy
    cfg = AutoConfig.from_pretrained(snap)
    family = cfg.model_type.removesuffix("_text")
    c = FAMILIES[family]
    model = arms.skeleton(cfg, vision=True)
    assert type(model).__name__ == f"{c}ForCausalLM"
    assert model.config.model_type == f"{family}_text"
    assert set(model.config.layer_types) == {"linear_attention", "indexed_attention"}
    to_skel = arms.ckpt_to_skel(cfg, vision=True)
    if layout == "composite":
        assert type(model.model.visual).__name__ == f"{c}VisionModel"
        assert to_skel("model.language_model.layers.0.mlp.experts.gate_up_proj") == \
            "model.layers.0.mlp.experts.gate_up_proj"
        assert to_skel("model.visual.blocks.0.attn.qkv.weight") == "model.visual.blocks.0.attn.qkv.weight"
        assert to_skel("mtp.fc_hidden.weight") is None
    else:
        assert to_skel("model.layers.0.mlp.experts.gate_up_proj") == "model.layers.0.mlp.experts.gate_up_proj"
    classes = {type(m).__name__ for m in model.modules()}
    for mt in (family, f"{family}_text"):
        assert arms._TEXT_WRAP[mt] == upstream._TEXT_WRAP[mt] == ("model.language_model.", "model.")
        assert ex.family_parts(mt) == {}
        assert ex.SHARED_EXPERTS[mt] == ("shared_expert", "shared_expert_gate")
        assert moe_router.ROUTERS[mt] == f"{c}TextTopKRouter" in classes
        assert mt in runtimes.MLX_NO_TRUNK_MODEL_TYPES
    assert moe_router.ROUTERS[family] in moe_router.STABLE
    assert qsa.INDEXER_CLASSES & classes == {f"{c}TextQSAIndexer"}
    assert mtp.CAPTURE_CLASSES & classes == {f"{c}TextGatedDeltaNet"}
    assert mtp.PLE_CLASSES & classes == {f"{c}TextPLELayer"}
    assert arms._VISION_TOWERS[family] == ("model.visual",)
    assert arms.split_param(family, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_11.weight") \
        == ("model.layers.1.ple.ple_embedding.ngram_embedding", "weight", 11)
    assert arms.split_param(family, TABLE) is None


# -------------------------------------------------------------- the pack ---

def test_the_pack_verifies_and_rebuilds_every_source_shard(toy):
    """`drinkme verify` passes, and `verify --upstream` rebuilds every
    source shard to the publisher's sha256: the packed tensors decoded, the
    n-gram pieces, the I64 buffers, the vision tower and the MTP head out of
    the embedded checkpoint as written."""
    from drinkme import upstream
    from drinkme.codec.pack import verify_pack

    layout, snap, pack_dir, _w = toy
    lines = []
    verify_pack(pack_dir, progress=lines.append)
    assert lines and lines[0].startswith("verified, manifest and all")
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MATCH and v.ok, v.summary()
    assert [f.name for f in v.weights()] == [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]


def test_the_pack_codes_the_big_linears_and_carries_the_rest_raw(toy):
    """What the codec packs (the trunk's DeltaNet and attention projections,
    PLE's key / value projections, the experts as records) and what rides raw
    in the embedded checkpoint, byte for byte as written: the n-gram pieces
    as the release splits them, the I64 buffers, the hyper-connection
    mixers, the indexer, the MTP head."""
    from safetensors.torch import load_file

    layout, snap, pack_dir, written = toy
    meta = _meta(pack_dir)
    coded = set(meta["tensorInfo"])
    assert {"model.layers.1.ple.key_proj", "model.layers.1.ple.value_proj",
            "model.layers.3.self_attn.q_proj", "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.3.mlp.experts.gate_up_proj"} <= coded
    assert not any("hyper_connection" in n or "indexer" in n or "ngram" in n for n in coded)
    block = meta["experts"]["modules"]["model.layers.0.mlp.experts"]
    assert block["experts"] == QWEN4["E"] and block["shared"] == "model.layers.0.mlp.shared_expert"
    raw = {k: (t.numpy() if t.dtype == torch.int64 else _bits(t))
           for k, t in load_file(os.path.join(pack_dir, "checkpoint", "remainder.safetensors")).items()}
    pre = "model.language_model." if layout == "composite" else "model."
    ple = f"{pre}layers.1.ple.ple_embedding."
    pieces = sorted(k for k in raw if k.startswith(ple + "ngram_embedding."))
    want = ([f"{ple}ngram_embedding.shard_{k}.weight" for k in range(QWEN4["SHARDS"])]
            if layout == "composite" else [f"{ple}ngram_embedding.weight"])
    assert pieces == sorted(want)
    for leaf in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        assert raw[ple + leaf].dtype == np.int64
        assert np.array_equal(raw[ple + leaf], written[ple + leaf])
    for name, arr in raw.items():
        if arr.dtype != np.int64:
            assert np.array_equal(arr, written[name]), name
    assert any(k.startswith("mtp.") for k in raw) == (layout == "composite")


# -------------------------------------------------------------- the load ---

def test_the_loaded_trees_are_from_pretrained_bit_for_bit(toy, monkeypatch):
    """The compressed tree and the streamed stock arm hold the n-gram table
    as transformers joins it (numeric piece order), as a parameter under
    DRINKME_NGRAM_TABLE=device and under the default as it decides here
    (mapped from the file on Linux: every row read back), and their logits
    are from_pretrained's bit for bit on the CPU."""
    from drinkme.serving.ngram_layout import placement

    layout, snap, pack_dir, written = toy
    ref = _reference(snap)
    pre = "model.language_model." if layout == "composite" else "model."
    table = (np.concatenate([written[f"{pre}layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"]
                             for k in range(QWEN4["SHARDS"])])
             if layout == "composite" else written[f"{pre}layers.1.ple.ple_embedding.ngram_embedding.weight"])
    assert np.array_equal(_bits(ref.get_parameter(TABLE)), table)
    with torch.no_grad():
        want = ref(IDS).logits
        for knob in ("device", None):
            if knob is None:
                monkeypatch.delenv("DRINKME_NGRAM_TABLE")
            else:
                monkeypatch.setenv("DRINKME_NGRAM_TABLE", knob)
            where = placement(True).where
            for model in (_compressed(snap, pack_dir), _stock(snap)):
                t = model.get_submodule(TABLE.removesuffix(".weight"))
                assert (type(t).__name__ == "MappedTable") == (where == "mapped"), (knob, where)
                if where == "mapped":
                    rows = t(torch.arange(t.num_embeddings).view(1, -1, 1)).view(t.num_embeddings, -1)
                    assert np.array_equal(_bits(rows), table)
                else:
                    assert np.array_equal(_bits(model.get_parameter(TABLE)), table)
                assert torch.equal(model(IDS).logits, want)


def test_the_agreement_gates_reference_is_from_pretrained_as_built(toy):
    """bench/qwen4_agreement.py's reference and floors (load_reference) are
    transformers' model as from_pretrained builds it: the tensors it keeps
    in float32 (the rotary inv_freq) stay float32, bit for bit, where a cast
    of the loaded model to bfloat16 rounded them and moved every reference
    position's RoPE angle against the arms', which keep them."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "qwen4_agreement_under_test", os.path.join(os.path.dirname(__file__), "..", "bench", "qwen4_agreement.py"))
    qa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qa)
    _layout, snap, _pack_dir, _w = toy
    want = _reference(snap)
    got = qa.load_reference(snap, "cpu")
    assert want.model.rotary_emb.inv_freq.dtype == torch.float32
    a, b = dict(want.named_parameters()) | dict(want.named_buffers()), dict(got.named_parameters()) | dict(got.named_buffers())
    assert a.keys() == b.keys()
    for name, t in a.items():
        assert b[name].dtype == t.dtype and torch.equal(b[name], t), name
    with torch.no_grad():
        assert torch.equal(got(IDS).logits, want(IDS).logits)


@pytest.mark.parametrize("placement", ["device", "mapped"])
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_the_agreement_gates_streamed_reference_is_its_from_pretrained_one(toy, monkeypatch, placement, attn):
    """--reference-loader stream (load_reference_streamed) is load_reference's model: the same
    names, dtypes and bytes (the rotary inv_freq float32), the same attention implementation, and
    bit-equal logits, the n-gram table resident or mapped from its file (then excepted by name)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "qwen4_agreement_under_test", os.path.join(os.path.dirname(__file__), "..", "bench", "qwen4_agreement.py"))
    qa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qa)
    _layout, snap, _pack_dir, _w = toy
    want = qa.load_reference(snap, "cpu", attn=attn)
    monkeypatch.setenv("DRINKME_NGRAM_TABLE", placement)
    got = qa.load_reference_streamed(snap, "cpu", attn=attn)
    assert got.config._attn_implementation == want.config._attn_implementation == attn
    assert got.config._experts_implementation == want.config._experts_implementation
    skip = TABLE.removesuffix(".weight") + "." if placement == "mapped" else None
    a, b = dict(want.named_parameters()) | dict(want.named_buffers()), dict(got.named_parameters()) | dict(got.named_buffers())
    if skip:
        assert type(got.get_submodule(skip[:-1])).__name__ == "MappedTable"
        a = {n: t for n, t in a.items() if not n.startswith(skip)}
    assert a.keys() == b.keys()
    for name, t in a.items():
        assert b[name].dtype == t.dtype and torch.equal(b[name], t), name
    with torch.no_grad():
        assert torch.equal(got(IDS).logits, want(IDS).logits)


@pytest.mark.parametrize("gone, match", [
    (11, r"the pieces of .*ngram_embedding.weight hold 2112 rows, not 2304"),
    (4, r"pieces of .*ngram_embedding.weight are \[0, 1, 2, 3, 5"),
])
def test_a_missing_ngram_piece_is_refused_by_name(tmp_path, gone, match):
    """A checkpoint whose n-gram table lacks a piece does not load with the
    rows left as allocated: the walker names what is missing (the last
    piece by the rows it falls short, another by the gap in the indices)."""
    from safetensors.torch import load_file, save_file

    snap = _snapshot(str(tmp_path))
    write_qwen4_exp_toy(snap, sharded=False, mtp=False)
    path = os.path.join(snap, "model.safetensors")
    tensors = load_file(path)
    del tensors[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{gone}.weight"]
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=match):
        _stock(snap)


# ================================================================ serving ===
#
# transformers' own Qwen4ExpForCausalLM at random init in fp32
# (tests/qwen4_toys.tiny_qwen4_exp: QSA's dense window is 11 tokens, its
# groups 4 tokens, its budget 2 groups), so every prompt below prunes. The
# reference is transformers' indexer over its DynamicCache; drinkme's runs
# the batched indexer over the engine's live-window static cache
# (kvcache.LiveStaticCompressedLayer). The QSA tests drive the toy's QSA
# layer (layer 3) alone, its attention module over random hidden states, so
# they reach no DeltaNet or PLE surface.

QSA = 3  # the toy's QSA layer
R = 4  # its group size (indexer_compress_ratio)


def _tiny(family: str = "qwen4_exp"):
    from tests.qwen4_toys import tiny_qwen4_exp

    return tiny_qwen4_exp(family=family)


def _rope(model, T: int, start: int = 0, batch: int = 1, dtype=torch.float32):
    pos = torch.arange(start, start + T).view(1, 1, -1).expand(3, batch, -1)
    return model.model.rotary_emb(torch.zeros(1, dtype=dtype), pos)


def _step(model, cache, h, start: int, route: str = "batched", pad=None):
    """One forward of hidden states h [B, T, hidden] through the toy's QSA
    attention (KV write, indexer, attention) over `cache` (None: none) at
    positions start.., the indexer bound to `route`, row b's first pad[b]
    positions padding. Returns (the indexer's KV indices, the counts it
    read: masking_utils.create_compression_mask's, as the model builds
    them)."""
    from transformers.masking_utils import create_compression_mask

    from drinkme.serving import qsa

    qsa.install(model, route)
    attn = model.model.layers[QSA].self_attn
    assert qsa.indexers(model) == [attn.indexer]  # the route has its indexer to bind
    B, T = h.shape[:2]
    padding = None if pad is None else torch.stack([(torch.arange(start + T) >= p).long() for p in pad])
    counts = create_compression_mask(config=model.config, inputs_embeds=h, attention_mask=padding, cache=cache)
    got = []
    hook = attn.indexer.register_forward_hook(lambda m, a, kw, out: got.append(out), with_kwargs=True)
    try:
        attn(h, _rope(model, T, start, B, h.dtype), attention_mask=counts, cache=cache)
    finally:
        hook.remove()
    return got[0], counts


def _picked(idx, kv: int) -> torch.Tensor:
    """[B, T, kv] bool: the tokens a selection's KV indices keep."""
    from transformers.masking_utils import build_selection_mask

    return build_selection_mask(idx, kv)


def _assert_same_selection(model, h, start, counts, keys, ours, theirs) -> int:
    """`ours` keeps the tokens the reference's selection `theirs` keeps
    wherever a query's top-k boundary is tie-free; where groups tie AT the
    boundary (the toy's two relu heads score many groups exactly 0, and
    torch.topk's order inside a tie depends on its input's length: the live
    layer's capacity against the dynamic cache's), the two may keep
    different ones of the tied groups, the same number of tokens, and
    nothing else. Scores by the reference's arithmetic over `keys`, the
    pooled keys [B, G, d] the reference scored. Returns the rows that
    differed."""
    import sys

    ix = model.model.layers[QSA].self_attn.indexer
    apply_rotary_pos_emb = sys.modules[type(ix).__module__].apply_rotary_pos_emb
    B, T = h.shape[:2]
    kv = counts.shape[-1] - 1
    a, w = _picked(ours, kv), _picked(theirs, kv)
    if torch.equal(a, w):
        return 0
    cos, sin = _rope(model, T, start, B, h.dtype)
    q = ix.index_qk_proj(h)[..., :ix.index_n_heads * ix.index_head_dim]
    q = apply_rotary_pos_emb(ix.q_layernorm(q.reshape(B, T, -1, ix.index_head_dim)), cos=cos, sin=sin,
                             unsqueeze_dim=2)
    scores = (q.float() @ keys.transpose(-1, -2).float().unsqueeze(1)).relu().sum(-2) / ix.index_head_dim ** 0.5
    k, tied = ix.token_budget // R, 0
    for b in range(B):
        for t in range(T):
            if torch.equal(a[b, t], w[b, t]):
                continue
            whole = int(counts[b, kv - T + t + 1]) // R  # the groups query t sees whole
            sc = scores[b, t, :whole]
            kth = sc.sort(descending=True).values[min(k, whole) - 1]
            for x in (a[b, t] != w[b, t]).nonzero().flatten().tolist():
                g = (int(counts[b, x + 1]) - 1) // R  # token x's group, by its rank
                assert g < whole and sc[g] == kth, (b, t, x)
            assert int(a[b, t].sum()) == int(w[b, t].sum()), (b, t)
            tied += 1
    return tied


def _stream(layer, name: str = "indexer"):
    """(pooled keys, tail) of a compressed cache layer."""
    return layer.compressed_states[name], layer.compression_tails[name]


@pytest.mark.parametrize("T, pad", [(40, (0,)), (64, (0, 9)), (13, (0,))])
def test_the_batched_indexer_selects_the_references_tokens(T, pad, family="qwen4_exp"):
    """Over a prompt past the dense window (left-padded rows too), the
    batched indexer keeps the reference's tokens, over the engine's live
    cache and over no cache, its scoring in one chunk and in chunks of a
    few queries; over the live cache it stores the reference's pooled keys
    and tail."""
    from transformers import DynamicCache

    from drinkme.serving import qsa
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny(family)
    torch.manual_seed(1)
    h = torch.randn(len(pad), T, cfg.hidden_size)
    theirs = DynamicCache(config=cfg)
    with torch.no_grad():
        want, counts = _step(model, theirs, h, 0, "reference", pad)
        keys = _stream(theirs.layers[QSA])[0]
        for elems in (qsa.SCORE_ELEMS, 7 * 2 * keys.shape[1] * len(pad)):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(qsa, "SCORE_ELEMS", elems)
                live = LiveStaticCache(config=cfg, max_cache_len=96)
                got, c = _step(model, live, h, 0, "batched", pad)
                assert torch.equal(c, counts)
                _assert_same_selection(model, h, 0, counts, keys, got, want)
                got, _ = _step(model, None, h, 0, "batched", pad)
                _assert_same_selection(model, h, 0, counts, keys, got, want)
        mine, tail = _stream(live.layers[QSA])
        groups = int(counts[:, -1].min()) // R
        assert torch.equal(mine[:, :groups], keys[:, :groups])
        assert torch.equal(tail, _stream(theirs.layers[QSA])[1])
    assert not bool(_picked(want, T)[0, -1].all()), "the toy's prompt must prune"


@pytest.mark.parametrize("T, pad", [(40, (0,)), (64, (0, 9))])
def test_the_batched_indexer_selects_the_references_tokens_on_qwen4_moe(T, pad):
    """The same, through Qwen4MoeTextQSAIndexer against its own reference."""
    test_the_batched_indexer_selects_the_references_tokens(T, pad, "qwen4_moe")


def test_the_batched_indexer_follows_the_cache_through_decode():
    """Prefill then one-token steps: at every step the batched indexer over
    the live cache keeps the reference's tokens (the reference over
    transformers' DynamicCache), and the two caches hold the same pooled
    keys and tail (the batched forward writes them as the reference
    does)."""
    from transformers import DynamicCache

    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny()
    torch.manual_seed(2)
    ours, theirs = LiveStaticCache(config=cfg, max_cache_len=64), DynamicCache(config=cfg)
    T0, steps = 30, 12
    h = torch.randn(1, T0 + steps, cfg.hidden_size)
    with torch.no_grad():
        for a, b in [(0, T0)] + [(T0 + i, T0 + i + 1) for i in range(steps)]:
            got, counts = _step(model, ours, h[:, a:b], a, "batched")
            want, _ = _step(model, theirs, h[:, a:b], a, "reference")
            _assert_same_selection(model, h[:, a:b], a, counts, _stream(theirs.layers[QSA])[0], got, want)
    n = T0 + steps
    (mine, my_tail), (ref, ref_tail) = _stream(ours.layers[QSA]), _stream(theirs.layers[QSA])
    assert torch.equal(mine[:, :n // R], ref[:, :n // R]) and torch.equal(my_tail, ref_tail)


def test_a_mask_no_wider_than_the_dense_window_is_dense():
    """budget + ratio - 1 = 11: a forward whose counts span at most 11
    tokens keeps every token each query sees (the reference's answer there,
    exactly), and still writes its pooled keys and tail to the cache; the
    next token, the 12th, is scored and its query prunes."""
    from transformers import DynamicCache

    from drinkme.serving import qsa
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny()
    assert qsa.dense_window(cfg) == 11
    torch.manual_seed(3)
    h = torch.randn(1, 11, cfg.hidden_size)
    live, theirs = LiveStaticCache(config=cfg, max_cache_len=64), DynamicCache(config=cfg)
    with torch.no_grad():
        got, counts = _step(model, live, h, 0, "batched")
        want, _ = _step(model, theirs, h, 0, "reference")
    causal = torch.ones(11, 11, dtype=torch.bool).tril().unsqueeze(0)
    assert torch.equal(_picked(got, 11), causal) and torch.equal(_picked(want, 11), causal)
    assert got.shape == want.shape == (1, 11, cfg.indexer_budget + R - 1)
    (mine, tail), (ref, ref_tail) = _stream(live.layers[QSA]), _stream(theirs.layers[QSA])
    assert torch.equal(mine[:, :11 // R], ref[:, :11 // R]) and torch.equal(tail, ref_tail)
    with torch.no_grad():
        nxt = torch.randn(1, 1, cfg.hidden_size)
        got, counts = _step(model, live, nxt, 11, "batched")
        want, _ = _step(model, theirs, nxt, 11, "reference")
    _assert_same_selection(model, nxt, 11, counts, _stream(theirs.layers[QSA])[0], got, want)
    assert int(_picked(got, 12).sum()) == cfg.indexer_budget < 12


def test_a_packed_mask_takes_transformers_forward():
    """Packed sequences (1-D counts from cu_seq_lens_q, a shape drinkme's
    engine never builds) go to transformers' own indexer forward."""
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

    from drinkme.serving import qsa

    model, cfg = _tiny()
    ix = model.model.layers[QSA].self_attn.indexer
    h = torch.randn(1, 30, cfg.hidden_size)
    cu = torch.tensor([0, 17, 30], dtype=torch.int32)
    counts = create_compression_mask(config=cfg, inputs_embeds=h, attention_mask=None, cu_seq_lens_q=cu,
                                     group_size=R)
    assert counts.ndim == 1
    rope = _rope(model, 30)
    with torch.no_grad():
        assert torch.equal(qsa.indexer_forward(ix, h, rope, counts),
                           Qwen4ExpTextQSAIndexer.forward(ix, h, rope, counts))


def _fed(model, cfg, h, cuts, L: int = 64, pad=None):
    """A fresh live cache fed h's tokens in forwards cut at `cuts` (row b's
    first pad[b] positions padding)."""
    from drinkme.serving.kvcache import LiveStaticCache

    cache = LiveStaticCache(config=cfg, max_cache_len=L)
    with torch.no_grad():
        for a, b in zip(cuts, cuts[1:]):
            _step(model, cache, h[:, a:b], a, pad=pad)
    return cache


def _close(x, y) -> bool:
    return (x.float() - y.float()).abs().max().item() <= 1e-5 * max(y.float().abs().max().item(), 1e-3)


def _assert_layer_is(a, b, n: int, exact: bool = True) -> None:
    """Live compressed layer `a` holds what `b`, a layer fed only n tokens,
    holds: the KV window, each token's raw state and count, the pooled keys
    of the complete groups, and the tail (the incomplete group's raw states,
    zeros after them). `exact`: bit for bit, else to fp32 ulps (the same
    tokens through forwards of other widths)."""
    same = torch.equal if exact else _close
    assert a.live == b.live == n and int(a.cumulative_length) == int(b.cumulative_length) == n
    assert same(a.keys[:, :, :n], b.keys[:, :, :n]) and same(a.values[:, :, :n], b.values[:, :, :n])
    assert torch.equal(a.stream_counts[:, :n + 1], b.stream_counts[:, :n + 1])
    assert same(a.raw_states["indexer"][:, :n], b.raw_states["indexer"][:, :n])
    (pa, ta), (pb, tb) = _stream(a), _stream(b)
    assert same(pa[:, :n // R], pb[:, :n // R])
    assert same(ta, tb) and not bool(ta[:, n % R:].any())


def test_the_capacity_follows_the_cache_not_the_first_prompt():
    """The live QSA layer sizes its pooled keys, tail and raw states from
    max_cache_len, so a 10-token and a 1,000-token first prompt leave the
    same shapes (transformers sizes the pooled keys from the first forward's
    counts, here the live window: a 10-token prefill holds 3 groups and the
    step that opens a 4th writes past them); then 40 one-token steps past
    the 10-token prefill's last group, each keeping the reference's
    tokens."""
    from transformers import DynamicCache

    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny()
    torch.manual_seed(4)
    h = torch.randn(1, 1000, cfg.hidden_size)
    shapes = []
    caches = [LiveStaticCache(config=cfg, max_cache_len=1100) for _ in range(2)]
    with torch.no_grad():
        for cache, T in zip(caches, (10, 1000)):
            _step(model, cache, h[:, :T], 0)
            layer = cache.layers[QSA]
            shapes.append([tuple(t.shape) for t in (*_stream(layer), layer.raw_states["indexer"],
                                                    layer.stream_counts, layer.keys)])
        assert shapes[0] == shapes[1] == [(1, 275, 16), (1, R, 32), (1, 1100, 32), (1, 1101), (1, 2, 1100, 16)]
        short, theirs = caches[0], DynamicCache(config=cfg)
        _step(model, theirs, h[:, :10], 0, "reference")
        for t in range(10, 50):
            got, counts = _step(model, short, h[:, t:t + 1], t)
            want, _ = _step(model, theirs, h[:, t:t + 1], t, "reference")
            _assert_same_selection(model, h[:, t:t + 1], t, counts, _stream(theirs.layers[QSA])[0], got, want)
    assert short.layers[QSA].live == 50 and [tuple(t.shape) for t in _stream(short.layers[QSA])] == shapes[0][:2]
    assert torch.equal(_stream(short.layers[QSA])[0][:, :50 // R], _stream(theirs.layers[QSA])[0][:, :50 // R])


@pytest.mark.parametrize("drop", [1, R - 1, R, R + 1, 2 * R + 1])
def test_a_rewind_by_drop_is_a_cache_fed_only_the_kept_tokens(drop):
    """A 21-token prompt then a 10-row forward (a verify's shape), rewound
    by `drop` on the layer (LiveStaticCompressedLayer.rewind, what mtp.py's
    rewind calls): every surface is a cache fed only the kept tokens, and
    the next forward over each keeps the same tokens."""
    model, cfg = _tiny()
    torch.manual_seed(5)
    P, M = 21, 10
    n = P + M - drop
    h = torch.randn(1, P + M + 6, cfg.hidden_size)
    got = _fed(model, cfg, h, (0, P, P + M))
    got.layers[QSA].rewind(drop)
    ref = _fed(model, cfg, h, (0, P, n))
    _assert_layer_is(got.layers[QSA], ref.layers[QSA], n, exact=False)
    with torch.no_grad():
        a, counts = _step(model, got, h[:, n:n + 6], n)
        b, _ = _step(model, ref, h[:, n:n + 6], n)
    _assert_same_selection(model, h[:, n:n + 6], n, counts, _stream(ref.layers[QSA])[0], a, b)
    _assert_layer_is(got.layers[QSA], ref.layers[QSA], n + 6, exact=False)


def test_a_rewind_counts_out_padding():
    """Two rows, the second left-padded by 6: a rewind by 5 rebuilds each
    row's tail from its own count (the stream ranks valid tokens only), so
    both rows are a cache fed only the kept positions."""
    model, cfg = _tiny()
    torch.manual_seed(10)
    h = torch.randn(2, 31, cfg.hidden_size)
    got = _fed(model, cfg, h, (0, 21, 31), pad=(0, 6))
    got.layers[QSA].rewind(5)
    ref = _fed(model, cfg, h, (0, 21, 26), pad=(0, 6))
    a, b = got.layers[QSA], ref.layers[QSA]
    assert a.stream_counts[:, 26].tolist() == [26, 20]
    for row, n in ((0, 26), (1, 20)):
        (pa, ta), (pb, tb) = _stream(a), _stream(b)
        assert _close(a.raw_states["indexer"][row, :n], b.raw_states["indexer"][row, :n])
        assert _close(pa[row, :n // R], pb[row, :n // R]) and _close(ta[row], tb[row])
        assert not bool(ta[row, n % R:].any())


def test_restore_rows_rewinds_the_qsa_layer_and_refuses_upstreams():
    """mtp._restore_rows, the verify's rewind, over a cache whose only
    written layer is the QSA layer (its DeltaNet layers never ran, so this
    reaches no DeltaNet capture): a 10-row verify kept to 3 rewinds the live
    layer through its rewind, to a cache fed only the kept rows; a
    transformers StaticCompressedLayer, whose counter alone would leave the
    rejected rows in its tail, is refused."""
    from transformers.cache_utils import StaticCompressedLayer

    from drinkme.serving import mtp

    model, cfg = _tiny()
    torch.manual_seed(9)
    h = torch.randn(1, 31, cfg.hidden_size)
    got = _fed(model, cfg, h, (0, 21, 31))
    cap = mtp._Capture()
    cap.rows = 10
    mtp._restore_rows(got, cap, keep=3)
    _assert_layer_is(got.layers[QSA], _fed(model, cfg, h, (0, 21, 24)).layers[QSA], 24, exact=False)
    bare = _fed(model, cfg, h, (0, 21))
    bare.layers[QSA] = StaticCompressedLayer(max_cache_len=64)
    cap.rows = 10
    with pytest.raises(RuntimeError, match="compression tail"):
        mtp._restore_rows(bare, cap, keep=3)


def test_a_context_checkpoint_restores_the_layer_mid_group():
    """ctx_checkpoints' restore to n = 23 (n mod 4 = 3, mid-group) after the
    cache moved on 13 tokens: the full layer rewinds by length to a cache
    fed only the 23 tokens, bit for bit, and the next turn over it is that
    cache's, bit for bit."""
    from drinkme.serving import ctx_checkpoints

    model, cfg = _tiny()
    torch.manual_seed(6)
    h = torch.randn(1, 43, cfg.hidden_size)
    turn = torch.randn(1, 7, cfg.hidden_size)
    got = _fed(model, cfg, h, (0, 23))
    assert ctx_checkpoints.layer_kind(got.layers[QSA]) == ctx_checkpoints.FULL
    ck = ctx_checkpoints.snapshot(got, task=0)
    with torch.no_grad():
        _step(model, got, h[:, 23:31], 23)
        for t in range(31, 36):
            _step(model, got, h[:, t:t + 1], t)
    ctx_checkpoints.restore(got, ck)
    ref = _fed(model, cfg, h, (0, 23))
    _assert_layer_is(got.layers[QSA], ref.layers[QSA], 23)
    with torch.no_grad():
        a, _ = _step(model, got, turn, 23)
        b, _ = _step(model, ref, turn, 23)
    assert torch.equal(a, b)
    _assert_layer_is(got.layers[QSA], ref.layers[QSA], 30)


def test_a_slot_round_trip_carries_the_qsa_layer():
    """slotstore's cache_state -> apply_state into a cache that served
    another first prompt (3 tokens against the slot's 29): state_mismatch
    finds nothing to refuse (no shape depends on the first prompt), the
    restored layer resyncs its window, and the next forward over it keeps
    the tokens the slot's own cache keeps, bit for bit."""
    from drinkme.serving import slotstore

    model, cfg = _tiny()
    torch.manual_seed(7)
    h = torch.randn(1, 37, cfg.hidden_size)
    src = _fed(model, cfg, h, (0, 29))
    tensors, flags, ints = slotstore.cache_state(src)
    tensors = {k: v.clone() for k, v in tensors.items()}
    dst = _fed(model, cfg, torch.randn(1, 3, cfg.hidden_size), (0, 3))
    assert slotstore.state_mismatch(dst, tensors, flags, ints) is None
    slotstore.apply_state(dst, tensors, flags, ints)
    _assert_layer_is(dst.layers[QSA], src.layers[QSA], 29)
    with torch.no_grad():
        a, _ = _step(model, dst, h[:, 29:37], 29)
        b, _ = _step(model, src, h[:, 29:37], 29)
    assert torch.equal(a, b)
    _assert_layer_is(dst.layers[QSA], src.layers[QSA], 37)


def test_the_batched_route_is_the_reference_far_past_the_dense_window():
    """A 200-token prompt (50 groups against a budget of 2: 48 complete
    groups beyond it) prefilled in three forwards, then 10 one-token steps,
    the batched route scoring 5 queries a chunk over the live cache: every
    query keeps the reference's tokens (the reference over transformers'
    DynamicCache), and both caches hold the same pooled keys and tail."""
    from transformers import DynamicCache

    from drinkme.serving import qsa
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny()
    torch.manual_seed(8)
    h = torch.randn(1, 210, cfg.hidden_size)
    ours, theirs = LiveStaticCache(config=cfg, max_cache_len=256), DynamicCache(config=cfg)
    cuts = [(0, 64), (64, 128), (128, 200)] + [(t, t + 1) for t in range(200, 210)]
    with torch.no_grad(), pytest.MonkeyPatch.context() as mp:
        mp.setattr(qsa, "SCORE_ELEMS", 5 * 2 * (256 // R))
        for a, b in cuts:
            got, counts = _step(model, ours, h[:, a:b], a)
            want, _ = _step(model, theirs, h[:, a:b], a, "reference")
            _assert_same_selection(model, h[:, a:b], a, counts, _stream(theirs.layers[QSA])[0], got, want)
            assert not bool(_picked(want, b)[0, -1].all())
    (mine, tail), (ref, ref_tail) = _stream(ours.layers[QSA]), _stream(theirs.layers[QSA])
    assert torch.equal(mine[:, :210 // R], ref[:, :210 // R]) and torch.equal(tail, ref_tail)


def test_on_one_cache_the_routes_are_bit_identical():
    """Over the same cache (the live layer: same capacity, so torch.topk
    breaks a tie over the same input), the batched route's KV indices are
    the reference's bit for bit past the dense window, scored in one chunk
    and in chunks of 3 queries (each chunk's [B, queries, heads, groups]
    scores at most SCORE_ELEMS); inside the window it keeps the same tokens
    (in rank order, where the reference lists them by score). The two caches
    end identical."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as modeling

    from drinkme.serving import qsa
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny()
    torch.manual_seed(11)
    h = torch.randn(1, 130, cfg.hidden_size)
    cuts = [(0, 8)] + [(t, t + 1) for t in range(8, 12)] + [(12, 64), (64, 120)] + [
        (t, t + 1) for t in range(120, 130)]
    groups = 256 // R
    for elems in (qsa.SCORE_ELEMS, 3 * 2 * groups):
        scored = []
        select = modeling.select_compression_indices

        def recording(scores, *a, **kw):
            scored.append(scores.numel() * 2)  # the indexer's 2 heads, summed out
            return select(scores, *a, **kw)

        ours, theirs = (LiveStaticCache(config=cfg, max_cache_len=256) for _ in range(2))
        with torch.no_grad(), pytest.MonkeyPatch.context() as mp:
            mp.setattr(qsa, "SCORE_ELEMS", elems)
            for a, b in cuts:
                mp.setattr(modeling, "select_compression_indices", recording)
                got, _ = _step(model, ours, h[:, a:b], a, "batched")
                mp.setattr(modeling, "select_compression_indices", select)
                want, _ = _step(model, theirs, h[:, a:b], a, "reference")
                if b <= qsa.dense_window(cfg):
                    assert torch.equal(_picked(got, b), _picked(want, b)), (a, b)
                else:
                    assert torch.equal(got, want), (a, b)
        assert scored and max(scored) <= elems
        x, y = ours.layers[QSA], theirs.layers[QSA]
        for u, v in zip((*_stream(x), x.raw_states["indexer"], x.stream_counts, x.keys),
                        (*_stream(y), y.raw_states["indexer"], y.stream_counts, y.keys)):
            assert torch.equal(u, v)


def test_the_live_compressed_layer_rewinds_resyncs_and_resets():
    """kvcache.LiveStaticCompressedLayer through the model's own forward:
    the KV window is live-sized; rewind moves it and rebuilds the tail;
    resync takes the window from the counter a restore wrote; reset zeroes
    every tensor it holds."""
    from drinkme.serving.kvcache import LiveStaticCache, LiveStaticCompressedLayer

    model, cfg = _tiny()
    cache = LiveStaticCache(config=cfg, max_cache_len=64)
    layer = cache.layers[QSA]
    assert isinstance(layer, LiveStaticCompressedLayer)
    with torch.no_grad():
        model(torch.arange(3, 23).view(1, -1), cache=cache, use_cache=True)
    assert layer.live == int(layer.cumulative_length) == 20
    assert layer.stream_counts[0, :21].tolist() == list(range(21))
    raw = layer.raw_states["indexer"]
    assert raw[:, :20].abs().sum(-1).gt(0).all() and not bool(raw[:, 20:].any())
    layer.rewind(5)
    tail = _stream(layer)[1]
    assert layer.live == int(layer.cumulative_length) == 15
    assert torch.equal(tail[:, :15 % R], raw[:, 15 // R * R:15]) and not bool(tail[:, 15 % R:].any())
    layer.cumulative_length.fill_(12)
    layer.resync()
    assert layer.live == 12
    layer.reset()
    assert layer.live == 0
    for t in (layer.keys, layer.values, *_stream(layer), raw, layer.stream_counts):
        assert not bool(t.any())


def test_the_route_is_recorded_and_named_in_the_engine_string(monkeypatch, family="qwen4_exp"):
    """route_kernels binds the batched indexer and records it as "qsa";
    DRINKME_QSA=reference keeps transformers' loop; the engine string's qsa
    segment says which, and parses back, followed by the n-gram table's
    placement (the toy's table built on the device). A tree without indexed
    layers has no key and no segment."""
    from drinkme import bench
    from drinkme.serving import kernel_route, qsa

    assert bench.QSA_ROUTES == qsa.ROUTES
    model, cfg = _tiny(family)
    assert len(qsa.indexers(model)) == 1
    rec = kernel_route.route_kernels(model, "cpu")
    assert rec["qsa"] == "batched" and rec["ngram_table"] == "device"
    assert all(m.__dict__.get("forward") is not None for m in qsa.indexers(model))
    assert kernel_route.describe(rec).endswith(", qsa batched, ngram device")
    eng = bench.engine_string("torch", "2.12.0", rec, "0.5.2", decode="eager")
    assert eng.endswith(" / qsa batched / ngram device")
    assert bench.parse_engine(eng)["qsa"] == "batched"
    monkeypatch.setenv(qsa.ENV, "reference")
    assert kernel_route.route_kernels(model, "cpu")["qsa"] == "reference"
    assert all("forward" not in m.__dict__ for m in qsa.indexers(model))
    with pytest.raises(ValueError, match="qsa segment"):
        bench.parse_engine(eng.replace("qsa batched", "qsa sparse"))
    dense = {k: v for k, v in rec.items() if k != "qsa"}
    assert "qsa" not in bench.engine_string("torch", "2.12.0", dense, "0.5.2", decode="eager")


def test_the_route_is_recorded_and_named_in_the_engine_string_on_qwen4_moe(monkeypatch):
    test_the_route_is_recorded_and_named_in_the_engine_string(monkeypatch, "qwen4_moe")


# ------------------------------------------------------- the engine ---

# bench/agreement.py's NEAR_TIE_MARGIN: a token whose reference logit is
# within half a logit of the reference's best is a near-tie, not a part
NEAR_TIE = 0.5


def _reference_logits(model, ids: list[int]) -> torch.Tensor:
    """transformers' forward, its own indexer, over the whole sequence."""
    from drinkme.serving import qsa

    qsa.install(model, "reference")
    try:
        with torch.no_grad():
            return model(torch.tensor([ids])).logits[0].float()
    finally:
        qsa.install(model, "batched")


def _served(family: str):
    from drinkme.serving import qsa
    from drinkme.serving.engines import HFEngine
    from tests.qwen4_toys import word_tokenizer

    model, cfg = _tiny(family)
    assert qsa.install(model) == "batched"
    tok = word_tokenizer()
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("DRINKME_PREFIX_SLOTS", raising=False)
        eng = HFEngine(model, tok, model_id="toy", arm="test", meta={}, ctx=512)
    return eng, model, cfg, tok


@pytest.fixture
def served():
    """(engine, model, cfg, tokenizer): the tiny model behind a fresh
    HFEngine with the batched indexer bound, prefix slots and context
    checkpoints on (a fresh one per test: the speculator's bail carries
    across one engine's requests)."""
    return _served("qwen4_exp")


@pytest.fixture
def served_moe():
    """The same over the tiny Qwen4MoeForCausalLM."""
    return _served("qwen4_moe")


def _turn(served, msgs, n: int = 12):
    """One greedy request through the engine, held to the reference teacher-
    forced along the engine's own transcript: every token the engine chose
    is the reference's top-1 there, or within NEAR_TIE of it. Returns the
    result and how many tokens were the reference's top-1."""
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    eng, model, cfg, tok = served
    res = complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n)),
                   lambda d: True)
    prompt = list(tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"])
    got = tok(res.text.strip(), add_special_tokens=False)["input_ids"]
    assert len(got) == res.completion_tokens or res.finish_reason == "stop"
    logits = _reference_logits(model, prompt + got)
    rows = logits[len(prompt) - 1: len(prompt) - 1 + len(got)]
    picked = rows.gather(1, torch.tensor(got).view(-1, 1)).squeeze(1)
    gap = rows.max(dim=1).values - picked
    assert bool((gap <= NEAR_TIE).all()), f"parts beyond a near-tie at {gap.argmax().item()}: {gap.max():.3f}"
    return res, int((gap == 0).sum()), len(got)


def test_the_engine_agrees_with_the_reference_turn_by_turn(served):
    """Four turns of one conversation (each extends the slot), then a
    regenerated last message (restored from the context checkpoint at its
    start): every token the engine serves is the reference's choice
    teacher-forced along that transcript, or a near-tie of it. A cache
    surface a restore left behind (the QSA layer's tail, the PLE states)
    moves the logits by far more than a near-tie."""
    base = " ".join(f"w{(i * 7) % 90 + 3}" for i in range(30))
    convo = [{"role": "user", "content": base}]
    cached, top1, total = [], 0, 0
    for turn in range(4):
        res, a, n = _turn(served, convo)
        cached.append(res.cached_tokens)
        top1, total = top1 + a, total + n
        convo += [{"role": "assistant", "content": res.text},
                  {"role": "user", "content": f"w{turn + 5} w9 w{turn + 11} " * 3}]
    assert cached[0] == 0 and all(c > 0 for c in cached[1:])
    regen = convo[:-3] + [{"role": "user", "content": "w40 w41 w42 w43 " * 3}]
    res, a, n = _turn(served, regen)
    assert res.cached_tokens > 0
    assert top1 + a >= total + n - 2, f"{top1 + a}/{total + n} top-1"


def test_the_engine_agrees_with_the_reference_turn_by_turn_on_qwen4_moe(served_moe):
    test_the_engine_agrees_with_the_reference_turn_by_turn(served_moe)


def test_rejected_drafts_rewind_every_qwen4_surface(served, capsys, monkeypatch):
    """A repetitive prompt the n-gram proposer drafts on, some drafts
    rejected: each rejection rewinds the DeltaNet states, PLE's conv states 1
    and 2, and the QSA layer's KV window and compression tail to the
    accepted row, and every token served is still the reference's choice
    teacher-forced, or a near-tie of it. (The suite pins DRINKME_SPEC=mtp,
    under which a headless engine does not speculate: tests/conftest.py.)

    The near-tie bar alone does not see a QSA tail left holding rejected
    rows on this toy (S2's mutation M9), so the slot's cache after the
    request is also held to a cache fed only the tokens the slot holds,
    surface by surface (fp32: one forward against the engine's prefill,
    decode steps and rewound verifies, to ulps)."""
    from drinkme.serving.kvcache import LiveStaticCache

    monkeypatch.setenv("DRINKME_SPEC", "ngram")
    rep = " ".join(["w22 w28 w24 w47 w45 w47 w78 w73 w24 w47 w7 w24 w47 w71 w19 w22 w59 w47"] * 3)
    capsys.readouterr()
    res, top1, n = _turn(served, [{"role": "user", "content": rep}], n=40)
    seen = capsys.readouterr()
    spec = re.search(r"(\d+)/(\d+) drafts accepted", seen.out + seen.err)
    assert spec and int(spec.group(1)) < int(spec.group(2)), seen.out[-600:] + seen.err[-600:]
    assert top1 >= n - 2

    eng, model, cfg, _tok = served
    slot = max(eng._slots, key=lambda s: s.stamp)
    got, held = slot.cache, len(slot.ids)
    assert held > res.prompt_tokens and int(got.get_seq_length()) == held
    ref = LiveStaticCache(config=cfg, max_cache_len=got.layers[QSA].max_cache_len)
    with torch.no_grad():
        model(torch.tensor([slot.ids]), cache=ref, use_cache=True)
    for i, (a, b) in enumerate(zip(got.layers, ref.layers)):
        if hasattr(a, "recurrent_states"):
            assert int(a.cumulative_length_linear) == held, i
            for s in a.conv_states:
                if a.conv_states[s] is None:
                    continue
                if a.conv_states[s].dtype == torch.long:
                    assert torch.equal(a.conv_states[s], b.conv_states[s]), (i, s)
                else:
                    assert _close(a.conv_states[s], b.conv_states[s]), (i, s)
            assert _close(a.recurrent_states[0], b.recurrent_states[0]), i
        else:
            _assert_layer_is(a, b, held, exact=False)


def test_rejected_drafts_rewind_every_qwen4_moe_surface(served_moe, capsys, monkeypatch):
    """The same over Qwen4MoeForCausalLM: its DeltaNet and PLE classes are
    the verify's captures (mtp.CAPTURE_CLASSES, PLE_CLASSES)."""
    test_rejected_drafts_rewind_every_qwen4_surface(served_moe, capsys, monkeypatch)


def test_a_verify_rewound_to_its_accepted_rows_is_a_cache_that_saw_only_those(family="qwen4_exp"):
    """mtp's capture and _restore_rows on the qwen4_exp cache: a 5-row verify
    kept to 2 leaves every surface as a cache that was fed only the 2 — the
    DeltaNet conv and recurrent states, the PLE layer's conv window (state 1)
    and token history (state 2), and the QSA layer's KV, counter, raw
    indexer states, counts, pooled keys and tail (fp32: batched against
    stepped, to ulps)."""
    from drinkme.serving import mtp
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny(family)
    mtp.install_deltanet_capture(model)
    prompt = torch.tensor([[5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]])
    rows = torch.tensor([[3, 41, 8, 52, 15]])

    def primed():
        cache = LiveStaticCache(config=cfg, max_cache_len=64)
        with torch.no_grad():
            model(prompt, cache=cache, use_cache=True)
        return cache

    got = primed()
    cap = mtp._Capture()
    mtp._ACTIVE = cap
    try:
        with torch.no_grad():
            model(rows, cache=got, use_cache=True)
    finally:
        mtp._ACTIVE = None
    cap.rows = rows.shape[1]  # the rows the verify wrote, as Speculator.cycle sets them
    assert set(cap.extra) == {(1, 1), (1, 2)}  # the PLE layer's two states
    with torch.no_grad():
        mtp._restore_rows(got, cap, keep=2)
    ref = primed()
    with torch.no_grad():
        for j in range(2):
            model(rows[:, j:j + 1], cache=ref, use_cache=True)

    n = prompt.shape[1] + 2
    for i, (a, b) in enumerate(zip(got.layers, ref.layers)):
        if hasattr(a, "recurrent_states"):
            for s in a.conv_states:
                if a.conv_states[s] is None:
                    continue
                if a.conv_states[s].dtype == torch.long:
                    assert torch.equal(a.conv_states[s], b.conv_states[s]), (i, s)
                else:
                    assert _close(a.conv_states[s], b.conv_states[s]), (i, s)
            assert _close(a.recurrent_states[0], b.recurrent_states[0]), i
        else:
            _assert_layer_is(a, b, n, exact=False)


def test_a_verify_rewound_on_qwen4_moe_is_a_cache_that_saw_only_those():
    test_a_verify_rewound_to_its_accepted_rows_is_a_cache_that_saw_only_those("qwen4_moe")


def _positions_of_next_forward(model, cache, ids) -> torch.Tensor:
    """The position ids transformers' rotary embedding is handed by one
    forward of `ids` over `cache` that passes no positions, as a text
    request's decode and verify do (engines.py, mtp.Speculator.cycle):
    transformers 5.26 counts them from Cache.get_seq_length()."""
    seen = []
    hook = model.model.rotary_emb.register_forward_hook(lambda m, args, out: seen.append(args[1].clone()))
    try:
        with torch.no_grad():
            model(ids, cache=cache, use_cache=True)
    finally:
        hook.remove()
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("how", ["rejected-verify", "context-checkpoint"])
def test_a_rewound_cache_counts_and_positions_as_one_fed_only_the_kept_tokens(how, family="qwen4_exp"):
    """A 5-row verify kept to 2 (mtp._restore_rows), and a context
    checkpoint restored after the cache went on 5 tokens, each leave the
    qwen4_exp cache counting what it holds: Cache.get_seq_length() (layer 0,
    a DeltaNet layer: its cumulative_length_linear) and every layer's count
    are a cache fed only the kept tokens', and the next forward's positions,
    which 5.26 takes from that count, are that cache's. A linear count left
    at the rejected rows puts every later token that many positions late."""
    from drinkme.serving import ctx_checkpoints, mtp
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny(family)
    mtp.install_deltanet_capture(model)
    prompt = torch.tensor([[5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]])
    rows = torch.tensor([[3, 41, 8, 52, 15]])
    nxt = torch.tensor([[61, 9, 70]])

    def fed(ids):
        cache = LiveStaticCache(config=cfg, max_cache_len=64)
        with torch.no_grad():
            model(ids, cache=cache, use_cache=True)
        return cache

    got = fed(prompt)
    if how == "rejected-verify":
        cap = mtp._Capture()
        mtp._ACTIVE = cap
        try:
            with torch.no_grad():
                model(rows, cache=got, use_cache=True)
        finally:
            mtp._ACTIVE = None
        cap.rows = rows.shape[1]
        assert int(got.get_seq_length()) == 19
        with torch.no_grad():
            mtp._restore_rows(got, cap, keep=2)
        kept = torch.cat([prompt, rows[:, :2]], 1)
    else:
        ck = ctx_checkpoints.snapshot(got, task=0)
        with torch.no_grad():
            model(rows[:, :3], cache=got, use_cache=True)
            for j in range(3, 5):
                model(rows[:, j:j + 1], cache=got, use_cache=True)
        assert int(got.get_seq_length()) == 19
        ctx_checkpoints.restore(got, ck)
        kept = prompt
    ref, n = fed(kept), kept.shape[1]
    assert int(ref.get_seq_length()) == n
    assert int(got.get_seq_length()) == n
    for i, layer in enumerate(got.layers):
        count = getattr(layer, "cumulative_length_linear", None)
        assert int(layer.cumulative_length if count is None else count) == n, i
    want = _positions_of_next_forward(model, ref, nxt)
    assert torch.equal(want[:, 0], torch.arange(n, n + 3).expand(3, -1))
    assert torch.equal(_positions_of_next_forward(model, got, nxt), want)


@pytest.mark.parametrize("how", ["rejected-verify", "context-checkpoint"])
def test_a_rewound_qwen4_moe_cache_counts_and_positions_as_one_fed_only_the_kept_tokens(how):
    test_a_rewound_cache_counts_and_positions_as_one_fed_only_the_kept_tokens(how, "qwen4_moe")


def test_the_router_selects_stably_as_transformers_does(family="qwen4_exp"):
    """Qwen4ExpTextTopKRouter (Qwen3NextTopKRouter's forward) takes the
    stable top-k (serving/moe_router.py): its three outputs are transformers'
    bit for bit on tie-free inputs."""
    from drinkme.serving import moe_router

    model, cfg = _tiny(family)
    gate = model.model.layers[0].mlp.gate
    router = type(gate)
    assert router.__name__ == f"{FAMILIES[family]}TextTopKRouter"
    x = torch.randn(1, 37, cfg.hidden_size)
    with torch.no_grad():
        want = router.forward(gate, x)
        assert moe_router.route(model) == (cfg.num_hidden_layers, router.__name__)
        got = gate(x)
    for a, b in zip(got, want):
        assert torch.equal(a, b)


def test_the_qwen4_moe_router_selects_stably_as_transformers_does():
    """Qwen4MoeTextTopKRouter (Qwen4ExpTextTopKRouter's forward, renamed)."""
    test_the_router_selects_stably_as_transformers_does("qwen4_moe")


@pytest.mark.parametrize("spelling", ["full_attention", "qwen_sparse_attention", "indexed_attention"])
def test_the_kv_estimate_charges_each_qsa_layer_its_kv_and_indexer_key(spelling):
    """packs.kv_gib_per_token over a qwen4_exp config.json: every QSA layer,
    however its config spells it, holds K and V (2 x kv heads x head_dim)
    and, beside them, what kvcache.LiveStaticCompressedLayer allocates per
    token: the raw indexer state (indexer_head_dim + 2 x the rotary dim), a
    pooled key (indexer_head_dim) per indexer_compress_ratio tokens, bf16,
    and an int64 count; DeltaNet layers none."""
    from drinkme import packs
    from tests.qwen4_toys import qwen4_exp_config

    cfg = qwen4_exp_config(attention_spelling=spelling)
    t = cfg["text_config"]
    rotary = int(t["head_dim"] * t["rope_parameters"]["partial_rotary_factor"])
    want = 1 * ((2 * t["num_key_value_heads"] * t["head_dim"] + t["indexer_head_dim"] + 2 * rotary) * 2 + 8
                + t["indexer_head_dim"] * 2 / t["indexer_compress_ratio"])
    assert packs.kv_gib_per_token(cfg) * packs.GIB == want


def test_the_kv_estimate_is_what_the_live_qsa_layer_allocates():
    """packs.kv_gib_per_token against a built cache's tensors (engines.
    layer_bytes), bytes for bytes, on the toy in bf16: per token of
    allocation the QSA layer holds exactly the estimate, and beside that
    only the tail (one group of raw states) and two 8-byte counters (the
    0-dim write counter and the count at position 0)."""
    from drinkme import packs
    from drinkme.serving.engines import layer_bytes
    from drinkme.serving.kvcache import LiveStaticCache

    model, cfg = _tiny()
    model.to(torch.bfloat16)
    per_token = packs.kv_gib_per_token(cfg.to_dict()) * packs.GIB
    assert per_token == 208  # KV 128 + raw state 64 + count 8 + a quarter pooled key 8
    held = {}
    for L in (64, 128):
        cache = LiveStaticCache(config=cfg, max_cache_len=L)
        with torch.no_grad():
            _step(model, cache, torch.randn(1, 3, cfg.hidden_size, dtype=torch.bfloat16), 0)
        held[L] = layer_bytes(cache)[QSA]
        tail = _stream(cache.layers[QSA])[1]
        assert tail.dtype == torch.bfloat16
        assert held[L] == L * per_token + tail.numel() * 2 + 8 + 8
    assert held[128] - held[64] == 64 * per_token
