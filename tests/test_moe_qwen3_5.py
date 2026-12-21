"""The Qwen3.5 MoE family (model_type qwen3_5_moe: Qwen3.6-35B-A3B,
Ornith-1.5-35B-A3B) as an MoE pack: its fused experts as expert records with
the block's shared expert as each record's last slot (codec/experts.py, THE
SHARED EXPERT), its vision tower served, its MTP head in the `mtp/` sub-pack
(tests/test_moe_mtp.py), packed, verified, rebuilt upstream byte for byte,
and loaded.

The checkpoint is tests/moe_toys.write_qwen3_5_moe_toy's: the real models'
tensor names at toy sizes (two GatedDeltaNet layers and one full-attention
layer, each a sparse block with a shared expert; a vision tower; an MTP
head with its own experts), across three shards with one layer's shared
expert split between two of them.

  CPU lane   the pack's records and block, the embedded remainder (no
             expert or shared-expert bytes, the head's raw remainder), `drinkme verify` and
             `verify --upstream` MATCH, the compressed loader's logits
             against the streamed stock arm's and from_pretrained's (bit for
             bit: on the CPU every route is stock's arithmetic, the block
             included), the walker over the full checkpoint, a tampered
             shared-expert bit, a shared expert of another width (rides as
             Linears), the refusals, the registry entries, the twin arm, and
             the slot k+1 decode under the Triton interpreter (bitwise its
             twin, per token, near transformers' block)
  GPU lane   the toy pack on the device: the slot k+1 decode bitwise its raw
             twin at the same launches and per token, the prefill route's
             block bitwise stock's, the logits with the prefill route forced
             bitwise stock's and on the decode route judged against a
             measured floor, and the bench's twin arm at the served rows
             bitwise the compressed arm
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import drinkme  # noqa: E402
from drinkme.codec import experts as ex  # noqa: E402
from drinkme.codec import identity  # noqa: E402
from drinkme.codec import swap_experts  # noqa: E402
from tests.moe_toys import MOE35, expert_prefix_35, write_qwen3_5_moe_toy  # noqa: E402
from tests.test_moe_pack import COMMIT, REPO, _meta, _pack, _resolver, _snapshot  # noqa: E402
from tests.test_upstream import hub_listing_of  # noqa: E402
from tests.torch_refs import torch_reference  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
gpu_gate = pytest.mark.skipif(not torch.cuda.is_available(), reason="the GPU lane (docs/testing.md)")

E, K, H, I, LAYERS = MOE35["E"], MOE35["K"], MOE35["H"], MOE35["I"], MOE35["LAYERS"]
IDS = torch.tensor([[3, 17, 5, 30, 22, 9, 41, 2, 33, 11, 7, 50, 1, 4, 55, 28]])
DELTA_RULES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")


@pytest.fixture(scope="module", autouse=True)
def _torch_delta_rules():
    """The GatedDeltaNet layers' recurrences as the pure-torch references:
    the modeling module's names are bound to fla's Triton kernels at import
    (transformers 5.19), which a CPU tensor cannot reach. Both arms of every
    comparison here run the same function (tests/test_serving_mtp.py does
    the same for qwen3_5)."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod

    saved = {name: getattr(mod, name) for name in DELTA_RULES}
    for name, fn in saved.items():
        setattr(mod, name, torch_reference(fn))
    yield
    for name, fn in saved.items():
        setattr(mod, name, fn)


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).numpy().view(np.uint16)


def _record_bits(model, name: str) -> np.ndarray:
    """A record's bits [slots, R, C] off a CompressedExperts (decoded on the
    CPU), or a stock tree's fused Parameter [E, R, C]."""
    from drinkme.codec.swap_experts import CompressedExperts

    path, _, param = name.rpartition(".")
    mod = model.get_submodule(path)
    if isinstance(mod, CompressedExperts):
        return _bits(mod._cpu(param))
    return _bits(getattr(mod, param))


def _slot(written: dict, L: int, param: str) -> np.ndarray:
    """The shared expert's slot of layer L's record `param`, as the toy wrote it."""
    p = f"model.layers.{L}.mlp.shared_expert"
    if param == "gate_up_proj":
        return np.concatenate([written[f"{p}.gate_proj"], written[f"{p}.up_proj"]])
    return written[f"{p}.down_proj"]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """(snapshot, pack dir, {written: bits})."""
    root = str(tmp_path_factory.mktemp("moe35"))
    snap = _snapshot(root)
    written = write_qwen3_5_moe_toy(snap, sharded=True)
    return snap, _pack(snap, os.path.join(root, "pack")), written


@pytest.fixture
def pack_copy(toy, tmp_path):
    snap, src, written = toy
    dst = str(tmp_path / "pack")
    shutil.copytree(src, dst)
    return snap, dst, written


def _compressed(snap: str, pack_dir: str, device: str = "cpu", full: bool = False, stats=None):
    from drinkme.serving import checkpoint
    from drinkme.serving.engines import build_compressed_model

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        model, *_ = build_compressed_model(
            REPO, COMMIT, pack_dir, device=device, snap=snap if full else None,
            on_tensor=None if stats is None else lambda name, p: stats.append((name, p)))
    return model


def _stock(snap: str, device: str = "cpu"):
    from drinkme import arms

    return arms.load_stock_streaming(REPO, COMMIT, device=device, snap=snap)


# ------------------------------------------------------------ the pack ---

def test_the_pack_carries_the_shared_expert_as_each_records_last_slot(toy):
    """One record per fused parameter of every layer, [E+1 x R, C]: the
    routed experts' rows as the checkpoint's fused tensor holds them, then
    the shared expert's (gate_proj, up_proj | down_proj); the block names
    the shared module."""
    from drinkme.codec.pack import read_pack_tensor
    from drinkme.codec.radix_pack import decode_back

    snap, pack_dir, written = toy
    meta = _meta(pack_dir)
    assert meta["formatVersion"] == 1
    block = meta["experts"]
    assert block["version"] == ex.EXPERTS_BLOCK_VERSION
    for L in range(LAYERS):
        module = f"model.layers.{L}.mlp.experts"
        assert block["modules"][module] == {
            "experts": E, "shared": f"model.layers.{L}.mlp.shared_expert", "records": {
                "gate_up_proj": {"tensor": f"{module}.gate_up_proj", "rows": 2 * I, "cols": H},
                "down_proj": {"tensor": f"{module}.down_proj", "rows": H, "cols": I}}}
    records = ex.records_of_block(block)
    for name, rec in records.items():
        assert rec.slots == E + 1 and meta["tensorInfo"][name]["shape"] == [(E + 1) * rec.rows, rec.cols]
        got = decode_back(read_pack_tensor(pack_dir, meta, name)).reshape(E + 1, rec.rows, rec.cols)
        L, param = int(name.split(".")[2]), name.rpartition(".")[2]
        assert np.array_equal(got[:E], written[name]), name
        assert np.array_equal(got[E], _slot(written, L, param)), name
    # the trunk's eligible Linears (DeltaNet in_proj_qkv / in_proj_z /
    # out_proj, attention q / o) beside the records; nothing of the vision
    # tower is eligible at the toy's width, but the tower is in the pack
    assert meta["tensorCount"] == len(meta["tensors"]) == 2 * 3 + 2 + 2 * LAYERS
    assert meta["vision"]["tower"] == "model.visual" and meta["vision"]["tensorCount"] > 0


def test_the_embedded_checkpoint_carries_no_expert_bytes_and_the_heads_raw_remainder(toy):
    """The records' sources (the fused tensors and the shared experts'
    Linears) are packed, so the embedded remainder holds none of them; the
    MTP head's eligible Linears and its expert records are the `mtp/`
    sub-pack's (tests/test_moe_mtp.py), so the remainder carries the rest of
    the head (its norms, router, shared-expert gate, sub-bar k / v) and
    nothing the sub-pack holds; the routers, the shared experts' gates and
    the vision tower ride raw as well."""
    from drinkme.codec.pack import REMAINDER_FILE, _shard_layout, embedded_dir, read_mtp_meta

    snap, pack_dir, written = toy
    _, header = _shard_layout(os.path.join(embedded_dir(pack_dir), REMAINDER_FILE))
    names = [k for k in header if k != "__metadata__"]
    trunk = [n for n in names if not n.startswith("mtp.")]
    assert not [n for n in trunk if ".experts." in n or ".shared_expert." in n]
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        ckpt = json.load(f)["weight_map"]
    sub = read_mtp_meta(pack_dir)
    records = ex.records_of_block(sub["experts"])
    owned = {f"mtp.{n}.weight" for n in sub["tensors"] if n not in records}
    owned |= {n for n in ckpt if n.startswith("mtp.") and ex.source_rows(
        ex.head_name(n), records, ex.head_parts("qwen3_5_moe")) is not None}
    assert sorted(n for n in names if n.startswith("mtp.")) == \
        sorted(n for n in ckpt if n.startswith("mtp.") and n not in owned)
    assert "mtp.layers.0.mlp.gate.weight" in names and "mtp.norm.weight" in names
    assert not [n for n in names if n.startswith("mtp.") and (".experts" in n or ".shared_expert." in n)]
    for L in range(LAYERS):
        assert f"model.language_model.layers.{L}.mlp.gate.weight" in names
        assert f"model.language_model.layers.{L}.mlp.shared_expert_gate.weight" in names
    assert any(n.startswith("model.visual.") for n in names)


def test_the_gate_verify_then_upstream_match(toy):
    """`drinkme verify` passes and `verify --upstream` rebuilds every shard
    — the fused tensors and the shared experts' Linears sliced out of their
    decoded records, the MTP head off its sub-pack and the remainder — to
    the publisher's sha256."""
    from drinkme import upstream
    from drinkme.codec.pack import verify_pack

    snap, pack_dir, written = toy
    lines = []
    verify_pack(pack_dir, progress=lines.append)
    assert lines and lines[0].startswith("verified, manifest and all")
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MATCH and v.ok, v.summary()
    assert [f.name for f in v.weights()] == [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]


def test_the_gate_compressed_logits_equal_stock(toy):
    """The compressed loader's tree off the pack, the streamed stock arm and
    transformers' from_pretrained give the same logits bit for bit: on the
    CPU route the block runs transformers' own forward over the decoded
    records (its experts module and shared MLP holding views of them). No
    expert or shared-expert parameter is resident in the compressed tree."""
    from transformers import AutoModelForCausalLM

    from drinkme.codec.swap import CompressedLinear
    from drinkme.codec.swap_experts import CompressedExperts, SharedExpertSlot

    snap, pack_dir, written = toy
    comp, stock = _compressed(snap, pack_dir), _stock(snap)
    ref = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        lc, ls, lr = (m(IDS).logits for m in (comp, stock, ref))
    assert torch.equal(lc, ls) and torch.equal(ls, lr)
    for L in range(LAYERS):
        mlp = comp.model.layers[L].mlp
        assert isinstance(mlp.experts, CompressedExperts) and mlp.experts.shared == 1
        assert isinstance(mlp.shared_expert, SharedExpertSlot)
        for param in ("gate_up_proj", "down_proj"):
            name = f"model.layers.{L}.mlp.experts.{param}"
            got = _record_bits(comp, name)
            assert np.array_equal(got[:E], written[name]) and np.array_equal(got[E], _slot(written, L, param))
            assert np.array_equal(_record_bits(stock, name), written[name])
    assert isinstance(comp.model.layers[0].linear_attn.in_proj_qkv, CompressedLinear)
    assert isinstance(comp.model.layers[1].self_attn.q_proj, CompressedLinear)
    assert not [n for n, _ in comp.named_parameters() if ".experts." in n or ".shared_expert." in n]
    # the vision tower is in the served tree (vision=None: the bench's
    # tree, every architecture that serves one)
    assert comp.model.visual is not None


def test_the_walker_does_not_read_a_record_or_shared_expert_the_pack_supplied(toy, monkeypatch):
    """Over the FULL checkpoint (the bench's --pack-dir arm hands the loader
    the snapshot): no fused experts tensor and no shared-expert Linear of
    the trunk is read; the pack supplied them."""
    import safetensors

    snap, pack_dir, written = toy
    read: list = []
    real_open = safetensors.safe_open

    class Spy:
        def __init__(self, path, framework):
            self.cm = real_open(path, framework=framework)

        def __enter__(self):
            self.sf = self.cm.__enter__()
            return self

        def __exit__(self, *a):
            return self.cm.__exit__(*a)

        def keys(self):
            return self.sf.keys()

        def get_tensor(self, name):
            read.append(name)
            return self.sf.get_tensor(name)

    monkeypatch.setattr(safetensors, "safe_open", Spy)
    model = _compressed(snap, pack_dir, full=True)
    assert "model.language_model.embed_tokens.weight" in read
    assert "model.language_model.layers.1.mlp.shared_expert_gate.weight" in read
    assert not [n for n in read if ".experts." in n or ".shared_expert." in n]
    with torch.no_grad():
        assert torch.equal(model(IDS).logits, _stock(snap)(IDS).logits)


# ------------------------------------------------------ upstream tamper ---

def test_a_changed_shared_expert_bit_fails_only_the_shard_that_holds_it(pack_copy):
    """One bit of layer 1's shared expert's up_proj changed inside the
    gate_up record's last slot (re-encoded, re-hashed: the pack's own gate
    passes) fails the upstream rebuild of the one shard holding up_proj —
    not the one holding the layer's fused experts and the shared down_proj."""
    import hashlib

    from drinkme import upstream
    from drinkme.codec.pack import _scalars_for, read_pack_tensor, verify_pack
    from drinkme.codec.radix_pack import decode_back, pack_array_radix

    snap, pack_dir, written = pack_copy
    meta = _meta(pack_dir)
    name = "model.layers.1.mlp.experts.gate_up_proj"
    p = read_pack_tensor(pack_dir, meta, name)
    bits = decode_back(p).copy()
    bits[E * 2 * I + I + 5, 3] ^= 1  # the shared slot's up_proj, row 5
    q = pack_array_radix(bits, p["profile"])
    fn = meta["tensors"][name]
    path = os.path.join(pack_dir, fn)
    np.savez(path, **{k: q[k] for k in ("rx_palette", "rx_offsets", "rx_data")},
             scalars=np.array([json.dumps({k: q[k] for k in _scalars_for(q)})]))
    with open(path, "rb") as f:
        meta["sha256"][fn] = hashlib.sha256(f.read()).hexdigest()
    meta["manifestSha256"] = identity.manifest_digest(meta)
    with open(os.path.join(pack_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    verify_pack(pack_dir, progress=lambda *_: None)
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MISMATCH
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    up = where["model.language_model.layers.1.mlp.shared_expert.up_proj.weight"]
    assert up != where[f"{expert_prefix_35(1)}.gate_up_proj"]
    assert [f.name for f in v.mismatched()] == [up]


# --------------------------------------- a shared expert of another width ---

def test_a_shared_expert_wider_than_the_experts_rides_as_its_linears(tmp_path):
    """shared_expert_intermediate_size 64 against the experts' 32: the
    shared expert cannot be a record slot, so the records hold the routed
    experts alone and its three Linears ride raw (transformers' block runs
    them); the pack still verifies upstream and loads to stock's logits."""
    from drinkme import upstream
    from drinkme.codec.pack import REMAINDER_FILE, _shard_layout, embedded_dir
    from drinkme.codec.swap_experts import CompressedExperts

    snap = _snapshot(str(tmp_path))
    write_qwen3_5_moe_toy(snap, shared_i=64)
    pack_dir = _pack(snap, str(tmp_path / "pack"))
    meta = _meta(pack_dir)
    assert all("shared" not in m for m in meta["experts"]["modules"].values())
    assert all(r.slots == E for r in ex.records_of_block(meta["experts"]).values())
    _, header = _shard_layout(os.path.join(embedded_dir(pack_dir), REMAINDER_FILE))
    assert "model.language_model.layers.0.mlp.shared_expert.down_proj.weight" in header
    comp = _compressed(snap, pack_dir)
    mlp = comp.model.layers[0].mlp
    assert isinstance(mlp.experts, CompressedExperts) and mlp.experts.shared == 0
    assert isinstance(mlp.shared_expert.down_proj, torch.nn.Linear)
    with torch.no_grad():
        assert torch.equal(comp(IDS).logits, _stock(snap)(IDS).logits)
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.ok, v.summary()


# --------------------------------------------------------- the refusals ---

def _drop_tensor(snap: str, name: str) -> None:
    from safetensors.torch import load_file, save_file

    path = os.path.join(snap, "model.safetensors")
    sd = load_file(path)
    del sd[name]
    save_file(sd, path, metadata={"format": "pt"})


def test_a_checkpoint_missing_a_shared_expert_linear_is_refused_before_a_byte_is_packed(tmp_path):
    snap = _snapshot(str(tmp_path))
    write_qwen3_5_moe_toy(snap)
    _drop_tensor(snap, "model.language_model.layers.2.mlp.shared_expert.down_proj.weight")
    out = str(tmp_path / "pack")
    with pytest.raises(ValueError, match=r"expert record model.layers.2.mlp.experts.down_proj: .*"
                                         r"the last slot is the shared expert"):
        _pack(snap, out)
    assert not os.path.exists(out)


def test_a_block_that_disagrees_on_the_shared_expert_is_refused(pack_copy):
    """meta.json's block is held against the tree's own records, shared
    expert included: a block that says the records carry none, where this
    tree's would, is refused by name before a tensor is read; one naming a
    shared expert as no module path is refused as malformed."""
    snap, pack_dir, written = pack_copy
    meta = _meta(pack_dir)
    del meta["experts"]["modules"]["model.layers.0.mlp.experts"]["shared"]
    with open(os.path.join(pack_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    with pytest.raises(ValueError, match=r"expert record model.layers.0.mlp.experts.\w+ is "):
        _compressed(snap, pack_dir)
    meta["experts"]["modules"]["model.layers.0.mlp.experts"]["shared"] = 3
    with pytest.raises(ValueError, match="names its shared expert 3"):
        ex.records_of_block(meta["experts"])


def test_make_experts_refuses_records_without_the_shared_slot():
    """A shared MLP handed with records one slot short is refused, naming
    the slot."""
    from drinkme.codec.swap import make_experts
    from tests.test_moe_experts import _packs, _skeleton_experts

    packs, _ = _packs(6, 512, 64)
    with torch.device("meta"):
        mlp = _shared_mlp(512, 64)
    with pytest.raises(ValueError, match="and the shared expert one slot more"):
        make_experts(_skeleton_experts(6, 512, 64), packs, "cpu", shared=mlp, shared_path="m.shared_expert")


def _shared_mlp(H, I):
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP

    cfg = Qwen3_5MoeTextConfig(hidden_size=H, moe_intermediate_size=I, shared_expert_intermediate_size=I)
    return Qwen3_5MoeMLP(cfg, intermediate_size=I).to(torch.bfloat16)


# ------------------------------------------------------- the registry ---

def test_the_family_is_in_every_table(toy):
    """The composite checkpoint's text tree is transformers'
    Qwen3_5MoeForCausalLM with its vision tower attached at model.visual
    (arms._VISION_TOWERS), model.language_model.* renamed model.*
    (arms._TEXT_WRAP, upstream._TEXT_WRAP), mtp.* dropped
    (arms._NON_TEXT_TOWERS); its router selects stably; its image and
    video preprocessors are registered; the mlx runtime refuses it; the
    suffix cache knows its attention."""
    from transformers import AutoConfig

    from drinkme import arms, runtimes, upstream
    from drinkme.serving import moe_router, suffix_cache, video, vision

    snap, pack_dir, written = toy
    cfg = AutoConfig.from_pretrained(snap)
    model = arms.skeleton(cfg, vision=True)
    assert type(model).__name__ == "Qwen3_5MoeForCausalLM"
    assert model.config.model_type == "qwen3_5_moe_text"
    assert type(model.model.visual).__name__ == "Qwen3_5MoeVisionModel"
    to_skel = arms.ckpt_to_skel(cfg, vision=True)
    assert to_skel("model.language_model.layers.0.mlp.experts.gate_up_proj") == \
        "model.layers.0.mlp.experts.gate_up_proj"
    assert to_skel("model.visual.blocks.0.attn.qkv.weight") == "model.visual.blocks.0.attn.qkv.weight"
    assert to_skel("mtp.layers.0.mlp.experts.gate_up_proj") is None
    assert arms.ckpt_to_skel(cfg, vision=False)("model.visual.blocks.0.attn.qkv.weight") is None
    for mt in ("qwen3_5_moe", "qwen3_5_moe_text"):
        assert arms._TEXT_WRAP[mt] == upstream._TEXT_WRAP[mt] == ("model.language_model.", "model.")
    assert moe_router.route(model) == (LAYERS, "Qwen3_5MoeTopKRouter")
    assert "qwen3_5_moe" in vision._REGISTRY and "qwen3_5_moe" in video._REGISTRY
    assert vision._BOUNDED_TYPES["qwen3_5_moe"] == ("Qwen3_5MoeVisionAttention",)
    assert vision._PATCH_EMBED_TYPES["qwen3_5_moe"] == ("Qwen3_5MoeVisionPatchEmbed",)
    assert "qwen3_5_moe_text" in suffix_cache.FAMILIES
    assert runtimes.refusal(runtimes.MLX, "qwen3_5_moe") is None  # served (serving/experts_mlx.py)


def test_the_stable_router_is_transformers_own_for_qwen3_5_moe():
    """Qwen3_5MoeTopKRouter renormalizes always (it has no norm_topk_prob):
    the stable forward gives its three outputs bit for bit on tie-free
    inputs."""
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

    from drinkme.serving import moe_router

    cfg = Qwen3_5MoeTextConfig(hidden_size=64, num_experts=16, num_experts_per_tok=4)
    r = Qwen3_5MoeTopKRouter(cfg).to(torch.bfloat16)
    assert not hasattr(r, "norm_topk_prob")
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        r.weight.copy_(torch.randn(16, 64, generator=g) * 0.1)
        x = torch.randn(400, 64, generator=g).to(torch.bfloat16)
        logits = torch.nn.functional.linear(x, r.weight)
    # bf16 logits tie often: keep the tokens whose top k + 1 are distinct
    top = torch.softmax(logits, dtype=torch.float, dim=-1).sort(-1, descending=True).values[:, :5]
    free = (top[:, :-1] != top[:, 1:]).all(-1)
    assert int(free.sum()) >= 100
    x = x[free]
    with torch.no_grad():
        want = type(r).forward(r, x)
        got = moe_router.stable_topk_forward(r, x)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def test_eligible_experts_and_the_header_estimate(toy):
    """On the tree, every layer's experts are records carrying their block's
    shared expert. From the headers alone, the fused tensors and the shared
    experts' Linears count as packable, the MTP head's as well (its records
    are the `mtp/` sub-pack's: codec/experts.HEAD_EXPERT_PARTS), and the
    largest record is the fused gate_up with its shared slot."""
    from transformers import AutoConfig

    from drinkme import arms, check
    from drinkme.codec.pack import _shard_headers, header_eligible, read_config_json
    from drinkme.codec.swap import eligible_experts
    from drinkme.serving.checkpoint import largest_tensor_bytes

    snap, pack_dir, written = toy
    recs = eligible_experts(arms.skeleton(AutoConfig.from_pretrained(snap)))
    assert [(r.module, r.param, r.shape, r.shared) for r in recs] == [
        (f"model.layers.{L}.mlp.experts", p, shape, f"model.layers.{L}.mlp.shared_expert")
        for L in range(LAYERS)
        for p, shape in (("gate_up_proj", (E, 2 * I, H)), ("down_proj", (E, H, I)))]
    cfg = read_config_json(snap)
    headers = {k: (d, s) for k, (d, s, _p) in _shard_headers(snap).items()}
    trunk_experts = {k for k in headers if not k.startswith("mtp.")
                     and (".experts." in k or ".shared_expert." in k)}
    assert len(trunk_experts) == LAYERS * 5
    assert all(header_eligible(k, headers[k][1], cfg) for k in trunk_experts)
    head_experts = {k for k in headers if k.startswith("mtp.")
                    and (".experts" in k or ".shared_expert." in k)}
    assert len(head_experts) == 5
    assert all(header_eligible(k, headers[k][1], cfg) for k in head_experts)
    assert not header_eligible("model.language_model.layers.0.mlp.shared_expert_gate.weight", [1, H], cfg)
    assert not header_eligible("mtp.layers.0.mlp.shared_expert_gate.weight", [1, H], cfg)
    v = check.assess(REPO, None, cfg, headers)
    n = len(trunk_experts) + len(head_experts)
    assert v.ok and f"{n} MoE expert tensors pack as expert records" in v.notes
    assert largest_tensor_bytes(snap) >= ex.largest_record_bytes(_shard_headers(snap), cfg) == \
        2 * (E + 1) * 2 * I * H


def test_decode_read_bytes_counts_k_plus_one_of_E_plus_one(toy):
    """A token reads its k routed experts and the shared expert: (k+1)/(E+1)
    of each record's rows, plus its palette whole."""
    from drinkme import arms

    snap, pack_dir, written = toy
    comp = _compressed(snap, pack_dir)
    got = arms.decode_read_bytes(comp)
    assert got["counts"]["compressed_experts"] == LAYERS
    want = 0
    for m in comp.modules():
        if isinstance(m, swap_experts.CompressedExperts):
            for p in m.records().values():
                rows = int(p["NW"]) * 4 + p["rx_offsets"].numel() * 4 + p["rx_schedule"].numel() * 2
                want += rows * (K + 1) // (E + 1) + p["rx_palette"].numel() * 4
    linears = sum(v.numel() * v.element_size() for m in comp.modules()
                  if arms.linear_kind(m) == "drinkme_codec"
                  for key in arms._CODEC_PLANE_KEYS + arms._CODEC_TABLE_KEYS
                  if torch.is_tensor(v := m.p.get(key)))
    skip = arms.decode_read_bytes(comp, skip=("model.visual",))
    assert skip["packed_bytes"] == linears + want


def test_the_twin_arm_carries_the_shared_slot_and_is_stock_on_the_cpu(toy):
    """arms.twin_experts over a stock tree: each block's experts become the
    raw twin of records that carry the shared expert last (its Linears
    copied into the slot, released from the block), the block's forward
    bound as the compressed tree's; on the CPU route that is transformers'
    block over the same bytes, so the logits are stock's bit for bit."""
    from drinkme import arms
    from tests.test_moe_experts import _plan

    snap, pack_dir, written = toy
    plan = _plan(snap, pack_dir)
    stock, twin = _stock(snap), _stock(snap)
    assert arms.twin_experts(twin, plan, "cpu") == LAYERS
    for L in range(LAYERS):
        te = twin.model.layers[L].mlp.experts
        assert te.tensor_codecs == {"gate_up_proj": "twin", "down_proj": "twin"} and te.shared == 1
        assert np.array_equal(_bits(te.gate_up_proj["weight"]).reshape(E + 1, 2 * I, H)[E],
                              _slot(written, L, "gate_up_proj"))
        assert isinstance(twin.model.layers[L].mlp.shared_expert, swap_experts.SharedExpertSlot)
    with torch.no_grad():
        assert torch.equal(twin(IDS).logits, stock(IDS).logits)
    assert arms.decode_read_bytes(twin)["counts"]["twin_experts"] == LAYERS


def test_a_rejected_verify_leaves_the_moe_hybrid_counting_the_kept_tokens(toy):
    """The positions after a rejection on this family: transformers 5.26
    reads `Cache.get_seq_length()` off layer 0, a Qwen3_5MoeGatedDeltaNet's
    linear layer (`cumulative_length_linear`), and takes the text positions
    from it. A 5-row verify rewound to 2 leaves every layer counting 10."""
    from transformers import StaticCache

    from drinkme.serving import mtp

    snap, _pack_dir, _written = toy
    model = _stock(snap).float()
    mtp.install_deltanet_capture(model)
    got = StaticCache(config=model.config, max_cache_len=64)
    cap = mtp._Capture()
    with torch.inference_mode():
        model(torch.tensor([[5, 7, 11, 13, 17, 19, 23, 29]]), past_key_values=got, use_cache=True,
              cache_position=torch.arange(8))
        mtp._ACTIVE = cap
        try:
            model(torch.tensor([[3, 41, 8, 52, 15]]), past_key_values=got, use_cache=True,
                  cache_position=torch.arange(8, 13))
        finally:
            mtp._ACTIVE = None
        assert int(got.get_seq_length()) == 13
        cap.rows = 5
        mtp._restore_rows(got, cap, keep=2)
    assert hasattr(got.layers[0], "cumulative_length_linear")
    assert int(got.get_seq_length()) == 10
    for i, layer in enumerate(got.layers):
        count = getattr(layer, "cumulative_length_linear", None)
        assert int(layer.cumulative_length if count is None else count) == 10, i


def test_a_speculative_verify_rewinds_the_moe_deltanet_layers(toy):
    """A speculative verify (n-gram on this family: it serves no MTP head)
    writes M rows through every layer and keeps j of them. The GatedDeltaNet
    layers of the Qwen3.5 MoE (Qwen3_5MoeGatedDeltaNet, qwen3_5's forward
    under another name) take the capturing forward (mtp.CAPTURE_CLASSES), so
    a 5-row verify rewound to 2 leaves every cache surface as a cache that
    only saw the 2 accepted tokens (tests/test_serving_mtp.py's bar for
    qwen3_5, on this family's toy in fp32). Without it the first rejection
    on a served Ornith was "no captured DeltaNet state for layer 0"."""
    from transformers import StaticCache

    from drinkme.serving import mtp

    snap, pack_dir, written = toy
    model = _stock(snap).float()
    mtp.install_deltanet_capture(model)
    assert sum(getattr(m, "_drinkme_mtp_wrapped", False) for m in model.modules()) == 2  # layers 0, 2
    cfg = model.config
    prompt = torch.tensor([[5, 7, 11, 13, 17, 19, 23, 29]])
    rows = torch.tensor([[3, 41, 8, 52, 15]])

    def prefill(cache):
        with torch.inference_mode():
            model(prompt, past_key_values=cache, use_cache=True, cache_position=torch.arange(8))

    got = StaticCache(config=cfg, max_cache_len=64)
    prefill(got)
    cap = mtp._Capture()
    mtp._ACTIVE = cap
    try:
        with torch.inference_mode():
            model(rows, past_key_values=got, use_cache=True, cache_position=torch.arange(8, 13))
    finally:
        mtp._ACTIVE = None
    cap.rows = 5
    with torch.inference_mode():
        mtp._restore_rows(got, cap, keep=2)
    ref = StaticCache(config=cfg, max_cache_len=64)
    prefill(ref)
    with torch.inference_mode():
        for j in range(2):
            model(rows[:, j:j + 1], past_key_values=ref, use_cache=True, cache_position=torch.tensor([8 + j]))
    def close(x, y):  # batched against stepped fp32: ulps of the tensor's scale
        return (x - y).abs().max().item() <= 1e-5 * max(y.abs().max().item(), 1e-3)

    checked = 0
    for i, (a, b) in enumerate(zip(got.layers, ref.layers)):
        if hasattr(a, "cumulative_length"):
            assert int(a.cumulative_length) == int(b.cumulative_length) == 10
            assert close(a.keys[:, :, :10], b.keys[:, :, :10]), f"keys {i}"
            assert close(a.values[:, :, :10], b.values[:, :, :10]), f"values {i}"
        if getattr(a, "recurrent_states", {}).get(0) is not None:
            assert close(a.conv_states[0], b.conv_states[0]), f"conv {i}"
            assert close(a.recurrent_states[0], b.recurrent_states[0]), f"recurrent {i}"
            checked += 1
    assert checked == 2


# ------------------------------------------ slot k+1 under the interpreter ---

INTERP_SCRIPT = r'''
import numpy as np
import torch
from tests.test_moe_experts import _skeleton_experts
from tests.test_moe_qwen3_5 import _shared_block
from drinkme.codec import radix_pack as rp
from drinkme.codec.swap import make_experts
from drinkme.codec.swap_experts import install_shared_slot, make_experts_twin, shared_rows

E, H, I, k = 6, 512, 64, 2
block, W = _shared_block(E, H, I, k)            # transformers' block, bf16, shared expert at I
stock = block
comp_block, twin_block = _shared_block(E, H, I, k)[0], _shared_block(E, H, I, k)[0]
rows = shared_rows(block.shared_expert)
R = {p: torch.cat([W[p], rows[p]], 0) for p in W}   # [E+1, R, C]
bits = lambda t: t.reshape(-1, t.shape[-1]).view(torch.int16).numpy().view(np.uint16)
packs = {p: rp.pack_array_radix(bits(R[p]), "sip", encoder="numpy") for p in R}
comp = make_experts(comp_block.experts, packs, "cpu", shared=comp_block.shared_expert, shared_path="mlp.shared_expert")
comp_block.experts = comp
install_shared_slot(comp_block, comp)
twin = make_experts_twin(twin_block.experts, R, comp.gate_up_proj["widths"],
                         {p: getattr(comp, p)["rx_launch"] for p in R}, "cpu",
                         shared=twin_block.shared_expert, shared_path="mlp.shared_expert")
twin_block.experts = twin
install_shared_slot(twin_block, twin)
g = torch.Generator().manual_seed(3)
eq = lambda a, b: a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
def run(b, x, route):
    b.experts._route = lambda _x: route
    try:
        return b(x)
    finally:
        del b.experts._route
for T in (1, 3):
    x = (torch.randn(1, T, H, generator=g) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        ref = stock(x)
        dec = run(comp_block, x, "decode")
        print("CASE twin", T, eq(dec, run(twin_block, x, "decode")))
        print("CASE prefill", T, eq(run(comp_block, x, "prefill"), ref))
        print("CASE cpu", T, eq(run(comp_block, x, "cpu"), ref))
        print("CASE twin-prefill", T, eq(run(twin_block, x, "prefill"), ref))
        rel = float((dec.float() - ref.float()).abs().max() / ref.float().abs().max())
        print("CASE near", T, rel < 2e-2, rel)
        if T > 1:
            one = torch.cat([run(comp_block, x[:, t:t + 1], "decode") for t in range(T)], 1)
            print("CASE per-token", T, eq(dec, one))
'''


def _shared_block(E_=6, H_=512, I_=64, k=2, seed=0):
    """transformers' Qwen3_5MoeSparseMoeBlock in bf16 with seeded weights
    (realistic_bf16_bits): the stock block, and its experts' fused weights
    {param: [E, R, C]}."""
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    from tests.fixtures import realistic_bf16_bits

    cfg = Qwen3_5MoeTextConfig(hidden_size=H_, moe_intermediate_size=I_, shared_expert_intermediate_size=I_,
                               num_experts=E_, num_experts_per_tok=k)
    cfg._experts_implementation = "grouped_mm"  # what the loaders' trees resolve to
    block = Qwen3_5MoeSparseMoeBlock(cfg).to(torch.bfloat16).eval()
    for i, (name, p) in enumerate(sorted(block.named_parameters())):
        n = p.numel() // p.shape[-1]
        bits = realistic_bf16_bits(n, p.shape[-1], seed=seed * 1000 + i).astype(np.uint16)
        with torch.no_grad():
            p.copy_(torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).view(p.shape))
        p.requires_grad_(False)
    return block, {p: getattr(block.experts, p).detach().clone() for p in ("gate_up_proj", "down_proj")}


def test_the_shared_slot_routes_under_the_interpreter():
    """The block with its shared expert as slot k+1, on the CPU under
    TRITON_INTERPRET=1: the decode route bitwise its raw twin at the same
    launches, each token of a T = 3 call bitwise its T = 1 call, near
    transformers' block (the GEMVs' order and the one combine are the only
    differences); the prefill and cpu routes, and the twin's prefill,
    bitwise transformers' block over the same bytes."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    env.pop(swap_experts.PREFILL_MIN_ENV, None)
    r = subprocess.run([sys.executable, "-c", INTERP_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=1200, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 2 * 5 + 1, r.stdout
    failed = [c for c in cases if c[2] != "True"]
    assert not failed, failed


# ------------------------------------------------------------- GPU lane ---

@pytest.fixture(scope="module")
def gpu_trees(toy):
    """(compressed tree, stock tree) on the device, routed as serve routes
    them (the stable router; the stock tree's experts on transformers' own
    grouped_mm, the reference)."""
    if not torch.cuda.is_available():
        pytest.skip("the GPU lane (docs/testing.md)")
    from drinkme.codec.swap import STOCK_EXPERTS_ENV
    from drinkme.serving.kernel_route import route_kernels

    snap, pack_dir, written = toy
    comp, stock = _compressed(snap, pack_dir, "cuda"), _stock(snap, "cuda")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(STOCK_EXPERTS_ENV, "transformers")
        for m in (comp, stock):
            route_kernels(m, "cuda")
    yield comp, stock, snap, pack_dir
    del comp, stock
    torch.cuda.empty_cache()


def _twin_of(ce, stock_block):
    """The raw twin of a compressed block's experts at its launches, over
    the stock block's own bytes with the shared expert as the last slot."""
    from drinkme.codec.swap_experts import make_experts_twin, shared_rows

    se, mlp = stock_block.experts, stock_block.shared_expert
    with torch.device("meta"):
        sk = type(se)(se.config)
        shell = copy_mlp(mlp)
    rows = shared_rows(mlp)
    w = {p: torch.cat([getattr(se, p).detach(), rows[p]], 0) for p in ("gate_up_proj", "down_proj")}
    return make_experts_twin(sk, w, ce.gate_up_proj["widths"],
                             {p: getattr(ce, p)["rx_launch"] for p in w}, "cuda", shared=shell,
                             shared_path=ce.shared_path)


def copy_mlp(mlp):
    """An empty MLP of the same shape (meta), for a twin to empty."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP

    return Qwen3_5MoeMLP(mlp.config, intermediate_size=mlp.intermediate_size)


def _inputs(ce, T, seed):
    g = torch.Generator().manual_seed(seed)
    E_, k = ce.num_experts, ce.config.num_experts_per_tok
    x = (torch.randn(T, ce.H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    idx = torch.stack([torch.randperm(E_, generator=g)[:k] for _ in range(T)]).cuda()
    w = torch.softmax(torch.randn(T, k, generator=g), -1).to(torch.bfloat16).cuda()
    gate = torch.randn(T, 1, generator=g).to(torch.bfloat16).cuda()
    return x, idx, w, gate


@gpu_gate
def test_gpu_slot_decode_is_its_twin_bitwise_and_per_token(gpu_trees):
    """The decode route with the shared expert as slot k+1, at every T it
    serves: bitwise the raw twin of the same launches over the stock bytes,
    and each token of a T > 1 call bitwise its own T = 1 call."""
    comp, stock, *_ = gpu_trees
    for L in range(LAYERS):
        ce = comp.model.layers[L].mlp.experts
        twin = _twin_of(ce, stock.model.layers[L].mlp)
        for T in (1, 2, 5, 8, 12):
            x, idx, w, g = _inputs(ce, T, seed=T + 10 * L)
            with torch.no_grad():
                a = ce.forward_with_shared(x, idx, w, g)
                b = twin.forward_with_shared(x, idx, w, g)
            assert torch.equal(a, b), (L, T)
            if T > 1:
                with torch.no_grad():
                    one = torch.cat([ce.forward_with_shared(x[t:t + 1], idx[t:t + 1], w[t:t + 1], g[t:t + 1])
                                     for t in range(T)])
                assert torch.equal(a, one), (L, T)


@gpu_gate
def test_gpu_prefill_route_block_is_stock_bitwise(gpu_trees):
    """The block on the prefill route (transformers' own block forward over
    the decoded records) equals the stock block bit for bit."""
    comp, stock, *_ = gpu_trees
    for L in range(LAYERS):
        cb, sb = comp.model.layers[L].mlp, stock.model.layers[L].mlp
        for T in (1, 7, 70):
            g = torch.Generator().manual_seed(100 + T + L)
            x = (torch.randn(1, T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
            cb.experts._route = lambda _x: "prefill"
            try:
                with torch.no_grad():
                    got = cb(x)
            finally:
                del cb.experts._route
            with torch.no_grad():
                assert torch.equal(got, sb(x)), (L, T)


def _kl_top1(lc, ls):
    p = torch.log_softmax(ls.float(), -1)
    q = torch.log_softmax(lc.float(), -1)
    kl = (p.exp() * (p - q)).sum(-1)
    return float(kl.mean()), float(kl.max()), float((lc.argmax(-1) == ls.argmax(-1)).float().mean())


@gpu_gate
def test_gpu_logits_prefill_route_bitwise_stock_decode_route_agrees(gpu_trees, monkeypatch):
    """The whole model: with the transient route forced the compressed
    logits equal the stock arm's bit for bit; on the decode route (slot k+1
    GEMVs) they keep stock's top-1 wherever the floor does and their mean
    KL to stock is at most twice the floor's, the floor being the stock
    tree with its experts through the twin GEMV at the twin's own rows
    (slot k+1 too: arms.twin_experts)."""
    from drinkme import arms

    comp, stock, snap, pack_dir = gpu_trees
    from tests.test_moe_experts import _plan

    ids = IDS.cuda()
    floor_tree = _stock(snap, "cuda")
    arms.twin_experts(floor_tree, _plan(snap, pack_dir), "cuda")
    from drinkme.serving.kernel_route import route_kernels

    route_kernels(floor_tree, "cuda")
    with torch.no_grad():
        ls = stock(ids).logits
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 1)
        lp = comp(ids).logits
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
        ld = comp(ids).logits
        lt = floor_tree(ids).logits
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    del floor_tree
    torch.cuda.empty_cache()
    assert torch.equal(lp, ls)
    floor_mean, floor_max, floor_top1 = _kl_top1(lt[0], ls[0])
    kl_mean, kl_max, top1 = _kl_top1(ld[0], ls[0])
    print(f"decode route vs stock: top-1 {top1:.3f}, KL mean {kl_mean:.2e} max {kl_max:.2e}; floor "
          f"(twin GEMV vs grouped_mm): top-1 {floor_top1:.3f}, KL mean {floor_mean:.2e} max {floor_max:.2e}")
    assert top1 >= floor_top1, (top1, floor_top1)
    assert kl_mean <= 2 * floor_mean, (kl_mean, floor_mean)


@gpu_gate
def test_gpu_twin_arm_at_the_served_rows_is_the_compressed_arm_bitwise(gpu_trees, monkeypatch):
    """The bench's twin arm (arms.load_twin_streaming, slot k+1 included)
    at the compressed tensors' own launch rows computes the compressed
    arm's logits bit for bit over a prompt and greedy T = 1 steps."""
    from drinkme import arms
    from drinkme.codec import radix_schedule as rs
    from drinkme.serving import checkpoint
    from drinkme.serving.kernel_route import route_kernels
    from tests.test_moe_experts import _plan

    comp, _stock_tree, snap, pack_dir = gpu_trees
    monkeypatch.setenv(rs.TWIN_ENV, "served")
    monkeypatch.setattr(checkpoint, "snapshot_dir", _resolver(snap))
    twin, _ = arms.load_twin_streaming(REPO, COMMIT, "cuda", snap=snap, plan=_plan(snap, pack_dir))
    route_kernels(twin, "cuda")
    for L in range(LAYERS):
        te, ce = twin.model.layers[L].mlp.experts, comp.model.layers[L].mlp.experts
        assert te.shared == ce.shared == 1
        for p in ("gate_up_proj", "down_proj"):
            assert getattr(te, p)["rx_launch"] == getattr(ce, p)["rx_launch"]
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
    try:
        rows = {}
        for key, model in (("comp", comp), ("twin", twin)):
            ids, past, out_rows = IDS.cuda(), None, []
            with torch.no_grad():
                for _ in range(4):
                    out = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    out_rows.append(out.logits[0, -1].clone())
                    ids = torch.cat([ids, out.logits[:, -1:].argmax(-1)], -1)
            rows[key] = out_rows
        for a, b in zip(rows["comp"], rows["twin"]):
            assert torch.equal(a, b)
    finally:
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    del twin
    torch.cuda.empty_cache()


@gpu_gate
def test_gpu_stock_experts_route_runs_the_shared_slot_and_routes_alike(gpu_trees, monkeypatch):
    """Under the stock experts route "gemv" the stock arm's blocks run their
    shared expert as slot k+1 over its own bf16 weights (make_experts_stock
    with the shared MLP), as the twin's do: the three arms' routing records
    are equal (arms.refuse_unless_routed_alike passes; NarrowLinears in a
    shared expert are not counted), and on the decode route the stock arm's
    logits equal the twin arm's at the twin's own rows bit for bit, as on
    Qwen3-30B-A3B. Under "transformers" the stock arm keeps transformers'
    block and still routes alike."""
    from drinkme import arms
    from drinkme.codec.swap import STOCK_EXPERTS_ENV
    from drinkme.serving import checkpoint
    from drinkme.serving.kernel_route import route_kernels
    from tests.test_moe_experts import _plan

    comp, _stock_tree, snap, pack_dir = gpu_trees
    monkeypatch.setattr(checkpoint, "snapshot_dir", _resolver(snap))
    monkeypatch.setenv(STOCK_EXPERTS_ENV, "gemv")
    stock = _stock(snap, "cuda")
    rs = route_kernels(stock, "cuda")
    for L in range(LAYERS):
        se = stock.model.layers[L].mlp.experts
        assert isinstance(se, swap_experts.CompressedExperts) and se.shared == 1
        assert se.tensor_codecs == {"gate_up_proj": "stock", "down_proj": "stock"}
        assert isinstance(stock.model.layers[L].mlp.shared_expert, swap_experts.SharedExpertSlot)
    twin, _ = arms.load_twin_streaming(REPO, COMMIT, "cuda", snap=snap, plan=_plan(snap, pack_dir))
    rt = route_kernels(twin, "cuda")
    rc = route_kernels(comp, "cuda")
    arms.refuse_unless_routed_alike("toy", {"stock": rs, "twin": rt, "compressed": rc})
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
    try:
        with torch.no_grad():
            assert torch.equal(stock(IDS.cuda()).logits, twin(IDS.cuda()).logits)
    finally:
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    del stock, twin
    torch.cuda.empty_cache()
    monkeypatch.setenv(STOCK_EXPERTS_ENV, "transformers")
    plain = _stock(snap, "cuda")
    rp = route_kernels(plain, "cuda")
    assert isinstance(plain.model.layers[0].mlp.shared_expert.gate_proj, torch.nn.Linear)
    arms.refuse_unless_routed_alike("toy", {k: dict(v, stock_experts=None) for k, v in
                                            {"stock": rp, "compressed": rc}.items()})
    del plain
    torch.cuda.empty_cache()
