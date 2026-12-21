"""Nemotron 3.5 (nemotron_h) packs on the CPU: tests/moe_toys_nemotron.py's
toys packed, verified, rebuilt upstream byte for byte and loaded
(docs/pack-format.md#expert-records).

  the layout       nemotron_h's experts are non-gated (has_gate False):
                   up_proj [E, I, H] and down_proj [E, H, I], one record
                   each, gathered from the checkpoint's per-expert 2D
                   tensors under backbone. (-> model.)
  THE GATE (N2)    toy pack -> `drinkme verify` -> `verify --upstream`
                   MATCH; the compressed loader's tree, the streamed stock
                   arm and transformers give the same logits bit for bit
                   (on the CPU every route is transformers' arithmetic)
  the router bias  e_score_correction_bias stays float32 end to end: on
                   disk, in the pack's remainder, in both loaders' trees,
                   in residentBytes; rounded to bf16 the toys' routes move
  the dt clamp     every tree drinkme builds serves time_step_limit
                   (0, inf): its prefill equals its decode
  estimators       KV and Mamba state from layers_block_type; check, the
                   largest record, decode_read_bytes with the state traffic
  every family     only nemotron_h lists _keep_in_fp32_modules_strict among
                   the families drinkme serves, so their trees are unchanged

The Bolt-shaped toy (nemotron_h_omni, a heterogeneous nemotron_h_puzzle text
model) needs a tree builder and the omni prefix map, which are not in this
build: its tests install stand-ins (as_bolt_would_be) through the seams the
real ones will use (arms._TREE_BUILDERS, the multi-pair arms._TEXT_WRAP),
the builder being the toys' own native reference, build_bolt_native.
"""

from __future__ import annotations

import contextlib
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drinkme.codec import experts as ex  # noqa: E402
from tests.moe_toys_nemotron import (BOLT, LIGHTNING, build_bolt_native,  # noqa: E402
                                     write_bolt_toy, write_lightning_toy)
from tests.test_upstream import hub_listing_of  # noqa: E402

COMMIT = "b" * 40
INF = float("inf")
IDS = torch.tensor([[(7 * i + 3) % 64 for i in range(40)]])
MOE_L = [L for L, k in enumerate(LIGHTNING["LAYERS"]) if k == "moe"]
MOE_B = [L for L, b in enumerate(BOLT["BLOCKS"]) if b["block_type"] == "moe"]
OMNI = "nemotron_h_omni"


def _snapshot(root: str, repo: str) -> str:
    snap = os.path.join(root, "hub", "models--" + repo.replace("/", "--"), "snapshots", COMMIT)
    os.makedirs(snap)
    return snap


def _resolver(snap):
    return lambda repo, revision=None: repo if os.path.isdir(repo) else snap


@contextlib.contextmanager
def _offline(snap):
    from drinkme import arms
    from drinkme.serving import checkpoint

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        mp.setattr(arms, "snapshot_dir", _resolver(snap))
        yield


def _bolt_tree(cfg):
    """The stand-in tree builder: the toy's native puzzle build (one
    NemotronHConfig per MoE layer from block_configs), bf16 on meta, as
    arms._TREE_BUILDERS' contract asks; read from the directory the config
    came from (the snapshot, or a pack's embedded checkpoint)."""
    model, _ = build_bolt_native(cfg._name_or_path, load=False)
    return model.to(torch.bfloat16).eval()


@contextlib.contextmanager
def as_bolt_would_be():
    """The Bolt-shaped toy's missing pieces, stood in for: its tree builder,
    the omni wrapper's prefix map (language_model.backbone. -> model.,
    language_model.lm_head -> lm_head), its vision tower and projector as
    non-text towers, and its experts table under the wrapper's model_type."""
    from drinkme import arms, upstream

    wrap = (("language_model.backbone.", "model."), ("language_model.", ""))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(arms._TREE_BUILDERS, OMNI, _bolt_tree)
        mp.setitem(arms._TEXT_WRAP, OMNI, wrap)
        mp.setitem(upstream._TEXT_WRAP, OMNI, wrap)
        mp.setitem(arms._NON_TEXT_TOWERS, OMNI, ("vision_model", "mlp1"))
        mp.setitem(ex.EXPERT_FAMILIES, OMNI, ex.EXPERT_FAMILIES["nemotron_h"])
        mp.setattr(ex, "NON_GATED_FAMILIES", ex.NON_GATED_FAMILIES | {OMNI})
        yield


def _pack(repo: str, snap: str, out: str) -> str:
    from drinkme.codec.pack import pack_model

    with _offline(snap):
        return pack_model(repo, COMMIT, out, progress=lambda *_: None)


def _meta(pack_dir: str) -> dict:
    with open(os.path.join(pack_dir, "meta.json")) as f:
        return json.load(f)


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).numpy().view(np.uint16)


def _expert_bits(model, name: str) -> np.ndarray:
    from drinkme.codec.swap_experts import CompressedExperts

    path, _, param = name.rpartition(".")
    mod = model.get_submodule(path)
    if isinstance(mod, CompressedExperts):
        return _bits(mod._cpu(param))
    return _bits(getattr(mod, param))


def _mixers(model):
    return [m for m in model.modules() if type(m).__name__ == "NemotronHMamba2Mixer"]


def _unclamped(model):
    """transformers' model with the limit drinkme serves, set by hand."""
    for m in _mixers(model):
        m.time_step_limit = (0.0, INF)
    return model


def _compressed(repo: str, snap: str, pack_dir: str, names: list | None = None):
    from drinkme.serving.engines import build_compressed_model

    with _offline(snap):
        model, _cfg, _snap, _meta = build_compressed_model(
            repo, COMMIT, pack_dir, device="cpu",
            on_tensor=None if names is None else lambda n, p: names.append(n))
    return model


def _stock(repo: str, snap: str):
    from drinkme import arms

    with _offline(snap):
        return arms.load_stock_streaming(repo, COMMIT, device="cpu", snap=snap)


def _logits(model, ids=IDS):
    with torch.no_grad():
        return model(ids).logits


@pytest.fixture(scope="module")
def lightning(tmp_path_factory):
    """(snapshot, pack dir, {fused parameter: bits}) for the Lightning toy."""
    root = str(tmp_path_factory.mktemp("nemo-lightning"))
    snap = _snapshot(root, "toy/lightning")
    fused = write_lightning_toy(snap, sharded=True)
    return snap, _pack("toy/lightning", snap, os.path.join(root, "pack")), fused


@contextlib.contextmanager
def puzzle_read_as_nemotron_h():
    """Bolt's text config (the omni wrapper's llm_config) names model_type
    nemotron_h_puzzle, NVIDIA's remote code (configuration_nemotron_h_puzzle),
    which no transformers ships. 5.19's omni config built that dict as a
    NemotronHConfig whatever its model_type said
    (configuration_nemotron_h_omni.py:104-105, `CONFIG_MAPPING["nemotron_h"]
    (**self.text_config)`); 5.26 resolves a sub-config by its own model_type
    (configuration_utils.py:252-256, SubConfigSpec.create_subconfig) and
    refuses one it does not know. Stood in here as 5.19 read it, as the rest
    of Bolt is stood in (as_bolt_would_be): drinkme builds no Bolt tree of
    its own yet (arms._TREE_BUILDERS)."""
    from transformers import NemotronHConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(CONFIG_MAPPING._extra_content, "nemotron_h_puzzle", NemotronHConfig)
        yield


@pytest.fixture(scope="module")
def bolt(tmp_path_factory):
    """{vision stub: (snapshot, pack dir, {fused parameter: bits})} for the
    Bolt toy, text-only and with its vision stub, packed as Bolt would be.
    Its text config reads as a NemotronHConfig while the module's tests run
    (puzzle_read_as_nemotron_h)."""
    from transformers import AutoConfig

    out = {}
    with puzzle_read_as_nemotron_h():
        for vision in (False, True):
            root = str(tmp_path_factory.mktemp(f"nemo-bolt-{vision}"))
            snap = _snapshot(root, "toy/bolt")
            fused = write_bolt_toy(snap, sharded=True, vision=vision)
            assert type(AutoConfig.from_pretrained(snap).text_config).__name__ == "NemotronHConfig"
            with as_bolt_would_be():
                out[vision] = snap, _pack("toy/bolt", snap, os.path.join(root, "pack")), fused
        yield out


# ---------------------------------------------------------- the layout --

def test_the_family_tables():
    from drinkme import arms, upstream

    assert ex.fused_params("nemotron_h") == ("up_proj", "down_proj") == ex.LAYOUT_PARAMS[False]
    for mt in ("qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", None):
        assert ex.fused_params(mt) == ("gate_up_proj", "down_proj") == ex.FUSED_PARAMS
    assert ex.family_parts("nemotron_h") == {"up_proj": ("up_proj",), "down_proj": ("down_proj",)}
    assert ex.head_parts("nemotron_h") is None  # the MTP head rides raw (mtp.is_supported refuses it)
    assert arms._TEXT_WRAP["nemotron_h"] == upstream._TEXT_WRAP["nemotron_h"] == ("backbone.", "model.")
    assert arms.text_wraps("nemotron_h") == (("backbone.", "model."),)
    assert arms.text_wraps("qwen3_5") == (("model.language_model.", "model."),)
    assert arms.text_wraps("qwen3") == ()
    assert arms._NON_TEXT_TOWERS["nemotron_h"] == ("mtp",)
    assert arms._TREE_BUILDERS == {}
    to_skel = arms.ckpt_to_skel(type("C", (), {"model_type": "nemotron_h"})())
    assert to_skel("backbone.layers.1.mixer.experts.7.up_proj.weight") == \
        "model.layers.1.mixer.experts.7.up_proj.weight"
    assert to_skel("lm_head.weight") == "lm_head.weight"
    assert to_skel("mtp.layers.1.mixer.experts.0.up_proj.weight") is None


def test_a_multi_pair_wrap_tries_its_pairs_in_order(monkeypatch):
    from drinkme import arms, upstream

    wrap = (("language_model.backbone.", "model."), ("language_model.", ""))
    monkeypatch.setitem(arms._TEXT_WRAP, OMNI, wrap)
    to_skel = arms.ckpt_to_skel(type("C", (), {"model_type": OMNI})())
    assert to_skel("language_model.backbone.norm_f.weight") == "model.norm_f.weight"
    assert to_skel("language_model.lm_head.weight") == "lm_head.weight"
    assert to_skel("vision_model.x") == "vision_model.x"
    monkeypatch.setitem(upstream._TEXT_WRAP, OMNI, wrap)
    pack = upstream._Pack.__new__(upstream._Pack)
    pack.model_type = OMNI
    assert pack._skel_name("language_model.backbone.layers.0.norm.weight") == "model.layers.0.norm.weight"
    assert pack._skel_name("language_model.lm_head.weight") == "lm_head.weight"


def test_the_skeleton_holds_non_gated_experts_and_they_are_records(lightning):
    from transformers import AutoConfig

    from drinkme.arms import skeleton
    from drinkme.codec.swap import eligible_experts, is_experts_module

    snap, _, fused = lightning
    model = skeleton(AutoConfig.from_pretrained(snap), vision=True)
    E, I, H = LIGHTNING["E"], LIGHTNING["I"], LIGHTNING["H"]
    found = {n: m for n, m in model.named_modules() if is_experts_module(m)}
    assert sorted(found) == [f"model.layers.{L}.mixer.experts" for L in MOE_L]
    for m in found.values():
        assert (m.has_gate, m.has_bias, m.is_transposed) == (False, False, False)
        assert ex.module_params(m) == ("up_proj", "down_proj")
    recs = eligible_experts(model)
    assert {r.name: r.shape for r in recs} == {
        f"model.layers.{L}.mixer.experts.{p}": ((E, I, H) if p == "up_proj" else (E, H, I))
        for L in MOE_L for p in ("up_proj", "down_proj")}
    assert sorted(r.name for r in recs) == sorted(fused)
    assert all(r.shared is None for r in recs)  # the shared expert is two dense Linears
    assert not hasattr(model, "mtp")


def test_a_layout_its_family_does_not_have_is_not_packed(lightning, monkeypatch):
    """eligible_experts packs a module only in its family's layout: a
    family table that called nemotron_h gated finds no records."""
    from transformers import AutoConfig

    from drinkme.arms import skeleton
    from drinkme.codec.swap import eligible_experts

    snap, _, _ = lightning
    model = skeleton(AutoConfig.from_pretrained(snap), vision=True)
    monkeypatch.setattr(ex, "NON_GATED_FAMILIES", frozenset())
    assert eligible_experts(model) == []


def test_the_block_reads_both_layouts_and_refuses_a_mixed_module():
    def block(recs):
        return {"version": 1, "modules": {"m.experts": {"experts": 4, "records": {
            p: {"tensor": f"m.experts.{p}", "rows": 8, "cols": 16} for p in recs}}}}

    assert sorted(ex.records_of_block(block(("up_proj", "down_proj")))) == \
        ["m.experts.down_proj", "m.experts.up_proj"]
    assert sorted(ex.records_of_block(block(("gate_up_proj", "down_proj"))))
    with pytest.raises(ValueError, match="one layout's"):
        ex.records_of_block(block(("gate_up_proj", "up_proj")))
    with pytest.raises(ValueError, match="one layout's"):
        ex.records_of_block(block(("down_proj", "fc1")))
    assert ex.experts_block([ex.Record("m.experts", "up_proj", 4, 8, 16)])["version"] == 1


# ------------------------------------------------------------- the pack --

def test_the_pack_holds_up_and_down_records(lightning):
    from drinkme.codec.pack import read_pack_tensor
    from drinkme.codec.radix_pack import decode_back

    snap, pack_dir, fused = lightning
    meta = _meta(pack_dir)
    E, I, H = LIGHTNING["E"], LIGHTNING["I"], LIGHTNING["H"]
    block = meta["experts"]
    assert block["version"] == 1 and block["minDrinkme"] == "1.3.0"
    assert block["modules"] == {f"model.layers.{L}.mixer.experts": {"experts": E, "records": {
        "up_proj": {"tensor": f"model.layers.{L}.mixer.experts.up_proj", "rows": I, "cols": H},
        "down_proj": {"tensor": f"model.layers.{L}.mixer.experts.down_proj", "rows": H, "cols": I}}}
        for L in MOE_L}
    for name, want in fused.items():
        got = decode_back(read_pack_tensor(pack_dir, meta, name))
        e, R, C = want.shape
        assert got.shape == (e * R, C) and np.array_equal(got, want.reshape(e * R, C)), name
    # 4 records + the Linears: Mamba in/out (2 layers), q/o, the shared expert's
    # up/down (2 MoE layers); k/v (256 rows) and the toy's 64-row lm_head ride raw
    linears = {n for n in meta["tensors"] if n not in fused}
    assert linears == {"model.layers.2.mixer.q_proj", "model.layers.2.mixer.o_proj"} | {
        f"model.layers.{L}.mixer.{p}" for L in (0, 3) for p in ("in_proj", "out_proj")} | {
        f"model.layers.{L}.mixer.shared_experts.{p}" for L in MOE_L for p in ("up_proj", "down_proj")}
    assert meta["tensorCount"] == len(meta["tensors"]) == 14 == meta["radixTensorCount"]


def test_the_remainder_carries_the_head_and_the_float32_bias_but_no_expert(lightning):
    """The trunk's per-expert pieces are the records' (not carried); the raw
    rest is carried as the checkpoint stores it: the router bias F32, the
    MTP head whole (mtp.is_supported refuses nemotron_h, so no sub-pack),
    its own experts included."""
    from safetensors import safe_open

    from drinkme.codec.pack import REMAINDER_FILE, embedded_dir, has_mtp_pack

    snap, pack_dir, _ = lightning
    path = os.path.join(embedded_dir(pack_dir), REMAINDER_FILE)
    with safe_open(path, framework="pt") as f:
        names = list(f.keys())
        bias = {n: f.get_tensor(n) for n in names if n.endswith("e_score_correction_bias")}
    assert not [n for n in names if ".experts." in n and not n.startswith("mtp.")]
    head = [n for n in names if n.startswith("mtp.")]
    assert len([n for n in head if ".experts." in n]) == 2 * LIGHTNING["E"]
    assert not has_mtp_pack(pack_dir)
    assert sorted(bias) == sorted([f"backbone.layers.{L}.mixer.gate.e_score_correction_bias" for L in MOE_L]
                                  + ["mtp.layers.1.mixer.gate.e_score_correction_bias"])
    assert all(t.dtype == torch.float32 for t in bias.values())


def test_the_fit_charges_one_layers_records_as_the_prefill_transient(lightning):
    from drinkme.fit import served_resident_bytes

    snap, pack_dir, _ = lightning
    meta = _meta(pack_dir)
    E, I, H = LIGHTNING["E"], LIGHTNING["I"], LIGHTNING["H"]
    assert ex.prefill_transient_bytes(meta["experts"]) == 2 * (E * I * H + E * H * I)
    assert served_resident_bytes(meta, vision=False) == meta["residentBytes"] + 2 * 2 * E * I * H


def test_resident_bytes_charge_the_bias_at_float32(lightning):
    """meta.json's rawResidentBytes is the raw tensors at the width the loader
    holds them: bf16 for floats, float32 for the router biases and (from
    transformers 5.26, whose _keep_in_fp32_modules_strict lists
    "gate.weight") the router weights (serving/checkpoint.fp32_strict). The
    MTP head is carried, not resident."""
    from safetensors import safe_open

    from drinkme.codec.pack import REMAINDER_FILE, embedded_dir

    snap, pack_dir, _ = lightning
    meta = _meta(pack_dir)
    want = 0
    with safe_open(os.path.join(embedded_dir(pack_dir), REMAINDER_FILE), framework="pt") as f:
        for n in f.keys():
            if n.startswith("mtp."):
                continue
            t = f.get_slice(n)
            numel = int(np.prod(t.get_shape()))
            want += numel * (4 if n.endswith(("e_score_correction_bias", ".gate.weight")) else 2)
    assert meta["rawResidentBytes"] == want


# ------------------------------------------------------------- the gate --

def test_the_gate_verify_then_upstream_match(lightning):
    from drinkme import upstream
    from drinkme.codec.pack import verify_pack

    snap, pack_dir, _ = lightning
    lines = []
    verify_pack(pack_dir, progress=lines.append)
    assert lines and lines[0].startswith("verified, manifest and all")
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MATCH and v.ok, v.summary()
    assert [f.name for f in v.weights()] == [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    assert all(f.verdict == upstream.MATCH for f in v.files)


def test_the_gate_compressed_logits_equal_stock_and_transformers(lightning):
    """The compressed loader's tree off the pack, the streamed stock arm
    (the walker fuses the per-expert pieces) and transformers'
    from_pretrained (its converter fuses them) at the limit drinkme serves,
    (0, inf): the same logits bit for bit, the same experts bits.
    transformers 5.26 reads that limit from the config, so its own forward
    is that one too; at 5.19's limit (time_step_min in the prefill scan)
    they part."""
    from transformers import NemotronHForCausalLM

    from drinkme.codec.swap import CompressedLinear
    from drinkme.codec.swap_experts import CompressedExperts

    snap, pack_dir, fused = lightning
    names: list = []
    comp = _compressed("toy/lightning", snap, pack_dir, names)
    assert sorted(fused) == sorted(n for n in names if ".experts." in n)
    stock = _stock("toy/lightning", snap)
    ref = NemotronHForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()
    native = _logits(ref)
    lc, ls, lr = _logits(comp), _logits(stock), _logits(_unclamped(ref))
    assert torch.equal(lc, ls) and torch.equal(ls, lr) and torch.equal(lr, native)
    for m in _mixers(ref):
        m.time_step_limit = (ref.config.time_step_min, INF)
    assert not torch.equal(lr, _logits(ref))
    for m in (comp, stock, ref):
        for name, want in fused.items():
            assert np.array_equal(_expert_bits(m, name), want), name
    assert isinstance(comp.model.layers[0].mixer.in_proj, CompressedLinear)
    assert isinstance(comp.model.layers[1].mixer.experts, CompressedExperts)
    assert comp.model.layers[1].mixer.experts.params == ("up_proj", "down_proj")
    assert not [n for n, _ in comp.named_parameters() if ".experts." in n]


def test_the_walker_does_not_read_a_record_the_pack_supplied(lightning, monkeypatch):
    """Over the full checkpoint (the bench's --pack-dir arm), the walker
    reads no trunk expert piece: the records are the pack's."""
    import safetensors

    from drinkme.serving.engines import build_compressed_model

    snap, pack_dir, fused = lightning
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
    model, _cfg, _snap, _meta = build_compressed_model("toy/lightning", COMMIT, pack_dir,
                                                       device="cpu", snap=snap)
    assert "backbone.embeddings.weight" in read
    assert not [n for n in read if ".experts." in n]
    for name, want in fused.items():
        assert np.array_equal(_expert_bits(model, name), want), name


# make_experts' accelerator refusal and the twin's for non-gated records
# were lifted when their routes arrived (N3): tests/test_nemotron_serve.py
# holds the routes, the twin and the stock experts route


# ------------------------------------------------------ the router bias --

def test_the_router_bias_stays_float32_end_to_end(lightning):
    """F32 on disk, F32 in both loaders' trees, bit for bit, where bf16
    would leave one value of twelve."""
    from safetensors import safe_open

    snap, pack_dir, _ = lightning
    disk = {}
    for fn in os.listdir(snap):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(snap, fn), framework="pt") as f:
                disk.update({n: f.get_tensor(n) for n in f.keys() if n.endswith("e_score_correction_bias")
                             and n.startswith("backbone.")})
    for model in (_compressed("toy/lightning", snap, pack_dir), _stock("toy/lightning", snap)):
        for L in MOE_L:
            got = model.model.layers[L].mixer.gate.e_score_correction_bias
            want = disk[f"backbone.layers.{L}.mixer.gate.e_score_correction_bias"]
            assert got.dtype == torch.float32 and torch.equal(got, want)
            assert want.unique().numel() == LIGHTNING["E"] and want.to(torch.bfloat16).unique().numel() == 1


def test_a_rounded_bias_moves_the_routes(lightning, monkeypatch):
    """The gate above sees the bias: a walker that rounds it to bf16 (no
    fp32_strict) serves different logits from transformers'."""
    from transformers import NemotronHForCausalLM

    from drinkme.serving import checkpoint

    snap, _, _ = lightning
    ref = _unclamped(NemotronHForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval())
    monkeypatch.setattr(checkpoint, "fp32_strict", lambda model: None)
    rounded = _stock("toy/lightning", snap)
    assert rounded.model.layers[1].mixer.gate.e_score_correction_bias.dtype == torch.bfloat16
    assert not torch.equal(_logits(rounded), _logits(ref))


def test_fp32_strict_matches_as_transformers_does():
    from drinkme.serving.checkpoint import fp32_strict

    class M:
        _keep_in_fp32_modules_strict = {"e_score_correction_bias", "layers.*.scale"}

    match = fp32_strict(M())
    assert match("model.layers.3.mixer.gate.e_score_correction_bias")
    assert match("model.layers.12.attn.scale") and not match("model.norm.weight")
    assert fp32_strict(type("D", (), {"_keep_in_fp32_modules_strict": set()})()) is None
    assert fp32_strict(object()) is None


def test_only_nemotron_h_keeps_tensors_in_float32_among_the_served_families():
    """Every family drinkme serves (suggest.MODELS) has a transformers class
    that lists no _keep_in_fp32_modules_strict, so stream_checkpoint casts
    their trees exactly as before; nemotron_h lists its router bias and,
    from transformers 5.26, its router weight."""
    import transformers
    from transformers.models.auto import modeling_auto as ma

    from drinkme import suggest

    def classes(mt):
        for mapping in (ma.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES, ma.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES):
            if mt in mapping:
                yield getattr(transformers, mapping[mt])

    served = {m.model_type for m in suggest.MODELS}
    assert served >= {"qwen3", "qwen3_5", "qwen3_5_moe", "qwen3_moe", "gemma4", "qwen2", "nemotron_h"}
    for mt in sorted((served - {"nemotron_h"}) | {"qwen3_5_text", "qwen3_5_moe_text"}):
        found = list(classes(mt))
        assert found, mt
        for cls in found:
            assert not getattr(cls, "_keep_in_fp32_modules_strict", None), (mt, cls.__name__)
    assert set(transformers.NemotronHForCausalLM._keep_in_fp32_modules_strict) == {"e_score_correction_bias",
                                                                                   "gate.weight"}


# ---------------------------------------------------------- the dt clamp --

def _prefill_vs_decode(model, ids, T0: int) -> float:
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].float()
        o = model(ids[:, :T0], use_cache=True)
        pk, inc = o.past_key_values, [o.logits[0, -1].float()]
        for t in range(T0, ids.shape[1] - 1):
            o = model(ids[:, t:t + 1], past_key_values=pk, use_cache=True)
            pk = o.past_key_values
            inc.append(o.logits[0, -1].float())
    return float((torch.stack(inc) - full[T0 - 1:ids.shape[1] - 1]).abs().max())


def test_every_tree_drinkme_builds_serves_no_dt_clamp(lightning):
    """skeleton() (the packer's, the compressed loader's and the streamed
    arms' tree) and load_cpu() (from_pretrained: serve --stock) give every
    Mamba2 mixer time_step_limit (0, inf), as transformers 5.26 reads it from
    this config (5.19 set (time_step_min, inf)); so drinkme's tree prefills
    as it decodes."""
    from transformers import AutoConfig, NemotronHForCausalLM

    from drinkme.arms import load_cpu, skeleton

    snap, pack_dir, _ = lightning
    assert {m.time_step_limit for m in _mixers(NemotronHForCausalLM.from_pretrained(snap))} == {(0.0, INF)}
    with _offline(snap):
        cpu = load_cpu("toy/lightning", COMMIT, snap=snap)
    trees = [skeleton(AutoConfig.from_pretrained(snap), vision=True), cpu,
             _compressed("toy/lightning", snap, pack_dir), _stock("toy/lightning", snap)]
    for tree in trees:
        assert len(_mixers(tree)) == 2 and {m.time_step_limit for m in _mixers(tree)} == {(0.0, INF)}
    # fp32: drinkme's stock tree's prefill and its one-token steps agree as
    # the scan and the recurrence do, ~1e-6 (tests/test_moe_toys_nemotron.py:
    # transformers' own limit parts them by more than 50x that)
    assert _prefill_vs_decode(trees[3].float(), IDS, T0=24) < 1e-4


# --------------------------------------------------- the Bolt-shaped toy --

def test_bolt_records_follow_each_layer(bolt):
    snap, pack_dir, fused = bolt[False]
    meta = _meta(pack_dir)
    LAT = BOLT["LATENT"]
    want = {}
    for L in MOE_B:
        b = BOLT["BLOCKS"][L]
        E, I = b["n_routed_experts"], b["moe_intermediate_size"]
        want[f"model.layers.{L}.mixer.experts"] = {"experts": E, "records": {
            "up_proj": {"tensor": f"model.layers.{L}.mixer.experts.up_proj", "rows": I, "cols": LAT},
            "down_proj": {"tensor": f"model.layers.{L}.mixer.experts.down_proj", "rows": LAT, "cols": I}}}
    assert meta["experts"]["modules"] == want
    assert len({m["experts"] for m in want.values()}) == 2  # heterogeneous E
    for L in MOE_B:
        for p in ("fc1_latent_proj", "fc2_latent_proj"):
            assert f"model.layers.{L}.mixer.{p}" in meta["tensors"]  # dense Linears, packed


def test_bolt_gate_verify_then_upstream_match(bolt):
    """The text-only Bolt toy: every shard rebuilt, up_proj experts closing
    shard 1 and their down_proj opening shard 2, one layer's experts split
    by id between shards 2 and 3. With the vision stub, the shards that hold
    only text MATCH and the third is NOT COVERED by exactly the stub's
    tensors: a tower the served tree never builds is not carried
    (codec/pack.embedded_tensor_names), Bolt's vision tower included."""
    from drinkme import upstream
    from drinkme.codec.pack import verify_pack

    with as_bolt_would_be():
        snap, pack_dir, _ = bolt[False]
        lines = []
        verify_pack(pack_dir, progress=lines.append)
        assert lines[0].startswith("verified, manifest and all")
        v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
        assert v.verdict == upstream.MATCH and v.ok, v.summary()
        assert len(v.weights()) == 3

        snap, pack_dir, _ = bolt[True]
        v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
        assert [f.verdict for f in v.weights()] == [upstream.MATCH, upstream.MATCH, upstream.NOT_COVERED]
        assert all(n.startswith(("vision_model.", "mlp1.")) for n in v.weights()[2].tensors)
        assert len(v.weights()[2].tensors) == 6


@pytest.mark.parametrize("vision", [False, True])
def test_bolt_gate_compressed_logits_equal_stock_and_the_native_build(bolt, vision):
    """Compressed (off the pack), streamed stock and the native puzzle build
    (transformers' classes, at drinkme's limit): bit for bit, each layer's
    experts at its own (E, I), the bias float32."""
    snap, pack_dir, fused = bolt[vision]
    ref, skipped = build_bolt_native(snap)
    assert bool(skipped) == vision
    with as_bolt_would_be():
        comp = _compressed("toy/bolt", snap, pack_dir)
        stock = _stock("toy/bolt", snap)
    ids = torch.tensor([[(5 * i + 1) % 64 for i in range(40)]])
    lc, ls, lr = _logits(comp, ids), _logits(stock, ids), _logits(_unclamped(ref), ids)
    assert torch.equal(lc, ls) and torch.equal(ls, lr)
    for m in (comp, stock):
        for name, want in fused.items():
            assert np.array_equal(_expert_bits(m, name), want), name
        for L in MOE_B:
            assert m.model.layers[L].mixer.gate.e_score_correction_bias.dtype == torch.float32
        assert {x.time_step_limit for x in _mixers(m)} == {(0.0, INF)}


# ----------------------------------------------------------- estimators --

LIGHTNING_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
BOLT_PATTERN = ("MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*"
                "EMEMEMEMEM*EMEMEMEM*EMEMEMEME")


def _blocks(pattern: str) -> list[str]:
    return [{"M": "mamba", "E": "moe", "*": "attention"}[c] for c in pattern]


# the checkpoints' own config.json fields (Lightning; Bolt's llm_config)
REAL = {
    "lightning": {"layers_block_type": _blocks(LIGHTNING_PATTERN), "num_hidden_layers": 52,
                  "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
                  "hidden_size": 2688, "mamba_num_heads": 64, "mamba_head_dim": 64,
                  "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4},
    "bolt": {"layers_block_type": _blocks(BOLT_PATTERN), "num_attention_heads": 32,
             "num_key_value_heads": 2, "head_dim": 128, "hidden_size": 4096,
             "mamba_num_heads": 128, "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128,
             "conv_kernel": 4},
}


def test_kv_and_state_from_layers_block_type():
    """Lightning's 6 attention layers of 52 hold KV (6 KiB a token), its 23
    Mamba2 layers a fixed state (49.4 MB a checkpoint: a bf16 conv state and
    a float32 recurrent state each); Bolt 8 of 88 and 171 MB."""
    from drinkme import packs
    from drinkme.serving import ctx_checkpoints as cc

    light, bolt = REAL["lightning"], REAL["bolt"]
    assert len(light["layers_block_type"]) == 52 and len(bolt["layers_block_type"]) == 88
    assert packs.kv_gib_per_token(light) * packs.GIB == 6 * 2 * 2 * 128 * 2 == 6144
    assert packs.kv_gib_per_token(bolt) * packs.GIB == 8 * 2 * 2 * 128 * 2
    assert cc.config_bytes(light) == 23 * ((64 * 64 + 2 * 8 * 128) * 4 * 2 + 64 * 64 * 128 * 4) == 49_364_992
    assert cc.config_bytes(bolt) == 40 * ((128 * 64 + 2 * 8 * 128) * 4 * 2 + 128 * 64 * 128 * 4) == 171_048_960
    assert cc.layer_kinds(light).count("linear_attention") == 23
    assert cc.layer_kinds({"layer_types": ["full_attention"]}) == ["full_attention"]
    # Bolt's wrapper config.json nests it as llm_config, which the picker does
    # not unwrap (only text_config): the omni wrapper is the Bolt builder's
    assert packs.kv_gib_per_token({"text_config": light}) == packs.kv_gib_per_token(light)


def test_the_state_formula_is_transformers_cache(lightning):
    """config_bytes from config.json alone equals the conv and recurrent
    states transformers' own cache holds for the toy after a prefill."""
    from transformers import NemotronHForCausalLM

    from drinkme.serving import ctx_checkpoints as cc

    snap, _, _ = lightning
    model = NemotronHForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        cache = model(IDS, use_cache=True).past_key_values
    held = 0
    for layer in cache.layers:
        for states in (getattr(layer, "conv_states", None), getattr(layer, "recurrent_states", None)):
            for t in (states or {}).values():
                if t is not None:
                    held += t.numel() * t.element_size()
    with open(os.path.join(snap, "config.json")) as f:
        cfg = json.load(f)
    assert held and cc.config_bytes(cfg, 2) == held


def test_check_and_the_largest_record(lightning):
    from drinkme.check import assess
    from drinkme.codec.pack import _shard_headers
    from drinkme.serving.checkpoint import largest_tensor_bytes

    snap, _, _ = lightning
    with open(os.path.join(snap, "config.json")) as f:
        cfg = json.load(f)
    headers = _shard_headers(snap)
    v = assess("toy/lightning", None, cfg, {n: (d, s) for n, (d, s, _p) in headers.items()})
    assert v.ok, v.reason
    n = 2 * LIGHTNING["E"] * len(MOE_L)
    assert f"{n} MoE expert tensors pack as expert records" in v.notes
    assert "2 conv weights [C, 1, K] ride raw" in v.notes
    E, I, H = LIGHTNING["E"], LIGHTNING["I"], LIGHTNING["H"]
    assert ex.largest_record_bytes(headers, cfg) == 2 * E * I * H
    assert not ex.header_expert_eligible("mtp.layers.1.mixer.experts.0.up_proj.weight", [I, H], cfg)
    assert ex.header_expert_eligible("backbone.layers.1.mixer.experts.0.up_proj.weight", [I, H], cfg)
    assert largest_tensor_bytes(snap) == max(2 * int(np.prod(s)) for d, s, _p in headers.values()
                                             if d == "BF16")


def test_decode_read_bytes_counts_both_layouts_and_the_state(lightning):
    """A step reads k/E of each experts parameter (up and down), the router
    whole (float32 from transformers 5.26: _keep_in_fp32_modules_strict
    lists "gate.weight"), and each Mamba2 mixer's recurrent (float32) and conv (bf16)
    state twice, read and written back: state_bytes, outside total_bytes,
    the weights' published denominator."""
    from drinkme.arms import decode_read_bytes

    snap, pack_dir, _ = lightning
    E, K, I, H = LIGHTNING["E"], LIGHTNING["K"], LIGHTNING["I"], LIGHTNING["H"]
    heads, hd, st = LIGHTNING["MAMBA_HEADS"], LIGHTNING["MAMBA_HEAD_DIM"], LIGHTNING["STATE"]
    conv_dim = heads * hd + 2 * LIGHTNING["GROUPS"] * st
    state = 2 * 2 * (heads * hd * st * 4 + conv_dim * LIGHTNING["CONV"] * 2)
    tree = _stock("toy/lightning", snap)
    stock = decode_read_bytes(tree)
    assert stock["counts"]["bf16_experts"] == 2 and stock["counts"]["router"] == 2
    assert stock["state_bytes"] == state
    experts = 2 * (2 * E * I * H * 2) * K // E
    router = 2 * E * H * 4
    linears = sum(m.weight.numel() * 2 for m in tree.modules() if isinstance(m, torch.nn.Linear))
    assert stock["raw_linear_bytes"] == experts + router + linears
    assert stock["total_bytes"] == stock["raw_linear_bytes"] + stock["embedding_row_bytes"]
    comp = decode_read_bytes(_compressed("toy/lightning", snap, pack_dir))
    assert comp["counts"]["compressed_experts"] == 2 and comp["state_bytes"] == state
    assert comp["packed_bytes"] > 0
    assert "state_bytes" not in decode_read_bytes(torch.nn.Sequential(torch.nn.Linear(4, 4)))
