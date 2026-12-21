"""MoE packs (codec/experts.py, docs/pack-format.md#expert-records): a
qwen3_moe checkpoint's fused experts parameters packed as expert records,
verified, rebuilt upstream byte for byte, and loaded.

The checkpoints are tests/moe_toys.write_qwen3_moe_toy's, in both on-disk
layouts: per expert in 2D (Qwen3-30B-A3B's, what transformers'
save_pretrained writes) and fused 3D (Qwen3.6 / gemma-4's), across three
shards with one layer's experts, and one expert's gate/up/down, split
between two of them. Each sits in a fabricated hub-cache layout bound to a
fixed commit, packed through `drinkme pack`'s own pack_model; the Hub's
listing is computed from the toy's files (tests/test_upstream.py), so
nothing touches the network.

THE GATE: toy pack -> `drinkme verify` -> `verify --upstream`
MATCH, and the logits of the tree the compressed loader builds off the pack
equal the streamed stock arm's and transformers' from_pretrained's, bit for
bit (on the CPU every route is stock's arithmetic: CompressedExperts'
CPU route decodes the records and runs transformers' own forward).
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drinkme.codec import experts as ex  # noqa: E402
from drinkme.codec import identity  # noqa: E402
from tests.moe_toys import MOE, expert_prefix, write_qwen3_moe_toy  # noqa: E402
from tests.test_upstream import hub_listing_of  # noqa: E402

REPO = "toy/moe"
COMMIT = "a" * 40
LAYOUTS = ("per_expert", "fused")
IDS = torch.tensor([[3, 17, 5, 60, 22, 9, 41, 2, 33, 11, 7, 50]])


def _snapshot(root: str) -> str:
    snap = os.path.join(root, "hub", "models--toy--moe", "snapshots", COMMIT)
    os.makedirs(snap)
    return snap


def _resolver(snap):
    return lambda repo, revision=None: repo if os.path.isdir(repo) else snap


def _pack(snap: str, out: str) -> str:
    from drinkme import arms
    from drinkme.codec.pack import pack_model
    from drinkme.serving import checkpoint

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        mp.setattr(arms, "snapshot_dir", _resolver(snap))
        return pack_model(REPO, COMMIT, out, progress=lambda *_: None)


def _meta(pack_dir: str) -> dict:
    with open(os.path.join(pack_dir, "meta.json")) as f:
        return json.load(f)


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).numpy().view(np.uint16)


def _expert_bits(model, name: str) -> np.ndarray:
    """A fused experts parameter's bits [E, R, C]: the Parameter of a stock
    tree, or a CompressedExperts' record decoded on the CPU."""
    from drinkme.codec.swap_experts import CompressedExperts

    path, _, param = name.rpartition(".")
    mod = model.get_submodule(path)
    if isinstance(mod, CompressedExperts):
        return _bits(mod._cpu(param))
    return _bits(getattr(mod, param))


@pytest.fixture(scope="module", params=LAYOUTS)
def toy(request, tmp_path_factory):
    """(layout, snapshot, pack dir, {fused parameter: bits}) for each layout."""
    root = str(tmp_path_factory.mktemp(f"moe-{request.param}"))
    snap = _snapshot(root)
    fused = write_qwen3_moe_toy(snap, layout=request.param, sharded=True)
    return request.param, snap, _pack(snap, os.path.join(root, "pack")), fused


@pytest.fixture
def pack_copy(toy, tmp_path):
    """A copy of the toy's pack this test may change."""
    layout, snap, src, fused = toy
    dst = str(tmp_path / "pack")
    shutil.copytree(src, dst)
    return layout, snap, dst, fused


# ------------------------------------------------------------ the pack ---

def test_the_pack_holds_one_record_per_fused_parameter(toy):
    layout, snap, pack_dir, fused = toy
    meta = _meta(pack_dir)
    E, H, I = MOE["E"], MOE["H"], MOE["I"]
    assert meta["formatVersion"] == 1
    block = meta["experts"]
    assert block["version"] == ex.EXPERTS_BLOCK_VERSION and block["minDrinkme"] == "1.3.0"
    assert sorted(block["modules"]) == [expert_prefix(0), expert_prefix(2)]  # layer 1 is dense
    for module, m in block["modules"].items():
        assert m == {"experts": E, "records": {
            "gate_up_proj": {"tensor": f"{module}.gate_up_proj", "rows": 2 * I, "cols": H},
            "down_proj": {"tensor": f"{module}.down_proj", "rows": H, "cols": I}}}
    records = ex.records_of_block(block)
    assert sorted(records) == sorted(fused)
    # each record is an ordinary format-1 tensor [E*R, C], in the manifest
    for name, rec in records.items():
        assert name in meta["tensors"]
        assert meta["tensorInfo"][name]["shape"] == [rec.experts * rec.rows, rec.cols]
        assert meta["tensorInfo"][name]["codec"] == "radix"
    # 9 Linears (q/o of three layers, the dense layer's MLP) + 4 records
    assert meta["tensorCount"] == len(meta["tensors"]) == 13
    assert meta["radixTensorCount"] == 13


def test_each_record_is_its_fused_parameter_bit_for_bit(toy):
    from drinkme.codec.pack import read_pack_tensor
    from drinkme.codec.radix_pack import decode_back

    layout, snap, pack_dir, fused = toy
    meta = _meta(pack_dir)
    for name, want in fused.items():
        got = decode_back(read_pack_tensor(pack_dir, meta, name))
        E, R, C = want.shape
        assert got.shape == (E * R, C)
        assert np.array_equal(got, want.reshape(E * R, C)), name
        # expert e is rows [e*R, (e+1)*R)
        assert np.array_equal(got[7 * R:8 * R], want[7]), name


def test_the_embedded_checkpoint_carries_no_expert_bytes(toy):
    """A record's sources (the fused tensor, or every per-expert piece) are
    packed, so the embedded remainder holds none of them; the router and
    the rest stream raw as before."""
    from drinkme.codec.pack import REMAINDER_FILE, _shard_layout, embedded_dir

    layout, snap, pack_dir, fused = toy
    _, header = _shard_layout(os.path.join(embedded_dir(pack_dir), REMAINDER_FILE))
    names = [k for k in header if k != "__metadata__"]
    assert not [n for n in names if ".experts." in n]
    assert "model.layers.0.mlp.gate.weight" in names  # the router rides raw
    assert _meta(pack_dir)["rawTensorCount"] == len(names)


# ------------------------------------------------------------ the gate ---

def test_the_gate_verify_then_upstream_match(toy):
    """`drinkme verify` passes, and `drinkme verify --upstream` rebuilds
    every shard — expert pieces sliced out of their decoded records — to the
    publisher's sha256."""
    from drinkme import upstream
    from drinkme.codec.pack import verify_pack

    layout, snap, pack_dir, fused = toy
    lines = []
    verify_pack(pack_dir, progress=lines.append)
    assert lines and lines[0].startswith("verified, manifest and all")
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MATCH and v.ok, v.summary()
    assert [f.name for f in v.weights()] == [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    assert all(f.verdict == upstream.MATCH for f in v.files)


def _compressed(snap: str, pack_dir: str, stats: list | None = None):
    from drinkme.serving import checkpoint
    from drinkme.serving.engines import build_compressed_model

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        model, _cfg, _snap, _meta = build_compressed_model(
            REPO, COMMIT, pack_dir, device="cpu",
            on_tensor=None if stats is None else lambda name, p: stats.append(name))
    return model


def test_the_gate_compressed_logits_equal_stock(toy):
    """The compressed loader's tree off the pack, the bench's streamed stock
    arm (arms.load_stock_streaming: the walker fuses per-expert pieces) and
    transformers' own from_pretrained (its converter fuses them) give the
    same logits bit for bit, and hold the same experts bits."""
    from transformers import AutoModelForCausalLM

    from drinkme import arms

    layout, snap, pack_dir, fused = toy
    names: list = []
    comp = _compressed(snap, pack_dir, names)
    assert sorted(fused) == sorted(n for n in names if ".experts." in n)
    stock = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
    ref = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        lc, ls, lr = (m(IDS).logits for m in (comp, stock, ref))
    assert torch.equal(lc, ls) and torch.equal(ls, lr), layout
    for m in (comp, stock, ref):
        for name, want in fused.items():
            assert np.array_equal(_expert_bits(m, name), want), name
    # the Linears the pack carries are the codec's modules, the experts
    # CompressedExperts over the records (no experts Parameter is resident)
    from drinkme.codec.swap import CompressedLinear
    from drinkme.codec.swap_experts import CompressedExperts

    assert isinstance(comp.model.layers[0].self_attn.q_proj, CompressedLinear)
    assert isinstance(comp.model.layers[0].mlp.experts, CompressedExperts)
    assert not [n for n, _ in comp.named_parameters() if ".experts." in n]


def test_the_walker_does_not_read_a_record_the_pack_supplied(toy, monkeypatch):
    """Built over the FULL checkpoint rather than the pack's embedded
    remainder (the bench's --pack-dir arm hands the loader the snapshot),
    the walker reads no expert source: a record the pack supplied is
    skipped unread, as a swapped Linear's weight is."""
    import safetensors

    from drinkme.serving.engines import build_compressed_model

    layout, snap, pack_dir, fused = toy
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
    model, _cfg, _snap, _meta = build_compressed_model(REPO, COMMIT, pack_dir, device="cpu",
                                                       snap=snap)
    assert "model.embed_tokens.weight" in read
    assert not [n for n in read if ".experts." in n]
    for name, want in fused.items():
        assert np.array_equal(_expert_bits(model, name), want), name


# ------------------------------------------------------ upstream tamper ---

def test_a_changed_expert_bit_fails_only_the_shard_that_holds_it(pack_copy):
    """One bit of layer 2's expert 11 changed inside its record (re-encoded,
    re-hashed, manifest recomputed: the pack's own gate passes) fails the
    upstream rebuild of the one shard holding that expert's bytes."""
    from drinkme import upstream
    from drinkme.codec.pack import _scalars_for, read_pack_tensor, verify_pack
    from drinkme.codec.radix_pack import decode_back, pack_array_radix

    layout, snap, pack_dir, fused = pack_copy
    meta = _meta(pack_dir)
    name = f"{expert_prefix(2)}.down_proj"
    p = read_pack_tensor(pack_dir, meta, name)
    bits = decode_back(p).copy()
    H = MOE["H"]
    bits[11 * H + 3, 1] ^= 1  # expert 11's down_proj, row 3
    q = pack_array_radix(bits, p["profile"])
    fn = meta["tensors"][name]
    path = os.path.join(pack_dir, fn)
    np.savez(path, **{k: q[k] for k in ("rx_palette", "rx_offsets", "rx_data")},
             scalars=np.array([json.dumps({k: q[k] for k in _scalars_for(q)})]))
    import hashlib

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
    key = (f"{expert_prefix(2)}.11.down_proj.weight" if layout == "per_expert"
           else f"{expert_prefix(2)}.down_proj")
    assert [f.name for f in v.mismatched()] == [where[key]]


# --------------------------------------------------------- the refusals ---

def _single_shard(tmp_path, **shape) -> tuple[str, dict]:
    snap = _snapshot(str(tmp_path))
    return snap, write_qwen3_moe_toy(snap, layout="per_expert", **shape)


def _drop_tensor(snap: str, name: str) -> None:
    from safetensors.torch import load_file, save_file

    path = os.path.join(snap, "model.safetensors")
    sd = load_file(path)
    del sd[name]
    save_file(sd, path, metadata={"format": "pt"})


def test_a_checkpoint_missing_an_expert_piece_is_refused_before_a_byte_is_packed(tmp_path):
    snap, _ = _single_shard(tmp_path)
    _drop_tensor(snap, f"{expert_prefix(0)}.10.up_proj.weight")
    out = str(tmp_path / "pack")
    with pytest.raises(ValueError, match=rf"expert record {expert_prefix(0)}.gate_up_proj: rows "):
        _pack(snap, out)
    assert not os.path.exists(out)


def test_the_walker_refuses_a_parameter_a_piece_never_reached(tmp_path):
    from drinkme import arms

    snap, _ = _single_shard(tmp_path)
    _drop_tensor(snap, f"{expert_prefix(2)}.3.down_proj.weight")
    with pytest.raises(ValueError, match=r"missing 1 per-expert tensors of "
                                         rf"{expert_prefix(2)}.down_proj .*\(3, 0\)"):
        arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)


def test_an_experts_block_of_another_version_is_refused_by_name(pack_copy):
    from drinkme.codec.pack import refusal_for_meta, verify_pack

    layout, snap, pack_dir, fused = pack_copy
    meta = _meta(pack_dir)
    meta["experts"]["version"] = 2
    meta["experts"]["minDrinkme"] = "1.9.0"
    line = refusal_for_meta(meta, pack_dir)
    assert line is not None and "an MoE pack" in line and "version 2" in line
    assert "drinkme >= 1.3.0" in line and "needs drinkme >= 1.9.0" in line
    with open(os.path.join(pack_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    with pytest.raises(ValueError, match="an MoE pack"):
        verify_pack(pack_dir, progress=lambda *_: None)
    with pytest.raises(ValueError, match="an MoE pack"):
        _compressed(snap, pack_dir)


def test_a_record_that_does_not_fit_the_tree_is_refused_before_a_tensor_is_read(pack_copy):
    """meta.json's block is cross-checked against the tree's own eligible
    records: a record shaped for another config is refused by name."""
    layout, snap, pack_dir, fused = pack_copy
    meta = _meta(pack_dir)
    meta["experts"]["modules"][expert_prefix(0)]["records"]["down_proj"]["rows"] = 512
    with open(os.path.join(pack_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    with pytest.raises(ValueError, match=rf"expert record {expert_prefix(0)}.down_proj is "
                                         r"\[12, 512, 32\] per meta.json, \[12, 1024, 32\]"):
        _compressed(snap, pack_dir)


def test_a_record_without_the_block_is_refused_naming_what_it_looks_like(pack_copy):
    """A pack tensor named like an expert record that meta.json's block does
    not list (the block stripped: the manifest does not bind it) is refused
    as a Linear the config lacks, saying it looks like an expert record —
    not an AttributeError out of get_submodule, which is what drinkme 1.2.0
    raises on every MoE pack."""
    layout, snap, pack_dir, fused = pack_copy
    meta = _meta(pack_dir)
    del meta["experts"]
    with open(os.path.join(pack_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    with pytest.raises(ValueError, match=rf"pack tensor {expert_prefix(0)}.down_proj is not a "
                                         r"Linear in this config \(named like an expert record"):
        _compressed(snap, pack_dir)


def test_the_mlx_runtime_serves_a_qwen3_moe_pack_off_its_records(toy):
    """The mlx loader (serving/experts_mlx.py) swaps each sparse block for
    drinkme's over its two records, keeps the dense layer's MLP, reads no
    record source from the checkpoint, and its forward over the grouped (five
    tokens) and decode (one more) routes stays within bf16 noise of stock
    mlx-lm's over the same checkpoint. The Qwen3.5 MoE's refusal by name is
    runtimes' (tests/test_runtime_selection.py)."""
    mx = pytest.importorskip("mlx.core")  # engine_mlx imports mlx at module scope
    if not mx.metal.is_available():
        pytest.skip("the experts kernels need Metal")
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving import engine_mlx, experts_mlx

    layout, snap, pack_dir, fused = toy
    comp = engine_mlx.load_compressed_mlx(REPO, COMMIT, pack_dir, prefix_slots=0)
    mods = engine_mlx.experts_modules(comp.model)
    assert len(mods) == MOE["LAYERS"] - 1  # mlp_only_layers=(1,) keeps its MLP
    assert all(isinstance(comp.model.model.layers[i].mlp, experts_mlx.MoEBlockMLX) for i in (0, 2))
    assert not isinstance(comp.model.model.layers[1].mlp, experts_mlx.MoEBlockMLX)
    assert engine_mlx.experts_prefill_route(comp.model) == ("long" if experts_mlx.long_on() else "grouped")
    stock = engine_mlx.load_stock_mlx(REPO, COMMIT, snap=snap, prefix_slots=0)
    assert engine_mlx.experts_prefill_route(stock.model) is None
    rows = {}
    for arm, eng in (("comp", comp), ("stock", stock)):
        cache = make_prompt_cache(eng.model)
        a = engine_mlx.last_row_logits(eng.model, [3, 7, 11, 5, 9], cache)
        b = engine_mlx.last_row_logits(eng.model, [13], cache)
        mx.eval(a, b)
        rows[arm] = [np.array(r.astype(mx.float32)) for r in (a, b)]
    for got, want in zip(rows["comp"], rows["stock"]):
        assert np.all(np.isfinite(got))
        assert np.max(np.abs(got - want)) <= 0.05 * np.max(np.abs(want)) + 1e-3


# ----------------------------------------- an experts module that rides raw ---

def test_an_experts_module_the_codec_cannot_take_rides_raw_and_still_fuses(tmp_path):
    """I = 30: down_proj's columns are not a multiple of 4, so the module
    is not packed (both parameters ride raw: a module is all records or
    none). Its per-expert pieces are embedded as the checkpoint stores
    them, the loader's walker fuses them, and upstream rebuilds them from
    the remainder."""
    from drinkme import arms, upstream
    from drinkme.codec.swap import eligible_experts

    from transformers import AutoConfig

    snap, fused = _single_shard(tmp_path, I=30)
    pack_dir = _pack(snap, str(tmp_path / "pack"))
    meta = _meta(pack_dir)
    assert "experts" not in meta
    assert eligible_experts(arms.skeleton(AutoConfig.from_pretrained(snap))) == []
    comp = _compressed(snap, pack_dir)
    stock = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
    for m in (comp, stock):
        # torch._grouped_mm (transformers' default) wants 16-byte strides on
        # the CPU, which a 30-wide bf16 row is not: the eager loop instead
        m.set_experts_implementation("eager")
    with torch.no_grad():
        assert torch.equal(comp(IDS).logits, stock(IDS).logits)
    params = dict(comp.named_parameters())
    for name, want in fused.items():
        assert np.array_equal(_bits(params[name]), want), name
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.ok, v.summary()


# ------------------------------------------------ eligibility, by family ---

def test_eligible_experts_finds_modules_by_their_flags_and_packs_the_families_it_serves():
    """qwen3_moe's experts are records, both parameters, per module, as are
    qwen3_5_moe's (tests/test_moe_qwen3_5.py has its shared
    expert). gemma4's experts modules are found the same way
    (swap.is_experts_module) but the family has no EXPERT_FAMILIES entry
    yet, so it packs as 1.2.0 packed it."""
    from transformers import Qwen3MoeConfig

    from drinkme import arms
    from drinkme.codec.swap import eligible_experts, is_experts_module
    from tests.moe_toys import qwen3_moe_config
    from tests.test_moe_expert_layout import FAMILIES

    cfg = Qwen3MoeConfig(**{k: v for k, v in qwen3_moe_config().items()
                            if k not in ("architectures", "model_type")})
    recs = eligible_experts(arms.skeleton(cfg))
    assert [(r.module, r.param, r.shape) for r in recs] == [
        (expert_prefix(L), p, shape) for L in (0, 2)
        for p, shape in (("gate_up_proj", (12, 64, 1024)), ("down_proj", (12, 1024, 32)))]
    for family in ("qwen3_5_moe", "gemma4"):
        build, where = FAMILIES[family]
        with torch.device("meta"):
            model = build().to(torch.bfloat16)
        found = [n for n, m in model.named_modules() if is_experts_module(m)]
        assert found == [where.format(L) for L in range(2)], family
        want = [(where.format(L), p) for L in range(2) for p in ("gate_up_proj", "down_proj")]
        assert [(r.module, r.param) for r in eligible_experts(model)] == \
            (want if family == "qwen3_5_moe" else []), family


# -------------------------------------------------- what is counted ---

def test_the_header_estimate_counts_expert_tensors_for_a_family_that_packs_them(toy):
    from drinkme import check
    from drinkme.codec.pack import _shard_headers, header_eligible, read_config_json

    layout, snap, pack_dir, fused = toy
    cfg = read_config_json(snap)
    headers = {k: (d, s) for k, (d, s, _p) in _shard_headers(snap).items()}
    expert = {k for k in headers if ".experts." in k}
    assert expert and all(header_eligible(k, headers[k][1], cfg) for k in expert)
    assert not header_eligible(f"{expert_prefix(0)}.gate_up_proj", [12, 64, 1024],
                               {**cfg, "model_type": "gemma4"})
    v = check.assess(REPO, None, cfg, headers)
    assert v.ok and v.n_packable == 9 + len(expert)
    assert f"{len(expert)} MoE expert tensors pack as expert records" in v.notes
    assert not [n for n in v.notes if "ride raw" in n]


def test_largest_tensor_bytes_counts_a_record_gathered_from_pieces(tmp_path):
    """H = 64: no tensor of the checkpoint is as large as the gate_up
    record its per-expert pieces gather into, which the packer and the
    compressed loader hold whole; the fused layout stores it as one tensor."""
    from drinkme.serving.checkpoint import largest_tensor_bytes

    E, I = MOE["E"], MOE["I"]
    record = E * 2 * I * 64 * 2  # gate_up [E, 2I, H] in bf16 bytes
    for layout in LAYOUTS:
        snap = _snapshot(str(tmp_path / layout))
        write_qwen3_moe_toy(snap, layout=layout, H=64, dense_i=64)
        assert largest_tensor_bytes(snap) == record, layout
    assert ex.largest_record_bytes({"m.experts.0.gate_proj.weight": ("BF16", [I, 64], "x")},
                                   {"model_type": "llama"}) == 0


def test_decode_read_bytes_counts_k_of_E_of_the_experts(toy):
    from drinkme import arms

    layout, snap, pack_dir, fused = toy
    stock = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
    got = arms.decode_read_bytes(stock)
    E, K = MOE["E"], MOE["K"]
    experts = sum(2 * b.size for b in fused.values())
    linears = sum(m.weight.numel() * 2 for m in stock.modules() if isinstance(m, torch.nn.Linear))
    # the routers' [E, H] weights are bare Parameters every token reads whole
    routers = [m for m in stock.modules() if type(m).__name__ == "Qwen3MoeTopKRouter"]
    assert got["counts"]["bf16_experts"] == 2 and got["counts"]["router"] == len(routers) == 2
    assert got["raw_linear_bytes"] == linears + experts * K // E + sum(m.weight.numel() * 2 for m in routers)
    assert got["total_bytes"] == got["raw_linear_bytes"] + got["embedding_row_bytes"]
