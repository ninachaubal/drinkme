"""The Qwen3.5 MoE family's MTP head (serving/mtp.py, HEAD_LAYERS): one
full-attention Qwen3_5MoeDecoderLayer with its own 256-expert sparse block,
its experts as expert records in the pack's `mtp/` sub-pack (codec/pack.py
_HeadPacker, codec/experts.HEAD_EXPERT_PARTS), loaded compressed or raw, and
the speculative cycle over an MoE trunk.

The checkpoint is tests/moe_toys.write_qwen3_5_moe_toy's, its head written in
both on-disk layouts the real checkpoints use: "fused" (Qwen3.6-35B-A3B's
mtp.layers.0.mlp.experts.gate_up_proj [E, 2I, H]) and "per_expert"
(Ornith-1.5-35B-A3B's mtp.layers.0.mlp.experts.{e}.gate_proj.weight ...).

  CPU lane   the sub-pack's Linears and records (the shared expert as the last
             slot), the embedded remainder (the head's rest, nothing the
             sub-pack holds), `drinkme verify` and `verify --upstream` MATCH,
             a tampered head-record bit failing only its shard, the packed
             head's records bitwise the checkpoint's experts, the packed and
             raw heads' outputs equal, the head against transformers' own
             layer, the head's routes, and greedy MTP agreeing with serial
             decode on the compressed MoE trunk except at a near-tie
  GPU lane   the toy pack on the device: the packed head's draft step on the
             fused routes, the fused verify against the unfused one and the
             verify's attention against fp64 (each also with
             TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL unset and set, in a
             child process), and greedy MTP agreeing with serial decode
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drinkme.codec import experts as ex  # noqa: E402
from tests.moe_toys import MOE35, write_qwen3_5_moe_toy  # noqa: E402
from tests.test_moe_pack import COMMIT, REPO, _pack, _resolver, _snapshot  # noqa: E402
from tests.test_upstream import hub_listing_of  # noqa: E402
from tests.torch_refs import torch_reference  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
gpu_gate = pytest.mark.skipif(not torch.cuda.is_available(), reason="the GPU lane (docs/testing.md)")

E, K, H, I = MOE35["E"], MOE35["K"], MOE35["H"], MOE35["I"]
DELTA_RULES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
LAYOUTS = ("fused", "per_expert")
GATE_UP, DOWN = "layers.0.mlp.experts.gate_up_proj", "layers.0.mlp.experts.down_proj"
SHARED = "layers.0.mlp.shared_expert"


@pytest.fixture(scope="module", autouse=True)
def _torch_delta_rules():
    """The GatedDeltaNet recurrences as the pure-torch references on the CPU
    (tests/test_moe_qwen3_5.py's fixture, for the same reason)."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod

    saved = {name: getattr(mod, name) for name in DELTA_RULES}
    for name, fn in saved.items():
        setattr(mod, name, torch_reference(fn))
    yield
    for name, fn in saved.items():
        setattr(mod, name, fn)


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().cpu().view(torch.int16).numpy().view(np.uint16)


def _meta(path: str) -> dict:
    with open(os.path.join(path, "meta.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module", params=LAYOUTS)
def toy(request, tmp_path_factory):
    """(layout, snapshot, pack dir, {written: bits})."""
    root = str(tmp_path_factory.mktemp(f"moemtp-{request.param}"))
    snap = _snapshot(root)
    written = write_qwen3_5_moe_toy(snap, sharded=True, mtp_layout=request.param)
    return request.param, snap, _pack(snap, os.path.join(root, "pack")), written


def _slot(written: dict, param: str) -> np.ndarray:
    p = f"mtp.{SHARED}"
    if param == "gate_up_proj":
        return np.concatenate([written[f"{p}.gate_proj"], written[f"{p}.up_proj"]])
    return written[f"{p}.down_proj"]


def _load(snap, pack_dir, head_pack: bool = True, device: str = "cpu", route: bool = False):
    """(compressed trunk, its head out of the pack's mtp/ — or raw off the
    checkpoint when not head_pack). `route`: the trunk's kernel routes first
    (kernel_route.route_kernels), then the head, in load_compressed's order:
    the head's DeltaNet capture installs over the fused forward the routes
    bound."""
    from drinkme import arms
    from drinkme.serving import checkpoint, mtp
    from drinkme.serving.engines import build_compressed_model
    from drinkme.serving.kernel_route import route_kernels

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        mp.setattr(arms, "snapshot_dir", _resolver(snap))
        model, _cfg, s2, _meta_ = build_compressed_model(REPO, COMMIT, pack_dir, device=device)
        model.routing = route_kernels(model, device) if route else None
        head = mtp.load_head(model, s2 if head_pack else snap, None, device,
                             pack_dir=pack_dir if head_pack else None)
    return model, head


# ------------------------------------------------------------ the pack ---

def test_the_sub_pack_holds_the_heads_linears_and_expert_records(toy):
    """mtp/ carries the head's eligible Linears (fc, q_proj, o_proj) and its
    two expert records [(E+1) x R, C]: the head's experts as the checkpoint
    holds them (fused, or gathered from per-expert pieces in [gate; up]
    order), then its shared expert; its meta.json names them in its own
    `experts` block. The trunk's meta.json is unchanged in kind."""
    from drinkme.codec.pack import mtp_pack_dir, read_mtp_meta, read_pack_tensor
    from drinkme.codec.radix_pack import decode_back

    layout, snap, pack_dir, written = toy
    sub = read_mtp_meta(pack_dir)
    assert sorted(sub["tensors"]) == sorted(["fc", "layers.0.self_attn.q_proj",
                                             "layers.0.self_attn.o_proj", GATE_UP, DOWN])
    assert sub["tensorCount"] == 5
    block = sub["experts"]
    assert block["modules"] == {"layers.0.mlp.experts": {
        "experts": E, "shared": SHARED, "records": {
            "gate_up_proj": {"tensor": GATE_UP, "rows": 2 * I, "cols": H},
            "down_proj": {"tensor": DOWN, "rows": H, "cols": I}}}}
    for name in (GATE_UP, DOWN):
        rec = ex.records_of_block(block)[name]
        got = decode_back(read_pack_tensor(mtp_pack_dir(pack_dir), sub, name)).reshape(
            E + 1, rec.rows, rec.cols)
        param = name.rpartition(".")[2]
        assert np.array_equal(got[:E], written[f"mtp.{name}"]), (layout, name)
        assert np.array_equal(got[E], _slot(written, param)), (layout, name)
    assert sub["residentBytes"] > 0 and sub["rawBytes"] == 2 * sum(
        int(np.prod(sub["tensorInfo"][n]["shape"])) for n in sub["tensors"])
    trunk = _meta(pack_dir)
    assert trunk["mtpTensorCount"] == 5
    assert not [n for n in trunk["tensors"] if n.startswith("layers.0.")]


def test_the_remainder_carries_the_heads_rest_and_nothing_the_sub_pack_holds(toy):
    """The embedded checkpoint's mtp.* tensors are exactly the head's norms,
    router, shared-expert gate and sub-bar k / v: no expert, shared-expert
    or packed-Linear byte of the head."""
    from drinkme.codec.pack import REMAINDER_FILE, _shard_layout, embedded_dir

    layout, snap, pack_dir, written = toy
    _, header = _shard_layout(os.path.join(embedded_dir(pack_dir), REMAINDER_FILE))
    got = sorted(k for k in header if k.startswith("mtp."))
    assert got == sorted(["mtp.layers.0.input_layernorm.weight", "mtp.layers.0.mlp.gate.weight",
                          "mtp.layers.0.mlp.shared_expert_gate.weight",
                          "mtp.layers.0.post_attention_layernorm.weight",
                          "mtp.layers.0.self_attn.k_norm.weight", "mtp.layers.0.self_attn.k_proj.weight",
                          "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.v_proj.weight",
                          "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight",
                          "mtp.pre_fc_norm_hidden.weight"]), layout


def test_verify_then_upstream_match_rebuilds_the_heads_tensors_from_its_records(toy):
    """`drinkme verify` passes (the sub-pack too) and `verify --upstream`
    rebuilds every shard: the head's experts sliced out of its decoded
    records (whole for the fused layout, per expert and part for the other),
    its shared expert's Linears off the last slot."""
    from drinkme import upstream
    from drinkme.codec.pack import verify_pack

    layout, snap, pack_dir, written = toy
    lines = []
    verify_pack(pack_dir, progress=lines.append)
    assert len(lines) == 2 and all(x.startswith("verified, manifest and all") for x in lines)
    assert lines[1].split(" — ")[0].endswith("/mtp")
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MATCH and v.ok, (layout, v.summary())


def test_a_changed_head_record_bit_fails_only_the_shard_that_holds_it(toy, tmp_path):
    """One bit of expert 3's first up row changed inside the head's gate_up
    record (re-encoded, re-hashed, the sub-pack's manifest re-digested: the
    pack's own gate passes) fails the upstream rebuild of the one shard that
    holds that row's checkpoint tensor, and no other: the head's records are
    what upstream rebuilds the head's experts from."""
    import hashlib
    import shutil

    from drinkme import upstream
    from drinkme.codec import identity
    from drinkme.codec.pack import _scalars_for, mtp_pack_dir, read_pack_tensor, verify_pack
    from drinkme.codec.radix_pack import decode_back, pack_array_radix

    layout, snap, src, written = toy
    pack_dir = str(tmp_path / "pack")
    shutil.copytree(src, pack_dir)
    hp = mtp_pack_dir(pack_dir)
    meta = _meta(hp)
    p = read_pack_tensor(hp, meta, GATE_UP)
    bits = decode_back(p).copy()
    bits[3 * 2 * I + I, 7] ^= 1  # expert 3's up_proj, its row 0
    q = pack_array_radix(bits, p["profile"])
    fn = meta["tensors"][GATE_UP]
    path = os.path.join(hp, fn)
    np.savez(path, **{k: q[k] for k in ("rx_palette", "rx_offsets", "rx_data")},
             scalars=np.array([json.dumps({k: q[k] for k in _scalars_for(q)})]))
    with open(path, "rb") as f:
        meta["sha256"][fn] = hashlib.sha256(f.read()).hexdigest()
    meta["manifestSha256"] = identity.manifest_digest(meta)
    with open(os.path.join(hp, "meta.json"), "w") as f:
        json.dump(meta, f)
    verify_pack(pack_dir, progress=lambda *_: None)
    v = upstream.verify_upstream(pack_dir, listing=hub_listing_of(snap), write_receipt=False)
    assert v.verdict == upstream.MISMATCH
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    held = where["mtp.layers.0.mlp.experts.gate_up_proj" if layout == "fused"
                 else "mtp.layers.0.mlp.experts.3.up_proj.weight"]
    assert [f.name for f in v.mismatched()] == [held], layout


# ------------------------------------------------------------ the head ---

def test_the_packed_head_holds_the_checkpoints_experts_bit_for_bit(toy):
    """Loaded out of the sub-pack, the head's experts are a CompressedExperts
    over the two records with the shared expert as slot k+1 (a
    SharedExpertSlot at its path); decoded, its records are the checkpoint's
    experts and shared expert bit for bit. No expert or shared-expert
    Parameter is resident."""
    from drinkme.codec.swap import CompressedLinear
    from drinkme.codec.swap_experts import CompressedExperts, SharedExpertSlot

    layout, snap, pack_dir, written = toy
    _model, head = _load(snap, pack_dir)
    mlp = head.layers[0].mlp
    assert isinstance(mlp.experts, CompressedExperts) and mlp.experts.shared == 1
    assert isinstance(mlp.shared_expert, SharedExpertSlot)
    for param in ("gate_up_proj", "down_proj"):
        got = _bits(mlp.experts._cpu(param))
        assert np.array_equal(got[:E], written[f"mtp.layers.0.mlp.experts.{param}"]), (layout, param)
        assert np.array_equal(got[E], _slot(written, param)), (layout, param)
    for lin in (head.fc, head.layers[0].self_attn.q_proj, head.layers[0].self_attn.o_proj):
        assert isinstance(lin, CompressedLinear)
    assert not [n for n, _ in head.named_parameters() if ".experts." in n or ".shared_expert." in n]


def test_the_raw_head_fuses_the_checkpoints_experts(toy):
    """Without the sub-pack (a raw head: DRINKME_MTP_DIET=0, a pack cut
    before 1.3.0) the head's experts are its experts module's own fused
    parameters, the per-expert layout's pieces copied into their rows."""
    layout, snap, pack_dir, written = toy
    _model, head = _load(snap, pack_dir, head_pack=False)
    experts = head.layers[0].mlp.experts
    for param in ("gate_up_proj", "down_proj"):
        assert np.array_equal(_bits(getattr(experts, param)), written[f"mtp.layers.0.mlp.experts.{param}"])
    shared = head.layers[0].mlp.shared_expert
    for lin in ("gate_proj", "up_proj", "down_proj"):
        assert np.array_equal(_bits(getattr(shared, lin).weight), written[f"mtp.{SHARED}.{lin}"])


def test_the_packed_and_raw_heads_draft_alike_and_match_transformers_layer(toy):
    """On the CPU every route is stock's arithmetic, so the packed head and
    the raw one give the same post-norm hidden states bit for bit over a
    5-entry pass, and both equal the head's composition written out with
    transformers' own classes (fc over [norm_e(embed); norm_h(h)], a
    Qwen3_5MoeDecoderLayer holding the checkpoint's mtp.layers.0.*, the
    final norm) — the skeleton is the real layer, wired as the checkpoint
    names it."""
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeRMSNorm,
    )

    layout, snap, pack_dir, written = toy
    model, packed = _load(snap, pack_dir)
    _m, raw = _load(snap, pack_dir, head_pack=False)
    torch.manual_seed(5)
    hidden = (torch.randn(1, 5, H) * 0.5).to(torch.bfloat16)
    ids = torch.tensor([[3, 17, 5, 30, 22]])
    with torch.no_grad():
        outs = []
        for head in (packed, raw):
            head.reset()
            outs.append(head.run(hidden, ids, 0))
        assert torch.equal(outs[0], outs[1]), layout
        # the reference: the checkpoint's tensors in transformers' modules
        tensors = {}
        import glob

        for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
            with safe_open(f, framework="pt") as sf:
                for k in sf.keys():
                    if k.startswith("mtp."):
                        tensors[k[4:]] = sf.get_tensor(k)
        cfg = packed.cfg
        layer = Qwen3_5MoeDecoderLayer(cfg, 0).to(torch.bfloat16).eval()
        state = {k[len("layers.0."):]: v for k, v in tensors.items() if k.startswith("layers.0.")}
        state.update(ex_fused(tensors))
        missing, unexpected = layer.load_state_dict(state, strict=False)
        assert not missing, missing
        norms = {n: Qwen3_5MoeRMSNorm(H, eps=cfg.rms_norm_eps).to(torch.bfloat16)
                 for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm")}
        for n, m in norms.items():
            m.weight.data.copy_(tensors[f"{n}.weight"])
        fc = torch.nn.Linear(2 * H, H, bias=False).to(torch.bfloat16)
        fc.weight.data.copy_(tensors["fc.weight"])
        text = model.model
        e = text.embed_tokens(ids)
        x = fc(torch.cat((norms["pre_fc_norm_embedding"](e), norms["pre_fc_norm_hidden"](hidden)), -1))
        pos = torch.arange(5).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = text.rotary_emb(x, pos)
        from transformers import DynamicCache

        mask = torch.full((1, 1, 5, 5), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu(1)
        ref = norms["norm"](layer(x, position_embeddings=(cos, sin), attention_mask=mask,
                                  past_key_values=DynamicCache(config=cfg)))
    assert torch.equal(outs[1], ref), layout


def ex_fused(tensors: dict) -> dict:
    """The head's experts as the fused parameters transformers' layer holds,
    from either on-disk layout (mlp.experts.gate_up_proj / down_proj)."""
    pre = "layers.0.mlp.experts"
    if f"{pre}.gate_up_proj" in tensors:
        return {f"mlp.experts.{p}": tensors[f"{pre}.{p}"] for p in ("gate_up_proj", "down_proj")}
    gu = torch.stack([torch.cat([tensors[f"{pre}.{e}.gate_proj.weight"],
                                 tensors[f"{pre}.{e}.up_proj.weight"]]) for e in range(E)])
    dn = torch.stack([tensors[f"{pre}.{e}.down_proj.weight"] for e in range(E)])
    return {"mlp.experts.gate_up_proj": gu, "mlp.experts.down_proj": dn}


def test_the_head_is_supported_and_routed_as_a_trunk_layer(toy):
    """is_supported names the MoE family; the head's tree takes the trunk's
    MoE routes (kernel_route.route_head): its router selects by the stable
    sort, as every trunk router does."""
    from drinkme.serving import moe_router, mtp

    layout, snap, pack_dir, written = toy
    model, head = _load(snap, pack_dir)
    assert mtp.is_supported(model.config)
    router = head.layers[0].mlp.gate
    assert router.forward.__func__ is moe_router.stable_topk_forward
    assert type(head.layers[0]).__name__ == "Qwen3_5MoeDecoderLayer"


# ------------------------------------------------------ the speculation ---

def _engine(model, tok, head, ctx: int = 256):
    from drinkme.serving.engines import HFEngine

    os.environ["DRINKME_PREFIX_SLOTS"] = "0"
    try:
        return HFEngine(model, tok, model_id="toy", arm="test", meta={}, ctx=ctx, mtp_head=head)
    finally:
        del os.environ["DRINKME_PREFIX_SLOTS"]


def _tok(snap):
    """A word-level tokenizer over the toy vocabulary (the toy checkpoint
    ships none): ids are the words' positions."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    V = MOE35["V"]
    vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2}
    while len(vocab) < V:
        vocab[f"w{len(vocab)}"] = len(vocab)
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>")
    tok.chat_template = ("{% for m in messages %}{{ m['content'] }} {% endfor %}")
    return tok


PROMPTS = ["w5 w9 w12 w3 w30 w44 w7", "w20 w21 w22 w23 w24 w25 w26 w27 w28",
           "w50 w3 w50 w3 w50 w3 w50", "w11"]


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_greedy_mtp_agrees_with_serial_on_the_moe_trunk(toy, depth):
    """THE correctness property, on the MoE family: MTP on the compressed
    MoE trunk with the packed MoE head agrees with serial decode argmax for
    argmax, except at a genuine near-tie (tests/spec_agree.py; the M-row
    verify and the one-token step round differently). On random weights
    the head drafts badly, so the rejection and rewind paths — DeltaNet
    state, conv window, the attention counter, the head's own KV — run on
    nearly every cycle."""
    sys.path.insert(0, os.path.dirname(__file__))
    from spec_agree import assert_agrees_or_forks_at_a_near_tie, capture, ordered_ids

    from drinkme.serving import engines
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    layout, snap, pack_dir, written = toy
    model, head = _load(snap, pack_dir)
    tok = _tok(snap)
    params = SampleParams(temperature=0.0, max_tokens=24)
    old = {k: os.environ.get(k) for k in ("DRINKME_SPEC", "DRINKME_MTP_DEPTH")}
    try:
        for p in PROMPTS:
            msgs = [{"role": "user", "content": p}]
            os.environ["DRINKME_SPEC"] = "off"
            os.environ.pop("DRINKME_MTP_DEPTH", None)
            picks0, rows0, restore = capture(engines)
            try:
                ref = complete(_engine(model, tok, head), GenerationRequest(msgs, params), lambda d: True)
            finally:
                restore()
            os.environ["DRINKME_SPEC"] = "mtp"
            os.environ["DRINKME_MTP_DEPTH"] = str(depth)
            eng = _engine(model, tok, head)
            picks, rows, restore = capture(engines)
            try:
                res = complete(eng, GenerationRequest(msgs, params), lambda d: True)
            finally:
                restore()
            assert eng.last_spec_stats["mode"] == "mtp" and eng.last_spec_stats["cycles"] > 0
            assert_agrees_or_forks_at_a_near_tie(ordered_ids(picks), ordered_ids(picks0), rows, rows0)
            assert res.completion_tokens == ref.completion_tokens
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ----------------------------------------------- the verify's experts route ---

UNION_SCRIPT = r'''
import torch
from tests.test_moe_experts import _packs, _skeleton_experts
from drinkme.codec import radix_ops, swap_experts
from drinkme.codec.swap import make_experts, to_device_radix, to_device_twin
E, H, I, k = 6, 512, 64, 2
ROW = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=False)
g = torch.Generator().manual_seed(4)
# the kernels: the union route against the fused per-pair route, in fp32 (the
# interpreter rounds bf16 toward zero), with and without the shared slot,
# token sets that share experts and that do not; the twin of the same launch
for shared in (False, True):
    S = E + int(shared)
    packs, (gu, dn) = _packs(S, H, I, seed=7)
    rec = {p: {**to_device_radix(packs[p], "cpu"), "rx_launch": ROW} for p in packs}
    for T, sc in (((2, True), (4, False)) if not shared else ((1, True), (3, True), (3, False))):
        x = torch.randn(T, H, generator=g) * 0.5
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).contiguous()
        if T > 2:
            ids[1] = ids[0]
        w = torch.softmax(torch.randn(T, k, generator=g), -1)
        sg = torch.randn(T, generator=g) if shared else None
        h = radix_ops.experts_gate_up(rec["gate_up_proj"], x, ids, k, I, E, shared, torch.float32)
        ref = radix_ops.experts_down(rec["down_proj"], h, ids, w, sg, k, H, E, torch.float32)
        got = radix_ops.experts_union(rec["gate_up_proj"], rec["down_proj"], x, ids, w, sg, k, I, H, E,
                                      torch.float32, scalar=sc, chunk=2 if T == 3 and sc else None)
        rel = ((got.double() - ref.double()).abs().max() / ref.abs().max()).item()
        print("CASE kernels", shared, T, sc, rel < 1e-5)
# the plan: distinct experts in first-occurrence order, each pair's index
ids = torch.tensor([[3, 1], [1, 4], [3, 1]], dtype=torch.int32)
uniq = torch.empty(9, dtype=torch.int32)
slot = torch.empty(9, dtype=torch.int32)
radix_ops._union_plan[(1,)](ids, uniq, slot, 3, 2, 6, True, 16, num_warps=4)
print("CASE plan", uniq.tolist() == [3, 1, 6, 4, -1, -1, -1, -1, -1],
      slot.tolist() == [0, 1, 2, 1, 3, 2, 0, 1, 2])
# the module: its decode route with the union knob off and on
packs, _ = _packs(E, H, I)
comp = make_experts(_skeleton_experts(E, H, I, k), packs, "cpu")
for p in comp.records().values():
    p["rx_launch"] = ROW
comp.fused = True
for T in (1, 3):
    x = torch.randn(T, H, generator=g) * 0.5
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.softmax(torch.randn(T, k, generator=g), -1)
    swap_experts._UNION = False
    pair = comp._forward(x, ids, w, "decode")
    calls = []
    real = comp._decode_union
    comp._decode_union = lambda *a, **kw: (calls.append(1), real(*a, **kw))[1]
    swap_experts._UNION = True
    union = comp._forward(x, ids, w, "decode")
    del comp._decode_union
    rel = ((union - pair).abs().max() / pair.abs().max()).item()
    print("CASE module", T, rel < 1e-5, len(calls) == (1 if T > 1 else 0))
'''


def test_the_union_route_under_the_interpreter():
    """radix_ops.experts_union (the verify's experts by distinct expert:
    codec/swap_experts.py THE VERIFY ROUTE) against the fused per-pair
    kernels in fp32 under the Triton interpreter, T = 1..4 (the GPU lane
    takes 2..8), both accumulator layouts, a call split into token groups,
    token sets that share experts, with and without the shared slot; the plan kernel's
    first-occurrence dedupe on a hand-checked case; and CompressedExperts
    taking the union route at T > 1 only when the knob says so."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    import subprocess

    import drinkme

    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    env.pop("DRINKME_FUSED_VERIFY", None)
    r = subprocess.run([sys.executable, "-c", UNION_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=1200, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 5 + 1 + 2, r.stdout
    assert all(c[-1] == "True" for c in cases), cases
    assert all(c[-2] == "True" for c in cases if c[0] in ("plan", "module")), cases


def test_verify_fused_reads_the_knob(monkeypatch):
    """DRINKME_FUSED_VERIFY: unset and "1" the verify's fused pieces, "0"
    the multi-row forwards; the experts' union route follows it unless an
    instrument overrides it."""
    from drinkme.codec import swap_experts
    from drinkme.serving import fusion

    monkeypatch.setattr(swap_experts, "_UNION", None)
    for raw, want in ((None, True), ("1", True), ("0", False)):
        if raw is None:
            monkeypatch.delenv(fusion.VERIFY_ENV, raising=False)
        else:
            monkeypatch.setenv(fusion.VERIFY_ENV, raw)
        monkeypatch.setattr(fusion, "_VERIFY", None)
        assert fusion.verify_fused() is want and swap_experts.union_wanted() is want
    monkeypatch.setattr(swap_experts, "_UNION", True)
    assert swap_experts.union_wanted() is True
    monkeypatch.setenv(fusion.VERIFY_ENV, "yes")
    monkeypatch.setattr(fusion, "_VERIFY", None)
    with pytest.raises(ValueError, match="0 or 1"):
        fusion.verify_fused()


@gpu_gate
def test_gpu_union_route_against_the_per_pair_route():
    """On the device, bf16, the Qwen3.5 MoE's expert shapes (gate_up
    [2 x 512, 2048], down [2048, 512], the shared slot): the union route at
    T = 2..8 as close to a float64 reference as the fused per-pair route is,
    at each row's scale (the same roundings; each dot product's summation
    order is the union kernels', so a near-zero output can land many of its
    own ulps away); and its twin of the same launch bitwise its radix
    record."""
    from drinkme.codec import radix_ops
    from drinkme.codec import radix_pack as rp
    from drinkme.codec.swap import to_device_radix, to_device_twin
    from tests.fixtures import realistic_bf16_bits

    ROW = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=False)
    g = torch.Generator().manual_seed(5)
    E, H, I, k = 32, 2048, 512, 8
    S = E + 1
    gu = realistic_bf16_bits(S * 2 * I, H, seed=1).astype(np.uint16)
    dn = realistic_bf16_bits(S * H, I, seed=2).astype(np.uint16)
    rec = {"gate_up_proj": {**to_device_radix(rp.pack_array_radix(gu, "sip"), "cuda"), "rx_launch": ROW},
           "down_proj": {**to_device_radix(rp.pack_array_radix(dn, "sip"), "cuda"), "rx_launch": ROW}}
    bf = {"gate_up_proj": torch.from_numpy(gu.view(np.int16)).view(torch.bfloat16),
          "down_proj": torch.from_numpy(dn.view(np.int16)).view(torch.bfloat16)}
    tw = {p: {**to_device_twin(bf[p].cuda(), (3, 8), "cuda"), "rx_launch": ROW} for p in bf}
    for T in (2, 3, 5, 8):
        x = (torch.randn(T, H, generator=g) * 0.5).to("cuda", torch.bfloat16)
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
        ids[1, :4] = ids[0, :4]
        ids = ids.cuda().contiguous()
        w = torch.softmax(torch.randn(T, k, generator=g), -1).to("cuda", torch.bfloat16)
        sg = torch.randn(T, generator=g).to("cuda", torch.bfloat16)
        h = radix_ops.experts_gate_up(rec["gate_up_proj"], x, ids, k, I, E, True)
        pair = radix_ops.experts_down(rec["down_proj"], h, ids, w, sg, k, H, E)
        got = [radix_ops.experts_union(r["gate_up_proj"], r["down_proj"], x, ids, w, sg, k, I, H, E)
               for r in (rec, tw)]
        assert torch.equal(got[0], got[1]), T
        # both routes against float64, at each row's scale: a reordered sum
        # can land a near-zero output many of its own ulps away, so the
        # bound is the per-pair route's own error (bf16 roundings at every
        # step), which the union route must match
        Wgu = bf["gate_up_proj"].cuda().double().view(S, 2 * I, H)
        Wdn = bf["down_proj"].cuda().double().view(S, H, I)
        ref = torch.zeros(T, H, dtype=torch.float64, device="cuda")
        for t in range(T):
            slots = [(int(e), float(w[t, s])) for s, e in enumerate(ids[t])]
            slots.append((E, float(torch.sigmoid(sg[t].double()))))
            for e, wt in slots:
                gg, uu = Wgu[e, :I] @ x[t].double(), Wgu[e, I:] @ x[t].double()
                ref[t] += wt * (Wdn[e] @ (gg / (1 + torch.exp(-gg)) * uu))
        scale = ref.abs().amax(-1, keepdim=True)
        err_pair = ((pair.double() - ref).abs() / scale).max().item()
        err_union = ((got[0].double() - ref).abs() / scale).max().item()
        assert err_union <= 1.25 * err_pair + 1e-3 and err_union < 0.02, (T, err_union, err_pair)


CONV_ROWS_SCRIPT = r'''
import torch
from drinkme.serving import fusion_kernels as fk
g = torch.Generator().manual_seed(9)
C, KS, HV = 1536, 4, 6
for T in (2, 5):
    x = torch.randn(T, C, generator=g)
    state0 = torch.randn(C, KS, generator=g)
    w = torch.randn(C, KS, generator=g) * 0.3
    a = torch.randn(T, HV, generator=g)
    b = torch.randn(T, HV, generator=g)
    a_log = torch.randn(HV, generator=g) * 0.1
    dt_bias = torch.randn(HV, generator=g) * 0.1
    st = state0.clone()
    out, gg, beta, window = fk.deltanet_conv_gates_rows(x, st, w, a, b, a_log, dt_bias)
    one = state0.clone()
    o1, g1, b1 = [], [], []
    for t in range(T):
        o, gt, bt = fk.deltanet_conv_gates(x[t].contiguous(), one, w, a[t].contiguous(), b[t].contiguous(),
                                           a_log, dt_bias)
        o1.append(o); g1.append(gt); b1.append(bt)
    print("CASE", T, torch.equal(out, torch.stack(o1)), torch.equal(gg, torch.stack(g1)),
          torch.equal(beta, torch.stack(b1)), torch.equal(st, one),
          torch.equal(window, torch.cat([state0, x.t()], 1)))
'''


def test_deltanet_conv_gates_rows_is_the_one_token_kernel_row_by_row():
    """fusion_kernels.deltanet_conv_gates_rows (the verify's fused DeltaNet
    glue, serving/mtp._deltanet_forward_capturing_fused) under the Triton
    interpreter: T rows' conv outputs, gates and final conv state bitwise T
    one-token calls of deltanet_conv_gates in order, and its window the conv
    state's columns then the rows, as transformers' update_conv_state
    returns it (what _restore_rows slices a rewind out of)."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    import subprocess

    import drinkme

    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", CONV_ROWS_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=600, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 2 and all(c[1:] == ["True"] * 5 for c in cases), r.stdout


ATTN_ROWS_SCRIPT = r'''
import torch
from drinkme.serving import fusion_kernels as fk
torch.manual_seed(3)
# the T-row rope + cache write: bitwise T one-token calls at rows pos..pos+T-1
for norm, RD in ((fk.NORM_PLAIN, 64), (fk.NORM_CENTERED, 16)):
    Hq, Hkv, D, pos, T = 4, 2, 64, 3, 3
    qp = torch.randn(T, Hq, 2 * D)
    q, k, v = qp[:, :, :D], torch.randn(T, Hkv, D), torch.randn(T, Hkv, D)
    qw, kw = torch.randn(D) * 0.1 + (1.0 - norm), torch.randn(D) * 0.1 + (1.0 - norm)
    cos, sin = torch.randn(T, RD), torch.randn(T, RD)
    kb, vb = torch.zeros(Hkv, 12, D), torch.zeros(Hkv, 12, D)
    counter = torch.zeros((), dtype=torch.int64)
    out = fk.qk_rope_cache_rows(q, k, v, qw, kw, 1e-6, norm, cos, sin, kb, vb, pos, counter)
    kb1, vb1 = torch.zeros(Hkv, 12, D), torch.zeros(Hkv, 12, D)
    one = [fk.qk_rope_cache(q[t], k[t], v[t], qw, kw, 1e-6, norm, cos[t], sin[t], kb1, vb1, pos + t)
           for t in range(T)]
    print("CASE qkrows", norm, torch.equal(out, torch.cat(one)), torch.equal(kb, kb1), torch.equal(vb, vb1),
          int(counter) == pos + T)
# attn_rows in fp32 against fp64 causal attention: token t sees keys [0, L0 + t]
for Hq, Hkv, D, L0, T in ((8, 2, 64, 37, 3), (8, 2, 64, 700, 5), (16, 2, 64, 250, 8)):
    L = L0 + T
    q = torch.randn(T * Hq, D)
    kb, vb = torch.randn(Hkv, L + 3, D), torch.randn(Hkv, L + 3, D)
    gate = torch.randn(T * Hq, 2 * D)[:, D:]
    G = Hq // Hkv
    want = torch.empty(T * Hq, D, dtype=torch.float64)
    for t in range(T):
        K = kb[:, :L0 + t + 1].double().repeat_interleave(G, 0)
        V = vb[:, :L0 + t + 1].double().repeat_interleave(G, 0)
        qt = q[t * Hq:(t + 1) * Hq].double()
        want[t * Hq:(t + 1) * Hq] = torch.einsum(
            "hn,hnd->hd", (torch.einsum("hd,hnd->hn", qt, K) * D ** -0.5).softmax(-1), V)
    for g in (None, gate):
        o = fk.attn_rows(q, kb, vb, L0, T, D ** -0.5, g)
        w = want if g is None else want * torch.sigmoid(g.double())
        print("CASE attnrows", L0, T, "gated" if g is not None else "plain",
              (o.double() - w).abs().max().item() < 1e-4, True, True, True)
'''


def test_attention_rows_kernels_under_the_interpreter():
    """The verify's T-row attention (serving/fusion.py _fused_attention_rows)
    under the interpreter: qk_rope_cache_rows bitwise T one-token
    qk_rope_cache calls (queries, cache rows pos..pos+T-1, the counter at
    pos + T); attn_rows against float64 causal attention with token t seeing
    keys [0, L0 + t], over one split and over several merged, plain and
    gated, G x T query rows a kv head up to 64."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    import subprocess

    import drinkme

    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", ATTN_ROWS_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=900, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 2 + 6 and not [c for c in cases if "False" in c], r.stdout


# ------------------------------------------------------------ GPU lane ---

@pytest.fixture
def _modeling_restored():
    """A GPU test routes a CUDA tree (kernel_route.route_kernels), which binds
    the modeling module's DeltaNet recurrence and prefill convolution to the
    Triton kernels (serving/deltanet.py, deltanet_conv.py); put the module's
    names back after, so the CPU tests that follow in this module still run
    the torch references the module fixture installed."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod

    names = ("torch_recurrent_gated_delta_rule", "torch_chunk_gated_delta_rule", "causal_conv1d_fn")
    saved = {n: getattr(mod, n) for n in names if hasattr(mod, n)}
    yield
    for n, fn in saved.items():
        setattr(mod, n, fn)


def _gpu_verify(model, prompt, rows_in, monkeypatch, rows_fused: bool, capture_fused: bool,
                union: bool):
    """Prefill `prompt` into serve's cache, then ONE verify forward over
    `rows_in` (mtp.forward_with_hidden under a capture), with the T-row
    attention, the fused DeltaNet capture and the union experts route each
    on or off; returns the verify's logits and every DeltaNet state the
    capture kept (the rewind's material)."""
    from drinkme.codec import swap_experts
    from drinkme.serving import fusion, mtp
    from drinkme.serving.kvcache import LiveStaticCache

    real_rows, real_cap = fusion._rows_target, mtp._fused_capture
    monkeypatch.setattr(fusion, "_rows_target", real_rows if rows_fused else (lambda *a, **k: None))
    monkeypatch.setattr(mtp, "_fused_capture", real_cap if capture_fused else (lambda *a, **k: False))
    monkeypatch.setattr(swap_experts, "_UNION", union)
    cache = LiveStaticCache(config=model.config, max_cache_len=64)
    with torch.no_grad():
        model(prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cap = mtp._Capture()
        mtp._ACTIVE = cap
        try:
            w = prompt.shape[1]
            _h, logits = mtp.forward_with_hidden(model, rows_in, cache,
                                                 torch.arange(w, w + rows_in.shape[1], device="cuda"))
        finally:
            mtp._ACTIVE = None
    monkeypatch.setattr(fusion, "_rows_target", real_rows)
    monkeypatch.setattr(mtp, "_fused_capture", real_cap)
    states = [s for i in sorted(cap.rec) for s in cap.rec[i]]
    return logits.float(), states, cap


@gpu_gate
def test_gpu_the_fused_verify_agrees_with_the_unfused_one(toy, monkeypatch, _modeling_restored):
    """The qwen3_5_moe toy pack on the device, every fusion on: one 5-row
    verify through the T-row attention, the fused DeltaNet capture and the
    union experts route agrees with the same verify on transformers'
    multi-row forwards (bf16 noise), and each fused piece alone does too;
    the fused capture's windows are the unfused capture's bit for bit over
    the same attention and experts routes (the conv window is the cache's
    state then the rows' projections). Across attention routes the windows
    of a layer after a full-attention layer can round apart: the T-row
    kernel is not bitwise transformers' attention. On the toy it differs
    from MATH, transformers' backend by default, in 2 of 5,120 elements by
    4.9e-4, which the layer's output rounds away; from AOTriton's flash
    kernel, transformers' backend under TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1,
    in 1,577 by up to 0.125, which reaches the next layer's windows
    (test_gpu_the_verify_attention_matches_fp64 holds both to fp64)."""
    from drinkme.serving import mtp

    for n in ("NORM", "ATTN", "MOE", "DELTANET"):
        monkeypatch.setenv(f"DRINKME_FUSED_{n}", "1")
    layout, snap, pack_dir, written = toy
    model, _head = _load(snap, pack_dir, device="cuda", route=True)
    rec = model.routing
    assert rec["fused"] == "norm+attn+moe+deltanet", rec
    mtp.install_deltanet_capture(model)
    prompt = torch.tensor([[3, 17, 5, 30, 22, 9, 41, 2, 33, 11]], device="cuda")
    rows_in = torch.tensor([[7, 50, 1, 4, 55]], device="cuda")
    base, s0, c0 = _gpu_verify(model, prompt, rows_in, monkeypatch, False, False, False)
    scale = base.abs().max()
    for flags in ((True, False, False), (False, True, False), (False, False, True), (True, True, True)):
        got, s1, c1 = _gpu_verify(model, prompt, rows_in, monkeypatch, *flags)
        assert ((got - base).abs().max() / scale) < 2e-2, (layout, flags)
        assert len(s1) == len(s0)
        if flags[1]:
            _l, _s, cu = _gpu_verify(model, prompt, rows_in, monkeypatch, flags[0], False, flags[2])
            assert sorted(cu.win) == sorted(c1.win)
            for i in cu.win:
                assert torch.equal(cu.win[i], c1.win[i]), (layout, flags, i)
    del model
    torch.cuda.empty_cache()


@gpu_gate
def test_gpu_the_verify_attention_matches_fp64():
    """A verify's attention over a cached prefix, at the toy's heads (4 query,
    1 kv) and the 35B-A3B checkpoints' (16, 2), head dim 256, on both of its
    paths: transformers' (serving/suffix_attention.attention_forward, SDPA
    with the lower-right CausalBias: MATH over the materialized mask, or
    AOTriton's flash kernel with is_causal=True under
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1) and the fused T-row kernel
    (fusion_kernels.attn_rows). Each is within 2^-6 of the largest value of
    an fp64 lower-right reference (four bf16 roundings; on gfx1151 MATH and
    the T-row kernel measured 1.0x the reference's own bf16 rounding, flash
    up to 1.35x, each within 0.22 of the bound), and the bound tells the
    alignments apart: the upper-left mask is off by 91 to 544 bounds."""
    from torch.nn.attention.bias import causal_lower_right

    from drinkme.serving import fusion_kernels as fk
    from drinkme.serving.suffix_attention import attention_forward

    torch.manual_seed(0)
    D = 256
    for Hq, Hkv in ((4, 1), (16, 2)):
        G = Hq // Hkv
        for n, T in ((10, 2), (10, 5), (300, 8)):
            S = n + T
            q = torch.randn(1, Hq, T, D, device="cuda", dtype=torch.bfloat16)
            k, v = (torch.randn(1, Hkv, S, D, device="cuda", dtype=torch.bfloat16) for _ in range(2))
            s = q.double() @ k.double().repeat_interleave(G, 1).transpose(-1, -2) * D ** -0.5
            ref = {off: s.masked_fill(~torch.ones(T, S, dtype=torch.bool, device="cuda").tril(off),
                                      float("-inf")).softmax(-1) @ v.double().repeat_interleave(G, 1)
                   for off in (n, 0)}
            want = ref[n]
            bound = 2 ** -6 * float(want.abs().max())
            sdpa, _ = attention_forward(None, q, k, v, causal_lower_right(T, S), scaling=D ** -0.5)
            rows = fk.attn_rows(q[0].transpose(0, 1).reshape(T * Hq, D), k[0], v[0], n, T, D ** -0.5)
            for path, got in (("sdpa", sdpa.transpose(1, 2)), ("rows", rows.view(T, Hq, D).transpose(0, 1))):
                assert float((got.double() - want).abs().max()) < bound, (path, Hq, n, T)
            assert float((ref[0] - want).abs().max()) > 16 * bound, (Hq, n, T)


@gpu_gate
@pytest.mark.skipif(getattr(torch.version, "hip", None) is None,
                    reason="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL is ROCm's")
@pytest.mark.parametrize("aotriton", [None, "1"])
def test_gpu_the_verify_agrees_under_either_aotriton_setting(aotriton):
    """The two tests above in a child process with
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL unset and set to 1: a gfx1151
    server runs with it (docs/rocm.md#attention-setup), the GPU lane's
    command (docs/testing.md) without. It moves transformers' verify
    attention from MATH to AOTriton's flash kernel, and torch reads it once,
    at the first attention dispatch, so each setting needs its own process."""
    import subprocess

    from drinkme.sdpa import EXPERIMENTAL_ENV

    env = {k: v for k, v in os.environ.items() if k != EXPERIMENTAL_ENV}
    if aotriton is not None:
        env[EXPERIMENTAL_ENV] = aotriton
    here = os.path.abspath(__file__)
    names = ("test_gpu_the_fused_verify_agrees_with_the_unfused_one", "test_gpu_the_verify_attention_matches_fp64")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        *(f"{here}::{n}" for n in names)], env=env, cwd=os.path.dirname(os.path.dirname(here)),
                       capture_output=True, text=True, timeout=900)
    # judged by pytest's summary, not the exit status (docs/dev-environment.md#known-behavior)
    summary = [line.split(" in ")[0] for line in r.stdout.splitlines() if " passed" in line or " failed" in line
               or " error" in line]
    assert summary and summary[-1].startswith("3 passed") and not any(
        w in summary[-1] for w in ("failed", "error")), r.stdout[-4000:]


@gpu_gate
@pytest.mark.parametrize("depth", [1, 4])
def test_gpu_greedy_mtp_agrees_with_serial(toy, monkeypatch, depth, _modeling_restored):
    """On the device, every fusion on and the union route on: greedy MTP
    over the compressed MoE trunk with the packed MoE head agrees with
    serial decode except at a near-tie (spec_agree)."""
    sys.path.insert(0, os.path.dirname(__file__))
    from spec_agree import assert_agrees_or_forks_at_a_near_tie, capture, ordered_ids

    from drinkme.codec import swap_experts
    from drinkme.serving import engines
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    for n in ("NORM", "ATTN", "MOE", "DELTANET"):
        monkeypatch.setenv(f"DRINKME_FUSED_{n}", "1")
    monkeypatch.setattr(swap_experts, "_UNION", True)
    layout, snap, pack_dir, written = toy
    model, head = _load(snap, pack_dir, device="cuda", route=True)
    assert "deltanet" in model.routing["fused"]
    tok = _tok(snap)
    params = SampleParams(temperature=0.0, max_tokens=24)
    for p in PROMPTS[:3]:
        msgs = [{"role": "user", "content": p}]
        monkeypatch.setenv("DRINKME_SPEC", "off")
        monkeypatch.delenv("DRINKME_MTP_DEPTH", raising=False)
        picks0, rows0, restore = capture(engines)
        try:
            ref = complete(_engine(model, tok, head), GenerationRequest(msgs, params), lambda d: True)
        finally:
            restore()
        monkeypatch.setenv("DRINKME_SPEC", "mtp")
        monkeypatch.setenv("DRINKME_MTP_DEPTH", str(depth))
        eng = _engine(model, tok, head)
        picks, rows, restore = capture(engines)
        try:
            res = complete(eng, GenerationRequest(msgs, params), lambda d: True)
        finally:
            restore()
        assert eng.last_spec_stats["mode"] == "mtp" and eng.last_spec_stats["cycles"] > 0
        assert_agrees_or_forks_at_a_near_tie(ordered_ids(picks), ordered_ids(picks0), rows, rows0)
        assert res.completion_tokens == ref.completion_tokens
    del model, head
    torch.cuda.empty_cache()


def test_the_retrofit_adds_an_moe_head_to_a_pack_cut_without_one(toy, tmp_path):
    """codec/pack.pack_mtp_head over a pack cut with mtp=False (its
    remainder carries the whole raw head, experts included): it writes the
    same sub-pack a full pack carries — the Linears and the two expert
    records, bit for bit the full pack's files — and leaves the trunk's
    tensor files alone; the head then loads from it."""
    from drinkme import arms
    from drinkme.codec.pack import mtp_pack_dir, pack_model, pack_mtp_head
    from drinkme.serving import checkpoint

    layout, snap, full, written = toy
    out = str(tmp_path / "pack")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        mp.setattr(arms, "snapshot_dir", _resolver(snap))
        pack_model(REPO, COMMIT, out, progress=lambda *_: None, mtp=False)
        before = _meta(out)
        assert not os.path.isdir(mtp_pack_dir(out))
        hp = pack_mtp_head(REPO, COMMIT, out, progress=lambda *_: None)
    assert hp == mtp_pack_dir(out)
    sub, ref = _meta(hp), _meta(mtp_pack_dir(full))
    assert sub["tensors"] == ref["tensors"] and sub["sha256"] == ref["sha256"], layout
    assert sub["experts"] == ref["experts"]
    after = _meta(out)
    assert after["tensors"] == before["tensors"] and after["sha256"] == before["sha256"]
    assert after["mtpTensorCount"] == 5
    _model, head = _load(snap, out)
    from drinkme.codec.swap_experts import CompressedExperts

    assert isinstance(head.layers[0].mlp.experts, CompressedExperts)


def test_the_auto_depth_is_the_heads_familys(monkeypatch):
    """mtp.default_depth: FAMILY_DEPTH by the head's config model_type, else
    DEFAULT_DEPTH (and without a head); spec_plan takes it as AUTO's depth,
    and DRINKME_MTP_DEPTH still pins over it."""
    import types

    from drinkme.serving import mtp

    head = types.SimpleNamespace(cfg=types.SimpleNamespace(model_type="qwen3_5_moe_text"))
    monkeypatch.setattr(mtp, "FAMILY_DEPTH", {"qwen3_5_moe_text": 2})
    assert mtp.default_depth(head) == 2 and mtp.default_depth(None) == mtp.DEFAULT_DEPTH
    monkeypatch.setenv("DRINKME_SPEC", "mtp")
    assert mtp.spec_plan(True, None, mtp.default_depth(head)).depth == 2
    assert mtp.spec_plan(True, 3, mtp.default_depth(head)).depth == 3


def test_the_moe_familys_auto_depth_is_one(toy):
    """The Qwen3.5 MoE head's AUTO depth is FAMILY_DEPTH's 1 (one draft, a
    2-row verify); the dense family keeps DEFAULT_DEPTH."""
    import types

    from drinkme.serving import mtp

    layout, snap, pack_dir, written = toy
    _model, head = _load(snap, pack_dir)
    assert mtp.default_depth(head) == 1
    dense = types.SimpleNamespace(cfg=types.SimpleNamespace(model_type="qwen3_5_text"))
    assert mtp.default_depth(dense) == mtp.DEFAULT_DEPTH == 4


def test_auto_loads_the_moe_head_only_on_a_measured_target(toy, monkeypatch):
    """mtp.FAMILY_TARGETS: AUTO (DRINKME_SPEC unset, no pinned depth) loads
    the Qwen3.5 MoE's head on gfx1151, where it was measured to win, and on
    another accelerator leaves it unloaded (the request takes the n-gram
    proposer, as before), saying why; `--spec mtp` and a pinned depth load it
    anyway; a dense family and the CPU are never gated."""
    import types

    from drinkme.codec import radix_schedule
    from drinkme.serving import engines, mtp

    layout, snap, pack_dir, written = toy
    model, _head = _load(snap, pack_dir)
    dense = types.SimpleNamespace(model_type="qwen3_5_text")
    monkeypatch.setattr(radix_schedule, "_arch", lambda: "gfx1151")
    assert mtp.auto_head_allowed(model.config, "cuda") == (True, "")
    monkeypatch.setattr(radix_schedule, "_arch", lambda: "gfx1102")
    ok, why = mtp.auto_head_allowed(model.config, "cuda")
    assert not ok and "gfx1151" in why and "gfx1102" in why
    assert mtp.auto_head_allowed(model.config, "cpu")[0] and mtp.auto_head_allowed(dense, "cuda")[0]
    loads = []
    monkeypatch.setattr(mtp, "load_head", lambda *a, **k: loads.append(1) or "HEAD")
    monkeypatch.setattr(mtp, "device_headroom_gib", lambda device: None)
    monkeypatch.delenv("DRINKME_SPEC", raising=False)
    monkeypatch.delenv("DRINKME_MTP_DEPTH", raising=False)
    assert engines._mtp_head(model, snap, None, "cuda", pack_dir) is None and not loads
    monkeypatch.setenv("DRINKME_SPEC", "mtp")
    assert engines._mtp_head(model, snap, None, "cuda", pack_dir) == "HEAD"
    monkeypatch.delenv("DRINKME_SPEC")
    monkeypatch.setenv("DRINKME_MTP_DEPTH", "1")
    assert engines._mtp_head(model, snap, None, "cuda", pack_dir) == "HEAD"
