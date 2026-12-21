"""The mlx runtime's MoE families past qwen3_moe (serving/experts_mlx.py,
FAMILIES), each on its toy checkpoint packed by `drinkme pack`'s own
pack_model: the Qwen3.5 MoE (tests/moe_toys.write_qwen3_5_moe_toy: the hybrid
trunk, fused 3D experts, the shared expert riding as the records' last slot,
a vision tower and an MTP head) and nemotron_h (tests/moe_toys_nemotron.
write_lightning_toy: Mamba-2, attention and MoE layers, per-expert relu2
experts, the sigmoid router with its fp32 correction bias, a shared MLP).
Every test dispatches a Metal kernel, so the module skips without Metal.

Pinned:
  - the loader swaps every sparse block for the family's (MoEBlockMLX with
    the shared gate, SigmoidMoEBlockMLX with its MoEGate and shared MLP),
    reads no record source from the checkpoint and owns every SwitchGLU /
    SwitchMLP parameter (and a riding shared expert's Linears) through the
    records;
  - the compressed arm's prefill (the grouped route) and decode stay within
    bf16 noise of the reference path's (the CPU oracle's records, the numpy
    router: the same selection) and of stock mlx-lm's over the same
    checkpoint (mlx-lm's own router and arithmetic);
  - the twin path's experts are the fused path's bit for bit, and the
    Qwen3.5 MoE's MTP head is declined by name (decoding without it).
The real-layer gates are bench/moe_experts_bitpin_mlx.py and
bench/moe_agreement_mlx.py (docs/metal.md, "MoE on Metal").
"""

from __future__ import annotations

import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
pytest.importorskip("torch")
if not mx.metal.is_available():
    pytest.skip("the experts kernels need Metal", allow_module_level=True)

from tests.moe_toys import MOE35, write_qwen3_5_moe_toy  # noqa: E402
from tests.moe_toys_nemotron import LIGHTNING, write_lightning_toy  # noqa: E402
from tests.test_moe_pack import COMMIT, _resolver  # noqa: E402

IDS = [3, 17, 5, 30, 22, 9, 41, 2]
# the Lightning toy's I = 48 is not a multiple of 32 (the experts kernels' rows
# load 32 columns at a time; the real model's 1856 is 58 x 32): 64 here
LIGHTNING_I = 64


def _toy_pack(root: str, repo: str, write) -> tuple[str, str]:
    """(snapshot, pack dir): the toy written into a fabricated hub-cache
    snapshot bound to COMMIT, packed by pack_model (tests/test_moe_pack.py's
    recipe), nothing on the network."""
    from drinkme import arms
    from drinkme.codec.pack import pack_model
    from drinkme.serving import checkpoint

    snap = os.path.join(root, "hub", "models--" + repo.replace("/", "--"), "snapshots", COMMIT)
    os.makedirs(snap)
    write(snap)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        mp.setattr(arms, "snapshot_dir", _resolver(snap))
        pack_dir = pack_model(repo, COMMIT, os.path.join(root, "pack"), progress=lambda *_: None)
    return snap, pack_dir


@pytest.fixture(scope="module")
def qwen35(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("mlx-moe35"))
    return ("toy/moe",) + _toy_pack(root, "toy/moe", lambda d: write_qwen3_5_moe_toy(d, sharded=True))


@pytest.fixture(scope="module")
def qwen35_wide_shared(tmp_path_factory):
    """The Qwen3.5 MoE toy with a shared expert twice the routed experts'
    width: it does not ride in the records (codec/experts._shared_rides)."""
    root = str(tmp_path_factory.mktemp("mlx-moe35-wide"))
    return ("toy/moe",) + _toy_pack(root, "toy/moe",
                                    lambda d: write_qwen3_5_moe_toy(d, shared_i=2 * MOE35["I"]))


def _write_lightning(d: str) -> None:
    """The Lightning toy, and a tokenizer_config.json naming Qwen2's
    tokenizer: transformers builds an empty one for a directory without
    vocabulary files, as it does for the qwen toys' config (nemotron_h's
    own tokenizer class will not; the engine needs one to boot)."""
    import json

    write_lightning_toy(d, sharded=True, I=LIGHTNING_I)
    with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": "Qwen2Tokenizer"}, f)


@pytest.fixture(scope="module")
def lightning(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("mlx-lightning"))
    return ("toy/lightning",) + _toy_pack(root, "toy/lightning", _write_lightning)


def _load(repo, snap, pack_dir, arm):
    from drinkme.serving import checkpoint, engine_mlx

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        if arm == "stock":
            return engine_mlx.load_stock_mlx(repo, COMMIT, snap=snap, prefix_slots=0)
        return engine_mlx.load_compressed_mlx(repo, COMMIT, pack_dir, path=arm, prefix_slots=0)


def _rows(eng) -> list[np.ndarray]:
    """The last row's logits after the prompt (one forward: the grouped
    route) and after one more token (decode), fp32."""
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving import engine_mlx

    cache = make_prompt_cache(eng.model)
    a = engine_mlx.last_row_logits(eng.model, IDS, cache)
    b = engine_mlx.last_row_logits(eng.model, [13], cache)
    mx.eval(a, b)
    return [np.array(r) for r in (a, b)]


def _near(got: list, want: list, frac: float = 0.05) -> None:
    """Within bf16 noise (test_moe_pack's line for qwen3_moe: 5% of the
    row's largest logit), the same argmax. On the Qwen3.5 MoE toy the
    reference and twin paths are equal bit for bit and the fused path is
    0.6 of 23 off both at decode, its packed Linears' GEMV against the
    reference matmul through the hybrid trunk (stock mlx-lm is 0.9 off);
    zeroing the experts moves the logits by 35."""
    for g, w in zip(got, want):
        assert np.all(np.isfinite(g))
        assert np.max(np.abs(g - w)) <= frac * np.max(np.abs(w)) + 1e-3
        assert int(np.argmax(g)) == int(np.argmax(w))


FAMILIES = {"qwen3_5_moe": "qwen35", "nemotron_h": "lightning", "qwen3_5_moe/wide-shared": "qwen35_wide_shared"}


@pytest.fixture(params=sorted(FAMILIES))
def family(request):
    return request.param, request.getfixturevalue(FAMILIES[request.param])


def test_every_sparse_block_is_swapped_for_the_familys_over_its_records(family):
    from drinkme.serving import engine_mlx, experts_mlx

    mt, (repo, snap, pack_dir) = family
    comp = _load(repo, snap, pack_dir, "fused")
    mods = engine_mlx.experts_modules(comp.model)
    blocks = [m for _n, m in comp.model.named_modules()
              if isinstance(m, (experts_mlx.MoEBlockMLX, experts_mlx.SigmoidMoEBlockMLX))]
    if mt == "qwen3_5_moe/wide-shared":
        # the shared expert beside the records: mlx-lm's MLP and its gate, added as mlx-lm adds them
        assert all(isinstance(b, experts_mlx.MoEBlockMLX) and b.experts.shared == 0 for b in blocks)
        assert all("shared_expert_gate" in b and "shared_expert" in b for b in blocks)
    elif mt == "qwen3_5_moe":
        assert len(mods) == MOE35["LAYERS"]  # every layer sparse
        assert all(isinstance(b, experts_mlx.MoEBlockMLX) and b.experts.shared == 1 for b in blocks)
        assert all("shared_expert_gate" in b and "shared_expert" not in b for b in blocks)
        assert all(b.norm_topk_prob for b in blocks)  # Qwen3_5MoeTopKRouter renormalises always
        assert comp.mtp_head is None  # an MoE layer's head: declined by name
    else:
        n_moe = sum(1 for k in LIGHTNING["LAYERS"] if k == "moe")
        assert len(mods) == n_moe
        assert all(isinstance(b, experts_mlx.SigmoidMoEBlockMLX) and "shared_experts" in b for b in blocks)
        assert all(m.act == "relu2" and m.shared == 0 for m in mods)
        assert all(b.gate.e_score_correction_bias.dtype == mx.float32 for b in blocks)  # its stored F32
    assert len(blocks) == len(mods)
    assert engine_mlx.experts_prefill_route(comp.model) == ("long" if experts_mlx.long_on() else "grouped")
    stock = _load(repo, snap, pack_dir, "stock")
    assert engine_mlx.experts_prefill_route(stock.model) is None


def test_the_compressed_arm_is_within_bf16_noise_of_the_reference_path_and_of_stock(family):
    mt, (repo, snap, pack_dir) = family
    rows = {arm: _rows(_load(repo, snap, pack_dir, arm)) for arm in ("fused", "reference", "stock")}
    # the reference path: the same router selection and the records' exact bits
    _near(rows["fused"], rows["reference"])
    # stock mlx-lm: its own router (bf16 renormalisation; nemotron_h's bf16 logits)
    _near(rows["fused"], rows["stock"])


def test_the_twin_paths_experts_are_the_fused_paths_bit_for_bit(family):
    """Each experts module of the twin path (the records decoded once by
    metal/twin_radix, the launches' RAW form) gives the fused path's bits on
    the same rows, at decode and at a grouped prompt."""
    from drinkme.serving import engine_mlx

    mt, (repo, snap, pack_dir) = family
    fused = engine_mlx.experts_modules(_load(repo, snap, pack_dir, "fused").model)
    twin = engine_mlx.experts_modules(_load(repo, snap, pack_dir, "twin").model)
    rng = np.random.default_rng(3)
    for f, t in zip(fused, twin):
        for T in (1, 6):
            x = mx.array(rng.standard_normal((T, f.H)).astype(np.float32)).astype(mx.bfloat16)
            ids = mx.array(np.stack([rng.choice(f.slots - f.shared, f.top_k, replace=False)
                                     for _ in range(T)]).astype(np.uint32))
            w = mx.array(rng.dirichlet(np.ones(f.top_k), size=T).astype(np.float32))
            w = w if mt == "nemotron_h" else w.astype(mx.bfloat16)  # the sigmoid router's fp32, or bf16
            g = mx.array(rng.standard_normal(T).astype(np.float32)).astype(mx.bfloat16) if f.shared else None
            a, b = f(x, ids, w, g), t(x, ids, w, g)
            mx.eval(a, b)
            assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16)))


def test_the_fit_charges_nemotron_hs_state_and_attention_kv(lightning):
    """kv_bytes_per_token counts the attention layers only and state_bytes
    every Mamba-2 layer's conv window (bf16) and SSM state (fp32)."""
    import json

    from drinkme.serving import engine_mlx

    _repo, snap, _pack_dir = lightning
    with open(os.path.join(snap, "config.json")) as f:
        cfg = json.load(f)
    s = LIGHTNING
    n_attn = sum(1 for k in s["LAYERS"] if k == "attention")
    n_mamba = sum(1 for k in s["LAYERS"] if k == "mamba")
    assert engine_mlx.kv_bytes_per_token(cfg) == 2 * n_attn * s["KV"] * s["HEAD_DIM"] * 2
    conv_dim = s["MAMBA_HEADS"] * s["MAMBA_HEAD_DIM"] + 2 * s["GROUPS"] * s["STATE"]
    per = (s["CONV"] - 1) * conv_dim * 2 + s["MAMBA_HEADS"] * s["MAMBA_HEAD_DIM"] * s["STATE"] * 4
    assert engine_mlx.state_bytes(cfg) == n_mamba * per


def test_nemotron_h_decodes_serially_under_every_proposer(lightning, qwen35, monkeypatch, capsys):
    """mtp_mlx.no_rewind (mtp.no_rewind's rule on this runtime): a verify
    rewinds GatedDeltaNet state only, so a tree with Mamba-2 mixers never
    builds a speculation target; its greedy request under DRINKME_SPEC=ngram
    is the serial loop's, token for token, and says why once."""
    from drinkme.serving import mtp_mlx
    from drinkme.serving.engine import SampleParams
    from drinkme.serving.template import Prompt

    from tests.test_serving_engine_mlx import run

    assert mtp_mlx.no_rewind(_load(*qwen35, "fused").model) is None
    eng = _load(*lightning, "fused")
    why = mtp_mlx.no_rewind(eng.model)
    assert why is not None and "Mamba-2" in why
    monkeypatch.setattr(eng, "_render", lambda req, upto=None: Prompt(list(IDS), False))
    params = SampleParams(temperature=0.0, max_tokens=12)
    monkeypatch.setenv("DRINKME_SPEC", "off")
    eng._spec_plan = None
    serial, _ = run(eng, params)

    def no_target(*_a, **_k):
        raise AssertionError("a speculation target was built over Mamba-2 mixers")

    monkeypatch.setattr(mtp_mlx, "MLXTarget", no_target)
    monkeypatch.setenv("DRINKME_SPEC", "ngram")
    eng._spec_plan = None
    spec, _ = run(eng, params)
    assert spec.completion_tokens == serial.completion_tokens >= 1
    assert spec.text == serial.text
    assert "decoding serially" in capsys.readouterr().err
