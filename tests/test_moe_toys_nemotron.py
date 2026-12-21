"""tests/moe_toys_nemotron.py's toys on the CPU, through transformers' own
nemotron_h classes (no drinkme code path yet: the pack and serve plumbing
that will consume them comes after).

  Lightning-shaped  from_pretrained loads the toy (three shards, one layer's
                    experts and one expert's up/down split across them):
                    the fused non-gated experts equal the per-expert bits
                    stacked in numeric order; every other text tensor
                    arrives unchanged under model.; the mtp.* head is
                    dropped; the router bias stays F32, bit for bit, where
                    bf16 would collapse it to one value. The experts forward
                    (eager, grouped_mm, batched_mm) is relu2 between up and
                    down of the routed experts, weighted. A forward runs;
                    prefill and decode agree once the dt clamp is off, and
                    part where it binds (native prefill clamps, decode does
                    not).
  Bolt-shaped       the native puzzle build (per-layer configs from
                    block_configs) matches the checkpoint tensor for tensor
                    (only the vision stub left over), at each layer's (E, I)
                    and the latent width; a forward runs, prefill == decode
                    with the clamp off. transformers alone cannot build it:
                    AutoConfig either refuses the config or builds no MoE
                    layer at its block_configs shape, and the stale globals
                    override any per-layer count they are passed beside.
  Both              the same call writes the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.moe_toys_nemotron import (BOLT, LIGHTNING, build_bolt_native, read_config,  # noqa: E402
                                     write_bolt_toy, write_lightning_toy)

INF = float("inf")


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).numpy().view(np.uint16)


def _checkpoint(model_dir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), "pt") as f:
                for n in f.keys():
                    out[n] = (fn, f.get_tensor(n))
    return out


def _mixers(model):
    return [layer.mixer for layer in model.model.layers if layer.block_type == "linear_attention"]


def _prefill_vs_decode(model, ids, T0: int) -> float:
    """max |logit| difference between one forward over `ids` and a prefill of
    T0 tokens followed by one-token steps over the cache."""
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].float()
        o = model(ids[:, :T0], use_cache=True)
        pk, inc = o.past_key_values, [o.logits[0, -1].float()]
        for t in range(T0, ids.shape[1] - 1):
            o = model(ids[:, t:t + 1], past_key_values=pk, use_cache=True)
            pk = o.past_key_values
            inc.append(o.logits[0, -1].float())
    return float((torch.stack(inc) - full[T0 - 1:ids.shape[1] - 1]).abs().max())


@pytest.fixture(scope="module")
def lightning_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("nemotron-lightning"))
    return d, write_lightning_toy(d, sharded=True)


@pytest.fixture(scope="module")
def bolt_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("nemotron-bolt"))
    return d, write_bolt_toy(d, sharded=True)


# ------------------------------------------------------------ Lightning --

def test_lightning_toy_loads_through_transformers(lightning_dir):
    from transformers import NemotronHForCausalLM

    d, fused = lightning_dir
    ck = _checkpoint(d)
    shards = sorted({fn for fn, _ in ck.values()})
    assert len(shards) == 3
    ex = "backbone.layers.1.mixer.experts"
    assert {ck[f"{ex}.{e}.up_proj.weight"][0] for e in range(LIGHTNING["E"])} == set(shards[:2])
    assert ck[f"{ex}.7.down_proj.weight"][0] != ck[f"{ex}.7.up_proj.weight"][0]
    assert any(n.startswith("mtp.") for n in ck)

    model = NemotronHForCausalLM.from_pretrained(d, dtype=torch.bfloat16)
    E, I, H = LIGHTNING["E"], LIGHTNING["I"], LIGHTNING["H"]
    moe = [L for L, k in enumerate(LIGHTNING["LAYERS"]) if k == "moe"]
    assert sorted(fused) == sorted(f"model.layers.{L}.mixer.experts.{p}" for L in moe
                                   for p in ("up_proj", "down_proj"))
    sd = model.state_dict()
    for name, bits in fused.items():
        assert list(sd[name].shape) == ([E, I, H] if name.endswith("up_proj") else [E, H, I])
        assert np.array_equal(_bits(sd[name]), bits), name
    for L in moe:
        experts = model.model.layers[L].mixer.experts
        assert (experts.has_gate, experts.has_bias, experts.is_transposed) == (False, False, False)
    # every other text tensor unchanged, renamed backbone. -> model; the
    # router weight bf16 on disk and widened exactly to float32 by
    # from_pretrained (transformers 5.26's _keep_in_fp32_modules_strict
    # lists "gate.weight" beside the bias)
    for n, (_, t) in ck.items():
        if n.startswith("mtp.") or ".mixer.experts." in n:
            continue
        k = "model." + n[len("backbone."):] if n.startswith("backbone.") else n
        if n.endswith(".mixer.gate.weight"):
            assert t.dtype == torch.bfloat16 and sd[k].dtype == torch.float32, n
            assert torch.equal(sd[k], t.float()), n
            continue
        assert sd[k].dtype == t.dtype, n
        assert torch.equal(sd[k].view(torch.uint8) if t.dtype != torch.float32 else sd[k],
                           t.view(torch.uint8) if t.dtype != torch.float32 else t), n
    assert not any(k.startswith("mtp.") for k in sd)
    # the router bias: F32 on disk, F32 after from_pretrained(dtype=bf16)
    # (_keep_in_fp32_modules_strict); bf16 would leave one value of twelve
    for L in moe:
        b = model.model.layers[L].mixer.gate.e_score_correction_bias
        disk = ck[f"backbone.layers.{L}.mixer.gate.e_score_correction_bias"][1]
        assert disk.dtype == torch.float32 and b.dtype == torch.float32
        assert torch.equal(b, disk)
        assert disk.unique().numel() == E
        assert disk.to(torch.bfloat16).unique().numel() == 1


def test_lightning_toy_experts_are_nonGated_relu2(lightning_dir):
    from transformers import NemotronHForCausalLM

    d, fused = lightning_dir
    model = NemotronHForCausalLM.from_pretrained(d, dtype=torch.float32)
    experts = model.model.layers[1].mixer.experts
    up = torch.from_numpy(fused["model.layers.1.mixer.experts.up_proj"].view(np.int16)).view(torch.bfloat16).float()
    down = torch.from_numpy(fused["model.layers.1.mixer.experts.down_proj"].view(np.int16)).view(torch.bfloat16).float()
    g = torch.Generator().manual_seed(0)
    T, K, H = 7, LIGHTNING["K"], LIGHTNING["H"]
    x = torch.randn(T, H, generator=g)
    idx = torch.stack([torch.randperm(LIGHTNING["E"], generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    ref = torch.zeros(T, H)
    for t in range(T):
        for j in range(K):
            e = int(idx[t, j])
            ref[t] += w[t, j] * (down[e] @ torch.relu(up[e] @ x[t]) ** 2)
    for impl in ("eager", "grouped_mm", "batched_mm"):
        model.set_experts_implementation(impl)
        with torch.no_grad():
            out = experts(x, idx, w)
        err = float((out - ref).norm() / ref.norm())
        assert err < 1e-5, (impl, err)


def test_lightning_toy_forward_and_the_dt_clamp(lightning_dir):
    from transformers import NemotronHForCausalLM

    d, _ = lightning_dir
    ids = torch.tensor([[(7 * i + 3) % LIGHTNING["V"] for i in range(40)]])
    bf = NemotronHForCausalLM.from_pretrained(d, dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.isfinite(bf(ids).logits).all()
    model = NemotronHForCausalLM.from_pretrained(d, dtype=torch.float32)
    # the toy's low-dt_bias heads sit under time_step_min, as on the real models
    mix = _mixers(model)[0]
    assert (torch.nn.functional.softplus(mix.dt_bias.float()) < model.config.time_step_min).any()
    # transformers 5.26's mixer takes config.time_step_limit, (0, inf) here as
    # on the Nemotron 3.5 checkpoints (the CUDA kernels' and Megatron's
    # limit); 5.19's took (time_step_min, inf), which only the prefill scan
    # applies
    assert all(m.time_step_limit == tuple(model.config.time_step_limit) == (0.0, INF)
               for m in _mixers(model))
    unclamped = _prefill_vs_decode(model, ids, T0=24)
    for m in _mixers(model):
        m.time_step_limit = (model.config.time_step_min, INF)   # 5.19's: prefill clamps, decode does not
    clamped = _prefill_vs_decode(model, ids, T0=24)
    # fp32: the scan and the recurrence agree to ~1e-6 unclamped; the clamp parts
    # them by two orders of magnitude more (the real Lightning layer 0: 22% of its output)
    assert unclamped < 1e-4, unclamped
    assert clamped > 50 * unclamped, (clamped, unclamped)


# ----------------------------------------------------------------- Bolt --

def test_bolt_toy_native_puzzle_build(bolt_dir):
    d, fused = bolt_dir
    ck = _checkpoint(d)
    shards = sorted({fn for fn, _ in ck.values()})
    assert len(shards) == 3
    pre = "language_model.backbone.layers.1.mixer"
    E1 = BOLT["BLOCKS"][1]["n_routed_experts"]
    assert {ck[f"{pre}.experts.{e}.up_proj.weight"][0] for e in range(E1)} == {shards[0]}
    assert {ck[f"{pre}.experts.{e}.down_proj.weight"][0] for e in range(E1)} == {shards[1]}
    assert ck[f"{pre}.gate.e_score_correction_bias"][0] == shards[1]

    model, skipped = build_bolt_native(d)
    assert skipped == {n for n in ck if n.startswith(("vision_model.", "mlp1."))} and skipped
    sd = model.state_dict()
    text = {n for n in ck if n.startswith("language_model.")}
    per_expert = {n for n in text if ".mixer.experts." in n}
    assert len(sd) == len(text - per_expert) + len(fused)
    H, LAT = BOLT["H"], BOLT["LATENT"]
    for L, b in enumerate(BOLT["BLOCKS"]):
        layer = model.model.layers[L]
        if b["block_type"] != "moe":
            continue
        E, I, k = b["n_routed_experts"], b["moe_intermediate_size"], b["num_experts_per_tok"]
        mixer = layer.mixer
        assert list(mixer.experts.up_proj.shape) == [E, I, LAT]
        assert list(mixer.experts.down_proj.shape) == [E, LAT, I]
        assert (mixer.gate.num_experts, mixer.gate.top_k) == (E, k)
        assert list(mixer.fc1_latent_proj.weight.shape) == [LAT, H]
        assert list(mixer.fc2_latent_proj.weight.shape) == [H, LAT]
        assert mixer.gate.routed_scaling_factor == 5.0
        for p in ("up_proj", "down_proj"):
            assert np.array_equal(_bits(getattr(mixer.experts, p)), fused[f"model.layers.{L}.mixer.experts.{p}"])
        bias = mixer.gate.e_score_correction_bias
        assert bias.dtype == torch.float32
        assert torch.equal(bias, ck[f"language_model.backbone.layers.{L}.mixer.gate.e_score_correction_bias"][1])
        assert bias.to(torch.bfloat16).unique().numel() < bias.unique().numel() == E
    # the 5 layers' (E, I) are not all one shape: the heterogeneity is real
    assert len({tuple(model.model.layers[L].mixer.experts.up_proj.shape)
                for L, b in enumerate(BOLT["BLOCKS"]) if b["block_type"] == "moe"}) > 1

    # a forward on the CPU; prefill == decode once the clamp is off
    model = model.float()
    ids = torch.tensor([[(5 * i + 1) % BOLT["V"] for i in range(40)]])
    with torch.no_grad():
        assert torch.isfinite(model(ids).logits).all()
    for m in _mixers(model):
        m.time_step_limit = (0.0, INF)
    assert _prefill_vs_decode(model, ids, T0=24) < 1e-4


def test_bolt_toy_transformers_alone_cannot_build_it(bolt_dir):
    from transformers import AutoConfig, NemotronHConfig, NemotronHForCausalLM

    d, _ = bolt_dir
    want = {L: (b["n_routed_experts"], b["moe_intermediate_size"])
            for L, b in enumerate(BOLT["BLOCKS"]) if b["block_type"] == "moe"}
    try:
        cfg = AutoConfig.from_pretrained(d)
    except (ValueError, KeyError):
        cfg = None                       # transformers >= 5.20: an unregistered subconfig type
    if cfg is not None:                  # 5.19: llm_config -> NemotronHConfig, block_configs ignored
        with torch.device("meta"):
            m = NemotronHForCausalLM(cfg.text_config)
        got = {L: tuple(m.model.layers[L].mixer.experts.up_proj.shape[:2]) for L in want}
        assert all(got[L] != want[L] for L in want), got
    # the stale globals beat a per-layer count passed beside them (the builder drops them)
    llm = read_config(d)["llm_config"]
    keep = {k: v for k, v in llm.items() if k not in ("block_configs", "blockwise_members", "mtp_block_configs",
                                                      "architectures", "auto_map", "model_type")}
    layer = dict(keep, **{k: v for k, v in BOLT["BLOCKS"][1].items() if k != "block_type"})
    assert NemotronHConfig(**layer).n_routed_experts == BOLT["STALE_EXPERTS"]


# ----------------------------------------------------------------- both --

@pytest.mark.parametrize("write", [write_lightning_toy, write_bolt_toy])
def test_toys_write_the_same_bytes(tmp_path, write):
    def digest(d):
        h = hashlib.sha256()
        for fn in sorted(os.listdir(d)):
            with open(os.path.join(d, fn), "rb") as f:
                h.update(fn.encode() + f.read())
        return h.hexdigest()

    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    write(a, sharded=True)
    write(b, sharded=True)
    assert digest(a) == digest(b)
    with open(os.path.join(a, "config.json")) as f:
        assert "transformers_version" not in json.load(f)
