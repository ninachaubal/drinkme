"""The fused-experts layout an expert record relies on, pinned against
transformers on tiny CPU models of each MoE family. No weights, no
downloads.

An expert record stores a fused experts parameter [E, R, C] as one radix
tensor [E*R, C], with expert e at rows [e*R, (e+1)*R)
(bench/moe_expert_codec.py measures that layout on a real layer). The
record is right only while transformers keeps, in every family:

  - gate_up_proj [E, 2I, H] and down_proj [E, H, I] in nn.Linear
    orientation (out, in), contiguous, so [E*R, C] is a view of the
    parameter's own memory;
  - gate rows first: the experts forward computes
    act(x @ gate_up_proj[e, :I].T) * (x @ gate_up_proj[e, I:].T), then
    @ down_proj[e].T, under every implementation it dispatches to on the
    CPU (eager, grouped_mm, batched_mm);
  - the @use_experts_implementation flags that say so (has_gate,
    is_concatenated, not is_transposed, no bias), which is also how the
    experts module is found (by attribute, not class name);
  - the checkpoint -> parameter mapping. qwen3_moe's checkpoints store
    per-expert 2D tensors, fused on load as [gate_e ; up_e] in numeric
    expert order, so the records' row ranges map back to them
    (bench/moe_expert_codec.fuse and upstream_rows, held here against
    transformers' loader). qwen3_5_moe's and gemma4's checkpoints store the
    fused 3D tensors, loaded unchanged (no transpose, no reorder) under
    their on-disk names.

A transformers bump that changes any of these fails here, by family.
The toys use the classes the real checkpoints name (Qwen3MoeForCausalLM,
Qwen3_5MoeForConditionalGeneration, Gemma4ForConditionalGeneration).
"""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "bench")

# E >= 11 so numeric expert order ("2" < "10") differs from string order;
# H, I and 2I distinct so a transposed or half-swapped parameter cannot
# pass a shape check
E, H, I, K = 12, 24, 8, 2
FLAGS = {"has_gate": True, "has_bias": False, "is_transposed": False, "is_concatenated": True}


def _qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    return Qwen3MoeForCausalLM(Qwen3MoeConfig(
        vocab_size=32, hidden_size=H, intermediate_size=16, moe_intermediate_size=I,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        num_experts=E, num_experts_per_tok=K, norm_topk_prob=True))


def _qwen3_5_moe():
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    text = dict(vocab_size=32, hidden_size=H, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, moe_intermediate_size=I,
                shared_expert_intermediate_size=I, num_experts=E, num_experts_per_tok=K,
                layer_types=["full_attention"] * 2)
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=H,
                  patch_size=2, spatial_merge_size=1, temporal_patch_size=1)
    return Qwen3_5MoeForConditionalGeneration(Qwen3_5MoeConfig(text_config=text, vision_config=vision))


def _gemma4():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    text = dict(vocab_size=32, hidden_size=H, intermediate_size=48, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
                num_global_key_value_heads=1, layer_types=["sliding_attention", "full_attention"],
                sliding_window=16, hidden_size_per_layer_input=0, vocab_size_per_layer_input=32,
                attention_k_eq_v=True, enable_moe_block=True, num_experts=E, top_k_experts=K,
                moe_intermediate_size=I, tie_word_embeddings=True)
    vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                  num_key_value_heads=2, head_dim=8, patch_size=2)
    return Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=vision,
                                                       audio_config=None))


# family -> (toy builder, where each layer's experts module sits; the real
# checkpoints' tensor names are these paths + ".gate_up_proj" / ".down_proj")
FAMILIES = {
    "qwen3_moe": (_qwen3_moe, "model.layers.{}.mlp.experts"),
    "qwen3_5_moe": (_qwen3_5_moe, "model.language_model.layers.{}.mlp.experts"),
    "gemma4": (_gemma4, "model.language_model.layers.{}.experts"),
}
IMPLEMENTATIONS = ("eager", "grouped_mm", "batched_mm")


def _experts(model) -> dict:
    """The experts modules, found the way the swap will find them: by the
    decorator's attributes and the two fused parameters."""
    return {n: m for n, m in model.named_modules()
            if hasattr(m, "is_concatenated") and hasattr(m, "gate_up_proj") and hasattr(m, "down_proj")}


def _load_bench(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", os.path.join(BENCH, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def toys():
    torch.manual_seed(0)
    return {f: build().eval() for f, (build, _) in FAMILIES.items()}


@pytest.mark.parametrize("family", FAMILIES)
def test_experts_parameters_are_where_and_how_the_records_expect(toys, family):
    model, where = toys[family], FAMILIES[family][1]
    found = _experts(model)
    assert sorted(found) == sorted(where.format(L) for L in range(2)), family
    for name, ex in found.items():
        assert {k: getattr(ex, k) for k in FLAGS} == FLAGS, name
        assert tuple(ex.gate_up_proj.shape) == (E, 2 * I, H), name
        assert tuple(ex.down_proj.shape) == (E, H, I), name
        # the A1 record [E*R, C] is the parameter's own memory, row-major
        for p in (ex.gate_up_proj, ex.down_proj):
            assert p.is_contiguous(), name
            assert p.view(-1, p.shape[2]).data_ptr() == p.data_ptr(), name


@pytest.mark.parametrize("impl", IMPLEMENTATIONS)
@pytest.mark.parametrize("family", FAMILIES)
def test_experts_forward_reads_gate_rows_first(toys, family, impl):
    """Under each implementation, the forward equals the reference that
    takes gate_up_proj[e, :I] as the gate and [I:] as up, in (out, in)
    orientation, and is far from the reference with the halves swapped."""
    model = toys[family]
    model.set_experts_implementation(impl)
    name, ex = sorted(_experts(model).items())[0]
    assert ex.config._experts_implementation == impl, name
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        ex.gate_up_proj.copy_(torch.randn(ex.gate_up_proj.shape, generator=g))
        ex.down_proj.copy_(torch.randn(ex.down_proj.shape, generator=g))
    T = 5
    x = torch.randn(T, H, generator=g)
    idx = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    with torch.no_grad():
        out = ex(x, idx, w).double()
    W, D = ex.gate_up_proj.detach().double(), ex.down_proj.detach().double()

    def reference(gate, up):
        ref = torch.zeros(T, H, dtype=torch.float64)
        for t in range(T):
            for s in range(K):
                e = int(idx[t, s])
                h = ex.act_fn(x[t].double() @ W[e, gate].T) * (x[t].double() @ W[e, up].T)
                ref[t] += w[t, s].double() * (h @ D[e].T)
        return ref

    first, second = slice(0, I), slice(I, 2 * I)
    ref = reference(first, second)
    scale = ref.abs().max()
    assert (out - ref).abs().max() <= 1e-5 * scale, (family, impl)
    assert (out - reference(second, first)).abs().max() > 0.1 * scale, (family, impl)


def test_qwen3_moe_per_expert_checkpoint_fuses_gate_then_up(tmp_path):
    """bench/moe_expert_codec.fuse and upstream_rows against transformers'
    own loader: a per-expert qwen3_moe toy checkpoint (the on-disk names)
    loaded by from_pretrained, two layers of 12 experts."""
    mod = _load_bench("moe_expert_codec")
    got = mod.toy_layout_check(str(tmp_path), E=E, H=H, I=I)
    assert got["ok"], got
    assert [row["gate_up_proj"] for row in got["layers"]] == [[E, 2 * I, H]] * 2
    rows = mod.upstream_rows("p", E, I, H)
    assert rows["p.0.gate_proj.weight"] == ("gate_up", 0, I)
    assert rows["p.0.up_proj.weight"] == ("gate_up", I, 2 * I)
    assert rows[f"p.{E - 1}.down_proj.weight"] == ("down", (E - 1) * H, E * H)


@pytest.mark.parametrize("family", ("qwen3_5_moe", "gemma4"))
def test_fused_checkpoint_tensors_load_unchanged(tmp_path, family):
    """A toy checkpoint holding the fused 3D experts tensors under the real
    checkpoints' names loads into the parameters byte for byte: no
    converter transposes, reorders or renames them, so a record built from
    the checkpoint tensor is the parameter."""
    from safetensors.torch import save_file

    build, where = FAMILIES[family]
    torch.manual_seed(0)
    model = build().to(torch.bfloat16)
    sd = {n: p.contiguous().clone() for n, p in model.state_dict().items()}
    g = torch.Generator().manual_seed(2)
    keys = [f"{where.format(L)}.{p}" for L in range(2) for p in ("gate_up_proj", "down_proj")]
    for k in keys:
        sd[k] = torch.randn(sd[k].shape, generator=g).to(torch.bfloat16)
    save_file(sd, os.path.join(tmp_path, "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(tmp_path)
    loaded = type(model).from_pretrained(tmp_path, dtype=torch.bfloat16)
    params = dict(loaded.named_parameters())
    for k in keys:
        assert torch.equal(params[k].view(torch.int16), sd[k].view(torch.int16)), (family, k)
