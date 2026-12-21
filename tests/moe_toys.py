"""Toy checkpoints written straight to safetensors, for the pack and
loader tests of MoE packs (and the dense pack-bytes pin beside them).

Every weight is a deterministic bit pattern (tests/fixtures.py's
realistic_bf16_bits: magnitudes like trained weights, so a forward pass is
numerically sane), never a torch init, so the same call writes the same
bytes on any machine and torch version. config.json is written from a
plain dict for the same reason (no `transformers_version` in it).

  write_dense_toy        a one-layer Llama whose q/o/gate/up/down are
                         codec-eligible (1024 x 1024): the dense pack whose
                         bytes tests/test_dense_pack_bytes.py pins
  write_qwen3_moe_toy    a three-layer qwen3_moe (layers 0 and 2 sparse,
                         layer 1 a dense MLP via mlp_only_layers), its experts
                         stored either per expert in 2D, the way
                         Qwen/Qwen3-30B-A3B ships them and transformers'
                         save_pretrained writes them (layout="per_expert"),
                         or as the fused 3D parameters, the way
                         Qwen3.6-35B-A3B and gemma-4-26B-A4B ship theirs
                         (layout="fused"); optionally across several
                         shards with one layer's experts, and one expert's
                         gate/up/down, split between two of them (Qwen3-30B
                         has 14 such layers)

  write_qwen3_5_moe_toy  a qwen3_5_moe composite checkpoint (Qwen3.6-35B-A3B's
                         and Ornith-1.5-35B-A3B's layout): the text model under
                         model.language_model.* on the hybrid trunk (Gated
                         DeltaNet and full-attention layers), every layer a
                         sparse block with fused 3D experts, a shared expert
                         and its sigmoid gate; a vision tower under
                         model.visual.*; an MTP head under mtp.* with its own
                         fused experts (which drinkme does not serve: it
                         rides raw); optionally across three shards with one
                         layer's shared expert split between two of them

Each returns the fused parameters it wrote ({skeleton name: uint16 bits
[E, R, C]}), so a test can hold the loaded or packed experts against them.
"""

from __future__ import annotations

import json
import os

import numpy as np

from tests.fixtures import realistic_bf16_bits

BF16_ONE = 0x3F80

# the qwen3_moe toy's shape: H = 1024 so q/o and the dense layer's MLP pass
# the Linear min-dim rule and pack beside the expert records; E = 12 so the
# numeric expert order ("2" < "10") differs from the string order the
# per-expert names sort in; I, 2I and H all differ, so a transposed or
# half-swapped record cannot pass a shape check
MOE = dict(E=12, K=2, H=1024, I=32, DENSE_I=1024, V=64, LAYERS=3)


def _bf16_torch(bits: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(bits).view(np.int16)).view(torch.bfloat16)


def _write_shards(model_dir: str, tensors: dict, starts: tuple[str, ...] = ()) -> None:
    """`tensors` ({name: uint16 bits}) into model.safetensors, or, when
    `starts` names the keys that open a new shard (in sorted key order),
    into model-0000k-of-0000n.safetensors plus the index HF writes."""
    from safetensors.torch import save_file

    keys = sorted(tensors)
    groups, cur = [], []
    for k in keys:
        if k in starts and cur:
            groups.append(cur)
            cur = []
        cur.append(k)
    groups.append(cur)
    if len(groups) == 1:
        save_file({k: _bf16_torch(tensors[k]) for k in keys},
                  os.path.join(model_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    n = len(groups)
    weight_map, total = {}, 0
    for i, g in enumerate(groups):
        fn = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        save_file({k: _bf16_torch(tensors[k]) for k in g}, os.path.join(model_dir, fn),
                  metadata={"format": "pt"})
        for k in g:
            weight_map[k] = fn
            total += 2 * tensors[k].size
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2,
                  sort_keys=True)


def _write_config(model_dir: str, cfg: dict) -> None:
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)


def write_dense_toy(model_dir: str, seed: int = 0) -> None:
    """A one-layer LlamaForCausalLM, untied, H = I = 1024: q/o/gate/up/down
    pack (1024 x 1024), k/v (512 x 1024), the norms, the embedding and the
    64-row head ride raw."""
    H, V, heads, kv, hd = 1024, 64, 4, 2, 256
    _write_config(model_dir, {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "vocab_size": V, "hidden_size": H, "intermediate_size": H, "num_hidden_layers": 1,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd,
        "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 1,
        "attention_bias": False, "mlp_bias": False, "dtype": "bfloat16"})
    shapes = {
        "model.embed_tokens.weight": (V, H), "lm_head.weight": (V, H),
        "model.norm.weight": (H,),
        "model.layers.0.input_layernorm.weight": (H,),
        "model.layers.0.post_attention_layernorm.weight": (H,),
        "model.layers.0.self_attn.q_proj.weight": (heads * hd, H),
        "model.layers.0.self_attn.k_proj.weight": (kv * hd, H),
        "model.layers.0.self_attn.v_proj.weight": (kv * hd, H),
        "model.layers.0.self_attn.o_proj.weight": (H, heads * hd),
        "model.layers.0.mlp.gate_proj.weight": (H, H),
        "model.layers.0.mlp.up_proj.weight": (H, H),
        "model.layers.0.mlp.down_proj.weight": (H, H),
    }
    tensors = {}
    for i, (name, shape) in enumerate(sorted(shapes.items())):
        if len(shape) == 1:
            tensors[name] = np.full(shape, BF16_ONE, dtype=np.uint16)
        else:
            tensors[name] = realistic_bf16_bits(*shape, seed=seed * 1000 + i).astype(np.uint16)
    _write_shards(model_dir, tensors)


def qwen3_moe_config(E: int = MOE["E"], K: int = MOE["K"], H: int = MOE["H"], I: int = MOE["I"],
                     dense_i: int = MOE["DENSE_I"], V: int = MOE["V"], layers: int = MOE["LAYERS"],
                     mlp_only_layers=(1,)) -> dict:
    heads, kv, hd = 8, 2, H // 8
    return {
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "vocab_size": V, "hidden_size": H, "intermediate_size": dense_i,
        "moe_intermediate_size": I, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd,
        "num_experts": E, "num_experts_per_tok": K, "norm_topk_prob": True,
        "decoder_sparse_step": 1, "mlp_only_layers": list(mlp_only_layers),
        "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2,
        "attention_bias": False, "use_sliding_window": False, "dtype": "bfloat16",
        # transformers 5.19 Qwen3MoeConfig's default, spelled out as a hub
        # checkpoint spells it: mlx-lm's qwen3_moe ModelArgs has no default
        "rope_theta": 10000.0}


def expert_prefix(layer: int) -> str:
    return f"model.layers.{layer}.mlp.experts"


def write_qwen3_moe_toy(model_dir: str, layout: str = "per_expert", seed: int = 0,
                        sharded: bool = False, **shape) -> dict:
    """A qwen3_moe checkpoint at `model_dir` (see the module docstring);
    `shape` overrides qwen3_moe_config's keywords. Returns {fused parameter
    skeleton name: uint16 bits [E, R, C]} for every experts parameter.

    sharded=True writes three shards: the first ends inside layer 0's
    experts, between expert 5's gate_proj and its up_proj (per-expert
    layout) or between down_proj and gate_up_proj (fused; down_proj sorts
    first), and the second ends inside layer 2's experts the same way."""
    if layout not in ("per_expert", "fused"):
        raise ValueError(f"layout {layout!r}: per_expert | fused")
    cfg = qwen3_moe_config(**shape)
    _write_config(model_dir, cfg)
    E, H, I = cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"]
    V, Di = cfg["vocab_size"], cfg["intermediate_size"]
    heads, kv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    rng_i = iter(range(10**6))

    def bits(r, c):
        return realistic_bf16_bits(r, c, seed=seed * 100003 + next(rng_i)).astype(np.uint16)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": bits(V, H), "lm_head.weight": bits(V, H),
        "model.norm.weight": np.full((H,), BF16_ONE, dtype=np.uint16)}
    fused: dict[str, np.ndarray] = {}
    for L in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{L}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            tensors[f"{p}.{norm}.weight"] = np.full((H,), BF16_ONE, dtype=np.uint16)
        for norm in ("q_norm", "k_norm"):
            tensors[f"{p}.self_attn.{norm}.weight"] = np.full((hd,), BF16_ONE, dtype=np.uint16)
        tensors[f"{p}.self_attn.q_proj.weight"] = bits(heads * hd, H)
        tensors[f"{p}.self_attn.k_proj.weight"] = bits(kv * hd, H)
        tensors[f"{p}.self_attn.v_proj.weight"] = bits(kv * hd, H)
        tensors[f"{p}.self_attn.o_proj.weight"] = bits(H, heads * hd)
        if L in cfg["mlp_only_layers"]:
            tensors[f"{p}.mlp.gate_proj.weight"] = bits(Di, H)
            tensors[f"{p}.mlp.up_proj.weight"] = bits(Di, H)
            tensors[f"{p}.mlp.down_proj.weight"] = bits(H, Di)
            continue
        tensors[f"{p}.mlp.gate.weight"] = bits(E, H)  # the router, [E, H]
        gu = bits(E * 2 * I, H).reshape(E, 2 * I, H)
        dn = bits(E * H, I).reshape(E, H, I)
        ex = expert_prefix(L)
        fused[f"{ex}.gate_up_proj"], fused[f"{ex}.down_proj"] = gu, dn
        if layout == "fused":
            tensors[f"{ex}.gate_up_proj"], tensors[f"{ex}.down_proj"] = gu, dn
            continue
        for e in range(E):
            tensors[f"{ex}.{e}.gate_proj.weight"] = gu[e, :I]
            tensors[f"{ex}.{e}.up_proj.weight"] = gu[e, I:]
            tensors[f"{ex}.{e}.down_proj.weight"] = dn[e]
    starts: tuple[str, ...] = ()
    if sharded:
        sparse = [L for L in range(cfg["num_hidden_layers"]) if L not in cfg["mlp_only_layers"]]
        first, last = sparse[0], sparse[-1]
        if layout == "per_expert":
            starts = (f"{expert_prefix(first)}.5.up_proj.weight",
                      f"{expert_prefix(last)}.5.up_proj.weight")
        else:
            starts = (f"{expert_prefix(first)}.gate_up_proj", f"{expert_prefix(last)}.gate_up_proj")
    _write_shards(model_dir, tensors, starts)
    return fused


# the qwen3_5_moe toy's shape. H = 1024 so the trunk's big projections
# (DeltaNet in_proj_qkv / in_proj_z / out_proj, attention q / o) pack beside
# the records while k / v, in_proj_a / in_proj_b, the router and the shared
# expert's gate ride raw, as on the real model; E = 12 for the numeric-order
# trap; I = SHARED_I (the real models' 512 = 512) so the shared expert can
# ride as a record's last expert; three layers, two of them DeltaNet.
# head_dim 256 x partial rotary 0.25 = 64 rotary dims, 32 frequencies =
# mrope_section's 11 + 11 + 10, the real models' rope
MOE35 = dict(E=12, K=2, H=1024, I=32, SHARED_I=32, V=64, LAYERS=3)
MOE35_LAYER_TYPES = ("linear_attention", "full_attention", "linear_attention")


def qwen3_5_moe_config(E: int = MOE35["E"], K: int = MOE35["K"], H: int = MOE35["H"],
                       I: int = MOE35["I"], shared_i: int = MOE35["SHARED_I"],
                       V: int = MOE35["V"], layer_types=MOE35_LAYER_TYPES,
                       vision: bool = True) -> dict:
    """config.json of a qwen3_5_moe composite (Qwen3_5MoeForConditionalGeneration),
    the real models' keys at toy sizes. The image/video ids sit inside the
    toy vocabulary."""
    text = {
        "model_type": "qwen3_5_moe_text", "vocab_size": V, "hidden_size": H,
        "num_hidden_layers": len(layer_types), "layer_types": list(layer_types),
        "full_attention_interval": 2,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 256,
        "attn_output_gate": True, "attention_bias": False,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 2,
        "linear_num_value_heads": 8, "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "num_experts": E, "num_experts_per_tok": K, "moe_intermediate_size": I,
        "shared_expert_intermediate_size": shared_i, "router_aux_loss_coef": 0.001,
        "output_router_logits": False,
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                            "rope_type": "default"},
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2, "dtype": "bfloat16"}
    cfg = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
           "text_config": text, "tie_word_embeddings": False,
           "image_token_id": V - 4, "video_token_id": V - 3, "vision_start_token_id": V - 2,
           "vision_end_token_id": V - 1}
    if vision:
        cfg["vision_config"] = {
            "model_type": "qwen3_5_moe", "depth": 1, "hidden_size": 64, "intermediate_size": 128,
            "num_heads": 2, "out_hidden_size": H, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "in_channels": 3, "num_position_embeddings": 64,
            "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []}
    return cfg


def expert_prefix_35(layer: int) -> str:
    """Where a qwen3_5_moe checkpoint keeps layer `layer`'s experts (its
    served tree names them model.layers.L.mlp.experts: arms._TEXT_WRAP)."""
    return f"model.language_model.layers.{layer}.mlp.experts"


def _qwen3_5_moe_names(cfg: dict) -> dict[str, tuple[int, ...]]:
    """{checkpoint name: shape} of everything but the MTP head, off
    transformers' own composite class built on the meta device (the names a
    real checkpoint of the family carries, model.language_model.* and
    model.visual.*, lm_head at the root)."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    conf = AutoConfig.for_model(**{k: v for k, v in cfg.items() if k != "architectures"})
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(conf)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def _mtp_names(cfg: dict, trunk: dict[str, tuple[int, ...]],
               layout: str = "fused") -> dict[str, tuple[int, ...]]:
    """The MTP head's tensors as the real checkpoints name them: fc over
    [embedding; hidden], its two pre-norms and final norm, and one
    full-attention decoder layer (the trunk's full-attention layer's
    tensors, MoE block included, under mtp.layers.0). `layout` "fused" keeps
    the experts as the trunk's two 3D tensors (Qwen3.6-35B-A3B's head);
    "per_expert" stores them as Ornith-1.5-35B-A3B's head does, one 2D
    tensor per expert and part (mtp.layers.0.mlp.experts.{e}.gate_proj /
    up_proj [I, H], down_proj [H, I])."""
    H = cfg["text_config"]["hidden_size"]
    full = cfg["text_config"]["layer_types"].index("full_attention")
    src = f"model.language_model.layers.{full}."
    out = {"mtp.fc.weight": (H, 2 * H), "mtp.pre_fc_norm_embedding.weight": (H,),
           "mtp.pre_fc_norm_hidden.weight": (H,), "mtp.norm.weight": (H,)}
    for k, shape in trunk.items():
        if k.startswith(src):
            out["mtp.layers.0." + k[len(src):]] = shape
    if layout == "per_expert":
        E, I2, _ = out.pop("mtp.layers.0.mlp.experts.gate_up_proj")
        out.pop("mtp.layers.0.mlp.experts.down_proj")
        I = I2 // 2
        for e in range(E):
            for part, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                out[f"mtp.layers.0.mlp.experts.{e}.{part}.weight"] = shape
    elif layout != "fused":
        raise ValueError(f"mtp layout {layout!r}: fused or per_expert")
    return out


def mtp_fused_bits(tensors: dict, E: int) -> dict[str, np.ndarray]:
    """The head's fused experts parameters (gate_up_proj [E, 2I, H] as
    [gate; up] per expert, down_proj [E, H, I]) off the toy's written
    tensors, whichever layout wrote them."""
    pre = "mtp.layers.0.mlp.experts"
    if f"{pre}.gate_up_proj" in tensors:
        return {p: tensors[f"{pre}.{p}"] for p in ("gate_up_proj", "down_proj")}
    gu = np.stack([np.concatenate([tensors[f"{pre}.{e}.gate_proj.weight"],
                                   tensors[f"{pre}.{e}.up_proj.weight"]], 0) for e in range(E)])
    dn = np.stack([tensors[f"{pre}.{e}.down_proj.weight"] for e in range(E)])
    return {"gate_up_proj": gu, "down_proj": dn}


def _toy_bits_35(name: str, shape: tuple[int, ...], seed: int) -> np.ndarray:
    """A deterministic value for one qwen3_5_moe tensor: the zero-centred
    RMSNorms (1 + w) at zero and the gated / vision norms' weights at one
    (each a unit norm), the rest realistic_bf16_bits."""
    if len(shape) == 1:
        leaf = name.rpartition(".")[2]
        if name.endswith("linear_attn.norm.weight") or (".visual." in name and "norm" in name
                                                         and leaf == "weight"):
            return np.full(shape, BF16_ONE, dtype=np.uint16)
        if ".visual." in name and "norm" in name:
            return np.zeros(shape, dtype=np.uint16)  # a LayerNorm's bias
        if "norm" in name:
            return np.zeros(shape, dtype=np.uint16)  # Qwen3_5MoeRMSNorm: x * (1 + w)
    n = int(np.prod(shape))
    cols = shape[-1] if len(shape) > 1 else n
    return realistic_bf16_bits(n // cols, cols, seed=seed).astype(np.uint16).reshape(shape)


def write_qwen3_5_moe_toy(model_dir: str, seed: int = 0, sharded: bool = False,
                          mtp: bool = True, mtp_layout: str = "fused", **shape) -> dict:
    """A qwen3_5_moe composite checkpoint at `model_dir` (see the module
    docstring); `shape` overrides qwen3_5_moe_config's keywords. Returns
    {fused parameter skeleton name (model.layers.L.mlp.experts.<param>):
    uint16 bits [E, R, C]} for every trunk experts parameter, and under
    "<layer>.mlp.shared_expert.<linear>" the shared expert's three weights.

    sharded=True writes three shards: the second opens at layer 1's shared
    expert's gate_proj (its down_proj, and the layer's fused experts, stay
    in the first), the third at layer 2's experts' gate_up_proj (its
    down_proj, which sorts first, stays in the second).

    With `mtp`, the head's tensors are written in `mtp_layout` (_mtp_names:
    "fused", Qwen3.6-35B-A3B's, or "per_expert", Ornith-1.5-35B-A3B's), and
    the returned dict carries the head's under "mtp.<head path>": its fused
    experts parameters (mtp_fused_bits) and its shared expert's weights."""
    cfg = qwen3_5_moe_config(**shape)
    _write_config(model_dir, cfg)
    names = _qwen3_5_moe_names(cfg)
    if mtp:
        names.update(_mtp_names(cfg, names, mtp_layout))
    tensors = {name: _toy_bits_35(name, names[name], seed * 100003 + i)
               for i, name in enumerate(sorted(names))}
    out: dict[str, np.ndarray] = {}
    for L in range(cfg["text_config"]["num_hidden_layers"]):
        for p in ("gate_up_proj", "down_proj"):
            out[f"model.layers.{L}.mlp.experts.{p}"] = tensors[f"{expert_prefix_35(L)}.{p}"]
        for lin in ("gate_proj", "up_proj", "down_proj"):
            out[f"model.layers.{L}.mlp.shared_expert.{lin}"] = \
                tensors[f"model.language_model.layers.{L}.mlp.shared_expert.{lin}.weight"]
    if mtp:
        for p, bits in mtp_fused_bits(tensors, cfg["text_config"]["num_experts"]).items():
            out[f"mtp.layers.0.mlp.experts.{p}"] = bits
        for lin in ("gate_proj", "up_proj", "down_proj"):
            out[f"mtp.layers.0.mlp.shared_expert.{lin}"] = \
                tensors[f"mtp.layers.0.mlp.shared_expert.{lin}.weight"]
    starts: tuple[str, ...] = ()
    if sharded:
        starts = ("model.language_model.layers.1.mlp.shared_expert.gate_proj.weight",
                  f"{expert_prefix_35(2)}.gate_up_proj")
    _write_shards(model_dir, tensors, starts)
    return out
