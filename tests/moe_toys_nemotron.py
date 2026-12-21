"""Toy nemotron_h checkpoints written straight to safetensors, for the
pack, loader and serve tests of the Nemotron 3.5 MoE family (Lightning-
30B-A3B, Bolt-74B-A9B): the shapes and the on-disk quirks of the real
checkpoints, at a size the CPU suite can afford.

Every weight is a deterministic bit pattern (nemotron_bits: the exponent
band of real trained tensors, so a forward pass through Mamba2's exp and
softplus and the experts' relu2 is numerically sane), never a torch init,
so the same call writes the same bytes on any machine and torch version.
config.json is written from a plain dict for the same reason (no
`transformers_version` in it).

  write_lightning_toy   model_type nemotron_h, Lightning-shaped: Mamba2,
                        MoE and attention layers; per-expert non-gated
                        relu2 experts stored 2D under
                        backbone.layers.L.mixer.experts.e.{up,down}_proj;
                        a shared expert; the router's
                        e_score_correction_bias in F32, offset near 40.7
                        with a 0.07 spread as on Lightning, so bf16
                        rounding collapses it to one value; H = 1344, so
                        most packed rows end in a partial block, as on
                        Lightning (2688); an mtp.* head that transformers
                        drops on load; optionally three shards, with one
                        layer's experts across the first two and one
                        expert's up_proj apart from its down_proj
  write_bolt_toy        model_type nemotron_h_omni wrapping a
                        nemotron_h_puzzle llm_config, Bolt-shaped:
                        block_configs gives each MoE layer its own
                        (E, I); the latent projections, so the experts
                        run at moe_latent_size (1024) under H = 2048; the
                        stale globals num_experts / num_local_experts that
                        transformers' attribute_map would send to every
                        layer; text tensors under language_model.backbone.
                        and language_model.lm_head, a stub vision_model. /
                        mlp1. tower beside them; optionally three shards,
                        a layer's up_proj experts in one file and its
                        down_proj experts in the next, as every Bolt layer
                        is split
  build_bolt_native     Bolt's text model from transformers' native
                        nemotron_h classes, one NemotronHConfig per MoE
                        layer from block_configs (what NVIDIA's
                        nemotron_h_puzzle remote code does, without it):
                        the reference a drinkme builder is held against

Both toys have Mamba heads whose dt_bias puts softplus(dt + dt_bias) under
time_step_min, so transformers' native prefill (which clamps there) and
its decode update (which does not) disagree on them, as they do on the
real models.

Each writer returns the fused parameters it wrote ({transformers' name:
uint16 bits [E, R, C]}), so a test can hold the loaded or packed experts
against them.
"""

from __future__ import annotations

import json
import os

import numpy as np

BF16_ONE = 0x3F80

# Lightning-shaped. H = 1344 (half of Lightning's 2688) keeps most rows ragged against
# the 1024-weight block while q/o, in_proj/out_proj and the shared expert still pass
# the Linear min-dim rule; E = 12 so numeric expert order ("2" < "10") differs from
# the order the per-expert names sort in; I, H and the shared width all differ.
LIGHTNING = dict(V=64, H=1344, E=12, K=3, I=48, SHARED_I=2048, HEADS=8, KV=2, HEAD_DIM=128,
                 MAMBA_HEADS=16, MAMBA_HEAD_DIM=64, GROUPS=2, STATE=16, CONV=4, CHUNK=16,
                 LAYERS=("mamba", "moe", "attention", "mamba", "moe"), MTP=True)

# Bolt-shaped. The experts take moe_latent_size inputs (Bolt: 1024 under H = 4096);
# per-layer (E, I) as block_configs gives them; num_experts_per_tok per layer too, all
# equal, as on Bolt. The stale global experts count (Bolt: 512) differs from every layer's.
BOLT = dict(V=64, H=2048, LATENT=1024, SHARED_I=1024, HEADS=8, KV=2, HEAD_DIM=128,
            MAMBA_HEADS=16, MAMBA_HEAD_DIM=64, GROUPS=2, STATE=16, CONV=4, CHUNK=16,
            BLOCKS=({"block_type": "mamba"},
                    {"block_type": "moe", "n_routed_experts": 12, "moe_intermediate_size": 32,
                     "num_experts_per_tok": 3},
                    {"block_type": "mamba"},
                    {"block_type": "attention"},
                    {"block_type": "moe", "n_routed_experts": 16, "moe_intermediate_size": 48,
                     "num_experts_per_tok": 3}),
            STALE_EXPERTS=64)

# the routers' F32 correction bias: an offset and a spread like the real checkpoints'
# (Lightning layer 1: 40.64..40.71; Bolt layer 1: 4.47..4.55), never bf16-representable
ROUTER_BIAS = {"lightning": (40.64, 0.07), "bolt": (4.47, 0.08)}


def nemotron_bits(r: int, c: int, seed: int, lo: int = 116, hi: int = 123) -> np.ndarray:
    """uint16 bf16 bit patterns [r, c]: a random sign and mantissa, the exponent
    field uniform over [lo, hi). The default band is the seven exponents around
    2**-7 that hold ~97% of a real Nemotron weight tensor (rms ~0.02), so the
    codec sees real-looking statistics and the forward stays in range."""
    rng = np.random.default_rng(seed)
    sign = rng.integers(0, 2, (r, c), dtype=np.uint16)
    exp = rng.integers(lo, hi, (r, c), dtype=np.uint16)
    mant = rng.integers(0, 128, (r, c), dtype=np.uint16)
    return (sign << 15) | (exp << 7) | mant


def _bf16(x: np.ndarray) -> np.ndarray:
    """float -> bf16 bits, round to nearest even."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def router_bias(E: int, kind: str) -> np.ndarray:
    """[E] float32, offset + spread in a scrambled expert order."""
    base, spread = ROUTER_BIAS[kind]
    frac = ((np.arange(E) * 7) % E) / E + 1.0 / (3 * E)
    return (base + spread * frac).astype(np.float32)


def _torch(a: np.ndarray):
    import torch

    a = np.ascontiguousarray(a)
    if a.dtype == np.uint16:
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    if a.dtype == np.float32:
        return torch.from_numpy(a)
    raise TypeError(a.dtype)


def _write_shards(model_dir: str, tensors: dict, shard_of=None) -> None:
    """`tensors` ({name: uint16 bf16 bits, or float32}) into model.safetensors,
    or, with `shard_of(name) -> 1-based shard`, into
    model-0000k-of-0000n.safetensors plus the index HF writes."""
    from safetensors.torch import save_file

    if shard_of is None:
        save_file({k: _torch(v) for k, v in sorted(tensors.items())},
                  os.path.join(model_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    groups: dict[int, list[str]] = {}
    for k in sorted(tensors):
        groups.setdefault(shard_of(k), []).append(k)
    n = max(groups)
    assert sorted(groups) == list(range(1, n + 1)), sorted(groups)
    weight_map, total = {}, 0
    for i in range(1, n + 1):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file({k: _torch(tensors[k]) for k in groups[i]}, os.path.join(model_dir, fn),
                  metadata={"format": "pt"})
        for k in groups[i]:
            weight_map[k] = fn
            total += tensors[k].nbytes
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2,
                  sort_keys=True)


def _write_config(model_dir: str, cfg: dict) -> None:
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)


def _mamba(H: int, s: dict) -> dict:
    d_inner = s["MAMBA_HEADS"] * s["MAMBA_HEAD_DIM"]
    conv_dim = d_inner + 2 * s["GROUPS"] * s["STATE"]
    return {"d_inner": d_inner, "conv_dim": conv_dim, "proj": d_inner + conv_dim + s["MAMBA_HEADS"]}


def _mixer_tensors(p: str, kind: str, H: int, s: dict, bits, moe: dict | None = None,
                   bias_kind: str = "lightning") -> tuple[dict, dict]:
    """One layer's tensors under prefix `p` (…layers.L), and its fused experts."""
    t: dict[str, np.ndarray] = {f"{p}.norm.weight": np.full((H,), BF16_ONE, dtype=np.uint16)}
    fused: dict[str, np.ndarray] = {}
    m = f"{p}.mixer"
    if kind == "mamba":
        nh = s["MAMBA_HEADS"]
        dims = _mamba(H, s)
        t[f"{m}.in_proj.weight"] = bits(dims["proj"], H)
        t[f"{m}.out_proj.weight"] = bits(H, dims["d_inner"])
        # depthwise conv: larger weights than a Linear's, as trained convs are
        t[f"{m}.conv1d.weight"] = bits(dims["conv_dim"], s["CONV"], lo=119, hi=126).reshape(
            dims["conv_dim"], 1, s["CONV"])
        t[f"{m}.conv1d.bias"] = bits(1, dims["conv_dim"]).reshape(-1)
        # A from 0.5 to 1000 in a scrambled head order (the real layers reach 1.7e3, with
        # no order); dt_bias from -9.5 to 2, so the lowest heads sit under the clamp (real
        # layers: down to -13.7) with a mix of decay rates, as Lightning's bound heads have
        t[f"{m}.A_log"] = _bf16(np.log(np.geomspace(0.5, 1000.0, nh)[(np.arange(nh) * 7) % nh]))
        t[f"{m}.D"] = np.full((nh,), BF16_ONE, dtype=np.uint16)
        t[f"{m}.dt_bias"] = _bf16(np.linspace(-9.5, 2.0, nh))
        t[f"{m}.norm.weight"] = np.full((dims["d_inner"],), BF16_ONE, dtype=np.uint16)
    elif kind == "attention":
        hd, heads, kv = s["HEAD_DIM"], s["HEADS"], s["KV"]
        t[f"{m}.q_proj.weight"] = bits(heads * hd, H)
        t[f"{m}.k_proj.weight"] = bits(kv * hd, H)
        t[f"{m}.v_proj.weight"] = bits(kv * hd, H)
        t[f"{m}.o_proj.weight"] = bits(H, heads * hd)
    elif kind == "moe":
        E, I, Hin = moe["E"], moe["I"], moe["Hin"]
        t[f"{m}.gate.weight"] = bits(E, H)
        t[f"{m}.gate.e_score_correction_bias"] = router_bias(E, bias_kind)
        t[f"{m}.shared_experts.up_proj.weight"] = bits(s["SHARED_I"], H)
        t[f"{m}.shared_experts.down_proj.weight"] = bits(H, s["SHARED_I"])
        if Hin != H:
            t[f"{m}.fc1_latent_proj.weight"] = bits(Hin, H)
            t[f"{m}.fc2_latent_proj.weight"] = bits(H, Hin)
        up = bits(E * I, Hin).reshape(E, I, Hin)
        down = bits(E * Hin, I).reshape(E, Hin, I)
        for e in range(E):
            t[f"{m}.experts.{e}.up_proj.weight"] = up[e]
            t[f"{m}.experts.{e}.down_proj.weight"] = down[e]
        fused["up_proj"], fused["down_proj"] = up, down
    else:
        raise ValueError(kind)
    return t, fused


def _counter_bits(seed: int):
    n = iter(range(10**6))

    def bits(r, c, lo=116, hi=123):
        return nemotron_bits(r, c, seed=seed * 100003 + next(n), lo=lo, hi=hi)
    return bits


def lightning_config(s: dict = LIGHTNING) -> dict:
    """config.json for the Lightning-shaped toy: Lightning's own keys, toy values."""
    return {
        "architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
        "vocab_size": s["V"], "hidden_size": s["H"], "layers_block_type": list(s["LAYERS"]),
        "num_hidden_layers": len(s["LAYERS"]),
        "num_attention_heads": s["HEADS"], "num_key_value_heads": s["KV"], "head_dim": s["HEAD_DIM"],
        "attention_bias": False, "attention_dropout": 0.0,
        "mamba_num_heads": s["MAMBA_HEADS"], "mamba_head_dim": s["MAMBA_HEAD_DIM"], "n_groups": s["GROUPS"],
        "ssm_state_size": s["STATE"], "conv_kernel": s["CONV"], "chunk_size": s["CHUNK"], "expand": 2,
        "mamba_hidden_act": "silu", "mamba_proj_bias": False, "use_conv_bias": True, "use_bias": False,
        "mamba_ssm_cache_dtype": "float32", "use_mamba_kernels": True,
        "time_step_min": 0.001, "time_step_max": 0.1, "time_step_floor": 0.0001,
        "n_routed_experts": s["E"], "num_experts_per_tok": s["K"], "moe_intermediate_size": s["I"],
        "intermediate_size": s["I"], "moe_shared_expert_intermediate_size": s["SHARED_I"],
        "n_shared_experts": 1, "moe_shared_expert_overlap": True, "moe_latent_size": None,
        "mlp_hidden_act": "relu2", "mlp_bias": False, "routed_scaling_factor": 2.5, "norm_topk_prob": True,
        "n_group": 1, "topk_group": 1, "layer_norm_epsilon": 1e-5, "norm_eps": 1e-5,
        "rescale_prenorm_residual": True, "residual_in_fp32": False,
        "num_nextn_predict_layers": 1 if s["MTP"] else 0,
        "mtp_layers_block_type": ["attention", "moe"] if s["MTP"] else [],
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "max_position_embeddings": 512, "num_logits_to_keep": 1, "use_cache": True, "dtype": "bfloat16"}


def write_lightning_toy(model_dir: str, seed: int = 0, sharded: bool = False, **shape) -> dict:
    """A Lightning-shaped nemotron_h checkpoint at `model_dir` (see the module
    docstring); `shape` overrides LIGHTNING's keys. Returns {transformers' fused
    experts parameter name (model.layers.L.mixer.experts.{up,down}_proj): uint16
    bits [E, R, C]}.

    sharded=True writes three shards: the first ends inside the first MoE layer's
    experts, between expert 7's down_proj and its up_proj (experts 0-6 and 7's
    down before, the rest after); the third holds the mtp.* head, as Lightning's
    last shard does."""
    s = dict(LIGHTNING, **shape)
    _write_config(model_dir, lightning_config(s))
    H = s["H"]
    bits = _counter_bits(seed)
    tensors: dict[str, np.ndarray] = {
        "backbone.embeddings.weight": bits(s["V"], H), "lm_head.weight": bits(s["V"], H),
        "backbone.norm_f.weight": np.full((H,), BF16_ONE, dtype=np.uint16)}
    fused: dict[str, np.ndarray] = {}
    moe = {"E": s["E"], "I": s["I"], "Hin": H}
    for L, kind in enumerate(s["LAYERS"]):
        t, f = _mixer_tensors(f"backbone.layers.{L}", kind, H, s, bits, moe)
        tensors.update(t)
        for part, a in f.items():
            fused[f"model.layers.{L}.mixer.experts.{part}"] = a
    if s["MTP"]:
        # Lightning's head: eh_proj, enorm/hnorm, an attention layer, then an MoE layer
        tensors["mtp.layers.0.eh_proj.weight"] = bits(H, 2 * H)
        for n in ("enorm", "hnorm"):
            tensors[f"mtp.layers.0.{n}.weight"] = np.full((H,), BF16_ONE, dtype=np.uint16)
        t, _ = _mixer_tensors("mtp.layers.0", "attention", H, s, bits)
        tensors.update(t)
        t, _ = _mixer_tensors("mtp.layers.1", "moe", H, s, bits, moe)
        tensors.update(t)
        tensors["mtp.layers.1.final_layernorm.weight"] = np.full((H,), BF16_ONE, dtype=np.uint16)
    shard_of = None
    if sharded:
        first = s["LAYERS"].index("moe")
        ex = f"backbone.layers.{first}.mixer.experts."

        def shard_of(name: str) -> int:
            if name.startswith("mtp."):
                return 3
            if name.startswith(ex):
                e, part = name[len(ex):].split(".")[:2]
                return 1 if int(e) < 7 or (int(e) == 7 and part == "down_proj") else 2
            if name.startswith("backbone.layers."):
                return 1 if int(name.split(".")[2]) < first else 2
            return 1 if name.startswith("backbone.embeddings") else 2
    _write_shards(model_dir, tensors, shard_of)
    return fused


def bolt_config(s: dict = BOLT) -> dict:
    """config.json for the Bolt-shaped toy: the omni wrapper, Bolt's llm_config
    keys (block_configs, the stale experts globals, no global n_routed_experts /
    moe_intermediate_size / num_experts_per_tok), toy values. The time-step limit
    is written as transformers writes infinity."""
    blocks = [dict(b) for b in s["BLOCKS"]]
    llm = {
        "architectures": ["NemotronHPuzzleForCausalLM"], "model_type": "nemotron_h_puzzle",
        "auto_map": {"AutoConfig": "configuration_nemotron_h_puzzle.NemotronHPuzzleConfig",
                     "AutoModelForCausalLM": "modeling_nemotron_h_puzzle.NemotronHPuzzleForCausalLM"},
        "_megatron_bridge_hf_prefix": "model",
        "block_configs": blocks,
        "blockwise_members": ["block_type", "n_routed_experts", "moe_intermediate_size", "num_experts_per_tok"],
        "layers_block_type": [b["block_type"] for b in blocks],
        "num_experts": s["STALE_EXPERTS"], "num_local_experts": s["STALE_EXPERTS"],
        "vocab_size": s["V"], "hidden_size": s["H"],
        "num_attention_heads": s["HEADS"], "num_key_value_heads": s["KV"], "head_dim": s["HEAD_DIM"],
        "attention_bias": False, "attention_dropout": 0.0,
        "mamba_num_heads": s["MAMBA_HEADS"], "mamba_head_dim": s["MAMBA_HEAD_DIM"], "n_groups": s["GROUPS"],
        "ssm_state_size": s["STATE"], "conv_kernel": s["CONV"], "chunk_size": s["CHUNK"], "expand": 2,
        "mamba_hidden_act": "silu", "mamba_proj_bias": False, "use_conv_bias": True, "use_bias": False,
        "mamba_ssm_cache_dtype": "float32", "use_mamba_kernels": True,
        "time_step_min": 0.001, "time_step_max": 0.1, "time_step_floor": 0.0001,
        "time_step_limit": [0.0, {"__float__": "Infinity"}],
        "moe_latent_size": s["LATENT"], "moe_shared_expert_intermediate_size": s["SHARED_I"],
        "intermediate_size": s["SHARED_I"], "n_shared_experts": 1, "moe_shared_expert_overlap": True,
        "hidden_act": "relu2", "mlp_hidden_act": "relu2", "mlp_bias": False, "routed_scaling_factor": 5.0,
        "scoring_func": "sigmoid", "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
        "layer_norm_epsilon": 1e-5, "norm_eps": 1e-5, "rms_norm_eps": 1e-5,
        "rescale_prenorm_residual": True, "residual_in_fp32": False,
        "num_nextn_predict_layers": 0, "mtp_block_configs": [], "mtp_layers_block_type": [],
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "max_position_embeddings": 512, "num_logits_to_keep": 1, "use_cache": True, "dtype": "bfloat16"}
    return {
        "architectures": ["NemotronH_Omni_Reasoning_V3"], "model_type": "nemotron_h_omni",
        "auto_map": {"AutoConfig": "configuration_nemotron_h_omni.NemotronH_Omni_Reasoning_V3_Config",
                     "AutoModel": "modeling_nemotron_h_omni.NemotronH_Omni_Reasoning_V3",
                     "AutoModelForCausalLM": "modeling_nemotron_h_omni.NemotronH_Omni_Reasoning_V3"},
        "llm_config": llm,
        "vision_config": {"model_type": "radio", "hidden_size": 32, "num_attention_heads": 2,
                          "num_hidden_layers": 1, "intermediate_size": 64, "image_size": 32,
                          "patch_size": 16, "video_temporal_patch_size": 2, "dtype": "bfloat16"},
        "vit_hidden_size": 32, "projector_hidden_size": 64, "downsample_ratio": 0.5,
        "force_image_size": 32, "patch_size": 16, "img_context_token": "<image>",
        "img_context_token_id": 18, "image_tag_type": "internvl", "ps_version": "v2",
        "template": "n5h_5p5_nanov2", "use_thumbnail": False, "eos_token_id": 11,
        "video_temporal_patch_size": 2, "video_pruning_rate": 0.7, "video_context_token": "<video>",
        "tie_word_embeddings": False, "dtype": "bfloat16"}


def write_bolt_toy(model_dir: str, seed: int = 0, sharded: bool = False, vision: bool = True,
                   **shape) -> dict:
    """A Bolt-shaped nemotron_h_omni checkpoint at `model_dir` (see the module
    docstring); `shape` overrides BOLT's keys. Returns {transformers' fused experts
    parameter name (model.layers.L.mixer.experts.{up,down}_proj): uint16 bits
    [E_L, R, C]} for the text model build_bolt_native builds. vision=False leaves
    the stub vision_model. / mlp1. tensors out (the text tensors and their bits
    are the same either way).

    sharded=True writes three shards the way Bolt's index splits its layers: the
    first MoE layer's up_proj experts close shard 1, its down_proj experts open
    shard 2 beside its router, shared expert and latent projections; the last MoE
    layer's experts are split by expert id between shards 2 and 3; the vision
    tower, lm_head and norm_f end shard 3."""
    s = dict(BOLT, **shape)
    _write_config(model_dir, bolt_config(s))
    H = s["H"]
    bits = _counter_bits(seed)
    pre = "language_model.backbone."
    tensors: dict[str, np.ndarray] = {
        f"{pre}embeddings.weight": bits(s["V"], H),
        "language_model.lm_head.weight": bits(s["V"], H),
        f"{pre}norm_f.weight": np.full((H,), BF16_ONE, dtype=np.uint16),
        # a stub of the C-RADIO tower and its projector: text-only serving skips both
        "vision_model.radio_model.input_conditioner.norm_mean": _bf16(np.array([0.48, 0.46, 0.41])),
        "vision_model.radio_model.input_conditioner.norm_std": _bf16(np.array([0.27, 0.26, 0.28])),
        "vision_model.radio_model.model.blocks.0.attn.proj.bias": bits(1, 32).reshape(-1),
        "mlp1.0.weight": np.full((128,), BF16_ONE, dtype=np.uint16),
        "mlp1.1.weight": bits(64, 128), "mlp1.3.weight": bits(H, 64)}
    if not vision:
        tensors = {k: v for k, v in tensors.items() if not k.startswith(("vision_model.", "mlp1."))}
    fused: dict[str, np.ndarray] = {}
    for L, b in enumerate(s["BLOCKS"]):
        moe = None
        if b["block_type"] == "moe":
            moe = {"E": b["n_routed_experts"], "I": b["moe_intermediate_size"], "Hin": s["LATENT"]}
        t, f = _mixer_tensors(f"{pre}layers.{L}", b["block_type"], H, s, bits, moe, bias_kind="bolt")
        tensors.update(t)
        for part, a in f.items():
            fused[f"model.layers.{L}.mixer.experts.{part}"] = a
    shard_of = None
    if sharded:
        moes = [L for L, b in enumerate(s["BLOCKS"]) if b["block_type"] == "moe"]
        first, last = moes[0], moes[-1]
        half = s["BLOCKS"][last]["n_routed_experts"] // 2

        def shard_of(name: str) -> int:
            if not name.startswith(pre):
                return 3                                      # lm_head, vision, mlp1
            rest = name[len(pre):]
            if not rest.startswith("layers."):
                return 1 if rest.startswith("embeddings") else 3
            L = int(rest.split(".")[1])
            if L < first:
                return 1
            if L == first:
                return 1 if ".experts." in rest and ".up_proj." in rest else 2
            if L < last:
                return 2
            if ".experts." in rest:
                return 2 if int(rest.split(".experts.")[1].split(".")[0]) < half else 3
            return 3
    _write_shards(model_dir, tensors, shard_of)
    return fused


# --------------------------------------------------- the native puzzle build --

# keys of Bolt's llm_config that are not NemotronHConfig fields, and the stale
# experts globals: NemotronHConfig.attribute_map sends num_local_experts to
# n_routed_experts, which would put every MoE layer at the stale count
_PUZZLE_DROP = ("block_configs", "blockwise_members", "mtp_block_configs", "architectures", "auto_map",
                "model_type", "_megatron_bridge_hf_prefix", "num_experts", "num_local_experts",
                "num_hidden_layers")


def _decode_inf(o):
    return float(o["__float__"]) if set(o) == {"__float__"} else o


def read_config(model_dir: str) -> dict:
    """config.json, with transformers' {"__float__": "Infinity"} decoded."""
    with open(os.path.join(model_dir, "config.json")) as f:
        return json.load(f, object_hook=_decode_inf)


def build_bolt_native(model_dir: str, device: str = "meta", load: bool = True):
    """The Bolt-shaped toy's text model on transformers' native classes: a global
    NemotronHConfig from llm_config less the stale globals, then each MoE layer
    rebuilt from its own config (its block_configs entry merged in, the dispatch
    attributes copied from the global config, which a hand-built config lacks).
    With load=True the checkpoint's text tensors are loaded (language_model.backbone.
    -> model., language_model.lm_head -> lm_head, per-expert tensors stacked in
    numeric expert order, vision_model./mlp1. skipped), dtypes as on disk: bf16,
    and the router bias F32. Returns (model, {skipped checkpoint name}), the model
    on CPU when loaded, on `device` (meta) otherwise."""
    import re

    import torch
    from safetensors import safe_open
    from transformers import NemotronHConfig, NemotronHForCausalLM
    from transformers.models.nemotron_h import modeling_nemotron_h as MH

    llm = read_config(model_dir)["llm_config"]
    blocks = llm["block_configs"]
    g = {k: v for k, v in llm.items() if k not in _PUZZLE_DROP}
    g["layers_block_type"] = [b["block_type"] for b in blocks]
    with torch.device("meta"):
        gcfg = NemotronHConfig(**g)
        model = NemotronHForCausalLM(gcfg)
        for i, b in enumerate(blocks):
            if b["block_type"] != "moe":
                continue
            lk = dict(g)
            lk.update({k: v for k, v in b.items() if k != "block_type"})
            lcfg = NemotronHConfig(**lk)
            lcfg._attn_implementation = gcfg._attn_implementation
            lcfg._experts_implementation = gcfg._experts_implementation
            model.model.layers[i] = MH.NemotronHBlock(lcfg, layer_idx=i)
    if not load:
        return model, set()
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    sd, experts, skipped = {}, {}, set()
    for fn in files:
        with safe_open(os.path.join(model_dir, fn), "pt") as f:
            for n in f.keys():
                if n.startswith("language_model.backbone."):
                    k = "model." + n[len("language_model.backbone."):]
                elif n.startswith("language_model.lm_head."):
                    k = n[len("language_model."):]
                else:
                    skipped.add(n)
                    continue
                m = re.match(r"(.*\.mixer\.experts)\.(\d+)\.(up_proj|down_proj)\.weight$", k)
                if m:
                    experts.setdefault(f"{m.group(1)}.{m.group(3)}", {})[int(m.group(2))] = f.get_tensor(n)
                else:
                    sd[k] = f.get_tensor(n)
    for k, d in experts.items():
        sd[k] = torch.stack([d[e] for e in range(len(d))])
    missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
    assert not missing and not unexpected, (missing, unexpected)
    return model.eval(), skipped
