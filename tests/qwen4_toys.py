"""Toy qwen4_exp checkpoints (the Qwen4 preview architecture: Qwen3.8-Flash-
Next's family, transformers 5.19 Qwen4ExpForCausalLM), written straight to
safetensors for the pack, loader and serving tests (tests/test_qwen4_exp.py).
Each builder takes `family`: "qwen4_exp", or "qwen4_moe" (Qwen4-35B-A3B,
transformers 5.26 Qwen4Moe*: modeling_qwen4_moe is modeling_qwen4_exp's
code under Qwen4Moe* class names), which writes the same tensors under the
qwen4_moe model types and architectures and builds through its classes.

Every tensor is named as a real checkpoint of the family names it, off
transformers' own classes built on the meta device, and valued
deterministically (tests/fixtures.realistic_bf16_bits; the zero-centred
RMSNorms at zero), so the same call writes the same bytes on any machine.

  write_qwen4_exp_toy(composite=True)   Qwen3.8-Flash-Next's layout
      (config.json model_type qwen4_exp, Qwen4ExpForConditionalGeneration):
      the text model under model.language_model.*, a vision tower under
      model.visual.*, layer types spelled `full_attention` as its
      config.json spells them, the PLE layer's n-gram table split into
      `ngram_embedding.shard_{k}.weight` (split_ngram_parts of them; the
      default 12 puts shard_10 and shard_11 before shard_2 in name order), the three I64
      buffers, and an MTP head under mtp.* named as Flash-Next's (vLLM's
      Qwen4ExpMTP: fc_embedding, fc_hidden, pre_fc_norm_embedding [H],
      pre_fc_norm_hidden [hc*H], one indexed decoder layer, its own
      hyper_connection_mixer)
  write_qwen4_exp_toy(composite=False)  Clay's export layout (model_type
      qwen4_exp_text, Qwen4ExpForCausalLM): model.* at the root, one
      unsharded ngram_embedding.weight, layer types spelled
      `qwen_sparse_attention`, no MTP, no tower

H = 1024 so the trunk's big projections (DeltaNet in_proj_qkv / in_proj_z /
out_proj, attention q / o, PLE key_proj / value_proj) pass the codec's
min-dim rule and pack, while the hyper-connection mixers (rank 32), the
indexer projection, k / v, the router and the shared expert ride raw, as
they do on Flash-Next. QSA's budget is 8 tokens in blocks of 4, so its
exact dense window (budget + ratio - 1) is 11 tokens and a 40-token prompt
prunes; Flash-Next's is 2,048 in blocks of 4 (2,051).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from tests.fixtures import realistic_bf16_bits

BF16_ONE = 0x3F80

# the two families of this architecture -> their transformers class prefix
FAMILIES = {"qwen4_exp": "Qwen4Exp", "qwen4_moe": "Qwen4Moe"}

QWEN4 = dict(E=12, K=2, H=1024, I=32, SHARED_I=32, V=64, HC=4, HC_RANK=32,
             BUDGET=8, RATIO=4, NGRAM_BASE=101, SHARDS=12)
# Flash-Next's pattern, one period: three GatedDeltaNet layers then one QSA
# layer, PLE on layer id 2 (index 1)
QWEN4_LAYER_TYPES = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


def qwen4_exp_text_config(E: int = QWEN4["E"], K: int = QWEN4["K"], H: int = QWEN4["H"],
                          I: int = QWEN4["I"], shared_i: int = QWEN4["SHARED_I"],
                          V: int = QWEN4["V"], layer_types=QWEN4_LAYER_TYPES,
                          budget: int = QWEN4["BUDGET"], ratio: int = QWEN4["RATIO"],
                          shards: int = QWEN4["SHARDS"], ple_layer_ids=(2,),
                          attention_spelling: str = "full_attention",
                          family: str = "qwen4_exp") -> dict:
    """The text config's keys (Flash-Next's text_config at toy sizes)."""
    types = [attention_spelling if t == "full_attention" else t for t in layer_types]
    return {
        "model_type": f"{family}_text", "vocab_size": V, "hidden_size": H,
        "num_hidden_layers": len(types), "layer_types": types,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 256,
        "attention_bias": False,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 2,
        "linear_num_value_heads": 8, "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32", "output_gate_type": "sigmoid",
        "num_experts": E, "num_experts_per_tok": K, "moe_intermediate_size": I,
        "shared_expert_intermediate_size": shared_i, "norm_topk_prob": True,
        "router_aux_loss_coef": 0.001, "output_router_logits": False,
        "hc_count": QWEN4["HC"], "hc_lowrank": QWEN4["HC_RANK"],
        "ple_layer_ids": list(ple_layer_ids), "ple_embed_dim": H, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": QWEN4["NGRAM_BASE"],
        "make_ngram_vocab_size_divisible_by": 128, "seed": 1234, "split_ngram_parts": shards,
        "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
        "indexer_budget": budget, "indexer_compress_ratio": ratio,
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                            "rope_type": "default"},
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2, "dtype": "bfloat16"}


def qwen4_exp_config(vision: bool = True, family: str = "qwen4_exp", **text) -> dict:
    """config.json of a qwen4_exp composite (Qwen4ExpForConditionalGeneration),
    Flash-Next's keys at toy sizes; the image/video ids sit inside the toy
    vocabulary. family="qwen4_moe": Qwen4-35B-A3B's spelling of the same."""
    t = qwen4_exp_text_config(family=family, **text)
    V, H = t["vocab_size"], t["hidden_size"]
    cfg = {"architectures": [f"{FAMILIES[family]}ForConditionalGeneration"], "model_type": family,
           "text_config": t, "tie_word_embeddings": False,
           "image_token_id": V - 4, "video_token_id": V - 3, "vision_start_token_id": V - 2,
           "vision_end_token_id": V - 1}
    if vision:
        cfg["vision_config"] = {
            "model_type": f"{family}_vision", "depth": 1, "hidden_size": 64,
            "intermediate_size": 128, "num_heads": 2, "out_hidden_size": H, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3,
            "num_position_embeddings": 64, "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": []}
    return cfg


def _meta_model(cfg: dict):
    """transformers' own class for cfg, built on the meta device: the
    composite's for a qwen4_exp (qwen4_moe) config, the causal LM's for a
    text one."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    conf = AutoConfig.for_model(**{k: v for k, v in cfg.items() if k != "architectures"})
    auto = AutoModelForImageTextToText if cfg["model_type"] in FAMILIES else AutoModelForCausalLM
    with torch.device("meta"):
        return auto.from_config(conf)


def _ngram_layers(model) -> dict[str, object]:
    """{state-dict prefix of a Qwen4ExpTextNGramEmbedding (Qwen4MoeText...):
    the module}."""
    names = {f"{c}TextNGramEmbedding" for c in FAMILIES.values()}
    return {name: mod for name, mod in model.named_modules() if type(mod).__name__ in names}


def _modeling(family: str):
    """transformers' modeling module of a family."""
    import importlib

    return importlib.import_module(f"transformers.models.{family}.modeling_{family}")


def _int_buffers(mod) -> dict[str, np.ndarray]:
    """A Qwen4ExpTextNGramEmbedding's three I64 buffers, as transformers'
    _init_weights computes them (the module keeps the head sizes and offsets
    as lists; the multipliers are _build_layer_multipliers', the module's
    own family's)."""
    import sys

    _build_layer_multipliers = sys.modules[type(mod).__module__]._build_layer_multipliers
    mult = _build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index,
                                    mod.seed)
    return {"layer_multipliers": mult.numpy().astype(np.int64),
            "ngram_heads_vocab_sizes": np.asarray(mod.head_vocab_sizes, dtype=np.int64),
            "ngram_heads_offsets": np.asarray(mod.head_offsets, dtype=np.int64)}


def _mtp_names(t: dict, trunk: dict[str, tuple[int, ...]], prefix: str) -> dict:
    """Flash-Next's mtp.* tensors at the toy's sizes: the head's two
    projections and pre-norms, the trunk's (first) indexed layer's tensors
    under mtp.layers.0, and the head's own final mixer."""
    H, hc = t["hidden_size"], t["hc_count"]
    types = t["layer_types"]
    full = next(i for i, ty in enumerate(types) if ty != "linear_attention")
    src = f"{prefix}layers.{full}."
    out = {"mtp.fc_embedding.weight": (H, H), "mtp.fc_hidden.weight": (H, H),
           "mtp.pre_fc_norm_embedding.weight": (H,), "mtp.pre_fc_norm_hidden.weight": (hc * H,)}
    for k, shape in trunk.items():
        if k.startswith(src):
            out["mtp.layers.0." + k[len(src):]] = shape
        elif k.startswith(f"{prefix}hyper_connection_mixer."):
            out["mtp." + k[len(prefix):]] = shape
    return out


def _value(name: str, shape: tuple[int, ...], seed: int) -> np.ndarray:
    """One float tensor's bits: the zero-centred RMSNorms (1 + w) at zero, the
    gated DeltaNet norm and the vision LayerNorms' weights at one (their
    biases zero), the rest realistic_bf16_bits."""
    if len(shape) == 1:
        leaf = name.rpartition(".")[2]
        if name.endswith("linear_attn.norm.weight") or (".visual." in name and "norm" in name
                                                         and leaf == "weight"):
            return np.full(shape, BF16_ONE, dtype=np.uint16)
        if "norm" in name:
            return np.zeros(shape, dtype=np.uint16)
    n = int(np.prod(shape))
    cols = shape[-1] if len(shape) > 1 else n
    return realistic_bf16_bits(n // cols, cols, seed=seed).astype(np.uint16).reshape(shape)


def _save(model_dir: str, tensors: dict, shard_starts: tuple[str, ...] = ()) -> None:
    """`tensors` ({name: uint16 bf16 bits, or an int64 array}) into
    model.safetensors, or, when `shard_starts` names the keys that open a new
    shard (in sorted key order), model-0000k-of-0000n.safetensors plus the
    index HF writes."""
    import torch
    from safetensors.torch import save_file

    def as_torch(a):
        if a.dtype == np.int64:
            return torch.from_numpy(np.ascontiguousarray(a))
        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16)

    keys = sorted(tensors)
    groups, cur = [], []
    for k in keys:
        if k in shard_starts and cur:
            groups.append(cur)
            cur = []
        cur.append(k)
    groups.append(cur)
    if len(groups) == 1:
        save_file({k: as_torch(tensors[k]) for k in keys},
                  os.path.join(model_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    n = len(groups)
    weight_map, total = {}, 0
    for i, g in enumerate(groups):
        fn = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        save_file({k: as_torch(tensors[k]) for k in g}, os.path.join(model_dir, fn),
                  metadata={"format": "pt"})
        for k in g:
            weight_map[k] = fn
            total += tensors[k].nbytes
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2,
                  sort_keys=True)


def ngram_rows(t: dict) -> int:
    """The padded n-gram table's rows for a text config (the module's own
    arithmetic: each head's prime vocabulary, summed, rounded up)."""
    _find_nth_prime_after = _modeling(t["model_type"].removesuffix("_text"))._find_nth_prime_after

    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
    total = sum(_find_nth_prime_after(t["ngram_vocab_size_base"] - 1, h + 1) for h in range(heads))
    d = t["make_ngram_vocab_size_divisible_by"]
    return math.ceil(total / d) * d


def write_qwen4_exp_toy(model_dir: str, composite: bool = True, seed: int = 0,
                        mtp: bool = True, sharded: bool = True, family: str = "qwen4_exp",
                        **text) -> dict:
    """A qwen4_exp checkpoint at `model_dir` (the module docstring);
    `text` overrides qwen4_exp_text_config's keywords. Returns {checkpoint
    name: the array written} for every tensor, and each n-gram table whole
    under its runtime name (`...ngram_embedding.weight`) too.

    sharded=True splits the safetensors files three ways: the second shard
    opens inside the n-gram table's shards (so the table spans two files)
    and the third at the indexed layer's attention."""
    os.makedirs(model_dir, exist_ok=True)
    if composite:
        cfg = qwen4_exp_config(family=family, **text)
        t, prefix = cfg["text_config"], "model.language_model."
    else:
        text.setdefault("attention_spelling", "qwen_sparse_attention")
        text.setdefault("shards", 1)
        t = qwen4_exp_text_config(family=family, **text)
        cfg = {"architectures": [f"{FAMILIES[family]}ForCausalLM"], **t}
        prefix = "model."
        mtp = False
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    model = _meta_model(cfg)
    names = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    ngram = _ngram_layers(model)
    if mtp:
        names.update(_mtp_names(t, names, prefix))
    tensors: dict[str, np.ndarray] = {}
    for i, name in enumerate(sorted(names)):
        if any(name.startswith(p + ".") and not name.endswith("ngram_embedding.weight")
               for p in ngram):
            continue  # an I64 buffer, below
        tensors[name] = _value(name, names[name], seed * 100003 + i)
    out = dict(tensors)
    parts = t["split_ngram_parts"]
    for p, mod in ngram.items():
        for leaf, arr in _int_buffers(mod).items():
            tensors[f"{p}.{leaf}"] = out[f"{p}.{leaf}"] = arr
        if parts > 1:
            table = tensors.pop(f"{p}.ngram_embedding.weight")
            rows = table.shape[0]
            assert rows % parts == 0, f"{rows} n-gram rows do not split {parts} ways"
            for k, piece in enumerate(np.split(table, parts)):
                tensors[f"{p}.ngram_embedding.shard_{k}.weight"] = out[f"{p}.ngram_embedding.shard_{k}.weight"] = piece
    starts: tuple[str, ...] = ()
    if sharded:
        first = next(iter(ngram))
        starts = (f"{first}.ngram_embedding.shard_{parts // 2}.weight" if parts > 1
                  else f"{first}.ngram_embedding.weight",
                  f"{prefix}layers.{t['layer_types'].index(next(x for x in t['layer_types'] if x != 'linear_attention'))}.self_attn.k_norm.weight")
    _save(model_dir, tensors, starts)
    return out


# the serving tests' model: transformers' own Qwen4ExpForCausalLM, random
# init, fp32, small enough to generate on the CPU in seconds. QSA keeps 8
# tokens in blocks of 4 (its dense window is 11), PLE sits on layer id 2,
# and the hyper-connections run 4 streams, as on the composite toy
TINY_V = 96


def tiny_qwen4_exp(seed: int = 0, budget: int = 8, ratio: int = 4, family: str = "qwen4_exp"):
    """(model, config): a random-init fp32 Qwen4ExpForCausalLM (family
    "qwen4_moe": Qwen4MoeForCausalLM, the same draws). The weights
    are drawn wider than transformers' init (whose zero RMSNorm weights and
    0.02 std make every hyper-connection gate the same), so the streams,
    the PLE gate and the indexer's scores all differ token to token."""
    import importlib

    import torch

    pkg, c = importlib.import_module(f"transformers.models.{family}"), FAMILIES[family]
    cfg = getattr(pkg, f"{c}TextConfig")(
        vocab_size=TINY_V, hidden_size=64, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["qwen_sparse_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4,
        num_experts_per_tok=2, hc_count=4, hc_lowrank=8, ple_layer_ids=[2], heads_per_ngram=2,
        ngram_vocab_size_base=101, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=budget,
        indexer_compress_ratio=ratio, output_gate_type="sigmoid", eos_token_id=2, pad_token_id=1,
        bos_token_id=None, max_position_embeddings=1024,
        rope_parameters={"mrope_section": [2, 1, 1], "mrope_interleaved": True,
                         "partial_rotary_factor": 0.5, "rope_theta": 10000.0, "rope_type": "default"})
    torch.manual_seed(seed)
    model = getattr(pkg, f"{c}ForCausalLM")(cfg).eval().float()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.normal_(0, 0.1)
            else:
                p.normal_(0, 1.2 / p.shape[-1] ** 0.5)
            p.requires_grad_(False)
    return model, cfg


def word_tokenizer(vocab_size: int = TINY_V):
    """A word-level tokenizer over `w3`..`w{V-1}` (0 unk, 1 pad, 2 eos) with
    a plain chat template."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2}
    while len(vocab) < vocab_size:
        vocab[f"w{len(vocab)}"] = len(vocab)
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>",
                                  eos_token="</s>")
    tok.chat_template = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} "
                         "{% endfor %}{% if add_generation_prompt %}assistant :{% endif %}")
    return tok
