#!/usr/bin/env python3
"""Build the toy hybrid Qwen3.5 checkpoint with an MTP head that the MLX
speculation tests load (tests/test_mtp_mlx.py), and its radix pack: a
genuine 4-layer Qwen3_5ForCausalLM (GatedDeltaNet, attention, GatedDeltaNet,
attention; hidden 1024 so the codec packs the 1024-wide projections, the
1536-row in_proj_qkv, the gated q_proj and a 1024-row lm_head, while k/v,
in_proj_z, out_proj and in_proj_a/b stay raw and both attach paths run)
plus a 15-tensor `mtp.*` head drawn at random, a WordLevel tokenizer with
1024 entries, saved to `<out>/model/` and packed through pack_model into
`<out>/pack/` — trunk tensors and the head's `mtp/` sub-pack.

The checkpoint is laid out as an HF Qwen3.5 one is: every RMSNorm weight
zero-centred (drawn, so a missed or doubled +1 shift at load shows), the
GatedDeltaNet's A_log and gated-norm weight stored F32 (the real 9B's
dtypes), the conv1d weights in torch's [C, 1, K] layout, and
`full_attention_interval` written beside `layer_types` (mlx-lm's qwen3_5
reads the interval; serving/engine_mlx.py refuses a layer pattern the
interval cannot express).

    PYTHONPATH=src python bench/mtp_mlx_toy_build.py --out /path/to/mtp_toy

The tests build it in-process where torch exists (the Mac's metal lane
carries torch) and take a prebuilt one through DRINKME_MTP_MLX_TOY.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, "src")

VOCAB = 1024
WORDS = ["hello", "world", "the", "quick", "brown", "fox", "jumps", "over",
         "lazy", "dog", "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
         "user", "assistant", "system", ":"]
CHAT_TEMPLATE = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} "
                 "{% endfor %}{% if add_generation_prompt %}assistant :{% endif %}")


def toy_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    # head_dim 256 x partial_rotary 0.25 = 64 rotary dims -> 32 frequencies,
    # mrope_section's sum (the 27B's 11 + 11 + 10)
    return Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=1024, intermediate_size=1024,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=256,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=4, linear_num_value_heads=4, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "mrope_section": [11, 11, 10], "mrope_interleaved": True,
                         "partial_rotary_factor": 0.25},
        tie_word_embeddings=False, eos_token_id=None, pad_token_id=1)


def build_toy_qwen3_5(model_dir: str, pack_dir: str, seed: int = 0) -> tuple[str, str]:
    """The recipe (module docstring). Returns (model_dir, pack_dir)."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    from drinkme.codec.pack import has_mtp_pack, pack_model, read_mtp_meta
    from drinkme.codec.swap import eligible_linears
    from drinkme.serving import mtp

    os.makedirs(model_dir, exist_ok=True)
    vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2}
    for w in WORDS:
        vocab[w] = len(vocab)
    while len(vocab) < VOCAB:
        vocab[f"tok{len(vocab)}"] = len(vocab)
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                  pad_token="<pad>", eos_token="</s>")
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(model_dir)

    cfg = toy_config()
    torch.manual_seed(seed)
    model = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for _, _, _, child in eligible_linears(model):
            child.weight.data.mul_(1 / 16)  # a real exponent spread
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                # zero-centred (HF's 1 + w) except the gated norm, which is not
                base = 1.0 if "linear_attn.norm" in name else 0.0
                p.data = (base + torch.randn(p.shape, generator=g) * 0.1).to(p.dtype)
        for layer in model.model.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                la.A_log.data = la.A_log.data.float()
                la.norm.weight.data = la.norm.weight.data.float()
    model.save_pretrained(model_dir, safe_serialization=True)

    # the head: mtp.MTPHead's tensors, drawn, under `mtp.` in a shard of their own
    head = mtp.MTPHead(cfg, model)
    sd = {}
    for name, p in head.named_parameters():
        if name.endswith("norm.weight"):
            t = torch.randn(p.shape, generator=g) * 0.1
        else:
            t = torch.randn(p.shape, generator=g) * (0.02 if min(p.shape) >= 1024 else 0.05)
        sd[f"mtp.{name}"] = t.to(torch.bfloat16).contiguous()
    assert len(sd) == 15, sorted(sd)
    save_file(sd, os.path.join(model_dir, "model-mtp.safetensors"))

    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path) as f:
        raw = json.load(f)
    raw["full_attention_interval"] = 2
    raw["mtp_num_hidden_layers"] = 1
    raw["mtp_use_dedicated_embeddings"] = False
    with open(cfg_path, "w") as f:
        json.dump(raw, f, indent=2)
    with open(os.path.join(model_dir, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": 2, "pad_token_id": 1}, f)

    pack_model(model_dir, None, pack_dir, progress=lambda *_: None)
    assert has_mtp_pack(pack_dir), "the pack carries no mtp/ sub-pack"
    with open(os.path.join(pack_dir, "meta.json")) as f:
        meta = json.load(f)
    assert meta["radixTensorCount"] >= 10, meta["radixTensorCount"]
    assert (read_mtp_meta(pack_dir) or {}).get("tensorCount"), read_mtp_meta(pack_dir)
    return model_dir, pack_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build_toy_qwen3_5(os.path.join(a.out, "model"), os.path.join(a.out, "pack"))
    print(f"-> {a.out}/model, {a.out}/pack")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
