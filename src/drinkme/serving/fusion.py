"""Fused decode kernels: fewer launches per token, the same weights.

WHY. On gfx1151 an MoE decode step was bound by the host's kernel launches,
not by the bytes it read: Qwen3-30B-A3B-Instruct-2507 launched 4,008 kernels
a token (83 a layer), and with every compressed kernel stubbed the step
still took 18.2 of its 39.6 ms (bench/decode_launches.py; bench/
host_floor.py). Most launches are transformers' elementwise chains around
the weight reads: eight for each of a layer's four RMSNorms, ten more for
each zero-centred one, the rotary, the cache's torch.cat, the router's
softmax and sort. Each fusion below binds a forward that does one such
chain in one Triton launch (serving/fusion_kernels.py), keeping the chain's
own roundings, so what moves is a reduction's order and a transcendental's
last bit, never a weight.

THE FUSIONS (route() installs each one the tree has, on an accelerator):
  norm   every RMSNorm module of a class in NORM_CLASSES (input, post-
         attention, q_norm / k_norm, the final norm, the DeltaNet gated
         norm): one launch a call instead of 8 (PLAIN), 10 (CENTERED) or 12
         (GATED). At every row count: the kernel is row-wise, so a row's
         bits do not depend on how many rows ride with it.
  attn   every attention module of a class in ATTN_CLASSES, on a one-token
         step with no mask over a cache layer it can write in place (the
         bench's DynamicLayer, serve's LiveStaticLayer): q_norm, k_norm, the
         rotary and the cache write in one launch, attention over the
         cache's grouped kv heads in one more (no repeat_kv, no torch.cat;
         two launches past ATTN_CHUNK keys per kv head), the gated
         attention's sigmoid gate in its store. Any other call (prefill, a
         verify of several tokens, a mask, another cache) runs the class's
         own forward.
  moe    every softmax router of a family in serving/moe_router.ROUTERS
         (moe_router.SOFTMAX): at up to
         MC_MAX tokens on the accelerator its logits through the narrow
         GEMV (where F.linear ran rocBLAS's 128x128-tile GEMM) and the
         softmax, the stable top-k and the renormalization in one launch;
         nemotron_h's sigmoid router (NemotronHTopkRouter): at up to
         MC_MAX tokens its logits through the narrow GEMV over a bf16
         weight with the input in fp32 (fp32 sums of exact products, where
         transformers 5.19 copied the weight to fp32 every call and ran an
         fp32 GEMM), then its stable selection as moe_router's. From
         transformers 5.26 the router weight is held in fp32
         (`_keep_in_fp32_modules_strict` lists "gate.weight"), and the
         GEMV, which takes a bf16 weight only, is not taken;
         and every CompressedExperts whose gate and records allow it
         (CompressedExperts.fusable): the decode route in two launches,
         the shared expert's slot k+1 and sigmoid gate inside them, where
         it was six (and four more to append the shared slot).
  deltanet every GatedDeltaNet of a class in DELTANET_CLASSES, on a
         one-token step with a previous state and no mask, where the
         recurrence route is fla's (serving/deltanet.py): the conv state's
         shift, the depthwise conv, its silu and the beta / g gates in one
         launch, then fla's recurrence on the grouped key heads as they are
         (no repeat_interleave), where transformers' torch path launched
         about twenty kernels around it. Anything else runs the class's
         forward (a speculative verify's capture wraps this forward and
         chains to it: serving/mtp.py).
  mamba  every Mamba2 mixer of a class in MAMBA_CLASSES (nemotron_h's), on
         a one-token step with a previous state and no mask: the conv
         state's shift, the depthwise conv and its silu in one launch, the
         selective state update (the fp32 state read and written once) in
         one, the gated RMSNorm in one, where transformers' torch
         references launched 36 kernels between the two projections
         (fusion_kernels' mamba section). Anything else (prefill, a cache
         recording its past) runs the class's forward.

THE KNOBS. DRINKME_FUSED_<NAME>=0 keeps transformers' forward for that
fusion, =1 forces it on any accelerator; unset, a fusion is on on the
targets DEFAULTS lists, those its parity gate passed on, for the families
TARGET_FAMILIES names where the gate covered only those
(docs/serve-kernels.md#fused-decode-kernels).
Every arm of `drinkme bench` routes alike (serving/kernel_route.py), and
the routing record names the fusions that ran ("fused").

Flag off, nothing is bound: the forward is transformers' own, bit for bit.
CPU tensors always take the module's own forward (Triton kernels do not run
on CPU tensors outside the interpreter).
"""

from __future__ import annotations

import os
import types

FUSIONS = ("norm", "attn", "moe", "deltanet", "mamba")
ENV = {name: f"DRINKME_FUSED_{name.upper()}" for name in FUSIONS}
# the targets (codec/swap_experts.grouped_target: a ROCm build's gfx target,
# a CUDA build's sm<major><minor>) on which each fusion is on unless its
# knob says otherwise: a target joins once the fusion's gate passed there
# (the MoE parity gate on Qwen3-30B-A3B, Ornith-1.5-35B-A3B and
# Qwen3.6-35B-A3B, the dense rule on a dense model;
# docs/serve-kernels.md#fused-decode-kernels). Elsewhere (other CUDA cards,
# whose captured decode step was verified with transformers' forwards, and
# other ROCm parts) a fusion runs only when its knob is 1.
# gfx1151 (2026-10-23): every step PASS on the three MoE packs
# and the near-tie rule on Qwen3.5-9B; mamba and nemotron_h's
# sigmoid router GEMV inside "moe" (2026-10-25): the MoE parity gate
# on NVIDIA-Nemotron-3.5-Lightning-30B-A3B, mean KL 1.03x the twin floor's
# (tests/test_fusion.py's kernel and module checks against the torch
# references before it).
# sm80 (2026-11-01): norm, attn and moe for qwen3_moe
# only (TARGET_FAMILIES). Qwen3-30B-A3B-Instruct-2507 on Modal's A100: the
# MoE parity gate with the three on (the arm at these defaults, an
# A100-SXM4-80GB) PASS at mean KL 1.256x the twin floor's, top-1 -0.29 pp
# (0.860x and -0.12 pp against floor A); the bench's compressed decode
# (bench/moe_cuda_ladder.py, an A100 80GB PCIe) 13.1 -> 25.4 tok/s eager
# (3,288 -> 689 kernels a step) and 58.9 -> 81.4 inside the CUDA graph.
# Dense families on sm80 keep transformers' forwards, the ones their CUDA
# graphs were verified with.
# sm80 (2026-11-02): every fusion for the Qwen3.5 MoE
# (both spellings: the checkpoint's qwen3_5_moe, the served text tree's
# qwen3_5_moe_text) and nemotron_h, deltanet and mamba among them; qwen3_moe
# has neither layer, so its sm80 posture is unchanged. The MoE parity gate
# at these defaults on an A100-SXM4-80GB: Qwen3.6-35B-A3B (norm, attn, moe,
# deltanet bound) PASS at mean KL 1.240x the twin floor's, top-1 +0.04 pp;
# Ornith-1.5-35B-A3B (an A100 80GB PCIe) 1.059x, -0.04 pp;
# NVIDIA-Nemotron-3.5-Lightning-30B-A3B (moe and mamba bound: no norm or
# attention class of its is fused) PASS at 0.951x, +0.06 pp. The bench's
# compressed decode (bench/moe_cuda_ladder.py) eager 9.2 -> 16.2 tok/s and
# 56.4 -> 83.6 inside the CUDA graph on Qwen3.6 (3,201 -> 712 kernels a
# step); 15.1 -> 19.9 and 68.0 -> 78.0 on Lightning.
DEFAULTS = {"norm": ("gfx1151", "sm80"), "attn": ("gfx1151", "sm80"), "moe": ("gfx1151", "sm80"),
            "deltanet": ("gfx1151", "sm80"), "mamba": ("gfx1151", "sm80")}
# a target whose gate covered some families only: the families (the tree's
# config.model_type) its DEFAULTS fusions are on for there. A target not
# listed (gfx1151) takes them for every family.
TARGET_FAMILIES: dict[str, frozenset] = {
    "sm80": frozenset({"qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", "nemotron_h"})}

# transformers 5.19 RMSNorm classes by forward form (fusion_kernels.NORM_*):
# PLAIN    w * (x.float() * rsqrt(mean(x^2) + eps)).to(x.dtype)
# CENTERED (x.float() * rsqrt(...) * (1 + w.float())).type_as(x)
# GATED    (w * (x.float() * rsqrt(...)).to(x.dtype)) * silu(gate.float()), .to(x.dtype)
# tests/test_fusion.py holds each class's forward to its form on the CPU.
NORM_CLASSES = {
    "Qwen3RMSNorm": "plain", "Qwen3MoeRMSNorm": "plain", "Qwen2RMSNorm": "plain",
    "Qwen3_5RMSNorm": "centered", "Qwen3_5MoeRMSNorm": "centered",
    "Qwen3_5RMSNormGated": "gated", "Qwen3_5MoeRMSNormGated": "gated",
}


# A speculative verify's rows (serving/mtp.py; docs/serve-kernels.md#the-speculative-verify)
# take each fusion's multi-row piece where that fusion is bound: the T-row
# attention (attn), the DeltaNet glue (deltanet), the experts' union route
# (moe). DRINKME_FUSED_VERIFY=0 keeps the multi-row forwards a verify took
# before them (transformers' attention and DeltaNet, the per-pair experts),
# with every one-token fusion as it is: an instrument setting, the A/B.
VERIFY_ENV = "DRINKME_FUSED_VERIFY"
_VERIFY: bool | None = None


def verify_fused() -> bool:
    """Whether a verify's rows take the fusions' multi-row pieces: unless
    DRINKME_FUSED_VERIFY is "0". Read once, then cached (tests reset
    _VERIFY)."""
    global _VERIFY
    if _VERIFY is None:
        raw = os.environ.get(VERIFY_ENV, "").strip()
        if raw and raw not in ("0", "1"):
            raise ValueError(f"{VERIFY_ENV}={raw!r}: 0 or 1")
        _VERIFY = raw != "0"
    return _VERIFY


def wanted(name: str, device: str = "cuda", family: str | None = None) -> bool:
    """Whether fusion `name` is on for `device` in a tree of `family` (its
    config.model_type): never off the accelerator; DRINKME_FUSED_<NAME>
    ("0" off, "1" on, any family); else whether the device's target is one
    of DEFAULTS[name] and, where TARGET_FAMILIES lists the target, the
    family one gated there."""
    raw = os.environ.get(ENV[name], "").strip()
    if raw and raw not in ("0", "1"):
        raise ValueError(f"{ENV[name]}={raw!r}: 0 or 1")
    if str(device).startswith("cpu"):
        return False
    if raw:
        return raw == "1"
    if not DEFAULTS[name]:
        return False
    from ..codec.swap_experts import grouped_target

    target = grouped_target()
    families = TARGET_FAMILIES.get(target)
    return target in DEFAULTS[name] and (families is None or family in families)


def _kernels():
    from . import fusion_kernels

    return fusion_kernels


def _on_accelerator(t) -> bool:
    return t.device.type != "cpu"


# ------------------------------------------------------------------ norm ---

def _eps(mod) -> float:
    eps = getattr(mod, "variance_epsilon", None)
    return float(mod.eps if eps is None else eps)


def fused_norm_forward(self, hidden_states, gate=None):
    """The bound forward of an RMSNorm in NORM_CLASSES: one fusion_kernels.
    rmsnorm launch on the accelerator, the class's own forward on the CPU or
    for a layout the kernel does not read."""
    import torch

    cls = type(self)
    if _on_accelerator(hidden_states):
        k = _kernels()
        form = NORM_CLASSES[cls.__name__]
        w = self.weight
        if form == "plain":
            out = k.rmsnorm(hidden_states, w, _eps(self), k.NORM_PLAIN,
                            out_dtype=torch.promote_types(w.dtype, hidden_states.dtype))
        elif form == "centered":
            out = k.rmsnorm(hidden_states, w, _eps(self), k.NORM_CENTERED)
        else:
            out = k.rmsnorm(hidden_states, w, _eps(self), k.NORM_GATED, gate=gate)
        if out is not None:
            return out
    if gate is None:
        return cls.forward(self, hidden_states)
    return cls.forward(self, hidden_states, gate)


def _route_norm(model) -> int:
    n = 0
    for mod in model.modules():
        if type(mod).__name__ in NORM_CLASSES and getattr(mod, "weight", None) is not None:
            if getattr(mod.forward, "__func__", None) is not fused_norm_forward:
                mod.forward = types.MethodType(fused_norm_forward, mod)
            n += 1
    return n


def _unroute_norm(model) -> None:
    for mod in model.modules():
        if getattr(mod.forward, "__func__", None) is fused_norm_forward:
            del mod.forward


# ------------------------------------------------------------- attention ---

# transformers 5.19 attention classes whose forward the fused one re-does at
# one token: q_proj / k_proj / v_proj, q_norm / k_norm per head, the rotary
# on the first cos.shape[-1] dims, the cache update, attention, o_proj. True:
# the Qwen3.5 form, whose q_proj also yields a per-head sigmoid gate on the
# attention's output ([q | gate] per head, chunked) and whose norms are
# CENTERED; False: the Qwen3 form, PLAIN norms.
ATTN_CLASSES = {"Qwen3Attention": False, "Qwen3MoeAttention": False,
                "Qwen3_5Attention": True, "Qwen3_5MoeAttention": True}
# rows a DynamicLayer's in-place buffer keeps beyond its length (the bench
# and the agreement harness decode over transformers' DynamicCache, which
# would torch.cat the whole cache every step): at least this many, or half
# the length
KV_SPARE = 256


def _kv_target(layer):
    """(keys buffer, values buffer [Hkv, cap, D] each, the row to write,
    the device counter to advance or None, a function to call after the
    write) for a cache layer the fused step writes in place, or None.
    serve's LiveStaticLayer: its own allocation, at its live length, its
    tensor counter advanced in the kernel and its int here. transformers'
    DynamicLayer: a buffer with spare rows that its keys / values become
    views of (adopted once, grown by half when full: the copy is amortized,
    where DynamicLayer.update torch.cats the whole cache every step)."""
    import torch

    from .kvcache import LiveStaticLayer

    if isinstance(layer, LiveStaticLayer):
        if layer.whole or not layer.is_initialized or layer.keys.shape[0] != 1:
            return None
        n = layer.live
        if n + 1 > layer.max_cache_len:
            return None

        def done():
            layer.live += 1
        return layer.keys[0], layer.values[0], n, layer.cumulative_length, done
    name = type(layer).__name__
    if name not in ("DynamicLayer", "LinearAttentionAndFullAttentionLayer") or not layer.is_initialized:
        return None
    keys, values = layer.keys, layer.values
    if keys is None or keys.dim() != 4 or keys.shape[0] != 1 or keys.numel() == 0:
        return None
    n = keys.shape[2]
    buf = layer.__dict__.get("_drinkme_kv")
    if buf is None or not all(_backs(b, t) for b, t in zip(buf, (keys, values))) or n + 1 > buf[0].shape[2]:
        cap = n + max(KV_SPARE, n // 2)
        buf = tuple(torch.empty((1, t.shape[1], cap, t.shape[3]), dtype=t.dtype, device=t.device)
                    for t in (keys, values))
        buf[0][:, :, :n].copy_(keys)
        buf[1][:, :, :n].copy_(values)
        layer._drinkme_kv = buf

    def done():
        layer.keys, layer.values = buf[0][:, :, :n + 1], buf[1][:, :, :n + 1]
    return buf[0][0], buf[1][0], n, None, done


def _backs(buf, t) -> bool:
    """t is buf's leading rows along dim 2 (a view _kv_target made, maybe
    cropped since)."""
    return (t.data_ptr() == buf.data_ptr() and t.stride() == buf.stride() and t.shape[:2] == buf.shape[:2]
            and t.shape[3] == buf.shape[3])


def _rows_target(self, hidden_states, position_embeddings, attention_mask, cache):
    """(keys buffer, values buffer [Hkv, cap, D], the first row to write,
    the device counter, T) for a speculative verify's T = 2..ROWS_MAX rows
    the fused T-row step serves, or None: serve's LiveStaticLayer (its live
    window, room for T rows), and the verify's own lower-right causal bias
    over exactly that window (serving/suffix_attention.trunk_mask's
    CausalBias: the one mask whose meaning the kernel reproduces)."""
    from torch.nn.attention.bias import CausalBias, CausalVariant

    from .fusion_kernels import ROWS_MAX
    from .kvcache import LiveStaticLayer

    T = hidden_states.shape[1]
    if not (2 <= T <= ROWS_MAX and verify_fused() and hidden_states.shape[0] == 1
            and _on_accelerator(hidden_states)
            and not self.training and position_embeddings is not None and cache is not None
            and isinstance(attention_mask, CausalBias) and attention_mask.variant == CausalVariant.LOWER_RIGHT
            and not getattr(cache, "offloading", False)):
        return None
    layers = getattr(cache, "layers", None)
    if layers is None or self.layer_idx >= len(layers):
        return None
    layer = layers[self.layer_idx]
    if not isinstance(layer, LiveStaticLayer) or layer.whole or not layer.is_initialized \
            or layer.keys.shape[0] != 1:
        return None
    n = layer.live
    if n + T > layer.max_cache_len or (attention_mask.seq_len_q, attention_mask.seq_len_kv) != (T, n + T):
        return None
    return layer, n, T


def _fused_attention_rows(self, hidden_states, position_embeddings, plan):
    """The fused T-row step (fusion_kernels' attention, T rows): the
    projections over the T rows (one read of each weight), the T tokens'
    norms, rotary and cache writes in one launch, the causal attention over
    the cache's grouped kv heads in one more (two past ATTN_CHUNK keys a kv
    head), the gate in its store, o_proj."""
    layer, pos, T = plan
    k = _kernels()
    gated = ATTN_CLASSES[type(self).__name__]
    D = self.head_dim
    q = self.q_proj(hidden_states).view(T, -1, (2 if gated else 1) * D)
    gate = q[:, :, D:].reshape(-1, D) if gated else None
    q = q[:, :, :D]
    kk = self.k_proj(hidden_states).view(T, -1, D)
    vv = self.v_proj(hidden_states).view(T, -1, D)
    cos, sin = position_embeddings
    form = NORM_CLASSES.get(type(self.q_norm).__name__)
    q = k.qk_rope_cache_rows(q, kk, vv, self.q_norm.weight, self.k_norm.weight, _eps(self.q_norm),
                             k.NORM_CENTERED if form == "centered" else k.NORM_PLAIN,
                             cos.reshape(T, -1), sin.reshape(T, -1), layer.keys[0], layer.values[0], pos,
                             layer.cumulative_length)
    layer.live += T
    if gated:
        # the gate rows as the kernel indexes them: one stride per (token, head) row
        gate = gate if gate.stride(0) == 2 * D else gate.contiguous()
    o = k.attn_rows(q, layer.keys[0], layer.values[0], pos, T, self.scaling, gate)
    return self.o_proj(o.view(1, T, -1)), None


def fused_attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                            cache=None, **kwargs):
    """The bound forward of an attention module in ATTN_CLASSES (module
    docstring): the fused step where it applies (one token; a speculative
    verify's T rows over serve's cache, _rows_target), the class's own
    forward everywhere else. transformers 5.26's decoder layers pass the
    cache as `cache=`; a caller's `past_key_values=` (deprecated until
    5.40) is read the same, and only `cache=` is passed on."""
    if cache is None:
        cache = kwargs.pop("past_key_values", None)
    if hidden_states.shape[1] > 1:
        rows = _rows_target(self, hidden_states, position_embeddings, attention_mask, cache)
        if rows is not None:
            return _fused_attention_rows(self, hidden_states, position_embeddings, rows)
    plan = None
    if (_on_accelerator(hidden_states) and attention_mask is None and cache is not None
            and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1 and not self.training
            and position_embeddings is not None and not getattr(cache, "offloading", False)):
        layers = getattr(cache, "layers", None)
        if layers is not None and self.layer_idx < len(layers):
            plan = _kv_target(layers[self.layer_idx])
    if plan is None:
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask,
                                  cache=cache, **kwargs)
    kbuf, vbuf, pos, counter, done = plan
    k = _kernels()
    gated = ATTN_CLASSES[type(self).__name__]
    D = self.head_dim
    q = self.q_proj(hidden_states).view(-1, (2 if gated else 1) * D)
    gate = q[:, D:] if gated else None
    q = q[:, :D]
    kk = self.k_proj(hidden_states).view(-1, D)
    vv = self.v_proj(hidden_states).view(-1, D)
    cos, sin = position_embeddings
    form = NORM_CLASSES.get(type(self.q_norm).__name__)
    q = k.qk_rope_cache(q, kk, vv, self.q_norm.weight, self.k_norm.weight, _eps(self.q_norm),
                        k.NORM_CENTERED if form == "centered" else k.NORM_PLAIN, cos.reshape(-1), sin.reshape(-1),
                        kbuf, vbuf, pos, counter)
    done()
    o = k.attn_decode(q, kbuf, vbuf, pos + 1, self.scaling, gate)
    return self.o_proj(o.view(1, 1, -1)), None


def _attn_supported(mod) -> bool:
    """The module's shapes are the fused kernels': a power-of-two head dim
    (tl.arange), PLAIN or CENTERED q/k norms sharing one eps, GQA groups
    of at most 64 query heads, no sliding window."""
    D = getattr(mod, "head_dim", 0)
    cfg = mod.config
    qn, kn = getattr(mod, "q_norm", None), getattr(mod, "k_norm", None)
    forms = {NORM_CLASSES.get(type(qn).__name__), NORM_CLASSES.get(type(kn).__name__)}
    layer_types = getattr(cfg, "layer_types", None)
    full = layer_types is None or layer_types[mod.layer_idx] == "full_attention"
    sliding = getattr(mod, "sliding_window", None) is not None and getattr(cfg, "use_sliding_window", True)
    return (D > 0 and D & (D - 1) == 0 and D <= 512 and len(forms) == 1 and forms <= {"plain", "centered"}
            and _eps(qn) == _eps(kn) and full and not sliding
            and cfg.num_attention_heads % cfg.num_key_value_heads == 0
            and cfg.num_attention_heads // cfg.num_key_value_heads <= 64)


def _route_attn(model) -> int:
    n = 0
    for mod in model.modules():
        if type(mod).__name__ in ATTN_CLASSES and _attn_supported(mod):
            if getattr(mod.forward, "__func__", None) is not fused_attention_forward:
                mod.forward = types.MethodType(fused_attention_forward, mod)
            n += 1
    return n


def _unroute_attn(model) -> None:
    for mod in model.modules():
        if getattr(mod.forward, "__func__", None) is fused_attention_forward:
            del mod.forward


# ------------------------------------------------------------------- moe ---

def fused_router_forward(self, hidden_states):
    """The bound forward of a router in moe_router.ROUTERS: at up to MC_MAX
    tokens on the accelerator, its [E, H] weight through the narrow GEMV
    (radix_ops.gemv_narrow, swap.NarrowLinear's kernel and launch) and
    fusion_kernels.router_topk; moe_router.stable_topk_forward otherwise.
    Returns (logits, weights, ids) as the stable forward does."""
    from ..codec.ops import MC_MAX
    from .moe_router import stable_topk_forward

    x = hidden_states.reshape(-1, self.hidden_dim)
    w = self.weight
    if _on_accelerator(x) and 0 < x.shape[0] <= MC_MAX and w.dtype == x.dtype and w.is_contiguous():
        from ..codec import radix_ops
        from ..codec.swap import NarrowLinear

        logits = radix_ops.gemv_narrow(w, x, None, NarrowLinear.BLOCK, NarrowLinear.NUM_WARPS)
        wts, ids = _kernels().router_topk(logits, int(self.top_k), bool(getattr(self, "norm_topk_prob", True)))
        return logits, wts, ids
    return stable_topk_forward(self, hidden_states)


def fused_sigmoid_router_forward(self, hidden_states):
    """The bound forward of a sigmoid router (NemotronHTopkRouter): at up
    to MC_MAX tokens on the accelerator, over a bf16 weight (transformers
    5.19's; 5.26 holds it in fp32, which takes the stable forward), its
    logits [T, E] in fp32 through
    the narrow GEMV (radix_ops.gemv_narrow over the bf16 [E, H] weight, the
    input widened to fp32: a bf16 x bf16 product is exact in fp32, so the
    logits are transformers' F.linear(h.float(), W.float()) up to the sum's
    order), then moe_router.sigmoid_select (the F32 bias, the stable sort,
    the normalization and scale); moe_router.stable_sigmoid_forward
    otherwise (a prefill: 8-row GEMV slices measured 1.4-4x slower than the
    fp32 GEMM at 4,096 tokens). bench/nemotron_router.py (8,192 real tokens
    of layer 1 on Lightning and Bolt): the same expert sets as
    transformers' logits on every token, the logits within 8.6e-6 / 2.6e-5,
    the whole router 147 -> 44 us a decode call on Lightning."""
    from ..codec.ops import MC_MAX
    from .moe_router import sigmoid_select, stable_sigmoid_forward

    x = hidden_states.reshape(-1, self.hidden_dim)
    w = self.weight
    if _on_accelerator(x) and 0 < x.shape[0] <= MC_MAX and w.dtype == _bfloat16() and w.is_contiguous():
        from ..codec import radix_ops
        from ..codec.swap import NarrowLinear

        logits = radix_ops.gemv_narrow(w, x.float(), None, NarrowLinear.BLOCK, NarrowLinear.NUM_WARPS)
        return (logits, *sigmoid_select(self, logits))
    return stable_sigmoid_forward(self, hidden_states)


def _bfloat16():
    import torch

    return torch.bfloat16


# moe_router's sigmoid router classes and the fused forward each takes
SIGMOID_FUSED = {"NemotronHTopkRouter": fused_sigmoid_router_forward}


def _route_moe(model) -> int:
    from ..codec.swap_experts import CompressedExperts
    from .moe_router import ROUTERS, SOFTMAX

    cls = ROUTERS.get(getattr(getattr(model, "config", None), "model_type", None))
    fwd = fused_router_forward if cls in SOFTMAX else SIGMOID_FUSED.get(cls)
    n = 0
    for mod in model.modules():
        if fwd is not None and type(mod).__name__ == cls:
            if getattr(mod.forward, "__func__", None) is not fwd:
                mod.forward = types.MethodType(fwd, mod)
            n += 1
        elif isinstance(mod, CompressedExperts) and mod.fusable():
            mod.fused = True
            n += 1
    return n


def _unroute_moe(model) -> None:
    from ..codec.swap_experts import CompressedExperts
    from .moe_router import STABLE

    fused = {fused_router_forward} | set(SIGMOID_FUSED.values())
    for mod in model.modules():
        if getattr(mod.forward, "__func__", None) in fused:
            mod.forward = types.MethodType(STABLE[type(mod).__name__], mod)
        elif isinstance(mod, CompressedExperts) and mod.__dict__.get("fused"):
            del mod.fused


# -------------------------------------------------------------- deltanet ---

# transformers 5.19 GatedDeltaNet classes whose one-token decode branch the
# fused forward re-does (the Qwen3.5 dense and MoE forwards are line for line
# the same; serving/mtp.py's CAPTURE_CLASSES)
DELTANET_CLASSES = frozenset({"Qwen3_5GatedDeltaNet", "Qwen3_5MoeGatedDeltaNet"})


def fused_deltanet_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    """The bound forward of a GatedDeltaNet in DELTANET_CLASSES: at one
    token over a previous state (transformers' decode branch), the
    projections, fusion_kernels.deltanet_conv_gates, the modeling module's
    bound recurrence (fla's: it reads the grouped key heads), the cache's
    state update and the gated norm; the class's forward everywhere else
    and whenever the route took the fusion off (self._drinkme_fused_dn:
    a capture wrapper installed later may still call this). The cache as
    fused_attention_forward takes it (`cache=`, or a caller's
    `cache_params=`)."""
    import sys

    if cache is None:
        cache = kwargs.pop("cache_params", None)
    fwd = type(self).forward
    if not (self.__dict__.get("_drinkme_fused_dn") and _on_accelerator(hidden_states) and attention_mask is None
            and cache is not None and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1):
        return fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    idx = self.layer_idx
    layer = cache.layers[idx]
    rec = getattr(sys.modules[type(self).__module__], "torch_recurrent_gated_delta_rule", None)
    if (not cache.has_previous_state(idx, state_idx=0) or getattr(layer, "record_past", False)
            or getattr(rec, "route", None) != "fla" or not layer.conv_states[0].is_contiguous()):
        return fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    k = _kernels()
    conv_state = layer.conv_states[0][0]
    mixed = self.in_proj_qkv(hidden_states).view(-1)
    z = self.in_proj_z(hidden_states)
    b = self.in_proj_b(hidden_states).view(-1)
    a = self.in_proj_a(hidden_states).view(-1)
    qkv, g, beta = k.deltanet_conv_gates(mixed, conv_state, self.conv1d.weight.view(self.conv_dim, -1), a, b,
                                         self.A_log, self.dt_bias)
    # the kernel moved the conv state in place: count the token, as 5.26's
    # causal_conv1d_forward does on its one-token path
    cache.increase_count(idx, 0)
    q = qkv[:self.key_dim].view(1, 1, self.num_k_heads, self.head_k_dim)
    kk = qkv[self.key_dim:2 * self.key_dim].view(1, 1, self.num_k_heads, self.head_k_dim)
    v = qkv[2 * self.key_dim:].view(1, 1, self.num_v_heads, self.head_v_dim)
    out, state = rec(q, kk, v, g=g.view(1, 1, -1), beta=beta.view(1, 1, -1),
                     initial_state=layer.recurrent_states[0], output_final_state=True,
                     use_qk_l2norm_in_kernel=True)
    cache.update_recurrent_state(state, idx)
    core = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core.reshape(1, 1, -1))


def _deltanet_supported(mod) -> bool:
    """The module's shapes are the fused kernel's: a bias-free depthwise
    conv over the projection's channels, silu, B = 1 state layout."""
    conv = getattr(mod, "conv1d", None)
    return (conv is not None and conv.bias is None and getattr(mod, "activation", None) == "silu"
            and tuple(conv.weight.shape[:2]) == (mod.conv_dim, 1)
            and mod.num_v_heads % mod.num_k_heads == 0)


def _wrapped_ours(mod) -> bool:
    """mod's forward is the fused one, or a wrapper installed over it that
    chains to it (serving/mtp.install_deltanet_capture's, which binds the
    previous forward as its `_orig` default)."""
    f = getattr(mod.forward, "__func__", None)
    if f is fused_deltanet_forward:
        return True
    for d in (getattr(f, "__defaults__", None) or ()):
        if getattr(d, "__func__", None) is fused_deltanet_forward:
            return True
    return False


def _route_deltanet(model) -> int:
    n = 0
    for mod in model.modules():
        if type(mod).__name__ not in DELTANET_CLASSES or not _deltanet_supported(mod):
            continue
        if "forward" not in mod.__dict__:
            mod.forward = types.MethodType(fused_deltanet_forward, mod)
        elif not _wrapped_ours(mod):
            continue  # another forward shadows the class's here: left as it is
        mod._drinkme_fused_dn = True
        n += 1
    return n


def _unroute_deltanet(model) -> None:
    for mod in model.modules():
        if mod.__dict__.get("_drinkme_fused_dn"):
            mod._drinkme_fused_dn = False
        if getattr(mod.forward, "__func__", None) is fused_deltanet_forward:
            del mod.forward


# ----------------------------------------------------------------- mamba ---

# transformers 5.19 Mamba2 mixer classes whose one-token decode branch the
# fused forward re-does (serving/mamba.MIXER_CLASSES)
MAMBA_CLASSES = frozenset({"NemotronHMamba2Mixer"})


def _float32():
    import torch

    return torch.float32


def _mamba_a(self):
    """-exp(A_log) in fp32, as the class's forward computes it every call
    (torch's exp: the same bits), kept per module and recomputed only if
    A_log's storage or version moved. An inference tensor (a tree loaded
    under torch.inference_mode(), as the bench's arms are: arms.run_arms)
    has no version counter, and torch refuses to write one outside
    inference mode; no drinkme path writes a parameter after its load, so
    its storage alone keys it."""
    import torch

    a = self.A_log
    key = (a.data_ptr(), None if a.is_inference() else a._version)
    held = self.__dict__.get("_drinkme_A")
    if held is None or held[0] != key:
        held = (key, (-torch.exp(self.A_log.float())).contiguous())
        self._drinkme_A = held
    return held[1]


def fused_mamba_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    """The bound forward of a Mamba2 mixer in MAMBA_CLASSES: at one token
    over a previous state (the class's decode branch: transformers passes no
    mask at T = 1), in_proj, fusion_kernels.mamba_conv_update, mamba_ssu
    and mamba_gated_norm over the cache layer's own conv and recurrent
    states (updated in place, as the class's torch path updates them), then
    out_proj; the class's forward everywhere else and whenever the route
    took the fusion off (self._drinkme_fused_mamba). The cache as
    fused_attention_forward takes it (`cache=`, or a caller's
    `cache_params=`)."""
    if cache is None:
        cache = kwargs.pop("cache_params", None)
    fwd = type(self).forward
    if not (self.__dict__.get("_drinkme_fused_mamba") and _on_accelerator(hidden_states) and attention_mask is None
            and cache is not None and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1
            and not self.training):
        return fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    idx = self.layer_idx
    if not cache.has_previous_state(idx):
        return fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    layer = cache.layers[idx]
    conv, rec = layer.conv_states[0], layer.recurrent_states[0]
    if (getattr(layer, "record_past", False) or not conv.is_contiguous() or not rec.is_contiguous()
            or rec.dtype != _float32()):
        return fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    k = _kernels()
    di, cd, H = self.intermediate_size, self.conv_dim, self.num_heads
    gn = self.n_groups * self.ssm_state_size
    pv = self.in_proj(hidden_states).reshape(-1)
    gate, xbc, dt = pv[:di], pv[di:di + cd], pv[di + cd:]
    xbc = k.mamba_conv_update(xbc, conv.view(cd, -1), self.conv1d.weight.view(cd, -1), self.conv1d.bias)
    cache.increase_count(idx, 0)  # the conv state moved in place (fused_deltanet_forward)
    y = k.mamba_ssu(rec.view(H, self.head_dim, self.ssm_state_size), xbc[:di], dt, self.dt_bias, _mamba_a(self),
                    xbc[di:di + gn], xbc[di + gn:], self.D)
    yn = k.mamba_gated_norm(y, gate, self.norm.weight, self.norm.variance_epsilon, self.norm.group_size)
    return self.out_proj(yn.view(1, 1, -1))


def _mamba_supported(mod) -> bool:
    """The module's shapes are the fused kernels': a depthwise conv over
    the x|B|C channels with silu, a power-of-two state width and norm group
    (tl.arange), the gated norm's weight."""
    conv = getattr(mod, "conv1d", None)
    norm = getattr(mod, "norm", None)
    N, gs = getattr(mod, "ssm_state_size", 0), getattr(norm, "group_size", 0)
    return (conv is not None and norm is not None and getattr(mod, "activation", None) == "silu"
            and tuple(conv.weight.shape[:2]) == (mod.conv_dim, 1) and conv.groups == mod.conv_dim
            and N > 0 and N & (N - 1) == 0 and gs > 0 and gs & (gs - 1) == 0
            and mod.intermediate_size % gs == 0 and mod.num_heads % mod.n_groups == 0
            and getattr(norm, "weight", None) is not None)


def _route_mamba(model) -> int:
    n = 0
    for mod in model.modules():
        if type(mod).__name__ not in MAMBA_CLASSES or not _mamba_supported(mod):
            continue
        if "forward" not in mod.__dict__:
            mod.forward = types.MethodType(fused_mamba_forward, mod)
        elif getattr(mod.forward, "__func__", None) is not fused_mamba_forward:
            continue  # another forward shadows the class's here: left as it is
        mod._drinkme_fused_mamba = True
        n += 1
    return n


def _unroute_mamba(model) -> None:
    for mod in model.modules():
        if mod.__dict__.get("_drinkme_fused_mamba"):
            mod._drinkme_fused_mamba = False
        if getattr(mod.forward, "__func__", None) is fused_mamba_forward:
            del mod.forward


# ----------------------------------------------------------------- route ---

def route(model, device: str) -> list[str]:
    """Bind every wanted fusion the tree has on `device` (none on the CPU)
    and undo any unwanted one a previous call bound; one boot-log line when
    anything is fused. Returns the fusions now bound, in FUSIONS order."""
    modules = getattr(model, "modules", None)  # a stub tree (tests) has none
    if modules is None:
        return []
    family = getattr(getattr(model, "config", None), "model_type", None)
    done, said = [], []
    for name in FUSIONS:
        installer, uninstaller = _ROUTES[name]
        if wanted(name, device, family):
            n = installer(model)
            if n:
                done.append(name)
                said.append(f"{name} ({n} x)")
        else:
            uninstaller(model)
    if said:
        print(f"[drinkme] fused: {', '.join(said)} — one Triton launch per fused chain "
              f"({', '.join(f'{ENV[n]}=0' for n in done)} for transformers' forward)", flush=True)
    return done


_ROUTES = {"norm": (_route_norm, _unroute_norm), "attn": (_route_attn, _unroute_attn),
           "moe": (_route_moe, _unroute_moe), "deltanet": (_route_deltanet, _unroute_deltanet),
           "mamba": (_route_mamba, _unroute_mamba)}
