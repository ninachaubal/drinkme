"""The MoE ROUTER's top-k on Metal: one launch over a layer's router logits,
the selection serving/moe_router.py's stable_topk_forward makes on the torch
runtime (transformers 5.19 Qwen3MoeTopKRouter with a stable sort in place
of torch.topk):

  logits   bf16 [T, E], x @ W.T over the router's bare [E, H] weight (the
           caller's mx.matmul: one rounding, as F.linear)
  probs    fp32 softmax over E: exp(l - max) / sum, the sum over the
           threadgroup in a fixed order (deterministic run to run)
  select   the k largest probabilities, descending; at an exact tie the
           LOWER expert id first (torch.sort(stable=True) over descending
           values: moe_router's module docstring says why a tie must not
           be left to the sort)
  weights  the k probabilities renormalised by their fp32 sum in slot order
           when norm_topk_prob (qwen3_moe's config; Qwen3_5MoeTopKRouter
           always), then rounded once to bf16, the router's output dtype

One threadgroup of TPG threads per token, each thread holding NPER of the E
probabilities in registers; the k selections are k argmax reductions over
the threadgroup (SIMD shuffles, then the SIMD groups' winners in group
order). Replaces mlx-lm's softmax + argpartition + take + sum + divide (five
launches, an unordered top-k and a bf16 renormalisation) with one, on every
codec arm of serving/experts_mlx.py.

reference() is the same selection in numpy (the reference path's router,
and the kernel's oracle in tests/test_metal_router.py): float64-free, the
same fp32 arithmetic up to the order of the softmax's sum.

THE SIGMOID ROUTER (sigmoid_topk; nemotron_h): moe_router.stable_sigmoid_
forward, transformers 5.19 NemotronHTopkRouter's selection with a stable
sort:

  logits   fp32 [T, E], fp32 x times the fp32 [E, H] weight (the caller's
           mx.matmul over fp32 copies, as F.linear over .float() copies)
  scores   sigmoid of each logit, fp32
  select   the k largest scores + the fp32 e_score_correction_bias,
           descending, the lower expert id first at an exact tie
  weights  the k UNBIASED scores, over their fp32 sum in slot order + 1e-20
           when norm_topk_prob, times routed_scaling_factor; fp32 out

One threadgroup per token, as topk. n_group > 1 (the group mask) is not
here: both Nemotron 3.5 checkpoints have n_group = 1, where the mask keeps
every expert; the caller refuses a config with groups by name.

NaN. A NaN compares false with everything, so a row whose probabilities
(any NaN or infinite logit makes a softmax row all NaN) or choices are NaN
would leave the selection at no expert: an id of 0xFFFFFFFF or past E,
which every expert kernel would read out of bounds. Both selections rank a
NaN below every number and above a taken or absent expert, the lower id
first, as reference() and sigmoid_reference()'s stable argsort places NaN
last. An all-NaN softmax row picks experts 0..k-1 with NaN weights, as
moe_router.stable_topk_forward does on the torch runtime. The NaN test is
on the bits (fast math may fold `x != x`); a row without NaN selects the
same bits as before.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import gemv_radix

TPG = 256          # threads per threadgroup (one token)
KMAX = 32          # the most experts a token routes to that one launch holds
EMAX = 2048        # the most experts (NPER = ceil(E / TPG) registers a thread)

_SOURCE = r"""
    const uint E = params[0];
    const uint K = params[1];
    const uint NORM = params[2];
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const uint NSG = (uint)TPG / 32u;
    threadgroup float rv[32];
    threadgroup uint ri[32];
    threadgroup float selv[KMAX];
    threadgroup uint seli[KMAX];
    const device ushort* l16 = (const device ushort*)logits + (ulong)t * (ulong)E;
    float v[NPER];
    float m = -INFINITY;
    for (uint j = 0u; j < (uint)NPER; ++j) {
        uint e = tid + j * (uint)TPG;
        v[j] = e < E ? as_type<float>(((uint)l16[e]) << 16) : -INFINITY;
        m = max(m, v[j]);
    }
    m = simd_max(m);
    if (lane == 0u) { rv[sg] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = rv[0];
    for (uint g = 1u; g < NSG; ++g) { m = max(m, rv[g]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint j = 0u; j < (uint)NPER; ++j) {
        uint e = tid + j * (uint)TPG;
        if (e < E) { v[j] = metal::precise::exp(v[j] - m); s += v[j]; }
    }
    s = simd_sum(s);
    if (lane == 0u) { rv[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint g = 0u; g < NSG; ++g) { s += rv[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < (uint)NPER; ++j) {
        uint e = tid + j * (uint)TPG;
        v[j] = e < E ? v[j] / s : -1.0f;      // a probability is >= 0; -1 is no expert
    }
    for (uint k = 0u; k < K; ++k) {
        float bv = -2.0f;
        uint bi = 0xFFFFFFFFu;
        for (uint j = 0u; j < (uint)NPER; ++j) {          // ids ascend with j: > keeps the lower at a tie
            // a NaN probability (module docstring, NaN) ranks -0.5: below every
            // probability, above a taken or absent expert; tested on the bits
            float c = (as_type<uint>(v[j]) & 0x7FFFFFFFu) > 0x7F800000u ? -0.5f : v[j];
            if (c > bv) { bv = c; bi = tid + j * (uint)TPG; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { rv[sg] = bv; ri[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bv = rv[0];
        bi = ri[0];
        for (uint g = 1u; g < NSG; ++g) {
            if (rv[g] > bv || (rv[g] == bv && ri[g] < bi)) { bv = rv[g]; bi = ri[g]; }
        }
        if (tid == 0u) { selv[k] = bv < 0.0f ? as_type<float>(0x7FC00000u) : bv; seli[k] = bi; }
        for (uint j = 0u; j < (uint)NPER; ++j) {
            if (tid + j * (uint)TPG == bi) { v[j] = -1.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < K; ++k) { tot += selv[k]; }
        for (uint k = 0u; k < K; ++k) {
            float w = NORM != 0u ? selv[k] / tot : selv[k];
            ids[(ulong)t * K + k] = seli[k];
            ((device ushort*)wts)[(ulong)t * K + k] = (ushort)rx_bf16_bits(w);
        }
    }
"""

# the sigmoid router (module docstring, THE SIGMOID ROUTER): params = [E, K,
# NORM, the scaling factor's fp32 bits]; `choice` holds score + bias, -inf
# once taken (a score is finite, so a taken expert never wins again)
_SIGMOID_SOURCE = r"""
    const uint E = params[0];
    const uint K = params[1];
    const uint NORM = params[2];
    const float SCALE = as_type<float>(params[3]);
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const uint NSG = (uint)TPG / 32u;
    threadgroup float rv[32];
    threadgroup uint ri[32];
    threadgroup float rs[32];
    threadgroup float selv[KMAX];
    threadgroup uint seli[KMAX];
    const device float* lt = logits + (ulong)t * (ulong)E;
    float sc[NPER];
    float ch[NPER];
    for (uint j = 0u; j < (uint)NPER; ++j) {
        uint e = tid + j * (uint)TPG;
        if (e < E) {
            float s = 1.0f / (1.0f + metal::precise::exp(-lt[e]));
            sc[j] = s;
            ch[j] = s + bias[e];
        } else {
            sc[j] = 0.0f;
            ch[j] = -INFINITY;
        }
    }
    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        float bs = 0.0f;
        for (uint j = 0u; j < (uint)NPER; ++j) {          // ids ascend with j: > keeps the lower at a tie
            // a NaN choice (module docstring, NaN) ranks -FLT_MAX: below every
            // finite choice, above a taken or absent expert; tested on the bits
            float c = (as_type<uint>(ch[j]) & 0x7FFFFFFFu) > 0x7F800000u ? -FLT_MAX : ch[j];
            if (c > bv) { bv = c; bi = tid + j * (uint)TPG; bs = sc[j]; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            float os = simd_shuffle_xor(bs, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0u) { rv[sg] = bv; ri[sg] = bi; rs[sg] = bs; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bv = rv[0];
        bi = ri[0];
        bs = rs[0];
        for (uint g = 1u; g < NSG; ++g) {
            if (rv[g] > bv || (rv[g] == bv && ri[g] < bi)) { bv = rv[g]; bi = ri[g]; bs = rs[g]; }
        }
        if (tid == 0u) { selv[k] = bs; seli[k] = bi; }
        for (uint j = 0u; j < (uint)NPER; ++j) {
            if (tid + j * (uint)TPG == bi) { ch[j] = -INFINITY; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < K; ++k) { tot += selv[k]; }
        for (uint k = 0u; k < K; ++k) {
            float w = NORM != 0u ? selv[k] / (tot + 1e-20f) : selv[k];
            ids[(ulong)t * K + k] = seli[k];
            wts[(ulong)t * K + k] = w * SCALE;
        }
    }
"""

_KERNEL: dict = {}
_PARAMS: dict = {}


def _kernel(kind: str = "softmax"):
    if kind not in _KERNEL:
        if kind == "softmax":
            k = mx.fast.metal_kernel(name="drinkme_router_topk", input_names=["logits", "params"],
                                     output_names=["ids", "wts"], header=gemv_radix._HEADER, source=_SOURCE)
        else:
            k = mx.fast.metal_kernel(name="drinkme_router_sigmoid_topk", input_names=["logits", "bias", "params"],
                                     output_names=["ids", "wts"], source=_SIGMOID_SOURCE)
        _KERNEL[kind] = k
    return _KERNEL[kind]


def _check(E: int, k: int) -> None:
    if not 1 <= k <= min(KMAX, E):
        raise ValueError(f"router: top-{k} of {E} experts (1 <= k <= {KMAX} and k <= E)")
    if E > EMAX:
        raise ValueError(f"router: {E} experts; one launch holds {EMAX}")


def topk(logits: mx.array, k: int, norm: bool = True) -> tuple[mx.array, mx.array]:
    """logits bf16 [T, E] -> (ids uint32 [T, k], weights bf16 [T, k]),
    UNEVALUATED: the module docstring's selection, one launch."""
    if logits.dtype != mx.bfloat16 or logits.ndim != 2:
        raise ValueError(f"router: logits are {logits.dtype} {logits.shape}, want bf16 [T, E]")
    T, E = (int(v) for v in logits.shape)
    _check(E, k)
    key = (E, k, bool(norm))
    p = _PARAMS.get(key)
    if p is None:
        p = _PARAMS[key] = mx.array(np.array([E, k, int(bool(norm)), 0, 0, 0, 0, 0], np.uint32))
    ids, wts = _kernel("softmax")(inputs=[logits, p],
                         template=[("TPG", TPG), ("NPER", -(-E // TPG)), ("KMAX", KMAX)],
                         output_shapes=[(T, k), (T, k)], output_dtypes=[mx.uint32, mx.bfloat16],
                         grid=(T * TPG, 1, 1), threadgroup=(TPG, 1, 1))
    return ids, wts


def sigmoid_topk(logits: mx.array, bias: mx.array, k: int, norm: bool, scale: float) -> tuple[mx.array, mx.array]:
    """logits fp32 [T, E], bias fp32 [E] (e_score_correction_bias) -> (ids
    uint32 [T, k], weights fp32 [T, k]), UNEVALUATED: THE SIGMOID ROUTER's
    selection (module docstring), one launch."""
    if logits.dtype != mx.float32 or logits.ndim != 2:
        raise ValueError(f"router: logits are {logits.dtype} {logits.shape}, want float32 [T, E]")
    T, E = (int(v) for v in logits.shape)
    if bias.dtype != mx.float32 or tuple(bias.shape) != (E,):
        raise ValueError(f"router: bias is {bias.dtype} {bias.shape}, want float32 [{E}]")
    _check(E, k)
    key = ("sigmoid", E, k, bool(norm), float(scale))
    p = _PARAMS.get(key)
    if p is None:
        bits = int(np.array([scale], np.float32).view(np.uint32)[0])
        p = _PARAMS[key] = mx.array(np.array([E, k, int(bool(norm)), bits, 0, 0, 0, 0], np.uint32))
    ids, wts = _kernel("sigmoid")(inputs=[logits, gemv_radix._bound(bias), p],
                                  template=[("TPG", TPG), ("NPER", -(-E // TPG)), ("KMAX", KMAX)],
                                  output_shapes=[(T, k), (T, k)], output_dtypes=[mx.uint32, mx.float32],
                                  grid=(T * TPG, 1, 1), threadgroup=(TPG, 1, 1))
    return ids, wts


def sigmoid_reference(logits, bias, k: int, norm: bool, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """sigmoid_topk's selection in numpy over fp32 logits [T, E] and an fp32
    bias [E]: (ids uint32 [T, k], weights float32 [T, k]). The reference
    path's router."""
    lg = np.asarray(logits, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    T, E = lg.shape
    _check(E, k)
    sc = (np.float32(1.0) / (np.float32(1.0) + np.exp(-lg, dtype=np.float32))).astype(np.float32)
    ch = (sc + b).astype(np.float32)
    ids = np.argsort(-ch, axis=-1, kind="stable")[:, :k].astype(np.uint32)
    top = np.take_along_axis(sc, ids.astype(np.int64), axis=-1)
    if norm:
        tot = np.zeros((T, 1), np.float32)
        for s in range(k):
            tot[:, 0] += top[:, s]
        top = (top / (tot + np.float32(1e-20))).astype(np.float32)
    return ids, (top * np.float32(scale)).astype(np.float32)


def reference(logits, k: int, norm: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The same selection in numpy over bf16 logits [T, E] (an mx array, or
    their uint16 bit patterns): (ids uint32 [T, k], weights as bf16 bit
    patterns uint16 [T, k]). The reference path's router."""
    if isinstance(logits, mx.array):
        bits = np.array(logits.astype(mx.bfloat16).view(mx.uint16))
    else:
        bits = np.asarray(logits, dtype=np.uint16)
    lg = (bits.astype(np.uint32) << 16).view(np.float32).reshape(bits.shape)
    T, E = lg.shape
    _check(E, k)
    e = np.exp(lg - lg.max(axis=-1, keepdims=True), dtype=np.float32)
    p = (e / e.sum(axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)
    ids = np.argsort(-p, axis=-1, kind="stable")[:, :k].astype(np.uint32)
    top = np.take_along_axis(p, ids.astype(np.int64), axis=-1)
    if norm:
        tot = np.zeros((T, 1), np.float32)
        for s in range(k):
            tot[:, 0] += top[:, s]
        top = (top / tot).astype(np.float32)
    return ids, _bf16_bits(top)


def _bf16_bits(a: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bit patterns, round to nearest even (rx_bf16_bits)."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
