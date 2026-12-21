"""Candidate one-token Mamba2 decode kernels for nemotron_h: a
scoping instrument's kernels, measured by bench/nemotron_mamba.py, for N3
to promote into serving/ if it takes them. Nothing in src/ imports this.

transformers 5.19's NemotronHMamba2Mixer decodes one token on ROCm through
its torch fallbacks (models/nemotron_h/modeling_nemotron_h.py: mamba_ssm
and causal_conv1d are not installed here): causal_conv1d_update (cat, state
copy, a MIOpen depthwise conv, silu), mamba2_selective_state_update (about
twenty elementwise ops over [H, P, N] plus a bmm) and Zamba2RMSNormGated.
These replace each with one launch:

  conv_update      the conv state shifts left and takes the new column (in
                   place), the 4-tap depthwise conv, the bias and silu
  ssu              the selective state update: dt + dt_bias, softplus,
                   dA = exp(dt * A), the state read once and written once,
                   y = state . C, the D skip
  gated_norm       Zamba2RMSNormGated: x * silu(z), the group RMS, the weight

Each takes MODE:

  MATCH  the fallback's own roundings: every intermediate the torch chain
         rounds to bf16 is rounded to bf16 at the same point, every fp32 one
         stays fp32, and products and sums the chain computes as separate
         kernels are not contracted into FMAs (launched with fp fusion off),
         so what can move is a reduction's order (the bmm's sum over N, the
         norm's sum of squares, the conv's four taps) and a transcendental's
         last bit (exp, log1p, rsqrt: libdevice's, the functions torch's
         ROCm kernels call)
  FP32   mamba_ssm's arithmetic (selective_state_update's Triton kernel and
         rmsnorm_fn, the path NVIDIA's CUDA code and Megatron-LM training
         run): the bf16 inputs widened once, everything fp32 to the one
         rounding of each output; causal_conv1d's kernel likewise

dt is never clamped: time_step_limit (0, inf) on every mixer, the decision
of 2026-10-23, which is also what transformers' own decode update computes.

The algorithm of ssu is mamba_ssm's _selective_scan_update_kernel
(state-spaces/mamba, Apache-2.0: one program per head and block of head-dim
rows, the whole state width at once, dt / A / D tied across the head's
rows); this is a re-implementation written against transformers' fallback,
no mamba_ssm source was on this machine. A promotion into src/ should carry
the attribution.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

MATCH, FP32 = 0, 1
MODES = {"match": MATCH, "fp32": FP32}


@triton.jit
def _silu_f32(y):
    """torch's silu over fp32 (ATen's silu_kernel: x / (1 + exp(-x)))."""
    return y / (1.0 + libdevice.exp(-y))


@triton.jit
def _conv_update(x, state, w, bias, out, C, KS: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr,
                 HAS_BIAS: tl.constexpr):
    """One token: program i takes channels [i * BLOCK, (i + 1) * BLOCK) of
    x [C] (the in_proj output's x|B|C slice, unit stride). The conv state
    [C, KS] shifts left and takes x as its last column, in place
    (causal_conv1d_update's conv_state.copy_), and the depthwise conv's one
    output is sum_j w[c, j] * state[c, j] over the new state.
      MATCH  the sum in fp32, rounded to bf16 (the conv's output dtype), the
             bias added and rounded (the conv's separate bias add), silu
             rounded
      FP32   sum + bias in fp32, silu, one rounding (causal_conv1d's kernel)"""
    i = tl.program_id(0)
    c = i * BLOCK + tl.arange(0, BLOCK)
    cm = c < C
    dt = out.dtype.element_ty
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(KS):
        if j < KS - 1:
            s = tl.load(state + c.to(tl.int64) * KS + j + 1, mask=cm, other=0.0)
        else:
            s = tl.load(x + c, mask=cm, other=0.0)
        tl.store(state + c.to(tl.int64) * KS + j, s, mask=cm)
        acc += tl.load(w + c.to(tl.int64) * KS + j, mask=cm, other=0.0).to(tl.float32) * s.to(tl.float32)
    if MODE == 0:
        y = acc.to(dt).to(tl.float32)
        if HAS_BIAS:
            y = (y + tl.load(bias + c, mask=cm, other=0.0).to(tl.float32)).to(dt).to(tl.float32)
        y = _silu_f32(y)
    else:
        if HAS_BIAS:
            acc += tl.load(bias + c, mask=cm, other=0.0).to(tl.float32)
        y = acc * tl.sigmoid(acc)
    tl.store(out + c, y.to(dt), mask=cm)


def conv_update(x, state, weight, bias=None, mode: int = MATCH):
    """The conv's output [C] in x's dtype for one token: x [C] (any view
    with unit stride), state the layer's conv state [C, KS] (contiguous;
    shifted in place), weight [C, KS]. One launch."""
    C, KS = state.shape
    out = torch.empty(C, dtype=x.dtype, device=x.device)
    block = 1024
    _conv_update[(triton.cdiv(C, block),)](x, state, weight, bias if bias is not None else weight, out, C,
                                           KS=KS, BLOCK=block, MODE=mode, HAS_BIAS=bias is not None,
                                           num_warps=4, enable_fp_fusion=mode == FP32)
    return out


@triton.jit
def _ssu(state, x, dt, dt_bias, A, Bm, Cm, D, out, P, HPG, N: tl.constexpr, BP: tl.constexpr,
         MODE: tl.constexpr):
    """Program (pm, h): head h's head-dim rows [pm * BP, (pm + 1) * BP) of
    the fp32 state [H, P, N], read once and written once. x [H * P], dt [H]
    and dt_bias [H] in the model's dtype, A [H] fp32 (= -exp(A_log)), D [H],
    B and C [G * N] (group g = h // HPG), out [H * P].
      MATCH  mamba2_selective_state_update's torch chain: dt + dt_bias and
             softplus rounded to bf16; dA = exp(fp32(dt) * A) fp32; dB = dt *
             B and dB * x each rounded to bf16; state * dA then + dB * x in
             fp32 (two roundings, no FMA); y = bf16(state) . C summed in fp32
             and rounded (the bmm); x * D rounded, y + x * D rounded
      FP32   _selective_scan_update_kernel: dt + dt_bias, softplus, exp, the
             update and the dot all fp32, y + x * D rounded once"""
    pm = tl.program_id(0)
    h = tl.program_id(1)
    p = pm * BP + tl.arange(0, BP)
    n = tl.arange(0, N)
    pmask = p < P
    g = h // HPG
    bf = out.dtype.element_ty
    sp_ = state + (h.to(tl.int64) * P + p[:, None]) * N + n[None, :]
    s = tl.load(sp_, mask=pmask[:, None], other=0.0)
    xv = tl.load(x + h * P + p, mask=pmask, other=0.0).to(tl.float32)
    d0 = tl.load(dt + h).to(tl.float32)
    db = tl.load(dt_bias + h).to(tl.float32)
    a = tl.load(A + h).to(tl.float32)
    bv = tl.load(Bm + g * N + n).to(tl.float32)
    cv = tl.load(Cm + g * N + n).to(tl.float32)
    dv = tl.load(D + h).to(tl.float32)
    if MODE == 0:
        d = (d0 + db).to(bf).to(tl.float32)
        sp = tl.where(d > 20.0, d, libdevice.log1p(libdevice.exp(d))).to(bf).to(tl.float32)
        dA = libdevice.exp(sp * a)
        dB = (sp * bv).to(bf).to(tl.float32)
        dBx = (dB[None, :] * xv[:, None]).to(bf).to(tl.float32)
        ns = s * dA + dBx
        tl.store(sp_, ns, mask=pmask[:, None])
        y = tl.sum(ns.to(bf).to(tl.float32) * cv[None, :], axis=1).to(bf).to(tl.float32)
        y = y + (xv * dv).to(bf).to(tl.float32)
    else:
        d = d0 + db
        sp = tl.where(d > 20.0, d, libdevice.log1p(libdevice.exp(d)))
        dA = libdevice.exp(sp * a)
        ns = s * dA + (bv * sp)[None, :] * xv[:, None]
        tl.store(sp_, ns, mask=pmask[:, None])
        y = tl.sum(ns * cv[None, :], axis=1) + xv * dv
    tl.store(out + h * P + p, y.to(bf), mask=pmask)


def ssu(state, x, dt, dt_bias, A, B, C, D, mode: int = MATCH, bp: int = 16, num_warps: int = 4):
    """y [H * P] in x's dtype for one token, the fp32 state [H, P, N]
    updated in place: x [H * P], dt / dt_bias / D [H] (model dtype), A [H]
    fp32, B / C [G * N]. One launch of cdiv(P, bp) x H programs."""
    H, P, N = state.shape
    G = B.numel() // N
    out = torch.empty(H * P, dtype=x.dtype, device=x.device)
    _ssu[(triton.cdiv(P, bp), H)](state, x, dt, dt_bias, A, B, C, D, out, P, H // G, N=N, BP=bp, MODE=mode,
                                  num_warps=num_warps, enable_fp_fusion=mode == FP32)
    return out


@triton.jit
def _gated_norm(x, z, w, out, eps, GS: tl.constexpr, MODE: tl.constexpr):
    """Program (t, g): row t's group g of GS channels.
      MATCH  Zamba2RMSNormGated: h = fp32(x) * silu(fp32(z)); h * rsqrt(mean
             (h^2) + eps), rounded to bf16, times the bf16 weight, rounded
      FP32   mamba_ssm's rmsnorm_fn (z, norm_before_gate=False, group_size):
             the same in fp32 to one rounding"""
    t = tl.program_id(0)
    g = tl.program_id(1)
    G = tl.num_programs(1)
    col = tl.arange(0, GS)
    base = (t.to(tl.int64) * G + g) * GS
    bf = out.dtype.element_ty
    xv = tl.load(x + base + col).to(tl.float32)
    zv = tl.load(z + base + col).to(tl.float32)
    hv = xv * _silu_f32(zv)
    var = tl.sum(hv * hv, axis=0) / GS
    hv = hv * libdevice.rsqrt(var + eps)
    wv = tl.load(w + g * GS + col).to(tl.float32)
    if MODE == 0:
        y = wv * hv.to(bf).to(tl.float32)
    else:
        y = wv * hv
    tl.store(out + base + col, y.to(bf))


def gated_norm(x, z, weight, eps: float, group_size: int, mode: int = MATCH):
    """[T, D] in x's dtype: x and z [T, D] contiguous (z may be a row-strided
    view: it is copied if not contiguous), weight [D]. One launch of T x
    D / group_size programs."""
    T = x.numel() // weight.numel()
    Dm = weight.numel()
    x = x.reshape(T, Dm)
    z = z.reshape(T, Dm)
    if not z.is_contiguous():
        z = z.contiguous()
    out = torch.empty((T, Dm), dtype=x.dtype, device=x.device)
    _gated_norm[(T, Dm // group_size)](x, z, weight, out, float(eps), GS=group_size, MODE=mode,
                                       num_warps=4, enable_fp_fusion=mode == FP32)
    return out
