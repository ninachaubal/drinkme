"""The fused decode kernels serving/fusion.py binds into transformers'
forwards: each replaces a chain of small torch launches with one Triton
launch. Imports triton, so fusion.py imports it lazily (as swap.py binds
codec/radix_ops.py).

Each kernel keeps the chain's own roundings: an intermediate the torch chain
rounds to bf16 is rounded to bf16 here at the same point, and an fp32 one
stays fp32, so the only arithmetic that moves is a reduction's order (the
RMSNorm's sum of squares) and a transcendental's last bit (rsqrt, exp). The
parity gate (bench/moe_agreement.py) is what holds a fused route to the
model; tests/test_fusion.py pins each kernel to the module forward it
replaces on the CPU under the Triton interpreter.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# the RMSNorm forms (fusion.NORM_CLASSES says which class is which, by its
# transformers 5.19 forward):
#   PLAIN     Qwen3RMSNorm & co: w * (x * rsqrt(mean(x^2) + eps)).to(x.dtype),
#             the product in the promoted dtype of w and x
#   CENTERED  Qwen3_5RMSNorm & co: (x * rsqrt(...) * (1 + w.float())).type_as(x),
#             fp32 to the one rounding
#   GATED     Qwen3_5RMSNormGated: h = w * (x * rsqrt(...)).to(x.dtype) (the
#             promoted dtype), then (h * silu(gate.float())).to(x.dtype)
NORM_PLAIN, NORM_CENTERED, NORM_GATED = 0, 1, 2


@triton.jit
def _silu(x):
    """torch's silu on fp32, x / (1 + exp(-x))."""
    return x / (1.0 + tl.exp(-x))


@triton.jit(do_not_specialize=["rows_per_group", "x_group", "x_row"])
def _rmsnorm(x, w, out, gate, rows_per_group, x_group, x_row, D, eps, inv_d,
             BLOCK: tl.constexpr, MODE: tl.constexpr, ROUND_HW: tl.constexpr):
    """One program per row: row i of x is at x + (i // rows_per_group) *
    x_group + (i % rows_per_group) * x_row (a view's two leading strides
    folded: q_norm's input is a [T, H, D] view of q_proj's output, every
    head's row strided), out and gate contiguous [rows, D]. ROUND_HW: the
    gated form's w * h product is rounded to x's dtype (w and x both bf16:
    the promoted dtype is x's), not kept fp32 (an fp32 weight)."""
    i = tl.program_id(0)
    src = x + (i // rows_per_group).to(tl.int64) * x_group + (i % rows_per_group).to(tl.int64) * x_row
    col = tl.arange(0, BLOCK)
    inb = col < D
    v = tl.load(src + col, mask=inb, other=0.0).to(tl.float32)
    # torch's mean: the fp32 sum times 1/D
    var = tl.sum(v * v, axis=0) * inv_d
    h = v * tl.math.rsqrt(var + eps)
    wv = tl.load(w + col, mask=inb, other=0.0).to(tl.float32)
    if MODE == 1:
        y = h * (1.0 + wv)
    else:
        # .to(input dtype), then the weight's product (rounded at the store,
        # or here for the gated form's intermediate)
        hb = h.to(x.dtype.element_ty).to(tl.float32)
        y = wv * hb
        if MODE == 2:
            if ROUND_HW:
                y = y.to(x.dtype.element_ty).to(tl.float32)
            g = tl.load(gate + i.to(tl.int64) * D + col, mask=inb, other=0.0).to(tl.float32)
            y = y * _silu(g)
    tl.store(out + i.to(tl.int64) * D + col, y.to(out.dtype.element_ty), mask=inb)


def _rows_view(x: torch.Tensor):
    """(rows, rows_per_group, group stride, row stride) of x's leading dims,
    or None when they do not fold into two strides with the last dim
    contiguous (the caller then runs the module's own forward)."""
    if x.dim() == 0 or x.stride(-1) != 1:
        return None
    D = x.shape[-1]
    rows = x.numel() // D if D else 0
    lead = [(int(s), int(st)) for s, st in zip(x.shape[:-1], x.stride()[:-1]) if s != 1]
    if not lead:
        return rows, 1, 0, D
    if len(lead) == 1:
        return rows, rows, 0, lead[0][1]
    # every dim but the innermost leading one must fold into the one above it
    inner_size, inner_stride = lead[-1]
    for k in range(len(lead) - 2):
        if lead[k][1] != lead[k + 1][0] * lead[k + 1][1]:
            return None
    return rows, inner_size, lead[-2][1], inner_stride


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, mode: int,
            gate: torch.Tensor | None = None, out_dtype: torch.dtype | None = None):
    """The fused RMSNorm over x's last dim (module docstring's forms), or
    None when x's layout is not one this kernel reads (the caller falls
    back to the module's forward). `out_dtype`: the chain's result dtype."""
    v = _rows_view(x)
    if v is None or weight.stride(-1) != 1 or weight.dim() != 1:
        return None
    rows, per, gstride, rstride = v
    D = x.shape[-1]
    out = torch.empty(x.shape, dtype=out_dtype or x.dtype, device=x.device)
    if rows == 0:
        return out
    g = out
    if mode == NORM_GATED:
        if gate is None or gate.numel() != x.numel():
            return None
        g = gate.contiguous()
    block = triton.next_power_of_2(D)
    warps = 1 if block <= 256 else 2 if block <= 1024 else 4 if block <= 4096 else 8
    round_hw = mode == NORM_GATED and torch.promote_types(weight.dtype, x.dtype) == x.dtype \
        and x.dtype != torch.float32
    _rmsnorm[(rows,)](x, weight, out, g, per, gstride, rstride, D, float(eps), 1.0 / D,
                      BLOCK=block, MODE=mode, ROUND_HW=round_hw, num_warps=warps)
    return out


# ------------------------------------------------------------- attention ---

@triton.jit
def _head_row(q, k, qw, kw, qoff, koff, is_q, col, inb):
    """The head's input row and its norm weight at `col` (fp32): a query
    head's when is_q, else a key head's. Two masked loads and a select, not
    a pointer chosen by a branch (the AMD backend's pointer pass refuses a
    branch-selected pointer)."""
    xq = tl.load(q + qoff + col, mask=inb & is_q, other=0.0).to(tl.float32)
    xk = tl.load(k + koff + col, mask=inb & (not is_q), other=0.0).to(tl.float32)
    wq = tl.load(qw + col, mask=inb & is_q, other=0.0).to(tl.float32)
    wk = tl.load(kw + col, mask=inb & (not is_q), other=0.0).to(tl.float32)
    return tl.where(is_q, xq, xk), tl.where(is_q, wq, wk)


@triton.jit
def _normed(x, wv, r, NORM: tl.constexpr, dt: tl.constexpr):
    """q_norm / k_norm's output for row values x and weights wv, in fp32
    holding the module's bf16 result: r = rsqrt(mean(x^2) + eps) times x,
    then the PLAIN form's rounding to x's dtype and the weight's product
    rounded again, or the CENTERED form's (1 + w) product rounded once."""
    if NORM == 1:
        return (x * r * (1.0 + wv)).to(dt).to(tl.float32)
    return (wv * (x * r).to(dt).to(tl.float32)).to(dt).to(tl.float32)


@triton.jit(do_not_specialize=["pos"])
def _qk_rope_cache(q, k, v, qw, kw, cos, sin, q_out, kbuf, vbuf, counter,
                   q_head, k_head, v_head, kb_head, pos, Hq, D, RD, eps, inv_d,
                   BLOCK: tl.constexpr, NORM: tl.constexpr, COUNTER: tl.constexpr):
    """One program per head of one token: programs [0, Hq) the query heads,
    [Hq, Hq + Hkv) the key heads. Each row is RMS-normed (its q_norm /
    k_norm), rotated on its first RD dims as transformers' apply_rotary_pos_emb
    does it (q * cos and rotate_half(q) * sin each rounded to bf16, their sum
    rounded: rotate_half(x)[i] is -x[i + RD/2] below RD/2, x[i - RD/2] above,
    read as a second load of the partner element, normed with the same
    scale), the rest passed through. A query head lands in q_out [Hq, D]; a
    key head and its value row are written at row `pos` of the cache
    buffers [Hkv, cap, D] (kb_head = cap * D). COUNTER: program 0 also
    stores pos + 1 into the static cache's device counter."""
    h = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    inb = col < D
    is_q = h < Hq
    kh = tl.maximum(h - Hq, 0)
    qoff = h.to(tl.int64) * q_head
    koff = kh.to(tl.int64) * k_head
    dt = q_out.dtype.element_ty
    x, wv = _head_row(q, k, qw, kw, qoff, koff, is_q, col, inb)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
    n = _normed(x, wv, r, NORM, dt)
    half = RD // 2
    rot = col < RD
    partner = tl.where(col < half, col + half, col - half)
    xp, wp = _head_row(q, k, qw, kw, qoff, koff, is_q, partner, rot)
    npart = _normed(xp, wp, r, NORM, dt)
    c = tl.load(cos + col, mask=rot, other=0.0).to(tl.float32)
    s = tl.load(sin + col, mask=rot, other=0.0).to(tl.float32)
    rh = tl.where(col < half, -npart, npart)
    a = (n * c).to(dt).to(tl.float32)
    b = (rh * s).to(dt).to(tl.float32)
    y = tl.where(rot, a + b, n).to(dt)
    tl.store(q_out + h.to(tl.int64) * D + col, y, mask=inb & is_q)
    dst = kh.to(tl.int64) * kb_head + pos.to(tl.int64) * D + col
    tl.store(kbuf + dst, y, mask=inb & (not is_q))
    vv = tl.load(v + kh.to(tl.int64) * v_head + col, mask=inb & (not is_q), other=0.0)
    tl.store(vbuf + dst, vv, mask=inb & (not is_q))
    if COUNTER:
        tl.store(counter, (pos + 1).to(tl.int64), mask=h == 0)


def qk_rope_cache(q, k, v, q_norm_w, k_norm_w, eps: float, norm: int, cos, sin, kbuf, vbuf, pos: int,
                  counter=None):
    """One token's queries and keys normed and rotated, its keys and values
    written at row `pos` of kbuf / vbuf ([Hkv, cap, D] each, contiguous; a
    B = 1 cache layer's buffers) in one launch. q [Hq, D], k / v [Hkv, D]
    with a stride per head (views of the projections' outputs); cos / sin
    [RD] contiguous. Returns the rotated queries [Hq, D] in q's dtype."""
    Hq, D = q.shape
    Hkv = k.shape[0]
    RD = cos.numel()
    q_out = torch.empty((Hq, D), dtype=q.dtype, device=q.device)
    block = triton.next_power_of_2(D)
    _qk_rope_cache[(Hq + Hkv,)](q, k, v, q_norm_w, k_norm_w, cos, sin, q_out, kbuf, vbuf,
                                counter if counter is not None else kbuf,
                                q.stride(0), k.stride(0), v.stride(0), kbuf.stride(0), pos, Hq, D, RD,
                                float(eps), 1.0 / D, BLOCK=block, NORM=norm, COUNTER=counter is not None,
                                num_warps=1 if block <= 128 else 2)
    return q_out


@triton.jit(do_not_specialize=["L", "chunk", "splits"])
def _attn_decode(q, kbuf, vbuf, out, gate, mid, lse, L, kb_head, chunk, scale, gate_head, splits,
                 G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
                 MERGE: tl.constexpr, GATED: tl.constexpr):
    """Decode attention for one token: program (kv head, split) takes the G
    query heads of its kv head (GP >= 16 rows for tl.dot, the extra rows
    zero) over keys [split * chunk, min(L, (split + 1) * chunk)) of the
    cache, in BLOCK_N-key blocks: scores in fp32 (bf16 products, fp32
    sums), an online softmax in fp32, the values' weighted sum in fp32. One
    split writes out [Hq, D] in out's dtype (GATED: times sigmoid(gate),
    each operand rounded to that dtype first, as transformers' gated
    attention multiplies two bf16 tensors); more write their partial sums
    and log-sum-exp for _attn_merge. No mask: every row written is visible
    to a single query."""
    hk = tl.program_id(0)
    sp = tl.program_id(1)
    rows = tl.arange(0, GP)
    dcol = tl.arange(0, D)
    rmask = rows < G
    head = hk * G + rows
    qt = tl.load(q + head[:, None] * D + dcol[None, :], mask=rmask[:, None], other=0.0)
    m = tl.full((GP,), float("-inf"), tl.float32)
    lsum = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    start = sp * chunk
    end = tl.minimum(start + chunk, L)
    kb = kbuf + hk.to(tl.int64) * kb_head
    vb = vbuf + hk.to(tl.int64) * kb_head
    for n0 in range(start, end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nm = n < end
        kt = tl.load(kb + n[:, None].to(tl.int64) * D + dcol[None, :], mask=nm[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision="ieee", out_dtype=tl.float32) * scale
        sc = tl.where(nm[None, :], sc, float("-inf"))
        mn = tl.maximum(m, tl.max(sc, axis=1))
        p = tl.exp(sc - mn[:, None])
        alpha = tl.exp(m - mn)
        lsum = lsum * alpha + tl.sum(p, axis=1)
        vt = tl.load(vb + n[:, None].to(tl.int64) * D + dcol[None, :], mask=nm[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p, vt.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        m = mn
    if not MERGE:
        o = acc / lsum[:, None]
        if GATED:
            g = tl.load(gate + head[:, None].to(tl.int64) * gate_head + dcol[None, :], mask=rmask[:, None],
                        other=0.0).to(tl.float32)
            sg = (1.0 / (1.0 + tl.exp(-g))).to(out.dtype.element_ty).to(tl.float32)
            o = o.to(out.dtype.element_ty).to(tl.float32) * sg
        tl.store(out + head[:, None] * D + dcol[None, :], o.to(out.dtype.element_ty), mask=rmask[:, None])
    else:
        base = (head * splits + sp).to(tl.int64)
        tl.store(mid + base[:, None] * D + dcol[None, :], acc, mask=rmask[:, None])
        tl.store(lse + base * 2, m, mask=rmask)
        tl.store(lse + base * 2 + 1, lsum, mask=rmask)


@triton.jit(do_not_specialize=["splits"])
def _attn_merge(mid, lse, out, gate, gate_head, splits, D: tl.constexpr, SP: tl.constexpr,
                GATED: tl.constexpr):
    """One program per query head: the splits' partial sums rescaled to
    their common max and summed in split order, divided by the summed
    denominators, rounded once (and gated as _attn_decode's one split)."""
    h = tl.program_id(0)
    s = tl.arange(0, SP)
    sm = s < splits
    base = h.to(tl.int64) * splits + s
    m = tl.load(lse + base * 2, mask=sm, other=float("-inf"))
    l = tl.load(lse + base * 2 + 1, mask=sm, other=0.0)
    mx = tl.max(m, axis=0)
    wgt = tl.where(sm, tl.exp(m - mx), 0.0)
    dcol = tl.arange(0, D)
    part = tl.load(mid + base[:, None] * D + dcol[None, :], mask=sm[:, None], other=0.0)
    o = tl.sum(part * wgt[:, None], axis=0) / tl.sum(l * wgt, axis=0)
    if GATED:
        g = tl.load(gate + h.to(tl.int64) * gate_head + dcol).to(tl.float32)
        sg = (1.0 / (1.0 + tl.exp(-g))).to(out.dtype.element_ty).to(tl.float32)
        o = o.to(out.dtype.element_ty).to(tl.float32) * sg
    tl.store(out + h.to(tl.int64) * D + dcol, o.to(out.dtype.element_ty))


# keys per split at which decode attention spreads over more programs, and
# the programs it aims for (gfx1151: 40 CUs)
ATTN_CHUNK = 256
ATTN_PROGRAMS = 64
ATTN_BLOCK_N = 32


def attn_decode(q, kbuf, vbuf, L: int, scale: float, gate=None):
    """Attention of one token's queries q [Hq, D] over rows [0, L) of the
    cache buffers [Hkv, cap, D]: one launch while L fits one split per kv
    head, else the splits and one merge. `gate` [Hq, D] (a per-head stride
    allowed): transformers' gated attention's sigmoid gate, fused into the
    store. Returns [Hq, D] in q's dtype."""
    Hq, D = q.shape
    Hkv = kbuf.shape[0]
    G = Hq // Hkv
    GP = max(16, triton.next_power_of_2(G))
    splits = 1 if L <= ATTN_CHUNK else min(triton.cdiv(L, ATTN_CHUNK), max(1, ATTN_PROGRAMS // Hkv))
    chunk = triton.cdiv(triton.cdiv(L, splits), ATTN_BLOCK_N) * ATTN_BLOCK_N
    splits = triton.cdiv(L, chunk)
    out = torch.empty((Hq, D), dtype=q.dtype, device=q.device)
    gated = gate is not None
    g, gh = (gate, gate.stride(0)) if gated else (out, 0)
    warps = 4 if D <= 128 else 8
    if splits == 1:
        _attn_decode[(Hkv, 1)](q, kbuf, vbuf, out, g, out, out, L, kbuf.stride(0), chunk, float(scale), gh, 1,
                               G=G, GP=GP, D=D, BLOCK_N=ATTN_BLOCK_N, MERGE=False, GATED=gated, num_warps=warps)
        return out
    mid = torch.empty((Hq * splits, D), dtype=torch.float32, device=q.device)
    lse = torch.empty((Hq * splits, 2), dtype=torch.float32, device=q.device)
    _attn_decode[(Hkv, splits)](q, kbuf, vbuf, out, g, mid, lse, L, kbuf.stride(0), chunk, float(scale), gh,
                                splits, G=G, GP=GP, D=D, BLOCK_N=ATTN_BLOCK_N, MERGE=True, GATED=False,
                                num_warps=warps)
    _attn_merge[(Hq,)](mid, lse, out, g, gh, splits, D=D, SP=triton.next_power_of_2(splits),
                       GATED=gated, num_warps=4)
    return out


# ---------------------------------------------------- attention, T rows ---
# A speculative verify's T = 2..ROWS_MAX rows (serving/mtp.py) through a
# full-attention layer over serve's cache: the one-token kernels above with
# a token axis. The T tokens' queries and keys normed and rotated and their
# keys / values written at rows pos .. pos + T - 1 in one launch, then
# attention for the T x G query rows of each kv head, row (t, g) seeing keys
# [0, pos + t] (the lower-right causal bias the verify asks for: suffix_
# attention.causal_lower_right), split over the keys and merged as decode's.

ROWS_MAX = 8


@triton.jit(do_not_specialize=["pos"])
def _qk_rope_cache_rows(q, k, v, qw, kw, cos, sin, q_out, kbuf, vbuf, counter,
                        q_tok, q_head, k_tok, k_head, v_tok, v_head, cs_tok, kb_head, pos, T, Hq, D, RD,
                        eps, inv_d, BLOCK: tl.constexpr, NORM: tl.constexpr, COUNTER: tl.constexpr):
    """_qk_rope_cache for token program_id(1) of T: its heads' rows at the
    token's strides, its cos / sin row, its key and value at cache row
    pos + t, its queries at q_out row t * Hq + h. COUNTER: program (0, 0)
    stores pos + T."""
    h = tl.program_id(0)
    t = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    inb = col < D
    is_q = h < Hq
    kh = tl.maximum(h - Hq, 0)
    qoff = t.to(tl.int64) * q_tok + h.to(tl.int64) * q_head
    koff = t.to(tl.int64) * k_tok + kh.to(tl.int64) * k_head
    dt = q_out.dtype.element_ty
    x, wv = _head_row(q, k, qw, kw, qoff, koff, is_q, col, inb)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
    n = _normed(x, wv, r, NORM, dt)
    half = RD // 2
    rot = col < RD
    partner = tl.where(col < half, col + half, col - half)
    xp, wp = _head_row(q, k, qw, kw, qoff, koff, is_q, partner, rot)
    npart = _normed(xp, wp, r, NORM, dt)
    c = tl.load(cos + t.to(tl.int64) * cs_tok + col, mask=rot, other=0.0).to(tl.float32)
    s = tl.load(sin + t.to(tl.int64) * cs_tok + col, mask=rot, other=0.0).to(tl.float32)
    rh = tl.where(col < half, -npart, npart)
    a = (n * c).to(dt).to(tl.float32)
    b = (rh * s).to(dt).to(tl.float32)
    y = tl.where(rot, a + b, n).to(dt)
    tl.store(q_out + (t * Hq + h).to(tl.int64) * D + col, y, mask=inb & is_q)
    dst = kh.to(tl.int64) * kb_head + (pos + t).to(tl.int64) * D + col
    tl.store(kbuf + dst, y, mask=inb & (not is_q))
    vv = tl.load(v + t.to(tl.int64) * v_tok + kh.to(tl.int64) * v_head + col, mask=inb & (not is_q), other=0.0)
    tl.store(vbuf + dst, vv, mask=inb & (not is_q))
    if COUNTER:
        tl.store(counter, (pos + T).to(tl.int64), mask=(h == 0) & (t == 0))


def qk_rope_cache_rows(q, k, v, q_norm_w, k_norm_w, eps: float, norm: int, cos, sin, kbuf, vbuf, pos: int,
                       counter=None):
    """qk_rope_cache for T tokens: q [T, Hq, D], k / v [T, Hkv, D] (strided
    views of the projections), cos / sin [T, RD]; the keys and values at
    cache rows pos .. pos + T - 1. Returns the rotated queries [T * Hq, D]."""
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    RD = cos.shape[-1]
    cos, sin = cos.contiguous(), sin.contiguous()
    q_out = torch.empty((T * Hq, D), dtype=q.dtype, device=q.device)
    block = triton.next_power_of_2(D)
    _qk_rope_cache_rows[(Hq + Hkv, T)](q, k, v, q_norm_w, k_norm_w, cos, sin, q_out, kbuf, vbuf,
                                       counter if counter is not None else kbuf,
                                       q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0),
                                       v.stride(1), cos.stride(0), kbuf.stride(0), pos, T, Hq, D, RD,
                                       float(eps), 1.0 / D, BLOCK=block, NORM=norm,
                                       COUNTER=counter is not None, num_warps=1 if block <= 128 else 2)
    return q_out


@triton.jit(do_not_specialize=["L0", "chunk", "splits"])
def _attn_rows(q, kbuf, vbuf, out, gate, mid, lse, L0, T, kb_head, chunk, scale, gate_head, splits, Hq,
               G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
               MERGE: tl.constexpr, GATED: tl.constexpr):
    """_attn_decode for T tokens: program (kv head, split) takes the T x G
    query rows of its kv head (row r = t * G + g, query head kv * G + g of
    token t, at q row t * Hq + head), keys [split * chunk, min(L0 + T,
    (split + 1) * chunk)), row (t, g) masked to keys n <= L0 + t. A row
    that sees no key in a split leaves its max at -inf and its sum 0 there
    (the merge weights it 0). One split stores out rows t * Hq + head; more
    store their partials for _attn_merge over the T * Hq rows."""
    hk = tl.program_id(0)
    sp = tl.program_id(1)
    rows = tl.arange(0, GP)
    dcol = tl.arange(0, D)
    rmask = rows < G * T
    tt = rows // G
    head = hk * G + rows % G
    qrow = (tt * Hq + head).to(tl.int64)
    lim = L0 + tt
    qt = tl.load(q + qrow[:, None] * D + dcol[None, :], mask=rmask[:, None], other=0.0)
    m = tl.full((GP,), float("-inf"), tl.float32)
    lsum = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    start = sp * chunk
    end = tl.minimum(start + chunk, L0 + T)
    kb = kbuf + hk.to(tl.int64) * kb_head
    vb = vbuf + hk.to(tl.int64) * kb_head
    for n0 in range(start, end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nm = n < end
        kt = tl.load(kb + n[:, None].to(tl.int64) * D + dcol[None, :], mask=nm[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision="ieee", out_dtype=tl.float32) * scale
        sc = tl.where(nm[None, :] & (n[None, :] <= lim[:, None]), sc, float("-inf"))
        mn = tl.maximum(m, tl.max(sc, axis=1))
        ms = tl.where(mn == float("-inf"), 0.0, mn)
        p = tl.exp(sc - ms[:, None])
        alpha = tl.exp(m - ms)
        lsum = lsum * alpha + tl.sum(p, axis=1)
        vt = tl.load(vb + n[:, None].to(tl.int64) * D + dcol[None, :], mask=nm[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p, vt.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        m = mn
    if not MERGE:
        o = acc / lsum[:, None]
        if GATED:
            g = tl.load(gate + qrow[:, None] * gate_head + dcol[None, :], mask=rmask[:, None],
                        other=0.0).to(tl.float32)
            sg = (1.0 / (1.0 + tl.exp(-g))).to(out.dtype.element_ty).to(tl.float32)
            o = o.to(out.dtype.element_ty).to(tl.float32) * sg
        tl.store(out + qrow[:, None] * D + dcol[None, :], o.to(out.dtype.element_ty), mask=rmask[:, None])
    else:
        base = qrow * splits + sp
        tl.store(mid + base[:, None] * D + dcol[None, :], acc, mask=rmask[:, None])
        tl.store(lse + base * 2, m, mask=rmask)
        tl.store(lse + base * 2 + 1, lsum, mask=rmask)


def attn_rows(q, kbuf, vbuf, L0: int, T: int, scale: float, gate=None):
    """Attention of T tokens' queries q [T * Hq, D] (row t * Hq + head) over
    the cache rows [0, L0 + T), token t seeing [0, L0 + t]: one launch while
    the keys fit one split per kv head, else the splits and attn_decode's
    merge. `gate` [T * Hq, D] with one stride per row (the gated attention's
    sigmoid gate). Returns [T * Hq, D] in q's dtype."""
    Hq = q.shape[0] // T
    D = q.shape[1]
    Hkv = kbuf.shape[0]
    G = Hq // Hkv
    GP = max(16, triton.next_power_of_2(G * T))
    L = L0 + T
    splits = 1 if L <= ATTN_CHUNK else min(triton.cdiv(L, ATTN_CHUNK), max(1, ATTN_PROGRAMS // Hkv))
    chunk = triton.cdiv(triton.cdiv(L, splits), ATTN_BLOCK_N) * ATTN_BLOCK_N
    splits = triton.cdiv(L, chunk)
    out = torch.empty((T * Hq, D), dtype=q.dtype, device=q.device)
    gated = gate is not None
    g, gh = (gate, gate.stride(0)) if gated else (out, 0)
    warps = 4 if D * GP <= 128 * 16 else 8
    if splits == 1:
        _attn_rows[(Hkv, 1)](q, kbuf, vbuf, out, g, out, out, L0, T, kbuf.stride(0), chunk, float(scale), gh, 1,
                             Hq, G=G, GP=GP, D=D, BLOCK_N=ATTN_BLOCK_N, MERGE=False, GATED=gated, num_warps=warps)
        return out
    mid = torch.empty((T * Hq * splits, D), dtype=torch.float32, device=q.device)
    lse = torch.empty((T * Hq * splits, 2), dtype=torch.float32, device=q.device)
    _attn_rows[(Hkv, splits)](q, kbuf, vbuf, out, g, mid, lse, L0, T, kbuf.stride(0), chunk, float(scale), gh,
                              splits, Hq, G=G, GP=GP, D=D, BLOCK_N=ATTN_BLOCK_N, MERGE=True, GATED=False,
                              num_warps=warps)
    _attn_merge[(T * Hq,)](mid, lse, out, g, gh, splits, D=D, SP=triton.next_power_of_2(splits),
                           GATED=gated, num_warps=4)
    return out


# ---------------------------------------------------------------- router ---

@triton.jit
def _router_topk(logits, wts, idx, E, K: tl.constexpr, BLOCK: tl.constexpr, KP: tl.constexpr,
                 NORM: tl.constexpr):
    """One program per token: transformers' router after its logits, the
    stable route's order (serving/moe_router.stable_topk_forward): the fp32
    softmax over the E logits (exp(x - max) / sum), the K largest
    probabilities by a descending selection that takes the lower expert id
    at an exact tie (a stable descending sort's first K), renormalized by
    their fp32 sum when NORM, rounded to the logits' dtype; the ids int64.

    A NaN or infinite logit makes every probability of its row NaN, which
    equals no maximum: the selection ranks a NaN below every probability
    and above a taken or absent expert (-1), the lower id first, and gives
    it a NaN weight. Such a row picks experts 0..K-1, as the stable route's
    sort does, instead of the id BLOCK (past E) the expert kernels would
    read out of bounds. A row without NaN selects the same bits as before.
    The NaN test is on the bits, so no fast-math folding can drop it."""
    t = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    inb = col < E
    x = tl.load(logits + t.to(tl.int64) * E + col, mask=inb, other=float("-inf")).to(tl.float32)
    ex = tl.where(inb, tl.exp(x - tl.max(x, axis=0)), 0.0)
    p = ex / tl.sum(ex, axis=0)
    p = tl.where(inb, p, -1.0)
    kc = tl.arange(0, KP)
    vals = tl.zeros((KP,), tl.float32)
    ids = tl.zeros((KP,), tl.int64)
    for j in tl.static_range(K):
        nan = (p.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
        q = tl.where(nan, -0.5, p)
        mx = tl.max(q, axis=0)
        at = tl.min(tl.where(q == mx, col, BLOCK), axis=0)
        vals = tl.where(kc == j, tl.where(mx < 0.0, float("nan"), mx), vals)
        ids = tl.where(kc == j, at.to(tl.int64), ids)
        p = tl.where(col == at, -1.0, p)
    if NORM:
        vals = vals / tl.sum(tl.where(kc < K, vals, 0.0), axis=0)
    km = kc < K
    tl.store(wts + t.to(tl.int64) * K + kc, vals.to(wts.dtype.element_ty), mask=km)
    tl.store(idx + t.to(tl.int64) * K + kc, ids, mask=km)


def router_topk(logits: torch.Tensor, k: int, norm: bool):
    """(weights [T, k] in the logits' dtype, ids [T, k] int64) off router
    logits [T, E] (contiguous), in one launch (_router_topk)."""
    T, E = logits.shape
    wts = torch.empty((T, k), dtype=logits.dtype, device=logits.device)
    idx = torch.empty((T, k), dtype=torch.int64, device=logits.device)
    block = triton.next_power_of_2(E)
    _router_topk[(T,)](logits, wts, idx, E, K=k, BLOCK=block, KP=triton.next_power_of_2(k), NORM=bool(norm),
                       num_warps=1 if block <= 256 else 4)
    return wts, idx


# -------------------------------------------------------------- deltanet ---

@triton.jit
def _deltanet_conv_gates(x, state, w, out, a, b, a_log, dt_bias, g_out, beta_out, C, HV,
                         KS: tl.constexpr, BLOCK: tl.constexpr, HB: tl.constexpr):
    """A GatedDeltaNet's one-token decode before its recurrence, as
    transformers' torch path computes it (causal_conv1d_update, then the
    gates): program i takes channels [i * BLOCK, (i + 1) * BLOCK) of the
    projection x [C]: the conv state [C, KS] shifts left and takes x as its
    last column (in place), the depthwise conv's one output is the fp32 sum
    of w[c, j] * state[c, j] over the KS columns rounded to x's dtype (the
    bf16 conv's result), then silu, rounded. Program 0 also computes the
    HV heads' beta = sigmoid(b) (rounded to b's dtype, as b.sigmoid()) and
    g = -exp(A_log) * softplus(a + dt_bias) in fp32 (softplus's threshold
    20, torch's)."""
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
    y = acc.to(dt).to(tl.float32)
    tl.store(out + c, (y / (1.0 + tl.exp(-y))).to(dt), mask=cm)
    if i == 0:
        h = tl.arange(0, HB)
        hm = h < HV
        bv = tl.load(b + h, mask=hm, other=0.0).to(tl.float32)
        tl.store(beta_out + h, (1.0 / (1.0 + tl.exp(-bv))).to(beta_out.dtype.element_ty), mask=hm)
        av = tl.load(a + h, mask=hm, other=0.0).to(tl.float32) + tl.load(dt_bias + h, mask=hm, other=0.0).to(tl.float32)
        sp = tl.where(av > 20.0, av, tl.log(1.0 + tl.exp(av)))
        tl.store(g_out + h, -tl.exp(tl.load(a_log + h, mask=hm, other=0.0).to(tl.float32)) * sp, mask=hm)


def deltanet_conv_gates(x, state, weight, a, b, a_log, dt_bias):
    """(conv output [C] in x's dtype — q | k | v in order —, g [HV] fp32,
    beta [HV] in b's dtype) for one token: x [C] the in_proj_qkv output,
    state the layer's conv state [C, KS] (contiguous; shifted in place),
    weight the depthwise conv's [C, KS], a / b the in_proj_a / in_proj_b
    outputs [HV]. One launch (_deltanet_conv_gates)."""
    C, KS = state.shape
    HV = a.numel()
    out = torch.empty(C, dtype=x.dtype, device=x.device)
    g = torch.empty(HV, dtype=torch.float32, device=x.device)
    beta = torch.empty(HV, dtype=b.dtype, device=x.device)
    block = 1024
    _deltanet_conv_gates[(triton.cdiv(C, block),)](x, state, weight, out, a, b, a_log, dt_bias, g, beta, C, HV,
                                                   KS=KS, BLOCK=block, HB=triton.next_power_of_2(HV), num_warps=4)
    return out, g, beta


@triton.jit
def _deltanet_conv_gates_rows(x, state, w, out, window, a, b, a_log, dt_bias, g_out, beta_out, C, HV, T,
                              KS: tl.constexpr, BLOCK: tl.constexpr, HB: tl.constexpr, TB: tl.constexpr):
    """_deltanet_conv_gates for a speculative verify's T rows (serving/
    mtp.py's capturing forward): program i takes channels [i * BLOCK, (i +
    1) * BLOCK) of the projections x [T, C]. The window [C, KS + T] is the
    conv state's KS columns then the T rows (transformers' update_conv_state
    returns the same concatenation; the capture keeps it to rewind to any
    row), row t's conv output is the fp32 sum of w[c, j] * window[c, t + 1 +
    j] over j in order, rounded to x's dtype, then silu, rounded — the
    one-token kernel's arithmetic row by row, so row t is bitwise the
    output a one-token step would have computed after rows 0..t-1 — and the
    state becomes the window's last KS columns (in place). Program 0 computes
    every row's HV gates as the one-token kernel does."""
    i = tl.program_id(0)
    c = i * BLOCK + tl.arange(0, BLOCK)
    cm = c < C
    dt = out.dtype.element_ty
    KT = KS + T
    for j in tl.static_range(KS):
        s = tl.load(state + c.to(tl.int64) * KS + j, mask=cm, other=0.0)
        tl.store(window + c.to(tl.int64) * KT + j, s, mask=cm)
    for t in range(0, T):
        s = tl.load(x + t * C + c, mask=cm, other=0.0)
        tl.store(window + c.to(tl.int64) * KT + KS + t, s, mask=cm)
    tl.debug_barrier()
    for t in range(0, T):
        acc = tl.zeros((BLOCK,), tl.float32)
        for j in tl.static_range(KS):
            s = tl.load(window + c.to(tl.int64) * KT + t + 1 + j, mask=cm, other=0.0)
            acc += tl.load(w + c.to(tl.int64) * KS + j, mask=cm, other=0.0).to(tl.float32) * s.to(tl.float32)
        y = acc.to(dt).to(tl.float32)
        tl.store(out + t * C + c, (y / (1.0 + tl.exp(-y))).to(dt), mask=cm)
    for j in tl.static_range(KS):
        s = tl.load(window + c.to(tl.int64) * KT + T + j, mask=cm, other=0.0)
        tl.store(state + c.to(tl.int64) * KS + j, s, mask=cm)
    if i == 0:
        h = tl.arange(0, HB)
        tt = tl.arange(0, TB)
        m = (tt[:, None] < T) & (h[None, :] < HV)
        at = tt[:, None].to(tl.int64) * HV + h[None, :]
        bv = tl.load(b + at, mask=m, other=0.0).to(tl.float32)
        tl.store(beta_out + at, (1.0 / (1.0 + tl.exp(-bv))).to(beta_out.dtype.element_ty), mask=m)
        av = tl.load(a + at, mask=m, other=0.0).to(tl.float32) + \
            tl.load(dt_bias + h, mask=h < HV, other=0.0).to(tl.float32)[None, :]
        sp = tl.where(av > 20.0, av, tl.log(1.0 + tl.exp(av)))
        al = tl.load(a_log + h, mask=h < HV, other=0.0).to(tl.float32)
        tl.store(g_out + at, -tl.exp(al)[None, :] * sp, mask=m)


def deltanet_conv_gates_rows(x, state, weight, a, b, a_log, dt_bias):
    """(conv outputs [T, C] in x's dtype, g [T, HV] fp32, beta [T, HV] in b's
    dtype, the window [C, KS + T]) for T verify rows: x [T, C] the
    in_proj_qkv outputs, state the layer's conv state [C, KS] (contiguous;
    left holding the window's last KS columns), weight [C, KS], a / b the
    in_proj_a / in_proj_b outputs [T, HV]. One launch
    (_deltanet_conv_gates_rows)."""
    T, C = x.shape
    KS = state.shape[1]
    HV = a.shape[-1]
    out = torch.empty((T, C), dtype=x.dtype, device=x.device)
    window = torch.empty((C, KS + T), dtype=state.dtype, device=x.device)
    g = torch.empty((T, HV), dtype=torch.float32, device=x.device)
    beta = torch.empty((T, HV), dtype=b.dtype, device=x.device)
    block = 1024
    _deltanet_conv_gates_rows[(triton.cdiv(C, block),)](
        x.contiguous(), state, weight, out, window, a.contiguous(), b.contiguous(), a_log, dt_bias, g, beta,
        C, HV, T, KS=KS, BLOCK=block, HB=triton.next_power_of_2(HV), TB=triton.next_power_of_2(T), num_warps=4)
    return out, g, beta, window


# ----------------------------------------------------------------- mamba ---
#
# nemotron_h's NemotronHMamba2Mixer at one token over its cache (fusion.py's
# "mamba" fusion), in place of transformers 5.19's torch references
# (models/nemotron_h/modeling_nemotron_h.py: causal_conv1d_update, cat + a
# MIOpen depthwise conv + silu; mamba2_selective_state_update, about twenty
# elementwise launches over [H, P, N] and a bmm; Zamba2RMSNormGated): three
# launches. Each keeps the torch chain's roundings (every intermediate the
# chain rounds to bf16 rounded at the same point, fp32 ones kept fp32, the
# chain's separate products and sums not contracted into FMAs: launched with
# fp fusion off) and computes exp, log1p and rsqrt with libdevice's, the
# functions torch's ROCm kernels call, so what moves is a reduction's order
# (the conv's four taps, the bmm's sum over N, the norm's sum of squares).
# Measured by bench/nemotron_mamba.py on Lightning's and Bolt's real layers:
# the conv output and the fp32 state after 1,024 steps bitwise the
# fallback's on Lightning (MIOpen's 6,144-channel conv is the correctly
# rounded sum there; at Bolt's 10,240 its solver is not, on 0.07% of
# outputs, and this is), the output's error against an fp64 recurrence the
# fallback's to three digits. The selective state update's algorithm is
# mamba_ssm's _selective_scan_update_kernel (state-spaces/mamba, Apache-2.0:
# one program per head and block of head-dim rows, the whole state width at
# once); this is a re-implementation written against transformers' torch
# chain, not a copy. dt is never clamped, as transformers' decode never
# clamps it (and every tree drinkme builds serves time_step_limit (0, inf):
# arms._DT_LIMIT).

import os  # noqa: E402

from triton.language.extra import libdevice  # noqa: E402


def _lib() -> bool:
    """libdevice's transcendentals on the device; tl's under the Triton
    interpreter, which has no libdevice (tests/test_fusion.py's CPU lane
    pins the kernels' algebra there in fp32, not their last bit)."""
    return os.environ.get("TRITON_INTERPRET", "0") != "1"


@triton.jit
def _exp_m(x, LIB: tl.constexpr):
    if LIB:
        return libdevice.exp(x)
    else:
        return tl.exp(x)


@triton.jit
def _log1p_m(x, LIB: tl.constexpr):
    if LIB:
        return libdevice.log1p(x)
    else:
        return tl.log(1.0 + x)


@triton.jit
def _rsqrt_m(x, LIB: tl.constexpr):
    if LIB:
        return libdevice.rsqrt(x)
    else:
        return tl.math.rsqrt(x)


# _mamba_ssu's launch: head-dim rows per program, warps (bench/nemotron_mamba.py's
# sweep over BP 4..64 x 1..8 warps on gfx1151: 32 at 8 warps 11.0 us on
# Lightning, within 0.9 us of Bolt's best)
MAMBA_SSU_BP, MAMBA_SSU_WARPS = 32, 8


@triton.jit
def _silu_m(y, LIB: tl.constexpr):
    """torch's silu over fp32 (ATen's x / (1 + exp(-x))), libdevice's exp."""
    return y / (1.0 + _exp_m(-y, LIB))


@triton.jit
def _mamba_conv_update(x, state, w, bias, out, C, KS: tl.constexpr, BLOCK: tl.constexpr,
                       HAS_BIAS: tl.constexpr, LIB: tl.constexpr):
    """causal_conv1d_update at one token: program i takes channels [i *
    BLOCK, (i + 1) * BLOCK) of x [C] (the in_proj output's x|B|C slice). The
    conv state [C, KS] shifts left and takes x as its last column, in place;
    the depthwise conv's one output is sum_j w[c, j] * state[c, j] over the
    new state in fp32, rounded to bf16 (the conv's output), the bias added
    and rounded (the conv's separate bias add), silu, rounded."""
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
    y = acc.to(dt).to(tl.float32)
    if HAS_BIAS:
        y = (y + tl.load(bias + c, mask=cm, other=0.0).to(tl.float32)).to(dt).to(tl.float32)
    tl.store(out + c, _silu_m(y, LIB).to(dt), mask=cm)


def mamba_conv_update(x, state, weight, bias=None):
    """The conv's silu'd output [C] in x's dtype for one token: x [C] (unit
    stride), state the layer's conv state [C, KS] (contiguous; shifted in
    place), weight [C, KS]. One launch."""
    C, KS = state.shape
    out = torch.empty(C, dtype=x.dtype, device=x.device)
    block = 1024
    _mamba_conv_update[(triton.cdiv(C, block),)](x, state, weight, bias if bias is not None else weight, out, C,
                                                 KS=KS, BLOCK=block, HAS_BIAS=bias is not None, LIB=_lib(),
                                                 num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _mamba_ssu(state, x, dt, dt_bias, A, Bm, Cm, D, out, P, HPG, N: tl.constexpr, BP: tl.constexpr,
               LIB: tl.constexpr):
    """mamba2_selective_state_update at one token, program (pm, h): head h's
    head-dim rows [pm * BP, (pm + 1) * BP) of the fp32 state [H, P, N], read
    once and written once. x [H * P], dt [H], dt_bias [H], D [H] in the
    model's dtype, A [H] fp32 (-exp(A_log)), B and C [G * N] (group g = h //
    HPG). The torch chain's roundings: dt + dt_bias and its softplus (torch's
    threshold 20) rounded to bf16; dA = exp(fp32(dt) * A) fp32; dt * B and
    that times x each rounded to bf16; state * dA, then + dB * x, fp32 (two
    roundings, no FMA); y = bf16(state) . C summed in fp32 and rounded (the
    bmm); x * D rounded, y + x * D rounded."""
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
    d = (tl.load(dt + h).to(tl.float32) + tl.load(dt_bias + h).to(tl.float32)).to(bf).to(tl.float32)
    sp = tl.where(d > 20.0, d, _log1p_m(_exp_m(d, LIB), LIB)).to(bf).to(tl.float32)
    dA = _exp_m(sp * tl.load(A + h).to(tl.float32), LIB)
    dB = (sp * tl.load(Bm + g * N + n).to(tl.float32)).to(bf).to(tl.float32)
    dBx = (dB[None, :] * xv[:, None]).to(bf).to(tl.float32)
    ns = s * dA + dBx
    tl.store(sp_, ns, mask=pmask[:, None])
    y = tl.sum(ns.to(bf).to(tl.float32) * tl.load(Cm + g * N + n).to(tl.float32)[None, :], axis=1)
    y = y.to(bf).to(tl.float32) + (xv * tl.load(D + h).to(tl.float32)).to(bf).to(tl.float32)
    tl.store(out + h * P + p, y.to(bf), mask=pmask)


def mamba_ssu(state, x, dt, dt_bias, A, B, C, D):
    """y [H * P] in x's dtype for one token, the fp32 state [H, P, N]
    (contiguous) updated in place: x [H * P], dt / dt_bias / D [H] (model
    dtype), A [H] fp32, B / C [G * N]. One launch of cdiv(P, BP) x H
    programs (MAMBA_SSU_BP, MAMBA_SSU_WARPS)."""
    H, P, N = state.shape
    G = B.numel() // N
    out = torch.empty(H * P, dtype=x.dtype, device=x.device)
    _mamba_ssu[(triton.cdiv(P, MAMBA_SSU_BP), H)](state, x, dt, dt_bias, A, B, C, D, out, P, H // G, N=N,
                                                  BP=MAMBA_SSU_BP, LIB=_lib(), num_warps=MAMBA_SSU_WARPS,
                                                  enable_fp_fusion=False)
    return out


@triton.jit
def _mamba_gated_norm(x, z, w, out, eps, GS: tl.constexpr, LIB: tl.constexpr):
    """Zamba2RMSNormGated (norm_before_gate False), program (t, g): row t's
    group g of GS channels. h = fp32(x) * silu(fp32(z)); h * rsqrt(mean(h^2)
    + eps) rounded to x's dtype, times the weight, rounded."""
    t = tl.program_id(0)
    g = tl.program_id(1)
    base = (t.to(tl.int64) * tl.num_programs(1) + g) * GS
    col = tl.arange(0, GS)
    bf = out.dtype.element_ty
    hv = tl.load(x + base + col).to(tl.float32) * _silu_m(tl.load(z + base + col).to(tl.float32), LIB)
    var = tl.sum(hv * hv, axis=0) / GS
    hv = (hv * _rsqrt_m(var + eps, LIB)).to(bf).to(tl.float32)
    tl.store(out + base + col, (tl.load(w + g * GS + col).to(tl.float32) * hv).to(bf))


def mamba_gated_norm(x, z, weight, eps: float, group_size: int):
    """[T, D] in x's dtype: x and z [T, D] (z copied if not contiguous),
    weight [D]. One launch of T x D / group_size programs."""
    Dm = weight.numel()
    T = x.numel() // Dm
    x = x.reshape(T, Dm)
    z = z.reshape(T, Dm)
    if not z.is_contiguous():
        z = z.contiguous()
    out = torch.empty((T, Dm), dtype=x.dtype, device=x.device)
    _mamba_gated_norm[(T, Dm // group_size)](x, z, weight, out, float(eps), GS=group_size, LIB=_lib(),
                                             num_warps=4, enable_fp_fusion=False)
    return out
