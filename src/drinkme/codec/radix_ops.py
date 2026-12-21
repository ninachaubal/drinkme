"""The radix serve arms over a to_device_radix runtime dict: the M=1 GEMV,
the multi-column kernel, and the dense decode. Imports triton, so swap.py
binds it lazily (like codec/ops.py).

THE THREE ARMS

  gemv (M=1)   radix_kernel_gpu._gemv (+ _finish when split-K) — the
               block decoder _decoder selects, with the fused epilogue (bias added in
               fp32, ONE rounding to bf16), at the LAUNCH SCHEDULE the
               runtime dict carries:
               p["rx_launch"] = radix_schedule.select(R, C, B, widths).as_dict(),
               chosen per (profile family, tensor shape class) at load by
               swap.to_device_radix.
               gemv_tiles = t > 0: t consecutive 1024-weight blocks of one
               row per program, split-K partials, the per-row reduction is
               _finish's second launch (the `spike` schedule of
               radix_schedule.py is t=1, 2 warps for every tensor);
               gemv_tiles = 0: the whole row in ONE program (the blocks
               accumulate in registers, no partial buffer, no second
               launch, the bias fused in-kernel). Absent rx_launch = the
               `spike` schedule.
  mc (2..8)    _gemv_mc below — what lets speculative decoding verify M
               drafts off ONE read of the weights. The SAME program shape
               as the M=1 kernel (one program per (row, split), split-K
               partials when the schedule splits the row, the same
               _finish), each block decoded ONCE, then applied to all M
               activation rows through eight named accumulators, one per
               column: with mc_scalar false (the launch schedule's) a [B]
               vector each, reduced by its own 1-D tl.sum as the M=1
               kernel's is (a [MC, B] tile would reduce in yet another
               order); with mc_scalar true one fp32 scalar each, every
               block's products summed into it, which a whole-row program
               at one warp holds without spilling. Each column lies within
               the float64-oracle bound of the M=1 result, which
               bench/radix_mc_bitpin.py gates; whether it is also BITWISE the
               M=1 result is recorded there, never assumed: it is not when
               the two arms run different launch shapes or accumulators.
  dense        radix_kernel_gpu._dense with the scheduled decoder -> the
               transient bf16 weight -> F.linear (swap.RadixCompressedLinear's
               prefill, M >= GEMM_MIN_ROWS).

The activation read: bf16 (or fp32) rows loaded and widened in the kernel,
no host-side `.float()` conversion launch.

THE TWIN. A swap.to_device_twin dict (the bench's order-matched twin:
`codec` "twin", the raw bf16 weight, the radix tensor's widths, and its own
rx_launch from radix_schedule.select_twin) runs gemv and mc with RAW=True:
_raw_weight's load in place of _decode_weight, everything else the same
source, so at any one launch schedule it is the compressed kernel reading
raw bf16 (bench/radix_twin_bitpin.py checks the outputs bitwise at every
table, spike and twin row). Its dense arm is F.linear over the raw weight
(swap.RadixTwinLinear), not decode_weight.

THE NARROW GEMV. gemv_narrow over _gemv_narrow: swap.NarrowLinear's
kernel for the raw bf16 Linears under the codec's row threshold, M = 1..8
in one launch. It is _gemv_mc's program with the raw load, one program
per output row, C a runtime argument and _gemv's fused epilogue; the
kernel's docstring says where it departs from the twin and why.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from .ops import MC_MAX
from .radix_kernel_gpu import _decode_weight, _dense, _finish, _gemv, _prepare_schedule, _raw_weight, _widen

# scheduled decoder, two warps, one block per program, fp fusion on.
# NUM_WARPS / TILES are the `spike` schedule (radix_schedule.SPIKE) — what a
# runtime dict without rx_launch runs at, and the dense arm's launch; the
# gemv / mc arms take theirs from rx_launch.
DECODER_SCHEDULED = 2
# radix_kernel_gpu._decode_sip_lean: the same bits as the scheduled decoder
# for sip's (3, 8) streams, fewer instructions per weight; the default for
# sip's whole-block rows on CUDA and ROCm builds (_decoder)
DECODER_SIP_LEAN = 3
# radix_kernel_gpu._decode_gulp_lean: the same bits as the scheduled decoder
# for gulp's (2, 2, 4, 8) streams, fewer instructions per weight; the default
# on a ROCm build (_decoder)
DECODER_GULP_LEAN = 4
# radix_kernel_gpu._decode_gulp_lean_cuda: _decode_gulp_lean's bits in fewer
# SASS instructions per weight; the default for gulp on a CUDA build (_decoder)
DECODER_GULP_LEAN_CUDA = 5
DECODER_ENV = "DRINKME_RADIX_DECODER"
NUM_WARPS = 2
TILES = 1
FUSION = True
MANT, EXP = 7, 8  # bf16: 7 mantissa bits (+ sign = the 8-bit literal), 8 exponent bits


@triton.jit
def _mc_zero(B: tl.constexpr, SCALAR: tl.constexpr):
    """One column's accumulator: a [B] fp32 vector, or under SCALAR one fp32
    scalar."""
    if SCALAR:
        return tl.full((), 0, tl.float32)
    else:
        return tl.zeros((B,), tl.float32)


@triton.jit
def _mc_add(acc, product, inb, SCALAR: tl.constexpr):
    """_gemv's accumulate for one column, or under SCALAR the block's
    products summed (tl.sum) into the scalar."""
    if SCALAR:
        return acc + tl.sum(tl.where(inb, product, 0))
    else:
        return acc + tl.where(inb, product, 0)


@triton.jit
def _mc_total(acc, SCALAR: tl.constexpr):
    if SCALAR:
        return acc
    else:
        return tl.sum(acc)


@triton.jit
def _gemv_mc(out, x, data, offsets, palette, schedule, scale, C: tl.constexpr,
             M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
             DECODER: tl.constexpr, TILES: tl.constexpr, SPLITS: tl.constexpr,
             MC: tl.constexpr, RAW: tl.constexpr = False, SCALAR: tl.constexpr = False):
    """radix_kernel_gpu._gemv holding MC (<= 8) activation rows against ONE
    block decode. Program = (row, split) exactly as _gemv's; `x` is [MC, C]
    (bf16 or fp32, row stride C); `out` is the split-K partial buffer laid
    out [(m * R + row) * SPLITS + split] — _gemv's own layout with the
    batch index folded in, so _finish reduces it unchanged with TOTAL =
    MC * R.

    SCALAR (constexpr) picks the accumulator. False: eight [B] fp32
    vectors, each reduced by one tl.sum at the end, _gemv's own order
    (a whole-row program at one warp holds MC x B / 32 accumulator
    registers per thread and spills from MC = 4 on gfx1151). True: eight
    fp32 scalars, each block's products summed into its column's scalar
    (one tl.sum per block and column), so a program holds one block's
    products at a time whatever its tile count. The sum order is then not
    _gemv's: each column stays within the float64-oracle bound
    (bench/radix_mc_bitpin.py), and is not bitwise the M=1 kernel's."""
    tl.static_assert(MC <= 8, "_gemv_mc holds at most 8 columns (ops.MC_MAX)")
    program = tl.program_id(0)
    row = program // SPLITS
    start = program % SPLITS * TILES
    lane = tl.arange(0, B)
    a0 = _mc_zero(B, SCALAR)
    a1 = _mc_zero(B, SCALAR)
    a2 = _mc_zero(B, SCALAR)
    a3 = _mc_zero(B, SCALAR)
    a4 = _mc_zero(B, SCALAR)
    a5 = _mc_zero(B, SCALAR)
    a6 = _mc_zero(B, SCALAR)
    a7 = _mc_zero(B, SCALAR)
    NB: tl.constexpr = triton.cdiv(C, B)
    for tile in range(start, tl.minimum(start + TILES, NB)):
        col = tile * B + lane
        inb = col < C
        if RAW:
            weight = _raw_weight(data, row, col, x, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                    tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        # each column: _gemv's own two lines, verbatim, over the one `weight`
        value = _widen(tl.load(x + col, mask=inb, other=0), DECODER)
        a0 = _mc_add(a0, value * weight, inb, SCALAR)
        if MC > 1:
            value = _widen(tl.load(x + C + col, mask=inb, other=0), DECODER)
            a1 = _mc_add(a1, value * weight, inb, SCALAR)
        if MC > 2:
            value = _widen(tl.load(x + 2 * C + col, mask=inb, other=0), DECODER)
            a2 = _mc_add(a2, value * weight, inb, SCALAR)
        if MC > 3:
            value = _widen(tl.load(x + 3 * C + col, mask=inb, other=0), DECODER)
            a3 = _mc_add(a3, value * weight, inb, SCALAR)
        if MC > 4:
            value = _widen(tl.load(x + 4 * C + col, mask=inb, other=0), DECODER)
            a4 = _mc_add(a4, value * weight, inb, SCALAR)
        if MC > 5:
            value = _widen(tl.load(x + 5 * C + col, mask=inb, other=0), DECODER)
            a5 = _mc_add(a5, value * weight, inb, SCALAR)
        if MC > 6:
            value = _widen(tl.load(x + 6 * C + col, mask=inb, other=0), DECODER)
            a6 = _mc_add(a6, value * weight, inb, SCALAR)
        if MC > 7:
            value = _widen(tl.load(x + 7 * C + col, mask=inb, other=0), DECODER)
            a7 = _mc_add(a7, value * weight, inb, SCALAR)
    stride = tl.num_programs(0)  # R * SPLITS: one batch's worth of partials
    base = out + program
    tl.store(base, _mc_total(a0, SCALAR))
    if MC > 1:
        tl.store(base + stride, _mc_total(a1, SCALAR))
    if MC > 2:
        tl.store(base + 2 * stride, _mc_total(a2, SCALAR))
    if MC > 3:
        tl.store(base + 3 * stride, _mc_total(a3, SCALAR))
    if MC > 4:
        tl.store(base + 4 * stride, _mc_total(a4, SCALAR))
    if MC > 5:
        tl.store(base + 5 * stride, _mc_total(a5, SCALAR))
    if MC > 6:
        tl.store(base + 6 * stride, _mc_total(a6, SCALAR))
    if MC > 7:
        tl.store(base + 7 * stride, _mc_total(a7, SCALAR))


@triton.jit
def _gemv_rows(out, x, bias, rows, data, offsets, palette, schedule, scale, C: tl.constexpr,
               M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
               DECODER: tl.constexpr, TILES: tl.constexpr, SPLITS: tl.constexpr,
               BIAS: tl.constexpr, RG: tl.constexpr = 0, XG: tl.constexpr = 0,
               RAW: tl.constexpr = False):
    """radix_kernel_gpu._gemv over a SUBSET of the tensor's rows: the
    draft's reduced-vocabulary projection (serving/draft_vocab.SubsetRadix)
    and the MoE experts' decode (swap.CompressedExperts). Program (i, split)
    is _gemv's program (row, split) for the subset's row i: the same blocks
    decoded through the directory (block row * NB + tile), the same loop,
    the same fused epilogue, its result written at position i. So out[i] is
    the M=1 GEMV's out[row] at the same launch schedule, and the other
    rows' blocks are never read. `bias`, when there is one, is in subset
    order ([K]).

    Which row, by RG (constexpr):
      0     rows[i] (int32): a row table (the draft vocabulary)
      > 0   groups of RG consecutive rows: `rows` holds one id per group
            (any integer dtype; an expert record's top_k_index, flattened),
            and row i is rows[i // RG] * RG + i % RG, so the table of an
            expert record's [E*R, C] rows is never built
    Which activation row, by XG (constexpr):
      0     x's batch row (grid axis 1, one program wide): x shared by every
            row, _gemv's own expression
      > 0   row i // XG of x: one activation row per group of XG subset
            rows (the experts' down projection: a pair's own activation;
            gate_up at T tokens: XG = k * R, a token's k experts)
    RAW=True reads a raw bf16 [R, C] weight through radix_kernel_gpu.
    _raw_weight in place of the decoder (the order-matched twin, a
    swap.to_device_twin dict), everything else the same source.

    The activation and output pointers at XG = 0 are _gemv's own
    expressions, the batch index included: on a row whose C is not a
    multiple of 8 a bare `x + col` is provably aligned where _gemv's
    `x + batch * C + col` is not, the load vectorizes, and Triton takes
    the loop's register layout, and so tl.sum's order, from it
    (radix_kernel_gpu._raw_weight's docstring): the fp32 sums then
    differed from _gemv's in the last bits on gfx1151. At XG > 0, C is a
    constexpr multiple of 4 (swap.eligible_experts), so `x + (i // XG) *
    C` keeps a 16-byte-aligned bf16 row 16-byte aligned. The XG > 0 rows
    were bench/moe_expert_microbench.py's `_gemv_rows_x` (T1: its
    gate_up at XG = 0 was this kernel's output bit for bit)."""
    program = tl.program_id(0)
    sub = program // SPLITS
    if RG == 0:
        row = tl.load(rows + sub)
    else:
        row = (tl.load(rows + sub // RG).to(tl.int32) * RG + sub % RG).to(tl.int32)
    start = program % SPLITS * TILES
    batch = tl.program_id(1)
    if XG == 0:
        xb = x + batch.to(tl.int64) * C
    else:
        xb = x + (sub // XG).to(tl.int64) * C
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    NB: tl.constexpr = triton.cdiv(C, B)
    # _gemv's ragged-row peel (radix_kernel_gpu._gemv): whole blocks without
    # the bounds select, the partial last block apart with it
    FULL: tl.constexpr = NB if C % B == 0 else C // B
    for tile in range(start, tl.minimum(start + TILES, FULL)):
        col = tile * B + lane
        if RAW:
            weight = _raw_weight(data, row, col, x, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                    tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        value = _widen(tl.load(xb + col, mask=col < C, other=0), DECODER)
        if C % B == 0:
            acc += tl.where(col < C, value * weight, 0)
        else:
            acc += value * weight
    if C % B != 0:
        if start + TILES > FULL:  # this program holds the row's partial block
            col = FULL * B + lane
            if RAW:
                weight = _raw_weight(data, row, col, x, C)
            else:
                weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + FULL,
                                        C - FULL * B, row, col, C, M, E, WIDTHS, B, DECODER)
            value = _widen(tl.load(xb + col, mask=col < C, other=0), DECODER)
            acc += tl.where(col < C, value * weight, 0)
    value = tl.sum(acc)
    if BIAS and SPLITS == 1:
        value += tl.load(bias + sub).to(tl.float32)
    tl.store(out + batch.to(tl.int64) * tl.num_programs(0) + program, value)


@triton.jit
def _narrow_tail(acc, bias, row, BIAS: tl.constexpr):
    """_gemv's epilogue for one column: the fp32 sum, plus the row's bias in
    fp32 when there is one; the caller's store is the one rounding."""
    value = tl.sum(acc)
    if BIAS:
        value += tl.load(bias + row).to(tl.float32)
    return value


@triton.jit
def _gemv_narrow(out, x, w, bias, C, MC: tl.constexpr, B: tl.constexpr, BIAS: tl.constexpr):
    """swap.NarrowLinear's kernel: _gemv_mc's program over a raw row-major
    bf16 weight `w` [R, C], with no decoder and no split-K. One program per
    output row walks the whole row in B-wide chunks, loads each chunk of
    the weight row once and applies it to all MC (<= 8) rows of `x` [MC, C]
    (bf16 or fp32, row stride C) through _gemv_mc's eight named
    accumulators. The epilogue is _gemv's fused one: each sum plus the bias
    in fp32, one rounding at the store into `out` [MC, R]. Column m of an
    MC-row call is the MC = 1 call's result bit for bit, and a bf16 x gives
    the bits of its fp32 widening (tests/test_narrow_linear.py pins both).

    C is a runtime argument; the twin's _gemv_mc takes it as a constexpr.
    At the same B and warps the twin's program (bench/narrow_linear_knobs.py's
    twin-mc route) was 1.3-1.4x this kernel's device time at MC = 6..8 on
    the 48- and 32-row narrow shapes on gfx1151, though faster at MC <= 2."""
    tl.static_assert(MC >= 1 and MC <= 8, "_gemv_narrow holds 1..8 columns (ops.MC_MAX)")
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    a0 = tl.zeros((B,), tl.float32)
    a1 = tl.zeros((B,), tl.float32)
    a2 = tl.zeros((B,), tl.float32)
    a3 = tl.zeros((B,), tl.float32)
    a4 = tl.zeros((B,), tl.float32)
    a5 = tl.zeros((B,), tl.float32)
    a6 = tl.zeros((B,), tl.float32)
    a7 = tl.zeros((B,), tl.float32)
    data = w + row.to(tl.int64) * C
    for tile in range(tl.cdiv(C, B)):
        col = tile * B + lane
        inb = col < C
        weight = tl.load(data + col, mask=inb, other=0).to(tl.float32)
        # each column: _gemv_mc's two lines
        value = tl.load(x + col, mask=inb, other=0).to(tl.float32)
        a0 += tl.where(inb, value * weight, 0)
        if MC > 1:
            value = tl.load(x + C + col, mask=inb, other=0).to(tl.float32)
            a1 += tl.where(inb, value * weight, 0)
        if MC > 2:
            value = tl.load(x + 2 * C + col, mask=inb, other=0).to(tl.float32)
            a2 += tl.where(inb, value * weight, 0)
        if MC > 3:
            value = tl.load(x + 3 * C + col, mask=inb, other=0).to(tl.float32)
            a3 += tl.where(inb, value * weight, 0)
        if MC > 4:
            value = tl.load(x + 4 * C + col, mask=inb, other=0).to(tl.float32)
            a4 += tl.where(inb, value * weight, 0)
        if MC > 5:
            value = tl.load(x + 5 * C + col, mask=inb, other=0).to(tl.float32)
            a5 += tl.where(inb, value * weight, 0)
        if MC > 6:
            value = tl.load(x + 6 * C + col, mask=inb, other=0).to(tl.float32)
            a6 += tl.where(inb, value * weight, 0)
        if MC > 7:
            value = tl.load(x + 7 * C + col, mask=inb, other=0).to(tl.float32)
            a7 += tl.where(inb, value * weight, 0)
    stride = tl.num_programs(0)  # R: one column's outputs
    base = out + row
    tl.store(base, _narrow_tail(a0, bias, row, BIAS))
    if MC > 1:
        tl.store(base + stride, _narrow_tail(a1, bias, row, BIAS))
    if MC > 2:
        tl.store(base + 2 * stride, _narrow_tail(a2, bias, row, BIAS))
    if MC > 3:
        tl.store(base + 3 * stride, _narrow_tail(a3, bias, row, BIAS))
    if MC > 4:
        tl.store(base + 4 * stride, _narrow_tail(a4, bias, row, BIAS))
    if MC > 5:
        tl.store(base + 5 * stride, _narrow_tail(a5, bias, row, BIAS))
    if MC > 6:
        tl.store(base + 6 * stride, _narrow_tail(a6, bias, row, BIAS))
    if MC > 7:
        tl.store(base + 7 * stride, _narrow_tail(a7, bias, row, BIAS))


def _raw(p: dict) -> bool:
    """A swap.to_device_twin dict: the gemv / mc kernels run RAW=True over
    its bf16 weight (the bench's order-matched twin)."""
    return p.get("codec") == "twin"


# A row whose C is a multiple of this keeps the lean decoders' GEMV in the
# twin's register layout: a bf16 activation row is then 16-byte aligned and
# its 8-wide load sets the accumulator's layout, as in the twin
# (radix_kernel_gpu._raw_weight). At an odd C the activation load is scalar
# and the lean decoders' 4-byte literal load sets a 4-wide layout instead,
# which reorders tl.sum. Compiled on the CPU (the layout of every fp32
# product, radix_twin_bitpin._mul_layouts), the lean decoders' _gemv and
# _gemv_mc differ from the twin's at C = 513 and 3079 and match it at C =
# 1028, 1032, 3584, 3840, 5376, 5384, 8960 and 18944 (sm_89, sm_90; _gemv on
# gfx1151 and gfx1102 too); on an L4 the twin gate's odd-C fixtures failed
# with the lean decoders and its 3584-, 3840-, 5376- and 18944-wide rows
# passed at every table row.
LEAN_RAGGED_ALIGN = 8

# The aligned ragged row widths the lean sip decoder serves on a ROCm build
# too: the MoE expert records' down rows (Qwen3-30B-A3B's 768, Qwen3.6-35B-
# A3B's 512, gemma-4-26B-A4B's 704; one partial block each).
# bench/radix_twin_bitpin.py --only experts under DRINKME_RADIX_DECODER=lean
# found the compressed kernels bitwise the twin at each, on gfx1151, at every
# launch-table row, spike and twin row and, with --grid all --strict, every
# warp count: gemv_fused, gemv, gemv_mc (M = 2..8), gemv_groups and the
# module forward (2026-10-21, 496 cases). T1 (bench/moe_expert_microbench.py)
# timed lean on 768-wide down at 0.88-0.94x the scheduled decoder.
# Nemotron-3.5-Lightning-30B-A3B's ragged widths (H = 2688 makes 99% of its
# packable bytes ragged): 1856 (its experts' down rows), 2688 (the experts'
# up rows, in_proj, q_proj, the shared expert's up, the lm_head) and 3712
# (the shared expert's down). bench/radix_twin_bitpin.py --only nemotron
# under DRINKME_RADIX_DECODER=lean --profiles sip --grid all --strict found
# the compressed kernels bitwise the twin at each on gfx1151 (2684 cases,
# the head-class row 212 more; 2026-10-24) and again as served once they
# joined; bench/nemotron_experts.py timed lean at
# 0.62-0.86x the scheduled decoder there (the expert step 401 against 564
# us), where the scheduled decoder left the codec at 0.80-0.94x its own
# twin. No other menu model has a tensor at these widths.
LEAN_RAGGED_ROCM = frozenset({512, 704, 768, 1856, 2688, 3712})


@functools.lru_cache(maxsize=64)
def _decoder(widths: tuple, whole_blocks: bool = True, aligned: bool = False, cols: int | None = None) -> int:
    """The decoder a tensor of these tier widths runs: a lean decoder where
    one reads the widths and was measured on the build's hardware family,
    else the scheduled one. The decoded bits are the same either way.
    `whole_blocks` says C % block_size == 0; `aligned`, C % LEAN_RAGGED_ALIGN
    == 0 (whole blocks are aligned); `cols` is C, for LEAN_RAGGED_ROCM.

      sip   the lean sip decoder (radix_kernel_gpu._decode_sip_lean) on
            both hardware families for sip's two-tier widths (3, 8), the
            only ones it reads, on rows of whole blocks (C % block_size ==
            0), and on a CUDA build on aligned ragged rows too (gemma-4's
            C = 5376), where its GEMV shares the twin's register layout
            (LEAN_RAGGED_ALIGN) and bench/radix_twin_bitpin.py's synthetic
            gemma-4, Qwen2.5-7B and 3840-wide rows were bitwise the twin at
            every table row on an L4; on a ROCm build on the aligned ragged
            widths it was gated at there (LEAN_RAGGED_ROCM: the expert
            records' down rows). A ragged row at any other C, and any other
            ragged row on a ROCm build, keeps the scheduled decoder the twin
            is order-matched to. (A ragged row's whole blocks accumulate
            without the bounds select and its partial block apart
            (radix_kernel_gpu._gemv), so the twin's unrolled loop and the
            served rolled one contract the same products into FMAs: before
            that split, the twin contracted its whole blocks' products where
            the served loop, under either decoder, computed FMUL, FSEL and
            FADD, the same sum only for a bf16-valued activation.) On gfx1151
            it compiles to 25 AMDGCN instructions per weight per thread
            against the scheduled decoder's 58 (one block per program, one
            warp; 26.7 against 64 for the whole row, which no longer
            spills), and the multi-column kernel at M = 5 to 43 against 76;
            on the Qwen3.8-27B sip pack its GEMV is bitwise the scheduled
            decoder's on every trunk tensor (bench/radix_lean_gate.py) at
            0.94-0.99x its time per shape class (docs/pack-format.md has the
            multi-column timing). Other ROCm parts take it unmeasured, as
            they take the lean gulp decoder.
      gulp  a lean gulp decoder for gulp's widths (2, 2, 4, 8), the only
            ones it reads: on a ROCm build radix_kernel_gpu._decode_gulp_lean
            (measured on gfx1151) on whole-block rows, on a CUDA build
            _decode_gulp_lean_cuda, the same bits in fewer SASS instructions
            per weight (measured on an L4, an L40S and an H100 at the CUDA
            table's scheduled row), on whole-block rows and aligned ragged
            rows as for sip (a ragged row runs _decode_gulp_lean's code
            inside it). Their decoded bits are the scheduled decoder's on
            ragged rows too (bench/radix_lean_interp.py). On gfx1151 the
            ragged fixtures of bench/radix_twin_bitpin.py (512x513, 7x33,
            3x1025, 17x3079: odd C) differed from the twin in the last bits
            of the fp32 GEMV at every table row, fp fusion off or on, as the
            lean sip decoder's did on an L4: the layout above.

    DRINKME_RADIX_DECODER=scheduled or =lean forces one for A/B runs (lean
    where it applies: a whole-block or aligned ragged row, either build).
    Read once per (widths, whole_blocks, aligned)."""
    from .radix_schedule import _backend_family

    mode = os.environ.get(DECODER_ENV, "").strip()
    if mode not in ("", "scheduled", "lean"):
        raise ValueError(f"{DECODER_ENV}={mode!r}: scheduled or lean")
    widths = tuple(int(w) for w in widths)
    cuda = _backend_family() == "cuda"
    # the rows a lean decoder serves by default: whole blocks, and on CUDA
    # aligned ragged rows too; DRINKME_RADIX_DECODER=lean takes aligned
    # ragged rows on either build
    fits = whole_blocks or (aligned and (cuda or mode == "lean"))
    gated = aligned and cols is not None and int(cols) in LEAN_RAGGED_ROCM
    sip = len(widths) == 2 and widths[0] == 3 and widths[1] == EXP and (fits or gated)
    gulp = widths == (2, 2, 4, EXP) and fits
    if mode == "scheduled" or not (sip or gulp):
        return DECODER_SCHEDULED
    if sip:
        return DECODER_SIP_LEAN
    return DECODER_GULP_LEAN_CUDA if cuda else DECODER_GULP_LEAN


def _args(p: dict):
    """The argument tail every radix_kernel_gpu kernel takes after its own
    outputs/inputs: (data, offsets, palette, schedule, scale, C, M, E,
    WIDTHS, B, DECODER) — the runtime dict's three streams and the gulp
    schedule buffer (empty for sip), a `scale` pointer (a dummy: bf16's
    E == 8 never reads it, so rx_data stands in), the row width, bf16's 7
    mantissa / 8 exponent bits, the tier widths, the block size, and the
    scheduled decoder's index. For a twin dict (_raw) `data` is the bf16
    weight and the other four pointers stand in for streams RAW=True never
    reads; the scalars are the radix tensor's."""
    if _raw(p):
        w = p["weight"]
        return (w, w, w, w, w, int(p["C"]), MANT, EXP, tuple(int(x) for x in p["widths"]),
                int(p["block_size"]), DECODER_SCHEDULED)
    widths = tuple(int(w) for w in p["widths"])
    C, B = int(p["C"]), int(p["block_size"])
    return (p["rx_data"], p["rx_offsets"], p["rx_palette"], p["rx_schedule"], p["rx_data"],
            C, MANT, EXP, widths, B, _decoder(widths, C % B == 0, C % LEAN_RAGGED_ALIGN == 0, C))


def launch_of(p: dict) -> dict:
    """The tensor's launch schedule (radix_schedule.Launch.as_dict()); a
    dict without one runs at the `spike` schedule."""
    return p.get("rx_launch") or dict(gemv_tiles=TILES, gemv_warps=NUM_WARPS,
                                       mc_tiles=TILES, mc_warps=NUM_WARPS, mc_scalar=False)


def _splits(p: dict, arm: str = "gemv") -> tuple[int, int, int, int]:
    """(nb, tiles, splits, num_warps) for the arm: tiles = blocks per
    program (the whole row when the schedule says 0), splits = programs per
    row (1 = no split-K: the kernel writes the output itself)."""
    nb = triton.cdiv(int(p["C"]), int(p["block_size"]))
    cfg = launch_of(p)
    tiles = int(cfg[arm + "_tiles"]) or nb
    tiles = min(tiles, nb)
    return nb, tiles, triton.cdiv(nb, tiles), int(cfg[arm + "_warps"])


def prepare_schedule(data, offsets, C: int, widths, B: int, nblocks: int):
    """The gulp profile's per-block stream lengths (2 bytes/block), on
    the device — radix_kernel_gpu._prepare_schedule; radix_pack.schedule_np
    is its CPU twin (pinned equal in bench/radix_gemv_bitpin.py)."""
    sched = torch.empty(nblocks, dtype=torch.uint16, device=data.device)
    _prepare_schedule[(nblocks,)](data, offsets, sched, C, MANT, tuple(int(w) for w in widths),
                                  B, num_warps=2)
    return sched


def gemv_fused(p: dict, x: torch.Tensor, bias, out_dtype=torch.bfloat16) -> torch.Tensor:
    """The M=1 arm: x [C] (bf16 or fp32) -> [1, R] in `out_dtype`, bias (if
    any) added in fp32 before the single rounding: one _gemv launch of
    R * splits programs (the bias fused in-kernel when splits == 1), else
    the split-K partials [R, splits] reduced and biased by _finish — at
    the tensor's launch schedule (_splits)."""
    R = int(p["R"])
    x = x.reshape(1, -1).contiguous()
    nb, tiles, splits, warps = _splits(p, "gemv")
    out = torch.empty((1, R), dtype=out_dtype, device=x.device)
    partial = out if splits == 1 else torch.empty((R, splits), dtype=torch.float32, device=x.device)
    has_bias = bias is not None
    args = _args(p)
    b = bias.contiguous() if has_bias else args[0]
    _gemv[(R * splits, 1)](partial, x, b, *args, tiles, splits, has_bias, RAW=_raw(p),
                           num_warps=warps, enable_fp_fusion=FUSION)
    if splits != 1:
        _finish[(triton.cdiv(R, 128),)](out, partial, b, R, R, splits,
                                        triton.next_power_of_2(splits), has_bias, num_warps=4)
    return out


def gemv(p: dict, x: torch.Tensor) -> torch.Tensor:
    """The M=1 arm's fp32 [R] result, no bias — the unfused half, for the
    M > MC_MAX row loop and the gates (CompressedLinear._gemv_row's contract)."""
    return gemv_fused(p, x, None, torch.float32).reshape(-1)


def gemv_rows(p: dict, x: torch.Tensor, rows: torch.Tensor, bias=None,
              out_dtype=torch.bfloat16) -> torch.Tensor:
    """The M=1 arm over K of the tensor's R rows: x [C] (bf16 or fp32) and
    `rows` (int32 [K] on the device, each < R) -> [1, K] in `out_dtype`,
    entry i the gemv_fused result of row rows[i] at the same launch
    schedule (_gemv_rows), the other rows' blocks never read. `bias`, when
    given, is in subset order ([K]). A twin dict has no row-subset arm
    here (the draft's projection is the compressed head's)."""
    if _raw(p):
        raise ValueError("radix gemv_rows: a twin dict has no row-subset arm")
    K = int(rows.numel())
    x = x.reshape(1, -1).contiguous()
    nb, tiles, splits, warps = _splits(p, "gemv")
    out = torch.empty((1, K), dtype=out_dtype, device=x.device)
    partial = out if splits == 1 else torch.empty((K, splits), dtype=torch.float32, device=x.device)
    has_bias = bias is not None
    args = _args(p)
    b = bias.contiguous() if has_bias else args[0]
    _gemv_rows[(K * splits, 1)](partial, x, b, rows, *args, tiles, splits, has_bias,
                                num_warps=warps, enable_fp_fusion=FUSION)
    if splits != 1:
        _finish[(triton.cdiv(K, 128),)](out, partial, b, K, K, splits,
                                        triton.next_power_of_2(splits), has_bias, num_warps=4)
    return out


def gemv_groups(p: dict, x: torch.Tensor, ids: torch.Tensor, rg: int, xg: int,
                out_dtype=torch.bfloat16, decoder: int | None = None) -> torch.Tensor:
    """The M=1 arm over groups of `rg` consecutive rows (_gemv_rows at RG =
    rg): `ids` [G] (the device's integer ids, any int dtype; never read on
    the host) picks rows [ids[g] * rg, (ids[g] + 1) * rg) for group g, in
    order, and the result [G * rg] in `out_dtype` holds group g's rows at
    [g * rg, (g + 1) * rg), each entry the gemv_fused result of its row at
    the same launch schedule, rounded once. `xg` picks the activation: 0 =
    the one row x [C] shared by every group, else row j // xg of x [*, C]
    for result j. `p` is a radix runtime dict or a twin dict (RAW=True: the
    order-matched twin of the same launches). swap.CompressedExperts'
    decode: an expert record's gate_up at rg = 2I, its down at rg = H with
    xg = H (each pair's activation row). `decoder` forces the radix
    decoder (DECODER_*; None = _decoder's)."""
    K = int(ids.numel()) * int(rg)
    x = x.contiguous()
    nb, tiles, splits, warps = _splits(p, "gemv")
    out = torch.empty(K, dtype=out_dtype, device=x.device)
    partial = out if splits == 1 else torch.empty((K, splits), dtype=torch.float32, device=x.device)
    args = _args(p)
    if decoder is not None and not _raw(p):
        args = args[:-1] + (int(decoder),)
    _gemv_rows[(K * splits, 1)](partial, x, args[0], ids, *args, tiles, splits, False, int(rg), int(xg),
                                RAW=_raw(p), num_warps=warps, enable_fp_fusion=FUSION)
    if splits != 1:
        _finish[(triton.cdiv(K, 128),)](out, partial, args[0], K, K, splits,
                                        triton.next_power_of_2(splits), False, num_warps=4)
    return out


def gemv_mc(p: dict, x: torch.Tensor) -> torch.Tensor:
    """The multi-column arm: x [M, C] (bf16 or fp32), 1 <= M <= MC_MAX ->
    fp32 [M, R] (CompressedLinear._gemv_cols's contract; the epilogue adds
    the bias and rounds once)."""
    M = x.shape[0]
    if not 1 <= M <= MC_MAX:
        raise ValueError(f"radix gemv_mc: M={M} outside 1..{MC_MAX}")
    R = int(p["R"])
    x = x.contiguous()
    nb, tiles, splits, warps = _splits(p, "mc")
    out = torch.empty((M, R), dtype=torch.float32, device=x.device)
    partial = out if splits == 1 else torch.empty((M * R, splits), dtype=torch.float32,
                                                  device=x.device)
    args = _args(p)
    _gemv_mc[(R * splits,)](partial, x, *args, tiles, splits, M, RAW=_raw(p),
                            SCALAR=bool(launch_of(p).get("mc_scalar", False)),
                            num_warps=warps, enable_fp_fusion=FUSION)
    if splits != 1:
        _finish[(triton.cdiv(M * R, 128),)](out, partial, args[0], M * R, R, splits,
                                            triton.next_power_of_2(splits), False, num_warps=4)
    return out


def gemv_narrow(w: torch.Tensor, x: torch.Tensor, bias, block: int, num_warps: int) -> torch.Tensor:
    """swap.NarrowLinear's forward for 1 <= M <= MC_MAX rows: x [M, C] (bf16
    or fp32) against the row-major bf16 weight w [R, C] -> [M, R] in x's
    dtype, the bias (if any) added in fp32 before the one rounding. ONE
    launch of R programs of _gemv_narrow, `block`-wide chunks at
    `num_warps`."""
    M, C = x.shape
    if not 1 <= M <= MC_MAX:
        raise ValueError(f"gemv_narrow: M={M} outside 1..{MC_MAX}")
    R = w.shape[0]
    x = x.contiguous()
    out = torch.empty((M, R), dtype=x.dtype, device=x.device)
    has_bias = bias is not None
    _gemv_narrow[(R,)](out, x, w, bias if has_bias else w, C, M, block, has_bias, num_warps=num_warps)
    return out


def decode_bits(p: dict, num_warps: int = NUM_WARPS) -> torch.Tensor:
    """The dense arm's decode: every block once, the decoder _decoder selects, to
    the original uint16 bit patterns [R, C] — one _dense program per
    block, DEQUANT off (the bits are stored, not widened).
    `num_warps` is the gates' knob: the decoder is pinned bit-exact at every
    warp count the gemv schedule can run at (bench/radix_schedule_bitpin.py)."""
    R, C, B = int(p["R"]), int(p["C"]), int(p["block_size"])
    out = torch.empty((R, C), dtype=torch.uint16, device=p["rx_data"].device)
    _dense[(R * triton.cdiv(C, B),)](out, *_args(p), False, num_warps=num_warps)
    return out


def decode_weight(p: dict) -> torch.Tensor:
    """The transient bf16 weight [R, C] for F.linear."""
    return decode_bits(p).view(torch.bfloat16)


def read_bytes(p: dict) -> int:
    """Bytes one GEMV/MC call streams from the device: the payload (NW
    words — not the zero pad after it, which no well-formed block reads),
    the directory, the lookup tables and (gulp) the schedule."""
    words = int(p["NW"]) if "NW" in p else p["rx_data"].numel()
    return words * 4 + sum(p[k].numel() * p[k].element_size()
                           for k in ("rx_offsets", "rx_palette", "rx_schedule"))


# ------------------------------------------------- the experts, fused ---
# serving/fusion.py's "moe" fusion: CompressedExperts' decode in two launches
# where it was six (gate_up GEMV, act, product, down GEMV, weight product,
# slot sum). Each kernel runs _gemv_rows' row loop (the same blocks, decoder
# and fused epilogue rounding) at a whole-row launch (one program per row,
# SPLITS == 1: gfx1151's expert rows) and keeps the unfused route's roundings
# around it, so the row sums are the only arithmetic whose order may move.

@triton.jit
def _row_dot(xb, data, offsets, palette, schedule, scale, row, C: tl.constexpr, M: tl.constexpr,
             E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr, DECODER: tl.constexpr,
             RAW: tl.constexpr):
    """One whole row's fp32 sum against the activation row at `xb`: the
    loop of _gemv_rows at TILES = NB (its ragged-row peel included)."""
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    NB: tl.constexpr = triton.cdiv(C, B)
    FULL: tl.constexpr = NB if C % B == 0 else C // B
    for tile in range(0, FULL):
        col = tile * B + lane
        if RAW:
            weight = _raw_weight(data, row, col, xb, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                    tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        value = _widen(tl.load(xb + col, mask=col < C, other=0), DECODER)
        if C % B == 0:
            acc += tl.where(col < C, value * weight, 0)
        else:
            acc += value * weight
    if C % B != 0:
        col = FULL * B + lane
        if RAW:
            weight = _raw_weight(data, row, col, xb, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + FULL,
                                    C - FULL * B, row, col, C, M, E, WIDTHS, B, DECODER)
        value = _widen(tl.load(xb + col, mask=col < C, other=0), DECODER)
        acc += tl.where(col < C, value * weight, 0)
    return tl.sum(acc)


@triton.jit
def _slot_expert(ids, t, s, NE, K: tl.constexpr, SHARED: tl.constexpr):
    """Pair (token t, slot s)'s expert: the router's ids[t, s], or the
    shared expert's record slot NE at s == K (the records' last slot)."""
    if SHARED:
        e = tl.load(ids + t.to(tl.int64) * K + tl.minimum(s, K - 1)).to(tl.int32)
        return tl.where(s == K, NE, e)
    else:
        return tl.load(ids + t.to(tl.int64) * K + s).to(tl.int32)


@triton.jit
def _experts_gate_up(out, x, ids, data, offsets, palette, schedule, scale, C: tl.constexpr, M: tl.constexpr,
                     E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr, DECODER: tl.constexpr,
                     I: tl.constexpr, K: tl.constexpr, NE, SHARED: tl.constexpr, XT: tl.constexpr,
                     RAW: tl.constexpr):
    """Program p * I + j: pair p's gate row j and up row I + j of its
    expert's [2I, C] gate_up slice, both against the pair's token's x (XT:
    one x row per token, else the one row), each sum rounded to out's dtype
    as gemv_groups rounds, then act(gate) * up as transformers'
    _default_apply_gate with a SiLU: silu rounded to out's dtype, the
    product rounded. out [P, I], the pairs token-major (t * (K + SHARED) + s)."""
    program = tl.program_id(0)
    p = program // I
    j = program % I
    KK: tl.constexpr = K + SHARED
    t = p // KK
    e = _slot_expert(ids, t, p % KK, NE, K, SHARED)
    if XT:
        xb = x + t.to(tl.int64) * C
    else:
        xb = x
    row = e * (2 * I) + j
    dt = out.dtype.element_ty
    g = _row_dot(xb, data, offsets, palette, schedule, scale, row, C, M, E, WIDTHS, B, DECODER, RAW)
    u = _row_dot(xb, data, offsets, palette, schedule, scale, row + I, C, M, E, WIDTHS, B, DECODER, RAW)
    g = g.to(dt).to(tl.float32)
    a = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
    tl.store(out + program, (a * u.to(dt).to(tl.float32)).to(dt))


@triton.jit
def _experts_down(out, h, ids, wts, sgate, data, offsets, palette, schedule, scale, C: tl.constexpr,
                  M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                  DECODER: tl.constexpr, H: tl.constexpr, K: tl.constexpr, NE, SHARED: tl.constexpr,
                  RAW: tl.constexpr):
    """Program t * H + r: output row r of token t, summed over its K (+ the
    shared) slots in slot order, as the unfused route's combine: each
    slot's down row r against its pair's h row rounded to out's dtype (the
    GEMV's rounding), times the slot's weight (the router's, or
    sigmoid(shared gate) rounded, for the shared slot) rounded, accumulated
    in fp32 and rounded once."""
    program = tl.program_id(0)
    t = program // H
    r = program % H
    KK: tl.constexpr = K + SHARED
    dt = out.dtype.element_ty
    total = 0.0
    for s in range(0, KK):
        e = _slot_expert(ids, t, s, NE, K, SHARED)
        hb = h + (t * KK + s).to(tl.int64) * C
        y = _row_dot(hb, data, offsets, palette, schedule, scale, e * H + r, C, M, E, WIDTHS, B, DECODER, RAW)
        y = y.to(dt).to(tl.float32)
        if SHARED:
            g = tl.load(sgate + t).to(tl.float32)
            ws = (1.0 / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
            wr = tl.load(wts + t.to(tl.int64) * K + tl.minimum(s, K - 1)).to(tl.float32)
            w = tl.where(s == K, ws, wr)
        else:
            w = tl.load(wts + t.to(tl.int64) * K + s).to(tl.float32)
        total += (y * w).to(dt).to(tl.float32)
    tl.store(out + program, total.to(dt))


def experts_fusable(p: dict) -> bool:
    """The record runs the fused experts kernels: its launch row is one
    program per row (no split-K partials to finish)."""
    return _splits(p, "gemv")[2] == 1


def experts_gate_up(p: dict, x: torch.Tensor, ids: torch.Tensor, K: int, I: int, NE: int, shared: bool,
                    out_dtype=torch.bfloat16) -> torch.Tensor:
    """The fused gate_up + act: x [T, C] (T = 1: one row for every pair),
    ids [T, K] contiguous -> h [T * (K + shared), I] (_experts_gate_up). One
    launch at the record's launch row (experts_fusable)."""
    T = int(ids.shape[0])
    P = T * (K + int(shared))
    x = x.contiguous()
    _nb, _tiles, splits, warps = _splits(p, "gemv")
    if splits != 1:
        raise ValueError("experts_gate_up: the record's launch row splits the row (experts_fusable)")
    out = torch.empty((P, I), dtype=out_dtype, device=x.device)
    _experts_gate_up[(P * I,)](out, x, ids, *_args(p), I, K, int(NE), bool(shared), T > 1, RAW=_raw(p),
                               num_warps=warps, enable_fp_fusion=FUSION)
    return out


def experts_down(p: dict, h: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, sgate, K: int, H: int, NE: int,
                 out_dtype=torch.bfloat16) -> torch.Tensor:
    """The fused down + combine: h [T * (K + shared), C] (experts_gate_up's),
    ids / wts [T, K] contiguous, sgate [T] (the shared gate's logit, or
    None) -> [T, H] (_experts_down). One launch."""
    T = int(ids.shape[0])
    shared = sgate is not None
    _nb, _tiles, splits, warps = _splits(p, "gemv")
    if splits != 1:
        raise ValueError("experts_down: the record's launch row splits the row (experts_fusable)")
    out = torch.empty((T, H), dtype=out_dtype, device=h.device)
    _experts_down[(T * H,)](out, h, ids, wts, sgate if shared else wts, *_args(p), H, K, int(NE), shared,
                            RAW=_raw(p), num_warps=warps, enable_fp_fusion=FUSION)
    return out


# ------------------------------------------- the experts, by distinct expert ---
# A speculative verify's M = 2..8 rows (serving/mtp.py) through an experts
# module: the per-pair route above reads an expert's rows once per (token,
# slot) pair that routes to it, M * (k + shared) pairs, where the M tokens
# route to far fewer distinct experts (measured on Ornith-1.5-35B-A3B's chat
# verify, 256 experts, k = 8: 13.2 distinct at M = 2 for 18 pairs, 25.0 at
# M = 5 for 45, with the shared slot). The union route reads each distinct
# expert's rows once and dots them against all M tokens' activations:
#   _union_plan      one program: the pairs' experts, in token-major pair
#                    order, deduplicated in first-occurrence order on the
#                    device (no host sync, no data-dependent shape): `uniq`
#                    [P] the distinct experts then -1, `slot` [P] each
#                    pair's index into them
#   _union_gate_up   program (u, j): distinct expert u's gate row j and up
#                    row I + j decoded once, each against every token's x
#                    -> h [P, M, I] at (u, t), act(gate) * up in its store
#   _union_down      program (u, r): its down row r decoded once, against
#                    each token's h at (u, t) -> y [P, M, H]
#   _union_combine   program (t, block of r): the token's k (+ shared) slots
#                    in slot order, each y at (slot's u, t) times its weight
# The roundings are the fused per-pair kernels' (each dot product rounded to
# x's dtype, silu and the product rounded, each slot's weighted product
# rounded, the slots accumulated in fp32 and rounded once), so the route
# differs from them only in each dot product's summation order: one [MT, B]
# accumulator per row reduced along B, against _row_dot's [B] one. A token
# that does not route to a distinct expert gets its dot products computed
# anyway (finite, never read): compute the decode already paid for.

@triton.jit
def _cols_add(acc, xb, XS, NT, col, inb, weight, DECODER: tl.constexpr, MT: tl.constexpr,
              SCALAR: tl.constexpr):
    """One block's products for every token row into the accumulator:
    [MT, B] vectors (the block's products added lane by lane), or under
    SCALAR an [MT] vector of scalars (each token's products summed per
    block, one token at a time: the [B] products of one row are live at
    once, as in the per-pair kernel)."""
    tt = tl.arange(0, MT)
    if SCALAR:
        for t in tl.static_range(MT):
            v = _widen(tl.load(xb + t * XS + col, mask=inb & (t < NT), other=0), DECODER)
            acc = tl.where(tt == t, acc + tl.sum(tl.where(inb, v * weight, 0)), acc)
        return acc
    else:
        xrow = xb + tt[:, None].to(tl.int64) * XS
        value = _widen(tl.load(xrow + col[None, :], mask=(tt[:, None] < NT) & inb[None, :], other=0), DECODER)
        return acc + tl.where(inb[None, :], value * weight[None, :], 0)


@triton.jit
def _row_dot_cols(xb, XS, NT, data, offsets, palette, schedule, scale, row, C: tl.constexpr,
                  M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                  DECODER: tl.constexpr, RAW: tl.constexpr, MT: tl.constexpr, SCALAR: tl.constexpr):
    """_row_dot over NT (<= MT) activation rows, row t at xb + t * XS: the
    row's blocks decoded once, an [MT, B] fp32 accumulator reduced along B
    at the end (or under SCALAR [MT] scalars summed block by block) -> [MT]
    (rows t >= NT give 0)."""
    lane = tl.arange(0, B)
    if SCALAR:
        acc = tl.zeros((MT,), tl.float32)
    else:
        acc = tl.zeros((MT, B), tl.float32)
    NB: tl.constexpr = triton.cdiv(C, B)
    FULL: tl.constexpr = NB if C % B == 0 else C // B
    for tile in range(0, FULL):
        col = tile * B + lane
        if RAW:
            weight = _raw_weight(data, row, col, xb, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                    tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        acc = _cols_add(acc, xb, XS, NT, col, col < C, weight, DECODER, MT, SCALAR)
    if C % B != 0:
        col = FULL * B + lane
        if RAW:
            weight = _raw_weight(data, row, col, xb, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + FULL,
                                    C - FULL * B, row, col, C, M, E, WIDTHS, B, DECODER)
        acc = _cols_add(acc, xb, XS, NT, col, col < C, weight, DECODER, MT, SCALAR)
    if SCALAR:
        return acc
    else:
        return tl.sum(acc, axis=1)


@triton.jit
def _union_plan(ids, uniq, slot, T, K: tl.constexpr, NE, SHARED: tl.constexpr, PP: tl.constexpr):
    """One program over the P = T * (K + SHARED) pairs (token-major, the
    shared slot NE last): slot[i] = the index of pair i's expert among the
    distinct experts in first-occurrence order, uniq[0..U) = those experts,
    uniq[U..P) = -1."""
    KK: tl.constexpr = K + SHARED
    i = tl.arange(0, PP)
    P = T * KK
    t = i // KK
    s = i % KK
    live = i < P
    e = tl.load(ids + t * K + tl.minimum(s, K - 1), mask=live, other=0).to(tl.int32)
    if SHARED:
        e = tl.where(s == K, NE, e)
    e = tl.where(live, e, -1 - i)  # padding: distinct, and never a real expert
    j = tl.arange(0, PP)
    eq = e[:, None] == e[None, :]
    first = tl.min(tl.where(eq, j[None, :], PP), axis=1)
    is_first = (first == i) & live
    before = tl.sum(tl.where((j[None, :] < i[:, None]) & is_first[None, :], 1, 0), axis=1)
    mine = tl.sum(tl.where(j[None, :] == first[:, None], before[None, :], 0), axis=1)
    tl.store(slot + i, mine, mask=live)
    count = tl.sum(is_first.to(tl.int32))
    tl.store(uniq + i, tl.full((PP,), -1, tl.int32), mask=live & (i >= count))
    tl.store(uniq + before, e, mask=is_first)


@triton.jit
def _union_gate_up(out, x, uniq, T, data, offsets, palette, schedule, scale, C: tl.constexpr,
                   M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                   DECODER: tl.constexpr, I: tl.constexpr, RAW: tl.constexpr, MT: tl.constexpr,
                   SCALAR: tl.constexpr):
    """Program u * I + j: distinct expert uniq[u]'s gate row j and up row
    I + j against every token's x row, act(gate) * up rounded as
    _experts_gate_up's -> out[(u * T + t) * I + j]. A program past the
    distinct experts (uniq -1) reads nothing."""
    program = tl.program_id(0)
    u = program // I
    j = program % I
    e = tl.load(uniq + u)
    if e >= 0:
        row = e * (2 * I) + j
        dt = out.dtype.element_ty
        g = _row_dot_cols(x, C, T, data, offsets, palette, schedule, scale, row, C, M, E, WIDTHS, B,
                          DECODER, RAW, MT, SCALAR)
        up = _row_dot_cols(x, C, T, data, offsets, palette, schedule, scale, row + I, C, M, E, WIDTHS, B,
                           DECODER, RAW, MT, SCALAR)
        g = g.to(dt).to(tl.float32)
        a = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
        tt = tl.arange(0, MT)
        tl.store(out + (u * T + tt).to(tl.int64) * I + j, (a * up.to(dt).to(tl.float32)).to(dt), mask=tt < T)


@triton.jit
def _union_down(out, h, uniq, T, data, offsets, palette, schedule, scale, C: tl.constexpr,
                M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                DECODER: tl.constexpr, H: tl.constexpr, RAW: tl.constexpr, MT: tl.constexpr,
                SCALAR: tl.constexpr):
    """Program u * H + r: distinct expert uniq[u]'s down row r against each
    token's h at (u, t), rounded to out's dtype -> out[(u * T + t) * H + r]."""
    program = tl.program_id(0)
    u = program // H
    r = program % H
    e = tl.load(uniq + u)
    if e >= 0:
        dt = out.dtype.element_ty
        y = _row_dot_cols(h + (u * T).to(tl.int64) * C, C, T, data, offsets, palette, schedule, scale,
                          e * H + r, C, M, E, WIDTHS, B, DECODER, RAW, MT, SCALAR)
        tt = tl.arange(0, MT)
        tl.store(out + (u * T + tt).to(tl.int64) * H + r, y.to(dt), mask=tt < T)


@triton.jit
def _union_combine(out, y, slot, wts, sgate, T, H: tl.constexpr, K: tl.constexpr, SHARED: tl.constexpr,
                   BH: tl.constexpr):
    """Program (t, block): token t's output rows, its K (+ the shared) slots
    in slot order, each slot's y at (its distinct expert, t) times its
    weight (the router's, or sigmoid(shared gate) rounded) rounded, summed
    in fp32 and rounded once: _experts_down's combine."""
    t = tl.program_id(0)
    r = tl.program_id(1) * BH + tl.arange(0, BH)
    KK: tl.constexpr = K + SHARED
    dt = out.dtype.element_ty
    total = tl.zeros((BH,), tl.float32)
    for s in range(0, KK):
        u = tl.load(slot + t * KK + s)
        yv = tl.load(y + (u * T + t).to(tl.int64) * H + r, mask=r < H, other=0).to(tl.float32)
        if SHARED:
            g = tl.load(sgate + t).to(tl.float32)
            ws = (1.0 / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
            wr = tl.load(wts + t.to(tl.int64) * K + tl.minimum(s, K - 1)).to(tl.float32)
            w = tl.where(s == K, ws, wr)
        else:
            w = tl.load(wts + t.to(tl.int64) * K + s).to(tl.float32)
        total += (yv * w).to(dt).to(tl.float32)
    tl.store(out + t.to(tl.int64) * H + r, total.to(dt), mask=r < H)


UNION_MAX = MC_MAX  # the verify window the union route serves (tokens per call)


# the union GEMVs' accumulator layout (radix_ops._cols_add): True, the
# per-block scalars at the records' launch-row warps; False, [MT, B] vectors
# at a warp per token row (bench/moe_verify_routes.py measured both)
UNION_SCALAR = True
# the most tokens one union pass holds: more are split into balanced groups,
# each its own pass (exact: a token's output depends on its own routes only)
UNION_CHUNK = 4


def experts_union(gu: dict, dn: dict, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, sgate,
                  K: int, I: int, H: int, NE: int, out_dtype=torch.bfloat16, warps: int | None = None,
                  scalar: bool | None = None, chunk: int | None = None):
    """The experts' decode by distinct expert (the section's comment): x
    [T, H] for 2 <= T <= UNION_MAX tokens, ids / wts [T, K] contiguous,
    sgate [T] (the shared gate's logit, or None) -> [T, H]. Four launches,
    every one of a fixed shape, per group of at most `chunk` tokens
    (UNION_CHUNK). `warps` / `scalar` / `chunk` override the GEMVs' warps,
    the accumulator layout and the group size (an instrument's knobs)."""
    scalar = UNION_SCALAR if scalar is None else scalar
    chunk = UNION_CHUNK if chunk is None else int(chunk)
    T = int(ids.shape[0])
    if not 1 <= T <= UNION_MAX:
        raise ValueError(f"experts_union: T={T} outside 1..{UNION_MAX}")
    if T > chunk:
        groups = triton.cdiv(T, chunk)
        cuts = [T * g // groups for g in range(groups + 1)]
        return torch.cat([experts_union(gu, dn, x[a:b], ids[a:b], wts[a:b],
                                        None if sgate is None else sgate[a:b], K, I, H, NE, out_dtype,
                                        warps, scalar, b - a)
                          for a, b in zip(cuts, cuts[1:])])
    shared = sgate is not None
    KK = K + int(shared)
    P = T * KK
    dev = x.device
    x = x.contiguous()
    uniq = torch.empty(P, dtype=torch.int32, device=dev)
    slot = torch.empty(P, dtype=torch.int32, device=dev)
    _union_plan[(1,)](ids, uniq, slot, T, K, int(NE), shared, triton.next_power_of_2(P), num_warps=4)
    MT = triton.next_power_of_2(T)
    h = torch.empty((P, T, I), dtype=out_dtype, device=dev)
    # [MT, B] vectors want a warp per token row at least (B / 32 fp32
    # registers a lane per row, as the per-pair kernel's [B] one at the
    # records' one-warp launch row): at one warp MT = 4 and 8 spilled
    # (Ornith-1.5-35B-A3B's whole verify, gfx1151: 106 / 400 ms against the
    # per-pair route's 43 / 52 at M = 3 / 5); the scalars hold one row's [B]
    # products at a time at any warp count
    w_gu = warps or (_splits(gu, "gemv")[3] if scalar else max(_splits(gu, "gemv")[3], MT))
    _union_gate_up[(P * I,)](h, x, uniq, T, *_args(gu), I, RAW=_raw(gu), MT=MT, SCALAR=scalar,
                             num_warps=w_gu, enable_fp_fusion=FUSION)
    y = torch.empty((P, T, H), dtype=out_dtype, device=dev)
    w_dn = warps or (_splits(dn, "gemv")[3] if scalar else max(_splits(dn, "gemv")[3], MT))
    _union_down[(P * H,)](y, h, uniq, T, *_args(dn), H, RAW=_raw(dn), MT=MT, SCALAR=scalar,
                          num_warps=w_dn, enable_fp_fusion=FUSION)
    out = torch.empty((T, H), dtype=out_dtype, device=dev)
    BH = 256
    _union_combine[(T, triton.cdiv(H, BH))](out, y, slot, wts, sgate if shared else wts, T, H, K, shared, BH,
                                            num_warps=4)
    return out


# ------------------------------------------- the experts, grouped by expert ---
# A prefill's T tokens through an experts module below the transient switch
# (codec/swap_experts.py, THE GROUPED ROUTE): the per-pair route above reads an
# expert's rows once per (token, slot) pair routed to it, T * (k + shared)
# reads, where a prefill's pairs land on at most E (+ 1) experts; the union
# route's one-program dedupe is quadratic in the pairs. The grouped route
# sorts the pairs by expert on the device and cuts each expert's pairs into
# CHUNKS of at most MAXM (no host sync, no data-dependent shape: the grid is
# the chunk count's bound, and a program past the last chunk reads nothing):
#   grouped_plan     torch.sort (stable) of the pairs' experts -> `sid` (the
#                    sorted experts) and `order` (the pair at each sorted
#                    position, token-major within an expert), then one
#                    program (_grouped_plan): the chunk table, (its first
#                    sorted position, its expert) per chunk, -1 past the last
#   _grouped_rows    program (c, b): chunk c's expert's row b (or, GATE, its
#                    gate row b and up row I + b) decoded ONCE per block,
#                    dotted with each of the chunk's <= MAXM activation rows
#                    (a dynamic loop: a chunk of one pair costs one dot), the
#                    per-block sums added into a [MAXM] fp32 vector, rounded
#                    once to out's dtype at the store (GATE: act(gate) * up
#                    rounded as _experts_gate_up's)
#   _grouped_combine program (t, block of r): token t's k (+ the shared)
#                    slots in slot order, _union_combine's arithmetic over
#                    y in pair order
# A pair's dot product is the GEMV's (each block's products summed, the
# blocks summed in order, one rounding), so the route differs from the
# per-pair one only in each dot product's summation order; a pair's result
# does not depend on which pairs share its chunk. RAW=True is the twin: the
# same source, the decode replaced by _raw_weight's load.

@triton.jit
def _imax(a, b):
    return tl.maximum(a, b)


@triton.jit
def _grouped_plan(sid, chunks, P, NCH, MAXM: tl.constexpr, BLK: tl.constexpr):
    """One program over the P sorted experts `sid`, BLK at a time, carrying
    the run start and the chunk count across steps: a chunk starts at
    every MAXM-th position of each expert's run, chunks[2c] its first
    sorted position, chunks[2c + 1] its expert; chunks past the last hold
    -1 up to NCH (the launch's bound)."""
    lane = tl.arange(0, BLK)
    run = 0
    count = 0
    for b0 in range(0, P, BLK):
        i = b0 + lane
        live = i < P
        e = tl.load(sid + i, mask=live, other=-1)
        prev = tl.load(sid + i - 1, mask=live & (i > 0), other=-1)
        first = live & ((i == 0) | (e != prev))
        rs = tl.maximum(tl.associative_scan(tl.where(first, i, 0), 0, _imax), run)
        cs = live & ((i - rs) % MAXM == 0)
        c = count + tl.cumsum(cs.to(tl.int32), 0) - 1
        tl.store(chunks + 2 * c, i, mask=cs)
        tl.store(chunks + 2 * c + 1, e.to(tl.int32), mask=cs)
        run = tl.max(tl.where(live, rs, 0), 0)
        count += tl.sum(cs.to(tl.int32), 0)
    for c0 in range(0, NCH, BLK):
        j = c0 + lane
        tl.store(chunks + 2 * j, tl.full((BLK,), -1, tl.int32), mask=(j >= count) & (j < NCH))


@triton.jit
def _grouped_dot(acc, x, order, p0, n, t_idx, col, inb, weight, C: tl.constexpr, XDIV: tl.constexpr,
                 XS: tl.constexpr, MASK: tl.constexpr, DECODER: tl.constexpr):
    """One block's dot products for the chunk's n pairs into acc [MAXM]:
    pair t's activation row (sorted row p0 + t under XS, else row
    order[p0 + t] // XDIV, its token's), its block's products summed (the
    bounds select under MASK, the ragged row's partial block), added at t."""
    for t in range(0, n):
        if XS:
            xr = x + (p0 + t).to(tl.int64) * C
        else:
            xr = x + (tl.load(order + p0 + t) // XDIV).to(tl.int64) * C
        if MASK:
            v = _widen(tl.load(xr + col, mask=inb, other=0), DECODER)
            s = tl.sum(tl.where(inb, v * weight, 0))
        else:
            v = _widen(tl.load(xr + col), DECODER)
            s = tl.sum(v * weight)
        acc = tl.where(t_idx == t, acc + s, acc)
    return acc


@triton.jit
def _grouped_dot2(acc, acc2, x, order, p0, n, t_idx, col, inb, weight, weight2, C: tl.constexpr,
                  XDIV: tl.constexpr, XS: tl.constexpr, MASK: tl.constexpr, DECODER: tl.constexpr):
    """_grouped_dot for two rows at once: each pair's activation block
    loaded and widened once, dotted with both rows' blocks."""
    for t in range(0, n):
        if XS:
            xr = x + (p0 + t).to(tl.int64) * C
        else:
            xr = x + (tl.load(order + p0 + t) // XDIV).to(tl.int64) * C
        if MASK:
            v = _widen(tl.load(xr + col, mask=inb, other=0), DECODER)
            s = tl.sum(tl.where(inb, v * weight, 0))
            s2 = tl.sum(tl.where(inb, v * weight2, 0))
        else:
            v = _widen(tl.load(xr + col), DECODER)
            s = tl.sum(v * weight)
            s2 = tl.sum(v * weight2)
        acc = tl.where(t_idx == t, acc + s, acc)
        acc2 = tl.where(t_idx == t, acc2 + s2, acc2)
    return acc, acc2


@triton.jit
def _grouped_rows(out, x, sid, order, chunks, P, data, offsets, palette, schedule, scale, C: tl.constexpr,
                  M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                  DECODER: tl.constexpr, RG: tl.constexpr, NROW: tl.constexpr, XDIV: tl.constexpr,
                  XS: tl.constexpr, OS: tl.constexpr, GATE: tl.constexpr, MAXM: tl.constexpr,
                  TWO: tl.constexpr = False, RAW: tl.constexpr = False):
    """Program c * NROW + b: chunk c's expert e (chunks[2c + 1]), its pairs
    at sorted positions [p0, p0 + n) (p0 = chunks[2c], n the run's length
    there, at most MAXM). Row e * RG + b (GATE: rows e * RG + b and
    e * RG + RG / 2 + b, the gate and up rows of a [gate; up] record)
    decoded once per block, dotted with each pair's activation row (XS: x
    in sorted order, row p0 + t; else the pair's token's row, order[p0 + t]
    // XDIV), stored at out's row of the pair (OS: its sorted position; else
    its pair index order[p0 + t]), column b, rounded to out's dtype once
    (GATE: act(gate) * up as _experts_gate_up rounds it, out [*, RG / 2])."""
    program = tl.program_id(0)
    c = program // NROW
    b = program % NROW
    p0 = tl.load(chunks + 2 * c)
    if p0 >= 0:
        e = tl.load(chunks + 2 * c + 1)
        t_idx = tl.arange(0, MAXM)
        live = (p0 + t_idx) < P
        n = tl.sum((live & (tl.load(sid + p0 + t_idx, mask=live, other=-1) == e)).to(tl.int32), 0)
        HALF: tl.constexpr = RG // 2
        # the program's second row: the up row of its gate row (GATE), the
        # next row (TWO); each activation block loaded once for both
        PAIRED: tl.constexpr = GATE or TWO
        STEP: tl.constexpr = 2 if TWO else 1
        ROFF: tl.constexpr = HALF if GATE else 1
        row = e * RG + b * STEP
        lane = tl.arange(0, B)
        acc = tl.zeros((MAXM,), tl.float32)
        acc2 = tl.zeros((MAXM,), tl.float32)
        NB: tl.constexpr = triton.cdiv(C, B)
        # the GEMV's ragged-row peel (radix_kernel_gpu._gemv): whole blocks
        # without the bounds select, the partial last block apart with it
        FULL: tl.constexpr = NB if C % B == 0 else C // B
        for tile in range(0, FULL):
            col = tile * B + lane
            inb = col < C
            if RAW:
                w = _raw_weight(data, row, col, x, C)
            else:
                w = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile, B, row, col, C,
                                   M, E, WIDTHS, B, DECODER)
            if PAIRED:
                if RAW:
                    w2 = _raw_weight(data, row + ROFF, col, x, C)
                else:
                    w2 = _decode_weight(data, offsets, palette, schedule, scale, (row + ROFF) * NB + tile, B,
                                        row + ROFF, col, C, M, E, WIDTHS, B, DECODER)
                acc, acc2 = _grouped_dot2(acc, acc2, x, order, p0, n, t_idx, col, inb, w, w2, C, XDIV, XS, False,
                                          DECODER)
            else:
                acc = _grouped_dot(acc, x, order, p0, n, t_idx, col, inb, w, C, XDIV, XS, False, DECODER)
        if C % B != 0:
            col = FULL * B + lane
            inb = col < C
            if RAW:
                w = _raw_weight(data, row, col, x, C)
            else:
                w = _decode_weight(data, offsets, palette, schedule, scale, row * NB + FULL, C - FULL * B, row,
                                   col, C, M, E, WIDTHS, B, DECODER)
            if PAIRED:
                if RAW:
                    w2 = _raw_weight(data, row + ROFF, col, x, C)
                else:
                    w2 = _decode_weight(data, offsets, palette, schedule, scale, (row + ROFF) * NB + FULL,
                                        C - FULL * B, row + ROFF, col, C, M, E, WIDTHS, B, DECODER)
                acc, acc2 = _grouped_dot2(acc, acc2, x, order, p0, n, t_idx, col, inb, w, w2, C, XDIV, XS, True,
                                          DECODER)
            else:
                acc = _grouped_dot(acc, x, order, p0, n, t_idx, col, inb, w, C, XDIV, XS, True, DECODER)
        mine = t_idx < n
        if OS:
            pos = (p0 + t_idx).to(tl.int64)
        else:
            pos = tl.load(order + p0 + t_idx, mask=mine, other=0).to(tl.int64)
        dt = out.dtype.element_ty
        if GATE:
            g = acc.to(dt).to(tl.float32)
            a = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
            tl.store(out + pos * HALF + b, (a * acc2.to(dt).to(tl.float32)).to(dt), mask=mine)
        elif TWO:
            tl.store(out + pos * RG + 2 * b, acc.to(dt), mask=mine)
            tl.store(out + pos * RG + 2 * b + 1, acc2.to(dt), mask=mine)
        else:
            tl.store(out + pos * RG + b, acc.to(dt), mask=mine)


@triton.jit
def _grouped_combine(out, y, wts, sgate, H: tl.constexpr, K: tl.constexpr, SHARED: tl.constexpr,
                     BH: tl.constexpr):
    """Program (t, block): token t's output rows, its K (+ the shared) slots
    in slot order, each slot's y (pair order: row t * (K + SHARED) + s)
    times its weight (the router's, or sigmoid(shared gate) rounded)
    rounded, summed in fp32 and rounded once: _union_combine's arithmetic."""
    t = tl.program_id(0)
    r = tl.program_id(1) * BH + tl.arange(0, BH)
    KK: tl.constexpr = K + SHARED
    dt = out.dtype.element_ty
    total = tl.zeros((BH,), tl.float32)
    for s in range(0, KK):
        yv = tl.load(y + (t * KK + s).to(tl.int64) * H + r, mask=r < H, other=0).to(tl.float32)
        if SHARED:
            g = tl.load(sgate + t).to(tl.float32)
            ws = (1.0 / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
            wr = tl.load(wts + t.to(tl.int64) * K + tl.minimum(s, K - 1)).to(tl.float32)
            w = tl.where(s == K, ws, wr)
        else:
            w = tl.load(wts + t.to(tl.int64) * K + s).to(tl.float32)
        total += (yv * w).to(dt).to(tl.float32)
    tl.store(out + t.to(tl.int64) * H + r, total.to(dt), mask=r < H)


# the most pairs one grouped chunk holds (each row decoded once per chunk)
GROUPED_MAXM = 64
# a plain record's program holds two adjacent rows (each activation block
# loaded once for both)
GROUPED_TWO = True
# the plan's step (one program walks the sorted pairs this many at a time)
GROUPED_PLAN_BLOCK = 1024


def grouped_chunks_bound(P: int, S: int, maxm: int) -> int:
    """The chunk count's bound for P pairs over S expert slots, chunks of at
    most maxm: sum over the touched experts of ceil(m_e / maxm) <= (P +
    U (maxm - 1)) // maxm, U <= min(S, P) the experts touched."""
    return min(P, (P + min(S, P) * (maxm - 1)) // maxm)


def grouped_plan(ids: torch.Tensor, S: int, maxm: int | None = None):
    """The grouped route's schedule for the pairs of `ids` [T, KK] (each
    token's experts in slot order, the shared slot last where there is one;
    any integer dtype, on the device): (sid, order, chunks, nch) — the
    sorted experts and the pair at each sorted position (torch.sort,
    stable), the chunk table (_grouped_plan) and its bound. No host sync."""
    maxm = GROUPED_MAXM if maxm is None else int(maxm)
    flat = ids.reshape(-1)
    P = int(flat.numel())
    sid, order = torch.sort(flat, stable=True)
    nch = grouped_chunks_bound(P, int(S), maxm)
    chunks = torch.empty(2 * nch, dtype=torch.int32, device=flat.device)
    _grouped_plan[(1,)](sid, chunks, P, nch, maxm, GROUPED_PLAN_BLOCK, num_warps=4)
    return sid, order, chunks, nch, maxm


def gemv_grouped(p: dict, x: torch.Tensor, plan, rg: int, xdiv: int, xs: bool, os_: bool, gate: bool = False,
                 out_dtype=torch.bfloat16, warps: int | None = None, two: bool | None = None) -> torch.Tensor:
    """One record's GEMVs over the plan's chunks (_grouped_rows): every
    pair's rows of its expert (groups of `rg` rows; GATE: act(gate) * up of
    a [gate; up] record's 2I = rg rows), against its activation row (xs:
    x [P, C] in sorted order; else x [T, C], the pair's token's row, pair
    // xdiv) -> [P, rg] (gate: [P, rg // 2]) in `out_dtype`, rows in sorted
    order (os_) or pair order. `p` a radix runtime dict or a twin dict
    (RAW=True). `warps` overrides the record's launch-row warps."""
    sid, order, chunks, nch, maxm = plan
    P = int(sid.numel())
    two = (GROUPED_TWO if two is None else bool(two)) and not gate and int(rg) % 2 == 0
    nrow = int(rg) // 2 if (gate or two) else int(rg)
    x = x.contiguous()
    out = torch.empty((P, int(rg) // 2 if gate else int(rg)), dtype=out_dtype, device=x.device)
    w = warps or _splits(p, "gemv")[3]
    _grouped_rows[(nch * nrow,)](out, x, sid, order, chunks, P, *_args(p), int(rg), nrow, int(xdiv), bool(xs),
                                 bool(os_), bool(gate), maxm, two, RAW=_raw(p), num_warps=w,
                                 enable_fp_fusion=FUSION)
    return out


def grouped_combine(y: torch.Tensor, wts: torch.Tensor, sgate, K: int, H: int, out_dtype=torch.bfloat16):
    """y [T * (K + shared), H] in pair order, wts [T, K] contiguous, sgate
    [T] (the shared gate's logit, or None) -> [T, H] (_grouped_combine)."""
    T = int(wts.shape[0])
    shared = sgate is not None
    out = torch.empty((T, H), dtype=out_dtype, device=y.device)
    BH = 256
    _grouped_combine[(T, triton.cdiv(H, BH))](out, y, wts, sgate if shared else wts, H, K, shared, BH,
                                              num_warps=4)
    return out


def experts_grouped(gu: dict, dn: dict, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, sgate,
                    K: int, I: int, H: int, NE: int, out_dtype=torch.bfloat16, maxm: int | None = None,
                    warps: int | None = None, two: bool | None = None):
    """The fused grouped route (the section's comment): x [T, H], ids /
    wts [T, K] contiguous, sgate [T] (the shared gate's logit, or None) ->
    [T, H]. gate_up with act(gate) * up in its store (rows in sorted
    order), down over them (rows in pair order), the combine: the fused
    per-pair route's roundings, each dot product in the grouped order."""
    shared = sgate is not None
    T = int(ids.shape[0])
    if shared:
        ids = torch.cat([ids, torch.full((T, 1), int(NE), dtype=ids.dtype, device=ids.device)], 1)
    KK = K + int(shared)
    plan = grouped_plan(ids, int(NE) + int(shared), maxm)
    h = gemv_grouped(gu, x, plan, 2 * I, KK, False, True, True, out_dtype, warps)
    y = gemv_grouped(dn, h, plan, H, 1, True, False, False, out_dtype, warps, two)
    return grouped_combine(y, wts, sgate, K, H, out_dtype)
