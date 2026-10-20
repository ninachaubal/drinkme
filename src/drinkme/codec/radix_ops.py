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
               BIAS: tl.constexpr):
    """radix_kernel_gpu._gemv over a SUBSET of the tensor's rows, for the
    draft's reduced-vocabulary projection (serving/draft_vocab.SubsetRadix).
    Program (i, split) is _gemv's program (row, split) for row = rows[i]
    (int32): the same blocks decoded through the directory (block
    row * NB + tile), the same loop, the same fused epilogue, its result
    written at position i. So out[i] is the M=1 GEMV's out[rows[i]] at the
    same launch schedule, and the other rows' blocks are never read.
    `bias`, when there is one, is in subset order ([K], bias[rows]).

    The activation and output pointers are _gemv's own expressions, the
    batch index (grid axis 1, one program wide) included: on a row whose C
    is not a multiple of 8 a bare `x + col` is provably aligned where
    _gemv's `x + batch * C + col` is not, the load vectorizes, and Triton
    takes the loop's register layout, and so tl.sum's order, from it
    (radix_kernel_gpu._raw_weight's docstring): the fp32 sums then
    differed from _gemv's in the last bits on gfx1151."""
    program = tl.program_id(0)
    sub = program // SPLITS
    row = tl.load(rows + sub)
    start = program % SPLITS * TILES
    batch = tl.program_id(1)
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    NB: tl.constexpr = triton.cdiv(C, B)
    # _gemv's ragged-row peel (radix_kernel_gpu._gemv): whole blocks without
    # the bounds select, the partial last block apart with it
    FULL: tl.constexpr = NB if C % B == 0 else C // B
    for tile in range(start, tl.minimum(start + TILES, FULL)):
        col = tile * B + lane
        weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        value = _widen(tl.load(x + batch.to(tl.int64) * C + col, mask=col < C, other=0), DECODER)
        if C % B == 0:
            acc += tl.where(col < C, value * weight, 0)
        else:
            acc += value * weight
    if C % B != 0:
        if start + TILES > FULL:  # this program holds the row's partial block
            col = FULL * B + lane
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + FULL,
                                    C - FULL * B, row, col, C, M, E, WIDTHS, B, DECODER)
            value = _widen(tl.load(x + batch.to(tl.int64) * C + col, mask=col < C, other=0), DECODER)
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


@functools.lru_cache(maxsize=16)
def _decoder(widths: tuple, whole_blocks: bool = True, aligned: bool = False) -> int:
    """The decoder a tensor of these tier widths runs: a lean decoder where
    one reads the widths and was measured on the build's hardware family,
    else the scheduled one. The decoded bits are the same either way.
    `whole_blocks` says C % block_size == 0; `aligned`, C % LEAN_RAGGED_ALIGN
    == 0 (whole blocks are aligned).

      sip   the lean sip decoder (radix_kernel_gpu._decode_sip_lean) on
            both hardware families for sip's two-tier widths (3, 8), the
            only ones it reads, on rows of whole blocks (C % block_size ==
            0), and on a CUDA build on aligned ragged rows too (gemma-4's
            C = 5376), where its GEMV shares the twin's register layout
            (LEAN_RAGGED_ALIGN) and bench/radix_twin_bitpin.py's synthetic
            gemma-4, Qwen2.5-7B and 3840-wide rows were bitwise the twin at
            every table row on an L4. A ragged row at any other C, and any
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
    sip = len(widths) == 2 and widths[0] == 3 and widths[1] == EXP and fits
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
            C, MANT, EXP, widths, B, _decoder(widths, C % B == 0, C % LEAN_RAGGED_ALIGN == 0))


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
    given, is in subset order ([K]). A twin dict has no row-subset arm."""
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
