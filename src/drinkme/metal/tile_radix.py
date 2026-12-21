"""The RADIX TILE KERNEL on Metal: Y = X @ W.T for 3..TILE_MAX activation rows,
W decoded once per call into threadgroup memory and multiplied with the GPU's
matrix units. The multi-row arm between the M=1 GEMV and the dense arm.

WHY IT EXISTS. gemv_radix._GEMV_MC multiplies each decoded weight into M
columns' scalar accumulators: past two rows it is ALU-bound, not
bandwidth-bound (gemv_radix's _HEADER_MC comment), and the dense arm
(dense_radix: decode to a bf16 transient, then mx.matmul) writes and re-reads
2 B/weight. On the M6 both lose to stock MLX as soon as a few rows share a
step. This kernel decodes each weight ONCE (the GEMV's chunk decoder,
rx_decode_chunk, shared, not forked) and hands the multiply to the matrix
hardware, so a row's marginal cost is matrix-unit time, not scalar FMAs and
per-column activation loads.

THE PROGRAM. A threadgroup owns TR output rows (a tile) and NSG SIMD groups.
For each step of 1024 input lanes (one 1024-weight block per row, or
1024 / B blocks of a smaller block size):

  1. decode: SIMD group g decodes rows g, g + NSG, ... of the tile with
     rx_decode_chunk (lane L holds the step's lanes 32L .. 32L + 31, the GEMV's
     layout) and stores the 32 bf16 patterns into Ws[TR][1024], a threadgroup
     tile (rx_tile_store; swizzled for SG8 so its fragment loads are free of
     bank conflicts);
  2. barrier; multiply: the step's k-chunks are dealt round-robin to the SIMD
     groups, each accumulating its share of the tile's partial products in
     fp32 (bf16 in: the products are exact in fp32); barrier.

After the last step the SIMD groups' partial tiles meet in threadgroup memory
and are summed in SIMD-group order (0, 1, ..., NSG - 1), the sum rounded ONCE
to bf16 (RNE, gemv_radix's rx_bf16_bits) or kept fp32 (OUT32, the gate's view).
No atomics, no cross-threadgroup accumulation: DETERMINISTIC by construction.

TWO MATRIX BACKENDS over the one decode (MMA, chosen per device by mma_kind):

  NAX  the GPU's neural accelerators through Metal Performance Primitives
       (mpp::tensor_ops::matmul2d on cooperative tensors, one SIMD group per
       op; MLX's own bf16 matmul runs on them on an M5/M6). The tile is 16 W
       rows; an op is (16 W rows) x (16 activation rows) x (32 k), two of
       them past 16 rows (the API needs a 32 in the shape and 16 or more in M
       and N; one shape keeps the sum order the same at every M). Measured on the M6
       (MLX 0.32.2): 18.0 TFLOPS for back-to-back ops, mx.matmul 19.3.
  SG8  simdgroup_matrix 8 x 8 fp32 (every Apple GPU MLX runs on): 8-row
       fragments, the tile 8 or 16 W rows. 4.2 TFLOPS on the same M6.

Fragment layouts (which thread holds which element) are the hardware's, as
MLX's steel kernels use them (mlx/backend/metal/kernels/steel/gemm/mma.h's
BaseMMAFrag for SG8's operands, nax.h's BaseNAXFrag for NAX's accumulator;
NAX's operands are tensor views the op loads itself); the gate checks them
(bench/radix_tile_bitpin_mlx.py: the twin and the float64 oracle).

THE TWIN (RAW). The same source with the decode replaced by a read of the raw
bf16 weight ([R, C] bits): the identical launch, tile, multiply and
reduction. tile(pack) == tile_twin(the oracle's bits) bit for bit is the
decode's correctness claim at every M; the multiply's is the float64 bound.

BATCH INVARIANCE. Column m's sum order does not depend on M (rows past M are
loaded as zeros and never stored), so a row's output is the same bits at
every M in 3..TILE_MAX; it is NOT the M = 1 kernel's (a different sum order).
Measured, not assumed: bench/radix_tile_bitpin_mlx.py --invariance.

GROUPED (not wired; the MoE expert kernel's next step). An item list of
(expert, first row, rows) triples and per-expert directory / palette strides
turn one launch into many experts' tiles (bench/moe_grouped_tile.py's m-curve,
gemv_radix's grouped multi-column spike's layout).

Lines it draws by name (tile_supported): 3 <= M <= TILE_MAX bf16 rows, C a
multiple of 32 (whole k-chunks; every Qwen3 / Qwen3.5 shape), the
resident dict's block sizes (32..1024). Needs Metal; the NAX backend needs a
GPU with neural accelerators (nax_available). `import drinkme.metal` imports
none of this; import this module explicitly.
"""

from __future__ import annotations

import platform
import re

import mlx.core as mx
import numpy as np

from . import gemv_radix

TILE_MIN = 3        # the smallest batch the tile kernel serves (M = 1: the GEMV; M = 2: the multi-column GEMV)
TILE_MAX = 32       # the widest (two NAX ops of 16 activation rows; past it the dense arm)
STEP = 1024         # input lanes per decode step: one 1024-weight block per row
NAX, SG8 = "nax", "sg8"

# launch shape per backend: (TR rows per threadgroup, NSG SIMD groups, KA
# accumulator chains). Tuned on the M6 (bench/radix_tile_timing.py --sweep).
SHAPES = {NAX: (16, 8, 1), SG8: (16, 8, 1)}

# ---------------------------------------------------------------- MSL ----
#
# rx_tile_chunk: the step's 32 lanes of this thread for tile row `rr`, as 16
# words of bf16 pairs (lane 2q in the low half). RAW: read from the bf16 bits
# [R, C] in `data`; otherwise rx_decode_chunk over the streams. A lane past C
# holds garbage that no multiply reads (the k-chunks stop at C).
# rx_tile_store: the 32 patterns into tile row rt at logical columns
# 32 * lane .. + 31, physical column k ^ swz(rt) (SG8's swizzle keeps its
# fragment loads free of bank conflicts; 16-byte runs stay whole).
_HEADER_TILE = gemv_radix._HEADER + r"""
template <int NT, int W0, int W1, int W2, int TPB, bool RAW>
inline void rx_tile_chunk(const device uint* data, const device uint* dir, const device uint* pal,
                          uint rr, uint s, uint R, uint C, uint B, uint NB, ushort lane,
                          thread uint (&wv)[16], bool pair = false) {
    if (RAW) {
        uint k = s * 1024u + 32u * (uint)(pair ? (lane & 15) : lane);
        const device uint* row = data + ((ulong)rr * (ulong)C + (ulong)k) / 2u;
        if (k + 32u <= C) {
            const device uint4* r4 = (const device uint4*)row;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                uint4 v = r4[q];
                wv[4u * q] = v.x; wv[4u * q + 1u] = v.y; wv[4u * q + 2u] = v.z; wv[4u * q + 3u] = v.w;
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 16u; ++q) { wv[q] = (k + 2u * q < C) ? row[q] : 0u; }
        }
        return;
    }
    const uint BPS = 32u / (uint)TPB;
    uint slot = (uint)lane / (uint)TPB;
    uint sub = (uint)lane % (uint)TPB;
    uint b = s * BPS + slot;
    bool valid = b < NB;
    uint bb = valid ? b : NB - 1u;
    uint n = valid ? min(B, C - bb * B) : 0u;
    uint lw[8];
    uint ex[32];
    uint amask;
    if (pair) {             // the row's half-block tail on this lane's half of the SIMD group (gemv_radix's PAIR)
        rx_decode_chunk<NT, W0, W1, W2, TPB, true>(data, dir, pal, rr * NB + NB - 1u, C - (NB - 1u) * B,
                                                   (uint)lane & 15u, lane, lw, ex, amask, 16u, false);
    } else {
        rx_decode_chunk<NT, W0, W1, W2, TPB>(data, dir, pal, rr * NB + bb, n, sub, lane, lw, ex, amask);
    }
    // RX_BITS_ two lanes per word at once: literal bytes l0, l1 spread to bits
    // 0..7 and 16..23, the sign moved to bit 15 / 31, the mantissa kept, the
    // exponents (every decoded lane's is < 256) at bits 7 / 23. The same bits
    // as RX_BITS_ per lane, 2% faster on the 8B's o/down at 3..32 rows (M6).
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) {
        uint h = (q & 1u) ? (lw[q >> 1] >> 16) : (lw[q >> 1] & 0xFFFFu);
        uint sp = (h | (h << 8)) & 0x00FF00FFu;
        wv[q] = (sp & 0x007F007Fu) | ((sp & 0x00800080u) << 8) | (ex[2u * q] << 7) | (ex[2u * q + 1u] << 23);
    }
}

template <int SWZ>
inline uint rx_tile_swz(uint rt) {
    return SWZ == 8 ? 8u * (rt & 7u) : 0u;               // SG8's bank-conflict swizzle; NAX's tensor view is plain
}

template <int SWZ>
inline void rx_tile_store(threadgroup ushort* Ws, uint rt, uint chunk, thread uint (&wv)[16]) {
    uint swz = rx_tile_swz<SWZ>(rt);
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        uint col = (32u * chunk + 8u * q) ^ swz;
        *((threadgroup uint4*)(Ws + rt * 1024u + col)) = uint4(wv[4u * q], wv[4u * q + 1u], wv[4u * q + 2u], wv[4u * q + 3u]);
    }
}
"""

_HEADER_NAX = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
""" + _HEADER_TILE

# The body, in pieces: the prologue (the tile, the grouped item), the step
# loop around one backend's multiply, and the backend's reduction + store.
# params = [R, C, B, NB, DIR, PW, TPI, BASE] (the last four: GROUPED only).
_PROLOGUE = r"""
    const uint R = params[0];
    const uint C = params[1];
    const uint B = params[2];
    const uint NB = params[3];
    const uint BPS = 32u / (uint)TPB;
    const uint NS = (NB + BPS - 1u) / BPS;               // steps of 1024 lanes
    ushort lane = thread_index_in_simdgroup;
    uint sg = (uint)simdgroup_index_in_threadgroup;
    uint tile = threadgroup_position_in_grid.x;
    const device uint* dir = offsets;
    const device uint* pal = palette;
    const device uint* wd = data;
    const device ushort* xr = (const device ushort*)x;
    uint M = (uint)MT;                                   // rows this launch multiplies
    uint yrow0 = 0u;
    if (GROUPED) {
        uint item = tile / params[6];
        tile = tile % params[6];
        uint e = items[3u * item];
        uint row0 = items[3u * item + 1u];
        M = items[3u * item + 2u];
        dir = offsets + e * params[4];
        pal = palette + e * params[5];
        if (RAW) { wd = data + (ulong)e * (ulong)R * (ulong)C / 2u; }
        xr += (ulong)row0 * (ulong)C;
        yrow0 = row0 - params[7];
    }
    uint r0 = tile * (uint)TR;
    threadgroup ushort Ws[TR * 1024];
"""

_STEP_HEAD = r"""
    for (uint s = 0u; s < NS; ++s) {
        if (PAIRT && s == NS - 1u) {
            // PAIRT (TR = 2 NSG, 1024-weight blocks, a last block of at most 512
            // lanes): the step's two rows' tails side by side in ONE decode, lanes
            // 0-15 row sg, lanes 16-31 row sg + NSG, instead of two half-idle ones
            uint rt = sg + ((uint)lane >= 16u ? (uint)NSG : 0u);
            uint wv[16];
            rx_tile_chunk<NT, W0, W1, W2, TPB, RAW>(wd, dir, pal, min(r0 + rt, R - 1u), s, R, C, B, NB, lane, wv, true);
            rx_tile_store<SWZ>(Ws, rt, (uint)lane & 15u, wv);
        } else {
            #pragma unroll
            for (uint j = 0u; j < (uint)(TR / NSG); ++j) {
                uint rt = sg + j * (uint)NSG;
                uint rr = min(r0 + rt, R - 1u);          // a tail row decodes a real row, stored nowhere
                uint wv[16];
                rx_tile_chunk<NT, W0, W1, W2, TPB, RAW>(wd, dir, pal, rr, s, R, C, B, NB, lane, wv);
                rx_tile_store<SWZ>(Ws, rt, (uint)lane, wv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kn = min(1024u, C - s * 1024u);       // the step's live lanes (a multiple of 32)
        const uint kg = s * 1024u;
"""

_STEP_TAIL = r"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# NAX: C[16 W rows x 16 act rows] += A[16 x 32 k] (the tile) . B[16 x 32 k]^T (x
# rows), ONE op shape at every M: rows 17..32 are a second op sharing A (cc1),
# so a row's sum order never depends on M (16 x 32 x 16 for 17..32 rows summed
# k in other chunks and broke batch invariance across M = 16 | 17; one
# 16 x 32 x 32 op gives the two ops' bits but costs a quarter more at M <= 16).
# The operands are TENSOR views — the tile in threadgroup memory, x in device
# memory with extents (C, M), so the op reads rows past M as zeros — and the op
# does its own loads: the same bits as cooperative operands filled lane by lane
# from the hardware layout (the first build), 4-13% faster at 16-32 rows on the
# 8B's q/down (x traffic is the M = 32 cost: every 16-row tile reads all of x).
# The destination is a cooperative tensor (BaseNAXFrag's layout: rows fm, fm +
# 8, columns fn .. fn + 3), so the reduction knows which element is whose.
_NAX_INIT = r"""
    const ushort qid = lane >> 2;
    const ushort fm = (qid & 4) | ((lane >> 1) & 3);
    const ushort fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr int NF = MT > 16 ? 2 : 1;                  // ops per k-chunk: 16 activation rows each
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tA((threadgroup bfloat*)Ws, metal::dextents<int32_t, 2>(1024, 16));
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tX((device bfloat*)xr, metal::dextents<int32_t, 2>((int)C, (int)M));
    auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    #pragma unroll
    for (int i = 0; i < 8; ++i) { cc0[i] = 0.0f; cc1[i] = 0.0f; }
"""

_NAX_STEP = r"""
        for (uint t = sg; t < kn / 32u; t += (uint)NSG) {
            uint k0 = t * 32u;
            auto sA = tA.slice((int)k0, 0);
            auto sX = tX.slice((int)(kg + k0), 0);
            op.run(sA, sX, cc0);
            if (NF > 1) { auto sX1 = tX.slice((int)(kg + k0), 16); op.run(sA, sX1, cc1); }
        }
"""

_NAX_TAIL = r"""
    threadgroup float* red = (threadgroup float*)Ws;     // NSG partial tiles [16][16 * NF]: the last barrier freed Ws
    constexpr uint NN = 16u * NF;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            red[(sg * 16u + (uint)fm + 8u * h) * NN + fn + j] = cc0[h * 4 + j];
            if (NF > 1) { red[(sg * 16u + (uint)fm + 8u * h) * NN + 16u + fn + j] = cc1[h * 4 + j]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = sg * 32u + (uint)lane; p < 16u * M; p += 32u * (uint)NSG) {
        uint n = p % 16u, m = p / 16u;
        float acc = red[n * NN + m];
        for (uint g = 1u; g < (uint)NSG; ++g) { acc += red[(g * 16u + n) * NN + m]; }
        if (r0 + n < R) {
            ulong o = (ulong)(yrow0 + m) * (ulong)R + r0 + n;
            if (OUT32) { ((device float*)y)[o] = acc; } else { ((device ushort*)y)[o] = (ushort)rx_bf16_bits(acc); }
        }
    }
"""

# SG8: Y[8 act x 8 W rows] += X[8 x 8 k] . W^T[8 k x 8 W rows]. Lane
# coordinates (BaseMMAFrag): row fm, columns fn, fn + 1 of each 8 x 8 fragment.
_SG8_INIT = r"""
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    constexpr int MT8 = (MT + 7) / 8;
    constexpr int NT8 = TR / 8;
    simdgroup_float8x8 acc[MT8][NT8][KA];
    #pragma unroll
    for (int mt = 0; mt < MT8; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
            #pragma unroll
            for (int a = 0; a < KA; ++a) { acc[mt][nt][a] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
        }
    }
    const device uint* x32 = (const device uint*)xr;
"""

_SG8_STEP = r"""
        uint q = 0u;
        for (uint t = sg; t < kn / 8u; t += (uint)NSG, ++q) {
            uint k0 = t * 8u;
            simdgroup_float8x8 bw[NT8];
            #pragma unroll
            for (int nt = 0; nt < NT8; ++nt) {
                uint ra = 8u * nt + (uint)fn, rb = ra + 1u;
                ushort wa = Ws[ra * 1024u + ((k0 + (uint)fm) ^ rx_tile_swz<SWZ>(ra))];
                ushort wb = Ws[rb * 1024u + ((k0 + (uint)fm) ^ rx_tile_swz<SWZ>(rb))];
                bw[nt].thread_elements()[0] = as_type<float>(((uint)wa) << 16);
                bw[nt].thread_elements()[1] = as_type<float>(((uint)wb) << 16);
            }
            #pragma unroll
            for (int mt = 0; mt < MT8; ++mt) {
                uint m = 8u * mt + (uint)fm;
                uint u = 0u;
                if (m < M) { u = x32[((ulong)m * (ulong)C + kg + k0 + fn) / 2u]; }
                simdgroup_float8x8 ax;
                ax.thread_elements()[0] = as_type<float>(u << 16);
                ax.thread_elements()[1] = as_type<float>(u & 0xFFFF0000u);
                #pragma unroll
                for (int nt = 0; nt < NT8; ++nt) {
                    uint a = KA > 1 ? q % (uint)KA : 0u;
                    simdgroup_multiply_accumulate(acc[mt][nt][a], ax, bw[nt], acc[mt][nt][a]);
                }
            }
        }
"""

_SG8_TAIL = r"""
    threadgroup float* red = (threadgroup float*)Ws;     // NSG x MT8 x NT8 partial 8 x 8 tiles
    #pragma unroll
    for (int mt = 0; mt < MT8; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
            simdgroup_float8x8 v = acc[mt][nt][0];
            #pragma unroll
            for (int a = 1; a < KA; ++a) {
                v.thread_elements()[0] += acc[mt][nt][a].thread_elements()[0];
                v.thread_elements()[1] += acc[mt][nt][a].thread_elements()[1];
            }
            simdgroup_store(v, red + ((sg * (uint)MT8 + mt) * (uint)NT8 + nt) * 64u, 8);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = sg * 32u + (uint)lane; p < (uint)TR * M; p += 32u * (uint)NSG) {
        uint n = p % (uint)TR, m = p / (uint)TR;
        uint off = ((m / 8u) * (uint)NT8 + n / 8u) * 64u + (m % 8u) * 8u + n % 8u;
        float s = red[off];
        for (uint g = 1u; g < (uint)NSG; ++g) { s += red[off + g * (uint)(MT8 * NT8) * 64u]; }
        if (r0 + n < R) {
            ulong o = (ulong)(yrow0 + m) * (ulong)R + r0 + n;
            if (OUT32) { ((device float*)y)[o] = s; } else { ((device ushort*)y)[o] = (ushort)rx_bf16_bits(s); }
        }
    }
"""

_INPUTS = ["data", "offsets", "palette", "params", "x", "items"]

_kernels = {
    NAX: mx.fast.metal_kernel(
        name="drinkme_radix_tile_nax", input_names=_INPUTS, output_names=["y"], header=_HEADER_NAX,
        source=_PROLOGUE + _NAX_INIT + _STEP_HEAD + _NAX_STEP + _STEP_TAIL + _NAX_TAIL),
    SG8: mx.fast.metal_kernel(
        name="drinkme_radix_tile_sg8", input_names=_INPUTS, output_names=["y"], header=_HEADER_TILE,
        source=_PROLOGUE + _SG8_INIT + _STEP_HEAD + _SG8_STEP + _STEP_TAIL + _SG8_TAIL),
}


def _arch_gen() -> int | None:
    """The GPU generation off mlx's architecture string ("applegpu_g18g" -> 18)."""
    try:
        arch = mx.device_info().get("architecture", "")
    except Exception:  # noqa: BLE001 — no Metal device
        return None
    m = re.match(r"applegpu_g(\d+)", str(arch))
    return int(m.group(1)) if m else None


def nax_available() -> bool:
    """Whether this GPU has the neural accelerators the NAX backend runs on:
    MLX's own rule (generation 17 or later — the M5 family on — and macOS
    26.2 or later, where Metal Performance Primitives' tensor ops exist)."""
    if not mx.metal.is_available() or platform.system() != "Darwin":
        return False
    gen = _arch_gen()
    if gen is None or gen < 17:
        return False
    try:
        major, minor = (int(v) for v in (platform.mac_ver()[0].split(".") + ["0"])[:2])
    except ValueError:
        return False
    return (major, minor) >= (26, 2)


_MMA: list = []


def mma_kind() -> str:
    """The backend this device runs: NAX where the neural accelerators are, else SG8.
    Asked once per process: nax_available() reads mx.device_info() and the macOS
    version, about 20 us a call on the M6, and matmul and matmul_grouped ask on
    every call that does not name a backend (every packed Linear in a 3..32-row
    verify)."""
    if not _MMA:
        _MMA.append(NAX if nax_available() else SG8)
    return _MMA[0]


def tile_supported(res: dict, m: int) -> bool:
    """Whether `m` bf16 rows go through the tile kernel for this tensor:
    TILE_MIN <= m <= TILE_MAX, C a multiple of 32 (whole k-chunks; the rows'
    8-byte activation loads stay aligned) and big enough to bind."""
    return TILE_MIN <= m <= TILE_MAX and res["C"] % 32 == 0 and res["C"] >= gemv_radix.MIN_BOUND


def raw_resident(bits) -> dict:
    """The TWIN's resident dict: bf16 bit patterns [R, C] (uint16, numpy or
    mx) as the uint32 words the RAW kernel reads, + params. C must be even
    (a word holds two patterns; tile_supported's C % 32 covers it)."""
    bits = bits if isinstance(bits, mx.array) else mx.array(np.ascontiguousarray(bits, dtype=np.uint16))
    R, C = int(bits.shape[0]), int(bits.shape[1])
    if C % 2:
        raise ValueError(f"radix tile twin: C = {C} is odd")
    return {"R": R, "C": C, "B": STEP, "NB": -(-C // STEP), "NT": 2, "widths": (3, 8), "TPB": STEP // gemv_radix.LPT,
            "data": bits.reshape(-1).view(mx.uint32), "offsets": mx.zeros((8,), dtype=mx.uint32),
            "palette": mx.zeros((8,), dtype=mx.uint32),
            "params": mx.array(np.array([R, C, STEP, -(-C // STEP), 0, 0, 0, 0], dtype=np.uint32)),
            "codec": "raw-twin"}


def pairs_tails(res: dict, shape) -> bool:
    """Whether the last step decodes two rows' tails side by side (PAIRT):
    gemv_radix.pairs_tails's condition (1024-weight blocks, a last block of
    at most 512 lanes: Qwen3-4B's 2560 and 9728) and two rows per SIMD group
    per step. The twin pairs exactly when the tensor would."""
    tr, nsg, _ = shape
    tail = res["C"] - (res["NB"] - 1) * res["B"]
    return (gemv_radix.PAIR_TAILS and tr == 2 * nsg and res["B"] == gemv_radix.MAX_BLOCK
            and 0 < tail <= gemv_radix.MAX_BLOCK // 2)


def _template(res: dict, mma: str, m: int, out32: bool, grouped: bool, shape=None) -> list:
    tr, nsg, ka = shape or SHAPES[mma]
    w = list(res["widths"]) + [0, 0, 0]
    return [("NT", int(res["NT"])), ("W0", int(w[0])), ("W1", int(w[1])), ("W2", int(w[2])),
            ("TPB", int(res["TPB"])), ("RAW", res.get("codec") == "raw-twin"), ("TR", int(tr)),
            ("NSG", int(nsg)), ("KA", int(ka)), ("MT", int(m)), ("OUT32", bool(out32)),
            ("GROUPED", bool(grouped)), ("SWZ", 0 if mma == NAX else 8),
            ("PAIRT", pairs_tails(res, (tr, nsg, ka)))]


def _check_shape(mma: str, shape) -> tuple:
    tr, nsg, ka = shape or SHAPES[mma]
    if mma == NAX and tr != 16:
        raise ValueError(f"radix tile: the NAX backend's tile is 16 rows, not {tr}")
    if mma == NAX and ka != 1:
        raise ValueError(f"radix tile: the NAX backend keeps one accumulator chain per 16 rows, not {ka}")
    if tr % 8 or tr > 32 or tr % nsg or nsg * 32 > 1024 or ka < 1:
        raise ValueError(f"radix tile: TR {tr} / NSG {nsg} / KA {ka} is not a launch")
    return tr, nsg, ka


def matmul(res: dict, x: mx.array, m: int, out_shape: tuple, *, mma: str | None = None,
           out32: bool = False, shape=None) -> mx.array:
    """Y = X @ W.T over `m` rows (tile_supported) from a resident() dict (or
    raw_resident, the twin): `x` a bf16 array holding m rows of C, read as
    bits; the result bf16 (one rounding) or, `out32`, the fp32 sums, in
    `out_shape` (m * R elements). One dispatch; the weights decoded once per
    tile of rows. `mma` picks the backend (default: mma_kind()), `shape` a
    launch (TR, NSG, KA) other than SHAPES' (the timing sweep). The template,
    grid and inputs are built once per (tensor, m, backend, ...) and kept on
    `res`."""
    if not tile_supported(res, m):
        raise ValueError(f"radix tile: {m} rows of C = {res['C']} is not a tile batch "
                         f"({TILE_MIN}..{TILE_MAX} rows, C a multiple of 32)")
    if x.dtype != mx.bfloat16 or x.size != m * res["C"]:
        raise ValueError(f"radix tile: x is {x.dtype} {x.shape}, want {m} bf16 rows of {res['C']}")
    mma = mma or mma_kind()
    cache = res.setdefault("_tile", {})
    key = (m, mma, bool(out32), shape)
    k = cache.get(key)
    if k is None:
        tr, nsg, _ = _check_shape(mma, shape)
        tiles = -(-res["R"] // tr)
        k = cache[key] = ([res["data"], res["offsets"], res["palette"], res["params"]],
                          _template(res, mma, m, out32, False, shape),
                          (tiles * nsg * 32, 1, 1), (nsg * 32, 1, 1))
    ins, template, grid, tg3 = k
    (y,) = _kernels[mma](inputs=[*ins, x, res["params"]], template=template,
                         output_shapes=[out_shape], output_dtypes=[mx.float32 if out32 else mx.bfloat16],
                         grid=grid, threadgroup=tg3)
    return y


def grouped_resident(packs: list[dict]) -> dict:
    """E radix pack tensors of one shape and profile (an MoE layer's experts)
    -> ONE resident dict: the streams concatenated, each expert's directory
    shifted to its streams (DIR entries apart), its padded palette PW words
    apart, the pad once at the end — gemv_radix's grouped multi-column
    spike's layout. matmul_grouped's input; not wired to any engine yet."""
    from ..codec import radix_pack as _rp

    for p in packs:
        gemv_radix.refuse_unsupported(p)
    key = lambda p: (int(p["R"]), int(p["C"]), int(p["block_size"]), tuple(int(w) for w in p["widths"]))
    if any(key(p) != key(packs[0]) for p in packs):
        raise ValueError("radix tile grouped: every expert must share R, C, block size and widths")
    R, C, B, widths = key(packs[0])
    NB = -(-C // B)
    datas, dirs, pals, base = [], [], [], 0
    for p in packs:
        d = np.ascontiguousarray(p["rx_data"], dtype=np.uint32).reshape(-1)
        o = np.ascontiguousarray(p["rx_offsets"], dtype=np.uint32).reshape(-1).astype(np.uint64) + base
        datas.append(d)
        dirs.append(o.astype(np.uint32))
        pals.append(_rp.padded_palette_words(p))
        base += d.size
    if base >= 2 ** 32:
        raise ValueError("radix tile grouped: the experts' streams exceed 2^32 words")
    PW = max(q.size for q in pals)
    pals = [np.concatenate([q, np.zeros(PW - q.size, np.uint32)]) for q in pals]
    return {"R": R, "C": C, "B": B, "NB": NB, "NT": len(widths), "widths": widths, "TPB": B // gemv_radix.LPT,
            "E": len(packs), "DIR": R * NB + 1, "PW": PW, "codec": "radix",
            "bytes": [int(d.nbytes + o.nbytes + q.nbytes) for d, o, q in zip(datas, dirs, pals)],
            "data": mx.array(np.concatenate(datas + [np.zeros(gemv_radix.pad_words(B, widths), np.uint32)])),
            "offsets": mx.array(np.concatenate(dirs)), "palette": mx.array(np.concatenate(pals))}


def grouped_raw_resident(bits) -> dict:
    """The grouped TWIN: [E, R, C] bf16 bits (uint16) as one RAW resident."""
    bits = bits if isinstance(bits, mx.array) else mx.array(np.ascontiguousarray(bits, dtype=np.uint16))
    E, R, C = (int(v) for v in bits.shape)
    g = raw_resident(bits.reshape(E * R, C))
    g.update({"R": R, "E": E, "DIR": 0, "PW": 0,
              "params": mx.array(np.array([R, C, STEP, -(-C // STEP), 0, 0, 0, 0], dtype=np.uint32))})
    return g


def matmul_grouped(g: dict, x: mx.array, items: np.ndarray, rows: int, mt: int, *, base: int = 0,
                   mma: str | None = None, out32: bool = False, shape=None) -> mx.array:
    """Y[rows, R] for an item list (uint32 triples: expert, first row, m <= mt)
    over a grouped_resident (or grouped_raw_resident): each item's m rows of
    x (bf16 [*, C], rows from `first row`) times its expert's W.T, written at
    output row (first row - base). ONE dispatch for every item."""
    mma = mma or mma_kind()
    tr, nsg, _ = _check_shape(mma, shape)
    if not (1 <= mt <= TILE_MAX) or g["C"] % 32:
        raise ValueError(f"radix tile grouped: mt {mt} / C {g['C']} is not a tile batch")
    tpi = -(-g["R"] // tr)
    n = len(items) // 3
    params = mx.array(np.array([g["R"], g["C"], g["B"], g["NB"], g["DIR"], g["PW"], tpi, base], np.uint32))
    (y,) = _kernels[mma](
        inputs=[g["data"], g["offsets"], g["palette"], params, x, mx.array(np.asarray(items, np.uint32))],
        template=_template(g, mma, mt, out32, True, shape),
        output_shapes=[(rows, g["R"])], output_dtypes=[mx.float32 if out32 else mx.bfloat16],
        grid=(n * tpi * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1))
    return y
