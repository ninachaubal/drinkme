"""The MoE EXPERTS CALL on Metal over a pack's expert records: y[t] = sum over
token t's k slots (and the shared expert, where the records carry it) of
w[t, s] * down_e(act(gate_up_e(x[t]))), every expert read in place from its
record's radix streams. K1's kernel layer (radix_ops' grouped experts route)
ported to Metal. serving/experts_mlx.py calls it for every MoE family the
mlx runtime serves (experts_mlx.MLX_MOE_FAMILIES).

THE RECORDS. An expert record (codec/experts.py, docs/pack-format.md#expert-
records) is one radix tensor [S * R, C], S expert slots of R rows each, ONE
directory over ONE stream and ONE palette. Radix rows decode independently,
so expert e is rows [e R, (e + 1) R): its directory starts at entry e R NB
and its palette is the record's. record_resident hands the kernels the
record's own resident dict (gemv_radix.resident) with DIR = R NB (directory
entries from one expert to the next) and PW = 0 (palette words likewise): no
repack, no copy (the M6 scoping measured it bitwise).
A slab of streamed slots (MX4) is the same kernels at DIR = R NB + 1.

TWO PROGRAMS, by T (metal/route.py, experts_route):

  decode   T = 1. Pair s is token 0's slot s (the shared expert last, slot
           K, record slot S - 1). gate_up: threadgroup (s, tile) runs 8 SIMD
           groups, each two weight rows of expert ids[s] against x (the
           multi-column program below at one column), the activation in the
           store. down (decode_down): threadgroup `tile` owns two output
           rows, its SIMD groups one slot each: each slot's down rows against
           its h row, rounded, times its weight, rounded, then summed in slot
           order in fp32 and rounded once (the combine in the store). Two
           launches, no plan, no sort.
  grouped  T >= 2. plan(): ONE threadgroup sorts the pairs by expert (a
           counting sort that keeps pair order within an expert: stable and
           deterministic) and writes the chunk table, (expert, first sorted
           position, pairs <= CHUNK) per chunk and NONE past the last, at
           route.experts_chunks_bound entries: no host sync, no shape that
           depends on the routes. x is gathered into sorted order (mx.take).
           gate_up and down are one launch each over the table (threadgroup
           (chunk, tile)); down writes its rows in pair order; combine()
           sums each token's slots as decode's down does.

ONE LAUNCH, TWO PROGRAMS PER THREADGROUP (grouped). A threadgroup covers 16
weight rows of its chunk's expert (gate_up's 8 output columns: gate rows j and
up rows I + j; any other record's 16 rows):

  gmc   a chunk of at most GMC_MAX pairs: the GEMV's program (gemv_radix._GEMV,
        its PAIR form where a row's last block is at most half full), each SIMD
        group decoding its two rows' blocks once and multiplying them into the
        chunk's columns, the M = 1 kernel's sum order per column. Column j is
        gemv_radix_step's bits for that row (bench/moe_experts_bitpin_mlx.py
        pins it), but on a 24-lane tail (below).
  tile  a longer chunk: metal/tile_radix's program (the rows decoded into a
        threadgroup tile, the multiply on the matrix units: NAX's matmul2d, or
        simdgroup_matrix off the M5 family), its second 16-row op run only
        past 16 pairs, the activation in its reduction's store.

The two sum in different orders, so a pair's bits depend on whether its
chunk holds more than GMC_MAX pairs (NOT batch invariant across that line;
recorded by the bitpin). Within one program a pair's bits do not depend on
its chunk mates: the tile's columns are independent, the gmc's are the M = 1
kernel's. A token whose experts all sit in gmc chunks gets decode's bits.

THE EPILOGUES, as torch's fused experts route rounds (radix_ops._experts_gate_up,
_experts_down, _grouped_combine):
  silu   gate_up over [gate; up]: g, u each rounded to bf16, silu(g) rounded,
         the product rounded (the gated families)
  relu2  up rows (nemotron_h, non-gated): u rounded, relu(u)^2 rounded
  down   rounded to bf16
  combine  each slot's y times its weight (the router's bf16 weight, or
           bf16(sigmoid(shared gate)) for the shared slot) rounded, summed in
           fp32 over the slots in slot order, rounded once. Against fp32
           weights (nemotron_h's sigmoid router, WF32) the product stays fp32,
           as torch promotes bf16 y times fp32 w (CompressedExperts' unfused
           epilogue for a non-gated module, transformers' grouped_mm one).

THE TWIN (RAW). Every launch has a RAW form: the same source reading the raw
bf16 rows [S, R, C] (record_twin) in place of the decode, the same launch,
multiply and epilogue. compressed == twin bit for bit is the decode's claim on
every shape (bench/moe_experts_bitpin_mlx.py over real records); the multiply's
is the float64 bound.

THE 24-LANE TAIL. A sip row whose last block holds 513..768 weights decodes
that block 24 lanes a thread (ex_chunk24): at 32 a quarter of the SIMD group
idles, and Qwen3-30B-A3B's 768-wide down rows read at 0.77 of gate_up's rate.
With it the experts call at B = 1 went from 419 to 395 us on the M6. Two
rows whose last blocks hold 257..384 weights (T24P, the paired tail's range
below 512) decode both tails in one step at 24 lanes a thread, lanes 0-15
one row's and 16-31 the other's: Marco-Nano-Instruct's 384-wide down rows,
where the paired 32-lane form left a quarter of the SIMD group idle. Decode's
down + combine on its layer 14 at B = 1 went from 70.3 to 63.3 us (the whole
call 139.5 to 132.9 us). The multi-column programs only: the tile and long
programs decode their tiles 32 lanes a thread as before.

THE LONG PROGRAM (NAX, LGPS): chunks of more than 32 pairs, up to 128 LGPS,
the rows decoded into the threadgroup tile once and each SIMD group
multiplying its own 16-pair groups over the whole k range (_NAX_LONG). With
plan_wide (any number of pairs, one plan a prompt), Marco-Nano-Instruct's
whole-model prefill on the M6 went from 3,777 to 6,342 tok/s at 2,048 tokens
and from the transient's 5,514 to 6,168 at 8,192 (docs/metal.md, "MoE on
Metal").

MEASURED on the M6 (MLX 0.32.2) over Qwen3-30B-A3B's layer 24, real routes
replayed, against mlx-lm's bf16 SwitchGLU (bench/moe_experts_mlx.py, three
runs): 1.27-1.36x at B = 1, 1.73-1.79x at 8, 1.83-1.89x at 32, 1.95-1.99x
at 64; host time 8-17 us a call. Summed over all 48 layers: 1.29x at B = 1
(1.22x on layer 0, the least compressible) and 1.76x at 8. docs/metal.md,
"The MoE experts kernels".

Lines it draws by name: 1024-weight blocks (the pack's), C a multiple of 32,
R even (gate_up's [gate; up] halves, the tile's row pairs), bf16 activations,
plan() at most route.EXPERTS_PLAN_MAX pairs and EXPERTS_SLOTS_MAX slots.
Needs Metal; the tile's NAX form needs tile_radix.nax_available().
`import drinkme.metal` imports none of this; import this module explicitly.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import gemv_radix, route, tile_radix, twin_radix

CHUNK = route.EXPERTS_CHUNK
GMC_MAX = route.EXPERTS_GMC_MAX
NSG = 8                 # SIMD groups per threadgroup: 16 weight rows, two per SIMD group
ROWS = 16
PLAN_THREADS = 512
ACTS = {"none": 0, "silu": 1, "relu2": 2}
T24 = True              # sip rows ending in a 513..768-lane block decode it 24 lanes a thread (_t24)
T24P = True             # sip rows ending in a 257..384-lane block: two rows' tails at 24 lanes a thread (_t24p)
LGPS = 2                # NAX: the long program's 16-pair groups a SIMD group (chunks of 128 LGPS pairs; 0 off)
NAX, SG8 = tile_radix.NAX, tile_radix.SG8

# ---------------------------------------------------------------- MSL ----
#
# After tile_radix's header (gemv_radix's chunk decoder, rx_tile_chunk,
# rx_tile_store). ex_chunk: lanes [32 sub, 32 sub + 32) of block blk of row
# `row` of one expert as 16 words of bf16 pairs (lane 2q low): RAW from the
# raw bits (zeros past C), else rx_decode_chunk (PAIRED: gemv_radix's paired
# tails, lane L on chunk `sub`) and rx_tile_chunk's two-lanes-a-word build.
# ex_acc: rx_acc's products and order over those words (lane i into
# accumulator i % 4, in lane order; a partial chunk's dead lanes as +0
# products), so a column's sum is the M = 1 GEMV's.
_HEADER_EX = r"""
#define EX_LO_(w) as_type<float>(((uint)(w)) << 16)
#define EX_HI_(w) as_type<float>(((uint)(w)) & 0xFFFF0000u)

inline float ex_round(float f) { return as_type<float>(rx_bf16_bits(f) << 16); }

// SiLU(gate) * up as torch's _experts_gate_up rounds it
inline uint ex_silu(float g, float u) {
    float gb = ex_round(g);
    float a = ex_round(gb / (1.0f + metal::precise::exp(-gb)));
    return rx_bf16_bits(a * ex_round(u));
}

// relu(u)^2 as transformers' ReLUSquaredActivation over the rounded u (a NaN stays a NaN)
inline uint ex_relu2(float u) {
    float ub = ex_round(u);
    ub = isnan(ub) ? ub : max(ub, 0.0f);
    return rx_bf16_bits(ub * ub);
}

// a router weight (bf16 bits, or fp32 when WF32: nemotron_h's sigmoid router)
// or the shared slot's bf16(sigmoid(gate))
template <bool WF32>
inline float ex_weight(const device ushort* wts, const device ushort* sgate, uint t, uint s, uint K) {
    if (s < K) {
        if (WF32) { return ((const device float*)wts)[t * K + s]; }
        return as_type<float>(((uint)wts[t * K + s]) << 16);
    }
    float g = as_type<float>(((uint)sgate[t]) << 16);
    return ex_round(1.0f / (1.0f + metal::precise::exp(-g)));
}

// a slot's y * w in the weights' dtype, as torch's epilogue promotes it:
// rounded to bf16 against a bf16 weight, kept fp32 against an fp32 one
template <bool WF32>
inline float ex_wprod(float y, float w) { return WF32 ? y * w : ex_round(y * w); }

template <int NT, int W0, int W1, int W2, bool RAW, bool PAIRED>
inline void ex_chunk(const device uint* wd, const device uint* dir, const device uint* pal,
                     uint row, uint blk, uint n, uint sub, ushort lane, uint seg, bool rot,
                     uint C, uint NB, thread uint (&wv)[16]) {
    if (RAW) {
        uint k = blk * 1024u + 32u * sub;
        const device uint* src = wd + ((ulong)row * (ulong)C + (ulong)k) / 2u;
        if (k + 32u <= C) {
            const device uint4* s4 = (const device uint4*)src;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                uint4 v = s4[q];
                wv[4u * q] = v.x; wv[4u * q + 1u] = v.y; wv[4u * q + 2u] = v.z; wv[4u * q + 3u] = v.w;
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 16u; ++q) { wv[q] = (k + 2u * q < C) ? src[q] : 0u; }
        }
        return;
    }
    uint lw[8];
    uint ex[32];
    uint amask;
    rx_decode_chunk<NT, W0, W1, W2, 32, PAIRED>(wd, dir, pal, row * NB + blk, n, sub, lane, lw, ex, amask, seg, rot);
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) {
        uint h = (q & 1u) ? (lw[q >> 1] >> 16) : (lw[q >> 1] & 0xFFFFu);
        uint sp = (h | (h << 8)) & 0x00FF00FFu;
        wv[q] = (sp & 0x007F007Fu) | ((sp & 0x00800080u) << 8) | (ex[2u * q] << 7) | (ex[2u * q + 1u] << 23);
    }
}

inline void ex_acc(const device ushort* xr, uint col0, uint nact, thread uint (&wv)[16],
                   thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
    if (nact >= 32u) {
        const device uint4* x4 = (const device uint4*)(xr + col0);
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            uint4 w = x4[q];
            a0 += EX_LO_(wv[4u * q]) * EX_LO_(w.x);
            a1 += EX_HI_(wv[4u * q]) * EX_HI_(w.x);
            a2 += EX_LO_(wv[4u * q + 1u]) * EX_LO_(w.y);
            a3 += EX_HI_(wv[4u * q + 1u]) * EX_HI_(w.y);
            a0 += EX_LO_(wv[4u * q + 2u]) * EX_LO_(w.z);
            a1 += EX_HI_(wv[4u * q + 2u]) * EX_HI_(w.z);
            a2 += EX_LO_(wv[4u * q + 3u]) * EX_LO_(w.w);
            a3 += EX_HI_(wv[4u * q + 3u]) * EX_HI_(w.w);
        }
    } else if (nact != 0u) {
        #pragma unroll
        for (uint i = 0u; i < 32u; i += 4u) {
            float xv[4], wf[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                bool on = i + j < nact;
                uint wb = (wv[(i + j) >> 1] >> (16u * ((i + j) & 1u))) & 0xFFFFu;
                wf[j] = on ? as_type<float>(wb << 16) : 0.0f;
                xv[j] = on ? as_type<float>(((uint)xr[col0 + i + j]) << 16) : 0.0f;
            }
            a0 += wf[0] * xv[0];
            a1 += wf[1] * xv[1];
            a2 += wf[2] * xv[2];
            a3 += wf[3] * xv[3];
        }
    }
}

// SIP's chunk decoder at 24 LANES A THREAD, for a row's last block of 512 < n
// <= 768 lanes (T24): 32 threads cover it in one step, where 32 lanes a
// thread idle a quarter of the SIMD group or more (Qwen3-30B-A3B's down rows,
// C = 768: the experts call at B = 1 read them at 0.77 of gate_up's rate).
// Thread sub's lanes [24 sub, 24 sub + 24): literal words 6 sub .. + 5, code
// bits [72 sub, 72 sub + 72) (a byte-aligned start, read as three words), the
// escapes and their rank as rx_decode_chunk's SIP3 path (one block per SIMD
// step), the terminal window as rx_term_window's. wv: 12 words of bf16 pairs.
// RAW: the raw bits, zeros past C.
//
// PAIRED (T24P): two rows' last blocks of 257..384 lanes in ONE step, lanes
// 0-15 row `row`'s and 16-31 row `rowB`'s, thread sub = lane % 16 on lanes
// [24 sub, 24 sub + 24) of its row (16 x 24 = 384), the escape ranks scanned
// per half (rx_scan's 16-lane segment): every thread busy, where the paired
// 32-lane form idles a quarter of the SIMD group on a 384-lane tail
// (Marco-Nano-Instruct's down rows, C = 384).
template <bool RAW, bool PAIRED = false>
inline void ex_chunk24(const device uint* wd, const device uint* dir, const device uint* pal,
                       uint row, uint blk, uint n, ushort lane, uint C, uint NB, thread uint (&wv)[12],
                       uint rowB = 0u) {
    uint sub = PAIRED ? ((uint)lane & 15u) : (uint)lane;
    if (PAIRED && lane >= 16) { row = rowB; }
    if (RAW) {
        uint k = blk * 1024u + 24u * sub;
        const device uint* src = wd + ((ulong)row * (ulong)C + (ulong)k) / 2u;
        if (k + 24u <= C) {
            const device uint4* s4 = (const device uint4*)src;
            #pragma unroll
            for (uint q = 0u; q < 3u; ++q) {
                uint4 v = s4[q];
                wv[4u * q] = v.x; wv[4u * q + 1u] = v.y; wv[4u * q + 2u] = v.z; wv[4u * q + 3u] = v.w;
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 12u; ++q) { wv[q] = (k + 2u * q < C) ? src[q] : 0u; }
        }
        return;
    }
    uint gb = row * NB + blk;
    uint lane0 = 24u * sub;
    uint nact = lane0 < n ? min(24u, n - lane0) : 0u;
    uint pos = dir[gb];
    uint cpos = pos + ((n * 8u + 31u) >> 5);
    uint spos = cpos + ((n * 3u + 31u) >> 5);
    uint lw[6];
    uint cw[3];
    #pragma unroll
    for (uint k = 0u; k < 6u; ++k) { lw[k] = 0u; }
    cw[0] = 0u; cw[1] = 0u; cw[2] = 0u;
    if (nact != 0u) {
        const device packed_uint2* L = (const device packed_uint2*)(wd + pos + 6u * sub);
        uint2 la = uint2(L[0]), lb = uint2(L[1]), lc = uint2(L[2]);
        lw[0] = la.x; lw[1] = la.y; lw[2] = lb.x; lw[3] = lb.y; lw[4] = lc.x; lw[5] = lc.y;
        uint w = (9u * sub) >> 2;                        // 72 sub / 32
        uint sh = 8u * ((9u * sub) & 3u);                // 72 sub % 32: 0, 8, 16 or 24
        uint d0 = wd[cpos + w], d1 = wd[cpos + w + 1u], d2 = wd[cpos + w + 2u];
        uint d3 = sh != 0u ? wd[cpos + w + 3u] : 0u;
        cw[0] = sh != 0u ? (d0 >> sh) | (d1 << (32u - sh)) : d0;
        cw[1] = sh != 0u ? (d1 >> sh) | (d2 << (32u - sh)) : d1;
        cw[2] = sh != 0u ? (d2 >> sh) | (d3 << (32u - sh)) : d2;
    }
    uint p0x = pal[0], p0y = pal[1];
    uint ex[32];
    #pragma unroll
    for (uint i = 0u; i < 24u; ++i) {
        uint bit = 3u * i;
        uint sh = bit & 31u;
        uint v;
        if (sh + 3u > 32u) {
            v = ((cw[bit >> 5] >> sh) | (cw[(bit >> 5) + 1u] << (32u - sh))) & 7u;
        } else {
            v = extract_bits(cw[bit >> 5], sh, 3u);
        }
        ex[i] = extract_bits((v & 4u) ? p0y : p0x, 8u * (v & 3u), 8u);
    }
    uint c0 = cw[0], c1 = cw[1], c2 = cw[2];
    uint e0 = c0 & ((c0 >> 1) | (c1 << 31)) & ((c0 >> 2) | (c1 << 30)) & 0x49249249u;
    uint e1 = c1 & ((c1 >> 1) | (c2 << 31)) & ((c1 >> 2) | (c2 << 30)) & 0x92492492u;
    uint e2 = c2 & (c2 >> 1) & (c2 >> 2) & 0x24924924u;
    uint L3 = 3u * nact;
    e0 &= L3 >= 32u ? 0xFFFFFFFFu : ((1u << L3) - 1u);
    e1 &= L3 >= 64u ? 0xFFFFFFFFu : (L3 <= 32u ? 0u : ((1u << (L3 - 32u)) - 1u));
    e2 &= L3 <= 64u ? 0u : ((1u << (L3 - 64u)) - 1u);
    uint c = popcount(e0) + popcount(e1) + popcount(e2);
    uint r0, tot;
    rx_scan<32, PAIRED>(c, lane, PAIRED ? 16u : 32u, false, r0, tot);
    rx_term_window<true>(wd, spos, r0, c, 0u, e0, e1, e2, ex);
    #pragma unroll
    for (uint q = 0u; q < 12u; ++q) {
        uint h = (q & 1u) ? (lw[q >> 1] >> 16) : (lw[q >> 1] & 0xFFFFu);
        uint sp = (h | (h << 8)) & 0x00FF00FFu;
        wv[q] = (sp & 0x007F007Fu) | ((sp & 0x00800080u) << 8) | (ex[2u * q] << 7) | (ex[2u * q + 1u] << 23);
    }
}

// ex_acc over a 24-lane chunk (lane i into accumulator i % 4, in lane order)
inline void ex_acc24(const device ushort* xr, uint col0, uint nact, thread uint (&wv)[12],
                     thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
    if (nact >= 24u) {
        const device uint4* x4 = (const device uint4*)(xr + col0);
        #pragma unroll
        for (uint q = 0u; q < 3u; ++q) {
            uint4 w = x4[q];
            a0 += EX_LO_(wv[4u * q]) * EX_LO_(w.x);
            a1 += EX_HI_(wv[4u * q]) * EX_HI_(w.x);
            a2 += EX_LO_(wv[4u * q + 1u]) * EX_LO_(w.y);
            a3 += EX_HI_(wv[4u * q + 1u]) * EX_HI_(w.y);
            a0 += EX_LO_(wv[4u * q + 2u]) * EX_LO_(w.z);
            a1 += EX_HI_(wv[4u * q + 2u]) * EX_HI_(w.z);
            a2 += EX_LO_(wv[4u * q + 3u]) * EX_LO_(w.w);
            a3 += EX_HI_(wv[4u * q + 3u]) * EX_HI_(w.w);
        }
    } else if (nact != 0u) {
        #pragma unroll
        for (uint i = 0u; i < 24u; i += 4u) {
            float xv[4], wf[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                bool on = i + j < nact;
                uint wb = (wv[(i + j) >> 1] >> (16u * ((i + j) & 1u))) & 0xFFFFu;
                wf[j] = on ? as_type<float>(wb << 16) : 0.0f;
                xv[j] = on ? as_type<float>(((uint)xr[col0 + i + j]) << 16) : 0.0f;
            }
            a0 += wf[0] * xv[0];
            a1 += wf[1] * xv[1];
            a2 += wf[2] * xv[2];
            a3 += wf[3] * xv[3];
        }
    }
}

// THE MULTI-COLUMN PROGRAM: weight rows rA and rB of one expert against the
// m <= MC activation rows x + xrow[j] * C, gemv_radix._GEMV's loop at
// 1024-weight blocks (PAIR: its paired-tails form, rB's chunk c on lane
// c ^ 16 throughout and moved back before the fold), each row's lane sums
// folded (a0 + a1) + (a2 + a3) and through the simd_shuffle_down tree: the
// sums sA[j], sB[j] on lane 0, each column the M = 1 GEMV's bits. T24: each
// row's last block through ex_chunk24 (then not the M = 1 GEMV's bits).
template <int NT, int W0, int W1, int W2, bool RAW, bool PAIR, bool T24, int MC, bool T24P = false>
inline void ex_rows(const device uint* wd, const device uint* dir, const device uint* pal,
                    uint rA, uint rB, uint C, uint NB, uint m, const device ushort* x,
                    thread uint (&xrow)[MC], ushort lane, thread float (&sA)[MC], thread float (&sB)[MC]) {
    float aA[MC][4], aB[MC][4];
    #pragma unroll
    for (uint j = 0u; j < (uint)MC; ++j) {
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) { aA[j][q] = 0.0f; aB[j][q] = 0.0f; }
    }
    const uint F = PAIR ? NB - 1u : NB;                 // full blocks (PAIR: every block but the tail)
    const uint STEPS = PAIR ? 2u * F + 1u : 2u * NB;
    bool hb = lane >= 16;
    for (uint t = 0u; t < STEPS; ++t) {
        uint blk, row, n, sub, seg;
        bool rot, onb;
        if (t < F) {
            blk = t; row = rA; sub = (uint)lane; seg = 32u; rot = false; onb = false;
        } else if (t < 2u * F) {
            blk = t - F; row = rB; sub = PAIR ? ((uint)lane ^ 16u) : (uint)lane; seg = 32u; rot = PAIR; onb = true;
        } else {
            blk = F; row = hb ? rB : rA; sub = (uint)lane & 15u; seg = 16u; rot = false; onb = hb;
        }
        n = min(1024u, C - blk * 1024u);
        if (T24P && t == 2u * F) {
            // PAIR's tail step at 24 lanes a thread: lanes 0-15 rA's tail, 16-31 rB's (ex_chunk24 PAIRED)
            uint wv[12];
            ex_chunk24<RAW, true>(wd, dir, pal, rA, blk, n, lane, C, NB, wv, rB);
            uint col0 = blk * 1024u + 24u * ((uint)lane & 15u);
            uint nact = col0 < C ? min(24u, C - col0) : 0u;
            #pragma unroll
            for (uint j = 0u; j < (uint)MC; ++j) {
                if (j < m) {
                    const device ushort* xr = x + (ulong)xrow[j] * (ulong)C;
                    float t0 = onb ? aB[j][0] : aA[j][0], t1 = onb ? aB[j][1] : aA[j][1];
                    float t2 = onb ? aB[j][2] : aA[j][2], t3 = onb ? aB[j][3] : aA[j][3];
                    ex_acc24(xr, col0, nact, wv, t0, t1, t2, t3);
                    if (onb) { aB[j][0] = t0; aB[j][1] = t1; aB[j][2] = t2; aB[j][3] = t3; }
                    else { aA[j][0] = t0; aA[j][1] = t1; aA[j][2] = t2; aA[j][3] = t3; }
                }
            }
            continue;
        }
        if (T24 && blk == NB - 1u) {
            uint wv[12];
            ex_chunk24<RAW>(wd, dir, pal, row, blk, n, lane, C, NB, wv);
            uint col0 = blk * 1024u + 24u * (uint)lane;
            uint nact = col0 < C ? min(24u, C - col0) : 0u;
            #pragma unroll
            for (uint j = 0u; j < (uint)MC; ++j) {
                if (j < m) {
                    const device ushort* xr = x + (ulong)xrow[j] * (ulong)C;
                    float t0 = onb ? aB[j][0] : aA[j][0], t1 = onb ? aB[j][1] : aA[j][1];
                    float t2 = onb ? aB[j][2] : aA[j][2], t3 = onb ? aB[j][3] : aA[j][3];
                    ex_acc24(xr, col0, nact, wv, t0, t1, t2, t3);
                    if (onb) { aB[j][0] = t0; aB[j][1] = t1; aB[j][2] = t2; aB[j][3] = t3; }
                    else { aA[j][0] = t0; aA[j][1] = t1; aA[j][2] = t2; aA[j][3] = t3; }
                }
            }
            continue;
        }
        uint wv[16];
        ex_chunk<NT, W0, W1, W2, RAW, PAIR>(wd, dir, pal, row, blk, n, sub, lane, seg, rot, C, NB, wv);
        uint col0 = blk * 1024u + 32u * sub;
        uint nact = col0 < C ? min(32u, C - col0) : 0u;
        #pragma unroll
        for (uint j = 0u; j < (uint)MC; ++j) {
            if (j < m) {
                const device ushort* xr = x + (ulong)xrow[j] * (ulong)C;
                float t0 = onb ? aB[j][0] : aA[j][0], t1 = onb ? aB[j][1] : aA[j][1];
                float t2 = onb ? aB[j][2] : aA[j][2], t3 = onb ? aB[j][3] : aA[j][3];
                ex_acc(xr, col0, nact, wv, t0, t1, t2, t3);
                if (onb) { aB[j][0] = t0; aB[j][1] = t1; aB[j][2] = t2; aB[j][3] = t3; }
                else { aA[j][0] = t0; aA[j][1] = t1; aA[j][2] = t2; aA[j][3] = t3; }
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < (uint)MC; ++j) {
        float accA = (aA[j][0] + aA[j][1]) + (aA[j][2] + aA[j][3]);
        float accB = (aB[j][0] + aB[j][1]) + (aB[j][2] + aB[j][3]);
        if (PAIR) { accB = simd_shuffle_xor(accB, (ushort)16); }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            accA += simd_shuffle_down(accA, off);
            accB += simd_shuffle_down(accB, off);
        }
        sA[j] = accA;
        sB[j] = accB;
    }
}

// tile row rt (0..15) of threadgroup `tile` -> its weight row in the expert:
// ACT 1 (gate_up over [gate; up]) gate rows 8 tile .. + 7 then the matching up
// rows I + 8 tile .., any other record rows 16 tile .. + 15; a row past the
// record's is clamped (it decodes a real row and is stored nowhere)
template <int ACT>
inline uint ex_wrow(uint rt, uint tile, uint I, uint R) {
    if (ACT == 1) {
        uint j = min(8u * tile + (rt & 7u), I - 1u);
        return rt < 8u ? j : I + j;
    }
    return min(16u * tile + rt, R - 1u);
}

// one output element: output row orow, tile row n's column; g the row's fp32
// sum and u its up row's (ACT 1)
template <int ACT, bool OUT32>
inline void ex_store(device void* y, ulong orow, uint tile, uint n, uint I, uint R, float g, float u) {
    if (ACT == 1) {
        uint col = 8u * tile + n;
        if (col < I) { ((device ushort*)y)[orow * (ulong)I + col] = (ushort)ex_silu(g, u); }
    } else {
        uint col = 16u * tile + n;
        if (col < R) {
            if (OUT32) { ((device float*)y)[orow * (ulong)R + col] = g; }
            else { ((device ushort*)y)[orow * (ulong)R + col] = (ushort)(ACT == 2 ? ex_relu2(g) : rx_bf16_bits(g)); }
        }
    }
}
"""

# params = [R, C, NB, DIR, PW, TPI, K, NE]: rows per expert, input width,
# blocks per row, directory and palette words from one expert to the next,
# threadgroups per chunk, and (DEC) the routed slots and the shared slot's
# record slot. sched: DEC, token 0's K ids; else the chunk table (uint32
# triples). order: the pair at each sorted position (OS stores at it).
_PROLOGUE = r"""
    const uint R = params[0];
    const uint C = params[1];
    const uint NB = params[2];
    const uint DIR = params[3];
    const uint PW = params[4];
    const uint TPI = params[5];
    const uint I = R / 2u;
    ushort lane = thread_index_in_simdgroup;
    uint sg = (uint)simdgroup_index_in_threadgroup;
    uint tgp = threadgroup_position_in_grid.x;
    uint c = tgp / TPI;
    uint tile = tgp - c * TPI;
    uint e, p0, m;
    if (DEC) {
        e = c < params[6] ? sched[c] : params[7];
        p0 = c;
        m = 1u;
    } else {
        e = sched[3u * c];
        if (e == 0xFFFFFFFFu) { return; }
        p0 = sched[3u * c + 1u];
        m = sched[3u * c + 2u];
    }
    const device uint* dir = offsets + (ulong)e * (ulong)DIR;
    const device uint* pal = palette + (ulong)e * (ulong)PW;
    const device uint* wd = RAW ? data + (ulong)e * (ulong)R * (ulong)C / 2u : data;
    const device ushort* xb = (const device ushort*)x;
    threadgroup ushort Ws[TILE ? 16384 : 2];
"""

# the tile program for a chunk of more than GMAX pairs (TILE): tile_radix's step
# loop over the expert's rows ex_wrow(rt), x the chunk's sorted rows
_TILE_HEAD = r"""
    if (TILE && m > (uint)GMAX) {
        const device ushort* xr = xb + (ulong)p0 * (ulong)C;
        const uint M = m;
"""

_TILE_STEPS = r"""
        for (uint s = 0u; s < NB; ++s) {
            if (PAIR && s == NB - 1u) {
                uint rt = sg + ((uint)lane >= 16u ? 8u : 0u);
                uint wv[16];
                rx_tile_chunk<NT, W0, W1, W2, 32, RAW>(wd, dir, pal, ex_wrow<ACT>(rt, tile, I, R), s, R, C, 1024u, NB,
                                                       lane, wv, true);
                rx_tile_store<SWZ_>(Ws, rt, (uint)lane & 15u, wv);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint rt = sg + 8u * j;
                    uint wv[16];
                    rx_tile_chunk<NT, W0, W1, W2, 32, RAW>(wd, dir, pal, ex_wrow<ACT>(rt, tile, I, R), s, R, C, 1024u,
                                                           NB, lane, wv);
                    rx_tile_store<SWZ_>(Ws, rt, (uint)lane, wv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint kn = min(1024u, C - s * 1024u);
            const uint kg = s * 1024u;
"""

# NAX (tile_radix's _NAX_INIT / _STEP / _TAIL at MT = 32, the second op only
# past 16 pairs: rows 1..16 are the first op's at every M, as tile_radix keeps them)
_NAX_TILE = _TILE_HEAD + r"""
        constexpr int SWZ_ = 0;
        const ushort qid = lane >> 2;
        const ushort fm = (qid & 4) | ((lane >> 1) & 3);
        const ushort fn = ((qid & 2) | (lane & 1)) * 4;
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
        const bool two = M > 16u;
""" + _TILE_STEPS + r"""
            for (uint t = sg; t < kn / 32u; t += 8u) {
                uint k0 = t * 32u;
                auto sA = tA.slice((int)k0, 0);
                auto sX = tX.slice((int)(kg + k0), 0);
                op.run(sA, sX, cc0);
                if (two) { auto sX1 = tX.slice((int)(kg + k0), 16); op.run(sA, sX1, cc1); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* red = (threadgroup float*)Ws;   // 8 partial tiles [16][32]: the last barrier freed Ws
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                red[(sg * 16u + (uint)fm + 8u * h) * 32u + fn + j] = cc0[h * 4 + j];
                red[(sg * 16u + (uint)fm + 8u * h) * 32u + 16u + fn + j] = cc1[h * 4 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint NO = ACT == 1 ? 8u : 16u;              // output columns per threadgroup
        for (uint p = sg * 32u + (uint)lane; p < NO * M; p += 256u) {
            uint n = p % NO, mm = p / NO;
            float g = red[n * 32u + mm];
            float u = ACT == 1 ? red[(n + 8u) * 32u + mm] : 0.0f;
            for (uint gg = 1u; gg < 8u; ++gg) {
                g += red[(gg * 16u + n) * 32u + mm];
                if (ACT == 1) { u += red[(gg * 16u + n + 8u) * 32u + mm]; }
            }
            ulong orow = OS ? (ulong)order[p0 + mm] : (ulong)(p0 + mm);
            ex_store<ACT, OUT32>(y, orow, tile, n, I, R, g, u);
        }
        return;
    }
"""

# THE LONG PROGRAM (NAX, LONG): a chunk of more than TILE_MAX pairs, up to
# 128 LGPS. The rows' blocks are decoded into the threadgroup tile once per step
# (the tile program's decode, _TILE_STEPS) and every SIMD group multiplies its
# OWN 16-pair groups (sg, sg + 8 when LGPS = 2) over the step's whole k range,
# so nothing is reduced across SIMD groups and the tile stays the decode's:
# one decode of an expert's 16 rows serves up to 128 LGPS pairs, where the
# tile program decodes them once per 32. The store reads the destination
# registers (rows fm, fm + 8: a gate row and its up row under ACT 1). A
# column's sum is its k-chunks in order, one accumulator: not the tile
# program's (eight partial sums), so a pair's bits depend on whether its chunk
# holds more than TILE_MAX pairs, as they do across GMAX.
_NAX_LONG = r"""
    if (LONG && m > 32u) {
        const device ushort* xr = xb + (ulong)p0 * (ulong)C;
        const uint M = m;
        constexpr int SWZ_ = 0;
        const ushort qid = lane >> 2;
        const ushort fm = (qid & 4) | ((lane >> 1) & 3);
        const ushort fn = ((qid & 2) | (lane & 1)) * 4;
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
        const bool on0 = 16u * sg < M;
        const bool on1 = LGPS > 1 && 16u * (sg + 8u) < M;
""" + _TILE_STEPS + r"""
            if (on0) {
                for (uint t = 0u; t < kn / 32u; ++t) {
                    auto sA = tA.slice((int)(32u * t), 0);
                    auto sX = tX.slice((int)(kg + 32u * t), (int)(16u * sg));
                    op.run(sA, sX, cc0);
                }
            }
            if (on1) {
                for (uint t = 0u; t < kn / 32u; ++t) {
                    auto sA = tA.slice((int)(32u * t), 0);
                    auto sX = tX.slice((int)(kg + 32u * t), (int)(16u * (sg + 8u)));
                    op.run(sA, sX, cc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint gi = 0u; gi < (uint)LGPS; ++gi) {
            if (!(gi == 0u ? on0 : on1)) { continue; }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint mm = 16u * (sg + 8u * gi) + (uint)fn + j;
                if (mm >= M) { continue; }
                ulong orow = OS ? (ulong)order[p0 + mm] : (ulong)(p0 + mm);
                float lo = gi == 0u ? cc0[j] : cc1[j];
                float hi = gi == 0u ? cc0[4 + j] : cc1[4 + j];
                if (ACT == 1) {
                    ex_store<ACT, OUT32>(y, orow, tile, (uint)fm, I, R, lo, hi);
                } else {
                    ex_store<ACT, OUT32>(y, orow, tile, (uint)fm, I, R, lo, 0.0f);
                    ex_store<ACT, OUT32>(y, orow, tile, (uint)fm + 8u, I, R, hi, 0.0f);
                }
            }
        }
        return;
    }
"""

# SG8 (tile_radix's _SG8_* at TR = 16, MT = 32, KA = 1; fragments past M skipped)
_SG8_TILE = _TILE_HEAD + r"""
        constexpr int SWZ_ = 8;
        const ushort qid = lane / 4;
        const ushort fm = (qid & 4) + ((lane / 2) % 4);
        const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
        simdgroup_float8x8 acc[4][2];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            acc[mt][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[mt][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        const device uint* x32 = (const device uint*)xr;
""" + _TILE_STEPS + r"""
            for (uint t = sg; t < kn / 8u; t += 8u) {
                uint k0 = t * 8u;
                simdgroup_float8x8 bw[2];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint ra = 8u * nt + (uint)fn, rb = ra + 1u;
                    ushort wa = Ws[ra * 1024u + ((k0 + (uint)fm) ^ rx_tile_swz<SWZ_>(ra))];
                    ushort wb = Ws[rb * 1024u + ((k0 + (uint)fm) ^ rx_tile_swz<SWZ_>(rb))];
                    bw[nt].thread_elements()[0] = as_type<float>(((uint)wa) << 16);
                    bw[nt].thread_elements()[1] = as_type<float>(((uint)wb) << 16);
                }
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (8u * (uint)mt < M) {
                        uint mrow = 8u * mt + (uint)fm;
                        uint u = 0u;
                        if (mrow < M) { u = x32[((ulong)mrow * (ulong)C + kg + k0 + fn) / 2u]; }
                        simdgroup_float8x8 ax;
                        ax.thread_elements()[0] = as_type<float>(u << 16);
                        ax.thread_elements()[1] = as_type<float>(u & 0xFFFF0000u);
                        simdgroup_multiply_accumulate(acc[mt][0], ax, bw[0], acc[mt][0]);
                        simdgroup_multiply_accumulate(acc[mt][1], ax, bw[1], acc[mt][1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* red = (threadgroup float*)Ws;   // 8 x 4 x 2 partial 8 x 8 tiles
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                simdgroup_store(acc[mt][nt], red + ((sg * 4u + mt) * 2u + nt) * 64u, 8);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint NO = ACT == 1 ? 8u : 16u;
        for (uint p = sg * 32u + (uint)lane; p < NO * M; p += 256u) {
            uint n = p % NO, mm = p / NO;
            uint off = ((mm / 8u) * 2u + n / 8u) * 64u + (mm % 8u) * 8u + n % 8u;
            uint offu = ((mm / 8u) * 2u + (n + 8u) / 8u) * 64u + (mm % 8u) * 8u + (n + 8u) % 8u;
            float g = red[off];
            float u = ACT == 1 ? red[offu] : 0.0f;
            for (uint gg = 1u; gg < 8u; ++gg) {
                g += red[off + gg * 512u];
                if (ACT == 1) { u += red[offu + gg * 512u]; }
            }
            ulong orow = OS ? (ulong)order[p0 + mm] : (ulong)(p0 + mm);
            ex_store<ACT, OUT32>(y, orow, tile, n, I, R, g, u);
        }
        return;
    }
"""

# the multi-column program for a chunk of at most GMAX pairs (every chunk
# when TILE is off: decode, and T <= GMAX): SIMD group sg's rows are tile
# rows sg and sg + 8
_GMC = r"""
    constexpr int MCC = GMAX > 0 ? GMAX : 1;          // GMAX 0: every chunk is the tile's, this is dead code
    uint xrow[MCC];
    #pragma unroll
    for (uint j = 0u; j < (uint)MCC; ++j) { xrow[j] = X0 ? 0u : p0 + j; }
    float sA[MCC], sB[MCC];
    ex_rows<NT, W0, W1, W2, RAW, PAIR, T24, MCC, T24P>(wd, dir, pal, ex_wrow<ACT>(sg, tile, I, R), ex_wrow<ACT>(sg + 8u, tile, I, R),
                                            C, NB, m, xb, xrow, lane, sA, sB);
    if (lane == 0) {
        #pragma unroll
        for (uint j = 0u; j < (uint)MCC; ++j) {
            if (j < m) {
                ulong orow = OS ? (ulong)order[p0 + j] : (ulong)(p0 + j);
                if (ACT == 1) {
                    ex_store<ACT, OUT32>(y, orow, tile, sg, I, R, sA[j], sB[j]);
                } else {
                    ex_store<ACT, OUT32>(y, orow, tile, sg, I, R, sA[j], 0.0f);
                    ex_store<ACT, OUT32>(y, orow, tile, sg + 8u, I, R, sB[j], 0.0f);
                }
            }
        }
    }
"""

# decode's down + combine: threadgroup `tile`'s output rows 16 tile + sg and
# + 8 over every slot of token 0, each slot's two sums rounded, times the
# slot's weight, rounded, added in slot order in fp32, rounded once.
# params as _PROLOGUE's, with params[8] = KK (the slots: K + shared).
_DOWN_COMBINE = r"""
    const uint R = params[0];
    const uint C = params[1];
    const uint NB = params[2];
    const uint DIR = params[3];
    const uint PW = params[4];
    const uint K = params[6];
    const uint NE = params[7];
    const uint KK = params[8];
    ushort lane = thread_index_in_simdgroup;
    uint sg = (uint)simdgroup_index_in_threadgroup;
    uint tile = threadgroup_position_in_grid.x;
    uint rA = min(16u * tile + sg, R - 1u), rB = min(16u * tile + sg + 8u, R - 1u);
    const device ushort* hb = (const device ushort*)x;
    const device ushort* w16 = (const device ushort*)wts;
    const device ushort* g16 = (const device ushort*)sgate;
    float totA = 0.0f, totB = 0.0f;
    for (uint s = 0u; s < KK; ++s) {
        uint e = s < K ? ids[s] : NE;
        const device uint* dir = offsets + (ulong)e * (ulong)DIR;
        const device uint* pal = palette + (ulong)e * (ulong)PW;
        const device uint* wd = RAW ? data + (ulong)e * (ulong)R * (ulong)C / 2u : data;
        uint xrow[1] = {s};
        float sA[1], sB[1];
        ex_rows<NT, W0, W1, W2, RAW, PAIR, T24, 1, T24P>(wd, dir, pal, rA, rB, C, NB, 1u, hb, xrow, lane, sA, sB);
        float w = ex_weight<WF32>(w16, g16, 0u, s, K);
        totA += ex_wprod<WF32>(ex_round(sA[0]), w);
        totB += ex_wprod<WF32>(ex_round(sB[0]), w);
    }
    if (lane == 0) {
        uint cA = 16u * tile + sg, cB = cA + 8u;
        if (cA < R) { ((device ushort*)y)[cA] = (ushort)rx_bf16_bits(totA); }
        if (cB < R) { ((device ushort*)y)[cB] = (ushort)rx_bf16_bits(totB); }
    }
"""

# decode's down + combine, SLOTS ACROSS SIMD GROUPS (SPLIT): threadgroup `tile`
# owns RP row pairs, output rows 2 (RP tile + j) and + 1 for j < RP, its SIMD
# group sg slots sg, sg + 8, ...: each slot's two sums per pair rounded, times
# its weight, rounded, into threadgroup memory; a lane of SIMD group 0 per row
# adds them in slot order in fp32 and rounds once. _DOWN_COMBINE's
# arithmetic, step for step (the same bits at every RP), over 8x the SIMD
# groups, each 1/8 the work.
_DOWN_COMBINE_SPLIT = r"""
    const uint R = params[0];
    const uint C = params[1];
    const uint NB = params[2];
    const uint DIR = params[3];
    const uint PW = params[4];
    const uint K = params[6];
    const uint NE = params[7];
    const uint KK = params[8];
    ushort lane = thread_index_in_simdgroup;
    uint sg = (uint)simdgroup_index_in_threadgroup;
    uint tile = threadgroup_position_in_grid.x;
    const device ushort* hb = (const device ushort*)x;
    const device ushort* w16 = (const device ushort*)wts;
    const device ushort* g16 = (const device ushort*)sgate;
    threadgroup float part[RP * 2 * 32];
    for (uint s = sg; s < KK; s += 8u) {
        uint e = s < K ? ids[s] : NE;
        const device uint* dir = offsets + (ulong)e * (ulong)DIR;
        const device uint* pal = palette + (ulong)e * (ulong)PW;
        const device uint* wd = RAW ? data + (ulong)e * (ulong)R * (ulong)C / 2u : data;
        uint xrow[1] = {s};
        float w = ex_weight<WF32>(w16, g16, 0u, s, K);
        #pragma unroll
        for (uint j = 0u; j < (uint)RP; ++j) {
            uint r0 = 2u * ((uint)RP * tile + j);
            uint rA = min(r0, R - 1u), rB = min(r0 + 1u, R - 1u);
            float sA[1], sB[1];
            ex_rows<NT, W0, W1, W2, RAW, PAIR, T24, 1, T24P>(wd, dir, pal, rA, rB, C, NB, 1u, hb, xrow, lane, sA, sB);
            if (lane == 0) {
                part[(j * 32u + s) * 2u] = ex_wprod<WF32>(ex_round(sA[0]), w);
                part[(j * 32u + s) * 2u + 1u] = ex_wprod<WF32>(ex_round(sB[0]), w);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 2u * (uint)RP) {
        uint j = (uint)lane >> 1, hi = (uint)lane & 1u;
        float tot = 0.0f;
        for (uint s = 0u; s < KK; ++s) { tot += part[(j * 32u + s) * 2u + hi]; }
        uint row = 2u * ((uint)RP * tile + j) + hi;
        if (row < R) { ((device ushort*)y)[row] = (ushort)rx_bf16_bits(tot); }
    }
"""

# THE PLAN, one threadgroup: params = [T, K, KK, NE, NCH, S]. Pair p = t KK + s
# (s = K: the shared slot, record slot NE). A thread per expert counts its
# pairs, thread 0 takes the prefix sums (pairs and chunks per expert), then a
# thread per expert writes its pairs in pair order at its run (a stable
# counting sort, no atomics) and its chunks; past the last chunk, NONE.
_PLAN = r"""
    const uint T = params[0];
    const uint K = params[1];
    const uint KK = params[2];
    const uint NE = params[3];
    const uint NCH = params[4];
    const uint S = params[5];
    const uint P = T * KK;
    uint tid = thread_position_in_threadgroup.x;
    const uint NTH = threads_per_threadgroup.x;
    threadgroup ushort es[PMAX];
    threadgroup uint cnt[SMAX];
    threadgroup uint base[SMAX];
    threadgroup uint cbase[SMAX];
    threadgroup uint total;
    for (uint p = tid; p < P; p += NTH) {
        uint t = p / KK, s = p - t * KK;
        es[p] = (ushort)(s < K ? ids[t * K + s] : NE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < S; e += NTH) {
        uint n = 0u;
        for (uint p = 0u; p < P; ++p) { n += (uint)es[p] == e ? 1u : 0u; }
        cnt[e] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint b = 0u, q = 0u;
        for (uint e = 0u; e < S; ++e) {
            base[e] = b;
            cbase[e] = q;
            b += cnt[e];
            q += (cnt[e] + (uint)CHUNK - 1u) / (uint)CHUNK;
        }
        total = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < S; e += NTH) {
        uint n = cnt[e];
        if (n == 0u) { continue; }
        uint pos = base[e];
        for (uint p = 0u; p < P; ++p) {
            if ((uint)es[p] == e) { order[pos] = p; tok[pos] = p / KK; ++pos; }
        }
        for (uint j = 0u; j * (uint)CHUNK < n; ++j) {
            uint ch = cbase[e] + j;
            chunks[3u * ch] = e;
            chunks[3u * ch + 1u] = base[e] + j * (uint)CHUNK;
            chunks[3u * ch + 2u] = min((uint)CHUNK, n - j * (uint)CHUNK);
        }
    }
    for (uint ch = total + tid; ch < NCH; ch += NTH) { chunks[3u * ch] = 0xFFFFFFFFu; }
"""

# THE WIDE PLAN's chunk table (plan_wide: more pairs than the one-threadgroup
# plan holds): the pairs are sorted on the device by a unique key (expert * P +
# pair, mx.argsort), `se` the expert at each sorted position; params = [P, S,
# NCH]. A thread per expert finds its run's start by binary search, thread 0
# takes the chunk prefix sums, then a thread per expert writes its chunks:
# _PLAN's table, from the sorted run instead of the counting sort.
_PLAN_TABLE = r"""
    const uint P = params[0];
    const uint S = params[1];
    const uint NCH = params[2];
    uint tid = thread_position_in_threadgroup.x;
    const uint NTH = threads_per_threadgroup.x;
    threadgroup uint base[SMAX + 1];
    threadgroup uint cbase[SMAX];
    threadgroup uint total;
    for (uint e = tid; e <= S; e += NTH) {
        uint lo = 0u, hi = P;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (se[mid] < e) { lo = mid + 1u; } else { hi = mid; }
        }
        base[e] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint q = 0u;
        for (uint e = 0u; e < S; ++e) {
            cbase[e] = q;
            q += (base[e + 1u] - base[e] + (uint)CHUNK - 1u) / (uint)CHUNK;
        }
        total = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < S; e += NTH) {
        uint n = base[e + 1u] - base[e];
        for (uint j = 0u; j * (uint)CHUNK < n; ++j) {
            uint ch = cbase[e] + j;
            chunks[3u * ch] = e;
            chunks[3u * ch + 1u] = base[e] + j * (uint)CHUNK;
            chunks[3u * ch + 2u] = min((uint)CHUNK, n - j * (uint)CHUNK);
        }
    }
    for (uint ch = total + tid; ch < NCH; ch += NTH) { chunks[3u * ch] = 0xFFFFFFFFu; }
"""

# THE COMBINE: thread (r, t), y in pair order [T KK, H]; params = [H, K, KK]
_COMBINE = r"""
    const uint H = params[0];
    const uint K = params[1];
    const uint KK = params[2];
    uint r = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    if (r >= H) { return; }
    const device ushort* y16 = (const device ushort*)yp;
    float total = 0.0f;
    for (uint s = 0u; s < KK; ++s) {
        float v = as_type<float>(((uint)y16[((ulong)t * KK + s) * (ulong)H + r]) << 16);
        total += ex_wprod<WF32>(v, ex_weight<WF32>((const device ushort*)wts, (const device ushort*)sgate, t, s, K));
    }
    ((device ushort*)out)[(ulong)t * (ulong)H + r] = (ushort)rx_bf16_bits(total);
"""

_INPUTS = ["data", "offsets", "palette", "params", "x", "sched", "order"]
_kernels: dict = {}


def _kernel(kind: str):
    """The kernel objects, built on first use (NAX's header needs the
    accelerators' Metal Performance Primitives)."""
    k = _kernels.get(kind)
    if k is not None:
        return k
    if kind == NAX:
        k = mx.fast.metal_kernel(name="drinkme_experts_nax", input_names=_INPUTS, output_names=["y"],
                                 header=tile_radix._HEADER_NAX + _HEADER_EX,
                                 source=_PROLOGUE + _NAX_LONG + _NAX_TILE + _GMC)
    elif kind == SG8:
        k = mx.fast.metal_kernel(name="drinkme_experts_sg8", input_names=_INPUTS, output_names=["y"],
                                 header=tile_radix._HEADER_TILE + _HEADER_EX, source=_PROLOGUE + _SG8_TILE + _GMC)
    elif kind == "down_combine":
        k = mx.fast.metal_kernel(name="drinkme_experts_down_combine",
                                 input_names=["data", "offsets", "palette", "params", "x", "ids", "wts", "sgate"],
                                 output_names=["y"], header=tile_radix._HEADER_TILE + _HEADER_EX, source=_DOWN_COMBINE)
    elif kind == "down_combine_split":
        k = mx.fast.metal_kernel(name="drinkme_experts_down_combine_split",
                                 input_names=["data", "offsets", "palette", "params", "x", "ids", "wts", "sgate"],
                                 output_names=["y"], header=tile_radix._HEADER_TILE + _HEADER_EX,
                                 source=_DOWN_COMBINE_SPLIT)
    elif kind == "plan":
        k = mx.fast.metal_kernel(name="drinkme_experts_plan", input_names=["ids", "params"],
                                 output_names=["order", "tok", "chunks"], source=_PLAN)
    elif kind == "plan_table":
        k = mx.fast.metal_kernel(name="drinkme_experts_plan_table", input_names=["se", "params"],
                                 output_names=["chunks"], source=_PLAN_TABLE)
    elif kind == "combine":
        k = mx.fast.metal_kernel(name="drinkme_experts_combine", input_names=["yp", "wts", "sgate", "params"],
                                 output_names=["out"], header=gemv_radix._HEADER + _HEADER_EX, source=_COMBINE)
    else:
        raise ValueError(f"experts_radix: no kernel {kind!r}")
    _kernels[kind] = k
    return k


# ------------------------------------------------------------ residents ----

def _refuse(R: int, C: int, B: int, slots: int) -> None:
    if B != gemv_radix.MAX_BLOCK:
        raise ValueError(f"experts_radix: radix block_size {B}; the experts kernels serve the pack's "
                         f"{gemv_radix.MAX_BLOCK}-weight blocks only")
    if C % 32 or C < 32:
        raise ValueError(f"experts_radix: C = {C} is not a multiple of 32 (the tile's k-chunks, the row loads)")
    if R % 2 or R < 2:
        raise ValueError(f"experts_radix: R = {R} rows per expert is not even ([gate; up] halves, row pairs)")
    if slots < 1 or slots > route.EXPERTS_SLOTS_MAX:
        raise ValueError(f"experts_radix: {slots} expert slots (1..{route.EXPERTS_SLOTS_MAX})")


def _t24(C: int, widths) -> bool:
    """Whether a row's last block takes the 24-lanes-a-thread decoder: 512 <
    its lanes <= 768 and the sip profile (the decoder is sip's: tiers (3, 8))."""
    tail = C - (-(-C // gemv_radix.MAX_BLOCK) - 1) * gemv_radix.MAX_BLOCK
    return T24 and tuple(int(w) for w in widths) == (3, 8) and 512 < tail <= 768


def _t24p(C: int, widths) -> bool:
    """Whether two rows' last blocks take the paired 24-lanes-a-thread
    decoder in the multi-column programs: 256 < its lanes <= 384 and the sip
    profile (ex_chunk24's PAIRED form; the paired 32-lane form, which it
    replaces there, idles a quarter of the SIMD group at 384)."""
    tail = C - (-(-C // gemv_radix.MAX_BLOCK) - 1) * gemv_radix.MAX_BLOCK
    return T24P and tuple(int(w) for w in widths) == (3, 8) and 256 < tail <= 384 and _pairs(1, C)


def _pairs(R: int, C: int) -> bool:
    """Whether a row's last block is at most half full (gemv_radix.pairs_tails's
    rule): both programs then decode two rows' tails in one step."""
    tail = C - (-(-C // gemv_radix.MAX_BLOCK) - 1) * gemv_radix.MAX_BLOCK
    return gemv_radix.PAIR_TAILS and 0 < tail <= gemv_radix.MAX_BLOCK // 2


def record_resident(rec: dict, slots: int) -> dict:
    """An expert record (a radix tensor dict [slots * R, C], read_pack_tensor's,
    or its gemv_radix.resident dict) -> the experts kernels' resident: the
    record's own streams, directory and palette (no copy), R the rows PER
    EXPERT, DIR = R NB, PW = 0. `slots` is the record's experts (+ 1 when it
    carries the shared expert: meta.json's block names it)."""
    res = gemv_radix.resident(rec)
    if res["R"] % slots:
        raise ValueError(f"experts_radix: a record of {res['R']} rows is not {slots} experts")
    R = res["R"] // slots
    _refuse(R, res["C"], res["B"], slots)
    g = dict(res)
    for k in ("_step", "_mc", "_tile"):
        g.pop(k, None)
    g.update({"R": R, "E": slots, "DIR": R * res["NB"], "PW": 0, "record_rows": res["R"], "pair": _pairs(R, res["C"]),
              "t24": _t24(res["C"], res["widths"]), "t24p": _t24p(res["C"], res["widths"])})
    return g


def record_twin(bits, like: dict | None = None) -> dict:
    """The TWIN's resident: the record's bf16 bit patterns uint16 [slots, R, C]
    (numpy or mx; record_bits gives them) read by every launch's RAW form.
    `like`: the record's resident, whose sum order (its paired tails, its
    24-lane tail) the twin takes; without it, a sip record's."""
    bits = bits if isinstance(bits, mx.array) else mx.array(np.ascontiguousarray(bits, dtype=np.uint16))
    S, R, C = (int(v) for v in bits.shape)
    _refuse(R, C, gemv_radix.MAX_BLOCK, S)
    return {"R": R, "C": C, "B": gemv_radix.MAX_BLOCK, "NB": -(-C // gemv_radix.MAX_BLOCK), "E": S, "DIR": 0,
            "PW": 0, "NT": 2, "widths": (3, 8), "data": bits.reshape(-1).view(mx.uint32),
            "offsets": mx.zeros((8,), dtype=mx.uint32), "palette": mx.zeros((8,), dtype=mx.uint32),
            "codec": "raw-twin", "pair": _pairs(R, C) if like is None else like["pair"],
            "t24": _t24(C, (3, 8)) if like is None else like["t24"],
            "t24p": _t24p(C, (3, 8)) if like is None else like.get("t24p", False)}


def record_bits(rec: dict, slots: int) -> mx.array:
    """A record decoded by metal/twin_radix (the twin decoder: no code shared
    with these kernels) -> uint16 [slots, R, C], evaluated."""
    if "data" in rec and "params" in rec:      # a resident: gemv_radix's (R = the record's rows) or ours
        rows = int(rec.get("record_rows", rec["R"]))
        bits = twin_radix.decode(dict(rec, R=rows))
    else:
        rows = int(rec["R"])
        bits = twin_radix.decode_arrays(rec["rx_palette"], rec["rx_offsets"], rec["rx_data"], rec["R"], rec["C"],
                                        rec["widths"], int(rec["block_size"]))
    return bits.reshape(slots, rows // slots, int(rec["C"]))


def member_word_aligned(npz_path: str, member: str = "rx_data.npy") -> bool:
    """Whether an expert record's rx_data member starts on a 4-byte boundary in
    its npz (the file's byte offset of the array data). The packs' records all
    do (302 records of four of the menu's MoE packs), but the
    format does not promise it, and a slot read straight from the file (MX4's
    slab) needs it: its first word must land on a word."""
    import struct
    import zipfile

    with zipfile.ZipFile(npz_path) as z:
        info = z.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            return False
    with open(npz_path, "rb") as f:
        f.seek(info.header_offset)
        nlen, xlen = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + nlen + xlen)
        npy = f.read(12)
        if npy[:6] != b"\x93NUMPY":
            return False
        hlen = struct.unpack("<H", npy[8:10])[0] if npy[6] == 1 else struct.unpack("<I", npy[8:12])[0]
        return (info.header_offset + 30 + nlen + xlen + (10 if npy[6] == 1 else 12) + hlen) % 4 == 0


# ------------------------------------------------------------- launches ----

def _template(res: dict, *, act: int, dec: bool, x0: bool, os_: bool, tile: bool, gmax: int, out32: bool,
              lgps: int = 0) -> list:
    w = list(res["widths"]) + [0, 0, 0]
    return [("NT", int(res["NT"])), ("W0", int(w[0])), ("W1", int(w[1])), ("W2", int(w[2])),
            ("RAW", res.get("codec") == "raw-twin"), ("PAIR", bool(res["pair"])), ("T24", bool(res["t24"])),
            ("T24P", bool(res.get("t24p", False))), ("ACT", int(act)),
            ("TILE", bool(tile)), ("GMAX", int(gmax)), ("OS", bool(os_)), ("X0", bool(x0)), ("DEC", bool(dec)),
            ("OUT32", bool(out32)), ("LONG", lgps > 0), ("LGPS", max(1, int(lgps)))]


def _tpi(res: dict, act: int) -> int:
    return -(-(res["R"] // 2) // 8) if act == 1 else -(-res["R"] // ROWS)


def _params(res: dict, act: int, K: int = 0, NE: int = 0, KK: int = 0) -> mx.array:
    """The launch's params, built once per (resident, act, slots) and kept on it."""
    cache = res.setdefault("_ex_params", {})
    key = (act, K, NE, KK)
    p = cache.get(key)
    if p is None:
        p = cache[key] = mx.array(np.array([res["R"], res["C"], res["NB"], res["DIR"], res["PW"], _tpi(res, act),
                                            K, NE, KK, 0, 0, 0, 0, 0, 0, 0], np.uint32))
    return p


def _act(act) -> int:
    if isinstance(act, str):
        if act not in ACTS:
            raise ValueError(f"experts_radix: activation {act!r}; want one of {sorted(ACTS)}")
        return ACTS[act]
    return int(act)


def _out_cols(res: dict, act: int) -> int:
    if act == 1:
        return res["R"] // 2
    return res["R"]


def rows_launch(res: dict, x: mx.array, sched: mx.array, order, *, nch: int, out_rows: int, act="none",
                dec: bool = False, x0: bool = False, os_: bool = False, K: int = 0, NE: int = 0,
                tile: bool = True, gmax: int = GMC_MAX, mma: str | None = None, out32: bool = False,
                lgps: int = 0) -> mx.array:
    """ONE launch of the experts kernel over a record: `nch` chunks (sched: the
    chunk table, or DEC token 0's K ids, chunk s = slot s, NE the shared slot's
    record slot), x bf16 [*, C] (x0: row 0 for every pair, else the chunk's rows
    from its first sorted position), out [out_rows, cols] (os_: at the pair index
    order[position], else at the sorted position; cols = I for act "silu", else
    R). `lgps` > 0: chunks of more than TILE_MAX pairs (at most 128 lgps) take
    the long program (NAX only). The building block of decode() and grouped();
    the bitpin and the bench call it directly with their own chunk tables."""
    a = _act(act)
    if out32 and a != 0:
        raise ValueError("experts_radix: the fp32 sums (out32) are the plain rows' (act 'none')")
    if x.dtype != mx.bfloat16 or x.shape[-1] != res["C"]:
        raise ValueError(f"experts_radix: x is {x.dtype} {x.shape}, want bf16 rows of {res['C']}")
    kind = (mma or _mma()) if tile else SG8
    if lgps and kind != NAX:
        raise ValueError(f"experts_radix: the long program is NAX's (this launch is {kind})")
    tpi = _tpi(res, a)
    (y,) = _kernel(kind)(
        inputs=[res["data"], res["offsets"], res["palette"], _params(res, a, K, NE), x, sched,
                order if order is not None else sched],
        template=_template(res, act=a, dec=dec, x0=x0, os_=os_, tile=tile, gmax=gmax, out32=out32, lgps=lgps),
        output_shapes=[(out_rows, _out_cols(res, a))], output_dtypes=[mx.float32 if out32 else mx.bfloat16],
        grid=(nch * tpi * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1))
    return y


def _mma() -> str:
    """tile_radix.mma_kind(), which asks the device once per process: reading
    mx.device_info() and the macOS version is ~20 us a call on the M6 (each
    grouped call's host time was 50 us against 11 with it cached)."""
    return tile_radix.mma_kind()


def _ids(ids: mx.array) -> mx.array:
    if ids.dtype == mx.int32:
        ids = ids.view(mx.uint32)
    elif ids.dtype != mx.uint32:
        ids = ids.astype(mx.uint32)
    return ids


def _slots(gu: dict, ids: mx.array, sgate) -> tuple[int, int, int]:
    """(K, KK, NE): the routed slots, the pairs per token, the shared slot's record slot."""
    K = int(ids.shape[-1])
    shared = sgate is not None
    return K, K + int(shared), (gu["E"] - 1) if shared else 0


def plan(ids: mx.array, slots: int, shared: bool = False, chunk: int = CHUNK, wide: bool | None = None):
    """The grouped plan on the device (route.experts_plan_reference's
    semantics): ids [T, K] (uint32 / int32) -> (order, tok, chunks, nch):
    the pair at each sorted position, its token, the chunk table (uint32
    triples, NONE past the last), its entries. One launch, one threadgroup,
    up to route.EXPERTS_PLAN_MAX pairs; past that (or `wide`) plan_wide's
    sort, the same arrays."""
    ids = _ids(ids)
    T, K = (int(v) for v in ids.shape)
    KK = K + int(bool(shared))
    P = T * KK
    if slots > route.EXPERTS_SLOTS_MAX:
        raise ValueError(f"experts_radix.plan: {slots} slots; the plan holds {route.EXPERTS_SLOTS_MAX}")
    if wide or (wide is None and P > route.EXPERTS_PLAN_MAX):
        return plan_wide(ids, slots, shared, chunk)
    if P > route.EXPERTS_PLAN_MAX:
        raise ValueError(f"experts_radix.plan: {P} pairs; the one-threadgroup plan holds {route.EXPERTS_PLAN_MAX}")
    nch = route.experts_chunks_bound(T, KK, slots, chunk)
    key = (T, K, KK, slots, nch)
    p = _PLAN_PARAMS.get(key)
    if p is None:
        p = _PLAN_PARAMS[key] = mx.array(np.array([T, K, KK, slots - 1, nch, slots, 0, 0], np.uint32))
    order, tok, chunks = _kernel("plan")(
        inputs=[gemv_radix._bound(ids.reshape(-1)), p],
        template=[("PMAX", route.EXPERTS_PLAN_MAX), ("SMAX", route.EXPERTS_SLOTS_MAX), ("CHUNK", int(chunk))],
        output_shapes=[(max(P, 8),), (max(P, 8),), (max(3 * nch, 8),)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        grid=(PLAN_THREADS, 1, 1), threadgroup=(PLAN_THREADS, 1, 1))
    return order, tok, chunks, nch


def plan_wide(ids: mx.array, slots: int, shared: bool = False, chunk: int = CHUNK):
    """plan()'s arrays for any number of pairs: each pair keyed expert * P +
    pair (unique, so any sort gives the one order: by expert, then pair
    index, the reference's), sorted by mx.argsort; its token order // KK;
    the chunk table from the sorted experts (_PLAN_TABLE, one threadgroup
    over the slots). Four launches, no host sync."""
    ids = _ids(ids)
    T, K = (int(v) for v in ids.shape)
    KK = K + int(bool(shared))
    P = T * KK
    if slots > route.EXPERTS_SLOTS_MAX or slots * P >= 1 << 32:
        raise ValueError(f"experts_radix.plan_wide: {P} pairs over {slots} slots overflow the uint32 sort key")
    pe = ids
    if shared:
        pe = mx.concatenate([ids, mx.full((T, 1), slots - 1, dtype=mx.uint32)], axis=1)
    pe = pe.reshape(-1)
    order = mx.argsort(pe * P + mx.arange(P, dtype=mx.uint32)).astype(mx.uint32)
    tok = order // KK
    se = mx.take(pe, order)
    nch = route.experts_chunks_bound(T, KK, slots, chunk)
    key = ("wide", P, slots, nch)
    p = _PLAN_PARAMS.get(key)
    if p is None:
        p = _PLAN_PARAMS[key] = mx.array(np.array([P, slots, nch, 0, 0, 0, 0, 0], np.uint32))
    (chunks,) = _kernel("plan_table")(
        inputs=[se, p], template=[("SMAX", route.EXPERTS_SLOTS_MAX), ("CHUNK", int(chunk))],
        output_shapes=[(max(3 * nch, 8),)], output_dtypes=[mx.uint32],
        grid=(PLAN_THREADS, 1, 1), threadgroup=(PLAN_THREADS, 1, 1))
    return order, tok, chunks, nch


_PLAN_PARAMS: dict = {}
_COMBINE_PARAMS: dict = {}


def combine(y: mx.array, wts: mx.array, sgate=None) -> mx.array:
    """y bf16 [T * KK, H] in pair order, wts bf16 or float32 [T, K], sgate
    bf16 [T] (the shared gate's logit) or None -> [T, H]: each token's slots
    in slot order, y * w in the weights' dtype (rounded against bf16), summed
    in fp32, rounded once."""
    T, K = (int(v) for v in wts.shape)
    KK = K + int(sgate is not None)
    H = int(y.shape[-1])
    key = (H, K, KK)
    p = _COMBINE_PARAMS.get(key)
    if p is None:
        p = _COMBINE_PARAMS[key] = mx.array(np.array([H, K, KK, 0, 0, 0, 0, 0], np.uint32))
    wf32 = _wf32(wts, sgate)
    w = gemv_radix._bound(wts.reshape(-1))
    g = gemv_radix._bound(sgate.reshape(-1)) if sgate is not None else _NO_GATE
    (out,) = _kernel("combine")(inputs=[y, w, g, p], template=[("WF32", wf32)], output_shapes=[(T, H)],
                                output_dtypes=[mx.bfloat16], grid=(-(-H // 256) * 256, T, 1),
                                threadgroup=(256, 1, 1))
    return out


# the shared gate's buffer when there is no shared slot (never read: s < K)
_NO_GATE = mx.zeros((gemv_radix.MIN_BOUND,), dtype=mx.bfloat16)


def _wf32(wts: mx.array, sgate) -> bool:
    """Whether the router weights are fp32 (nemotron_h's sigmoid router:
    each slot's y * w kept fp32, torch's promotion) or bf16 (y * w rounded).
    A shared slot rides with bf16 weights only (the Qwen3.5 MoE's)."""
    if wts.dtype == mx.bfloat16:
        return False
    if wts.dtype != mx.float32:
        raise ValueError(f"experts_radix: router weights are {wts.dtype}; want bf16 or float32")
    if sgate is not None:
        raise ValueError("experts_radix: a shared slot rides with bf16 router weights, not float32")
    return True


def decode(gu: dict, dn: dict, x: mx.array, ids: mx.array, wts: mx.array, sgate=None, *, act="silu",
           fuse_combine: bool = True) -> mx.array:
    """The experts call at T = 1: x bf16 [1, H], ids [1, K], wts bf16 (or
    float32: _wf32) [1, K], sgate bf16 [1] (the shared gate's logit, when
    the records carry the shared expert as their last slot) or None ->
    [1, H]. Two launches
    (fuse_combine; else down per pair and combine(): three)."""
    ids = _ids(ids)
    K, KK, NE = _slots(gu, ids, sgate)
    a = _act(act)
    sched = gemv_radix._bound(ids.reshape(-1))
    h = rows_launch(gu, x, sched, None, nch=KK, out_rows=KK, act=a, dec=True, x0=True, K=K, NE=NE, tile=False,
                    gmax=1)
    if not fuse_combine:
        y = rows_launch(dn, h, sched, None, nch=KK, out_rows=KK, act=0, dec=True, x0=False, K=K, NE=NE,
                        tile=False, gmax=1)
        return combine(y, wts, sgate)
    return decode_down(dn, h, ids, wts, sgate)


DOWN_SPLIT = True       # decode's down + combine with the slots across SIMD groups (_DOWN_COMBINE_SPLIT)
# the split down's row pairs a threadgroup (the same bits at every RP): 1, measured. Marco-Nano-Instruct's
# layer 14 at B = 1 on the M6: 70.3 us at 1, 70.9 / 72.7 / 77.7 at 2 / 4 / 8 (bench/moe_experts_mlx.py --sweep)
DOWN_RP = 1


def decode_down(dn: dict, h: mx.array, ids: mx.array, wts: mx.array, sgate=None, split: bool | None = None,
                rp: int | None = None) -> mx.array:
    """decode's second launch: down over token 0's slots with the combine in
    its store, h bf16 [KK, I] (the first launch's) -> [1, H]. `split` (default
    DOWN_SPLIT): the slots across a threadgroup's SIMD groups, two output rows
    a threadgroup; else 16 rows a threadgroup, each SIMD group looping over
    the slots. The same bits either way."""
    ids = _ids(ids)
    K, KK, NE = _slots(dn, ids, sgate)
    split = DOWN_SPLIT if split is None else bool(split)
    rp = DOWN_RP if rp is None else int(rp)
    if split and KK > 32:
        raise ValueError(f"experts_radix: decode's split down holds 32 slots, not {KK}")
    if rp < 1 or rp > 16:
        raise ValueError(f"experts_radix: decode's split down takes 1..16 row pairs a threadgroup, not {rp}")
    sched = gemv_radix._bound(ids.reshape(-1))
    wf32 = _wf32(wts, sgate)
    w = gemv_radix._bound(wts.reshape(-1))
    g = gemv_radix._bound(sgate.reshape(-1)) if sgate is not None else _NO_GATE
    tmpl = _template(dn, act=0, dec=True, x0=False, os_=False, tile=False, gmax=1, out32=False)[:8]
    tmpl = tmpl + [("WF32", wf32)]
    if split:
        tmpl = tmpl + [("RP", rp)]
    tgs = -(-dn["R"] // (2 * rp)) if split else _tpi(dn, 0)
    (y,) = _kernel("down_combine_split" if split else "down_combine")(
        inputs=[dn["data"], dn["offsets"], dn["palette"], _params(dn, 0, K, NE, KK), h, sched, w, g],
        template=tmpl, output_shapes=[(1, dn["R"])], output_dtypes=[mx.bfloat16],
        grid=(tgs * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1))
    return y


def grouped(gu: dict, dn: dict, x: mx.array, ids: mx.array, wts: mx.array, sgate=None, *, act="silu",
            mma: str | None = None, gmax: int = GMC_MAX, tile: bool | None = None,
            lgps: int | None = None) -> mx.array:
    """The experts call at T >= 2 (decode's arguments, T rows): plan, x
    gathered into sorted order, gate_up and down over the chunk table, the
    combine. Five launches (eight past the one-threadgroup plan: plan_wide).
    `tile` None: the tile program compiled in when a chunk can exceed `gmax`
    pairs (T > gmax; an expert holds at most T). `lgps` (None: LGPS on NAX,
    0 elsewhere): chunks of up to 128 lgps pairs, those past TILE_MAX on the
    long program; 0: chunks of CHUNK, the tile program's."""
    ids = _ids(ids)
    T = int(ids.shape[0])
    K, KK, NE = _slots(gu, ids, sgate)
    a = _act(act)
    if tile is None:
        tile = T > gmax
    kind = (mma or _mma()) if tile else SG8
    if lgps is None:
        lgps = LGPS if kind == NAX else 0
    if T <= CHUNK:
        lgps = 0    # no chunk can pass CHUNK pairs (an expert holds at most T): the same table, the same launches
    chunk = long_chunk(lgps) if lgps else CHUNK
    order, tok, chunks, nch = plan(ids, gu["E"], sgate is not None, chunk=chunk)
    P = T * KK
    xs = mx.take(x, tok[:P] if tok.shape[0] != P else tok, axis=0)
    h = rows_launch(gu, xs, chunks, order, nch=nch, out_rows=P, act=a, os_=False, tile=tile, gmax=gmax, mma=mma,
                    lgps=lgps)
    y = rows_launch(dn, h, chunks, order, nch=nch, out_rows=P, act=0, os_=True, tile=tile, gmax=gmax, mma=mma,
                    lgps=lgps)
    return combine(y, wts, sgate)


def long_chunk(lgps: int) -> int:
    """The chunk bound with the long program at `lgps` 16-pair groups a SIMD
    group: 8 SIMD groups x 16 pairs x lgps."""
    if lgps not in (1, 2):
        raise ValueError(f"experts_radix: lgps {lgps}; the long program holds 1 or 2 groups a SIMD group")
    return NSG * 16 * int(lgps)


def experts(gu: dict, dn: dict, x: mx.array, ids: mx.array, wts: mx.array, sgate=None, *, act="silu",
            mma: str | None = None) -> mx.array:
    """The experts call (route.experts_route): x bf16 [T, H], ids [T, K]
    (uint32 or int32; each token's slots distinct), wts bf16 or float32 [T, K], sgate
    bf16 [T] or None -> bf16 [T, H], UNEVALUATED. `act`: "silu" over a
    [gate; up] gate_up record, "relu2" over a non-gated up record
    (route.experts_act gives a family's)."""
    if route.experts_route(int(x.shape[0])) == route.DECODE:
        return decode(gu, dn, x, ids, wts, sgate, act=act)
    return grouped(gu, dn, x, ids, wts, sgate, act=act, mma=mma)
