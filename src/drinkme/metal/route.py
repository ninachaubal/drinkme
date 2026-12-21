"""Which kernel a fused RadixLinear runs for M activation rows on the mlx
runtime: THE table. serving/engine_mlx.RadixLinear asks it and nothing else
decides. Pure Python, no mlx, so the CPU suite tests the table itself
(tests/test_metal_route.py); the kernels it names are gated on the Mac.

    rows    tile route on                          tile route off (e6ed94f)
    1       the GEMV (gemv_radix_step)             the same
    2       mc in multi_column(), else dense       the same
    3       tile; mc for a half-block tail         mc in multi_column(), else dense
    4..32   tile                                   mc in multi_column() (to 8), else dense
    33+     dense                                  the same

  gemv   metal/gemv_radix's M = 1 fused GEMV
  mc     gemv_radix's multi-column GEMV (2..MC_MAX rows; column j is the M = 1
         kernel's bits). Off the tile route only the speculative cycle asks for
         it (engine_mlx.multi_column), so a short prompt's prefill keeps the
         dense arm's bits.
  tile   metal/tile_radix (3..TILE_MAX rows: the weights decoded once per
         16-row tile, multiplied on the matrix units; not the M = 1 kernel's
         bits, the same bits at every M it serves)
  dense  metal/dense_radix's bf16 transient, then mx.matmul

WHY, measured on the M6 (MLX 0.32.2, bench/radix_tile_timing.py over the real
Qwen3-4B / Qwen3-8B / Qwen3.5-9B sip packs, docs/metal.md#the-tile-kernel):
from 3 rows the tile beats the multi-column GEMV on every Linear of the 8B and
the 9B and on the 4B's whole-block ones, and beats the dense arm (0.35-0.53x
stock) at every M to 32. The one exception is exactly 3 rows on a tensor whose
rows end in a half-full block (Qwen3-4B's C = 2560 and 9728): there mc stays
3-6% ahead, since the tile still spends a half-idle decode step on the tail,
so those take mc on the tile route, in or out of multi_column. Past 32 rows
the dense arm.

THE SWITCH (tile_on): DRINKME_MLX_TILE = auto (the default: on where the tile
kernel's NAX backend runs, tile_radix.nax_available(), the only place it was
measured to win), 1 (on wherever Metal runs; elsewhere that is the
simdgroup_matrix backend, which trailed NAX by 12-40% on the M6 and is
unmeasured against mc anywhere else), 0 (off: every route as at e6ed94f).

THE EXPERTS CALL's table is the second section below: which program
metal/experts_radix runs for T tokens, the grouped plan's chunk bound, and
the plan's semantics in plain Python (experts_plan_reference), which the
Metal plan kernel must equal (tests/test_metal_experts.py on the Mac).
"""

from __future__ import annotations

GEMV, MC, TILE, DENSE = "gemv", "mc", "tile", "dense"
TILE_ENV = "DRINKME_MLX_TILE"
BLOCK = 1024  # the pack's block width: a row of C % BLOCK != 0 ends in a partial block

_ON = ("1", "on", "true", "yes")
_OFF = ("0", "off", "false", "no")


def tile_on(raw: str | None, nax: bool) -> bool:
    """DRINKME_MLX_TILE's value (None: unset) -> whether the tile route is on;
    `nax`: tile_radix.nax_available(). A value that is none of auto / on /
    off is refused by name rather than read as one of them."""
    v = (raw or "auto").strip().lower()
    if v in ("", "auto"):
        return bool(nax)
    if v in _ON:
        return True
    if v in _OFF:
        return False
    raise ValueError(f"{TILE_ENV}={raw!r}: want auto, 1 or 0")


def multi_row(m: int, *, C: int, multi_column: bool, mc_ok: bool, tile_ok: bool, tile: bool) -> str:
    """The kernel for m >= 2 bf16 rows of a fused, biasless RadixLinear (M = 1
    is the GEMV's, decided before this is asked): MC, TILE or DENSE.

      C             the tensor's input width (a partial last block: C % BLOCK)
      multi_column  inside engine_mlx.multi_column() and the (radix, 0, mc,
                    metal) registry row holds
      mc_ok         gemv_radix.mc_supported(res, m)
      tile_ok       tile_radix.tile_supported(res, m) and the (radix, 0,
                    tile, metal) row holds
      tile          the tile route is on (tile_on)"""
    if m < 2:
        raise ValueError(f"route.multi_row: {m} rows; one row is the GEMV's")
    if tile and tile_ok and not (m == 3 and C % BLOCK and mc_ok):
        return TILE
    if multi_column and mc_ok:
        return MC
    if tile and tile_ok and mc_ok:     # 3 rows of a half-block tail, outside multi_column too
        return MC
    return DENSE


# ------------------------------------------------- the MoE experts call ----
#
# Which program metal/experts_radix runs for an experts call over T tokens
# (MX1: the kernels, not wired into the mlx runtime; MX2 wires them).
#
#   T = 1        DECODE: one program per pair (the k routed slots, and the
#                shared one where the records carry it), its expert's rows
#                read once, no plan: gate_up with the activation in its
#                store, then down with the slots' weighted sum in its store.
#                Two launches.
#   T = 2..PLAN  GROUPED: the pairs sorted by expert on the device and cut
#                into chunks of at most EXPERTS_CHUNK (experts_plan_reference
#                is the plan's semantics), then one launch per record over
#                the chunk table, each threadgroup taking the multi-column
#                program for a chunk of at most EXPERTS_GMC_MAX pairs and the
#                tile for a longer one, then the combine.
#
# Chosen on the M6 over Qwen3-30B-A3B's layer 24 with real routes
# (bench/moe_experts_mlx.py --sweep; docs/metal.md, "The MoE experts
# kernels"). EXPERTS_GMC_MAX: the call at B = 2 / 8 / 32 / 64 took 0.69 /
# 1.98 / 4.19 / 5.24 ms at 2, against 0.81 / 2.18 / 4.37 / 5.39 with the tile
# for every chunk (0), 0.72 / 2.01 / 4.19 / 5.23 at 1 and 0.74 / 2.05 / 4.31 /
# 5.37 at 3. DECODE at T = 1: 393 us, the grouped program at one token 395
# (its plan and gather cost about what its fused down saves).
DECODE, GROUPED = "decode", "grouped"
EXPERTS_CHUNK = 32      # the most pairs one chunk holds: the tile's two 16-row NAX ops (tile_radix.TILE_MAX)
EXPERTS_GMC_MAX = 2     # chunks of at most this many pairs take the multi-column program, longer ones the tile
EXPERTS_PLAN_MAX = 4096  # pairs the one-threadgroup plan holds (T * (k + shared))
EXPERTS_SLOTS_MAX = 512  # expert slots (E, + 1 for a shared expert) the plan holds
NONE = 0xFFFFFFFF       # a chunk table entry past the last chunk


def experts_route(T: int) -> str:
    """The experts call's program for T >= 1 tokens: DECODE or GROUPED."""
    if T < 1:
        raise ValueError(f"route.experts_route: {T} tokens")
    return DECODE if T == 1 else GROUPED


def experts_act(model_type: str | None) -> str:
    """The activation an MoE family's experts apply after gate_up: "silu"
    (SwiGLU over [gate; up] rows: the gated families) or "relu2" (relu
    squared over the up rows: codec/experts.NON_GATED_FAMILIES, nemotron_h)."""
    from ..codec.experts import NON_GATED_FAMILIES

    return "relu2" if model_type in NON_GATED_FAMILIES else "silu"


def experts_chunks_bound(T: int, kk: int, slots: int, chunk: int = EXPERTS_CHUNK) -> int:
    """The chunk count's bound for T tokens of kk pairs each over `slots`
    expert slots, chunks of at most `chunk` pairs: the grouped launch's grid
    is this many chunks, those past the last read one word and exit.

    Every chunk holds a pair (<= P = T * kk); an expert holds at most T pairs
    (a token routes to it at most once), so at most ceil(T / chunk) chunks,
    over at most U = min(slots, P) experts; and sum ceil(m_e / chunk) <=
    (P + U * (chunk - 1)) // chunk (radix_ops.grouped_chunks_bound's)."""
    P = T * kk
    U = min(slots, P)
    return max(1, min(P, U * -(-T // chunk), (P + U * (chunk - 1)) // chunk))


def experts_plan_reference(ids, K: int, shared: bool, slots: int, chunk: int = EXPERTS_CHUNK):
    """The grouped plan's semantics in plain Python (the Metal plan kernel,
    experts_radix.plan, must equal it): `ids` T rows of K expert ids (each
    token's routed slots in slot order). Pair p = t * kk + s, kk = K +
    shared, s = K the shared expert's slot (expert slots - 1).

    -> (order, tok, chunks): the pairs sorted by expert, ascending, and by
    pair index within an expert (so the sort is stable, whatever sort runs
    it); each sorted position's token (order // kk); and the chunk table,
    (expert, first sorted position, pairs) per chunk, an expert's run cut
    every `chunk` pairs from its start, experts ascending. The table holds
    experts_chunks_bound entries; those past the last have expert NONE."""
    T = len(ids)
    kk = K + int(bool(shared))
    pe = []
    for t in range(T):
        row = [int(v) for v in ids[t]]
        if len(row) != K:
            raise ValueError(f"route.experts_plan_reference: token {t} has {len(row)} slots, want {K}")
        pe += row + ([slots - 1] if shared else [])
    order = sorted(range(len(pe)), key=lambda p: (pe[p], p))
    chunks, pos = [], 0
    for e in range(slots):
        n = sum(1 for v in pe if v == e)
        for j in range(0, n, chunk):
            chunks.append((e, pos + j, min(chunk, n - j)))
        pos += n
    bound = experts_chunks_bound(T, kk, slots, chunk)
    if len(chunks) > bound:
        raise AssertionError(f"route.experts_plan_reference: {len(chunks)} chunks past the bound {bound}")
    chunks += [(NONE, 0, 0)] * (bound - len(chunks))
    return order, [p // kk for p in order], chunks


# --------------------------- the experts call inside an mlx MoE layer ----
#
# Which route serving/experts_mlx.py's ExpertsMLX takes for a layer's T
# tokens (its module docstring):
#
#   T = 1                     DECODE (experts_route's)
#   2 <= T < the switch       GROUPED (experts_route's), one plan per
#                             experts_token_slab tokens; DRINKME_MLX_EXPERTS_
#                             GROUPED=0 sends these to the transient (MX2's
#                             route before MX3)
#   T >= the switch           TRANSIENT: the records decoded whole to bf16,
#                             mlx-lm's gather_mm over them, the combine
#
# LONG is GROUPED with experts_radix's long program (NAX only, LGPS > 0):
# chunks of up to 256 pairs, those past 32 decoded once for all their pairs;
# and every grouped call plans the prompt whole (plan_wide past
# EXPERTS_PLAN_MAX pairs), so neither route slabs a prompt any more.
#
# The switch is per family, MEASURED (bench/moe_grouped_switch_mlx.py: the
# whole-model prefill with the route on and off, ABAB in one process, best of
# three). qwen3_moe on the M6 over Marco-Nano-Instruct's sip pack (232 experts
# of 384, k = 8), 2026-10-30, two runs: the grouped route's time over the
# transient's 0.24 at T = 32, 0.37 at 512, 0.61 at 1024, 0.80 at 1536, 0.97 /
# 0.96 at 2048, 1.08 at 2304, 1.11 at 2560, 1.22 at 3072. The grouped route
# levels off near 3,700 tok/s from 1024 tokens (a chunk holds at most 32
# pairs, so each expert's rows are decoded about once per 32 of its pairs at
# any T) while the transient's records-decoded-once cost spreads over more
# tokens. Another model or Mac moves it (Qwen3-30B-A3B's 128 larger experts
# were not measured here): re-measure. DRINKME_MLX_EXPERTS_PREFILL_MIN
# overrides it for a run. That table is the tile program's (chunks of 32,
# the route where the long program does not run); the long program's is
# EXPERTS_TRANSIENT_MIN_LONG, measured 2026-11-01 on the same M6 and pack
# (whole-prompt plans, chunks of 256): grouped over transient 0.28 at T =
# 128, 0.36 at 512, 0.44 at 1024, 0.57 at 2048, 0.67 at 3072, 0.74 at 4096,
# 0.89 at 8192, 0.95 at 12288, 0.985 at 16384 — no crossing up to 16384,
# the trend's just above it, so 16384 takes the transient (the last point
# measured, not a crossing; past it unmeasured). The tile program with
# whole-prompt plans (lgps 0, the same run) crossed between 3072 (0.92) and
# 4096 (1.02); the table above keeps its 2304, the slabbed measurement, for
# the Macs without the long program (no NAX), where nothing was measured.
TRANSIENT = "transient"
LONG = "long"
#
# The Qwen3.5 MoE and nemotron_h, measured 2026-11-01 on the same M6 over
# slices of the real checkpoints (two or three layers, the real MoE layers:
# no full model of either fits the M6 beside its BF16 arm), the same bench,
# best of three. The long program over the transient: Qwen3.6-35B-A3B's
# layers 2-3 0.53 at T = 2048, 0.77 at 4096, 0.90 at 8192, 0.952 at 16384;
# Ornith-1.5-35B-A3B's 0.54, 0.77, 0.88, 1.004 — level at 16384, which takes
# the transient (qwen3_moe's rule). NVIDIA-Nemotron-3.5-Lightning-30B-A3B's
# layers 0, 1, 5: 0.92 at 8192, 0.997 at 10240, 0.993 at 12288, 1.007 at
# 14336, 1.023 at 16384 — the transient from 14336. The tile program with
# chunks of 32 (lgps 0, the table below): the transient level with it at
# 4096 on Qwen3.6's slice (22,887 against 22,870 tok/s) and ahead from 6144;
# on Lightning's behind at 4096 (16,871 against 17,559) and ahead at 6144.
# That is the M6's tile program; on a Mac without neural accelerators these
# were not measured.
EXPERTS_TRANSIENT_MIN_LONG = {"qwen3_moe": 16384, "qwen3_5_moe": 16384, "qwen3_5_moe_text": 16384,
                              "nemotron_h": 14336}
EXPERTS_GROUPED_ENV = "DRINKME_MLX_EXPERTS_GROUPED"
EXPERTS_SWITCH_ENV = "DRINKME_MLX_EXPERTS_PREFILL_MIN"
EXPERTS_TRANSIENT_MIN = {"qwen3_moe": 2304, "qwen3_5_moe": 4096, "qwen3_5_moe_text": 4096, "nemotron_h": 6144}


def experts_mlx_route(T: int, grouped: bool, switch: int, long: bool = False) -> str:
    """The experts route for T >= 1 tokens: DECODE, GROUPED (LONG with the
    long program) or TRANSIENT."""
    if T < 1:
        raise ValueError(f"route.experts_mlx_route: {T} tokens")
    if T == 1:
        return DECODE
    if grouped and T < switch:
        return LONG if long else GROUPED
    return TRANSIENT


def experts_token_slab(kk: int) -> int:
    """Tokens one grouped plan takes at kk pairs a token: the plan holds
    EXPERTS_PLAN_MAX pairs, so a longer prompt is planned in slabs of
    this many tokens. A token's rows depend on no other token's values, but
    a slab boundary changes which pairs share a chunk, and so whether a
    pair takes the multi-column or the tile program (experts_radix's
    module docstring: a different sum order, not batch invariant)."""
    if kk < 1:
        raise ValueError(f"route.experts_token_slab: {kk} pairs a token")
    return max(1, EXPERTS_PLAN_MAX // kk)
