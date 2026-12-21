"""metal/route.py — which kernel a fused RadixLinear runs for M rows on the
mlx runtime — as a table, on the CPU (the module imports no mlx; the kernels
it names are gated on the Mac: bench/radix_bitpin_mlx.py,
bench/radix_tile_bitpin_mlx.py, tests/test_metal_tile.py).

The regression half: with the tile route off every M takes exactly the
kernel e6ed94f's RadixLinear took (the multi-column GEMV inside
multi_column() when it serves the shape, else the dense arm), and with it on
one and two rows still do.

The experts half: the MoE experts call's program by T, a family's
activation, the grouped plan's chunk bound and its reference semantics
(tests/test_metal_experts.py holds the Metal plan to them).
"""

import itertools

import numpy as np

import pytest

from drinkme.codec import radix_pack, registry
from drinkme.metal import route

MC_MAX = 8      # gemv_radix.MC_MAX (gemv_radix imports mlx; the CPU suite has none)
TILE_MAX = 32   # tile_radix.TILE_MAX, likewise


def _mc_ok(m, C):
    """gemv_radix.mc_supported's rule."""
    return 2 <= m <= MC_MAX and C % 8 == 0 and C >= 8


def _tile_ok(m, C):
    """tile_radix.tile_supported's rule."""
    return 3 <= m <= TILE_MAX and C % 32 == 0 and C >= 8


def _route(m, C, multi_column, tile):
    return route.multi_row(m, C=C, multi_column=multi_column, mc_ok=_mc_ok(m, C), tile_ok=_tile_ok(m, C),
                           tile=tile)


def test_off_is_e6ed94f_for_every_input():
    """The old rule, verbatim: mc iff inside multi_column() and the shape is
    a multi-column batch, else the dense arm — whatever the tile predicates."""
    for m, mcol, mc_ok, tile_ok, C in itertools.product(range(2, 41), (False, True), (False, True),
                                                        (False, True), (2560, 4096, 768, 2504)):
        got = route.multi_row(m, C=C, multi_column=mcol, mc_ok=mc_ok, tile_ok=tile_ok, tile=False)
        assert got == (route.MC if mcol and mc_ok else route.DENSE), (m, mcol, mc_ok, tile_ok, C)


def test_two_rows_never_take_the_tile():
    for C, mcol in itertools.product((2560, 4096, 12288, 768), (False, True)):
        assert _route(2, C, mcol, True) == _route(2, C, mcol, False)


@pytest.mark.parametrize("C", [4096, 12288, 2048])   # whole 1024-weight blocks (the 8B, the 9B, an expert)
def test_on_whole_blocks_take_the_tile_from_three_rows_to_32(C):
    for mcol in (False, True):
        assert _route(2, C, mcol, True) == (route.MC if mcol else route.DENSE)
        for m in range(3, TILE_MAX + 1):
            assert _route(m, C, mcol, True) == route.TILE, (C, m, mcol)
        assert _route(TILE_MAX + 1, C, mcol, True) == route.DENSE


@pytest.mark.parametrize("C", [2560, 9728, 768])     # rows ending in a partial block (Qwen3-4B; an expert's down)
def test_on_a_half_block_tail_takes_mc_at_three_rows_in_or_out_of_multi_column(C):
    for mcol in (False, True):
        assert _route(3, C, mcol, True) == route.MC
        for m in range(4, TILE_MAX + 1):
            assert _route(m, C, mcol, True) == route.TILE, (C, m, mcol)


def test_on_a_shape_the_tile_does_not_serve_keeps_the_old_route():
    C = 2504   # a multiple of 8, not of 32: mc serves it, the tile does not
    for m, mcol in itertools.product(range(2, 41), (False, True)):
        assert _route(m, C, mcol, True) == _route(m, C, mcol, False)


def test_one_row_is_the_gemvs_not_this_tables():
    with pytest.raises(ValueError, match="GEMV"):
        route.multi_row(1, C=4096, multi_column=False, mc_ok=False, tile_ok=False, tile=True)


@pytest.mark.parametrize("raw,nax,want", [(None, True, True), (None, False, False), ("auto", True, True),
                                          ("", False, False), ("1", False, True), ("on", False, True),
                                          ("0", True, False), ("off", True, False), (" OFF ", True, False)])
def test_the_switch(raw, nax, want):
    assert route.tile_on(raw, nax) is want


def test_the_switch_refuses_a_value_it_does_not_know():
    with pytest.raises(ValueError, match="DRINKME_MLX_TILE"):
        route.tile_on("maybe", True)


def test_the_block_is_the_packs():
    assert route.BLOCK == radix_pack.RADIX_BLOCK


def test_the_tile_row_is_metal_and_radix_only():
    for f, layout in registry.FORMATS:
        for k in registry.KERNELS:
            assert registry.supported(f, layout, registry.TILE, k) == (f == registry.RADIX and k == registry.METAL)


# ------------------------------------------------- the MoE experts call ----

def test_experts_route_by_tokens():
    assert route.experts_route(1) == route.DECODE
    assert all(route.experts_route(t) == route.GROUPED for t in (2, 3, 8, 64, 4096))
    with pytest.raises(ValueError):
        route.experts_route(0)


def test_experts_act_by_family():
    assert route.experts_act("nemotron_h") == "relu2"
    for fam in ("qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", None):
        assert route.experts_act(fam) == "silu"


def _draw(rng, T, K, E, skew):
    p = np.exp(skew * rng.standard_normal(E))
    p /= p.sum()
    return [list(rng.choice(E, K, replace=False, p=p)) for _ in range(T)]


def test_experts_chunks_bound_holds_and_the_plan_reference_sorts_stably():
    """Over skewed and uniform routes at real MoE models' shapes (K 6 / 8,
    128 or 256 experts, the shared slot): the plan's chunk count never
    passes the bound; the order is the pairs sorted by expert, pair index
    within it; every chunk is one expert's, at most CHUNK pairs, cut from
    its run's start; the table pads to the bound with NONE."""
    rng = np.random.default_rng(1027)
    for T, K, E, shared, skew in itertools.product((1, 2, 3, 8, 33, 64), (6, 8), (128, 256), (False, True),
                                                   (0.0, 2.0)):
        ids = _draw(rng, T, K, E, skew)
        slots = E + int(shared)
        order, tok, chunks = route.experts_plan_reference(ids, K, shared, slots)
        kk = K + int(shared)
        pe = [v for row in ids for v in row + ([slots - 1] if shared else [])]
        assert order == sorted(range(T * kk), key=lambda p: (pe[p], p))
        assert tok == [p // kk for p in order]
        assert len(chunks) == route.experts_chunks_bound(T, kk, slots)
        live = [c for c in chunks if c[0] != route.NONE]
        assert chunks[len(live):] == [(route.NONE, 0, 0)] * (len(chunks) - len(live))
        assert sum(m for _, _, m in live) == T * kk
        for e, p0, m in live:
            assert 1 <= m <= route.EXPERTS_CHUNK
            assert all(pe[order[p]] == e for p in range(p0, p0 + m))
            first = min(i for i, p in enumerate(order) if pe[p] == e)
            assert (p0 - first) % route.EXPERTS_CHUNK == 0


def test_experts_chunks_bound_is_tight_where_it_can_be():
    """One expert taking every token (the shared slot) at T = 64 is two
    chunks; T distinct experts at one pair each is T chunks."""
    assert route.experts_chunks_bound(64, 1, 1) == 2
    assert route.experts_chunks_bound(64, 1, 64) == 64
    assert route.experts_chunks_bound(1, 8, 128) == 8
    order, tok, chunks = route.experts_plan_reference([[0]] * 64, 1, False, 1)
    assert chunks == [(0, 0, 32), (0, 32, 32)]


# ------------------------------------ the experts call in an mlx MoE layer ----

def test_experts_mlx_route_by_tokens_switch_and_flag():
    """T = 1 decodes; 2 <= T < the switch is grouped when the route is on;
    the switch and up, and every T >= 2 with the route off, is the transient."""
    assert route.experts_mlx_route(1, True, 4096) == route.DECODE
    assert route.experts_mlx_route(1, False, 0) == route.DECODE
    assert all(route.experts_mlx_route(t, True, 4096) == route.GROUPED for t in (2, 3, 512, 4095))
    assert all(route.experts_mlx_route(t, True, 4096) == route.TRANSIENT for t in (4096, 8192))
    assert all(route.experts_mlx_route(t, False, 4096) == route.TRANSIENT for t in (2, 512, 8192))
    # the long program: the same switch rule, its own name; never with the route off, never at T = 1
    assert all(route.experts_mlx_route(t, True, 16384, True) == route.LONG for t in (2, 512, 16383))
    assert route.experts_mlx_route(16384, True, 16384, True) == route.TRANSIENT
    assert route.experts_mlx_route(1, True, 16384, True) == route.DECODE
    assert route.experts_mlx_route(8, False, 16384, True) == route.TRANSIENT
    with pytest.raises(ValueError):
        route.experts_mlx_route(0, True, 4096)


def test_every_mlx_moe_family_has_a_measured_switch():
    from drinkme import runtimes

    # serving/experts_mlx.MLX_MOE_FAMILIES (that module imports mlx)
    moe = {"qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", "nemotron_h"}
    assert moe <= set(runtimes.MLX_SUPPORTED_MODEL_TYPES)
    for table in (route.EXPERTS_TRANSIENT_MIN, route.EXPERTS_TRANSIENT_MIN_LONG):
        assert set(table) == moe
        assert all(isinstance(v, int) and v >= 2 for v in table.values())


def test_experts_token_slab_fits_the_plan():
    """A slab's pairs fit the one-threadgroup plan, and the slab is the
    most tokens that do (qwen3_moe's k = 8: 512 tokens)."""
    for kk in (1, 6, 8, 9, 64, route.EXPERTS_PLAN_MAX, route.EXPERTS_PLAN_MAX + 1):
        s = route.experts_token_slab(kk)
        assert s >= 1
        assert s * kk <= route.EXPERTS_PLAN_MAX or s == 1
        assert (s + 1) * kk > route.EXPERTS_PLAN_MAX
    assert route.experts_token_slab(8) == 512
    with pytest.raises(ValueError):
        route.experts_token_slab(0)
