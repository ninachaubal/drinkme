"""metal/tile_radix — the radix tile kernel (3..32 rows) — and RadixLinear's
routes through metal/route.py, on toys. Every test dispatches a Metal kernel,
so the module skips on a box without Metal; numpy-only (the toys come from
codec/radix.pack_array, the research encoder). The full gate is
bench/radix_tile_bitpin_mlx.py; this file pins the claims so a regression
shows in a pytest run:

  - the tile over the streams == its raw-bf16 twin bit for bit (the decode's
    claim), every profile, 32- and 1024-weight blocks, ragged and paired
    tails, on each backend this GPU runs;
  - the fp32 sums within the GEMV's float64 bound; the bf16 output RNE of
    them;
  - a row's bits do not depend on M;
  - the grouped (expert) launch == the per-expert launch;
  - RadixLinear: with DRINKME_MLX_TILE=0 every M takes e6ed94f's kernel and
    its bits; with it on 1 and 2 rows are unchanged, 3..32 are the tile's
    (mc at 3 rows of a half-block tail), 33 the dense arm's.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("every test here dispatches a Metal kernel; no Metal on this machine",
                allow_module_level=True)

from drinkme.codec import radix  # noqa: E402
from drinkme.metal import gemv_radix, tile_radix  # noqa: E402
from drinkme.serving import engine_mlx  # noqa: E402
from drinkme.serving.engine_mlx import RadixLinear  # noqa: E402

BACKENDS = [tile_radix.NAX, tile_radix.SG8] if tile_radix.nax_available() else [tile_radix.SG8]


def _bf16_of_f32(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _f32_of_bf16(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def _weights(r, c, seed, outliers=0.01):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((r, c)) * 0.02
    mask = rng.random((r, c)) < outliers
    w[mask] *= rng.choice([1e-6, 1e-3, 30.0, 4000.0], size=int(mask.sum()))
    return _bf16_of_f32(w)


def _pack(bits, profile="sip", block=1024):
    rpk = radix.pack_array(bits, compression_profile=profile, block_size=block)
    assert not rpk.raw, "the toy must ride the compressed streams"
    return {"rx_palette": rpk.palette, "rx_offsets": rpk.offsets.astype(np.uint32),
            "rx_data": rpk.data.astype(np.uint32), "R": bits.shape[0], "C": bits.shape[1],
            "codec": "radix", "profile": profile, "widths": list(rpk.widths), "block_size": block,
            "layout": 0, "format_version": 1}


def _x(m, c, seed):
    return mx.array(_bf16_of_f32(np.random.default_rng(seed).standard_normal((m, c)).astype(np.float32))).view(mx.bfloat16)


def _bits(y):
    mx.eval(y)
    return np.array(y.view(mx.uint16))


@pytest.mark.parametrize("profile", ["sip", "balanced", "gulp"])
@pytest.mark.parametrize("block", [32, 1024])
@pytest.mark.parametrize("shape", [(37, 2112), (40, 2560), (24, 768)])   # 64-, 512- and 768-lane tails
def test_the_tile_is_its_twin_bit_for_bit_and_within_the_bound(profile, block, shape):
    bits = _weights(*shape, seed=sum(shape))
    res = gemv_radix.resident(_pack(bits, profile, block))
    twin = tile_radix.raw_resident(bits)
    W64 = _f32_of_bf16(bits).astype(np.float64)
    for mma in BACKENDS:
        for m in (3, 8, 16, 17, 32):
            x = _x(m, shape[1], seed=m)
            got = _bits(tile_radix.matmul(res, x, m, (m, shape[0]), mma=mma))
            assert np.array_equal(got, _bits(tile_radix.matmul(twin, x, m, (m, shape[0]), mma=mma))), (mma, m)
            y32 = tile_radix.matmul(res, x, m, (m, shape[0]), mma=mma, out32=True)
            mx.eval(y32)
            y32 = np.array(y32)
            x64 = _f32_of_bf16(np.array(x.view(mx.uint16))).astype(np.float64)
            bound = 2e-6 * (np.abs(x64) @ np.abs(W64).T) + 1e-7
            assert np.all(np.abs(y32 - x64 @ W64.T) <= bound), (mma, m)
            assert np.array_equal(_bf16_of_f32(y32), got), (mma, m)


@pytest.mark.parametrize("mma", BACKENDS)
def test_a_rows_bits_do_not_depend_on_m(mma):
    bits = _weights(48, 4096, seed=3)
    res = gemv_radix.resident(_pack(bits))
    x = _x(32, 4096, seed=4)
    full = _bits(tile_radix.matmul(res, x, 32, (32, 48), mma=mma))
    for m in (3, 7, 16, 17, 31):
        assert np.array_equal(_bits(tile_radix.matmul(res, x[:m], m, (m, 48), mma=mma)), full[:m]), m


@pytest.mark.parametrize("mma", BACKENDS)
def test_the_grouped_launch_is_the_per_expert_launch(mma):
    E, R, C = 5, 40, 2048
    experts = [_weights(R, C, seed=10 + e) for e in range(E)]
    packs = [_pack(b) for b in experts]
    g = tile_radix.grouped_resident(packs)
    gt = tile_radix.grouped_raw_resident(np.stack(experts))
    ms = [3, 1, 8, 4, 5]
    rows = sum(ms)
    items, r0 = [], 0
    for e, m in enumerate(ms):
        items += [e, r0, m]
        r0 += m
    x = _x(rows, C, seed=20)
    y = _bits(tile_radix.matmul_grouped(g, x, np.array(items, np.uint32), rows, 8, mma=mma))
    assert np.array_equal(y, _bits(tile_radix.matmul_grouped(gt, x, np.array(items, np.uint32), rows, 8, mma=mma)))
    r0 = 0
    for e, m in enumerate(ms):
        if m >= tile_radix.TILE_MIN:   # the same kernel per expert, its rows padded to the launch's
            want = _bits(tile_radix.matmul(gemv_radix.resident(packs[e]), x[r0:r0 + m], m, (m, R), mma=mma))
            assert np.array_equal(y[r0:r0 + m], want), e
        r0 += m


def test_refusals_by_name():
    res = gemv_radix.resident(_pack(_weights(8, 2056, seed=1)))
    with pytest.raises(ValueError, match="not a tile batch"):
        tile_radix.matmul(res, _x(3, 2056, 0), 3, (3, 8))       # C not a multiple of 32
    res = gemv_radix.resident(_pack(_weights(8, 2048, seed=1)))
    with pytest.raises(ValueError, match="not a tile batch"):
        tile_radix.matmul(res, _x(2, 2048, 0), 2, (2, 8))
    with pytest.raises(ValueError, match="not a tile batch"):
        tile_radix.matmul(res, _x(33, 2048, 0), 33, (33, 8))
    with pytest.raises(ValueError, match="bf16 rows"):
        tile_radix.matmul(res, _x(3, 2048, 0).astype(mx.float32), 3, (3, 8))


def _old_route(lin, x, multi_column):
    """e6ed94f's RadixLinear on a fused, biasless bf16 input, kernel by kernel."""
    m = x.size // lin.C
    shape = (*x.shape[:-1], lin.R)
    if m == 1:
        return gemv_radix.gemv_radix_step(lin._res, x, shape)
    if multi_column and gemv_radix.mc_supported(lin._res, m):
        return gemv_radix.gemv_radix_mc(lin._res, x, m, shape)
    return (x.reshape(-1, lin.C) @ lin.weight_bf16().T).reshape(shape)


@pytest.mark.parametrize("C", [4096, 2560])
def test_tile_off_is_e6ed94f_and_on_keeps_one_and_two_rows(C, monkeypatch):
    bits = _weights(48, C, seed=C)
    monkeypatch.setenv("DRINKME_MLX_TILE", "0")
    off = RadixLinear(_pack(bits), path="fused", name="toy")
    monkeypatch.setenv("DRINKME_MLX_TILE", "1")
    on = RadixLinear(_pack(bits), path="fused", name="toy")
    assert not off._tile and on._tile
    for m in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33):
        x = _x(m, C, seed=m).reshape(1, m, C)
        for mcol in (False, True):
            if mcol:
                with engine_mlx.multi_column():
                    y_off, y_on = off(x), on(x)
            else:
                y_off, y_on = off(x), on(x)
            assert np.array_equal(_bits(y_off), _bits(_old_route(off, x, mcol))), (m, mcol)
            if m <= 2 or m > tile_radix.TILE_MAX:
                assert np.array_equal(_bits(y_on), _bits(y_off)), (m, mcol)
            elif m == 3 and C % 1024:
                assert np.array_equal(_bits(y_on), _bits(gemv_radix.gemv_radix_mc(on._res, x, 3, (1, 3, 48)))), mcol
            else:
                assert np.array_equal(_bits(y_on), _bits(tile_radix.matmul(on._res, x, m, (1, m, 48)))), (m, mcol)


def test_a_biased_linear_never_takes_the_tile(monkeypatch):
    monkeypatch.setenv("DRINKME_MLX_TILE", "1")
    bits = _weights(48, 2048, seed=9)
    bias = mx.array(_bf16_of_f32(np.linspace(-0.1, 0.1, 48, dtype=np.float32))).view(mx.bfloat16)
    lin = RadixLinear(_pack(bits), bias, path="fused", name="toy")
    x = _x(5, 2048, seed=1)
    want = engine_mlx.biased_matmul(x, lin.weight_bf16(), bias)
    assert np.array_equal(_bits(lin(x)), _bits(want))


def test_the_switch_refuses_a_value_it_does_not_know(monkeypatch):
    monkeypatch.setenv("DRINKME_MLX_TILE", "maybe")
    with pytest.raises(ValueError, match="DRINKME_MLX_TILE"):
        RadixLinear(_pack(_weights(8, 2048, seed=2)), path="fused", name="toy")
