"""metal/router on NaN rows: no selection leaves an expert id out of bounds.

A NaN compares false with everything, so a softmax row made all NaN by one
NaN or infinite logit, or a sigmoid row of NaN choices, used to leave the
kernels' selection at no expert (an id of 0xFFFFFFFF or past E), which the
expert kernels then read out of bounds. Both selections now rank a NaN
below every number and above a taken expert, the lower id first, as the
numpy references' stable argsort does (router's module docstring, NaN).

The reference half runs everywhere (mlx is a stub without Metal; the
drinkme.metal modules imported under it are dropped afterwards). The
kernel half needs Metal: each kernel against its reference on the same
rows, and the finite rows of the call unchanged.
"""

import sys
from unittest import mock

import numpy as np
import pytest


def _real_metal() -> bool:
    try:
        import mlx.core as mx
    except ImportError:
        return False
    if getattr(mx, "TEST_HOST_STANDIN", False):
        return False
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001 — an mlx without a Metal backend
        return False


@pytest.fixture
def router(monkeypatch):
    real = _real_metal()
    if not real:
        fake = mock.MagicMock(name="mlx")
        fake.core.array = type("array", (), {})  # reference()'s isinstance check
        monkeypatch.setitem(sys.modules, "mlx", fake)
        monkeypatch.setitem(sys.modules, "mlx.core", fake.core)
    before = set(sys.modules)
    from drinkme.metal import router

    yield router, real
    if not real:
        import drinkme.metal as pkg

        for name in set(sys.modules) - before:
            if name.startswith("drinkme.metal."):
                sys.modules.pop(name, None)
                if getattr(pkg, name.rsplit(".", 1)[1], None) is not None:
                    delattr(pkg, name.rsplit(".", 1)[1])


def _bf16(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _softmax_rows(E, seed=0):
    rng = np.random.default_rng(seed)
    lg = rng.standard_normal((6, E)).astype(np.float32)
    lg[1, 5] = np.nan
    lg[2, E - 1] = np.inf
    lg[3, :] = -np.inf
    lg[4, :] = np.nan
    return _bf16(lg)


def _sigmoid_rows(E, seed=0):
    rng = np.random.default_rng(seed)
    lg = rng.standard_normal((5, E)).astype(np.float32)
    lg[1, :] = np.nan                    # every choice NaN
    lg[2, : E - 2] = np.nan              # two finite choices, then NaN ones
    lg[3, 3] = np.nan                    # one NaN among finite choices
    bias = (rng.standard_normal(E) * 0.01).astype(np.float32)
    return lg, bias


@pytest.mark.parametrize("E,k,norm", [(128, 8, True), (60, 4, False), (8, 8, True)])
def test_the_softmax_reference_picks_the_first_k_on_a_nan_row(router, E, k, norm):
    router, _ = router
    ids, wts = router.reference(_softmax_rows(E), k, norm)
    bad = [1, 2, 3, 4]
    assert (ids < E).all()
    assert (ids[bad] == np.arange(k)).all()
    assert ((wts[bad] & 0x7FFF) > 0x7F80).all()  # bf16 NaN patterns
    assert ((wts[[0, 5]] & 0x7FFF) <= 0x7F80).all()


def test_the_sigmoid_reference_ranks_nan_choices_last(router):
    router, _ = router
    E, k = 16, 4
    lg, bias = _sigmoid_rows(E)
    ids, wts = router.sigmoid_reference(lg, bias, k, True, 2.5)
    assert (ids < E).all()
    assert ids[1].tolist() == [0, 1, 2, 3]
    assert set(ids[2, :2].tolist()) == {E - 2, E - 1} and ids[2, 2:].tolist() == [0, 1]
    assert 3 not in ids[3].tolist()


@pytest.mark.parametrize("E,k,norm", [(128, 8, True), (60, 4, False), (300, 8, True)])
def test_the_softmax_kernel_is_its_reference_on_nan_rows(router, E, k, norm):
    router, real = router
    if not real:
        pytest.skip("the kernel needs Metal")
    import mlx.core as mx

    bits = _softmax_rows(E)
    want_ids, want_w = router.reference(bits, k, norm)
    ids, wts = router.topk(mx.array(bits).view(mx.bfloat16), k, norm)
    ids, wts = np.array(ids), np.array(wts.view(mx.uint16))
    assert (ids < E).all()
    assert np.array_equal(ids, want_ids)
    nan = (want_w & 0x7FFF) > 0x7F80
    assert np.array_equal((wts & 0x7FFF) > 0x7F80, nan)
    assert np.array_equal(wts[~nan], want_w[~nan])


def test_the_sigmoid_kernel_is_its_reference_on_nan_rows(router):
    router, real = router
    if not real:
        pytest.skip("the kernel needs Metal")
    import mlx.core as mx

    E, k = 16, 4
    lg, bias = _sigmoid_rows(E)
    want_ids, want_w = router.sigmoid_reference(lg, bias, k, True, 2.5)
    ids, wts = router.sigmoid_topk(mx.array(lg), mx.array(bias), k, True, 2.5)
    ids, wts = np.array(ids), np.array(wts)
    assert (ids < E).all()
    assert np.array_equal(ids, want_ids)
    fin = np.isfinite(want_w)
    assert np.array_equal(np.isfinite(wts), fin)
    np.testing.assert_allclose(wts[fin], want_w[fin], rtol=1e-6)
