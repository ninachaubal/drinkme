"""metal/tile_radix.mma_kind() asks the device once per process.

nax_available() reads mx.device_info() and the macOS version (~20 us a call
on the M6), and tile_radix.matmul and matmul_grouped ask for the backend on
every call that does not name one: every packed Linear in a 3..32-row verify.
These tests count nax_available() calls through mma_kind(), matmul and
matmul_grouped, with the kernels replaced by a recorder, so no Metal kernel
runs. Without a Metal device, mlx is a stub here and the drinkme.metal
modules imported under it are dropped afterwards.
"""

import sys
import types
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
def metal(monkeypatch):
    """(tile_radix, experts_radix), over the real mlx on a Mac with Metal,
    else over a MagicMock mlx."""
    real = _real_metal()
    if not real:
        fake = mock.MagicMock(name="mlx")
        monkeypatch.setitem(sys.modules, "mlx", fake)
        monkeypatch.setitem(sys.modules, "mlx.core", fake.core)
    before = set(sys.modules)
    from drinkme.metal import experts_radix, tile_radix

    monkeypatch.setattr(tile_radix, "_MMA", [], raising=False)
    yield tile_radix, experts_radix
    if not real:
        import drinkme.metal as pkg

        for name in set(sys.modules) - before:
            if name.startswith("drinkme.metal."):
                sys.modules.pop(name, None)
                if getattr(pkg, name.rsplit(".", 1)[1], None) is not None:
                    delattr(pkg, name.rsplit(".", 1)[1])


def _counting(monkeypatch, tile_radix, nax: bool) -> list:
    calls = []
    monkeypatch.setattr(tile_radix, "nax_available", lambda: calls.append(1) or nax)
    return calls


def _recording_kernels(monkeypatch, tile_radix) -> list:
    used = []

    def kernel(kind):
        return lambda **kw: used.append(kind) or [f"y-{kind}"]

    monkeypatch.setattr(tile_radix, "_kernels", {tile_radix.NAX: kernel(tile_radix.NAX),
                                                 tile_radix.SG8: kernel(tile_radix.SG8)})
    return used


def _res(tile_radix, R=16, C=1024):
    return {"R": R, "C": C, "B": 1024, "NB": 1, "NT": 2, "widths": (3, 8), "TPB": 32,
            "data": "data", "offsets": "offsets", "palette": "palette", "params": "params",
            "codec": "radix"}


@pytest.mark.parametrize("nax", [True, False])
def test_mma_kind_asks_the_device_once(metal, monkeypatch, nax):
    tile_radix, experts_radix = metal
    calls = _counting(monkeypatch, tile_radix, nax)
    want = tile_radix.NAX if nax else tile_radix.SG8
    assert [tile_radix.mma_kind() for _ in range(5)] == [want] * 5
    assert experts_radix._mma() == want
    assert len(calls) == 1


def test_matmul_without_a_backend_asks_the_device_once(metal, monkeypatch):
    tile_radix, _ = metal
    calls = _counting(monkeypatch, tile_radix, True)
    used = _recording_kernels(monkeypatch, tile_radix)
    res = _res(tile_radix)
    for m in (3, 4, 16, 32):
        x = types.SimpleNamespace(dtype=tile_radix.mx.bfloat16, size=m * res["C"])
        assert tile_radix.matmul(res, x, m, (m, res["R"])) == f"y-{tile_radix.NAX}"
    assert used == [tile_radix.NAX] * 4
    assert len(calls) == 1


def test_matmul_grouped_without_a_backend_asks_the_device_once(metal, monkeypatch):
    tile_radix, _ = metal
    calls = _counting(monkeypatch, tile_radix, False)
    used = _recording_kernels(monkeypatch, tile_radix)
    g = dict(_res(tile_radix), E=2, DIR=17, PW=8)
    items = np.array([0, 0, 3, 1, 3, 2], dtype=np.uint32)
    for _ in range(3):
        assert tile_radix.matmul_grouped(g, "x", items, 5, 4) == f"y-{tile_radix.SG8}"
    assert used == [tile_radix.SG8] * 3
    assert len(calls) == 1


def test_a_named_backend_does_not_ask(metal, monkeypatch):
    tile_radix, _ = metal
    calls = _counting(monkeypatch, tile_radix, True)
    _recording_kernels(monkeypatch, tile_radix)
    res = _res(tile_radix)
    x = types.SimpleNamespace(dtype=tile_radix.mx.bfloat16, size=4 * res["C"])
    assert tile_radix.matmul(res, x, 4, (4, res["R"]), mma=tile_radix.SG8) == f"y-{tile_radix.SG8}"
    assert calls == []
