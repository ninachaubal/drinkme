#!/usr/bin/env python3
"""THE RADIX TILE GATE ON METAL: metal/tile_radix (Y = X @ W.T for 3..32
rows, the weights decoded once into threadgroup memory and multiplied on the
matrix units) against its raw-bf16 twin and the float64 oracle. Needs Metal.

    PYTHONPATH=src python bench/radix_tile_bitpin_mlx.py [--json out.json]
    PYTHONPATH=src python bench/radix_tile_bitpin_mlx.py --pack <pack dir> [--max-tensors N]
    PYTHONPATH=src python bench/radix_tile_bitpin_mlx.py --selftest

Claims, for each backend this GPU runs (NAX where tile_radix.nax_available(),
SG8 always) and every M in 3..TILE_MAX unless --ms narrows it:

  bits      all 65,536 bf16 patterns (a [512, 512] tensor on a zero background, sip / balanced /
            gulp, 32- and 1024-weight blocks): the tile kernel over the
            streams == the TWIN (the same launch over the raw bits), bit for
            bit, at M = 3, 8, 16, 17, 32; and on the finite rows a one-hot x
            reads every weight back exactly (fp32 out = the source value).
  math      finite ragged and production shapes (C a multiple of 32), both
            exponent spreads, every profile: tile == twin bitwise at every M;
            the fp32 sums within the GEMV's float64 bound (2e-6 * |x|.|W| +
            1e-7, bench/radix_bitpin_mlx.py's); the bf16 output == RNE(the
            fp32 sum) bitwise; a second dispatch the same bits; and BATCH
            INVARIANCE inside the kernel: row j's output the same bits at
            every M that holds it.
  real      (--pack) the pack's radix tensors: the tile kernel at M = 3, 8,
            16, 32 == the twin over metal/twin_radix's decode (a decoder that
            shares no code with the kernel) bitwise, and within the bound.
  invariance (always) the tile's bits against the M=1 GEMV's on the same
            rows: the share of outputs that differ and the largest
            difference in bf16 ulps, recorded (the tile sums in another
            order; pack bits are the codec's claim, serving's is agreement).

--selftest flips one decoded bit and must print FAIL and exit 1. The verdict
line is authoritative; the exit code is printed beside it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, "src")
import mlx.core as mx  # noqa: E402

from drinkme.codec import radix, radix_pack as rp  # noqa: E402
from drinkme.codec.pack import FORMAT_VERSION  # noqa: E402
from drinkme.metal import gemv_radix, tile_radix, twin_radix  # noqa: E402

PROFILES = ("sip", "balanced", "gulp")
SHAPES = ((7, 32), (3, 1056), (129, 288), (17, 3104), (40, 2560), (1024, 4096), (256, 12288),
          (4096, 1024), (1536, 2048), (2048, 768))
BITS_MS = (3, 8, 16, 17, 32)
REAL_MS = (3, 8, 16, 32)


def _finite_bits(rng, shape, spread=False):
    """bench/radix_bitpin_mlx.py's: finite bf16 bits with a realistic (or
    wide, `spread`) exponent distribution."""
    R, C = shape
    if spread:
        k = np.arange(40)
        pk = 0.75 ** k
        exps = rng.choice(100 + k, size=(R, C), p=pk / pk.sum())
    else:
        exps = rng.choice(np.arange(113, 122), size=(R, C),
                          p=np.array([.002, .003, .005, .01, .025, .055, .1, .3, .5]))
    bits = (exps.astype(np.uint16) << 7) | rng.integers(0, 128, (R, C), dtype=np.uint16)
    bits |= rng.integers(0, 2, (R, C), dtype=np.uint16) << 15
    return bits


def _bf16_of_f32(f: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _f32_of_bf16(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def _dict_from_radixpack(rpk, profile: str) -> dict:
    stored = rpk.palette.nbytes + rpk.offsets.nbytes + rpk.data.nbytes
    return {"rx_palette": rpk.palette, "rx_offsets": rpk.offsets.astype(np.uint32),
            "rx_data": rpk.data.astype(np.uint32), "R": rpk.shape[0], "C": rpk.shape[1],
            "bpw": 8.0 * stored / (rpk.shape[0] * rpk.shape[1]), "codec": "radix",
            "profile": profile, "widths": list(rpk.widths), "block_size": rpk.block_size,
            "layout": 0, "format_version": FORMAT_VERSION}


def _x(rng, m, C):
    return _bf16_of_f32(rng.standard_normal((m, C)).astype(np.float32))


def _run(res, x16, m, mma, out32=False):
    y = tile_radix.matmul(res, mx.array(x16).view(mx.bfloat16), m, (m, res["R"]), mma=mma, out32=out32)
    mx.eval(y)
    return np.array(y if out32 else y.view(mx.uint16))


def _ulps(a16: np.ndarray, b16: np.ndarray) -> np.ndarray:
    """|a - b| in bf16 ulps of the ordered integer line (sign-magnitude -> two's complement)."""
    def line(u):
        u = u.astype(np.int32)
        return np.where(u & 0x8000, -(u & 0x7FFF), u & 0x7FFF)
    return np.abs(line(a16) - line(b16))


def check_bits(receipt, backends, corrupt: bool) -> int:
    rng = np.random.default_rng(193)
    cases = 0
    # the patterns on a compressible background (radix_bitpin_mlx's construction): rows 0..127 hold
    # them in order, rows 128..511 are zeros, so every pattern rides the compressed streams
    exhaustive = np.zeros((512, 512), np.uint16)
    exhaustive.flat[:65536] = np.arange(65536, dtype=np.uint16)
    finite_rows = [r for r in range(512) if not np.any((exhaustive[r] & 0x7F80) == 0x7F80)]
    for profile in PROFILES:
        for block in (32, 1024):
            rpk = radix.pack_array(exhaustive, compression_profile=profile, block_size=block)
            if rpk.raw:
                raise AssertionError("the all-pattern tensor must ride the compressed streams")
            res = gemv_radix.resident(_dict_from_radixpack(rpk, profile))
            twin = tile_radix.raw_resident(exhaustive)
            for mma in backends:
                for m in BITS_MS:
                    x16 = _x(rng, m, 512)
                    got, want = _run(res, x16, m, mma), _run(twin, x16, m, mma)
                    if corrupt and not cases:
                        got = got.copy()
                        got.flat[0] ^= 1
                    # NaN rows: the same bits either way (the same tile through the same multiply)
                    if not np.array_equal(got, want):
                        raise AssertionError(f"tile != twin on the all-pattern tensor: {profile} B{block} "
                                             f"{mma} M={m}")
                # one-hot read-back: x row j picks column c_j; the fp32 output is W[:, c_j] exactly
                # (+0 and -0 compare equal; a multiply that flushes subnormal inputs is recorded, not failed)
                flushed = 0
                for c0 in range(0, 512, 32):
                    cols = np.arange(c0, c0 + 32)
                    x16 = np.zeros((32, 512), np.uint16)
                    x16[np.arange(32), cols] = 0x3F80
                    y = _run(res, x16, 32, mma, out32=True)[:, finite_rows]
                    w = _f32_of_bf16(exhaustive[finite_rows][:, cols]).T
                    bad = y != w
                    sub = (np.abs(w) < np.float32(2.0 ** -126)) & (y == 0)
                    flushed += int(np.sum(bad & sub))
                    if np.any(bad & ~sub):
                        j, r = np.argwhere(bad & ~sub)[0]
                        raise AssertionError(f"one-hot read-back differs: {profile} B{block} {mma} "
                                             f"col {cols[j]} row {finite_rows[r]}: {y[j, r]!r} != {w[j, r]!r}")
                receipt.setdefault("subnormal_weights_flushed", {})[mma] = flushed
            cases += 1
            receipt["bits"].append({"profile": profile, "block": block, "widths": list(rpk.widths),
                                    "backends": list(backends), "ms": list(BITS_MS)})
            print(f"BITS PASS  {profile:8s} B{block:<5d} 65,536 patterns: tile == twin at M {list(BITS_MS)}, "
                  f"one-hot read-back exact ({len(finite_rows)} finite rows) [{', '.join(backends)}]", flush=True)
    return cases


def _invariance_vs_m1(res, x16, y_tile16) -> dict:
    """The tile's bf16 rows against the M=1 GEMV's on the same rows."""
    rows = [gemv_radix.gemv_radix_step(res, mx.array(x16[j]).view(mx.bfloat16), (res["R"],))
            for j in range(x16.shape[0])]
    mx.eval(*rows)
    g = np.stack([np.array(r.view(mx.uint16)) for r in rows])
    u = _ulps(y_tile16, g)
    return {"differ": float(np.mean(u != 0)), "max_ulps": int(u.max()), "mean_ulps": float(u.mean())}


def check_math(receipt, backends, ms, corrupt: bool) -> int:
    rng = np.random.default_rng(1021)
    cases = 0
    for shape in SHAPES:
        R, C = shape
        for spread in (False, True):
            bits = _finite_bits(rng, shape, spread)
            W64 = _f32_of_bf16(bits).astype(np.float64)
            twin = tile_radix.raw_resident(bits)
            for profile in PROFILES:
                p = rp.pack_array_radix(bits, profile)
                if p is None:
                    receipt["math"].append({"shape": list(shape), "spread": spread, "profile": profile,
                                            "note": "radix would expand: the pack stores the raw fallback"})
                    continue
                res = gemv_radix.resident(p)
                rec = {"shape": list(shape), "spread": spread, "profile": profile, "bpw": round(p["bpw"], 4),
                       "backends": {}}
                xall = _x(rng, max(ms), C)
                x64 = _f32_of_bf16(xall).astype(np.float64)
                oracle = x64 @ W64.T
                bound = 2e-6 * (np.abs(x64) @ np.abs(W64).T) + 1e-7
                for mma in backends:
                    worst, inv = 0.0, None
                    ref_rows = {}
                    for m in ms:
                        x16 = xall[:m]
                        got = _run(res, x16, m, mma)
                        want = _run(twin, x16, m, mma)
                        if corrupt and not cases:
                            got = got.copy()
                            got.flat[0] ^= 1
                        if not np.array_equal(got, want):
                            raise AssertionError(f"tile != twin {shape} {profile} {mma} M={m}")
                        y32 = _run(res, x16, m, mma, out32=True)
                        err = np.abs(y32.astype(np.float64) - oracle[:m]) / bound[:m]
                        if not np.all(err <= 1):
                            raise AssertionError(f"tile exceeds the float64 bound {shape} {profile} {mma} M={m}: "
                                                 f"{err.max():.3f}")
                        worst = max(worst, float(err.max()))
                        if not np.array_equal(_bf16_of_f32(y32), got):
                            raise AssertionError(f"bf16 output != RNE(fp32 sum) {shape} {profile} {mma} M={m}")
                        if not np.array_equal(_run(res, x16, m, mma), got):
                            raise AssertionError(f"tile is not deterministic {shape} {profile} {mma} M={m}")
                        for j in range(m):   # batch invariance inside the kernel
                            if j in ref_rows and not np.array_equal(ref_rows[j], got[j]):
                                raise AssertionError(f"row {j} differs between batch sizes {shape} {profile} "
                                                     f"{mma} M={m}")
                            ref_rows.setdefault(j, got[j])
                        if m == max(ms):
                            inv = _invariance_vs_m1(res, x16, got)
                    rec["backends"][mma] = {"ms": list(ms), "tile_equals_twin": True, "max_err_over_bound": round(worst, 4),
                                            "rne_of_fp32": True, "deterministic": True, "rows_same_at_every_m": True,
                                            "vs_m1_gemv": inv}
                cases += 1
                receipt["math"].append(rec)
                print(f"MATH PASS  {str(shape):14s} spread={spread!s:5s} {profile:8s} bpw {p['bpw']:.3f}  " +
                      "  ".join(f"{k}: err/bound {v['max_err_over_bound']:.3f}, vs M=1 differ "
                                f"{100 * v['vs_m1_gemv']['differ']:.3f}% max {v['vs_m1_gemv']['max_ulps']} ulp"
                                for k, v in rec["backends"].items()), flush=True)
    return cases


def check_pack(receipt, pack_dir: str, backends, max_tensors: int, corrupt: bool) -> int:
    from drinkme.codec.pack import iter_pack_dir

    rng = np.random.default_rng(907)
    cases = 0
    for name, p in iter_pack_dir(pack_dir):
        if not rp.is_radix_pack(p):
            continue
        res = gemv_radix.resident(p)
        if not tile_radix.tile_supported(res, 3):
            receipt["real"].append({"tensor": name, "shape": [res["R"], res["C"]], "note": "not a tile shape"})
            continue
        bits = twin_radix.decode(p, name)
        twin = tile_radix.raw_resident(bits)
        W = np.array(bits)
        W64 = _f32_of_bf16(W).astype(np.float64)
        rec = {"tensor": name, "shape": [res["R"], res["C"]], "backends": {}}
        for mma in backends:
            worst = 0.0
            for m in REAL_MS:
                x16 = _x(rng, m, res["C"])
                got, want = _run(res, x16, m, mma), _run(twin, x16, m, mma)
                if corrupt and not cases:
                    got = got.copy()
                    got.flat[0] ^= 1
                if not np.array_equal(got, want):
                    raise AssertionError(f"{name}: tile != twin ({mma}, M={m})")
                x64 = _f32_of_bf16(x16).astype(np.float64)
                y32 = _run(res, x16, m, mma, out32=True)
                err = np.abs(y32.astype(np.float64) - x64 @ W64.T) / (2e-6 * (np.abs(x64) @ np.abs(W64).T) + 1e-7)
                if not np.all(err <= 1):
                    raise AssertionError(f"{name}: tile exceeds the float64 bound ({mma}, M={m}): {err.max():.3f}")
                worst = max(worst, float(err.max()))
            rec["backends"][mma] = {"ms": list(REAL_MS), "tile_equals_twin": True, "max_err_over_bound": round(worst, 4)}
        receipt["real"].append(rec)
        cases += 1
        print(f"REAL PASS  {name:52s} {res['R']:6d}x{res['C']:<6d} " +
              "  ".join(f"{k}: err/bound {v['max_err_over_bound']:.3f}" for k, v in rec["backends"].items()), flush=True)
        del res, bits, twin, W, W64
        if max_tensors and cases >= max_tensors:
            break
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None)
    ap.add_argument("--pack", default=None, help="also check a real pack's radix tensors")
    ap.add_argument("--max-tensors", type=int, default=0)
    ap.add_argument("--ms", default=None, help="comma list of M for the math check (default 3..TILE_MAX)")
    ap.add_argument("--backends", default=None, help="comma list (default: every backend this GPU runs)")
    ap.add_argument("--skip-bits", action="store_true")
    ap.add_argument("--skip-math", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="flip one bit; the gate must FAIL")
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("RADIX_TILE_BITPIN FAIL: no Metal (exit 2)")
        return 2
    backends = a.backends.split(",") if a.backends else (
        [tile_radix.NAX, tile_radix.SG8] if tile_radix.nax_available() else [tile_radix.SG8])
    ms = [int(v) for v in a.ms.split(",")] if a.ms else list(range(tile_radix.TILE_MIN, tile_radix.TILE_MAX + 1))
    dev = mx.device_info()
    receipt = {"device": dev.get("device_name"), "architecture": dev.get("architecture"), "mlx": mx.__version__,
               "nax_available": tile_radix.nax_available(), "backends": backends, "shapes": tile_radix.SHAPES,
               "ms": ms, "selftest": a.selftest, "bits": [], "math": [], "real": []}
    print(f"device: {dev.get('device_name')} ({dev.get('architecture')})  mlx {mx.__version__}  backends {backends}  "
          f"M {ms[0]}..{ms[-1]}", flush=True)
    t0 = time.time()
    try:
        cases = 0
        if not a.skip_bits:
            cases += check_bits(receipt, backends, a.selftest)
        if not a.skip_math:
            cases += check_math(receipt, backends, ms, a.selftest and cases == 0)
        if a.pack:
            cases += check_pack(receipt, a.pack, backends, a.max_tensors, a.selftest and cases == 0)
        verdict, code = f"PASS {cases}", 0
    except AssertionError as e:
        verdict, code = f"FAIL: {e}", 1
        receipt["error"] = str(e)
    except Exception as e:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        verdict, code = f"FAIL (error): {e!r}", 1
        receipt["error"] = repr(e)
    receipt["verdict"], receipt["seconds"] = verdict, round(time.time() - t0, 1)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1)
    if any(receipt.get("subnormal_weights_flushed", {}).values()):
        print(f"note: subnormal weights read back as zero by the one-hot check: {receipt['subnormal_weights_flushed']}")
    print(f"RADIX_TILE_BITPIN {verdict}  (exit {code}, {receipt['seconds']} s)", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
