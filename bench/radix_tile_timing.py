#!/usr/bin/env python3
"""The radix tile kernel timed against stock MLX and today's multi-row arms,
on a real pack's Linears at M = 1..32 rows. Needs Metal.

    PYTHONPATH=src python bench/radix_tile_timing.py --pack <sip pack dir> --json out.json
        [--layers 6] [--ms 1,2,3,4,5,6,8,12,16,24,32] [--tensors q_proj,down_proj] [--gulp] [--chain]
    PYTHONPATH=src python bench/radix_tile_timing.py --pack <dir> --sweep   # launch shapes, tile arms only

For each distinct Linear shape of the pack (one tensor name per shape; the
output head, which is one tensor, at --head-rows rows), `--layers` layers'
copies of it are made resident — distinct real weights, so a pass streams
them from DRAM rather than the system cache — and every arm runs over all of
them:

  stock      mx.matmul over the bf16 weight (`x @ W.T`, what mlx-lm runs)
  tile       metal/tile_radix over the sip streams, this device's backend
  tile_sg8   the same with the simdgroup_matrix backend (NAX devices only)
  tile_gulp  over the same weights re-packed at gulp in-process (--gulp)
  twin       tile_radix's RAW twin over the bf16 bits: the tile's launch,
             no decode
  mc         gemv_radix's multi-column GEMV (M = 2..MC_MAX)
  dense      the dense arm: dense_radix's bf16 transient, then mx.matmul
  gemv       the M = 1 fused GEMV (M = 1 only)

TIMING is bench/radix_metal_timing.py's protocol: back-to-back dispatches
inside one mx.eval (here one per resident layer copy, `--passes` times
over them), `--repeats` timings, minimum and median kept; the arms run in a
rotated order inside every repeat, so they alternate in one session.
`--chain` adds the spike's protocol as a cross-check: each dispatch's input
depends on the previous output (x + 0 * y[:, :1]), so nothing overlaps.

Times are per tensor (one dispatch); `wps` is weights per second, `x_stock`
the stock time over the arm's.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
import mlx.core as mx  # noqa: E402

from drinkme.codec import radix_pack as rp  # noqa: E402
from drinkme.codec.pack import iter_pack_dir  # noqa: E402
from drinkme.metal import dense_radix, gemv_radix, tile_radix  # noqa: E402

DEFAULT_MS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32)


def _pick(pack_dir: str, layers: int, only, head_rows: int):
    """{suffix: [pack dicts]} — the first `layers` layers' copies of each
    distinct (R, C) Linear (the first name seen per shape), the head's
    first head_rows rows once."""
    shape_of, by_suffix = {}, {}
    from drinkme.codec.pack import iter_pack_descriptors
    for name, sc, _ in iter_pack_descriptors(pack_dir):
        if sc.get("codec") != "radix":
            continue
        if name == "lm_head":
            suffix = "lm_head"
        elif ".layers." in name:
            suffix = name.split(".layers.", 1)[1].split(".", 1)[1]
        else:
            continue
        if only and suffix.split(".")[-1] not in only:
            continue
        key = (int(sc["R"]), int(sc["C"]))
        if suffix not in by_suffix and key not in shape_of.values():
            shape_of[suffix] = key
        if suffix in shape_of:
            by_suffix.setdefault(suffix, [])
            if len(by_suffix[suffix]) < (1 if suffix == "lm_head" else layers):
                by_suffix[suffix].append(name)
    want = {n: s for s, ns in by_suffix.items() for n in ns}
    out = {s: [] for s in by_suffix}
    for name, p in iter_pack_dir(pack_dir):
        if name in want:
            if name == "lm_head" and head_rows and int(p["R"]) > head_rows:
                p = _head_rows(p, head_rows)
            out[want[name]].append((name, p))
    return out


def _head_rows(p: dict, rows: int) -> dict:
    """The first `rows` rows of a radix tensor (whole rows of blocks: the
    directory's prefix and the streams up to its end)."""
    NB = -(-int(p["C"]) // int(p["block_size"]))
    offs = np.asarray(p["rx_offsets"], np.uint32)[: rows * NB + 1]
    q = dict(p)
    q["rx_offsets"] = offs
    q["rx_data"] = np.asarray(p["rx_data"], np.uint32)[: int(offs[-1])]
    q["R"] = rows
    return q


def _timed_round(fns: dict, order, passes: int, n: int) -> dict:
    """One repeat: each arm's pass list built and evaluated, in `order`."""
    out = {}
    for k in order:
        ys = []
        for _ in range(passes):
            ys.extend(fns[k]())
        t0 = time.perf_counter()
        mx.eval(*ys)
        out[k] = (time.perf_counter() - t0) / (passes * n)
        del ys
    return out


def bench_shape(suffix, copies, ms, arms_wanted, a, mma) -> dict:
    """Every arm at every M over the resident copies of one Linear shape."""
    R, C = int(copies[0][1]["R"]), int(copies[0][1]["C"])
    res = [gemv_radix.resident(p) for _, p in copies]
    W = [dense_radix.weight_bf16_resident(r) for r in res]
    mx.eval(*W)
    twin = [tile_radix.raw_resident(w.view(mx.uint16)) for w in W]
    gulp = []
    if "tile_gulp" in arms_wanted:
        for w in W:
            bits = np.array(w.view(mx.uint16))
            g = rp.pack_array_radix(bits, "gulp")
            if g is None:
                gulp = []
                break
            gulp.append(gemv_radix.resident(g))
    n = len(res)
    sip_bytes = sum(gemv_radix.resident_bytes(r) for r in res) / n
    gulp_bytes = sum(gemv_radix.resident_bytes(r) for r in gulp) / n if gulp else None
    rec = {"R": R, "C": C, "copies": n, "tensors": [nm for nm, _ in copies], "bf16_bytes": 2 * R * C,
           "sip_bytes": sip_bytes, "gulp_bytes": gulp_bytes, "M": {}}
    rng = np.random.default_rng(R * 7 + C)
    print(f"\n{suffix}  [{R} x {C}]  x{n} layers  sip {sip_bytes / (2 * R * C):.4f}"
          + (f"  gulp {gulp_bytes / (2 * R * C):.4f}" if gulp else ""), flush=True)
    for m in ms:
        x = mx.array(rng.standard_normal((m, C)).astype(np.float32) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        shape = (m, R)

        def chain(f):
            """The arm over every copy; --chain makes each dispatch wait on the last."""
            def run():
                outs, xi = [], x
                for i in range(n):
                    y = f(i, xi)
                    outs.append(y)
                    if a.chain:
                        xi = x + 0 * y[:, :1].astype(mx.bfloat16)
                return outs
            return run

        fns = {}
        if "stock" in arms_wanted:
            fns["stock"] = chain(lambda i, xi: xi @ W[i].T)
        if m == 1 and "gemv" in arms_wanted:
            fns["gemv"] = chain(lambda i, xi: gemv_radix.gemv_radix_step(res[i], xi, shape))
        if gemv_radix.mc_supported(res[0], m) and "mc" in arms_wanted:
            fns["mc"] = chain(lambda i, xi: gemv_radix.gemv_radix_mc(res[i], xi, m, shape))
        if m > 1 and "dense" in arms_wanted:
            fns["dense"] = chain(lambda i, xi: xi @ dense_radix.weight_bf16_resident(res[i]).T)
        if tile_radix.tile_supported(res[0], m):
            if "tile" in arms_wanted:
                fns["tile"] = chain(lambda i, xi: tile_radix.matmul(res[i], xi, m, shape, mma=mma))
            if "tile_sg8" in arms_wanted and mma != tile_radix.SG8:
                fns["tile_sg8"] = chain(lambda i, xi: tile_radix.matmul(res[i], xi, m, shape, mma=tile_radix.SG8))
            if gulp:
                fns["tile_gulp"] = chain(lambda i, xi: tile_radix.matmul(gulp[i], xi, m, shape, mma=mma))
            if "twin" in arms_wanted:
                fns["twin"] = chain(lambda i, xi: tile_radix.matmul(twin[i], xi, m, shape, mma=mma))
            for label, shp in (a.shapes or {}).items():
                fns[label] = chain(lambda i, xi, shp=shp: tile_radix.matmul(res[i], xi, m, shape, mma=shp[0],
                                                                                shape=shp[1]))
        if gulp and gemv_radix.mc_supported(gulp[0], m) and "mc_gulp" in arms_wanted:
            fns["mc_gulp"] = chain(lambda i, xi: gemv_radix.gemv_radix_mc(gulp[i], xi, m, shape))
        keys = list(fns)
        for k in keys:                                   # warm-up: kernels built, clocks up
            mx.eval(*fns[k]())
        samples = {k: [] for k in keys}
        for r in range(a.repeats):
            order = keys[r % len(keys):] + keys[:r % len(keys)]
            for k, t in _timed_round(fns, order, a.passes, n).items():
                samples[k].append(t)
        row = {}
        for k in keys:
            mn, med = min(samples[k]), float(np.median(samples[k]))
            row[k] = {"min_us": round(1e6 * mn, 2), "median_us": round(1e6 * med, 2),
                      "samples_us": [round(1e6 * s, 2) for s in samples[k]],
                      "wps_G": round(R * C / mn / 1e9, 2)}
        st = row.get("stock", {}).get("min_us")
        for k in keys:
            if st:
                row[k]["x_stock"] = round(st / row[k]["min_us"], 3)
        rec["M"][m] = row
        print(f"  M={m:2d} " + "  ".join(f"{k} {v['min_us']:8.1f}us" + (f" x{v['x_stock']:.2f}" if st else "")
                                        for k, v in row.items()), flush=True)
    del res, W, twin, gulp
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--head-rows", type=int, default=32768)
    ap.add_argument("--ms", default=",".join(str(m) for m in DEFAULT_MS))
    ap.add_argument("--tensors", default=None, help="comma list of Linear names (q_proj, down_proj, lm_head, ...)")
    ap.add_argument("--arms", default="stock,gemv,mc,dense,tile,tile_sg8,twin,tile_gulp,mc_gulp")
    ap.add_argument("--gulp", action="store_true", help="also re-pack the weights at gulp (tile_gulp, mc_gulp)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="time launch shapes (tile arms only)")
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("RADIX_TILE_TIMING FAIL: no Metal")
        return 2
    mma = tile_radix.mma_kind()
    arms = set(a.arms.split(","))
    if not a.gulp:
        arms -= {"tile_gulp", "mc_gulp"}
    a.shapes = None
    if a.sweep:
        arms = {"stock", "tile"}
        a.shapes = {}
        if mma == tile_radix.NAX:
            for nsg in (4, 16):
                a.shapes[f"nax_nsg{nsg}"] = (tile_radix.NAX, (16, nsg, 1))
        for tr, nsg, ka in ((8, 8, 1), (16, 8, 1), (16, 8, 2), (8, 4, 1), (16, 16, 1)):
            a.shapes[f"sg8_{tr}_{nsg}_{ka}"] = (tile_radix.SG8, (tr, nsg, ka))
    ms = [int(v) for v in a.ms.split(",")]
    only = set(a.tensors.split(",")) if a.tensors else None
    dev = mx.device_info()
    print(f"device: {dev.get('device_name')} ({dev.get('architecture')})  mlx {mx.__version__}  backend {mma}  "
          f"shapes {tile_radix.SHAPES}  passes {a.passes} x repeats {a.repeats}  chain {a.chain}", flush=True)
    rec = {"device": dev.get("device_name"), "architecture": dev.get("architecture"), "mlx": mx.__version__,
           "backend": mma, "launch_shapes": {k: list(v) for k, v in tile_radix.SHAPES.items()},
           "pack": a.pack, "layers": a.layers, "passes": a.passes, "repeats": a.repeats, "chain": a.chain,
           "sweep": {k: [v[0], list(v[1])] for k, v in (a.shapes or {}).items()}, "shapes": {}}
    t0 = time.time()
    picked = _pick(a.pack, a.layers, only, a.head_rows)
    print(f"loaded {sum(len(v) for v in picked.values())} tensors in {time.time() - t0:.1f} s: "
          + ", ".join(f"{s} x{len(v)}" for s, v in picked.items()), flush=True)
    for suffix, copies in picked.items():
        rec["shapes"][suffix] = bench_shape(suffix, copies, ms, arms, a, mma)
        picked[suffix] = None
    rec["seconds"] = round(time.time() - t0, 1)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"RADIX_TILE_TIMING DONE ({rec['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
