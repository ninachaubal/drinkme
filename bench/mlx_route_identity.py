#!/usr/bin/env python3
"""Byte-identity of RadixLinear's routes across two drinkme trees: the
outputs' sha256 for real pack tensors at M = 1..33 rows, outside and inside
engine_mlx.multi_column(), under whichever tree PYTHONPATH names (no
`sys.path.insert(0, "src")` here, on purpose: the record says which drinkme
it imported). Run it under an older tree (e6ed94f) and under this one with
DRINKME_MLX_TILE=0 and =1, then --compare: with the tile route off every
(tensor, M, scope) must hash the same as e6ed94f; with it on, M <= 2 and
M > 32 must. Needs Metal.

    PYTHONPATH=/path/to/old/src python bench/mlx_route_identity.py --pack <dir> [--pack <dir>] --json old.json
    DRINKME_MLX_TILE=0 PYTHONPATH=src python bench/mlx_route_identity.py --pack ... --json off.json
    python bench/mlx_route_identity.py --compare old.json off.json [--allow-tile]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys


def _head_rows(p: dict, rows: int) -> dict:
    import numpy as np

    NB = -(-int(p["C"]) // int(p["block_size"]))
    offs = np.asarray(p["rx_offsets"], np.uint32)[: rows * NB + 1]
    q = dict(p)
    q.update({"rx_offsets": offs, "rx_data": np.asarray(p["rx_data"], np.uint32)[: int(offs[-1])], "R": rows})
    return q


def run(a) -> dict:
    import drinkme
    import mlx.core as mx
    import numpy as np

    from drinkme.codec.pack import iter_pack_dir
    from drinkme.serving import engine_mlx

    rec = {"drinkme": drinkme.__file__, "DRINKME_MLX_TILE": os.environ.get("DRINKME_MLX_TILE"),
           "mlx": mx.__version__, "device": mx.device_info().get("device_name"), "hashes": {}}
    print(f"drinkme from {drinkme.__file__}  DRINKME_MLX_TILE={rec['DRINKME_MLX_TILE']}", flush=True)
    for pack in a.pack:
        seen = set()
        for name, p in iter_pack_dir(pack):
            if p.get("codec") != "radix":
                continue
            key = (int(p["R"]), int(p["C"]))
            if key in seen:
                continue
            seen.add(key)
            if int(p["R"]) > a.max_rows:
                p = _head_rows(p, a.max_rows)
            lin = engine_mlx.RadixLinear(p, path="fused", name=name)
            tag = f"{os.path.basename(pack.rstrip('/'))}:{name}"
            for m in range(1, 34):
                x = mx.array(np.random.default_rng(m * 1009 + lin.C).standard_normal((1, m, lin.C))
                             .astype(np.float32)).astype(mx.bfloat16)
                for scope in ("plain", "multi_column"):
                    if scope == "multi_column":
                        with engine_mlx.multi_column():
                            y = lin(x)
                    else:
                        y = lin(x)
                    mx.eval(y)
                    rec["hashes"][f"{tag}|{m}|{scope}"] = hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()
            print(f"  {tag} [{lin.R} x {lin.C}]: 33 M x 2 scopes", flush=True)
    return rec


def compare(old: str, new: str, allow_tile: bool) -> int:
    a, b = json.load(open(old)), json.load(open(new))
    ha, hb = a["hashes"], b["hashes"]
    if set(ha) != set(hb):
        print(f"ROUTE_IDENTITY FAIL: the runs hashed different cases ({len(ha)} vs {len(hb)})")
        return 1
    diff = sorted(k for k in ha if ha[k] != hb[k])
    bad = [k for k in diff if not (allow_tile and 3 <= int(k.split("|")[1]) <= 32)]
    by_m = {}
    for k in diff:
        by_m.setdefault(int(k.split("|")[1]), 0)
        by_m[int(k.split("|")[1])] += 1
    print(f"{old} ({a['drinkme']}, tile {a['DRINKME_MLX_TILE']}) vs {new} ({b['drinkme']}, tile {b['DRINKME_MLX_TILE']}): "
          f"{len(ha)} cases, {len(diff)} differ" + (f" (by M: {dict(sorted(by_m.items()))})" if diff else ""))
    if bad:
        print("ROUTE_IDENTITY FAIL: " + ", ".join(bad[:8]) + (" ..." if len(bad) > 8 else ""))
        return 1
    print(f"ROUTE_IDENTITY PASS ({'every case' if not allow_tile else 'every case outside M = 3..32'} byte-identical)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", action="append", default=[])
    ap.add_argument("--max-rows", type=int, default=8192, help="a taller tensor (the head) is cut to its first rows")
    ap.add_argument("--json", default=None)
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--allow-tile", action="store_true", help="--compare: M = 3..32 may differ (the tile route on)")
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare, a.allow_tile)
    rec = run(a)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {a.json} ({len(rec['hashes'])} cases)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
