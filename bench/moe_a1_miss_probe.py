#!/usr/bin/env python3
"""M6 MoE scoping (bench-only): what an expert-cache MISS costs on a Mac's SSD
when the expert is read straight out of a format-1 expert pack (the A1
record, codec/experts.py), with no new layout. macOS only (F_NOCACHE).

    python bench/moe_a1_miss_probe.py --pack <pack dir> --layers 0,12,24,36,47 \\
        --pcache <path to M2's pcache binary> --json out.json

Expert e of an [E*R, C] record is ONE contiguous byte range of the npz's
rx_data member (np.savez stores members uncompressed): words
[offsets[e*R*NB], offsets[(e+1)*R*NB]) from the member's data start. The
ranges start anywhere (4-byte granular). The directories (rx_offsets, 4 B a
block: ~2.6 MB a layer) would stay resident, so a miss is two preads, one
per record (gate_up, down).

A "layer step" = m distinct random experts of one random layer, both records,
every range split into `chunk`-byte preads, all in flight on a pool of QD
threads (F_NOCACHE + F_RDAHEAD 0), straight into an mx.array's memory, the
step waiting for all of them (M2's moe_miss_probe protocol). Two layouts:
  a1       the ranges as the record holds them (unaligned)
  aligned  the same ranges widened to 16 KiB pages (start down, end up): what
           a 16 KiB-aligned blob layout (SPEC's A3) would read for them
Every cell runs on cold files: the --pcache binary (M2's pcache.c, mincore +
msync MS_INVALIDATE) drops them first, and counts what is cached after.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import struct
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import mlx.core as mx

F_NOCACHE, F_RDAHEAD, PAGE = 48, 45, 16384


def member_data_offset(path: str, member: str) -> int:
    """Byte offset of an uncompressed npz member's array data in the file."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise SystemExit(f"{path}:{member} is compressed")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        h = f.read(30)
        nlen, xlen = struct.unpack("<HH", h[26:30])
        f.seek(info.header_offset + 30 + nlen + xlen)
        npy = f.read(12)
        if npy[:6] != b"\x93NUMPY":
            raise SystemExit(f"{path}:{member} is not .npy")
        major = npy[6]
        hlen = struct.unpack("<H", npy[8:10])[0] if major == 1 else struct.unpack("<I", npy[8:12])[0]
        return info.header_offset + 30 + nlen + xlen + (10 if major == 1 else 12) + hlen


def expert_ranges(path: str, R: int, C: int, E: int, B: int = 1024):
    """[(start, end)] byte ranges of each expert's streams in the file."""
    nb = -(-C // B)
    with np.load(path) as z:
        offs = np.asarray(z["rx_offsets"], dtype=np.uint64).reshape(-1)
    if offs.size != E * R * nb + 1:
        raise SystemExit(f"{path}: directory has {offs.size} entries, want {E * R * nb + 1}")
    d0 = member_data_offset(path, "rx_data.npy")
    return [(int(d0 + 4 * offs[e * R * nb]), int(d0 + 4 * offs[(e + 1) * R * nb])) for e in range(E)]


def pread_all(fd, mv, off):
    got = 0
    while got < len(mv):
        k = os.preadv(fd, [mv[got:]], off + got)
        if k <= 0:
            raise IOError("short read")
        got += k
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--pcache", required=True)
    ap.add_argument("--ms", default="1,2,4,8,16")
    ap.add_argument("--chunks", default="1048576,0", help="pread size in bytes; 0 = one pread per range")
    ap.add_argument("--qd", type=int, default=8)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.pack, "meta.json")))
    rng = np.random.default_rng(1027)
    layers = []
    files = []
    for L in [int(v) for v in a.layers.split(",")]:
        blk = meta["experts"]["modules"][f"model.layers.{L}.mlp.experts"]
        E = int(blk["experts"])
        recs = []
        for part in ("gate_up_proj", "down_proj"):
            r = blk["records"][part]
            path = os.path.join(a.pack, meta["tensors"][r["tensor"]])
            fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            fcntl.fcntl(fd, F_RDAHEAD, 0)
            recs.append((fd, expert_ranges(path, int(r["rows"]), int(r["cols"]), E), os.path.getsize(path)))
            files.append(path)
        layers.append((L, E, recs))
    sizes = [sum(rc[1][e][1] - rc[1][e][0] for rc in recs) for _, E, recs in layers for e in range(E)]
    maxexp = max(sizes) + 8 * PAGE          # two ranges, each widened and placed page-aligned
    out = {"pack": os.path.basename(os.path.normpath(a.pack)), "layers": a.layers, "qd": a.qd, "reps": a.reps,
           "expert_bytes": {"min": min(sizes), "median": int(np.median(sizes)), "max": max(sizes)},
           "starts_16k_aligned": sum(1 for _, E, recs in layers for rc in recs for s, _ in rc[1] if s % PAGE == 0),
           "ranges": sum(len(rc[1]) for _, E, recs in layers for rc in recs), "cells": []}
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}), flush=True)
    pool = ThreadPoolExecutor(a.qd)
    mmax = max(int(v) for v in a.ms.split(","))
    slot = mx.zeros((mmax * maxexp,), dtype=mx.uint8)
    mx.eval(slot)
    slot_np = np.asarray(slot)

    def pcache(evict: bool):
        r = subprocess.run([a.pcache] + (["-e"] if evict else []) + files, capture_output=True, text=True, check=True)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def step(m, layout, chunk):
        L, E, recs = layers[rng.integers(len(layers))]
        futs, nbytes, at = [], 0, 0
        for e in rng.choice(E, m, replace=False):
            for fd, rg, size in recs:
                s, t = rg[e]
                if layout == "aligned":             # widened to pages, never past the file's end
                    s, t = s // PAGE * PAGE, min(size, -(-t // PAGE) * PAGE)
                at = -(-at // PAGE) * PAGE          # each range lands page-aligned in the slot
                n = t - s
                step_ = chunk or n
                for o in range(0, n, step_):
                    k = min(step_, n - o)
                    futs.append(pool.submit(pread_all, fd, memoryview(slot_np[at + o: at + o + k]), s + o))
                at += n
                nbytes += n
        wait(futs)
        for f in futs:
            f.result()
        return nbytes

    for chunk in [int(v) for v in a.chunks.split(",")]:
        for m in [int(v) for v in a.ms.split(",")]:
            for layout in ("a1", "aligned"):
                ev = pcache(True)
                for _ in range(2):
                    step(m, layout, chunk)
                ts, bs = [], []
                for _ in range(a.reps):
                    t = time.perf_counter()
                    bs.append(step(m, layout, chunk))
                    ts.append(time.perf_counter() - t)
                after = pcache(False)
                med = float(np.median(ts))
                cell = {"chunk": chunk, "m": m, "layout": layout, "p50_ms": round(1e3 * med, 3),
                        "p90_ms": round(1e3 * float(np.quantile(ts, 0.9)), 3),
                        "ms_per_expert": round(1e3 * med / m, 3),
                        "GBps": round(float(np.sum(bs)) / float(np.sum(ts)) / 1e9, 3),
                        "bytes_per_step_median": int(np.median(bs)),
                        "cached_before_cell": ev["cached_after"], "cached_after_cell": after["cached_before"]}
                out["cells"].append(cell)
                print(json.dumps(cell), flush=True)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=1)
        print(f"wrote {a.json}", flush=True)
    print("MOE_A1_MISS_PROBE DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
