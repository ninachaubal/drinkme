#!/usr/bin/env python3
"""THE EXPERTS GATE ON METAL: metal/experts_radix over a real
pack's expert records against its RAW twin, bit for bit, and against the
float64 oracle. Needs Metal.

    PYTHONPATH=src python bench/moe_experts_bitpin_mlx.py --pack <pack dir or slice> --layers 24 \\
        [--routes <routes.npz>] [--experts 16] [--vehicle] [--json out.json] [--selftest]

The pack dir needs meta.json and the named layers' record files only. The
twin is each record decoded by metal/twin_radix, a decoder that shares no
code with the kernels; a few experts' rows are also decoded by the CPU oracle
(radix_pack.decode_back_radix over the expert's own slice of the directory
and streams) and must equal the twin's.

Claims, per layer, per record, on every backend this GPU runs (NAX where
tile_radix.nax_available(), SG8 always):

  rows      rows_launch over chunk tables: --experts experts spread over the
            record (the shared slot included where the records carry it) at
            EVERY m from 1 to 32 rows each, the record's activation (silu over
            [gate; up], relu2 over a non-gated up record) and plain rows
            (act none) for both records: compressed == twin bitwise. m <= 2 is
            the multi-column program (no matrix unit: run once), m >= 3 the
            tile on each backend.
  bound     the plain rows' fp32 sums (out32) within the GEMV's float64 bound
            (2e-6 |x|.|W| + 1e-7, bench/radix_bitpin_mlx.py's) at m = 1, 2, 3,
            16, 17, 32.
  call      the whole experts call: decode at T = 1 (both of its combines)
            and grouped at T = 2, 3, 4, 8, 16, 32, 64 on each backend, routes
            replayed from --routes (the layer's real top-k) or drawn uniformly:
            compressed == twin bitwise; within bf16 rounding of a float64
            experts call over the twin's bits. A relu2 record (nemotron_h)
            also at T = 1 and 8 with fp32 router weights, the combine's form
            for its sigmoid router (experts_radix._wf32), the same claims.
  invariance (recorded; a FAIL only where the kernels claim it) a pair's bits
            in the multi-column program are its M = 1 GEMV column at any m
            <= 2 (claimed), the same at every m from 3 to 32 in the tile
            (claimed), and decode's == grouped's for a token whose chunks are
            all multi-column (claimed, T = 2); multi-column vs tile on the
            same rows (NOT claimed: the share of differing outputs and the
            largest difference in bf16 ulps).
  long      (NAX) the long program: rows_launch at lgps 1 (m = 33..128) and 2
            (m = 129..256), compressed == twin and within the float64 bound;
            the call at T = 300, 1024, 2048 (plan_wide past 512 tokens at k = 8)
            with chunks of 32 and of up to 256 pairs, compressed == twin, the
            first T within bf16 rounding of a float64 call.
  vehicle   (--vehicle) the MX2 vehicle's shapes, Marco-Nano-Instruct's
            gate_up 768 x 1024 and down 1024 x 384 (none of the packs the
            gate ran over has them): 32 experts cut from the first layer's
            twin bits (gate rows [0, 384) and up rows [I, I + 384) of the
            first 1024 columns; down rows [0, 1024) of the first 384
            columns), packed sip in process
            (DRINKME_RADIX_ENCODER, native by default), then every claim above.

--selftest flips one bit of the first compressed output and must print FAIL
and exit 1. The verdict line is authoritative; the exit code is printed
beside it.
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

from drinkme.codec import pack as pk, radix_pack as rp  # noqa: E402
from drinkme.metal import experts_radix as xr, gemv_radix, route, tile_radix  # noqa: E402

TS = (1, 2, 3, 4, 8, 16, 32, 64)
BOUND_MS = (1, 2, 3, 16, 17, 32)
LONG_MS_1 = (33, 64, 100, 128)          # the long program at lgps 1 (chunks to 128 pairs)
LONG_MS_2 = (129, 200, 256)             # and at lgps 2 (to 256)
LONG_TS = (300, 1024, 2048)             # grouped calls past one chunk of 32, and past one threadgroup plan


def _f32(u) -> np.ndarray:
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def _bf16(f) -> np.ndarray:
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _ulps(a16, b16) -> np.ndarray:
    def line(u):
        u = u.astype(np.int32)
        return np.where(u & 0x8000, -(u & 0x7FFF), u & 0x7FFF)
    return np.abs(line(a16) - line(b16))


def _u16(y) -> np.ndarray:
    mx.eval(y)
    return np.array(y.view(mx.uint16)) if y.dtype == mx.bfloat16 else np.array(y)


class Gate:
    """Counts and the first mismatch; corrupt (--selftest) flips the first compare's bit."""

    def __init__(self, corrupt: bool):
        self.corrupt, self.cases, self.elems = corrupt, 0, 0

    def equal(self, got: np.ndarray, want: np.ndarray, what: str) -> None:
        if self.corrupt and self.cases == 0:
            got = got.copy()
            got.reshape(-1)[0] ^= 1
        self.cases += 1
        self.elems += got.size
        if got.shape != want.shape or not np.array_equal(got, want):
            n = int(np.sum(got != want)) if got.shape == want.shape else -1
            raise AssertionError(f"{what}: compressed != twin ({n} of {want.size} differ)")


def _chunks(items) -> mx.array:
    t = np.full((max(3 * len(items), 8),), route.NONE, np.uint32)
    t[:3 * len(items)] = np.array(items, np.uint32).reshape(-1)
    return mx.array(t)


def _spread(S: int, n: int) -> list[int]:
    """n expert slots spread over S, the last (the shared slot, where there is one) always in."""
    if n >= S:
        return list(range(S))
    return sorted(set(np.linspace(0, S - 1, n).round().astype(int).tolist()) | {S - 1})


def oracle_spot(rec: dict, S: int, bits: mx.array, experts: list[int]) -> int:
    """The CPU oracle over each named expert's own slice of the record (its
    directory entries rebased, its stream words): == the twin's bits."""
    R = int(rec["R"]) // S
    C = int(rec["C"])
    NB = -(-C // int(rec["block_size"]))
    offs = np.asarray(rec["rx_offsets"], np.uint64).reshape(-1)
    data = np.asarray(rec["rx_data"], np.uint32).reshape(-1)
    for e in experts:
        a, b = int(offs[e * R * NB]), int(offs[(e + 1) * R * NB])
        sub = {"rx_palette": rec["rx_palette"], "rx_offsets": (offs[e * R * NB:(e + 1) * R * NB + 1] - a).astype(np.uint32),
               "rx_data": data[a:b], "R": R, "C": C, "widths": list(rec["widths"]), "block_size": rec["block_size"],
               "codec": "radix"}
        want = rp.decode_back_radix(sub)
        if not np.array_equal(np.array(bits[e]), want):
            raise AssertionError(f"expert {e}: the twin decoder != the CPU oracle over the expert's own slice")
    return len(experts)


def check_rows(gate: Gate, rec_out: dict, name: str, res: dict, twin: dict, bits: np.ndarray, act: str,
               backends, experts: list[int], rng) -> None:
    """The rows claim and the bound for one record (module docstring)."""
    R, C = res["R"], res["C"]
    W = None
    rows = {"act": act, "experts": experts, "ms": [], "bound_max": 0.0}
    for m in range(1, tile_radix.TILE_MAX + 1):
        x = mx.array(_bf16(rng.standard_normal((len(experts) * m, C)).astype(np.float32))).view(mx.bfloat16)
        ch = _chunks([(e, j * m, m) for j, e in enumerate(experts)])
        n = len(experts)
        for mma in (backends if m > xr.GMC_MAX else backends[:1]):
            for a in ([act, "none"] if act != "none" else ["none"]):
                got = _u16(xr.rows_launch(res, x, ch, ch, nch=n, out_rows=n * m, act=a, mma=mma))
                want = _u16(xr.rows_launch(twin, x, ch, ch, nch=n, out_rows=n * m, act=a, mma=mma))
                gate.equal(got, want, f"{name} rows m={m} act={a} {mma}")
            if m in BOUND_MS:
                y = _u16(xr.rows_launch(res, x, ch, ch, nch=n, out_rows=n * m, mma=mma, out32=True))
                if W is None:
                    W = {e: _f32(bits[e]).astype(np.float64) for e in experts}
                x64 = _f32(np.array(x.view(mx.uint16))).astype(np.float64)
                for j, e in enumerate(experts):
                    xe = x64[j * m:(j + 1) * m]
                    err = np.abs(y[j * m:(j + 1) * m] - xe @ W[e].T) / (2e-6 * (np.abs(xe) @ np.abs(W[e]).T) + 1e-7)
                    if not np.all(err <= 1):
                        raise AssertionError(f"{name} m={m} {mma}: expert {e} exceeds the float64 bound ({err.max():.3f})")
                    rows["bound_max"] = max(rows["bound_max"], round(float(err.max()), 4))
        rows["ms"].append(m)
    if tile_radix.NAX in backends:
        # the long program (chunks past TILE_MAX pairs; lgps 1 to 128, 2 to 256)
        rows["long_ms"] = []
        for lgps, ms in ((1, LONG_MS_1), (2, LONG_MS_2)):
            for m in ms:
                x = mx.array(_bf16(rng.standard_normal((len(experts) * m, C)).astype(np.float32))).view(mx.bfloat16)
                ch = _chunks([(e, j * m, m) for j, e in enumerate(experts)])
                n = len(experts)
                for a in ([act, "none"] if act != "none" else ["none"]):
                    got = _u16(xr.rows_launch(res, x, ch, ch, nch=n, out_rows=n * m, act=a, lgps=lgps))
                    want = _u16(xr.rows_launch(twin, x, ch, ch, nch=n, out_rows=n * m, act=a, lgps=lgps))
                    gate.equal(got, want, f"{name} long rows lgps={lgps} m={m} act={a}")
                y = _u16(xr.rows_launch(res, x, ch, ch, nch=n, out_rows=n * m, out32=True, lgps=lgps))
                if W is None:
                    W = {e: _f32(bits[e]).astype(np.float64) for e in experts}
                x64 = _f32(np.array(x.view(mx.uint16))).astype(np.float64)
                for j, e in enumerate(experts):
                    xe = x64[j * m:(j + 1) * m]
                    err = np.abs(y[j * m:(j + 1) * m] - xe @ W[e].T) / (2e-6 * (np.abs(xe) @ np.abs(W[e]).T) + 1e-7)
                    if not np.all(err <= 1):
                        raise AssertionError(f"{name} long lgps={lgps} m={m}: expert {e} exceeds the float64 bound "
                                             f"({err.max():.3f})")
                    rows["bound_max"] = max(rows["bound_max"], round(float(err.max()), 4))
                rows["long_ms"].append([lgps, m])
    rec_out[name] = rows


def invariance(rec_out: dict, name: str, res: dict, backends, e: int, experts: list[int], rng) -> None:
    """The batch-invariance record for one record (module docstring)."""
    C = res["C"]
    x = mx.array(_bf16(rng.standard_normal((32, C)).astype(np.float32))).view(mx.bfloat16)

    def run(m, mma=None, x_=x):
        ch = _chunks([(e, 0, m)])
        return _u16(xr.rows_launch(res, x_[:m], ch, ch, nch=1, out_rows=m, mma=mma))
    out = {}
    g1, g2 = run(1), run(2)
    out["gmc_m1_eq_m2_column0"] = bool(np.array_equal(g1[0], g2[0]))
    if not out["gmc_m1_eq_m2_column0"]:
        raise AssertionError(f"{name}: a multi-column chunk's column depends on its mates")
    if res.get("codec") != "raw-twin" and not res["t24"] and not res.get("t24p"):
        # the multi-column column is the M = 1 GEMV's (claimed but on a 24-lane tail): gemv_radix over
        # expert e carved out of the record (its directory slice, the record's streams and palette)
        R, NB = res["R"], res["NB"]
        own = {k: res[k] for k in ("C", "B", "NB", "NT", "widths", "TPB", "data", "palette")}
        own.update({"R": R, "offsets": res["offsets"][e * R * NB:(e + 1) * R * NB + 1],
                    "params": mx.array(np.array([R, C, res["B"], NB, 0, 0, 0, 0], np.uint32))})
        for j, col in ((0, g1[0]), (0, g2[0]), (1, g2[1])):
            want = gemv_radix.gemv_radix_step(own, x[j], (R,))
            if not np.array_equal(col, _u16(want)):
                raise AssertionError(f"{name}: a multi-column column != the M = 1 GEMV over the expert's rows")
        out["gmc_eq_m1_gemv"] = True
    else:
        out["gmc_eq_m1_gemv"] = "not claimed (a 24-lane tail sums in another order)"
    for mma in backends:
        ref = None
        for m in range(3, tile_radix.TILE_MAX + 1):
            t = run(m, mma)
            if ref is None:
                ref = t[:3]
            elif not np.array_equal(t[:3], ref):
                raise AssertionError(f"{name} {mma}: a tile row's bits depend on m (m = {m})")
        out[f"tile_rows_same_at_m3_to_32_{mma}"] = True
        # the same 32 rows of each of `experts` as one 32-pair tile chunk and as sixteen 2-pair
        # multi-column chunks: the outputs that differ (not claimed: two sum orders)
        n = len(experts)
        xs = mx.array(_bf16(rng.standard_normal((32 * n, C)).astype(np.float32))).view(mx.bfloat16)
        ct = _chunks([(ee, 32 * j, 32) for j, ee in enumerate(experts)])
        cg = _chunks([(ee, 32 * j + 2 * q, 2) for j, ee in enumerate(experts) for q in range(16)])
        t = _u16(xr.rows_launch(res, xs, ct, ct, nch=n, out_rows=32 * n, mma=mma))
        g = _u16(xr.rows_launch(res, xs, cg, cg, nch=16 * n, out_rows=32 * n, mma=mma))
        u = _ulps(t, g)
        out[f"gmc_vs_tile_{mma}"] = {"outputs": int(u.size), "differ": round(float(np.mean(u != 0)), 6),
                                     "max_ulps": int(u.max()), "mean_ulps": round(float(u.mean()), 6)}
    rec_out[name] = out


def _reference(gu_bits, dn_bits, act, I, ids, w, x, g, S):
    """A float64 experts call over the twin's bits."""
    gu, dn = gu_bits, dn_bits
    xs = _f32(x).astype(np.float64)
    T, K = ids.shape
    out = np.zeros((T, dn.shape[1]))
    for t in range(T):
        slots = [(int(e), float(w[t, s] if w.dtype == np.float32 else _f32(w[t, s]))) for s, e in enumerate(ids[t])]
        if g is not None:
            slots.append((S - 1, 1.0 / (1.0 + np.exp(-float(_f32(g[t]))))))
        for e, ws in slots:
            h = _f32(gu[e]).astype(np.float64) @ xs[t]
            a = h[:I] / (1.0 + np.exp(-h[:I])) * h[I:] if act == "silu" else np.maximum(h, 0.0) ** 2
            out[t] += ws * (_f32(dn[e]).astype(np.float64) @ a)
    return out


def check_call(gate: Gate, rec_out: dict, L: dict, backends, routes, rng) -> None:
    """The call claim and decode == grouped at T = 2 (module docstring)."""
    S, E, shared, act, K = L["S"], L["E"], L["shared"], L["act"], L["K"]
    out = {"ts": [], "max_rel_vs_float64": 0.0}
    for T in TS:
        if routes is not None:
            ids = routes[rng.choice(routes.shape[0], T, replace=False)].astype(np.uint32)
        else:
            ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32)
        w = _bf16(rng.dirichlet(np.ones(K), size=T).astype(np.float32))
        x = _bf16(rng.standard_normal((T, L["H"])).astype(np.float32))
        g = _bf16(rng.standard_normal((T,)).astype(np.float32)) if shared else None
        args = (mx.array(x).view(mx.bfloat16), mx.array(ids), mx.array(w).view(mx.bfloat16),
                mx.array(g).view(mx.bfloat16) if shared else None)
        if T == 1:
            for fuse in (True, False):
                got = _u16(xr.decode(L["gu"], L["dn"], *args, act=act, fuse_combine=fuse))
                want = _u16(xr.decode(L["gu_t"], L["dn_t"], *args, act=act, fuse_combine=fuse))
                gate.equal(got, want, f"{L['name']} decode fuse={fuse}")
        else:
            for mma in backends:
                got = _u16(xr.grouped(L["gu"], L["dn"], *args, act=act, mma=mma))
                want = _u16(xr.grouped(L["gu_t"], L["dn_t"], *args, act=act, mma=mma))
                gate.equal(got, want, f"{L['name']} grouped T={T} {mma}")
        if T in (1, 2, 8):
            ref = _reference(L["gu_bits"], L["dn_bits"], act, L["I"], ids, w, x, g, S)
            rel = float(np.max(np.abs(_f32(got).astype(np.float64) - ref)) / (np.max(np.abs(ref)) + 1e-30))
            if rel > 2e-2:
                raise AssertionError(f"{L['name']} T={T}: the call is {rel:.4f} of its scale off a float64 call")
            out["max_rel_vs_float64"] = max(out["max_rel_vs_float64"], round(rel, 5))
        if T == 64:     # each token's grouped row against its decode (not claimed past T = 2: tile chunks)
            dec = np.stack([_u16(xr.decode(L["gu"], L["dn"], args[0][t:t + 1], args[1][t:t + 1], args[2][t:t + 1],
                                           args[3][t:t + 1] if shared else None, act=act))[0] for t in range(T)])
            u = _ulps(got, dec)
            out["decode_vs_grouped_T64"] = {"tokens_differ": int(np.sum(np.any(u != 0, axis=1))),
                                            "outputs_differ": round(float(np.mean(u != 0)), 6), "max_ulps": int(u.max())}
        if T == 2:      # each token's grouped row (every chunk <= 2 pairs) is its decode
            for t in range(2):
                one = _u16(xr.decode(L["gu"], L["dn"], args[0][t:t + 1], args[1][t:t + 1], args[2][t:t + 1],
                                     args[3][t:t + 1] if shared else None, act=act))
                if not np.array_equal(one[0], got[t]):
                    raise AssertionError(f"{L['name']}: token {t}'s decode != its grouped row at T = 2")
            out["decode_eq_grouped_T2"] = True
        out["ts"].append(T)
    if act == "relu2":
        # nemotron_h's router hands the combine fp32 weights (experts_radix._wf32: each slot's
        # y * w kept fp32): the same claims at T = 1 and 8, compressed == twin and the float64 bound
        out["fp32_weights_ts"] = []
        for T in (1, 8):
            ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32)
            w32 = (rng.dirichlet(np.ones(K), size=T) * 2.5).astype(np.float32)
            x = _bf16(rng.standard_normal((T, L["H"])).astype(np.float32))
            args = (mx.array(x).view(mx.bfloat16), mx.array(ids), mx.array(w32), None)
            if T == 1:
                for fuse in (True, False):
                    got = _u16(xr.decode(L["gu"], L["dn"], *args, act=act, fuse_combine=fuse))
                    want = _u16(xr.decode(L["gu_t"], L["dn_t"], *args, act=act, fuse_combine=fuse))
                    gate.equal(got, want, f"{L['name']} decode fp32 weights fuse={fuse}")
            else:
                for mma in backends:
                    got = _u16(xr.grouped(L["gu"], L["dn"], *args, act=act, mma=mma))
                    want = _u16(xr.grouped(L["gu_t"], L["dn_t"], *args, act=act, mma=mma))
                    gate.equal(got, want, f"{L['name']} grouped fp32 weights T={T} {mma}")
            ref = _reference(L["gu_bits"], L["dn_bits"], act, L["I"], ids, w32, x, None, S)
            rel = float(np.max(np.abs(_f32(got).astype(np.float64) - ref)) / (np.max(np.abs(ref)) + 1e-30))
            if rel > 2e-2:
                raise AssertionError(f"{L['name']} T={T} fp32 weights: the call is {rel:.4f} of its scale off "
                                     "a float64 call")
            out["max_rel_vs_float64"] = max(out["max_rel_vs_float64"], round(rel, 5))
            out["fp32_weights_ts"].append(T)
    if tile_radix.NAX in backends:
        # long prompts: one plan (plan_wide past the one-threadgroup plan's pairs), chunks of 32 (lgps 0)
        # and of up to 256 (the long program), compressed == twin, and near a float64 call at the first T
        out["long_ts"] = []
        for T in LONG_TS:
            if routes is not None:
                ids = routes[rng.choice(routes.shape[0], T, replace=routes.shape[0] < T)].astype(np.uint32)
            else:
                ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32)
            w = _bf16(rng.dirichlet(np.ones(K), size=T).astype(np.float32))
            x = _bf16(rng.standard_normal((T, L["H"])).astype(np.float32))
            g = _bf16(rng.standard_normal((T,)).astype(np.float32)) if shared else None
            args = (mx.array(x).view(mx.bfloat16), mx.array(ids), mx.array(w).view(mx.bfloat16),
                    mx.array(g).view(mx.bfloat16) if shared else None)
            for lgps in (0, xr.LGPS):
                got = _u16(xr.grouped(L["gu"], L["dn"], *args, act=act, mma=tile_radix.NAX, lgps=lgps))
                want = _u16(xr.grouped(L["gu_t"], L["dn_t"], *args, act=act, mma=tile_radix.NAX, lgps=lgps))
                gate.equal(got, want, f"{L['name']} grouped T={T} lgps={lgps}")
                if T == LONG_TS[0]:
                    ref = _reference(L["gu_bits"], L["dn_bits"], act, L["I"], ids, w, x, g, S)
                    rel = float(np.max(np.abs(_f32(got).astype(np.float64) - ref)) / (np.max(np.abs(ref)) + 1e-30))
                    if rel > 2e-2:
                        raise AssertionError(f"{L['name']} T={T} lgps={lgps}: the call is {rel:.4f} of its scale "
                                             "off a float64 call")
                    out["max_rel_vs_float64"] = max(out["max_rel_vs_float64"], round(rel, 5))
            out["long_ts"].append(T)
    rec_out["call"] = out


def layer_of(pack: str, meta: dict, layer: int):
    mods = meta["experts"]["modules"]
    name = next(k for k in mods if k.split(".")[2] == str(layer))
    blk = mods[name]
    recs = {p: pk.read_pack_tensor(pack, meta, r["tensor"]) for p, r in blk["records"].items()}
    files = {p: os.path.join(pack, meta["tensors"][r["tensor"]]) for p, r in blk["records"].items()}
    return name, blk, recs, files


def build(name: str, recs: dict, E: int, shared: bool, K: int) -> dict:
    gated = "gate_up_proj" in recs
    first = "gate_up_proj" if gated else "up_proj"
    S = E + int(shared)
    gu, dn = xr.record_resident(recs[first], S), xr.record_resident(recs["down_proj"], S)
    gu_b, dn_b = xr.record_bits(gu, S), xr.record_bits(dn, S)
    L = {"name": name, "S": S, "E": E, "shared": shared, "act": "silu" if gated else "relu2", "K": K, "gu": gu,
         "dn": dn, "gu_t": xr.record_twin(gu_b, like=gu), "dn_t": xr.record_twin(dn_b, like=dn),
         "gu_bits": np.array(gu_b), "dn_bits": np.array(dn_b), "H": gu["C"], "first": first,
         "I": gu["R"] // 2 if gated else gu["R"]}
    return L


def check_layer(gate: Gate, receipt: dict, L: dict, recs: dict, backends, routes, n_experts: int, n_oracle: int,
                rng) -> None:
    out = {"module": L["name"], "slots": L["S"], "shared": L["shared"], "act": L["act"], "K": L["K"],
           "shapes": {L["first"]: [L["gu"]["R"], L["gu"]["C"]], "down_proj": [L["dn"]["R"], L["dn"]["C"]]},
           "flags": {p: {"pair": r["pair"], "t24": r["t24"], "t24p": r.get("t24p", False)} for p, r in ((L["first"], L["gu"]), ("down_proj", L["dn"]))},
           "rows": {}, "invariance": {}}
    t0 = time.time()
    if recs is not None and n_oracle:
        ex = _spread(L["S"], n_oracle)
        out["oracle_experts"] = oracle_spot(recs[L["first"]], L["S"], mx.array(L["gu_bits"]), ex) + \
            oracle_spot(recs["down_proj"], L["S"], mx.array(L["dn_bits"]), ex)
    experts = _spread(L["S"], n_experts)
    c0 = gate.cases
    for part, res, twin, bits, act in ((L["first"], L["gu"], L["gu_t"], L["gu_bits"], L["act"]),
                                       ("down_proj", L["dn"], L["dn_t"], L["dn_bits"], "none")):
        check_rows(gate, out["rows"], part, res, twin, bits, act, backends, experts, rng)
        invariance(out["invariance"], part, res, backends, experts[len(experts) // 2], experts, rng)
    check_call(gate, out, L, backends, routes, rng)
    out["cases"] = gate.cases - c0
    out["seconds"] = round(time.time() - t0, 1)
    receipt["layers"].append(out)
    inv = "; ".join(f"{p}: gmc vs tile differ {100 * v[f'gmc_vs_tile_{backends[0]}']['differ']:.4f}% "
                    f"max {v[f'gmc_vs_tile_{backends[0]}']['max_ulps']} ulp" for p, v in out["invariance"].items())
    print(f"LAYER PASS {L['name']:40s} {out['shapes']} flags {out['flags']}  {out['cases']} cases, 0 mismatched; "
          f"bound max {max(r['bound_max'] for r in out['rows'].values()):.3f}; call vs float64 "
          f"{out['call']['max_rel_vs_float64']:.4f}; {inv} ({out['seconds']} s)", flush=True)


def vehicle(L: dict, K: int = 8, E: int = 32, I: int = 384, H: int = 1024) -> dict:
    """The MX2 vehicle's shapes cut from a gated layer's twin bits (module docstring)."""
    Isrc = L["I"]
    gu = np.concatenate([L["gu_bits"][:E, :I, :H], L["gu_bits"][:E, Isrc:Isrc + I, :H]], axis=1)
    dn = np.ascontiguousarray(L["dn_bits"][:E, :H, :I])
    recs = {}
    for part, b in (("gate_up_proj", gu), ("down_proj", dn)):
        p = rp.pack_array_radix(np.ascontiguousarray(b.reshape(-1, b.shape[-1])), "sip")
        if p is None:
            raise AssertionError(f"vehicle {part}: sip would expand")
        recs[part] = p
    return recs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--layers", default="24")
    ap.add_argument("--routes", default=None, help="a routes.npz (bench/moe_prefill_scope.py's) for the call claim")
    ap.add_argument("--route-layers", default=None, help="the routes' layer index per --layers entry (default: the same)")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--oracle", type=int, default=3, help="experts per record decoded by the CPU oracle too")
    ap.add_argument("--vehicle", action="store_true")
    ap.add_argument("--backends", default=None)
    ap.add_argument("--selftest", action="store_true", help="flip one bit; the gate must FAIL")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("MOE_EXPERTS_BITPIN FAIL: no Metal (exit 2)")
        return 2
    backends = a.backends.split(",") if a.backends else (
        [tile_radix.NAX, tile_radix.SG8] if tile_radix.nax_available() else [tile_radix.SG8])
    dev = mx.device_info()
    meta = json.load(open(os.path.join(a.pack, "meta.json")))
    receipt = {"bench": "moe_experts_bitpin_mlx", "device": dev.get("device_name"),
               "architecture": dev.get("architecture"), "mlx": mx.__version__, "backends": backends,
               "pack": os.path.basename(os.path.normpath(a.pack)), "hfRepo": meta.get("hfRepo"),
               "revision": meta.get("revision"), "profile": meta.get("profile"), "selftest": a.selftest,
               "t24": xr.T24, "t24p": xr.T24P, "gmc_max": xr.GMC_MAX, "chunk": xr.CHUNK, "lgps": xr.LGPS, "layers": [], "aligned": {}}
    print(f"device: {dev.get('device_name')} ({dev.get('architecture')})  mlx {mx.__version__}  backends {backends}  "
          f"pack {receipt['pack']}", flush=True)
    t0 = time.time()
    gate = Gate(a.selftest)
    rng = np.random.default_rng(243)
    layers = [int(v) for v in a.layers.split(",")]
    rlayers = [int(v) for v in a.route_layers.split(",")] if a.route_layers else layers
    try:
        for li, layer in enumerate(layers):
            name, blk, recs, files = layer_of(a.pack, meta, layer)
            for p, f in files.items():
                ok = xr.member_word_aligned(f)
                receipt["aligned"][f"{name}.{p}"] = ok
                if not ok:
                    raise AssertionError(f"{f}: rx_data does not start on a word (a slot read from the file would not)")
            E, shared = int(blk["experts"]), bool(blk.get("shared"))
            routes = None
            if a.routes:
                z = np.load(a.routes)
                routes = np.concatenate([np.asarray(z[k][rlayers[li]]) for k in z.files if k != "bench"]).astype(np.int64)
            K = routes.shape[1] if routes is not None else (8 if "gate_up_proj" in recs else 6)
            L = build(name, recs, E, shared, K)
            check_layer(gate, receipt, L, recs, backends, routes, a.experts, a.oracle, rng)
            if a.vehicle and li == 0 and L["act"] == "silu":
                vr = vehicle(L)
                V = build("vehicle (Marco-Nano shapes, cut from " + name + ")", vr, 32, False, 8)
                check_layer(gate, receipt, V, vr, backends, None, a.experts, a.oracle, rng)
                del V, vr
            del L, recs
        verdict, code = f"PASS {gate.cases} cases, 0 mismatched", 0
    except AssertionError as e:
        verdict, code = f"FAIL: {e}", 1
        receipt["error"] = str(e)
    except Exception as e:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        verdict, code = f"FAIL (error): {e!r}", 1
        receipt["error"] = repr(e)
    receipt["cases"], receipt["elements"] = gate.cases, gate.elems
    receipt["verdict"], receipt["seconds"] = verdict, round(time.time() - t0, 1)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1)
    print(f"MOE_EXPERTS_BITPIN {verdict}  (exit {code}, {receipt['seconds']} s)", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
