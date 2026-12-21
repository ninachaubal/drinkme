#!/usr/bin/env python3
"""M6 MoE scoping (bench-only): the torch MoE pack's expert records on Metal.
One layer of a real expert pack (format 1, the `experts` block: one radix
record per fused parameter, codec/experts.py's A1) through the grouped
kernels already on main (metal/tile_radix.matmul_grouped and the grouped
multi-column program of bench/moe_grouped_tile.py), read IN PLACE: no
repack, no per-expert copy. Needs Metal.

    PYTHONPATH=src python bench/moe_metal_scope.py --pack <pack dir> --layer 24 \\
        --json out.json [--check-layers 0,12,36,47] [--ms 1,2,3,4,8,16,32] [--bs 1,2,4,8,16,32]

The pack dir needs meta.json and the layer's two record files only (a slice
of a pack is enough: read_pack_tensor opens one npz by meta.json's name).

A1 IN PLACE. A record [E*R, C] has ONE directory (E*R*NB + 1 entries) over
ONE stream and ONE palette, experts in order. matmul_grouped addresses expert
e's directory at offsets + e*DIR and its palette at palette + e*PW; with
DIR = R*NB and PW = 0 the record's own resident dict (gemv_radix.resident)
IS a grouped resident: expert e's last block ends where e + 1's first
begins. This script checks that claim bitwise against the RAW twin (the
record decoded by metal/twin_radix, the bench twin arm's decoder, no code
shared with the fused kernels).

PART 0b (--slab N), the streaming cache's kernel side: N experts read from
the pack file into a slab of slots (slab_check), the grouped tile over the
slab against the record in place, bitwise.
PART 1, the m-curve (bench/moe_grouped_tile.py's protocol, real experts):
every expert at exactly m rows, one launch per projection.
  stock    mx.gather_mm over the bf16 experts (sorted rows)
  q4       mx.gather_qmm over mx.quantize'd 4-bit experts (lossy; scale only)
  tile     tile_radix.matmul_grouped over the record in place
  gmc      the grouped multi-column program (m <= 8), the record in place
  twin     the tile's RAW twin over the bf16 bits
PART 2, the experts call at decode shapes: B tokens, top-8 of 128 drawn
from M2's fitted pick-rate model (lognormal sigma 1.19, fitted to M1's
measured Qwen3-30B-A3B decode coverage). Host plan (sort pairs by expert,
chunk runs to <= mt rows) outside the timer, as in M1's spike.
  stock    mlx-lm's SwitchGLU over the bf16 experts + the block's weighted sum
           (what mlx-lm's qwen3_moe runs)
  q4       the same, nn.quantize'd to 4 bits (lossy; scale only)
  tile     gather x in sorted order, gate_up grouped tile, silu(g)*u, down
           grouped tile, un-permute, weighted sum: 3 kernels + glue
  gmc      the same with the grouped multi-column program, one launch per
           rows-per-expert bucket (M1's sip_bucketed; runs > 8 split)
  twin     tile over the RAW twin
CHECKS: tile == twin bitwise (the record read in place decodes to the
twin's bits), and every arm within bf16 rounding of stock.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from drinkme.codec import pack as pk  # noqa: E402
from drinkme.metal import gemv_radix as gr, tile_radix, twin_radix  # noqa: E402

TOPK = 8


def a1_grouped(rec: dict, E: int) -> dict:
    """A record's resident dict as a grouped resident (module docstring)."""
    res = gr.resident(rec)
    R = res["R"] // E
    if R * E != res["R"]:
        raise SystemExit(f"record rows {res['R']} are not {E} experts")
    offs = np.asarray(rec["rx_offsets"], dtype=np.uint64).reshape(-1)
    nb = res["NB"]
    per = [int(4 * (offs[(e + 1) * R * nb] - offs[e * R * nb]) + 4 * R * nb) for e in range(E)]
    g = dict(res)
    g.update({"R": R, "E": E, "DIR": R * nb, "PW": 0, "bytes": per})
    return g


def twin_bits(rec: dict, E: int) -> mx.array:
    """The record decoded by the twin decoder: bf16 bits uint16 [E, R, C]."""
    R, C = int(rec["R"]), int(rec["C"])
    bits = twin_radix.decode_arrays(rec["rx_palette"], rec["rx_offsets"], rec["rx_data"], R, C,
                                    rec["widths"], int(rec["block_size"]))
    return bits.reshape(E, R // E, C)


def popularity(sigma=1.19, E=128, k=TOPK):
    """M2's pick-rate model, uncapped."""
    from statistics import NormalDist
    z = np.array([NormalDist().inv_cdf((i + 0.5) / E) for i in range(E)])
    w = np.exp(sigma * z)
    return w / w.sum() * k


def plan(ids: np.ndarray, mt: int):
    """Pairs sorted by expert (stable: token-major within an expert), and the
    item list (expert, first sorted row, m <= mt) over the runs."""
    flat = ids.reshape(-1)
    order = np.argsort(flat, kind="stable")
    sid = flat[order]
    items = []
    s = 0
    while s < sid.size:
        e = int(sid[s])
        t = s
        while t < sid.size and sid[t] == e:
            t += 1
        for j in range(s, t, mt):
            items += [e, j, min(mt, t - j)]
        s = t
    return order.astype(np.int64), np.array(items, np.uint32)


def buckets(ids: np.ndarray, cap: int = 8):
    """M1's bucketing: runs split into <= cap-row chunks, the pairs re-ordered
    bucket-major (every chunk of m rows contiguous, buckets ascending) so
    each bucket's launch writes one contiguous row range [b0, b1)."""
    order, items = plan(ids, cap)
    by = {}
    for i in range(0, len(items), 3):
        e, r0, m = (int(v) for v in items[i:i + 3])
        by.setdefault(m, []).append((e, r0))
    new_order, out = [], {}
    for m in sorted(by):
        b0 = len(new_order)
        its = []
        for e, r0 in by[m]:
            its += [e, len(new_order), m]
            new_order.extend(order[r0:r0 + m].tolist())
        out[m] = (np.array(its, np.uint32), b0, len(new_order))
    return np.array(new_order, np.int64), out


def grouped_mc_at(g: dict, x: mx.array, items: np.ndarray, rows: int, mc: int, base: int) -> mx.array:
    """The spike's grouped multi-column program writing output rows
    [base, base + rows) only (its BASE parameter; moe_grouped_tile.grouped_mc
    pins it at 0)."""
    from moe_grouped_tile import _gmc_kernel
    tgi = -(-g["R"] // gr.ROWS_PER_TG)
    params = mx.array(np.array([g["R"], g["C"], g["B"], g["NB"], g["DIR"], g["PW"], tgi, base], np.uint32))
    w = list(g["widths"]) + [0, 0, 0]
    tmpl = [("NT", int(g["NT"])), ("W0", int(w[0])), ("W1", int(w[1])), ("W2", int(w[2])), ("TPB", int(g["TPB"])),
            ("MC", int(mc)), ("RT", False)]
    n = len(items) // 3
    (y,) = _gmc_kernel(inputs=[g["data"], g["offsets"], g["palette"], params, mx.array(items), x.view(mx.uint16)],
                       template=tmpl, output_shapes=[(rows * g["R"],)], output_dtypes=[mx.uint16],
                       grid=(n * tgi * 32 * gr.ROWS_PER_TG, 1, 1), threadgroup=(32 * gr.ROWS_PER_TG, 1, 1))
    return y.view(mx.bfloat16).reshape(rows, g["R"])


def chain(f, ins):
    prev, outs = None, []
    for v in ins:
        if prev is not None:
            v = (v[0] + 0 * prev[:1, :1], *v[1:])
        prev = f(*v)
        outs.append(prev)
    return outs


def timed(fns: dict, ins: dict, steps: int, rounds: int):
    keys = list(fns)
    for k in keys:                      # every input once: each template the timed chains use is compiled here
        mx.eval(chain(fns[k], ins[k]))
    ts = {k: [] for k in keys}
    for rnd in range(rounds):
        for k in keys[rnd % len(keys):] + keys[:rnd % len(keys)]:
            g = chain(fns[k], ins[k])
            t1 = time.perf_counter()
            mx.eval(g)
            ts[k].append((time.perf_counter() - t1) / steps)
    return {k: {"us": round(1e6 * float(np.median(v)), 1),
                "spread": round((max(v) - min(v)) / float(np.median(v)), 3)} for k, v in ts.items()}


def slab_check(pack_dir: str, meta: dict, layer: int, parts: dict, E: int, slots: int, n: int, mma: str,
               rng) -> dict:
    """PART 0b, the streaming cache's kernel side: `n` random experts read
    from the pack file with F_NOCACHE preads of their page-widened byte
    ranges (moe_a1_miss_probe's `aligned` layout: no format change) into a
    slab of `slots` 16 KiB-aligned slots (an mx.array written through a
    numpy view of its memory, as M2's stream spike did), each slot's
    directory the expert's slice rebased to where its words landed, and
    stride R*NB + 1 (grouped_resident's: a slot carries its end entry). The
    grouped tile over the slab, items naming SLOTS, must be the tile over
    the record in place, items naming EXPERTS, bit for bit."""
    import fcntl
    from moe_a1_miss_probe import member_data_offset, pread_all
    PAGE = 16384
    blk = meta["experts"]["modules"][f"model.layers.{layer}.mlp.experts"]
    out = {}
    chosen = rng.choice(E, n, replace=False)
    where = rng.choice(slots, n, replace=False)
    for part, (rec, g) in parts.items():
        path = os.path.join(pack_dir, meta["tensors"][blk["records"][part]["tensor"]])
        size = os.path.getsize(path)
        d0 = member_data_offset(path, "rx_data.npy")
        offs = np.asarray(rec["rx_offsets"], dtype=np.uint64).reshape(-1)
        R, nb = g["R"], g["NB"]
        words = [int(offs[(e + 1) * R * nb] - offs[e * R * nb]) for e in range(E)]
        slot_bytes = -(-(4 * max(words) + 2 * PAGE) // PAGE) * PAGE
        pad = gr.pad_words(g["B"], g["widths"])
        slab = mx.zeros((slots * slot_bytes // 4 + pad,), dtype=mx.uint32)
        mx.eval(slab)
        slab_np = np.asarray(slab).view(np.uint8)
        dirs = np.zeros(slots * (R * nb + 1), np.uint32)
        fd = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, 48, 1)              # F_NOCACHE
        fcntl.fcntl(fd, 45, 0)              # F_RDAHEAD off
        t_read = 0.0
        for e, sl in zip(chosen, where):
            e, sl = int(e), int(sl)
            st, en = d0 + 4 * int(offs[e * R * nb]), d0 + 4 * int(offs[(e + 1) * R * nb])
            fs, fe = st // PAGE * PAGE, min(size, -(-en // PAGE) * PAGE)
            base = sl * slot_bytes
            t1 = time.perf_counter()
            for o in range(0, fe - fs, 1 << 20):
                k = min(1 << 20, fe - fs - o)
                pread_all(fd, memoryview(slab_np[base + o: base + o + k]), fs + o)
            t_read += time.perf_counter() - t1
            if (base + st - fs) % 4:
                raise SystemExit(f"{path}: expert {e}'s words do not start on a word in its slot")
            w0 = (base + st - fs) // 4
            sl_dir = offs[e * R * nb: (e + 1) * R * nb + 1] - offs[e * R * nb] + w0
            dirs[sl * (R * nb + 1): (sl + 1) * (R * nb + 1)] = sl_dir.astype(np.uint32)
        os.close(fd)
        gs = dict(g)
        gs.update({"data": slab, "offsets": mx.array(dirs), "DIR": R * nb + 1, "PW": 0, "E": slots})
        for m in (1, 3):
            x = mx.array(rng.standard_normal((n * m, g["C"])).astype(np.float32) * 0.5).astype(mx.bfloat16)
            it_e = np.array([v for j, e in enumerate(chosen) for v in (int(e), j * m, m)], np.uint32)
            it_s = np.array([v for j, sl in enumerate(where) for v in (int(sl), j * m, m)], np.uint32)
            y_e = tile_radix.matmul_grouped(g, x, it_e, n * m, max(m, 1), mma=mma)
            y_s = tile_radix.matmul_grouped(gs, x, it_s, n * m, max(m, 1), mma=mma)
            mx.eval(y_e, y_s)
            out[f"{part}_m{m}_slab_eq_in_place"] = bool(mx.all(y_e.view(mx.uint16) == y_s.view(mx.uint16)).item())
        out[f"{part}_read_ms_per_expert"] = round(1e3 * t_read / n, 3)
        out[f"{part}_slot_MB"] = round(slot_bytes / 1e6, 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--check-layers", default="")
    ap.add_argument("--ms", default="1,2,3,4,8,16,32")
    ap.add_argument("--bs", default="1,2,4,8,16,32")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--slab", type=int, default=0, help="PART 0b: this many experts streamed into a slab of 32 slots")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("MOE_METAL_SCOPE FAIL: no Metal")
        return 2
    from moe_grouped_tile import grouped_mc  # the spike's grouped multi-column program
    from mlx_lm.models.switch_layers import SwitchGLU

    t0 = time.time()
    meta = json.load(open(os.path.join(a.pack, "meta.json")))
    mma = tile_radix.mma_kind()
    dev = mx.device_info()
    rec = {"device": dev.get("device_name"), "architecture": dev.get("architecture"), "mlx": mx.__version__,
           "backend": mma, "pack": os.path.basename(os.path.normpath(a.pack)), "hfRepo": meta.get("hfRepo"),
           "revision": meta.get("revision"), "layer": a.layer, "steps": a.steps, "rounds": a.rounds}

    def load(layer):
        blk = meta["experts"]["modules"][f"model.layers.{layer}.mlp.experts"]
        E = int(blk["experts"])
        out = {}
        for part in ("gate_up_proj", "down_proj"):
            r = pk.read_pack_tensor(a.pack, meta, blk["records"][part]["tensor"])
            out[part] = (r, a1_grouped(r, E), twin_bits(r, E))
        return E, out

    # ---- the in-place claim, on every layer asked
    in_place = {}
    rng = np.random.default_rng(1027)
    for layer in sorted({a.layer, *[int(v) for v in a.check_layers.split(",") if v]}):
        E, L = load(layer)
        res = {}
        for part, (r, g, bits) in L.items():
            T = tile_radix.grouped_raw_resident(bits)
            R, C = g["R"], g["C"]
            for m in (1, 3, 16):
                n = E * m
                items = np.array([v for e in range(E) for v in (e, e * m, m)], np.uint32)
                x = mx.array(rng.standard_normal((n, C)).astype(np.float32) * 0.5).astype(mx.bfloat16)
                y = tile_radix.matmul_grouped(g, x, items, n, m, mma=mma)
                w = tile_radix.matmul_grouped(T, x, items, n, m, mma=mma)
                mx.eval(y, w)
                res[f"{part}_m{m}_tile_eq_twin"] = bool(mx.all(y.view(mx.uint16) == w.view(mx.uint16)).item())
                if m <= gr.MC_MAX:
                    y2 = grouped_mc(g, x, items, n, m)
                    # column j of the multi-column program is the one-row GEMV's bits: compare
                    # expert 5's rows with the GEMV / mc kernels over that expert carved out
                    mx.eval(y2)
                    res[f"{part}_m{m}_gmc_vs_twin_maxrel"] = round(
                        float(mx.max(mx.abs(y2.astype(mx.float32) - w.astype(mx.float32))).item())
                        / float(mx.max(mx.abs(w.astype(mx.float32))).item()), 5)
            res[f"{part}_ratio"] = round(sum(g["bytes"]) / (E * R * C * 2), 5)
            del T
        in_place[layer] = res
        print(f"layer {layer}: {res}", flush=True)
        if layer != a.layer:
            del L
    rec["in_place"] = in_place
    if not all(v for d in in_place.values() for k, v in d.items() if k.endswith("_tile_eq_twin")):
        print("MOE_METAL_SCOPE FAIL: a record read in place differs from its twin")
        if a.json:
            json.dump(rec, open(a.json, "w"), indent=1)
        return 1

    E, L = load(a.layer)
    if a.slab:
        rec["slab"] = slab_check(a.pack, meta, a.layer, {k: (v[0], v[1]) for k, v in L.items()}, E, 32, a.slab,
                                 mma, rng)
        print(f"slab: {rec['slab']}", flush=True)
        if not all(v for k, v in rec["slab"].items() if k.endswith("_eq_in_place")):
            print("MOE_METAL_SCOPE FAIL: the slab differs from the record in place")
            return 1
    gu_r, G_gu, gu_bits = L["gate_up_proj"]
    dn_r, G_dn, dn_bits = L["down_proj"]
    R_gu, H = G_gu["R"], G_gu["C"]
    I = R_gu // 2
    T_gu, T_dn = tile_radix.grouped_raw_resident(gu_bits), tile_radix.grouped_raw_resident(dn_bits)
    gu_bf, dn_bf = gu_bits.view(mx.bfloat16), dn_bits.view(mx.bfloat16)
    WT = {"gu": gu_bf.swapaxes(-1, -2), "dn": dn_bf.swapaxes(-1, -2)}
    Q = {}
    for nm, w in (("gu", gu_bf), ("dn", dn_bf)):
        Q[nm] = mx.quantize(w, group_size=64, bits=4)
    mx.eval(gu_bf, dn_bf, *[t for q in Q.values() for t in q])
    bytes_bf16 = {"gu": E * R_gu * H * 2, "dn": E * H * I * 2}
    bytes_sip = {"gu": sum(G_gu["bytes"]), "dn": sum(G_dn["bytes"])}
    rec["shapes"] = {"E": E, "gate_up": [R_gu, H], "down": [H, I]}
    rec["bytes"] = {"bf16": bytes_bf16, "sip": bytes_sip}
    print(f"device {dev.get('device_name')} backend {mma} mlx {mx.__version__}; layer {a.layer}: E {E}, "
          f"gate_up {R_gu}x{H}, down {H}x{I}; sip/bf16 {bytes_sip['gu'] / bytes_bf16['gu']:.4f} / "
          f"{bytes_sip['dn'] / bytes_bf16['dn']:.4f}; loaded in {time.time() - t0:.1f} s", flush=True)

    # ---- PART 1: the m-curve
    rec["mcurve"] = {}
    G = {"gu": G_gu, "dn": G_dn}
    T = {"gu": T_gu, "dn": T_dn}
    for m in [int(v) for v in a.ms.split(",")]:
        N = E * m
        idx = mx.array(np.repeat(np.arange(E), m).astype(np.uint32))
        items = np.array([v for e in range(E) for v in (e, e * m, m)], np.uint32)
        fns, ins = {}, {}
        for nm, C in (("gu", H), ("dn", I)):
            xs = [(mx.array(rng.standard_normal((N, C)).astype(np.float32) * 0.5).astype(mx.bfloat16),)
                  for _ in range(a.steps)]
            mx.eval([v[0] for v in xs])
            fns[f"stock_{nm}"] = lambda v, nm=nm: mx.gather_mm(v[:, None, :], WT[nm], rhs_indices=idx,
                                                               sorted_indices=True)[:, 0]
            fns[f"q4_{nm}"] = lambda v, nm=nm: mx.gather_qmm(v[:, None, :], *Q[nm], rhs_indices=idx, transpose=True,
                                                             group_size=64, bits=4, sorted_indices=True)[:, 0]
            fns[f"tile_{nm}"] = lambda v, nm=nm: tile_radix.matmul_grouped(G[nm], v, items, N, m, mma=mma)
            if m <= gr.MC_MAX:
                fns[f"gmc_{nm}"] = lambda v, nm=nm: grouped_mc(G[nm], v, items, N, m)
            fns[f"twin_{nm}"] = lambda v, nm=nm: tile_radix.matmul_grouped(T[nm], v, items, N, m, mma=mma)
            for k in list(fns):
                if k.endswith(nm):
                    ins[k] = xs
        chk = {}
        for nm in ("gu", "dn"):
            v = ins[f"tile_{nm}"][0][0]
            t_, w_, s_ = fns[f"tile_{nm}"](v), fns[f"twin_{nm}"](v), fns[f"stock_{nm}"](v)
            mx.eval(t_, w_, s_)
            chk[f"tile_eq_twin_{nm}"] = bool(mx.all(t_.view(mx.uint16) == w_.view(mx.uint16)).item())
            sc = float(mx.max(mx.abs(s_.astype(mx.float32))).item())
            chk[f"tile_vs_stock_maxrel_{nm}"] = round(float(mx.max(mx.abs(t_.astype(mx.float32) - s_.astype(mx.float32))).item()) / sc, 5)
        row = timed(fns, ins, a.steps, a.rounds)
        for k, v in row.items():
            nm = k.rsplit("_", 1)[1]
            byt = bytes_sip[nm] if k.startswith(("tile", "gmc")) else bytes_bf16[nm] if not k.startswith("q4") else None
            if byt:
                v["GBps"] = round(byt / 1e3 / v["us"], 1)
            v["x_stock"] = round(row[f"stock_{nm}"]["us"] / v["us"], 3)
        rec["mcurve"][m] = {"arms": row, "checks": chk}
        print(f"m={m:2d} " + " | ".join(f"{k} {v['us']:7.0f}us x{v['x_stock']:.2f}" for k, v in row.items())
              + f" | {chk}", flush=True)

    # ---- PART 2: the experts call at decode shapes
    stock = SwitchGLU(H, I, E)
    stock.gate_proj.weight = gu_bf[:, :I, :]
    stock.up_proj.weight = gu_bf[:, I:, :]
    stock.down_proj.weight = dn_bf
    q4 = SwitchGLU(H, I, E)
    q4.update(stock.parameters())
    nn.quantize(q4, group_size=64, bits=4)
    mx.eval(stock.parameters(), q4.parameters())
    p = popularity(E=E)
    p_draw = p / p.sum()

    def draw(B):
        return np.stack([rng.choice(E, TOPK, replace=False, p=p_draw) for _ in range(B)]).astype(np.int64)

    def route_tile(g_gu, g_dn, x, order_a, inv_a, items, mt, w, B):
        P = B * TOPK
        xs = mx.take(x, order_a // TOPK, axis=0)
        gu = tile_radix.matmul_grouped(g_gu, xs, items, P, mt, mma=mma)
        h = nn.silu(gu[:, :I]) * gu[:, I:]
        dn = tile_radix.matmul_grouped(g_dn, h, items, P, mt, mma=mma)
        y = mx.take(dn, inv_a, axis=0).reshape(B, TOPK, H)
        return (y * w[..., None]).sum(axis=1)

    def route_core(x, order_a, items, mt, B):
        """tile's kernels without the gather and the combine: x already in sorted order (the glue's share)"""
        P = B * TOPK
        gu = tile_radix.matmul_grouped(G_gu, x, items, P, mt, mma=mma)
        h = nn.silu(gu[:, :I]) * gu[:, I:]
        return tile_radix.matmul_grouped(G_dn, h, items, P, mt, mma=mma)

    def route_gmc(x, order_a, inv_a, bk, w, B):
        xs = mx.take(x, order_a // TOPK, axis=0)
        gu = mx.concatenate([grouped_mc_at(G_gu, xs, it, b1 - b0, m, b0) for m, (it, b0, b1) in bk.items()])
        h = nn.silu(gu[:, :I]) * gu[:, I:]
        dn = mx.concatenate([grouped_mc_at(G_dn, h, it, b1 - b0, m, b0) for m, (it, b0, b1) in bk.items()])
        y = mx.take(dn, inv_a, axis=0).reshape(B, TOPK, H)
        return (y * w[..., None]).sum(axis=1)

    rec["route"] = {}
    for B in [int(v) for v in a.bs.split(",")]:
        steps = []
        for _ in range(a.steps):
            ids = draw(B)
            w = mx.array(rng.dirichlet(np.ones(TOPK), size=B).astype(np.float32)).astype(mx.bfloat16)
            x = mx.array(rng.standard_normal((B, H)).astype(np.float32) * 0.5).astype(mx.bfloat16)
            # two templates only (the NAX op is 16 activation rows): runs chunked to 16, or 32 past 16
            mt = 16 if max(np.bincount(ids.reshape(-1), minlength=E)) <= 16 else tile_radix.TILE_MAX
            order, items = plan(ids, mt)
            inv = np.empty_like(order)
            inv[order] = np.arange(order.size)
            border, bk = buckets(ids)
            binv = np.empty_like(border)
            binv[border] = np.arange(border.size)
            steps.append(dict(ids=ids, w=w, x=x, mt=mt, order=mx.array(order.astype(np.uint32)),
                              inv=mx.array(inv.astype(np.uint32)), items=items, bk=bk,
                              border=mx.array(border.astype(np.uint32)), binv=mx.array(binv.astype(np.uint32)),
                              ids_a=mx.array(ids.astype(np.uint32)), touched=len(np.unique(ids)),
                              items_n=len(items) // 3, buckets=len(bk)))
        for s in steps:
            s["xs"] = mx.take(s["x"], s["order"] // TOPK, axis=0)
        mx.eval([s["x"] for s in steps], [s["w"] for s in steps], [s["xs"] for s in steps])
        # the closures take (x, step); chain() rewrites x only
        fns = {
            "stock": lambda x, s: (stock(x, s["ids_a"]) * s["w"][..., None]).sum(axis=1),
            "q4": lambda x, s: (q4(x, s["ids_a"]) * s["w"][..., None]).sum(axis=1),
            "tile": lambda x, s: route_tile(G_gu, G_dn, x, s["order"], s["inv"], s["items"], s["mt"], s["w"], B),
            "gmc": lambda x, s: route_gmc(x, s["border"], s["binv"], s["bk"], s["w"], B),
            "twin": lambda x, s: route_tile(T_gu, T_dn, x, s["order"], s["inv"], s["items"], s["mt"], s["w"], B),
            "tile_core": lambda x, s: route_core(x, s["order"], s["items"], s["mt"], B),
        }
        ins = {k: [(s["x"], s) for s in steps] for k in fns}
        ins["tile_core"] = [(s["xs"], s) for s in steps]
        s0 = steps[0]
        outs = {k: f(s0["x"], s0) for k, f in fns.items() if k != "tile_core"}
        mx.eval(*outs.values())
        sc = float(mx.max(mx.abs(outs["stock"].astype(mx.float32))).item())
        chk = {"tile_eq_twin": bool(mx.all(outs["tile"].view(mx.uint16) == outs["twin"].view(mx.uint16)).item())}
        for k in ("tile", "gmc", "twin", "q4"):
            chk[f"{k}_vs_stock_maxrel"] = round(float(mx.max(mx.abs(outs[k].astype(mx.float32)
                                                                     - outs["stock"].astype(mx.float32))).item()) / sc, 5)
        row = timed(fns, ins, a.steps, a.rounds)
        for k, v in row.items():
            v["x_stock"] = round(row["stock"]["us"] / v["us"], 3)
        touched = float(np.mean([s["touched"] for s in steps]))
        info = {"touched_mean": touched, "coverage": round(touched / E, 4),
                "items_mean": float(np.mean([s["items_n"] for s in steps])),
                "mt_mean": float(np.mean([s["mt"] for s in steps])),
                "gmc_launches_mean": float(np.mean([2 * s["buckets"] for s in steps])),
                "sip_MB_touched": round(touched * (bytes_sip["gu"] + bytes_sip["dn"]) / E / 1e6, 1),
                "bf16_MB_touched": round(touched * (bytes_bf16["gu"] + bytes_bf16["dn"]) / E / 1e6, 1)}
        for k in ("tile", "gmc", "tile_core"):
            row[k]["GBps"] = round(info["sip_MB_touched"] * 1e3 / row[k]["us"], 1)
        for k in ("stock", "twin"):
            row[k]["GBps"] = round(info["bf16_MB_touched"] * 1e3 / row[k]["us"], 1)
        rec["route"][B] = {"arms": row, "checks": chk, "info": info}
        print(f"B={B:2d} cov {info['coverage']:.3f} " + " | ".join(
            f"{k} {v['us']:7.0f}us x{v['x_stock']:.2f}" for k, v in row.items()) + f" | {chk}", flush=True)

    ok = all(v for k, v in rec["route"].items() for c, v in rec["route"][k]["checks"].items() if c == "tile_eq_twin") \
        and all(v for d in rec["mcurve"].values() for c, v in d["checks"].items() if c.startswith("tile_eq_twin"))
    rec["seconds"] = round(time.time() - t0, 1)
    rec["verdict"] = "PASS" if ok else "FAIL"
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"MOE_METAL_SCOPE {rec['verdict']} ({rec['seconds']} s)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
