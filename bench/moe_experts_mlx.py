#!/usr/bin/env python3
"""The MoE experts call on Metal: metal/experts_radix over one
layer of a real expert pack against mlx-lm's bf16 experts, at decode and
small-batch shapes, with real routes replayed. Needs Metal.

    PYTHONPATH=src python bench/moe_experts_mlx.py --pack <pack dir or slice> --layer 24 \\
        --routes <routes.npz> --json out.json [--bs 1,2,4,8,16,32,64] [--steps 8] [--rounds 7] [--sweep]

The pack dir needs meta.json and the layer's two record files only (a slice
of a pack is enough). The family is read off meta.json's experts block: a
gate_up_proj record is a gated (SwiGLU) family, an up_proj record a non-gated
one (relu2: nemotron_h), and a `shared` module rides as the records' last slot.

ROUTES. --routes is a routes.npz of bench/moe_prefill_scope.py (one
[layers, T, K] int16 array per real-text sequence, the served model's own
routes, recorded on a gfx1151 machine): a batch of B is B tokens drawn at
random from all the sequences' tokens at --route-layer (default --layer),
without replacement — B independent streams decoding together. Without
--routes, or with --draw model, the routes are M2's fitted pick-rate model
(lognormal sigma 1.19 over the experts), as bench/moe_metal_scope.py drew
them. Routing weights are Dirichlet draws in bf16, the shared gate a normal
draw: they do not move the timing.

ARMS, per B (each one experts call: [B, H] in, [B, H] out, the k slots'
weighted sum included):
  switchglu  mlx-lm's SwitchGLU (SwitchMLP with relu2 for a non-gated family)
             over the bf16 experts, then the block's weighted sum; with a
             shared expert, + sigmoid(gate) * its bf16 MLP (mlx-lm's qwen3_5
             MoE block's arithmetic). What mlx-lm serves.
  gather_mm  the bf16 route at its best: the pairs sorted by expert on the
             device, ONE gather_mm over the stacked [gate; up] weight, the
             activation, gather_mm down, unsort, weighted sum.
  mx1        experts_radix.experts over the records read in place: decode at
             B = 1, grouped from 2.
  twin       the same launches over the raw bf16 (RAW).
  q4         switchglu nn.quantize'd to 4 bits (lossy: a scale, not a gate;
             gated families without a shared expert only).
--sweep adds the design arms (the numbers that chose the kernel):
  dec3       B = 1: down per pair, then combine() (three launches, not two)
  dec16      B = 1: decode's down with 16 output rows a threadgroup, each SIMD
             group looping over the slots (mx1's splits the slots across SIMD
             groups, two rows a threadgroup; the same bits)
  grp        B = 1: the grouped program at one token (plan, gather, five launches)
  gmax0/1/3/4  B >= 2: chunks of at most N pairs take the multi-column
             program (0: the tile for every chunk); mx1 is gmax 2
  sg8        B >= 3: the tile on simdgroup_matrix (the backend off the M5 family)
  tileon     B = 2: the tile compiled in though no chunk takes it (its
             threadgroup memory reserved for the multi-column program's
             threadgroups: the occupancy cost of one launch, two programs)
  plan/gu/dn  B >= 2: the plan alone; plan + gather + gate_up; + down (the
             combine is the rest): the parts' cost

TIMING is bench/moe_metal_scope.py's: S chained steps (step s + 1's x waits
on step s's output), only mx.eval timed, `--rounds` rounds with the arm order
rotated, the median kept and the spread recorded. HOST is the graph build of
one call (no eval), the median over the steps: what a layer costs the
Python side per call.

CHECKS at every B: mx1 == twin bitwise; every arm within bf16 rounding of
switchglu (max |difference| over max |output|). The VERDICT line is the
MX1 gate on this layer: mx1 >= 1.25x switchglu at B = 1 and >= 1.5x at
B = 8, 16, 32 (the brief's; take it over >= 3 runs).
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
import mlx.nn as nn  # noqa: E402

from drinkme.codec import pack as pk  # noqa: E402
from drinkme.metal import experts_radix as xr, tile_radix  # noqa: E402

GATE_B1, GATE_MID, MID = 1.25, 1.5, (8, 16, 32)
PARTS = ("plan", "gu", "dn", "null", "dgu", "ddn", "ddn16", "ddn_rp2", "ddn_rp4", "ddn_rp8", "all_gu", "all_dn")   # sweep arms that are not a whole call


def popularity(E: int, k: int, sigma: float = 1.19) -> np.ndarray:
    """M2's pick-rate model (bench/moe_metal_scope.py's), as draw probabilities."""
    from statistics import NormalDist
    z = np.array([NormalDist().inv_cdf((i + 0.5) / E) for i in range(E)])
    w = np.exp(sigma * z)
    return w / w.sum()


def load_layer(pack: str, layer: int):
    """(meta block, family info, {part: record dict}) for one layer's experts."""
    meta = json.load(open(os.path.join(pack, "meta.json")))
    mods = meta["experts"]["modules"]
    name = next(k for k in mods if k.split(".")[2] == str(layer))
    blk = mods[name]
    recs = {part: pk.read_pack_tensor(pack, meta, r["tensor"]) for part, r in blk["records"].items()}
    gated = "gate_up_proj" in recs
    shared = bool(blk.get("shared"))
    E = int(blk["experts"])
    info = {"module": name, "experts": E, "shared": shared, "slots": E + int(shared), "gated": gated,
            "act": "silu" if gated else "relu2", "hfRepo": meta.get("hfRepo"), "revision": meta.get("revision"),
            "profile": meta.get("profile"),
            "aligned": {part: xr.member_word_aligned(os.path.join(pack, meta["tensors"][r["tensor"]]))
                        for part, r in blk["records"].items()}}
    return info, recs


def draw_routes(a, rng, info, K: int):
    """A draw(B) -> ids [B, K] (module docstring, ROUTES)."""
    E = info["experts"]
    if a.routes and a.draw == "replay":
        z = np.load(a.routes)
        L = a.route_layer if a.route_layer is not None else a.layer
        seqs = [np.asarray(z[k][L]) for k in z.files if k != "bench"]
        pool = np.concatenate(seqs, axis=0).astype(np.int64)
        if pool.shape[1] != K:
            raise SystemExit(f"--routes has top-{pool.shape[1]}, the layer wants {K}")

        def draw(B):
            return pool[rng.choice(pool.shape[0], B, replace=False)]
        return draw, {"routes": os.path.basename(a.routes), "route_layer": L, "tokens": int(pool.shape[0]),
                      "sequences": len(seqs)}
    p = popularity(E, K)

    def draw(B):
        return np.stack([rng.choice(E, K, replace=False, p=p) for _ in range(B)]).astype(np.int64)
    return draw, {"routes": "model (lognormal sigma 1.19)"}


def chain(f, steps):
    """S steps, step s + 1's input waiting on step s's output (an arm whose
    input is not x names it: f.key)."""
    key = getattr(f, "key", "x")
    prev, outs = None, []
    for s in steps:
        x = s[key] if prev is None else s[key] + (0 * prev.reshape(-1)[:1]).astype(s[key].dtype)
        prev = f(x, s)
        outs.append(prev)
    return outs


def keyed(f, key):
    f.key = key
    return f


def timed(fns: dict, steps: list, rounds: int) -> dict:
    keys = list(fns)
    for k in keys:                      # every step once: each template a chain uses compiles here
        mx.eval(chain(fns[k], steps))
    ts = {k: [] for k in keys}
    host = {k: [] for k in keys}
    for rnd in range(rounds):
        for k in keys[rnd % len(keys):] + keys[:rnd % len(keys)]:
            t0 = time.perf_counter()
            g = chain(fns[k], steps)
            t1 = time.perf_counter()
            mx.eval(g)
            ts[k].append((time.perf_counter() - t1) / len(steps))
            host[k].append((t1 - t0) / len(steps))
    return {k: {"us": round(1e6 * float(np.median(v)), 1),
                "spread": round((max(v) - min(v)) / float(np.median(v)), 3),
                "host_us": round(1e6 * float(np.median(host[k])), 1)} for k, v in ts.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--routes", default=None)
    ap.add_argument("--route-layer", type=int, default=None)
    ap.add_argument("--draw", choices=("replay", "model"), default="replay")
    ap.add_argument("--bs", default="1,2,4,8,16,32,64")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--no-q4", action="store_true")
    ap.add_argument("--seed", type=int, default=243)
    ap.add_argument("--k", type=int, default=0, help="routed slots per token (default: the routes', else 8 / 6)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("MOE_EXPERTS_MLX FAIL: no Metal")
        return 2
    from mlx_lm.models.switch_layers import SwitchGLU, SwitchMLP

    t0 = time.time()
    info, recs = load_layer(a.pack, a.layer)
    mma = tile_radix.mma_kind()
    dev = mx.device_info()
    S, E, act = info["slots"], info["experts"], info["act"]
    first = "gate_up_proj" if info["gated"] else "up_proj"
    gu, dn = xr.record_resident(recs[first], S), xr.record_resident(recs["down_proj"], S)
    gu_bits, dn_bits = xr.record_bits(gu, S), xr.record_bits(dn, S)
    gu_t, dn_t = xr.record_twin(gu_bits), xr.record_twin(dn_bits)
    H, R1 = gu["C"], gu["R"]
    I = R1 // 2 if info["gated"] else R1
    bytes_sip = {p: int(r["rx_data"].nbytes + r["rx_offsets"].nbytes) for p, r in recs.items()}
    bytes_bf16 = {first: S * R1 * H * 2, "down_proj": S * H * I * 2}
    del recs
    gu_bf, dn_bf = gu_bits.view(mx.bfloat16), dn_bits.view(mx.bfloat16)
    rng = np.random.default_rng(a.seed)

    # ---- the stock modules over the twin's bits (views: one bf16 copy of the layer)
    if info["gated"]:
        stock = SwitchGLU(H, I, E)
        stock.gate_proj.weight = gu_bf[:E, :I, :]
        stock.up_proj.weight = gu_bf[:E, I:, :]
        stock.down_proj.weight = dn_bf[:E]
    else:
        stock = SwitchMLP(H, I, E, activation=nn.relu2)
        stock.fc1.weight = gu_bf[:E]
        stock.fc2.weight = dn_bf[:E]
    q4 = None
    if info["gated"] and not info["shared"] and not a.no_q4:
        q4 = SwitchGLU(H, I, E)
        q4.update(stock.parameters())
        nn.quantize(q4, group_size=64, bits=4)
        mx.eval(q4.parameters())
    W_gu_T, W_dn_T = gu_bf[:E].swapaxes(-1, -2), dn_bf[:E].swapaxes(-1, -2)
    if info["shared"]:
        sh_gu, sh_dn = gu_bf[E], dn_bf[E]          # the shared expert's [gate; up] and down
    mx.eval(gu_bf, dn_bf)

    def stock_call(mod, x, s):
        y = (mod(x, s["ids_a"]) * s["w"][..., None]).sum(axis=-2)
        if info["shared"]:
            g = x @ sh_gu.T
            hsh = nn.silu(g[:, :I]) * g[:, I:]
            y = y + mx.sigmoid(s["g"])[:, None] * (hsh @ sh_dn.T)
        return y

    def gather_call(x, s):
        B = x.shape[0]
        k = s["ids_a"].shape[1]
        flat = s["ids_a"].reshape(-1)
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        idx = flat[order]
        xs = mx.take(x, order // k, axis=0)[:, None, :]
        h = mx.gather_mm(xs, W_gu_T, rhs_indices=idx, sorted_indices=True)
        h = nn.silu(h[..., :I]) * h[..., I:] if info["gated"] else nn.relu2(h)
        y = mx.gather_mm(h, W_dn_T, rhs_indices=idx, sorted_indices=True)[:, 0]
        y = mx.take(y, inv, axis=0).reshape(B, k, H)
        y = (y * s["w"][..., None]).sum(axis=1)
        if info["shared"]:
            g = x @ sh_gu.T
            hsh = nn.silu(g[:, :I]) * g[:, I:]
            y = y + mx.sigmoid(s["g"])[:, None] * (hsh @ sh_dn.T)
        return y

    def mx1(x, s, g=gu, d=dn, route=None, **kw):
        """experts_radix's call: xr.experts (its own route by T), or `route` forced with the sweep's knobs."""
        sgate = s["g"] if info["shared"] else None
        if route is None and not kw:
            return xr.experts(g, d, x, s["ids_a"], s["w"], sgate, act=act)
        fn = xr.decode if (route or ("decode" if x.shape[0] == 1 else "grouped")) == "decode" else xr.grouped
        return fn(g, d, x, s["ids_a"], s["w"], sgate, act=act, **kw)

    def dec_gu(x, s):
        ids = s["ids_a"]
        k = int(ids.shape[1])
        sched = ids.reshape(-1)
        return xr.rows_launch(gu, x, sched, None, nch=k + int(info["shared"]), out_rows=k + int(info["shared"]),
                              act=act, dec=True, x0=True, K=k, NE=S - 1 if info["shared"] else 0, tile=False, gmax=1)

    def dec_dn(h, s, split=None, rp=None):
        sgate = s["g"] if info["shared"] else None
        return xr.decode_down(dn, h, s["ids_a"], s["w"], sgate, split=split, rp=rp)

    all1 = mx.array(np.array([v for e in range(S) for v in (e, e, 1)] + [0] * 8, np.uint32))

    def parts(x, s, upto):
        ids = s["ids_a"]
        order, tok, chunks, nch = xr.plan(ids, S, info["shared"])
        if upto == "plan":
            return order
        T = x.shape[0]
        P = T * (ids.shape[1] + int(info["shared"]))
        xs = mx.take(x, tok[:P], axis=0)
        tl = T > xr.GMC_MAX
        h = xr.rows_launch(gu, xs, chunks, order, nch=nch, out_rows=P, act=act, tile=tl)
        if upto == "gu":
            return h
        return xr.rows_launch(dn, h, chunks, order, nch=nch, out_rows=P, act="none", os_=True, tile=tl)

    if a.k:
        K = a.k
    elif a.routes:
        z = np.load(a.routes)
        K = int(z[[f for f in z.files if f != "bench"][0]].shape[-1])
    else:
        K = 8 if info["gated"] else 6
    draw, rinfo = draw_routes(a, rng, info, K)
    rec = {"bench": "moe_experts_mlx", "device": dev.get("device_name"), "architecture": dev.get("architecture"),
           "mlx": mx.__version__, "backend": mma, "pack": os.path.basename(os.path.normpath(a.pack)),
           "layer": a.layer, **info, "H": H, "I": I, "shapes": {first: [R1, H], "down_proj": [H, I]},
           "ratio": {p: round(bytes_sip[p] / bytes_bf16[p], 5) for p in bytes_sip}, "steps": a.steps,
           "rounds": a.rounds, "K": K, "route_draw": rinfo, "B": {}}
    gates = {}
    for B in [int(v) for v in a.bs.split(",")]:
        steps = []
        for _ in range(a.steps):
            ids = draw(B)
            w = mx.array(rng.dirichlet(np.ones(K), size=B).astype(np.float32)).astype(mx.bfloat16)
            x = mx.array(rng.standard_normal((B, H)).astype(np.float32) * 0.5).astype(mx.bfloat16)
            g = mx.array(rng.standard_normal((B,)).astype(np.float32)).astype(mx.bfloat16)
            steps.append({"x": x, "w": w, "g": g, "ids_a": mx.array(ids.astype(np.uint32)), "ids": ids})
        if B == 1 and a.sweep:
            for s in steps:
                s["h"] = dec_gu(s["x"], s)
                s["xall"] = mx.array(rng.standard_normal((S, H)).astype(np.float32) * 0.5).astype(mx.bfloat16)
                s["hall"] = mx.array(rng.standard_normal((S, I)).astype(np.float32) * 0.1).astype(mx.bfloat16)
        mx.eval([[v for k, v in s.items() if isinstance(v, mx.array)] for s in steps])
        fns = {"switchglu": lambda x, s: stock_call(stock, x, s), "gather_mm": gather_call, "mx1": mx1,
               "twin": lambda x, s: mx1(x, s, gu_t, dn_t)}
        if q4 is not None:
            fns["q4"] = lambda x, s: stock_call(q4, x, s)
        if a.sweep:
            if B == 1:
                fns["dec3"] = lambda x, s: mx1(x, s, fuse_combine=False)
                fns["grp"] = lambda x, s: mx1(x, s, route="grouped")
                # the parts: the chain alone; gate_up alone; down + combine alone over a fixed h;
                # every expert at one row in one launch (the m-curve's shape) for each record
                fns["null"] = lambda x, s: x + 0
                fns["dgu"] = lambda x, s: dec_gu(x, s)
                fns["ddn"] = keyed(lambda h, s: dec_dn(h, s), "h")
                fns["ddn16"] = keyed(lambda h, s: dec_dn(h, s, False), "h")
                for rp in (2, 4, 8):
                    fns[f"ddn_rp{rp}"] = keyed(lambda h, s, rp=rp: dec_dn(h, s, rp=rp), "h")
                fns["dec16"] = lambda x, s: xr.decode_down(dn, dec_gu(x, s), s["ids_a"], s["w"],
                                                           s["g"] if info["shared"] else None, split=False)
                fns["all_gu"] = keyed(lambda v, s: xr.rows_launch(gu, v, all1, all1, nch=S, out_rows=S, act=act,
                                                                    tile=False, gmax=1), "xall")
                fns["all_dn"] = keyed(lambda v, s: xr.rows_launch(dn, v, all1, all1, nch=S, out_rows=S, tile=False,
                                                                    gmax=1), "hall")
            else:
                for gm in (0, 1, 3, 4):
                    fns[f"gmax{gm}"] = lambda x, s, gm=gm: mx1(x, s, gmax=gm)
                if B >= 3 and mma != tile_radix.SG8:
                    fns["sg8"] = lambda x, s: mx1(x, s, mma=tile_radix.SG8)
                if B == 2:
                    fns["tileon"] = lambda x, s: mx1(x, s, tile=True)
                for up in ("plan", "gu", "dn"):
                    fns[up] = lambda x, s, up=up: parts(x, s, up)
        # checks on the first step
        s0 = steps[0]
        outs = {k: f(s0["x"], s0) for k, f in fns.items() if not hasattr(f, "key") and k not in PARTS}
        mx.eval(*outs.values())
        ref = outs["switchglu"].astype(mx.float32)
        sc = float(mx.max(mx.abs(ref)).item())
        eq = []
        for s in steps:
            y, yt = mx1(s["x"], s), mx1(s["x"], s, gu_t, dn_t)
            mx.eval(y, yt)
            eq.append(bool(mx.all(y.view(mx.uint16) == yt.view(mx.uint16)).item()))
        chk = {"mx1_eq_twin": all(eq), "steps_checked": len(eq)}
        if B == 1 and a.sweep:
            base = dec_dn(s0["h"], s0)
            for rp in (2, 4, 8):
                v = dec_dn(s0["h"], s0, rp=rp)
                mx.eval(base, v)
                chk[f"ddn_rp{rp}_eq_ddn"] = bool(mx.all(v.view(mx.uint16) == base.view(mx.uint16)).item())
        for k, v in outs.items():
            if k != "switchglu":
                chk[f"{k}_vs_switchglu_maxrel"] = round(float(mx.max(mx.abs(v.astype(mx.float32) - ref)).item()) / sc, 5)
        row = timed(fns, steps, a.rounds)
        for k, v in row.items():
            v["x_switchglu"] = round(row["switchglu"]["us"] / v["us"], 3)
            v["x_gather_mm"] = round(row["gather_mm"]["us"] / v["us"], 3)
        touched = float(np.mean([len(np.unique(s["ids"])) for s in steps])) + int(info["shared"])
        mb_sip = touched * sum(bytes_sip.values()) / S / 1e6
        mb_bf16 = touched * sum(bytes_bf16.values()) / S / 1e6
        for k in ("mx1",):
            row[k]["GBps"] = round(mb_sip * 1e3 / row[k]["us"], 1)
        for k in ("switchglu", "gather_mm", "twin"):
            row[k]["GBps"] = round(mb_bf16 * 1e3 / row[k]["us"], 1)
        rec["B"][B] = {"arms": row, "checks": chk,
                       "info": {"touched_mean": round(touched, 2), "coverage": round(touched / S, 4),
                                "sip_MB": round(mb_sip, 1), "bf16_MB": round(mb_bf16, 1)}}
        gates[B] = row["mx1"]["x_switchglu"]
        print(f"B={B:2d} touched {touched:6.1f}  " + " | ".join(
            f"{k} {v['us']:7.0f}us x{v['x_switchglu']:.2f}" for k, v in row.items())
            + f" | mx1 host {row['mx1']['host_us']:.0f}us | {chk}", flush=True)
    ok_bits = all(b["checks"]["mx1_eq_twin"] for b in rec["B"].values())
    fails = []
    if 1 in gates and gates[1] < GATE_B1:
        fails.append(f"B=1 {gates[1]:.3f}x < {GATE_B1}x")
    fails += [f"B={b} {gates[b]:.3f}x < {GATE_MID}x" for b in MID if b in gates and gates[b] < GATE_MID]
    rec["gates"] = {"B1_min": GATE_B1, "B8_32_min": GATE_MID, "x_switchglu": gates, "misses": fails}
    rec["seconds"] = round(time.time() - t0, 1)
    rec["verdict"] = ("PASS" if ok_bits and not fails else
                      "FAIL" if not ok_bits else "GATE MISS: " + "; ".join(fails))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"MOE_EXPERTS_MLX {rec['verdict']} (bits {'equal' if ok_bits else 'DIFFER'}; {rec['seconds']} s)", flush=True)
    return 0 if ok_bits and not fails else 1


if __name__ == "__main__":
    sys.exit(main())
