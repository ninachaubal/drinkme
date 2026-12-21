#!/usr/bin/env python3
"""MoE prefill options, estimated from measured pieces (CPU, no torch):

    python bench/moe_prefill_roofline.py --model lightning:<scope dir>:<anatomy.json> \\
        [--model qwen:<scope dir>:<anatomy.json>] [--json out.json]

Inputs are bench/moe_prefill_scope.py's out dir (scope.json: the in-situ
forward walls and experts / record-decode times per T; routes.npz: every
layer's real routes) and bench/moe_prefill_anatomy.py's receipt for one of
its layers (walls, decoder rates, transformers' forward glue, GEMM rates).
Every option is per forward, summed over the layers from each layer's own
routes at T (the in-situ sequence's: `bench` or `concat-0`); the forward's
non-expert time (its wall minus its experts) is held at the measured value.

  served      measured: the per-pair GEMV route below the switch
              (prefill_min, 128), the transient route from it
  transient   measured, the transient route at every T (record decode +
              transformers' grouped_mm forward over it); the options below
              replace pieces of it
  touched     a touched-only decode: the record decode times the touched
              experts' payload fraction (decode time is linear in experts
              decoded: the anatomy's `subset`), the forward unchanged
  gg          a single-launch grouped bf16 GEMM over the (whole) transient in
              place of transformers' per-expert fallback: decode unchanged;
              GEMM low = max(touched bf16 bytes / read wall, FLOPs / the
              faster measured MMA rate), high = the sum over touched experts
              of the per-expert Triton tl.dot probe at that expert's m (one
              launch each: no cross-expert occupancy), each + the measured
              glue (the forward's non-GEMM kernels at T)
  touched+gg  both
  groupedmc   (with --model's fourth field, bench/moe_prefill_anatomy.py's
              groupedmc receipt) the grouped multi-column route measured on
              the anatomy's layer at its real routes (concat-0), per layer
              times the layers: each touched expert's tokens in chunks of
              <= 8, each chunk one gemv_mc per record
  fused       decode-in-grouped-GEMM over the compressed records: low =
              max(touched compressed bytes / read wall, decode ALU + MMA)
              with the decode once per expert (weight-stationary), the
              decoder's no-write ALU rate (the gemv_mc M-curve's intercept)
              and the faster MMA rate; high = the same with each token tile
              of BM = --bm rows re-decoding (and re-reading) its expert, a
              1.5x staging factor on the decode ALU (decoded bits through LDS
              into the MMA operand layout) and the Triton probe's MMA rate;
              each + the glue
The decode ALU time and the MMA time are added, not overlapped (on RDNA3.5
the matrix instructions issue from the same SIMDs as the decoder's).
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


def interp(curve: dict[int, float], m: float) -> float:
    """Time at m rows off a measured {m: ms} curve: flat below the first
    point, linear between points, proportional past the last."""
    ms = sorted(curve)
    if m <= ms[0]:
        return curve[ms[0]]
    if m >= ms[-1]:
        return curve[ms[-1]] * m / ms[-1]
    for a, b in zip(ms, ms[1:]):
        if a <= m <= b:
            return curve[a] + (curve[b] - curve[a]) * (m - a) / (b - a)
    raise AssertionError


def model_inputs(scope_dir: str, anatomy: str) -> dict:
    sc = json.load(open(os.path.join(scope_dir, "scope.json")))
    an = json.load(open(anatomy))
    words = json.load(open(os.path.join(scope_dir, "expert_words.json")))
    routes = np.load(os.path.join(scope_dir, "routes.npz"))
    E, L = int(sc["E"]), int(sc["layers"])
    p0, p1 = sc["params"]
    w_gu, w_dn = sc["R_gu"] * sc["H"], sc["H"] * sc["I"]  # weights per expert per record
    read_wall = max(v["GB_s"] for k, v in an["wall"].items() if "read" in k)
    # the decoder's ALU time per record with nothing written, nothing re-read:
    # gemv_mc's M = 4 and 8 points (past the read wall: ALU-bound), extrapolated to M = 0
    t0 = {}
    for p in (p0, p1):
        pts = {r["M"]: r["ms"] for r in an["nowrite"] if r["param"] == p and r["kind"] == "radix"}
        slope = (pts[8] - pts[4]) / 4
        t0[p] = pts[4] - 4 * slope
    dot = {p: {r["m"]: r["ms"] for r in an["dot"] if r["param"] == p} for p in (p0, p1)}
    gemm = {p: {r["m"]: r["ms"] for r in an["gemm"] if r.get("param") == p} for p in (p0, p1)}
    p_dot = min(2 * 1024 * (w_gu + w_dn) / ((dot[p0][1024] + dot[p1][1024]) * 1e9), 1e9)  # TFLOPS at m 1024
    p_hip = max(r["TFLOPS"] for r in an["gemm"] if "TFLOPS" in r and r.get("param"))
    glue = {}
    for r in an["forward"]:
        if r["seq"] != "bench":
            glue[r["T"]] = (r["device_busy_ms"] - r["gemm_like_ms"])
    insitu = {}
    for r in sc["insitu"]:
        if r["route"] == "prefill":
            insitu[(r["T"], r["seq"])] = r
    dec_route = {(r["T"], r["seq"]): r for r in sc["insitu"] if r["route"] == "decode"}
    # per-expert compressed bytes of both records, per layer
    cbytes = [np.array([sum(ws) for ws in zip(*words[n].values())][:E], dtype=np.float64) * 4 for n in sc["names"]]
    return dict(sc=sc, an=an, E=E, L=L, k=None, p=(p0, p1), w=(w_gu, w_dn), read_wall=read_wall, t0=t0,
                dot=dot, gemm=gemm, p_dot=p_dot, p_hip=p_hip, glue=glue, insitu=insitu, dec_route=dec_route,
                routes=routes, cbytes=cbytes)


def options(mi: dict, T: int, seq: str, bm: int) -> dict:
    E, L = mi["E"], mi["L"]
    p0, p1 = mi["p"]
    w_gu, w_dn = mi["w"]
    r = mi["routes"][seq][:, :T]
    k = r.shape[2]
    ins = mi["insitu"][(T, seq)]
    experts, decode = ins["experts_s"], ins["decode_s"]
    nonexp = ins["profiled_wall_s"] - experts  # the same (profiled) forward's
    bw = mi["read_wall"] * 1e9
    glue = mi["glue"].get(T, 0.0) / 1e3
    t0e = (mi["t0"][p0] + mi["t0"][p1]) / 1e3 / E  # decode ALU seconds per expert, both records
    flops_e = 2 * (w_gu + w_dn)  # per token routed to an expert
    tot = {"touched": 0.0, "gg_lo": 0.0, "gg_hi": 0.0, "fused_lo": 0.0, "fused_hi": 0.0}
    cov = []
    for li in range(L):
        cnt = np.bincount(r[li].reshape(-1).astype(np.int64), minlength=E)[:E]
        t = cnt > 0
        m = cnt[t]
        cb = mi["cbytes"][li]
        frac = cb[t].sum() / cb.sum()
        cov.append(frac)
        dec_l = decode / L
        tot["touched"] += dec_l * frac + (experts - decode) / L
        F = flops_e * cnt.sum()
        bf16_touched = 2 * (w_gu + w_dn) * t.sum()
        gg_lo = max(bf16_touched / bw, F / (mi["p_hip"] * 1e12)) + glue
        gg_hi = sum(interp(mi["dot"][p0], x) + interp(mi["dot"][p1], x) for x in m) / 1e3 + glue
        tot["gg_lo"] += dec_l + gg_lo
        tot["gg_hi"] += dec_l + gg_hi
        tiles = np.ceil(m / bm)
        f_lo = max(cb[t].sum() / bw, t0e * t.sum() + F / (mi["p_hip"] * 1e12)) + glue
        f_hi = max((cb[t] * tiles).sum() / bw, 1.5 * t0e * tiles.sum() + F / (mi["p_dot"] * 1e12)) + glue
        tot["fused_lo"] += f_lo
        tot["fused_hi"] += f_hi
        tot.setdefault("touched_gg_lo", 0.0)
        tot.setdefault("touched_gg_hi", 0.0)
        tot["touched_gg_lo"] += dec_l * frac + gg_lo
        tot["touched_gg_hi"] += dec_l * frac + gg_hi
    out = {"T": T, "seq": seq, "today_wall_s": ins["wall_s"], "today_experts_s": experts, "decode_s": decode,
           "nonexp_s": round(nonexp, 4), "coverage_bytes": round(float(np.mean(cov)), 4)}
    dr = mi["dec_route"].get((T, seq))
    if dr:
        out["decode_route_wall_s"] = dr["wall_s"]
    # what serves T today: the per-pair GEMV route below the switch, the transient from it
    served = dr["wall_s"] if dr and T < int(mi["sc"]["prefill_min_default"]) else ins["wall_s"]
    out["served_wall_s"] = served
    out["served_tok_s"] = round(T / served, 1)
    for kk, v in tot.items():
        out[f"{kk}_experts_s"] = round(v, 4)
        out[f"{kk}_wall_s"] = round(nonexp + v, 4)
        out[f"{kk}_tok_s"] = round(T / (nonexp + v), 1)
    out["today_tok_s"] = round(T / ins["wall_s"], 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True,
                    help="name:scope_dir:anatomy.json[:groupedmc.json]")
    ap.add_argument("--bm", type=int, default=128, help="the fused high estimate's token tile")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = {}
    for spec in a.model:
        name, sdir, an, *gm = spec.split(":")
        mi = model_inputs(sdir, an)
        gmc = {r["T"]: r for r in json.load(open(gm[0]))["groupedmc"]} if gm else {}
        print(f"== {name}: {mi['L']} layers, E {mi['E']}; read wall {mi['read_wall']} GB/s; decode ALU t0 "
              f"{ {p: round(v, 3) for p, v in mi['t0'].items()} } ms a record; MMA {mi['p_hip']} TFLOPS (hipBLASLt best), "
              f"{mi['p_dot']:.1f} (Triton probe, m 1024); glue {[(t, round(g, 2)) for t, g in sorted(mi['glue'].items())]} ms a layer")
        rows = []
        for (T, seq) in sorted(mi["insitu"]):
            o = options(mi, T, seq, a.bm)
            g = gmc.get(T)
            if g and seq == "concat-0":
                ex = mi["L"] * g["groupedmc"] / 1e3
                o["groupedmc_experts_s"] = round(ex, 4)
                o["groupedmc_wall_s"] = round(o["nonexp_s"] + ex, 4)
                o["groupedmc_tok_s"] = round(T / (o["nonexp_s"] + ex), 1)
                o["groupedmc_layer_vs_transient"] = round(g["groupedmc"] / g["transient_route"], 3)
            rows.append(o)
            print(f"T {T:5d} {seq:8s} cov {o['coverage_bytes']:.3f} | served {o['served_wall_s']:.3f} s ({o['served_tok_s']:.0f} tok/s) | "
                  f"transient {o['today_wall_s']:.3f} s ({o['today_tok_s']:.0f} tok/s; "
                  f"experts {o['today_experts_s']:.3f}) | touched {o['touched_wall_s']:.3f} | gg {o['gg_lo_wall_s']:.3f}-"
                  f"{o['gg_hi_wall_s']:.3f} | touched+gg {o['touched_gg_lo_wall_s']:.3f}-{o['touched_gg_hi_wall_s']:.3f} | "
                  f"fused {o['fused_lo_wall_s']:.3f}-{o['fused_hi_wall_s']:.3f} s ({o['fused_hi_tok_s']:.0f}-"
                  f"{o['fused_lo_tok_s']:.0f} tok/s)"
                  + (f" | groupedmc {o['groupedmc_wall_s']:.3f} s ({o['groupedmc_tok_s']:.0f} tok/s)"
                     if "groupedmc_wall_s" in o else ""))
        res[name] = {"read_wall_GB_s": mi["read_wall"], "decode_alu_t0_ms": mi["t0"], "mma_hipblaslt_TFLOPS": mi["p_hip"],
                     "mma_triton_TFLOPS": mi["p_dot"], "glue_ms": mi["glue"], "bm": a.bm, "rows": rows}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
