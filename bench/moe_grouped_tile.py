#!/usr/bin/env python3
"""The MoE expert m-curve on Metal: one layer's 128 experts,
every expert at exactly m rows, one launch per projection — the grouped tile
kernel (metal/tile_radix.matmul_grouped) against MLX's stock gather_mm over
bf16 experts and against the grouped multi-column kernel of the scoping
spike (bench/moe_grouped_mc_spike.py, not in this tree, its
`--mcurve`, reproduced here: its _GEMV_GMC program below, verbatim but for
the name). Needs Metal.

    PYTHONPATH=src python bench/moe_grouped_tile.py --snapshot <Qwen3-1.7B snapshot dir> \\
        --json out.json [--ms 1,2,3,4,5,6,7,8,12,16,32] [--rounds 5]

THE EXPERTS. The spike read Qwen3-30B-A3B layer 24's real experts from an
npz built outside the tree, since deleted. These are slices of a real dense
model's MLP with the 30B-A3B expert shapes (H = 2048, I = 768): Qwen3-1.7B's
hidden size is 2048, so expert e is layer e // 8's gate_proj and up_proj rows
[768 j, 768 j + 768) stacked into [1536, 2048] (the spike's gate+up) and its
down_proj columns [768 j, ...) as [2048, 768], j = e % 8. Real trained bf16
bits, so the sip ratio is a real tensor's (the spike measured 0.7038 on the
30B-A3B's experts), packed in-process at sip and gulp.

ARMS, per projection (gu: [1536, 2048]; dn: [2048, 768]) and m:

  stock    mx.gather_mm over the bf16 experts, rows sorted by expert (what
           mlx-lm's SwitchGLU runs past 64 rows; the spike's stock arm)
  mc       the spike's grouped multi-column kernel, MC = m (m <= 8)
  tile     tile_radix.matmul_grouped over the sip experts (this device's
           backend: NAX on an M5/M6)
  tile_sg8 the same on the simdgroup_matrix backend (NAX devices only)
  gulp     the tile over the gulp experts
  twin     the tile's RAW twin over the bf16 experts (the same launch, no decode)

TIMING is the spike's --mcurve protocol: each arm builds S chained steps
(step s + 1's input waits on step s's output) and only mx.eval is timed;
`--rounds` rounds, the median kept, with the arm order rotated each round so
the arms alternate in one session. `--pipelined` adds
bench/radix_metal_timing.py's protocol (S independent dispatches) as a
cross-check.

CHECKS at every m: tile == twin bitwise (the decode), the tile within bf16
rounding of stock (max relative difference over the output's scale), and the
spike's mc bitwise the M=1 / multi-column kernels it groups (column j of the
multi-column kernel is the one-row kernel's bits: gemv_radix._GEMV_MC).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, "src")
import mlx.core as mx  # noqa: E402

from drinkme.codec import radix_pack as rp  # noqa: E402
from drinkme.metal import gemv_radix as gr, tile_radix  # noqa: E402

E, H, I = 128, 2048, 768
RPT = gr.ROWS_PER_TG

# The spike's grouped multi-column program (bench/moe_grouped_mc_spike.py, not in this tree).
_GEMV_GMC = r"""
    const uint R = params[0];
    const uint C = params[1];
    const uint B = params[2];
    const uint NB = params[3];
    const uint DIR = params[4];                          // directory entries per expert
    const uint PW = params[5];                           // palette words per expert
    const uint TGI = params[6];                          // threadgroups per work item
    const uint BPS = 32u / (uint)TPB;
    ushort lane = thread_index_in_simdgroup;
    uint sg = (uint)simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint item = tgid / TGI;
    uint e = items[3u * item];
    uint row0 = items[3u * item + 1u];
    uint m = RT ? items[3u * item + 2u] : (uint)MC;    // RT: one launch, every m; else the bucket's MC
    const uint BASE = params[7];                         // the launch's first row (its output's row 0)
    const device uint* dir = offsets + e * DIR;
    const device uint* pal = palette + e * PW;
    uint r = (tgid % TGI) * (threads_per_threadgroup.x / 32u) + sg;
    bool live = r < R;
    uint rr = live ? r : R - 1u;
    uint slot = (uint)lane / (uint)TPB;
    uint sub = (uint)lane % (uint)TPB;
    uint lw[8];
    uint ex[32];
    uint amask;
    float wv[32];
    float a[MC][4];
    #pragma unroll
    for (uint j = 0u; j < (uint)MC; ++j) {
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) { a[j][q] = 0.0f; }
    }
    for (uint s = 0u; s < NB; s += BPS) {
        uint b = s + slot;
        bool valid = b < NB;
        uint bb = valid ? b : NB - 1u;
        uint n = valid ? min(B, C - bb * B) : 0u;
        rx_decode_chunk<NT, W0, W1, W2, TPB>(data, dir, pal, rr * NB + bb, n, sub, lane, lw, ex, amask);
        uint col0 = bb * B + sub * LPT_;
        rx_wf32(lw, ex, amask, wv);
        #pragma unroll
        for (uint j = 0u; j < (uint)MC; ++j) {
            if (j < m) {
                rx_acc_w(x + (row0 + j) * C, col0, wv, amask, a[j][0], a[j][1], a[j][2], a[j][3]);
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < (uint)MC; ++j) {
        if (j < m) {
            float acc = (a[j][0] + a[j][1]) + (a[j][2] + a[j][3]);
            for (uint off = 16u; off > 0u; off >>= 1u) { acc += simd_shuffle_down(acc, off); }
            if (lane == 0 && live) { ((device ushort*)y)[(row0 + j - BASE) * R + r] = (ushort)rx_bf16_bits(acc); }
        }
    }
"""

_gmc_kernel = mx.fast.metal_kernel(name="drinkme_radix_gemv_gmc_bench", input_names=["data", "offsets", "palette", "params", "items", "x"],
                                   output_names=["y"], header=gr._HEADER_MC, source=_GEMV_GMC)


def grouped_mc(g: dict, x: mx.array, items: np.ndarray, rows: int, mc: int) -> mx.array:
    """The spike's grouped(): one dispatch, every item at MC = mc registers."""
    tgi = -(-g["R"] // RPT)
    params = mx.array(np.array([g["R"], g["C"], g["B"], g["NB"], g["DIR"], g["PW"], tgi, 0], np.uint32))
    w = list(g["widths"]) + [0, 0, 0]
    tmpl = [("NT", int(g["NT"])), ("W0", int(w[0])), ("W1", int(w[1])), ("W2", int(w[2])), ("TPB", int(g["TPB"])),
            ("MC", int(mc)), ("RT", False)]
    n = len(items) // 3
    (y,) = _gmc_kernel(inputs=[g["data"], g["offsets"], g["palette"], params, mx.array(items), x.view(mx.uint16)],
                       template=tmpl, output_shapes=[(rows * g["R"],)], output_dtypes=[mx.uint16],
                       grid=(n * tgi * 32 * RPT, 1, 1), threadgroup=(32 * RPT, 1, 1))
    return y.view(mx.bfloat16).reshape(rows, g["R"])


def _safetensors(snapshot: str):
    """{name: (file, offset, shape)} over a snapshot's shards (bf16 only)."""
    out = {}
    for fn in sorted(glob.glob(os.path.join(snapshot, "*.safetensors"))):
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k != "__metadata__" and v["dtype"] == "BF16":
                out[k] = (fn, 8 + n + v["data_offsets"][0], v["shape"])
    return out


def _read(index, name) -> np.ndarray:
    fn, off, shape = index[name]
    with open(fn, "rb") as f:
        f.seek(off)
        return np.frombuffer(f.read(int(np.prod(shape)) * 2), dtype=np.uint16).reshape(shape)


def build_experts(snapshot: str):
    """128 experts' bits: gu uint16 [E, 1536, 2048], dn [E, 2048, 768] (module docstring)."""
    idx = _safetensors(snapshot)
    gu = np.empty((E, 2 * I, H), np.uint16)
    dn = np.empty((E, H, I), np.uint16)
    for layer in range(E // 8):
        p = f"model.layers.{layer}.mlp."
        g, u, d = _read(idx, p + "gate_proj.weight"), _read(idx, p + "up_proj.weight"), _read(idx, p + "down_proj.weight")
        if g.shape != (6144, H) or d.shape != (H, 6144):
            raise SystemExit(f"{snapshot}: not Qwen3-1.7B's MLP shapes ({g.shape}, {d.shape})")
        for j in range(8):
            e = layer * 8 + j
            gu[e, :I], gu[e, I:] = g[I * j:I * (j + 1)], u[I * j:I * (j + 1)]
            dn[e] = d[:, I * j:I * (j + 1)]
    return gu, dn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", required=True, help="a Qwen3-1.7B snapshot directory (its safetensors)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--ms", default="1,2,3,4,5,6,7,8,12,16,32")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--pipelined", action="store_true")
    ap.add_argument("--no-gulp", action="store_true")
    a = ap.parse_args()
    if not mx.metal.is_available():
        print("MOE_GROUPED_TILE FAIL: no Metal")
        return 2
    mma = tile_radix.mma_kind()
    dev = mx.device_info()
    t0 = time.time()
    gu_bits, dn_bits = build_experts(a.snapshot)
    profiles = ["sip"] + ([] if a.no_gulp else ["gulp"])
    G, CHECK = {}, {}
    for prof in profiles:
        for nm, bits in (("gu", gu_bits), ("dn", dn_bits)):
            packs = []
            for e in range(E):
                p = rp.pack_array_radix(bits[e], prof)
                if p is None:
                    raise SystemExit(f"expert {e} {nm} would expand at {prof}")
                packs.append(p)
                if prof == "sip" and e in (0, 77):
                    CHECK[(nm, e)] = gr.resident(p)
            G[(prof, nm)] = tile_radix.grouped_resident(packs)
            del packs
    T = {nm: tile_radix.grouped_raw_resident(b) for nm, b in (("gu", gu_bits), ("dn", dn_bits))}
    bf = {"gu": mx.array(gu_bits).view(mx.bfloat16), "dn": mx.array(dn_bits).view(mx.bfloat16)}
    WT = {k: v.swapaxes(-1, -2) for k, v in bf.items()}
    mx.eval(*bf.values())
    bytes_bf16 = {"gu": E * 2 * I * H * 2, "dn": E * H * I * 2}
    ratio = {k: sum(G[k]["bytes"]) / bytes_bf16[k[1]] for k in G}
    print(f"device {dev.get('device_name')} ({dev.get('architecture')})  mlx {mx.__version__}  backend {mma}  "
          f"built in {time.time() - t0:.1f} s; ratios " + "  ".join(f"{k[0]}/{k[1]} {v:.4f}" for k, v in ratio.items()),
          flush=True)
    rec = {"device": dev.get("device_name"), "architecture": dev.get("architecture"), "mlx": mx.__version__,
           "backend": mma, "launch_shapes": {k: list(v) for k, v in tile_radix.SHAPES.items()},
           "experts": "Qwen3-1.7B MLP slices (module docstring)", "snapshot": a.snapshot,
           "ratio": {f"{k[0]}/{k[1]}": round(v, 4) for k, v in ratio.items()}, "steps": a.steps, "rounds": a.rounds,
           "mcurve": {}}
    rng = np.random.default_rng(0)
    for m in [int(v) for v in a.ms.split(",")]:
        N = E * m
        idx = mx.array(np.repeat(np.arange(E), m).astype(np.uint32))
        items = np.array([v for e in range(E) for v in (e, e * m, m)], np.uint32)
        xs = {"gu": [mx.array(rng.standard_normal((N, H)).astype(np.float32) * 0.5).astype(mx.bfloat16) for _ in range(a.steps)],
              "dn": [mx.array(rng.standard_normal((N, I)).astype(np.float32) * 0.5).astype(mx.bfloat16) for _ in range(a.steps)]}
        mx.eval(xs["gu"], xs["dn"])
        fns = {}
        for nm in ("gu", "dn"):
            fns[f"stock_{nm}"] = (nm, lambda v, nm=nm: mx.gather_mm(v[:, None, :], WT[nm], rhs_indices=idx, sorted_indices=True)[:, 0])
            if m <= gr.MC_MAX:
                fns[f"mc_{nm}"] = (nm, lambda v, nm=nm: grouped_mc(G[("sip", nm)], v, items, N, m))
            fns[f"tile_{nm}"] = (nm, lambda v, nm=nm: tile_radix.matmul_grouped(G[("sip", nm)], v, items, N, m, mma=mma))
            if mma != tile_radix.SG8:
                fns[f"tile_sg8_{nm}"] = (nm, lambda v, nm=nm: tile_radix.matmul_grouped(G[("sip", nm)], v, items, N, m,
                                                                                         mma=tile_radix.SG8))
            if "gulp" in profiles:
                fns[f"gulp_{nm}"] = (nm, lambda v, nm=nm: tile_radix.matmul_grouped(G[("gulp", nm)], v, items, N, m, mma=mma))
            fns[f"twin_{nm}"] = (nm, lambda v, nm=nm: tile_radix.matmul_grouped(T[nm], v, items, N, m, mma=mma))
        # checks
        chk = {}
        for nm in ("gu", "dn"):
            v = xs[nm][0]
            t_, w_, s_ = fns[f"tile_{nm}"][1](v), fns[f"twin_{nm}"][1](v), fns[f"stock_{nm}"][1](v)
            mx.eval(t_, w_, s_)
            chk[f"tile_equals_twin_{nm}"] = bool(mx.all(t_.view(mx.uint16) == w_.view(mx.uint16)).item())
            if "gulp" in profiles:
                g_ = fns[f"gulp_{nm}"][1](v)
                mx.eval(g_)
                chk[f"gulp_equals_twin_{nm}"] = bool(mx.all(g_.view(mx.uint16) == w_.view(mx.uint16)).item())
            d = mx.abs(t_.astype(mx.float32) - s_.astype(mx.float32))
            chk[f"tile_vs_stock_max_rel_{nm}"] = round(float(mx.max(d).item()) / float(mx.max(mx.abs(s_.astype(mx.float32))).item()), 5)
            if m <= gr.MC_MAX:            # the spike's mc: each expert's rows bitwise today's per-expert kernels
                y_ = fns[f"mc_{nm}"][1](v)
                ok = True
                for e in (0, 77):
                    xe = v[e * m:(e + 1) * m]
                    r_ = (gr.gemv_radix_step(CHECK[(nm, e)], xe, (1, CHECK[(nm, e)]["R"])) if m == 1
                          else gr.gemv_radix_mc(CHECK[(nm, e)], xe, m, (m, CHECK[(nm, e)]["R"])))
                    mx.eval(y_, r_)
                    ok = ok and bool(mx.all(y_[e * m:(e + 1) * m].view(mx.uint16) == r_.view(mx.uint16)).item())
                chk[f"mc_equals_per_expert_{nm}"] = ok
        if not all(v for k, v in chk.items() if k.startswith(("tile_equals", "gulp_equals", "mc_equals"))):
            raise SystemExit(f"m={m}: the tile differs from its twin: {chk}")

        def chain(f, ins):
            prev, outs = None, []
            for v in ins:
                if prev is not None:
                    v = v + 0 * prev[:1, :1]
                prev = f(v)
                outs.append(prev)
            return outs

        keys = list(fns)
        for k in keys:
            mx.eval(chain(fns[k][1], xs[fns[k][0]][:1]))
        ts = {k: [] for k in keys}
        tp = {k: [] for k in keys}
        for rnd in range(a.rounds):
            for k in keys[rnd % len(keys):] + keys[:rnd % len(keys)]:
                nm, f = fns[k]
                gph = chain(f, xs[nm])
                t1 = time.perf_counter()
                mx.eval(gph)
                ts[k].append((time.perf_counter() - t1) / a.steps)
                if a.pipelined:
                    ys = [f(v) for v in xs[nm]]
                    t1 = time.perf_counter()
                    mx.eval(*ys)
                    tp[k].append((time.perf_counter() - t1) / a.steps)
        row = {}
        for k in keys:
            nm = fns[k][0]
            us = 1e6 * float(np.median(ts[k]))
            byt = bytes_bf16[nm] if k.startswith(("stock", "twin")) else sum(
                G[("gulp" if k.startswith("gulp") else "sip", nm)]["bytes"])
            row[k] = {"us": round(us, 1), "GBps": round(byt / 1e3 / us, 1),
                      "spread": round((max(ts[k]) - min(ts[k])) / float(np.median(ts[k])), 3)}
            if a.pipelined:
                row[k]["pipelined_us"] = round(1e6 * float(np.median(tp[k])), 1)
        for k in keys:
            nm = fns[k][0]
            row[k]["x_stock"] = round(row[f"stock_{nm}"]["us"] / row[k]["us"], 3)
        rec["mcurve"][m] = {"arms": row, "checks": chk}
        print(f"m={m:2d} " + " | ".join(f"{k} {v['us']:8.1f}us x{v['x_stock']:.2f}" for k, v in row.items())
              + f" | {chk}", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"MOE_GROUPED_TILE DONE ({rec['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
