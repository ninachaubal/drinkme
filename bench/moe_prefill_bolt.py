#!/usr/bin/env python3
"""MoE prefill at Bolt's shapes, without Bolt (a scoping instrument):
Nemotron-3.5-Bolt-74B-A9B's experts differ by layer (llm_config.block_configs:
E 240..496, I 1536..2560, k 9, the experts' input width moe_latent_size 1024),
so the transient and transformers' forward are timed at each distinct (E, I)
over RANDOM bf16 weights, with routes drawn like a real model's. Bolt is not
loaded: only its config.json is read. Changes no code path.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_prefill_bolt.py \\
        --bolt-config <Bolt snapshot>/config.json --lightning-pack <Lightning pack> \\
        --lightning-scope <moe_prefill_scope out dir> --lightning-anatomy <anatomy.json> --json out.json

THE MODULE. transformers' NemotronHExperts built from Lightning's config with
n_routed_experts, moe_intermediate_size and moe_latent_size set to the
layer's (up [E, I, 1024], down [E, 1024, I], relu2 between), its forward
config._experts_implementation = grouped_mm, as served.

THE ROUTES. Lightning's per-expert pick rates (bench/moe_prefill_scope.py's
routes, every layer of its 8 real 4096-token sequences), sorted per layer and
averaged by rank: a popularity curve over 128 ranks, resampled to E ranks,
and each token's k experts drawn without replacement in proportion to it
(Gumbel top-k). Coverage at T is therefore Lightning-like skew at Bolt's E;
the receipt records it.

TIMED per (E, I) and T: transformers' forward over the resident weights
(wall with a synchronize, median of --reps after a warm call) and, per
projection, F.linear (hipBLASLt) and the bench-local Triton tl.dot probe
(moe_prefill_anatomy._dot) at m rows. THE FORWARD SUMMARY sums the 40
layers at T: today's experts (the record decode at Lightning's measured
read+write rate over Bolt's bytes at the expert ratio --ratio, plus the
measured forward) and the options of bench/moe_prefill_roofline.py at
Lightning's measured decoder, wall and MMA rates, and (with
--lightning-groupedmc) the grouped multi-column route at the cost per weight
of one 8-token chunk that its anatomy measured.

The last line is `VERDICT: DONE <json>` or `VERDICT: FAIL: <why>`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

import numpy as np

TOKENS = (128, 512, 4096)
MS = (16, 64, 256, 1024)


def popularity(routes: np.lib.npyio.NpzFile, E_src: int) -> np.ndarray:
    """Lightning's pick rate by rank (descending), averaged over its layers
    and its concat sequences: sums to 1."""
    curves = []
    for k in routes.files:
        if not k.startswith("concat-"):
            continue
        r = routes[k]
        for li in range(r.shape[0]):
            c = np.bincount(r[li].reshape(-1).astype(np.int64), minlength=E_src)[:E_src].astype(np.float64)
            curves.append(np.sort(c)[::-1] / c.sum())
    return np.mean(curves, axis=0)


def resample(pop: np.ndarray, E: int) -> np.ndarray:
    """The popularity curve at E ranks: the cumulative share interpolated
    on rank quantiles, differenced."""
    src = np.concatenate([[0.0], np.cumsum(pop)])
    q = np.linspace(0, 1, len(src))
    cum = np.interp(np.linspace(0, 1, E + 1), q, src)
    p = np.diff(cum)
    return p / p.sum()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bolt-config", required=True)
    ap.add_argument("--lightning-pack", required=True)
    ap.add_argument("--lightning-scope", required=True)
    ap.add_argument("--lightning-anatomy", required=True)
    ap.add_argument("--lightning-groupedmc", default=None,
                    help="moe_prefill_anatomy.py's groupedmc receipt on Lightning: the cost of one 8-token chunk per weight")
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.71, help="Bolt's expert records' size / bf16 (N1's samples: 0.70-0.71)")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    import torch
    import triton
    from transformers import AutoConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHExperts

    import drinkme

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from moe_prefill_anatomy import _dot, timed

    print(f"drinkme {drinkme.__file__}", flush=True)
    rec = {"bench": "moe_prefill_bolt", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "argv": sys.argv[1:], "ratio": a.ratio,
           "load1_start": os.getloadavg()[0]}
    try:
        bolt = json.load(open(a.bolt_config))
        llm = bolt.get("llm_config", bolt)
        Hin, k = int(llm["moe_latent_size"]), None
        layers = [(int(b["n_routed_experts"]), int(b["moe_intermediate_size"]), int(b["num_experts_per_tok"]))
                  for b in llm["block_configs"] if b["block_type"] == "moe"]
        ks = {x[2] for x in layers}
        if len(ks) != 1:
            raise SystemExit(f"Bolt's MoE layers have k {sorted(ks)}")
        k = ks.pop()
        shapes = sorted({(E, I) for E, I, _ in layers})
        rec.update(Hin=Hin, k=k, moe_layers=len(layers), layers=layers, shapes=shapes)
        print(f"Bolt: {len(layers)} MoE layers, k {k}, Hin {Hin}; distinct (E, I): {shapes}", flush=True)
        routes = np.load(os.path.join(a.lightning_scope, "routes.npz"))
        pop = popularity(routes, 128)
        cfg_l = AutoConfig.from_pretrained(os.path.join(a.lightning_pack, "checkpoint"))
        rng = np.random.default_rng(238)
        Ts = [int(x) for x in a.tokens.split(",")]
        rows, gemms = [], []
        for E, I in shapes:
            cfg = AutoConfig.from_pretrained(os.path.join(a.lightning_pack, "checkpoint"))
            cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size = E, I, Hin
            cfg._experts_implementation = "grouped_mm"
            torch.set_default_dtype(torch.bfloat16)
            with torch.device("cuda"), torch.no_grad():
                mod = NemotronHExperts(cfg)
                torch.nn.init.normal_(mod.up_proj, std=0.02)
                torch.nn.init.normal_(mod.down_proj, std=0.02)
            torch.set_default_dtype(torch.float32)
            with torch.inference_mode():
                logp = np.log(resample(pop, E))
                perm = rng.permutation(E)  # popularity ranks onto expert ids
                for T in Ts:
                    keys = logp[None, :] + rng.gumbel(size=(T, E))
                    idx_np = perm[np.argsort(-keys, axis=1)[:, :k]]
                    idx = torch.from_numpy(idx_np.copy()).cuda()
                    w = torch.softmax(torch.randn(T, k, device="cuda"), -1).to(torch.bfloat16)
                    x = (torch.randn(T, Hin, device="cuda") * 0.5).to(torch.bfloat16)
                    mod(x, idx, w)
                    torch.cuda.synchronize()
                    walls = []
                    for _ in range(a.reps):
                        t0 = time.perf_counter()
                        mod(x, idx, w)
                        torch.cuda.synchronize()
                        walls.append((time.perf_counter() - t0) * 1e3)
                    cnt = np.bincount(idx_np.reshape(-1), minlength=E)
                    t = cnt > 0
                    rows.append({"E": E, "I": I, "T": T, "forward_ms": round(statistics.median(walls), 3),
                                 "touched": int(t.sum()), "coverage": round(float(t.mean()), 4),
                                 "m_mean": round(float(cnt[t].mean()), 2), "tiles128": round(float(np.ceil(cnt[t] / 128).sum() / t.sum()), 3),
                                 "chunks8": int(np.ceil(cnt[t] / 8).sum())})
                    print(f"E {E:3d} I {I}: T {T:5d}: forward {rows[-1]['forward_ms']:.3f} ms, touched {int(t.sum())} "
                          f"({t.mean():.3f}), m mean {cnt[t].mean():.1f}", flush=True)
                for p, (N, K) in (("up", (I, Hin)), ("down", (Hin, I))):
                    Wt = getattr(mod, f"{p}_proj")
                    for m in MS:
                        xs = [torch.randn(m, K, device="cuda").to(torch.bfloat16) for _ in range(2)]
                        c = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
                        hip = timed({"mm": lambda i: torch.nn.functional.linear(xs[i % 2], Wt[i % E])}, steps=5, passes=5)["mm"]
                        BM = 16 if m <= 32 else (64 if m <= 128 else 32)
                        grid = (triton.cdiv(m, BM), triton.cdiv(N, 64))
                        dt = timed({"dot": lambda i: _dot[grid](xs[i % 2], Wt[i % E], c, m, N, K, BM, 64, 64,
                                                                 num_warps=4)}, steps=5, passes=5)["dot"]
                        gemms.append({"E": E, "I": I, "param": p, "m": m, "hip_ms": round(hip, 4), "dot_ms": round(dt, 4)})
            del mod
            torch.cuda.empty_cache()
        rec["forward"], rec["gemm"] = rows, gemms

        # ---- the forward summary ----
        an = json.load(open(a.lightning_anatomy))
        dec = next(r for r in an["decode"] if "both_records_served_ms" in r)
        mix_gb_s = dec["GB_s"]  # the transient's read + write rate, measured on Lightning
        read_wall = max(v["GB_s"] for kk, v in an["wall"].items() if "read" in kk) * 1e9
        p0, p1 = "up_proj", "down_proj"
        t0 = {}
        for p in (p0, p1):
            pts = {r["M"]: r["ms"] for r in an["nowrite"] if r["param"] == p and r["kind"] == "radix"}
            t0[p] = pts[4] - 4 * (pts[8] - pts[4]) / 4
        lw = 2 * 128 * 1856 * 2688  # Lightning's weights per layer (both records)
        alu_per_weight = (t0[p0] + t0[p1]) / 1e3 / lw  # seconds per weight, no-write decode ALU
        mma = (max(r["TFLOPS"] for r in an["gemm"] if r.get("param")), 33.4)
        fwd = {(r["E"], r["I"], r["T"]): r for r in rows}
        # the grouped multi-column route's cost per weight per 8-token chunk, measured on Lightning
        # (its groupedmc arm: one gemv_mc per chunk per record), the median over its T
        chunk_s = None
        if a.lightning_groupedmc:
            g = json.load(open(a.lightning_groupedmc))
            chunk_s = float(np.median([r["groupedmc"] / 1e3 / (r["chunks"] * 2 * 1856 * 2688) for r in g["groupedmc"]]))
            rec["groupedmc_s_per_weight_chunk"] = chunk_s
        summary = []
        for T in Ts:
            tot = {"decode": 0.0, "forward": 0.0, "touched_decode": 0.0, "gg_lo": 0.0, "fused_lo": 0.0, "fused_hi": 0.0,
                   "groupedmc": 0.0}
            for E, I, _k in layers:
                f = fwd[(E, I, T)]
                wts = 2 * E * I * Hin
                bf16 = 2 * wts
                cb = a.ratio * bf16
                tot["decode"] += (bf16 + cb) / (mix_gb_s * 1e9)
                tot["forward"] += f["forward_ms"] / 1e3
                tot["touched_decode"] += (bf16 + cb) / (mix_gb_s * 1e9) * f["coverage"]
                F = 2 * T * k * 2 * I * Hin
                tot["gg_lo"] += max(bf16 * f["coverage"] / read_wall, F / (mma[0] * 1e12))
                tot["fused_lo"] += max(cb * f["coverage"] / read_wall, alu_per_weight * wts * f["coverage"] + F / (mma[0] * 1e12))
                if chunk_s is not None:
                    tot["groupedmc"] += chunk_s * f["chunks8"] * wts / E
                tiles = max(1.0, f["tiles128"])
                tot["fused_hi"] += max(cb * f["coverage"] * tiles / read_wall,
                                       1.5 * alu_per_weight * wts * f["coverage"] * tiles + F / (mma[1] * 1e12))
            row = {"T": T, **{kk: round(v, 3) for kk, v in tot.items()}}
            row["today_experts_s"] = round(tot["decode"] + tot["forward"], 3)
            row["touched_experts_s"] = round(tot["touched_decode"] + tot["forward"], 3)
            row["gg_lo_experts_s"] = round(tot["decode"] + tot["gg_lo"], 3)
            summary.append(row)
            print(f"Bolt T {T}: today's experts {row['today_experts_s']:.3f} s (decode {row['decode']:.3f} + transformers' "
                  f"forward {row['forward']:.3f}); touched-only {row['touched_experts_s']:.3f}; grouped GEMM over the "
                  f"transient >= {row['gg_lo_experts_s']:.3f}; fused {row['fused_lo']:.3f}-{row['fused_hi']:.3f} s"
                  + (f"; grouped multi-column {row['groupedmc']:.3f} s" if chunk_s is not None else ""), flush=True)
        rec["summary"] = summary
        rec["bytes"] = {"experts_bf16_GB": round(sum(4 * E * I * Hin for E, I, _ in layers) / 1e9, 3),
                        "largest_transient_GB": round(max(4 * E * I * Hin for E, I, _ in layers) / 1e9, 3)}
        rec["load1_end"] = os.getloadavg()[0]
        rec["verdict"] = f"DONE {a.json}"
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        rec["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    with open(a.json, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"VERDICT: {rec['verdict']}", flush=True)
    return 0 if rec["verdict"].startswith("DONE") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
