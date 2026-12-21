#!/usr/bin/env python3
"""MoE prefill coverage: from bench/moe_prefill_scope.py's routes
(<out>/routes.npz, <out>/expert_words.json), on the CPU, no torch:

    python bench/moe_prefill_coverage.py --out <dir> [--json coverage.json]

For each T and each layer, over the T-token windows of the recorded
sequences:
  experts    distinct experts the window's T*k selections touch, of E: the
             fraction of a layer's bf16 transient a touched-only decode
             would write
  bytes      the touched experts' payload words of both records, of the
             records' total: the fraction of compressed bytes it would read
  m          tokens per touched expert (mean; and the largest)
  tiles(M)   sum over touched experts of ceil(m_e / M), divided by the
             touched count: how many times a decode-in-GEMM kernel whose
             token tile is M rows would decode (and read) each touched
             expert's weights if it re-decodes per tile
Windows: `prefix` (each sequence's first T tokens: a T-token prompt),
`chunk` (the disjoint T-windows of the 4096-token sequences: a prefill chunk
after context; T < 4096 only), and `single` (each agreement prompt alone,
binned at the largest T in the list not above its length).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

TOKENS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
TILES = (8, 16, 32, 64, 128, 256)


def window_stats(r: np.ndarray, E: int, words: list[np.ndarray]) -> dict:
    """r [layers, T, k] -> per-layer arrays."""
    L = r.shape[0]
    out = {"experts": np.zeros(L), "bytes": np.zeros(L), "m_mean": np.zeros(L), "m_max": np.zeros(L),
           **{f"tiles{m}": np.zeros(L) for m in TILES}}
    for li in range(L):
        cnt = np.bincount(r[li].reshape(-1).astype(np.int64), minlength=E)[:E]
        touched = cnt > 0
        n = int(touched.sum())
        out["experts"][li] = n / E
        w = words[li]
        out["bytes"][li] = float(w[touched].sum() / w.sum())
        m = cnt[touched]
        out["m_mean"][li] = m.mean()
        out["m_max"][li] = m.max()
        for t in TILES:
            out[f"tiles{t}"][li] = np.ceil(m / t).sum() / n
    return out


def summarize(rows: list[dict]) -> dict:
    """Mean over windows per layer, then min / mean / max over layers."""
    keys = rows[0].keys()
    s = {}
    for k in keys:
        per_layer = np.mean([r[k] for r in rows], axis=0)
        s[k] = {"min": round(float(per_layer.min()), 4), "mean": round(float(per_layer.mean()), 4),
                "max": round(float(per_layer.max()), 4)}
    s["windows"] = len(rows)
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    a = ap.parse_args()
    scope = json.load(open(os.path.join(a.out, "scope.json")))
    words_js = json.load(open(os.path.join(a.out, "expert_words.json")))
    names, E = scope["names"], int(scope["E"])
    # both records' words per expert, summed (the shared slot, if any, is not routed)
    words = [np.array([sum(ws) for ws in zip(*words_js[n].values())][:E], dtype=np.float64) for n in names]
    routes = np.load(os.path.join(a.out, "routes.npz"))
    Ts = [int(t) for t in a.tokens.split(",")]
    res = {"E": E, "k": None, "layers": len(names), "tokens": Ts, "prefix": {}, "chunk": {}, "single": {}, "bench_prefix": {}}
    longs = [k for k in routes.files if not k.startswith("single-")]
    singles = [k for k in routes.files if k.startswith("single-")]
    res["k"] = int(routes[longs[0]].shape[2])
    for T in Ts:
        pre = [window_stats(routes[k][:, :T], E, words) for k in longs if k != "bench" and routes[k].shape[1] >= T]
        res["prefix"][T] = summarize(pre)
        res["bench_prefix"][T] = summarize([window_stats(routes["bench"][:, :T], E, words)])
        if T < 4096:
            ch = []
            for k in longs:
                if k == "bench":
                    continue
                n = routes[k].shape[1] // T
                ch += [window_stats(routes[k][:, i * T:(i + 1) * T], E, words) for i in range(n)]
            res["chunk"][T] = summarize(ch)
    for k in singles:
        T = routes[k].shape[1]
        b = max([t for t in Ts if t <= T], default=None)
        if b is None:
            continue
        res["single"].setdefault(b, []).append((k, T, window_stats(routes[k], E, words)))
    res["single"] = {b: {"prompts": [(k, T) for k, T, _ in v], **summarize([s for _, _, s in v])}
                     for b, v in sorted(res["single"].items())}
    # the table
    print(f"E {E}, k {res['k']}, {len(names)} layers; per-layer means over windows, then min / mean / max over layers")
    print(f"{'T':>5} {'win':>6} | {'experts touched':>21} | {'record bytes':>21} | {'m mean':>6} {'m max':>6} | "
          + " ".join(f"t{t:>3}" for t in TILES))
    for T in Ts:
        for kind in ("prefix", "chunk", "bench_prefix"):
            s = res[kind].get(T)
            if not s:
                continue
            e, b = s["experts"], s["bytes"]
            print(f"{T:5d} {kind[:6]:>6} | {e['min']:.3f} {e['mean']:.3f} {e['max']:.3f} (n {s['windows']:3d}) | "
                  f"{b['min']:.3f} {b['mean']:.3f} {b['max']:.3f}         | {s['m_mean']['mean']:6.1f} "
                  f"{s['m_max']['mean']:6.1f} | " + " ".join(f"{s[f'tiles{t}']['mean']:4.2f}" for t in TILES))
    for b, s in res["single"].items():
        e = s["experts"]
        print(f"single prompts binned at T {b}: {len(s['prompts'])} prompts (lengths "
              f"{min(t for _, t in s['prompts'])}-{max(t for _, t in s['prompts'])}): experts touched "
              f"{e['min']:.3f} / {e['mean']:.3f} / {e['max']:.3f}, bytes {s['bytes']['mean']:.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
