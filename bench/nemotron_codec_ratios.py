"""NEMOTRON-H WEIGHTS THROUGH THE CODEC, ON THE CPU: the radix encoder
`drinkme pack` uses for a 2D Linear (pack._pack_one, as in
bench/moe_expert_codec.py) over the tensors of one or more nemotron_h
checkpoint shards, per tensor family, against the ratios the Nemotron spec
modelled with (experts 0.709, dense Linears 0.711). Measures; changes no
format and no code path.

    # CPU only; the shards are single files of the checkpoint (no full
    # download). Several --shard files are read as one name space, so a
    # layer whose experts straddle two shards is whole.
    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python \\
        bench/nemotron_codec_ratios.py --config config.json \\
        --shard model-00001-of-00014.safetensors [--shard ...] \\
        [--a2] --out verification/nemotron_ratios_lightning.json

THE EXPERT RECORDS. nemotron_h's experts are non-gated (relu2) and stored
per expert in 2D: `...mixer.experts.<e>.up_proj.weight` [I, Hin] and
`...down_proj.weight` [Hin, I], Hin = hidden_size, or moe_latent_size when
the model has the latent projections (Bolt). transformers' nemotron_h
converter stacks them over experts in numeric order (MergeModulelist,
dim 0; no Concatenate: there is no gate), so the A1 records (the MoE spec's
codec, one radix tensor per fused parameter) are the row-major views

    up    [E*I, Hin]    expert e = rows [e*I, (e+1)*I)
    down  [E*Hin, I]    expert e = rows [e*Hin, (e+1)*Hin)

A layer with every expert's up and down among the shards is a full record
pair; a layer the shards hold only part of (experts straddle shard
boundaries) is measured over the experts present, in numeric order, and
reported as partial. The same path measures a SAMPLE: a file holding a few
experts of every layer (range-read out of the checkpoint's shards) gives
one partial record pair per layer, the per-layer estimate of the full
record's ratio. --a2 also encodes each full record one expert at a
time (a palette per expert), as T0 did for Qwen3-30B.

THE DENSE LINEARS. Every other 2D BF16 tensor the serve-time rule packs
(codec/swap.eligible: C % 4 == 0 and min(R, C) >= 1024, on an nn.Linear):
Mamba2 in_proj/out_proj, attention q/o, the shared expert, Bolt's latent
projections. The router weight (a bare Parameter), k/v (256 rows), the
conv, A_log/D/dt_bias, norms and the F32 router bias ride raw and are
listed with their bytes. The embedding is not a Linear and never packs;
--embedding encodes it anyway, as information only.

THE CHECKS (each must pass for VERDICT: PASS): every encoded tensor decodes
back (radix_pack.decode_back_radix, the native decoder) to its source bits;
each A1 record is the per-expert tensors stacked in numeric expert order
(the record's expert e rows equal the shard's expert e tensor).

Diagnostics per family: the exponent histogram's entropy and its top-7
share (sip's first tier holds 7 exponents, T0), the mantissa entropy and
the distinct exponents, to see whether a training recipe (Lightning's card:
"The pre-training phase used an NVFP4 recipe") left a mark on the bits.
The last line is `VERDICT: PASS` or `VERDICT: FAIL: <checks>`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import platform
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from moe_expert_codec import _cpu, _git_head, arm_sizes, encode, phase, stored_bytes  # noqa: E402

EXPERT_RE = re.compile(r"^(.*\.layers\.(\d+)\.mixer\.experts)\.(\d+)\.(up_proj|down_proj)\.weight$")
MODEL_FAMILIES = ("experts", "mamba_proj", "attn_proj", "shared_expert", "latent_proj", "lm_head")


def family(name: str) -> str:
    """The spec's tensor categories, by name."""
    n = name.split("backbone.", 1)[-1] if "backbone." in name else name
    if n.startswith("mtp."):
        return "mtp"
    if "embeddings.weight" in n:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    if ".mixer.experts." in n:
        return "experts"
    if ".shared_experts." in n:
        return "shared_expert"
    if "latent_proj" in n:
        return "latent_proj"
    if ".mixer.gate." in n:
        return "router"
    if re.search(r"\.mixer\.(in_proj|out_proj)\.weight$", n):
        return "mamba_proj"
    if re.search(r"\.mixer\.(conv1d\.weight|conv1d\.bias|A_log|D|dt_bias|norm\.weight)$", n):
        return "mamba_small"
    if re.search(r"\.mixer\.(q_proj|k_proj|v_proj|o_proj)\.weight$", n):
        return "attn_proj"
    if n.endswith("norm.weight") or n.endswith("norm_f.weight"):
        return "norms"
    return "other"


def eligible_shape(shape) -> bool:
    """codec/swap.eligible's shape rule for a bf16 nn.Linear weight."""
    return len(shape) == 2 and shape[1] % 4 == 0 and min(shape) >= 1024


def bit_stats(U: np.ndarray) -> dict:
    """Exponent and mantissa statistics of uint16 bf16 bits."""
    exp = ((U >> 7) & 0xFF).ravel()
    man = (U & 0x7F).ravel()
    he = np.bincount(exp, minlength=256).astype(np.float64)
    hm = np.bincount(man, minlength=128).astype(np.float64)
    pe, pm = he / he.sum(), hm / hm.sum()
    ent = lambda p: float(-(p[p > 0] * np.log2(p[p > 0])).sum())  # noqa: E731
    top = np.sort(pe)[::-1]
    out = {"exp_entropy_bits": ent(pe), "mant_entropy_bits": ent(pm),
           "exp_distinct": int((he > 0).sum()), "exp_top7_share": float(top[:7].sum()),
           "exp_mode": int(np.argmax(he)),
           # |w| < 2**-27: the "dead" weights (rows of up_proj, columns of down_proj
           # left at ~1e-18 by training, never exactly zero) next to live ones at ~2**-7
           "tiny_share": float(pe[:100].sum())}
    if U.ndim == 2:
        out["tiny_rows"] = int((((U >> 7) & 0xFF) < 100).all(axis=1).sum())
    return out


def merge_stats(rows: list[dict], key: str = "bf16_bytes") -> dict:
    """Byte-weighted mean of bit_stats over rows."""
    w = np.array([r[key] for r in rows], dtype=np.float64)
    out = {}
    for k in ("exp_entropy_bits", "mant_entropy_bits", "exp_top7_share", "tiny_share"):
        out[k] = float((np.array([r["bits"][k] for r in rows]) * w).sum() / w.sum())
    out["exp_distinct_max"] = max(r["bits"]["exp_distinct"] for r in rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="the checkpoint's config.json")
    ap.add_argument("--shard", action="append", required=True, help="a safetensors file (repeatable)")
    ap.add_argument("--profile", default="sip")
    ap.add_argument("--a2", action="store_true", help="also encode each full record per expert")
    ap.add_argument("--embedding", action="store_true", help="encode the embedding too (information)")
    ap.add_argument("--revision", default=None, help="the repo revision the shards came from (recorded)")
    ap.add_argument("--out", required=True, help="JSON receipt path")
    ap.add_argument("--selftest", action="store_true",
                    help="flip one bit of one decoded record before the comparison: must end VERDICT: FAIL")
    a = ap.parse_args()

    receipt: dict = {"argv": [os.path.basename(x) if os.path.sep in x else x for x in sys.argv[1:]],
                     "checks": {}, "phases": {}}
    failed: list[str] = []
    try:
        run(a, receipt, failed)
    except Exception:
        traceback.print_exc()
        receipt["error"] = traceback.format_exc()
        failed.append("exception")
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(failed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(receipt, f, indent=1, default=str)
    print(f"receipt: {a.out}")
    print(f"VERDICT: {receipt['verdict']}")
    return 0 if not failed else 1


def run(a, receipt: dict, failed: list) -> None:
    import safetensors
    import torch
    import transformers
    from safetensors import safe_open

    import drinkme
    from drinkme.codec import radix_pack

    torch.set_grad_enabled(False)

    def check(name: str, ok: bool, detail: str = "") -> None:
        receipt["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"check {name}: {'PASS' if ok else 'FAIL'}{' — ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    profile = radix_pack.resolve_compression_profile(a.profile)
    receipt["environment"] = {
        "drinkme": drinkme.__version__, "git_head": _git_head(),
        "drinkme_from_this_tree": os.path.samefile(os.path.dirname(drinkme.__file__),
                                                   os.path.join(ROOT, "src", "drinkme")),
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "transformers": transformers.__version__, "safetensors": safetensors.__version__,
        "cuda_available": torch.cuda.is_available(), "cpu": _cpu(), "profile": profile,
        "encoder": radix_pack._encoder("bench/nemotron_codec_ratios.py")}
    print(f"drinkme {drinkme.__version__} from {drinkme.__file__}; profile {profile}; "
          f"cuda_available={torch.cuda.is_available()}", flush=True)

    with open(a.config) as f:
        cfg = json.load(f)
    text = cfg.get("llm_config", cfg)
    receipt["source"] = {"model_type": cfg.get("model_type"), "text_model_type": text.get("model_type"),
                         "revision": a.revision, "shards": [os.path.basename(s) for s in a.shard]}

    # one name space over every shard; the file each name lives in
    where: dict[str, str] = {}
    meta: dict[str, tuple[str, tuple]] = {}
    for s in a.shard:
        with safe_open(s, "pt") as f:
            for n in f.keys():
                sl = f.get_slice(n)
                where[n] = s
                meta[n] = (sl.get_dtype(), tuple(sl.get_shape()))

    def get(name: str):
        with safe_open(where[name], "pt") as f:
            return f.get_tensor(name)

    def bits(t) -> np.ndarray:
        return t.contiguous().view(torch.int16).numpy().view(np.uint16)

    tensor_rows: list[dict] = []

    def measure(name: str, U: np.ndarray, fam: str, extra: dict | None = None) -> dict:
        p, secs = encode(U, name, profile)
        st = stored_bytes(p)
        back = radix_pack.decode_back_radix(p) if p["codec"] == "radix" else np.asarray(p["raw_bits"])
        back = np.asarray(back).view(np.uint16).reshape(U.shape)
        if a.selftest and fam == "experts" and not getattr(measure, "_flipped", False):
            back = back.copy()
            back.flat[12345] ^= 1
            measure._flipped = True
        exact = bool(np.array_equal(back, U))
        sizes = arm_sizes([p], U.size, U.nbytes)
        row = {"name": name, "family": fam, "shape": list(U.shape), "bf16_bytes": int(U.nbytes),
               "stored_bytes": st, "ratio": st / U.nbytes, "bpw": 8 * st / U.size,
               "resident_bytes": sizes["resident_bytes"], "resident_ratio": sizes["resident_ratio"],
               "codec": p["codec"], "palette": [int(x) for x in np.asarray(p.get("rx_palette", []))],
               "widths": [int(x) for x in p.get("widths", [])], "encode_s": secs,
               "bit_exact": exact, "bits": bit_stats(U)}
        if extra:
            row.update(extra)
        tensor_rows.append(row)
        print(f"  {fam:14s} {name:70s} {str(list(U.shape)):18s} ratio {row['ratio']:.6f} "
              f"bpw {row['bpw']:.4f} tiny {row['bits']['tiny_share']:.4f} {'exact' if exact else 'MISMATCH'} "
              f"({secs:.2f}s)", flush=True)
        return row

    # ---------------------------------------------------------- experts --
    by_layer: dict[int, dict] = collections.defaultdict(lambda: {"up_proj": {}, "down_proj": {}})
    prefixes: dict[int, str] = {}
    for n in where:
        m = EXPERT_RE.match(n)
        if m and not n.startswith("mtp."):
            L = int(m.group(2))
            by_layer[L][m.group(4)][int(m.group(3))] = n
            prefixes[L] = m.group(1)
    blocks = text.get("block_configs")
    E_of = {}
    for L in by_layer:
        E_of[L] = int(blocks[L]["n_routed_experts"]) if blocks else int(text["n_routed_experts"])

    record_rows = []
    for L in sorted(by_layer):
        for part in ("up_proj", "down_proj"):
            have = by_layer[L][part]
            if not have:
                continue
            ids = sorted(have)
            full = ids == list(range(E_of[L]))
            first = bits(get(have[ids[0]]))
            R, C = first.shape
            rec = np.empty((len(ids), R, C), dtype=np.uint16)
            for i, e in enumerate(ids):
                rec[i] = first if i == 0 else bits(get(have[e]))
            U = rec.reshape(-1, C)
            name = f"{prefixes[L]}.{part}"
            with phase(receipt["phases"], f"A1 L{L} {part}"):
                row = measure(name, U, "experts", {
                    "layer": L, "part": part, "E": E_of[L], "experts_present": len(ids), "full": full,
                    "per_expert_shape": [R, C]})
            # the record IS the per-expert tensors stacked in numeric order
            stack_ok = all(np.array_equal(U[i * R:(i + 1) * R], bits(get(have[e])))
                           for i, e in ([(0, ids[0]), (len(ids) - 1, ids[-1])] +
                                        ([(10, ids[10])] if len(ids) > 10 else [])))
            check(f"record_order_L{L}_{part}", stack_ok, f"{len(ids)}/{E_of[L]} experts, record {list(U.shape)}")
            check(f"bitexact_L{L}_{part}", row["bit_exact"])
            record_rows.append(row)
            if a.a2 and full:
                packs = []
                t0 = time.perf_counter()
                for i in range(len(ids)):
                    p, _ = encode(np.ascontiguousarray(rec[i]), f"{name}.{i}", profile)
                    packs.append(p)
                a2 = arm_sizes(packs, U.size, U.nbytes)
                a2["seconds"] = time.perf_counter() - t0
                row["A2"] = {k: a2[k] for k in ("tensors", "stored_bytes", "ratio", "bpw", "resident_ratio",
                                                "palettes", "seconds")}
                row["A1_minus_A2"] = row["ratio"] - a2["ratio"]
                print(f"    A2 (palette per expert): ratio {a2['ratio']:.6f}, A1 - A2 = "
                      f"{row['A1_minus_A2']:+.7f}, {a2['palettes']} distinct palettes", flush=True)
            del rec, U

    # ------------------------------------------------------------ dense --
    raw_rows = []
    for n in sorted(where):
        if EXPERT_RE.match(n):
            continue
        fam = family(n)
        dt, shape = meta[n]
        nbytes = math.prod(shape) * (2 if dt in ("BF16", "bfloat16") else 4)
        if fam == "embed" and not a.embedding:
            raw_rows.append({"name": n, "family": fam, "dtype": dt, "shape": list(shape), "bytes": nbytes,
                             "why": "not a Linear (never packs)"})
            continue
        if dt not in ("BF16", "bfloat16") or len(shape) != 2 or (fam != "embed" and not eligible_shape(shape)) \
                or fam == "router":
            why = ("router weight: a bare Parameter" if fam == "router" else
                   f"{dt}" if dt not in ("BF16", "bfloat16") else
                   "not 2D" if len(shape) != 2 else "min(R, C) < 1024 or C % 4 != 0")
            raw_rows.append({"name": n, "family": fam, "dtype": dt, "shape": list(shape), "bytes": nbytes,
                             "why": why})
            continue
        U = bits(get(n))
        row = measure(n, U, fam, {"information_only": fam == "embed"})
        check(f"bitexact_{n}", row["bit_exact"])

    # --------------------------------------------------------- families --
    fams = {}
    for fam in sorted({r["family"] for r in tensor_rows}):
        rows = [r for r in tensor_rows if r["family"] == fam]
        b = sum(r["bf16_bytes"] for r in rows)
        s = sum(r["stored_bytes"] for r in rows)
        res = sum(r["resident_bytes"] for r in rows)
        fams[fam] = {"tensors": len(rows), "bf16_bytes": b, "stored_bytes": s, "ratio": s / b,
                     "resident_ratio": res / b, "bpw": 16 * s / b,
                     "ratio_min": min(r["ratio"] for r in rows), "ratio_max": max(r["ratio"] for r in rows),
                     "bits": merge_stats(rows)}
    # experts split by part and by full/partial
    for part in ("up_proj", "down_proj"):
        for kind, sel in (("full", True), ("partial", False)):
            rows = [r for r in record_rows if r["part"] == part and r["full"] == sel]
            if rows:
                b = sum(r["bf16_bytes"] for r in rows)
                s = sum(r["stored_bytes"] for r in rows)
                fams[f"experts.{part}.{kind}"] = {"tensors": len(rows), "bf16_bytes": b, "stored_bytes": s,
                                                  "ratio": s / b, "bpw": 16 * s / b}
    receipt["families"] = fams
    receipt["tensors"] = tensor_rows
    receipt["raw"] = raw_rows
    print("\nfamily               tensors   BF16 GB   ratio     bpw     min..max", flush=True)
    for fam, d in fams.items():
        rng = f"{d['ratio_min']:.4f}..{d['ratio_max']:.4f}" if "ratio_min" in d else ""
        print(f"  {fam:24s} {d['tensors']:4d} {d['bf16_bytes'] / 1e9:9.4f} {d['ratio']:.6f} "
              f"{d['bpw']:.4f}  {rng}", flush=True)
    check("all_bit_exact", all(r["bit_exact"] for r in tensor_rows), f"{len(tensor_rows)} tensors")
    check("no_raw_fallback", all(r["codec"] == "radix" for r in tensor_rows))


if __name__ == "__main__":
    sys.exit(main())
