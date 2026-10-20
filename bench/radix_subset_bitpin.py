"""THE RADIX ROW-SUBSET GATE: radix_ops.gemv_rows (the draft's reduced-vocabulary
projection, serving/draft_vocab.SubsetRadix) against the M=1 GEMV whose rows it
claims to be.

    PYTHONPATH=src .venv/bin/python bench/radix_subset_bitpin.py [--json out.json]
                                    [--pack-dir DIR --tensors lm_head,...] [--selftest]

Earns (radix, 0, row_subset, triton). Claims, per (tensor, launch schedule,
subset, bias):

  rows      gemv_rows(p, x, rows, bias[rows]) is gemv_fused(p, x, bias)[rows]
            BIT FOR BIT, in bf16 and in fp32 out — THE GATE. The two kernels
            are one program (radix_ops._gemv_rows is _gemv with its row read
            through `rows`), so at one launch schedule nothing but the row
            index may differ.
  oracle    the subset's fp32 values lie within the float64 dot's bound
            (2e-6 * |x|.|W| + 1e-7, bench/radix_mc_bitpin.py's)

Schedules: every row of every box class's table for the tensor's profile
family and shape class (codec/radix_schedule.TABLES), the `spike` schedule,
and the whole row at 4 warps. Subsets: the first K rows, every third row,
a reversed scattered set with a repeat, the last row alone, and every row;
decoders as radix_ops._decoder selects them on this build. Synthetic tensors
cover every profile, whole and ragged rows; --pack-dir adds a real pack's
named tensors (its lm_head by default).

--selftest flips one output bit and must print FAIL. Prints
RADIX_SUBSET_BITPIN PASS/FAIL; ROCm torch cannot exit nonzero once HIP is up
(AGENTS.md): read the verdict line; the exit goes through os._exit.
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, "src")
from drinkme.codec import radix_ops, radix_pack as rp, radix_schedule as rs  # noqa: E402
from drinkme.codec.pack import iter_pack_dir  # noqa: E402
from drinkme.codec.swap import to_device_radix  # noqa: E402

PROFILES = ("sip", "balanced", "gulp")
SYNTHETIC = ((4096, 4096), (1024, 5120), (40000, 1024), (129, 260), (17, 3079), (3, 1025))


def _bits(rng, R, C):
    exps = rng.choice(np.arange(113, 122), size=(R, C),
                      p=np.array([.002, .003, .005, .01, .025, .055, .1, .3, .5]))
    bits = (exps.astype(np.uint16) << 7) | rng.integers(0, 128, (R, C), dtype=np.uint16)
    bits |= rng.integers(0, 2, (R, C), dtype=np.uint16) << 15
    return bits


def schedules(R, C, B, widths):
    """{label: launch dict}: every table row for this tensor, spike, row/w4."""
    fam, cls = rs.family(widths), rs.shape_class(R, C, B)
    out = {}
    for box, table in rs.TABLES.items():
        row = dict(table[fam][cls])
        out[f"table={box}"] = row
    out["spike"] = dict(rs.SPIKE)
    out["row/w4"] = dict(gemv_tiles=0, gemv_warps=4, mc_tiles=1, mc_warps=1)
    seen, uniq = set(), {}
    for k, v in out.items():
        key = (v["gemv_tiles"], v["gemv_warps"])
        if key not in seen:
            seen.add(key)
            uniq[k] = v
    return uniq


def subsets(R, dev):
    K = max(1, R // 4)
    rows = {
        "first-K": torch.arange(K),
        "every-third": torch.arange(0, R, 3),
        "scattered-repeat": torch.tensor(sorted({(i * 7919) % R for i in range(min(R, 257))}, reverse=True)
                                         + [0, 0]),
        "last": torch.tensor([R - 1]),
        "all": torch.arange(R),
    }
    return {k: v.to(device=dev, dtype=torch.int32) for k, v in rows.items()}


def check(name, pack, receipt, corrupt=False):
    """Every schedule x subset x bias x out dtype. -> (failures, the decoder
    radix_ops._decoder selected)."""
    bad = []
    R, C, B = int(pack["R"]), int(pack["C"]), int(pack["block_size"])
    widths = tuple(int(w) for w in pack["widths"])
    rt0 = to_device_radix(pack, "cuda")
    W = radix_ops.decode_weight(rt0)
    g = torch.Generator(device="cuda").manual_seed(R * 131 + C)
    x = torch.randn(C, device="cuda", dtype=torch.bfloat16, generator=g)
    bias = (torch.randn(R, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    sets = subsets(R, "cuda")
    nrows = min(R, 2048)
    Wd = W[:nrows].double()
    ref = Wd @ x.double()
    bound = 2e-6 * (Wd.abs() @ x.double().abs()) + 1e-7
    for label, launch in schedules(R, C, B, widths).items():
        rt = {**rt0, "rx_launch": launch}
        for b in (None, bias):
            for dt in (torch.bfloat16, torch.float32):
                full = radix_ops.gemv_fused(rt, x, b, dt)[0]
                for sname, rows in sets.items():
                    sub = radix_ops.gemv_rows(rt, x, rows, None if b is None else b[rows.long()], dt)[0]
                    if corrupt and not bad and sname == "first-K":
                        sub = sub.clone()
                        sub.view(torch.int16 if dt == torch.bfloat16 else torch.int32)[0] ^= 1
                    want = full[rows.long()]
                    iv = torch.int16 if dt == torch.bfloat16 else torch.int32
                    same = bool(torch.equal(sub.view(iv), want.view(iv)))
                    case = {"tensor": name, "schedule": label, "launch": f"{launch['gemv_tiles']}/w{launch['gemv_warps']}",
                            "subset": sname, "K": int(rows.numel()), "bias": b is not None,
                            "out": str(dt).split(".")[-1], "bitwise": same}
                    if b is None and dt == torch.float32:
                        inr = rows.long()[rows.long() < nrows]
                        sel = rows.long() < nrows
                        err = float(((sub[sel].double() - ref[inr]).abs() / bound[inr]).max()) if inr.numel() else 0.0
                        case["oracle_err_over_bound"] = round(err, 4)
                        if err > 1:
                            bad.append({**case, "claim": "oracle"})
                    if not same:
                        bad.append({**case, "claim": "rows",
                                    "differing": int((sub.view(iv) != want.view(iv)).sum())})
                    receipt["cases"].append(case)
    return bad, radix_ops._args(rt0)[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--pack-dir", default=None)
    ap.add_argument("--tensors", default="lm_head", help="a pack's tensors to gate, by name")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("RADIX_SUBSET_BITPIN FAIL: no GPU — this gate cannot be satisfied on CPU")
        return 2
    print(f"device:   {torch.cuda.get_device_name(0)}  torch {torch.__version__}", flush=True)
    if a.selftest:
        print("SELFTEST: one subset output bit is flipped on purpose; this run MUST print FAIL", flush=True)
    receipt = {"gate": "radix row-subset bit-pin", "device": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "selftest": a.selftest, "pack_dir": a.pack_dir,
               "box_class": rs.box_class(), "cases": [], "tensors": []}
    failures, t0, status = [], time.perf_counter(), 1
    try:
        rng = np.random.default_rng(138)
        jobs = []
        for R, C in SYNTHETIC:
            bits = _bits(rng, R, C)
            for profile in PROFILES:
                jobs.append((f"{R}x{C}-{profile}", lambda bits=bits, profile=profile: rp.pack_array_radix(bits, profile)))
        if a.pack_dir:
            want = {t.strip() for t in a.tensors.split(",") if t.strip()}
            for name, p in iter_pack_dir(a.pack_dir):
                if name.lstrip(".") in want and rp.is_radix_pack(p):
                    jobs.append((name, lambda p=p: p))
        for i, (name, make) in enumerate(jobs):
            pack = make()
            if pack is None:
                print(f"  skip {name}: radix would expand (the raw fallback)", flush=True)
                continue
            n0 = len(receipt["cases"])
            bad, dec = check(name, pack, receipt, corrupt=a.selftest and i == 0)
            failures += bad
            cases = receipt["cases"][n0:]
            receipt["tensors"].append({"tensor": name, "shape": [int(pack["R"]), int(pack["C"])],
                                       "profile": pack["profile"], "cases": len(cases),
                                       "bitwise": sum(c["bitwise"] for c in cases), "decoder": dec})
            print(f"  {name:28s} {pack['profile']:8s} {pack['R']}x{pack['C']} decoder {dec}  bitwise "
                  f"{sum(c['bitwise'] for c in cases)}/{len(cases)}  {len(failures)} failures  "
                  f"{time.perf_counter() - t0:6.1f}s", flush=True)
        n = len(receipt["cases"])
        status = 0 if (n and not failures) else 1
        receipt["failures"] = failures[:50]
        receipt["verdict"] = "PASS" if status == 0 else "FAIL"
        if a.json:
            os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
            with open(a.json, "w") as f:
                json.dump(receipt, f, indent=1)
        for f_ in failures[:10]:
            print(f"  FAIL {f_}")
        print(f"RADIX_SUBSET_BITPIN {'PASS' if status == 0 else 'FAIL'} {n} cases, {len(failures)} failures"
              f"{' (selftest: FAIL is the expected verdict)' if a.selftest else ''}", flush=True)
    except Exception:  # noqa: BLE001 — the verdict line must still print
        traceback.print_exc()
        print("RADIX_SUBSET_BITPIN FAIL: exception", flush=True)
        status = 1
    return status


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
