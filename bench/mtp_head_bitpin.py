"""Bit-pin for the MTP head sub-pack (the head diet).

THE CLAIM, rooted at the checkpoint rather than at the pack: every tensor in
`<pack>/mtp` decodes to the EXACT bf16 bytes the checkpoint ships under
`mtp.<name>.weight` — and an MoE head's expert record (the sub-pack's
meta.json `experts` block: the Qwen3.5 MoE head's) to the bytes of the
checkpoint tensors its rows were gathered from, in row order (the fused 3D
tensor, or every per-expert piece; the shared expert's Linears last:
codec/experts.plan_sources over the checkpoint's own headers, so the
mapping is re-derived here rather than read back from the pack). radix_mc_bitpin.py --pack-dir gates a pack dir against
its own oracle (and works on `<pack>/mtp` unchanged — point it there for the
mc/forward claims on the GPU); this one closes the other half, the one the
head diet is actually asserting: the head the server drafts with is the head
the checkpoint shipped, bit for bit.

Runs on CPU — the reference decode is numpy — so it gates a head sub-pack
before anything reaches a GPU. `--gpu` additionally pins the DEVICE decode
(the served module's _dense_weight: radix_ops.decode_weight for a radix
tensor, the resident weight for a raw fallback) against the same checkpoint
bytes, which is the claim that matters at serve time.

EXITS NONZERO ON THE FIRST MISMATCH. `--selftest` flips one bit on purpose and
asserts this file notices — prove the gate can fail before trusting a green
run (an inverted assertion passes everything).

    uv run --no-sync python bench/mtp_head_bitpin.py <pack_dir> [--repo R]
            [--revision REV] [--gpu] [--selftest] [--json out.json]

`--repo`/`--revision` default to the sub-pack's own recorded provenance, so
the usual invocation is just the pack dir.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from drinkme.codec.pack import has_mtp_pack, iter_pack_dir, mtp_pack_dir, read_mtp_meta  # noqa: E402
from drinkme.codec.radix_pack import decode_back  # noqa: E402


def checkpoint_head(repo: str, revision: str | None) -> dict:
    """{name -> uint16 view of the checkpoint's bf16 bytes} for every mtp.*
    tensor, read one at a time out of the shards."""
    import torch
    from safetensors import safe_open

    from drinkme.arms import snapshot_dir

    out = {}
    for fpath in sorted(glob.glob(os.path.join(snapshot_dir(repo, revision),
                                               "*.safetensors"))):
        with safe_open(fpath, framework="pt") as sf:
            for key in sf.keys():
                if not key.startswith("mtp.") or not key.endswith(".weight"):
                    continue
                t = sf.get_tensor(key).to(torch.bfloat16)
                out[key[len("mtp."):-len(".weight")]] = (
                    t.view(torch.int16).numpy().view(np.uint16).copy())
                del t
    return out


def record_truth(repo: str, revision: str | None, records: dict):
    """({record name -> a function returning the uint16 bytes [slots*R, C]
    the checkpoint holds for it}, the family's head table), the bytes
    gathered from the shards one record at a time (codec/pack._gather_record
    over plan_sources' mapping of the head's checkpoint tensors)."""
    import json as _json

    import torch

    from drinkme.arms import snapshot_dir
    from drinkme.codec import experts as ex
    from drinkme.codec.pack import _gather_record, _shard_headers

    snap = snapshot_dir(repo, revision)
    with open(os.path.join(snap, "config.json")) as f:
        cfg = _json.load(f)
    text = cfg.get("text_config") or cfg
    heads = {t: v for t, v in _shard_headers(snap).items() if ex.head_name(t) is not None}
    plan = ex.plan_sources(heads, ex.head_name, records, ex.head_parts(text.get("model_type")))

    def load(name):
        w = _gather_record(records[name], plan[name], repo)
        return w.view(torch.int16).numpy().view(np.uint16)

    return {name: (lambda n=name: load(n)) for name in records}, ex.head_parts(text.get("model_type"))


def main() -> int:
    argv = sys.argv[1:]

    def opt(flag, default=None):
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    out_json = opt("--json")
    repo = opt("--repo")
    revision = opt("--revision")
    use_gpu = "--gpu" in argv
    selftest = "--selftest" in argv
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    pack_dir = args[0]
    if not has_mtp_pack(pack_dir):
        print(f"mtp_head_bitpin: {pack_dir} carries no MTP head sub-pack "
              f"({mtp_pack_dir(pack_dir)}/meta.json is absent) — nothing to "
              "gate. Pack one with codec.pack.pack_mtp_head.", file=sys.stderr)
        return 2
    hm = read_mtp_meta(pack_dir)
    repo = repo or hm["hfRepo"]
    revision = revision if revision is not None else hm["revision"]

    print(f"pack:     {mtp_pack_dir(pack_dir)}")
    print(f"source:   {repo} @ {revision}")
    print(f"claim:    every packed head tensor == the checkpoint's bf16 bytes"
          f"{' (CPU + GPU decode)' if use_gpu else ' (CPU decode)'}")
    if selftest:
        print("SELFTEST: one bit is flipped on purpose; this run MUST fail")

    t0 = time.perf_counter()
    truth = checkpoint_head(repo, revision)
    from drinkme.codec.experts import records_of_block

    records = records_of_block(hm.get("experts"), mtp_pack_dir(pack_dir))
    gathered, parts = record_truth(repo, revision, records) if records else ({}, None)
    failures, n, elements = [], 0, 0
    for name, pack in iter_pack_dir(mtp_pack_dir(pack_dir)):
        want = gathered[name]() if name in gathered else truth.get(name)
        if want is None:
            failures.append({"tensor": name, "claim": "present",
                             "detail": "no such tensor in the checkpoint"})
            break
        got = decode_back(pack)
        if selftest and n == 0:
            got = got.copy()
            got[0, 0] ^= 1
        if got.shape != want.shape:
            failures.append({"tensor": name, "claim": "shape",
                             "got": list(got.shape), "want": list(want.shape)})
            break
        if not np.array_equal(got, want):
            failures.append({"tensor": name, "claim": "cpu-decode",
                             "mismatched_elements": int((got != want).sum()),
                             "of_elements": int(want.size)})
            break
        if use_gpu:
            import torch

            from drinkme.codec.swap import make_module, to_device_radix, to_device_raw

            if name in records:
                # an expert record: the device decode the prefill route runs
                # (radix_ops.decode_weight), or the raw fallback's weight
                from drinkme.codec import radix_ops

                p = (to_device_radix(pack, "cuda") if pack.get("codec") == "radix"
                     else to_device_raw(pack, "cuda"))
                dense = radix_ops.decode_weight(p) if pack.get("codec") == "radix" else p["weight"]
                W = dense.view(torch.int16).cpu().numpy().view(np.uint16)
                del dense
            else:
                mod = make_module(pack, None, "cuda")
                W = mod._dense_weight().view(torch.int16).cpu().numpy().view(np.uint16)
                p = mod.p
            if selftest and n == 0:
                W = W.copy()
                W[0, 0] ^= 1
            if not np.array_equal(W, want):
                failures.append({"tensor": name, "claim": "gpu-decode",
                                 "mismatched_elements": int((W != want).sum()),
                                 "of_elements": int(want.size)})
                break
            del p, W
        n += 1
        elements += int(want.size)
        print(f"  {name:34s} {want.shape[0]}x{want.shape[1]}  "
              f"{want.size} elements  OK")
        del got
    dt = time.perf_counter() - t0

    from drinkme.codec.experts import source_rows

    # the raw remainder: checkpoint weights neither packed as Linears nor a
    # source of a record (a per-expert piece, a shared expert's Linear)
    sourced = {t for t in truth if records and source_rows(f"{t}.weight", records, parts) is not None}
    missed = sorted(set(truth) - set(hm["tensors"]) - sourced)
    verdict = "FAIL" if failures else "PASS"
    for f in failures:
        print(f"  MISMATCH {f}")
    print(f"raw (not packed, streamed from the checkpoint at load): "
          f"{len(missed)} tensors — {', '.join(missed) or 'none'}")
    print(f"{verdict}: {n}/{hm['tensorCount']} head tensors, {elements} "
          f"elements, {len(failures)} mismatches, {dt:.1f}s")

    if out_json:
        with open(out_json, "w") as f:
            json.dump({"gate": "MTP head sub-pack bit-pin",
                       "pack_dir": pack_dir, "repo": repo, "revision": revision,
                       "tensors": n, "elements": elements, "gpu": use_gpu,
                       "raw_tensors": missed, "mismatches": failures,
                       "meanBpw": hm["meanBpw"], "rawBytes": hm["rawBytes"],
                       "residentBytes": hm["residentBytes"],
                       "verdict": verdict, "seconds": round(dt, 1)}, f, indent=1)
        print(f"wrote {out_json}")

    if selftest:
        if failures:
            print("SELFTEST PASSED: the flip was caught (this run's FAIL is correct)")
            return 0
        print("SELFTEST FAILED: the flip was NOT caught — this gate is broken",
              file=sys.stderr)
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    import os as _os

    try:
        _code = main()
    except SystemExit as e:
        _code = e.code if isinstance(e.code, int) else (1 if e.code else 0)
        if e.code and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    _os._exit(_code)  # os._exit discipline: TheRock torch _exit(0)s on atexit
