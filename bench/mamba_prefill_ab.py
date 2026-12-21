#!/usr/bin/env python3
"""The mamba-prefill route's A/B on a nemotron_h pack: one arm per process (compressed: the bench's pack loader, arms.load_pack_compressed;
stock: the bench's streamed stock loader, arms.load_stock_streaming), routed by route_kernels as every arm is, then
the mamba-prefill route off (DRINKME_MAMBA_PREFILL=torch) and on (=fla), each:
  - arms.timed_prefill and arms.timed_ttft at 512 and 4096 (the bench's own: 1 untimed rep + --reps), the bench's
    prompt (arms.build_prefill_ids)
  - a new-length series: each call a length this process (and its MIOpen user db, which the caller makes empty)
    never saw, TTFT-shaped (prefill with a cache + the first token's argmax)
  - the per-block decomposition at 512 and 4096 by synchronized forward hooks (N3's prefill_profile): the 23 Mamba
    mixers (and their in_proj/out_proj), the 23 MoE blocks (gate, experts, shared experts), the 6 attention blocks
Everything under torch.inference_mode(). Run each arm in its own process under the GPU lock, with an empty
MIOpen user db so the new-length series meets MIOpen's Find where the torch references would:

    PY=.venv/bin/python P=<the pack dir>
    MIOPEN_USER_DB_PATH=$(mktemp -d) flock /tmp/drinkme-gpu.lock choom -n 1000 -- \
        $PY bench/mamba_prefill_ab.py compressed --pack-dir $P --json out_compressed.json
    MIOPEN_USER_DB_PATH=$(mktemp -d) flock /tmp/drinkme-gpu.lock choom -n 1000 -- \
        $PY bench/mamba_prefill_ab.py stock --pack-dir $P --json out_stock.json

The last lines are SUMMARY lines, one per route: prefill tok/s and TTFT at 512 and 4096 (medians)."""
import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict

import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["compressed", "stock"])
    ap.add_argument("--pack-dir", required=True, help="the pack (stock reads its bound snapshot)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--order", default="off,on")
    ap.add_argument("--series", default="512,4096")
    ap.add_argument("--series-reps", type=int, default=3)
    ap.add_argument("--profile-reps", type=int, default=2)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    import drinkme
    from drinkme import arms
    from drinkme.serving import mamba_prefill as mp
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    print(f"drinkme {drinkme.__file__}; MIOPEN_USER_DB_PATH {os.environ.get('MIOPEN_USER_DB_PATH')}", flush=True)
    PACK = a.pack_dir
    meta = json.load(open(os.path.join(PACK, "meta.json")))
    repo, rev = meta["hfRepo"], meta["revision"]
    snap, resolved = resolve_source(repo, rev, PACK)
    tok = tokenizer(snap, None)
    out = {"arm": a.arm, "repo": repo, "revision": resolved, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "miopen_user_db": os.environ.get("MIOPEN_USER_DB_PATH"),
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), "load1_start": os.getloadavg()[0]}
    with torch.inference_mode():
        t0 = time.time()
        if a.arm == "compressed":
            model, _stats, _ = arms.load_pack_compressed(repo, rev, PACK, "cuda", snap=snap)
        else:
            model = arms.load_stock_streaming(repo, rev, device="cuda", snap=snap)
        out["load_s"] = round(time.time() - t0, 1)
        route = route_kernels(model, "cuda")
        out["routing"] = route
        out["allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        print(f"loaded {a.arm} in {out['load_s']} s; {describe(route)}; allocated {out['allocated_gb']} GB",
              flush=True)

        # the per-block hooks, accumulating only while `prof` is set
        acc, starts, prof = defaultdict(float), {}, [False]

        def pre(name):
            def f(mod, args, kwargs=None):
                if prof[0]:
                    torch.cuda.synchronize()
                    starts[name] = time.perf_counter()
            return f

        def post(name):
            def f(mod, args, res, kwargs=None):
                if prof[0]:
                    torch.cuda.synchronize()
                    acc[name] += time.perf_counter() - starts[name]
            return f

        layers = model.model.layers if hasattr(model, "model") else model.backbone.layers
        kinds = defaultdict(int)
        for layer in layers:
            kind = layer.block_type
            kinds[kind] += 1
            layer.mixer.register_forward_pre_hook(pre(kind))
            layer.mixer.register_forward_hook(post(kind))
            subs = {"moe": ("gate", "experts", "shared_experts"), "mamba": ("in_proj", "out_proj")}.get(kind, ())
            for sub in subs:
                m = getattr(layer.mixer, sub)
                m.register_forward_pre_hook(pre(f"{kind}.{sub}"))
                m.register_forward_hook(post(f"{kind}.{sub}"))
        out["blocks"] = dict(kinds)

        ids = {n: torch.tensor([arms.build_prefill_ids(tok, n)], device="cuda") for n in (512, 4096)}

        def set_route(on):
            os.environ[mp.ENV] = "fla" if on else "torch"
            got = mp.route(model, "cuda")
            assert got == ("fla" if on else "torch"), got

        def ttft_once(x):
            torch.cuda.synchronize()
            t = time.perf_counter()
            o = model(x, use_cache=True, logits_to_keep=1)
            o.logits[:, -1, :].argmax(-1)
            torch.cuda.synchronize()
            return time.perf_counter() - t

        bases = [int(x) for x in a.series.split(",") if x]
        for ri, name in enumerate(a.order.split(",")):
            set_route(name == "on")
            r = {"load1_before": os.getloadavg()[0]}
            for n in (512, 4096):
                r[f"prefill_tok_s_{n}"] = arms.timed_prefill(model, ids[n], a.reps)
                r[f"ttft_s_{n}"] = arms.timed_ttft(model, ids[n], a.reps)
                print(f"{a.arm} route {name} T {n}: prefill {r[f'prefill_tok_s_{n}']} tok/s; "
                      f"ttft {r[f'ttft_s_{n}']} s", flush=True)
            series = []
            for base in bases:
                for k in range(a.series_reps):
                    n = base + 1 + k + 10 * ri  # never seen by this process or its (empty) MIOpen db
                    x = torch.tensor([arms.build_prefill_ids(tok, n)], device="cuda")
                    s = ttft_once(x)
                    series.append({"T": n, "ttft_s": round(s, 4), "tok_s": round(n / s, 1)})
                    print(f"{a.arm} route {name} new length {n}: {s:.3f} s ({n / s:.1f} tok/s)", flush=True)
            r["new_length_series"] = series
            prof_rows = {}
            for n in (512, 4096):
                rows = []
                for _ in range(a.profile_reps):
                    acc.clear()
                    prof[0] = True
                    s = ttft_once(ids[n])
                    prof[0] = False
                    rows.append({"wall_s": round(s, 4), **{k: round(v, 4) for k, v in sorted(acc.items())}})
                prof_rows[n] = rows
                print(f"{a.arm} route {name} T {n} blocks: {rows[-1]}", flush=True)
            r["blocks"] = prof_rows
            r["load1_after"] = os.getloadavg()[0]
            out[name] = r
    out["load1_end"] = os.getloadavg()[0]
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1)
    med = lambda xs: statistics.median(xs)
    for name in a.order.split(","):
        r = out[name]
        print(f"SUMMARY {a.arm} route {name}: prefill 512 {med(r['prefill_tok_s_512'])} tok/s, "
              f"ttft 512 {med(r['ttft_s_512'])} s; prefill 4096 {med(r['prefill_tok_s_4096'])} tok/s, "
              f"ttft 4096 {med(r['ttft_s_4096'])} s", flush=True)
    print(f"receipt {a.json}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
