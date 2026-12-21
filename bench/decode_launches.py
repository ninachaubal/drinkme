#!/usr/bin/env python3
"""Launches per decode step, where they come from, and what they cost the
host: ONE arm per process, loaded and routed as `drinkme bench` loads and
routes it, then

  1. decode tok/s: arms.timed_decode, the bench's own loop and function
     (the bench prompt, N_NEW tokens, DECODE_REPS timed reps after one
     untimed), --rounds times;
  2. the census: torch.profiler over --steps T = 1 steps of that loop,
     each in a `decode_step#i` range: kernels per step, host time per step
     (the range), GPU busy time (the union of kernel intervals); then the
     same steps again with a profiler range around every module, so each
     kernel is charged to the innermost module class its launch sat in
     ("Qwen3MoeRMSNorm", "RadixCompressedLinear", "Qwen3MoeAttention" for
     the attention's own glue, ...) and named, with its device time; the
     hooks cost host time, so only the clean pass's host times are results;
  3. the host floor (bench/host_floor.py's stub method, in place on the same
     tree, last): every compressed Linear's kernel and every
     CompressedExperts forward replaced by a no-op of the same shape, and
     timed_decode again. 1 / floor is the host and framework time a token,
     plus the glue kernels' own device time.

    PY=.venv/bin/python
    flock -n /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/decode_launches.py \\
        --pack-dir ~/.cache/drinkme/packs/<pack> --json out.json [--arm twin]

`--arm twin` loads the bench's twin arm from the pack's bound snapshot
(arms.load_twin_streaming over the pack's own plan, its tensorInfo) and
skips the floor (there is no compressed kernel to stub). Read the printed
DECODE_LAUNCHES lines, never the exit status.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def _layers(model) -> int:
    cfg = getattr(model, "config", None)
    cfg = getattr(cfg, "text_config", None) or cfg
    return int(getattr(cfg, "num_hidden_layers", 0) or 0)


def scope_hooks(model):
    """A profiler range named by its module's class around every module
    that has no children (and every attention / router / sparse-block /
    decoder-layer module), so a kernel is charged to the innermost class
    its launch sat in. Returns the hook handles."""
    from torch.autograd.profiler import record_function

    stack: list = []
    handles = []

    def pre(m, args, _name):
        rf = record_function(f"scope:{_name}")
        rf.__enter__()
        stack.append(rf)

    def post(m, args, out):
        stack.pop().__exit__(None, None, None)

    for _qual, mod in model.named_modules():
        cls = type(mod).__name__
        leaf = not any(True for _ in mod.children())
        if not (leaf or any(k in cls for k in ("Attention", "Router", "SparseMoe", "DecoderLayer",
                                                "GatedDeltaNet", "MLP", "Experts"))):
            continue
        handles.append(mod.register_forward_pre_hook(lambda m, a, _n=cls: pre(m, a, _n)))
        handles.append(mod.register_forward_hook(post))
    return handles


def census(model, ids, steps: int, trace: str, scoped: bool) -> dict:
    """`steps` T = 1 steps of the bench loop under the profiler (after a
    prefill and two warm steps); per step: kernels, host us, GPU busy us;
    with `scoped`, kernels per (innermost module class, kernel name)."""
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from decode_step_profile import innermost, load_trace, union_us

    res = model(ids, use_cache=True)
    past = res.past_key_values
    out = torch.cat([ids, res.logits[:, -1, :].argmax(-1, keepdim=True)], -1)

    def step():
        nonlocal past, out
        r = model(out[:, -1:], past_key_values=past, use_cache=True)
        past = r.past_key_values
        out = torch.cat([out, r.logits[:, -1, :].argmax(-1, keepdim=True)], -1)

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    handles = scope_hooks(model) if scoped else []
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            for i in range(steps):
                with record_function(f"decode_step#{i}"):
                    step()
            torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()
    prof.export_chrome_trace(trace)
    tr = load_trace(trace)
    stepr = sorted((a for a in tr["annos"] if a["name"].startswith("decode_step#")), key=lambda a: a["ts"])
    ks = sorted(((tr["launches"][k["corr"]]["ts"], k) for k in tr["kernels"] if k["corr"] in tr["launches"]),
                key=lambda x: x[0])
    step_of = innermost(stepr, [t for t, _ in ks])
    scopes = [a for a in tr["annos"] if a["name"].startswith("scope:")]
    scope_of = innermost(scopes, [t for t, _ in ks]) if scoped else [None] * len(ks)
    per: dict = {}
    by: dict = {}
    dev: dict = {}
    for (t, k), s, sc in zip(ks, step_of, scope_of):
        if s is None:
            continue
        per.setdefault(s["name"], []).append(k)
        if scoped:
            key = (sc["name"][6:] if sc else "(no module)", k["name"][:90])
            by[key] = by.get(key, 0) + 1
            dev[key] = dev.get(key, 0.0) + k["dur"]
    rows = []
    for a in stepr:
        kk = per.get(a["name"], [])
        rows.append({"host_us": round(a["dur"], 1), "kernels": len(kk),
                     "busy_us": round(union_us([(k["ts"], k["ts"] + k["dur"]) for k in kk]), 1)})

    def med(key):
        xs = sorted(r[key] for r in rows)
        return xs[len(xs) // 2]

    rep = {"steps": len(rows), "kernels": med("kernels"), "host_us": med("host_us"), "busy_us": med("busy_us"),
           "rows": rows}
    if scoped:
        n = max(len(rows), 1)
        by_scope: dict = {}
        for (sc, _name), c in by.items():
            by_scope[sc] = by_scope.get(sc, 0) + c
        rep["by_scope"] = {sc: round(c / n, 1) for sc, c in sorted(by_scope.items(), key=lambda x: -x[1])}
        rep["by_kernel"] = [{"scope": sc, "kernel": name, "per_step": round(c / n, 1),
                             "us_per_step": round(dev[(sc, name)] / n, 1)}
                            for (sc, name), c in sorted(by.items(), key=lambda x: -x[1])]
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--arm", choices=("compressed", "twin"), default="compressed")
    ap.add_argument("--json", required=True)
    ap.add_argument("--trace-dir", default=None, help="where the profiler traces go (default: beside --json)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=2, help="timed_decode calls (each DECODE_REPS timed reps)")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--no-census", action="store_true")
    ap.add_argument("--min-available-gb", type=float, default=70.0)
    a = ap.parse_args()

    avail = _available_gb()
    if avail < a.min_available_gb:
        print(f"DECODE_LAUNCHES: REFUSED — MemAvailable {avail:.1f} GB < {a.min_available_gb}", flush=True)
        return 2
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch

    import drinkme
    from drinkme import arms
    from drinkme.bench import PROMPT
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    torch.set_grad_enabled(False)
    with open(os.path.join(a.pack_dir, "meta.json")) as f:
        meta = json.load(f)
    repo, rev = meta["hfRepo"], meta.get("revision")
    trace_dir = a.trace_dir or os.path.dirname(os.path.abspath(a.json))
    os.makedirs(trace_dir, exist_ok=True)
    out: dict = {"arm": a.arm, "pack_dir": a.pack_dir, "model": repo, "revision": rev,
                 "drinkme": drinkme.__file__, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                 "mem_available_gb": round(avail, 1),
                 "env": {k: v for k, v in os.environ.items() if k.startswith("DRINKME_")}}
    print(f"drinkme {drinkme.__file__}; {repo}@{rev}; arm {a.arm}; MemAvailable {avail:.1f} GB", flush=True)

    def save():
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)

    snap, _resolved = resolve_source(repo, rev, a.pack_dir)
    t0 = time.time()
    if a.arm == "compressed":
        model, _stats, _m = arms.load_pack_compressed(repo, rev, a.pack_dir, device="cuda", snap=snap)
    else:
        plan = {n: {"codec": i["codec"], "widths": i.get("widths")} for n, i in meta["tensorInfo"].items()}
        model, _ = arms.load_twin_streaming(repo, rev, device="cuda", snap=snap, plan=plan)
    route = route_kernels(model, "cuda")
    model.eval()
    out["load_s"] = round(time.time() - t0, 1)
    out["route"] = route
    out["layers"] = _layers(model)
    out["resident_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
    print(f"[launches] loaded in {out['load_s']} s, routed {describe(route)}", flush=True)
    tok = tokenizer(snap, None)
    ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()

    with torch.inference_mode():
        samples = []
        for _ in range(a.rounds):
            out.setdefault("load1_before_timed", []).append(os.getloadavg()[0])
            _toks, s = arms.timed_decode(model, ids)
            samples += s
        samples.sort()
        out["decode_tok_s"] = samples
        out["decode_median"] = samples[len(samples) // 2]
        out["tokens"] = _toks[0, ids.shape[1]:].tolist()
        print(f"DECODE_LAUNCHES {a.arm}: decode {out['decode_median']:.2f} tok/s (samples {samples}; "
              f"load1 {out['load1_before_timed']})", flush=True)
        save()

        if not a.no_census:
            clean = census(model, ids, a.steps, os.path.join(trace_dir, f"{a.arm}_clean.json"), scoped=False)
            out["census"] = clean
            print(f"DECODE_LAUNCHES {a.arm}: {clean['kernels']} kernels/step "
                  f"({clean['kernels'] / max(out['layers'], 1):.1f} a layer), host {clean['host_us'] / 1e3:.2f} ms, "
                  f"GPU busy {clean['busy_us'] / 1e3:.2f} ms under the profiler", flush=True)
            scoped = census(model, ids, max(3, a.steps // 2), os.path.join(trace_dir, f"{a.arm}_scoped.json"),
                            scoped=True)
            out["census_scoped"] = {k: v for k, v in scoped.items() if k != "rows"}
            for sc, n in list(scoped["by_scope"].items())[:16]:
                print(f"    {sc:42s} {n:8.1f}/step", flush=True)
            save()

        if a.arm == "compressed" and not a.no_floor:
            from host_floor import StubbedExperts, StubbedLinear

            from drinkme.codec.swap import CompressedLinear
            from drinkme.codec.swap_experts import CompressedExperts

            stubbed = {"linears": 0, "experts": 0}
            for m in list(model.modules()):
                if isinstance(m, CompressedExperts):
                    m.__class__ = type("StubbedCompressedExperts", (StubbedExperts, CompressedExperts), {})
                    stubbed["experts"] += 1
                elif isinstance(m, CompressedLinear):
                    m.__class__ = StubbedLinear
                    stubbed["linears"] += 1
            arms.free_all()
            out["load1_before_floor"] = os.getloadavg()[0]
            _t, floor = arms.timed_decode(model, ids)
            floor.sort()
            out["floor_tok_s"] = floor
            f = floor[len(floor) // 2]
            out["stubbed"] = stubbed
            out["host_ms_per_token"] = round(1e3 / f, 2)
            out["total_ms_per_token"] = round(1e3 / out["decode_median"], 2)
            out["host_fraction"] = round(out["decode_median"] / f, 4)
            print(f"DECODE_LAUNCHES {a.arm}: host floor {f:.2f} tok/s = {out['host_ms_per_token']} ms/token of "
                  f"{out['total_ms_per_token']} ({out['host_fraction']:.3f})", flush=True)
            save()
    save()
    print(f"DECODE_LAUNCHES {a.arm}: DONE -> {a.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
