#!/usr/bin/env python3
"""THE EXPERTS' TRANSIENT, TAKEN APART (a scoping instrument): one
real MoE layer's two expert records off a pack, on the GPU, with the routes
bench/moe_prefill_scope.py recorded for that layer. Changes no code path.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_prefill_anatomy.py \\
        --pack-dir <pack> --scope <moe_prefill_scope out dir> [--layer-index 11] --json out.json

The records are installed through the loader's constructor (swap.make_experts
over the skeleton's experts module), so each runs at its served launch row
and decoder. ARMS (device time from one CUDA event pair around --steps
back-to-back launches, median of --passes passes; arms rotate within a pass;
GB-sized buffers, so no launch re-reads the last-level cache):

  wall      what this box streams: bench-local Triton read (a sum per
            program), write (zeros) and copy kernels over ~1.3 GB buffers,
            and torch's own copy_ / zero_; GB/s
  decode    radix_ops.decode_bits per record (the transient route's two
            launches) at 1, 2 (served), 4 and 8 warps, under the served
            decoder and under the scheduled one (DRINKME_RADIX_DECODER's
            choice, reselected by clearing _decoder's cache): GB read (the
            record's payload words, directory and palette: read_bytes) +
            GB written (bf16), GB/s against the walls. An ALU-bound decode
            would slow with the scheduled decoder's ~2.3x instructions; a
            bandwidth-bound one would not
  nowrite   the decode with nothing written: radix_ops.gemv_fused over the
            WHOLE record (every expert's rows, one x), and gemv_mc at M = 2,
            4, 8 (each block decoded once, applied to M rows); the raw twin
            (RAW=True, the bf16 transient read through the same launch) as
            the read wall of that kernel
  subset    decode_bits over the first n experts' rows (a prefix view of the
            record: its directory sliced), n = 16 .. E: is decode time linear
            in experts decoded (the touched-only cost model)?
  forward   transformers' experts forward (config._experts_implementation)
            over the resident bf16 transient at this layer's real routes per
            T (the stock arm's prefill experts; the transient route's non-
            decode part): wall with a synchronize, and device-busy time
            under torch.profiler (the sum of kernel self times)
  groupedmc the grouped multi-column route from existing pieces, per T <=
            1024 at the layer's real routes: the pairs sorted by expert,
            each touched expert's tokens in chunks of <= 8, and per chunk one
            radix_ops.gemv_mc over that expert's rows of each record (a view
            of the record, its directory sliced): each block decoded once per
            chunk, applied to the chunk's rows (up over the tokens' x, down
            over random activation rows); timed as launched from the host
            loop, and its kernels' own time under torch.profiler. Beside it,
            in the same process, the module's per-pair decode route and its
            transient route at the same routes (unfused: no fusion is routed
            here)
  gemm      F.linear (hipBLASLt) per projection at m rows, rotating over
            the E experts' weights: TFLOPS and the weight's GB/s, m = 8 ..
            1024; one 4096^3 GEMM for the box's bf16 rate
  dot       a bench-local Triton tl.dot bf16 GEMM at the same shapes (a
            rate probe of Triton's matrix cores here, not a decode kernel)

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
import torch
import triton
import triton.language as tl

TOKENS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
MS = (8, 16, 32, 64, 128, 256, 512, 1024)


@triton.jit
def _read(x, out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + offs, mask=offs < N, other=0)
    tl.store(out + pid, tl.sum(v, axis=0))


@triton.jit
def _write(y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + offs, tl.zeros((BLOCK,), tl.int32), mask=offs < N)


@triton.jit
def _copy(x, y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + offs, tl.load(x + offs, mask=offs < N), mask=offs < N)


@triton.jit
def _dot(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """c [M, N] = a [M, K] @ b[N, K]^T, bf16 in, fp32 accumulate, bf16 out."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        av = tl.load(a + rm[:, None] * K + (k0 + rk)[None, :], mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K),
                     other=0)
        bv = tl.load(b + rn[:, None] * K + (k0 + rk)[None, :], mask=(rn[:, None] < N) & ((k0 + rk)[None, :] < K),
                     other=0)
        acc += tl.dot(av, tl.trans(bv))
    tl.store(c + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def timed(fns: dict, steps: int, passes: int) -> dict:
    """{name: median ms per call}: each fn(i) launched `steps` times back to
    back between one event pair per pass (i = the call's index, for
    rotation), the arms rotating their order every pass."""
    names = list(fns)
    out = {n: [] for n in names}
    for n in names:  # warm (compile, first use)
        fns[n](0)
    torch.cuda.synchronize()
    for p in range(passes):
        order = names[p % len(names):] + names[:p % len(names)]
        for n in order:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for i in range(steps):
                fns[n](i)
            e.record()
            e.synchronize()
            out[n].append(s.elapsed_time(e) / steps)
    return {n: statistics.median(v) for n, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--scope", required=True, help="bench/moe_prefill_scope.py's out dir (routes.npz, scope.json)")
    ap.add_argument("--layer-index", type=int, default=None, help="index among the experts modules (default: middle)")
    ap.add_argument("--seq", default="concat-0")
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--passes", type=int, default=7)
    ap.add_argument("--skip", default="", help="comma list of arms to skip")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    skip = set(x for x in a.skip.split(",") if x)

    import drinkme
    from drinkme.arms import skeleton
    from drinkme.codec import radix_ops as ro
    from drinkme.codec.experts import module_params
    from drinkme.codec.pack import read_pack_tensor
    from drinkme.codec.swap import make_experts, to_device_twin
    from drinkme.serving.checkpoint import resolve_source
    from transformers import AutoConfig

    print(f"drinkme {drinkme.__file__}", flush=True)
    rec = {"bench": "moe_prefill_anatomy", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "triton": triton.__version__, "device": torch.cuda.get_device_name(0), "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), "load1_start": os.getloadavg()[0]}
    try:
        scope = json.load(open(os.path.join(a.scope, "scope.json")))
        names = scope["names"]
        li = a.layer_index if a.layer_index is not None else len(names) // 2
        module_path = names[li]
        routes = np.load(os.path.join(a.scope, "routes.npz"))
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        snap, _ = resolve_source(meta["hfRepo"], meta["revision"], a.pack_dir)
        cfg = AutoConfig.from_pretrained(snap)
        model = skeleton(cfg)
        skel = model.get_submodule(module_path)
        params = module_params(skel)
        packs = {p: read_pack_tensor(a.pack_dir, meta, f"{module_path}.{p}") for p in params}
        with torch.inference_mode():
            ex = make_experts(skel, packs, "cuda")
            del packs, model
            E, H, I = ex.num_experts, ex.H, ex.I
            k = int(routes[a.seq].shape[2])
            rec.update(module=module_path, layer_index=li, E=E, H=H, I=I, k=k, params=list(params),
                       impl=ex.config._experts_implementation)
            recs = {p: getattr(ex, p) for p in params}
            rd = {p: ro.read_bytes(r) for p, r in recs.items()}
            wr = {p: int(r["R"]) * int(r["C"]) * 2 for p, r in recs.items()}
            rec["record_read_bytes"], rec["record_bf16_bytes"] = rd, wr
            print(f"{module_path}: E {E}, H {H}, I {I}, k {k}; records "
                  + ", ".join(f"{p} [{r['R']}, {r['C']}] read {rd[p] / 1e9:.3f} GB -> bf16 {wr[p] / 1e9:.3f} GB "
                              f"(decoder {ro._args(r)[-1]}, launch {r['rx_launch']})" for p, r in recs.items()),
                  flush=True)
            dense = {p: ro.decode_weight(r) for p, r in recs.items()}  # the transient, resident here
            st = dict(steps=a.steps, passes=a.passes)

            # ---- wall ----
            if "wall" not in skip:
                n = 1280 * 1024 * 1024 // 4  # 1.34 GB of int32
                xs = [torch.empty(n, dtype=torch.int32, device="cuda").random_(0, 1 << 30) for _ in range(2)]
                ys = [torch.empty(n, dtype=torch.int32, device="cuda") for _ in range(2)]
                walls = {}
                for BLOCK, warps in ((4096, 4), (8192, 8), (16384, 8)):
                    grid = (triton.cdiv(n, BLOCK),)
                    part = torch.empty(grid[0], dtype=torch.int32, device="cuda")
                    t = timed({"read": lambda i: _read[grid](xs[i % 2], part, n, BLOCK, num_warps=warps),
                               "write": lambda i: _write[grid](ys[i % 2], n, BLOCK, num_warps=warps),
                               "copy": lambda i: _copy[grid](xs[i % 2], ys[i % 2], n, BLOCK, num_warps=warps)}, **st)
                    for kk, v in t.items():
                        gb = n * 4 * (2 if kk == "copy" else 1) / 1e9
                        walls[f"triton_{kk}_B{BLOCK}_w{warps}"] = {"ms": round(v, 3), "GB_s": round(gb / v * 1e3, 1)}
                t = timed({"torch_copy": lambda i: ys[i % 2].copy_(xs[i % 2]),
                           "torch_zero": lambda i: ys[i % 2].zero_()}, **st)
                walls["torch_copy"] = {"ms": round(t["torch_copy"], 3), "GB_s": round(2 * n * 4 / 1e9 / t["torch_copy"] * 1e3, 1)}
                walls["torch_zero"] = {"ms": round(t["torch_zero"], 3), "GB_s": round(n * 4 / 1e9 / t["torch_zero"] * 1e3, 1)}
                rec["wall"] = walls
                for kk, v in walls.items():
                    print(f"wall {kk}: {v['ms']} ms, {v['GB_s']} GB/s", flush=True)
                del xs, ys
                torch.cuda.empty_cache()

            # ---- decode ----
            if "decode" not in skip:
                rows = []
                for mode in ("", "scheduled"):
                    os.environ[ro.DECODER_ENV] = mode
                    ro._decoder.cache_clear()
                    fns = {}
                    for p, r in recs.items():
                        for w in (1, 2, 4, 8):
                            fns[(p, w)] = (lambda r, w: (lambda i: ro.decode_bits(r, w)))(r, w)
                    dec = {p: ro._args(r)[-1] for p, r in recs.items()}
                    t = timed(fns, **st)
                    for (p, w), v in t.items():
                        gbs = (rd[p] + wr[p]) / 1e9 / v * 1e3
                        rows.append({"decoder_env": mode or "served", "decoder": dec[p], "param": p, "warps": w,
                                     "ms": round(v, 3), "GB_s": round(gbs, 1)})
                        print(f"decode {p} decoder {dec[p]} ({mode or 'served'}) warps {w}: {v:.3f} ms, "
                              f"{rd[p] / 1e9:.3f} GB read + {wr[p] / 1e9:.3f} GB written = {gbs:.1f} GB/s", flush=True)
                os.environ.pop(ro.DECODER_ENV, None)
                ro._decoder.cache_clear()
                # the served call, both records back to back (CompressedExperts._weights)
                t = timed({"both": lambda i: [ro.decode_weight(r) for r in recs.values()]}, **st)
                tot = sum(rd.values()) + sum(wr.values())
                rows.append({"both_records_served_ms": round(t["both"], 3), "GB": round(tot / 1e9, 3),
                             "GB_s": round(tot / 1e9 / t["both"] * 1e3, 1)})
                print(f"decode both records (served): {t['both']:.3f} ms, {tot / 1e9:.3f} GB moved, "
                      f"{tot / 1e9 / t['both'] * 1e3:.1f} GB/s", flush=True)
                rec["decode"] = rows

            # ---- nowrite ----
            if "nowrite" not in skip:
                rows = []
                for p, r in recs.items():
                    R, C = int(r["R"]), int(r["C"])
                    tw = to_device_twin(dense[p].view(R, C), r["widths"], "cuda")
                    tw["rx_launch"] = dict(r["rx_launch"])
                    xs = [torch.randn(8, C, device="cuda").to(torch.bfloat16) for _ in range(2)]
                    fns = {("radix", 1): lambda i, r=r: ro.gemv_fused(r, xs[i % 2][0], None),
                           ("twin", 1): lambda i, tw=tw: ro.gemv_fused(tw, xs[i % 2][0], None)}
                    for M in (2, 4, 8):
                        fns[("radix", M)] = (lambda r, M: (lambda i: ro.gemv_mc(r, xs[i % 2][:M])))(r, M)
                        fns[("twin", M)] = (lambda tw, M: (lambda i: ro.gemv_mc(tw, xs[i % 2][:M])))(tw, M)
                    t = timed(fns, **st)
                    for (kind, M), v in t.items():
                        gb = (rd[p] if kind == "radix" else wr[p]) / 1e9
                        rows.append({"param": p, "kind": kind, "M": M, "ms": round(v, 3), "read_GB_s": round(gb / v * 1e3, 1),
                                     "Gweights_s": round(R * C / v / 1e6, 1)})
                        print(f"nowrite {p} {kind} M {M}: {v:.3f} ms, {gb:.3f} GB read at {gb / v * 1e3:.1f} GB/s, "
                              f"{R * C / v / 1e6:.1f} Gweights/s", flush=True)
                    del tw, xs
                rec["nowrite"] = rows

            # ---- subset ----
            if "subset" not in skip:
                rows = []
                for p, r in recs.items():
                    R, C, B = int(r["R"]), int(r["C"]), int(r["block_size"])
                    nb = triton.cdiv(C, B)
                    per = R // E
                    fns = {}
                    for ne in (16, 32, 64, 96, E):
                        sub = {**r, "R": ne * per, "rx_offsets": r["rx_offsets"][: ne * per * nb + 1]}
                        fns[ne] = (lambda sub: (lambda i: ro.decode_bits(sub)))(sub)
                    t = timed(fns, **st)
                    for ne, v in t.items():
                        rows.append({"param": p, "experts": ne, "ms": round(v, 3), "per_expert_us": round(1e3 * v / ne, 1)})
                        print(f"subset {p}: first {ne} experts {v:.3f} ms ({1e3 * v / ne:.1f} us an expert)", flush=True)
                rec["subset"] = rows

            # ---- forward ----
            if "forward" not in skip:
                rows = []
                stock = ex._stock
                g = torch.Generator(device="cuda").manual_seed(238)
                for T in (int(x) for x in a.tokens.split(",")):
                    for sname in (a.seq, "bench"):
                        idx = torch.from_numpy(routes[sname][li, :T].astype(np.int64)).cuda()
                        x = (torch.randn(T, H, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
                        w = torch.softmax(torch.randn(T, k, device="cuda", generator=g), -1).to(torch.bfloat16)
                        with ex._attached({q: dense[q].view(ex._shape(q)) for q in params}):
                            for _ in range(2):
                                stock(x, idx, w)
                            torch.cuda.synchronize()
                            walls = []
                            for _ in range(5):
                                t0 = time.perf_counter()
                                stock(x, idx, w)
                                torch.cuda.synchronize()
                                walls.append((time.perf_counter() - t0) * 1e3)
                            from torch.profiler import ProfilerActivity, profile

                            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                                for _ in range(3):
                                    stock(x, idx, w)
                                torch.cuda.synchronize()
                        kern = {}
                        from torch.autograd import DeviceType

                        for ev in prof.key_averages():
                            if getattr(ev, "device_type", None) != DeviceType.CUDA:
                                continue  # the kernels' own entries only (a CPU op's self device time repeats them)
                            dt = getattr(ev, "self_device_time_total", None)
                            if dt is None:
                                dt = getattr(ev, "self_cuda_time_total", 0)
                            if dt:
                                kern[ev.key] = (kern.get(ev.key, (0, 0))[0] + dt / 3 / 1e3, ev.count / 3)
                        busy = sum(v for v, _ in kern.values())
                        gemm = sum(v for kk, (v, _) in kern.items() if any(s in kk.lower() for s in ("gemm", "cijk", "mm", "matmul", "hipblaslt")))
                        n_launch = sum(c for _, c in kern.values())
                        top = sorted(kern.items(), key=lambda kv: -kv[1][0])[:6]
                        cnt = np.bincount(routes[sname][li, :T].reshape(-1).astype(np.int64), minlength=E)
                        rows.append({"T": T, "seq": sname, "wall_ms": round(statistics.median(walls), 3),
                                     "device_busy_ms": round(busy, 3), "gemm_like_ms": round(gemm, 3),
                                     "kernels_per_call": round(n_launch, 1), "touched": int((cnt > 0).sum()),
                                     "top": [(kk, round(v, 3), c) for kk, (v, c) in top]})
                        print(f"forward T {T:5d} {sname:8s}: wall {rows[-1]['wall_ms']:.3f} ms, device busy {busy:.3f} ms "
                              f"(GEMM-like {gemm:.3f}), {n_launch:.0f} kernels a call, {int((cnt > 0).sum())} experts touched; "
                              f"top {[(kk[:40], round(v, 2), c) for kk, (v, c) in top[:3]]}", flush=True)
                rec["forward"] = rows

            # ---- groupedmc: decode each touched expert once per <= 8 of its tokens ----
            if "groupedmc" not in skip:
                rows = []
                p_up, p_dn = params
                r_up, r_dn = recs[p_up], recs[p_dn]
                nb = {p: triton.cdiv(int(recs[p]["C"]), int(recs[p]["block_size"])) for p in params}
                per = {p: int(recs[p]["R"]) // E for p in params}

                def sub(p, e):
                    r = recs[p]
                    return {**r, "R": per[p], "rx_offsets": r["rx_offsets"][e * per[p] * nb[p]: (e + 1) * per[p] * nb[p] + 1]}

                subs = {p: [sub(p, e) for e in range(E)] for p in params}
                for T in (int(x) for x in a.tokens.split(",") if int(x) <= 1024):
                    r_np = routes[a.seq][li, :T].astype(np.int64)
                    x = (torch.randn(T, H, device="cuda") * 0.5).to(torch.bfloat16)
                    hdim = per[p_up] // (2 if ex.has_gate else 1)
                    hrows = (torch.randn(T * k, hdim, device="cuda") * 0.5).to(torch.bfloat16)
                    pairs = np.argsort(r_np.reshape(-1), kind="stable")
                    ids = r_np.reshape(-1)[pairs]
                    chunks = []  # (expert, token rows [<=8], pair rows [<=8])
                    for e in np.unique(ids):
                        sel = pairs[ids == e]
                        for c0 in range(0, len(sel), 8):
                            pr = sel[c0:c0 + 8]
                            chunks.append((int(e), torch.from_numpy(pr // k).cuda(), torch.from_numpy(pr).cuda()))
                    xs = [(e, x.index_select(0, t), hrows.index_select(0, pp)) for e, t, pp in chunks]

                    def grouped(i, xs=xs):
                        for e, xt, hp in xs:
                            ro.gemv_mc(subs[p_up][e], xt)
                            ro.gemv_mc(subs[p_dn][e], hp)

                    idx = torch.from_numpy(r_np).cuda()
                    w = torch.softmax(torch.randn(T, k, device="cuda"), -1).to(torch.bfloat16)
                    fns = {"groupedmc": grouped,
                           "decode_route": lambda i: ex._forward(x, idx, w, "decode"),
                           "transient_route": lambda i: ex._forward(x, idx, w, "prefill")}
                    t = timed(fns, steps=2, passes=5)
                    # the host's share: the same loop timed by the wall clock around a synchronize
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    grouped(0)
                    torch.cuda.synchronize()
                    host = (time.perf_counter() - t0) * 1e3
                    # the kernels' own time (what one grouped launch would cost, launch gaps aside)
                    from torch.autograd import DeviceType
                    from torch.profiler import ProfilerActivity, profile

                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        grouped(0)
                        torch.cuda.synchronize()
                    busy = sum(ev.self_device_time_total for ev in prof.key_averages()
                               if getattr(ev, "device_type", None) == DeviceType.CUDA) / 1e3
                    rows.append({"T": T, "chunks": len(chunks), "launches": 2 * len(chunks),
                                 **{kk: round(v, 3) for kk, v in t.items()}, "groupedmc_wall_ms": round(host, 3),
                                 "groupedmc_kernels_ms": round(busy, 3)})
                    print(f"groupedmc T {T:5d}: {len(chunks)} chunks ({2 * len(chunks)} gemv_mc launches): "
                          f"{t['groupedmc']:.3f} ms (wall {host:.3f}, kernels alone {busy:.3f}); per-pair decode route "
                          f"{t['decode_route']:.3f} ms; transient route {t['transient_route']:.3f} ms", flush=True)
                rec["groupedmc"] = rows

            # ---- gemm (hipBLASLt) ----
            if "gemm" not in skip:
                rows = []
                shapes = {p: (int(recs[p]["R"]) // E, int(recs[p]["C"])) for p in params}  # [N, K] per expert
                for p, (N, K) in shapes.items():
                    W = dense[p].view(E, N, K)
                    for m in MS:
                        xs = [torch.randn(m, K, device="cuda").to(torch.bfloat16) for _ in range(2)]
                        t = timed({"mm": lambda i: torch.nn.functional.linear(xs[i % 2], W[i % E])}, **st)["mm"]
                        rows.append({"param": p, "m": m, "N": N, "K": K, "ms": round(t, 4),
                                     "TFLOPS": round(2 * m * N * K / t / 1e9, 2), "weight_GB_s": round(N * K * 2 / t / 1e6, 1)})
                        print(f"gemm {p} [{m}, {K}] x [{N}, {K}]^T: {t * 1e3:.1f} us, {2 * m * N * K / t / 1e9:.2f} TFLOPS, "
                              f"weight {N * K * 2 / t / 1e6:.1f} GB/s", flush=True)
                a4 = torch.randn(4096, 4096, device="cuda").to(torch.bfloat16)
                b4 = torch.randn(4096, 4096, device="cuda").to(torch.bfloat16)
                t = timed({"big": lambda i: a4 @ b4}, **st)["big"]
                rows.append({"big_4096": round(t, 3), "TFLOPS": round(2 * 4096 ** 3 / t / 1e9, 2)})
                print(f"gemm 4096^3: {t:.3f} ms, {2 * 4096 ** 3 / t / 1e9:.2f} TFLOPS", flush=True)
                rec["gemm"] = rows

            # ---- dot (Triton) ----
            if "dot" not in skip:
                rows = []
                shapes = {p: (int(recs[p]["R"]) // E, int(recs[p]["C"])) for p in params}
                for p, (N, K) in shapes.items():
                    W = dense[p].view(E, N, K)
                    for m in (16, 32, 64, 128, 256, 1024):
                        x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
                        c = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
                        best = None
                        for BM, BN, BK, warps in ((16, 64, 64, 4), (32, 64, 64, 4), (64, 64, 64, 4), (64, 128, 64, 8),
                                                  (128, 128, 32, 8), (128, 64, 64, 8)):
                            if BM > max(16, m):
                                continue
                            grid = (triton.cdiv(m, BM), triton.cdiv(N, BN))
                            try:
                                t = timed({"dot": lambda i: _dot[grid](x, W[i % E], c, m, N, K, BM, BN, BK,
                                                                       num_warps=warps)}, steps=a.steps, passes=3)["dot"]
                            except Exception as e:  # noqa: BLE001 — a config the compiler refuses is skipped
                                print(f"dot config {(BM, BN, BK, warps)} failed: {type(e).__name__}", flush=True)
                                continue
                            if best is None or t < best[0]:
                                best = (t, (BM, BN, BK, warps))
                        ref = torch.nn.functional.linear(x, W[0])
                        _dot[(triton.cdiv(m, best[1][0]), triton.cdiv(N, best[1][1]))](x, W[0], c, m, N, K, *best[1][:3],
                                                                                         num_warps=best[1][3])
                        err = float((c.float() - ref.float()).abs().max() / ref.float().abs().max())
                        t = best[0]
                        rows.append({"param": p, "m": m, "ms": round(t, 4), "config": best[1],
                                     "TFLOPS": round(2 * m * N * K / t / 1e9, 2), "weight_GB_s": round(N * K * 2 / t / 1e6, 1),
                                     "rel_err_vs_F_linear": err})
                        print(f"dot {p} m {m}: {t * 1e3:.1f} us at {best[1]}, {2 * m * N * K / t / 1e9:.2f} TFLOPS, "
                              f"weight {N * K * 2 / t / 1e6:.1f} GB/s (max rel err vs F.linear {err:.1e})", flush=True)
                rec["dot"] = rows
        rec["load1_end"] = os.getloadavg()[0]
        rec["verdict"] = f"DONE {a.json}"
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        rec["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    with open(a.json, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print(f"VERDICT: {rec['verdict']}", flush=True)
    return 0 if rec["verdict"].startswith("DONE") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
