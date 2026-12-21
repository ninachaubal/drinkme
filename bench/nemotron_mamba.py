"""NEMOTRON-H's MAMBA2 MIXER ON THE GPU: transformers' torch
fallback against candidate kernels, on one real layer of Lightning-30B-A3B
or Bolt-74B-A9B (the checkpoint's first shard(s): embeddings, layers 0-2),
over real text. Changes no code path; the candidates are
bench/nemotron_mamba_kernels.py's and fla's.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/nemotron_mamba.py run \\
        --config config.json --shard model-00001-of-00014.safetensors [--shard ...] \\
        --tokenizer tokenizer.json --layer 0 --json verification/nemotron_mamba_lightning.json
    # MIOpen's depthwise conv on its first calls, each in a fresh process
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/nemotron_mamba.py conv-first-call \\
        --json verification/nemotron_mamba_conv_first.json

Every mixer runs with time_step_limit = (0, inf): the dt clamp is off in
prefill and decode, as decided 2026-10-23, so prefill and
decode compute one recurrence. The text is the repository's docs/*.md,
tokenized and concatenated; layer L's input is the model's own (the
embeddings, then layers 0 .. L-1 in prefill).

WHAT RUNS (`run`):

  fallback   NemotronHMamba2Mixer's own forward: prefill through
             causal_conv1d_fn (MIOpen's depthwise conv) and mamba2_chunk_scan
             (fp32 einsums over 128-token chunks); a T = 1 step through
             causal_conv1d_update and mamba2_selective_state_update over the
             cache (DynamicCache's LinearAttentionLayer: conv state bf16
             [1, conv_dim, 4], recurrent state fp32 [1, H, P, N]). The bench
             re-traces both branches op for op to keep their intermediates,
             and checks the re-trace equals the module's forward bit for bit
  match      bench/nemotron_mamba_kernels.py at MATCH: conv_update, ssu,
             gated_norm, one launch each, the fallback's roundings kept
  fp32       the same kernels at FP32: mamba_ssm's arithmetic
  fla-conv   fla's causal_conv1d_update (fla.modules.conv.triton.ops, the
             conv in fp32 with bias and silu, one rounding) in place of
             conv_update, ssu and gated_norm at MATCH
  prefill    fla's causal_conv1d (the kernel serving/deltanet_conv.py routes
             the DeltaNet prefill conv to on ROCm, silu kept apart) for the
             conv, and fla's chunk_simple_gla for the scan: Mamba2's SSD is
             simple GLA with q = C, k = B, v = x * dt, the per-head log
             decay g = dt * A, scale 1 (inputs bf16, or fp32)

THE REFERENCE. An fp64 recurrence from the same bf16 in_proj outputs (the
conv, softplus, exp, the state update, y = state . C + D x, the gated
norm and out_proj, all fp64, one token at a time), the state carried in
fp64. Every arm's error is relative L2 against it, over every position:
that is the noise each arm carries, the fallback's included. `bitwise` is
the fraction of an arm's outputs equal to the fallback's bit for bit.

DECODE runs --seq T = 1 steps after a --warm-prefill of the fallback (each
arm starts from the fallback's states, copied); PREFILL is --prefill tokens
from a zero state.

TIMING. Arms interleaved over --rounds rounds with the order rotated; per
arm one event pair around --steps back-to-back steps (decode) or one call
(prefill), host enqueue time beside it, medians reported. The decode step
is the whole block (input RMSNorm, in_proj, the mixer, out_proj, the
residual), the projections plain bf16 F.linear in every arm; `glue` times
the mixer without its two projections. A profiler census of --census-steps
steps gives kernels a step, GPU busy time (the union of kernel intervals)
and host time, by kernel name. No triton.testing.do_bench.

THE CHECKS (VERDICT: PASS needs all): the shard fills every parameter;
the re-traced fallback equals the module (decode and prefill); every arm's
output is finite; each candidate's error against the reference is at most
--max-err-ratio times the fallback's own (MATCH and FP32 decode, the
prefill candidates). The last line is `VERDICT: PASS` or `VERDICT: FAIL:
<checks>`.

`chunked` runs a prefill in equal chunks over the cache (the state carried
from chunk to chunk, as serving's chunked prefill does) for the fallback
and the fla candidates (the conv over the cache's window, chunk_simple_gla
from the recurrent state), then T = 1 steps on each arm's state, against
the fp64 recurrence.

`route` runs serving/mamba_prefill.py's route on the layer through the
mixer class's own forward: the two prefill functions as transformers
resolved them (torch), the route's adapters (fla, as served), and the same
adapters over bf16 q/k/v (fla-bf16, a measurement only), each against the
fp64 recurrence: a single-shot prefill over a fresh cache, the same prefill
in chunks over the cache (the state carried), one-token steps after it
beside one forward over the whole sequence, and with --time-lengths the
mixer's time by length (each length's first call in the process, then its
steady state). PASS: the route's output and state errors within
--max-err-ratio of the torch references' own, single shot, chunked and
after the prefill.

`conv-first-call` spawns a fresh process per MIOpen state and times the
depthwise conv's first and later calls at the decode shape [1, conv_dim, 5]
and at prefill lengths, for both models' conv_dim: `warm` against copies of
this user's MIOpen find-db and kernel cache, `cold` against empty ones
(MIOPEN_USER_DB_PATH, MIOPEN_CUSTOM_CACHE_DIR), and in each two long and two
short prefill lengths never seen before (MIOpen runs a Find for every input
shape its find-db lacks).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

INF = float("inf")
# the ssu launch (programs of BP head-dim rows, at num_warps); `run` sweeps it
SSU_CFG = {"bp": 16, "num_warps": 4}


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001 — provenance is a nicety
        return None


def _available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def doc_tokens(tokenizer: str, n: int) -> list[int]:
    """The first n tokens of docs/*.md (sorted by name, joined by blank lines)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer)
    text = "\n\n".join(open(p).read() for p in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))))
    ids = tok.encode(text).ids
    if len(ids) < n:
        raise SystemExit(f"docs/*.md give {len(ids)} tokens, fewer than {n}")
    return ids[:n]


# ------------------------------------------------------------------ arms --

class Dims:
    def __init__(self, mix):
        self.H, self.P, self.N, self.G = mix.num_heads, mix.head_dim, mix.ssm_state_size, mix.n_groups
        self.di, self.cd = mix.intermediate_size, mix.conv_dim
        self.KS = mix.conv_kernel_size
        self.gs = mix.norm.group_size
        self.eps = mix.norm.variance_epsilon


def fallback_decode(MH, mix, hn, conv_state, ssm_state, d: Dims) -> dict:
    """NemotronHMamba2Mixer.forward's one-token branch over a previous state
    (use_precomputed_states, seq_len 1), op for op, keeping the
    intermediates. hn [1, 1, hidden] the block's normed input; the states
    are the cache layer's own tensors (updated in place, as there)."""
    import torch

    proj = mix.in_proj(hn)
    A = -torch.exp(mix.A_log.float())
    gate, xBC, dt = proj.split([d.di, d.cd, d.H], dim=-1)
    xBC = MH.causal_conv1d_update(xBC.transpose(1, 2), conv_state, mix.conv1d.weight.squeeze(1),
                                  mix.conv1d.bias, activation=mix.activation).transpose(1, 2)
    xs, B, C = torch.split(xBC, [d.di, d.G * d.N, d.G * d.N], dim=-1)
    y = MH.mamba2_selective_state_update(
        ssm_state, xs.view(1, d.H, d.P), dt.transpose(1, 2).expand(-1, -1, d.P),
        A[:, None, None].expand(-1, d.P, d.N), B.view(1, d.G, d.N), C.view(1, d.G, d.N),
        mix.D[:, None].expand(-1, d.P), z=None, dt_bias=mix.dt_bias[:, None].expand(-1, d.P),
        dt_softplus=True).view(1, 1, -1)
    yn = mix.norm(y, gate)
    out = mix.out_proj(yn.to(hn.dtype))
    return {"proj": proj, "conv": xBC, "y": y, "yn": yn, "out": out}


def fused_decode(K, mix, hn, conv2d, conv3d, ssm3d, A, d: Dims, mode: int, conv: str = "drinkme",
                 fla_update=None) -> dict:
    """The candidate one-token mixer: in_proj, one conv launch (drinkme's
    conv_update or fla's causal_conv1d_update), ssu, gated_norm, out_proj.
    A = -exp(A_log) in fp32, computed once per layer (a constant)."""
    proj = mix.in_proj(hn)
    pv = proj.view(-1)
    gate, xBC, dt = pv[:d.di], pv[d.di:d.di + d.cd], pv[d.di + d.cd:]
    w = mix.conv1d.weight.view(d.cd, d.KS)
    if conv == "drinkme":
        xbc = K.conv_update(xBC, conv2d, w, mix.conv1d.bias, mode)
    else:
        xbc, _ = fla_update(xBC.view(1, d.cd), conv3d, weight=w, bias=mix.conv1d.bias, activation="silu")
        xbc = xbc.view(-1)
    xs, Bv, Cv = xbc[:d.di], xbc[d.di:d.di + d.G * d.N], xbc[d.di + d.G * d.N:]
    y = K.ssu(ssm3d, xs, dt, mix.dt_bias, A, Bv, Cv, mix.D, mode, **SSU_CFG)
    yn = K.gated_norm(y, gate, mix.norm.weight, d.eps, d.gs, mode)
    out = mix.out_proj(yn.view(1, 1, -1))
    return {"proj": proj, "conv": xbc.view(1, 1, -1), "y": y.view(1, 1, -1), "yn": yn.view(1, 1, -1),
            "out": out}


class Ref64:
    """The fp64 reference: the mixer's recurrence from bf16 projections, one
    token at a time, every operation in float64, the state carried in fp64."""

    def __init__(self, mix, d: Dims, conv_state=None, ssm_state=None):
        import torch

        f = torch.float64
        self.d = d
        self.w = mix.conv1d.weight.view(d.cd, d.KS).to(f)
        self.b = mix.conv1d.bias.to(f) if mix.conv1d.bias is not None else None
        self.A = -torch.exp(mix.A_log.to(f))
        self.D = mix.D.to(f)
        self.dtb = mix.dt_bias.to(f)
        self.nw = mix.norm.weight.to(f)
        self.wo = mix.out_proj.weight.to(f)
        dev = self.w.device
        self.conv = (conv_state.reshape(d.cd, d.KS).to(f).clone() if conv_state is not None
                     else torch.zeros(d.cd, d.KS, dtype=f, device=dev))
        self.ssm = (ssm_state.reshape(d.H, d.P, d.N).to(f).clone() if ssm_state is not None
                    else torch.zeros(d.H, d.P, d.N, dtype=f, device=dev))

    def step(self, proj) -> dict:
        import torch

        d = self.d
        p = proj.reshape(-1).to(torch.float64)
        gate, xBC, dt = p[:d.di], p[d.di:d.di + d.cd], p[d.di + d.cd:]
        self.conv = torch.cat([self.conv[:, 1:], xBC[:, None]], 1)
        c = (self.conv * self.w).sum(1)
        if self.b is not None:
            c = c + self.b
        c = c * torch.sigmoid(c)
        xs, B, C = c[:d.di].view(d.H, d.P), c[d.di:d.di + d.G * d.N], c[d.di + d.G * d.N:]
        hpg = d.H // d.G
        Bh = B.view(d.G, d.N).repeat_interleave(hpg, 0)
        Ch = C.view(d.G, d.N).repeat_interleave(hpg, 0)
        sp = torch.nn.functional.softplus(dt + self.dtb)
        dA = torch.exp(sp * self.A)
        self.ssm = self.ssm * dA[:, None, None] + (sp[:, None, None] * xs[:, :, None]) * Bh[:, None, :]
        y = (self.ssm * Ch[:, None, :]).sum(-1) + self.D[:, None] * xs
        y = y.reshape(-1)
        h = y * (gate * torch.sigmoid(gate))
        hg = h.view(-1, d.gs)
        hg = hg * torch.rsqrt(hg.pow(2).mean(-1, keepdim=True) + d.eps)
        yn = hg.reshape(-1) * self.nw
        out = yn @ self.wo.T
        return {"conv": c, "y": y, "yn": yn, "out": out}


def fallback_prefill(MH, mix, hn, d: Dims) -> dict:
    """NemotronHMamba2Mixer.forward without a cache (prefill), op for op."""
    import torch

    T = hn.shape[1]
    proj = mix.in_proj(hn)
    A = -torch.exp(mix.A_log.float())
    gate, xBC, dt = proj.split([d.di, d.cd, d.H], dim=-1)
    xBC = MH.causal_conv1d_fn(xBC.transpose(1, 2), mix.conv1d.weight.squeeze(1), mix.conv1d.bias,
                              activation=mix.activation).transpose(1, 2)
    xs, B, C = torch.split(xBC, [d.di, d.G * d.N, d.G * d.N], dim=-1)
    y, final = MH.mamba2_chunk_scan(xs.view(1, T, d.H, d.P), dt, A, B.view(1, T, d.G, d.N),
                                    C.view(1, T, d.G, d.N), chunk_size=mix.chunk_size, D=mix.D, z=None,
                                    return_final_states=True, dt_bias=mix.dt_bias, dt_softplus=True,
                                    initial_states=None, dt_limit=mix.time_step_limit)
    y = y.reshape(1, T, -1)
    yn = mix.norm(y, gate)
    out = mix.out_proj(yn.to(hn.dtype))
    return {"proj": proj, "conv": xBC, "y": y, "yn": yn, "out": out, "state": final}


def fla_prefill(MH, mix, hn, d: Dims, conv: str, scan: str, proj=None) -> dict:
    """The prefill candidates: conv `torch` (MIOpen, the fallback's) or `fla`
    (fla's causal_conv1d, silu after: deltanet_conv's adapter), scan
    `torch` (mamba2_chunk_scan) or `fla-bf16` / `fla-fp32` (chunk_simple_gla
    over bf16 / fp32 q, k, v)."""
    import torch
    import torch.nn.functional as F

    T = hn.shape[1]
    proj = mix.in_proj(hn) if proj is None else proj
    A = -torch.exp(mix.A_log.float())
    gate, xBC, dt = proj.split([d.di, d.cd, d.H], dim=-1)
    w = mix.conv1d.weight.squeeze(1)
    if conv == "torch":
        xBC = MH.causal_conv1d_fn(xBC.transpose(1, 2), w, mix.conv1d.bias,
                                  activation=mix.activation).transpose(1, 2)
    else:
        from fla.modules.conv import causal_conv1d

        xBC, _ = causal_conv1d(xBC, w, bias=mix.conv1d.bias, activation=None, output_final_state=False,
                               backend="triton")
        xBC = F.silu(xBC)
    xs, B, C = torch.split(xBC, [d.di, d.G * d.N, d.G * d.N], dim=-1)
    if scan == "torch":
        y, final = MH.mamba2_chunk_scan(xs.view(1, T, d.H, d.P), dt, A, B.view(1, T, d.G, d.N),
                                        C.view(1, T, d.G, d.N), chunk_size=mix.chunk_size, D=mix.D, z=None,
                                        return_final_states=True, dt_bias=mix.dt_bias, dt_softplus=True,
                                        initial_states=None, dt_limit=mix.time_step_limit)
        y = y.reshape(1, T, -1)
    else:
        from fla.ops.simple_gla import chunk_simple_gla

        dtype = torch.bfloat16 if scan == "fla-bf16" else torch.float32
        hpg = d.H // d.G
        sp = F.softplus(dt + mix.dt_bias.to(dt.dtype))                      # [1, T, H], as the fallback
        x4 = xs.view(1, T, d.H, d.P)
        v = (x4.float() * sp[..., None].float()).to(dtype)
        g = A * sp.float()
        k = B.view(1, T, d.G, d.N).repeat_interleave(hpg, dim=2).to(dtype)
        q = C.view(1, T, d.G, d.N).repeat_interleave(hpg, dim=2).to(dtype)
        o, final = chunk_simple_gla(q, k, v, g=g, scale=1.0, initial_state=None, output_final_state=True,
                                    state_v_first=True)
        y = (o.float() + mix.D.float()[:, None] * x4.float()).reshape(1, T, -1)
    yn = mix.norm(y, gate)
    out = mix.out_proj(yn.to(hn.dtype))
    return {"proj": proj, "conv": xBC, "y": y, "yn": yn, "out": out, "state": final}


# --------------------------------------------------------------- metrics --

def rel_l2(a, ref) -> float:
    import torch

    a, ref = a.to(torch.float64).reshape(-1), ref.to(torch.float64).reshape(-1)
    return float(torch.linalg.vector_norm(a - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-300))


def bit_frac(a, b) -> float:
    """The fraction of elements of a equal to b's bit for bit."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return float("nan")
    if a.dtype in (torch.bfloat16, torch.float16):
        return float((a.reshape(-1).view(torch.int16) == b.reshape(-1).view(torch.int16)).double().mean())
    if a.dtype == torch.float32:
        return float((a.reshape(-1).view(torch.int32) == b.reshape(-1).view(torch.int32)).double().mean())
    return float((a.reshape(-1) == b.reshape(-1)).double().mean())


# ---------------------------------------------------------------- timing --

def time_arms(arms: dict, steps: int, rounds: int, sleep_cycles: int = 0) -> dict:
    """{arm: fn} -> {arm: {"us": median device-inclusive us a step, "host_us":
    median host enqueue us a step, "all": [...]}}: per round each arm in turn
    (order rotated), `steps` calls between one event pair."""
    import torch

    names = list(arms)
    rec = {n: {"us": [], "host": []} for n in names}
    for r in range(rounds):
        order = names[r % len(names):] + names[:r % len(names)]
        for n in order:
            fn = arms[n]
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if sleep_cycles:
                torch.cuda._sleep(sleep_cycles)
            e0.record()
            t0 = time.perf_counter()
            for _ in range(steps):
                fn()
            t1 = time.perf_counter()
            e1.record()
            torch.cuda.synchronize()
            rec[n]["us"].append(e0.elapsed_time(e1) * 1e3 / steps)
            rec[n]["host"].append((t1 - t0) * 1e6 / steps)
    return {n: {"us": statistics.median(v["us"]), "host_us": statistics.median(v["host"]),
                "us_min": min(v["us"]), "us_max": max(v["us"])} for n, v in rec.items()}


def census(fn, steps: int, trace: str, tries: int = 3) -> dict:
    """`steps` calls of fn under the profiler, each in its own range: per
    step kernels, GPU busy us (union of kernel intervals), host us; and
    kernels per step by name with their device time. ROCTracer here now and
    then hands back a trace whose kernels have no launch record (no kernel
    lands in any step): such a trace is retaken, up to `tries` times."""
    for i in range(tries):
        c = _census(fn, steps, trace)
        c["tries"] = i + 1
        if c["kernels"] > 0:
            break
    return c


def _census(fn, steps: int, trace: str) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from decode_step_profile import innermost, load_trace, union_us

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(steps):
            with record_function(f"mstep#{i}"):
                fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace)
    tr = load_trace(trace)
    os.remove(trace)
    rng = sorted((a for a in tr["annos"] if a["name"].startswith("mstep#")), key=lambda a: a["ts"])
    ks = sorted(((tr["launches"][k["corr"]]["ts"], k) for k in tr["kernels"] if k["corr"] in tr["launches"]),
                key=lambda x: x[0])
    of = innermost(rng, [t for t, _ in ks])
    per: dict = {}
    by: dict = {}
    for (t, k), s in zip(ks, of):
        if s is None:
            continue
        per.setdefault(s["name"], []).append(k)
        nm = k["name"][:100]
        c, u = by.get(nm, (0, 0.0))
        by[nm] = (c + 1, u + k["dur"])
    rows = [{"kernels": len(per.get(a["name"], [])), "host_us": a["dur"],
             "busy_us": union_us([(k["ts"], k["ts"] + k["dur"]) for k in per.get(a["name"], [])])} for a in rng]
    n = max(len(rows), 1)
    med = lambda key: statistics.median(r[key] for r in rows)  # noqa: E731
    return {"steps": len(rows), "kernels": med("kernels"), "busy_us": round(med("busy_us"), 1),
            "host_us": round(med("host_us"), 1),
            "by_kernel": [{"kernel": k, "per_step": round(c / n, 2), "us_per_step": round(u / n, 2)}
                          for k, (c, u) in sorted(by.items(), key=lambda x: -x[1][0])]}


# ------------------------------------------------------------------- run --

def cmd_run(a) -> int:
    receipt: dict = {"argv": [os.path.basename(x) if os.sep in x else x for x in sys.argv[1:]], "checks": {}}
    failed: list[str] = []
    try:
        run(a, receipt, failed)
    except Exception:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        receipt["error"] = traceback.format_exc()
        failed.append("exception")
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(failed)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1, default=str)
        print(f"receipt: {a.json}")
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not failed else 1


def run(a, receipt: dict, failed: list) -> None:
    import torch
    import transformers
    import triton
    from transformers import DynamicCache
    from transformers.models.nemotron_h import modeling_nemotron_h as MH

    import drinkme
    import nemotron_mamba_kernels as K
    from nemotron_activations import build

    torch.set_grad_enabled(False)

    def check(name, ok, detail=""):
        receipt["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"check {name}: {'PASS' if ok else 'FAIL'}{' — ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    dev = torch.cuda.get_device_name(0)
    receipt["environment"] = {"drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
                              "git_head": _git_head(), "torch": torch.__version__, "triton": triton.__version__,
                              "transformers": transformers.__version__, "device": dev,
                              "python": platform.python_version(), "mem_available_gb": _available_gb(),
                              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                              "miopen_user_db": os.environ.get("MIOPEN_USER_DB_PATH")}
    print(f"drinkme {drinkme.__version__} from {drinkme.__file__}; {dev}; torch {torch.__version__}", flush=True)
    t0 = time.time()
    model, text, prefix, rep = build(a.config, a.shard)
    check("weights_complete", not rep["missing"] and not rep["left_on_meta"],
          f"missing {rep['missing']}, on meta {rep['left_on_meta'][:5]}")
    L = a.layer
    if model.layers[L].block_type != "linear_attention":
        raise SystemExit(f"layer {L} is {model.layers[L].block_type}, not a Mamba2 layer")
    for m in model.modules():
        if type(m).__name__ == "NemotronHMamba2Mixer":
            m.time_step_limit = (0.0, INF)
    model.embeddings.cuda()
    for i in range(L + 1):
        model.layers[i].cuda()
    blk = model.layers[L]
    mix = blk.mixer
    d = Dims(mix)
    A = -torch.exp(mix.A_log.float())
    receipt["layer"] = {"index": L, "H": d.H, "P": d.P, "N": d.N, "G": d.G, "d_inner": d.di, "conv_dim": d.cd,
                        "conv_kernel": d.KS, "group_size": d.gs, "in_proj": list(mix.in_proj.weight.shape),
                        "out_proj": list(mix.out_proj.weight.shape), "time_step_limit": [0.0, "inf"],
                        "model_type": text.get("model_type"), "hidden": text["hidden_size"]}
    print(f"built in {time.time() - t0:.1f}s; layer {L}: {receipt['layer']}", flush=True)

    n_tok = max(a.prefill, a.warm_prefill + a.seq)
    ids = torch.tensor(doc_tokens(a.tokenizer, n_tok), device="cuda")[None]
    hs = model.embeddings(ids)
    for i in range(L):
        hs = model.layers[i](hs)
    hs = hs.contiguous()
    hn_all = blk.norm(hs.to(dtype=blk.norm.weight.dtype))
    torch.cuda.synchronize()
    receipt["tokens"] = {"source": "docs/*.md", "n": n_tok}

    # ---- prefill: the re-trace, the candidates, the reference ----
    T = a.prefill
    hp = hn_all[:, :T]
    fb = fallback_prefill(MH, mix, hp, d)
    mod_out = mix(hp)
    check("retrace_prefill", torch.equal(fb["out"], mod_out), "fallback_prefill == NemotronHMamba2Mixer(x)")
    check("prefill_finite", bool(torch.isfinite(fb["out"]).all()))
    ref = Ref64(mix, d)
    refo = {"y": [], "yn": [], "out": []}
    for t in range(T):
        r = ref.step(fb["proj"][0, t])
        for k in refo:
            refo[k].append(r[k])
    refo = {k: torch.stack(v) for k, v in refo.items()}
    ref_state = ref.ssm
    pre: dict = {"T": T}

    def prefill_err(name, res):
        e = {k: rel_l2(res[k].reshape(T, -1), refo[k]) for k in ("y", "yn", "out")}
        st = res["state"].reshape(d.H, d.P, d.N) if res["state"] is not None else None
        e["state"] = rel_l2(st, ref_state) if st is not None else None
        e["bitwise_out_vs_fallback"] = bit_frac(res["out"], fb["out"])
        e["finite"] = bool(torch.isfinite(res["out"]).all())
        pre.setdefault("arms", {})[name] = e
        print(f"prefill {name:22s} rel L2 vs fp64: y {e['y']:.2e} yn {e['yn']:.2e} out {e['out']:.2e} "
              f"state {e['state'] if e['state'] is None else round(e['state'], 8)}  "
              f"bitwise vs fallback {e['bitwise_out_vs_fallback']:.4f}", flush=True)
        return e

    prefill_err("fallback", fb)
    # the fallback's own decode recurrence over the same tokens (its prefill/decode noise)
    cache = DynamicCache(config=model.config)
    outs = []
    blk_cache_layer = None
    for t in range(min(T, a.consistency_tokens)):
        o = mix(hp[:, t:t + 1], cache_params=cache)
        outs.append(o)
        blk_cache_layer = cache.layers[L]
    dec_out = torch.cat(outs, 1)
    nct = dec_out.shape[1]
    pre["fallback_decode_vs_prefill_first"] = {
        "tokens": nct, "rel_l2_out": rel_l2(dec_out, fb["out"][:, :nct]),
        "rel_l2_out_decode_vs_fp64": rel_l2(dec_out.reshape(nct, -1), refo["out"][:nct]),
        "rel_l2_out_prefill_vs_fp64": rel_l2(fb["out"][:, :nct].reshape(nct, -1), refo["out"][:nct])}
    print(f"fallback decode vs its prefill over {nct} tokens: {pre['fallback_decode_vs_prefill_first']}", flush=True)
    del cache, blk_cache_layer, outs
    cands = {"conv fla + scan torch": ("fla", "torch"), "conv torch + scan fla-bf16": ("torch", "fla-bf16"),
             "conv torch + scan fla-fp32": ("torch", "fla-fp32"), "conv fla + scan fla-bf16": ("fla", "fla-bf16")}
    for name, (cv, sc) in cands.items():
        try:
            res = fla_prefill(MH, mix, hp, d, cv, sc, proj=fb["proj"])
            e = prefill_err(name, res)
            if cv == "fla":
                pre["arms"][name]["bitwise_conv_vs_fallback"] = bit_frac(res["conv"], fb["conv"])
            if cv == "torch" and sc != "torch":
                ratio = e["out"] / max(pre["arms"]["fallback"]["out"], 1e-30)
                check(f"prefill_err_{sc}", e["finite"] and ratio <= a.max_err_ratio,
                      f"{name}: out error {ratio:.2f}x the fallback's")
            del res
        except Exception as exc:  # noqa: BLE001 — a candidate that fails is a finding
            pre.setdefault("arms", {})[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"prefill {name}: {type(exc).__name__}: {exc}", flush=True)
            check(f"prefill_runs_{name.replace(' ', '_')}", False, str(exc)[:200])
    del refo, ref, fb, mod_out
    torch.cuda.empty_cache()

    # prefill timing: the block, and whole mixers (in_proj .. out_proj) per pipeline
    pipes = {"fallback: MIOpen conv + torch scan": ("torch", "torch"),
             "fla conv + torch scan": ("fla", "torch"),
             "MIOpen conv + fla-bf16 scan": ("torch", "fla-bf16"),
             "fla conv + fla-bf16 scan": ("fla", "fla-bf16"),
             "fla conv + fla-fp32 scan": ("fla", "fla-fp32")}
    y0 = torch.zeros(1, T, d.di, dtype=torch.bfloat16, device="cuda")
    parts = {"block (fallback)": lambda: blk(hs[:, :T])}
    for name, (cv, sc) in pipes.items():
        parts["mixer " + name] = (lambda cv=cv, sc=sc: fla_prefill(MH, mix, hp, d, cv, sc))
    parts["in_proj + out_proj"] = lambda: (mix.in_proj(hp), mix.out_proj(y0))
    for fn in parts.values():
        fn()
    torch.cuda.synchronize()
    pt = time_arms(parts, 1, a.prefill_rounds)
    pre["timing_ms"] = {k: round(v["us"] / 1e3, 3) for k, v in pt.items()}
    for k, v in pt.items():
        print(f"prefill {T}: {k:44s} {v['us'] / 1e3:9.3f} ms (min {v['us_min'] / 1e3:.3f}, max {v['us_max'] / 1e3:.3f})",
              flush=True)
    pre["census"] = {}
    for k in parts:
        if k.startswith("mixer") or k.startswith("block"):
            c = census(parts[k], 2, os.path.join(a.scratch, f"pf{os.getpid()}.json"))
            c["by_kernel"] = c["by_kernel"][:25]
            pre["census"][k] = c
            print(f"prefill census {k:44s}: {c['kernels']} kernels, GPU busy {c['busy_us'] / 1e3:.2f} ms", flush=True)
    receipt["prefill"] = pre
    del parts, y0
    torch.cuda.empty_cache()

    # ---- decode: from a warm prefill of the fallback ----
    W, S = a.warm_prefill, a.seq
    cache = DynamicCache(config=model.config)
    mix(hn_all[:, :W], cache_params=cache)
    lay = cache.layers[L]
    conv0, ssm0 = lay.conv_states[0].clone(), lay.recurrent_states[0].clone()
    receipt["cache"] = {"conv": [list(conv0.shape), str(conv0.dtype)], "ssm": [list(ssm0.shape), str(ssm0.dtype)],
                        "layer_class": type(lay).__name__}
    # the re-trace against the module on cloned caches
    c2 = DynamicCache(config=model.config)
    mix(hn_all[:, :W], cache_params=c2)
    eq = True
    cs, ss = conv0.clone(), ssm0.clone()
    for t in range(W, W + 8):
        mo = mix(hn_all[:, t:t + 1], cache_params=c2)
        ro = fallback_decode(MH, mix, hn_all[:, t:t + 1], cs, ss, d)["out"]
        eq = eq and torch.equal(mo, ro)
    eq = eq and torch.equal(cs, c2.layers[L].conv_states[0]) and torch.equal(ss, c2.layers[L].recurrent_states[0])
    check("retrace_decode", eq, "fallback_decode == NemotronHMamba2Mixer(x, cache) over 8 steps, states too")
    del c2

    from fla.modules.conv.triton.ops import causal_conv1d_update as fla_update

    arms_state = {}
    for name in ("fallback", "match", "fp32", "fla-conv"):
        arms_state[name] = (conv0.clone(), ssm0.clone())
    ref = Ref64(mix, d, conv0, ssm0)
    keys = ("conv", "y", "yn", "out")
    acc = {n: {k: [] for k in keys} for n in arms_state}
    racc = {k: [] for k in keys}
    proj_equal = True
    for t in range(W, W + S):
        hn = hn_all[:, t:t + 1]
        cs, ss = arms_state["fallback"]
        fbo = fallback_decode(MH, mix, hn, cs, ss, d)
        for k in keys:
            acc["fallback"][k].append(fbo[k].reshape(-1))
        r = ref.step(fbo["proj"])
        for k in keys:
            racc[k].append(r[k])
        for name, mode, conv in (("match", K.MATCH, "drinkme"), ("fp32", K.FP32, "drinkme"),
                                 ("fla-conv", K.MATCH, "fla")):
            cs, ss = arms_state[name]
            o = fused_decode(K, mix, hn, cs.view(d.cd, d.KS), cs, ss.view(d.H, d.P, d.N), A, d, mode, conv,
                             fla_update)
            proj_equal = proj_equal and torch.equal(o["proj"], fbo["proj"])
            for k in keys:
                acc[name][k].append(o[k].reshape(-1))
    check("same_projections", proj_equal, "every arm's in_proj output equals the fallback's")
    dec: dict = {"warm_prefill": W, "steps": S, "arms": {}}
    racc = {k: torch.stack(v) for k, v in racc.items()}
    fbs = {k: torch.stack(v) for k, v in acc["fallback"].items()}
    for name in arms_state:
        st = {k: torch.stack(v) for k, v in acc[name].items()}
        e = {f"rel_l2_{k}": rel_l2(st[k], racc[k]) for k in keys}
        e.update({f"bitwise_{k}_vs_fallback": bit_frac(st[k], fbs[k]) for k in keys})
        cs, ss = arms_state[name]
        e["rel_l2_ssm_state_end"] = rel_l2(ss.reshape(d.H, d.P, d.N), ref.ssm)
        e["bitwise_ssm_state_end_vs_fallback"] = bit_frac(ss, arms_state["fallback"][1])
        e["bitwise_conv_state_end_vs_fallback"] = bit_frac(cs, arms_state["fallback"][0])
        e["max_abs_out_vs_fallback"] = float((st["out"].float() - fbs["out"].float()).abs().max())
        e["finite"] = bool(torch.isfinite(st["out"]).all())
        # the error over the steps: first, middle and last quarter of the run
        q = max(S // 4, 1)
        e["rel_l2_out_by_quarter"] = [rel_l2(st["out"][i * q:(i + 1) * q], racc["out"][i * q:(i + 1) * q])
                                      for i in range(4)]
        dec["arms"][name] = e
        print(f"decode {name:9s} rel L2 vs fp64: conv {e['rel_l2_conv']:.2e} y {e['rel_l2_y']:.2e} "
              f"yn {e['rel_l2_yn']:.2e} out {e['rel_l2_out']:.2e} state {e['rel_l2_ssm_state_end']:.2e} | "
              f"bitwise vs fallback: conv {e['bitwise_conv_vs_fallback']:.6f} y {e['bitwise_y_vs_fallback']:.6f} "
              f"out {e['bitwise_out_vs_fallback']:.6f} ssm state {e['bitwise_ssm_state_end_vs_fallback']:.6f}",
              flush=True)
        check(f"decode_finite_{name}", e["finite"])
    fb_err = dec["arms"]["fallback"]["rel_l2_out"]
    for name in ("match", "fp32"):
        ratio = dec["arms"][name]["rel_l2_out"] / max(fb_err, 1e-30)
        check(f"decode_err_{name}", ratio <= a.max_err_ratio, f"out error {ratio:.2f}x the fallback's")
    del acc, racc, fbs
    torch.cuda.empty_cache()

    # decode timing: the whole block at T = 1 with its projections through the
    # stock arm's one-row call on gfx1151 (swap.STOCK_GEMV "triton": radix_ops.
    # gemv_fused over the twin dict, docs/serve-kernels.md#stock-gemv), and
    # the mixer's glue alone (no projections)
    from drinkme.codec import radix_ops
    from drinkme.codec.swap import to_device_twin

    class Gemv(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.p = to_device_twin(lin.weight, (3, 8), "cuda")

        def forward(self, x):
            return radix_ops.gemv_fused(self.p, x.reshape(-1), None, torch.bfloat16).view(*x.shape[:-1], -1)

    res = hs[:, W:W + 1].contiguous()
    hn1 = hn_all[:, W:W + 1].contiguous()
    tcache = DynamicCache(config=model.config)
    mix(hn_all[:, :W], cache_params=tcache)
    st = {n: (conv0.clone(), ssm0.clone()) for n in ("match", "fp32", "fla-conv")}
    proj1 = mix.in_proj(hn1)
    yn1 = torch.zeros(1, 1, d.di, dtype=torch.bfloat16, device="cuda")
    lin_in, lin_out = mix.in_proj, mix.out_proj
    g_in, g_out = Gemv(lin_in), Gemv(lin_out)

    def blk_fallback():
        return blk(res, past_key_values=tcache)

    def blk_fused(name, mode, conv):
        cs, ss = st[name]
        cs2, ss3 = cs.view(d.cd, d.KS), ss.view(d.H, d.P, d.N)

        def f():
            h = blk.norm(res)
            o = fused_decode(K, mix, h, cs2, cs, ss3, A, d, mode, conv, fla_update)["out"]
            return res + o
        return f

    def glue_fallback():
        lay2 = tcache.layers[L]
        gate, xBC, dt = proj1.split([d.di, d.cd, d.H], dim=-1)
        Af = -torch.exp(mix.A_log.float())
        xBC = MH.causal_conv1d_update(xBC.transpose(1, 2), lay2.conv_states[0], mix.conv1d.weight.squeeze(1),
                                      mix.conv1d.bias, activation=mix.activation).transpose(1, 2)
        xs, B, C = torch.split(xBC, [d.di, d.G * d.N, d.G * d.N], dim=-1)
        y = MH.mamba2_selective_state_update(
            lay2.recurrent_states[0], xs.view(1, d.H, d.P), dt.transpose(1, 2).expand(-1, -1, d.P),
            Af[:, None, None].expand(-1, d.P, d.N), B.view(1, d.G, d.N), C.view(1, d.G, d.N),
            mix.D[:, None].expand(-1, d.P), z=None, dt_bias=mix.dt_bias[:, None].expand(-1, d.P),
            dt_softplus=True).view(1, 1, -1)
        return mix.norm(y, gate)

    def glue_fused(name, mode, conv):
        cs, ss = st[name]
        cs2, ss3 = cs.view(d.cd, d.KS), ss.view(d.H, d.P, d.N)
        w = mix.conv1d.weight.view(d.cd, d.KS)

        def f():
            pv = proj1.view(-1)
            gate, xBC, dt = pv[:d.di], pv[d.di:d.di + d.cd], pv[d.di + d.cd:]
            if conv == "drinkme":
                xbc = K.conv_update(xBC, cs2, w, mix.conv1d.bias, mode)
            else:
                xbc = fla_update(xBC.view(1, d.cd), cs, weight=w, bias=mix.conv1d.bias, activation="silu")[0].view(-1)
            y = K.ssu(ss3, xbc[:d.di], dt, mix.dt_bias, A, xbc[d.di:d.di + d.G * d.N], xbc[d.di + d.G * d.N:],
                      mix.D, mode, **SSU_CFG)
            return K.gated_norm(y, gate, mix.norm.weight, d.eps, d.gs, mode)
        return f

    def proj_linear():
        lin_in(hn1)
        return lin_out(yn1)

    def proj_gemv():
        g_in(hn1)
        return g_out(yn1)

    mix.in_proj, mix.out_proj = g_in, g_out
    try:
        # the ssu's launch: BP head-dim rows a program at num_warps, by its
        # kernel time inside the block (the block's GEMVs between the calls
        # evict the state, as the model's other layers do)
        sweep = {}
        fm = blk_fused("match", K.MATCH, "drinkme")
        for bp in (4, 8, 16, 32, 64):
            for nw in (1, 2, 4, 8):
                SSU_CFG.update(bp=bp, num_warps=nw)
                c = census(fm, max(a.census_steps // 2, 5), os.path.join(a.scratch, f"sw{os.getpid()}.json"))
                us = sum(r["us_per_step"] for r in c["by_kernel"] if r["kernel"].startswith("_ssu"))
                sweep[f"bp{bp}/w{nw}"] = round(us, 2)
        best = min(sweep, key=sweep.get)
        bp, nw = best[2:].split("/w")
        SSU_CFG.update(bp=int(bp), num_warps=int(nw))
        dec["ssu_sweep_us"] = sweep
        dec["ssu_launch"] = dict(SSU_CFG)
        print(f"ssu launch sweep (kernel us inside the block): {sweep}; best {best}", flush=True)
        tarms = {"block fallback": blk_fallback, "block match": blk_fused("match", K.MATCH, "drinkme"),
                 "block fp32": blk_fused("fp32", K.FP32, "drinkme"),
                 "block fla-conv": blk_fused("fla-conv", K.MATCH, "fla"),
                 "glue fallback": glue_fallback, "glue match": glue_fused("match", K.MATCH, "drinkme"),
                 "glue fp32": glue_fused("fp32", K.FP32, "drinkme"),
                 "glue fla-conv": glue_fused("fla-conv", K.MATCH, "fla"),
                 "in_proj + out_proj, stock gemv": proj_gemv,
                 "in_proj + out_proj, F.linear": proj_linear}
        for fn in tarms.values():
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        tt = time_arms(tarms, a.steps, a.rounds)
        dec["timing_us"] = {k: {"us": round(v["us"], 1), "host_us": round(v["host_us"], 1),
                                "min": round(v["us_min"], 1), "max": round(v["us_max"], 1)} for k, v in tt.items()}
        for k, v in tt.items():
            print(f"decode T=1: {k:32s} {v['us']:8.1f} us a step back-to-back (host enqueue {v['host_us']:.1f} us)",
                  flush=True)
        dec["census"] = {}
        for k in ("block fallback", "block match", "block fp32", "block fla-conv", "glue fallback", "glue match",
                  "glue fp32", "glue fla-conv"):
            c = census(tarms[k], a.census_steps, os.path.join(a.scratch, f"dc{os.getpid()}.json"))
            dec["census"][k] = c
            print(f"decode census {k:16s}: {c['kernels']} kernels a step, GPU busy {c['busy_us']} us, "
                  f"host {c['host_us']} us (tries {c['tries']})", flush=True)
    finally:
        mix.in_proj, mix.out_proj = lin_in, lin_out
    receipt["decode"] = dec
    # the launch figure the spec modelled (53 a Mamba block, from CPU leaf ops)
    receipt["launches_per_block"] = {k.split(" ", 1)[1]: dec["census"][k]["kernels"]
                                     for k in dec["census"] if k.startswith("block")}
    print(f"launches per block (decode, T = 1): {receipt['launches_per_block']}", flush=True)


def fla_chunk(mix, hn, d: Dims, conv_state, ssm_state, scan: str) -> dict:
    """One prefill chunk over a previous state, the candidates' way: the
    conv over the window [the conv state's KS columns; the chunk] (what the
    cache's update_conv_state hands the model) through fla's causal_conv1d,
    silu apart, the window's last KS columns the new conv state; the scan
    through chunk_simple_gla from the recurrent state (state_v_first: the
    cache's [1, H, P, N] layout). conv_state / ssm_state are updated in
    place, as the cache's are."""
    import torch
    import torch.nn.functional as F
    from fla.modules.conv import causal_conv1d
    from fla.ops.simple_gla import chunk_simple_gla

    T = hn.shape[1]
    proj = mix.in_proj(hn)
    A = -torch.exp(mix.A_log.float())
    gate, xBC, dt = proj.split([d.di, d.cd, d.H], dim=-1)
    win = torch.cat([conv_state.transpose(1, 2), xBC], 1)
    conv_state.copy_(win[:, -d.KS:].transpose(1, 2))
    xc, _ = causal_conv1d(win, mix.conv1d.weight.squeeze(1), bias=mix.conv1d.bias, activation=None,
                          output_final_state=False, backend="triton")
    xBC = F.silu(xc[:, -T:])
    xs, B, C = torch.split(xBC, [d.di, d.G * d.N, d.G * d.N], dim=-1)
    dtype = torch.bfloat16 if scan == "fla-bf16" else torch.float32
    hpg = d.H // d.G
    sp = F.softplus(dt + mix.dt_bias.to(dt.dtype))
    x4 = xs.reshape(1, T, d.H, d.P)
    v = (x4.float() * sp[..., None].float()).to(dtype)
    g = A * sp.float()
    k = B.reshape(1, T, d.G, d.N).repeat_interleave(hpg, dim=2).to(dtype)
    q = C.reshape(1, T, d.G, d.N).repeat_interleave(hpg, dim=2).to(dtype)
    o, final = chunk_simple_gla(q, k, v, g=g, scale=1.0, initial_state=ssm_state, output_final_state=True,
                                state_v_first=True)
    ssm_state.copy_(final)
    y = (o.float() + mix.D.float()[:, None] * x4.float()).reshape(1, T, -1)
    yn = mix.norm(y, gate)
    return {"out": mix.out_proj(yn.to(hn.dtype)), "final_dtype": str(final.dtype), "o_dtype": str(o.dtype)}


def cmd_chunked(a) -> int:
    """A --prefill prefill in --chunks equal chunks over the cache, the
    fallback (the mixer's own prefill branch from a previous state) and the
    fla candidates, against the single-shot fallback and the fp64
    recurrence; then --decode T = 1 steps after it on each arm's state
    (fallback decode for the fallback, MATCH kernels for the candidates)."""
    import torch
    from transformers import DynamicCache
    from transformers.models.nemotron_h import modeling_nemotron_h as MH

    import nemotron_mamba_kernels as K
    from nemotron_activations import build

    torch.set_grad_enabled(False)
    receipt: dict = {"argv": [os.path.basename(x) if os.sep in x else x for x in sys.argv[1:]]}
    failed = []
    model, text, prefix, rep = build(a.config, a.shard)
    L = a.layer
    for m in model.modules():
        if type(m).__name__ == "NemotronHMamba2Mixer":
            m.time_step_limit = (0.0, INF)
    model.embeddings.cuda()
    for i in range(L + 1):
        model.layers[i].cuda()
    blk = model.layers[L]
    mix = blk.mixer
    d = Dims(mix)
    A = -torch.exp(mix.A_log.float())
    T, n = a.prefill, a.chunks
    ids = torch.tensor(doc_tokens(a.tokenizer, T + a.decode), device="cuda")[None]
    hs = model.embeddings(ids)
    for i in range(L):
        hs = model.layers[i](hs)
    hn = blk.norm(hs.to(blk.norm.weight.dtype))
    one = fallback_prefill(MH, mix, hn[:, :T], d)
    ref = Ref64(mix, d)
    ro = torch.stack([ref.step(one["proj"][0, t])["out"] for t in range(T)])
    edges = [T * i // n for i in range(n + 1)]
    cache = DynamicCache(config=model.config)
    fb = torch.cat([mix(hn[:, edges[i]:edges[i + 1]], cache_params=cache) for i in range(n)], 1)
    fb_state = cache.layers[L].recurrent_states[0]
    res = {"fallback chunked": {"rel_l2_out_vs_fp64": rel_l2(fb.reshape(T, -1), ro),
                                "rel_l2_out_vs_single_shot": rel_l2(fb, one["out"]),
                                "rel_l2_state_vs_fp64": rel_l2(fb_state.reshape(d.H, d.P, d.N), ref.ssm)},
           "fallback single shot": {"rel_l2_out_vs_fp64": rel_l2(one["out"].reshape(T, -1), ro),
                                    "rel_l2_state_vs_fp64": rel_l2(one["state"].reshape(d.H, d.P, d.N), ref.ssm)}}
    states = {}
    for scan in ("fla-fp32", "fla-bf16"):
        cs = torch.zeros(1, d.cd, d.KS, dtype=torch.bfloat16, device="cuda")
        ss = torch.zeros(1, d.H, d.P, d.N, dtype=torch.float32, device="cuda")
        outs = []
        for i in range(n):
            r = fla_chunk(mix, hn[:, edges[i]:edges[i + 1]], d, cs, ss, scan)
            outs.append(r["out"])
        o = torch.cat(outs, 1)
        res[f"fla conv + {scan} chunked"] = {
            "rel_l2_out_vs_fp64": rel_l2(o.reshape(T, -1), ro), "rel_l2_out_vs_single_shot": rel_l2(o, one["out"]),
            "rel_l2_state_vs_fp64": rel_l2(ss.reshape(d.H, d.P, d.N), ref.ssm),
            "conv_state_bitwise_fallback": bit_frac(cs, cache.layers[L].conv_states[0]),
            "final_state_dtype": r["final_dtype"], "o_dtype": r["o_dtype"]}
        states[scan] = (cs, ss)
    # decode after the prefill, each arm from its own state, against the fp64 recurrence continued
    fbo, cand = [], {k: [] for k in states}
    rd = []
    lay = cache.layers[L]
    for t in range(T, T + a.decode):
        h1 = hn[:, t:t + 1]
        f = fallback_decode(MH, mix, h1, lay.conv_states[0], lay.recurrent_states[0], d)
        fbo.append(f["out"].reshape(-1))
        rd.append(ref.step(f["proj"])["out"])
        for k, (cs, ss) in states.items():
            o = fused_decode(K, mix, h1, cs.view(d.cd, d.KS), cs, ss.view(d.H, d.P, d.N), A, d, K.MATCH)
            cand[k].append(o["out"].reshape(-1))
    rd = torch.stack(rd)
    res["decode after: fallback"] = {"rel_l2_out_vs_fp64": rel_l2(torch.stack(fbo), rd)}
    for k, v in cand.items():
        res[f"decode after: {k} prefill + MATCH"] = {"rel_l2_out_vs_fp64": rel_l2(torch.stack(v), rd)}
    for k, v in res.items():
        print(f"{k:40s} " + ", ".join(f"{kk} {vv:.3e}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in v.items()),
              flush=True)
    base = res["fallback chunked"]["rel_l2_out_vs_fp64"]
    for k in ("fla conv + fla-fp32 chunked", "fla conv + fla-bf16 chunked"):
        if not res[k]["rel_l2_out_vs_fp64"] <= a.max_err_ratio * base:
            failed.append(k)
    receipt.update(layer=L, prefill=T, chunks=n, edges=edges, results=res)
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(failed)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1, default=str)
        print(f"receipt: {a.json}")
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not failed else 1


# ---------------------------------------------------- the mamba-prefill route --

ROUTE_ARMS = ("torch", "fla", "fla-bf16")


def cmd_route(a) -> int:
    """serving/mamba_prefill.py's route on one real layer, through the
    class's own forward: the modeling module's two prefill functions as
    transformers resolved them (`torch`), or the route's adapters (`fla`,
    as served; `fla-bf16`, the same adapter with QKV_DTYPE bfloat16, a
    measurement only), every one against the fp64 recurrence. Single shot
    over a fresh cache; the same prefill in chunks over the cache; one-token
    steps after it against one forward over the whole sequence; the mixer's
    time by length (each length's first call in this process beside its
    steady state)."""
    receipt: dict = {"argv": [os.path.basename(x) if os.sep in x else x for x in sys.argv[1:]]}
    failed: list[str] = []
    try:
        route_run(a, receipt, failed)
    except Exception:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        receipt["error"] = traceback.format_exc()
        failed.append("exception")
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(failed)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1, default=str)
        print(f"receipt: {a.json}")
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not failed else 1


def route_run(a, receipt: dict, failed: list) -> None:
    import torch
    import transformers
    from transformers import DynamicCache
    from transformers.models.nemotron_h import modeling_nemotron_h as MH

    import drinkme
    from drinkme.serving import deltanet_conv, mamba_prefill as mp
    from nemotron_activations import build

    torch.set_grad_enabled(False)
    arms = [x for x in a.arms.split(",") if x]
    if any(x not in ROUTE_ARMS for x in arms) or "torch" not in arms:
        raise SystemExit(f"--arms {a.arms}: names from {ROUTE_ARMS}, torch among them")
    dev = torch.cuda.get_device_name(0)
    receipt["environment"] = {"drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
                              "git_head": _git_head(), "torch": torch.__version__,
                              "transformers": transformers.__version__, "device": dev,
                              "mem_available_gb": _available_gb(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                              "miopen_user_db": os.environ.get("MIOPEN_USER_DB_PATH"),
                              "min_rows_served": mp.MIN_ROWS}
    print(f"drinkme {drinkme.__version__} from {drinkme.__file__}; {dev}; torch {torch.__version__}", flush=True)
    model, text, prefix, rep = build(a.config, a.shard)
    if rep["missing"] or rep["left_on_meta"]:
        raise SystemExit(f"the shard does not fill the layers: {rep['missing'][:5]} {rep['left_on_meta'][:5]}")
    L = a.layer
    if model.layers[L].block_type != "linear_attention":
        raise SystemExit(f"layer {L} is {model.layers[L].block_type}, not a Mamba2 layer")
    for m in model.modules():
        if type(m).__name__ == "NemotronHMamba2Mixer":
            m.time_step_limit = (0.0, INF)
    model.embeddings.cuda()
    for i in range(L + 1):
        model.layers[i].cuda()
    blk = model.layers[L]
    mix = blk.mixer
    d = Dims(mix)
    T, n_dec = a.prefill, a.decode
    ids = torch.tensor(doc_tokens(a.tokenizer, T + n_dec), device="cuda")[None]
    hs = model.embeddings(ids)
    for i in range(L):
        hs = model.layers[i](hs)
    hn = blk.norm(hs.contiguous().to(dtype=blk.norm.weight.dtype))
    receipt["layer"] = {"index": L, "H": d.H, "P": d.P, "N": d.N, "G": d.G, "conv_dim": d.cd,
                        "chunk_size": mix.chunk_size, "time_step_limit": [0.0, "inf"]}

    # the served route's own binding and probe, then the arms' adapters at every length
    os.environ[mp.ENV] = "fla"
    if mp.route(torch.nn.ModuleList([mix]), "cuda") != "fla":
        raise SystemExit("the route did not bind")
    ref_conv, ref_scan = deltanet_conv.reference(MH), mp.scan_reference(MH)
    conv_kernel, chunk = mp._load_kernels()
    every = (deltanet_conv.make_adapter(conv_kernel, ref_conv, 1), mp.make_scan_adapter(chunk, ref_scan, 1))

    def use(arm):
        MH.causal_conv1d_fn, MH.mamba2_chunk_scan = (ref_conv, ref_scan) if arm == "torch" else every
        mp.QKV_DTYPE = "bfloat16" if arm == "fla-bf16" else "float32"

    # the fp64 reference: the prefill's projection as the single-shot call makes it, then each step's
    ref = Ref64(mix, d)
    proj_T = mix.in_proj(hn[:, :T])
    ro = [ref.step(proj_T[0, t])["out"] for t in range(T)]
    ref_state_T = ref.ssm.clone()
    ro += [ref.step(mix.in_proj(hn[:, t:t + 1]))["out"] for t in range(T, T + n_dec)]
    ro = torch.stack(ro)
    print(f"fp64 reference over {T} + {n_dec} tokens", flush=True)

    def errs(out, state, lo, hi, ref_state):
        e = {"out": rel_l2(out.reshape(hi - lo, -1), ro[lo:hi])}
        if state is not None:
            e["state"] = rel_l2(state.reshape(d.H, d.P, d.N), ref_state)
        return e

    res: dict = {"single": {}, "chunked": {}, "decode_after": {}}
    single = {}
    for arm in arms:
        use(arm)
        cache = DynamicCache(config=model.config)
        out = mix(hn[:, :T], cache_params=cache)
        lay = cache.layers[L]
        single[arm] = {"out": out, "state": lay.recurrent_states[0].clone(), "conv": lay.conv_states[0].clone(),
                       "cache": cache}
        e = errs(out, single[arm]["state"], 0, T, ref_state_T)
        res["single"][arm] = e
    for arm in arms:
        e = res["single"][arm]
        t = res["single"]["torch"]
        e["out_ratio"] = e["out"] / t["out"]
        e["state_ratio"] = e["state"] / t["state"]
        e["out_bitwise_torch"] = bit_frac(single[arm]["out"], single["torch"]["out"])
        e["state_bitwise_torch"] = bit_frac(single[arm]["state"], single["torch"]["state"])
        e["conv_state_bitwise_torch"] = bit_frac(single[arm]["conv"], single["torch"]["conv"])
        e["state_dtype"] = str(single[arm]["state"].dtype)

    edges = [0] + [int(x) for x in a.chunk_edges.split(",") if x] + [T]
    for arm in arms:
        use(arm)
        cache = DynamicCache(config=model.config)
        out = torch.cat([mix(hn[:, edges[i]:edges[i + 1]], cache_params=cache) for i in range(len(edges) - 1)], 1)
        lay = cache.layers[L]
        e = errs(out, lay.recurrent_states[0], 0, T, ref_state_T)
        e["out_vs_own_single"] = rel_l2(out, single[arm]["out"])
        e["state_vs_own_single"] = rel_l2(lay.recurrent_states[0], single[arm]["state"])
        e["conv_state_bitwise_own_single"] = bit_frac(lay.conv_states[0], single[arm]["conv"])
        res["chunked"][arm] = e
    for arm in arms:
        res["chunked"][arm]["out_ratio"] = res["chunked"][arm]["out"] / res["chunked"]["torch"]["out"]
        res["chunked"][arm]["state_ratio"] = res["chunked"][arm]["state"] / res["chunked"]["torch"]["state"]

    if n_dec:
        for arm in arms:
            use(arm)
            cache = single[arm]["cache"]
            steps = torch.cat([mix(hn[:, t:t + 1], cache_params=cache) for t in range(T, T + n_dec)], 1)
            whole = mix(hn[:, :T + n_dec])
            e = errs(steps, None, T, T + n_dec, None)
            e["whole_out"] = rel_l2(whole[:, T:].reshape(n_dec, -1), ro[T:])
            e["steps_vs_whole"] = rel_l2(steps, whole[:, T:])
            res["decode_after"][arm] = e
        for arm in arms:
            res["decode_after"][arm]["out_ratio"] = (res["decode_after"][arm]["out"]
                                                     / res["decode_after"]["torch"]["out"])

    for part in ("single", "chunked", "decode_after"):
        for arm, e in res[part].items():
            print(f"{part:12s} {arm:9s} " + ", ".join(f"{k} {v:.3e}" if isinstance(v, float) else f"{k} {v}"
                                                      for k, v in e.items()), flush=True)
    receipt["prefill"] = T
    receipt["chunk_edges"] = edges
    receipt["decode"] = n_dec
    receipt["results"] = res
    for part in ("single", "chunked"):
        for key in ("out_ratio", "state_ratio"):
            if not res[part]["fla"][key] <= a.max_err_ratio:
                failed.append(f"{part}_{key}")
    if n_dec and not res["decode_after"]["fla"]["out_ratio"] <= a.max_err_ratio:
        failed.append("decode_after_out_ratio")

    # the mixer's time by length: each length's first call in this process (MIOpen's Find for a
    # shape its db lacks, Triton's compiles), then its steady state; the projections warmed at the
    # length first, so only the prefill functions' own first-call cost is in "first"
    lengths = [int(x) for x in a.time_lengths.split(",") if x]
    timing = {}
    for n in lengths:
        x = hn[:, :n] if n <= T + n_dec else torch.cat([hn] * (n // (T + n_dec) + 1), 1)[:, :n]
        mix.out_proj(mix.in_proj(x)[..., :d.di])
        torch.cuda.synchronize()
        row = {}
        for arm in arms:
            use(arm)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            mix(x, cache_params=DynamicCache(config=model.config))
            torch.cuda.synchronize()
            first = (time.perf_counter() - t0) * 1e3
            ev = []
            for _ in range(a.reps):
                c = DynamicCache(config=model.config)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                e0.record()
                mix(x, cache_params=c)
                e1.record()
                torch.cuda.synchronize()
                ev.append(e0.elapsed_time(e1))
            row[arm] = {"first_ms": round(first, 3), "ms": round(statistics.median(ev), 3),
                        "ms_min": round(min(ev), 3), "ms_max": round(max(ev), 3)}
        timing[n] = row
        print(f"T {n:5d} " + "  ".join(f"{arm} {r['ms']:.3f} ms (first {r['first_ms']:.1f})"
                                       for arm, r in row.items()), flush=True)
    receipt["timing"] = timing


# ------------------------------------------------------ conv first call --

CONV_DIMS = {"lightning": 6144, "bolt": 10240}


def cmd_conv_child(a) -> int:
    """One fresh process: the depthwise conv's calls, timed from the host
    (synchronized), in the order a server meets them."""
    import torch
    import torch.nn.functional as F

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    torch.zeros(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    out = {"cuda_init_ms": (time.perf_counter() - t0) * 1e3, "calls": []}

    def timed(label, x, w, b, pad):
        torch.cuda.synchronize()
        t = time.perf_counter()
        F.conv1d(x, w, b, padding=pad, groups=x.shape[1])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1e3
        out["calls"].append({"label": label, "shape": list(x.shape), "ms": round(ms, 3)})
        print(f"  {label:44s} {list(x.shape)} {ms:10.3f} ms", flush=True)

    g = torch.Generator(device="cuda").manual_seed(0)
    for model, C in CONV_DIMS.items():
        w = (torch.randn(C, 1, 4, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
        b = (torch.randn(C, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
        x5 = torch.randn(1, C, 5, generator=g, device="cuda").to(torch.bfloat16)
        for i in range(3):
            timed(f"{model} decode (W=5, pad 0) call {i + 1}", x5, w, b, 0)
        for T in (4096, a.new_len, a.new_len + 1, a.new_short, a.new_short + 1):
            x = torch.randn(1, C, T, generator=g, device="cuda").to(torch.bfloat16)
            for i in range(2):
                timed(f"{model} prefill T={T} (pad 3) call {i + 1}", x, w, b, 3)
    print("CONV_CHILD " + json.dumps(out), flush=True)
    return 0


def cmd_conv_first_call(a) -> int:
    """A fresh process per MIOpen state: `warm` (copies of this user's
    find-db and kernel cache) and `cold` (empty)."""
    home = os.path.expanduser("~")
    scratch = tempfile.mkdtemp(prefix="nemo-conv-", dir=a.scratch)
    receipt = {"what": "MIOpen depthwise conv1d (torch F.conv1d, groups = channels), first and later calls, "
                       "host-timed with synchronization, each state in a fresh process",
               "runs": {}, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    # prefill lengths no earlier run is likely to have met: one long, one
    # under serving/deltanet_conv.MIN_ROWS (128, where a window stays on the
    # upstream conv)
    new_len = 3000 + (os.getpid() % 997)
    new_short = 20 + (os.getpid() % 97)
    for state in ("warm", "cold"):
        db, kc = os.path.join(scratch, state, "db"), os.path.join(scratch, state, "kcache")
        os.makedirs(db)
        os.makedirs(kc)
        if state == "warm":
            for f in glob.glob(os.path.join(home, ".config", "miopen", "*")):
                shutil.copy(f, db)
            for f in glob.glob(os.path.join(home, ".cache", "miopen", "*")):
                if os.path.isdir(f):
                    shutil.copytree(f, os.path.join(kc, os.path.basename(f)))
        env = dict(os.environ, MIOPEN_USER_DB_PATH=db, MIOPEN_CUSTOM_CACHE_DIR=kc)
        print(f"[{state}] MIOPEN_USER_DB_PATH={db}", flush=True)
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "_conv-child", "--new-len", str(new_len),
                            "--new-short", str(new_short)],
                           env=env, capture_output=True, text=True, timeout=1800)
        wall = time.perf_counter() - t0
        sys.stdout.write(p.stdout)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("CONV_CHILD ")), None)
        receipt["runs"][state] = (json.loads(line[len("CONV_CHILD "):]) if line else
                                  {"error": p.stderr[-3000:]})
        receipt["runs"][state]["process_wall_s"] = round(wall, 2)
    receipt["new_len"], receipt["new_short"] = new_len, new_short
    shutil.rmtree(scratch, ignore_errors=True)
    ok = all("calls" in r for r in receipt["runs"].values())
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1)
        print(f"receipt: {a.json}")
    print(f"VERDICT: {'PASS' if ok else 'FAIL: a child failed'}", flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--shard", action="append", required=True)
    r.add_argument("--tokenizer", required=True)
    r.add_argument("--layer", type=int, default=0)
    r.add_argument("--prefill", type=int, default=4096)
    r.add_argument("--warm-prefill", type=int, default=64)
    r.add_argument("--seq", type=int, default=1024, help="T = 1 decode steps checked against the reference")
    r.add_argument("--consistency-tokens", type=int, default=512,
                   help="tokens of the prefill also run through the fallback's own decode")
    r.add_argument("--steps", type=int, default=100, help="back-to-back steps per timed decode round")
    r.add_argument("--rounds", type=int, default=7)
    r.add_argument("--prefill-rounds", type=int, default=5)
    r.add_argument("--census-steps", type=int, default=20)
    r.add_argument("--max-err-ratio", type=float, default=1.5)
    r.add_argument("--scratch", default=tempfile.gettempdir())
    r.add_argument("--json", default=None)
    ch = sub.add_parser("chunked")
    ch.add_argument("--config", required=True)
    ch.add_argument("--shard", action="append", required=True)
    ch.add_argument("--tokenizer", required=True)
    ch.add_argument("--layer", type=int, default=0)
    ch.add_argument("--prefill", type=int, default=3000)
    ch.add_argument("--chunks", type=int, default=3)
    ch.add_argument("--decode", type=int, default=256)
    ch.add_argument("--max-err-ratio", type=float, default=1.5)
    ch.add_argument("--json", default=None)
    ro = sub.add_parser("route")
    ro.add_argument("--config", required=True)
    ro.add_argument("--shard", action="append", required=True)
    ro.add_argument("--tokenizer", required=True)
    ro.add_argument("--layer", type=int, default=0)
    ro.add_argument("--prefill", type=int, default=4096)
    ro.add_argument("--chunk-edges", default="1000,2500", help="where the chunked prefill splits")
    ro.add_argument("--decode", type=int, default=256, help="T = 1 steps after the prefill")
    ro.add_argument("--arms", default="torch,fla,fla-bf16")
    ro.add_argument("--time-lengths", default="", help="mixer timing at these lengths, e.g. 16,32,64,128")
    ro.add_argument("--reps", type=int, default=7)
    ro.add_argument("--max-err-ratio", type=float, default=1.10)
    ro.add_argument("--json", default=None)
    c = sub.add_parser("conv-first-call")
    c.add_argument("--scratch", default=tempfile.gettempdir())
    c.add_argument("--json", default=None)
    cc = sub.add_parser("_conv-child")
    cc.add_argument("--new-len", type=int, required=True)
    cc.add_argument("--new-short", type=int, required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "chunked":
        return cmd_chunked(a)
    if a.cmd == "conv-first-call":
        return cmd_conv_first_call(a)
    if a.cmd == "route":
        return cmd_route(a)
    return cmd_conv_child(a)


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
