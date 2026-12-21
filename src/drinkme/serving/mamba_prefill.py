"""The Mamba2 mixers' prefill on fla's Triton kernels: the mamba-prefill
route (nemotron_h's NemotronHMamba2Mixer, transformers 5.19;
docs/serve-kernels.md#mamba2-prefill).

WHY. Without causal_conv1d and mamba_ssm (serving/mamba.py) a mixer's
prefill runs transformers' torch references: a depthwise F.conv1d, which on
ROCm is MIOpen's, and the fp32 einsum chunk scan. MIOpen runs a Find for
every input shape its find-db lacks, and a prefill's length is its shape:
0.31-0.55 s on the first call at a new ~3k-token length, about 20 ms at a
new short one. At 4,096 tokens on gfx1151 a Lightning mixer took 80.7 ms,
and the 23 Mamba layers were 52% of the prefill.

WHAT. Once route() binds it (by default on ROCm, after its probe), on the
accelerator and from MIN_ROWS rows (every prefill), the modeling module's
two prefill kernel functions are replaced:
  causal_conv1d_fn   fla's causal_conv1d over the projection's time-major
                     layout, through deltanet_conv's adapter: the output
                     rounded to the model's dtype before the SiLU, as the
                     torch conv rounds it
  mamba2_chunk_scan  fla's chunk_simple_gla: Mamba2's SSD is simple GLA
                     with q = C, k = B (each group's rows repeated over its
                     heads), v = x * dt, the per-head log decay g = dt * A,
                     scale 1, the state in the cache's [H, P, N] layout
                     (state_v_first). q, k, v and g are fp32, as the torch
                     scan computes them; dt + dt_bias and its softplus are
                     rounded in the model's dtype as the torch scan rounds
                     them, then clamped to the dt_limit the mixer passes and
                     to nothing else ((0, inf) on every tree drinkme builds,
                     arms._DT_LIMIT: no clamp); D's skip in fp32
The model keeps every cache write. update_conv_state hands the conv its
window (the conv state's columns, then the chunk) and keeps the last
kernel-size columns, as before. The recurrent state arrives as
initial_states, and the final fp32 state goes back through
update_recurrent_state, which copies it in the cache's dtype.
Below MIN_ROWS, off the accelerator, and for any call outside those
shapes, the function transformers resolved runs instead.

Bound on the modeling module, so every arm and every tree of the family
takes it alike (serving/kernel_route.py, which records "mamba_prefill").
The one-token step is fusion.py's "mamba" fusion and never comes here.
"""

from __future__ import annotations

import os
import sys

from .. import exitcodes
from . import deltanet_conv
from .mamba import mixers

ENV = "DRINKME_MAMBA_PREFILL"
CONV = "causal_conv1d_fn"
SCAN = "mamba2_chunk_scan"
# The shortest window (conv) or chunk (scan) taken here; shorter ones keep
# the torch references. 1: every prefill. On gfx1151 on a Lightning layer
# (bench/nemotron_mamba.py route; docs/serve-kernels.md#mamba2-prefill) the
# mixer through fla is faster than through the references at 2-64 rows and from 160, within 7% between, and
# the references' conv pays MIOpen's Find (16-29 ms) on the first call at
# every new short length; deltanet_conv's 128 would leave those Finds in place.
MIN_ROWS = 1
# what the scan feeds chunk_simple_gla: fp32, the torch scan's own
# arithmetic (bf16 q/k/v was measured faster at a larger error and is not
# served; docs/serve-kernels.md#mamba2-prefill)
QKV_DTYPE = "float32"
_NO_LIMIT = (0.0, float("inf"))


def _modeling(mod):
    return sys.modules[type(mod).__module__]


def scan_reference(modeling):
    """The scan transformers resolved, under any adapter installed here."""
    fn = getattr(modeling, SCAN)
    return getattr(fn, "_drinkme_scan_reference", fn)


def fla_scan(chunk, hidden_states, dt, A, B, C, D=None, dt_bias=None, initial_states=None,
             dt_softplus=False, dt_limit=_NO_LIMIT, return_final_states=False):
    """mamba2_chunk_scan's result through `chunk` (chunk_simple_gla's
    signature): output [b, T, H, P] fp32, and with return_final_states the
    final state [b, H, P, N] fp32. Every step before the scan rounds as the
    torch reference does (module docstring)."""
    import torch
    import torch.nn.functional as F

    b, T, H, P = hidden_states.shape
    G = B.shape[2]
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    if tuple(dt_limit) != _NO_LIMIT:  # the reference's clamp; (0, inf) is the identity on softplus
        dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])
    dtype = getattr(torch, QKV_DTYPE)
    x = hidden_states.float()
    dtf = dt.float()
    v = (x * dtf[..., None]).to(dtype)
    g = A.float() * dtf
    k = B.to(dtype).repeat_interleave(H // G, dim=2, output_size=H)
    q = C.to(dtype).repeat_interleave(H // G, dim=2, output_size=H)
    h0 = None if initial_states is None else initial_states.float()
    o, final = chunk(q, k, v, g=g, scale=1.0, initial_state=h0, output_final_state=return_final_states,
                     state_v_first=True)
    o = o.float()
    if D is not None:
        o = o + D[..., None] * x
    return (o, final) if return_final_states else o


def make_scan_adapter(chunk, upstream, min_rows: int = MIN_ROWS):
    """mamba2_chunk_scan through fla_scan for a chunk of `min_rows` rows or
    more on the accelerator, else `upstream` with the call as made."""
    import torch

    def mamba2_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, initial_states=None,
                          dt_softplus=False, dt_limit=_NO_LIMIT, return_final_states=False, **kwargs):
        floats = (torch.float32, torch.float16, torch.bfloat16)
        if (hidden_states.device.type != "cuda" or hidden_states.ndim != 4 or B.ndim != 4
                or hidden_states.shape[1] < min_rows or hidden_states.dtype not in floats
                or B.shape[2] == 0 or hidden_states.shape[2] % B.shape[2]
                or (initial_states is not None
                    and tuple(initial_states.shape) != (hidden_states.shape[0], hidden_states.shape[2],
                                                        hidden_states.shape[3], B.shape[3]))):
            return upstream(hidden_states, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias,
                            initial_states=initial_states, dt_softplus=dt_softplus, dt_limit=dt_limit,
                            return_final_states=return_final_states, **kwargs)
        return fla_scan(chunk, hidden_states, dt, A, B, C, D=D, dt_bias=dt_bias, initial_states=initial_states,
                        dt_softplus=dt_softplus, dt_limit=dt_limit, return_final_states=return_final_states)

    mamba2_chunk_scan._drinkme_scan_reference = upstream
    return mamba2_chunk_scan


def probe_scan(adapter, upstream, mod, device, rows: int = MIN_ROWS):
    """The scan adapter against the reference at the mixer's own dims and
    dt_bias / A_log / D, from a nonzero recurrent state, over rows + 5 rows
    and over 133 (three of fla's 64-row chunks, the last partial): output
    and final state within fp32 reordering (relative L2 1e-3). Returns the
    larger relative L2."""
    import torch

    H, P, G, N = mod.num_heads, mod.head_dim, mod.n_groups, mod.ssm_state_size
    dtype = mod.dt_bias.dtype
    gen = torch.Generator(device=device).manual_seed(1729)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=device) * scale).to(dtype)

    A = -torch.exp(mod.A_log.float())
    kw = dict(D=mod.D, dt_bias=mod.dt_bias, dt_softplus=True, dt_limit=tuple(mod.time_step_limit),
              return_final_states=True)
    worst = 0.0
    for T in sorted({rows + 5, 133}):
        x, dt, B, C = rand(1, T, H, P), rand(1, T, H), rand(1, T, G, N, scale=0.5), rand(1, T, G, N, scale=0.5)
        h0 = torch.randn(1, H, P, N, generator=gen, device=device) * 0.1
        with torch.inference_mode():
            want = upstream(x, dt, A, B, C, mod.chunk_size, initial_states=h0, **kw)
            got = adapter(x, dt, A, B, C, mod.chunk_size, initial_states=h0, **kw)
        for a, b in zip(got, want):
            a, b = a.double(), b.double()
            err = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))
            if not err <= 1e-3:
                raise AssertionError(f"scan probe ({T} rows): relative L2 {err:.2e} against the torch reference")
            worst = max(worst, err)
    return worst


def _load_kernels():
    from fla.modules.conv import causal_conv1d
    from fla.ops.simple_gla import chunk_simple_gla

    return causal_conv1d, chunk_simple_gla


def _rows() -> str:
    return "at every length" if MIN_ROWS <= 1 else f"from {MIN_ROWS} rows"


def describe_bound(modeling) -> str | None:
    """The prefill half of serving/mamba.py's boot line when this route is
    bound on `modeling`, else None."""
    if getattr(getattr(modeling, SCAN, None), "_drinkme_scan_reference", None) is None:
        return None
    return (f"{_rows()} fla's causal_conv1d + chunk_simple_gla ({QKV_DTYPE} q/k/v; "
            f"{ENV}=torch for transformers')")


def route(model, device: str) -> str:
    """Bind or unbind the route on the tree's mixers' modeling modules, the
    same for every arm; "fla", "torch", or "none" for a tree without
    Mamba2 mixers. DRINKME_MAMBA_PREFILL=torch keeps transformers'
    functions, =fla requires the route (refusing startup if it cannot run
    or its probe fails); unset, it is on on ROCm once its probe passes."""
    import torch

    want = os.environ.get(ENV, "").strip().lower()
    if want not in ("", "fla", "torch"):
        raise exitcodes.CantRunHere(f"[drinkme] {ENV}={want!r} is not one of fla/torch")
    mods = mixers(model)
    if not mods:
        return "none"
    modeling = {_modeling(mod) for mod in mods}
    if any(not (hasattr(m, CONV) and hasattr(m, SCAN)) for m in modeling):
        if want == "fla":
            raise exitcodes.CantRunHere(f"[drinkme] {ENV}=fla requires a {CONV} / {SCAN} model interface")
        return "torch"
    originals = {m: (deltanet_conv.reference(m), scan_reference(m)) for m in modeling}

    def fallback(why):
        for m, (conv, scan) in originals.items():
            setattr(m, CONV, conv)
            setattr(m, SCAN, scan)
        print(f"[drinkme] mamba prefill: transformers' {CONV} + {SCAN} on every arm ({why})", flush=True)
        return "torch"

    if want == "torch":
        return fallback(f"{ENV}=torch")
    if torch.device(device).type != "cuda":
        if want == "fla":
            raise exitcodes.CantRunHere(f"[drinkme] {ENV}=fla requires a CUDA/ROCm device")
        return fallback(f"device {device}")
    # on ROCm by default: measured on gfx1151, where both functions are the
    # torch references and Lightning's MoE parity gate passed with the route; on NVIDIA they
    # may be causal_conv1d's and mamba_ssm's own kernels
    if not torch.version.hip and not want:
        return fallback("default on this platform")
    try:
        conv_kernel, chunk = _load_kernels()
        adapters = {m: (deltanet_conv.make_adapter(conv_kernel, conv, MIN_ROWS),
                        make_scan_adapter(chunk, scan, MIN_ROWS)) for m, (conv, scan) in originals.items()}
        checked, conv_diff, scan_err = set(), 0.0, 0.0
        for mod in mods:
            m = _modeling(mod)
            w = mod.conv1d.weight
            key = (m, tuple(w.shape), w.dtype, w.device, mod.activation, mod.conv1d.bias is not None,
                   mod.num_heads, mod.head_dim, mod.n_groups, mod.ssm_state_size, tuple(mod.time_step_limit))
            if key not in checked:
                conv_diff = max(conv_diff, deltanet_conv.probe(adapters[m][0], originals[m][0], mod, device,
                                                               MIN_ROWS))
                scan_err = max(scan_err, probe_scan(adapters[m][1], originals[m][1], mod, device, MIN_ROWS))
                checked.add(key)
    except Exception as exc:
        why = f"FLA probe failed: {type(exc).__name__}: {exc}"
        if want == "fla":
            raise exitcodes.CantRunHere(f"drinkme: {ENV}=fla but {why}") from exc
        print(f"drinkme: warning: {why}", file=sys.stderr, flush=True)
        return fallback("see probe warning")
    for m, (conv, scan) in adapters.items():
        setattr(m, CONV, conv)
        setattr(m, SCAN, scan)
    print(f"[drinkme] mamba prefill: {len(mods)} x {type(mods[0]).__name__} on every arm, {_rows()}: "
          f"fla's causal_conv1d (BF16 rounding before the SiLU retained; probe max |Δ| {conv_diff:.2e}) + "
          f"chunk_simple_gla over {QKV_DTYPE} q/k/v (probe rel L2 {scan_err:.1e}); "
          f"{ENV}=torch for transformers' {CONV} + {SCAN}", flush=True)
    return "fla"
