"""The Mamba2 prefill route (serving/mamba_prefill.py): fla's causal conv
and chunk_simple_gla in place of transformers' torch prefill references for
nemotron_h's NemotronHMamba2Mixer.

CPU lane: the scan's mapping onto simple GLA (q = C, k = B repeated over
heads, v = x * dt, g = dt * A, the state [H, P, N] carried in and out, D's
skip) held against transformers' torch chunk scan through a float64
recurrence standing in for the kernel; dt rounded as the reference rounds
it and clamped only where the mixer's dt_limit says; the adapters hand any
CPU call to the reference unchanged, so a tree whose route is off (or on
the CPU) computes today's output bit for bit; the route's knob, refusals,
probe fallback and rebinding.

GPU lane: at Lightning's mixer dims, the bound mixer against the class's
torch references over a prefill with a cache (the conv state bitwise, the
output and the fp32 state within the conv's and scan's reordering), a
chunked prefill with the state carried against one shot, a prefill then
one-token steps against one forward, and windows under MIN_ROWS left on
the references.
"""

from __future__ import annotations

import pytest
import torch

from drinkme.serving import deltanet_conv, mamba_prefill as mp
from test_fusion import _mamba_module
from tests.torch_refs import torch_reference

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="fla's kernels are Triton; needs a device")


def _modeling():
    from transformers.models.nemotron_h import modeling_nemotron_h as M

    return M


@pytest.fixture
def modeling(monkeypatch):
    """The nemotron_h modeling module with both prefill functions put back
    after the test (the route binds them process-wide), starting from the
    references."""
    M = _modeling()
    monkeypatch.setattr(M, mp.CONV, deltanet_conv.reference(M))
    monkeypatch.setattr(M, mp.SCAN, mp.scan_reference(M))
    monkeypatch.delenv(mp.ENV, raising=False)
    return M


def _scan_ref():
    """transformers' torch chunk scan itself, under its hub wrapper."""
    return torch_reference(_modeling().mamba2_chunk_scan)


def _gla(q, k, v, g=None, scale=1.0, initial_state=None, output_final_state=False, state_v_first=False):
    """chunk_simple_gla's contract as a float64 recurrence: S_t = exp(g_t)
    S_{t-1} + v_t k_t^T (the state [V, K] under state_v_first), o_t =
    scale * S_t q_t; o in q's dtype, the final state fp32."""
    assert state_v_first
    b, T, H, _ = q.shape
    S = (torch.zeros(b, H, v.shape[-1], k.shape[-1], dtype=torch.float64) if initial_state is None
         else initial_state.double().clone())
    o = torch.empty(b, T, H, v.shape[-1], dtype=torch.float64)
    for t in range(T):
        S = S * g[:, t].double().exp()[..., None, None] + v[:, t].double()[..., None] * k[:, t].double()[..., None, :]
        o[:, t] = scale * (S @ q[:, t].double()[..., None])[..., 0]
    return o.to(q.dtype), (S.float() if output_final_state else None)


def _inputs(dtype, T=50, H=8, P=16, G=2, N=16, seed=0):
    """A chunk scan's call at a mixer's shapes: x, dt, B, C in the model's
    dtype, A, D and dt_bias as a mixer holds them (dt_bias low enough that
    some heads' softplus falls under time_step_min = 1e-3), a nonzero fp32
    recurrent state."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    x, dt, B, C = r(1, T, H, P), r(1, T, H), r(1, T, G, N, scale=0.5), r(1, T, G, N, scale=0.5)
    A = -torch.exp(torch.rand(H, generator=g) * 2.5)
    D = (1 + 0.3 * torch.randn(H, generator=g)).to(dtype)
    dt_bias = (torch.linspace(-9.0, 1.0, H)).to(dtype)
    h0 = torch.randn(1, H, P, N, generator=g) * 0.1
    return x, dt, A, B, C, D, dt_bias, h0


def _rel(a, b) -> float:
    a, b = a.double(), b.double()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


# ------------------------------------------------------------- the mapping --


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state", [False, True])
def test_the_scan_is_mamba2s_ssd_as_simple_gla(dtype, state):
    """fla_scan through the recurrence equals transformers' chunk scan to
    fp32 reordering, output and final state, from a zero or a carried
    state, at a length that is no multiple of the chunk: with bf16 inputs
    the dt + dt_bias and softplus roundings are the reference's (an fp32
    dt here would be ~1e-3 away)."""
    x, dt, A, B, C, D, dt_bias, h0 = _inputs(dtype)
    kw = dict(D=D, dt_bias=dt_bias, initial_states=h0 if state else None, dt_softplus=True,
              dt_limit=(0.0, float("inf")), return_final_states=True)
    want = _scan_ref()(x, dt, A, B, C, 16, **kw)
    got = mp.fla_scan(_gla, x, dt, A, B, C, **kw)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape
        assert _rel(a, b) < 1e-5, _rel(a, b)
    only = mp.fla_scan(_gla, x, dt, A, B, C, **dict(kw, return_final_states=False))
    assert torch.equal(only, got[0])


def test_the_scan_clamps_dt_only_where_the_mixer_says():
    """dt_limit (0, inf), every tree drinkme builds: no clamp, as the
    reference's clamp is then the identity; a mixer at transformers' own
    (time_step_min, inf) is clamped there like the reference, and the
    inputs put some heads under it, so the two differ."""
    x, dt, A, B, C, D, dt_bias, h0 = _inputs(torch.bfloat16)
    kw = dict(D=D, dt_bias=dt_bias, initial_states=h0, dt_softplus=True, return_final_states=True)
    free = mp.fla_scan(_gla, x, dt, A, B, C, dt_limit=(0.0, float("inf")), **kw)
    clamped = mp.fla_scan(_gla, x, dt, A, B, C, dt_limit=(1e-3, float("inf")), **kw)
    assert _rel(free[1], _scan_ref()(x, dt, A, B, C, 16, dt_limit=(0.0, float("inf")), **kw)[1]) < 1e-5
    assert _rel(clamped[1], _scan_ref()(x, dt, A, B, C, 16, dt_limit=(1e-3, float("inf")), **kw)[1]) < 1e-5
    assert _rel(free[1], clamped[1]) > 1e-4


# -------------------------------------------------------- the CPU fallthrough --


def test_cpu_calls_take_the_reference_as_made():
    calls = []

    def ref(*a, **kw):
        calls.append(kw)
        return _scan_ref()(*a, **{k: v for k, v in kw.items() if k != "z"})

    def forbidden(*a, **kw):
        pytest.fail("Triton must not run on CPU tensors")

    adapter = mp.make_scan_adapter(forbidden, ref)
    x, dt, A, B, C, D, dt_bias, h0 = _inputs(torch.float32, T=mp.MIN_ROWS + 3)
    got = adapter(x, dt, A, B, C, 16, D=D, z=None, dt_bias=dt_bias, initial_states=h0, dt_softplus=True,
                  return_final_states=True)
    want = _scan_ref()(x, dt, A, B, C, 16, D=D, dt_bias=dt_bias, initial_states=h0, dt_softplus=True,
                       return_final_states=True)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert calls == [{"D": D, "dt_bias": dt_bias, "initial_states": h0, "dt_softplus": True,
                      "dt_limit": (0.0, float("inf")), "return_final_states": True, "z": None}]
    assert adapter._drinkme_scan_reference is ref


def test_a_bound_route_on_cpu_tensors_is_todays_forward_bitwise(modeling):
    """The adapters bound (over kernels that must not run), a mixer's
    prefill over a cache, its continuation in one-token steps and a
    cacheless forward on CPU tensors are the references' bit for bit:
    the route changes nothing it does not take."""
    from transformers import DynamicCache

    def forbidden(*a, **kw):
        pytest.fail("Triton must not run on CPU tensors")

    mix, cfg = _mamba_module("cpu", torch.bfloat16)
    g = torch.Generator().manual_seed(5)
    hid = (torch.randn(1, mp.MIN_ROWS + 20, cfg.hidden_size, generator=g) * 0.5).to(torch.bfloat16)
    steps = [(torch.randn(1, 1, cfg.hidden_size, generator=g) * 0.5).to(torch.bfloat16) for _ in range(3)]

    def run():
        cache = DynamicCache(config=cfg)
        outs = [mix(hid, cache_params=cache)] + [mix(s, cache_params=cache) for s in steps] + [mix(hid)]
        lay = cache.layers[0]
        return outs, lay.conv_states[0].clone(), lay.recurrent_states[0].clone()

    with torch.inference_mode():
        want = run()
        conv, scan = deltanet_conv.reference(modeling), mp.scan_reference(modeling)
        modeling.causal_conv1d_fn = deltanet_conv.make_adapter(forbidden, conv, mp.MIN_ROWS)
        modeling.mamba2_chunk_scan = mp.make_scan_adapter(forbidden, scan)
        got = run()
    assert all(torch.equal(a, b) for a, b in zip(got[0], want[0]))
    assert torch.equal(got[1], want[1]) and torch.equal(got[2], want[2])


# --------------------------------------------------------------- the route --


def _tree(*mods):
    return torch.nn.ModuleList(mods)


def test_route_validation_and_cpu(modeling, monkeypatch, capsys):
    tree = _tree(_mamba_module()[0])
    assert mp.route(tree, "cpu") == "torch"
    assert "[drinkme] mamba prefill: transformers' causal_conv1d_fn + mamba2_chunk_scan on every arm " \
           "(device cpu)" in capsys.readouterr().out
    assert getattr(modeling, mp.SCAN) is mp.scan_reference(modeling)
    assert mp.route(torch.nn.Linear(2, 2), "cpu") == "none"
    monkeypatch.setenv(mp.ENV, "fla")
    with pytest.raises(SystemExit, match="requires a CUDA/ROCm device"):
        mp.route(tree, "cpu")
    monkeypatch.setenv(mp.ENV, "invalid")
    with pytest.raises(SystemExit, match="not one of fla/torch"):
        mp.route(tree, "cpu")


def test_probe_failure_fallback_and_rebinding(modeling, monkeypatch, capsys):
    """A failing probe keeps the references (and says why), =fla then
    refuses; a passing one binds both adapters, a second call keeps them
    and still finds the references under them; =torch puts the references
    back. Off ROCm the route stays off unless =fla."""
    tree = _tree(_mamba_module()[0])
    conv, scan = deltanet_conv.reference(modeling), mp.scan_reference(modeling)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(mp, "_load_kernels", lambda: (object(), object()))

    def broken(*a):
        raise RuntimeError("bad kernel")

    monkeypatch.setattr(mp, "probe_scan", broken)
    monkeypatch.setattr(deltanet_conv, "probe", lambda *a: 0.0)
    assert mp.route(tree, "cuda") == "torch"
    assert getattr(modeling, mp.CONV) is conv and getattr(modeling, mp.SCAN) is scan
    assert "bad kernel" in capsys.readouterr().err
    monkeypatch.setenv(mp.ENV, "fla")
    with pytest.raises(SystemExit, match="bad kernel"):
        mp.route(tree, "cuda")
    monkeypatch.setattr(mp, "probe_scan", lambda *a: 0.0)
    for _ in range(2):
        assert mp.route(tree, "cuda") == "fla"
        assert getattr(modeling, mp.CONV) is not conv and getattr(modeling, mp.SCAN) is not scan
        assert deltanet_conv.reference(modeling) is conv and mp.scan_reference(modeling) is scan
    out = capsys.readouterr().out
    assert f"[drinkme] mamba prefill: 1 x NemotronHMamba2Mixer on every arm, {mp._rows()}: fla's" in out
    assert mp.describe_bound(modeling).startswith(f"{mp._rows()} fla's causal_conv1d")
    monkeypatch.setenv(mp.ENV, "torch")
    assert mp.route(tree, "cuda") == "torch"
    assert getattr(modeling, mp.CONV) is conv and getattr(modeling, mp.SCAN) is scan
    assert mp.describe_bound(modeling) is None
    monkeypatch.delenv(mp.ENV)
    monkeypatch.setattr(torch.version, "hip", None)
    assert mp.route(tree, "cuda") == "torch"  # NVIDIA: off unless asked for
    assert "default on this platform" in capsys.readouterr().out


def test_route_kernels_records_the_mamba_prefill_and_names_it(modeling, capsys, monkeypatch):
    """route_kernels on a tree with mixers records what the route did
    (torch on the CPU), and serving/mamba.py's line names the prefill's
    functions; bound, the line says from how many rows fla's kernels run."""
    from drinkme.serving import mamba
    from drinkme.serving.kernel_route import route_kernels

    tree = _tree(_mamba_module()[0])
    rec = route_kernels(tree, "cpu")
    assert rec["mamba_prefill"] == "torch"
    out = capsys.readouterr().out
    assert "[drinkme] mamba prefill: transformers'" in out
    assert "prefill causal_conv1d_fn (torch reference) + mamba2_chunk_scan (torch reference)" in out
    modeling.mamba2_chunk_scan = mp.make_scan_adapter(None, mp.scan_reference(modeling))
    assert mamba.describe(tree).endswith(
        f"; prefill {mp._rows()} fla's causal_conv1d + chunk_simple_gla (float32 q/k/v; {mp.ENV}=torch for "
        "transformers')" + ("" if mp.MIN_ROWS <= 1 else ", below it causal_conv1d_fn (torch reference) + "
                            "mamba2_chunk_scan (torch reference)"))
    monkeypatch.setattr(mp, "MIN_ROWS", 64)
    assert mamba.describe(tree).endswith(
        f"; prefill from 64 rows fla's causal_conv1d + chunk_simple_gla (float32 q/k/v; {mp.ENV}=torch for "
        "transformers'), below it causal_conv1d_fn (torch reference) + mamba2_chunk_scan (torch reference)")


# ---------------------------------------------------------------- the GPU --


LIGHTNING_DIMS = dict(H=64, P=64, G=8, N=128, hidden=2688)


@pytest.fixture
def bound(modeling, monkeypatch):
    """The route on (=fla) over a mixer at Lightning's dims on the device,
    and a switch between the adapters and the references."""
    mix, cfg = _mamba_module("cuda", torch.bfloat16, **LIGHTNING_DIMS)
    monkeypatch.setenv(mp.ENV, "fla")
    assert mp.route(_tree(mix), "cuda") == "fla"
    on = (getattr(modeling, mp.CONV), getattr(modeling, mp.SCAN))
    off = (deltanet_conv.reference(modeling), mp.scan_reference(modeling))

    def use(route_on: bool):
        modeling.causal_conv1d_fn, modeling.mamba2_chunk_scan = on if route_on else off

    return mix, cfg, use


def _hidden(T, hidden, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(1, T, hidden, device="cuda", generator=g) * 0.5).to(torch.bfloat16)


def _prefill(mix, cfg, *chunks):
    from transformers import DynamicCache

    cache = DynamicCache(config=cfg)
    out = torch.cat([mix(c, cache_params=cache) for c in chunks], 1)
    lay = cache.layers[0]
    return out, lay.conv_states[0].clone(), lay.recurrent_states[0].clone(), cache


@gpu
def test_gpu_the_route_against_the_references_at_lightnings_dims(bound):
    """One prefill over a fresh cache: the conv state is the reference's
    bit for bit (the model writes it from the same window), the fp32
    recurrent state and the output within the conv's one-rounding-fewer
    and the scan's fp32 reordering."""
    mix, cfg, use = bound
    hid = _hidden(300, cfg.hidden_size, 1)
    with torch.inference_mode():
        use(False)
        want = _prefill(mix, cfg, hid)
        use(True)
        got = _prefill(mix, cfg, hid)
    assert torch.equal(got[1], want[1])
    assert got[2].dtype == want[2].dtype == torch.float32
    assert _rel(got[2], want[2]) < 1e-2, _rel(got[2], want[2])
    assert _rel(got[0], want[0]) < 1e-2, _rel(got[0], want[0])


@gpu
def test_gpu_chunked_prefill_carries_the_state(bound):
    """Prefill A then prefill B over the cache is prefill A+B: the state
    carried in through initial_states and out through the cache, the conv
    window across the boundary from the cache's conv state. (The conv
    state is the in_proj's last rows, which a GEMM at another row count
    may round differently: equal to bf16 noise, not bitwise.)"""
    mix, cfg, use = bound
    hid = _hidden(420, cfg.hidden_size, 2)
    use(True)
    with torch.inference_mode():
        one = _prefill(mix, cfg, hid)
        two = _prefill(mix, cfg, hid[:, :200], hid[:, 200:])
    torch.testing.assert_close(two[1], one[1], atol=2e-2, rtol=1.6e-2)
    assert _rel(two[2], one[2]) < 1e-4, _rel(two[2], one[2])
    assert _rel(two[0], one[0]) < 1e-2, _rel(two[0], one[0])


@gpu
def test_gpu_prefill_then_decode_is_one_forward(bound):
    """A prefill through the route, then one-token steps over its cache,
    against one forward over the whole sequence (through the route too).
    The steps run the "mamba" fused decode, as gfx1151 serves them; the
    class's own step would run MIOpen's depthwise conv, whose solver (and
    so its bits) is whichever its Find timed fastest when this process
    first met the shape, which test_fusion's bitwise check of that step
    depends on."""
    import types

    from drinkme.serving import fusion

    mix, cfg, use = bound
    hid = _hidden(300 + 6, cfg.hidden_size, 3)
    use(True)
    with torch.inference_mode():
        whole = mix(hid)
        out, _, _, cache = _prefill(mix, cfg, hid[:, :300])
        mix.forward = types.MethodType(fusion.fused_mamba_forward, mix)
        mix._drinkme_fused_mamba = True
        try:
            steps = torch.cat([mix(hid[:, t:t + 1], cache_params=cache) for t in range(300, 306)], 1)
        finally:
            del mix.forward
            mix._drinkme_fused_mamba = False
    assert _rel(out, whole[:, :300]) < 1e-2
    assert _rel(steps, whole[:, 300:]) < 1.5e-2, _rel(steps, whole[:, 300:])


@gpu
@pytest.mark.parametrize("T", [1, 2, 5, 64, 65])
def test_gpu_short_prefills_through_the_route(bound, T):
    """MIN_ROWS is 1: the shortest prefills take the route too, from a fresh
    cache (a window the cache pads to the conv's width) and over a state."""
    mix, cfg, use = bound
    hid = _hidden(40 + T, cfg.hidden_size, 6)
    with torch.inference_mode():
        res = {}
        for on in (False, True):
            use(on)
            res[on] = (_prefill(mix, cfg, hid[:, :T]), _prefill(mix, cfg, hid[:, :40], hid[:, 40:]))
    for k in range(2):
        want, got = res[False][k], res[True][k]
        assert torch.equal(got[1], want[1])
        assert _rel(got[2], want[2]) < 1e-2, (k, _rel(got[2], want[2]))
        assert _rel(got[0], want[0]) < 1e-2, (k, _rel(got[0], want[0]))


@gpu
def test_gpu_short_windows_keep_the_references(modeling, monkeypatch):
    """An adapter built with a row threshold (64 here; the served one is
    MIN_ROWS) calls what transformers resolved under it and nothing at or
    above it."""
    monkeypatch.setattr(mp, "MIN_ROWS", 64)
    mix, cfg = _mamba_module("cuda", torch.bfloat16, **LIGHTNING_DIMS)
    seen = []

    def spy(name, ref):
        def f(*a, **kw):
            seen.append(name)
            return ref(*a, **kw)
        return f

    monkeypatch.setattr(modeling, mp.CONV, deltanet_conv.make_adapter(
        _fla_conv(), spy(mp.CONV, deltanet_conv.reference(modeling)), mp.MIN_ROWS))
    monkeypatch.setattr(modeling, mp.SCAN, mp.make_scan_adapter(
        _fla_chunk(), spy(mp.SCAN, mp.scan_reference(modeling)), mp.MIN_ROWS))
    with torch.inference_mode():
        mix(_hidden(mp.MIN_ROWS - 1, cfg.hidden_size, 4))
        assert seen == [mp.CONV, mp.SCAN]
        seen.clear()
        mix(_hidden(mp.MIN_ROWS, cfg.hidden_size, 4))
        assert seen == []


def _fla_conv():
    from fla.modules.conv import causal_conv1d

    return causal_conv1d


def _fla_chunk():
    from fla.ops.simple_gla import chunk_simple_gla

    return chunk_simple_gla
