"""serving/experts_mlx — the mlx runtime's MoE layer over expert records —
and metal/router on toys. Every test dispatches a Metal kernel, so the module
skips without Metal; numpy-only toy records (codec/radix.pack_array, the
research encoder). The real-model gates are bench/moe_agreement_mlx.py and
bench/moe_grouped_switch_mlx.py; this file pins the claims a regression would
break:

  - the router's launch == its numpy reference (router.reference): ids in
    order and bf16 weights, ties to the lower id, with and without the
    renormalisation;
  - ExpertsMLX's fused path == its twin path bit for bit on every route:
    decode (T = 1), grouped (one plan and several slabs) and the transient
    (the records decoded whole on the device == the twin's bf16);
  - every route and the reference path within bf16 rounding of a float64
    experts call over the same bits;
  - MoEBlockMLX is its router's top-k into its experts, its read bytes k/E
    of the records';
  - the Qwen3.5 MoE's shared expert as the records' last slot (slot k + 1,
    weighted by bf16(sigmoid(gate))) and nemotron_h's relu2 records under
    fp32 router weights: fused == twin on every route, each within bf16
    rounding of a float64 call;
  - router.sigmoid_topk == its numpy reference (nemotron_h's selection: the
    biased choice, the unbiased weights, normalised and scaled), and the two
    blocks (MoEBlockMLX with a shared gate, SigmoidMoEBlockMLX) are their
    routers into their experts.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("every test here dispatches a Metal kernel; no Metal on this machine",
                allow_module_level=True)

import mlx.nn as nn  # noqa: E402

from drinkme.codec import radix  # noqa: E402
from drinkme.codec.experts import Record  # noqa: E402
from drinkme.metal import route, router  # noqa: E402
from drinkme.serving import experts_mlx as X  # noqa: E402

S, H, I, K = 9, 2048, 64, 3


def _bf16_of_f32(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _f32(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def _weights(shape, seed):
    rng = np.random.default_rng(seed)
    return _bf16_of_f32(rng.standard_normal(shape) * 0.02)


def _pack(bits):
    """[S, R, C] bits -> the record as iter_pack_dir yields a radix tensor."""
    s, r, c = bits.shape
    rpk = radix.pack_array(bits.reshape(s * r, c), compression_profile="sip", block_size=1024)
    assert not rpk.raw
    return {"rx_palette": rpk.palette, "rx_offsets": rpk.offsets.astype(np.uint32),
            "rx_data": rpk.data.astype(np.uint32), "R": s * r, "C": c, "codec": "radix", "profile": "sip",
            "widths": list(rpk.widths), "block_size": 1024, "layout": 0, "format_version": 1}


@pytest.fixture(scope="module")
def toy():
    gu_bits, dn_bits = _weights((S, 2 * I, H), 11), _weights((S, H, I), 12)
    recs = (Record("m.experts", "gate_up_proj", S, 2 * I, H), Record("m.experts", "down_proj", S, H, I))
    return {"gu_bits": gu_bits, "dn_bits": dn_bits, "recs": recs,
            "gu": _pack(gu_bits), "dn": _pack(dn_bits)}


def _experts(toy, path):
    return X.ExpertsMLX(toy["gu"], toy["dn"], *toy["recs"], top_k=K, model_type="qwen3_moe", path=path)


def _routes(T, seed):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(S, K, replace=False) for _ in range(T)]).astype(np.uint32)
    w = _bf16_of_f32(rng.dirichlet(np.ones(K), size=T).astype(np.float32))
    x = _bf16_of_f32(rng.standard_normal((T, H)).astype(np.float32))
    return ids, w, x


def _run(ex, ids, w, x):
    y = ex(mx.array(x).view(mx.bfloat16), mx.array(ids), mx.array(w).view(mx.bfloat16))
    mx.eval(y)
    return np.array(y.view(mx.uint16))


def _reference(toy, ids, w, x):
    gu, dn = _f32(toy["gu_bits"]).astype(np.float64), _f32(toy["dn_bits"]).astype(np.float64)
    xs = _f32(x).astype(np.float64)
    out = np.zeros((ids.shape[0], H))
    for t in range(ids.shape[0]):
        for s, e in enumerate(ids[t]):
            h = gu[e] @ xs[t]
            a = h[:I] / (1.0 + np.exp(-h[:I])) * h[I:]
            out[t] += float(_f32(w[t, s])) * (dn[e] @ a)
    return out


def _close(got16, ref):
    got = _f32(got16).astype(np.float64)
    assert np.max(np.abs(got - ref)) <= 2e-2 * np.max(np.abs(ref)) + 1e-6


# ------------------------------------------------------------- the router ----

@pytest.mark.parametrize("T, E, k, norm", [(1, 232, 8, True), (5, 128, 8, True), (64, 232, 8, False),
                                           (3, 600, 4, True)])
def test_the_router_launch_is_its_reference_ties_to_the_lower_id(T, E, k, norm):
    rng = np.random.default_rng(E + T)
    a = (rng.standard_normal((T, E)) * 3).astype(np.float32)
    a[:, 7] = a[:, 2]          # exact ties, the higher id first in memory order too
    a[:, E - 1] = a[:, 0]
    lg = mx.array(a).astype(mx.bfloat16)
    ids, w = router.topk(lg, k, norm)
    mx.eval(ids, w)
    rid, rw = router.reference(lg, k, norm)
    assert np.array_equal(np.array(ids), rid)
    assert np.array_equal(np.array(w.view(mx.uint16)), rw)
    p = np.array(lg.astype(mx.float32))
    for t in range(T):  # descending, and the lower id first among equals
        v = p[t, rid[t]]
        assert all(v[i] >= v[i + 1] for i in range(k - 1))
        for i in range(k - 1):
            if v[i] == v[i + 1]:
                assert rid[t, i] < rid[t, i + 1]


def test_the_router_refuses_what_one_launch_does_not_hold():
    with pytest.raises(ValueError):
        router.topk(mx.zeros((1, 8), dtype=mx.bfloat16), 9)
    with pytest.raises(ValueError):
        router.topk(mx.zeros((1, 8), dtype=mx.float32), 2)


# ------------------------------------------------------------ the experts ----

@pytest.mark.parametrize("T", [1, 2, 5, 40])
def test_fused_is_its_twin_on_the_decode_and_grouped_routes(toy, T):
    fused, twin = _experts(toy, "fused"), _experts(toy, "twin")
    assert fused.route(T) == (route.DECODE if T == 1 else route.LONG if X.long_on() else route.GROUPED)
    ids, w, x = _routes(T, T)
    a, b = _run(fused, ids, w, x), _run(twin, ids, w, x)
    assert np.array_equal(a, b)
    _close(a, _reference(toy, ids, w, x))


def test_the_wide_plan_and_the_transient_are_the_twins_too(toy, monkeypatch):
    """A prompt past one threadgroup plan's pairs takes the wide plan (the
    device sort), the same arrays; past the switch, the transient (the
    records decoded on the device == the twin's bf16, then the same
    gather_mm and combine)."""
    ids, w, x = _routes(12, 99)
    ref = _reference(toy, ids, w, x)
    monkeypatch.setattr(route, "EXPERTS_PLAN_MAX", 16)   # 36 pairs at k = 3: plan_wide
    fused, twin = _experts(toy, "fused"), _experts(toy, "twin")
    a, b = _run(fused, ids, w, x), _run(twin, ids, w, x)
    assert np.array_equal(a, b)
    _close(a, ref)
    monkeypatch.undo()
    monkeypatch.setenv(route.EXPERTS_SWITCH_ENV, "4")
    fused, twin = _experts(toy, "fused"), _experts(toy, "twin")
    assert fused.route(3) in (route.GROUPED, route.LONG) and fused.route(4) == route.TRANSIENT
    a, b = _run(fused, ids, w, x), _run(twin, ids, w, x)
    assert np.array_equal(a, b)
    _close(a, ref)
    monkeypatch.setenv(route.EXPERTS_GROUPED_ENV, "0")
    off = _experts(toy, "fused")
    assert off.route(2) == route.TRANSIENT and off.route(1) == route.DECODE
    assert np.array_equal(_run(off, ids, w, x), a)


def test_the_reference_path_is_the_transient_on_cpu_decoded_records(toy):
    ref_path = _experts(toy, "reference")
    for T in (1, 7):
        assert ref_path.route(T) == route.TRANSIENT
        ids, w, x = _routes(T, 50 + T)
        _close(_run(ref_path, ids, w, x), _reference(toy, ids, w, x))


def test_a_bad_switch_or_flag_is_refused():
    with pytest.raises(ValueError):
        X.transient_min("qwen3_moe", "1")
    with pytest.raises(ValueError):
        X.grouped_on("yes")
    assert X.transient_min("qwen3_moe", "") == route.EXPERTS_TRANSIENT_MIN["qwen3_moe"]
    assert X.transient_min("qwen3_moe", "", long=True) == route.EXPERTS_TRANSIENT_MIN_LONG["qwen3_moe"]
    assert X.transient_min("qwen3_moe", "300", long=True) == 300


def test_read_bytes_are_k_over_e_of_the_records(toy):
    fused, twin = _experts(toy, "fused"), _experts(toy, "twin")
    assert twin.read_bytes() == twin.resident_bytes() * K // S
    assert fused.read_bytes() < fused.resident_bytes()
    assert twin.resident_bytes() == 2 * S * (2 * I * H + H * I)


# -------------------------------------------------------------- the block ----

def test_the_block_routes_its_rows_and_keeps_their_shape(toy):
    gate = nn.Linear(H, S, bias=False)
    gate.weight = mx.array(_weights((S, H), 5)).view(mx.bfloat16)
    ex = _experts(toy, "fused")
    blk = X.MoEBlockMLX(gate, ex, K, True)
    _, _, x = _routes(6, 7)
    xb = mx.array(x).view(mx.bfloat16).reshape(1, 6, H)
    y = blk(xb)
    assert y.shape == (1, 6, H)
    ids, w = router.topk(gate(xb.reshape(6, H)), K, True)
    want = ex(xb.reshape(6, H), ids, w)
    mx.eval(y, want)
    assert np.array_equal(np.array(y.reshape(6, H).view(mx.uint16)), np.array(want.view(mx.uint16)))


def test_the_families_and_layouts_it_refuses_by_name(toy):
    with pytest.raises(ValueError, match="does not serve"):
        X.refuse_unsupported("qwen3_next", {})
    with pytest.raises(ValueError, match="does not serve"):
        X.refuse_unsupported("qwen4_exp", {})
    with pytest.raises(ValueError, match="does not serve"):
        X.refuse_unsupported("qwen4_moe", {})
    shared = {"r": Record("m.experts", "gate_up_proj", S, 2 * I, H, shared="m.shared_expert")}
    with pytest.raises(ValueError, match="shared expert"):
        X.refuse_unsupported("qwen3_moe", shared)
    with pytest.raises(ValueError, match="shared expert"):
        X.refuse_unsupported("nemotron_h", shared)
    X.refuse_unsupported("qwen3_5_moe", shared)       # its block's own shared expert
    X.refuse_unsupported("qwen3_5_moe_text", shared)
    X.refuse_unsupported("nemotron_h", {})
    assert X.block_path("model.layers.3.mlp.experts") == "model.layers.3.mlp"
    with pytest.raises(ValueError):
        X.block_path("model.layers.3.mlp")


# ------------------------------------------- the shared slot and relu2 ----

E35 = S - 1      # the shared toy's routed experts: the last slot is the shared expert


@pytest.fixture(scope="module")
def shared_toy():
    gu_bits, dn_bits = _weights((S, 2 * I, H), 21), _weights((S, H, I), 22)
    recs = (Record("m.experts", "gate_up_proj", E35, 2 * I, H, shared="m.shared_expert"),
            Record("m.experts", "down_proj", E35, H, I, shared="m.shared_expert"))
    return {"gu_bits": gu_bits, "dn_bits": dn_bits, "recs": recs, "gu": _pack(gu_bits), "dn": _pack(dn_bits)}


@pytest.fixture(scope="module")
def relu2_toy():
    up_bits, dn_bits = _weights((S, I, H), 31), _weights((S, H, I), 32)
    recs = (Record("m.experts", "up_proj", S, I, H), Record("m.experts", "down_proj", S, H, I))
    return {"gu_bits": up_bits, "dn_bits": dn_bits, "recs": recs, "gu": _pack(up_bits), "dn": _pack(dn_bits)}


def _reference_full(t, ids, w, x, sgate=None, act="silu"):
    """A float64 experts call over the toy's bits: w bf16 bits or fp32
    weights; sgate bf16 bits [T] weighting the last slot by sigmoid."""
    gu, dn = _f32(t["gu_bits"]).astype(np.float64), _f32(t["dn_bits"]).astype(np.float64)
    xs = _f32(x).astype(np.float64)
    wv = w.astype(np.float64) if w.dtype == np.float32 else _f32(w).astype(np.float64)
    out = np.zeros((ids.shape[0], H))
    for t_ in range(ids.shape[0]):
        slots = [(int(e), wv[t_, s]) for s, e in enumerate(ids[t_])]
        if sgate is not None:
            slots.append((S - 1, 1.0 / (1.0 + np.exp(-float(_f32(sgate[t_]))))))
        for e, ws in slots:
            h = gu[e] @ xs[t_]
            a = h[:I] / (1.0 + np.exp(-h[:I])) * h[I:] if act == "silu" else np.maximum(h, 0.0) ** 2
            out[t_] += ws * (dn[e] @ a)
    return out


def _run_g(ex, ids, w, x, g=None):
    wa = mx.array(w) if w.dtype == np.float32 else mx.array(w).view(mx.bfloat16)
    ga = mx.array(g).view(mx.bfloat16) if g is not None else None
    y = ex(mx.array(x).view(mx.bfloat16), mx.array(ids), wa, ga)
    mx.eval(y)
    return np.array(y.view(mx.uint16))


@pytest.mark.parametrize("T", [1, 2, 5, 40])
def test_the_shared_slot_rides_every_route_fused_equal_to_twin(shared_toy, T, monkeypatch):
    """The Qwen3.5 MoE's shared expert as the records' last slot: decode,
    grouped and (past a lowered switch) the transient, fused == twin bit for
    bit, within bf16 rounding of a float64 call that weighs the last slot by
    sigmoid of the gate's logit; a call without the gate is refused."""
    ids, w, x = (a for a in _routes_e(T, T + 100, E35))
    g = _bf16_of_f32(np.random.default_rng(T).standard_normal(T).astype(np.float32))
    ref = _reference_full(shared_toy, ids, w, x, g)
    for switch in ("", "2"):
        monkeypatch.setenv(route.EXPERTS_SWITCH_ENV, switch) if switch else monkeypatch.delenv(
            route.EXPERTS_SWITCH_ENV, raising=False)
        mk = lambda path: X.ExpertsMLX(shared_toy["gu"], shared_toy["dn"], *shared_toy["recs"], top_k=K,
                                       model_type="qwen3_5_moe", path=path)
        fused, twin = mk("fused"), mk("twin")
        assert fused.shared == 1 and fused.slots == S
        a, b = _run_g(fused, ids, w, x, g), _run_g(twin, ids, w, x, g)
        assert np.array_equal(a, b)
        _close(a, ref)
    _close(_run_g(mk("reference"), ids, w, x, g), ref)
    with pytest.raises(ValueError, match="shared"):
        _run_g(fused, ids, w, x)
    assert twin.read_bytes() == twin.resident_bytes() * (K + 1) // S


def _routes_e(T, seed, E):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32)
    w = _bf16_of_f32(rng.dirichlet(np.ones(K), size=T).astype(np.float32))
    x = _bf16_of_f32(rng.standard_normal((T, H)).astype(np.float32))
    return ids, w, x


@pytest.mark.parametrize("T", [1, 2, 5, 40])
def test_relu2_records_under_fp32_weights_fused_equal_to_twin(relu2_toy, T, monkeypatch):
    """nemotron_h's non-gated records (relu2 over the up rows) with the
    sigmoid router's fp32 weights (each slot's y * w kept fp32): every route
    fused == twin bit for bit and within bf16 rounding of a float64 call;
    the reference path too. bf16 weights take the same launches."""
    ids, _, x = _routes_e(T, T + 200, S)
    w32 = (np.random.default_rng(T).dirichlet(np.ones(K), size=T) * 2.5).astype(np.float32)
    ref = _reference_full(relu2_toy, ids, w32, x, act="relu2")
    for switch in ("", "2"):
        monkeypatch.setenv(route.EXPERTS_SWITCH_ENV, switch) if switch else monkeypatch.delenv(
            route.EXPERTS_SWITCH_ENV, raising=False)
        mk = lambda path: X.ExpertsMLX(relu2_toy["gu"], relu2_toy["dn"], *relu2_toy["recs"], top_k=K,
                                       model_type="nemotron_h", path=path)
        fused, twin = mk("fused"), mk("twin")
        assert fused.act == "relu2" and fused.I == I and fused.shared == 0
        a, b = _run_g(fused, ids, w32, x), _run_g(twin, ids, w32, x)
        assert np.array_equal(a, b)
        _close(a, ref)
    _close(_run_g(mk("reference"), ids, w32, x), ref)


def test_fp32_weights_keep_each_product_fp32_where_bf16_weights_round_it(relu2_toy):
    """The combine in the weights' dtype (experts_radix.ex_wprod): fp32
    weights equal to bf16-representable values give the bf16 weights' sum
    up to each product's rounding, and the kernels' combine == combine_ops
    for both dtypes."""
    from drinkme.metal import experts_radix

    rng = np.random.default_rng(7)
    T = 6
    y = _bf16_of_f32(rng.standard_normal((T * K, H)).astype(np.float32))
    w16 = _bf16_of_f32(rng.dirichlet(np.ones(K), size=T).astype(np.float32))
    w32 = _f32(w16).astype(np.float32) * np.float32(1.0 + 2 ** -12)   # not bf16-representable
    ya = mx.array(y).view(mx.bfloat16)
    for w in (mx.array(w16).view(mx.bfloat16), mx.array(w32)):
        a, b = experts_radix.combine(ya, w), X.combine_ops(ya, w)
        mx.eval(a, b)
        assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16)))
    with pytest.raises(ValueError, match="bf16 router weights"):
        experts_radix.combine(ya, mx.array(w32), mx.zeros((T,), dtype=mx.bfloat16))


@pytest.mark.parametrize("T, E, k, norm", [(1, 128, 6, True), (5, 128, 6, True), (64, 232, 8, False),
                                           (3, 600, 4, True)])
def test_the_sigmoid_router_launch_is_its_reference(T, E, k, norm):
    """router.sigmoid_topk == router.sigmoid_reference: the k best of
    sigmoid(logit) + the fp32 bias, descending, the lower id at an exact
    tie; the unbiased scores normalised (+ 1e-20) and scaled, fp32."""
    rng = np.random.default_rng(E + T)
    lg = (rng.standard_normal((T, E)) * 2).astype(np.float32)
    lg[:, 9] = lg[:, 4]          # exact ties
    lg[:, E - 1] = lg[:, 0]
    bias = (40.64 + rng.random(E) * 0.07).astype(np.float32)
    bias[9] = bias[4]
    bias[E - 1] = bias[0]
    ids, w = router.sigmoid_topk(mx.array(lg), mx.array(bias), k, norm, 2.5)
    mx.eval(ids, w)
    rid, rw = router.sigmoid_reference(lg, bias, k, norm, 2.5)
    assert np.array_equal(np.array(ids), rid)
    np.testing.assert_allclose(np.array(w), rw, rtol=2e-6, atol=0)
    ch = 1.0 / (1.0 + np.exp(-lg.astype(np.float64))) + bias
    for t in range(T):
        v = ch[t, rid[t]]
        assert all(v[i] >= v[i + 1] for i in range(k - 1))
    with pytest.raises(ValueError):
        router.sigmoid_topk(mx.array(lg).astype(mx.bfloat16), mx.array(bias), k, norm, 2.5)


def test_the_shared_gated_block_is_its_router_into_its_experts(shared_toy):
    gate = nn.Linear(H, E35, bias=False)
    gate.weight = mx.array(_weights((E35, H), 5)).view(mx.bfloat16)
    sgate = nn.Linear(H, 1, bias=False)
    sgate.weight = mx.array(_weights((1, H), 6)).view(mx.bfloat16)
    ex = X.ExpertsMLX(shared_toy["gu"], shared_toy["dn"], *shared_toy["recs"], top_k=K, model_type="qwen3_5_moe",
                      path="fused")
    blk = X.MoEBlockMLX(gate, ex, K, True, X.FAMILIES["qwen3_5_moe"].shared, shared_gate=sgate)
    _, _, x = _routes(6, 8)
    xb = mx.array(x).view(mx.bfloat16).reshape(1, 6, H)
    y = blk(xb)
    ids, w = router.topk(gate(xb.reshape(6, H)), K, True)
    want = ex(xb.reshape(6, H), ids, w, sgate(xb.reshape(6, H)).reshape(-1))
    mx.eval(y, want)
    assert np.array_equal(np.array(y.reshape(6, H).view(mx.uint16)), np.array(want.view(mx.uint16)))
    with pytest.raises(ValueError, match="shared gate"):
        X.MoEBlockMLX(gate, ex, K, True, X.FAMILIES["qwen3_5_moe"].shared)


def test_the_sigmoid_block_is_its_router_into_its_experts_plus_its_shared_mlp(relu2_toy):
    """SigmoidMoEBlockMLX: fp32 logits over fp32 copies, sigmoid_topk with
    the gate's bias, the experts over the fp32 weights, plus the shared MLP
    on the block's input."""
    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.array(_weights((S, H), 9)).view(mx.bfloat16)
            self.e_score_correction_bias = mx.array((40.6 + np.arange(S) * 1e-3).astype(np.float32))

    gate = Gate()
    shared = nn.Linear(H, H, bias=False)
    shared.weight = mx.array(_weights((H, H), 10)).view(mx.bfloat16)
    ex = X.ExpertsMLX(relu2_toy["gu"], relu2_toy["dn"], *relu2_toy["recs"], top_k=K, model_type="nemotron_h",
                      path="fused")
    blk = X.SigmoidMoEBlockMLX(gate, ex, K, True, 2.5, shared_mlp=shared)
    _, _, x = _routes(4, 11)
    xf = mx.array(x).view(mx.bfloat16)
    y = blk(xf.reshape(1, 4, H))
    logits = xf.astype(mx.float32) @ gate.weight.astype(mx.float32).T
    ids, w = router.sigmoid_topk(logits, gate.e_score_correction_bias, K, True, 2.5)
    want = ex(xf, ids, w) + shared(xf)
    mx.eval(y, want)
    assert w.dtype == mx.float32
    assert np.array_equal(np.array(y.reshape(4, H).view(mx.uint16)), np.array(want.view(mx.uint16)))
