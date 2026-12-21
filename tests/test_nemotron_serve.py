"""Serving Nemotron 3.5 (nemotron_h): its sigmoid router and its non-gated
experts on every route (codec/swap_experts.py, serving/moe_router.py), the
Mamba2 route's boot line (serving/mamba.py).

  CPU lane   the stable sigmoid router against transformers'
             NemotronHTopkRouter (tie-free inputs: the same logits, the
             same k experts with the same weights, in descending order of
             the biased score; an exact tie: the lower expert id), with and
             without groups; route() binds it and the fused softmax router
             never does; the non-gated stock experts route over the
             module's own parameters; the twin arm's non-gated experts;
             the stock experts route named alike on every arm; the boot
             lines; and, under the Triton interpreter (a subprocess), the
             non-gated decode route over radix records against its twin
             (bitwise), the prefill and CPU routes against transformers'
             forward (bitwise), a T > 1 call's tokens against T = 1 calls
             (bitwise).
  GPU lane   tests/moe_toys_nemotron.py's Lightning toy packed and loaded by
             the compressed loader on the device (and a toy at Lightning's
             own expert widths, I 1856 under H 2688): the decode route
             bitwise its twin at the same launches and per token, the
             prefill route bitwise the stock module; the model's logits
             with the transient route forced bitwise the streamed stock
             arm's, and on the decode route judged by agreement against it
             (top-1 and KL against a BF16 floor), never bitwise; the stock
             experts route; the twin arm at the served rows bitwise the
             compressed arm over greedy decode steps through the Mamba and
             attention caches.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import drinkme  # noqa: E402
from drinkme.codec import swap_experts  # noqa: E402
from drinkme.serving import moe_router  # noqa: E402
from tests.moe_toys_nemotron import LIGHTNING, write_lightning_toy  # noqa: E402

gpu_gate = pytest.mark.skipif(not torch.cuda.is_available(), reason="the GPU lane (docs/testing.md)")

REPO = "toy/lightning"
COMMIT = "b" * 40
PARAMS = ("up_proj", "down_proj")
MOE_L = [L for L, k in enumerate(LIGHTNING["LAYERS"]) if k == "moe"]


def _config(E=16, H=64, k=4, groups=1, topk_group=1, norm=True, I=32):
    from transformers import NemotronHConfig

    cfg = NemotronHConfig(hidden_size=H, n_routed_experts=E, num_experts_per_tok=k, n_group=groups,
                          topk_group=topk_group, norm_topk_prob=norm, routed_scaling_factor=2.5,
                          moe_intermediate_size=I, mlp_hidden_act="relu2", num_hidden_layers=1,
                          layers_block_type=["moe"], vocab_size=8)
    cfg._experts_implementation = "grouped_mm"
    return cfg


def _router(seed=0, **kw):
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHTopkRouter

    cfg = _config(**kw)
    r = NemotronHTopkRouter(cfg).to(torch.bfloat16)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        r.weight.copy_(torch.randn(r.num_experts, r.hidden_dim, generator=g) * 0.1)
    # the F32 bias drinkme loads (serving/checkpoint.fp32_strict), an offset
    # and a spread like Lightning's
    r.e_score_correction_bias = 40.64 + 0.07 * torch.rand(r.num_experts, generator=g)
    return r, g


# ------------------------------------------------------------ the router ---


@pytest.mark.parametrize("groups,topk_group,norm", [(1, 1, True), (1, 1, False), (4, 2, True)])
def test_the_sigmoid_router_is_transformers_own_on_tie_free_inputs(groups, topk_group, norm):
    """The same logits bit for bit, the same k experts with the same
    weights (transformers' slot order is torch.topk(sorted=False)'s, so
    the comparison is per expert id), the ids in descending order of the
    biased score; fp32 weights summing to routed_scaling_factor when
    normalized."""
    r, g = _router(groups=groups, topk_group=topk_group, norm=norm)
    x = torch.randn(64, r.hidden_dim, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        logits, w, ids = r(x)
        got_logits, got_w, got_ids = moe_router.stable_sigmoid_forward(r, x)
    assert torch.equal(got_logits, logits)
    assert got_w.dtype == torch.float32 and got_ids.dtype == torch.int64 and got_ids.is_contiguous()
    order, got_order = ids.sort(-1)[1], got_ids.sort(-1)[1]
    assert torch.equal(ids.gather(1, order), got_ids.gather(1, got_order))
    assert torch.allclose(w.gather(1, order), got_w.gather(1, got_order), rtol=1e-6, atol=0)
    choice = (logits.sigmoid() + r.e_score_correction_bias).gather(1, got_ids)
    assert bool((choice[:, :-1] >= choice[:, 1:]).all())
    if norm:
        assert torch.allclose(got_w.sum(-1), torch.full((64,), 2.5), atol=1e-5)


def test_the_sigmoid_router_takes_the_lower_expert_id_at_an_exact_tie():
    """Equal logits and an equal bias: every expert ties, and the k picked
    are the k lowest ids, in order, every run."""
    r, g = _router(E=8, k=3)
    with torch.no_grad():
        r.weight.zero_()
    r.e_score_correction_bias = torch.full((8,), 40.5)
    x = torch.randn(4, r.hidden_dim, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        _, w, ids = moe_router.stable_sigmoid_forward(r, x)
    assert ids.tolist() == [[0, 1, 2]] * 4
    assert torch.allclose(w, torch.full((4, 3), 2.5 / 3))


def _skeleton(snap):
    from transformers import AutoConfig

    from drinkme.arms import skeleton

    return skeleton(AutoConfig.from_pretrained(snap), vision=True)


@pytest.fixture(scope="module")
def lightning(tmp_path_factory):
    """(snapshot, pack dir, {fused parameter: bits}) for the Lightning toy,
    three shards as Lightning ships its experts."""
    from tests.test_nemotron_pack import _pack, _snapshot

    root = str(tmp_path_factory.mktemp("nemo-serve"))
    snap = _snapshot(root, REPO)
    fused = write_lightning_toy(snap, sharded=True)
    return snap, _pack(REPO, snap, os.path.join(root, "pack")), fused


def test_route_binds_the_sigmoid_router_and_the_moe_fusion_its_gemv_forward(lightning):
    """moe_router.route binds stable_sigmoid_forward on every
    NemotronHTopkRouter of a nemotron_h tree; serving/fusion.py's moe
    fusion binds the sigmoid router's GEMV forward (never the softmax top-k
    kernel's), and unbinding puts the stable forward back. The moe and
    mamba fusions are on by default on gfx1151, where Lightning's parity
    gate passed with both."""
    from drinkme.serving import fusion

    assert "gfx1151" in fusion.DEFAULTS["moe"] and "gfx1151" in fusion.DEFAULTS["mamba"]
    snap, *_ = lightning
    model = _skeleton(snap)
    gates = [model.model.layers[L].mixer.gate for L in MOE_L]
    assert moe_router.route(model) == (len(MOE_L), "NemotronHTopkRouter")
    assert moe_router.route(model) == (len(MOE_L), "NemotronHTopkRouter")  # idempotent
    assert all(g.forward.__func__ is moe_router.stable_sigmoid_forward for g in gates)
    assert fusion._route_moe(model) == len(MOE_L)  # no fusable experts: the routers only
    assert all(g.forward.__func__ is fusion.fused_sigmoid_router_forward for g in gates)
    fusion._unroute_moe(model)
    assert all(g.forward.__func__ is moe_router.stable_sigmoid_forward for g in gates)


def test_the_fused_sigmoid_router_on_cpu_tensors_is_the_stable_forward():
    from drinkme.serving import fusion

    r, g = _router()
    x = torch.randn(3, r.hidden_dim, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        want = moe_router.stable_sigmoid_forward(r, x)
        got = fusion.fused_sigmoid_router_forward(r, x)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


ROUTER_SCRIPT = r'''
import torch
from tests.test_nemotron_serve import _router
from drinkme.codec import radix_ops
from drinkme.codec.swap import NarrowLinear
from drinkme.serving import moe_router

# the GEMV logits (bf16 weight, fp32 input and sums) against transformers'
# fp32 F.linear, and the selection off them, at 1..8 rows (H 2688, as Lightning)
for E, H, k, T in ((128, 2688, 6, 1), (128, 2688, 6, 8), (16, 64, 4, 3)):
    r, g = _router(E=E, H=H, k=k)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        want_logits, want_w, want_ids = moe_router.stable_sigmoid_forward(r, x)
        logits = radix_ops.gemv_narrow(r.weight, x.float(), None, NarrowLinear.BLOCK, NarrowLinear.NUM_WARPS)
        w, ids = moe_router.sigmoid_select(r, logits)
    rel = ((logits - want_logits).abs().max() / want_logits.abs().max()).item()
    print("CASE", E, T, logits.dtype == torch.float32, rel < 1e-5, torch.equal(ids, want_ids),
          torch.allclose(w, want_w, rtol=1e-5, atol=0))
'''


def test_the_sigmoid_routers_gemv_logits_under_the_interpreter():
    """The moe fusion's sigmoid router (fusion.fused_sigmoid_router_forward)
    computes its logits with the narrow GEMV over the bf16 weight from an
    fp32 input: under the Triton interpreter they are transformers' fp32
    logits up to the sum's order, and select the same experts with the
    same weights on tie-free inputs."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", ROUTER_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=900, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 3 and all(c[2:] == ["True"] * 4 for c in cases), cases


# ----------------------------------------------- the experts, CPU lane ---


def _skeleton_experts(E=6, H=512, I=64, k=2):
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHExperts

    with torch.device("meta"):
        return NemotronHExperts(_config(E=E, H=H, k=k, I=I))


def _packs(E=6, H=512, I=64, seed=0):
    from drinkme.codec import radix_pack as rp
    from tests.fixtures import realistic_bf16_bits

    up = realistic_bf16_bits(E * I, H, seed=seed).astype(np.uint16)
    dn = realistic_bf16_bits(E * H, I, seed=seed + 1).astype(np.uint16)
    return {"up_proj": rp.pack_array_radix(up, "sip", encoder="numpy"),
            "down_proj": rp.pack_array_radix(dn, "sip", encoder="numpy")}, (up, dn)


def _bf(u, s):
    return torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16).view(*s)


def _cpu_experts(E=6, H=512, I=64, k=2, seed=0):
    """A real (CPU) NemotronHExperts over the realistic bits _packs encodes."""
    _, (up, dn) = _packs(E, H, I, seed)
    mod = _skeleton_experts(E, H, I, k).to_empty(device="cpu")
    for p, w in (("up_proj", _bf(up, (E, I, H))), ("down_proj", _bf(dn, (E, H, I)))):
        mod._parameters[p] = torch.nn.Parameter(w, requires_grad=False)
    return mod


def _inputs(E, H, k, T, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(device)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(device)
    # the sigmoid router's weights: fp32, summing to routed_scaling_factor
    w = (torch.softmax(torch.randn(T, k, generator=g), -1) * 2.5).to(device)
    return x, idx, w


def test_make_experts_builds_non_gated_records_on_any_device_it_is_asked_for():
    """The loader's constructor takes a non-gated module's up / down records
    (its accelerator routes are this build's): R_gu is I, the up record's
    launch keyed by the per-expert [I, H]."""
    from drinkme.codec.radix_schedule import shape_class
    from drinkme.codec.swap import make_experts

    packs, _ = _packs()
    ce = make_experts(_skeleton_experts(), packs, "cpu")
    assert ce.params == PARAMS and not ce.has_gate and (ce.R_gu, ce.H, ce.R_dn, ce.I) == (64, 512, 512, 64)
    assert ce.up_proj["rx_launch"]["shape_class"] == shape_class(64, 512)
    assert ce.tensor_codecs == {"up_proj": "radix", "down_proj": "radix"}
    assert not ce.fusable()  # the fused experts kernels are SiLU-gate-only


def test_the_stock_experts_route_reads_a_non_gated_modules_own_parameters():
    """make_experts_stock over a non-gated module: its own up / down
    parameters (views), at the box's expert twin rows, labelled "stock";
    its CPU route bitwise the module's own forward."""
    from drinkme.codec.radix_schedule import select_twin_expert

    E, H, I, k = 6, 512, 64, 2
    ref, mod = _cpu_experts(E, H, I, k), _cpu_experts(E, H, I, k)
    ptrs = {p: mod._parameters[p].data_ptr() for p in PARAMS}
    se = swap_experts.make_experts_stock(mod, "cpu")
    assert se.params == PARAMS and se.tensor_codecs == {p: "stock" for p in PARAMS}
    assert {p: getattr(se, p)["weight"].data_ptr() for p in PARAMS} == ptrs
    assert se.up_proj["rx_launch"] == select_twin_expert(I, H, 1024, (3, 8)).as_dict()
    assert se.down_proj["rx_launch"] == select_twin_expert(H, I, 1024, (3, 8)).as_dict()
    x, idx, w = _inputs(E, H, k, 3, seed=5)
    with torch.no_grad():
        assert torch.equal(se(x, idx, w), ref(x, idx, w))


def test_the_twin_arm_twins_non_gated_records(lightning):
    """arms.twin_experts over the streamed stock tree: each non-gated
    experts module the plan names becomes the twin of its records (up /
    down, raw reads, codec "twin"), its CPU route bitwise the stock
    module's forward."""
    from tests.test_nemotron_pack import _stock

    from drinkme import arms

    snap, *_ = lightning
    stock, twin = _stock(REPO, snap), _stock(REPO, snap)
    plan = {f"model.layers.{L}.mixer.experts.{p}": {"widths": [3, 8]} for L in MOE_L for p in PARAMS}
    assert arms.twin_experts(twin, plan, device="cpu") == len(MOE_L)
    for L in MOE_L:
        te, se = twin.model.layers[L].mixer.experts, stock.model.layers[L].mixer.experts
        assert isinstance(te, swap_experts.CompressedExperts) and te.params == PARAMS
        assert te.tensor_codecs == {p: "twin" for p in PARAMS}
        x, idx, w = _inputs(te.num_experts, te.H, LIGHTNING["K"], 5, seed=L)
        with torch.no_grad():
            assert torch.equal(te(x, idx, w), se(x, idx, w)), L


def test_the_stock_experts_route_is_gemv_on_every_arm_of_a_nemotron_tree(lightning, monkeypatch):
    """Under the "gemv" stock experts route (gfx1151's) a nemotron_h tree's
    experts take the twin's row-group GEMV like a gated family's, and the
    routing record says "gemv" on the stock tree and on the compressed one
    alike."""
    from tests.test_nemotron_pack import _compressed

    from drinkme.codec.swap import STOCK_EXPERTS_ENV
    from drinkme.serving.kernel_route import _install_stock_experts

    snap, pack_dir, _ = lightning
    monkeypatch.setenv(STOCK_EXPERTS_ENV, "gemv")
    stock, comp = _skeleton(snap), _compressed(REPO, snap, pack_dir)
    assert {_install_stock_experts(m, "cuda") for m in (stock, comp)} == {"gemv"}


def test_the_boot_lines_name_the_experts_and_the_mamba_routes(lightning, capsys):
    """The experts' boot line names the non-gated layout and its records;
    route_kernels prints the Mamba2 mixers' route (serving/mamba.py) and
    the stable sigmoid router."""
    from tests.test_nemotron_pack import _compressed

    from drinkme.serving import mamba
    from drinkme.serving.kernel_route import route_kernels

    snap, pack_dir, _ = lightning
    comp = _compressed(REPO, snap, pack_dir)
    lines = swap_experts.describe_routes(comp, "cpu")
    E, I, H = LIGHTNING["E"], LIGHTNING["I"], LIGHTNING["H"]
    assert lines == [f"[drinkme] experts: {len(MOE_L)} x CompressedExperts over NemotronHExperts (E {E}; "
                     f"up {I}x{H} radix, down {H}x{I} radix): cpu — the records decoded once, transformers' "
                     "own forward"]
    capsys.readouterr()
    rec = route_kernels(comp, "cpu")
    out = capsys.readouterr().out
    assert rec["moe_router"] == "stable" and "fused" not in rec and rec["mamba_prefill"] == "torch"
    assert f"[drinkme] moe router: {len(MOE_L)} x NemotronHTopkRouter" in out
    n = sum(1 for k in LIGHTNING["LAYERS"] if k == "mamba")
    assert f"[drinkme] mamba: {n} x NemotronHMamba2Mixer, dt limit (0.0, inf): transformers' forward" in out
    assert "[drinkme] mamba prefill: transformers' causal_conv1d_fn + mamba2_chunk_scan on every arm" in out
    assert len(mamba.mixers(comp)) == n and mamba.describe(torch.nn.Linear(2, 2)) is None


def test_a_tree_with_mamba_mixers_decodes_serially_under_every_proposer(lightning):
    """The speculative verify rewinds DeltaNet state only (serving/mtp.py,
    _restore_rows), so no proposer speculates over a nemotron_h tree:
    maybe_speculate serves it serially and says why; a tree without Mamba
    mixers still gets its Speculator."""
    from drinkme.serving import mtp
    from drinkme.serving.engine import SampleParams
    from drinkme.serving.spec_env import SpecPlan

    snap, *_ = lightning
    model = _skeleton(snap)
    n = sum(1 for k in LIGHTNING["LAYERS"] if k == "mamba")
    assert mtp.no_rewind(model) == (f"this model's {n} NemotronHMamba2Mixer layers have no verify rewind "
                                    "(the verify captures DeltaNet state only)")
    plan = SpecPlan("ngram", 4, 4, 4, 2)
    params = SampleParams(temperature=0.0, max_tokens=8)
    assert mtp.maybe_speculate(None, model, params, plan=plan) is None
    dense = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert mtp.no_rewind(dense) is None
    assert mtp.maybe_speculate(None, dense, params, plan=plan) is not None


INTERP_SCRIPT = r'''
import torch
from tests.test_nemotron_serve import _bf, _inputs, _packs, _skeleton_experts
from drinkme.codec.swap import make_experts
from drinkme.codec.swap_experts import make_experts_twin

E, H, I, k = 6, 512, 64, 2
packs, (up, dn) = _packs(E, H, I)
comp = make_experts(_skeleton_experts(E, H, I, k), packs, "cpu")
W = {"up_proj": _bf(up, (E, I, H)), "down_proj": _bf(dn, (E, H, I))}
twin = make_experts_twin(_skeleton_experts(E, H, I, k), W, comp.up_proj["widths"],
                         {p: getattr(comp, p)["rx_launch"] for p in W}, "cpu")
stock = _skeleton_experts(E, H, I, k).to_empty(device="cpu")
for p, w in W.items():
    stock._parameters[p] = torch.nn.Parameter(w.clone(), requires_grad=False)
eq = lambda a, b: a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
for T in (1, 3):
    x, idx, w = _inputs(E, H, k, T, seed=3 + T)
    with torch.no_grad():
        ref = stock(x, idx, w)
        dec = comp._forward(x, idx, w, "decode")
        print("CASE twin", T, eq(dec, twin._forward(x, idx, w, "decode")))
        print("CASE prefill", T, eq(comp._forward(x, idx, w, "prefill"), ref))
        print("CASE cpu", T, eq(comp._forward(x, idx, w, "cpu"), ref))
        print("CASE twin-prefill", T, eq(twin._forward(x, idx, w, "prefill"), ref))
        rel = float((dec.float() - ref.float()).abs().max() / ref.float().abs().max())
        print("CASE near", T, rel < 2e-2, rel)
        if T > 1:
            one = torch.cat([comp._forward(x[t:t + 1], idx[t:t + 1], w[t:t + 1], "decode") for t in range(T)])
            print("CASE per-token", T, eq(dec, one))
'''


def test_the_non_gated_routes_under_the_interpreter():
    """The non-gated decode route's kernels on the CPU (TRITON_INTERPRET=1):
    bitwise its twin at the same launches, each token of a T = 3 call
    bitwise its T = 1 call, near transformers' forward (the GEMVs'
    summation order is the only difference: act_fn sits where a gated
    module's _apply_gate does); the prefill and CPU routes, and the twin's
    prefill, bitwise transformers' forward over the same bytes."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    env.pop(swap_experts.PREFILL_MIN_ENV, None)
    r = subprocess.run([sys.executable, "-c", INTERP_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=1200, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 2 * 5 + 1, r.stdout
    failed = [c for c in cases if c[2] != "True"]
    assert not failed, failed


# ------------------------------------------------------------- GPU lane ---

IDS = torch.tensor([[(7 * i + 3) % 64 for i in range(40)]])


def _pair(model, L):
    return model.model.layers[L].mixer.experts


def _gpu_compressed(snap, pack_dir):
    from tests.test_nemotron_pack import _offline

    from drinkme.serving.engines import build_compressed_model

    with _offline(snap):
        model, *_ = build_compressed_model(REPO, COMMIT, pack_dir, device="cuda", snap=snap)
    return model


def _gpu_stock(snap):
    from tests.test_nemotron_pack import _offline

    from drinkme import arms

    with _offline(snap):
        return arms.load_stock_streaming(REPO, COMMIT, device="cuda", snap=snap)


@pytest.fixture(scope="module", params=["toy", "real-expert-width"])
def gpu_trees(request, tmp_path_factory):
    """(name, compressed tree, stock tree, snapshot, pack dir) on the
    device, both routed as serve routes them, the stock tree's experts on
    transformers' own forward (the reference these tests hold the routes
    to; the gemv stock route has its own test): the Lightning toy, and a
    toy at Lightning's expert widths (up [1856, 2688], down [2688, 1856]
    per expert)."""
    if not torch.cuda.is_available():
        pytest.skip("the GPU lane (docs/testing.md)")
    from tests.test_nemotron_pack import _pack, _snapshot

    from drinkme.codec.swap import STOCK_EXPERTS_ENV
    from drinkme.serving.kernel_route import route_kernels

    shape = {} if request.param == "toy" else dict(H=2688, I=1856, E=8, K=2)
    root = str(tmp_path_factory.mktemp(f"nemo-gpu-{request.param}"))
    snap = _snapshot(root, REPO)
    write_lightning_toy(snap, sharded=True, **shape)
    pack_dir = _pack(REPO, snap, os.path.join(root, "pack"))
    comp, stock = _gpu_compressed(snap, pack_dir), _gpu_stock(snap)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(STOCK_EXPERTS_ENV, "transformers")
        for m in (comp, stock):
            route_kernels(m, "cuda")
    yield request.param, comp, stock, snap, pack_dir
    del comp, stock
    torch.cuda.empty_cache()


def _twin_of(ce, se):
    """The raw twin of `ce` at its launches, routed as ce is (its grouped
    and fused flags: codec/swap_experts.py's routes by T)."""
    with torch.device("meta"):
        sk = type(se)(se.config)
    twin = swap_experts.make_experts_twin(sk, {p: getattr(se, p) for p in PARAMS}, ce.up_proj["widths"],
                                          {p: getattr(ce, p)["rx_launch"] for p in PARAMS}, "cuda")
    twin.grouped, twin.fused = ce.grouped, ce.fused
    return twin


@gpu_gate
def test_gpu_the_fused_sigmoid_router_selects_as_the_stable_forward():
    """On the device at Lightning's router shape ([128, 2688], k 6) and 1..8
    rows: the moe fusion's GEMV logits within fp32 summation-order noise of
    transformers' fp32 F.linear, the same experts on tie-free inputs and
    the same weights; past MC_MAX rows the stable forward itself."""
    from drinkme.serving import fusion

    r, g = _router(E=128, H=2688, k=6)
    r = r.cuda()
    r.e_score_correction_bias = r.e_score_correction_bias.cuda()
    for T in (1, 2, 8, 9):
        x = torch.randn(T, 2688, generator=g).to(torch.bfloat16).cuda()
        with torch.no_grad():
            want_logits, want_w, want_ids = moe_router.stable_sigmoid_forward(r, x)
            logits, w, ids = fusion.fused_sigmoid_router_forward(r, x)
        assert logits.dtype == torch.float32
        assert ((logits - want_logits).abs().max() / want_logits.abs().max()) < 1e-5, T
        assert torch.equal(ids, want_ids), T
        assert torch.allclose(w, want_w, rtol=1e-5, atol=0), T


@gpu_gate
def test_gpu_non_gated_decode_route_is_its_twin_bitwise_and_per_token(gpu_trees):
    """At every T the decode side serves (the per-pair route, and from
    GROUPED_MIN_TOKENS the grouped route where route_kernels set it), the
    compressed non-gated experts equal the raw twin of the same launches
    and routes bit for bit, and each token of a T > 1 call its own
    one-token call of the same route."""
    name, comp, stock, *_ = gpu_trees
    for L in MOE_L:
        ce, se = _pair(comp, L), _pair(stock, L)
        twin = _twin_of(ce, se)
        k = ce.config.num_experts_per_tok
        for T in (1, 2, 5, 8, 12):
            x, idx, w = _inputs(ce.num_experts, ce.H, k, T, seed=T + 10 * L, device="cuda")
            with torch.no_grad():
                a = ce._forward(x, idx, w, "decode")
                b = twin._forward(x, idx, w, "decode")
            assert torch.equal(a, b), (name, L, T)
            if T > 1:
                grouped = ce.grouped and T >= swap_experts.GROUPED_MIN_TOKENS
                one = (lambda t: ce._decode_grouped(x[t:t + 1], idx[t:t + 1], w[t:t + 1])) if grouped else \
                    (lambda t: ce._forward(x[t:t + 1], idx[t:t + 1], w[t:t + 1], "decode"))
                with torch.no_grad():
                    one = torch.cat([one(t) for t in range(T)])
                assert torch.equal(a, one), (name, L, T)


@gpu_gate
def test_gpu_non_gated_prefill_route_is_the_stock_module_bitwise(gpu_trees):
    name, comp, stock, *_ = gpu_trees
    ce, se = _pair(comp, MOE_L[0]), _pair(stock, MOE_L[0])
    for T in (1, 7, 70):
        x, idx, w = _inputs(ce.num_experts, ce.H, ce.config.num_experts_per_tok, T, seed=100 + T, device="cuda")
        with torch.no_grad():
            assert torch.equal(ce._forward(x, idx, w, "prefill"), se(x, idx, w)), (name, T)


def _kl_top1(lc, ls):
    p = torch.log_softmax(ls.float(), -1)
    q = torch.log_softmax(lc.float(), -1)
    kl = (p.exp() * (p - q)).sum(-1)
    return float(kl.mean()), float(kl.max()), float((lc.argmax(-1) == ls.argmax(-1)).float().mean())


@gpu_gate
def test_gpu_logits_prefill_route_bitwise_stock_decode_route_agrees(gpu_trees, monkeypatch):
    """The whole model: with the transient route forced (every Linear at M
    = 40 is F.linear over the same bytes, the experts transformers' own
    forward, the Mamba mixers transformers' in both) the compressed logits
    equal the stock arm's bit for bit. On the decode route (the per-pair
    GEMVs) they are judged by agreement against a BF16 floor measured
    here: stock against its own raw experts through the twin GEMV at the
    twin's own rows. The decode route keeps stock's top-1 wherever the
    floor does, and its mean KL to stock is at most twice the floor's."""
    name, comp, stock, *_ = gpu_trees
    ids = IDS.cuda()
    with torch.no_grad():
        ls = stock(ids).logits
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 1)
        lp = comp(ids).logits
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
        ld = comp(ids).logits
        saved = []
        for L in MOE_L:
            se = _pair(stock, L)
            with torch.device("meta"):
                sk = type(se)(se.config)
            stock.model.layers[L].mixer.experts = swap_experts.make_experts_twin(
                sk, {p: getattr(se, p) for p in PARAMS}, (3, 8), None, "cuda")
            saved.append((L, se))
        try:
            lt = stock(ids).logits
        finally:
            for L, se in saved:
                stock.model.layers[L].mixer.experts = se
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    assert torch.equal(lp, ls), name
    floor_mean, floor_max, floor_top1 = _kl_top1(lt[0], ls[0])
    kl_mean, kl_max, top1 = _kl_top1(ld[0], ls[0])
    print(f"{name}: decode route vs stock: top-1 {top1:.3f}, KL mean {kl_mean:.2e} max {kl_max:.2e}; "
          f"floor (twin GEMV vs grouped_mm): top-1 {floor_top1:.3f}, KL mean {floor_mean:.2e} "
          f"max {floor_max:.2e}")
    assert top1 >= floor_top1, (name, top1, floor_top1)
    assert kl_mean <= 2 * max(floor_mean, 1e-12), (name, kl_mean, floor_mean)


@gpu_gate
def test_gpu_stock_experts_route_is_the_twin_gemv_over_a_non_gated_modules_parameters(gpu_trees):
    """route_kernels under the box's stock experts route: where it is "gemv"
    (gfx1151), each non-gated bf16 experts module of a stock tree becomes
    make_experts_stock over its own up / down parameters, no copy; its
    decode route bitwise the raw twin GEMV at the same launches, its
    prefill route bitwise transformers' forward."""
    from drinkme.codec.swap import experts_impl, stock_experts_mode
    from drinkme.serving.kernel_route import route_kernels

    name, comp, _, snap, _ = gpu_trees
    stock = _gpu_stock(snap)
    mode = stock_experts_mode("cuda")
    L0 = MOE_L[0]
    ptrs = {p: getattr(_pair(stock, L0), p).data_ptr() for p in PARAMS}
    rec = route_kernels(stock, "cuda")
    assert rec["stock_experts"] == experts_impl(stock, mode)
    if mode != "gemv":
        pytest.skip(f"this box's stock experts route is {rec['stock_experts']}")
    for L in MOE_L:
        se, ce = _pair(stock, L), _pair(comp, L)
        assert isinstance(se, swap_experts.CompressedExperts) and se.params == PARAMS
        assert se.tensor_codecs == {p: "stock" for p in PARAMS}
        if L == L0:
            assert {p: getattr(se, p)["weight"].data_ptr() for p in PARAMS} == ptrs
        with torch.device("meta"):
            sk = type(se._stock)(se.config)
        twin = swap_experts.make_experts_twin(
            sk, {p: getattr(se, p)["weight"].view(se._shape(p)) for p in PARAMS}, (3, 8),
            {p: getattr(se, p)["rx_launch"] for p in PARAMS}, "cuda")
        for T in (1, 5):
            x, idx, w = _inputs(se.num_experts, se.H, se.config.num_experts_per_tok, T, seed=7 * T + L,
                                device="cuda")
            with torch.no_grad():
                assert torch.equal(se._forward(x, idx, w, "decode"), twin._forward(x, idx, w, "decode")), \
                    (name, L, T)
                assert torch.equal(se._forward(x, idx, w, "prefill"), ce._forward(x, idx, w, "prefill")), \
                    (name, L, T)
    del stock
    torch.cuda.empty_cache()


@gpu_gate
def test_gpu_twin_arm_at_the_served_rows_is_the_compressed_arm_bitwise(gpu_trees, monkeypatch):
    """The bench's twin arm (arms.load_twin_streaming: RadixTwinLinear and
    the non-gated experts' twin over raw bf16) built at the compressed
    tensors' own launch rows computes the compressed arm's logits bit for
    bit over a prompt and greedy T = 1 steps through the Mamba and
    attention caches (every other kernel is the same in both): compression
    changes the bytes read, not the arithmetic."""
    from tests.test_nemotron_pack import _offline

    from drinkme import arms
    from drinkme.codec import radix_schedule as rs
    from drinkme.serving.kernel_route import route_kernels

    name, comp, _, snap, pack_dir = gpu_trees
    monkeypatch.setenv(rs.TWIN_ENV, "served")
    plan = _plan(snap, pack_dir)
    with _offline(snap):
        twin, _ = arms.load_twin_streaming(REPO, COMMIT, "cuda", snap=snap, plan=plan)
    route_kernels(twin, "cuda")
    for L in MOE_L:
        assert _pair(twin, L).tensor_codecs == {p: "twin" for p in PARAMS}
        for p in PARAMS:
            assert getattr(_pair(twin, L), p)["rx_launch"] == getattr(_pair(comp, L), p)["rx_launch"]
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
    try:
        rows = {}
        for key, model in (("comp", comp), ("twin", twin)):
            ids, past, out_rows = IDS.cuda(), None, []
            with torch.no_grad():
                for _ in range(4):
                    out = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    out_rows.append(out.logits[0, -1].clone())
                    ids = torch.cat([ids, out.logits[:, -1:].argmax(-1)], -1)
            rows[key] = out_rows
        for a, b in zip(rows["comp"], rows["twin"]):
            assert torch.equal(a, b), name
    finally:
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    del twin
    torch.cuda.empty_cache()


def _plan(snap, pack_dir):
    """arms.twin_plan off the compressed loader's stats for the toy pack."""
    from tests.test_nemotron_pack import _offline

    from drinkme import arms
    from drinkme.serving.engines import build_compressed_model

    stats = []
    with _offline(snap):
        build_compressed_model(REPO, COMMIT, pack_dir, device="cpu", snap=snap,
                               on_tensor=lambda name, pack: stats.append(arms.pack_stat(name, pack)))
    return arms.twin_plan(stats)
