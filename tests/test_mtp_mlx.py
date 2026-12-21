"""Speculation on the MLX engine over the toy hybrid Qwen3.5 with an MTP head
(bench/mtp_mlx_toy_build.py): serving/mtp_mlx.py's head and verify target,
serving/speculator_np.py's state machine in the engine's loop, and the
hybrid family's loader they ride on. The state machine's own logic is
tests/test_speculator_np.py's, on any box; this file needs mlx, and the
toy's build and the torch parity checks need torch (the Mac's metal lane
carries it). On a machine without Metal every forward runs the reference
path and the multi-column kernel's test skips.

Claims:
  (1) the hybrid family loads on both arms, its head with it — packed from
      the pack's mtp/ sub-pack on the compressed arm, raw on stock — and
      the arms' prompt logits agree within bf16 tolerance;
  (2) the trunk and the head are the checkpoint's: the MLX stock arm's
      prompt logits match torch's Qwen3_5ForCausalLM, and the MLX head's
      draft logits match serving/mtp.MTPHead's over the same hidden state
      (the norm shift, the concat order, the attention);
  (3) the rewind: after a verify of M rows and rewind(keep), the attention
      layers' KV offset is the cache's plus keep and every GatedDeltaNet
      layer's conv window and delta-rule state are those of a cache that
      verified only the first `keep` rows (and not the M-row state);
  (4) DRINKME_SPEC=off is the serial loop: the ids and the logits rows the
      engine decided from are a plain last_row_logits loop's, bit for bit;
  (5) greedy speculation (mtp, ngram, ngram+mtp) agrees with speculation
      off on both arms, or forks only at a near-tie (tests/spec_agree.py's
      criterion: the tightest top-2 margin of either arm's own decision row
      under DEFAULT_EPS_ULPS); token-identical text is NOT asserted;
  (6) a sampled request speculates by rejection sampling and its audit is
      clean; a bad head trips the bail and re-arms;
  (7) the verify's batch takes the multi-column kernel (Metal), the serial
      loop never does;
  (8) which head the engine loads: none under DRINKME_SPEC=off or ngram,
      none when the fit guard says so, the head under a pinned depth.
"""

import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

try:  # the toy's build and the torch parity checks
    import torch
except ImportError:  # pragma: no cover
    torch = None

from drinkme.serving import engine_mlx as E  # noqa: E402
from drinkme.serving.engine import GenerationRequest, SampleParams, complete  # noqa: E402

TOY_ENV = "DRINKME_MTP_MLX_TOY"
MSGS = [{"role": "user", "content": "hello world the quick brown fox jumps over the lazy dog"}]
REPEAT = [{"role": "user", "content": "alpha beta gamma delta " * 6}]
DEFAULT_EPS_ULPS = 4096.0  # tests/spec_agree.py's


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    root = os.environ.get(TOY_ENV)
    if root and os.path.isdir(os.path.join(root, "pack")):
        return os.path.join(root, "model"), os.path.join(root, "pack")
    if torch is None:
        pytest.skip(f"no torch to build the toy and {TOY_ENV} names none (bench/mtp_mlx_toy_build.py)")
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
    from mtp_mlx_toy_build import build_toy_qwen3_5

    d = tmp_path_factory.mktemp("mtp_mlx_toy")
    return build_toy_qwen3_5(str(d / "model"), str(d / "pack"))


# both arms with the prefix cache off: the claims here are speculation's over
# one cold request (the serial loop's prefill is ONE forward, which a prefix
# slot's checkpoints would split); tests/test_serving_prefix_mlx.py has the
# prefix cache's, speculation over a reused prefix included
@pytest.fixture(scope="session")
def stock(toy):
    model_dir, _ = toy
    return E.load_stock_mlx(model_dir, None, snap=model_dir, prefix_slots=0)


@pytest.fixture(scope="session")
def comp(toy):
    model_dir, pack_dir = toy
    return E.load_compressed_mlx(model_dir, None, pack_dir, snap=model_dir, prefix_slots=0)


@pytest.fixture
def spec_env(monkeypatch):
    """Set DRINKME_SPEC (and friends) for one test; the engine's plan is
    re-read on the next request."""
    def set_(engines, **env):
        for k, v in env.items():
            monkeypatch.setenv(k, str(v))
        for eng in engines:
            eng._spec_plan = None
    yield set_


class Tap:
    """engine_mlx.sample_next wrapped: every pick (serial or a verify row's)
    and the raw logits row it was decided from, keyed by generated position
    (len(gen_ids)) — tests/spec_agree.capture's seam on this engine."""

    def __init__(self, monkeypatch):
        self.picks, self.rows = {}, {}
        real = E.sample_next

        def rec(logits, params, rng, prev_ids=None, gen_ids=None):
            t = real(logits, params, rng, prev_ids=prev_ids, gen_ids=gen_ids)
            pos = len(gen_ids or ())
            self.picks[pos] = t
            self.rows[pos] = np.array(logits, dtype=np.float32, copy=True)
            return t

        monkeypatch.setattr(E, "sample_next", rec)

    def ids(self):
        return [self.picks[i] for i in range(len(self.picks))]


def _greedy(eng, msgs=MSGS, n=40, **kw):
    out = []
    r = complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n, **kw)),
                 lambda d: out.append(d) or True)
    return r


def top2_margin_ulps(row) -> float:
    """spec_agree.top2_margin_ulps over a numpy row."""
    top = np.sort(np.asarray(row, dtype=np.float32))[-2:]
    gap = abs(float(top[1]) - float(top[0]))
    ulp = 2.0 ** (np.floor(np.log2(max(abs(float(top[1])), 1.0))) - 23)
    return gap / ulp


def assert_agrees_or_forks_at_a_near_tie(a_ids, b_ids, a_rows, b_rows):
    fork = next((i for i, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y), None)
    if fork is None:
        return None
    margins = [top2_margin_ulps(r[fork]) for r in (a_rows, b_rows) if fork in r]
    margin = min(margins) if margins else float("inf")
    assert margin < DEFAULT_EPS_ULPS, (
        f"fork at {fork}: {a_ids[fork]} vs {b_ids[fork]} with a top-2 margin of {margin:.1f} "
        "ULPs — not a near-tie, a real divergence")
    return fork


# ------------------------------------------------------------- (1) loads --


def test_the_hybrid_toy_loads_on_both_arms_with_its_head(stock, comp, toy):
    from drinkme.serving.mtp_mlx import MTPHeadMLX

    assert E.is_hybrid(E._read_config(toy[0]))
    for eng in (stock, comp):
        assert isinstance(eng.mtp_head, MTPHeadMLX)
    stock_packed = [m for _, m in stock.mtp_head.named_modules() if isinstance(m, E.RadixLinear)]
    comp_packed = [m for _, m in comp.mtp_head.named_modules() if isinstance(m, E.RadixLinear)]
    assert not stock_packed and comp_packed
    assert any(isinstance(m, E.RadixLinear) for _, m in comp.model.named_modules())
    ids = stock.tokenize(prompt="hello world the quick brown fox")
    a, b = stock.prefill_logits(ids), comp.prefill_logits(ids)
    assert int(np.argmax(a)) == int(np.argmax(b)) or top2_margin_ulps(a) < DEFAULT_EPS_ULPS
    assert np.abs(a - b).max() <= 0.05 * np.abs(a).max() + 0.05


def test_both_arms_serve_the_trunk_and_the_head_in_inference_mode(stock, comp):
    """mlx builds every module in training mode, and mlx-lm's GatedDeltaNet
    takes its Metal kernel only outside it (use_kernel=not self.training):
    the skeleton, every module the loaders swap in and the head are served
    in inference mode (tests/test_serving_engine_mlx_eval_mode.py states it
    without mlx)."""
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    for eng in (stock, comp):
        assert any(isinstance(m, GatedDeltaNet) for _, m in eng.model.named_modules())
        for tree in (eng.model, eng.mtp_head):
            assert [n for n, m in tree.named_modules() if m.training] == []


@pytest.mark.skipif(not mx.metal.is_available(), reason="the gated-delta kernel is Metal's")
@pytest.mark.parametrize("arm", ["stock", "comp"])
def test_a_hybrid_prefill_and_decode_step_take_the_metal_gated_delta_kernel(arm, request,
                                                                           monkeypatch):
    """Every GatedDeltaNet layer runs mlx-lm's Metal kernel, in the prefill
    and in a decode step, and never gated_delta_ops (its Python loop over
    the prompt, which a tree left in training mode takes)."""
    from mlx_lm.models import gated_delta
    from mlx_lm.models.cache import make_prompt_cache

    eng = request.getfixturevalue(arm)
    calls = {"kernel": 0, "ops": 0}
    for name in calls:
        real = getattr(gated_delta, f"gated_delta_{name}")

        def spy(*a, _real=real, _name=name, **k):
            calls[_name] += 1
            return _real(*a, **k)

        monkeypatch.setattr(gated_delta, f"gated_delta_{name}", spy)
    n_linear = sum(1 for layer in eng.model.model.layers if getattr(layer, "is_linear", False))
    cache = make_prompt_cache(eng.model)
    row = eng._logits(eng.tokenize(prompt="hello world the quick brown fox"), cache)
    eng._logits([int(np.argmax(row))], cache)
    assert n_linear > 0 and calls == {"kernel": 2 * n_linear, "ops": 0}


# ------------------------------------------------------- (2) torch parity --


def _torch_toy(model_dir):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    return Qwen3_5ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()


@pytest.mark.skipif(torch is None, reason="torch: the reference")
def test_the_trunk_and_the_head_match_torch(stock, toy):
    from safetensors.torch import load_file

    from drinkme.serving import mtp

    model_dir, _ = toy
    tmodel = _torch_toy(model_dir)
    ids = stock.tokenize(prompt="hello world the quick brown fox jumps over")
    with torch.no_grad():
        out = tmodel.model(torch.tensor([ids]), use_cache=False)
        th = out.last_hidden_state
        tlog = tmodel.lm_head(th)[0, -1].float().numpy()
    mlog = stock.prefill_logits(ids)
    assert int(np.argmax(mlog)) == int(np.argmax(tlog)) or top2_margin_ulps(tlog) < DEFAULT_EPS_ULPS
    assert np.abs(mlog - tlog).max() <= 0.05 * np.abs(tlog).max() + 0.05

    # the head over the same hidden state and tokens: torch's MTPHead with
    # the checkpoint's mtp.* tensors, the MLX head as the loader built it
    head = mtp.MTPHead(tmodel.config, tmodel)
    sd = {k[len("mtp."):]: v.float() for k, v in load_file(os.path.join(model_dir, "model-mtp.safetensors")).items()}
    head.load_state_dict(sd, assign=True)
    head.eval()
    head.reset()
    n = len(ids)
    toks = torch.tensor([ids[1:]])
    with torch.no_grad():
        hn = head.run(th[:, :n - 1], toks, 0)
        tdraft = tmodel.lm_head(hn[:, -1:])[0, -1].numpy()
    mh = stock.mtp_head
    mh.reset()
    hmx = mx.array(th[:, :n - 1].numpy()).astype(mx.bfloat16)
    mhn = mh.run([hmx], mx.array([ids[1:]], dtype=mx.int32), 0)
    mdraft = np.array(mh._row(mhn)[0, -1].astype(mx.float32))
    assert int(np.argmax(mdraft)) == int(np.argmax(tdraft)) or top2_margin_ulps(tdraft) < DEFAULT_EPS_ULPS
    assert np.abs(mdraft - tdraft).max() <= 0.05 * np.abs(tdraft).max() + 0.05
    mh.cache = None


# ------------------------------------------------------------ (3) rewind --


def _states(cache, linear):
    return [(np.array(cache[i][0].astype(mx.float32)), np.array(cache[i][1].astype(mx.float32)))
            for i in linear]


def test_the_rewind_restores_kv_and_the_deltanet_state(stock):
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving.mtp_mlx import MLXTarget

    ids = stock.tokenize(prompt="hello world the quick brown fox jumps")
    rows = [9, 4, 12, 7, 5]
    for keep in (1, 2, 4):
        a = make_prompt_cache(stock.model)
        ta = MLXTarget(stock.model, a)
        mx.eval(E.forward_hidden(stock.model, mx.array([ids], dtype=mx.int32), a))
        ta.verify(ta.rows(rows), len(ids))
        full = _states(a, ta._linear)
        ta.rewind(keep)
        got = _states(a, ta._linear)
        b = make_prompt_cache(stock.model)
        tb = MLXTarget(stock.model, b)
        mx.eval(E.forward_hidden(stock.model, mx.array([ids], dtype=mx.int32), b))
        tb.verify(tb.rows(rows[:keep]), len(ids))
        want = _states(b, tb._linear)
        for c in ta._attn:
            assert c.offset == len(ids) + keep
        for (gc, gs), (wc, ws), (fc, fs) in zip(got, want, full):
            assert np.allclose(gc, wc, rtol=1e-2, atol=1e-2)
            assert np.allclose(gs, ws, rtol=1e-3, atol=1e-4)
            assert not np.allclose(gs, fs, rtol=1e-3, atol=1e-4)  # the rewind did something


# ------------------------------------------------- (4) the flag-off guard --


@pytest.mark.parametrize("arm", ["stock", "comp"])
def test_spec_off_is_the_serial_loop_bit_for_bit(arm, request, spec_env, monkeypatch):
    from mlx_lm.models.cache import make_prompt_cache

    eng = request.getfixturevalue(arm)
    spec_env([eng], DRINKME_SPEC="off")
    tap = Tap(monkeypatch)
    r = _greedy(eng, n=32)
    assert eng.last_spec_stats is None
    ids = eng._render(GenerationRequest(MSGS, SampleParams(temperature=0.0))).ids
    cache = make_prompt_cache(eng.model)
    step, want, rows = ids, [], []
    for _ in range(r.completion_tokens):
        row = np.array(E.last_row_logits(eng.model, step, cache))
        rows.append(row)
        want.append(int(np.argmax(row)))
        step = [want[-1]]
    assert tap.ids()[:len(want)] == want
    for i, row in enumerate(rows):
        assert np.array_equal(tap.rows[i].view(np.uint32), row.view(np.uint32)), f"row {i}"


# --------------------------------------------------- (5) greedy agreement --


@pytest.mark.parametrize("arm", ["stock", "comp"])
@pytest.mark.parametrize("mode,msgs", [("mtp", MSGS), ("ngram", REPEAT), ("ngram+mtp", REPEAT)])
def test_greedy_speculation_agrees_with_speculation_off(arm, mode, msgs, request, spec_env, monkeypatch):
    eng = request.getfixturevalue(arm)
    spec_env([eng], DRINKME_SPEC="off")
    tap = Tap(monkeypatch)
    _greedy(eng, msgs, n=48)
    off_ids, off_rows = tap.ids(), dict(tap.rows)
    spec_env([eng], DRINKME_SPEC=mode)
    tap2 = Tap(monkeypatch)
    _greedy(eng, msgs, n=48)
    s = eng.last_spec_stats
    assert s is not None and s["mode"] == mode and s["cycles"]
    assert_agrees_or_forks_at_a_near_tie(off_ids, tap2.ids(), off_rows, tap2.rows)


@pytest.mark.parametrize("arm", ["stock", "comp"])
def test_an_oracle_lookup_is_accepted_and_the_stream_still_agrees(arm, request, spec_env, monkeypatch):
    """The lookup proposes speculation-off's own continuation, one token in
    three planted wrong: most drafts are accepted, every cycle that meets
    the planted one rejects mid-batch, so the multi-row commit and the
    rewind of both cache surfaces run on real forwards, and the stream
    still agrees with speculation off (the near-tie criterion)."""
    from drinkme.serving import ngram

    eng = request.getfixturevalue(arm)
    spec_env([eng], DRINKME_SPEC="off")
    tap = Tap(monkeypatch)
    _greedy(eng, n=48)
    off_ids, off_rows = tap.ids(), dict(tap.rows)
    n_prompt = len(eng._render(GenerationRequest(MSGS, SampleParams(temperature=0.0))).ids)
    calls = []

    def oracle(self, k):
        g = len(self.index.ids) - n_prompt  # tokens generated so far, the cycle's own included
        out = list(off_ids[g:g + min(k, self.k)])
        if len(out) >= 3 and len(calls) % 2:
            out[2] = (out[2] + 1) % 1000  # planted: rejected at row 2
        calls.append(len(out))
        self.asked += 1
        self.proposed += len(out)
        self.matched += bool(out)
        return out

    monkeypatch.setattr(ngram.NgramProposer, "propose", oracle)
    spec_env([eng], DRINKME_SPEC="ngram")
    tap2 = Tap(monkeypatch)
    _greedy(eng, n=48)
    s = eng.last_spec_stats
    # accepted batches and rejected tails both ran (once the stream forks at
    # a near-tie, speculation-off's continuation stops being the oracle, so
    # the count is not pinned higher than that)
    assert 4 <= s["accepted"] < s["drafted"], s
    assert_agrees_or_forks_at_a_near_tie(off_ids, tap2.ids(), off_rows, tap2.rows)


def test_a_constrained_request_decodes_serially(comp, spec_env, capsys):
    """The decision is made before the first token: no Speculator, one line.
    (The toy's word vocabulary cannot spell JSON, so its constrained decode
    then bans every candidate — the serial loop's own outcome.)"""
    spec_env([comp], DRINKME_SPEC="mtp")
    with pytest.raises(RuntimeError, match="every candidate token was banned"):
        complete(comp, GenerationRequest(MSGS, SampleParams(
            temperature=0.0, max_tokens=8, output_schema={"type": "object"})), lambda d: True)
    assert comp.last_spec_stats is None
    assert "grammar-constrained — serving it serially" in capsys.readouterr().err


# --------------------------------------------- (6) sampled, bail, re-arm --


def test_a_sampled_request_speculates_and_audits_clean(comp, spec_env):
    spec_env([comp], DRINKME_SPEC="mtp")
    r = complete(comp, GenerationRequest(MSGS, SampleParams(temperature=0.8, max_tokens=48, seed=7)),
                 lambda d: True)
    s = comp.last_spec_stats
    assert r.completion_tokens >= 2 and s["sampled"] and s["cycles"]
    assert s["audit"] is not None and s["audit"]["decided"] and s["audit"]["violations"] == 0


def test_a_bad_head_trips_the_bail_and_re_arms(stock, spec_env, monkeypatch):
    """The toy's head is random: greedy acceptance near zero, so a short
    window trips, the stretch decodes serially (the head's input kept),
    the re-arm rebuilds its history, and the stream still agrees."""
    spec_env([stock], DRINKME_SPEC="off")
    tap = Tap(monkeypatch)
    _greedy(stock, n=80)
    off_ids, off_rows = tap.ids(), dict(tap.rows)
    spec_env([stock], DRINKME_SPEC="mtp", DRINKME_MTP_BAIL_WINDOW=8, DRINKME_MTP_BAIL_FLOOR=0.5,
             DRINKME_MTP_REARM=8)
    tap2 = Tap(monkeypatch)
    _greedy(stock, n=80)
    s = stock.last_spec_stats
    assert s["trips"] >= 2 and s["rearms"] >= 1
    assert_agrees_or_forks_at_a_near_tie(off_ids, tap2.ids(), off_rows, tap2.rows)


# ---------------------------------------------- (7) the multi-column kernel --


def _radix_linears(eng):
    mods = [m for _, m in eng.model.named_modules() if isinstance(m, E.RadixLinear)]
    if eng.mtp_head is not None:
        mods += [m for _, m in eng.mtp_head.named_modules() if isinstance(m, E.RadixLinear)]
    return mods


@pytest.fixture
def tile_route(comp):
    """Set every RadixLinear's tile route (resolved from DRINKME_MLX_TILE at
    construction, so the session-scoped engine needs it set on the modules)
    and put the old values back."""
    mods = _radix_linears(comp)
    was = [m._tile for m in mods]

    def set_(on: bool):
        for m in mods:
            m._tile = on
    yield set_
    for m, w in zip(mods, was):
        m._tile = w


@pytest.mark.skipif(not mx.metal.is_available(), reason="the multi-column kernel is Metal's")
def test_the_verify_batch_takes_the_multi_column_kernel(comp, spec_env, monkeypatch, tile_route):
    """With the tile route off (e6ed94f's routes)."""
    from drinkme.metal import gemv_radix

    tile_route(False)
    calls = []
    real = gemv_radix.gemv_radix_mc
    monkeypatch.setattr(gemv_radix, "gemv_radix_mc", lambda *a, **k: calls.append(a[2]) or real(*a, **k))
    spec_env([comp], DRINKME_SPEC="off")
    _greedy(comp, n=16)
    assert calls == []
    spec_env([comp], DRINKME_SPEC="mtp", DRINKME_MTP_DEPTH=4)
    _greedy(comp, n=16)
    assert 5 in calls and all(2 <= m <= gemv_radix.MC_MAX for m in calls)


@pytest.mark.skipif(not mx.metal.is_available(), reason="the tile kernel is Metal's")
def test_on_the_tile_route_the_verify_batch_takes_the_tile_kernel(comp, spec_env, monkeypatch, tile_route):
    """metal/route.py with the tile route on: the 5-row verify of depth 4 is
    the tile kernel's on every packed Linear that serves the shape; with
    speculation off only the prompt's prefill (a 3..32-row batch here) calls
    it, never a decode step; no 5-row batch takes the multi-column GEMV."""
    from drinkme.metal import gemv_radix, tile_radix

    tile_route(True)
    tiles, mcs = [], []
    real_t, real_m = tile_radix.matmul, gemv_radix.gemv_radix_mc
    monkeypatch.setattr(tile_radix, "matmul", lambda *a, **k: tiles.append(a[2]) or real_t(*a, **k))
    monkeypatch.setattr(gemv_radix, "gemv_radix_mc", lambda *a, **k: mcs.append(a[2]) or real_m(*a, **k))
    spec_env([comp], DRINKME_SPEC="off")
    _greedy(comp, n=16)
    n_prompt = len(comp._render(GenerationRequest(MSGS, SampleParams(temperature=0.0))).ids)
    assert 3 <= n_prompt <= tile_radix.TILE_MAX and tiles and set(tiles) == {n_prompt}
    assert mcs == []
    tiles.clear()
    spec_env([comp], DRINKME_SPEC="mtp", DRINKME_MTP_DEPTH=4)
    _greedy(comp, n=16)
    assert 5 in tiles and all(3 <= m <= tile_radix.TILE_MAX for m in tiles)
    assert 5 not in mcs and all(m in (2, 3) for m in mcs)


# -------------------------------------------------- (8) the head decision --


def test_auto_drafts_the_engines_own_depth_and_a_pinned_one_wins(comp, spec_env):
    spec_env([comp], DRINKME_SPEC="mtp")
    assert comp.spec_plan().depth == E.MTP_DEPTH
    spec_env([comp], DRINKME_SPEC="mtp", DRINKME_MTP_DEPTH=5)
    assert comp.spec_plan().depth == 5


def test_which_head_the_engine_loads(toy, monkeypatch, capsys):
    from drinkme.serving import mtp_mlx

    model_dir, pack_dir = toy
    config = E._read_config(model_dir)
    model, args = E.build_skeleton(config)
    ok = lambda hb, kv: None  # noqa: E731
    for spec in ("off", "ngram"):
        monkeypatch.setenv("DRINKME_SPEC", spec)
        assert mtp_mlx.head_for_engine(model, args, config, model_dir, pack_dir, "fused", ok) is None
    monkeypatch.delenv("DRINKME_SPEC")
    mtp_mlx._warned.discard("residency")
    assert mtp_mlx.head_for_engine(model, args, config, model_dir, pack_dir, "fused",
                                   lambda hb, kv: "does not fit") is None
    assert "MTP yields" in capsys.readouterr().err
    monkeypatch.setenv("DRINKME_MTP_DEPTH", "2")  # pinned: the guard is not asked
    head = mtp_mlx.head_for_engine(model, args, config, model_dir, pack_dir, "fused",
                                   lambda hb, kv: "does not fit")
    assert head is not None and head.resident_bytes > 0
    assert mtp_mlx.head_bytes(model_dir, pack_dir) > 0
