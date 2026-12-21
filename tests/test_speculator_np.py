"""The MLX engine's speculation state machine (serving/speculator_np.py) on a
numpy toy — no mlx, no torch, so it runs on every box.

The toy trunk is a deterministic order-2 Markov model over a small vocabulary:
the logits for the next token are a fixed random row per (previous two
tokens), the "KV cache" is the list of tokens written, and the hidden state
at position p is (t_p, p), so the head's history can be checked entry by
entry. Every verify row is exactly the serial step's row here — the toy has
no accumulation order to differ in — so on THIS toy a greedy speculative
stream must equal the serial greedy stream token for token; that tests the
accept/commit/rewind bookkeeping, and says nothing about numerics, which
are the real model's (the Mac's tests and gates, tests/spec_agree.py's
criterion). The toy head proposes the trunk's own greedy pick with a fixed
probability and garbage otherwise, which drives every acceptance regime.

Claims:
  (1) the numpy accept rule is the theorem: the first emitted token ~ p_0
      and the second given the first draft accepted ~ p_1, for the four
      shapes of q tests/test_serving_speculative.py checks the torch rule
      with; a lookup's point-mass q rows obey it too; the decision is
      speculative._accept, so breaking that breaks this rule (and the
      audit sees it);
  (2) greedy speculation over the toy equals serial greedy decoding, for
      MTP, n-gram and chained proposers, every depth up to 7 and every
      budget, and the cache after the request holds exactly what was
      emitted (finish);
  (3) the head's KV after every cycle holds entries 0..W-2, entry p built
      from the trunk's TRUE hidden at p and the token at p+1;
  (4) sampled speculation is distribution-identical to serial sampling:
      the first two generated tokens' joint distribution over seeds;
  (5) a bad head trips the adaptive bail, the request finishes serially
      for the stretch and re-arms with the head's history intact, and the
      stream still equals serial;
  (6) the plan: DRINKME_SPEC through ngram.resolve_mode, off and grammar-
      constrained requests decode serially.
"""

import numpy as np
import pytest

from drinkme.serving import ngram, spec_env, speculative
from drinkme.serving import speculator_np as sp
from drinkme.serving.engine import SampleParams
from drinkme.serving.sampling_np import sample_next, sample_probs

V = 40


class ToyTrunk:
    """The order-2 Markov trunk, behind speculator_np's `target` interface."""

    def __init__(self, seed=0, vocab=V, scale=3.0):
        rng = np.random.default_rng(seed)
        self.table = (rng.standard_normal((vocab, vocab, vocab)) * scale).astype(np.float32)
        self.cache: list[int] = []
        self._last_w = None
        self._last_rows: list[int] = []
        self.verifies = []  # (w, rows) per verify: the batch widths the cycle ran

    def _row(self, ctx):
        a = ctx[-2] if len(ctx) >= 2 else 0
        return self.table[a, ctx[-1]].copy()

    # the engine side: prefill and the serial step
    def prefill(self, ids):
        self.cache = list(ids)
        return self._hidden(0, ids), self._row(self.cache)

    def _hidden(self, start, toks):
        h = np.zeros((1, len(toks), 2), dtype=np.float32)
        for i, t in enumerate(toks):
            h[0, i] = (t, start + i)
        return h

    def serial(self, tok):
        self.cache.append(tok)
        return self._row(self.cache)

    # speculator_np's target interface
    def rows(self, ids):
        return np.array([list(ids)], dtype=np.int64)

    def tolist(self, rows):
        return [int(t) for t in rows[0]]

    def verify(self, rows, w):
        toks = self.tolist(rows)
        assert len(self.cache) == w, f"verify at {w} over a cache holding {len(self.cache)}"
        self._last_w, self._last_rows = w, toks
        self.verifies.append((w, len(toks)))
        logits = []
        for t in toks:
            self.cache.append(t)
            logits.append(self._row(self.cache))
        return self._hidden(w, toks), np.stack(logits)

    def rewind(self, keep):
        assert 1 <= keep <= len(self._last_rows)
        self.cache = self.cache[:self._last_w] + self._last_rows[:keep]

    def step(self, tok, w):
        assert len(self.cache) == w
        self.cache.append(tok)
        return self._hidden(w, [tok]), self._row(self.cache)


class ToyHead:
    """speculator_np's `head` interface. Entry p records the hidden row and
    the token it was built from; a draft step proposes the trunk's greedy
    pick for the drafted context with probability `acc`, else garbage."""

    def __init__(self, trunk, acc=0.8, seed=1):
        self.trunk = trunk
        self.acc = acc
        self.rng = np.random.default_rng(seed)
        self.entries_log: list[tuple] = []

    @property
    def entries(self):
        return len(self.entries_log)

    def reset(self):
        self.entries_log = []

    def crop(self, n):
        if n > 0:
            del self.entries_log[-n:]

    def run(self, pieces, rows, first):
        h = np.concatenate(pieces, axis=1)
        toks = [int(t) for t in np.asarray(rows)[0]]
        assert h.shape[1] == len(toks)
        assert first == self.entries, f"head entry {first} appended after {self.entries}"
        for i, t in enumerate(toks):
            self.entries_log.append((float(h[0, i, 0]), float(h[0, i, 1]), t))
        return h

    def _guess(self, ctx):
        if self.rng.random() < self.acc:
            return int(np.argmax(self.trunk._row(ctx)))
        return int(self.rng.integers(V))

    def draft(self, h, token, first, k):
        # the drafted context: the trunk's cache (0..W-1) + the token at W
        ctx = list(self.trunk.cache) + [token]
        out = [token]
        for i in range(k):
            self.run([h], np.array([[out[-1]]]), first + i)
            d = self._guess(ctx)
            out.append(d)
            ctx.append(d)
            h = np.array([[[d, -1.0]]], dtype=np.float32)  # a recursive (fake) hidden
        return np.array([out], dtype=np.int64)

    def draft_sampled(self, h, token, first, k, propose):
        ctx = list(self.trunk.cache) + [token]
        out, qs = [token], []
        for i in range(k):
            self.run([h], np.array([[out[-1]]]), first + i)
            row = self.trunk._row(ctx) + self.rng.standard_normal(V).astype(np.float32) * (1 - self.acc) * 3
            d, q = propose(row, out[1:])
            out.append(int(d))
            qs.append(q)
            ctx.append(int(d))
            h = np.array([[[d, -1.0]]], dtype=np.float32)
        return np.array([out], dtype=np.int64), qs


def serial_run(trunk, prompt, params, n, rng=None):
    """The serial loop: the MLX engine's sample_next over the toy's rows."""
    _, row = trunk.prefill(prompt)
    gen = []
    for _ in range(n):
        t = sample_next(row, params, rng, prev_ids=prompt + gen, gen_ids=gen)
        gen.append(t)
        if len(gen) == n:
            break
        row = trunk.serial(t)
    return gen


def spec_run(trunk, head, prompt, params, n, depth=4, lookup=None, rng=None, plan_kw=None,
             check_history=True):
    """engine_mlx.MLXEngine.generate's speculative loop, over the toy: the
    prefill, `pending`, the per-row pick with the extended id history, the
    bail's trip / serial stretch / re-arm, and finish."""
    plan_kw = plan_kw or {}
    spec = sp.Speculator(trunk, head, depth, sampled=params.temperature != 0,
                         lookup=lookup, **plan_kw)
    hidden, row = trunk.prefill(prompt)
    all_ids, gen = list(prompt), []

    def with_history(extra, fn):
        k = len(extra)
        all_ids.extend(extra)
        gen.extend(extra)
        try:
            return fn()
        finally:
            if k:
                del all_ids[-k:]
                del gen[-k:]

    def pick(r, extra):
        return with_history(extra, lambda: sample_next(r, params, rng, prev_ids=all_ids, gen_ids=gen))

    def probs(r, extra):
        return with_history(extra, lambda: sample_probs(r, params, prev_ids=all_ids, gen_ids=gen))

    spec.begin(prompt, hidden if spec.needs_hidden else None)
    pending = [pick(row, [])]
    from_cycle = 0
    logits = None
    while True:
        if spec.drafting:
            tok = pending.pop(0)
        else:
            tok = sample_next(logits, params, rng, prev_ids=all_ids, gen_ids=gen)
        all_ids.append(tok)
        gen.append(tok)
        from_cycle += 1
        if len(gen) == n:
            break
        if spec.drafting and not pending and spec.bailed:
            spec.finish(from_cycle)
            spec.trip()
        elif spec.rearm_due:
            spec.rearm()
        if not spec.drafting:
            if spec.rearm_pending:
                logits = spec.serial_step(tok)
            else:
                logits = trunk.serial(tok)
        elif not pending:
            pending = spec.cycle(tok, pick, n - len(gen), probs=probs, rng=rng)
            from_cycle = 0
            if check_history and head is not None:
                _check_history(trunk, head, spec)
    written = spec.finish(from_cycle) if spec.drafting else len(trunk.cache)
    return gen, spec, written


def _check_history(trunk, head, spec):
    """Claim (3): entries 0..W-2, each from the true hidden (t_p, p) and t_{p+1}."""
    w = spec.written
    assert head.entries == w - 1 or spec.cycles and head.entries == w - 2 and spec._rows == 1
    for p, (tok, pos, nxt) in enumerate(head.entries_log):
        assert (pos, tok) == (p, trunk.cache[p]), f"entry {p} built from hidden ({tok}, {pos})"
        assert nxt == trunk.cache[p + 1], f"entry {p} built from token {nxt}"


PROMPT = [3, 17, 5, 9, 22, 3, 17, 5, 9, 1, 30, 2]
GREEDY = SampleParams(temperature=0.0, max_tokens=60)


# ------------------------------------------------------------ (1) the rule --


def _norm(*vals):
    a = np.array(vals, dtype=np.float32)
    return a / a.sum(axis=-1, keepdims=True)


P = _norm([0.50, 0.20, 0.10, 0.08, 0.05, 0.04, 0.02, 0.01],
          [0.05, 0.05, 0.30, 0.10, 0.25, 0.05, 0.10, 0.10],
          [0.125] * 8)
CASES = {
    "q_equals_p": P[:2].copy(),
    "q_far_from_p": _norm([0.01, 0.02, 0.04, 0.05, 0.08, 0.10, 0.20, 0.50],
                          [0.10, 0.10, 0.05, 0.25, 0.10, 0.30, 0.05, 0.05]),
    "q_zero_where_p_has_mass": _norm([0.0, 0.0, 0.3, 0.3, 0.2, 0.1, 0.1, 0.0],
                                     [0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
    "p_support_inside_q": _norm([1.0] * 8, [1.0] * 8),
}
P_NARROW = _norm([0.6, 0.4, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0.5, 0.3, 0.2, 0, 0], [0.125] * 8)
N_STEPS = 200_000
TV_TOL, TV_TOL_COND = 0.01, 0.015  # tests/test_serving_speculative.py's bounds


def _tv(counts, target):
    emp = counts / counts.sum()
    return 0.5 * float(np.abs(emp - target).sum())


def _run_steps(p, q, n, seed, audit=None):
    rng = np.random.default_rng(seed)
    depth = q.shape[0]
    drafts = [rng.choice(p.shape[1], size=n, p=q[i] / q[i].sum()) for i in range(depth)]
    first, second = np.zeros(p.shape[1]), np.zeros(p.shape[1])
    acc0 = 0
    for t in range(n):
        emitted, m = sp.speculative_sample(p, q, [int(drafts[i][t]) for i in range(depth)], rng,
                                           audit=audit)
        assert len(emitted) == m + 1
        first[emitted[0]] += 1
        if m >= 1:
            acc0 += 1
            second[emitted[1]] += 1
    return first, second, acc0


@pytest.mark.parametrize("name", list(CASES))
def test_the_numpy_rule_emits_the_target_distribution(name):
    p = P_NARROW if name == "p_support_inside_q" else P
    q = CASES[name]
    first, second, acc0 = _run_steps(p, q, N_STEPS, seed=300 + list(CASES).index(name))
    assert _tv(first, p[0]) < TV_TOL, f"{name}: TV(first, p_0) = {_tv(first, p[0]):.4f}"
    assert acc0 > 1000
    assert _tv(second, p[1]) < TV_TOL_COND, f"{name}: TV(second | accepted, p_1) = {_tv(second, p[1]):.4f}"
    if name == "p_support_inside_q":
        assert first[2:].sum() == 0 and second[:3].sum() == 0 and second[6:].sum() == 0


def test_point_mass_rows_are_exact_for_a_lookup():
    """A deterministic proposal (q one-hot at the drafted token) emits p_0
    whatever it drafted: the n-gram lookup's exactness, numerically."""
    rng = np.random.default_rng(9)
    first = np.zeros(8)
    for _ in range(N_STEPS // 2):
        d = [5, 2]  # p_0 gives token 5 a little mass: mostly rejected
        q = np.stack(sp.point_mass_rows(P[0], d))
        emitted, _ = sp.speculative_sample(P, q, d, rng)
        first[emitted[0]] += 1
    assert _tv(first, P[0]) < TV_TOL


def test_breaking_the_decision_breaks_this_rule_and_the_audit_sees_it(monkeypatch):
    """speculative._accept is looked up at call time: accept-everything is a
    wrong rule, the audit's actual rate leaves its expected one, and the
    first-token distribution is q's, not p's."""
    monkeypatch.setattr(speculative, "_accept", lambda u, pi, qi, d: True)
    audit = speculative.SpeculativeAudit()
    q = CASES["q_far_from_p"]
    first, _, _ = _run_steps(P, q, 20_000, seed=7, audit=audit)
    assert audit.actual_rate == 1.0 and audit.expected_rate < 0.5
    assert _tv(first, P[0]) > 0.2


def test_the_numpy_rule_checks_its_row_counts():
    with pytest.raises(ValueError, match="2 drafts need 2 draft rows and 3 target rows"):
        sp.speculative_sample(P[:2], P[:2], [0, 1], np.random.default_rng(0))


# ------------------------------------------------- (2), (3) greedy exactness --


@pytest.mark.parametrize("depth", [1, 2, 4, 7])
@pytest.mark.parametrize("acc", [0.0, 0.5, 0.9, 1.0])
def test_greedy_mtp_equals_serial_and_the_head_history_holds(depth, acc):
    ref = serial_run(ToyTrunk(), PROMPT, GREEDY, 60)
    trunk = ToyTrunk()
    gen, spec, written = spec_run(trunk, ToyHead(trunk, acc), PROMPT, GREEDY, 60, depth=depth,
                                  plan_kw={"bail_floor": 0.0})
    assert gen == ref
    assert written == len(PROMPT) + len(gen) - 1 == len(trunk.cache)
    assert trunk.cache == PROMPT + gen[:-1]
    s = spec.stats()
    assert s["mode"] == "mtp" and s["cycles"] and s["accepted"] <= s["drafted"]
    if acc == 1.0:
        assert s["acceptance"] == 1.0
    # every verify batch inside the depth's window
    assert max(m for _, m in trunk.verifies) <= depth + 1


@pytest.mark.parametrize("n", [1, 2, 3, 5, 9, 17])
def test_every_budget_stops_where_serial_does(n):
    ref = serial_run(ToyTrunk(), PROMPT, GREEDY, n)
    trunk = ToyTrunk()
    gen, _, written = spec_run(trunk, ToyHead(trunk, 0.7), PROMPT, GREEDY, n, depth=4)
    assert gen == ref
    assert trunk.cache == PROMPT + gen[:-1] and written == len(trunk.cache)


def test_greedy_with_penalties_equals_serial():
    """The verify rows' picks see the history the serial loop would have
    had, so penalties stay exact."""
    params = SampleParams(temperature=0.0, max_tokens=60, repetition_penalty=1.4,
                          presence_penalty=0.5, frequency_penalty=0.3)
    ref = serial_run(ToyTrunk(), PROMPT, params, 60)
    trunk = ToyTrunk()
    gen, _, _ = spec_run(trunk, ToyHead(trunk, 0.8), PROMPT, params, 60, depth=4)
    assert gen == ref


def test_ngram_and_chained_equal_serial():
    """The lookup proposes from the context (a repetitive prompt so it
    matches); ngram-only has no head, chained runs both."""
    prompt = [3, 17, 5, 9, 22] * 6
    ref = serial_run(ToyTrunk(seed=4), prompt, GREEDY, 60)
    trunk = ToyTrunk(seed=4)
    gen, spec, _ = spec_run(trunk, None, prompt, GREEDY, 60, depth=5,
                            lookup=ngram.NgramProposer(5, 4, 1))
    assert gen == ref
    assert spec.stats()["mode"] == "ngram" and spec.stats()["lookup"]["asked"]
    trunk = ToyTrunk(seed=4)
    gen, spec, _ = spec_run(trunk, ToyHead(trunk, 0.6), prompt, GREEDY, 60, depth=4,
                            lookup=ngram.NgramProposer(4, 4, 1))
    assert gen == ref
    assert spec.stats()["mode"] == "ngram+mtp"


def test_a_stop_mid_cycle_rewinds_the_cache_to_what_was_emitted():
    """finish(appended) with fewer tokens delivered than the cycle decided:
    the cache and the head go back to them."""
    trunk = ToyTrunk()
    head = ToyHead(trunk, 1.0)
    spec = sp.Speculator(trunk, head, 4)
    hidden, row = trunk.prefill(PROMPT)
    spec.begin(PROMPT, hidden)
    first = int(np.argmax(row))
    emitted = spec.cycle(first, lambda r, e: int(np.argmax(r)), 50)
    assert len(emitted) == 5  # a perfect head: four accepted and the bonus
    # the stop landed after two of them reached the caller: the cache keeps
    # the cycle's own row (`first`) and those two (their KV is there),
    # mtp.Speculator.finish's rule
    written = spec.finish(2)
    assert written == len(PROMPT) + 3 == len(trunk.cache)
    assert trunk.cache == PROMPT + [first] + emitted[:2]
    assert head.entries == written - 1


# ----------------------------------------------- (4) sampled distribution --


def test_sampled_speculation_is_distribution_identical_to_serial():
    """The first two generated tokens, over seeds: the speculative joint
    distribution against the serial one, total variation over the pairs.
    The toy at temperature 1 has a few hundred likely pairs; 6000 runs per
    arm put sampling noise near 0.06, and a wrong rule (accepting every
    draft of a noisy head) lands far above it."""
    params = SampleParams(temperature=1.0, max_tokens=2, top_k=6)
    n = 6000

    def joint(fn):
        counts = {}
        for s in range(n):
            pair = tuple(fn(np.random.default_rng(10_000 + s)))
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    serial = joint(lambda rng: serial_run(ToyTrunk(seed=2), PROMPT, params, 2, rng))

    def spec_pair(rng):
        trunk = ToyTrunk(seed=2)
        gen, _, _ = spec_run(trunk, ToyHead(trunk, 0.5, seed=int(rng.integers(1 << 30))), PROMPT,
                             params, 2, depth=3, rng=rng, check_history=False)
        return gen

    spec = joint(spec_pair)
    keys = set(serial) | set(spec)
    tv = 0.5 * sum(abs(serial.get(k, 0) - spec.get(k, 0)) / n for k in keys)
    assert tv < 0.09, f"TV(spec pairs, serial pairs) = {tv:.3f}"


def test_sampled_cycles_audit_clean():
    params = SampleParams(temperature=0.8, max_tokens=80, top_p=0.9)
    trunk = ToyTrunk(seed=3)
    gen, spec, _ = spec_run(trunk, ToyHead(trunk, 0.7), PROMPT, params, 80, depth=4,
                            rng=np.random.default_rng(1))
    s = spec.stats()
    assert len(gen) == 80 and s["sampled"] and s["audit"]["decided"]
    assert s["audit"]["violations"] == 0


# ------------------------------------------------------ (5) bail, re-arm --


def test_a_bad_head_trips_the_bail_and_re_arms_with_its_history_intact():
    ref = serial_run(ToyTrunk(), PROMPT, GREEDY, 200)
    trunk = ToyTrunk()
    head = ToyHead(trunk, 0.0)
    gen, spec, _ = spec_run(trunk, head, PROMPT, GREEDY, 200, depth=4,
                            plan_kw={"bail_window": 16, "bail_floor": 0.5, "rearm": 20})
    assert gen == ref
    s = spec.stats()
    assert s["bailed"] and s["trips"] >= 2 and s["rearms"] >= 1
    _check_history(trunk, head, spec) if spec.drafting else None


def test_the_latch_keeps_the_rest_serial():
    ref = serial_run(ToyTrunk(), PROMPT, GREEDY, 120)
    trunk = ToyTrunk()
    gen, spec, _ = spec_run(trunk, ToyHead(trunk, 0.0), PROMPT, GREEDY, 120, depth=4,
                            plan_kw={"bail_window": 16, "bail_floor": 0.5, "rearm": 0})
    assert gen == ref
    s = spec.stats()
    assert s["trips"] == 1 and s["rearms"] == 0 and s["serial_at_end"]


# --------------------------------------------------------------- (6) plan --


def test_the_plan_resolves_drinkme_spec_as_the_torch_engine_does(monkeypatch):
    for env, head, mode in [(None, True, "mtp"), (None, False, "ngram"), ("off", True, "off"),
                            ("mtp", False, "off"), ("ngram", True, "ngram"),
                            ("ngram+mtp", True, "ngram+mtp"), ("ngram+mtp", False, "ngram")]:
        if env is None:
            monkeypatch.delenv("DRINKME_SPEC", raising=False)
        else:
            monkeypatch.setenv("DRINKME_SPEC", env)
        plan = sp.plan_from_env(head, 7)
        assert plan.mode == mode, (env, head)
        if mode in ("mtp", "ngram+mtp"):
            assert plan.depth == spec_env.DEFAULT_DEPTH


def test_off_and_constrained_requests_decode_serially(monkeypatch):
    monkeypatch.setenv("DRINKME_SPEC", "off")
    assert sp.maybe_speculate(ToyTrunk(), None, GREEDY, sp.plan_from_env(True, 7)) is None
    monkeypatch.setenv("DRINKME_SPEC", "mtp")
    plan = sp.plan_from_env(True, 7)
    constrained = SampleParams(temperature=0.0, max_tokens=8, output_schema={"type": "object"})
    assert sp.maybe_speculate(ToyTrunk(), object(), constrained, plan) is None
    assert sp.maybe_speculate(ToyTrunk(), object(), GREEDY, plan).mode == "mtp"


def test_a_pinned_depth_past_the_ceiling_is_held_to_it_and_said(monkeypatch, capsys):
    monkeypatch.setenv("DRINKME_MTP_DEPTH", "9")
    monkeypatch.delenv("DRINKME_SPEC", raising=False)
    spec_env._warned.discard("deepk")
    plan = sp.plan_from_env(True, 7, lambda k: f"depth {k} is past the window.")
    assert plan.depth == 7
    assert "depth 9 is past the window. Using depth 7." in capsys.readouterr().err
    # without a caller's line, the reader says it in its own words
    spec_env._warned.discard("deepk")
    assert sp.plan_from_env(True, 7).depth == 7
    assert "DRINKME_MTP_DEPTH=9 is past this engine's deepest draft depth, 7" in capsys.readouterr().err


def test_the_summary_line_reads_the_stats():
    trunk = ToyTrunk()
    gen, spec, _ = spec_run(trunk, ToyHead(trunk, 0.9), PROMPT, GREEDY, 40)
    line = sp.summary_line(spec.stats(), len(gen))
    assert line.startswith("[drinkme.spec] mtp: 40 tokens in ") and "drafts accepted" in line
