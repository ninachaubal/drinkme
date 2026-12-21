"""The prefix cache on the MLX engine (serving/engine_mlx.py's PREFIX CACHE,
serving/prefix_mlx.py), over the two toys the mlx lane already builds: the
dense Qwen3 (bench/radix_mlx_toy_build.py: every layer a KVCache) and the
hybrid Qwen3.5 with its MTP head (bench/mtp_mlx_toy_build.py: GatedDeltaNet
layers between the attention ones). mlx is needed; the toys' builds need
torch (the Mac's metal lane carries it) or the prebuilt toys the two
variables name. CPU mlx runs the reference path, Metal the fused one; every
claim here holds on either.

Claims:
  (1) --prefix-slots 0 is the per-request cache this engine always had:
      every request's picks and the logits rows they were decided from are
      a fresh-cache, one-forward greedy loop's, bit for bit, and nothing is
      reused or kept;
  (2) with the cache on, a cold request on a dense Qwen3 is that same loop
      bit for bit (no checkpoints, no split); on the hybrid family it is
      the loop with the prefill split at its checkpoint positions
      (ctx_checkpoints.positions), bit for bit;
  (3) a prompt that EXTENDS a slot prefills only its suffix, and the
      request is a cold one whose prefill was split at the reuse point (and
      at the hybrid's checkpoints), bit for bit — warm and cold differ by
      reduction order and nothing else;
  (4) a prompt that PARTS from a slot is served up to the shared prefix: by
      length on the dense toy, from the context checkpoint at the last user
      message's start on the hybrid (the shared system prompt), and the
      restored request is again a split cold one, bit for bit;
  (5) N slots keep N conversations, the least recently used is evicted, an
      untouched slot is filled before a live one is, the metrics count each
      outcome, reset_prefix_cache and an exception mid-request leave the
      next request cold;
  (6) prefix_mlx: a checkpoint is the linear layers' arrays by reference,
      untouched by the cache moving on, restored exactly, and its bytes are
      engine_mlx.checkpoint_bytes — the figure the fit check charges;
  (7) the MTP head's KV goes with the slot: mtp_mlx.HeadKV with no hole is
      mlx-lm's KVCache bit for bit, its holes are bookkept, and greedy
      speculation over a reused prefix agrees with the serial loop over the
      same reuse (or forks at a near-tie, tests/test_mtp_mlx.py's rule).
"""

import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

try:  # the toys' builds
    import torch
except ImportError:  # pragma: no cover
    torch = None

from drinkme.serving import ctx_checkpoints, metrics  # noqa: E402
from drinkme.serving import engine_mlx as E  # noqa: E402
from drinkme.serving.engine import GenerationRequest, SampleParams, complete  # noqa: E402

BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")
DENSE_ENV, HYBRID_ENV = "DRINKME_RADIX_MLX_TOY", "DRINKME_MTP_MLX_TOY"
DEFAULT_EPS_ULPS = 4096.0  # tests/spec_agree.py's

SYSTEM = ("alpha beta gamma delta epsilon zeta the quick brown fox jumps over the lazy dog "
          "hello world alpha beta gamma delta")
Q1, Q2, Q3 = "hello world the quick brown fox", "the lazy dog jumps over", "gamma delta zeta"


def _toy(env: str, builder: str, fn: str, tmp_path_factory):
    root = os.environ.get(env)
    if root and os.path.isdir(os.path.join(root, "pack")):
        return os.path.join(root, "model"), os.path.join(root, "pack")
    if torch is None:
        pytest.skip(f"no torch to build the toy and {env} names none (bench/{builder}.py)")
    sys.path.insert(0, BENCH_DIR)
    build = getattr(__import__(builder), fn)
    d = tmp_path_factory.mktemp(builder)
    return build(str(d / "model"), str(d / "pack"))


@pytest.fixture(scope="module")
def dense_toy(tmp_path_factory):
    return _toy(DENSE_ENV, "radix_mlx_toy_build", "build_toy_qwen3", tmp_path_factory)


@pytest.fixture(scope="module")
def hybrid_toy(tmp_path_factory):
    return _toy(HYBRID_ENV, "mtp_mlx_toy_build", "build_toy_qwen3_5", tmp_path_factory)


@pytest.fixture
def load(dense_toy, hybrid_toy, monkeypatch):
    """load(kind, slots, spec="off", ckpts=None) -> a compressed engine over
    that toy on this machine's default path, speculation as asked
    (DRINKME_SPEC; the plan is read at the first request)."""
    monkeypatch.delenv("DRINKME_PREFIX_SLOTS", raising=False)
    monkeypatch.delenv("DRINKME_CTX_CHECKPOINTS", raising=False)

    def make(kind, slots, spec="off", ckpts=None):
        model_dir, pack_dir = dense_toy if kind == "dense" else hybrid_toy
        monkeypatch.setenv("DRINKME_SPEC", spec)
        eng = E.load_compressed_mlx(model_dir, None, pack_dir, snap=model_dir,
                                    prefix_slots=slots, n_ctx_checkpoints=ckpts)
        eng._spec_plan = None
        return eng

    return make


class PosTap:
    """engine_mlx.sample_next wrapped, keyed by generated position
    (len(gen_ids)): a speculative verify asks once per row, and the last
    ask at a position is the pick (tests/test_mtp_mlx.py's Tap)."""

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


def top2_margin_ulps(row) -> float:
    """spec_agree.top2_margin_ulps over a numpy row."""
    top = np.sort(np.asarray(row, dtype=np.float32))[-2:]
    gap = abs(float(top[1]) - float(top[0]))
    ulp = 2.0 ** (np.floor(np.log2(max(abs(float(top[1])), 1.0))) - 23)
    return gap / ulp


class Tap:
    """engine_mlx.sample_next wrapped: every pick and the logits row it was
    decided from, in order (the serial loop calls it once per token)."""

    def __init__(self, monkeypatch):
        self.picks, self.rows = [], []
        real = E.sample_next

        def rec(logits, params, rng, prev_ids=None, gen_ids=None):
            t = real(logits, params, rng, prev_ids=prev_ids, gen_ids=gen_ids)
            self.picks.append(t)
            self.rows.append(np.array(logits, dtype=np.float32, copy=True))
            return t

        monkeypatch.setattr(E, "sample_next", rec)

    def take(self):
        out = self.picks, self.rows
        self.picks, self.rows = [], []
        return out


def ask(eng, msgs, n=8):
    return complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n)))


def chat(*turns):
    """[system, user, assistant, user, ...] messages from alternating texts."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for i, t in enumerate(turns):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
    return msgs


def plain(model, ids, n_new, spans=(), cache=None, start=0):
    """The engine's serial loop restated: `cache` (fresh when None) holding
    ids[:start], ids[start:] prefilled as one forward per span ending at each
    of `spans` and at len(ids) — the cache's states evaluated after each, as
    engine_mlx.MLXEngine._prefill does — then greedy M = 1 steps. Returns
    the picks and the rows they were decided from."""
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model) if cache is None else cache
    n = len(ids)
    a = start
    for b in sorted({p for p in spans if start < p < n} | {n}):
        if b < n:
            E.forward_hidden(model, mx.array([ids[a:b]], dtype=mx.int32), cache)
            mx.eval([c.state for c in cache])
        else:
            row = E.last_row_logits(model, ids[a:b], cache)
            mx.eval(row)
            row = np.array(row)
        a = b
    picks, rows = [], []
    for i in range(n_new):
        rows.append(row)
        picks.append(int(np.argmax(row)))
        if i + 1 < n_new:
            row = E.last_row_logits(model, [picks[-1]], cache)
            mx.eval(row)
            row = np.array(row)
    return picks, rows


def bitwise(got_rows, want_rows):
    assert len(got_rows) <= len(want_rows)
    for i, (a, b) in enumerate(zip(got_rows, want_rows)):
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), f"row {i}"


def stops(eng, msgs, ids, start):
    """The checkpoint positions the engine's prefill ends a span at."""
    req = GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=1))
    return ctx_checkpoints.positions(len(ids), start, user=eng._last_user_start(req, ids))


def events():
    snap = metrics.SLOT_EVENTS.snapshot()
    return {e: snap.get(metrics._key({"event": e}), 0)
            for e in ("hit", "restore", "miss", "evict")}


def host(x) -> np.ndarray:
    """An mx array's bits on the host (bf16 as its uint16 pattern)."""
    return np.array(x.view(mx.uint16)) if x.dtype == mx.bfloat16 else np.array(x)


def bumped(before):
    now = events()
    return {k: now[k] - before[k] for k in now if now[k] != before[k]}


# ------------------------------------------------------- (1) the cache off --


@pytest.mark.parametrize("kind", ["dense", "hybrid"])
def test_slots_off_is_the_per_request_cache_bit_for_bit(kind, load, monkeypatch):
    eng = load(kind, 0)
    assert eng.prefix_cache_state() == {"slots": 0} and not eng._reuse
    tap = Tap(monkeypatch)
    msgs = chat(Q1)
    ids = eng.tokenize(messages=msgs)
    want_picks, want_rows = plain(eng.model, ids, 8)
    for _ in range(2):  # the second request is the first, again: nothing kept
        res = ask(eng, msgs)
        picks, rows = tap.take()
        assert res.cached_tokens == 0
        assert picks == want_picks[:len(picks)] and len(picks) == res.completion_tokens
        bitwise(rows, want_rows)
        assert eng._slots[0].cache is None


# ------------------------------------------------------- (2) a cold request --


def test_a_cold_dense_request_with_the_cache_on_is_the_slots_off_request(load, monkeypatch):
    eng = load("dense", 1)
    assert eng._reuse and eng._ckpt_max == 32 and not eng._ckpt_take  # rewinds by length
    tap = Tap(monkeypatch)
    msgs = chat(Q1)
    ids = eng.tokenize(messages=msgs)
    res = ask(eng, msgs)
    picks, rows = tap.take()
    want_picks, want_rows = plain(eng.model, ids, 8)
    assert res.cached_tokens == 0 and picks == want_picks[:len(picks)]
    bitwise(rows, want_rows)
    slot = eng._slots[0]
    assert slot.ids == (ids + picks)[:len(slot.ids)] and len(slot.ids) >= len(ids)


def test_a_cold_hybrid_request_is_split_at_its_checkpoints(load, monkeypatch):
    eng = load("hybrid", 1)
    assert eng._ckpt_take
    tap = Tap(monkeypatch)
    msgs = chat(Q1)
    ids = eng.tokenize(messages=msgs)
    at = stops(eng, msgs, ids, 0)
    assert len(ids) in at and len(at) >= 2  # n_prompt - 4 and n_prompt at least
    res = ask(eng, msgs)
    picks, rows = tap.take()
    want_picks, want_rows = plain(eng.model, ids, 8, spans=at)
    assert picks == want_picks[:len(picks)]
    bitwise(rows, want_rows)
    assert eng._slots[0].ckpts.positions() == [p for p in at if p >= 1]


# --------------------------------------------------- (3) a prompt extends --


@pytest.mark.parametrize("kind", ["dense", "hybrid"])
def test_an_extending_prompt_prefills_its_suffix_and_is_a_split_cold_request(kind, load,
                                                                            monkeypatch):
    eng = load(kind, 1)
    tap = Tap(monkeypatch)
    first = chat(Q1)
    ids1 = eng.tokenize(messages=first)
    before = events()
    r1 = ask(eng, first, n=1)  # the one token is sampled, never written: the slot holds ids1
    assert eng._slots[0].ids == ids1 and r1.cached_tokens == 0
    tap.take()
    second = chat(Q1, "zeta zeta", Q2)
    ids2 = eng.tokenize(messages=second)
    assert ids2[:len(ids1)] == ids1
    r2 = ask(eng, second)
    picks, rows = tap.take()
    assert r2.cached_tokens == len(ids1)
    assert bumped(before) == {"miss": 1, "hit": 1}
    spans = [len(ids1)]
    if kind == "hybrid":
        spans += stops(eng, first, ids1, 0) + stops(eng, second, ids2, len(ids1))
    want_picks, want_rows = plain(eng.model, ids2, 8, spans=spans)
    assert picks == want_picks[:len(picks)]
    bitwise(rows, want_rows)


def test_a_turn_reuses_the_reply_the_model_wrote(load):
    """The agent's case: the next turn resends the history with the reply
    in it, and the slot holds the prompt AND the generated tokens, so only
    what follows the reply prefills (the toy's template renders a reply
    back as its ids)."""
    eng = load("dense", 1)
    first = chat(Q1)
    r1 = ask(eng, first, n=6)
    held = list(eng._slots[0].ids)
    second = chat(Q1, r1.text, Q2)
    ids2 = eng.tokenize(messages=second)
    r2 = ask(eng, second)
    assert r2.cached_tokens >= len(eng.tokenize(messages=first))
    assert r2.cached_tokens == min(common_prefix(held, ids2), len(ids2) - 1)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# --------------------------------------------------- (4) a prompt parts --


def test_a_dense_prompt_that_parts_rewinds_by_length(load, monkeypatch):
    eng = load("dense", 1)
    tap = Tap(monkeypatch)
    first, other = chat(Q1), chat(Q3)
    ids1, ids2 = eng.tokenize(messages=first), eng.tokenize(messages=other)
    lcp = common_prefix(ids1, ids2)
    assert 0.1 * len(ids2) < lcp < len(ids1)  # the shared system prompt
    ask(eng, first)
    tap.take()
    held = list(eng._slots[0].ids)
    before = events()
    r2 = ask(eng, other)
    picks, rows = tap.take()
    assert r2.cached_tokens == lcp and bumped(before) == {"restore": 1}
    # the rows below lcp are the first request's: its prefill, then its decode steps
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(eng.model)
    plain(eng.model, ids1, len(held) - len(ids1) + 1, cache=cache)
    for c in cache:
        c.trim(c.offset - lcp)
    want_picks, want_rows = plain(eng.model, ids2, 8, cache=cache, start=lcp)
    assert picks == want_picks[:len(picks)]
    bitwise(rows, want_rows)


def test_a_hybrid_prompt_that_parts_restores_the_checkpoint_at_the_user_message(load,
                                                                               monkeypatch):
    """A new conversation over the same system prompt: the slot's checkpoint
    at the last user message's start (ctx_checkpoints.positions' `user`)
    is where it parts, and the restored request is a cold one split there
    (the first request's span [0, user) and this one's spans after it)."""
    eng = load("hybrid", 1)
    tap = Tap(monkeypatch)
    first, other = chat(Q1), chat(Q3)
    ids1, ids2 = eng.tokenize(messages=first), eng.tokenize(messages=other)
    user = eng._last_user_start(GenerationRequest(first, SampleParams()), ids1)
    assert user is not None and user == eng._last_user_start(
        GenerationRequest(other, SampleParams()), ids2)
    lcp = common_prefix(ids1, ids2)
    assert user < lcp < user + 4  # the system prompt and the user turn's opening
    ask(eng, first)
    tap.take()
    assert user in eng._slots[0].ckpts.positions()
    assert all(p == user or p > lcp for p in eng._slots[0].ckpts.positions())
    before = events()
    r2 = ask(eng, other)
    picks, rows = tap.take()
    assert r2.cached_tokens == user and bumped(before) == {"restore": 1}
    want_picks, want_rows = plain(eng.model, ids2, 8,
                                  spans=[user] + stops(eng, other, ids2, user))
    assert picks == want_picks[:len(picks)]
    bitwise(rows, want_rows)
    assert eng._slots[0].ckpts.positions()[0] == user  # kept: at or below the reuse point


def test_without_checkpoints_a_hybrid_slot_is_reused_only_when_extended(load):
    eng = load("hybrid", 1, ckpts=0)
    assert eng._ckpt_off == "--ctx-checkpoints 0" and not eng._ckpt_take
    ask(eng, chat(Q1))
    assert len(eng._slots[0].ckpts) == 0
    assert ask(eng, chat(Q3)).cached_tokens == 0  # parts: a full prefill
    r1 = ask(eng, chat(Q1), n=1)
    ids1 = eng.tokenize(messages=chat(Q1))
    assert r1.cached_tokens == 0 and eng._slots[0].ids == ids1
    assert ask(eng, chat(Q1, "zeta", Q2)).cached_tokens == len(ids1)  # extends: reused


# ----------------------------------------------- (5) slots and their life --


def test_n_slots_keep_n_conversations_and_evict_the_least_recently_used(load):
    """Three conversations whose renders share no first token (system,
    user, assistant): two slots keep two of them warm, a third evicts the
    least recently used, and an untouched slot fills before a live one."""
    eng = load("dense", 2)
    a = chat(Q1)
    b = [{"role": "user", "content": Q2}]
    c = [{"role": "assistant", "content": Q3}, {"role": "user", "content": Q1}]
    before = events()
    ask(eng, a)
    ask(eng, b)  # shares nothing with A's slot: the untouched one
    assert bumped(before) == {"miss": 2}
    assert [len(s.ids) > 0 for s in eng._slots] == [True, True]
    before = events()
    assert ask(eng, chat(Q1, "zeta", Q2)).cached_tokens > 0  # A, warm
    assert ask(eng, [{"role": "user", "content": Q2 + " zeta"}]).cached_tokens > 0  # B, warm
    assert bumped(before) == {"restore": 2}
    before = events()
    ask(eng, c)  # neither serves it: the least recently used (A's) goes
    assert bumped(before) == {"evict": 1}
    assert ask(eng, [{"role": "user", "content": Q2 + " zeta zeta"}]).cached_tokens > 0  # B kept
    assert ask(eng, chat(Q1, "zeta", Q2)).cached_tokens == 0  # A was evicted
    one = load("dense", 1)
    ask(one, a)
    ask(one, b)
    assert ask(one, chat(Q1, "zeta", Q2)).cached_tokens == 0  # one slot: B evicted A


def test_reset_and_a_failed_request_leave_the_next_request_cold(load, monkeypatch):
    eng = load("dense", 1)
    msgs = chat(Q1)
    ask(eng, msgs)
    assert ask(eng, msgs).cached_tokens == len(eng.tokenize(messages=msgs)) - 1  # a repeat
    eng.reset_prefix_cache()
    assert all(s.cache is None and not s.ids for s in eng._slots)
    assert ask(eng, msgs).cached_tokens == 0
    real, calls = E.last_row_logits, []

    def flaky(model, ids, cache=None):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("a forward failed")
        return real(model, ids, cache)

    monkeypatch.setattr(E, "last_row_logits", flaky)
    with pytest.raises(RuntimeError, match="a forward failed"):
        ask(eng, msgs)
    assert eng._slots[0].ids == []  # invalid, never lying
    monkeypatch.setattr(E, "last_row_logits", real)
    assert ask(eng, msgs).cached_tokens == 0


# ------------------------------------------------- (6) prefix_mlx itself --


def test_a_checkpoint_is_the_linear_states_by_reference_and_restores_exactly(load):
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving import prefix_mlx

    eng = load("hybrid", 1)
    ids = eng.tokenize(messages=chat(Q1, "zeta", Q2))
    cache = make_prompt_cache(eng.model)
    assert prefix_mlx.rewinds_freely(cache) and prefix_mlx.needs_checkpoints(cache)
    assert prefix_mlx.kinds(cache).count(ctx_checkpoints.LINEAR) == 2
    a, b = len(ids) // 2, len(ids)

    def run(x, y):
        E.forward_hidden(eng.model, mx.array([ids[x:y]], dtype=mx.int32), cache)
        mx.eval([c.state for c in cache])

    run(0, a)
    ck = prefix_mlx.snapshot(cache, task=1)
    assert ck.n == a == prefix_mlx.length(cache)
    assert ck.nbytes == E.checkpoint_bytes(eng.config) == E.state_bytes(eng.config)
    kept = {i: [host(x) for x in st] for i, st in ck.layers.items()}
    assert not prefix_mlx.rewinds_freely(cache)
    with pytest.raises(ValueError, match="cannot rewind"):
        prefix_mlx.rewind(cache, a - 1)
    run(a, b)
    after = {i: [host(x) for x in cache[i].cache] for i in ck.layers}
    for i in ck.layers:  # the cache moved on; the snapshot did not
        assert all(np.array_equal(host(x), k) for x, k in zip(ck.layers[i], kept[i]))
        assert not all(np.array_equal(x, k) for x, k in zip(after[i], kept[i]))
    prefix_mlx.restore(cache, ck)
    assert prefix_mlx.length(cache) == a
    assert all(cache[i].cache[j] is ck.layers[i][j] for i in ck.layers for j in (0, 1))
    run(a, b)
    for i in ck.layers:  # the same span from the same state: the same state
        assert all(np.array_equal(host(x), y) for x, y in zip(cache[i].cache, after[i]))


def test_a_dense_cache_rewinds_by_length(load):
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving import prefix_mlx

    eng = load("dense", 1)
    ids = eng.tokenize(messages=chat(Q1))
    cache = make_prompt_cache(eng.model)
    assert not prefix_mlx.needs_checkpoints(cache) and prefix_mlx.supported(cache)
    mx.eval(E.last_row_logits(eng.model, ids, cache))
    assert prefix_mlx.rewinds_freely(cache)
    prefix_mlx.rewind(cache, 5)
    assert prefix_mlx.length(cache) == 5
    with pytest.raises(ValueError, match="cannot rewind"):
        prefix_mlx.rewind(cache, 6)


# ------------------------------------------------ (7) the MTP head's KV --


def test_a_head_kv_without_a_hole_is_mlx_lms_kvcache(load):
    from mlx_lm.models.cache import KVCache

    from drinkme.serving import mtp_mlx

    eng = load("hybrid", 1, spec="mtp")
    head = eng.mtp_head
    assert head is not None
    hid = mx.random.normal((1, 12, eng.model.args.hidden_size)).astype(mx.bfloat16)
    toks = mx.array([[3 + i for i in range(12)]], dtype=mx.int32)
    outs = {}
    for name in ("kv", "headkv"):
        head.reset()
        if name == "headkv":
            head.adopt(None, 0)
        o1 = head.run([hid[:, :8]], toks[:, :8], 0)
        head.crop(3)
        o2 = head.run([hid[:, 5:12]], toks[:, 5:12], 5)
        mx.eval(o1, o2)
        outs[name] = (np.array(o1.astype(mx.float32)), np.array(o2.astype(mx.float32)))
        assert head.entries == 12
    assert type(head.cache) is mtp_mlx.headkv_class() and isinstance(head.cache, KVCache)
    for x, y in zip(outs["kv"], outs["headkv"]):
        assert np.array_equal(x, y)
    h = head.history()
    h.keep_below(4)
    assert (h.rows, h.spans, h.offset) == (4, [[0, 4]], 4)
    head.adopt(h, 9)  # entries 4..8 a hole: the next entry is 9
    assert head.entries == 9 and head.cache.rows == 4
    head.run([hid[:, :2]], toks[:, :2], 9)
    assert head.cache.spans == [[0, 4], [9, 11]] and head.cache.rows == 6
    head.crop(1)
    assert head.cache.spans == [[0, 4], [9, 10]] and head.entries == 10
    with pytest.raises(RuntimeError, match="crosses a hole"):
        head.cache.trim(2)


def test_a_slot_kept_on_one_thread_serves_a_request_on_another(load):
    """`drinkme serve` loads on its main thread and runs each connection on
    a thread of its own, and an unevaluated mlx graph belongs to the stream
    of the thread that built it. Two such graphs crossed threads, and a
    request that ran the MTP head over a reused prefix failed with "There
    is no Stream(gpu, N) in current thread" (bench/serve_dialect_smoke.py's
    streamed probes on the M6, Qwen3.5-9B and Ornith-1.5-9B): a
    RadixLinear's padded palette from the load (gemv_radix.resident; the
    main-thread warm-up evaluated the trunk's, never the head's), and what
    a speculative request's slot kept (the GatedDeltaNet conv windows of
    the verify's rewind, the head KV of its last head.run; _keep_slot).
    The warm-up runs on this thread, as serve's does; turn 1 on another; a
    prompt that extends its slot and one that parts from it on two more."""
    import threading

    from drinkme.serving import prefix_mlx

    eng = load("hybrid", 1, spec="mtp")
    ask(eng, chat(Q3), n=2)

    def on_a_thread(msgs, n):
        out = {}

        def run():
            try:
                out["r"] = ask(eng, msgs, n=n)
            except BaseException as e:  # noqa: BLE001 — re-raised on this thread
                out["e"] = e

        t = threading.Thread(target=run)
        t.start()
        t.join()
        if "e" in out:
            raise out["e"]
        return out["r"]

    r1 = on_a_thread(chat(Q1), 16)
    assert eng.last_spec_stats["cycles"] > 0
    slot = eng._slots[0]
    assert slot.head is not None and len(prefix_mlx.held_arrays(slot.cache, slot.head)) > 2
    r2 = on_a_thread(chat(Q1, r1.text, Q2), 16)
    assert r2.cached_tokens > 0
    before = events()
    r3 = on_a_thread(chat(Q3), 8)
    assert r3.cached_tokens > 0 and bumped(before).get("restore") == 1


def test_greedy_speculation_over_a_reused_prefix_agrees_with_the_serial_loop(load, monkeypatch):
    """Turn 2 of a conversation reuses turn 1's slot, the head resumes over
    the KV its slot kept, and the greedy stream is the serial loop's over
    the same reuse — or forks at a near-tie of either loop's decision row
    (tests/test_mtp_mlx.py's criterion)."""
    runs = {}
    for spec in ("off", "mtp"):
        eng = load("hybrid", 1, spec=spec)
        r1 = ask(eng, chat(Q1), n=12)
        if spec == "mtp":
            head = eng._slots[0].head
            assert head is not None and head.entries > 0
        tap = PosTap(monkeypatch)
        res = ask(eng, chat(Q1, r1.text, Q2), n=32)
        assert res.cached_tokens > 0
        if spec == "mtp":
            s = eng.last_spec_stats
            assert s and s["mode"] == "mtp" and s["cycles"] > 0
            assert eng._slots[0].head.offset > res.cached_tokens
        runs[spec] = (r1.text, tap.ids(), dict(tap.rows))
    (t_off, a_ids, a_rows), (t_mtp, b_ids, b_rows) = runs["off"], runs["mtp"]
    if t_off != t_mtp:
        pytest.skip("turn 1 itself forked between the loops (a near-tie there is "
                    "tests/test_mtp_mlx.py's claim); turn 2's prompts differ")
    fork = next((i for i, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y), None)
    if fork is not None:
        margin = min(top2_margin_ulps(r[fork]) for r in (a_rows, b_rows) if fork in r)
        assert margin < DEFAULT_EPS_ULPS, (
            f"fork at {fork}: {a_ids[fork]} vs {b_ids[fork]}, top-2 margin {margin:.1f} ULPs")
