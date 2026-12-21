"""Speculative decoding on the MLX engine: the accept/commit state machine,
in numpy and plain python. It imports neither mlx nor torch, so its logic
is tested on any machine (tests/test_speculator_np.py, over a numpy toy
model); the half that runs a model is serving/mtp_mlx.py.

The state machine is serving/mtp.py's Speculator restated for the MLX
engine (serving/engine_mlx.py), which has no images, no CUDA graphs and no
chunked prefill, so the parts of the torch one that exist for those are not
here. Without a prefix slot the head's KV holds entries 0..W-2 of THIS
request, contiguous, and is dropped with the request; with one, `begin`
starts the head at the reuse point over the history the slot kept
(mtp_mlx.HeadKV, which may have holes), and the engine keeps what the
request leaves for the next one. What is the same, by construction:

  * the cycle: draft k tokens (the checkpoint's MTP head, or serving/
    ngram.py's lookup, or the lookup first and the head for the cycles it
    misses), run the trunk ONCE over the k+1 rows [last token, d_0 ..
    d_{k-1}], keep the longest prefix the trunk agrees with, emit m
    accepted drafts plus one token of the trunk's own, rewind every cache
    surface to the m + 1 rows kept;
  * greedy: the trunk's pick at each row goes through the engine's own
    sampler (`pick`, with the id history the serial loop would have had,
    so penalties are exact); a batched verify and a serial step can round
    differently, so a greedy stream agrees with the serial loop except at
    near-ties (tests/spec_agree.py's criterion, bench/agreement.py's);
  * sampled (temperature > 0): rejection sampling, serving/speculative.py's
    rule and its decision function (`speculative._accept`, so a test that
    breaks the rule breaks it here too) restated over numpy rows and the
    request's np.random.Generator — every emitted token is distributed as
    the serial sampler's, for any draft;
  * the head's history: the cycle keeps the entry built from the trunk's
    own hidden state and rebuilds the accepted entries from the verify's
    TRUE hidden states, so the head attends over what it was trained on;
  * the adaptive bail and its re-arm (mtp.py's module docstring), with
    spec_env's knobs, the acceptance audit on the sampled path, and the
    same stats() dict the bench's speculation pass reads.

The engine hands this module two objects (serving/mtp_mlx.py's):

  target  verify(rows, w) -> (hidden, logits): the trunk over `rows` (an
          opaque [1, M] token batch) at positions w..w+M-1 against a cache
          holding 0..w-1, the post-norm hidden states (opaque, sliced
          [:, a:b]) and the logits as a float32 numpy [M, V];
          rewind(keep): every cache surface to the first `keep` rows of the
          LAST verify (absolute: calling it again with a smaller keep is
          the stop-mid-cycle rewind); step(token, w) -> (hidden, logits
          row): the serial M = 1 decode step, hidden kept;
          rows(ids) / tolist(rows): host ints <-> the opaque batch.
  head    entries; reset(); crop(n); run(pieces, rows, first): the head over
          entries first.. (pieces: hidden slices, concatenated along the
          row axis); draft(h, token, first, k) -> rows [token, d_0 ..];
          draft_sampled(h, token, first, k, propose) -> (rows, q rows);
          adopt(history, start): the head's KV starts at entry `start` over
          a prefix slot's `history` (only asked for with start > 0 or a
          history: a request with neither calls reset(), as it always did).
"""

from __future__ import annotations

import sys

import numpy as np

from . import metrics, ngram, spec_env, speculative
from .sampling_np import draw
from .speculative import AcceptanceWindow, SpeculativeAudit

# ----------------------------------------------------------- the accept rule --


def speculative_sample(p, q, drafts: list[int], rng, audit=None) -> tuple[list[int], int]:
    """serving/speculative.speculative_sample over numpy rows: decide one
    draft/verify cycle. `p` holds depth + 1 target rows (row i conditioned
    on drafts 0..i-1 accepted), `q` the depth rows the drafts were drawn
    from, `rng` the request's np.random.Generator. Accept draft i iff
    u_i * q_i[d_i] < p_i[d_i] (speculative._accept, looked up at call time);
    at the first rejection emit one token from the normalised residual
    max(0, p_i - q_i) (p_i itself when that is empty — measure zero, the
    torch rule's fallback); with every draft accepted, a bonus token from
    p_depth. One uniform per draft position is drawn up front, as the torch
    rule draws them. Returns (emitted, accepted): accepted + 1 tokens."""
    depth = len(drafts)
    if len(q) != depth or len(p) != depth + 1:
        raise ValueError(f"speculative_sample: {depth} drafts need {depth} draft "
                         f"rows and {depth + 1} target rows, got {len(q)} and {len(p)}")
    u = rng.random(depth) if depth else None
    for i, d in enumerate(drafts):
        pi, qi = p[i], q[i]
        accept = speculative._accept(u[i], pi, qi, d)
        if audit is not None:
            audit.observe(float(np.minimum(pi, qi).sum()), accept)
        if accept:
            continue
        resid = np.clip(pi - qi, 0.0, None)
        total = float(resid.sum())
        if not total > 0:
            resid, total = pi, float(pi.sum())
        tok = draw(resid / total, rng)
        if audit is not None:
            audit.observe_resample(pi, qi, tok)
        return [*drafts[:i], tok], i
    tok = draw(p[depth], rng)
    if audit is not None:
        audit.observe_bonus(p[depth], tok)
    return [*drafts, tok], depth


def point_mass_rows(like: np.ndarray, drafts: list[int]) -> list[np.ndarray]:
    """speculative.point_mass_rows over numpy: the q rows of a DETERMINISTIC
    proposer (the n-gram lookup), one-hot at each drafted token, shaped
    like a target row. Substituted into the rule above they are the
    theorem's own rule with a legal q (speculative.point_mass_rows'
    docstring carries the argument)."""
    rows = []
    for d in drafts:
        r = np.zeros_like(like)
        r[d] = 1
        rows.append(r)
    return rows


# --------------------------------------------------------------- the audit --

_AUDIT_CUMULATIVE = SpeculativeAudit()  # every sampled cycle this process serves
_AUDIT_PRINT_EVERY = 50
_audit_cycles = 0


def _audit_enabled() -> bool:
    import os

    return os.environ.get("DRINKME_SPEC_AUDIT") != "0"


def _audit_tick() -> None:
    """One line every _AUDIT_PRINT_EVERY sampled cycles across every request
    (mtp._audit_tick's schedule)."""
    global _audit_cycles
    _audit_cycles += 1
    if _audit_cycles % _AUDIT_PRINT_EVERY:
        return
    a = _AUDIT_CUMULATIVE
    print(f"[drinkme.mtp] audit: {a.decided} decided, actual {a.actual_rate:.0%} "
          f"vs expected {a.expected_rate:.0%}, {a.violations} violations",
          file=sys.stderr)


class _FanOut:
    """The same observations into the request's audit and the cumulative
    one (mtp._FanOutAudit)."""

    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b

    def observe(self, expected, actual) -> None:
        self.a.observe(expected, actual)
        self.b.observe(expected, actual)

    def observe_resample(self, pi, qi, t) -> None:
        self.a.observe_resample(pi, qi, t)
        self.b.observe_resample(pi, qi, t)

    def observe_bonus(self, p_depth, t) -> None:
        self.a.observe_bonus(p_depth, t)
        self.b.observe_bonus(p_depth, t)


# --------------------------------------------------------- the state machine --


class Speculator:
    """The accept/commit state machine for ONE generation on the MLX engine.

    Invariants at every cycle boundary (mtp.Speculator's): the trunk's cache
    holds tokens 0..W-1 and the token at W has been emitted but not written;
    `h_last` is the trunk's hidden state at W-1; the head's KV holds entries
    up to W-2 (entry p = (h_p, t_{p+1}) at rope position p, so its `entries`
    is the next entry's index) — all of 0..W-2 without a prefix slot, and
    with one those below the reuse point that the slot's history held. The terminal
    k == 0 cycle leaves entry W-1 unbuilt: the request ends on its token.
    """

    def __init__(self, target, head, depth: int, sampled: bool = False, lookup=None,
                 rearm: int = spec_env.REARM_DEFAULT,
                 bail_window: int = spec_env.BAIL_WINDOW,
                 bail_floor: float = spec_env.BAIL_FLOOR):
        self.target = target
        self.head = head
        self.depth = depth
        self.lookup = lookup
        self.sampled = sampled
        # the head runs k forwards whether or not they are any good, so it
        # needs a floor; a lookup that finds nothing proposes nothing and
        # the cycle IS a plain step (ngram.NGRAM_BAIL_FLOOR)
        self.bail = AcceptanceWindow(
            bail_window, bail_floor if head is not None else ngram.NGRAM_BAIL_FLOOR)
        self._survive = spec_env.REARM_SURVIVE_WINDOWS * self.bail.size
        self.rearm_after = max(0, int(rearm))
        self.drafting = True
        self.serial_left = 0
        self._stretch = 0
        self._survived = 0
        self._serial_h: list = []
        self._serial_toks: list[int] = []
        self._head_entries = None
        self.trips = 0
        self.rearms = 0
        self.last_bail_rate: float | None = None
        self.audit = SpeculativeAudit() if (sampled and _audit_enabled()) else None
        self.written = 0
        self._n0 = 0
        self.h_last = None
        self._rows = 0     # trunk rows the last cycle kept (m + 1)
        self._w_pre = 0    # `written` at the last cycle's start
        self._open = False  # a verify since begin(): finish has something to rewind
        self.cycles = 0
        self.drafted = 0
        self.accepted = 0

    @property
    def mode(self) -> str:
        """The name ngram.resolve_mode gave this request."""
        if self.head is None:
            return "ngram"
        return "ngram+mtp" if self.lookup is not None else "mtp"

    @property
    def needs_hidden(self) -> bool:
        """Does prefill have to hand `begin` the trunk's hidden states? Only a
        head does; ngram-only leaves prefill as the serial loop runs it."""
        return self.head is not None

    # -- after prefill ------------------------------------------------------
    def begin(self, ids: list[int], hidden=None, start: int = 0, history=None) -> None:
        """The prompt is in the trunk's cache. `hidden` (a head only) is the
        trunk's hidden state at every prompt position from `start` on — the
        positions the prefill ran; a prefix slot served the ones below it —
        and the head is seeded with entries start..n-2 (entry p needs
        t_{p+1}) over `history`, the head KV the slot kept for its earlier
        entries (head.adopt); h_{n-1} waits for the first draft step, where
        t_n is the token the trunk just picked. With start 0 and no history
        the head starts empty (head.reset), as it always has."""
        n = len(ids)
        self.written = self._n0 = n
        self.h_last = None if hidden is None else hidden[:, n - 1 - start:n - start]
        self._open = False
        if self.lookup is not None:
            self.lookup.reset(ids)
        if self.head is None:
            return
        if start == 0 and history is None:
            self.head.reset()
        else:
            self.head.adopt(history, start)
        if hidden is None:
            raise ValueError("begin: a head drafts from the trunk's hidden states, "
                             "and prefill handed none")
        if n - start >= 2:
            self.head.run([hidden[:, :n - 1 - start]], self.target.rows(ids[start + 1:n]), start)

    @property
    def bailed(self) -> bool:
        """The CURRENT window has tripped (the engine reads it once the last
        cycle's tokens are all appended, then calls `trip`)."""
        return self.bail.tripped

    # -- the adaptive bail's two transitions -------------------------------
    def trip(self) -> int:
        """Drafting -> serial, once `finish` has run on a cycle whose tokens
        were all appended (mtp.Speculator.trip). Returns the serial stretch:
        rearm_after, doubling per trip that follows a re-arm without a
        survived window, capped at spec_env.REARM_CAP; 0 = the latch."""
        self.trips += 1
        self.drafting = False
        self.last_bail_rate = self.bail.rate_at_trip
        self._open = False
        self._serial_h, self._serial_toks = [], []
        self._survived = 0
        self._head_entries = None if self.head is None else self.head.entries
        if self.rearm_after == 0:
            self._stretch = self.serial_left = 0
            tail = "the rest of this request decodes serially"
        else:
            self._stretch = (self.rearm_after if self._stretch == 0
                             else min(self._stretch * 2, spec_env.REARM_CAP))
            self.serial_left = self._stretch
            tail = f"serial for the next {self._stretch} tokens"
        metrics.record_mtp_trip()
        print(f"[drinkme.mtp] adaptive bail at +{self.written - self._n0}: "
              f"acceptance {self.bail.rate_at_trip:.0%} over the last "
              f"{self.bail.size} draft positions (floor {self.bail.floor:.0%}) "
              f"— {tail}", file=sys.stderr)
        return self.serial_left

    @property
    def rearm_pending(self) -> bool:
        """Serial with a re-arm ahead: the engine's decode step goes through
        `serial_step` so the head's input is kept."""
        return not self.drafting and self.serial_left > 0

    @property
    def rearm_due(self) -> bool:
        """The serial stretch is spent and the next step should be a cycle."""
        return (not self.drafting and self.rearm_after > 0
                and self.serial_left == 0 and bool(self._serial_toks))

    def serial_step(self, token: int):
        """The engine's own M = 1 decode step while a re-arm is pending, its
        hidden row kept for the head (target.step: the logits row is the
        engine's decode step's, bit for bit). The head is not run here: the
        re-arm rebuilds its entries in one batched pass."""
        hidden, row = self.target.step(token, self.written)
        self._serial_h.append(hidden)
        self._serial_toks.append(int(token))
        self.written += 1
        self.serial_left -= 1
        return row

    def rearm(self) -> None:
        """Serial -> drafting (mtp.Speculator.rearm): entries W0-1 ..
        W0+R-2 for the R serial positions, from h_last as the trip left it
        and the first R-1 serial rows against the R serial tokens — one head
        pass — then h_last is the last serial row and the window is fresh."""
        toks = self._serial_toks
        rows = self._serial_h
        start = self.written - len(toks) - 1  # W0 - 1: the first missing entry
        if self.head is not None:
            if self.head.entries != self._head_entries:
                raise RuntimeError(
                    f"re-arm: the head's KV holds {self.head.entries} entries, "
                    f"{self._head_entries} at the trip: something ran the head "
                    "during the serial stretch — the re-arm plumbing is wrong")
            self.head.run([self.h_last, *rows[:-1]], self.target.rows(toks), start)
        self.h_last = rows[-1]
        if self.lookup is not None:
            self.lookup.extend(toks)
        self._serial_h, self._serial_toks = [], []
        self.bail = AcceptanceWindow(self.bail.size, self.bail.floor)
        self._survived = 0
        self.drafting = True
        self.rearms += 1
        metrics.record_mtp_rearm()
        print(f"[drinkme.mtp] re-armed at +{self.written - self._n0} after "
              f"{len(toks)} serial tokens (trip {self.trips}): fresh window, "
              "drafting resumes", file=sys.stderr)

    # -- one draft/verify cycle --------------------------------------------
    def cycle(self, last_token: int, pick, budget: int, probs=None, rng=None) -> list[int]:
        """Draft, verify, commit (mtp.Speculator.cycle). Returns the tokens
        the serial loop would have emitted next: m accepted drafts and one
        more, at least one. `pick(row, extra)` is the engine's own
        next-token choice for a verify row with `extra` the tokens accepted
        so far this cycle; `probs(row, extra)` the distribution its sampler
        would draw from (sampling_np.sample_probs), read only when sampled,
        for the draft rows and the verify rows alike; `rng` the request's
        generator. `budget` caps the tokens this cycle may emit."""
        k = max(0, min(self.depth, budget - 1))
        w = self.written
        drafts: list[int] = []
        qs = None
        by = None  # "lookup", "head", or None for a cycle that drafts nothing
        rows = None
        if self.lookup is not None:
            self.lookup.append(last_token)
            drafts = self.lookup.propose(k)
            if drafts:
                by, k = "lookup", len(drafts)
        if k and not drafts and self.head is not None:
            by = "head"
            if self.sampled:
                def propose(row, so_far):
                    q = probs(row, so_far)
                    return draw(q, rng), q

                rows, qs = self.head.draft_sampled(self.h_last, last_token, w - 1, k, propose)
            else:
                rows = self.head.draft(self.h_last, last_token, w - 1, k)
        if rows is None:
            if not drafts:
                k = 0  # no proposal: an M = 1 verify, which IS a plain decode step
            rows = self.target.rows([last_token, *drafts])
        hidden, logits = self.target.verify(rows, w)
        self._open = True
        if not drafts and k:
            drafts = self.target.tolist(rows)[1:]  # the cycle's one read of the head's drafts

        if self.sampled:
            p = [probs(logits[i], drafts[:i]) for i in range(k + 1)]
            if qs is None:
                qs = point_mass_rows(p[0], drafts)
            sink = (_FanOut(self.audit, _AUDIT_CUMULATIVE)
                    if self.audit is not None else None)
            emitted, m = speculative_sample(p, qs, drafts, rng, audit=sink)
            if self.audit is not None:
                _audit_tick()
        else:
            emitted = []
            m = 0
            while True:
                tok = pick(logits[m], emitted)
                if m < k and tok == drafts[m]:
                    emitted.append(tok)
                    m += 1
                    continue
                emitted.append(tok)
                break

        self.target.rewind(m + 1)
        # The head's KV: keep the cycle's first entry (W-1, built from the
        # trunk's own h_last), drop the k-1 recursive ones, rebuild the m
        # accepted entries from the verify's true hidden states. A lookup
        # cycle appended nothing, so the rebuild starts one entry earlier.
        if by == "head":
            self.head.crop(max(0, k - 1))
            if m:
                self.head.run([hidden[:, :m]], rows[:, 1:1 + m], w)
        elif by == "lookup" and self.head is not None:
            self.head.run([self.h_last, hidden[:, :m]], rows[:, :1 + m], w - 1)
        if self.lookup is not None:
            # len(lookup) == written at every cycle boundary; the last
            # emitted token goes in when the next cycle is handed it
            self.lookup.extend(emitted[:-1])
        self._rows, self._w_pre = m + 1, w
        self.written = w + m + 1
        self.h_last = hidden[:, m:m + 1]
        self.cycles += 1
        self.drafted += k
        self.accepted += m
        metrics.record_spec(k, m)
        if not self.bail.observe(m, k) and self._stretch and k:
            self._survived += k
            if self._survived >= self._survive:
                self._stretch = 0
        return emitted

    # -- generation over ----------------------------------------------------
    def finish(self, appended: int) -> int:
        """The request stopped with `appended` of the last cycle's tokens
        delivered: rewind the trunk's cache to exactly those (mtp.Speculator.
        finish) and return the true written length. The rewind is lazy (mlx
        builds the graph; the next forward reads it), so it costs nothing on
        the way out; it is here so `written` never describes a cache holding
        more than it claims, which a trip mid-request relies on, and so a
        prefix slot keeps a cache whose length is the ids it records (the
        cache's own offset, engine_mlx's prefix cache) — the head's KV
        cropped with it."""
        if self._open:
            keep = min(appended, self._rows - 1) + 1
            if keep != self._rows:
                self.target.rewind(keep)
                if self.head is not None:
                    self.head.crop(self._rows - keep)
            self.written = self._w_pre + keep
            self._rows = keep
        return self.written

    def stats(self) -> dict:
        """mtp.Speculator.stats' dict: what the bench's speculation pass and
        the per-request log line read."""
        audit = None
        if self.audit is not None:
            a = self.audit
            audit = {"decided": a.decided, "accepted": a.accepted,
                     "expected_sum": a.expected_sum,
                     "resample_violations": a.resample_violations,
                     "zero_mass_emits": a.zero_mass_emits,
                     "actual_rate": a.actual_rate, "expected_rate": a.expected_rate,
                     "violations": a.violations}
        return {"mode": self.mode,
                "lookup": self.lookup.stats() if self.lookup is not None else None,
                "cycles": self.cycles, "drafted": self.drafted,
                "accepted": self.accepted,
                "acceptance": round(self.accepted / self.drafted, 3) if self.drafted else 0.0,
                "sampled": self.sampled,
                "bailed": self.trips > 0, "bail_rate": self.last_bail_rate,
                "trips": self.trips, "rearms": self.rearms,
                "serial_at_end": not self.drafting,
                "audit": audit}


# --------------------------------------------------------------- the plan --


def plan_from_env(has_head: bool, ceiling: int, too_deep=None,
                  depth_default: int = spec_env.DEFAULT_DEPTH) -> spec_env.SpecPlan:
    """The MLX engine's SpecPlan (spec_env.spec_plan): DRINKME_SPEC through
    ngram.resolve_mode, DRINKME_MTP_DEPTH against `ceiling` (the deepest
    draft count whose verify batch stays on the engine's multi-column
    kernel, serving/engine_mlx.py) with `depth_default` for AUTO, the
    lookup's knobs and the bail's."""
    return spec_env.spec_plan(has_head, spec_env.depth_from_env(ceiling, too_deep), ceiling,
                              depth_default)


def maybe_speculate(target, head, params, plan: spec_env.SpecPlan) -> Speculator | None:
    """A Speculator for this request, or None for the serial loop
    (mtp.maybe_speculate's rule): the plan's mode off, or a grammar-
    constrained request — the constraint walks the grammar token by token,
    a decision the batch cannot make ahead of itself."""
    if plan.mode == "off":
        return None
    if params.output_schema is not None:
        spec_env._warn_once("constrained", f"speculative decoding is on ({plan.mode}) "
                                           "but this request is grammar-constrained — "
                                           "serving it serially")
        return None
    lookup = None
    if plan.mode in ("ngram", "ngram+mtp"):
        lookup = ngram.NgramProposer(plan.tokens, plan.hi, plan.lo)
    return Speculator(target, None if plan.mode == "ngram" else head, plan.depth,
                      sampled=params.temperature != 0, lookup=lookup,
                      rearm=plan.rearm, bail_window=plan.bail_window,
                      bail_floor=plan.bail_floor)


def summary_line(s: dict, n: int) -> str:
    """The per-request line (engines.py's, same words): which proposer, how
    many tokens in how many cycles, what was accepted, the bail's account
    and the lookup's."""
    bail = ""
    if s["bailed"]:
        bail = (f", bailed to serial {s['trips']}× (last at "
                f"{s['bail_rate']:.0%} rolling), re-armed {s['rearms']}×")
        if s["serial_at_end"]:
            bail += ", serial at end"
    mode = " sampled" if s["sampled"] else ""
    look = ""
    if s.get("lookup"):
        lk = s["lookup"]
        look = (f" · lookup {lk['matched']}/{lk['asked']} cycles matched "
                f"({lk['hit_rate']:.0%}, mean n={lk['mean_match_n']}), {lk['proposed']} proposed")
    audit = s.get("audit")
    if audit is not None and audit["decided"]:
        v = audit["violations"]
        body = (f"{s['accepted']}/{s['drafted']} drafted · "
                f"{audit['accepted']}/{audit['decided']} decided "
                f"({audit['actual_rate']:.0%}, expect {audit['expected_rate']:.0%}) · audit "
                f"{'ok' if v == 0 else f'VIOLATION {v}'}")
    else:
        body = f"{s['accepted']}/{s['drafted']} drafts accepted ({s['acceptance']:.0%})"
    return f"[drinkme.spec] {s['mode']}: {n} tokens in {s['cycles']}{mode} cycles, {body}{bail}{look}"
