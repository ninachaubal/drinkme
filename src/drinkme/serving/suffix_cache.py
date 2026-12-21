"""Suffix cache reuse (SCR): when a prompt parts from a prefix slot and later
stretches of what the slot holds come back in it, their cached keys and
values are moved to their new positions instead of being prefilled again.
A serving optimization with a trade-off (below), off unless asked for:
`drinkme serve --suffix-cache`, or DRINKME_SUFFIX_CACHE=1. Off, nothing in
this module runs (engines.py).

SOURCE. Shao et al., "Context Language Models", arXiv 2609.37725 (CC BY
4.0), section 4.3 and Appendix B. This is written from the paper's text;
the authors' code (CC BY-NC 4.0) was not read. In the paper, a context
[A B C] is edited to [A B' C]. Prefix caching keeps A and prefills B' and C
again. SCR "diffs [the new prompt] against the session's previous prompt to
find the spans that survived the edit, and relocates up to K of them,
largest first (K=6)": it reuses their keys and values, "re-rotates the
keys' rotary position encodings to their new positions", and "only
reprefills the newly inserted or appended tokens". On a hybrid model,
"linear-attention layers maintain a fixed-size recurrent state rather than
per-token caches, so there are no token-level entries to relocate. For
these layers, we snapshot the recurrent state before the edit and continue
from that snapshot, while the edit is reflected only in the ...
full-attention layers", and "the newly inserted B' is not recomputed in the
linear-attention layers".

THE TRADE-OFF. A surviving token's key and value were computed from its
hidden state under the OLD context. After the edit they still encode it:
"surviving suffix tokens thus retain stale cache states that encode the
previous prefix" (the paper). The DeltaNet layers' state is the old
sequence's own, so it still holds whatever the edit removed (THE LINEAR
LAYERS: by default the edit is written into it after). A full
recompute would give different keys, values and states, so the logits can
differ from a full recompute's and greedy outputs can change, most often at
near-ties. The re-rotation itself is exact to rounding (below). The paper's
models were trained to work with stale states; the stock models drinkme
serves were not, which is why this is opt-in until it has been measured on
them. A slot served this way keeps reused states for every later request
that reuses it past the edit (`approx_at` in engines.py), and it is never
written to the cold tier (slotstore.py), so a server started without
--suffix-cache never restores one, and neither does this one after a
restart.

THE MATCHING RULE (`plan`). Let `old` be the ids the slot holds (the last
prompt and the tokens generated after it) and `new` the prompt, both as
key ids (an image run is its content key, so two different images never
match). C is their common prefix, kept in place.
- SPANS: maximal runs of tokens that appear in both old[C:] and
  new[C:n-1], found largest first and then on each side of the ones found,
  so they are in the same order in both (Ratcliff/Obershelp, difflib's
  rule, with hashed windows of MIN_SPAN tokens so a 100k-token slot is
  searched in one pass). A span must be at least MIN_SPAN = 16 tokens:
  template boilerplate (`<|im_end|>\\n<|im_start|>user\\n<tool_response>\\n`
  is 7 ids on Qwen3.8) never qualifies alone, and a shorter span costs less
  to prefill than its staleness is worth. The prompt's last token is always
  prefilled, so its logits are computed. A span is cut back so it neither
  starts nor ends strictly inside an image run (`whole_runs`): every row of
  a run carries the image's one key, so only whole images line up patch for
  patch. A window the slot holds more than MAX_CANDIDATES times (a padding
  run, one log line repeated) seeds a span only where a stretch of such
  windows starts in the prompt, and every seed is extended both ways; the
  search stops after WORK_PER_TOKEN steps per token, keeping the spans it
  found. Repetitive content cannot hold the generation lock for seconds.
- THE ANCHOR (hybrid models only). The DeltaNet state after the edit is the
  slot's own, which ends at the slot's last token, so the last tokens of
  the slot must survive: the last span has to end within TAIL_SLACK = 4
  tokens of the slot's end (a trimmed trailing newline). A last span at
  least MIN_END = 8 tokens long is searched for there when the span search
  found none. With no anchor the plan is refused: editing the last user
  message and asking again, or regenerating a reply, would otherwise answer
  with the old reply in the recurrent state. A pure full-attention model
  has no such state and needs no anchor.
- At most MAX_SPANS = 6 spans (the paper's K): the anchor, then the
  longest. The rest are prefilled, and so is any span that costs more than
  it saves (WHEN IT PAYS). A plan that moves nothing is refused: the plain
  path serves the same tokens exactly.

WHEN IT PAYS (`plan`'s last checks). Each middle is a prefill forward of
its own, on top of the tail's, and a forward has a fixed cost (one read of
the weights) besides its tokens: on a 27B, moving 30 tokens at the price of
one more forward made the first token later, not sooner. On a Strix Halo
(gfx1151) a forward of more than 8 tokens took 0.75-0.95 s on Qwen3.8-27B,
where a prefilled token costs 2.1-2.9 ms, and about 0.3 s on Qwen3.5-9B at
1.2 ms a token: 225-360 tokens' worth, hence PASS_TOKENS = 256 (8 tokens or
fewer take the narrow GEMV path, about 0.2 s on the 27B). So a plan is
priced in prompt tokens: what it prefills, plus PASS_TOKENS for every
forward (each middle's and the tail's, one per prefill chunk), against the
same price for plain prefix reuse (`exact_cost`). It is used only when it
saves at least MIN_GAIN = 16 tokens' worth and a tenth (GAIN_FRACTION) of
the plain path's cost, which also has it reuse more than a tenth of the
prompt (ctx_checkpoints.SIMILARITY, llama.cpp's slot similarity, which the
plain path applies). PASS_TOKENS is
a property of the hardware and the model, so DRINKME_SUFFIX_CACHE_PASS_TOKENS
sets it; 0 prices forwards at nothing.

WHOSE SLOT (engines.HFEngine._scr_pick). A plan only uses a slot that holds
the same conversation. On a hybrid this is correctness, not tidiness: the
tail continues from the slot's DeltaNet state, which holds the slot's whole
history, so another conversation's slot would answer this request from that
conversation's content, whatever its last tokens share with this prompt.
- A request that names its conversation (OpenAI's `prompt_cache_key`, the
  Anthropic `metadata.user_id`; GenerationRequest.conversation) uses only a
  slot last written under the same name, and a slot written under a name
  serves no request without it.
- A request without one uses only a slot written without one whose first
  user message is the same message (a digest of its content and its
  images'). The system prompt may differ: editing a memory block in it is
  one of the edits SCR is for. Two conversations that open with the same
  user message, word for word, are not told apart this way; give each one
  its own `prompt_cache_key`.
Plain prefix reuse is unchanged: an exact prefix is the same states
whichever conversation computed it.

THE LINEAR LAYERS (hybrid models: Qwen3.5's gated DeltaNet). They keep a
fixed-size recurrent state, not per-token entries, so there is nothing in
them to move. The slot's recurrent and conv states, as they stand at its
end, are the state before the edit, and the request continues from them
(the anchor rule exists for this). What the edit's new tokens do to that
state is the choice, DRINKME_SUFFIX_CACHE_LINEAR:
- "carry" (the default): each middle runs from the slot's end state and
  what it writes into the recurrent state is KEPT, so the linear layers
  see the edit too, after the old sequence; the conv state (the last few
  tokens) is put back to the slot's end before the next middle and the
  tail, which follow the slot's end in the prompt. Each middle is widened
  by MARGIN = 32 tokens of its context on both sides (`widen`; the span at
  the slot's end keeps MIN_END), so what is written is the edited line,
  not a bare value: "MAX_RETRIES = 3", not "3".
  bench/suffix_cache_gate.py chose it: on Qwen3.8-27B and Qwen3.5-9B, 11
  synthetic edits each, carry was right on 10 of 11, as often as a full
  re-prefill and on the same ones; the paper's rule on 5 of 11, answering
  5 of the 6 questions about a value the edit replaced with the old value
  (or a third one), the linear layers' state holding it.
- "snapshot", the paper's: "we snapshot the recurrent state before the
  edit and continue from that snapshot, while the edit is reflected only
  in the ... full-attention layers", and "the newly inserted B' is not
  recomputed in the linear-attention layers": each middle runs from the
  snapshot and its writes are discarded (the snapshot is copied back), so
  only the full-attention layers (16 of the 27B's 64) see the edit. The
  paper's models were trained to work this way; stock models were not.
Recomputing the linear layers from the edit on instead would need every
layer's hidden states over the whole suffix, which is a full prefill of
it, so it would save nothing; refusing them is refusing SCR. Either way a
middle still runs through every layer, because its keys and values in the
full-attention layers need its hidden states, which pass through the
linear layers. The tail (the tokens after the last span) keeps its writes,
and generation continues from there. The snapshot is one context
checkpoint's worth of device memory (ctx_checkpoints.snapshot), taken only
when the edit inserted tokens, freed before generation starts, and charged
once in the engine's fit check whenever SCR is on.

WHAT DRINKME SEES TODAY on Qwen3.8 (bench/suffix_cache_probe.py prints the
token counts, from the real tokenizer and template):
- A harness that prunes or rewrites an old tool result, or edits an earlier
  message: one middle, the rest of the conversation survives. A system
  prompt edit (a memory block rewritten) is the same shape at the top of
  the context. These are the edits SCR pays on: plain prefix reuse
  prefills everything after the edit, SCR the edit and the new turn.
- `preserve_thinking: false` at a new user turn: every assistant turn of
  the finished tool loop loses its reasoning at once. Several spans (each
  turn's answer, tool call and tool result), the last one the final answer.
- A client that does not send `reasoning_content` back. The template
  re-renders the last assistant turn as `<think>\n\n</think>\n\n` + the
  answer, the slot holds the reasoning the model wrote. The prompt parts
  right after `<think>`, and the answer and its tool call survive at the
  slot's end, shifted left by the reasoning's length. That is tens of
  tokens for a forward more, which WHEN IT PAYS usually refuses: the
  context checkpoints already serve the prefix up to the reasoning.
- A tool call the template writes differently from what the model wrote
  (an argument's JSON spacing, say) parts inside the call, and a span is
  left on each side when they are long enough. Not measured on real
  traffic.
Not served by SCR: a regenerated reply, an edited last user message, an
exact repeat (the anchor rule, or plain prefix reuse already serves them),
a slot restored from disk with images in it (its M-RoPE rows are not
stored), and a slot restored from disk at all until its conversation's
next request has written it (the slot store keeps neither its
conversation key nor its first user message).

REFUSED, with the reason on the boot line: a cache with a layer that is not
full attention or gated-DeltaNet linear attention (gemma-4's and
Muse-Glimmer's sliding rings cannot be relocated); a model family whose
attention this rule has not been checked against (FAMILIES); a rotary
scaling whose frequencies depend on the sequence length (dynamic,
longrope); the prefix cache off; the MLX runtime (serve.py), which has no
prefix cache.

Benchmark records are taken on the default configuration, so never with
it: `drinkme bench`'s arms build their engine with suffix_reuse=False, and
bench/serve_drive.py refuses a server whose /health reports it on.
"""

from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np

ENV = "DRINKME_SUFFIX_CACHE"
PASS_ENV = "DRINKME_SUFFIX_CACHE_PASS_TOKENS"
LINEAR_ENV = "DRINKME_SUFFIX_CACHE_LINEAR"
# THE LINEAR LAYERS: "carry" keeps what the new tokens write into the
# recurrent state, each middle widened by MARGIN tokens of its context on
# both sides; "snapshot" is the paper's, the new tokens' writes discarded
LINEAR_MODES = ("carry", "snapshot")
MARGIN = 32
# the matching rule (module docstring)
MIN_SPAN = 16
MIN_END = 8
TAIL_SLACK = 4
MAX_SPANS = 6
MIN_GAIN = 16
# WHEN IT PAYS (module docstring): one extra prefill forward, priced in
# prompt tokens, and the share of the plain path's cost a plan must save
PASS_TOKENS = 256
GAIN_FRACTION = 0.1
# positions kept per window hash, and matching blocks found before the
# search stops: bounds the search on a slot made of one text repeated. A
# window seen more than MAX_CANDIDATES times in the slot seeds a match only
# where a stretch of such windows starts in the prompt (difflib's autojunk
# idea, loosened); WORK_PER_TOKEN steps per slot and prompt token (at
# least MIN_WORK) bound the rest, and a search that runs out keeps the
# spans it found
MAX_CANDIDATES = 32
MAX_BLOCKS = 64
WORK_PER_TOKEN = 16
MIN_WORK = 1 << 20
# rows per relocation copy: the transient is this many rows of one layer's
# keys (float32) and values, far below a prefill chunk's activations
MOVE_ROWS = 1024
# text model types whose attention caches keys after transformers'
# rotate_half rotary on the leading dims (apply_rotary_pos_emb), checked
# against the modeling code of transformers 5.15; qwen3_5_moe_text (the
# Qwen3.5 MoE's text model) against 5.19's, where its attention, rotary and
# GatedDeltaNet are qwen3_5's line for line but for the class names
FAMILIES = frozenset({"qwen3_5_text", "qwen3_5_moe_text", "qwen3", "qwen2"})
# rotary types whose inverse frequencies change with the sequence length
UNSHIFTABLE_ROPE = frozenset({"dynamic", "longrope"})

TRADE_OFF = ("The trade-off: their keys and values were computed under the old context "
             "(the keys re-rotated to the new positions), and the linear-attention state "
             "is the slot's own from before the edit, so outputs can differ from a full "
             "recompute of the prompt")


def enabled_from_env(explicit: bool | None = None, warn: bool = True) -> bool:
    """`explicit` (the CLI flag) wins; else DRINKME_SUFFIX_CACHE: 1/on/true
    turns it on, 0/off/false or unset leaves it off. Anything else warns
    and stays off: a non-default serving mode is never switched on by a typo."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(ENV, "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    if warn:
        print(f"[drinkme] {ENV}={raw!r} is not 1 or 0 — the suffix cache stays off",
              file=sys.stderr, flush=True)
    return False


def linear_mode_from_env(warn: bool = True) -> str:
    """DRINKME_SUFFIX_CACHE_LINEAR: how a hybrid's linear-attention layers
    take an edit (THE LINEAR LAYERS), "carry" when unset. Anything else
    warns and keeps "carry"."""
    raw = os.environ.get(LINEAR_ENV, "").strip().lower()
    if raw in LINEAR_MODES:
        return raw
    if raw and warn:
        print(f"[drinkme] {LINEAR_ENV}={raw!r} is not one of {', '.join(LINEAR_MODES)} — "
              "keeping carry", file=sys.stderr, flush=True)
    return "carry"


def pass_tokens_from_env(warn: bool = True) -> int:
    """DRINKME_SUFFIX_CACHE_PASS_TOKENS, the price of one extra prefill
    forward in prompt tokens (WHEN IT PAYS), or PASS_TOKENS when it is
    unset. Anything but a whole number from 0 warns and keeps the default."""
    raw = os.environ.get(PASS_ENV, "").strip()
    if not raw:
        return PASS_TOKENS
    if raw.isdigit():
        return int(raw)
    if warn:
        print(f"[drinkme] {PASS_ENV}={raw!r} is not a whole number of tokens — "
              f"keeping {PASS_TOKENS}", file=sys.stderr, flush=True)
    return PASS_TOKENS


# ------------------------------------------------------ what it applies to --


def rotary_of(model):
    """The text decoder's rotary embedding module, or None."""
    from .prefill import decoder

    return getattr(decoder(model), "rotary_emb", None)


def unsupported(model, cache) -> str | None:
    """Why SCR cannot serve this model with this cache, or None when it can
    (module docstring, REFUSED). `cache` is a fresh slot cache."""
    from . import ctx_checkpoints as cc

    kinds = cc.kinds(cache)
    odd = sorted({type(layer).__name__ for layer, k in zip(cache.layers, kinds)
                  if k not in (cc.FULL, cc.LINEAR, cc.EMPTY)})
    if odd:
        return "a cache layer whose rows cannot be relocated: " + ", ".join(odd)
    if cc.FULL not in kinds:
        return "no full-attention layer to reuse keys in"
    cfg = model.config
    tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    family = getattr(tcfg, "model_type", None)
    if family not in FAMILIES:
        return f"not checked for the {family} family's attention"
    rot = rotary_of(model)
    if rot is None:
        return "no rotary embedding module on the decoder"
    kind = str(getattr(rot, "rope_type", "default"))
    if any(u in kind for u in UNSHIFTABLE_ROPE):
        return f"{kind} rotary scaling changes its frequencies with the sequence length"
    return None


def mrope(model) -> bool:
    """Does the model rotate by three position rows (Qwen3.5's M-RoPE)?"""
    return getattr(rotary_of(model), "mrope_section", None) is not None


# ------------------------------------------------------------ the plan --


def forwards(n: int, chunk: int = 0) -> int:
    """Prefill forwards for n tokens: one, or one per `chunk` of them
    (prefill.run's chunking), none for no tokens."""
    if n <= 0:
        return 0
    return 1 if chunk <= 0 else -(-n // chunk)


def exact_cost(n_prompt: int, reuse: int, pass_tokens: int = 0, chunk: int = 0) -> int:
    """What plain prefix reuse from `reuse` costs, in prompt tokens: the
    tokens it prefills and `pass_tokens` for each forward (WHEN IT PAYS)."""
    n = n_prompt - reuse
    return n + forwards(n, chunk) * pass_tokens


def _scr_cost(prefix: int, spans, n_prompt: int, pass_tokens: int, chunk: int) -> int:
    """What serving the prompt with these spans moved costs, in prompt
    tokens: each middle and the tail prefilled, `pass_tokens` a forward."""
    total, pos = 0, prefix
    for _q, p, L in spans:
        if p > pos:
            total += (p - pos) + forwards(p - pos, chunk) * pass_tokens
        pos = p + L
    return total + (n_prompt - pos) + forwards(n_prompt - pos, chunk) * pass_tokens


@dataclasses.dataclass
class Plan:
    """How one prompt is served from a slot by SCR. `prefix` rows stay in
    place; each span (q, p, length) moves the slot's rows q.. to the
    prompt's p..; everything else after the prefix is prefilled. `plain`
    is what plain prefix reuse would have reused, `dropped` how many of the
    slot's last tokens are past the anchor (in the linear state, not in the
    prompt), `anchored` whether the linear state continues from the slot's
    end (a hybrid model)."""

    prefix: int
    spans: list
    n_prompt: int
    n_old: int
    plain: int
    dropped: int = 0
    anchored: bool = False

    @property
    def surviving(self) -> int:
        """Tokens moved from the slot to new positions."""
        return sum(L for _q, _p, L in self.spans)

    @property
    def reused(self) -> int:
        """Prompt tokens served from the slot: the prefix and the spans."""
        return self.prefix + self.surviving

    @property
    def prefilled(self) -> int:
        return self.n_prompt - self.reused

    @property
    def tail(self) -> int:
        """Where the tokens after the last span start: the prefill that
        computes the logits begins here."""
        if not self.spans:
            return self.prefix
        _q, p, L = self.spans[-1]
        return p + L

    def middles(self) -> list[tuple[int, int]]:
        """The [a, b) ranges prefilled between the prefix and the tail."""
        out, pos = [], self.prefix
        for _q, p, L in self.spans:
            if p > pos:
                out.append((pos, p))
            pos = p + L
        return out

    def segments(self):
        """("fill", a, b) and ("span", q, p, length) in prompt order, up to
        the tail."""
        pos = self.prefix
        for q, p, L in self.spans:
            if p > pos:
                yield ("fill", pos, p)
            yield ("span", q, p, L)
            pos = p + L

    def forwards(self, chunk: int = 0) -> int:
        """Prefill forwards this plan runs: each middle's and the tail's."""
        return (sum(forwards(b - a, chunk) for a, b in self.middles())
                + forwards(self.n_prompt - self.tail, chunk))

    def cost(self, pass_tokens: int = 0, chunk: int = 0) -> int:
        """exact_cost's measure of this plan (WHEN IT PAYS)."""
        return _scr_cost(self.prefix, self.spans, self.n_prompt, pass_tokens, chunk)


_B = np.uint64(0x9E3779B97F4A7C15)


def window_hashes(ids, w: int) -> np.ndarray:
    """A uint64 hash of every `w`-token window of `ids` (index i covers
    ids[i:i+w]), wrapping arithmetic. Equal windows hash equal; a match is
    always verified token by token."""
    x = np.asarray(ids, dtype=np.int64).astype(np.uint64)
    n = x.shape[0] - w + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(w):
            h = h * _B + x[k:k + n]
    return h


def _longest(a, b, ah, bh, i0, i1, j0, j1, w, budget):
    """The longest run common to a[i0:i1] and b[j0:j1], at least w long:
    (i, j, length), or None. On a tie, the first found scanning b. A window
    a[i0:i1] holds more than MAX_CANDIDATES times (crowded: a run of one
    token, one line repeated) seeds only where a stretch of crowded windows
    starts in b, against its first MAX_CANDIDATES places in a; every seed
    is extended both ways, so a run is found from any window of it that
    seeds, and each diagonal (i - j) is extended once per run. `budget`
    ([steps left]) is charged for the index and every token compared, and
    the scan stops when it runs out."""
    if i1 - i0 < w or j1 - j0 < w:
        return None
    budget[0] -= (i1 - i0) + (j1 - j0)
    index: dict = {}
    crowded = set()
    for i, h in enumerate(ah[i0:i1 - w + 1].tolist(), i0):
        at = index.get(h)
        if at is None:
            index[h] = [i]
        elif len(at) < MAX_CANDIDATES:
            at.append(i)
        else:
            crowded.add(h)
    best, best_len = None, w - 1
    covered: dict = {}  # diagonal i - j -> where the last run extended on it ends, in b
    after_crowded = False
    for j, h in enumerate(bh[j0:j1 - w + 1].tolist(), j0):
        if budget[0] <= 0:
            break
        inside, after_crowded = after_crowded, h in crowded
        if inside and after_crowded:
            continue
        at = index.get(h)
        if not at:
            continue
        for i in at:
            d = i - j
            if covered.get(d, -1) > j:
                continue  # inside a run already extended on this diagonal
            back = 0
            while i - back > i0 and j - back > j0 and a[i - back - 1] == b[j - back - 1]:
                back += 1
            L = 0
            while i + L < i1 and j + L < j1 and a[i + L] == b[j + L]:
                L += 1
            covered[d] = j + L
            budget[0] -= back + L + 1
            if back + L > best_len:
                best, best_len = (i - back, j - back, back + L), back + L
    return best


def matching_blocks(old, new, i0: int, i1: int, j0: int, j1: int,
                    w: int = MIN_SPAN, budget=None) -> list[tuple[int, int, int]]:
    """Runs common to old[i0:i1] and new[j0:j1], each at least w long, in the
    same order in both: the longest, then recursively the longest on each
    side of it (Ratcliff/Obershelp). (old start, new start, length), sorted
    by position. `budget` ([steps left], by default WORK_PER_TOKEN per
    token of both, at least MIN_WORK) bounds the search: when it runs out
    the runs found so far are returned."""
    a, b = list(old), list(new)
    ah, bh = window_hashes(a, w), window_hashes(b, w)
    if budget is None:
        budget = [max(MIN_WORK, WORK_PER_TOKEN * (len(a) + len(b)))]
    out, todo = [], [(i0, i1, j0, j1)]
    while todo and len(out) < MAX_BLOCKS and budget[0] > 0:
        r = todo.pop()
        m = _longest(a, b, ah, bh, *r, w, budget)
        if m is None:
            continue
        i, j, L = m
        out.append(m)
        todo.append((r[0], i, r[2], j))
        todo.append((i + L, r[1], j + L, r[3]))
    return sorted(out, key=lambda m: m[1])


def _inside_run(ids, k: int) -> bool:
    """Is position k strictly inside an image run: k and k - 1 the same
    image's content key (negative, image_prompt.py)?"""
    return 0 < k < len(ids) and ids[k] < 0 and ids[k - 1] == ids[k]


def whole_runs(m, old, new):
    """A span (q, p, length) cut back so that it neither starts nor ends
    strictly inside an image run in the slot or in the prompt. Every row of
    a run carries the image's one key, so a span cut inside one could pair
    an old patch with a new patch at another offset; cut at run boundaries,
    each image a span holds is whole in both and lines up patch for patch."""
    q, p, L = m
    while L > 0 and (_inside_run(old, q) or _inside_run(new, p)):
        q, p, L = q + 1, p + 1, L - 1
    while L > 0 and (_inside_run(old, q + L) or _inside_run(new, p + L)):
        L -= 1
    return q, p, L


def end_anchor(old, new, i0: int, j0: int, j1: int, min_len: int = MIN_END,
               slack: int = TAIL_SLACK):
    """The longest run of old[i0:] that ends within `slack` tokens of old's
    end and appears in new[j0:j1], at least min_len long: (old start, new
    start, length), or None."""
    n_old = len(old)
    if j1 - j0 < min_len:
        return None
    nh = window_hashes(new[j0:j1], min_len)
    best = None
    for s in range(slack + 1):
        e = n_old - s
        if e - i0 < min_len:
            break
        target = window_hashes(old[e - min_len:e], min_len)[0]
        for k in np.flatnonzero(nh == target).tolist():
            j = j0 + k  # new[j:j + min_len] is old[e - min_len:e]
            if list(new[j:j + min_len]) != list(old[e - min_len:e]):
                continue
            # extend back from the end: the run is old[e - L:e] at new[j + min_len - L:]
            L = min_len
            while (e - L - 1 >= i0 and j + min_len - L - 1 >= j0
                   and old[e - L - 1] == new[j + min_len - L - 1]):
                L += 1
            if best is None or L > best[2]:
                best = (e - L, j + min_len - L, L)
    return best


def _prune(prefix: int, spans: list, keep, n_prompt: int, pass_tokens: int,
           chunk: int) -> list:
    """Drop the spans that cost more than they save: a span between two
    middles splits them into two forwards, and when prefilling its tokens
    is cheaper than that forward (WHEN IT PAYS) it is better prefilled.
    `keep` (the anchor) always stays. Cheapest plan first, one span at a
    time."""
    spans = list(spans)
    if not pass_tokens:
        return spans
    while True:
        base = _scr_cost(prefix, spans, n_prompt, pass_tokens, chunk)
        best = None
        for k, m in enumerate(spans):
            if m is keep:
                continue
            c = _scr_cost(prefix, spans[:k] + spans[k + 1:], n_prompt, pass_tokens, chunk)
            if c < base and (best is None or c < best[0]):
                best = (c, k)
        if best is None:
            return spans
        del spans[best[1]]


def widen(prefix: int, spans: list, anchor, margin: int) -> tuple[int, list]:
    """Each middle (new tokens between the common prefix or a span and the
    next span) widened by `margin` tokens of its context on both sides, cut
    from the prefix or span before it and the span after it (THE LINEAR
    LAYERS, carry). A span cut under MIN_SPAN is dropped, its tokens joining
    the middle; the anchor keeps its end and at least MIN_END tokens, the
    margin giving way, since the slot's end must stay in the prompt.
    (prefix, spans)."""
    if not margin or not spans:
        return prefix, list(spans)
    out = [list(m) for m in spans]
    pos = prefix
    first = True
    for k, (q, p, L) in enumerate(spans):
        if p > pos:  # a middle [pos, p) before this span
            if first:
                prefix = max(0, prefix - margin)
            else:
                cut = min(margin, out[k - 1][2])
                out[k - 1][2] -= cut
            room = out[k][2] - (MIN_END if spans[k] is anchor else 0)
            cut = max(0, min(margin, room))
            out[k][0] += cut
            out[k][1] += cut
            out[k][2] -= cut
        first = False
        pos = p + L
    kept = [tuple(m) for m, orig in zip(out, spans) if orig is anchor or m[2] >= MIN_SPAN]
    return prefix, kept


def plan(old, new, n_prompt: int, lcp: int, plain: int, linear: bool,
         pass_tokens: int = 0, chunk: int = 0, margin: int = 0) -> tuple[Plan | None, str]:
    """The SCR plan for serving prompt `new` (key ids, n_prompt of them)
    from a slot holding `old`, with common prefix `lcp`, where the exact
    path reuses `plain`; `linear` when the cache has linear-attention
    layers (the anchor rule). (Plan, "") or (None, why not). Module
    docstring, THE MATCHING RULE and WHEN IT PAYS; `pass_tokens` is the
    price of a prefill forward, `chunk` the prefill chunk (0: one forward a
    prefill), and `margin` the context each middle is widened by (`widen`;
    THE LINEAR LAYERS, carry)."""
    n_old, C, end = len(old), lcp, n_prompt - 1
    if C >= n_old:
        return None, "the prompt extends the slot"
    if C >= end:
        return None, "the prompt ends inside the slot's common prefix"
    most = C + min(n_old - C, end - C)
    if most - plain < MIN_GAIN:
        return None, (f"prefix reuse alone already keeps {plain} of the {most} tokens "
                      "it could at best")
    blocks = []
    for m in matching_blocks(old, new, C, n_old, C, end):
        m = whole_runs(m, old, new)
        if m[2] >= MIN_SPAN:
            blocks.append(m)
    if not blocks and C >= n_old - TAIL_SLACK:
        return None, "the common prefix reaches the slot's end: nothing to move"
    # the span that ends at the slot's end (hybrid models)
    anchor, anchor_end = None, None
    if linear:
        last_old, last_new = ((blocks[-1][0] + blocks[-1][2], blocks[-1][1] + blocks[-1][2])
                              if blocks else (C, C))
        if blocks and last_old >= n_old - TAIL_SLACK:
            anchor = blocks[-1]
        else:
            found = end_anchor(old, new, last_old, last_new, end)
            if found is not None:
                found = whole_runs(found, old, new)
            if found is None or found[2] < MIN_END or found[0] + found[2] < n_old - TAIL_SLACK:
                return None, (f"the slot's last {MIN_END} tokens are not in the prompt after "
                              "its other surviving spans, so the slot's linear-attention "
                              "state (which ends there) is not the state before this edit")
            anchor = found
            blocks.append(anchor)
        anchor_end = anchor[0] + anchor[2]
    if not blocks:
        return None, f"no span of {MIN_SPAN} or more tokens survives after the common prefix"
    others = sorted((m for m in blocks if m is not anchor), key=lambda m: -m[2])
    spans = others[:MAX_SPANS - (anchor is not None)] + ([anchor] if anchor is not None else [])
    spans.sort(key=lambda m: m[1])
    spans = _prune(C, spans, anchor, n_prompt, pass_tokens, chunk)
    C, spans = widen(C, spans, anchor, margin)
    if not spans:
        return None, "no surviving span is worth the forward it adds"
    dropped = 0 if anchor_end is None else n_old - anchor_end
    p = Plan(C, spans, n_prompt, n_old, plain, dropped, anchor_end is not None)
    exact = exact_cost(n_prompt, plain, pass_tokens, chunk)
    saved = exact - p.cost(pass_tokens, chunk)
    if saved < max(MIN_GAIN, GAIN_FRACTION * exact):
        k, k0 = p.forwards(chunk), forwards(n_prompt - plain, chunk)
        return None, (f"not worth it: {p.prefilled} tokens to prefill in {k} "
                      f"forward{'' if k == 1 else 's'}, against prefix reuse's "
                      f"{n_prompt - plain} in {k0}, at {pass_tokens} tokens a forward")
    return p, ""


# ------------------------------------------------------ the position rows --


class Rows:
    """The rotary position rows of the tokens a slot holds, as the forward
    that wrote them used them. Text: None (`rows` gives the index itself).
    A prompt with images: its M-RoPE rows 1-3 (`pos3`, [3, n] int64, from
    image_prompt.ImagePrompt.pos4) over the prompt's n tokens, and past them
    position + `delta` on every row (ImagePrompt.step)."""

    __slots__ = ("pos3", "delta")

    def __init__(self, pos3: np.ndarray, delta: int):
        self.pos3, self.delta = pos3, int(delta)

    def rows(self, a: int, n: int) -> np.ndarray:
        """[3, n] int64 for positions a..a+n-1."""
        out = np.empty((3, n), dtype=np.int64)
        k = max(0, min(n, self.pos3.shape[1] - a))
        if k:
            out[:, :k] = self.pos3[:, a:a + k]
        if k < n:
            out[:, k:] = np.arange(a + k, a + n, dtype=np.int64) + self.delta
        return out


# a slot whose rows are not known (a slot restored from disk with images)
UNKNOWN = "unknown"


def rows_of(rows, a: int, n: int, three: bool) -> np.ndarray:
    """Positions a..a+n-1 under `rows` (a Rows, or None for text): [3, n]
    when the model rotates by three rows, else [1, n]."""
    if rows is None:
        idx = np.arange(a, a + n, dtype=np.int64)
        return np.stack([idx] * 3) if three else idx[None]
    out = rows.rows(a, n)
    return out if three else out[:1]


# --------------------------------------------------------- the RoPE shift --


def _rotate_half(x):
    half = x.shape[-1] // 2
    import torch

    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def shift_trig(rotary, old_pos, new_pos, device):
    """(cos, sin) of each frequency's angle difference between positions
    `old_pos` and `new_pos` ([R, n] int64 numpy, R = 1 or 3), float32
    [1, 1, n, rd], from the model's own rotary module (module docstring,
    THE RoPE SHIFT)."""
    import torch

    x = torch.empty(0, dtype=torch.float32, device=device)

    def trig(pos):
        t = torch.from_numpy(np.ascontiguousarray(pos)).to(device)
        pid = t if t.shape[0] == 1 else t.view(t.shape[0], 1, -1)
        cos, sin = rotary(x, pid)
        return cos.float(), sin.float()

    cn, sn = trig(new_pos)
    co, so = trig(old_pos)
    s2 = float(getattr(rotary, "attention_scaling", 1.0) or 1.0) ** 2
    cd = (cn * co + sn * so) / s2
    sd = (sn * co - cn * so) / s2
    return cd.unsqueeze(1), sd.unsqueeze(1)


def shift_keys(k, cd, sd):
    """Keys k [B, H, n, D] cached at one position each, as they are at
    another: the first rd dims rotated by the angle differences (cd, sd from
    shift_trig), the rest unchanged. float32 inside, k's dtype out."""
    rd = cd.shape[-1]
    kf = k.float()
    rot = kf[..., :rd]
    out = kf.clone()
    out[..., :rd] = rot * cd + _rotate_half(rot) * sd
    return out.to(k.dtype)


# ---------------------------------------------------- the cache surgery --


def full_layers(cache) -> list:
    from . import ctx_checkpoints as cc

    return [layer for layer, k in zip(cache.layers, cc.kinds(cache)) if k == cc.FULL]


def has_linear(cache) -> bool:
    from . import ctx_checkpoints as cc

    return cc.LINEAR in cc.kinds(cache)


def relocate(cache, spans, old_rows, new_rows, rotary, prefix: int,
             three: bool, rows: int = MOVE_ROWS) -> None:
    """Move each span (q, p, length)'s keys and values in every
    full-attention layer from rows q.. to rows p.., the keys re-rotated from
    their old positions to their new ones (`old_rows`/`new_rows`: Rows or
    None, rows_of), then rewind the full layers to `prefix`. The new rows
    past `prefix` are written but not yet live; `advance` takes each span
    in once the prefill reaches it.

    The order never overwrites a row before it is read: spans moving right
    go first, last first, each copied from its end; then spans moving left,
    first first, each copied from its start. Spans are in the same order in
    the slot and the prompt and lie past the prefix in both, so a move
    lands only on rows already read or never needed."""
    from . import ctx_checkpoints as cc

    full = full_layers(cache)
    if not full:
        return
    device = full[0].keys.device
    right = sorted((s for s in spans if s[1] > s[0]), key=lambda s: -s[1])
    other = sorted((s for s in spans if s[1] <= s[0]), key=lambda s: s[1])
    for q, p, L in right + other:
        starts = list(range(0, L, rows))
        if p > q:
            starts.reverse()
        for a in starts:
            b = min(L, a + rows)
            op = rows_of(old_rows, q + a, b - a, three)
            np_ = rows_of(new_rows, p + a, b - a, three)
            if p == q and np.array_equal(op, np_):
                continue
            cd, sd = shift_trig(rotary, op, np_, device)
            for layer in full:
                k = shift_keys(layer.keys[:, :, q + a:q + b], cd, sd)
                v = layer.values[:, :, q + a:q + b].clone()
                layer.keys[:, :, p + a:p + b] = k
                layer.values[:, :, p + a:p + b] = v
    for layer in full:
        layer.rewind(layer.live - prefix)
    cc.set_linear_length(cache, prefix)


def advance(cache, n: int) -> None:
    """Take the next n rows of every full-attention layer into its live
    window: rows `relocate` already wrote. The linear layers' token counts
    follow (ctx_checkpoints.set_linear_length)."""
    from . import ctx_checkpoints as cc

    for layer in full_layers(cache):
        layer.cumulative_length.add_(n)
        layer.live += n
    cc.set_linear_length(cache, cc.length(cache))


def restore_linear(cache, ck, recurrent: bool = True) -> None:
    """Copy a snapshot's linear-attention states back into the cache in
    place, leaving the full layers where they are (ctx_checkpoints.restore
    also rewinds those). `recurrent` False restores the conv states only,
    keeping what was written into the recurrent states since (carry). The
    linear layers' token counts are set to where the full layers stand
    (ctx_checkpoints.set_linear_length)."""
    from . import ctx_checkpoints as cc

    for i, (layer, kind) in enumerate(zip(cache.layers, cc.kinds(cache))):
        if kind == cc.LINEAR and i in ck.layers:
            for s, (conv, rec, prev) in ck.layers[i].items():
                if conv is not None:
                    layer.conv_states[s].copy_(conv)
                if rec is not None and recurrent:
                    layer.recurrent_states[s].copy_(rec)
                layer.has_previous_state[s] = prev
    cc.set_linear_length(cache, cc.length(cache))


def describe(p: Plan, where: str = "", moved: float | None = None,
             filled: float | None = None, chunk: int = 0, carry: bool = False) -> str:
    """The request's one line (engines.py prints it): what moved, what is
    prefilled in how many forwards, and the time the moves and the middles
    took (`moved`, `filled`, seconds; the tail's prefill is the request's
    own); `carry` when the new tokens' writes into the linear-attention
    state were kept."""
    k = len(p.spans)
    f = p.forwards(chunk)
    line = (f"[drinkme.engine] suffix cache{where}: reused {p.surviving} surviving tokens in "
            f"{k} span{'' if k == 1 else 's'}, prefilled {p.prefilled} in {f} "
            f"forward{'' if f == 1 else 's'} (common prefix {p.prefix} of {p.n_prompt}, kept "
            f"in place; prefix reuse alone would have reused {p.plain}")
    if p.anchored:
        line += ("; linear-attention state carried from the slot's end"
                 + (" with the new tokens written in" if carry and p.middles() else "")
                 + (f", {p.dropped} token{'' if p.dropped == 1 else 's'} past the last span"
                    if p.dropped else ""))
    if moved is not None:
        line += f"; moved in {moved * 1000:.0f} ms"
    if filled is not None:
        m = sum(b - a for a, b in p.middles())
        line += f", {m} middle token{'' if m == 1 else 's'} prefilled in {filled * 1000:.0f} ms"
    return line + ")"
