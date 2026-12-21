"""The prefix cache's slot rules, torch-free and mlx-free: what one slot
holds, how many to keep, and which one a prompt runs on. Both engines keep
N whole cache states and pick among them by these functions — the torch
engine (serving/engines.py, whose module docstring is the design) and the
MLX engine (serving/engine_mlx.py, serving/prefix_mlx.py) — so the two
runtimes share one reuse rule rather than two that drift. What a slot's
`cache` and its checkpoints' tensors ARE is each engine's business; this
file only reads `cache is None`, the ids, the stamp and the checkpoint
list's `reach` (serving/ctx_checkpoints.py, torch-free too)."""

from __future__ import annotations

import os
import sys

from . import ctx_checkpoints

# One slot = the default engine. Anything else is an explicit ask
# (DRINKME_PREFIX_SLOTS), because more slots is more memory and the default
# must stay the allocation every release has made.
DEFAULT_SLOTS = 1
_GIB = 1024 ** 3


def _human(nbytes: float) -> str:
    """GiB once it is GiB, MiB below that. The exact byte count is always
    printed beside this, so the only job here is to be readable."""
    return (f"{nbytes / _GIB:.2f} GiB" if nbytes >= _GIB
            else f"{nbytes / (1024 ** 2):.1f} MiB")


class _Slot:
    """One whole cache state at a prefix boundary: the cache object (on the
    torch engine a StaticCache — attention KV + DeltaNet recurrent state +
    conv state, all of it, the hybrid keeps both layer kinds inside the one
    cache; on the MLX engine mlx-lm's per-layer cache list, the same three
    surfaces), the width it was allocated at, the ids whose KV is actually
    written, when it was last used, its context checkpoints
    (serving/ctx_checkpoints.py; off unless the engine turns them on), and
    the MTP head's KV for those ids (mtp.HeadKV on torch, mtp_mlx.HeadKV on
    MLX; None without a head, or when the slot holds none). Four
    more, kept only with the suffix cache on (serving/suffix_cache.py):
    `rope`, the rotary positions its ids were written at (None for text,
    a suffix_cache.Rows after images, suffix_cache.UNKNOWN when not
    known); `approx_at`, the first position whose state a suffix-cache
    reuse filled with reused states (None while a full prefill would give
    the same cache); and whose conversation it holds (suffix_cache.py,
    WHOSE SLOT): `scope`, the conversation key of the request that wrote
    it ("" for none, None when not known), and `opening`, a digest of that
    request's first user message (HFEngine._opening).
    Deliberately NOT a dataclass: slots are
    compared by IDENTITY (which slot object is this?), and a dataclass __eq__
    would make two empty slots equal and quietly answer "which one" wrong."""

    __slots__ = ("n", "cache", "alloc", "ids", "stamp", "ckpts", "head", "rope", "approx_at",
                 "scope", "opening")

    def __init__(self, n: int = 0, ckpt_max: int = 0, ckpt_media: int = 0):
        self.n = n  # its index, for the log lines
        self.cache = None
        self.alloc = 0
        self.ids: list[int] = []
        self.stamp = 0  # LRU clock reading of the last request that used it
        self.ckpts = ctx_checkpoints.Checkpoints(ckpt_max, media_max=ckpt_media)
        self.head = None
        self.rope = None
        self.approx_at = None
        self.scope = self.opening = None

    def clear(self) -> None:
        self.cache, self.alloc, self.ids, self.stamp, self.head = None, 0, [], 0, None
        self.rope = self.approx_at = self.scope = self.opening = None
        self.ckpts.clear()


def slots_from_env(explicit: int | None = None) -> int:
    """`explicit` (CLI --prefix-slots, prefix slots) -> how many whole cache states to
    keep; else DRINKME_PREFIX_SLOTS; else DEFAULT_SLOTS = 1, the default engine
    exactly. 0 is the prefix cache OFF: a per-request cache, nothing kept
    between calls (what /health reports as `slots: 0`).

    PRECEDENCE (--ctx/DRINKME_CTX is the standing precedent in this file's
    own `_ctx`): an explicit CLI value WINS over the
    env var when both are set — the flag is the more specific ask, given at
    the exact invocation that will use it, where the env var may be an old
    export sitting in a shell profile. Unset CLI (None) falls through to the
    env var untouched, so every existing DRINKME_PREFIX_SLOTS-only caller
    (bench/prefix_slots_verify.py, the tests) is unaffected.

    Garbage or a negative count warns and falls back rather than dying: a typo
    must not take the server down, and must not silently change what is
    served either (mtp.depth_from_env, same posture). There is no upper
    clamp on purpose — the residency guard is the real ceiling, and it
    refuses with arithmetic instead of a made-up constant."""
    if explicit is not None:
        if explicit < 0:
            print(f"[drinkme] --prefix-slots {explicit} is not a slot count of "
                  f"0 or more — using {DEFAULT_SLOTS}", file=sys.stderr, flush=True)
            return DEFAULT_SLOTS
        return explicit
    raw = os.environ.get("DRINKME_PREFIX_SLOTS", "").strip()
    if not raw:
        return DEFAULT_SLOTS
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        print(f"[drinkme] DRINKME_PREFIX_SLOTS={raw!r} is not a slot count of "
              f"0 or more — using {DEFAULT_SLOTS}", file=sys.stderr, flush=True)
        return DEFAULT_SLOTS
    return n


def pick_slot(slots: list, ids: list[int], n_prompt: int,
              need: int, fit=None) -> tuple[_Slot, int]:
    """Which slot this prompt runs on, and how many of its tokens that slot
    can serve. Pure: every mutation belongs to the caller.

    A slot is ELIGIBLE when its allocation covers the whole request and it
    can serve a prefix of the prompt while leaving at least one token to
    compute fresh logits from: `Checkpoints.reach`. With context checkpoints
    off (--ctx-checkpoints 0, or a cache they cannot handle) that is the
    single-slot rule, unchanged: the prompt must extend the ENTIRE written
    cache (lcp == len(slot.ids)). With them on, a prompt that parts from the
    slot is served up to the furthest point a rewind by length or a
    checkpoint reaches at or below the common prefix
    (serving/ctx_checkpoints.py; `fit` keeps that point out of a
    bidirectional image run), under llama.cpp's slot rule: only when that
    is more than ctx_checkpoints.SIMILARITY of the prompt. And one drinkme
    rule: a slot that would keep less than ctx_checkpoints.KEEP of its
    tokens holds another conversation, and is not taken while an untouched
    slot is free — N slots exist to keep N conversations warm. Among
    eligible slots the one serving MOST of the prompt wins; on a tie, one
    the prompt extends (nothing is discarded), then the least recently used.

    With no eligible slot the LEAST RECENTLY USED slot comes back with 0
    for the caller to rebuild cold. Two consequences worth naming: a match
    never evicts anything (it returns before this line), and untouched slots
    (stamp 0) fill in index order before any live slot is taken, because
    min() keeps the first of a tie."""
    free = any(s.cache is None for s in slots)
    best, best_key = None, (0,)
    for slot in slots:
        if slot.cache is None or need > slot.alloc:
            continue
        lcp = 0
        for a, b in zip(ids, slot.ids):
            if a != b:
                break
            lcp += 1
        n = slot.ckpts.reach(lcp, len(slot.ids), n_prompt, fit)
        extends = n == len(slot.ids)
        if not extends and (n <= ctx_checkpoints.SIMILARITY * n_prompt
                            or free and n < ctx_checkpoints.KEEP * len(slot.ids)):
            continue
        key = (n, extends, -slot.stamp)
        if n > 0 and key > best_key:
            best, best_key = slot, key
    if best is not None:
        return best, best_key[0]
    return min(slots, key=lambda s: s.stamp), 0


def _common(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
