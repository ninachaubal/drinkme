"""The speculation knobs both engines read, torch-free and mlx-free.

serving/mtp.py (the torch engine) and serving/speculator_np.py (the MLX
engine, which runs without torch) resolve DRINKME_SPEC, DRINKME_MTP_DEPTH,
DRINKME_MTP_BAIL_WINDOW / _FLOOR and DRINKME_MTP_REARM the same way, so the
parsing and the decided defaults live here once. mtp.py re-exports every
name below and wraps the readers with its own warning sink and its own
depth ceiling (the torch verify batch's fused window); the MLX engine passes
its own ceiling (metal/gemv_radix.MC_MAX). The meaning of each default is
mtp.py's module docstring (ADAPTIVE BAIL, THE BAIL RE-ARMS); docs/cli.md
lists the variables.

Every reader follows mtp.depth_from_env's rule: a value it cannot use is the
default plus one stderr line, never fatal (a typo in an env var must not
take the server down, and must say so). A draft depth past the engine's
verify window is held to the window, with one line, as ngram.params_from_env
holds DRINKME_NGRAM_TOKENS.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, NamedTuple

from . import ngram

# The auto-mode draft depth (k = 4 drafts, a verify batch of M = 5 rows).
DEFAULT_DEPTH = 4
# The adaptive bail's decided trigger: rolling acceptance over this many
# DRAFTED positions below this floor sends the request to the serial loop.
BAIL_WINDOW = 64
BAIL_FLOOR = 0.08
# The re-arm: serial tokens after a trip, the backoff cap, and how many
# windows' worth of drafted positions a re-armed window must hold above the
# floor to reset the backoff.
REARM_DEFAULT = 64
REARM_CAP = 512
REARM_SURVIVE_WINDOWS = 2

_warned: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _warned:
        _warned.add(key)
        print(f"[drinkme.spec] {msg}", file=sys.stderr)


Warn = Callable[[str, str], None]


def bail_from_env(window_default: int = BAIL_WINDOW, floor_default: float = BAIL_FLOOR,
                  warn: Warn | None = None) -> tuple[int, float]:
    """DRINKME_MTP_BAIL_WINDOW (drafted positions, an integer >= 1) and
    DRINKME_MTP_BAIL_FLOOR (0..1; 0 = never bail). Unset = the defaults
    given; anything unparsable or out of range is the default with one
    line through `warn`."""
    warn = warn or _warn_once
    window, floor = window_default, floor_default
    raw = os.environ.get("DRINKME_MTP_BAIL_WINDOW")
    if raw is not None and raw.strip():
        try:
            n = int(raw)
            if n < 1:
                raise ValueError(raw)
            window = n
        except ValueError:
            warn("bail_window", f"DRINKME_MTP_BAIL_WINDOW={raw!r} is not an "
                                f"integer >= 1; using {window_default}")
    raw = os.environ.get("DRINKME_MTP_BAIL_FLOOR")
    if raw is not None and raw.strip():
        try:
            f = float(raw)
            if not 0.0 <= f <= 1.0:  # also rejects nan
                raise ValueError(raw)
            floor = f
        except ValueError:
            warn("bail_floor", f"DRINKME_MTP_BAIL_FLOOR={raw!r} is not a "
                               f"number in 0..1; using {floor_default}")
    return window, floor


def rearm_from_env(default: int = REARM_DEFAULT, warn: Warn | None = None) -> int:
    """DRINKME_MTP_REARM: tokens on the serial loop after a trip before the
    bail re-arms. Unset = `default`; 0 = a one-way latch, never re-arm;
    anything unparsable is the default with one line through `warn`."""
    warn = warn or _warn_once
    raw = os.environ.get("DRINKME_MTP_REARM")
    if raw is None or raw.strip() == "":
        return default
    try:
        n = int(raw)
    except ValueError:
        warn("rearm", f"DRINKME_MTP_REARM={raw!r} is not an integer; using {default}")
        return default
    return max(0, n)


def depth_from_env(ceiling: int, too_deep: Callable[[int], str] | None = None,
                   warn: Warn | None = None) -> int | None:
    """DRINKME_MTP_DEPTH -> draft depth k >= 1, or None meaning AUTO (the
    caller resolves auto to DEFAULT_DEPTH iff the checkpoint carries a
    head). Garbage or a depth below 1 is AUTO with a line; a depth past
    `ceiling` (the engine's deepest draft count inside its verify window)
    is `ceiling`, with the line `too_deep(k)` says. Past the window a
    verify leaves the multi-column kernels (the torch runtime's MC_MAX is
    8 rows, so 7 drafts): each packed Linear decodes a transient BF16 copy
    per verify, a raw narrow Linear loses its row identity with the serial
    step, and CUDA graphs would capture verify widths no gate covered."""
    warn = warn or _warn_once
    raw = os.environ.get("DRINKME_MTP_DEPTH", "").strip()
    if not raw:
        return None
    try:
        k = int(raw)
    except ValueError:
        k = 0
    if k < 1:
        warn("badenv", f"DRINKME_MTP_DEPTH={raw!r} is not a draft depth of 1 or "
                       "more — using the default (DRINKME_SPEC=off turns speculation off)")
        return None
    if k > ceiling:
        line = (too_deep(k) if too_deep is not None
                else f"DRINKME_MTP_DEPTH={k} is past this engine's deepest draft depth, {ceiling}")
        warn("deepk", f"{line} Using depth {ceiling}.")
        return ceiling
    return k


class SpecPlan(NamedTuple):
    """Everything the environment decides about speculation, resolved ONCE
    per engine instead of once per request. `mode` is ngram.resolve_mode's
    answer, `depth` the cycle's draft budget, tokens/hi/lo the lookup's
    (num_speculative_tokens, prompt_lookup_max, prompt_lookup_min), and
    rearm / bail_window / bail_floor the adaptive bail's three knobs."""

    mode: str
    depth: int
    tokens: int
    hi: int
    lo: int
    rearm: int = REARM_DEFAULT  # DRINKME_MTP_REARM (rearm_from_env)
    bail_window: int = BAIL_WINDOW  # DRINKME_MTP_BAIL_WINDOW (bail_from_env)
    bail_floor: float = BAIL_FLOOR  # DRINKME_MTP_BAIL_FLOOR (bail_from_env)


def spec_plan(has_head: bool, mtp_depth: int | None, ceiling: int,
              depth_default: int = DEFAULT_DEPTH,
              bail: tuple[int, float] | None = None,
              rearm: int | None = None) -> SpecPlan:
    """The plan for an engine holding a head (`has_head`) or not.
    `mtp_depth` is depth_from_env's answer (None = AUTO). `ceiling` caps the
    lookup's num_speculative_tokens (ngram.params_from_env). The DEPTH stays
    the head's whenever a head is resident — so `mtp` and `ngram+mtp` run
    the verify batch MTP is gated on, and the lookup is capped to it — and
    is the lookup's own num_speculative_tokens when there is no head.
    `bail` / `rearm` are the caller's readings (bail_from_env /
    rearm_from_env), read here when not given."""
    mode = ngram.resolve_mode(has_head)
    tokens = hi = lo = 0
    if mode in ("ngram", "ngram+mtp"):
        tokens, hi, lo = ngram.params_from_env(ceiling)
    depth = depth_default if mtp_depth is None else mtp_depth
    window, floor = bail if bail is not None else bail_from_env()
    return SpecPlan(mode, tokens if mode == "ngram" else depth, tokens, hi, lo,
                    rearm_from_env() if rearm is None else rearm, window, floor)
