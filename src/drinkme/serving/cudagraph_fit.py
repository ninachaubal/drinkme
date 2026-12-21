"""What CUDA graphs cost in device memory, and whether a model will use them:
the torch-free half of serving/cudagraph.py, so the fit checks that run
before torch loads (packs.rank_fits, suggest) charge the same bytes the
engine charges at load.

WHAT A CACHE'S GRAPHS HOLD (serving/cudagraph.py, "MEMORY"): every graph
captured against one cache (the decode step, the MTP re-arm step and each
speculative verify width) allocates from ONE private pool, and on a
DeltaNet hybrid the verify graphs write each row's recurrent state into one
buffer per cache that every width shares. So a cache's graphs cost

    POOL_BYTES + (rows - 1) x one row's DeltaNet recurrent states

where `rows` is the widest verify step (MTP depth + 1, or the n-gram
proposer's draft count + 1) and the last row is never stored (a verify
that keeps every row needs no rewind; mtp._restore_rows). Measured with
bench/cuda_graph_gate.py `--memory` after capturing every step serve
replays into one cache (one private pool
per graph, the old layout, in brackets):

    Qwen3-8B, L4, decode + n-gram verify 1..6 (7 graphs)
        pool: stock 24 MiB (94), compressed 38 MiB (114); no row buffer
    Qwen3.8-27B, H100, decode + re-arm + MTP verify 1..5 (7 graphs)
        pool: stock 54 MiB, compressed 98 MiB; row buffer 4 x 144 MiB
        = 576 MiB; together 630 / 674 MiB (2,454 / 2,470 MiB)

POOL_BYTES is the largest pool measured; the row buffer is exact from
the config. Capturing the same widths on a second cache reserved the same
bytes.

The charge is per cache: a prefix slot holds one (and `--prefix-slots 0`
one reusable scratch cache). Nothing is charged where graphs do not run:
ROCm, Metal, the CPU, `DRINKME_CUDA_GRAPHS=0`, a family not on VERIFIED.
"""

from __future__ import annotations

import os

from . import ngram, spec_env

ENV = "DRINKME_CUDA_GRAPHS"

# (model_type, mode) pairs that passed bench/cuda_graph_gate.py's bar on
# CUDA. mode "decode" is the serial M = 1 step; "verify" the speculative
# verify widths (MTP and n-gram), which are graphed only together with
# "decode" (engines.py never mixes a graphed step with an eager verify).
# Keyed by family, not by compression profile: each entry passed the bar
# on a sip pack and on a gulp pack (gulp's scheduled decoder, one more scan
# level per tier), which are GATED_PROFILES.
VERIFIED = frozenset({
    ("qwen3", "decode"),         # Qwen3-8B sip and gulp, L4; sip, H100
    ("qwen3", "verify"),         # n-gram, M = 2..6, 8: sip and gulp, L4; sip M = 2..5, 8, H100
    ("qwen3_5_text", "decode"),  # Qwen3.8-27B sip and gulp (DeltaNet hybrid), H100
    ("qwen3_5_text", "verify"),  # MTP at depth 4, M = 2..5; sip and gulp, H100
    # Qwen3-30B-A3B-Instruct-2507, A100 80GB (2026-11-01):
    # replay bitwise its eager static step at M = 1..6 on sip and gulp, both
    # arms on sip; serve's generate graph vs eager agree or near-tie; the 4k
    # step 12.1 (sip) / 16.8 (gulp) ms against eager 35.6 / 82.3, 16k 13.3
    # against 34.4 (sip); one cache's 7 graphs 24 MiB, under POOL_BYTES. Its
    # static step needs cudagraph.register_masks. NOT "verify": across arms
    # one n-gram run parted at a margin of 0.75 where stock's top two tied
    # (above agreement.NEAR_TIE_MARGIN), so speculating requests decode eager
    ("qwen3_moe", "decode"),
    # Qwen3.6-35B-A3B, A100-SXM4-80GB (2026-11-02),
    # the Qwen3.5 MoE's text tree (DeltaNet hybrid, the shared expert as
    # slot k+1): replay bitwise its eager static step at M = 1..6 on sip
    # (both arms) and gulp, and with all widths in one pool; serve's
    # generate graph vs eager and n-gram vs serial, and across arms, near-
    # ties only; the 4k step 10.4 (sip) / 14.8 (gulp) ms against eager 49.4 /
    # 70.9, 16k 10.7 against 56.1 (sip); one cache's 7 graphs a 54 MiB pool
    # plus the 300 MiB row buffer. "verify" for n-gram's widths (M = 2..6):
    # bench/moe_agreement.py through the verify's trunk at 6 rows a step
    # PASS at 1.27x the twin floor's KL; MTP is opt-in on CUDA
    # (mtp.FAMILY_TARGETS) and its widths were not run
    ("qwen3_5_moe_text", "decode"),
    ("qwen3_5_moe_text", "verify"),
    # NVIDIA-Nemotron-3.5-Lightning-30B-A3B, A100-SXM4-80GB (same branch;
    # Mamba2 hybrid, its MoE layers' cache entries cudagraph.STATELESS_KINDS):
    # replay bitwise at M = 1 on sip (both arms) and at M = 1..6 on gulp;
    # serve's generate graph vs eager the same text on sip, a near-tie on
    # gulp, across arms the same text; the 4k step 11.4 (sip) / 29.3 (gulp)
    # ms against eager 40.9 / 51.8, 16k 11.5 against 42.8 (sip); decode's
    # pool 2 MiB. It never speculates (mtp: Mamba2 mixers take no rewind),
    # so its decode step is all its serve decode
    ("nemotron_h", "decode"),
})

# The compression profiles every VERIFIED entry was gated on: every profile
# `drinkme pack` writes (codec/radix_pack.PUBLIC_PROFILES). A new one keys
# VERIFIED by profile, or passes the gate first. "balanced", which a pack
# may name but `drinkme pack` does not write, was not gated.
GATED_PROFILES = ("sip", "gulp")

# The largest graph pool one cache's graphs reserved, over the models and
# cards measured (module docstring), rounded up to the allocator's 2 MiB
# segment: temporaries of an M <= 8 row forward, the graphs' static outputs
# and the conv windows of the verify rows.
POOL_BYTES = 98 * 1024**2

# The verify widths a speculating request replays, as the default plans
# draw them: MTP at spec_env.DEFAULT_DEPTH (4) drafts, n-gram at
# ngram.DEFAULT_TOKENS (5). Both modules are torch-free.
MTP_ROWS = spec_env.DEFAULT_DEPTH + 1
NGRAM_ROWS = ngram.DEFAULT_TOKENS + 1
# The deepest draft count the torch engine verifies, mtp.FUSED_M_MAX - 1:
# DRINKME_MTP_DEPTH and DRINKME_NGRAM_TOKENS are both held to it
# (spec_env.depth_from_env, ngram.params_from_env). Copied, not imported:
# mtp imports torch; tests/test_cudagraph_fit.py holds the two equal.
MAX_DRAFTS = 7
# The families whose MTP head the default plan loads only on these targets
# (serving/mtp.FAMILY_TARGETS, copied for the same reason;
# tests/test_cudagraph_fit.py holds the two equal). Graphs run on CUDA
# only, so where a family lists no sm target, a head-carrying checkpoint's
# default plan there is n-gram's (the Qwen3.5 MoE: the head loads on
# gfx1151, n-gram runs on an A100).
MTP_AUTO_TARGETS = {"qwen3_5_moe": ("gfx1151",), "qwen3_5_moe_text": ("gfx1151",)}


def env_off() -> bool:
    return os.environ.get(ENV, "").strip() == "0"


def family_of(config: dict | None) -> str | None:
    """The VERIFIED key a config.json loads as: a vision checkpoint whose
    text tree is what the engine serves (Qwen3.8-27B: `qwen3_5` with a
    `qwen3_5_text` text_config) keys on the text config's model_type, as
    the loaded model's config does."""
    if not config:
        return None
    text = config.get("text_config")
    if isinstance(text, dict) and text.get("model_type"):
        return text["model_type"]
    return config.get("model_type")


def _text(config: dict) -> dict:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def row_state_bytes(config: dict) -> int:
    """One verify row's DeltaNet recurrent states across every linear
    layer, float32 (the recurrence's own output dtype): heads x key dim x
    value dim x 4 bytes per layer. 0 for a model without linear attention."""
    t = _text(config)
    kinds = t.get("layer_types") or []
    n = sum(1 for k in kinds if k == "linear_attention")
    if not n:
        return 0
    heads = int(t.get("linear_num_value_heads") or 0)
    dk = int(t.get("linear_key_head_dim") or 0)
    dv = int(t.get("linear_value_head_dim") or 0)
    return n * heads * dk * dv * 4


def cache_bytes(config: dict, rows: int) -> int:
    """What one cache's graphs hold when the widest verify step is `rows`
    rows (1 = no speculation): the module docstring's formula."""
    return POOL_BYTES + max(rows - 1, 0) * row_state_bytes(config)


def _quiet(key: str, msg: str) -> None:
    """The readers' warning sink for a fit check: the engine says it at load."""


def ngram_rows() -> int:
    """The n-gram proposer's verify width: DRINKME_NGRAM_TOKENS drafts as
    ngram.params_from_env reads them (unset or not an integer = the default,
    held to 1..MAX_DRAFTS), plus one."""
    raw = os.environ.get("DRINKME_NGRAM_TOKENS", "").strip()
    try:
        k = int(raw) if raw else ngram.DEFAULT_TOKENS
    except ValueError:
        k = ngram.DEFAULT_TOKENS
    return max(1, min(MAX_DRAFTS, k)) + 1


def spec_rows(config: dict, platform: str | None = None) -> int:
    """The widest verify step the default plan replays: 1 under
    DRINKME_SPEC=off; n-gram's (ngram_rows) under DRINKME_SPEC=ngram, which
    never loads a head (ngram.wants_head); MTP's (DRINKME_MTP_DEPTH, held to
    MAX_DRAFTS, default 4, plus one) when the checkpoint carries a head the
    plan loads; else n-gram's. Without DRINKME_MTP_DEPTH the head is not
    loaded on CUDA for a family MTP_AUTO_TARGETS keeps to other targets."""
    spec = os.environ.get("DRINKME_SPEC", "").strip().lower()
    if spec == "off":
        return 1
    if spec != "ngram" and int(_text(config).get("mtp_num_hidden_layers") or 0) > 0:
        depth = spec_env.depth_from_env(MAX_DRAFTS, warn=_quiet)
        if depth is not None:
            return depth + 1
        targets = MTP_AUTO_TARGETS.get(family_of(config))
        if not (platform == "cuda" and targets is not None and not any(t.startswith("sm") for t in targets)):
            return MTP_ROWS
    return ngram_rows()


def will_graph(config: dict | None, platform: str | None) -> bool:
    """serving/cudagraph.decide()'s answer ahead of loading: `platform`
    is "cuda" | "rocm" | "metal" | "cpu" (the device the model will run on)
    or None when unknown (nothing charged)."""
    return (platform == "cuda" and not env_off()
            and (family_of(config), "decode") in VERIFIED)


def charge_bytes(config: dict | None, platform: str | None, caches: int) -> int:
    """The graph memory a fit check charges: `caches` x cache_bytes at the
    default plan's widest verify step, or 0 where graphs will not run (and
    when there is no config to read). A family whose verify widths are not
    verified replays the decode step only (engines.py decodes a speculating
    request eager then), so it is charged the pool alone."""
    if config is None or not will_graph(config, platform):
        return 0
    rows = spec_rows(config, platform) if (family_of(config), "verify") in VERIFIED else 1
    return max(caches, 1) * cache_bytes(config, rows)
