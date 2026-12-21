"""qwen4_exp's QSA indexer (Qwen sparse attention; transformers 5.26
Qwen4ExpTextQSAIndexer), with chunked scoring and its exact dense fast path.

WHAT QSA IS. On an indexed layer each token projects `indexer_n_heads` query
heads and one key head (index_qk_proj; the queries RMS-normed and rotated).
A row's valid tokens are cut, in order, into groups of
`indexer_compress_ratio` (r) tokens; a group's key is the mean of its raw
keys (in float32, cast back), k_layernorm'd and rotated at the group's first
token. A query scores each group it sees whole sum_h relu(q_h . k) / sqrt(d),
keeps the top `indexer_budget / r` groups, and attends to their tokens plus
its incomplete tail; every other token is out of an otherwise ordinary
gated attention.

transformers 5.26's contract. The indexer's `attention_mask` is the row's
cumulative valid-token counts, [B, kv + 1] (masking_utils.
create_compression_mask; padding adds no count), so a query sees the first
`count` valid tokens of its row: the visible sets of one row are always
nested prefixes of one order. Its output is KV indices, [B, S, budget + r -
1], -1 where a slot is unused, which the attention turns into its mask
(build_attention_mask_from_topk). Its cache, per QSA layer, holds one pooled
key per group and the incomplete group's raw (key, cos, sin) (transformers'
StaticCompressedLayer; drinkme's live layer, kvcache.
LiveStaticCompressedLayer, also keeps every token's raw states so that it
rewinds by length).

THE DENSE FAST PATH (exact). A query that sees at most (budget // r) * r +
r - 1 tokens has at most budget // r complete groups, so the top-k keeps all
of them and the tail is the rest: its selection is every token it sees. Every
query of a forward sees at most kv tokens (the counts' width less one), so a
forward whose kv is within `dense_window(config)` (2,051 on
Qwen3.8-Flash-Next: budget 2,048, r 4) skips the scoring and the top-k on its
shape alone, without a device read, and returns the visible tokens' indices.
The pooled keys and the tail are still written to the cache, so a later
query beyond the window scores groups it never computed.

THE CHUNKED SCORING (beyond the window). transformers scores every query
against every group of the cache in one [B, S, heads, groups] float32
tensor (a 32,768-token prefill over 8,192 groups with 4 heads is 4.3 GB).
The batched route computes the same projections, groups, pooled keys and
cache write, then scores and selects a chunk of queries at a time, each
chunk's scores at most SCORE_ELEMS elements: the same matmul and reduction
per query, and transformers' own select_compression_indices over the counts
cut at the chunk's last query (the counts before a query are all its
selection reads). Where two groups tie at the top-k boundary the two routes
may keep different ones (torch.topk's order inside a tie is its own), so the
route is held to the reference by its selections on tie-free scores
(tests/test_qwen4_exp.py), and by logit agreement, never by token identity.
A packed-sequence mask (1-D counts, from `cu_seq_lens_q`, which drinkme's
engine never builds) takes transformers' own forward.

DRINKME_QSA=reference keeps transformers' indexer (the A/B and the
fallback); the route is in the routing record as "qsa" and the engine
string's last segment (`qsa batched|reference`), for a tree that has
indexed layers only. Both routes read and write the same cache.
"""

from __future__ import annotations

import math
import os
import sys
import types

import torch

ENV = "DRINKME_QSA"
ROUTES = ("batched", "reference")
# qwen4_exp's, and qwen4_moe's (transformers 5.26: the same code renamed)
INDEXER_CLASSES = frozenset({"Qwen4ExpTextQSAIndexer", "Qwen4MoeTextQSAIndexer"})
# the batched route's score tensor, [B, queries, heads, groups] in float32,
# is built in chunks of queries of at most this many elements (128 MiB)
SCORE_ELEMS = 1 << 25


def indexers(model) -> list:
    """The tree's QSA indexer modules, in layer order ([] for a stub without
    modules)."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return []
    return [m for m in modules() if type(m).__name__ in INDEXER_CLASSES]


def dense_window(config) -> int | None:
    """The most tokens a query can see and still attend densely ((budget //
    ratio) * ratio + ratio - 1: budget + ratio - 1 when ratio divides the
    budget), or None for a config without QSA."""
    cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    budget = getattr(cfg, "indexer_budget", None)
    ratio = getattr(cfg, "indexer_compress_ratio", None)
    return None if budget is None or ratio is None else (budget // ratio + 1) * ratio - 1


def route_from_env() -> str:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "batched"):
        return "batched"
    if v == "reference":
        return "reference"
    raise ValueError(f"{ENV}={v!r}: batched (the default) or reference")


def install(model, route: str | None = None) -> str | None:
    """Bind `route` (route_from_env's when None) on every QSA indexer of the
    tree; idempotent. Returns the route, or None for a tree without indexed
    layers."""
    found = indexers(model)
    if not found:
        return None
    route = route_from_env() if route is None else route
    if route not in ROUTES:
        raise ValueError(f"qsa route {route!r} is not one of {ROUTES}")
    for mod in found:
        if route == "batched":
            mod.forward = types.MethodType(indexer_forward, mod)
        else:
            mod.__dict__.pop("forward", None)
        mod._drinkme_qsa = route
    return route


def _modeling(self):
    return sys.modules[type(self).__module__]


def indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    """Qwen4ExpTextQSAIndexer.forward with chunked scoring and the dense
    fast path (module docstring): the same projections, pooled keys, cache
    write and output (KV indices, [B, S, budget + r - 1], -1 unused)."""
    if attention_mask.ndim != 2:  # packed sequences: transformers' own
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask,
                                  cache=cache, **kwargs)
    mod = _modeling(self)
    rope = mod.apply_rotary_pos_emb
    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    r = self.compress_ratio
    tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None

    cos, sin = position_embeddings
    q, k = torch.split(self.index_qk_proj(hidden_states),
                       [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
                       dim=-1)
    k = k.reshape(*hidden_shape).squeeze(2)
    rope_dim = cos.shape[-1]
    states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
    groups, tail = mod.prepare_compression_groups(states, attention_mask, group_size=r, tail=tail)
    keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
    k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k = rope(k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2).squeeze(2)
    if cache is not None:
        k = cache.update_compressed_states(k, self.layer_idx, attention_mask, seq_length,
                                           group_size=r, tail=tail, groups=groups)

    width = self.token_budget + r - 1
    if attention_mask.shape[-1] - 1 <= (self.token_budget // r + 1) * r - 1:
        return _dense(attention_mask, seq_length, width)  # THE DENSE FAST PATH
    q = self.q_layernorm(q.reshape(*hidden_shape))
    q = rope(q, cos=cos, sin=sin, unsqueeze_dim=2)
    return _select(self, mod, q, k, attention_mask)


def _dense(attention_mask, seq_length: int, width: int) -> torch.Tensor:
    """Every token each query sees, as KV indices in rank order: the ranks
    below its count (0 for a padding query, as select_compression_indices
    has it), converted as select_compression_indices converts its ranks."""
    counts = attention_mask[:, -(seq_length + 1):, None]
    query_counts = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)
    ranks = torch.arange(width, device=attention_mask.device)
    ranks = ranks.masked_fill(ranks >= query_counts, -1)
    return (torch.searchsorted(attention_mask, ranks.flatten(1), right=True, out_int32=True).reshape_as(ranks)
            - 1 + attention_mask[0, 0])


def _select(self, mod, q, k, attention_mask) -> torch.Tensor:
    """transformers' scores and selection, a chunk of queries at a time
    (module docstring, THE CHUNKED SCORING)."""
    batch_size, seq_length, heads, _ = q.shape
    keys = k.transpose(-1, -2).float().unsqueeze(1)
    chunk = max(1, SCORE_ELEMS // max(1, batch_size * heads * k.shape[-2]))
    width = attention_mask.shape[-1]
    out = []
    for a in range(0, seq_length, chunk):
        b = min(seq_length, a + chunk)
        scores = torch.matmul(q[:, a:b].float(), keys)
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
        # the counts up to this chunk's last query: its queries' own last b - a + 1
        out.append(mod.select_compression_indices(scores, attention_mask[:, :width - (seq_length - b)],
                                                  self.token_budget, group_size=self.compress_ratio))
    return out[0] if len(out) == 1 else torch.cat(out, dim=1)
