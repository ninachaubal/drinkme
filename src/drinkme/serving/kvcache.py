"""The prefix slot's KV cache: a StaticCache whose full-attention layers hand
attention the LIVE window of their allocation, never the whole of it.

transformers-5's `StaticLayer.update` returns keys/values at their full
`max_cache_len` and `get_mask_sizes` reports that width, so every decode
step attends across the ALLOCATION, not the conversation. With the slot at
`HFEngine.KV_FLOOR` = 4096 and a 204-token request that is, per layer, per
token: a `[1, 1, 1, 4096]` mask (masking_utils never skips the q_len-1 mask
for a compileable cache), `repeat_kv` copying K and V across all 4096
columns for GQA (`use_gqa_in_sdpa` requires no mask), and the efficient
kernel over 4096 columns. Measured on Strix Halo (Qwen3-8B sip,
torch.profiler):
88.6 ms/token at alloc 4096 against 60.2 at 256 — attn_fwd 16.4 ms vs 1.0,
the repeat_kv clone 13.1 vs 0.9 — served 11.29 tok/s against the bench's
16.55 (0.68x); with the window live-sized, 16.6 (1.00x), same transcript.
`--prefix-slots 0` never shows this: its per-request cache is sized
n_prompt + max_new.

`LiveStaticLayer` keeps a python int `live` beside the tensor counter — the
rows written so far, advanced in `update()` by the rows just written (a
shape, never a device read) — returns `keys[:, :, :live]` /
`values[:, :, :live]` and reports `(live, 0)` to the mask. The write itself
is StaticLayer's own (index_copy_ at `cumulative_length`, the 0-dim tensor
mtp.py rewinds in place); the int only says how much of the buffer is
conversation. Two paths move the tensor counter behind the int's back and
call the int back into line: `rewind(drop)` after a rejected verify batch
(mtp.py's full-attention branch) and `resync()` after a slot restore wrote
the counter tensor (slotstore.apply_state). Sliding-window layers (gemma-4)
track their window with `cumulative_length_int` and retain their static mask
policy; linear-attention layers have no width. Both keep their upstream class.
Compressed layers (qwen4_exp's QSA) are LiveStaticCompressedLayer, which
also rewinds their compression tail (its docstring).

For full-attention/DeltaNet layouts the live layer reports
`is_compileable=False`: its returned shape grows, and this lets SDPA omit
the redundant single-query causal mask and use grouped KV heads directly.
Mixed layouts with untouched StaticLayer subclasses keep StaticLayer's mask
policy, since those layers can still return unwritten buffer capacity.
See docs/serve-kernels.md for the attention-backend implications.

Numerics: the columns the window drops were masked to -inf — exp(-inf) is
exactly 0 and adds nothing — so the same kernel over the live width returns
the same values it did over the allocation (measured: the served transcript
sha 17e9a68af34a54dd at alloc 4096, 256, 204 and with this window).
"""

from __future__ import annotations

import torch
from transformers import StaticCache
# qwen4_exp's QSA layers (transformers 5.26). No fallback: a transformers
# without the class must fail here, loudly, not serve its QSA layers
# unwrapped (docs/serve-kernels.md#qsa-indexer)
from transformers.cache_utils import StaticCompressedLayer, StaticLayer


class LiveStaticLayer(StaticLayer):
    """StaticLayer that returns its live window (module docstring)."""

    # The returned width grows on each forward, so this is not a fixed-shape
    # compileable cache. Leaving StaticLayer's True here also forces SDPA to
    # build a mask for a single query, even though every returned KV row is
    # valid. That mask prevents native grouped-query attention and makes
    # Transformers copy K/V once per query-head group on every decode step.
    # Padding and multi-token suffixes still get their masks from
    # Transformers' normal checks; mixed static layouts opt back in below.
    is_compileable = False

    def __init__(self, max_cache_len: int, **kwargs):
        super().__init__(max_cache_len=max_cache_len, **kwargs)
        self.live = 0
        # True only inside a static step (serving/cudagraph.py): the whole
        # allocation goes to attention, whose marker carries the live
        # length on the device; a slice by the int would be baked into a
        # captured graph
        self.whole = False

    def update(self, key_states, value_states, *args, **kwargs):
        keys, values = super().update(key_states, value_states, *args, **kwargs)
        self.live += key_states.shape[-2]
        if self.whole:
            return keys, values
        return keys[:, :, :self.live], values[:, :, :self.live]

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # called before this forward's update: the width attention will see
        return self.live + query_length, 0

    def get_seq_length(self) -> int:
        """The int, not the tensor. StaticLayer's own returns the 0-dim
        `cumulative_length`, and masking_utils tests the mask's q_offset
        with `q_offset == 0` on every multi-row forward (`_ignore_causal_
        mask_sdpa`): on a tensor that `if` is a `bool(tensor)` — a
        device->host sync at the top of every MTP verify batch, before one
        of its kernels is enqueued (the M=1 step
        returns early on q_length == 1 and never reaches it). The int is the
        same number (update/rewind/resync/reset keep it so) and is what
        transformers' own StaticSlidingWindowLayer returns here."""
        return self.live

    def rewind(self, drop: int) -> None:
        """Un-write the last `drop` rows: the tensor counter in place (its
        static address survives, as mtp.py's rewind requires) and the int
        with it. The rows stay in the buffer; the window no longer reaches
        them."""
        if drop < 0 or drop > self.live:
            raise ValueError(f"rewind {drop} rows of a {self.live}-row window")
        if drop:
            self.cumulative_length.sub_(drop)
            self.live -= drop

    def resync(self) -> None:
        """The int from the tensor — after a restore overwrote the counter
        (one device read, at restore time only)."""
        self.live = int(self.cumulative_length) if self.is_initialized else 0

    def reset(self) -> None:
        super().reset()
        self.live = 0


class LiveStaticCompressedLayer(LiveStaticLayer, StaticCompressedLayer):
    """transformers' StaticCompressedLayer (qwen4_exp's QSA layers) with
    LiveStaticLayer's live window over its KV, and a rewind by length to any
    n, so that to every cache surface (ctx_checkpoints, mtp.py's rewind,
    slotstore) it is a plain full layer.

    transformers keeps, per stream (qwen4_exp has one, "indexer"), one pooled
    key per group of `group_size` tokens (`compressed_states`) and the raw
    (key, cos, sin) of the incomplete group (`compression_tails`). Two
    things of upstream's do not hold under a live window and a rewind:

      - it sizes the pooled keys at their first update from the counts'
        width, which here is the live window (get_mask_sizes: live + q), so
        the first decode step that opens a group past the prefill's last
        writes past the end. Here the pooled keys are allocated at their
        first update from `max_cache_len` (ceil(max_cache_len / group_size)
        rows), so no shape depends on the first prompt;
      - its rollback (`crop`) rebuilds the tail from a history it records
        for one forward only (`record_past`). A rejected draft, a context
        checkpoint and a slot cut need any n, mid-group included.

    So the layer keeps two buffers of its own, both sized from
    `max_cache_len` at the first update: `raw_states[name]`, [B,
    max_cache_len, D], every valid token's raw (key, cos, sin) state by its
    rank in the stream (D = the indexer head dim + 2 x the rotary dim), and
    `stream_counts`, [B, max_cache_len + 1] int64, the valid tokens before
    each position (the indexer's counts, which count padding out). A rewind
    to n reads the count at n, c, and rebuilds each tail from the raw states
    of ranks (c // g) * g .. c - 1, zeros after them, which is the tail a
    cache fed only those n tokens holds. The pooled keys of the c // g
    complete groups are untouched and are that cache's; the rows from c // g
    on are never read before they are written again (the indexer masks every
    group that is not complete to -inf before its top-k, and the next update
    writes from group c // g on)."""

    def __init__(self, max_cache_len: int, **kwargs):
        super().__init__(max_cache_len=max_cache_len, **kwargs)
        self.raw_states: dict[str, torch.Tensor] = {}
        self.stream_counts: torch.Tensor | None = None
        self.group_sizes: dict[str, int] = {}

    def update_compressed_states(self, states, attention_mask, query_length, group_size=1,
                                 name="indexer", tail=None, groups=None):
        """transformers' update, after allocating from `max_cache_len` and
        keeping this forward's raw states. `attention_mask` is the counts
        over this layer's live window (masking_utils.create_compression_mask:
        width live + 1, this forward's KV already written); `groups` and
        `tail` are prepare_compression_groups': the raw window from the
        previous tail's first slot, cut into groups, and the new tail."""
        if tail is None or groups is None:
            raise ValueError("a live compressed layer keeps each token's raw states: "
                             "pass the tail and the raw groups")
        if attention_mask.ndim != 2 or attention_mask.shape[-1] != self.live + 1:
            raise ValueError(f"counts of shape {tuple(attention_mask.shape)} do not span "
                             f"this layer's {self.live}-row live window")
        if name not in self.compressed_states:
            batch = states.shape[0]
            self.compressed_states[name] = states.new_zeros(
                batch, -(-self.max_cache_len // group_size), states.shape[-1])
            self.raw_states[name] = groups.new_zeros(batch, self.max_cache_len, groups.shape[-1])
            self.group_sizes[name] = group_size
            if self.stream_counts is None:
                self.stream_counts = attention_mask.new_zeros(batch, self.max_cache_len + 1)
        counts = attention_mask[:, -(query_length + 1):]
        start = counts[:, :1]
        # rank start + j sits at slot start % g + j of the window (groups ++
        # tail: the window's last group is the tail whenever it holds a token)
        window = torch.cat((groups.flatten(1, 2), tail), dim=1)
        j = torch.arange(query_length, device=window.device)
        dim = window.shape[-1]
        new = window.gather(1, (start % group_size + j)[..., None].expand(-1, -1, dim))
        new = new.masked_fill((j >= counts[:, -1:] - start)[..., None], 0)
        self.raw_states[name].scatter_(1, (start + j)[..., None].expand(-1, -1, dim), new)
        first = self.live - query_length
        self.stream_counts[:, first:first + query_length + 1] = counts
        return super().update_compressed_states(states, attention_mask, query_length,
                                                group_size, name, tail, groups)

    def tail_at(self, name: str, n: int) -> torch.Tensor:
        """The tail of stream `name` for a cache fed only this cache's first
        n positions: the raw states of its incomplete group, zeros after
        them (no device read)."""
        g = self.group_sizes[name]
        raw = self.raw_states[name]
        count = self.stream_counts[:, n:n + 1]
        j = torch.arange(g, device=raw.device)
        rank = (count // g * g + j).clamp_max(raw.shape[1] - 1)
        tail = raw.gather(1, rank[..., None].expand(-1, -1, raw.shape[-1]))
        return tail.masked_fill((j >= count % g)[..., None], 0)

    def rewind(self, drop: int) -> None:
        if drop < 0 or drop > self.live:
            raise ValueError(f"rewind {drop} rows of a {self.live}-row window")
        for name, tail in self.compression_tails.items():
            tail.copy_(self.tail_at(name, self.live - drop))
        super().rewind(drop)

    def reset(self) -> None:
        super().reset()  # the KV, the pooled keys and the tails, zeroed
        for raw in self.raw_states.values():
            raw.zero_()
        if self.stream_counts is not None:
            self.stream_counts.zero_()

    def reorder_cache(self, beam_idx) -> None:
        super().reorder_cache(beam_idx)
        for raw in self.raw_states.values():
            raw.copy_(raw.index_select(0, beam_idx.to(raw.device)))
        if self.stream_counts is not None:
            self.stream_counts.copy_(self.stream_counts.index_select(0, beam_idx.to(self.stream_counts.device)))


class LiveStaticCache(StaticCache):
    """StaticCache whose plain full-attention layers are LiveStaticLayer and
    whose compressed (QSA) layers are LiveStaticCompressedLayer. Same
    constructor; every other layer kind is transformers' own."""

    def __init__(self, config, max_cache_len: int, **kwargs):
        super().__init__(config=config, max_cache_len=max_cache_len, **kwargs)
        self.layers = [_live(layer) for layer in self.layers]
        # The flag is consumed cache-wide. Untouched StaticLayer subclasses
        # (sliding caches) can still return unwritten rows. In particular, a
        # sliding allocation smaller than the model's window passes SDPA's
        # local-window skip check before the buffer is full. Preserve the
        # original mask policy for every such mixed layout.
        needs_static_mask = any(isinstance(layer, StaticLayer) and not isinstance(layer, LiveStaticLayer)
                                for layer in self.layers)
        if needs_static_mask:
            for layer in self.layers:
                if isinstance(layer, LiveStaticLayer):
                    layer.is_compileable = True


def _live(layer):
    """The live-window class for a fresh static layer of a kind it covers
    (plain and compressed full attention), else the layer as it is."""
    if type(layer) is StaticLayer:
        return LiveStaticLayer(max_cache_len=layer.max_cache_len)
    if type(layer) is StaticCompressedLayer:
        return LiveStaticCompressedLayer(max_cache_len=layer.max_cache_len)
    return layer
