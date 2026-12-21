"""The prefix cache's cache surfaces on the MLX engine: mlx-lm's per-layer
caches read the way serving/ctx_checkpoints.py reads a transformers cache,
so the MLX engine keeps its slots by the torch engine's rules
(serving/prefix_slots.py picks the slot, ctx_checkpoints.Checkpoints keeps
each slot's checkpoint list, and ctx_checkpoints.positions says where a
prefill takes them) and only the tensor work differs.

THE LAYER KINDS. mlx-lm builds one cache object per decoder layer
(cache.make_prompt_cache; qwen3_5.TextModel.make_cache for the hybrid
family):

  KVCache      a full-attention layer — every layer of a dense Qwen3, every
               full_attention_interval-th of a Qwen3.5. Keys and values sit
               in a buffer grown 256 rows at a time; `offset` is the rows
               written, and trim(n) moves it back. FULL: it rewinds by
               length to any earlier position, because the mask and the
               attention read only the rows below `offset` and the next write
               overwrites the rows past it.
  ArraysCache  a GatedDeltaNet layer: [the conv window (kernel - 1 rows of
               the conv's input, bf16), the delta-rule state (fp32)]. Neither
               has a sequence dimension. LINEAR: a snapshot taken at a
               position is the only way back to it.

Anything else (mlx-lm's RotatingKVCache, QuantizedKVCache, a batched cache)
is None: no family this engine serves builds one, and a cache with one takes
no checkpoints and is reused only when a prompt extends all of it.

SNAPSHOTS ARE REFERENCES. An mlx array is a value: a GatedDeltaNet forward
REPLACES its cache's two entries (qwen3_5.GatedDeltaNet: `cache[0] = ...`,
`cache[1] = state`) and never writes into the arrays it read, and the
speculative verify's rewind replaces them the same way (mtp_mlx.MLXTarget.
rewind). So a checkpoint holds the two arrays the layer held at that
position, not copies of them: taking one moves no bytes, and what it costs is
that those arrays stay alive — one ArraysCache's worth per linear layer,
engine_mlx.state_bytes, the figure the fit check charges per checkpoint.
They are evaluated when taken, so a checkpoint never keeps the graph that
produced them (the conv input its window was sliced from) alive. The one
surface written in place is the KVCache buffer (update_and_fetch's slice
assignment), and it is never snapshotted: a full layer rewinds by length.

NUMERICS. A restored state is the snapshot itself, the same arrays; the
full-attention rows below the reuse point are the ones the earlier request
wrote. What differs from a cold prefill of the same prompt is how the
earlier request computed them: in other spans (the prefill is split at each
checkpoint position, and the suffix is a span of its own) and, for the
tokens it generated, one decode step at a time — the chunked-prefill class
engines.py assigns warm-vs-cold to on the torch runtime.
"""

from __future__ import annotations

import mlx.core as mx

from .ctx_checkpoints import FULL, LINEAR, Checkpoint


def layer_kind(c) -> str | None:
    """FULL for mlx-lm's KVCache, LINEAR for its ArraysCache, None for any
    other cache class (module docstring). By exact class: a subclass may
    store its rows another way."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    if type(c) is KVCache:
        return FULL
    if type(c) is ArraysCache:
        return LINEAR
    return None


def kinds(cache) -> list[str | None]:
    return [layer_kind(c) for c in cache]


def supported(cache) -> bool:
    """Can every layer of this cache be rewound or checkpointed?"""
    return all(k is not None for k in kinds(cache))


def needs_checkpoints(cache) -> bool:
    """Does this cache hold state a rewind by length cannot reach — a
    GatedDeltaNet layer? False for a dense Qwen3, whose cache rewinds to any
    shared prefix without one (ctx_checkpoints.needs_checkpoints' rule)."""
    ks = kinds(cache)
    return all(k is not None for k in ks) and LINEAR in ks


def unsupported_names(cache) -> list[str]:
    """The cache classes this module cannot handle, for the boot line."""
    return sorted({type(c).__name__ for c in cache if layer_kind(c) is None})


def _linear_live(c) -> bool:
    return any(x is not None for x in c.cache)


def length(cache) -> int:
    """The tokens the full-attention layers hold (their offsets, python ints).
    -1 when they disagree, 0 for a cache with none."""
    seen = {c.offset for c, k in zip(cache, kinds(cache)) if k == FULL}
    if not seen:
        return 0
    return seen.pop() if len(seen) == 1 else -1


def rewinds_freely(cache) -> bool:
    """Can this cache reach ANY earlier position by length alone? True for a
    cache of full-attention layers only, and for one whose linear layers
    hold nothing yet."""
    for c, k in zip(cache, kinds(cache)):
        if k is None or k == LINEAR and _linear_live(c):
            return False
    return True


def rewind(cache, n: int) -> None:
    """Rewind a cache that `rewinds_freely` to position n: every full layer's
    offset back to n (KVCache.trim)."""
    for i, (c, k) in enumerate(zip(cache, kinds(cache))):
        if k == FULL:
            if c.offset < n:
                raise ValueError(f"full layer {i} holds {c.offset} rows, cannot rewind to {n}")
            c.trim(c.offset - n)
        elif k == LINEAR and _linear_live(c):
            raise ValueError("a GatedDeltaNet layer cannot rewind by length")
        elif k is None:
            raise ValueError(f"cache layer {i} ({type(c).__name__}) cannot be rewound")


def nbytes(arrays) -> int:
    return sum(int(a.nbytes) for a in arrays if a is not None)


def snapshot(cache, task: int, media: bool = False) -> Checkpoint:
    """The checkpoint of `cache` where it stands: every linear layer's two
    arrays, by reference and evaluated (module docstring), keyed by layer
    index. Full layers are not copied; a restore rewinds them by length."""
    n = length(cache)
    if n < 0:
        raise ValueError("cache layers disagree about their length")
    layers: dict = {}
    for i, (c, k) in enumerate(zip(cache, kinds(cache))):
        if k == LINEAR:
            if _linear_live(c):
                layers[i] = tuple(c.cache)
        elif k is None:
            raise ValueError(f"cache layer {i} ({type(c).__name__}) cannot be checkpointed")
    arrays = [a for st in layers.values() for a in st if a is not None]
    mx.eval(arrays)
    return Checkpoint(n, task, layers, nbytes(arrays), media)


def restore(cache, ck: Checkpoint) -> None:
    """Put `cache` back at checkpoint `ck`: every linear layer's entries the
    snapshot's arrays (the same arrays: the forward that follows replaces
    them and leaves the checkpoint's intact), every full layer rewound to
    ck.n by length."""
    for i, (c, k) in enumerate(zip(cache, kinds(cache))):
        if k == FULL:
            if c.offset < ck.n:
                raise ValueError(f"full layer {i} holds {c.offset} rows, checkpoint is at {ck.n}")
            c.trim(c.offset - ck.n)
        elif k == LINEAR:
            st = ck.layers.get(i)
            if st is None:
                if _linear_live(c):
                    raise ValueError(f"linear layer {i}: no state in the checkpoint at {ck.n}")
                continue
            c.cache = list(st)
        else:
            raise ValueError(f"cache layer {i} ({type(c).__name__}) cannot be restored")
    got = length(cache)
    if got != ck.n:
        raise ValueError(f"restored cache holds {got} tokens, checkpoint is at {ck.n}")


def held_arrays(cache, head_kv=None) -> list:
    """Every array a slot keeps: each layer's (a KVCache's key and value
    buffers, an ArraysCache's entries) and the MTP head's KV. The engine
    evaluates them when a request hands its slot back (engine_mlx.
    MLXEngine._keep_slot): an unevaluated mlx graph belongs to the stream of
    the thread that built it, and the next request may run on another.
    By isinstance, unlike layer_kind: the head's HeadKV is a KVCache."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    out = []
    for c in list(cache) + ([] if head_kv is None else [head_kv]):
        if isinstance(c, KVCache):
            out += [a for a in (c.keys, c.values) if a is not None]
        elif isinstance(c, ArraysCache):
            out += [a for a in c.cache if a is not None]
    return out


def cache_nbytes(cache) -> int:
    """Bytes the cache's layers hold right now: the full layers' buffers
    (their allocation, rows past the offset included) and the linear
    layers' arrays."""
    total = 0
    for c in cache:
        try:
            total += int(c.nbytes)
        except (AttributeError, NotImplementedError):
            pass
    return total
