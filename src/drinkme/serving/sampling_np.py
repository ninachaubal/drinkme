"""The MLX engine's sampler: serving/sampling.py's pipeline restated in numpy
on the host row, importing neither torch nor mlx (serving/engine_mlx.py
re-exports every name, which is where they lived first).

Repetition penalty on prompt+generated, presence/frequency on generated,
temperature, top_k, top_p, one draw — the same order and the same
arithmetic in float32, a seeded np.random.Generator per request in place
of the torch.Generator. Greedy is argmax of the penalised row, ties to the
lowest id, torch.argmax's rule.

`sample_probs` is the distribution `sample_next` draws from, and `draw` the
draw itself: `draw(sample_probs(row, ...), rng)` and `sample_next(row, ...,
rng)` pick the same token from the same generator state — the property the
rejection-sampling verify (serving/speculator_np.py) needs for its target
rows p and its draft rows q, sampling.sample_probs' contract on the torch
side.
"""

from __future__ import annotations

import numpy as np

from .engine import SampleParams


def _penalize(logits: np.ndarray, params: SampleParams, prev_ids, gen_ids) -> np.ndarray:
    """sampling._penalize in numpy: a private float32 copy with the
    repetition penalty (HF's divide-positive / multiply-negative over
    prompt+generated) then OpenAI's additive presence + frequency*count
    over generated only. Same ops, same order."""
    logits = np.array(logits, dtype=np.float32, copy=True)
    if params.repetition_penalty != 1.0 and prev_ids:
        idx = np.fromiter(sorted({int(i) for i in prev_ids}), dtype=np.int64)
        picked = logits[idx]
        logits[idx] = np.where(picked > 0, picked / params.repetition_penalty,
                               picked * params.repetition_penalty)
    if (params.presence_penalty or params.frequency_penalty) and gen_ids:
        ids, counts = np.unique(np.asarray(list(gen_ids), dtype=np.int64),
                                return_counts=True)
        logits[ids] -= params.presence_penalty + params.frequency_penalty * counts.astype(np.float32)
    return logits


def _shape(logits: np.ndarray, params: SampleParams) -> None:
    """sampling._shape in numpy, in place: temperature, top_k (ties at the
    kth value survive), top_p (the crossing token stays; at least one token
    always survives)."""
    logits /= params.temperature
    n = logits.shape[0]
    if 0 < params.top_k < n:
        kth = np.partition(logits, n - params.top_k)[n - params.top_k]
        logits[logits < kth] = -np.inf
    if params.top_p < 1.0:
        order = np.argsort(-logits, kind="stable")
        srt = logits[order]
        m = srt.max()
        probs = np.exp(srt - m)
        probs /= probs.sum()
        cum = np.cumsum(probs)
        srt[(cum - probs) > params.top_p] = -np.inf
        logits[:] = -np.inf
        logits[order] = srt


def _probs(row: np.ndarray, params: SampleParams) -> np.ndarray:
    """A penalised row (`_penalize`'s private copy) -> the float32
    distribution the draw uses: `_shape` in place, then the softmax."""
    _shape(row, params)
    m = row.max()
    probs = np.exp(row - m)
    probs /= probs.sum()
    return probs


def draw(probs: np.ndarray, rng) -> int:
    """One token from `probs` with ONE uniform from `rng` (the request's
    np.random.Generator): the inverse CDF, clamped to the last id."""
    u = rng.random()
    return int(min(np.searchsorted(np.cumsum(probs), u, side="right"), len(probs) - 1))


def sample_next(logits: np.ndarray, params: SampleParams, rng, prev_ids=None,
                gen_ids=None) -> int:
    """One decode step, logits [V] -> token id, sampling.sample_next's order
    on the host. `rng` is the request's np.random.Generator (None for a
    greedy request, which never draws)."""
    row = _penalize(logits, params, prev_ids, gen_ids)
    if params.temperature == 0:
        return int(np.argmax(row))
    return draw(_probs(row, params), rng)


def sample_probs(logits: np.ndarray, params: SampleParams, prev_ids=None,
                 gen_ids=None) -> np.ndarray:
    """The distribution sample_next draws from, as a fresh [V] float32 row,
    with the penalty history given — sampling.sample_probs' contract.
    temperature 0 is refused: greedy has no distribution to divide by, and
    the speculative greedy path is the argmax accept loop."""
    if params.temperature == 0:
        raise ValueError("sample_probs: temperature 0 is greedy and has no "
                         "distribution — the speculative path is for sampled "
                         "requests; greedy takes the argmax accept loop")
    return _probs(_penalize(logits, params, prev_ids, gen_ids), params)


def pick_token(logits: np.ndarray, params: SampleParams, rng, prev_ids, gen_ids,
               eos_ids, decode, constraint, cur: str | None = None) -> int:
    """constrain.pick_token's loop on the host row: sample through the normal
    pipeline, ban a candidate whose decoded text goes FAIL, resample; EOS
    allowed iff the text so far is COMPLETE. The JsonConstraint itself is
    torch-free; only the row it bans on had to change representation."""
    from .constrain import COMPLETE, FAIL

    row = np.array(logits, dtype=np.float32, copy=True)
    if cur is None:
        cur = decode(gen_ids)
    live = int(np.isfinite(row).sum())
    banned: set[int] = set()
    while True:
        if len(banned) >= live:
            raise RuntimeError("constrained decode: every candidate token was banned")
        tok = sample_next(row, params, rng, prev_ids=prev_ids, gen_ids=gen_ids)
        if tok in banned:
            raise RuntimeError("constrained decode: the row is not sane (NaN?)")
        if tok in eos_ids:
            if constraint.status(cur) == COMPLETE:
                return tok
        else:
            cand = decode(gen_ids + [tok])
            if len(cand) > len(cur) and constraint.status(cand) != FAIL:
                return tok
        row[tok] = -np.inf
        banned.add(tok)
