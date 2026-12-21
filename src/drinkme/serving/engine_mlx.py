"""The MLX engine: serving/engine.py's Engine over mlx-lm's Qwen3, with every
packed Linear resident and read by a Metal kernel.

The torch engine (engines.py) is one class with two arms; this is the same
shape on the mlx runtime (docs/metal.md): `load_compressed_mlx` builds
mlx-lm's Qwen3 module tree, replaces each Linear the pack carries with a
module holding the PACKED bytes as mx arrays (never the bf16 weight), and
streams everything else — embeddings, norms, the small projections the
codec leaves alone — as bf16 straight from the checkpoint's safetensors,
the same bytes and the same tying rule as engines.load_compressed.
`load_stock_mlx` is the control: the identical class over mlx-lm's own bf16
model, so `--stock` and the bench's stock arm are the Mac community's baseline
through drinkme's server and nothing else changes.

SCOPE: DENSE Qwen3 text models (0.6B / 1.7B / 4B / 8B) and the Qwen3.5 /
Qwen3.8 text models (the hybrid family, HYBRID_FAMILY: below), packed either way
the format allows and chosen PER TENSOR by the scalars every pack tensor
carries — a radix tensor (the bf16 codec, `codec: "radix"`) is RadixLinear
over metal/gemv_radix.py and
metal/dense_radix.py, gated bit-exact on the M4 (bench/radix_bitpin_mlx.py,
docs/metal.md#the-bf16-codec-on-metal); the raw fallback (`codec: "raw"`, a tensor
radix would have expanded) is RawLinear, the bf16 bits through mlx's own
matmul. A pack of another format version is refused by name before any
tensor is read (codec/pack.py), and so is a pack cut from an FP8 checkpoint
(the one line).

THE HYBRID FAMILY (model_type qwen3_5 / qwen3_5_text): mlx-lm's own qwen3_5
TEXT model (build_skeleton) — its GatedDeltaNet layers on mlx-lm's Metal
gated-delta kernel (which mlx-lm takes in inference mode only: build_skeleton
and MLXEngine both call eval()), its gated full-attention layers, the composite
checkpoint's vision tower not built (no image input here) — with every
Linear the pack carries a packed module, as on the dense family. The
checkpoint streams in under the text model's names (checkpoint_name) and as
mlx-lm 0.31.3's sanitize leaves it (sanitize_hybrid: the conv layout, the
+1 on the zero-centred norms, the F32 tensors kept F32), so the stock arm is
mlx-lm's own arithmetic over the checkpoint; the fit check charges the
attention layers' KV only and the GatedDeltaNet state per request
(state_bytes). The checkpoint's MTP head (`mtp.*`) is serving/mtp_mlx.py's.
qwen3_next and the Qwen4 preview are refused at load, by name
(drinkme.runtimes). The Qwen3.5 MoE (qwen3_5_moe) is served on this
family's trunk with its sparse blocks swapped for drinkme's over the pack's
expert records (serving/experts_mlx.py); its MTP head is not
(serving/mtp_mlx.py).

TWO COMPUTE PATHS, ONE SWITCH (RadixLinear.path):

  "fused"      — M=1: the Metal GEMV, one dispatch, the decode inside the
                 dot, W never built. M>1 (prefill): the DENSE arm — a
                 transient bf16 weight (one Linear at a time, 2 B/weight,
                 dropped by the graph as soon as the matmul has read it)
                 through mx.matmul, the torch side's prefill arm rather than
                 a row loop. The speculative verify's batch (2..
                 gemv_radix.MC_MAX rows, inside multi_column() only) takes the
                 multi-column GEMV instead: the weights decoded once for all
                 its rows, each row the M=1 kernel's bits (registry:
                 (radix, 0, mc, metal)). With the tile route on
                 (DRINKME_MLX_TILE; by default where the GPU has neural
                 accelerators) 3..32 rows take metal/tile_radix instead, in
                 or out of multi_column() (registry: (radix, 0, tile,
                 metal)). metal/route.py is the table for every M.
  "reference"  — the CPU oracle's decode and the same matmul, on CPU mlx
                 too. This is the ONLY path a machine without Metal can
                 run — the Linux dev machine tests the whole engine through it —
                 and the control the fused path is pinned against.

  The default is "fused" when mx.metal.is_available() and "reference"
  otherwise; DRINKME_MLX_PATH forces either. A forced "fused" on a machine with
  no Metal fails at the first dispatch with mlx's own "No Metal back-end" —
  loud, not slow.

  A third path, "twin" (TWIN), is the bench's twin arm and is only ever
  asked for by name (arms_mlx): RadixTwinLinear, the reference path's
  forward over the pack decoded ONCE at load by metal/twin_radix (plain
  mlx ops, bitwise the oracle) and held as bf16 — the same outputs as
  "reference", bit for bit, without the per-forward CPU decode.

  RadixLinear (the radix codec — metal/gemv_radix.py and metal/dense_radix.py,
  gated bit-exact on the M4 by bench/radix_bitpin_mlx.py) takes the same
  switch: "fused" is gemv_radix at M=1 (x read as bf16 bits, fp32
  accumulate, bias in fp32, one rounding in-kernel) and dense_radix's
  transient bf16 weight through mx.matmul at M>1; "reference" is the CPU
  oracle's decode (radix_pack.decode_back_radix) and the same matmul — a
  correctness twin, hours per token at model level. The bias, where a
  config has one, is added in fp32 before the single cast on the gemv arm
  and through biased_matmul on the dense arm — the torch CompressedLinear's
  epilogue rule (codec/swap.py _epilogue: fp32 accumulate, the bias, ONE
  rounding). NOT mx.addmm at M == 1: mlx's gemv kernel rounds the
  accumulator before it adds the bias (biased_matmul's docstring — the
  measurement behind it, and why a single row takes the fp32 matmul).

  RawLinear (the raw fallback: a tensor radix would have expanded,
  stored as its bf16 bits) has no switch: the resident bf16 weight through
  mlx's own matmul on either path, every M — stock's arithmetic, the same
  as swap.RawLinear's F.linear on the torch engine; with a bias, the same
  biased_matmul epilogue.

  BiasedLinear: an UNPACKED projection whose checkpoint carries a bias
  the skeleton has no slot for (mlx-lm's Qwen3 builds every Linear
  bias=False, whatever config.json's attention_bias says) — the loader's
  swap-in when the bias arrives, both arms, forward = biased_matmul.

PREFIX CACHE (engines.py's, on this runtime): --prefix-slots N /
DRINKME_PREFIX_SLOTS (default 1; 0 = off) whole cache states kept between
requests, each mlx-lm's own per-layer cache list (make_prompt_cache: a
KVCache per attention layer, grown 256 rows at a time, and on the hybrid
family an ArraysCache per GatedDeltaNet layer) plus the ids it holds — the
prompt AND the tokens generated after it, so an agent resending its history
prefills only the delta. The rules are the torch engine's, by the same code:
serving/prefix_slots.pick_slot picks the slot (the one serving most of the
prompt, else the least recently used, rebuilt cold), and a prompt that
parts from a slot is served up to the shared prefix — by length on a dense
Qwen3 (every layer a KVCache: KVCache.trim), and on the hybrid family from
a CONTEXT CHECKPOINT (serving/ctx_checkpoints.py, --ctx-checkpoints /
DRINKME_CTX_CHECKPOINTS, default 32, 0 = the extends-only rule): the
GatedDeltaNet conv window and delta-rule state have no sequence dimension,
so a prefill is split at llama.cpp's checkpoint positions (the last user
message's start, n_prompt - 516, n_prompt - 4, n_prompt;
ctx_checkpoints.positions) and the two arrays each linear layer holds there
are kept (serving/prefix_mlx.py: by reference, no copy). At least one
prompt token always re-runs, so the sampled logits are computed, never
remembered. slot.ids is emptied while a request mutates the cache and set
from the cache's own length when it ends, so an exception leaves an invalid
cache, never a lying one. The MTP head's KV is kept with its slot
(mtp_mlx.HeadKV) and resumes at the reuse point. `cached_tokens` is the
reused prompt tokens. Not on this lane: the on-disk tier (slotstore.py),
the suffix cache, and /sleep. Numerics: warm-vs-cold is the chunked-prefill
class (prefix_mlx.py's NUMERICS); --prefix-slots 0 is the per-request cache
this engine always had, byte for byte.

WHAT IS NOT HERE (each named so nobody has to discover it):
  - no sleep/wake, no persisted slots: the HTTP layer answers 501 for
    /sleep and /wake_up by the seam's optional-method rule, and SIGTERM has
    nothing to persist (the prefix slots live and die with the process).
  - speculation IS here (serving/speculator_np.py, serving/mtp_mlx.py):
    DRINKME_SPEC / --spec as on the torch engine — auto = the checkpoint's
    MTP head when the loader loaded one (the hybrid family), else the
    n-gram lookup — with the same accept rules, adaptive bail and re-arm.
    `--spec off` is the one-token-per-step loop below, unchanged.
  - no chunked prefill: the prompt is one forward (the torch engine splits
    it at 4096 tokens, serving/prefill.py), so its activations grow with
    the prompt and the fit check charges them at the full ctx
    (prefill_bytes_per_token). With the prefix cache on, the hybrid
    family's is split at its checkpoint positions (PREFIX CACHE): a few
    spans, the first still most of the prompt.
  - no rope scaling: --rope-scaling is refused at load rather than
    silently ignored.
  - the sampler is a numpy re-statement of serving/sampling.py's pipeline
    (repetition penalty on prompt+generated, presence/frequency on
    generated, temperature, top_k, top_p, one multinomial draw) — same
    order, same arithmetic in float32, a seeded np.random.Generator per
    request in place of the torch.Generator. Greedy is argmax of the
    penalised row, ties to the lowest id, torch.argmax's rule.

MEMORY (a request's, on unified memory):
  - the prefill heads ONE row: _logits runs the backbone over the prompt
    and the output head over the last hidden row only. mlx-lm's
    Model.__call__ heads every position and mlx does not push a later
    slice back through the matmul — T x vocab x 2 B to keep one row, 2.2
    GiB for an 8k prompt to Qwen3-4B (_head, _logits).
  - mlx caches every buffer it frees for reuse — on Metal up to its memory
    limit, 1.5x the working set by default, for the life of the process
    (mx.set_cache_limit's documentation): an M4 server held its 12 GB
    8k-request peak until it exited. So a request hands the cache back
    (mx.clear_cache) after its first token (the prefill's transients,
    which the fused path's decode never reuses) and at its end, on every
    way out; mlx-lm's own generate clears after each prefill chunk. The
    next request pays for re-allocating what it uses (0.11 s per GiB on
    MLX CPU on the dev box).
    DRINKME_MLX_KEEP_CACHE=1 keeps mlx's default instead (KEEP_CACHE_ENV).
  - each request ends with one line of mlx's own account: its peak active
    bytes (mx.get_peak_memory, reset when it starts) and what went back.

FIT CHECK (the seam docstring's design requirement for a unified-memory
engine): on a Mac the load is judged TWICE, in fit.py's vocabulary (one
memory pool; resident; one transient tensor; KV and the prefill's
activations at the allocated ctx — the KV once per prefix slot, each slot
charged at the full ctx it can grow to, with the hybrid family's recurrent
state per slot and the most context checkpoints a slot can hold
(prefix_charge); headroom — fit_check), against the
smaller of two budgets: mx.device_info()'s max_recommended_working_set_size
and what macOS would hand this process now (_host_budget: vm_stat's free,
inactive, speculative and purgeable pages and the active file cache,
fit.parse_vm_stat, plus what mlx already holds —
the working set is 16 GiB on a 24 GB M4 whoever else is using it). It
REFUSES with the arithmetic printed when the need x suggest.FIT_HEADROOM
does not fit, naming both budgets, the one that bound and the largest
--ctx that fits. No bypass flag. Where there is no Metal there is no
working-set ceiling to read, and the check is skipped and says so.

  1. the ESTIMATE, before any weight is materialised (estimate_load_bytes):
     resident = the pack's per-tensor member sizes (its zip directories)
     + the raw remainder off the checkpoint's safetensors headers at the
     loader's own bf16 rule; transient = the largest single tensor the
     engine ever holds beyond that — the largest raw tensor staged at load
     or the largest packed Linear's dense bf16 plane at prefill (M>1),
     whichever is bigger (the reference path: every plane at once). The
     refusal that has to come first: a Mac whose memory is smaller than
     the model must decline before the allocation, not after the swap
     storm (a 24 GB M4 swapped this way).
  2. the MEASURED check, after the load, on what the modules actually hold
     (RadixLinear/RawLinear.resident_bytes + the streamed bytes) with the
     same transient — the truer resident number, kept as a second gate.

  The twin path charges its bf16 planes as resident and its decode as the
  transient (estimate_load_bytes' `twin`).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import Iterator, NamedTuple

import numpy as np

import mlx.core as mx
import mlx.nn as nn

from .. import exitcodes
from . import capability, checkpoint, control, ctx_checkpoints, gen_config, metrics, tokenizer_engine
from .prefix_slots import DEFAULT_SLOTS, _common, _human, _Slot, pick_slot, slots_from_env
from .detok import IncrementalDetok, SuffixWindow
from .engine import (Delta, Finished, GenerationRequest, GenEvent, GenResult, SampleParams,
                     StreamStart)
from .sampling import StopScanner
from .template import Prompt, effective_kwargs, render_prompt
from .tools import ToolCallScanner
from ..codec import registry
from ..codec.experts import family_parts, records_of_block, source_rows
from ..metal import dense_radix, gemv_radix, route, tile_radix
from . import experts_mlx

# The families this engine serves, and the ones it refuses by name, live
# in drinkme.runtimes (torch-free, mlx-free) so the no-model picker and
# `serve --model` can apply the SAME predicate before a download or a
# pack; these names stay importable from here.
from ..runtimes import MLX_HYBRID_MODEL_TYPES as HYBRID_MODEL_TYPES  # noqa: E402
from ..runtimes import MLX_SUPPORTED_MODEL_TYPES as SUPPORTED_MODEL_TYPES  # noqa: E402

PATH_ENV = "DRINKME_MLX_PATH"
# the bench's twin arm: a path load_compressed_mlx takes by name (arms_mlx),
# never a default or DRINKME_MLX_PATH's; also RadixTwinLinear.tensor_codec,
# as swap.TWIN is on the torch side
TWIN = "twin"
# "1" keeps MLX's buffer cache from one request to the next (mlx's own
# default); unset, every request ends by handing it back (MEMORY, above)
KEEP_CACHE_ENV = "DRINKME_MLX_KEEP_CACHE"


def default_path() -> str:
    """The compute path this machine gets: DRINKME_MLX_PATH if set (fused |
    reference), else fused where there is Metal and reference where there
    is not."""
    forced = os.environ.get(PATH_ENV, "").strip().lower()
    if forced:
        if forced not in ("fused", "reference"):
            raise ValueError(f"{PATH_ENV}={forced!r}: expected 'fused' or 'reference'")
        return forced
    return "fused" if mx.metal.is_available() else "reference"


def device_name() -> str:
    """What model_meta()['device'] says: the SoC by name where there is a
    Metal device ("Apple M4 Pro"), else an honest CPU line. On the wire
    because a CPU fallback can hide behind GPU-labelled numbers; here the reference path on CPU is a
    legitimate test configuration, and it must never look like a Mac."""
    if mx.metal.is_available():
        try:
            return str(mx.device_info().get("device_name") or "Metal device")
        except Exception:  # noqa: BLE001 — a diagnostic must not take the load down
            return "Metal device"
    return f"cpu (mlx {mx.__version__}, no Metal)"


# ---------------------------------------------------------- the Linear ----


# Inside multi_column(), a fused RadixLinear serves 2..gemv_radix.MC_MAX bf16
# rows through the multi-column kernel (gemv_radix._GEMV_MC: the weights
# decoded once for the batch, each row the decode step's bits) instead of
# the dense arm. Only the speculative cycle asks (serving/mtp_mlx.py: the
# verify and the head's rebuild), so a short prompt's prefill, and every
# forward with speculation off, keeps the dense arm and its bits.
_MULTI_COLUMN = False


class multi_column:
    """The scope in which RadixLinear takes the multi-column kernel for a
    small batch (_MULTI_COLUMN). Re-entrant; restores the old value."""

    def __enter__(self):
        global _MULTI_COLUMN
        self._was, _MULTI_COLUMN = _MULTI_COLUMN, True
        return self

    def __exit__(self, *exc):
        global _MULTI_COLUMN
        _MULTI_COLUMN = self._was
        return False


def biased_matmul(xf: mx.array, W: mx.array, bias: mx.array) -> mx.array:
    """xf [M, C] @ W.T + bias with the bias in the fp32 ACCUMULATOR and one
    rounding to xf's dtype — stock F.linear's epilogue, the torch
    CompressedLinear's (codec/swap.py _epilogue: 1 + 1/256 rounded to bf16
    is 1.0, and a bias of -1 then answers 0.0 where the fused epilogue
    keeps 0.00390625), and this engine's promise for every biased Linear
    it builds.

    mx.addmm IS that at M >= 2: the steel gemm's epilogue is alpha * acc +
    beta * c in fp32, cast once. At M == 1 it is NOT: mlx routes a single
    row to its gemv kernel, whose epilogue casts the accumulator to the
    output dtype BEFORE adding the bias — the second rounding (measured
    with mlx 0.32.2 on an M4: the cancellation above answers 0.0
    through mx.addmm at M == 1 and 0.00390625 at M in 2..33; the CPU build
    rounds once at every M — tests/test_serving_engine_mlx.py's
    test_a_biased_linear_rounds_once pins both). So the one row goes
    through the fp32 matmul instead: bf16 products are exact in fp32, the
    sum is an fp32 accumulate either way, then the bias, then the one
    cast. The cost is a 4 B/weight transient of W for that step — paid
    only by a biased Linear at decode on the dense/reference arms and
    RawLinear/BiasedLinear, which no dense Qwen3 has (attention_bias is
    false on every one; the fused RadixLinear never comes here at M == 1,
    gemv_radix adds the bias in-kernel)."""
    if xf.shape[0] == 1:
        y = xf.astype(mx.float32) @ W.astype(mx.float32).T + bias.astype(mx.float32)
        return y.astype(xf.dtype)
    return mx.addmm(bias, xf, W.T)


class RadixLinear(nn.Module):
    """A Linear whose weight is a RADIX pack tensor (codec/radix_pack.py, the
    bf16 codec): the block streams, the word
    directory and the palette resident as mx arrays (metal/gemv_radix
    .resident), decoded on every read. The same two-path switch as
    CompressedLinear:

      fused      M=1: gemv_radix, one dispatch, W never built — x read as
                 bf16 bits, fp32 accumulate, the bias added in fp32, ONE
                 rounding to the activation dtype (the torch arm's
                 radix_ops.gemv_fused epilogue).
                 M>1 bf16 rows, no bias: the kernel metal/route.py names —
                 the multi-column GEMV (inside multi_column()), the tile
                 kernel (3..32 rows on the tile route), or:
                 M>1: the dense arm — dense_radix's transient bf16 weight
                 (one Linear at a time, 2 B/weight, dropped by the graph as
                 soon as the matmul has read it) through mx.matmul, which
                 is bitwise the reference's forward over the oracle's bytes
                 (same matmul, same bytes: the dense decode is pinned
                 bit-exact by bench/radix_bitpin_mlx.py).
      reference  the CPU oracle (radix_pack.decode_back_radix — native when
                 a C++ compiler is at hand, else codec/radix.decode) and the
                 same matmul at every M. A CORRECTNESS twin only: it decodes
                 every tensor on the CPU per forward, seconds per 8B tensor,
                 so at model level it is hours per token — the tests' and
                 gates' path, never a served one.

    `tensor_codec` is the registry's "radix" row. Bias epilogue: fp32 before the
    single cast on the gemv arm, biased_matmul on the dense one.
    """

    def __init__(self, pack: dict, bias=None, path: str | None = None,
                 name: str | None = None):
        super().__init__()
        name = name or "<unnamed>"
        registry.refuse_unless_metal_dense(pack, name)
        if registry.of_pack(pack)[0] != registry.RADIX:
            raise ValueError(f"{name} is not a radix pack tensor "
                             f"({registry.describe(*registry.of_pack(pack))}); "
                             "RadixLinear serves the radix codec only")
        if not registry.supported(registry.RADIX, 0, registry.GEMV, registry.METAL):
            raise ValueError(f"{name}: {registry.unsupported_note(registry.RADIX, 0, registry.GEMV, registry.METAL)}")
        self._res = gemv_radix.resident(pack)
        self.R, self.C = self._res["R"], self._res["C"]
        self.tensor_codec, self.layout = registry.RADIX, 0
        # the multi-column row (the speculative verify's batch, multi_column())
        self._mc = registry.supported(registry.RADIX, 0, registry.MC, registry.METAL)
        # the tile route (metal/route.py: DRINKME_MLX_TILE, resolved once per module)
        self._tile = (registry.supported(registry.RADIX, 0, registry.TILE, registry.METAL)
                      and route.tile_on(os.environ.get(route.TILE_ENV), tile_radix.nax_available()))
        self.path = path or default_path()
        if bias is not None:
            self.bias = bias

    def resident_bytes(self) -> int:
        return gemv_radix.resident_bytes(self._res)

    def decode(self) -> np.ndarray:
        """The bf16 bit patterns [R, C] uint16 the forward multiplies, by the
        CPU oracle — what the bit-exactness test compares the dense kernel
        against."""
        return gemv_radix.decode_reference(self._res)

    def weight_bf16(self) -> mx.array:
        """The transient dense weight for THIS path: the decode-to-weight
        kernel's bytes on the fused path (unevaluated; NEVER stored on
        self), the CPU oracle's elsewhere."""
        if self.path == "fused":
            return dense_radix.weight_bf16_resident(self._res)
        return mx.array(self.decode()).view(mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        if (self.path == "fused" and x.dtype == mx.bfloat16 and x.size == self.C
                and self.C >= gemv_radix.MIN_BOUND and "bias" not in self):
            # the decode step: one graph node, the same kernel and bits as below
            return gemv_radix.gemv_radix_step(self._res, x, (*shape[:-1], self.R))
        if self.path == "fused" and x.dtype == mx.bfloat16 and "bias" not in self and x.size > self.C:
            m = x.size // self.C
            arm = route.multi_row(m, C=self.C, multi_column=_MULTI_COLUMN and self._mc,
                                  mc_ok=gemv_radix.mc_supported(self._res, m),
                                  tile_ok=tile_radix.tile_supported(self._res, m), tile=self._tile)
            if arm == route.TILE:
                # 3..32 rows on the tile route: the weights decoded once per
                # 16-row tile, the multiply on the matrix units
                return tile_radix.matmul(self._res, x, m, (*shape[:-1], self.R))
            if arm == route.MC:
                # a speculative verify's batch (multi_column()), or 3 rows of a
                # half-block tail on the tile route: the weights read once for
                # all its rows, each row the decode step's bits
                return gemv_radix.gemv_radix_mc(self._res, x, m, (*shape[:-1], self.R))
        xf = x.reshape(-1, self.C)
        if self.path == "fused" and xf.shape[0] == 1:
            xr = xf[0] if x.dtype in (mx.bfloat16, mx.float32) else xf[0].astype(mx.float32)
            b = self["bias"] if "bias" in self else None
            # fp32 accumulate (+ bias in fp32), ONE rounding — in-kernel to
            # bf16 when that is the activation dtype, else the fp32 sum cast
            y = gemv_radix.gemv_radix_resident(
                self._res, xr, b, mx.bfloat16 if x.dtype == mx.bfloat16 else mx.float32)
            out = y.astype(x.dtype)[None, :]
        else:
            W = self.weight_bf16()
            out = biased_matmul(xf, W, self["bias"]) if "bias" in self else xf @ W.T
        return out.reshape(*shape[:-1], self.R)


class RadixTwinLinear(nn.Module):
    """The bench's MLX TWIN of a radix tensor (codec/swap.RadixTwinLinear's
    counterpart): the UNCOMPRESSED bf16 weight, resident, decoded from the
    pack ONCE at construction by metal/twin_radix (plain mlx ops, bitwise
    the CPU oracle; it shares no code with the fused kernel), and the
    reference path's forward over it: `xf @ W.T`, or biased_matmul with a
    bias. Every output is therefore bitwise RadixLinear(path="reference")'s
    over the same pack. The difference is when the decode runs: once at
    load here, on every forward there (0.85 s per token on an M4's
    Qwen3-0.6B, with the native CPU decoder).
    The streams are not kept: resident is the 2 B/weight plane, the same
    footprint as the stock arm's weight."""

    def __init__(self, pack: dict, bias=None, path: str | None = None,
                 name: str | None = None):
        from ..metal import twin_radix

        super().__init__()
        name = name or "<unnamed>"
        registry.refuse_unless_metal_dense(pack, name)
        if registry.of_pack(pack)[0] != registry.RADIX:
            raise ValueError(f"{name} is not a radix pack tensor "
                             f"({registry.describe(*registry.of_pack(pack))}); "
                             "RadixTwinLinear serves the radix codec only")
        gemv_radix.refuse_unsupported(pack)  # the compressed arm's lines, so both arms serve one set
        self.R, self.C = int(pack["R"]), int(pack["C"])
        self._w = twin_radix.decode(pack, name).view(mx.bfloat16)  # underscore: not a parameter
        self.tensor_codec, self.layout = TWIN, 0
        self.path = path or TWIN
        if bias is not None:
            self.bias = bias

    def resident_bytes(self) -> int:
        return int(self._w.nbytes)

    def decode(self) -> np.ndarray:
        """The bf16 bit patterns [R, C] uint16 this module multiplies by."""
        return np.array(self._w.view(mx.uint16))

    def weight_bf16(self) -> mx.array:
        return self._w

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        xf = x.reshape(-1, self.C)
        out = biased_matmul(xf, self._w, self["bias"]) if "bias" in self else xf @ self._w.T
        return out.reshape(*shape[:-1], self.R)


class RawLinear(nn.Module):
    """The raw fallback (codec/radix_pack.raw_dict: a tensor radix would have
    expanded, stored as its bf16 bits verbatim) on the mlx runtime — swap.RawLinear's
    twin: the resident bf16 weight through mlx's own matmul on every path
    and at every M. Stock's arithmetic, nothing to gate; `path` is taken
    for the loader's uniform call and recorded, but there is no fused arm
    to switch to. `tensor_codec` is the registry's "raw" row (DENSE on METAL is its
    only op, as on the torch runtime). The bias, where a config has one,
    goes through biased_matmul — the dense-arm rule the other modules use.
    """

    def __init__(self, pack: dict, bias=None, path: str | None = None,
                 name: str | None = None):
        super().__init__()
        name = name or "<unnamed>"
        registry.refuse_unless_metal_dense(pack, name)
        if registry.of_pack(pack)[0] != registry.RAW:
            raise ValueError(f"{name} is not a raw fallback tensor "
                             f"({registry.describe(*registry.of_pack(pack))}); "
                             "RawLinear serves the raw fallback only")
        bits = np.ascontiguousarray(pack["raw_bits"], dtype=np.uint16)
        if bits.ndim != 2 or bits.shape != (int(pack["R"]), int(pack["C"])):
            raise ValueError(f"{name}: raw_bits is {bits.shape}, not [R, C] = "
                             f"({int(pack['R'])}, {int(pack['C'])})")
        self.R, self.C = int(pack["R"]), int(pack["C"])
        self._w = mx.array(bits).view(mx.bfloat16)  # underscore: not a parameter to the tree walk
        self.tensor_codec, self.layout = registry.RAW, 0
        self.path = path or default_path()
        if bias is not None:
            self.bias = bias

    def resident_bytes(self) -> int:
        return int(self._w.nbytes)

    def decode(self) -> np.ndarray:
        """The bf16 bit patterns [R, C] uint16 — the stored bytes themselves."""
        return np.array(self._w.view(mx.uint16))

    def weight_bf16(self) -> mx.array:
        return self._w

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        xf = x.reshape(-1, self.C)
        out = biased_matmul(xf, self._w, self["bias"]) if "bias" in self else xf @ self._w.T
        return out.reshape(*shape[:-1], self.R)


# THE CODED TIED HEAD. A pack holds no embedding table (pack.header_eligible:
# an embedding is a lookup, and a tied lm_head is the same table), so on a
# tied model the step's biggest read is the raw table's head GEMV: 0.31 of
# the 0.95 GB a Marco-Nano-Instruct decode step reads on the compressed arm.
# The fused path can code that table AT LOAD with the pack's own codec and
# profile (codec/radix_pack.pack_array_radix, the native encoder; the round
# trip checked by verify_pack_radix before the raw table is dropped), then
# serve the head through RadixLinear's routes and the lookup through
# dense_radix.decode_rows. The pack is untouched and bit-exact as ever; the
# head's logits are the radix GEMV's sum order rather than mx.matmul's (a
# serving change, judged by the semantic gate, bench/moe_agreement_mlx.py),
# and the lookup is the table's bits exactly. CODED_HEAD_ENV: unset, the
# families measured (CODED_HEAD_FAMILIES); 1 every tied model on the fused
# path; 0 none.
CODED_HEAD_ENV = "DRINKME_MLX_CODED_HEAD"
# measured on the M6 (docs/metal.md, "The coded tied head"): Marco-Nano-Instruct
CODED_HEAD_FAMILIES = frozenset({"qwen3_moe"})


def coded_head_on(model_type: str | None, env: str | None = None) -> bool:
    """Whether the fused path codes a tied embedding table at load
    (CODED_HEAD_ENV, then CODED_HEAD_FAMILIES)."""
    v = (os.environ.get(CODED_HEAD_ENV, "") if env is None else env).strip()
    if v == "":
        return model_type in CODED_HEAD_FAMILIES
    if v in ("0", "1"):
        return v == "1"
    raise ValueError(f"{CODED_HEAD_ENV}={v!r}: expected 0 or 1")


class CodedEmbedding(nn.Module):
    """A tied embedding table coded at load (THE CODED TIED HEAD, above):
    `head`, a fused RadixLinear [vocab, hidden] over the table's radix
    streams, is the output head (as_linear); the lookup decodes the rows
    the ids name (dense_radix.decode_rows), bitwise the raw table's rows.
    `coded` marks it for the decode-read accounting (arms_mlx)."""

    coded = True

    def __init__(self, pack: dict, name: str):
        super().__init__()
        self.head = RadixLinear(pack, path="fused", name=name)
        self.R, self.C = self.head.R, self.head.C

    def resident_bytes(self) -> int:
        return self.head.resident_bytes()

    def row_bytes(self) -> int:
        """One row's share of the streams and directory: what a lookup reads."""
        res = self.head._res
        return -(-(int(res["data"].nbytes) + int(res["offsets"].nbytes)) // self.R)

    def __call__(self, ids: mx.array) -> mx.array:
        rows = dense_radix.decode_rows(self.head._res, ids.reshape(-1))
        return rows.view(mx.bfloat16).reshape(*ids.shape, self.C)

    def as_linear(self, h: mx.array) -> mx.array:
        return self.head(h)


def code_tied_head(model, profile: str, name: str = "model.embed_tokens.weight") -> CodedEmbedding | None:
    """Code `model`'s tied embedding table with the pack's profile and swap
    in a CodedEmbedding, or say why not and leave the raw table (None): no
    native encoder (the numpy one takes minutes on a table), or a table the
    codec would expand. The round trip is checked on the CPU
    (verify_pack_radix: the streams decode to exactly the table's bits)
    before the raw table is let go."""
    from ..codec import radix_native, radix_pack

    emb = model.model.embed_tokens
    if not isinstance(emb, nn.Embedding):
        return None
    if not radix_native.available():
        print(f"[drinkme] tied head: no native radix encoder ({radix_native.diagnose().reason}); "
              "the head stays raw", flush=True)
        return None
    t0 = time.perf_counter()
    U = np.array(emb.weight.view(mx.uint16))
    pack = radix_pack.pack_array_radix(U, profile, encoder="native")
    if pack is None:
        print(f"[drinkme] tied head: radix would expand {name}; the head stays raw", flush=True)
        return None
    radix_pack.verify_pack_radix(pack, U)
    coded = CodedEmbedding(pack, name)
    raw = int(emb.weight.nbytes)
    model.model.embed_tokens = coded
    del U, emb
    print(f"[drinkme] tied head: {name} coded at load ({profile}, {pack['bpw']:.2f} bpw, "
          f"{coded.resident_bytes() / 1e6:.1f} MB for {raw / 1e6:.1f} MB raw, "
          f"{time.perf_counter() - t0:.1f}s)", flush=True)
    return coded


class BiasedLinear(nn.Linear):
    """An UNPACKED projection the checkpoint carries a bias for and the
    skeleton has no slot for: mlx-lm's Qwen3 builds every Linear
    bias=False whatever config.json's attention_bias says (the field is
    not in its ModelArgs), so a biased checkpoint's k/v biases would have
    "no home" — _stream_checkpoint swaps the module for this one when the
    bias arrives (either arm: stock mlx-lm's own strict load refuses such
    a checkpoint outright, so there is no community arithmetic to keep),
    and the forward is biased_matmul's — the bias in fp32, one rounding —
    where nn.Linear's own mx.addmm rounds twice at M == 1. Built from the
    arrays, not nn.Linear's __init__: no random init to schedule."""

    def __init__(self, weight: mx.array, bias: mx.array):
        nn.Module.__init__(self)
        self.weight = weight
        self.bias = bias

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        out = biased_matmul(x.reshape(-1, shape[-1]), self["weight"], self["bias"])
        return out.reshape(*shape[:-1], out.shape[-1])


def make_module_mlx(pack: dict, bias=None, path: str | None = None,
                    name: str | None = None) -> nn.Module:
    """The loader's one constructor (swap.make_module's twin): a pack dict
    (iter_pack_dir's) -> the resident module for it, by the tensor's own
    kind — RadixLinear for a radix tensor (the `codec` scalar), RawLinear
    for the raw fallback — after the registry has said the tensor has a
    Metal path at all (refuse_unless_metal_dense, by name).
    load_compressed_mlx builds every packed Linear through this, so a pack
    with raw fallbacks installs the matching module per tensor without the
    tensor loop knowing about the mix. On the bench's twin path (`path`
    TWIN) a radix tensor is RadixTwinLinear's and a raw fallback the
    RawLinear the compressed arm serves it with (swap.make_twin's rule).
    A registry row flipped True for a
    kind with no module class here is named as the bug it would be, not
    served."""
    name = name or "<unnamed>"
    registry.refuse_unless_metal_dense(pack, name)
    tensor_codec, _ = registry.of_pack(pack)
    if tensor_codec == registry.RADIX and path == TWIN:
        return RadixTwinLinear(pack, bias, path=path, name=name)
    if tensor_codec == registry.RADIX:
        return RadixLinear(pack, bias, path=path, name=name)
    if tensor_codec == registry.RAW:
        return RawLinear(pack, bias, path=path, name=name)
    raise NotImplementedError(
        f"codec/registry.py says {registry.describe(tensor_codec, 0)} has a Metal dense row, but "
        "serving/engine_mlx.py has no module class for it")


# ------------------------------------------------------------ sampling ----

# The sampler restates serving/sampling.py in numpy on the host row; it lives
# in serving/sampling_np.py (no mlx, no torch) so the speculative verify's
# state machine can share it on a machine without mlx, and its names stay
# importable from here.
from .sampling_np import _penalize, _shape, pick_token, sample_next, sample_probs  # noqa: E402,F401


# -------------------------------------------------------------- engine ----


def trunk(model):
    """The backbone of an mlx-lm causal LM: `model.model` (Qwen3, Qwen3.5),
    or nemotron_h's `model.backbone`."""
    b = getattr(model, "backbone", None)
    return b if b is not None else model.model


def ties(model) -> bool:
    """The tree's tie_word_embeddings (mlx-lm's nemotron_h ModelArgs has no
    such field: never tied)."""
    return _ties_args(getattr(model, "args", None))


def _ties_args(args) -> bool:
    """tie_word_embeddings off an mlx-lm ModelArgs (False where it has none)."""
    return bool(getattr(args, "tie_word_embeddings", False))


def _head(model, h: mx.array) -> mx.array:
    """The output head of mlx-lm's Qwen3 Model.__call__ (mlx_lm/models/
    qwen3.py), applied to the hidden states `h` the backbone (trunk)
    returned: the embedding as a Linear when the config ties them, else
    lm_head — a packed RadixLinear/RawLinear when the pack carries it."""
    if ties(model):
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


# A decode step hands the GPU its graph every this many layers (last_row_logits)
DECODE_EVAL_EVERY = 2
# The layer-by-layer decode restates mlx-lm's Qwen3Model.__call__, and Qwen3MoeModel.__call__
# is the same forward (embed, one mask off cache[0], the layers in order, the norm; mlx-lm
# 0.31.3, its input_embeddings argument unused here); any other inner model takes its own
# __call__, so adding a family to runtimes can't silently change its arithmetic here.
_LAYERWISE_MODULES = frozenset({"mlx_lm.models.qwen3", "mlx_lm.models.qwen3_moe"})


def forward_hidden(model, x: mx.array, cache=None) -> mx.array:
    """The backbone over the token ids `x` ([1, T] int32) against `cache`:
    the post-norm hidden states [1, T, hidden], not yet evaluated — what
    the output head reads, and what the MTP head drafts from
    (serving/mtp_mlx.py). At T = 1 (decode) the graph is the one
    Model.__call__ builds, handed to the GPU (mx.async_eval) every
    DECODE_EVAL_EVERY layers (last_row_logits)."""
    inner = trunk(model)
    if cache is None or x.shape[1] != 1 or type(inner).__module__ not in _LAYERWISE_MODULES:
        return inner(x, cache=cache)
    from mlx_lm.models.base import create_attention_mask

    # mlx-lm's Qwen3Model.__call__, layer by layer
    h = inner.embed_tokens(x)
    mask = create_attention_mask(h, cache[0])
    for i, (layer, c) in enumerate(zip(inner.layers, cache)):
        h = layer(h, mask, c)
        if (i + 1) % DECODE_EVAL_EVERY == 0:
            mx.async_eval(h)
    return inner.norm(h)


def last_row_logits(model, ids: list[int], cache=None) -> mx.array:
    """The LAST position's logits after `ids` as a float32 [vocab] row, not
    yet evaluated: the backbone over the prompt, the head over the last hidden
    row only (MEMORY, module docstring). The one path serve (MLXEngine._logits)
    and bench (arms_mlx greedy, timed_prefill, timed_ttft) both run, so the
    bench times what serve does. At T = 1 (decode) the graph is the one
    Model.__call__ builds, handed to the GPU (mx.async_eval) every
    DECODE_EVAL_EVERY layers, so the host builds and encodes the next layers
    while the GPU runs the last ones instead of before the GPU starts: the
    same ops in the same order, the same bits (tests/test_serving_engine_mlx.py);
    on an M4's Qwen3-4B +5.5% decode on the compressed arm, +0.8% on stock."""
    h = forward_hidden(model, mx.array([ids], dtype=mx.int32), cache)
    return _head(model, h[:, -1:, :])[0, -1].astype(mx.float32)


# AUTO's draft depth on this engine: 2 drafts (a 3-row verify), measured on
# the M6 mini (Qwen3.5-9B, the bench's agent / chat / code prompts, 256
# greedy tokens, the median of three reps per depth, plain decode 12.9 tok/s
# compressed and 9.2 stock, drinkme 1.2.0: the GatedDeltaNet layers on
# mlx-lm's kernel, build_skeleton): the best single depth over both arms —
# compressed 18.88 / 21.33 / 21.40 tok/s at depth 2 against 18.99 / 20.08 /
# 20.55 at 1, 16.86 / 19.26 / 20.59 at 3 and 14.90 / 16.89 / 18.22 at 4;
# stock 15.00 / 17.37 / 18.31 at 2 against 13.75 / 14.78 / 15.13 at 1,
# 15.30 / 17.54 / 19.71 at 3 and 14.76 / 16.53 / 20.14 at 4 (summed over
# both arms and the three prompts: 112.3 at 2, 109.3 at 3, 103.3 at 1, 101.4
# at 4). On the compressed arm each verify row past the second costs about
# a fifth of a decode step (gemv_radix._GEMV_MC is ALU-bound there) and each
# draft step a tenth (the head's full-vocabulary lm_head). The torch
# engine's default (spec_env.DEFAULT_DEPTH, 4) is its own measurement;
# DRINKME_MTP_DEPTH pins either.
MTP_DEPTH = 2


def _too_deep(k: int) -> str:
    """The plan's line for a pinned depth past the multi-column window (the
    depth is held to the window: spec_env.depth_from_env)."""
    return (f"DRINKME_MTP_DEPTH={k} would put the verify batch at M={k + 1} rows, past the "
            f"multi-column kernel's {gemv_radix.MC_MAX} (metal/gemv_radix.py): on the "
            "compressed arm every packed Linear of each verify would then take the dense arm, a "
            f"transient bf16 copy of its weight per verify. Depth {gemv_radix.MC_MAX - 1} is "
            "the deepest on the kernel.")


class MLXEngine:
    """serving.engine.Engine over an mlx-lm causal LM (either arm)."""

    def __init__(self, model, tokenizer, model_id: str, arm: str, meta: dict,
                 ctx: int, gen_defaults: gen_config.GenDefaults | None = None,
                 path: str | None = None, resident_bytes: int = 0, mtp_head=None,
                 prefix_slots: int | None = None, n_ctx_checkpoints: int | None = None,
                 config: dict | None = None):
        # inference mode over the whole tree as served (build_skeleton's
        # docstring: the hybrid family's GatedDeltaNet takes the Metal kernel
        # only outside training mode). Every module the loaders swap in after
        # build_skeleton (the packed Linears, a BiasedLinear) and the MTP head
        # is constructed in mlx's default training mode; eval() reaches them
        # all here.
        model.eval()
        if mtp_head is not None:
            mtp_head.eval()
        self.model = model
        # the checkpoint's MTP draft head (serving/mtp_mlx.py), or None; both
        # arms load it alike (mtp_mlx.head_for_engine), as on the torch engine
        self.mtp_head = mtp_head
        # the speculation plan (serving/speculator_np.plan_from_env), read
        # at the first generation, as HFEngine reads its own; None = not yet
        self._spec_plan = None
        # mtp_mlx.no_rewind's line, printed by the first request it stops
        self._said_no_rewind = False
        # the last request's Speculator.stats(), None when it decoded
        # serially: what the bench's speculation pass reads (arms_mlx)
        self.last_spec_stats = None
        self.tok = tokenizer
        self.model_id = model_id
        self.arm = arm
        self.meta = meta  # pack provenance (hfRepo/revision/meanBpw/weightedBpw) or {}
        self.ctx = ctx
        self.path = path or default_path()
        self.device = device_name()
        self.resident_bytes = resident_bytes
        gd = gen_defaults or gen_config.GenDefaults()
        self.sampling_defaults = gd.sampling
        self.template_kwargs = dict(gd.template_kwargs) or None
        print(f"[drinkme] sampling defaults from generation_config.json "
              f"({gd.source}): {self.sampling_defaults or '{}'}", flush=True)
        # serving/capability.py: tokenizer-only, so the SAME probe the torch
        # engine runs — nothing about the accelerator is in the answer
        self.capability = capability.probe(tokenizer)
        print(f"[drinkme] capabilities: thinking={self.capability.thinking} "
              f"tool_format={self.capability.tool_format}", flush=True)
        # serving/control.py, the same resolution HFEngine does: the
        # row's special-id markers kept as text, the call-close id a stop
        self.control = control.resolve(tokenizer, self.capability.tool_format)
        if self.control.ids:
            print(f"[drinkme] control tokens: {self.control.describe()}", flush=True)
        eos: set[int] = set()
        if isinstance(tokenizer.eos_token_id, int):
            eos.add(tokenizer.eos_token_id)
        for e in meta.get("eos_token_ids") or ():
            eos.add(int(e))
        self.eos_ids = frozenset(eos)
        self._detok_verify = os.environ.get("DRINKME_DETOK_VERIFY") == "1"
        self._keep_cache = os.environ.get(KEEP_CACHE_ENV) == "1"
        # the prefix cache (module docstring, PREFIX CACHE): N slots, each
        # mlx-lm's cache list and the ids it holds (serving/prefix_slots.py's
        # _Slot, the torch engine's), or with 0 a fresh cache per request.
        # `config` is the checkpoint's, for the slot cost the boot line says
        self.config = config
        self._reuse = False
        self._ckpt_max, self._ckpt_off, self._ckpt_take = 0, None, False
        n_slots = slots_from_env(prefix_slots)
        if n_slots:
            self._setup_slots(n_ctx_checkpoints)
        self._slots = [_Slot(i, self._ckpt_max) for i in range(n_slots if self._reuse else 1)]
        self._slot_clock = 0  # monotonic; the LRU order is these stamps
        self._announce_slots()

    # ---- the prefix cache (module docstring, PREFIX CACHE) ----

    def _setup_slots(self, n_ctx_checkpoints: int | None) -> None:
        """Turn the prefix cache on, and decide its checkpoints from the
        cache mlx-lm builds for this model (its layer objects; nothing is
        allocated until a write): none for a cache of full-attention layers
        only, which rewinds by length; --ctx-checkpoints' count for one with
        GatedDeltaNet layers; off, with the extends-only rule, for a cache
        class prefix_mlx cannot handle. A model whose cache cannot be built
        here serves with the prefix cache off, and says so."""
        from . import prefix_mlx

        try:
            from mlx_lm.models.cache import make_prompt_cache

            probe = make_prompt_cache(self.model)
        except Exception as e:  # noqa: BLE001 — a probe must not take the load down
            print(f"[drinkme] prefix cache: off — this model's cache could not be built "
                  f"({type(e).__name__}: {e})", file=sys.stderr, flush=True)
            return
        self._reuse = True
        if not prefix_mlx.supported(probe):
            self._ckpt_off = ("a cache layer they cannot handle: "
                              + ", ".join(prefix_mlx.unsupported_names(probe)))
        else:
            self._ckpt_max = ctx_checkpoints.max_from_env(n_ctx_checkpoints)
            if self._ckpt_max == 0:
                self._ckpt_off = "--ctx-checkpoints 0"
        self._ckpt_take = self._ckpt_max > 0 and prefix_mlx.needs_checkpoints(probe)

    def _announce_slots(self) -> None:
        """Say what the prefix cache costs (engines.HFEngine._announce_slots'
        line, from the config here: mlx's KVCache grows instead of
        preallocating, so there is no allocation to measure), and what its
        checkpoints do. The fit check that judges it ran in the loader
        (prefix_charge)."""
        n = len(self._slots)
        off = "" if self._reuse else " (prefix cache OFF — per request)"
        if self.config is None:
            print(f"[drinkme] prefix cache: {n} slot{'' if n == 1 else 's'}{off} "
                  "(slot size not known: no config)", flush=True)
        else:
            from . import mtp_mlx

            state, per_token = state_bytes(self.config), kv_bytes_per_token(self.config)
            head = (mtp_mlx.head_kv_bytes_per_token(self.config)
                    if self.mtp_head is not None and self._reuse else 0)
            per_slot = state + (per_token + head) * self.ctx
            heads = f", the MTP head's KV {head:,} B/token of it" if head else ""
            print(f"[drinkme] prefix cache: {n} slot{'' if n == 1 else 's'} x {per_slot:,} B "
                  f"({state:,} B state + {per_token + head:,} B/token x ctx {self.ctx}{heads}) "
                  f"= {_human(n * per_slot)} at full width{off}", flush=True)
        if not self._reuse:
            return
        if self._ckpt_off is not None:
            print(f"[drinkme] context checkpoints: off ({self._ckpt_off}) — a slot is "
                  "reused only when a prompt extends all of it", flush=True)
        elif not self._ckpt_take:
            print("[drinkme] context checkpoints: none needed (full attention "
                  "rewinds by length) — a slot is reused up to any shared prefix", flush=True)
        else:
            held = ctx_checkpoints.max_held(self._ckpt_max, self.ctx)
            one = checkpoint_bytes(self.config) if self.config is not None else 0
            print(f"[drinkme] context checkpoints: up to {held} per slot (--ctx-checkpoints "
                  f"{self._ckpt_max}, {ctx_checkpoints.MIN_STEP} apart at ctx {self.ctx}) x "
                  f"{one:,} B = {_human(held * one)} at most per slot", flush=True)

    def reset_prefix_cache(self) -> None:
        """Drop every slot: caches, the ids they claimed, the LRU order
        (engines.HFEngine.reset_prefix_cache): the next request of any shape
        prefills cold."""
        for slot in self._slots:
            slot.clear()
        self._slot_clock = 0
        metrics.reset_slot_occupancy()

    def prefix_cache_state(self) -> dict:
        """/health's `prefix_cache` field: 0 slots = the prefix cache is off."""
        return {"slots": len(self._slots) if self._reuse else 0}

    def _take_slot(self, ids: list[int], n_prompt: int, need: int):
        """The slot this prompt runs on and how many of its tokens it serves
        (engines.HFEngine.generate's slot block, without the cold tier and
        the suffix cache): pick_slot's choice, rebuilt cold when it serves
        none, brought back to the reuse point when the prompt parts from it.
        The slot's ids, checkpoints and head KV are detached while the
        request mutates the cache (an exception leaves the slot empty).
        Returns (slot, reuse, checkpoints, head KV, where)."""
        from mlx_lm.models.cache import make_prompt_cache

        slot, lcp = pick_slot(self._slots, ids, n_prompt, need)
        where = "" if len(self._slots) == 1 else f" [slot {slot.n}]"
        ckpts, slot.ckpts = slot.ckpts, ctx_checkpoints.Checkpoints(self._ckpt_max)
        head_kv, slot.head = slot.head, None
        old_ids = slot.ids
        if lcp == 0:
            if slot.cache is not None:
                metrics.record_slot_event("evict")
                print(f"[drinkme.engine] prefix cache reset{where} ({len(old_ids)} tokens "
                      "held); full prefill this turn", file=sys.stderr)
            else:
                metrics.record_slot_event("miss")
                metrics.slot_occupied()
            slot.cache = None  # the old cache's arrays go before the new one is written
            slot.cache = make_prompt_cache(self.model)
            slot.alloc = self.ctx  # mlx-lm's KVCache grows to any request the window admits
            ckpts.clear()
            head_kv = None
        elif lcp == len(old_ids):
            metrics.record_slot_event("hit")  # the code's own word: EXTENDS
        else:
            self._reach(slot, ckpts, ids, lcp, where)
        if head_kv is not None:
            # entry p = (h_p, t_{p+1}) holds while tokens 0..p+1 do: below
            # lcp - 1, and entry lcp - 1 too when the slot's token at lcp is
            # the prompt's (torch's mtp.HeadKV rule); the head resumes at lcp
            same = lcp < len(old_ids) and old_ids[lcp] == ids[lcp]
            head_kv.keep_below(lcp if same else lcp - 1)
        self._slot_clock += 1
        slot.stamp = self._slot_clock  # taken or matched, it is MRU now
        slot.ids = []  # invalid while the request mutates the cache; set when it ends
        return slot, lcp, ckpts, head_kv, where

    def _reach(self, slot: _Slot, ckpts, ids: list[int], n: int, where: str) -> None:
        """Bring the slot's cache back to position n, below everything it
        holds (engines.HFEngine._reach): by length when the cache reaches n
        that way (`ckpts.free`, every dense Qwen3), else from the context
        checkpoint at n. The checkpoints past n go."""
        from . import prefix_mlx

        common = _common(ids, slot.ids)
        if ckpts.free:
            prefix_mlx.rewind(slot.cache, n)
            how = "rewound by length"
        else:
            ck = ckpts.at(n)
            if ck is None:
                raise RuntimeError(f"no context checkpoint at {n} (held: {ckpts.positions()})")
            prefix_mlx.restore(slot.cache, ck)
            how = f"restored the context checkpoint ({_human(ck.nbytes)})"
        ckpts.drop_beyond(n)
        metrics.record_slot_event("restore")
        print(f"[drinkme.engine] prefix cache{where}: the prompt parts from the "
              f"slot's {len(slot.ids)} tokens at {common}; {how} to {n}", file=sys.stderr)

    def _keep_slot(self, slot: _Slot, cache, all_ids: list[int], ckpts, head_kv) -> None:
        """A request that ran to its end hands the slot back: the ids whose
        KV the cache holds — its own length, so a stop, an abort or a
        speculative rewind can never leave it claiming a token it did not
        write — the checkpoints, and the head KV.

        All of it evaluated here, on this request's thread. An unevaluated
        mlx graph belongs to the stream of the thread that built it, and
        `drinkme serve` runs each connection on a thread of its own
        (http.DrinkmeHTTPServer): a slot that kept one failed the next
        request with "There is no Stream(gpu, N) in current thread". A
        speculative request leaves two: the GatedDeltaNet conv windows of the
        verify's rewind (mtp_mlx.MLXTarget.rewind, lazy for the next forward
        to read) and the head KV of the cycle's last head.run (the next
        draft would have evaluated it). On the M6, Ornith-1.5-9B's slot held
        26 such arrays of its 66 after a 48-token request."""
        from . import prefix_mlx

        written = prefix_mlx.length(cache)
        if not 0 < written <= len(all_ids):
            print(f"[drinkme.engine] prefix cache: the cache holds {written} tokens of "
                  f"{len(all_ids)}; the slot is not kept", file=sys.stderr)
            return
        mx.eval(prefix_mlx.held_arrays(cache, head_kv))
        slot.ids = all_ids[:written]
        ckpts.free = ckpts.on and prefix_mlx.rewinds_freely(cache)
        slot.ckpts = ckpts
        slot.head = head_kv

    def _last_user_start(self, req: GenerationRequest, rendered: list[int]) -> int | None:
        """Where the request's last user message starts in its prompt, for
        the context checkpoint taken there (engines.HFEngine._last_user_start):
        the length of the history before it, rendered by the same template,
        when that is a prefix of the whole render; None for a first message
        or a template that renders earlier turns differently once a later
        one follows."""
        k = max((i for i, m in enumerate(req.messages) if m.get("role") == "user"), default=0)
        if k == 0:
            return None
        try:
            head = self._render(req, upto=k).ids
        except Exception:  # noqa: BLE001 — a template that cannot end there
            return None
        if not head or rendered[:len(head)] != head:
            return None
        return len(head)

    def _prefill(self, ids: list[int], start: int, cache, stops=(), take=None,
                 hidden: bool = False):
        """ids[start:] through the model against `cache`: the last position's
        logits as a float32 numpy row, or with `hidden` (the MTP head's
        prefill) (the hidden states [1, n - start, H], that row). With no
        checkpoint position past `start` this is the one forward the engine
        always ran (_logits, or forward_hidden and the last-row head); else
        a forward per span ending at each position in `stops`, the cache's
        states evaluated after each and `take(p)` called at each, n_prompt's
        after the last (ctx_checkpoints.positions). Between spans mlx's
        buffer cache goes back (_return_cache, MEMORY in the module
        docstring): a span's transients are freed as it ends and the next
        span is shorter, so keeping them until the first token held 5.6 GiB
        of cached buffers after Qwen3.5-9B's 7,915-token prefill on the M6
        (1.6 GiB unsplit) and lifted the process's peak footprint 1.3 GB."""
        n = len(ids)
        ends = [p for p in stops if start < p < n] + [n]
        hs = []
        a = start
        for b in ends:
            if b < n or hidden:
                h = forward_hidden(self.model, mx.array([ids[a:b]], dtype=mx.int32), cache)
                if b < n:
                    mx.eval(h if hidden else [], [c.state for c in cache])
                else:
                    row = _head(self.model, h[:, -1:, :])[0, -1].astype(mx.float32)
                    mx.eval(row, h)
                    row = np.array(row)
                if hidden:
                    hs.append(h)
                del h
            else:
                row = self._logits(ids[a:b], cache)
            if take is not None and b in stops:
                take(b)
            if b < n:
                self._return_cache()
            a = b
        if not hidden:
            return row
        return (hs[0] if len(hs) == 1 else mx.concatenate(hs, axis=1)), row

    # ---- the seam's tokenizer routes: identical to HFEngine's ----

    def model_meta(self) -> dict:
        # the torch engine's object (engines.HFEngine.model_meta), plus this
        # runtime's compute path (fused / reference — docs/metal.md)
        return {"arm": self.arm,
                "runtime": "mlx",
                "hfRepo": self.meta.get("hfRepo"),
                "revision": self.meta.get("revision"),
                # the pack's compression profile (sip / gulp), the pack's own name
                "compressionProfile": self.meta.get("profile"),
                # the lexicon's names (engines.HFEngine.model_meta): weightedBpw
                # is bitsPerWeight, meanBpw is meanTensorBitsPerWeight
                "bitsPerWeight": self.meta.get("weightedBpw"),
                "meanTensorBitsPerWeight": self.meta.get("meanBpw"),
                # the released precision served exactly (bf16), the torch
                # engine's field
                "sourceDtype": self.meta.get("sourceDtype"),
                "contextWindow": self.ctx,
                "device": self.device,
                "computePath": self.path,
                "capabilities": self.capability.as_dict(),
                "sampling": {"profile": None,
                             "defaults": gen_config.effective_defaults(self.sampling_defaults)}}

    def _render(self, req: GenerationRequest, upto: int | None = None) -> Prompt:
        # HFEngine._render, verbatim: one render for generate() and
        # count_tokens(); `upto` renders the messages before that index with
        # no generation prompt (_last_user_start)
        return render_prompt(
            self.tok, req.messages if upto is None else req.messages[:upto],
            add_generation_prompt=upto is None,
            template_kwargs=effective_kwargs(self.template_kwargs, req.template_kwargs,
                                             constrained=req.sampling.output_schema is not None),
            tools=req.tools)

    def count_tokens(self, req: GenerationRequest) -> int:
        return len(self._render(req).ids)

    def tokenize(self, prompt: str | None = None, messages: list[dict] | None = None,
                 tools: list | None = None,
                 template_kwargs: dict | None = None) -> list[int]:
        if messages is not None:
            return render_prompt(self.tok, messages,
                                 template_kwargs=effective_kwargs(self.template_kwargs,
                                                                  template_kwargs),
                                 tools=tools).ids
        return tokenizer_engine.encode(self.tok, prompt)

    def detokenize(self, tokens: list[int]) -> str:
        return self.tok.decode(tokens, skip_special_tokens=False)

    def tokenizer_info(self) -> dict:
        return {"bos_token_id": self.tok.bos_token_id, "eos_token_id": self.tok.eos_token_id,
                "chat_template": self.tok.chat_template is not None}

    # ---- the forward ----

    def _logits(self, ids: list[int], cache) -> np.ndarray:
        """Run `ids` through the model against `cache`; the LAST position's
        logits as a float32 numpy row. The head reads the last hidden row
        only: mlx-lm's Model.__call__ applies it to all T positions and mlx
        does not push a later slice back through the matmul, so the prefill
        of a T-token prompt built [1, T, vocab] bf16 logits to keep one row
        (7862 x 151936 x 2 B = 2.2 GiB for an 8k prompt to Qwen3-4B, the
        jump an M4's footprint took at the end of that prefill). At T = 1
        (decode) the graph is the one Model.__call__ builds. One mx.eval
        per call: the whole step is one graph."""
        row = last_row_logits(self.model, ids, cache)
        mx.eval(row)
        return np.array(row)

    def _return_cache(self) -> int:
        """Hand mlx's buffer cache back (mx.clear_cache) unless KEEP_CACHE_ENV
        keeps it; the bytes it held (module docstring, MEMORY)."""
        mx.synchronize()  # nothing of this request still in flight
        cached = int(mx.get_cache_memory())
        if not self._keep_cache:
            mx.clear_cache()
        return cached

    def spec_plan(self):
        """This engine's speculation plan (speculator_np.plan_from_env), read
        once: DRINKME_SPEC's mode against whether a head is resident, the
        draft depth (AUTO: MTP_DEPTH) against the multi-column kernel's
        window (gemv_radix.MC_MAX - 1 drafts), the lookup's and the bail's
        knobs."""
        if self._spec_plan is None:
            from .speculator_np import plan_from_env

            self._spec_plan = plan_from_env(self.mtp_head is not None, gemv_radix.MC_MAX - 1,
                                            _too_deep, depth_default=MTP_DEPTH)
            p = self._spec_plan
            if p.mode != "off":
                print(f"[drinkme] speculation: {p.mode}, {p.depth} drafts per cycle "
                      f"(DRINKME_SPEC=off serves one token per step)", flush=True)
        return self._spec_plan

    def prefill_logits(self, ids: list[int]) -> np.ndarray:
        """The next-token logits after `ids`, fresh cache — what the toy
        tests compare against the torch engine's."""
        from mlx_lm.models.cache import make_prompt_cache

        return self._logits(ids, make_prompt_cache(self.model))

    def generate(self, req: GenerationRequest) -> Iterator[GenEvent]:
        from mlx_lm.models.cache import make_prompt_cache

        params, tools = req.sampling, req.tools
        prompt = self._render(req)
        ids = prompt.ids
        n_prompt = len(ids)
        max_new = min(params.max_tokens, self.ctx - n_prompt)
        if max_new <= 0:
            yield StreamStart(n_prompt, opens_think=prompt.opens_think)
            yield Finished(GenResult("", "length", n_prompt, 0))
            return
        # the prefix cache (module docstring, PREFIX CACHE): the slot this
        # prompt runs on and how many of its tokens that slot serves; with it
        # off, a fresh cache below and nothing reused
        slot = ckpts = head_kv = None
        lcp = 0
        if self._reuse:
            slot, lcp, ckpts, head_kv, where = self._take_slot(ids, n_prompt, n_prompt + max_new)
        # the explicit stream-start fact (engine.py): the prompt's shape is
        # settled, the prefix cache has answered, nothing has run yet
        yield StreamStart(n_prompt, opens_think=prompt.opens_think, cached_tokens=lcp)
        toolscan = (ToolCallScanner(tools, self.capability.tool_format)
                    if tools else None)
        parsed_calls: list[dict] = []
        constraint = None
        if params.output_schema is not None:
            from .constrain import JsonConstraint

            constraint = JsonConstraint(params.output_schema,
                                        validate=not params.output_schema_validated)
        scan = StopScanner(params.stop)
        detok = IncrementalDetok()
        all_ids = list(ids)
        gen_ids: list[int] = []

        # decode(skip_special_tokens=True) with the row's control tokens kept
        # as text (serving/control.py); the unchanged call for a row with none
        decode_ids = self.control.decoder(self.tok)

        win = SuffixWindow(decode_ids, verify=self._detok_verify)
        rng = None
        if params.temperature != 0:
            rng = np.random.default_rng(params.seed if params.seed is not None else None)
        sent: list[str] = []
        finish = "stop"
        n = 0
        # the slot's cache, or per request with the prefix cache off
        cache = slot.cache if slot is not None else make_prompt_cache(self.model)
        # context checkpoints (serving/ctx_checkpoints.py; the hybrid family
        # only): the prefill ends a span at each position this request
        # snapshots, and keeps the GatedDeltaNet states there (prefix_mlx)
        stops, take = (), None
        if ckpts is not None and self._ckpt_take:
            from . import prefix_mlx

            stops = ctx_checkpoints.positions(n_prompt, lcp,
                                              user=self._last_user_start(req, ids))

            def take(_p, task=slot.stamp):
                ckpts.add(prefix_mlx.snapshot(cache, task))
        # speculative decoding (serving/speculator_np.py, serving/mtp_mlx.py),
        # or None for the serial loop below, which is then exactly the loop
        # this engine always ran. `pending` holds tokens a cycle decided and
        # the loop has not delivered yet; `from_cycle` how many of the current
        # cycle's tokens reached all_ids (Speculator.finish's argument)
        spec = None
        plan = self.spec_plan()
        if plan.mode != "off":
            from .mtp_mlx import MLXTarget, no_rewind
            from .speculator_np import maybe_speculate

            why = no_rewind(self.model)
            if why is None:
                spec = maybe_speculate(MLXTarget(self.model, cache), self.mtp_head, params, plan)
            elif not self._said_no_rewind:
                self._said_no_rewind = True
                print(f"[drinkme] speculation ({plan.mode}): decoding serially — {why}",
                      file=sys.stderr, flush=True)
        self.last_spec_stats = None
        pending: list[int] = []
        from_cycle = 0

        def with_history(extra, fn):
            """fn() with the id lists EXTENDED by `extra` (the tokens this
            cycle has decided ahead of the row asked about), then truncated
            back: a verify or draft row sees the history the serial loop
            would have shown it (engines.py's helper)."""
            k = len(extra)
            all_ids.extend(extra)
            gen_ids.extend(extra)
            try:
                return fn()
            finally:
                if k:
                    del all_ids[-k:]
                    del gen_ids[-k:]

        def pick_row(row, extra):
            # a verify row's token, by the serial loop's own sampler
            return with_history(extra, lambda: sample_next(row, params, rng, prev_ids=all_ids,
                                                           gen_ids=gen_ids))

        def probs_row(row, extra):
            # the distribution that sampler draws from (rejection sampling's p and q)
            return with_history(extra, lambda: sample_probs(row, params, prev_ids=all_ids,
                                                            gen_ids=gen_ids))

        mx.reset_peak_memory()  # this request's peak, for the line at its end
        after_prefill = None
        completed = False  # the loop ran to its end: the slot keeps what it wrote
        try:
            # ids[lcp:]: the prompt past what the prefix slot served (all of
            # it with the prefix cache off: _prefill is then _logits)
            if spec is None:
                logits = self._prefill(ids, lcp, cache, stops, take)
            elif spec.needs_hidden:
                # the head drafts from the trunk's hidden states: prefill keeps
                # them (the same forward and the same last-row head as _logits),
                # and the head resumes over the history its slot kept
                h, row = self._prefill(ids, lcp, cache, stops, take, hidden=True)
                if self._reuse:
                    spec.begin(ids, h, start=lcp, history=head_kv)
                else:
                    spec.begin(ids, h)
                del h
                pending.append(pick_row(row, []))
            else:
                # ngram-only: the serial loop's prefill, unchanged
                logits = self._prefill(ids, lcp, cache, stops, take)
                spec.begin(ids, None)
                pending.append(pick_row(logits, []))
            closed = False  # last token was the row's call-close marker (control.py)
            while True:
                if spec is not None and spec.drafting:
                    tok_id = pending.pop(0)
                elif constraint is None:
                    tok_id = sample_next(logits, params, rng, prev_ids=all_ids, gen_ids=gen_ids)
                else:
                    tok_id = pick_token(logits, params, rng, all_ids, gen_ids, self.eos_ids,
                                        decode_ids, constraint)
                n += 1
                if tok_id in self.eos_ids:
                    break
                if closed and tok_id not in self.control.reopen:
                    break  # a completed call, not re-opened: the turn ends (engines.py)
                closed = tok_id in self.control.stop_after
                all_ids.append(tok_id)
                gen_ids.append(tok_id)
                from_cycle += 1
                full = win.full(gen_ids)
                delta = detok.push(full)
                if toolscan is not None:
                    delta, done = toolscan.feed(delta)
                    parsed_calls += done
                out = scan.feed(delta)
                if out:
                    if (yield Delta(out)) is False:
                        finish = "abort"
                        break
                    sent.append(out)
                if scan.stopped:
                    break
                if n == max_new:
                    finish = "length"
                    break
                if after_prefill is None:
                    # the prefill's transients (activations, dense planes)
                    # are free and the fused path's decode (the GEMV) never
                    # reuses them: back before the first decode step, so the
                    # time to first token does not pay for it
                    after_prefill = self._return_cache()
                if spec is not None and spec.drafting and not pending and spec.bailed:
                    # the adaptive bail (mtp.py): every token the last cycle
                    # decided is appended, so finish() drops nothing; the
                    # loop decodes serially for the speculator's stretch
                    spec.finish(from_cycle)
                    spec.trip()
                elif spec is not None and spec.rearm_due:
                    # the stretch is spent: `tok_id` (sampled serially, not
                    # yet written) starts the next cycle
                    spec.rearm()
                if spec is None or not spec.drafting:
                    if spec is not None and spec.rearm_pending:
                        # the same M = 1 step, its hidden row kept for the head
                        logits = spec.serial_step(tok_id)
                    else:
                        logits = self._logits([tok_id], cache)
                elif not pending:
                    # one draft/verify cycle in place of the one-token step:
                    # every token the serial loop would have emitted next
                    pending = spec.cycle(tok_id, pick_row, max_new - n, probs=probs_row, rng=rng)
                    from_cycle = 0
            completed = True
        finally:
            if spec is not None:
                # tokens still queued have KV the cache must not claim
                if spec.drafting:
                    spec.finish(from_cycle)
                self.last_spec_stats = spec.stats()
                if self.last_spec_stats["cycles"]:
                    from .speculator_np import summary_line

                    print(summary_line(self.last_spec_stats, n), file=sys.stderr, flush=True)
                if spec.head is not None:
                    # the head's KV goes with the slot when there is one
                    # (what this request left in it), else with the request
                    if slot is not None:
                        head_kv = spec.head.history()
                    spec.head.cache = None
                spec.target = None
            if slot is not None and completed:
                # exactly the ids whose KV the cache holds, its checkpoints,
                # and the head's KV: what this request left in it, or, when it
                # ran without the head, what the slot kept for the prefix it
                # reused (engines.py's exit, by the cache's own length)
                self._keep_slot(slot, cache, all_ids, ckpts, head_kv)
                if lcp:
                    print(f"[drinkme.engine] prefix cache{where}: reused "
                          f"{lcp}/{n_prompt} prompt tokens", file=sys.stderr)
            # the request's buffers go back on every way out: the loop's
            # break, and a consumer that closes the stream mid-decode
            del cache
            at_end = self._return_cache()
            print(f"[drinkme.engine] mlx memory: {n_prompt}-token prompt, peak "
                  f"{mx.get_peak_memory() / 1024**3:.2f} GiB active; cache "
                  f"{'kept' if self._keep_cache else 'returned'}: "
                  f"{(after_prefill or 0) / 1024**3:.2f} GiB after prefill, "
                  f"{at_end / 1024**3:.2f} GiB at the end", flush=True)
        if finish in ("stop", "length") and not scan.stopped:
            rem = detok.flush(decode_ids(gen_ids))
            if toolscan is not None:
                r, done = toolscan.feed(rem)
                parsed_calls += done
                tail = scan.feed(r) + scan.feed(toolscan.flush())
                parsed_calls += toolscan.flush_calls()
            else:
                tail = scan.feed(rem)
            tail += scan.flush()
            if tail:
                if (yield Delta(tail)) is False:
                    finish = "abort"
                else:
                    sent.append(tail)
        if parsed_calls and finish == "stop":
            finish = "tool_calls"
        yield Finished(GenResult("".join(sent), finish, n_prompt, n,
                                 tool_calls=parsed_calls or None, cached_tokens=lcp,
                                 stop_sequence=scan.matched))


# ------------------------------------------------------------- loading ----


def _read_config(snap: str) -> dict:
    with open(os.path.join(snap, "config.json")) as f:
        return normalize_config(json.load(f))


def normalize_config(config: dict) -> dict:
    """HF config.json -> the spelling mlx-lm's ModelArgs reads.

    transformers 5 writes the rotary settings as one `rope_parameters`
    object ({"rope_theta": ..., "rope_type": "default", ...}); mlx-lm 0.31
    reads the pre-5 top-level `rope_theta` + `rope_scaling`, which is what
    the hub's Qwen3 checkpoints (written by transformers 4) still carry. A
    config saved by transformers 5 — every toy this suite builds, and any
    re-saved checkpoint — would otherwise fail ModelArgs with a missing
    rope_theta. Lifts the two fields when only the new spelling is present;
    a config that already has the old one is returned as it came."""
    rp = config.get("rope_parameters")
    if not isinstance(rp, dict):
        return config
    out = dict(config)
    if "rope_theta" not in out and "rope_theta" in rp:
        out["rope_theta"] = rp["rope_theta"]
    if "rope_scaling" not in out:
        rest = {k: v for k, v in rp.items() if k != "rope_theta"}
        # {"rope_type": "default"} is no scaling at all; anything else
        # (yarn's factor / original_max_position_embeddings) IS rope_scaling
        out["rope_scaling"] = None if rest.get("rope_type", "default") == "default" else rest
    return out


def refuse_unsupported(config: dict) -> None:
    """Name what arrived and what this engine serves, in one breath — the
    one runtime-capability predicate (runtimes.refusal), at the loader."""
    from ..runtimes import MLX, refusal

    reason = refusal(MLX, str(config.get("model_type", "?")))
    if reason is not None:
        raise ValueError(reason)


# The hybrid family this engine serves: Qwen3.5's dense text models (the
# composite checkpoint, `qwen3_5`, and a text-only `qwen3_5_text` one) and
# the Qwen3.5 MoE (`qwen3_5_moe` / `qwen3_5_moe_text`: Qwen3.6-35B-A3B,
# Ornith-1.5-35B-A3B; mlx-lm builds the same text model with a sparse block
# in every layer) over mlx-lm's own qwen3_5 module — its GatedDeltaNet
# layers on mlx-lm's Metal gated-delta kernel, every Linear the pack carries
# a packed module here as on the dense family, the MoE's blocks
# serving/experts_mlx.py's. qwen3_next is still refused by name
# (drinkme.runtimes).
HYBRID_FAMILY = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"})

# nemotron_h (Nemotron 3.5 Lightning-30B-A3B): mlx-lm 0.31.3's own
# nemotron_h Model — its Mamba-2 mixers on mlx-lm's ssm (a Metal kernel at
# decode), its attention layers, its MoE blocks (serving/experts_mlx.
# SigmoidMoEBlockMLX on the codec arms) — under the checkpoint's own names
# (`backbone.*`), every tensor at its stored dtype (sanitize_nemotron). The
# pack names the trunk as transformers 5's tree does (`model.*`,
# arms._TEXT_WRAP's backbone. -> model.): mlx_path and pack_name map the two.
NEMOTRON_FAMILY = frozenset({"nemotron_h"})
# the layer kinds of a nemotron_h config: layers_block_type's words, or
# hybrid_override_pattern's characters (mlx-lm's ModelArgs reads either)
_NEMOTRON_KINDS = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}


def is_hybrid(config: dict) -> bool:
    """The config is the hybrid family's (HYBRID_FAMILY)."""
    return config.get("model_type") in HYBRID_FAMILY


def is_nemotron(config: dict) -> bool:
    """The config is nemotron_h's (NEMOTRON_FAMILY)."""
    return config.get("model_type") in NEMOTRON_FAMILY


def nemotron_kinds(config: dict) -> list[str]:
    """A nemotron_h config's layer kinds in order: "mamba", "attention",
    "moe" or "mlp" (_NEMOTRON_KINDS)."""
    t = text_config(config)
    kinds = t.get("layers_block_type")
    if kinds is None:
        pat = t.get("hybrid_override_pattern")
        if not isinstance(pat, (str, list)):
            raise ValueError("a nemotron_h config without layers_block_type or hybrid_override_pattern")
        kinds = [_NEMOTRON_KINDS[c] for c in pat]
    return [str(k) for k in kinds]


def mlx_path(config: dict, name: str) -> str:
    """A pack tensor's name (the served torch tree's) as build_skeleton's
    tree names it: nemotron_h's `model.` is mlx-lm's `backbone.`; every other
    family's names are the skeleton's."""
    if is_nemotron(config) and name.startswith("model."):
        return "backbone." + name[len("model."):]
    return name


def pack_name(config: dict, path: str) -> str:
    """mlx_path's inverse: a skeleton path in the pack's namespace (where
    codec/experts.source_rows finds an expert record's pieces)."""
    return _pack_ns(tree_kind(config), path)


def text_config(config: dict) -> dict:
    """The text model's config: config.json itself for a dense Qwen3 or a
    text-only qwen3_5_text checkpoint; the composite Qwen3.5's
    `text_config`, with the composite's tie_word_embeddings where the text
    config carries none (Qwen3.5-9B's: the top level says false, the
    nested config says nothing)."""
    t = config.get("text_config")
    if not isinstance(t, dict):
        return config
    t = dict(t)
    t.setdefault("tie_word_embeddings", bool(config.get("tie_word_embeddings", False)))
    return t


def ties_embeddings(config: dict) -> bool:
    """tie_word_embeddings as the skeleton builds it (text_config's rule)."""
    return bool(text_config(config).get("tie_word_embeddings", False))


def build_skeleton(config: dict):
    """mlx-lm's model class for this config, constructed but NOT evaluated:
    mlx is lazy, so the random init nn.Linear schedules is never computed
    for a module that gets replaced or overwritten before anything reads
    it. Returns (model, args).

    The hybrid family builds mlx-lm's qwen3_5 TEXT model (TextModel: .model
    = embed_tokens / layers / norm, .lm_head, .args) and not the composite
    Model around it — the text model has the dense family's shape, so
    _head, last_row_logits, make_prompt_cache and the bench's walks read
    both alike, and there is no vision tower on this engine.

    The tree comes back in inference mode (nn.Module.eval()), as
    mlx_lm.load leaves its models. An mlx Module is built in training mode,
    and mlx-lm 0.31.3's qwen3_5 GatedDeltaNet calls gated_delta_update with
    use_kernel=not self.training: in training mode every hybrid prefill and
    decode step ran gated_delta_ops, a Python loop over the prompt, in
    place of the Metal kernel. On the M6 that made Qwen3.5-9B's prefill
    about 3x slower and its MLX peak at a 4096-token prompt 7.3 GiB larger
    (docs/metal.md#the-hybrid-family-on-metal). MLXEngine puts the tree in
    inference mode again once the loaders have swapped their modules in."""
    import importlib

    refuse_unsupported(config)
    mod = importlib.import_module(SUPPORTED_MODEL_TYPES[config["model_type"]])
    if is_nemotron(config):
        t = text_config(config)
        if int(t.get("n_group") or 1) > 1:
            raise ValueError(f"nemotron_h with n_group {t['n_group']}: the group-limited router is not "
                             "served on the mlx runtime (both Nemotron 3.5 checkpoints have n_group 1); "
                             "serve it on the torch runtime")
    if is_hybrid(config):
        args = mod.TextModelArgs.from_dict(text_config(config))
        model = mod.TextModel(args)
    else:
        args = mod.ModelArgs.from_dict(config)
        model = mod.Model(args)
    model.eval()
    return model, args


def _module_at(model, path: str):
    node = model
    for part in path.split("."):
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    return node


def _set_at(model, path: str, value) -> None:
    parent_path, _, child = path.rpartition(".")
    parent = _module_at(model, parent_path) if parent_path else model
    if child.isdigit():
        parent[int(child)] = value
    else:
        setattr(parent, child, value)


def _attention_layers(config: dict) -> int:
    """How many layers hold a KV cache: every layer; on the hybrid family
    every full_attention_interval-th (mlx-lm qwen3_5.DecoderLayer's rule:
    layer i is linear unless (i + 1) % interval == 0); on nemotron_h its
    "attention" layers (nemotron_kinds)."""
    t = text_config(config)
    if is_nemotron(config):
        return sum(1 for k in nemotron_kinds(config) if k == "attention")
    n = int(t["num_hidden_layers"])
    if not is_hybrid(config):
        return n
    every = int(t.get("full_attention_interval", 4))
    return sum(1 for i in range(n) if (i + 1) % every == 0)


def kv_bytes_per_token(config: dict) -> int:
    """K and V, bf16, every attention layer, at this config's head geometry."""
    t = text_config(config)
    head_dim = int(t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"])
    return 2 * _attention_layers(config) * int(t["num_key_value_heads"]) * head_dim * 2


def state_bytes(config: dict) -> int:
    """The per-request recurrent state, whatever the context. The hybrid
    family: per GatedDeltaNet layer the conv window ((kernel - 1) x
    conv_dim, bf16) and the delta-rule state (value heads x v_dim x k_dim,
    float32 — mlx-lm's gated_delta keeps it in fp32). nemotron_h: per Mamba-2
    layer the conv window ((conv_kernel - 1) x (heads x head_dim + 2 x
    groups x state), bf16) and the SSM state (heads x head_dim x state,
    float32: mlx-lm's ssm computes it from the fp32 dt). 0 for the dense
    family."""
    if is_nemotron(config):
        t = text_config(config)
        n = sum(1 for k in nemotron_kinds(config) if k == "mamba")
        h, d = int(t["mamba_num_heads"]), int(t["mamba_head_dim"])
        g, st = int(t["n_groups"]), int(t["ssm_state_size"])
        conv = (int(t.get("conv_kernel", 4)) - 1) * (h * d + 2 * g * st) * 2
        return n * (conv + h * d * st * 4)
    if not is_hybrid(config):
        return 0
    t = text_config(config)
    n_linear = int(t["num_hidden_layers"]) - _attention_layers(config)
    hk, dk = int(t["linear_num_key_heads"]), int(t["linear_key_head_dim"])
    hv, dv = int(t["linear_num_value_heads"]), int(t["linear_value_head_dim"])
    conv = (int(t.get("linear_conv_kernel_dim", 4)) - 1) * (2 * hk * dk + hv * dv) * 2
    return n_linear * (conv + hv * dv * dk * 4)


def checkpoint_bytes(config: dict) -> int:
    """One context checkpoint on this engine: every GatedDeltaNet layer's
    conv window and delta-rule state, the two arrays prefix_mlx.snapshot
    keeps — the per-request recurrent state itself (state_bytes; 0 for the
    dense family, which takes none). The torch figure
    (ctx_checkpoints.config_bytes) charges `kernel` conv rows where mlx-lm
    keeps kernel - 1."""
    return state_bytes(config)


class PrefixCharge(NamedTuple):
    """What the prefix cache costs the fit check (module docstring, FIT
    CHECK): `slots` is --prefix-slots resolved (0 = off, one per-request
    cache), each slot a whole cache charged at the full ctx it can grow to —
    its KV per token (the fit check's kv_per_token, times max(slots, 1)) and
    `state` bytes of recurrent state — and up to `held` context checkpoints
    of `one` bytes each per slot. `ckpt_max` is --ctx-checkpoints resolved,
    which the engine keeps by (0 = the extends-only rule, and with the
    prefix cache off)."""
    slots: int
    state: int
    held: int
    one: int
    ckpt_max: int

    @property
    def caches(self) -> int:
        return max(self.slots, 1)

    @property
    def checkpoints(self) -> int:
        return self.slots * self.held * self.one


def prefix_charge(config: dict, ctx: int, prefix_slots: int | None = None,
                  n_ctx_checkpoints: int | None = None) -> PrefixCharge:
    """The prefix cache's charge for this config at `ctx`: the slot count
    by engines' precedence (prefix_slots.slots_from_env: the flag, else
    DRINKME_PREFIX_SLOTS, else 1), the checkpoint count by ctx_checkpoints'
    (--ctx-checkpoints, else DRINKME_CTX_CHECKPOINTS, else 32) and the most
    one slot can hold under its rules (ctx_checkpoints.max_held: five at the
    default ctx of 8192) — taken only by the hybrid family; a dense Qwen3
    rewinds by length and holds none."""
    slots = slots_from_env(prefix_slots)
    ckpt_max = ctx_checkpoints.max_from_env(n_ctx_checkpoints) if slots else 0
    one = checkpoint_bytes(config)
    held = ctx_checkpoints.max_held(ckpt_max, ctx) if one else 0
    return PrefixCharge(slots, state_bytes(config), held, one, ckpt_max)


def _ckpts_explicit(n_ctx_checkpoints: int | None) -> bool:
    return (n_ctx_checkpoints is not None
            or bool(os.environ.get(ctx_checkpoints.ENV, "").strip()))


def _fit_prefix(charge: PrefixCharge, check, explicit: bool) -> PrefixCharge:
    """check(charge) — a fit_check call over this charge — and the one
    concession the DEFAULT makes: when the context checkpoints alone tip a
    load that fits without them, and nobody asked for them, the engine
    serves with none (the extends-only rule, said) rather than refuse a
    config that served before the prefix cache existed. An explicit
    --ctx-checkpoints or slot count that does not fit is refused, with the
    arithmetic (fit_check)."""
    try:
        check(charge)
        return charge
    except exitcodes.LoadRefused:
        if not charge.checkpoints or explicit:
            raise
    lean = charge._replace(held=0, ckpt_max=0)
    check(lean)
    print(f"[drinkme] context checkpoints: off — the {charge.slots} prefix slot"
          f"{'' if charge.slots == 1 else 's'}' checkpoints "
          f"({charge.checkpoints / 1024 ** 3:.2f} GiB) would not fit this Mac; a slot is "
          "reused only when a prompt extends all of it", file=sys.stderr, flush=True)
    return lean


DENSE, HYBRID, NEMOTRON = "dense", "hybrid", "nemotron"


def tree_kind(config: dict) -> str:
    """How build_skeleton's tree for `config` names and loads its tensors:
    HYBRID (the hybrid family's text model), NEMOTRON (nemotron_h's
    backbone) or DENSE (every other: the checkpoint's names, bf16)."""
    return HYBRID if is_hybrid(config) else NEMOTRON if is_nemotron(config) else DENSE


def checkpoint_name(tname: str, kind) -> str | None:
    """A checkpoint tensor's path in build_skeleton's tree, or None for one
    this engine's trunk does not hold. `kind` is tree_kind's (a bool reads
    as HYBRID or DENSE). The dense family's names are the skeleton's. On the
    hybrid family the composite's `model.language_model.X` is the text
    model's `model.X`, and its vision tower (`model.visual.*`: no image
    input on this engine) and its MTP head (`mtp.*`: serving/mtp_mlx.py's
    loader reads those) are skipped. nemotron_h's are the skeleton's but
    its MTP head (`mtp.*`, not served on this engine)."""
    kind = (HYBRID if kind else DENSE) if isinstance(kind, bool) else kind
    if kind == NEMOTRON:
        return None if tname.startswith("mtp.") else tname
    if kind != HYBRID:
        return tname
    if tname.startswith(("mtp.", "model.visual.", "visual.")):
        return None
    if tname.startswith("model.language_model."):
        return "model." + tname[len("model.language_model."):]
    return tname


# mlx-lm 0.31.3 qwen3_5.TextModel.sanitize's norm keys: an HF Qwen3.5
# checkpoint stores these RMSNorm weights zero-centred (its RMSNorm
# multiplies by 1 + w) and mlx-lm's nn.RMSNorm multiplies by w, so they are
# shifted by +1 at load. The gated norm inside GatedDeltaNet is not.
_SHIFTED_NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight",
                  "model.norm.weight", ".q_norm.weight", ".k_norm.weight")


def shifts_norms(headers: dict) -> bool:
    """mlx-lm's test for an HF-layout Qwen3.5 checkpoint (whose norms want
    the shift): it carries `mtp.*` tensors, or a conv1d weight still in
    torch's [C, 1, K] layout. Read off the safetensors headers once, for
    the whole checkpoint (mlx-lm decides over the whole weight dict)."""
    return any(n.startswith("mtp.") for n in headers) or any(
        "conv1d.weight" in n and int(shape[-1]) != 1 for n, (_dt, shape, _p) in headers.items())


def sanitize_hybrid(skel: str, arr: mx.array, shift: bool) -> mx.array:
    """One hybrid-family tensor as mlx-lm 0.31.3's qwen3_5 sanitize leaves
    it: a torch-layout conv1d weight [C, 1, K] moved to mlx's [C, K, 1], a
    zero-centred norm weight + 1 (`shift`, shifts_norms), and its STORED
    dtype otherwise — mlx-lm's load casts nothing, so the checkpoint's F32
    A_log and gated-norm weights stay F32, which is the arithmetic
    mlx-lm's own qwen3_5 runs (the stock arm's)."""
    if "conv1d.weight" in skel and arr.shape[-1] != 1:
        arr = arr.moveaxis(2, 1)
    if shift and arr.ndim == 1 and skel.endswith(_SHIFTED_NORMS):
        arr = arr + 1.0
    return arr


def sanitize_nemotron(skel: str, arr: mx.array) -> mx.array:
    """One nemotron_h tensor as mlx-lm 0.31.3's nemotron_h sanitize leaves
    it (the per-expert stacking aside, _StockExperts'): a torch-layout
    conv1d weight [C, 1, K] moved to mlx's [C, K, 1], every tensor at its
    STORED dtype (mlx-lm's load casts nothing: the F32
    e_score_correction_bias stays F32)."""
    if "conv1d.weight" in skel and arr.shape[-1] != 1:
        arr = arr.moveaxis(2, 1)
    return arr


def _model_kind(model) -> str:
    """tree_kind of the tree build_skeleton built (its class's module)."""
    mod = type(model).__module__
    if mod == SUPPORTED_MODEL_TYPES.get("qwen3_5"):
        return HYBRID
    if mod == SUPPORTED_MODEL_TYPES.get("nemotron_h"):
        return NEMOTRON
    return DENSE


class LoadBytes(NamedTuple):
    """estimate_load_bytes' answer, in fit.py's words: what the loaded
    engine holds (`resident`) and the largest single tensor it ever holds
    beyond that (`transient`) — the two terms fit.streamed_transient_bytes
    charges on unified memory, which a Mac always is."""
    resident: int    # packed streams + the raw remainder at the loader's bf16 rule
    transient: int   # max(largest raw tensor staged at load, largest dense bf16 plane at prefill)
    packed: int      # tensors the pack carries (0 for the stock arm)
    raw: int         # tensors streamed from the checkpoint
    dense_total: int = 0  # every radix tensor's dense bf16 plane: the reference path's transient


def estimate_load_bytes(snap: str, pack_dir: str | None, tie: bool,
                        twin: bool = False, config: dict | None = None) -> LoadBytes:
    """The load budget BEFORE a weight is materialised, from descriptors
    alone: the checkpoint's safetensors headers (dtype x shape per tensor,
    codec.pack._shard_headers — zero weight bytes read) and, for the
    compressed arm, the pack's per-tensor scalars and zip directories
    (codec.pack.iter_pack_descriptors — zero array bytes read).

    Resident is what _stream_checkpoint will attach — every header tensor
    the pack does not carry, minus the tied lm_head the skeleton never
    holds, floats at bf16 width (codec.pack.raw_resident_bytes: its astype
    rule) — plus, per packed tensor, the member bytes the module keeps
    (codec.pack.packed_resident_estimate). Transient is the largest
    tensor held beyond that at any moment: at load, one raw tensor staged
    from its shard at its source width (checkpoint.largest_tensor_bytes'
    rule, over the raw remainder only — a packed tensor's bytes are never
    read); at prefill, one packed Linear's dense bf16 plane (2 x R x C,
    RadixLinear.weight_bf16 — a raw fallback IS its plane, no transient).
    The two never coincide, so the charge is their max: fit.py's ONE
    `tensor_bytes` term. That is the FUSED path's transient. The reference
    path decodes every plane on the CPU while the forward's graph is BUILT
    (weight_bf16 -> mx.array of a numpy decode), so a forward holds all of
    them at once before mlx evaluates the first: `dense_total`, their sum
    (Qwen3-0.6B's 196 planes, 0.82 GiB: a 512-token request on MLX CPU
    peaked 0.90 GiB over resident). `tie` is the config's
    tie_word_embeddings, the key mlx-lm's ModelArgs reads under the same
    default.

    `twin` (the bench's twin path, RadixTwinLinear): a radix tensor is
    resident as its bf16 plane (2 x R x C) and prefill needs no dense
    transient; the transient is instead the decode's, one tensor at a
    time: its streams as read from the pack plus the decoder's chunk
    planes (metal/twin_radix.chunk_transient_bytes). Those resident planes
    are the ones the reference path builds per forward, held once instead
    (RadixTwinLinear's forward and weight_bf16 read self._w and decode
    nothing), so `dense_total` stays 0: the twin is never charged them a
    second time as a transient.

    `config` (the checkpoint's): on the hybrid family the headers' names are
    mapped to the skeleton's (checkpoint_name: the vision tower and the MTP
    head are not the trunk's, so neither is charged here), the pack's
    vision tower is skipped as the loader skips it, and a tensor the loader
    keeps at its stored width (sanitize_hybrid: F32 stays F32) is charged
    at that width; nemotron_h's likewise (sanitize_nemotron), its names
    held against the pack's in the pack's namespace (pack_name)."""
    from ..codec.pack import (_shard_headers, iter_pack_descriptors, packed_resident_estimate,
                              raw_resident_bytes, under)
    from ..check import _dtype_nbytes

    from ..codec.experts import prefill_transient_bytes

    kind = tree_kind(config) if config is not None else DENSE
    skip = _pack_skip(pack_dir) if kind == HYBRID else ()
    packed: dict[str, tuple[dict, dict]] = {}
    records: dict = {}
    moe_transient = 0
    if pack_dir is not None:
        for name, sc, sizes in iter_pack_descriptors(pack_dir):
            if not under(name, skip):
                packed[name] = (sc, sizes)
        with open(os.path.join(pack_dir, "meta.json")) as f:
            block = json.load(f).get("experts")
        records = records_of_block(block, pack_dir)
        # the transient route (experts_mlx): one layer's records decoded whole
        moe_transient = prefill_transient_bytes(block)
    parts = family_parts((config or {}).get("model_type"))
    headers = _shard_headers(snap)
    if not headers:
        raise FileNotFoundError(f"no *.safetensors under {snap}")
    resident = 0
    largest_raw = 0
    n_raw = 0
    for tname, (dtype, shape, _path) in headers.items():
        skel = checkpoint_name(tname, kind)
        if skel is None:
            continue  # not the trunk's (the hybrid family's vision tower, an MTP head)
        pk = pack_name(config, skel) if config is not None else skel
        mod_path, _, attr = pk.rpartition(".")
        if mod_path in packed and attr == "weight":
            continue  # the pack IS this tensor; never read, never resident raw
        if records and source_rows(pk, records, parts) is not None:
            continue  # an expert record IS this tensor (one expert's piece of it)
        if tie and skel == "lm_head.weight":
            continue  # tied: the skeleton has no lm_head to hold it
        resident += (_dtype_nbytes(dtype) * _numel(shape) if kind != DENSE
                     else raw_resident_bytes(dtype, shape))
        n = 1
        for d in shape:
            n *= int(d)
        largest_raw = max(largest_raw, _dtype_nbytes(dtype) * n)
        n_raw += 1
    largest_dense = 0
    dense_total = 0
    for name, (sc, sizes) in packed.items():
        if twin and sc.get("codec") == registry.RADIX:
            from ..metal.twin_radix import chunk_transient_bytes

            R, C = int(sc["R"]), int(sc["C"])
            resident += 2 * R * C
            largest_dense = max(largest_dense, packed_resident_estimate(sc, sizes)
                                + chunk_transient_bytes(R, C, int(sc["block_size"])))
            continue
        resident += packed_resident_estimate(sc, sizes)
        if sc.get("codec") == registry.RADIX:
            largest_dense = max(largest_dense, 2 * int(sc["R"]) * int(sc["C"]))
            dense_total += 2 * int(sc["R"]) * int(sc["C"])
    if not twin:
        # an MoE layer's prefill above the grouped route's switch holds both
        # its records decoded at once (experts_mlx's transient route); the
        # twin's bf16 records are resident already
        largest_dense = max(largest_dense, moe_transient)
    return LoadBytes(resident, max(largest_raw, largest_dense), len(packed), n_raw, dense_total)


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _pack_skip(pack_dir: str | None) -> tuple[str, ...]:
    """The pack subtrees this engine never loads: the vision tower a
    multimodal pack carries (meta.json's vision.tower), for codec.pack.
    iter_pack_dir's `skip`."""
    if pack_dir is None:
        return ()
    try:
        with open(os.path.join(pack_dir, "meta.json")) as f:
            tower = (json.load(f).get("vision") or {}).get("tower")
    except (OSError, ValueError):
        return ()
    return (str(tower),) if tower else ()


def prefill_bytes_per_token(config: dict) -> int:
    """The activations a prefill holds per prompt token beyond resident,
    KV and the one dense plane: 8 x (hidden + intermediate) bytes.

    A Qwen3 layer's live set peaks in its MLP — the residual and its norm
    [T, hidden] and gate and up [T, intermediate], bf16: 4 x (hidden +
    intermediate) B/token (MLX CPU, a 0.6B layer's MLP at 512 tokens: 7.00
    MiB over its input, gate + up + out) — and on Metal a command buffer's
    buffers are held until it completes. An M4 serving Qwen3-4B took 742
    MiB in the first layer of a 7862-token prefill (footprint 7983 -> 8725
    MiB, then the KV's steady climb), 96.6 KiB/token = 7.9 x (2560 + 9728)
    B: this term. A 1976-token prefill there took 382 MiB, 197 MiB over
    it: a constant the term does not carry, which for the 4B sits inside
    the transient (its 0.72 GiB is the embedding staged at load; a dense
    plane is 0.05 GiB) and the headroom. The attention's live set is
    smaller at every dense Qwen3 geometry, and Metal's fused attention
    never builds [heads, T, T] scores; MLX CPU's fallback does (2.1 GiB at
    8k tokens on a 0.6B), which this term does not model — the check runs
    only where there is Metal.

    An MoE layer (num_experts, nemotron_h's n_routed_experts, and
    moe_intermediate_size in the config) peaks in its experts call instead:
    per token its k pairs' gathered rows (k + 1 where a shared expert rides
    in the records: codec/experts._shared_rides' rule on the config), gate_up
    [2I], the fp32 gate [I] for the SiLU, the product [I] and the down rows
    [H] (the transient route's live set, experts_mlx; the grouped route
    holds less), 2 x k x (2H + 5I) B, beside the residual's 8H. A non-gated
    family's pair holds less (up [I], no fp32 gate): the same charge
    covers it."""
    from ..codec.experts import _shared_rides

    t = text_config(config)
    k = t.get("num_experts_per_tok")
    if (t.get("num_experts") or t.get("n_routed_experts")) and t.get("moe_intermediate_size") \
            and isinstance(k, int):
        H, I = int(t["hidden_size"]), int(t["moe_intermediate_size"])
        k += 1 if _shared_rides(config) else 0
        return 8 * H + 2 * k * (2 * H + 5 * I)
    return 8 * (int(t["hidden_size"]) + int(t["intermediate_size"]))


def fit_check(resident: int, kv_per_token: int, ctx: int,
              working_set: int | None, stream=None, transient: int = 0,
              stage: str = "measured", prefill_per_token: int = 0,
              host: int | None = None, slots: int = 1, checkpoints: int = 0) -> None:
    """The unified-memory fit check (module docstring, FIT CHECK), fit.py's
    arithmetic: fits(need, 0, budget, FIT_HEADROOM), need =
    streamed_transient_bytes(resident, KV + prefill, "unified", transient)
    — a Mac is one pool, the one tensor beyond resident is `transient`
    (estimate_load_bytes' term), and KV and the prefill's activations
    (prefill_bytes_per_token) are charged at a ctx-long prompt, the longest
    the server accepts. The budget is the smaller of `working_set`
    (mx.device_info()['max_recommended_working_set_size']) and `host`
    (_host_budget: what macOS would hand this process now; None = unread,
    and the working set alone is the budget). `working_set` None means no
    Metal device to read one from: skipped, and said. `stage` names which
    resident number is being judged in the printed line: "estimate"
    (descriptors, before any weight exists) or "measured" (the loaded
    modules). `slots` is the prefix cache's whole caches (prefix_charge:
    the slots, or 0 for the one per-request cache with it off), each
    charged its KV at the full ctx, and `checkpoints` the most their
    context checkpoints can hold, in bytes; resident already carries each
    cache's recurrent state. Refuses with SystemExit naming both budgets,
    the one that bound, and the largest --ctx that fits; no bypass."""
    from ..fit import fits, streamed_transient_bytes
    from ..suggest import FIT_HEADROOM

    stream = sys.stderr if stream is None else stream
    caches = max(1, slots)
    kv = kv_per_token * ctx * caches
    prefill = prefill_per_token * ctx
    # fit.py's charge for a streamed arm on unified memory: resident + the
    # one tensor beyond it + KV (+ the prefill's activations). A transient
    # of 0 charges nothing beyond resident (a bare accounting call) — not
    # fit.py's shard-sized stand-in, which is for a snapshot not yet on
    # disk; the loaders always have theirs.
    need = (streamed_transient_bytes(resident + checkpoints, kv + prefill, "unified",
                                     tensor_bytes=transient)
            if transient else resident + checkpoints + kv + prefill)
    gib = 1024 ** 3
    kv_s = f"KV {kv / gib:.2f} GiB" + (f" ({slots} prefix slots)" if slots > 1 else "")
    ck_s = f" + checkpoints {checkpoints / gib:.2f} GiB" if checkpoints else ""
    terms = (f"resident {resident / gib:.2f} GiB + transient {transient / gib:.2f} GiB "
             f"+ {kv_s}{ck_s} + prefill {prefill / gib:.2f} GiB at ctx {ctx}")
    if working_set is None:
        print(f"[drinkme] fit check ({stage}): no Metal device to read a working-set "
              f"ceiling from — skipped ({terms})", file=stream, flush=True)
        return
    if host is not None and host < working_set:
        budget, bound = host, "memory macOS has free for this process"
    else:
        budget, bound = working_set, "GPU working set"
    host_s = f"{host / gib:.2f} GiB" if host is not None else "unread"
    line = (f"{terms} = {need / gib:.2f} GiB; budget min(GPU working set "
            f"{working_set / gib:.2f} GiB, host available {host_s}) = {budget / gib:.2f} GiB "
            f"/ {FIT_HEADROOM} headroom = {budget / FIT_HEADROOM / gib:.2f} GiB")
    if not fits(need, 0.0, budget, FIT_HEADROOM):
        per_token = kv_per_token * caches + prefill_per_token
        room = budget / FIT_HEADROOM - (need - per_token * ctx)
        fit_ctx = int(room // per_token) // 1024 * 1024 if per_token and room > 0 else 0
        todo = (f"--ctx {fit_ctx} fits it" if fit_ctx >= 1024
                else "no --ctx fits it: serve a smaller model")
        if slots > DEFAULT_SLOTS:
            todo += f", or fewer --prefix-slots (default {DEFAULT_SLOTS})"
        if checkpoints:
            todo += ", or --ctx-checkpoints 0"
        if bound != "GPU working set":
            todo += ", or close apps to free memory"
        raise exitcodes.LoadRefused(
            f"drinkme: refusing to load ({stage}): does not fit this Mac with the required "
            f"headroom — {line}. The {bound} is the bound: {todo}. There is no flag "
            f"that skips this check.")
    print(f"[drinkme] fit check ({stage}): ok — {line}", file=stream, flush=True)


# parse_vm_stat and the vm_stat read live in fit.py (torch- and mlx-free), where
# packs.hardware_budget's serve picker reads the same number.
from ..fit import host_available_bytes, parse_vm_stat  # noqa: E402,F401

def _host_budget() -> int | None:
    """What this process's mlx memory could grow to on the host now: what
    macOS would hand over (fit.host_available_bytes: parse_vm_stat of
    `vm_stat`, no sudo) plus what mlx already holds (active + cache) — at
    the measured check the loaded weights have left vm_stat's free pages
    and are counted back here. None off macOS, or when vm_stat cannot be
    read or parsed."""
    if sys.platform != "darwin":
        return None
    avail = host_available_bytes()
    if avail is None:
        return None
    return avail + int(mx.get_active_memory()) + int(mx.get_cache_memory())


def _working_set() -> int | None:
    if not mx.metal.is_available():
        return None
    try:
        return int(mx.device_info()["max_recommended_working_set_size"])
    except Exception:  # noqa: BLE001
        return None


def _stream_checkpoint(model, snap: str, packed: set[str], tie: bool,
                       name: str | None = None, records: dict | None = None,
                       parts: dict | None = None) -> tuple[int, set[str]]:
    """Every non-packed tensor of the checkpoint, as bf16, into the module
    tree — one tensor evaluated at a time (mx.load of a safetensors file is
    lazy per tensor, so a packed tensor's bytes are never read). Returns
    (bytes attached, parameter paths attached).

    THE RAW-TRUNK DOOR, on this engine: an FP8 checkpoint (any float8 plane
    in the shard headers — mx.load would hand one over as uint8 and say
    nothing — or an fp8 quantization_config) is refused BY NAME before a
    tensor is read, with the one line (codec/pack.refuse_checkpoint, torch-
    free). `name` is what the line calls it (the repo id), else the path.

    The hybrid family's tree (mlx-lm's qwen3_5 TextModel, _model_kind)
    takes each tensor under its skeleton name (checkpoint_name: the vision
    tower and the MTP head are skipped) and as mlx-lm's sanitize leaves it
    (sanitize_hybrid, at its stored dtype); the attached paths returned are
    the skeleton's. nemotron_h's tree takes the checkpoint's own names (its
    MTP head skipped) as sanitize_nemotron leaves them.

    An MoE tree: on the codec arms `records` (the pack's expert records,
    codec/experts.records_of_block, in the pack's namespace: _pack_ns) and
    `parts` (the family's per-expert table) name the checkpoint tensors a
    record IS — never read. On the
    stock arm (mlx-lm's own block) each layer's per-expert tensors
    `<block>.experts.<e>.<part>.weight` are stacked into its SwitchGLU's
    `<block>.switch_mlp.<part>.weight` [E, rows, cols] once all E have
    arrived, mlx-lm qwen3_moe's sanitize (_StockExperts)."""
    from ..codec.pack import _shard_headers, refuse_checkpoint

    files = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no *.safetensors under {snap}")
    refuse_checkpoint(name or snap, snap)
    kind = _model_kind(model)
    hybrid = kind == HYBRID
    shift = hybrid and shifts_norms(_shard_headers(snap))
    attached: set[str] = set()
    nbytes = 0
    stock_experts = _StockExperts(model) if not records else None
    for fpath in files:
        for cname, arr in mx.load(fpath).items():
            tname = checkpoint_name(cname, kind)
            if tname is None:
                continue  # not the trunk's: the hybrid family's vision tower, an MTP head
            if records and source_rows(_pack_ns(kind, tname), records, parts) is not None:
                continue  # an expert record of the pack IS this tensor; never read its bytes
            if stock_experts is not None and stock_experts.take(tname, arr):
                continue  # one expert's piece of a SwitchGLU weight, stacked when all arrive
            mod_path, _, attr = tname.rpartition(".")
            if mod_path in packed and attr == "weight":
                continue  # the pack IS this tensor; never read its bytes
            if tie and tname == "lm_head.weight":
                continue  # tied: mlx-lm's Model has no lm_head, as_linear reads the embedding
            try:
                mod = _module_at(model, mod_path)
            except (AttributeError, IndexError, KeyError) as e:
                raise ValueError(f"checkpoint tensor {tname} has no module") from e
            if mod_path in packed:  # a bias arriving after the swap
                if attr != "bias":
                    raise ValueError(f"checkpoint tensor {tname} has no home on a packed Linear")
                t = arr.astype(mx.bfloat16)
                _check_bias_shape(tname, t, (mod.R,))
            elif attr in mod and hybrid:
                t = sanitize_hybrid(tname, arr, shift)
            elif attr in mod and kind == NEMOTRON:
                t = sanitize_nemotron(tname, arr)
            elif attr in mod:
                t = arr.astype(mx.bfloat16) if mx.issubdtype(arr.dtype, mx.floating) else arr
            elif attr == "bias" and isinstance(mod, nn.Linear):
                # a bias for a Linear the skeleton built without one
                # (BiasedLinear's docstring): the module becomes the
                # one-rounding kind, keeping whatever weight it holds — the
                # checkpoint's if it already arrived, else the lazy init the
                # weight overwrites when it does (keys arrive sorted: bias first)
                t = arr.astype(mx.bfloat16)
                _check_bias_shape(tname, t, (mod["weight"].shape[0],))
                mod = BiasedLinear(mod["weight"], t)
                _set_at(model, mod_path, mod)
            else:
                raise ValueError(f"checkpoint tensor {tname} has no home on {mod_path}")
            mx.eval(t)
            mod[attr] = t
            attached.add(tname)
            nbytes += int(t.nbytes)
    if stock_experts is not None:
        stacked, n = stock_experts.finish()
        attached |= stacked
        nbytes += n
    return nbytes, attached


def _pack_ns(kind: str, path: str) -> str:
    """pack_name by tree kind (tree_kind, _model_kind): nemotron_h's
    `backbone.` is the pack's `model.`; every other tree's paths are the
    pack's names."""
    if kind == NEMOTRON and path.startswith("backbone."):
        return "model." + path[len("backbone."):]
    return path


class _StockExperts:
    """The stock arm's per-expert checkpoint tensors stacked into mlx-lm's
    SwitchGLU (_stream_checkpoint): mlx-lm qwen3_moe.Model.sanitize's
    stacking, `<block>.experts.<e>.<part>.weight` for e in 0..E-1 ->
    `<block>.switch_mlp.<part>.weight` [E, rows, cols], bf16. A checkpoint
    that stores the fused 3D parameters instead (transformers 5's layout,
    codec/experts.py: `<block>.experts.gate_up_proj` [E, 2I, H], each
    expert's gate rows then its up rows, and `.down_proj` [E, H, I]) is split
    into the same three weights, which mlx-lm's sanitize does not do (mlx-lm
    qwen3_5_moe's does). nemotron_h's SwitchMLP (mlx-lm nemotron_h.Model.
    sanitize): `<block>.experts.<e>.up_proj.weight` -> `<block>.switch_mlp.
    fc1.weight`, down_proj -> fc2, over its n_routed_experts. Inert on a
    tree without a SwitchGLU."""

    _PIECE = r"(?P<block>.+)\.experts\.(?P<e>\d+)\.(?P<part>gate_proj|up_proj|down_proj)\.weight\Z"
    _FUSED = r"(?P<block>.+)\.experts\.(?P<param>gate_up_proj|down_proj)\Z"

    def __init__(self, model):
        import re

        self.model = model
        args = getattr(model, "args", None)
        self.E = int(getattr(args, "num_experts", 0) or getattr(args, "n_routed_experts", 0) or 0)
        # mlx-lm's SwitchMLP (nemotron_h) names its two weights fc1 / fc2
        self.rename = ({"up_proj": "fc1", "down_proj": "fc2"} if _model_kind(model) == NEMOTRON else {})
        self._re = re.compile(self._PIECE)
        self._fused = re.compile(self._FUSED)
        self.pieces: dict[str, dict[int, mx.array]] = {}
        self.attached: set[str] = set()
        self.nbytes = 0

    def _set(self, target: str, w: mx.array) -> None:
        w = w.astype(mx.bfloat16)
        mx.eval(w)
        _module_at(self.model, target)["weight"] = w
        self.attached.add(f"{target}.weight")
        self.nbytes += int(w.nbytes)

    def take(self, tname: str, arr: mx.array) -> bool:
        if not self.E:
            return False
        f = self._fused.match(tname)
        if f is not None:
            sw = f"{f['block']}.switch_mlp"
            try:
                _module_at(self.model, sw)
            except (AttributeError, IndexError, KeyError):
                return False  # not a SwitchGLU here: the caller names it
            if arr.ndim != 3 or int(arr.shape[0]) != self.E:
                raise ValueError(f"checkpoint tensor {tname} is {tuple(arr.shape)}, not [{self.E}, rows, cols]")
            if f["param"] == "gate_up_proj":
                i = int(arr.shape[1]) // 2
                self._set(f"{sw}.gate_proj", arr[:, :i, :])
                self._set(f"{sw}.up_proj", arr[:, i:, :])
            else:
                self._set(f"{sw}.down_proj", arr)
            return True
        m = self._re.match(tname)
        if m is None:
            return False
        target = f"{m['block']}.switch_mlp.{self.rename.get(m['part'], m['part'])}"
        try:
            _module_at(self.model, target)
        except (AttributeError, IndexError, KeyError):
            return False  # not a SwitchGLU here: the caller names it
        buf = self.pieces.setdefault(target, {})
        e = int(m["e"])
        if e >= self.E or e in buf:
            raise ValueError(f"checkpoint tensor {tname}: expert {e} of {self.E}, or twice")
        buf[e] = arr
        if len(buf) == self.E:
            self._set(target, mx.stack([buf[i] for i in range(self.E)]))
            del self.pieces[target]
        return True

    def finish(self) -> tuple[set[str], int]:
        if self.pieces:
            left = {k: sorted(set(range(self.E)) - set(v))[:4] for k, v in self.pieces.items()}
            raise ValueError(f"checkpoint is missing experts of {len(left)} SwitchGLU weights "
                             f"(incomplete checkpoint?): {dict(list(left.items())[:4])}")
        return self.attached, self.nbytes


def _check_bias_shape(tname: str, t: mx.array, want: tuple) -> None:
    if tuple(t.shape) != tuple(want):
        raise ValueError(f"checkpoint tensor {tname} has shape {tuple(t.shape)}, "
                         f"not the {want} its Linear's rows want")


def _refuse_experts(config: dict, records: dict, pack_dir: str) -> None:
    """An MoE pack's lines on this runtime, before the skeleton exists: its
    records' family and layout (experts_mlx.refuse_unsupported), and an MoE
    family's pack that carries no records (packed by a build that did not
    write them: its experts are nowhere in it)."""
    mt = config.get("model_type")
    if records:
        experts_mlx.refuse_unsupported(mt, records)
    elif mt in experts_mlx.MLX_MOE_FAMILIES:
        raise ValueError(f"{pack_dir}: a {mt} pack without expert records (meta.json has no "
                         "`experts` block); re-pack it with this drinkme (`drinkme pack --replace`)")


def _install_experts(model, records: dict, pending: dict, name: str, path: str,
                     config: dict) -> tuple[str, set[str]] | None:
    """Once both records of record `name`'s experts module are in `pending`, swap its
    layer's sparse block for the family's (experts_mlx.FAMILIES): MoEBlockMLX
    (a softmax router; the block's own router Linear kept, and its shared
    expert's gate, or its shared MLP when that does not ride in the records)
    or SigmoidMoEBlockMLX (nemotron_h: its MoEGate, shared MLP and latent
    projections kept) over them. Returns (the block's path, the skeleton
    parameters the records stand in for: its SwitchGLU's, and a riding shared
    expert's Linears), else None."""
    from ..codec.experts import fused_params, top_k

    mt = config["model_type"]
    fam = experts_mlx.FAMILIES[mt]
    module = records[name].module
    pair = [f"{module}.{p}" for p in fused_params(mt)]
    if not all(n in pending for n in pair):
        return None
    blk = mlx_path(config, experts_mlx.block_path(module))
    old = _module_at(model, blk)
    gate = getattr(old, "gate", None)
    want_gate = nn.Linear if fam.router == experts_mlx.SOFTMAX else nn.Module
    if not hasattr(old, "switch_mlp") or not isinstance(gate, want_gate):
        raise ValueError(f"expert records {pair} name {module}, but {blk} is not an MoE block "
                         "in this config")
    k = top_k(text_config(config))
    blk_k = int(getattr(old, "top_k", 0) or getattr(old, "num_experts_per_tok", 0))
    if k != blk_k:
        raise ValueError(f"{blk}: the config routes {k} experts a token, the block {blk_k}")
    rec_a = records[pair[0]]
    ex = experts_mlx.ExpertsMLX(pending.pop(pair[0]), pending.pop(pair[1]), rec_a, records[pair[1]],
                                top_k=k, model_type=mt, path=path, name=module)
    owned = {f"{blk}.{p}" for p in experts_mlx.switch_params(mt)}
    t = text_config(config)
    if fam.router == experts_mlx.SIGMOID:
        latent = None
        if "fc1_latent_proj" in old:
            latent = (old.fc1_latent_proj, old.fc2_latent_proj)
        new = experts_mlx.SigmoidMoEBlockMLX(gate, ex, k, bool(t.get("norm_topk_prob", True)),
                                             float(t.get("routed_scaling_factor") or 1.0),
                                             shared_mlp=old[fam.shared[0]] if fam.shared[0] in old else None,
                                             latent=latent)
    else:
        shared_gate = shared_mlp = None
        if fam.shared is not None and fam.shared[1] in old:
            shared_gate = old[fam.shared[1]]
            if rec_a.shared:
                # the records' last slot IS the shared expert: its Linears
                # are no tensor of the checkpoint's this load reads
                sp = mlx_path(config, rec_a.shared)
                owned |= {f"{sp}.{part}.weight" for part in ("gate_proj", "up_proj", "down_proj")}
            else:
                shared_mlp = old[fam.shared[0]]
        norm = True if fam.always_norm else bool(old.norm_topk_prob)
        new = experts_mlx.MoEBlockMLX(gate, ex, k, norm, fam.shared, shared_gate=shared_gate,
                                      shared_mlp=shared_mlp)
    _set_at(model, blk, new)
    return blk, owned


def experts_modules(model) -> list:
    """The tree's ExpertsMLX modules (the codec arms of an MoE model; [] for
    a dense one or mlx-lm's own stock block)."""
    return [m for _n, m in model.named_modules() if isinstance(m, experts_mlx.ExpertsMLX)]


def experts_prefill_route(model) -> str | None:
    """The route the tree's experts take for 2 <= T below the transient
    switch (the engine string's experts segment on this runtime: GROUPED,
    LONG with the long program, or TRANSIENT with the grouped route off),
    None for a tree without
    ExpertsMLX. Every module of one load answers alike."""
    mods = experts_modules(model)
    if not mods:
        return None
    routes = {m.route(2) for m in mods}
    if len(routes) != 1:
        raise ValueError(f"experts modules disagree on their route at two tokens: {sorted(routes)}")
    return routes.pop()


def _experts_route_line(model) -> str:
    mods = experts_modules(model)
    r = experts_prefill_route(model)
    if r in (route.GROUPED, route.LONG):
        return f"T=1 decode, 2..{mods[0]._switch - 1} {r}, then the transient"
    return "T=1 decode, T>=2 the transient"


def load_compressed_mlx(repo: str, revision: str | None, pack_dir: str,
                        ctx: int | None = None, path: str | None = None,
                        rope_scaling: dict | None = None, snap: str | None = None,
                        prefix_slots: int | None = None,
                        n_ctx_checkpoints: int | None = None) -> MLXEngine:
    """The fit path on the mlx runtime: mlx-lm skeleton + per-tensor
    streaming, bf16 weights of packed Linears never materialised. `snap`
    is the bound snapshot when the caller already resolved it (the bench,
    for every arm — checkpoint.resolve_source); None resolves it here.
    `prefix_slots` / `n_ctx_checkpoints` are --prefix-slots and
    --ctx-checkpoints (None: their env vars, else 1 and 32 — prefix_charge;
    the bench passes 0 slots, so each rep prefills cold)."""
    from ..codec.identity import pack_id_from_meta
    from ..codec.pack import _check_format_version, iter_pack_dir, verify_hashes

    if rope_scaling is not None:
        raise ValueError("--rope-scaling is not implemented on the MLX engine (v0)")
    with open(os.path.join(pack_dir, "meta.json")) as f:
        pack_meta = json.load(f)
    # the format gate first, then the hashes (as the torch loader): a pack of
    # another version or without its hashes is refused before any tensor is read
    _check_format_version(pack_meta, pack_dir)
    # an MoE pack's expert records (codec/experts.py): the block read at its
    # version before any tensor (a later drinkme's is refused by name), and
    # served by serving/experts_mlx.py
    records = records_of_block(pack_meta.get("experts"), pack_dir)
    verify_hashes(pack_dir)  # raises loudly on a mismatched or missing hash
    # ONE snapshot: the one the pack is bound to, or a
    # refusal naming both identities — before the skeleton is built.
    # config, tokenizer, raw tensors and generation defaults all read from it.
    if snap is None:
        snap = checkpoint.resolve_pack_source(repo, revision, pack_meta, pack_dir)
    config = _read_config(snap)
    refuse_unsupported(config)
    _refuse_experts(config, records, pack_dir)
    hybrid = is_hybrid(config)
    window = checkpoint.resolve_ctx(
        int(text_config(config).get("max_position_embeddings", 0) or 0), ctx)
    # THE ESTIMATE, before the skeleton exists and before any tensor is
    # read: descriptors only (module docstring, FIT CHECK 1). A model
    # that cannot fit is refused here, with nothing allocated.
    path = path or default_path()
    est = estimate_load_bytes(snap, pack_dir, ties_embeddings(config),
                              twin=path == TWIN, config=config)
    # the fused path holds one dense plane at a time, the reference path
    # every one at once, and the twin none: its planes are resident, in
    # est.resident, and its transient is one tensor's decode at load
    # (estimate_load_bytes)
    transient = (est.transient if path in ("fused", TWIN)
                 else max(est.transient, est.dense_total))
    # the prefix cache's slots: each one's KV at the full ctx, the hybrid
    # family's recurrent state per slot (whatever the context: state_bytes,
    # 0 for the dense family) with the resident bytes, and the context
    # checkpoints a slot can hold (prefix_charge)
    charge = _fit_prefix(
        prefix_charge(config, window, prefix_slots, n_ctx_checkpoints),
        lambda ch: _fit(est.resident, ch, config, window, transient, "estimate"),
        _ckpts_explicit(n_ctx_checkpoints))
    model, args = build_skeleton(config)
    expected = parameter_paths(model)

    packed: set[str] = set()
    resident = 0
    n_radix = 0
    n_raw = 0
    pending: dict[str, dict] = {}       # an experts module's first record, until its pair arrives
    experts_owned: set[str] = set()     # the skeleton's SwitchGLU parameters the records replace
    n_experts = 0
    t0 = time.perf_counter()
    # a multimodal pack's vision tower is not this engine's (no image input)
    for name, pack in iter_pack_dir(pack_dir, skip=_pack_skip(pack_dir) if hybrid else None):
        if name in records:
            pending[name] = pack
            del pack
            got = _install_experts(model, records, pending, name, path, config)
            if got is not None:
                blk, owned = got
                experts_owned |= owned
                resident += _module_at(model, blk).experts.resident_bytes()
                n_experts += 1
            continue
        where = mlx_path(config, name)
        old = _module_at(model, where)
        if not isinstance(old, nn.Linear):
            raise ValueError(f"pack tensor {name} is not a Linear in this config")
        lin = make_module_mlx(pack, None, path=path, name=name)
        _set_at(model, where, lin)
        packed.add(where)
        if isinstance(lin, (RadixLinear, RadixTwinLinear)):
            n_radix += 1
        elif isinstance(lin, RawLinear):
            n_raw += 1
        resident += lin.resident_bytes()
        del pack

    if pending:
        raise ValueError(f"{pack_dir}: expert records without their pair: {sorted(pending)}")
    nbytes, attached = _stream_checkpoint(model, snap, packed, _ties_args(args),
                                          name=repo, records=records,
                                          parts=family_parts(config.get("model_type")))
    resident += nbytes
    _check_materialized(expected, attached | experts_owned, packed)
    # the tied table coded at load (THE CODED TIED HEAD): the fused path only
    if path == "fused" and _ties_args(args) and coded_head_on(config.get("model_type")):
        raw = int(model.model.embed_tokens.weight.nbytes)
        coded = code_tied_head(model, str(pack_meta.get("profile") or "sip"))
        if coded is not None:
            resident += coded.resident_bytes() - raw
    # THE MEASURED check (FIT CHECK 2): the modules' own accounting,
    # same transient, same ceilings — the truer resident number, second.
    charge = _fit_prefix(charge, lambda ch: _fit(resident, ch, config, window, transient,
                                                 "measured"),
                         _ckpts_explicit(n_ctx_checkpoints))
    # the MTP head (serving/mtp_mlx.py): the pack's packed head when it
    # carries one, on this path; never on the bench's twin path, which
    # times plain decode only
    head = None
    if path != TWIN:
        head = _load_head(model, args, config, snap, pack_dir, path, resident, window, transient,
                          charge)
        if head is not None:
            resident += head.resident_bytes

    tok = checkpoint.tokenizer(snap, None)  # the bound snapshot's, not a re-resolve
    meta = {k: pack_meta.get(k) for k in ("hfRepo", "revision", "meanBpw", "weightedBpw", "profile")}
    meta["revision"] = checkpoint.pack_revision(pack_meta)  # /v1/models' revision
    meta["sourceDtype"] = pack_meta.get("sourceDtype")  # the released precision served
    meta["source"] = pack_meta.get("source")  # the bound snapshot
    meta["packId"] = pack_id_from_meta(pack_meta)  # torch-free
    meta["eos_token_ids"] = _eos_ids(snap, config)
    gd = gen_config.load(None, snap, repo)
    mix = f" ({n_radix} radix, {n_raw} raw)"
    if n_experts:
        mix += f", {n_experts} experts modules ({_experts_route_line(model)})"
    # the twin's decode is paid here, once, outside any timed pass
    once = (f", decoded to bf16 once at load in {time.perf_counter() - t0:.1f}s"
            if path == TWIN else "")
    print(f"[drinkme] device: {device_name()}, mlx {mx.__version__}, "
          f"compute path: {path}, {len(packed)} packed Linears{mix}{once}, "
          f"{resident / 1024**3:.2f} GiB resident", flush=True)
    return MLXEngine(model, tok, model_id=repo, arm="compressed", meta=meta,
                     ctx=window, gen_defaults=gd, path=path, resident_bytes=resident,
                     mtp_head=head, prefix_slots=charge.slots,
                     n_ctx_checkpoints=charge.ckpt_max, config=config)


def load_stock_mlx(repo: str, revision: str | None, ctx: int | None = None,
                   snap: str | None = None, prefix_slots: int | None = None,
                   n_ctx_checkpoints: int | None = None) -> MLXEngine:
    """The control arm: the same MLXEngine over mlx-lm's own bf16 model —
    every tensor streamed from the checkpoint, no packed Linear anywhere.
    What `--stock --runtime mlx` serves and what the bench's stock arm
    times. `snap`: the already-resolved snapshot (the bench's one source
    for every arm); None resolves `repo`@`revision` here. The prefix
    cache's two knobs as load_compressed_mlx's."""
    snap = snap or checkpoint.snapshot_dir(repo, revision)
    config = _read_config(snap)
    refuse_unsupported(config)
    window = checkpoint.resolve_ctx(
        int(text_config(config).get("max_position_embeddings", 0) or 0), ctx)
    # the estimate first, off the headers alone (FIT CHECK 1) ...
    est = estimate_load_bytes(snap, None, ties_embeddings(config), config=config)
    charge = _fit_prefix(
        prefix_charge(config, window, prefix_slots, n_ctx_checkpoints),
        lambda ch: _fit(est.resident, ch, config, window, est.transient, "estimate"),
        _ckpts_explicit(n_ctx_checkpoints))
    model, args = build_skeleton(config)
    expected = parameter_paths(model)
    nbytes, attached = _stream_checkpoint(model, snap, set(), _ties_args(args),
                                          name=repo)
    _check_materialized(expected, attached, set())
    # ... then the measured one on what was attached (FIT CHECK 2)
    charge = _fit_prefix(charge, lambda ch: _fit(nbytes, ch, config, window, est.transient,
                                                 "measured"),
                         _ckpts_explicit(n_ctx_checkpoints))
    # the raw bf16 head (mtp_mlx): --stock has no pack, and so no packed head
    head = _load_head(model, args, config, snap, None, "stock", nbytes, window, est.transient,
                      charge)
    if head is not None:
        nbytes += head.resident_bytes
    tok = checkpoint.tokenizer(snap, None)  # the one snapshot's, not a re-resolve
    gd = gen_config.load(None, snap, repo)
    print(f"[drinkme] device: {device_name()}, mlx {mx.__version__}, stock bf16, "
          f"{nbytes / 1024**3:.2f} GiB resident", flush=True)
    return MLXEngine(model, tok, model_id=repo, arm="stock",
                     meta={"eos_token_ids": _eos_ids(snap, config), "sourceDtype": "bf16"},
                     ctx=window, gen_defaults=gd, path="stock", resident_bytes=nbytes,
                     mtp_head=head, prefix_slots=charge.slots,
                     n_ctx_checkpoints=charge.ckpt_max, config=config)


def _fit(resident: int, charge: PrefixCharge, config: dict, window: int, transient: int,
         stage: str, head_bytes: int = 0, head_kv_per_token: int = 0) -> None:
    """fit_check for a load of `resident` bytes with the prefix cache's
    `charge`: every cache's recurrent state with the resident bytes, its KV
    (and the MTP head's, which a slot keeps too) per token at the window,
    the checkpoints beside them."""
    fit_check(resident + head_bytes + charge.caches * charge.state,
              kv_bytes_per_token(config) + head_kv_per_token, window, _working_set(),
              transient=transient, stage=stage,
              prefill_per_token=prefill_bytes_per_token(config), host=_host_budget(),
              slots=charge.slots, checkpoints=charge.checkpoints)


def _load_head(model, args, config: dict, snap: str, pack_dir: str | None, path: str,
               resident: int, window: int, transient: int, charge: PrefixCharge):
    """The MTP head for this engine, or None (serving/mtp_mlx.head_for_engine):
    only the hybrid family carries one. Its residency guard is this engine's
    own fit check run again with the head's bytes and its KV per token
    added — once per prefix slot, which keeps the head's KV with its own —
    at the same context and ceilings (FIT OUTRANKS SPEED)."""
    if not is_hybrid(config):
        return None
    from . import mtp_mlx

    def fits(head_bytes: int, head_kv_per_token: int):
        try:
            _fit(resident, charge, config, window, transient, "with the MTP head",
                 head_bytes=head_bytes, head_kv_per_token=head_kv_per_token)
        except exitcodes.LoadRefused as e:
            return str(e)
        return None

    return mtp_mlx.head_for_engine(model, args, config, snap, pack_dir,
                                   None if path == "stock" else path, fits)


def _eos_ids(snap: str, config: dict) -> list[int]:
    """The checkpoint's end-of-turn ids beyond the tokenizer's own:
    generation_config.json's (_eos_from_generation_config); a checkpoint
    of the hybrid family without that file (Qwen3.5-9B ships none) falls
    back to its text config's eos_token_id, the id transformers'
    generation config takes from config.json there."""
    ids = _eos_from_generation_config(snap)
    if ids or not is_hybrid(config):
        return ids  # the dense family: the file's, as it always was
    e = text_config(config).get("eos_token_id")
    if isinstance(e, int):
        return [e]
    if isinstance(e, list):
        return [int(x) for x in e]
    return []


def _eos_from_generation_config(snap: str) -> list[int]:
    """The checkpoint's generation_config.json eos ids (Qwen3 lists two:
    <|im_end|> and <|endoftext|>) — HFEngine reads them off
    model.generation_config; there is no such object here, so the file."""
    p = os.path.join(snap, "generation_config.json")
    if not os.path.exists(p):
        return []
    try:
        with open(p) as f:
            e = json.load(f).get("eos_token_id")
    except (OSError, ValueError):
        return []
    if isinstance(e, int):
        return [e]
    if isinstance(e, list):
        return [int(x) for x in e]
    return []


def parameter_paths(model) -> set[str]:
    """Every parameter path in the tree right now — taken BEFORE loading, so
    the check below can name what the load never touched."""
    from mlx.utils import tree_flatten

    return {path for path, arr in tree_flatten(model.parameters())
            if isinstance(arr, mx.array)}


def _check_materialized(expected: set[str], attached: set[str], packed: set[str]) -> None:
    """Every parameter the skeleton was built with must have come from the
    checkpoint or the pack: mlx's lazy init means an unassigned one is still
    the random-init graph, and evaluating it would serve garbage with a 200
    status — engines.load_compressed's leftover-meta refusal, by bookkeeping
    rather than by device, since mlx has no meta device to leave a hole on."""
    owned = set(attached) | {f"{n}.weight" for n in packed}
    left = sorted(expected - owned)
    if left:
        raise ValueError(f"parameters never loaded from the checkpoint "
                         f"(incomplete checkpoint?): {left[:8]}"
                         f"{' ...' if len(left) > 8 else ''}")
