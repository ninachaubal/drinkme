"""CompressedExperts: an MoE layer's experts served off their expert records
(codec/experts.py, docs/pack-format.md#expert-records), in place of
transformers' experts module.

transformers (5.x) calls every family's experts module the same way,
`experts(hidden [T, H], top_k_index [T, k], top_k_weights [T, k]) -> [T, H]`
(the @use_experts_implementation contract: the router and the combine of a
shared expert or a dense branch stay the block's own code). This module
keeps that contract, the decorator's flags and `gate_up_proj` / `down_proj`
(`up_proj` / `down_proj` for a non-gated family's experts: nemotron_h's) as
attributes (the records' runtime dicts, never meta Parameters: the
checkpoint walker, serving/engines.stream_checkpoint, finds the module by
those attributes and skips the pieces the pack supplied). Three routes, by
the input:

  decode   T < prefill_min() tokens on the accelerator (decode, B=1, and
           an MTP verify's 2..8 rows): one radix_ops.gemv_groups launch
           per record over the routed experts' rows only, rows taken from
           top_k_index on the device (no host sync, no row table), pair
           p = t * k + slot in top_k_index's own token-major order:
             gate_up  groups of 2I rows, x shared at T = 1, else one x row
                      per token (xg = k * 2I) -> [P, 2I] in x's dtype
             gate     the experts class's own _apply_gate (act(gate) * up);
                      a non-gated module (has_gate False) has an up
                      record of groups of I rows and act_fn(up) here
                      (transformers' grouped_mm forward's has_gate=False
                      branch, integrations/moe.py)
             down     groups of H rows, x = each pair's own row (xg = H)
             combine  y * top_k_weights, summed over the k slots: the
                      grouped_mm forward's own epilogue (transformers/
                      integrations/moe.py), in its dtypes
           Each GEMV rounds its fp32 accumulator once to x's dtype, where
           F.linear rounds; so the route differs from transformers'
           forward only in the GEMVs' summation order. Six launches a
           layer at any T (T1, bench/moe_expert_microbench.py: two
           row-subset launches are 0.86-0.88 of the wall at B=1; launches
           do not dominate). Per pair at T > 1: a pair's column is the
           T = 1 GEMV's bit for bit, and an expert two tokens share is
           read twice (T1: either structure clears the bar at M = 5; the
           union is R1's).
  prefill  T >= prefill_min() on the accelerator: both records decoded
           whole (radix_ops.decode_weight) to a TRANSIENT bf16 [E, R, C],
           the experts class's original forward (config.
           _experts_implementation's) run over it, the transient dropped:
           the dense arm's rule (swap.CompressedLinear's prefill) per
           layer, so prefill numerics are transformers' own on the source's
           exact bits. The transient is one layer's experts (1.21 GB on
           Qwen3-30B-A3B), charged by the fit check (fit.served_resident_bytes).
  cpu      the records decoded on the CPU once (radix_pack.decode_back_radix),
           cached, and the original forward over them: bit-identical to the
           stock module by construction, as CompressedLinear's CPU route is.
           Materializing them is fine only because this route never
           counts against the fit check.

The records' launch row is keyed by the PER-EXPERT shape [R, C]
(radix_schedule.select), not the record's [E*R, C], which would class as
"head" (T0, T1: on gfx1151 every sip class is the same row, the whole row at
one warp). A raw fallback record, and the bench's twin over bf16 records
(make_experts_twin), run the same launches with RAW=True: the twin of a
radix record at its launch is the compressed route bit for bit
(bench/radix_twin_bitpin.py's row-group arm; tests/test_moe_experts.py).

THE SHARED EXPERT AS SLOT k+1. Where the records carry the sparse block's
shared expert as their last slot (codec/experts.py, THE SHARED EXPERT: the
Qwen3.5 MoE's mlp.shared_expert, weighted by sigmoid(mlp.shared_expert_gate
(x))), install_shared_slot binds the block's forward to shared_slot_forward
and parks a SharedExpertSlot (no parameters) at the shared expert's path.
On the decode route the block runs its router and its [1, H] gate Linear
(transformers' modules), then ONE gate_up and ONE down launch over k + 1
pairs per token: the routed experts' and slot E, the shared expert's,
weighted by sigmoid(gate), summed with the routed pairs in the same
epilogue. Stock adds the shared product to the routed sum after rounding
that sum to bf16; here the k + 1 products are summed once (fp32 accumulate,
one rounding) — a different rounding, never different weights. Against
transformers' block that saves the shared MLP's three GEMVs, its activation
and product, and the gate's product and add: about 6 of a layer's launches
on a host-bound decode. On the prefill and cpu routes the block is
transformers' own forward, its experts module and shared MLP holding views
of the decoded records for that one call (stock_block): bit for bit
stock's, as the routed experts are.
"""

from __future__ import annotations

import contextlib
import os
import types
import warnings

import numpy as np
import torch

from .experts import FUSED_PARAMS, SHARED_PARTS, module_params

# The decorator's attributes (transformers/integrations/moe.py) an experts
# module carries and this one keeps: swap.is_experts_module's flags, and
# _is_expert_parallel, which the transformers forwards read
_FLAGS = ("has_gate", "has_bias", "is_transposed", "is_concatenated")

# The token count at which an experts forward on the accelerator switches
# from the per-pair row-subset GEMVs to decoding both records to a
# transient and running transformers' own forward: MEASURED, never reasoned
# about. bench/moe_experts_threshold.py timed both routes over Qwen3-30B-A3B-
# Instruct-2507's layer 24 off its sip pack on gfx1151 (2026-10-21): the
# GEMVs cost 0.32 ms at T = 1 and ~0.22 ms per further token (their reads
# follow the pairs); the transient route ~11 ms at T = 1 (one layer's
# records decoded, 1.21 GB written) rising to a plateau of 26-29 ms once
# transformers' grouped_mm runs a GEMM per touched expert. With routes
# skewed like the layer's measured coverage the transient route wins from
# T = 128 on (T = 120: 26.0 against 26.2 ms, even); with uniform routes
# from T = 136. At a 4096-token prefill chunk it is 13x faster. Another
# model or box moves it: re-measure. It is the switch of a module that
# does not take the grouped route below (the stock arm's, and any where
# the route is off); a module on the grouped route switches at its
# family's GROUPED_PREFILL_MIN. DRINKME_EXPERTS_PREFILL_MIN overrides both
# for a run (read once, at the first forward); 0 or negative turns the
# transient route off (the GEMVs at every T).
PREFILL_MIN_TOKENS = 128
PREFILL_MIN_ENV = "DRINKME_EXPERTS_PREFILL_MIN"
# None: not read yet; "default": no override; an int: the override (the
# env's value, or an instrument's)
_PREFILL_MIN: int | str | None = None

# THE GROUPED ROUTE. A prefill's T tokens below the transient switch:
# the per-pair route reads an expert's rows once per (token, slot) pair, so
# its cost grows with T * k reads of the records' bytes, where the T tokens
# land on at most E experts. The grouped route (radix_ops.grouped_plan /
# gemv_grouped / experts_grouped) sorts the pairs by expert on the device
# and decodes each expert's rows once per chunk of at most
# radix_ops.GROUPED_MAXM of its pairs, dotting each decoded block with every
# pair of the chunk: no host sync, five or six launches a layer at any T.
# It serves GROUPED_MIN_TOKENS <= T < the family's switch (prefill_min),
# except that a fused module's 2..UNION_CHUNK-token call keeps the union
# route; the codec's modules take it (radix and raw records, and the
# bench's twin of them, RAW=True: the same launches), the stock arm's
# experts do not (their transient route reads no record). Set per module
# by serving/kernel_route.route_kernels (`grouped`), on the targets in
# GROUPED_TARGETS for the families gated there (grouped_wanted), unless
# DRINKME_EXPERTS_GROUPED says otherwise ("0" off, "1" on any accelerator,
# any family). bench/moe_grouped_route.py (one real layer, real
# routes; gfx1151, 2026-10-26) prints its speed against each other route's
# (that route's time over the grouped route's): against the per-pair route
# 0.94x at T = 2 on Nemotron-3.5-Lightning-30B-A3B's layer 27 (slower, so
# the route starts at GROUPED_MIN_TOKENS = 3), 1.06x at 3, 1.67x at 8, 5.2x
# at 128 and 8.9x at 512 (1.95x the transient route there); on
# Qwen3-30B-A3B's layer 24 0.98-1.07x the union route at 2-4, 1.6-1.8x the
# fused per-pair route at 5-8 and 3.0x the transient route at 512.
GROUPED_ENV = "DRINKME_EXPERTS_GROUPED"
# the targets (grouped_target(): a ROCm build's gfx target, a CUDA build's
# sm<major><minor>) the route is on for by default. ACCEPTED
# 2026-10-27 (K1's CUDA gate): sm80, measured on Modal's
# "A100-80GB" (both SKUs it hands out, the 80GB PCIe and the SXM4), for
# qwen3_moe only (GROUPED_TARGET_FAMILIES) and with its own switch
# (GROUPED_TARGET_PREFILL_MIN). The twin bitpin passed at the CUDA launch
# rows, 2634 cases; the MoE parity gate on Qwen3-30B-A3B-Instruct-2507
# with CUDA's other defaults (the fusions off) measured mean KL 1.007x the
# twin floor with the route on at gfx1151's switch and 0.978x at this
# entry's, each arm's twin bitwise at every position.
GROUPED_TARGETS = ("gfx1151", "sm80")
# the families (the experts' config.model_type) the route is on for by
# default on a target with no GROUPED_TARGET_FAMILIES entry (gfx1151's):
# each joins once the MoE parity gate (bench/moe_agreement.py)
# passed with the route on, against its BF16 floors, and the route's twin
# was bitwise the compressed arm at every position (gfx1151, 2026-10-26):
# Nemotron-3.5-Lightning-30B-A3B mean KL 1.10x the twin floor, 1.08x through
# 6-row verifies; Qwen3-30B-A3B-Instruct-2507 1.46x and 1.57x, with the
# fusions on; Qwen3.6-35B-A3B 1.42x, 1.18x through 5-row verifies, with the
# fusions on (the Qwen3.5 MoE family, both spellings; Ornith-1.5-35B-A3B
# shares it and was not gated apart)
GROUPED_FAMILIES = frozenset({"nemotron_h", "qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text"})
# a target whose gate covered other families than GROUPED_FAMILIES: the
# families gated there. sm80: Qwen3-30B-A3B-Instruct-2507 only (accepted 10-27,
# above); nemotron_h and the Qwen3.5 MoE were not run on CUDA
GROUPED_TARGET_FAMILIES: dict[str, frozenset] = {"sm80": frozenset({"qwen3_moe"})}
GROUPED_MIN_TOKENS = 3
# the token count, per family (the experts' config.model_type), from which a
# module on the grouped route takes the transient route: where the two
# cross in whole forwards of the served model over real chat text
# (bench/moe_grouped_switch.py, four sequences, gfx1151, 2026-10-26). A family not measured keeps
# PREFILL_MIN_TOKENS: the grouped route is faster than the per-pair route
# below it on every layer measured.
GROUPED_PREFILL_MIN: dict[str, int] = {
    # NVIDIA-Nemotron-3.5-Lightning-30B-A3B: crossings at 1258-1303 tokens
    # (grouped 0.99x the transient's time at 1280, 1.09x at 1536; 814
    # against 477 prefill tok/s at 512)
    "nemotron_h": 1280,
    # Qwen3-30B-A3B-Instruct-2507: crossings at 2334-2490 tokens (0.90-0.94x
    # at 2048, 1.01-1.05x at 2560; 836-846 against 323-339 tok/s at 512)
    "qwen3_moe": 2400,
    # Qwen3.6-35B-A3B (the served text tree's spelling, and the
    # checkpoint's): crossings at 4853-4867 tokens (0.91x at 4096, 1.03x at
    # 5120; 947-953 against 257-262 tok/s at 512), past serve's 4096-token
    # prefill chunk (serving/prefill.py)
    "qwen3_5_moe_text": 4864,
    "qwen3_5_moe": 4864,
}
# a target whose switch was measured apart: its families' switches, in place
# of GROUPED_PREFILL_MIN there (a family not measured on that target keeps
# PREFILL_MIN_TOKENS, also under DRINKME_EXPERTS_GROUPED=1). sm80
# (accepted 10-27, above): on the A100 the transient route's grouped_mm runs on
# the tensor cores, so the transient forward costs 210-274 ms at 16-256
# tokens on the A100 80GB PCIe and 245-323 ms on the A100-SXM4-80GB, where
# the grouped route grows by ~1.05 ms a token
# (bench/moe_grouped_switch.py, four sequences)
GROUPED_TARGET_PREFILL_MIN: dict[str, dict[str, int]] = {
    "sm80": {
        # Qwen3-30B-A3B-Instruct-2507: crossings at 201-204 tokens on the
        # A100 80GB PCIe and 238-259 on the A100-SXM4-80GB, so 200 is below
        # every one (PCIe: grouped 0.70-0.73x the transient's time at 128,
        # 1.18-1.22x at 256). Served, against the route off: 199 -> 354,
        # 213 -> 546 and 454 -> 697 tok/s at 32, 64 and 128 tokens, the
        # same route from 200
        "qwen3_moe": 200,
    },
}
_SM: str | None = None  # a CUDA build's sm<major><minor>, resolved once (tests reset it)

# THE VERIFY ROUTE. A speculative verify's rows (an MTP or n-gram cycle, the
# MTP head's rebuild of its accepted entries) through a fused CompressedExperts
# (serving/fusion.py's "moe" fusion, so DRINKME_FUSED_MOE switches it with the
# rest of that fusion): the per-pair route reads an expert's rows once per
# (token, slot) pair routed to it, the union route (radix_ops.experts_union)
# once per distinct expert the rows route to, at 2..UNION_CHUNK (4) tokens.
# DRINKME_FUSED_VERIFY=0 keeps the per-pair route at every T with the
# verify's other fused pieces (serving/fusion.verify_fused: an instrument
# setting, the A/B). One token (decode) takes the per-pair route, and five
# or more the grouped route on a module that has it (GROUPED_MIN_TOKENS),
# else the per-pair route:
# bench/moe_verify_routes.py over Ornith-1.5-35B-A3B's recorded verify routes
# (gfx1151, 2026-10-24) had the union at 0.83, 0.79 and 0.74 of the per-pair
# route's time at M = 2, 3, 4 on layer 20 and 0.91, 0.96, 0.97 on layer 3
# (its routes overlap less), and from M = 5, where one pass's scalars spill
# and token groups lose the dedupe across groups, from 0.94 to 1.08.
_UNION: bool | None = None  # an instrument's override (None: serving/fusion.verify_fused)


def union_wanted() -> bool:
    """Whether a fused module's 2..UNION_CHUNK-token call takes the union
    route: serving/fusion.verify_fused() (DRINKME_FUSED_VERIFY), unless an
    instrument set _UNION."""
    if _UNION is not None:
        return _UNION
    from ..serving.fusion import verify_fused

    return verify_fused()


def prefill_min(model_type: str | None = None, grouped: bool = False) -> int:
    """The token count from which an experts call takes the transient
    route: DRINKME_EXPERTS_PREFILL_MIN when set (read once, then cached;
    tests reset _PREFILL_MIN), else, for a module on the grouped route, its
    family's switch on this target (GROUPED_TARGET_PREFILL_MIN's, else
    GROUPED_PREFILL_MIN), else PREFILL_MIN_TOKENS. A malformed value warns
    and keeps the measured defaults."""
    global _PREFILL_MIN
    if _PREFILL_MIN is None:
        raw = os.environ.get(PREFILL_MIN_ENV, "").strip()
        try:
            _PREFILL_MIN = int(raw) if raw else "default"
        except ValueError:
            warnings.warn(f"{PREFILL_MIN_ENV}={raw!r} is not an integer; using the measured "
                          f"default {PREFILL_MIN_TOKENS}")
            _PREFILL_MIN = "default"
    if isinstance(_PREFILL_MIN, int):
        return _PREFILL_MIN
    if grouped:
        table = GROUPED_TARGET_PREFILL_MIN.get(grouped_target(), GROUPED_PREFILL_MIN)
        return table.get(model_type, PREFILL_MIN_TOKENS)
    return PREFILL_MIN_TOKENS


def grouped_target() -> str:
    """The device's target as GROUPED_TARGETS names it: a ROCm build's gfx
    target (radix_schedule._arch, "gfx1151"), a CUDA build's device 0 as
    sm<major><minor> ("sm80": the A100), "" without a device."""
    global _SM
    from .radix_schedule import _arch, _backend_family

    arch = _arch()
    if arch or _backend_family() == "rocm":
        return arch
    if _SM is None:
        _SM = ""
        try:
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                _SM = f"sm{major}{minor}"
        except Exception:  # noqa: BLE001 — no device to read: no target
            _SM = ""
    return _SM


def grouped_wanted(device: str = "cuda", model_type: str | None = None) -> bool:
    """Whether the codec's experts of family `model_type` take the grouped
    route on `device`: never off the accelerator; DRINKME_EXPERTS_GROUPED
    ("0" off, "1" on, any family); else whether the device's target
    (grouped_target) is one of GROUPED_TARGETS and the family one gated
    there (GROUPED_TARGET_FAMILIES, else GROUPED_FAMILIES)."""
    raw = os.environ.get(GROUPED_ENV, "").strip()
    if raw and raw not in ("0", "1"):
        raise ValueError(f"{GROUPED_ENV}={raw!r}: 0 or 1")
    if str(device).startswith("cpu"):
        return False
    if raw:
        return raw == "1"
    target = grouped_target()
    return target in GROUPED_TARGETS and model_type in GROUPED_TARGET_FAMILIES.get(target, GROUPED_FAMILIES)


def _ops():
    from .swap import _bind_radix_ops

    return _bind_radix_ops()


def _kind(p: dict) -> str:
    """The record's runtime kind: "radix" (to_device_radix), "twin" (the raw
    weight read through the twin kernel: the bench's twin, and a raw
    fallback record)."""
    return "radix" if p.get("codec") == "radix" else "twin"


class CompressedExperts(torch.nn.Module):
    """One experts module over its two records (module docstring). Built by
    swap.make_experts (the loader), make_experts_twin (the bench's twin) or
    make_experts_stock (the stock arm, swap.install_stock_experts);
    `module` is the tree's own experts module, kept unregistered (not a
    child: its emptied parameters are nobody's to walk) for its original
    forward and _apply_gate. `records` {fused parameter: runtime dict}, each
    [E*R, C] with its launch at the per-expert shape; `codecs` {fused
    parameter: the pack tensor's codec, "radix" | "raw" | "twin", or "stock"
    for the stock arm's own parameters (make_experts_stock)}.

    The fused parameters are the module's layout's (codec/experts.
    module_params, `params`): gate_up_proj [S*2I, H] and down_proj [S*H, I],
    or for a non-gated module (has_gate False: nemotron_h) up_proj [S*I, H]
    and down_proj. R_gu names the first record's rows per expert either way;
    the decode route applies act_fn to a non-gated module's up rows where it
    applies _apply_gate to a gated one's."""

    def __init__(self, module, records: dict, codecs: dict, shared=None, shared_path: str | None = None):
        super().__init__()
        for k in _FLAGS:
            setattr(self, k, getattr(module, k))
        self._is_expert_parallel = bool(getattr(module, "_is_expert_parallel", False))
        self.config = module.config
        self.act_fn = module.act_fn
        self.experts_class = type(module).__name__
        self.params = module_params(module)
        gu, dn = records[self.params[0]], records["down_proj"]
        E = experts_count(module)
        self.num_experts = E
        # the shared expert, when the records carry it as their last slot
        # (module docstring): 1 slot more than the routed experts
        self.shared = 1 if shared is not None else 0
        self.shared_path = shared_path if shared is not None else None
        self.slots = E + self.shared
        self.R_gu, self.H = int(gu["R"]) // self.slots, int(gu["C"])
        self.R_dn, self.I = int(dn["R"]) // self.slots, int(dn["C"])
        gates = 2 if self.has_gate else 1
        if (self.R_gu * self.slots, self.R_dn * self.slots) != (int(gu["R"]), int(dn["R"])) \
                or (self.R_gu, self.R_dn) != (gates * self.I, self.H):
            first = "gate_up" if self.has_gate else "up"
            raise ValueError(f"{self.experts_class}: records {first} [{gu['R']}, {gu['C']}] and down "
                             f"[{dn['R']}, {dn['C']}] are not [S*{gates if gates > 1 else ''}I, H] and "
                             f"[S*H, I] for S={self.slots} slots "
                             f"({E} experts{' and the shared one' if self.shared else ''})")
        # the walker's contract: the parameters' names, holding no Parameter
        setattr(self, self.params[0], gu)
        self.down_proj = dn
        self.tensor_codecs = dict(codecs)
        for p in self.params:
            module._parameters[p] = None
        object.__setattr__(self, "_stock", module)
        # the shared expert's MLP (transformers' module, unregistered like
        # _stock): its Linears hold no weight but views of the decoded
        # records' last slot, for one prefill or cpu call (stock_block)
        if shared is not None:
            for parts in SHARED_PARTS.values():
                for part in parts:
                    getattr(shared, part)._parameters["weight"] = None
        object.__setattr__(self, "_shared_mlp", shared)
        self._w_cpu = None

    # -- the record bodies --

    def records(self) -> dict:
        return {p: getattr(self, p) for p in self.params}

    def _shape(self, param: str) -> tuple[int, int, int]:
        """The record as [slots, R, C]: the routed experts, then the shared one."""
        return (self.slots, self.R_gu, self.H) if param == self.params[0] else \
            (self.slots, self.R_dn, self.I)

    def _dense(self, param: str) -> torch.Tensor:
        """The record as bf16 [E, R, C] on its device: decoded TRANSIENT for a
        radix record (radix_ops.decode_weight), the resident weight itself
        for a twin or raw one."""
        p = getattr(self, param)
        w = _ops().decode_weight(p) if _kind(p) == "radix" else p["weight"]
        return w.view(self._shape(param))

    def _cpu(self, param: str) -> torch.Tensor:
        p = getattr(self, param)
        if _kind(p) == "radix":
            from .radix_pack import decode_back_radix

            U = decode_back_radix(p)
            w = torch.from_numpy(np.ascontiguousarray(U).view(np.int16)).view(torch.bfloat16)
        else:
            w = p["weight"].cpu()
        return w.view(self._shape(param))

    # -- routing --

    def _route(self, hidden_states) -> str:
        """"cpu" | "decode" | "prefill" by device and token count (a host
        int: the shape, never a device value); the decode side picks its
        own kernels by T (_decode)."""
        if hidden_states.device.type == "cpu":
            return "cpu"
        m = self.switch()
        return "prefill" if 0 < m <= int(hidden_states.shape[0]) else "decode"

    def switch(self) -> int:
        """The token count from which this module takes the transient route
        (prefill_min, by its family and whether it is on the grouped route)."""
        return prefill_min(getattr(getattr(self, "config", None), "model_type", None), self.grouped)

    # serving/kernel_route.route_kernels sets it on the codec's modules where
    # grouped_wanted(): GROUPED_MIN_TOKENS <= T below the switch take the
    # grouped route (_decode_grouped); False is the per-pair route below 128
    grouped = False

    def stock(self) -> bool:
        """The stock arm's module (make_experts_stock): its records are its
        own bf16 parameters, never a codec tensor's."""
        return "stock" in self.tensor_codecs.values()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self._forward(hidden_states, top_k_index, top_k_weights, self._route(hidden_states))

    def _weights(self, route: str) -> dict:
        """{param: bf16 [slots, R, C]} for the prefill route (decoded
        transient, never cached) or the cpu route (decoded once, cached)."""
        if route == "cpu":
            if self._w_cpu is None:
                self._w_cpu = {p: self._cpu(p) for p in self.params}
            return self._w_cpu
        return {p: self._dense(p) for p in self.params}

    def _forward(self, hidden_states, top_k_index, top_k_weights, route: str):
        if route in ("cpu", "prefill"):
            w = self._weights(route)
            try:
                return self._stock_forward(w, hidden_states, top_k_index, top_k_weights)
            finally:
                del w  # prefill: NO caching, one layer's transient at a time
        if route != "decode":
            raise ValueError(f"CompressedExperts: no route {route!r}")
        return self._decode(hidden_states, top_k_index, top_k_weights)

    def forward_with_shared(self, hidden_states, top_k_index, top_k_weights, shared_gate):
        """The decode route with the shared expert as slot k+1 (module
        docstring): `shared_gate` [T, 1] is the block's gate Linear's output,
        sigmoid of which weights slot E. The block's whole sparse output."""
        if not self.shared:
            raise ValueError(f"{self.experts_class}: its records carry no shared expert")
        return self._decode(hidden_states, top_k_index, top_k_weights, shared_gate)

    def _stock_forward(self, weights: dict, hidden_states, top_k_index, top_k_weights):
        """The experts class's original forward (its decorator dispatches on
        config._experts_implementation) over the routed experts of `weights`
        {param: bf16 [slots, R, C]}, attached for this call only."""
        with self._attached(weights):
            return self._stock(hidden_states, top_k_index, top_k_weights)

    @contextlib.contextmanager
    def _attached(self, weights: dict):
        """transformers' experts module (and the shared expert's MLP, when
        the records carry it) holding views of `weights` {param: bf16
        [slots, R, C]} for the block's one call: the routed experts [:E],
        the shared expert's gate_proj / up_proj / down_proj off slot E."""
        stock, mlp, E = self._stock, self._shared_mlp, self.num_experts
        try:
            for p, w in weights.items():
                stock._parameters[p] = torch.nn.Parameter(w[:E], requires_grad=False)
            if mlp is not None:
                gu, dn = weights["gate_up_proj"][E], weights["down_proj"][E]
                for part, w in (("gate_proj", gu[: self.I]), ("up_proj", gu[self.I:]), ("down_proj", dn)):
                    getattr(mlp, part)._parameters["weight"] = torch.nn.Parameter(w, requires_grad=False)
            yield stock
        finally:
            for p in weights:
                stock._parameters[p] = None
            if mlp is not None:
                for part in ("gate_proj", "up_proj", "down_proj"):
                    getattr(mlp, part)._parameters["weight"] = None

    @contextlib.contextmanager
    def stock_block(self, block, route: str):
        """The sparse block as transformers built it, for one call of its
        own forward on the prefill or cpu route: its `experts` the original
        module and its shared expert the original MLP, both over views of
        the decoded records (_attached), put back after."""
        attr = self.shared_path.rpartition(".")[2]
        experts_attr = next(n for n, m in block.named_children() if m is self)
        slot = block._modules[attr]
        w = self._weights(route)
        try:
            with self._attached(w) as stock:
                block._modules[experts_attr], block._modules[attr] = stock, self._shared_mlp
                yield block
        finally:
            block._modules[experts_attr], block._modules[attr] = self, slot
            del w

    def _decode(self, hidden_states, top_k_index, top_k_weights, shared_gate=None):
        T, k = int(top_k_index.shape[0]), int(top_k_index.shape[1])
        if T == 0:
            return torch.zeros_like(hidden_states)
        ops = _ops()
        union = self.fused and 1 < T <= ops.UNION_CHUNK and union_wanted()
        if self.grouped and T >= GROUPED_MIN_TOKENS and not union:
            return self._decode_grouped(hidden_states, top_k_index, top_k_weights, shared_gate)
        x = hidden_states.contiguous()
        if self.fused:
            if union:
                return self._decode_union(x, top_k_index, top_k_weights, shared_gate).to(hidden_states.dtype)
            return self._decode_fused(x, top_k_index, top_k_weights, shared_gate).to(hidden_states.dtype)
        if shared_gate is not None:
            # slot k+1: the record's last expert, weighted by the block's
            # sigmoid(gate(x)) in the routing weights' dtype (stock's:
            # sigmoid over the gate Linear's bf16 output)
            top_k_index = torch.nn.functional.pad(top_k_index, (0, 1), value=self.num_experts)
            top_k_weights = torch.cat([top_k_weights,
                                       torch.sigmoid(shared_gate.reshape(T, 1)).to(top_k_weights.dtype)], 1)
            k += 1
        ids = top_k_index.reshape(-1)
        if not ids.is_contiguous():
            ids = ids.contiguous()
        P = T * k
        gu = ops.gemv_groups(getattr(self, self.params[0]), x, ids, self.R_gu, 0 if T == 1 else k * self.R_gu,
                             x.dtype)
        # gated: the class's _apply_gate over [gate | up]; non-gated:
        # act_fn over up, transformers' has_gate=False branch
        h = (self._stock._apply_gate if self.has_gate else self.act_fn)(gu.view(P, self.R_gu))
        y = ops.gemv_groups(self.down_proj, h, ids, self.H, self.H, x.dtype)
        # transformers' grouped_mm epilogue: the routing weight in the
        # projections' dtype, then the k slots summed (fp32 accumulate)
        out = (y.view(P, self.H) * top_k_weights.reshape(P, 1)).view(T, k, self.H).sum(dim=1)
        return out.to(hidden_states.dtype)

    # serving/fusion.py's "moe" fusion sets it on a module fusable() allows:
    # the decode route in two launches (_decode_fused); False is the route
    # above, unchanged
    fused = False

    def fusable(self) -> bool:
        """The decode route's gate and combine fit the fused experts kernels
        (radix_ops.experts_gate_up / experts_down): transformers' default
        gate (act(gate) * up over the concatenated [gate | up] rows) with a
        SiLU, no bias, rows in [R, C] order, both records at a one-program-
        per-row launch."""
        from transformers.integrations import moe as tmoe

        gate = getattr(type(self._stock), "_apply_gate", None)
        return (self.has_gate and self.is_concatenated and not self.is_transposed and not self.has_bias
                and gate is getattr(tmoe, "_default_apply_gate", None)
                and type(self.act_fn).__name__ in ("SiLUActivation", "SiLU")
                and all(_ops().experts_fusable(p) for p in self.records().values()))

    def _decode_fused(self, x, top_k_index, top_k_weights, shared_gate=None):
        """The decode route in two launches: gate_up with act(gate) * up in
        its store, then down with the slots' weighted sum in its store
        (radix_ops.experts_gate_up / experts_down), the shared expert as
        slot k + 1 read off the records' last slot and weighted by
        sigmoid(shared_gate) inside the second. The unfused route's
        roundings, step for step; only the row sums' order may differ."""
        ops = _ops()
        k = int(top_k_index.shape[1])
        ids = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
        w = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()
        shared = shared_gate is not None
        h = ops.experts_gate_up(self.gate_up_proj, x, ids, k, self.I, self.num_experts, shared, x.dtype)
        sg = shared_gate.reshape(-1).contiguous() if shared else None
        return ops.experts_down(self.down_proj, h, ids, w, sg, k, self.H, self.num_experts, x.dtype)

    def _decode_union(self, x, top_k_index, top_k_weights, shared_gate=None):
        """The verify route (THE VERIFY ROUTE above): the T tokens' distinct
        experts read once each, every token's dot products off the one
        decode (radix_ops.experts_union), the fused route's roundings."""
        ops = _ops()
        ids = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
        w = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()
        sg = shared_gate.reshape(-1).contiguous() if shared_gate is not None else None
        return ops.experts_union(self.gate_up_proj, self.down_proj, x, ids, w, sg, int(ids.shape[1]),
                                 self.I, self.H, self.num_experts, x.dtype)

    def _decode_grouped(self, hidden_states, top_k_index, top_k_weights, shared_gate=None, maxm=None, warps=None,
                        two=None):
        """The grouped route (THE GROUPED ROUTE above): the pairs sorted by
        expert on the device, each expert's rows decoded once per chunk of
        at most maxm (radix_ops.GROUPED_MAXM) of its pairs. A fused module
        (serving/fusion.py's "moe") takes radix_ops.experts_grouped, the
        fused per-pair route's roundings; any other the per-pair route's
        gate and combine around two grouped GEMVs. `maxm` / `warps` are an
        instrument's knobs."""
        ops = _ops()
        T, k = int(top_k_index.shape[0]), int(top_k_index.shape[1])
        if T == 0:
            return torch.zeros_like(hidden_states)
        x = hidden_states.contiguous()
        ids = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
        if self.fused:
            w = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()
            sg = shared_gate.reshape(-1).contiguous() if shared_gate is not None else None
            return ops.experts_grouped(self.gate_up_proj, self.down_proj, x, ids, w, sg, k, self.I, self.H,
                                       self.num_experts, x.dtype, maxm, warps, two).to(hidden_states.dtype)
        if shared_gate is not None:
            ids = torch.nn.functional.pad(ids, (0, 1), value=self.num_experts)
            top_k_weights = torch.cat([top_k_weights,
                                       torch.sigmoid(shared_gate.reshape(T, 1)).to(top_k_weights.dtype)], 1)
            k += 1
        P = T * k
        plan = ops.grouped_plan(ids, self.slots, maxm)
        # gate_up's rows in sorted order (each chunk's pairs contiguous for
        # down), down's in pair order for the combine
        gu = ops.gemv_grouped(getattr(self, self.params[0]), x, plan, self.R_gu, k, False, True, False, x.dtype,
                              warps, two)
        h = (self._stock._apply_gate if self.has_gate else self.act_fn)(gu)
        y = ops.gemv_grouped(self.down_proj, h, plan, self.H, 1, True, False, False, x.dtype, warps, two)
        out = (y * top_k_weights.reshape(P, 1)).view(T, k, self.H).sum(dim=1)
        return out.to(hidden_states.dtype)

    def extra_repr(self) -> str:
        first = self.params[0]
        return (f"{self.experts_class}, E={self.num_experts}"
                f"{f' + the shared expert ({self.shared_path})' if self.shared else ''}, "
                f"{first.removesuffix('_proj')} [{self.R_gu}, {self.H}] {self.tensor_codecs.get(first)}, "
                f"down [{self.R_dn}, {self.I}] {self.tensor_codecs.get('down_proj')}")


class SharedExpertSlot(torch.nn.Module):
    """What a sparse block holds at its shared expert's path once the shared
    expert rides in its experts' records (install_shared_slot): no
    parameters (the records hold its weights) and a forward that refuses —
    the block's own forward is shared_slot_forward, which never calls it."""

    def __init__(self, experts_path: str):
        super().__init__()
        self.experts_path = experts_path

    def forward(self, *_a, **_k):
        raise RuntimeError(f"the shared expert is served as slot k+1 of {self.experts_path} "
                           "(codec/swap_experts.shared_slot_forward); it has no forward of its own")

    def extra_repr(self) -> str:
        return f"served as slot k+1 of {self.experts_path}"


def shared_slot_forward(self, hidden_states):
    """A sparse block's forward with its shared expert in its experts'
    records (bound by install_shared_slot; `self` is the block): on the
    decode route the router and the gate Linear, then the k+1 slots in one
    pair of launches (CompressedExperts.forward_with_shared); on the
    prefill and cpu routes transformers' own block forward over the decoded
    records (CompressedExperts.stock_block). transformers 5.19
    Qwen3_5MoeSparseMoeBlock.forward's contract: [B, S, H] -> [B, S, H]."""
    from .experts import family_shared

    experts = self.experts
    B, S, H = hidden_states.shape
    x = hidden_states.view(-1, H)
    route = experts._route(x)
    if route == "decode":
        _, routing_weights, selected_experts = self.gate(x)
        gate_attr = family_shared(getattr(experts.config, "model_type", None))[1]
        g = getattr(self, gate_attr)(x)
        return experts.forward_with_shared(x, selected_experts, routing_weights, g).reshape(B, S, H)
    with experts.stock_block(self, route) as block:
        return type(block).forward(block, hidden_states)


def install_shared_slot(block, experts: CompressedExperts) -> None:
    """Bind shared_slot_forward onto the sparse `block` whose `experts` (a
    CompressedExperts installed at its experts path) carry its shared
    expert, and park a SharedExpertSlot at the shared expert's path. Undone
    by putting the shared MLP back at its path and dropping the instance's
    `forward` (bench/moe_agreement.py's StockTree.restore)."""
    if not experts.shared:
        raise ValueError(f"{experts.experts_class}: its records carry no shared expert")
    attr = experts.shared_path.rpartition(".")[2]
    if block._modules.get(attr) is None:
        raise ValueError(f"the block holds no shared expert {attr!r} for {experts.experts_class}")
    experts_path = next(n for n, m in block.named_children() if m is experts)
    block._modules[attr] = SharedExpertSlot(experts.shared_path.rpartition(".")[0] + "." + experts_path)
    block.forward = types.MethodType(shared_slot_forward, block)


def shared_rows(mlp) -> dict:
    """The shared expert's bf16 weights as its record slot would hold them:
    {param: [1, R, C]} — gate_proj then up_proj for gate_up_proj, down_proj
    for down_proj (codec/experts.SHARED_PARTS)."""
    return {p: torch.cat([getattr(mlp, part).weight.detach() for part in parts], 0).unsqueeze(0)
            for p, parts in SHARED_PARTS.items()}


def experts_count(module) -> int:
    """E off the experts module: its fused parameter's leading dim while it
    has one (the skeleton's meta Parameter), else num_experts."""
    w = module._parameters.get(module_params(module)[0])
    return int(w.shape[0]) if w is not None else int(module.num_experts)


def per_expert_launch(p: dict, E: int, twin: bool = False) -> dict:
    """The record's launch row at its per-expert shape [R/E, C]
    (radix_schedule.select; select_twin_expert for a raw-read record: the
    box's expert twin row for a measured shape, else the twin's class row)
    in place of the [E*R, C] record's."""
    from .radix_schedule import select, select_twin_expert

    R, C = int(p["R"]) // int(E), int(p["C"])
    B, widths = int(p["block_size"]), tuple(int(w) for w in p["widths"])
    return (select_twin_expert if twin else select)(R, C, B, widths).as_dict()


def raw_record(p: dict, E: int) -> dict:
    """A raw fallback record's runtime dict (swap.to_device_raw: the bf16
    weight) as the twin kernel reads it: the twin's launch row at the
    per-expert shape, sip's widths (RAW=True reads none of the decoder's
    constants), as swap.raw_gemv_dict gives a raw Linear."""
    from .radix_pack import RADIX_BLOCK

    q = {**p, "widths": (3, 8), "block_size": RADIX_BLOCK, "codec": "twin",
         "NBK": int(p["R"]) * ((int(p["C"]) + RADIX_BLOCK - 1) // RADIX_BLOCK)}
    q["rx_launch"] = per_expert_launch(q, E, twin=True)
    return q


def make_experts_twin(module, weights: dict, widths, launches: dict | None = None,
                      device: str = "cuda", shared=None, shared_path: str | None = None) -> CompressedExperts:
    """The bench's order-matched twin of a CompressedExperts: `weights`
    {fused parameter (the module's layout's, codec/experts.module_params):
    bf16 [S, R, C]} resident raw (swap.to_device_twin of
    [S*R, C]) through the same routes and launches with RAW=True; S is the
    routed experts, and one more when `shared` (the block's shared MLP, at
    `shared_path`) rides as the last slot (shared_rows gives its slot).
    `launches` {param: rx_launch} sets each record's launch (the compressed
    module's, for a bitwise twin); None takes the twin's own row at the
    per-expert shape (radix_schedule.select_twin)."""
    return _raw_experts(module, weights, widths, launches, device, "twin", shared, shared_path)


def _raw_experts(module, weights: dict, widths, launches, device: str, codec: str,
                 shared=None, shared_path: str | None = None) -> CompressedExperts:
    from .swap import to_device_twin

    slots = experts_count(module) + (1 if shared is not None else 0)
    params = module_params(module)
    records = {}
    for param in params:
        w = weights[param]
        if int(w.shape[0]) != slots:
            raise ValueError(f"{param}: {int(w.shape[0])} experts' weights for {slots} slots")
        tw = to_device_twin(w.reshape(-1, w.shape[-1]), widths, device)
        tw["rx_launch"] = dict(launches[param]) if launches else per_expert_launch(tw, slots, twin=True)
        records[param] = tw
    return CompressedExperts(module, records, {p: codec for p in params}, shared=shared,
                             shared_path=shared_path)


def make_experts_stock(module, device: str = "cuda", shared=None,
                       shared_path: str | None = None, weights: dict | None = None) -> CompressedExperts:
    """The stock arm's experts under swap.STOCK_EXPERTS "gemv": a bf16 experts
    module's OWN parameters (views, no copy; its layout's, gated or not)
    read through the twin's
    row-group GEMV at the box's expert twin rows, as make_experts_twin's
    twin does, and transformers' forward over the same parameters on the
    prefill and CPU routes. Its codecs say "stock": the module is the stock
    arm's, not a codec tensor's twin (arms.decode_read_bytes counts it as
    raw bf16).

    With `shared` (the block's shared MLP, swap.shared_expert_of, at
    `shared_path`) the shared expert runs as slot k+1, as the twin's does:
    the routed parameters and its three weights are copied once into one
    [E+1, R, C] record per parameter (the row-group GEMV reads one
    contiguous record), the module's and the MLP's own weights released, and
    the caller binds the block's forward (install_shared_slot). `weights`
    {param: [E+1, R, C]} hands over records a caller laid out already
    (bench/moe_agreement.py's stock tree, whose parameters are views of
    them), copied no further."""
    if weights is not None:
        return _raw_experts(module, weights, (3, 8), None, device, "stock", shared, shared_path)
    weights = {p: module._parameters[p].detach() for p in module_params(module)}
    if shared is not None:
        rows = shared_rows(shared)
        weights = {p: torch.cat([weights[p], rows[p]], 0) for p in FUSED_PARAMS}
        del rows
    return _raw_experts(module, weights, (3, 8), None, device, "stock", shared, shared_path)


# radix_ops.DECODER_* -> the boot line's name for it
_DECODER_NAMES = {2: "scheduled decoder", 3: "lean sip decoder", 4: "lean gulp decoder",
                  5: "lean gulp decoder (cuda)"}


def boot_route(m, device: str) -> tuple[bool, int]:
    """(whether CompressedExperts `m` takes the grouped route on `device`,
    its transient switch), as the boot line prints them: m.switch() once
    the route is set on it. The line prints while the tree is built, before
    route_kernels sets the route, so it takes
    kernel_route._install_grouped_experts' decision ahead of time:
    grouped_wanted for the family, never for the stock arm's modules. A
    malformed DRINKME_EXPERTS_GROUPED counts as off here; route_kernels
    refuses it by name."""
    family = getattr(getattr(m, "config", None), "model_type", None)
    grouped = bool(m.grouped)
    if not grouped and not m.stock():
        try:
            grouped = grouped_wanted(device, family)
        except ValueError:
            grouped = False
    return grouped, prefill_min(family, grouped)


def describe_routes(model, device: str) -> list[str]:
    """The experts' boot-log lines (`drinkme serve` prints them beside the
    pack line), one per family of CompressedExperts in the tree — the
    experts class and its records' shapes, kinds, decoders and launch rows
    — naming each route and the token count between decode and prefill,
    so a served number is attributable from the log alone. [] for a tree
    with none."""
    groups: dict = {}
    for m in model.modules():
        if not isinstance(m, CompressedExperts):
            continue
        parts = []
        for param in m.params:
            p = getattr(m, param)
            R, C = (m.R_gu, m.H) if param == m.params[0] else (m.R_dn, m.I)
            what = m.tensor_codecs.get(param) or _kind(p)
            if str(device).startswith("cuda"):
                from .radix_schedule import Launch

                dec = "raw read" if _kind(p) == "twin" else _DECODER_NAMES.get(_ops()._args(p)[-1], "?")
                launch = Launch(**p["rx_launch"]).describe().split(" mc ")[0]
                parts.append(f"{param.removesuffix('_proj')} {R}x{C} {what} ({dec}, {launch})")
            else:
                parts.append(f"{param.removesuffix('_proj')} {R}x{C} {what}")
        key = (m.experts_class, m.num_experts, m.shared, tuple(parts))
        groups[key] = groups.get(key, 0) + 1
    lines = []
    for (cls, E, shared, parts), n in groups.items():
        slot = ("; the shared expert as slot k+1, its last record slot, weighted by sigmoid of the "
                "block's gate" if shared else "")
        head = f"[drinkme] experts: {n} x CompressedExperts over {cls} (E {E}; {', '.join(parts)}{slot})"
        if not str(device).startswith("cuda"):
            lines.append(f"{head}: cpu — the records decoded once, transformers' own forward")
            continue
        impl = getattr(next(m for m in model.modules() if isinstance(m, CompressedExperts)).config,
                       "_experts_implementation", None)
        m = next(m for m in model.modules() if isinstance(m, CompressedExperts) and m.experts_class == cls)
        grouped, m0 = boot_route(m, device)
        gb = 2 * (m.slots * (m.R_gu * m.H + m.R_dn * m.I))
        act = ("" if m.has_gate else f", {type(m.act_fn).__name__} between the two (non-gated, "
               "transformers' has_gate=False branch)")
        if m0 > 0:
            also = (f", the grouped route from T={GROUPED_MIN_TOKENS} (its own `experts prefill` line)"
                    if grouped and m0 > GROUPED_MIN_TOKENS else "")
            lines.append(f"{head}: decode T<{m0} per-pair row-subset GEMV (radix_ops.gemv_groups, rows "
                         f"from top_k_index on the device{act}){also}; prefill T>={m0} both records "
                         f"decoded to a transient bf16 ({gb / 1e9:.2f} GB a layer) + transformers' {impl} "
                         f"forward; {PREFILL_MIN_ENV} sets the switch")
        else:
            lines.append(f"{head}: per-pair row-subset GEMV at every T ({PREFILL_MIN_ENV}={m0}: no "
                         f"transient route{act})")
    return lines
