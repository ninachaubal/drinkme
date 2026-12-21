"""MoE on the mlx runtime: an MoE family's sparse block served off the pack's
expert records (codec/experts.py, docs/pack-format.md#expert-records) with
metal/experts_radix.py's kernels, in place of mlx-lm's own block: qwen3_moe's
Qwen3MoeSparseMoeBlock (its `gate` Linear and its SwitchGLU `switch_mlp`),
the Qwen3.5 MoE's Qwen3NextSparseMoeBlock (the same, plus a shared expert
and its sigmoid gate) and nemotron_h's NemotronHMoE (a sigmoid router with a
correction bias, non-gated relu2 experts in a SwitchMLP, a separate shared
MLP). FAMILIES says what each family's block is.

serving/engine_mlx.load_compressed_mlx builds mlx-lm's qwen3_moe skeleton and,
for each experts module meta.json's `experts` block names, swaps the layer's
sparse block for MoEBlockMLX: the block's own `gate` Linear (the router's
bare [E, H] weight, streamed raw from the checkpoint as on the torch
runtime, never packed) and an ExpertsMLX over the module's two records,
gate_up_proj [E * 2I, H] ([gate; up] per expert) and down_proj [E * H, I].
The stock arm (load_stock_mlx) keeps mlx-lm's block, its weights stacked
from the per-expert checkpoint tensors as mlx-lm's own sanitize stacks them:
the Mac community's arithmetic, untouched.

THE ROUTER (every codec arm, metal/router.py): logits from mx.matmul over
the raw weight (bf16, one rounding), then ONE launch: fp32 softmax, the k
largest descending with the lower expert id first at an exact tie,
renormalised in fp32 (norm_topk_prob; the Qwen3.5 MoE always, as
transformers' Qwen3_5MoeTopKRouter), rounded to bf16. That is
serving/moe_router.py's stable_topk_forward, the torch arms' selection; it is
not mlx-lm's (argpartition's unordered top-k, a bf16 renormalisation and a
bf16 sum over the slots), so stock and the codec arms can part at a
near-tie: the semantic gate's business (bench/moe_agreement_mlx.py), never a
bit-exact claim. nemotron_h's (router.sigmoid_topk): fp32 logits over fp32
copies of x and the weight, sigmoid, the k best of score + the fp32
correction bias (stable), the unbiased scores normalised and scaled, fp32
weights: moe_router.stable_sigmoid_forward. mlx-lm's takes bf16 logits and an
unordered top-k.

THE SHARED EXPERT (the Qwen3.5 MoE: codec/experts.py, THE SHARED EXPERT).
Where the records carry it as their last slot, it is slot k + 1 of every
launch, weighted by bf16(sigmoid(shared_expert_gate(x))): the torch fused
route's arithmetic (codec/swap_experts.py, THE SHARED EXPERT AS SLOT k+1),
the k + 1 products summed once where mlx-lm rounds the routed sum before it
adds the shared product. A shared expert that does not ride (its width not
the routed experts') stays mlx-lm's own MLP beside the block, added as
mlx-lm adds it; nemotron_h's shared MLP (relu2, on the block's input) the
same.

THE EXPERTS CALL, by T (metal/route.py, experts_mlx_route):

  decode     T = 1: experts_radix.decode, two launches (gate_up with SiLU in
             its store, down with the slots' weighted fp32 sum in its store),
             each routed expert's rows read in place from its record.
  grouped    2 <= T < the family's switch (MX3, route.EXPERTS_TRANSIENT_MIN;
             DRINKME_MLX_EXPERTS_GROUPED=0 turns it off): experts_radix.
             grouped, the pairs sorted by expert on the device and each
             expert's rows decoded once per chunk of its pairs (chunks of
             32), five launches; past the one-threadgroup plan's
             EXPERTS_PLAN_MAX pairs the plan is plan_wide's sort, so the
             whole prompt is one plan at any T.
  long       grouped with the long program (route.LONG: NAX, experts_radix.
             LGPS > 0; long_on), below route.EXPERTS_TRANSIENT_MIN_LONG:
             chunks of up to 256 pairs, those past 32 decoded once for all
             their pairs. The route the M6 takes.
  transient  T >= the switch (and every T >= 2 with the route off): both
             records decoded whole to a TRANSIENT bf16 [E, R, C]
             (dense_radix, the dense arm's rule, dropped by the graph once
             read), then mlx-lm's SwitchGLU arithmetic over it (gather_mm,
             sorted at 64 pairs and up), SiLU in fp32 rounded once, and the
             kernels' combine. The fit check charges one layer's transient
             (codec/experts.prefill_transient_bytes).

THE PATHS (engine_mlx's switch, per module):
  fused      the above, over the records' radix streams (a raw fallback
             record: its bf16 bits through the same launches' RAW form).
  twin       the bench's twin arm: each record decoded ONCE at load by
             metal/twin_radix (no code shared with the kernels) and held as
             bf16, read by the same launches' RAW form with the compressed
             record's sum order (experts_radix.record_twin `like`): the
             experts' outputs are the fused path's bit for bit on every
             route (bench/moe_experts_bitpin_mlx.py pins the launches).
  reference  no Metal: the records decoded once by the CPU oracle, held as
             bf16, the transient arithmetic at every T and the combine in
             plain mlx ops, the router in numpy (router.reference). A
             correctness path for a machine without Metal.

Served families: MLX_MOE_FAMILIES, FAMILIES' keys. Another family, a shared
expert in the records of a family that has none, or a router this module
does not restate (nemotron_h with n_group > 1) is refused by name at load.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..codec import registry
from ..metal import route

SOFTMAX, SIGMOID = "softmax", "sigmoid"


@dataclass(frozen=True)
class Family:
    """What an MoE family's sparse block is on this runtime: the router's
    form (SOFTMAX or SIGMOID), whether a softmax router renormalises
    whatever the config says (transformers' Qwen3_5MoeTopKRouter has no
    norm_topk_prob and always does), the experts' activation
    (route.experts_act), and the shared expert's attribute and its gate's
    on mlx-lm's block (codec/experts.SHARED_EXPERTS; nemotron_h's
    `shared_experts` has no gate, "")."""
    router: str
    always_norm: bool
    act: str
    shared: tuple[str, str] | None = None


# model_type -> its block (Family): the families this module serves
# (runtimes.MLX_SUPPORTED_MODEL_TYPES names them too), each with a CPU toy
# test against mlx-lm's own block (tests/test_experts_mlx.py,
# tests/test_moe_pack.py) and the semantic gate on real layers
# (docs/metal.md, "MoE on Metal")
FAMILIES: dict[str, Family] = {
    "qwen3_moe": Family(SOFTMAX, False, "silu"),
    "qwen3_5_moe": Family(SOFTMAX, True, "silu", ("shared_expert", "shared_expert_gate")),
    "qwen3_5_moe_text": Family(SOFTMAX, True, "silu", ("shared_expert", "shared_expert_gate")),
    "nemotron_h": Family(SIGMOID, False, "relu2", ("shared_experts", "")),
}
MLX_MOE_FAMILIES = frozenset(FAMILIES)
TWIN = "twin"


def refuse_unsupported(model_type: str | None, records: dict) -> None:
    """The MoE lines this module draws, by name, before a record is read:
    the family (MLX_MOE_FAMILIES), and a shared expert in the records only
    where the family's block has a gated one (codec/experts.SHARED_EXPERTS)."""
    from ..codec.experts import family_shared

    if model_type not in MLX_MOE_FAMILIES:
        raise ValueError(f"model_type {model_type!r}: an MoE pack the mlx runtime does not serve "
                         f"(it serves the MoE families {sorted(MLX_MOE_FAMILIES)}); serve it on the "
                         "torch runtime")
    for rec in records.values():
        if rec.shared and family_shared(model_type) is None:
            raise ValueError(f"{rec.name}: its records carry a shared expert {rec.shared}, which a "
                             f"{model_type} block has none of — serve it on the torch runtime")


def grouped_on(env: str | None = None) -> bool:
    """MX3's route for 2 <= T < the switch: on unless DRINKME_MLX_EXPERTS_GROUPED=0."""
    v = (os.environ.get(route.EXPERTS_GROUPED_ENV, "") if env is None else env).strip()
    if v in ("", "1"):
        return True
    if v == "0":
        return False
    raise ValueError(f"{route.EXPERTS_GROUPED_ENV}={v!r}: expected 0 or 1")


def transient_min(model_type: str, env: str | None = None, long: bool = False) -> int:
    """The token count from which the experts take the transient (the
    family's measured switch: route.EXPERTS_TRANSIENT_MIN_LONG with the long
    program, else route.EXPERTS_TRANSIENT_MIN), or
    DRINKME_MLX_EXPERTS_PREFILL_MIN's override (a positive int)."""
    v = (os.environ.get(route.EXPERTS_SWITCH_ENV, "") if env is None else env).strip()
    if v:
        n = int(v)
        if n < 2:
            raise ValueError(f"{route.EXPERTS_SWITCH_ENV}={v!r}: the switch is a token count >= 2")
        return n
    return (route.EXPERTS_TRANSIENT_MIN_LONG if long else route.EXPERTS_TRANSIENT_MIN)[model_type]


def long_on() -> bool:
    """Whether the grouped route runs experts_radix's long program here: its
    LGPS is on and the tile kernel's NAX backend runs (the program is NAX's)."""
    from ..metal import experts_radix, tile_radix

    return experts_radix.LGPS > 0 and tile_radix.nax_available()


def _bits(pack: dict, slots: int) -> mx.array:
    """A raw fallback record's bf16 bit patterns, uint16 [slots, R, C]."""
    bits = np.ascontiguousarray(pack["raw_bits"], dtype=np.uint16)
    R, C = int(pack["R"]), int(pack["C"])
    if bits.shape != (R, C) or R % slots:
        raise ValueError(f"raw expert record is {bits.shape}, not [{slots} x rows, {C}]")
    return mx.array(bits.reshape(slots, R // slots, C))


class _Record:
    """One record on one path: what the launches read (`res`, an
    experts_radix resident), its bf16 weights for the transient route
    (`weights()` [slots, R, C]) and its resident bytes."""

    def __init__(self, pack: dict, slots: int, path: str, name: str):
        from ..metal import experts_radix, gemv_radix

        registry.refuse_unless_metal_dense(pack, name)
        codec = registry.of_pack(pack)[0]
        self.codec, self.slots = codec, slots
        self._dense = None
        self._w = None
        if path == "reference":
            if codec == registry.RADIX:
                full = gemv_radix.resident(pack)
                bits = mx.array(gemv_radix.decode_reference(full).reshape(slots, -1, full["C"]))
            else:
                bits = _bits(pack, slots)
            self._w = bits.view(mx.bfloat16)
            self.res = None
            self.nbytes = int(bits.nbytes)
            return
        if codec == registry.RADIX:
            comp = experts_radix.record_resident(pack, slots)
            if path == TWIN:
                bits = experts_radix.record_bits(comp, slots)
                self.res = experts_radix.record_twin(bits, like=comp)
                self._w = bits.view(mx.bfloat16)
                self.nbytes = int(bits.nbytes)
                return
            self.res = comp
            # the record as one [slots * R, C] tensor, for its dense decode
            self._dense = dict(comp, R=comp["record_rows"])
            self.nbytes = gemv_radix.resident_bytes(comp)
            return
        bits = _bits(pack, slots)
        self.res = experts_radix.record_twin(bits)
        self._w = bits.view(mx.bfloat16)
        self.nbytes = int(bits.nbytes)

    def weights(self) -> mx.array:
        """bf16 [slots, R, C]: the resident bf16 (twin, raw, reference), or
        the radix record decoded whole on the device, UNEVALUATED (the
        transient: never kept)."""
        if self._w is not None:
            return self._w
        from ..metal import dense_radix

        d = self._dense
        return dense_radix.decode_dense_resident(d).view(mx.bfloat16).reshape(self.slots, -1, d["C"])

    def read_bytes(self, k: int) -> int:
        """What one decode step reads of it for one token's k slots: k/slots
        of its rows (a radix record's streams and directory; the bf16 rows
        of the others) and a radix record's palette whole — the uniform-
        routing expectation, arms.decode_read_bytes' accounting."""
        if self.res is not None and self.codec == registry.RADIX and self._w is None:
            rows = int(self.res["data"].nbytes) + int(self.res["offsets"].nbytes)
            return rows * k // self.slots + int(self.res["palette"].nbytes) + int(self.res["params"].nbytes)
        return self.nbytes * k // self.slots


class ExpertsMLX(nn.Module):
    """One experts module off its two records (module docstring): the
    experts call y[t] = sum over token t's k slots (and the shared slot,
    where the records carry it) of w[t, s] * down_e(act(first_e(x[t]))),
    by T. The first record is a gated family's gate_up_proj [S * 2I, H]
    ([gate; up] per expert, act SiLU(gate) * up) or a non-gated one's
    up_proj [S * I, H] (act relu2, nemotron_h); down_proj [S * H, I] either
    way. S = rec.slots: the routed experts, and the shared one last.
    `tensor_codec` is "experts" (arms_mlx.decode_read_bytes reads it by
    read_bytes)."""

    def __init__(self, gate_up: dict, down: dict, rec_gate_up, rec_down, *, top_k: int, model_type: str,
                 path: str, name: str = "<experts>"):
        super().__init__()
        S = rec_gate_up.slots
        H, R1 = rec_gate_up.cols, rec_gate_up.rows
        self.act = route.experts_act(model_type)
        gated = self.act == "silu"
        I = R1 // 2 if gated else R1
        if rec_down.slots != S or rec_down.rows != H or rec_down.cols != I or (gated and R1 % 2):
            first = "gate_up" if gated else "up"
            raise ValueError(f"{name}: records {first} [{S} x {R1}, {H}] and down "
                             f"[{rec_down.slots} x {rec_down.rows}, {rec_down.cols}] are not one "
                             f"{'SwiGLU' if gated else 'relu2'} experts module's")
        self.slots, self.H, self.I, self.top_k = S, H, I, int(top_k)
        self.shared = 1 if rec_gate_up.shared else 0
        self.path, self.model_type = path, model_type
        self.tensor_codec = "experts"
        self._gu = _Record(gate_up, S, path, f"{name}.{rec_gate_up.param}")
        self._dn = _Record(down, S, path, f"{name}.down_proj")
        self._grouped = path != "reference" and grouped_on()
        self._long = self._grouped and long_on()
        self._switch = transient_min(model_type, long=self._long) if self._grouped else 0

    def resident_bytes(self) -> int:
        return self._gu.nbytes + self._dn.nbytes

    def read_bytes(self) -> int:
        """Bytes one decode step reads of the records (_Record.read_bytes):
        the k routed slots and the shared one."""
        k = self.top_k + self.shared
        return self._gu.read_bytes(k) + self._dn.read_bytes(k)

    def route(self, T: int) -> str:
        if self.path == "reference":
            return route.TRANSIENT
        return route.experts_mlx_route(T, self._grouped, self._switch, self._long)

    def __call__(self, x: mx.array, ids: mx.array, wts: mx.array, sgate: mx.array | None = None) -> mx.array:
        """x bf16 [T, H], ids uint32 [T, k], wts [T, k] (bf16, or float32
        from nemotron_h's sigmoid router), sgate bf16 [T] (the shared gate's
        logit) when the records carry the shared expert, else None ->
        bf16 [T, H]."""
        from ..metal import experts_radix

        if bool(self.shared) != (sgate is not None):
            raise ValueError(f"experts: the records {'carry' if self.shared else 'carry no'} shared expert, "
                             f"and the call {'gives' if sgate is not None else 'gives no'} shared gate")
        T = int(x.shape[0])
        r = self.route(T)
        if r == route.DECODE:
            return experts_radix.decode(self._gu.res, self._dn.res, x, ids, wts, sgate, act=self.act)
        if r in (route.GROUPED, route.LONG):
            lgps = experts_radix.LGPS if r == route.LONG else 0
            return experts_radix.grouped(self._gu.res, self._dn.res, x, ids, wts, sgate, act=self.act, lgps=lgps)
        return self._transient(x, ids, wts, sgate)

    def _transient(self, x: mx.array, ids: mx.array, wts: mx.array, sgate) -> mx.array:
        """mlx-lm's SwitchGLU (SwitchMLP) arithmetic over the records' bf16
        weights, the shared slot as one more pair a token, the activation as
        the kernels round it, the kernels' combine."""
        from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

        T = int(ids.shape[0])
        if sgate is not None:
            ids = mx.concatenate([ids.astype(mx.uint32), mx.full((T, 1), self.slots - 1, dtype=mx.uint32)], axis=1)
        K = int(ids.shape[1])
        I = self.I
        xe = mx.expand_dims(x, (-2, -3))
        idx = ids
        do_sort = ids.size >= 64
        inv = None
        if do_sort:
            xe, idx, inv = _gather_sort(xe, ids)
        h = mx.gather_mm(xe, self._gu.weights().swapaxes(-1, -2), rhs_indices=idx, sorted_indices=do_sort)
        if self.act == "silu":
            g, u = h[..., :I], h[..., I:]
            gf = g.astype(mx.float32)
            a = (gf * mx.sigmoid(gf)).astype(mx.bfloat16) * u
        else:
            # relu(u)^2 over the rounded u, rounded once (experts_radix.ex_relu2)
            r = mx.maximum(h, mx.array(0, dtype=h.dtype))
            a = r * r
        y = mx.gather_mm(a, self._dn.weights().swapaxes(-1, -2), rhs_indices=idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv, ids.shape)
        y = y.reshape(T * K, self.H)
        if self.path == "reference":
            return combine_ops(y, wts, sgate)
        from ..metal import experts_radix

        return experts_radix.combine(y, wts, sgate)


def combine_ops(y: mx.array, wts: mx.array, sgate: mx.array | None = None) -> mx.array:
    """experts_radix.combine in plain mlx ops (the reference path): y bf16
    [T * KK, H] in pair order, each slot's y * w in the weights' dtype (bf16
    weights rounded, fp32 ones not; the shared slot's weight
    bf16(sigmoid(sgate))), summed in fp32 in slot order, rounded once."""
    T, K = (int(v) for v in wts.shape)
    if sgate is not None:
        sw = mx.sigmoid(sgate.astype(mx.float32).reshape(T, 1)).astype(mx.bfloat16)
        wts = mx.concatenate([wts, sw], axis=1)
        K += 1
    yw = y.reshape(T, K, -1) * wts[..., None]
    if wts.dtype == mx.bfloat16:
        yw = yw.astype(mx.bfloat16)
    acc = yw[:, 0].astype(mx.float32)
    for s in range(1, K):
        acc = acc + yw[:, s].astype(mx.float32)
    return acc.astype(mx.bfloat16)


class MoEBlockMLX(nn.Module):
    """mlx-lm's softmax-routed sparse block (Qwen3MoeSparseMoeBlock, and the
    Qwen3.5 MoE's Qwen3NextSparseMoeBlock) with the codec's experts: the
    router's `gate` Linear (raw, streamed from the checkpoint), the router's
    top-k (module docstring, THE ROUTER) and an ExpertsMLX. The shared
    expert (THE SHARED EXPERT): its gate Linear under the block's own
    attribute (`shared_expert_gate`) weighs the records' last slot when they
    carry it; otherwise mlx-lm's shared MLP is kept under its attribute and
    added as mlx-lm adds it. x [..., H] -> [..., H], as the block it
    replaces."""

    def __init__(self, gate: nn.Module, experts: ExpertsMLX, top_k: int, norm_topk_prob: bool,
                 shared: tuple[str, str] | None = None, shared_gate: nn.Module | None = None,
                 shared_mlp: nn.Module | None = None):
        super().__init__()
        self.gate = gate
        self.experts = experts
        self.top_k, self.norm_topk_prob = int(top_k), bool(norm_topk_prob)
        self._shared = shared
        if experts.shared and shared_gate is None:
            raise ValueError("the records carry the shared expert; the block gives no shared gate")
        if shared is not None and shared_gate is not None:
            setattr(self, shared[1], shared_gate)
        if shared is not None and shared_mlp is not None:
            if experts.shared:
                raise ValueError("the shared expert rides in the records and as an MLP beside them")
            setattr(self, shared[0], shared_mlp)

    def route_topk(self, xf: mx.array) -> tuple[mx.array, mx.array]:
        """(ids uint32 [T, k], weights bf16 [T, k]) for rows xf [T, H]."""
        from ..metal import router

        logits = self.gate(xf)
        if self.experts.path == "reference":
            ids, w = router.reference(logits, self.top_k, self.norm_topk_prob)
            return mx.array(ids), mx.array(w).view(mx.bfloat16)
        return router.topk(logits, self.top_k, self.norm_topk_prob)

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        ids, wts = self.route_topk(xf)
        sh = self._shared
        g = getattr(self, sh[1]) if sh is not None and sh[1] in self else None
        sgate = g(xf).reshape(-1) if self.experts.shared else None
        y = self.experts(xf, ids, wts, sgate)
        if sh is not None and sh[0] in self:
            # mlx-lm's Qwen3NextSparseMoeBlock: y + sigmoid(gate(x)) * shared(x)
            y = y + mx.sigmoid(g(xf)) * getattr(self, sh[0])(xf)
        return y.reshape(shape)


class SigmoidMoEBlockMLX(nn.Module):
    """mlx-lm's NemotronHMoE with the codec's experts: its `gate` (MoEGate:
    the [E, H] router weight and the fp32 e_score_correction_bias, streamed
    raw), the sigmoid router (module docstring, THE ROUTER), the optional
    latent projections around the experts (Bolt's moe_latent_size), an
    ExpertsMLX over the non-gated records and the shared MLP on the block's
    input, mlx-lm's own (its Linears packed or raw as the pack has them).
    x [..., H] -> [..., H], as the block it replaces."""

    def __init__(self, gate: nn.Module, experts: ExpertsMLX, top_k: int, norm_topk_prob: bool,
                 routed_scaling_factor: float, shared_mlp: nn.Module | None = None,
                 latent: tuple[nn.Module, nn.Module] | None = None):
        super().__init__()
        if experts.shared:
            raise ValueError("a sigmoid-routed block's records carry no shared expert")
        self.gate = gate
        self.experts = experts
        self.top_k, self.norm_topk_prob = int(top_k), bool(norm_topk_prob)
        self.routed_scaling_factor = float(routed_scaling_factor)
        if shared_mlp is not None:
            self.shared_experts = shared_mlp
        if latent is not None:
            self.fc1_latent_proj, self.fc2_latent_proj = latent
        self._w32 = None

    def route_topk(self, xf: mx.array) -> tuple[mx.array, mx.array]:
        """(ids uint32 [T, k], weights float32 [T, k]) for rows xf [T, H]."""
        from ..metal import router

        w = self.gate.weight
        if self._w32 is None or self._w32[0] is not w:
            self._w32 = (w, w.astype(mx.float32))  # the fp32 copy F.linear's .float() makes, once
        logits = xf.astype(mx.float32) @ self._w32[1].T
        bias = self.gate.e_score_correction_bias.astype(mx.float32)
        if self.experts.path == "reference":
            ids, wts = router.sigmoid_reference(np.array(logits), np.array(bias), self.top_k,
                                                self.norm_topk_prob, self.routed_scaling_factor)
            return mx.array(ids), mx.array(wts)
        return router.sigmoid_topk(logits, bias, self.top_k, self.norm_topk_prob, self.routed_scaling_factor)

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        ids, wts = self.route_topk(xf)
        h = self.fc1_latent_proj(xf) if "fc1_latent_proj" in self else xf
        y = self.experts(h, ids, wts)
        if "fc2_latent_proj" in self:
            y = self.fc2_latent_proj(y)
        if "shared_experts" in self:
            y = y + self.shared_experts(xf)
        return y.reshape(shape)


def block_path(module: str) -> str:
    """The sparse block's path for an experts module's (meta.json names
    `model.layers.L.mlp.experts`; mlx-lm's block is `model.layers.L.mlp`)."""
    head, _, leaf = module.rpartition(".")
    if leaf != "experts" or not head:
        raise ValueError(f"experts module {module!r} is not `<block>.experts`")
    return head


# mlx-lm's SwitchGLU (SwitchMLP) parameters of a block the records replace:
# the skeleton's paths the loader's materialization check owes to the pack,
# by the family's activation
SWITCH_PARAMS = ("switch_mlp.gate_proj.weight", "switch_mlp.up_proj.weight", "switch_mlp.down_proj.weight")
SWITCH_MLP_PARAMS = ("switch_mlp.fc1.weight", "switch_mlp.fc2.weight")


def switch_params(model_type: str | None) -> tuple[str, ...]:
    """The SwitchGLU / SwitchMLP parameters the family's records replace."""
    return SWITCH_MLP_PARAMS if route.experts_act(model_type) == "relu2" else SWITCH_PARAMS
