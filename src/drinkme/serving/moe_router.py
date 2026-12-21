"""The MoE router's top-k with a STABLE tie-break, on every arm.

transformers' routers pick a token's experts with torch.topk over fp32
probabilities that come from bf16 logits, so two experts' probabilities are
often exactly equal, and torch.topk on gfx1151 returns either index of an
exact tie from run to run. A streaming spike measured it: two identical 64-token
prefills of the SAME arm chose different experts at 719 token-layer
selections, with bitwise-equal logits and scores; two runs of one arm then
diverged in their text. A stable descending sort, the lower expert id first
among equals, picks the same experts every run; its first k values are
topk's values, so nothing else moves.

route(model) binds the stable forward onto every router of a family in
ROUTERS (by its transformers class: STABLE's forward re-implements that
class's own, sort in place of topk, and tests/test_moe_experts.py and
tests/test_nemotron_serve.py hold each equal to transformers' on tie-free
inputs). serving/kernel_route.route_kernels calls it, so the stock arm, the
compressed and twin arms and `drinkme serve` all select alike: an arm that
kept topk would part from another at a tie for a reason that is neither
weights nor kernels.

Two router forms: the softmax routers (Qwen3MoeTopKRouter and
Qwen3_5MoeTopKRouter, SOFTMAX: the ones serving/fusion.py's fused router
kernel re-does) and nemotron_h's sigmoid router (NemotronHTopkRouter:
sigmoid scores plus the F32 e_score_correction_bias pick, the unbiased
scores weigh, normalized and scaled by routed_scaling_factor). Its
transformers forward takes torch.topk(sorted=False), so its slot order is
unspecified too; the stable forward returns the k experts in descending
order of the biased score, and since the experts' combine sums the k slots
in slot order (CompressedExperts and transformers' grouped_mm epilogue
alike), that order is part of every arm's numerics, the same on each.
"""

from __future__ import annotations

import types

import torch

# model_type (the served tree's: a composite checkpoint's text config) -> the
# transformers router class whose forward its STABLE entry re-implements
# (transformers 5.19: models/qwen3_moe/modeling_qwen3_moe.py,
# Qwen3MoeTopKRouter: fp32 softmax over the [E, H] logits, top k,
# renormalized when norm_topk_prob, cast to the logits' dtype;
# models/qwen3_5_moe/modeling_qwen3_5_moe.py, Qwen3_5MoeTopKRouter: the same
# forward, renormalized always — it has no norm_topk_prob;
# models/nemotron_h/modeling_nemotron_h.py, NemotronHTopkRouter:
# stable_sigmoid_forward below; models/qwen4_exp, Qwen4ExpTextTopKRouter:
# Qwen3NextTopKRouter's forward, Qwen3MoeTopKRouter's with norm_topk_prob)
ROUTERS = {"qwen3_moe": "Qwen3MoeTopKRouter",
           "qwen3_5_moe_text": "Qwen3_5MoeTopKRouter",
           "qwen3_5_moe": "Qwen3_5MoeTopKRouter",
           "nemotron_h": "NemotronHTopkRouter",
           "qwen4_exp_text": "Qwen4ExpTextTopKRouter",
           "qwen4_exp": "Qwen4ExpTextTopKRouter",
           # transformers 5.26 qwen4_moe: Qwen4ExpTextTopKRouter's forward
           "qwen4_moe_text": "Qwen4MoeTextTopKRouter",
           "qwen4_moe": "Qwen4MoeTextTopKRouter"}
# the softmax routers (stable_topk_forward's form; serving/fusion.py fuses
# these only: fusion_kernels.router_topk is a softmax top-k). Not qwen4_exp's
# yet: a fusion's family joins after its gates (docs/checks.md)
SOFTMAX = frozenset({"Qwen3MoeTopKRouter", "Qwen3_5MoeTopKRouter"})


def stable_topk_forward(self, hidden_states):
    """Qwen3MoeTopKRouter.forward (and Qwen3_5MoeTopKRouter's) with
    torch.sort(stable=True) in place of torch.topk: the same logits,
    probabilities and renormalization, the same k experts whenever the k-th
    probability is not tied with the (k+1)-th, in the same order whenever
    no two selected are tied; at an exact tie, the lower expert id first.
    The indices come back contiguous [T, k], as topk's do. A router without
    norm_topk_prob renormalizes, as Qwen3_5MoeTopKRouter always does."""
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = torch.nn.functional.linear(hidden_states, self.weight)
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
    values, indices = torch.sort(router_probs, dim=-1, descending=True, stable=True)
    router_top_value = values[:, : self.top_k].contiguous()
    router_indices = indices[:, : self.top_k].contiguous()
    if getattr(self, "norm_topk_prob", True):
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
    router_top_value = router_top_value.to(router_logits.dtype)
    return router_logits, router_top_value, router_indices


def stable_sigmoid_forward(self, hidden_states):
    """NemotronHTopkRouter.forward (transformers 5.19) with torch.sort(
    stable=True) in place of each torch.topk(sorted=False): the logits
    F.linear over fp32 copies of the input and the [E, H] weight, sigmoid
    scores, the F32 e_score_correction_bias added for the choice only, the
    group mask (the top topk_group groups by the sum of each group's two
    best biased scores; the rest -inf), the k best biased scores' experts,
    their UNBIASED scores gathered, normalized by their fp32 sum + 1e-20
    when norm_topk_prob, times routed_scaling_factor; all fp32. At an exact
    tie the lower expert (and group) id first; the k ids in descending
    order of the biased score (module docstring). With n_group = 1 (both
    Nemotron 3.5 checkpoints) the mask keeps every expert and is skipped:
    transformers' masked_fill with an all-True mask is the identity."""
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = torch.nn.functional.linear(hidden_states.type(torch.float32),
                                               self.weight.type(torch.float32))
    return router_logits, *sigmoid_select(self, router_logits)


def sigmoid_select(self, router_logits):
    """stable_sigmoid_forward after its logits (fp32 [T, E]): (weights
    [T, k] fp32, ids [T, k] int64), shared with serving/fusion.py's GEMV
    logits."""
    scores = router_logits.sigmoid()
    choice = scores + self.e_score_correction_bias
    G, E = int(self.num_group), int(self.num_experts)
    if G > 1:
        group_scores = choice.view(-1, G, E // G).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.sort(group_scores, dim=-1, descending=True, stable=True)[1][:, : self.topk_group]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(-1, G, E // G).reshape(-1, E)
        choice = choice.masked_fill(~score_mask.bool(), float("-inf"))
    ids = torch.sort(choice, dim=-1, descending=True, stable=True)[1][:, : self.top_k].contiguous()
    weights = scores.gather(1, ids)
    if self.norm_topk_prob:
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    return weights * self.routed_scaling_factor, ids


# each router class's stable forward
STABLE = {"Qwen3MoeTopKRouter": stable_topk_forward, "Qwen3_5MoeTopKRouter": stable_topk_forward,
          "NemotronHTopkRouter": stable_sigmoid_forward, "Qwen4ExpTextTopKRouter": stable_topk_forward,
          "Qwen4MoeTextTopKRouter": stable_topk_forward}


def route(model) -> tuple[int, str | None]:
    """Bind its class's STABLE forward onto every router of the tree's
    family (ROUTERS, by the tree's model_type and the router's class name).
    Idempotent. Returns (routers that select stably, their class name);
    (0, None) for a tree with none (every dense family)."""
    cls = ROUTERS.get(getattr(getattr(model, "config", None), "model_type", None))
    if cls is None:
        return 0, None
    fwd = STABLE[cls]
    n = 0
    for mod in model.modules():
        if type(mod).__name__ != cls:
            continue
        if getattr(mod.forward, "__func__", None) is not fwd:
            mod.forward = types.MethodType(fwd, mod)
        n += 1
    return n, (cls if n else None)
