"""The runtime's kernel routes over a loaded module tree, in ONE place.

Once a model's weights are on the device, drinkme selects these operations in
transformers' forward — none changes a weight:
  * the DeltaNet decode recurrence is bound to fla's fused Triton kernel
    (serving/deltanet.py: one launch per layer-step instead of ~60);
  * the raw Linears under the codec's row threshold (Qwen3.8's 48-row
    in_proj_a / in_proj_b) are adopted by swap.NarrowLinear, the Triton
    GEMV, instead of the BLAS one-workgroup GEMM (codec/swap.py).
  * large ROCm DeltaNet convolutions use FLA's time-major Triton path
    after a startup check (serving/deltanet_conv.py);
  * the raw Linears at or above the threshold (the stock arm's every
    Linear, a tied lm_head in the others) make their one-row call through
    the box's stock GEMV (codec/swap.py's STOCK_GEMV: on gfx1151 the twin
    arm's Triton GEMV over the raw weight, where PyTorch's default F.linear
    is rocBLAS at a quarter of the wall and torch.mv under hipBLASLt is
    slower than the twin's kernel), swap.StockLinear; in a codec tree (the
    compressed arm, the twin, `drinkme serve` over a pack) through the
    box's raw GEMV instead (codec/swap.py's RAW_GEMV: the twin's kernel on
    gfx1151, 0.67-0.94 of torch.mv's time on the tied lm_heads measured);
  * on CUDA, attention runs without torch's cuDNN SDPA backend
    (sdpa.route, process-wide: it builds a plan per new sequence length on
    every thread). Not in the record below.
  * an MoE family's routers select their experts by a stable sort, the
    lower expert id first at an exact tie (serving/moe_router.py: torch.topk
    on gfx1151 returns either index of a tie run to run). In the record as
    "moe_router" only for a tree that has routers, so a dense record is as
    it was.
  * a Mamba2 mixer (nemotron_h's) runs transformers' forward, its kernel
    functions as transformers resolved them (serving/mamba.py; the torch
    references here), its one-token step the "mamba" fusion where that is
    on (below), and on ROCm its prefill fla's causal conv and
    chunk_simple_gla after a startup check (serving/mamba_prefill.py, the
    record's "mamba_prefill"): one boot line names them.
  * the fused decode kernels (serving/fusion.py: one Triton launch where
    transformers launched a chain of small ones), each behind its
    DRINKME_FUSED_<NAME> knob; in the record as "fused", the names joined by "+", only when
    any ran (a record without it fused nothing).
  * a bf16 MoE experts module (the stock arm's, `serve --stock`'s) runs the
    box's stock experts route (codec/swap.py's STOCK_EXPERTS: on gfx1151 its
    own parameters through the twin's row-group GEMV below the prefill
    switch, where transformers' grouped_mm is ATen's per-group fallback at
    a quarter of the wall). In the record as "stock_experts" ("gemv", or
    the transformers implementation) only for a tree that has experts, the
    box's mode in every arm as stock_gemv is.
  * the codec's experts (CompressedExperts over expert records, and the
    bench's twin of them) take the grouped route below the transient
    switch on gfx1151, and on sm80 for qwen3_moe (codec/swap_experts.py,
    THE GROUPED ROUTE, GROUPED_TARGETS and GROUPED_TARGET_FAMILIES: the
    pairs sorted by expert on the device, each expert's rows decoded once
    per chunk of its tokens), the per-pair GEMVs under
    DRINKME_EXPERTS_GROUPED=0 and elsewhere. In the record as
    "experts_prefill" ("grouped" or "pair") only for a tree that has
    experts, the box's mode in every arm.
  * qwen4_exp's QSA indexers run drinkme's batched indexer, its scoring
    chunked and exact dense attention while a forward's queries see at most
    budget + ratio - 1 tokens (serving/qsa.py; DRINKME_QSA=reference keeps
    transformers' indexer). In the record as "qsa" only for a tree that has
    indexed layers.
  * not a kernel but where a Qwen4 tree's PLE n-gram table was loaded
    (serving/ngram_layout.placement: mapped from the checkpoint file, or a
    parameter on the device): read off the tree, not chosen here. In the
    record as "ngram_table" only for a tree that has one.
Arms routed differently would compare two runtimes and call it a
weight-read ratio (~7% in the compressed arm's favour on the 27B, when
the stock arm kept the torch recurrence and F.linear).

`route_kernels(model, device)` is the one call. It does exactly what the
loaders need — recurrence, prefill convolution, the Mamba2 prefill, narrow,
stock and raw GEMV routes and their knobs — and returns a plain record of
what it did:

    {"deltanet_kernel": "fla" | "torch" | "none",   # deltanet.route's answer
     "deltanet_conv": "fla" | "torch" | "none",    # prefill convolution
     "narrow_gemv": bool,                          # False iff DRINKME_NARROW_GEMV=0
     "narrow_count": int,                          # NarrowLinears the tree now holds
     "stock_gemv": "linear" | "mv" | "triton",     # the raw Linears' one-row call
     "raw_gemv": "stock" | "twin",                 # ... in a codec tree
     "moe_router": "stable",                       # MoE trees only
     "stock_experts": "gemv" | "grouped_mm" | ...,  # MoE trees only
     "fused": "norm+attn+moe" | ...,              # when any fusion ran (fusion.py)
     "mamba_prefill": "fla" | "torch",             # Mamba2 trees only (mamba_prefill.route's answer)
     "experts_prefill": "grouped" | "pair",        # MoE trees only (swap_experts' grouped route)
     "qsa": "batched" | "reference",               # QSA trees only (qsa.py)
     "ngram_table": "mapped" | "device"}           # n-gram table trees only (ngram_table.live)

so the bench can print it per arm (`describe`), keep it in the record's
raw (`raw.<arm>_routing`) and refuse a record whose arms routed
differently (arms.refuse_unless_routed_alike). engines.load_stock,
engines.load_compressed and every arm arms.run_arms times call it, and
nothing else calls deltanet.route, deltanet_conv.route, mamba_prefill.route or
install_narrow, so the paths
cannot drift (tests/test_bench_route_alike.py pins the call sites).
Idempotent: a second call finds the adapter and the adopted Linears,
preserves those selections and returns the SAME
record — the count is what the tree holds, not what this call adopted.

Whatever the route, the weights are the same bits: what changes is the
recurrence's rounding order (deltanet.py's docstring), the convolution's
(deltanet_conv.py), the Mamba2 prefill's (mamba_prefill.py), and the GEMV's
(NarrowLinear's), the same on every arm
once every arm goes through here.
"""

from __future__ import annotations

import os

from .. import sdpa
from . import deltanet, deltanet_conv, fusion, mamba_prefill

NARROW_ENV = "DRINKME_NARROW_GEMV"


def route_kernels(model, device: str) -> dict:
    """Bind the recurrence and prefill convolution and adopt narrow Linears
    for `model` on `device`, report the routes, and return the
    record above. The narrow adoption comes first, as the loaders always
    did it: NarrowLinear.adopt keeps the same Parameter objects, and the
    route's probe never looks at a Linear."""
    # the attention backend (sdpa.route: cuDNN attention excluded on CUDA),
    # process-wide and so alike on every arm; not in the record, whose keys
    # compose the published engine string
    sdpa.route(device)
    narrow_gemv, narrow_count = _install_narrow(model, device)
    stock_gemv, raw_gemv = _install_stock_gemv(model, device)
    kernel = deltanet.route(model, device)
    conv = deltanet_conv.route(model, device)
    mamba = mamba_prefill.route(model, device)
    routers = _install_stable_router(model)
    experts = _install_stock_experts(model, device)
    grouped = _install_grouped_experts(model, device)
    from . import ngram_table, qsa  # torch at import: bench's dry run imports this module without it

    indexer = qsa.install(model)
    table = ngram_table.live(model)
    # last: the fused forwards replace the stable router's and read the
    # stock experts' modules (serving/fusion.py)
    fused = fusion.route(model, device)
    _describe_mamba(model)
    # the modes, not counts: the stock arm holds every Linear raw and no
    # codec tensor, the others only what the codec left, and every arm
    # must record alike
    rec = {"deltanet_kernel": kernel, "deltanet_conv": conv,
           "narrow_gemv": narrow_gemv, "narrow_count": narrow_count, "stock_gemv": stock_gemv,
           "raw_gemv": raw_gemv}
    if routers:
        rec["moe_router"] = "stable"
    if experts is not None:
        rec["stock_experts"] = experts
    if fused:  # absent when nothing is fused: the record as before the fusions
        rec["fused"] = "+".join(fused)
    if mamba != "none":  # absent for a tree without Mamba2 mixers
        rec["mamba_prefill"] = mamba
    if grouped is not None:
        rec["experts_prefill"] = grouped
    if indexer is not None:
        rec["qsa"] = indexer
    if table is not None:
        rec["ngram_table"] = table
    return rec


def route_head(head, device: str) -> dict:
    """An MoE MTP head's routes (serving/mtp._route_head), over the head's
    own module tree, which route_kernels never walks (the head is not a
    submodule of the trunk): the narrow GEMV for its sub-bar raw Linears
    (k_proj / v_proj, the shared expert's gate), the stock or raw GEMV, the
    stable router, the stock experts route for a raw head's bf16 experts,
    and last the fused decode kernels behind their knobs — the routes a
    trunk layer's decode step takes, so a draft step reads its weights the
    way the trunk does. Not the DeltaNet recurrence or convolution, nor the
    Mamba2 prefill (the head has neither; deltanet.route and
    mamba_prefill.route bind the trunk's modeling module), nor sdpa.route
    (process-wide: the trunk's call made it). Returns route_kernels' record
    with the two DeltaNet keys "none" and no mamba_prefill key."""
    narrow_gemv, narrow_count = _install_narrow(head, device)
    stock_gemv, raw_gemv = _install_stock_gemv(head, device)
    routers = _install_stable_router(head)
    experts = _install_stock_experts(head, device)
    grouped = _install_grouped_experts(head, device)
    fused = fusion.route(head, device)
    rec = {"deltanet_kernel": "none", "deltanet_conv": "none",
           "narrow_gemv": narrow_gemv, "narrow_count": narrow_count, "stock_gemv": stock_gemv,
           "raw_gemv": raw_gemv}
    if routers:
        rec["moe_router"] = "stable"
    if experts is not None:
        rec["stock_experts"] = experts
    if fused:
        rec["fused"] = "+".join(fused)
    if grouped is not None:
        rec["experts_prefill"] = grouped
    return rec


def describe(route: dict) -> str:
    """The one-line form a human reads in a sweep log beside each arm:
    'deltanet fla, narrow 96, conv fla'; 'narrow off (DRINKME_NARROW_GEMV=0)' when
    the knob kept F.linear; 'mamba prefill fla' last for a tree with Mamba2
    mixers; 'ngram mapped' or 'ngram device' after everything for a tree
    with an n-gram table."""
    narrow = (f"narrow {route['narrow_count']}" if route["narrow_gemv"]
              else f"narrow off ({NARROW_ENV}=0)")
    stock = "" if route.get("stock_gemv", "linear") == "linear" else f", stock gemv {route['stock_gemv']}"
    raw = "" if route.get("raw_gemv", "stock") == "stock" else f", raw gemv {route['raw_gemv']}"
    router = f", moe router {route['moe_router']}" if route.get("moe_router") else ""
    experts = f", stock experts {route['stock_experts']}" if route.get("stock_experts") else ""
    fused = f", fused {route['fused']}" if route.get("fused") else ""
    mamba = route.get("mamba_prefill", "none")
    mamba = "" if mamba == "none" else f", mamba prefill {mamba}"
    grouped = f", experts prefill {route['experts_prefill']}" if route.get("experts_prefill") else ""
    indexer = f", qsa {route['qsa']}" if route.get("qsa") else ""
    table = f", ngram {route['ngram_table']}" if route.get("ngram_table") else ""
    return (f"deltanet {route['deltanet_kernel']}, {narrow}, conv {route.get('deltanet_conv', 'torch')}"
            f"{stock}{raw}{router}{experts}{fused}{mamba}{grouped}{indexer}{table}")


def _install_narrow(model, device: str) -> tuple[bool, int]:
    """The raw Linears under the codec's row threshold onto
    swap.NarrowLinear — the Triton GEMV instead of the BLAS one-workgroup
    GEMM (the class docstring has the numbers).
    After the weights are on the device, so the same Parameter objects are
    adopted; DRINKME_NARROW_GEMV=0 keeps F.linear (the A/B instrument).
    One line says what was done. Returns (the knob allowed it, how many
    NarrowLinears the tree holds now — adopted here or earlier)."""
    from ..codec.ops import MC_MAX
    from ..codec.swap import NarrowLinear, install_narrow

    on = os.environ.get(NARROW_ENV, "1") != "0"
    if not on:
        print(f"[drinkme] narrow gemv: {NARROW_ENV}=0 — F.linear (BLAS) on every raw Linear",
              flush=True)
    else:
        done = install_narrow(model, device)
        if done:
            shapes = sorted({f"{r}x{c}" for _, (r, c) in done})
            print(f"[drinkme] narrow gemv: {len(done)} x NarrowLinear ({', '.join(shapes)} bf16; "
                  f"Triton GEMV B{NarrowLinear.BLOCK}/w{NarrowLinear.NUM_WARPS} for M<={MC_MAX}, "
                  f"F.linear above; {NARROW_ENV}=0 for F.linear)", flush=True)
    return on, _narrow_count(model)


def _narrow_count(model) -> int:
    """NarrowLinears the tree holds, less any inside an MoE block's shared
    expert (codec/experts.SHARED_EXPERTS): where the stock experts route is
    transformers' (`DRINKME_STOCK_EXPERTS=transformers`, targets other than
    gfx1151) the stock arm keeps that MLP's Linears, which the compressed
    and twin arms carry as an expert record's slot, so counting them would
    call the arms differently routed when only the shared expert's home
    differs. A tree with no shared expert counts every one, as before."""
    from ..codec.experts import family_shared
    from ..codec.swap import NarrowLinear

    attrs = family_shared(getattr(getattr(model, "config", None), "model_type", None))
    skip = f".{attrs[0]}." if attrs else None
    return sum(1 for n, m in model.named_modules()
               if isinstance(m, NarrowLinear) and not (skip and skip in f".{n}"))


def _install_stock_gemv(model, device: str) -> tuple[str, str]:
    """The box's stock GEMV (swap.stock_gemv_mode) and, in a codec tree,
    its raw GEMV (swap.raw_gemv_mode) onto the raw Linears: swap.StockLinear
    adopts them, RawLinears are told the modes. After the narrow adoption,
    so a narrow Linear stays NarrowLinear. One line per route says what was
    done; returns the two modes."""
    from ..codec.swap import (RAW_GEMV_ENV, STOCK_GEMV_ENV, RawLinear, StockLinear, install_stock_gemv,
                              raw_gemv_mode, stock_gemv_mode)

    mode, raw = stock_gemv_mode(device), raw_gemv_mode(device)
    if install_stock_gemv(model, device, mode, raw):
        routed = [m for m in model.modules() if isinstance(m, (StockLinear, RawLinear))]
        twin = sum(1 for m in routed if m.raw_gemv is not None)
        if mode == "triton":
            print(f"[drinkme] stock gemv: {twin} raw Linear(s) make their one-row call through the twin's "
                  f"Triton GEMV over the raw weight; {STOCK_GEMV_ENV}=mv for torch.mv under hipBLASLt",
                  flush=True)
        elif twin:
            print(f"[drinkme] raw gemv: {twin} raw Linear(s) of the codec tree make their one-row call "
                  f"through the twin's Triton GEMV; {RAW_GEMV_ENV}=stock for the stock gemv", flush=True)
        if mode == "mv" and len(routed) > twin:
            print(f"[drinkme] stock gemv: {len(routed) - twin} raw Linear(s) make their one-row call through "
                  f"torch.mv under hipBLASLt; {STOCK_GEMV_ENV}=linear for F.linear", flush=True)
    return mode, raw


def _install_stable_router(model) -> int:
    """serving/moe_router.route over the tree, and one line when it bound
    any router; returns how many select stably (0 for a dense tree)."""
    from . import moe_router

    n, cls = moe_router.route(model)
    if n:
        print(f"[drinkme] moe router: {n} x {cls} select their experts by a stable descending sort "
              "(the lower expert id first at an exact tie; torch.topk on gfx1151 returns either "
              "index of a tie run to run)", flush=True)
    return n


def _describe_mamba(model) -> None:
    """The Mamba2 mixers' route (serving/mamba.py), one line for a tree
    that has any; nothing is bound."""
    from . import mamba

    line = mamba.describe(model)
    if line:
        print(line, flush=True)


def _install_grouped_experts(model, device: str) -> str | None:
    """The grouped experts route (codec/swap_experts.py, THE GROUPED ROUTE)
    onto the codec's CompressedExperts where swap_experts.grouped_wanted()
    for the tree's experts family (a target in GROUPED_TARGETS and a family
    gated there, or DRINKME_EXPERTS_GROUPED=1), cleared where not, and one line when it set
    any. Returns the mode as the record names it, "grouped" or "pair",
    alike on every arm (the stock arm's experts never take the route; the
    mode is the box's and the family's, as stock_gemv's is the box's), or
    None for a tree with no experts module (every dense family)."""
    from ..codec.swap import is_experts_module
    from ..codec.swap_experts import GROUPED_ENV, GROUPED_MIN_TOKENS, CompressedExperts, grouped_wanted

    modules = getattr(model, "modules", None)  # a stub tree (tests) has none
    experts = [m for m in modules() if is_experts_module(m)] if modules is not None else []
    if not experts:
        return None
    family = getattr(getattr(experts[0], "config", None), "model_type", None)
    on = grouped_wanted(device, family)
    mods = [m for m in modules() if isinstance(m, CompressedExperts) and not m.stock()]
    for m in mods:
        if on:
            m.grouped = True
        elif m.__dict__.get("grouped"):
            del m.grouped
    if on and mods:
        switches = sorted({m.switch() for m in mods})
        print(f"[drinkme] experts prefill: {len(mods)} x CompressedExperts take the grouped route "
              f"(pairs sorted by expert on the device, each expert's rows decoded once per chunk of its "
              f"tokens) at {GROUPED_MIN_TOKENS} <= T < {'/'.join(map(str, switches))}, the transient from "
              f"there; {GROUPED_ENV}=0 for the per-pair route", flush=True)
    return "grouped" if on else "pair"


def _install_stock_experts(model, device: str) -> str | None:
    """The box's stock experts route (swap.stock_experts_mode) onto the
    tree's bf16 experts modules (swap.install_stock_experts), and one line
    when it replaced any. Returns the route as the record names it
    (swap.experts_impl), or None for a tree with no experts module (every
    dense family), so a dense record carries no such key. Either expert
    layout (gated, or nemotron_h's non-gated up_proj / down_proj) takes
    the "gemv" route."""
    from ..codec.swap import (STOCK_EXPERTS_ENV, experts_impl, install_stock_experts, is_experts_module,
                              stock_experts_mode)

    modules = getattr(model, "modules", None)  # a stub tree (tests) has none
    experts = [m for m in modules() if is_experts_module(m)] if modules is not None else []
    if not experts:
        return None
    family = (getattr(getattr(experts[0], "config", None), "model_type", None)
              or getattr(getattr(model, "config", None), "model_type", None))
    mode = stock_experts_mode(device, family)
    n = install_stock_experts(model, device, mode)
    if n:
        from ..codec.swap_experts import prefill_min

        m0 = prefill_min()
        when = f"below {m0} tokens, transformers' forward from there" if m0 > 0 else "at every T"
        print(f"[drinkme] stock experts: {n} x bf16 experts make their call through the twin's "
              f"row-group GEMV over their own parameters ({when}); {STOCK_EXPERTS_ENV}=transformers "
              f"for transformers' {experts_impl(model, 'transformers')}", flush=True)
    return experts_impl(model, mode)
