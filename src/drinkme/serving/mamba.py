"""The Mamba2 mixers' kernel route, named in the boot log (nemotron_h's
NemotronHMamba2Mixer, transformers 5.19).

transformers resolves each of the mixer's five kernel functions once, at
import (integrations/hub_kernels.use_kernel_func_from_hub_with_fallback:
the Hub's kernels when asked for with use_kernels, else the original
package's, else the torch reference). drinkme never asks for Hub kernels
(model code comes from transformers or drinkme, never the Hub: its
from_pretrained passes use_kernels=False, which transformers 5.26 would
otherwise take as True, arms.load_cpu), and none of
its dependency groups names causal_conv1d (pyproject.toml: a CUDA-only
build) or mamba_ssm, so without them every mixer runs the torch
reference: on a one-token step over the cache,
causal_conv1d_update (torch.cat + a depthwise F.conv1d) and
mamba2_selective_state_update (elementwise discretization, a bmm with C);
on a prefill, causal_conv1d_fn (a depthwise F.conv1d) and
mamba2_chunk_scan (the fp32 segment-sum over chunk_size-token chunks).
Every tree drinkme builds serves the mixers at time_step_limit (0, inf)
(arms._DT_LIMIT), so its prefill and its decode recurrence agree. On a
gfx1151 the one-token step is serving/fusion.py's "mamba" fusion instead
(DRINKME_FUSED_MAMBA): drinkme's three Triton kernels at the torch chain's
roundings (serving/fusion_kernels.py's mamba section). On ROCm a prefill
is the mamba-prefill route instead (DRINKME_MAMBA_PREFILL,
serving/mamba_prefill.py): fla's causal conv and chunk_simple_gla in place
of the two prefill functions.

describe(model) is the boot-log line; serving/kernel_route.route_kernels
prints it, after the fusions, for a tree that has mixers.
"""

from __future__ import annotations

import importlib.util
import sys

# transformers' Mamba2 mixer classes whose kernel functions the line names
MIXER_CLASSES = frozenset({"NemotronHMamba2Mixer"})


def mixers(model) -> list:
    """The tree's Mamba2 mixers, in module order."""
    modules = getattr(model, "modules", None)  # a stub tree (tests) has none
    if modules is None:
        return []
    return [m for m in modules() if type(m).__name__ in MIXER_CLASSES]


def _package(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def describe(model) -> str | None:
    """One boot-log line for the tree's mixers (module docstring): their
    count and class, the dt limit they serve, and each kernel function's
    implementation by step (the prefill's by window length where the
    mamba-prefill route is bound); None for a tree with none."""
    from . import mamba_prefill

    ms = mixers(model)
    if not ms:
        return None
    conv = "causal_conv1d's kernels" if _package("causal_conv1d") else "torch reference"
    ssm = "mamba_ssm's kernels" if _package("mamba_ssm") else "torch reference"
    limits = sorted({tuple(getattr(m, "time_step_limit", ())) for m in ms})
    lim = ", ".join(f"({a}, {b})" for a, b in limits)
    fused = sum(1 for m in ms if m.__dict__.get("_drinkme_fused_mamba"))
    if fused == len(ms):
        decode = ("one-token decode drinkme's conv update + selective state update + gated norm, three "
                  "Triton launches at the torch chain's roundings (DRINKME_FUSED_MAMBA=0 for transformers')")
    else:
        decode = (f"one-token decode causal_conv1d_update ({conv}) + mamba2_selective_state_update ({ssm})"
                  + (f", {fused} of them fused" if fused else ""))
    prefill = f"causal_conv1d_fn ({conv}) + mamba2_chunk_scan ({ssm})"
    bound = mamba_prefill.describe_bound(sys.modules[type(ms[0]).__module__])
    if bound:
        prefill = bound if mamba_prefill.MIN_ROWS <= 1 else f"{bound}, below it {prefill}"
    return (f"[drinkme] mamba: {len(ms)} x {type(ms[0]).__name__}, dt limit {lim}: transformers' "
            f"forward — {decode}; prefill {prefill}")
