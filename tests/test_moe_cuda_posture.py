"""What an NVIDIA card does by default with each MoE feature, pinned in one
place so a change to a default is a visible diff here and not a side effect.
The CUDA lane for MoE is narrow on purpose: on sm80 (the A100) only, the
grouped experts route for qwen3_moe, and for qwen3_moe, the Qwen3.5
MoE and nemotron_h the fused decode kernels (norm, attn and moe; deltanet
and mamba on the hybrids) and the stock arm's experts on the row-group GEMV
(moe-cuda-perf, cuda-families) are the defaults that were gated on a card;
every other card, family and route, the MTP head for the Qwen3.5 MoE and
Mamba2 prefill through FLA are off by default off ROCm, and run on CUDA
only when asked (DRINKME_FUSED_*=1, --spec mtp, DRINKME_MAMBA_PREFILL=fla).
No device is needed: the target is stood in for the way
tests/test_moe_experts.py does."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drinkme.codec import radix_schedule as rs  # noqa: E402
from drinkme.codec import swap_experts  # noqa: E402
from drinkme.serving import fusion  # noqa: E402

CUDA_SMS = ("sm75", "sm80", "sm86", "sm89", "sm90", "sm100", "sm120")
MOE_FAMILIES = ("qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", "nemotron_h")
DENSE_FAMILIES = ("qwen3", "qwen3_5_text", "qwen2", "llama", None)
# the MoE families gated on sm80 for the fused kernels and the stock experts
# GEMV (qwen3_moe: moe-cuda-perf; the Qwen3.5 MoE in both spellings and
# nemotron_h: cuda-families)
SM80_MOE = ("qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", "nemotron_h")


@pytest.fixture
def cuda(monkeypatch):
    """A CUDA build with the target settable: `cuda("sm80")`."""
    for name in fusion.FUSIONS:
        monkeypatch.delenv(fusion.ENV[name], raising=False)
    monkeypatch.delenv(swap_experts.GROUPED_ENV, raising=False)
    monkeypatch.setattr(rs, "_BACKEND_FAMILY", "cuda")
    monkeypatch.setattr(rs, "_ARCH", "")

    def stand_in(sm):
        monkeypatch.setattr(swap_experts, "_SM", sm)
        monkeypatch.setattr(rs, "_arch", lambda: "")

    return stand_in


def test_the_only_cuda_default_is_the_grouped_route_on_sm80_for_qwen3_moe(cuda):
    on = {(sm, fam) for sm in CUDA_SMS for fam in MOE_FAMILIES
          if (cuda(sm), swap_experts.grouped_wanted("cuda", fam))[1]}
    assert on == {("sm80", "qwen3_moe")}


def test_the_fused_kernels_are_on_by_default_on_cuda_only_for_the_gated_moe_families_on_sm80(cuda):
    """Every fusion is on for the gated families on sm80 (a family without
    a DeltaNet or Mamba2 layer binds nothing for those two); no dense family
    and no other card takes any."""
    on = set()
    for sm in CUDA_SMS:
        cuda(sm)
        for fam in MOE_FAMILIES + DENSE_FAMILIES:
            on |= {(sm, fam, n) for n in fusion.FUSIONS if fusion.wanted(n, "cuda", fam)}
    assert on == {("sm80", fam, n) for fam in SM80_MOE for n in fusion.FUSIONS}
    assert {n: [t for t in fusion.DEFAULTS[n] if t.startswith("sm")] for n in fusion.FUSIONS} == {
        n: ["sm80"] for n in fusion.FUSIONS}
    assert fusion.TARGET_FAMILIES == {"sm80": frozenset(SM80_MOE)}


def test_route_reads_the_trees_family(cuda, monkeypatch):
    """fusion.route asks wanted() with the tree's config.model_type: a dense
    Qwen3 tree on sm80 binds nothing, a qwen3_moe tree binds its norms."""
    import types

    cuda("sm80")
    norm_cls = type("Qwen3RMSNorm", (torch.nn.Module,), {})

    def tree(model_type):
        root = torch.nn.Module()
        root.config = types.SimpleNamespace(model_type=model_type)
        root.n = norm_cls()
        root.n.weight = torch.nn.Parameter(torch.ones(4))
        root.n.variance_epsilon = 1e-6
        return root

    assert fusion.route(tree("qwen3"), "cuda") == []
    assert fusion.route(tree("qwen3_moe"), "cuda") == ["norm"]


def test_the_fused_kernels_are_one_knob_away_on_cuda(cuda, monkeypatch):
    for sm in ("sm80", "sm90"):
        cuda(sm)
        for n in fusion.FUSIONS:
            monkeypatch.setenv(fusion.ENV[n], "1")
            assert all(fusion.wanted(n, "cuda", fam) for fam in MOE_FAMILIES + DENSE_FAMILIES)
            monkeypatch.setenv(fusion.ENV[n], "0")
            assert not fusion.wanted(n, "cuda", "qwen3_moe")


def test_the_stock_experts_take_the_gemv_on_cuda_only_for_the_gated_moe_families_on_sm80(cuda, monkeypatch):
    """The stock arm's bf16 experts: the row-group GEMV (graphable, the
    compressed arm's launch rows) on sm80 for the gated families,
    transformers' forward for every other family and card; the knob
    overrides."""
    from drinkme.codec import swap

    monkeypatch.delenv(swap.STOCK_EXPERTS_ENV, raising=False)
    on = set()
    for sm in CUDA_SMS:
        cuda(sm)
        on |= {(sm, fam) for fam in MOE_FAMILIES + (None,) if swap.stock_experts_mode("cuda", fam) == "gemv"}
        assert swap.stock_experts_mode("cpu", "qwen3_moe") == "transformers"
    assert on == {("sm80", fam) for fam in SM80_MOE}
    cuda("sm90")
    monkeypatch.setenv(swap.STOCK_EXPERTS_ENV, "gemv")
    assert swap.stock_experts_mode("cuda", "nemotron_h") == "gemv"
    cuda("sm80")
    monkeypatch.setenv(swap.STOCK_EXPERTS_ENV, "transformers")
    assert swap.stock_experts_mode("cuda", "qwen3_moe") == "transformers"


def test_the_sm80_switch_is_below_every_measured_crossing(cuda):
    """200 tokens: the A100 80GB PCIe crossed at 201-204 and the SXM4 at 238-259
    tokens (bench/moe_grouped_switch.py)."""
    assert swap_experts.GROUPED_TARGET_PREFILL_MIN["sm80"]["qwen3_moe"] == 200
    assert set(swap_experts.GROUPED_TARGET_PREFILL_MIN["sm80"]) == {"qwen3_moe"}
    assert swap_experts.GROUPED_TARGET_FAMILIES["sm80"] == frozenset({"qwen3_moe"})


def test_the_moe_families_graph_where_their_gates_passed():
    """cudagraph_fit.VERIFIED's MoE entries (keyed by the served tree's
    model_type, so the Qwen3.5 MoE's text spelling): qwen3_moe's decode
    step (moe-cuda-perf); the Qwen3.5 MoE's decode step and n-gram's
    verify widths, and nemotron_h's decode step, which is all it serves
    (cuda-families). Graphs are keyed by family, on every CUDA card."""
    from drinkme.serving import cudagraph_fit as cf

    assert {k for k in cf.VERIFIED if k[0] in MOE_FAMILIES} == {
        ("qwen3_moe", "decode"), ("qwen3_5_moe_text", "decode"), ("qwen3_5_moe_text", "verify"),
        ("nemotron_h", "decode")}
