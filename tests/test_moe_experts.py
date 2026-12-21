"""CompressedExperts (codec/swap_experts.py): an MoE layer's experts served
off their expert records, and the stable router (serving/moe_router.py).

  CPU lane   the router against transformers' own (tie-free inputs: the
             same three outputs bit for bit; a tie: the lower expert id);
             route() and route_kernels on MoE and dense trees; the routes'
             switch and its knob; the loader's constructor refusals; the
             read bytes and the boot line; and, under the Triton interpreter
             (a subprocess), the decode route over radix records against
             its twin (bitwise), the prefill and CPU routes against
             transformers' forward (bitwise: the same bytes, the same
             forward), and a T > 1 call's tokens against T = 1 calls
             (bitwise).
  GPU lane   the toy packs (tests/moe_toys.py, both layouts; and a toy at
             the real down width, I = 768, the lean ragged decoder's row)
             loaded by the compressed loader on the device: the decode
             route bitwise its twin at the same launches, each token of a
             T > 1 call bitwise its T = 1 call, the prefill route bitwise
             the stock module; the model's logits with the prefill route
             forced bitwise the streamed stock arm's, and on the decode
             route judged by agreement against it (top-1 and KL), never
             bitwise: bit-exactness is the pack's claim, serving's is
             agreement.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import drinkme  # noqa: E402
from drinkme.codec import swap_experts  # noqa: E402
from drinkme.serving import moe_router  # noqa: E402
from tests.moe_toys import MOE, write_dense_toy, write_qwen3_moe_toy  # noqa: E402

gpu_gate = pytest.mark.skipif(not torch.cuda.is_available(), reason="the GPU lane (docs/testing.md)")


def _router(E=16, H=64, k=4, norm=True, seed=0):
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

    cfg = Qwen3MoeConfig(hidden_size=H, num_experts=E, num_experts_per_tok=k, norm_topk_prob=norm,
                         moe_intermediate_size=8, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=32, vocab_size=8)
    r = Qwen3MoeTopKRouter(cfg).to(torch.bfloat16)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        r.weight.copy_(torch.randn(E, H, generator=g) * 0.1)
    return r, g


# ------------------------------------------------------------ the router ---

@pytest.mark.parametrize("norm", [True, False])
def test_the_stable_router_is_transformers_own_on_tie_free_inputs(norm):
    """Where the k-th probability is not tied, the stable sort selects what
    topk does, in topk's order, with topk's values: all three outputs equal
    transformers' Qwen3MoeTopKRouter.forward bit for bit."""
    r, g = _router(norm=norm)
    x = torch.randn(400, 64, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        logits = torch.nn.functional.linear(x, r.weight)
    # bf16 logits tie often (that is the bug): keep the tokens whose top
    # k + 1 probabilities are all distinct
    top = torch.softmax(logits, dtype=torch.float, dim=-1).sort(-1, descending=True).values[:, :5]
    free = (top[:, :-1] != top[:, 1:]).all(-1)
    assert int(free.sum()) >= 100 and int((~free).sum()) > 0
    x = x[free]
    with torch.no_grad():
        want = type(r).forward(r, x)
        got = moe_router.stable_topk_forward(r, x)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    assert got[2].is_contiguous()


def test_the_stable_router_takes_the_lower_expert_id_at_an_exact_tie():
    """Two experts with the same router row have exactly equal
    probabilities for every token: at the top-k boundary the lower id is
    chosen, every time."""
    r, g = _router(E=16, k=4)
    with torch.no_grad():
        r.weight[11].copy_(r.weight[5])
        r.weight[9].copy_(r.weight[5])
    x = torch.randn(200, 64, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        _, w, idx = moe_router.stable_topk_forward(r, x)
    tied = 0
    for row in idx.tolist():
        picked = {5, 9, 11} & set(row)
        if picked and len(picked) < 3:  # the tie straddles the boundary
            tied += 1
            assert picked == set(sorted({5, 9, 11})[:len(picked)]), row
        # among equals the lower id comes first in the order too
        pos = [row.index(e) for e in (5, 9, 11) if e in row]
        assert pos == sorted(pos), row
    assert tied > 0


def test_route_binds_the_stable_router_on_qwen3_moe_trees_only(tmp_path):
    from transformers import AutoConfig

    from drinkme import arms

    write_qwen3_moe_toy(str(tmp_path / "moe"))
    write_dense_toy(str(tmp_path / "dense"))
    moe = arms.skeleton(AutoConfig.from_pretrained(str(tmp_path / "moe")))
    sparse = MOE["LAYERS"] - 1  # layer 1 is a dense MLP
    assert moe_router.route(moe) == (sparse, "Qwen3MoeTopKRouter")
    assert moe_router.route(moe) == (sparse, "Qwen3MoeTopKRouter")  # idempotent
    for L in (0, 2):
        f = moe.model.layers[L].mlp.gate.forward
        assert f.__func__ is moe_router.stable_topk_forward
    dense = arms.skeleton(AutoConfig.from_pretrained(str(tmp_path / "dense")))
    assert moe_router.route(dense) == (0, None)


def test_route_kernels_records_the_router_only_for_an_moe_tree(tmp_path):
    from transformers import AutoConfig

    from drinkme import arms
    from drinkme.serving.kernel_route import describe, route_kernels

    write_qwen3_moe_toy(str(tmp_path / "moe"))
    write_dense_toy(str(tmp_path / "dense"))
    rec = route_kernels(arms.skeleton(AutoConfig.from_pretrained(str(tmp_path / "moe"))), "cpu")
    assert rec["moe_router"] == "stable" and "moe router stable" in describe(rec)
    # off the accelerator the stock experts are transformers' own: the record
    # names the implementation it dispatches on
    assert rec["stock_experts"] == "grouped_mm" and "stock experts grouped_mm" in describe(rec)
    rec = route_kernels(arms.skeleton(AutoConfig.from_pretrained(str(tmp_path / "dense"))), "cpu")
    assert "moe_router" not in rec and "moe router" not in describe(rec)
    assert "stock_experts" not in rec and "stock experts" not in describe(rec)


# ---------------------------------------------------------- the routes ---

class _Dev:
    def __init__(self, kind):
        self.type = kind


class _X:
    def __init__(self, T, kind="cuda"):
        self.device = _Dev(kind)
        self.shape = (T, 8)


def test_the_route_is_cpu_off_the_accelerator_and_switches_at_the_threshold(monkeypatch):
    ce = object.__new__(swap_experts.CompressedExperts)
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.delenv(swap_experts.PREFILL_MIN_ENV, raising=False)
    m = swap_experts.PREFILL_MIN_TOKENS
    assert ce._route(_X(1, "cpu")) == "cpu" and ce._route(_X(10 ** 4, "cpu")) == "cpu"
    assert ce._route(_X(1)) == "decode" and ce._route(_X(m - 1)) == "decode"
    assert ce._route(_X(m)) == "prefill" and ce._route(_X(4096)) == "prefill"
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.setenv(swap_experts.PREFILL_MIN_ENV, "0")  # the transient route off
    assert ce._route(_X(4096)) == "decode"
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.setenv(swap_experts.PREFILL_MIN_ENV, "2")
    assert ce._route(_X(1)) == "decode" and ce._route(_X(2)) == "prefill"
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.setenv(swap_experts.PREFILL_MIN_ENV, "lots")
    with pytest.warns(UserWarning):
        assert swap_experts.prefill_min() == m
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)


def test_the_grouped_route_is_the_boxs_and_the_familys_and_the_knob_overrides(monkeypatch):
    """grouped_wanted: on gfx1151 (GROUPED_TARGETS) for a family whose parity
    gate passed with it (GROUPED_FAMILIES), off for any other target or
    family and always off the accelerator; DRINKME_EXPERTS_GROUPED 0 / 1
    overrides on the device, for any family; a typo is refused by name."""
    from drinkme.codec import radix_schedule as rs

    assert {"nemotron_h", "qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text"} <= swap_experts.GROUPED_FAMILIES
    monkeypatch.delenv(swap_experts.GROUPED_ENV, raising=False)
    monkeypatch.setattr(rs, "_BACKEND_FAMILY", "rocm")
    for arch, want in (("gfx1151", True), ("gfx1102", False), ("", False)):
        monkeypatch.setattr(rs, "_ARCH", arch)
        for family in ("nemotron_h", "qwen3_moe"):
            assert swap_experts.grouped_wanted("cuda", family) is want
            assert swap_experts.grouped_wanted("cpu", family) is False
        assert swap_experts.grouped_wanted("cuda", "gemma4_text") is False
        assert swap_experts.grouped_wanted("cuda") is False
    monkeypatch.setattr(rs, "_ARCH", "gfx1151")
    monkeypatch.setenv(swap_experts.GROUPED_ENV, "0")
    assert swap_experts.grouped_wanted("cuda", "qwen3_moe") is False
    monkeypatch.setattr(rs, "_ARCH", "gfx1102")
    monkeypatch.setenv(swap_experts.GROUPED_ENV, "1")
    assert swap_experts.grouped_wanted("cuda", "gemma4_text") is True
    assert swap_experts.grouped_wanted("cpu", "qwen3_moe") is False
    monkeypatch.setenv(swap_experts.GROUPED_ENV, "yes")
    with pytest.raises(ValueError, match="DRINKME_EXPERTS_GROUPED"):
        swap_experts.grouped_wanted("cuda", "qwen3_moe")


def test_the_switch_is_the_familys_on_the_grouped_route(monkeypatch):
    """A module on the grouped route takes the transient route from its
    family's GROUPED_PREFILL_MIN (PREFILL_MIN_TOKENS for a family not
    measured), one off it from PREFILL_MIN_TOKENS; DRINKME_EXPERTS_PREFILL_MIN
    (or an instrument's _PREFILL_MIN) overrides both."""
    import types

    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.delenv(swap_experts.PREFILL_MIN_ENV, raising=False)
    assert swap_experts.GROUPED_PREFILL_MIN["nemotron_h"] == 1280
    assert swap_experts.GROUPED_PREFILL_MIN["qwen3_moe"] == 2400
    assert swap_experts.GROUPED_PREFILL_MIN["qwen3_5_moe_text"] == 4864
    ce = object.__new__(swap_experts.CompressedExperts)
    for mt, want in (("nemotron_h", 1280), ("qwen3_moe", 2400), ("qwen3_5_moe_text", 4864),
                     ("gemma4_text", swap_experts.PREFILL_MIN_TOKENS)):
        ce.__dict__["config"] = types.SimpleNamespace(model_type=mt)
        ce.grouped = True
        assert ce.switch() == want, mt
        assert ce._route(_X(want - 1)) == "decode" and ce._route(_X(want)) == "prefill"
        ce.grouped = False
        assert ce.switch() == swap_experts.PREFILL_MIN_TOKENS
    monkeypatch.setenv(swap_experts.PREFILL_MIN_ENV, "300")
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    for g in (True, False):
        ce.grouped = g
        assert ce.switch() == 300
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 1)
    assert ce.switch() == 1
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)


def test_sm80_takes_the_grouped_route_for_its_gated_family_at_its_own_switch(monkeypatch):
    """PROPOSED (K1's CUDA gate): a CUDA build's target is
    sm<major><minor>; sm80 is one of GROUPED_TARGETS for qwen3_moe only (the
    family its gate covered, GROUPED_TARGET_FAMILIES), switching at its own
    GROUPED_TARGET_PREFILL_MIN; a family not measured there keeps
    PREFILL_MIN_TOKENS under the knob; another card (sm90) is not a target
    and keeps GROUPED_PREFILL_MIN; a ROCm build is named by its gfx target."""
    import types

    from drinkme.codec import radix_schedule as rs

    monkeypatch.delenv(swap_experts.GROUPED_ENV, raising=False)
    monkeypatch.delenv(swap_experts.PREFILL_MIN_ENV, raising=False)
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.setattr(rs, "_BACKEND_FAMILY", "cuda")
    monkeypatch.setattr(rs, "_ARCH", "")
    monkeypatch.setattr(swap_experts, "_SM", "sm80")
    assert swap_experts.grouped_target() == "sm80"
    assert swap_experts.grouped_wanted("cuda", "qwen3_moe") is True
    for family in ("nemotron_h", "qwen3_5_moe", "qwen3_5_moe_text", "gemma4_text"):
        assert swap_experts.grouped_wanted("cuda", family) is False
    assert swap_experts.grouped_wanted("cpu", "qwen3_moe") is False
    ce = object.__new__(swap_experts.CompressedExperts)
    ce.grouped = True
    for mt, want in (("qwen3_moe", 200), ("nemotron_h", swap_experts.PREFILL_MIN_TOKENS)):
        ce.__dict__["config"] = types.SimpleNamespace(model_type=mt)
        assert ce.switch() == want, mt
        assert ce._route(_X(want - 1)) == "decode" and ce._route(_X(want)) == "prefill"
    monkeypatch.setenv(swap_experts.GROUPED_ENV, "0")
    assert swap_experts.grouped_wanted("cuda", "qwen3_moe") is False
    monkeypatch.delenv(swap_experts.GROUPED_ENV)
    monkeypatch.setattr(swap_experts, "_SM", "sm90")
    assert swap_experts.grouped_wanted("cuda", "qwen3_moe") is False
    ce.__dict__["config"] = types.SimpleNamespace(model_type="qwen3_moe")
    assert ce.switch() == swap_experts.GROUPED_PREFILL_MIN["qwen3_moe"]
    monkeypatch.setattr(rs, "_BACKEND_FAMILY", "rocm")
    monkeypatch.setattr(rs, "_ARCH", "gfx1151")
    assert swap_experts.grouped_target() == "gfx1151"
    assert ce.switch() == swap_experts.GROUPED_PREFILL_MIN["qwen3_moe"]


def test_the_decode_side_takes_the_grouped_route_from_three_tokens(monkeypatch):
    """_decode's choice by T: one and two tokens the per-pair route (a fused
    module's two to UNION_CHUNK the union route, the verify's), from
    GROUPED_MIN_TOKENS the grouped route when the module is on it; off it,
    the routes before it. No kernel runs: each route is recorded."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    from drinkme.codec import radix_ops

    from drinkme.codec.swap import make_experts

    packs, _ = _packs()
    ce = make_experts(_skeleton_experts(), packs, "cpu")
    calls = []
    for meth in ("_decode_grouped", "_decode_union", "_decode_fused"):
        monkeypatch.setattr(ce, meth, (lambda m: lambda x, *a, **k: (calls.append(m), x)[1])(meth))
    monkeypatch.setattr(radix_ops, "gemv_groups", lambda *a, **k: calls.append("pair") or torch.zeros(1))
    monkeypatch.setattr(swap_experts, "_UNION", True)

    def route(T, grouped, fused):
        ce.grouped, ce.fused = grouped, fused
        calls.clear()
        x = torch.zeros(T, 512, dtype=torch.bfloat16)
        idx = torch.zeros(T, 2, dtype=torch.int64)
        try:
            ce._decode(x, idx, torch.ones(T, 2, dtype=torch.bfloat16))
        except Exception:  # noqa: BLE001 — the stubbed per-pair GEMV returns no shape
            pass
        return calls[0]

    U = radix_ops.UNION_CHUNK
    for T in (1, 2, 3, 4, U + 1, 64, 1000):
        assert route(T, True, False) == ("_decode_grouped" if T >= 3 else "pair")
        assert route(T, True, True) == ("_decode_fused" if T == 1 else "_decode_union" if T <= U
                                        else "_decode_grouped")
        assert route(T, False, True) == ("_decode_union" if 1 < T <= U else "_decode_fused")
        assert route(T, False, False) == "pair"


def test_route_kernels_sets_the_grouped_route_on_the_codecs_experts_only(monkeypatch):
    """kernel_route's installer: on the device where grouped_wanted, every
    codec CompressedExperts takes the route and the stock arm's do not; the
    record says the box's mode ("grouped" / "pair") for any tree with
    experts, nothing for a dense one; off the accelerator, "pair"."""
    from drinkme.codec.swap import make_experts
    from drinkme.serving import kernel_route

    packs, _ = _packs()
    comp = make_experts(_skeleton_experts(), packs, "cpu")
    stock = swap_experts.make_experts_stock(_cpu_experts(), "cpu")
    assert not comp.stock() and stock.stock()

    class Tree(torch.nn.Module):
        def __init__(self, *mods):
            super().__init__()
            self.layers = torch.nn.ModuleList(mods)

    monkeypatch.setattr(swap_experts, "grouped_wanted",
                        lambda device="cuda", family=None: not str(device).startswith("cpu") and family == "qwen3_moe")
    tree = Tree(comp, stock)
    assert kernel_route._install_grouped_experts(tree, "cpu") == "pair"
    assert comp.grouped is False and stock.grouped is False
    assert kernel_route._install_grouped_experts(tree, "cuda") == "grouped"
    assert comp.grouped is True and stock.grouped is False
    monkeypatch.setattr(swap_experts, "grouped_wanted", lambda device="cuda", family=None: False)
    assert kernel_route._install_grouped_experts(tree, "cuda") == "pair"
    assert comp.grouped is False and "grouped" not in comp.__dict__
    assert kernel_route._install_grouped_experts(Tree(torch.nn.Linear(4, 4)), "cuda") is None


def _skeleton_experts(E=6, H=512, I=64, k=2):
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    cfg = Qwen3MoeConfig(hidden_size=H, moe_intermediate_size=I, num_experts=E, num_experts_per_tok=k,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
                         vocab_size=8)
    cfg._experts_implementation = "grouped_mm"
    with torch.device("meta"):
        return Qwen3MoeExperts(cfg)


def _packs(E=6, H=512, I=64, seed=0):
    from drinkme.codec import radix_pack as rp
    from tests.fixtures import realistic_bf16_bits

    gu = realistic_bf16_bits(E * 2 * I, H, seed=seed).astype(np.uint16)
    dn = realistic_bf16_bits(E * H, I, seed=seed + 1).astype(np.uint16)
    return {"gate_up_proj": rp.pack_array_radix(gu, "sip", encoder="numpy"),
            "down_proj": rp.pack_array_radix(dn, "sip", encoder="numpy")}, (gu, dn)


def test_make_experts_refuses_a_missing_record_and_a_wrong_shape():
    from drinkme.codec.swap import make_experts

    packs, _ = _packs()
    with pytest.raises(ValueError, match="down_proj is missing"):
        make_experts(_skeleton_experts(), {"gate_up_proj": packs["gate_up_proj"]}, "cpu")
    with pytest.raises(ValueError,
                       match=r"gate_up_proj: the pack holds \[768, 512\], the module.s parameter is \[6, 768, 512\]"):
        make_experts(_skeleton_experts(I=384), packs, "cpu")


def test_make_experts_keys_each_launch_by_the_per_expert_shape():
    """A record [E*R, C] would class as "head" at R >= 32768; its launch row
    is the per-expert shape's (radix_schedule.select(R, C))."""
    from drinkme.codec.radix_schedule import shape_class
    from drinkme.codec.swap import make_experts

    packs, _ = _packs()
    ce = make_experts(_skeleton_experts(), packs, "cpu")
    assert ce.gate_up_proj["rx_launch"]["shape_class"] == shape_class(128, 512)
    assert ce.down_proj["rx_launch"]["shape_class"] == shape_class(512, 64)
    assert ce.tensor_codecs == {"gate_up_proj": "radix", "down_proj": "radix"}
    assert [n for n, _ in ce.named_parameters()] == []  # no experts Parameter resident
    from drinkme.codec.swap import is_experts_module

    assert is_experts_module(ce)  # the walker's contract: flags and the two attributes


def _cpu_experts(E=6, H=512, I=64, k=2, seed=0):
    """A real (CPU) Qwen3MoeExperts over the realistic bits _packs encodes."""
    _, (gu, dn) = _packs(E, H, I, seed)
    bf = lambda u, s: torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16).view(*s)  # noqa: E731
    mod = _skeleton_experts(E, H, I, k).to_empty(device="cpu")
    for p, w in (("gate_up_proj", bf(gu, (E, 2 * I, H))), ("down_proj", bf(dn, (E, H, I)))):
        mod._parameters[p] = torch.nn.Parameter(w, requires_grad=False)
    return mod


def test_the_stock_experts_route_reads_the_modules_own_parameters():
    """make_experts_stock: the module's own parameters, not a copy (the
    records' weights are views of the same storage), launched at the box's
    expert twin rows (radix_schedule.select_twin_expert at the per-expert
    shape), labelled "stock"; its CPU route is transformers' forward over
    them, bitwise the module's own."""
    from drinkme.codec.radix_schedule import select_twin_expert

    E, H, I, k = 6, 512, 64, 2
    ref, mod = _cpu_experts(E, H, I, k), _cpu_experts(E, H, I, k)
    ptrs = {p: mod._parameters[p].data_ptr() for p in ("gate_up_proj", "down_proj")}
    se = swap_experts.make_experts_stock(mod, "cpu")
    assert se.tensor_codecs == {"gate_up_proj": "stock", "down_proj": "stock"}
    assert {p: getattr(se, p)["weight"].data_ptr() for p in ptrs} == ptrs
    assert se.gate_up_proj["rx_launch"] == select_twin_expert(2 * I, H, 1024, (3, 8)).as_dict()
    assert se.down_proj["rx_launch"] == select_twin_expert(H, I, 1024, (3, 8)).as_dict()
    assert [n for n, _ in se.named_parameters()] == []
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(3)])
    w = torch.softmax(torch.randn(3, k, generator=g), -1).to(torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(se(x, idx, w), ref(x, idx, w))


def test_the_stock_experts_mode_is_the_boxs_and_the_knob_overrides(monkeypatch):
    """swap.stock_experts_mode: "gemv" on gfx1151 (STOCK_EXPERTS), transformers'
    own elsewhere and always off the accelerator; DRINKME_STOCK_EXPERTS
    overrides on the device, and a typo is refused by name.
    install_stock_experts does nothing off the accelerator or under
    "transformers"."""
    from drinkme.codec import radix_schedule as rs
    from drinkme.codec import swap

    monkeypatch.delenv(swap.STOCK_EXPERTS_ENV, raising=False)
    monkeypatch.setattr(rs, "_BACKEND_FAMILY", "rocm")
    for arch, want in (("gfx1151", "gemv"), ("gfx1102", "transformers"), ("gfx1201", "transformers")):
        monkeypatch.setattr(rs, "_ARCH", arch)
        assert swap.stock_experts_mode("cuda") == want and swap.stock_experts_mode("cpu") == "transformers"
    monkeypatch.setattr(rs, "_ARCH", "gfx1151")
    monkeypatch.setenv(swap.STOCK_EXPERTS_ENV, "transformers")
    assert swap.stock_experts_mode("cuda") == "transformers"
    monkeypatch.setattr(rs, "_ARCH", "gfx1102")
    monkeypatch.setenv(swap.STOCK_EXPERTS_ENV, "gemv")
    assert swap.stock_experts_mode("cuda") == "gemv" and swap.stock_experts_mode("cpu") == "transformers"
    monkeypatch.setenv(swap.STOCK_EXPERTS_ENV, "gemm")
    with pytest.raises(ValueError, match="DRINKME_STOCK_EXPERTS"):
        swap.stock_experts_mode("cuda")
    mod = _cpu_experts()

    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = mod

    tree = Parent()
    assert swap.install_stock_experts(tree, "cpu", "gemv") == 0
    assert swap.install_stock_experts(tree, "cuda", "transformers") == 0
    assert tree.experts is mod
    assert swap.experts_impl(mod, "gemv") == "gemv" and swap.experts_impl(mod, "transformers") == "grouped_mm"


INTERP_SCRIPT = r'''
import numpy as np
import torch
from tests.test_moe_experts import _packs, _skeleton_experts
from drinkme.codec.swap import make_experts
from drinkme.codec.swap_experts import make_experts_twin

E, H, I, k = 6, 512, 64, 2
packs, (gu, dn) = _packs(E, H, I)
comp = make_experts(_skeleton_experts(E, H, I, k), packs, "cpu")
bf = lambda u, s: torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16).view(*s)
W = {"gate_up_proj": bf(gu, (E, 2 * I, H)), "down_proj": bf(dn, (E, H, I))}
twin = make_experts_twin(_skeleton_experts(E, H, I, k), W, comp.gate_up_proj["widths"],
                         {p: getattr(comp, p)["rx_launch"] for p in W}, "cpu")
stock = _skeleton_experts(E, H, I, k).to_empty(device="cpu")
for p, w in W.items():
    stock._parameters[p] = torch.nn.Parameter(w.clone(), requires_grad=False)
g = torch.Generator().manual_seed(3)
eq = lambda a, b: a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
for T in (1, 3):
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.softmax(torch.randn(T, k, generator=g), -1).to(torch.bfloat16)
    with torch.no_grad():
        ref = stock(x, idx, w)
        dec = comp._forward(x, idx, w, "decode")
        print("CASE twin", T, eq(dec, twin._forward(x, idx, w, "decode")))
        print("CASE prefill", T, eq(comp._forward(x, idx, w, "prefill"), ref))
        print("CASE cpu", T, eq(comp._forward(x, idx, w, "cpu"), ref))
        print("CASE twin-prefill", T, eq(twin._forward(x, idx, w, "prefill"), ref))
        rel = float((dec.float() - ref.float()).abs().max() / ref.float().abs().max())
        print("CASE near", T, rel < 2e-2, rel)
        if T > 1:
            one = torch.cat([comp._forward(x[t:t + 1], idx[t:t + 1], w[t:t + 1], "decode") for t in range(T)])
            print("CASE per-token", T, eq(dec, one))
'''


def test_the_routes_under_the_interpreter():
    """The decode route's kernels on the CPU (TRITON_INTERPRET=1): bitwise
    its twin at the same launches, each token of a T = 3 call bitwise its
    T = 1 call, near transformers' forward (the GEMVs' summation order is
    the only difference); the prefill and CPU routes, and the twin's
    prefill, bitwise transformers' forward over the same bytes."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    env.pop(swap_experts.PREFILL_MIN_ENV, None)
    r = subprocess.run([sys.executable, "-c", INTERP_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=1200, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 2 * 5 + 1, r.stdout
    failed = [c for c in cases if c[2] != "True"]
    assert not failed, failed


GROUPED_SCRIPT = r'''
import numpy as np
import torch
from tests.test_moe_experts import _packs
from drinkme.codec import radix_ops as ro
from drinkme.codec.swap import to_device_radix, to_device_twin
E, H, I, k = 4, 512, 64, 2
ROW = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=True)
g = torch.Generator().manual_seed(9)
bf = lambda u, s: torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16).view(*s)
# the plan: chunks of at most 2 of each expert's run, (first sorted position, expert), -1 past the last
ids = torch.tensor([[3, 1], [1, 4], [3, 1], [1, 5], [1, 3]], dtype=torch.int64)
sid, order, chunks, nch, m = ro.grouped_plan(ids, 6, 2)
print("CASE plan", sid.tolist() == [1, 1, 1, 1, 1, 3, 3, 3, 4, 5],
      order.tolist() == [1, 2, 5, 6, 8, 0, 4, 9, 3, 7],
      chunks.view(-1, 2)[:, 0].tolist() == [0, 2, 4, 5, 7, 8, 9, -1], nch == ro.grouped_chunks_bound(10, 6, 2))
# the fused route with the shared slot, in fp32 (the interpreter rounds bf16 toward zero), against
# the fused per-pair kernels; its twin of the same launch bitwise
S = E + 1
packs, (gu, dn) = _packs(S, H, I, seed=7)
rec = {p: {**to_device_radix(packs[p], "cpu"), "rx_launch": ROW} for p in packs}
tw = {"gate_up_proj": {**to_device_twin(bf(gu, (S * 2 * I, H)), (3, 8), "cpu"), "rx_launch": ROW},
      "down_proj": {**to_device_twin(bf(dn, (S * H, I)), (3, 8), "cpu"), "rx_launch": ROW}}
T = 5
x = torch.randn(T, H, generator=g) * 0.5
idv = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).contiguous()
idv[1] = idv[0]
w = torch.softmax(torch.randn(T, k, generator=g), -1)
sg = torch.randn(T, generator=g)
h = ro.experts_gate_up(rec["gate_up_proj"], x, idv, k, I, E, True, torch.float32)
ref = ro.experts_down(rec["down_proj"], h, idv, w, sg, k, H, E, torch.float32)
got = ro.experts_grouped(rec["gate_up_proj"], rec["down_proj"], x, idv, w, sg, k, I, H, E, torch.float32, 2)
twin = ro.experts_grouped(tw["gate_up_proj"], tw["down_proj"], x, idv, w, sg, k, I, H, E, torch.float32, 2)
rel = ((got.double() - ref.double()).abs().max() / ref.abs().max()).item()
print("CASE fused-shared", rel < 1e-5, torch.equal(got, twin))
# the unfused rows: x by token into sorted rows, x sorted into pair rows, one row a program or two,
# against the per-pair row-group GEMV's rows
T = 4
x = torch.randn(T, H, generator=g) * 0.5
idv = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).contiguous()
plan = ro.grouped_plan(idv, E, 2)
pp = ro.gemv_groups(rec["gate_up_proj"], x, idv.reshape(-1), 2 * I, k * 2 * I, torch.float32).view(T * k, 2 * I)
hh = torch.randn(T * k, I, generator=g)
yp = ro.gemv_groups(rec["down_proj"], hh, idv.reshape(-1), H, H, torch.float32).view(T * k, H)
for two in (False, True):
    gr = ro.gemv_grouped(rec["gate_up_proj"], x, plan, 2 * I, k, False, True, False, torch.float32, None, two)
    yr = ro.gemv_grouped(rec["down_proj"], hh[plan[1]], plan, H, 1, True, False, False, torch.float32, None, two)
    rel2 = ((gr.double() - pp[plan[1]].double()).abs().max() / pp.abs().max()).item()
    rel3 = ((yr.double() - yp.double()).abs().max() / yp.abs().max()).item()
    print("CASE rows", two, rel2 < 1e-5, rel3 < 1e-5)
'''


def test_the_grouped_route_under_the_interpreter():
    """radix_ops' grouped route (codec/swap_experts.py, THE GROUPED ROUTE) on
    the CPU (TRITON_INTERPRET=1): the plan's chunk table on a hand-checked
    case; the fused route with the shared slot against the fused per-pair
    kernels (fp32), chunks of 2, and its twin of the same launch bitwise;
    gemv_grouped's rows (x by token into sorted rows, x sorted into pair
    rows, one row a program or two) against the per-pair row-group GEMV's."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    r = subprocess.run([sys.executable, "-c", GROUPED_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=1200, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert [c[0] for c in cases] == ["plan", "fused-shared", "rows", "rows"], r.stdout
    assert all(set(c[1:] if c[0] != "rows" else c[2:]) == {"True"} for c in cases), cases


# ------------------------------------------- the loader's tree (CPU) ---

@pytest.fixture(scope="module")
def toy_pack(tmp_path_factory):
    from tests.test_moe_pack import _pack, _snapshot

    root = str(tmp_path_factory.mktemp("moe-experts"))
    snap = _snapshot(root)
    fused = write_qwen3_moe_toy(snap, layout="per_expert", sharded=True)
    return snap, _pack(snap, os.path.join(root, "pack")), fused


def _compressed(snap, pack_dir, device="cpu"):
    from tests.test_moe_pack import COMMIT, REPO, _resolver

    from drinkme.serving import checkpoint
    from drinkme.serving.engines import build_compressed_model

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        model, *_ = build_compressed_model(REPO, COMMIT, pack_dir, device=device, snap=snap)
    return model


def test_decode_read_bytes_counts_k_of_E_of_each_record(toy_pack):
    """k/E of each record's rows (payload words, directory, schedule) and
    its palette whole, into packed_bytes; the stock tree reads k/E of the
    bf16 parameters."""
    from drinkme import arms

    snap, pack_dir, fused = toy_pack
    comp = _compressed(snap, pack_dir)
    got = arms.decode_read_bytes(comp)
    E, K = MOE["E"], MOE["K"]
    want = 0
    for m in comp.modules():
        if isinstance(m, swap_experts.CompressedExperts):
            for p in m.records().values():
                rows = int(p["NW"]) * 4 + p["rx_offsets"].numel() * 4 + p["rx_schedule"].numel() * 2
                want += rows * K // E + p["rx_palette"].numel() * 4
    linears = sum(v.numel() * v.element_size() for m in comp.modules()
                  if arms.linear_kind(m) == "drinkme_codec"
                  for key in arms._CODEC_PLANE_KEYS + arms._CODEC_TABLE_KEYS
                  if torch.is_tensor(v := m.p.get(key)))
    assert got["counts"]["compressed_experts"] == 2
    assert "bf16_experts" not in got["counts"]
    assert got["packed_bytes"] == linears + want
    # k/E of the records: far below the bf16 experts' k/E, above a tenth of it
    bf16 = sum(2 * b.size for b in fused.values()) * K // E
    assert bf16 // 10 < want < bf16


def _plan(snap, pack_dir):
    """arms.twin_plan off the compressed loader's stats for the toy pack."""
    from tests.test_moe_pack import COMMIT, REPO, _resolver

    from drinkme import arms
    from drinkme.serving import checkpoint
    from drinkme.serving.engines import build_compressed_model

    stats = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        build_compressed_model(REPO, COMMIT, pack_dir, device="cpu", snap=snap,
                               on_tensor=lambda name, pack: stats.append(arms.pack_stat(name, pack)))
    return arms.twin_plan(stats)


def test_the_twin_arm_serves_its_experts_as_the_twin_of_their_records(toy_pack):
    """arms.twin_experts: each experts module whose records the compressed
    arm's plan names becomes make_experts_twin over its own streamed bf16
    parameters (views), at the expert twin rows; on the CPU route that is
    transformers' forward over the same bytes, so the tree's logits equal
    the stock tree's bit for bit. A plan naming records of a module the tree
    does not hold as bf16 experts is refused."""
    from tests.test_moe_pack import COMMIT, IDS, REPO

    from drinkme import arms
    from drinkme.codec.radix_schedule import select_twin_expert

    snap, pack_dir, _ = toy_pack
    plan = _plan(snap, pack_dir)
    assert {n for n in plan if n.endswith(("gate_up_proj", "down_proj")) and ".experts." in n + "."}
    stock = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
    twin = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
    assert arms.twin_experts(twin, plan, "cpu") == 2
    for L in (0, 2):
        te = twin.model.layers[L].mlp.experts
        assert isinstance(te, swap_experts.CompressedExperts)
        assert te.tensor_codecs == {"gate_up_proj": "twin", "down_proj": "twin"}
        assert te.down_proj["rx_launch"] == select_twin_expert(te.H, te.I, 1024, (3, 8)).as_dict()
    with torch.no_grad():
        assert torch.equal(twin(IDS).logits, stock(IDS).logits)
    got = arms.decode_read_bytes(twin)
    assert got["counts"]["twin_experts"] == 2 and "bf16_experts" not in got["counts"]
    with pytest.raises(ValueError, match="not a bf16 experts module"):
        arms.twin_experts(twin, plan, "cpu")  # its experts are twins now


def test_the_stock_experts_route_counts_as_raw_bf16(toy_pack):
    """decode_read_bytes over the stock arm's experts under the gemv route
    (make_experts_stock): k/E of the same bf16 bytes as the bf16 module,
    into raw_linear_bytes, counted as stock_experts."""
    from tests.test_moe_pack import COMMIT, REPO

    from drinkme import arms

    snap, _, _ = toy_pack
    stock = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
    want = arms.decode_read_bytes(stock)
    for L in (0, 2):
        mlp = stock.model.layers[L].mlp
        mlp.experts = swap_experts.make_experts_stock(mlp.experts, "cpu")
    got = arms.decode_read_bytes(stock)
    assert got["counts"]["stock_experts"] == want["counts"]["bf16_experts"] == 2
    assert "bf16_experts" not in got["counts"]
    assert (got["raw_linear_bytes"], got["packed_bytes"]) == (want["raw_linear_bytes"], want["packed_bytes"])


def test_the_in_memory_compressed_arm_refuses_packable_experts(tmp_path):
    """No --pack-dir: the in-memory arm packs Linears only, so over a tree
    whose experts pack as records it refuses by name (arms) — as bench
    refuses the menu row before any arm loads; a dense tree passes."""
    from transformers import AutoConfig

    from drinkme import arms, bench, exitcodes
    from drinkme.suggest import MODELS

    write_qwen3_moe_toy(str(tmp_path / "moe"))
    write_dense_toy(str(tmp_path / "dense"))
    moe = arms.skeleton(AutoConfig.from_pretrained(str(tmp_path / "moe")))
    with pytest.raises(exitcodes.Usage, match="--pack-dir"):
        arms.refuse_in_memory_experts("toy/moe", moe)
    arms.refuse_in_memory_experts("toy/dense", arms.skeleton(AutoConfig.from_pretrained(str(tmp_path / "dense"))))
    row = next(m for m in MODELS if m.model_type == "qwen3_moe")
    with pytest.raises(exitcodes.Usage, match="drinkme pack --model Qwen/Qwen3-30B-A3B-Instruct-2507"):
        bench._run_point(None, row, "torch", {})


def test_the_boot_line_names_each_route_per_experts_family(toy_pack):
    snap, pack_dir, _ = toy_pack
    comp = _compressed(snap, pack_dir)
    lines = swap_experts.describe_routes(comp, "cpu")
    assert len(lines) == 1
    assert lines[0].startswith("[drinkme] experts: 2 x CompressedExperts over Qwen3MoeExperts (E 12;")
    assert "gate_up 64x1024 radix" in lines[0] and "down 1024x32 radix" in lines[0]
    assert "cpu" in lines[0]


@pytest.mark.parametrize("target,env,want", [
    ("sm80", None, (True, 200)),        # GROUPED_TARGET_PREFILL_MIN's qwen3_moe on the A100
    ("gfx1151", None, (True, 2400)),    # GROUPED_PREFILL_MIN's qwen3_moe
    ("sm89", None, (False, 128)),       # no grouped route there: PREFILL_MIN_TOKENS
    ("sm89", "1", (True, 2400)),        # DRINKME_EXPERTS_GROUPED=1: any target, the family's switch
    ("gfx1151", "0", (False, 128)),
    ("gfx1151", "x", (False, 128)),     # malformed: off here; route_kernels refuses it by name
])
def test_the_boot_line_names_the_grouped_switch(toy_pack, monkeypatch, target, env, want):
    """The experts boot line prints before route_kernels sets the grouped
    route on the modules, so it takes the route's decision ahead of time:
    on a target and family where the route is on, the family's switch
    (200 on sm80, 2400 for qwen3_moe on gfx1151), not PREFILL_MIN_TOKENS."""
    from drinkme.codec import radix_schedule

    snap, pack_dir, _ = toy_pack
    comp = _compressed(snap, pack_dir)
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    monkeypatch.delenv(swap_experts.PREFILL_MIN_ENV, raising=False)
    if env is None:
        monkeypatch.delenv(swap_experts.GROUPED_ENV, raising=False)
    else:
        monkeypatch.setenv(swap_experts.GROUPED_ENV, env)
    rocm = target.startswith("gfx")
    monkeypatch.setattr(radix_schedule, "_BACKEND_FAMILY", "rocm" if rocm else "cuda")
    monkeypatch.setattr(radix_schedule, "_ARCH", target if rocm else "")
    monkeypatch.setattr(swap_experts, "_SM", "" if rocm else target)
    mods = [m for m in comp.modules() if isinstance(m, swap_experts.CompressedExperts)]
    assert mods and not any(m.grouped for m in mods)  # route_kernels has not run
    assert {swap_experts.boot_route(m, "cuda") for m in mods} == {want}
    # the line itself (the per-tensor launch description stubbed: a CPU tree has none)
    monkeypatch.setattr(swap_experts, "_ops", lambda: types.SimpleNamespace(_args=lambda p: (0,)))
    row = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, shape_class="square",
               family="sip", box_class="cuda", source="table")
    for m in mods:
        for param in m.params:
            monkeypatch.setitem(getattr(m, param), "rx_launch", row)
    (line,) = swap_experts.describe_routes(comp, "cuda")
    grouped, switch = want
    assert f"decode T<{switch} " in line and f"prefill T>={switch} " in line
    assert ("the grouped route from T=3" in line) == grouped
    # the stock arm's modules never take the route
    monkeypatch.setattr(swap_experts.CompressedExperts, "stock", lambda self: True)
    assert {swap_experts.boot_route(m, "cuda") for m in mods} == {(False, 128)}


# ------------------------------------------------------------- GPU lane ---

IDS = torch.tensor([[3, 17, 5, 60, 22, 9, 41, 2, 33, 11, 7, 50, 1, 4, 63, 30]])


def _stock(snap, device):
    from tests.test_moe_pack import COMMIT, REPO

    from drinkme import arms

    return arms.load_stock_streaming(REPO, COMMIT, device=device, snap=snap)


def _pair(model, L):
    return model.model.layers[L].mlp.experts


def _gpu_toy(tmp_path_factory, name, layout="fused", **shape):
    from tests.test_moe_pack import _pack, _snapshot

    root = str(tmp_path_factory.mktemp(name))
    snap = _snapshot(root)
    write_qwen3_moe_toy(snap, layout=layout, sharded=layout == "per_expert", **shape)
    return snap, _pack(snap, os.path.join(root, "pack"))


@pytest.fixture(scope="module", params=["toy", "toy-per-expert", "real-down-width"])
def gpu_trees(request, tmp_path_factory):
    """(compressed tree, stock tree) on the device, both routed as serve
    routes them (the stable router on each): the toy in both on-disk
    layouts (per expert across three shards, as Qwen3-30B-A3B ships; and
    fused), and a fused toy at the real down width."""
    if not torch.cuda.is_available():
        pytest.skip("the GPU lane (docs/testing.md)")
    from drinkme.serving.kernel_route import route_kernels

    shape = {} if request.param.startswith("toy") else dict(E=8, K=2, I=768)
    layout = "per_expert" if request.param == "toy-per-expert" else "fused"
    snap, pack_dir = _gpu_toy(tmp_path_factory, request.param, layout, **shape)
    comp, stock = _compressed(snap, pack_dir, "cuda"), _stock(snap, "cuda")
    # the stock tree's experts stay transformers' own (grouped_mm), the
    # reference these tests hold the routes to; the gemv stock route has its
    # own test below
    with pytest.MonkeyPatch.context() as mp:
        from drinkme.codec.swap import STOCK_EXPERTS_ENV

        mp.setenv(STOCK_EXPERTS_ENV, "transformers")
        for m in (comp, stock):
            route_kernels(m, "cuda")
    yield request.param, comp, stock, snap, pack_dir
    del comp, stock
    torch.cuda.empty_cache()


def _inputs(ex, T, seed):
    g = torch.Generator().manual_seed(seed)
    E, k = ex.num_experts, ex.config.num_experts_per_tok
    x = (torch.randn(T, ex.H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).cuda()
    w = torch.softmax(torch.randn(T, k, generator=g), -1).to(torch.bfloat16).cuda()
    return x, idx, w


def _twin_of(ce, se):
    """The raw twin of compressed experts `ce` over the stock module `se`'s
    weights at ce's launches, routed as ce is (its grouped and fused flags)."""
    from drinkme.codec.experts import FUSED_PARAMS

    with torch.device("meta"):
        sk = type(se)(se.config)
    twin = swap_experts.make_experts_twin(
        sk, {p: getattr(se, p) for p in FUSED_PARAMS}, ce.gate_up_proj["widths"],
        {p: getattr(ce, p)["rx_launch"] for p in FUSED_PARAMS}, "cuda")
    twin.grouped, twin.fused = ce.grouped, ce.fused
    return twin


@gpu_gate
def test_gpu_decode_route_is_its_twin_bitwise_and_per_token(gpu_trees):
    """At every T the decode side serves (1, an MTP verify's 2..8, a short
    prefill chunk: the per-pair, union or grouped route as the module is
    routed), the compressed experts equal the raw twin of the same
    launches and routes bit for bit, and each token of a T > 1 call its own
    one-token call of the same route."""
    from drinkme.codec.radix_ops import DECODER_SIP_LEAN, _args

    name, comp, stock, *_ = gpu_trees
    for L in (0, 2):
        ce, se = _pair(comp, L), _pair(stock, L)
        twin = _twin_of(ce, se)
        if name == "real-down-width":
            assert _args(ce.down_proj)[-1] == DECODER_SIP_LEAN  # C = 768: lean on ROCm and CUDA
        for T in (1, 2, 5, 8, 12):
            x, idx, w = _inputs(ce, T, seed=T + 10 * L)
            with torch.no_grad():
                a = ce._forward(x, idx, w, "decode")
                b = twin._forward(x, idx, w, "decode")
            assert torch.equal(a, b), (name, L, T)
            if T > 1:
                grouped = ce.grouped and T >= swap_experts.GROUPED_MIN_TOKENS
                one = (lambda t: ce._decode_grouped(x[t:t + 1], idx[t:t + 1], w[t:t + 1])) if grouped else \
                    (lambda t: ce._forward(x[t:t + 1], idx[t:t + 1], w[t:t + 1], "decode"))
                with torch.no_grad():
                    one = torch.cat([one(t) for t in range(T)])
                assert torch.equal(a, one), (name, L, T)


@gpu_gate
def test_gpu_grouped_route_is_its_twin_and_does_not_depend_on_its_chunks(gpu_trees):
    """The grouped route (THE GROUPED ROUTE: route_kernels sets it on the
    device's codec experts where grouped_wanted) at T = 3..300, chunks of
    the served size and of 2: bitwise its raw twin at the same launches;
    bitwise itself at either chunk size and token by token (a pair's dot
    products do not depend on which pairs share its chunk); and near the
    per-pair route (the two differ in each dot product's summation order
    only)."""
    name, comp, stock, *_ = gpu_trees
    for L in (0, 2):
        ce, se = _pair(comp, L), _pair(stock, L)
        assert ce.grouped == swap_experts.grouped_wanted("cuda", ce.config.model_type)
        assert not se.__dict__.get("grouped")
        twin = _twin_of(ce, se)
        for T in (3, 8, 40, 300):
            x, idx, w = _inputs(ce, T, seed=300 + T + L)
            with torch.no_grad():
                a = ce._decode_grouped(x, idx, w)
                assert torch.equal(a, twin._decode_grouped(x, idx, w)), (name, L, T)
                assert torch.equal(a, ce._decode_grouped(x, idx, w, maxm=2)), (name, L, T)
                one = torch.cat([ce._decode_grouped(x[t:t + 1], idx[t:t + 1], w[t:t + 1]) for t in range(T)])
                assert torch.equal(a, one), (name, L, T)
                was = ce.grouped
                ce.grouped = False
                try:
                    pair = ce._decode(x, idx, w)
                finally:
                    ce.grouped = was
            scale = pair.float().abs().amax(-1, keepdim=True).clamp_min(1e-6)
            assert float(((a.float() - pair.float()).abs() / scale).max()) < 2e-2, (name, L, T)


@gpu_gate
def test_gpu_grouped_route_against_the_per_pair_route_at_real_widths():
    """On the device, bf16, at the Qwen3.5 MoE's expert shapes (gate_up
    [2 x 512, 2048], down [2048, 512], the shared slot) and at Nemotron 3.5
    Lightning's ragged ones (up [1856, 2688], down [2688, 1856]): the
    grouped route at T = 3..150 as close to a float64 reference as the
    per-pair route is, at each row's scale (the same roundings; each dot
    product's summation order is the grouped kernel's), and its twin of the
    same launch bitwise its radix records."""
    from drinkme.codec import radix_ops
    from drinkme.codec import radix_pack as rp
    from drinkme.codec.swap import to_device_radix, to_device_twin
    from tests.fixtures import realistic_bf16_bits

    ROW = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=True)
    g = torch.Generator().manual_seed(6)

    def records(R1, C1, R2, C2, S):
        bits = {"a": realistic_bf16_bits(S * R1, C1, seed=1).astype(np.uint16),
                "b": realistic_bf16_bits(S * R2, C2, seed=2).astype(np.uint16)}
        rec = {k: {**to_device_radix(rp.pack_array_radix(v, "sip"), "cuda"), "rx_launch": ROW}
               for k, v in bits.items()}
        bf = {k: torch.from_numpy(v.view(np.int16)).view(torch.bfloat16).cuda() for k, v in bits.items()}
        tw = {k: {**to_device_twin(bf[k], (3, 8), "cuda"), "rx_launch": ROW} for k in bf}
        return rec, tw, {k: v.double() for k, v in bf.items()}

    # the gated family with the shared slot: experts_grouped against the fused per-pair kernels
    E, H, I, k = 32, 2048, 512, 8
    rec, tw, W = records(2 * I, H, H, I, E + 1)
    Wgu, Wdn = W["a"].view(E + 1, 2 * I, H), W["b"].view(E + 1, H, I)
    for T in (3, 8, 40, 150):
        x = (torch.randn(T, H, generator=g) * 0.5).to("cuda", torch.bfloat16)
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
        ids[1:, :2] = ids[0, :2]  # two experts every token shares
        ids = ids.cuda().contiguous()
        w = torch.softmax(torch.randn(T, k, generator=g), -1).to("cuda", torch.bfloat16)
        sg = torch.randn(T, generator=g).to("cuda", torch.bfloat16)
        h = radix_ops.experts_gate_up(rec["a"], x, ids, k, I, E, True)
        pair = radix_ops.experts_down(rec["b"], h, ids, w, sg, k, H, E)
        got = [radix_ops.experts_grouped(r["a"], r["b"], x, ids, w, sg, k, I, H, E) for r in (rec, tw)]
        assert torch.equal(got[0], got[1]), T
        ref = torch.zeros(T, H, dtype=torch.float64, device="cuda")
        for t in range(T):
            slots = [(int(e), float(w[t, s])) for s, e in enumerate(ids[t])]
            slots.append((E, float(torch.sigmoid(sg[t].double()))))
            for e, wt in slots:
                gg, uu = Wgu[e, :I] @ x[t].double(), Wgu[e, I:] @ x[t].double()
                ref[t] += wt * (Wdn[e] @ (gg / (1 + torch.exp(-gg)) * uu))
        scale = ref.abs().amax(-1, keepdim=True)
        err_pair = ((pair.double() - ref).abs() / scale).max().item()
        err_grouped = ((got[0].double() - ref).abs() / scale).max().item()
        assert err_grouped <= 1.25 * err_pair + 1e-3 and err_grouped < 0.02, (T, err_grouped, err_pair)
    # the ragged rows (a whole block and a partial one): gemv_grouped's rows against float64 per pair
    E, H, I, k = 8, 2688, 1856, 6
    rec, tw, W = records(I, H, H, I, E)
    for T in (3, 40):
        x = (torch.randn(T, H, generator=g) * 0.5).to("cuda", torch.bfloat16)
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).cuda().contiguous()
        hh = (torch.randn(T * k, I, generator=g) * 0.5).to("cuda", torch.bfloat16)
        plan = radix_ops.grouped_plan(ids, E)
        up = [radix_ops.gemv_grouped(r["a"], x, plan, I, k, False, False, False) for r in (rec, tw)]
        dn = [radix_ops.gemv_grouped(r["b"], hh[plan[1]], plan, H, 1, True, False, False) for r in (rec, tw)]
        assert torch.equal(up[0], up[1]) and torch.equal(dn[0], dn[1]), T
        Wup, Wd = W["a"].view(E, I, H), W["b"].view(E, H, I)
        flat = ids.reshape(-1)
        ref_up = torch.stack([Wup[int(e)] @ x[p // k].double() for p, e in enumerate(flat)])
        ref_dn = torch.stack([Wd[int(e)] @ hh[p].double() for p, e in enumerate(flat)])
        for got, ref in ((up[0], ref_up), (dn[0], ref_dn)):
            err = ((got.double() - ref).abs() / ref.abs().amax(-1, keepdim=True)).max().item()
            assert err < 8e-3, (T, err)  # one bf16 rounding of each output, at most


@gpu_gate
def test_gpu_prefill_route_is_the_stock_module_bitwise(gpu_trees):
    name, comp, stock, *_ = gpu_trees
    ce, se = _pair(comp, 0), _pair(stock, 0)
    for T in (1, 7, 70):
        x, idx, w = _inputs(ce, T, seed=100 + T)
        with torch.no_grad():
            assert torch.equal(ce._forward(x, idx, w, "prefill"), se(x, idx, w)), (name, T)


def _kl_top1(lc, ls):
    p = torch.log_softmax(ls.float(), -1)
    q = torch.log_softmax(lc.float(), -1)
    kl = (p.exp() * (p - q)).sum(-1)
    return float(kl.mean()), float(kl.max()), float((lc.argmax(-1) == ls.argmax(-1)).float().mean())


def _stock_with_twin_experts(stock):
    """`stock` with each experts module served by the twin GEMV over its own
    bf16 parameters at the twin's own launch rows (make_experts_twin,
    launches None: radix_schedule.select_twin): a legitimate BF16 forward
    in another summation order — the GEMV's, where stock's is hipBLASLt's
    grouped GEMM. Returns the restore list."""
    from drinkme.codec.experts import FUSED_PARAMS

    saved = []
    for layer in stock.model.layers:
        se = getattr(layer.mlp, "experts", None)
        if se is None:
            continue
        with torch.device("meta"):
            sk = type(se)(se.config)
        layer.mlp.experts = swap_experts.make_experts_twin(
            sk, {p: getattr(se, p) for p in FUSED_PARAMS}, (3, 8), None, "cuda")
        saved.append((layer.mlp, se))
    return saved


@gpu_gate
def test_gpu_logits_prefill_route_bitwise_stock_decode_route_agrees(gpu_trees, monkeypatch):
    """The whole model: with the transient route forced (every Linear at M
    = 16 is F.linear over the same bytes, the experts transformers' own
    forward) the compressed logits equal the stock arm's bit for bit. On
    the decode route (the per-pair GEMVs) they are judged as the MoE parity
    gate judges an MoE arm, against a BF16 noise floor measured here: stock
    against its own raw experts through the twin GEMV at the twin's own
    rows (the floor "stock vs twin"; transformers' eager-vs-grouped_mm
    floor is exactly 0 on these toys: at k = 2 the bf16 index_add_ rounds
    as the fp32 sum does, over the same GEMMs). The decode route keeps
    stock's top-1 wherever the floor does, and its mean KL to stock is at
    most twice the floor's."""
    name, comp, stock, *_ = gpu_trees
    ids = IDS.cuda()
    with torch.no_grad():
        ls = stock(ids).logits
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 1)
        lp = comp(ids).logits
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
        ld = comp(ids).logits
        saved = _stock_with_twin_experts(stock)
        try:
            lt = stock(ids).logits
        finally:
            for mlp, se in saved:
                mlp.experts = se
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
    assert torch.equal(lp, ls), name
    floor_mean, floor_max, floor_top1 = _kl_top1(lt[0], ls[0])
    kl_mean, kl_max, top1 = _kl_top1(ld[0], ls[0])
    print(f"{name}: decode route vs stock: top-1 {top1:.3f}, KL mean {kl_mean:.2e} max {kl_max:.2e}; "
          f"floor (twin GEMV vs grouped_mm): top-1 {floor_top1:.3f}, KL mean {floor_mean:.2e} "
          f"max {floor_max:.2e}")
    assert top1 >= floor_top1, (name, top1, floor_top1)
    assert kl_mean <= 2 * floor_mean, (name, kl_mean, floor_mean)


@gpu_gate
def test_gpu_stock_experts_route_is_the_twin_gemv_over_its_own_parameters(gpu_trees):
    """route_kernels under the box's stock experts route: where it is "gemv"
    (gfx1151), each bf16 experts module of a stock tree becomes
    make_experts_stock over its own parameters, no copy. Its decode route is
    bitwise the raw twin GEMV at the same launches over the same bytes, and
    its prefill route bitwise transformers' forward (here: the compressed
    module's prefill route, itself bitwise the stock module's)."""
    from drinkme.codec.experts import FUSED_PARAMS
    from drinkme.codec.swap import experts_impl, stock_experts_mode
    from drinkme.serving.kernel_route import route_kernels

    name, comp, _, snap, _ = gpu_trees
    stock = _stock(snap, "cuda")
    mode = stock_experts_mode("cuda")
    ptrs = {p: getattr(_pair(stock, 0), p).data_ptr() for p in FUSED_PARAMS}
    rec = route_kernels(stock, "cuda")
    assert rec["stock_experts"] == experts_impl(stock, mode)
    if mode != "gemv":
        assert isinstance(_pair(stock, 0), torch.nn.Module) and not isinstance(
            _pair(stock, 0), swap_experts.CompressedExperts)
        pytest.skip(f"this box's stock experts route is {rec['stock_experts']}")
    for L in (0, 2):
        se, ce = _pair(stock, L), _pair(comp, L)
        assert isinstance(se, swap_experts.CompressedExperts)
        assert se.tensor_codecs == {p: "stock" for p in FUSED_PARAMS}
        if L == 0:
            assert {p: getattr(se, p)["weight"].data_ptr() for p in FUSED_PARAMS} == ptrs
        with torch.device("meta"):
            sk = type(se._stock)(se.config)
        twin = swap_experts.make_experts_twin(
            sk, {p: getattr(se, p)["weight"].view(se._shape(p)) for p in FUSED_PARAMS}, (3, 8),
            {p: getattr(se, p)["rx_launch"] for p in FUSED_PARAMS}, "cuda")
        for T in (1, 5):
            x, idx, w = _inputs(se, T, seed=7 * T + L)
            with torch.no_grad():
                assert torch.equal(se._forward(x, idx, w, "decode"), twin._forward(x, idx, w, "decode")), \
                    (name, L, T)
                assert torch.equal(se._forward(x, idx, w, "prefill"), ce._forward(x, idx, w, "prefill")), \
                    (name, L, T)
    del stock
    torch.cuda.empty_cache()


@gpu_gate
def test_gpu_twin_arm_at_the_served_rows_is_the_compressed_arm_bitwise(gpu_trees, monkeypatch):
    """The bench's twin arm (arms.load_twin_streaming: RadixTwinLinear and
    the experts' twin over raw bf16) built at the compressed tensors' own
    launch rows (DRINKME_TWIN_SCHEDULE=served) computes the compressed arm's
    logits bit for bit, on the decode route over a prompt and over greedy
    steps at T = 1: compression changes the bytes read, not one bit of the
    arithmetic. At the twin's own rows (the bench's) it is another summation
    order."""
    from tests.test_moe_pack import COMMIT, REPO, _resolver

    from drinkme import arms
    from drinkme.codec import radix_schedule as rs
    from drinkme.serving import checkpoint
    from drinkme.serving.kernel_route import route_kernels

    name, comp, _, snap, pack_dir = gpu_trees
    monkeypatch.setenv(rs.TWIN_ENV, "served")
    monkeypatch.setattr(checkpoint, "snapshot_dir", _resolver(snap))
    twin, _ = arms.load_twin_streaming(REPO, COMMIT, "cuda", snap=snap, plan=_plan(snap, pack_dir))
    route_kernels(twin, "cuda")
    for L in (0, 2):
        assert _pair(twin, L).tensor_codecs == {"gate_up_proj": "twin", "down_proj": "twin"}
        for p in ("gate_up_proj", "down_proj"):
            assert getattr(_pair(twin, L), p)["rx_launch"] == getattr(_pair(comp, L), p)["rx_launch"]
    monkeypatch.setattr(swap_experts, "_PREFILL_MIN", 0)
    try:
        for model in (comp, twin):
            ids, past, rows = IDS.cuda(), None, []
            with torch.no_grad():
                for _ in range(4):
                    out = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    rows.append(out.logits[0, -1].clone())
                    ids = torch.cat([ids, out.logits[:, -1:].argmax(-1)], -1)
            model._rows = rows
        for a, b in zip(comp._rows, twin._rows):
            assert torch.equal(a, b), name
    finally:
        monkeypatch.setattr(swap_experts, "_PREFILL_MIN", None)
        del comp._rows
    del twin
    torch.cuda.empty_cache()
