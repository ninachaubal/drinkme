"""`environment.engine` names the kernels.

One grammar, slashes between segments, each segment starting with its
noun, greppable by segment; every kernel segment is `<noun> <impl>[ <version>]`:

    drinkme <semver> / torch <version>[+<accel tag>] / deltanet <fla <ver> | torch | none> / conv <fla <ver> | torch | none> / narrow-gemv <triton | torch> / stock-gemv <mv | linear | triton> / raw-gemv <twin | stock>
    drinkme <semver> / mlx <version>

The kernel segments are composed from the routing record — every arm
routed alike or no record exists, so there is ONE answer per record — and
parse back to it (bench.parse_engine). `raw.<arm>_routing` stays as the
per-arm detail. The lexicon and docs/bench.md carry the grammar; the
lexicon's `raw` description names the routing among raw's contents.
CPU only: the routing record comes from route_kernels on the toy hybrid
(deltanet torch) and on a dense tree (deltanet none).
"""

from __future__ import annotations

import json
import pathlib

import pytest
import torch

from drinkme import __version__, arms, bench
from drinkme.publish import validate as V
from drinkme.serving import deltanet, deltanet_conv
from drinkme.serving.kernel_route import route_kernels
from test_serving_mtp import _cfg

ROOT = pathlib.Path(__file__).resolve().parents[1]
GRAMMAR_TORCH = ("drinkme <semver> / torch <version>[+<accel tag>] / deltanet "
                 "<fla <ver> | torch | none> / conv <fla <ver> | torch | none> "
                 "/ narrow-gemv <triton | torch> / stock-gemv <mv | linear | triton> / raw-gemv <twin | stock>")
GRAMMAR_MLX = "drinkme <semver> / mlx <version>"
# the routing record's fields the torch string carries for a tree without Mamba2 mixers
ROUTED = ("deltanet_kernel", "deltanet_conv", "narrow_gemv", "stock_gemv", "raw_gemv")
SEVEN = ROUTED[:5]  # the seven-segment form's


@pytest.fixture
def toy_routing(monkeypatch):
    """route_kernels on the hybrid toy on the CPU: the torch reference, the
    narrow GEMV allowed, nothing adopted — the recurrence global put back
    afterwards (it is process-wide)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    monkeypatch.delenv(deltanet.ENV, raising=False)
    monkeypatch.delenv(deltanet_conv.ENV, raising=False)
    monkeypatch.delenv("DRINKME_NARROW_GEMV", raising=False)
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(_cfg()).eval()
    mods = deltanet.deltanet_modules(model)
    modeling = deltanet._modeling_module(mods[0])
    before = getattr(modeling, deltanet.NAME)
    before_conv = getattr(modeling, deltanet_conv.NAME)
    try:
        yield route_kernels(model, "cpu")
    finally:
        setattr(modeling, deltanet.NAME, before)
        setattr(modeling, deltanet_conv.NAME, before_conv)


# ------------------------------------------------------------- the grammar --


def test_the_string_composes_from_the_routing_record_and_parses_back(toy_routing):
    # conv torch: the toy hybrid on CPU (deltanet_conv.route falls back off-CUDA); no
    # Mamba2 mixers, so no mamba_prefill key
    assert toy_routing == {"deltanet_kernel": "torch", "deltanet_conv": "torch", "narrow_gemv": True, "narrow_count": 0,
                           "stock_gemv": "linear", "raw_gemv": "stock"}
    # the seven-segment form: no decode segment, so none of the segments after it
    s = bench.engine_string("torch", "2.12.0+rocm7.1", toy_routing)
    assert s == (f"drinkme {__version__} / torch 2.12.0+rocm7.1 / deltanet torch "
                "/ conv torch / narrow-gemv triton / stock-gemv linear / raw-gemv stock")
    p = bench.parse_engine(s)
    assert p["drinkme"] == __version__
    assert p["runtime"] == "torch" and p["runtime_version"] == "2.12.0+rocm7.1"
    assert {k: p[k] for k in SEVEN} == {k: toy_routing[k] for k in SEVEN} and "mamba_prefill" not in p
    s = bench.engine_string("torch", "2.12.0+rocm7.1", toy_routing, decode="eager")
    assert s.endswith(" / raw-gemv stock / decode eager")
    p = bench.parse_engine(s)
    assert {k: p[k] for k in ROUTED} == {k: toy_routing[k] for k in ROUTED}
    assert "mamba_prefill" not in p

    # conv none: a dense tree has no DeltaNet layers, and both segments say none; no Mamba2
    # mixers either, so it writes no mamba-prefill segment
    dense = route_kernels(torch.nn.Linear(4, 4), "cpu")
    assert dense["deltanet_conv"] == "none" and "mamba_prefill" not in dense
    s = bench.engine_string("torch", "2.12.0+cu128", dense, decode="eager")
    assert s == (f"drinkme {__version__} / torch 2.12.0+cu128 / deltanet none / conv none / narrow-gemv triton"
                 " / stock-gemv linear / raw-gemv stock / decode eager")
    p = bench.parse_engine(s)
    assert p["deltanet_kernel"] == "none" and p["deltanet_conv"] == "none" and "mamba_prefill" not in p

    # conv fla: fla carries its version in every segment it runs; the GEMV knob off is torch's
    # F.linear; gfx1151's stock GEMV is torch.mv and its raw GEMV the twin's kernel
    fla = {"deltanet_kernel": "fla", "deltanet_conv": "fla", "narrow_gemv": False, "narrow_count": 0,
           "stock_gemv": "mv", "raw_gemv": "twin"}
    s = bench.engine_string("torch", "2.12.0a0+rocm7.13.0a20260411", fla, fla_version="0.5.2")
    assert s == (f"drinkme {__version__} / torch 2.12.0a0+rocm7.13.0a20260411 / "
                 "deltanet fla 0.5.2 / conv fla 0.5.2 / narrow-gemv torch / stock-gemv mv / raw-gemv twin")
    p = bench.parse_engine(s)
    assert p["deltanet_kernel"] == "fla" and p["fla_version"] == "0.5.2"
    assert p["deltanet_conv"] == "fla"
    assert p["narrow_gemv"] is False and p["stock_gemv"] == "mv" and p["raw_gemv"] == "twin"

    # conv fla beside the torch recurrence: the conv segment alone carries fla's version
    mixed = {"deltanet_kernel": "torch", "deltanet_conv": "fla", "narrow_gemv": True, "narrow_count": 2,
             "stock_gemv": "linear", "raw_gemv": "stock"}
    s = bench.engine_string("torch", "2.12.0+rocm7.1", mixed, fla_version="0.5.2")
    assert s == (f"drinkme {__version__} / torch 2.12.0+rocm7.1 / "
                 "deltanet torch / conv fla 0.5.2 / narrow-gemv triton / stock-gemv linear / raw-gemv stock")
    p = bench.parse_engine(s)
    assert (p["deltanet_kernel"], p["deltanet_conv"], p["fla_version"]) == ("torch", "fla", "0.5.2")


def test_the_engine_string_refuses_a_routing_dict_with_no_deltanet_conv():
    """A routing dict route_kernels always fills in; a record must not
    silently say `conv torch` for a run that never routed the convolution."""
    with pytest.raises(ValueError, match="deltanet_conv"):
        bench.engine_string("torch", "2.12.0", {"deltanet_kernel": "torch",
                                                "narrow_gemv": True, "narrow_count": 0, "stock_gemv": "linear",
                                                "raw_gemv": "stock"})


def test_the_engine_string_names_the_stock_gemv_or_refuses():
    """The stock GEMV is the sixth segment, read off route_kernels'
    stock_gemv, whose values are swap.STOCK_GEMV_MODES (triton among them:
    gfx1151's stock GEMV, the twin's kernel); a routing dict without it,
    or with another value, writes no string."""
    from drinkme.codec.swap import STOCK_GEMV_MODES

    assert set(bench.STOCK_GEMV_IMPLS) == set(STOCK_GEMV_MODES) == {"linear", "mv", "triton"}
    base = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 0,
            "raw_gemv": "stock"}
    for mode in STOCK_GEMV_MODES:
        s = bench.engine_string("torch", "2.12.0", dict(base, stock_gemv=mode))
        assert s.endswith(f" / narrow-gemv triton / stock-gemv {mode} / raw-gemv stock")
        assert bench.parse_engine(s)["stock_gemv"] == mode
    with pytest.raises(ValueError, match="stock_gemv"):
        bench.engine_string("torch", "2.12.0", base)
    with pytest.raises(ValueError, match="stock_gemv"):
        bench.engine_string("torch", "2.12.0", dict(base, stock_gemv="tunableop"))
    p = bench.parse_engine("drinkme 1.0.0 / torch 2.12.0+rocm7.13 / deltanet fla 0.5.2 / conv fla 0.5.2"
                           " / narrow-gemv triton / stock-gemv triton / raw-gemv twin / decode eager")
    assert p["stock_gemv"] == "triton" and p["raw_gemv"] == "twin" and p["narrow_gemv"] is True


def test_the_engine_string_names_the_raw_gemv_or_refuses():
    """A codec tree's raw Linears' one-row call is the last segment, read
    off route_kernels' raw_gemv, whose values are swap.RAW_GEMV_MODES; a
    routing dict without it, or with another value, writes no string."""
    from drinkme.codec.swap import RAW_GEMV_MODES

    assert set(bench.RAW_GEMV_IMPLS) == set(RAW_GEMV_MODES)
    base = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 0,
            "stock_gemv": "mv"}
    for mode in RAW_GEMV_MODES:
        s = bench.engine_string("torch", "2.12.0", dict(base, raw_gemv=mode))
        assert s.endswith(f" / stock-gemv mv / raw-gemv {mode}")
        assert bench.parse_engine(s)["raw_gemv"] == mode
    with pytest.raises(ValueError, match="raw_gemv"):
        bench.engine_string("torch", "2.12.0", base)
    with pytest.raises(ValueError, match="raw_gemv"):
        bench.engine_string("torch", "2.12.0", dict(base, raw_gemv="narrow"))


def test_the_mlx_form_and_the_segments_are_greppable():
    s = bench.engine_string("mlx", "0.32.2")
    assert s == f"drinkme {__version__} / mlx 0.32.2"
    p = bench.parse_engine(s)
    assert p == {"drinkme": __version__, "runtime": "mlx", "runtime_version": "0.32.2"}
    # every segment starts with its noun: a grep for the noun finds the segment
    for s in (bench.engine_string("mlx", "0.32.2"),
              bench.engine_string("torch", "2.12.0", {"deltanet_kernel": "torch", "deltanet_conv": "torch",
                                                      "narrow_gemv": True, "narrow_count": 3,
                                                      "stock_gemv": "mv", "raw_gemv": "twin"})):
        segments = s.split(" / ")
        assert segments[0].startswith("drinkme ")
        assert all(seg.split(" ")[0] for seg in segments)
        assert " / " not in "".join(seg for seg in segments)  # the separator is the grammar's own


def test_the_mlx_form_names_an_moe_models_experts_route():
    """On an MoE model the mlx form appends `experts <grouped | transient>`
    (the route the codec arms' experts took below the transient switch), and
    parses back; a dense model's string is the two-segment form as before."""
    for r in bench.MLX_EXPERTS_ROUTES:
        s = bench.engine_string("mlx", "0.32.2", experts=r)
        assert s == f"drinkme {__version__} / mlx 0.32.2 / experts {r}"
        assert bench.parse_engine(s) == {"drinkme": __version__, "runtime": "mlx", "runtime_version": "0.32.2",
                                         "experts_prefill": r}
    assert "experts_prefill" not in bench.parse_engine(bench.engine_string("mlx", "0.32.2"))
    with pytest.raises(ValueError, match="mlx experts route"):
        bench.engine_string("mlx", "0.32.2", experts="pair")  # the torch runtime's per-pair route
    with pytest.raises(ValueError, match="mlx form"):
        bench.engine_string("torch", "2.12.0", {"deltanet_kernel": "none", "deltanet_conv": "none",
                                                "narrow_gemv": True, "stock_gemv": "mv", "raw_gemv": "twin"},
                            experts="grouped")
    for bad in ("drinkme 1.3.0 / mlx 0.32.2 / experts pair", "drinkme 1.3.0 / mlx 0.32.2 / experts",
                "drinkme 1.3.0 / mlx 0.32.2 / experts grouped / decode eager",
                "drinkme 1.3.0 / mlx 0.32.2 / grouped experts"):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


def test_the_mlx_form_names_a_coded_tied_head_last():
    """`head radix` (the compressed arm's tied table coded at load) follows
    the experts segment when there is one, on a dense model alone, and
    parses back; a raw head writes no segment, so every earlier string
    still parses."""
    s = bench.engine_string("mlx", "0.32.2", experts="grouped", head="radix")
    assert s == f"drinkme {__version__} / mlx 0.32.2 / experts grouped / head radix"
    assert bench.parse_engine(s) == {"drinkme": __version__, "runtime": "mlx", "runtime_version": "0.32.2",
                                     "experts_prefill": "grouped", "head": "radix"}
    s = bench.engine_string("mlx", "0.32.2", head="radix")
    assert s == f"drinkme {__version__} / mlx 0.32.2 / head radix"
    assert bench.parse_engine(s) == {"drinkme": __version__, "runtime": "mlx", "runtime_version": "0.32.2",
                                     "head": "radix"}
    assert "head" not in bench.parse_engine(bench.engine_string("mlx", "0.32.2", experts="transient"))
    with pytest.raises(ValueError, match="mlx head"):
        bench.engine_string("mlx", "0.32.2", head="raw")
    with pytest.raises(ValueError, match="mlx form"):
        bench.engine_string("torch", "2.12.0", {"deltanet_kernel": "none", "deltanet_conv": "none",
                                                "narrow_gemv": True, "stock_gemv": "mv", "raw_gemv": "twin"},
                            head="radix")
    for bad in ("drinkme 1.3.0 / mlx 0.32.2 / head radix / experts grouped",
                "drinkme 1.3.0 / mlx 0.32.2 / head raw", "drinkme 1.3.0 / mlx 0.32.2 / head",
                "drinkme 1.3.0 / mlx 0.32.2 / experts grouped / head radix / head radix"):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


def test_the_lexicon_states_the_mlx_forms_experts_and_head_segments():
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    engine = lex["defs"]["environment"]["properties"]["engine"]["description"]
    grammar = (f"{GRAMMAR_MLX}[ / experts <grouped | long | transient>]"
               f"[ / head {' | '.join(bench.MLX_HEAD_IMPLS)}]")
    assert grammar in engine, engine
    assert set(bench.MLX_EXPERTS_ROUTES) == {"grouped", "long", "transient"}


def test_anything_outside_the_grammar_does_not_parse():
    for s in ("drinkme 1.0.0 / torch 2.12.0+rocm7.1",  # the two-segment string, torch
              # five and six segments: every torch string names stock-gemv and raw-gemv
              "drinkme 1.0.0 / torch 2.12.0+rocm7.1 / deltanet fla 0.5.2 / conv fla 0.5.2 / narrow-gemv triton",
              "drinkme 1.0.0 / torch 2.12.0+rocm7.1 / deltanet fla 0.5.2 / conv fla 0.5.2 / narrow-gemv triton"
              " / stock-gemv mv",
              # the four-segment torch form (no conv route named)
              "drinkme 1.0.0 / torch 2.12.0 / deltanet fla 0.5.2 fused / narrow-gemv on",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet fla 0.5.2 / narrow-gemv triton",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet fla / conv fla 0.5.2 / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",  # fla without a version
              "drinkme 1.0.0 / torch 2.12.0 / deltanet fla 0.5.2 / conv fla 0.5.3 / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",  # two flas
              "drinkme 1.0.0 / torch 2.12.0 / deltanet cuda / conv fla 0.5.2 / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv cuda / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",  # conv not fla|torch|none
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv on-ish"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv none"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet torch fused / conv torch / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",  # no adjectives
              "drinkme 1.0.0 / mlx 0.32.2 / metal / extra",
              "torch 2.12.0 / drinkme 1.0.0 / deltanet none / conv none / narrow-gemv triton",
              # a deltanet or conv segment with an adjective, or an fla without its version
              "drinkme 1.0.0 / torch 2.12.0 / deltanet torch reference / conv torch / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet fla 0.5.2 / conv fla / narrow-gemv on"
              " / stock-gemv mv / raw-gemv twin",
              # deltanet/conv disagree on whether the model has DeltaNet layers
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv fla 0.5.2 / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv torch / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet torch / conv none / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet fla 0.5.2 / conv none / narrow-gemv triton"
              " / stock-gemv mv / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv fla / narrow-gemv on"
              " / stock-gemv mv / raw-gemv twin",
              # the stock-gemv segment: only after narrow-gemv, only mv | linear | triton
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv triton"
              " / stock-gemv hipblaslt / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none"
              " / stock-gemv mv / narrow-gemv triton / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv triton"
              " / stock-gemv mv / x y",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv on"
              " / stock-gemv mv / raw-gemv twin",
              # the raw-gemv segment: only after stock-gemv, only twin | stock
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv triton / stock-gemv mv"
              " / raw-gemv triton",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv triton / raw-gemv twin",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv triton / raw-gemv twin"
              " / stock-gemv mv",
              "drinkme 1.0.0 / torch 2.12.0 / deltanet none / conv none / narrow-gemv triton / stock-gemv mv"
              " / raw-gemv twin / x y",
              ""):
        with pytest.raises(ValueError):
            bench.parse_engine(s)
    with pytest.raises(ValueError):
        bench.engine_string("torch", "2.12.0", {"deltanet_kernel": "cuda", "deltanet_conv": "torch",
                                                "narrow_gemv": True, "narrow_count": 0, "stock_gemv": "linear",
                                                "raw_gemv": "stock"})
    with pytest.raises(ValueError):
        bench.engine_string("torch", "2.12.0", {"deltanet_kernel": "torch", "deltanet_conv": "cuda",
                                                "narrow_gemv": True, "narrow_count": 0, "stock_gemv": "linear",
                                                "raw_gemv": "stock"})


# ------------------------------------------------------------- the writer --


def test_the_string_the_bench_writes_parses_back_to_the_routing_record(toy_routing, monkeypatch):
    """bench.run through the real _run_point, the arms stubbed with the
    toy's own routing on every measured arm: environment.engine parses
    back to that record, and raw.<arm>_routing is untouched beside it."""
    from test_bench_record_shape import _build_record, _fake_raw

    raw = _fake_raw()
    for arm in ("stock", "twin", "compressed"):
        raw[f"{arm}_routing"] = dict(toy_routing)
    monkeypatch.setattr("test_bench_record_shape._fake_raw", lambda: raw)
    r = _build_record(monkeypatch)
    p = bench.parse_engine(r["environment"]["engine"])
    assert {k: p[k] for k in ROUTED} == {k: toy_routing[k] for k in ROUTED}
    assert p["runtime"] == "torch" and p["runtime_version"] == torch.__version__
    assert r["environment"]["platform"] in ("cuda", "rocm")
    for arm in ("stock", "twin", "compressed"):
        assert r["raw"][f"{arm}_routing"] == toy_routing
    assert V.validate(bench.lexicon_safe(r)) == []


def test_a_fit_point_reads_the_route_off_the_one_arm_that_ran(monkeypatch):
    from test_bench_record_shape import _build_record, _fake_raw

    raw = _fake_raw()
    for arm in ("stock", "twin"):  # a fit point: only the compressed arm ran and routed
        raw.pop(f"{arm}_routing")
    raw["compressed_routing"] = {"deltanet_kernel": "none", "deltanet_conv": "none",
                                 "narrow_gemv": False, "narrow_count": 0, "stock_gemv": "mv", "raw_gemv": "twin"}
    monkeypatch.setattr("test_bench_record_shape._fake_raw", lambda: raw)
    r = _build_record(monkeypatch)
    p = bench.parse_engine(r["environment"]["engine"])
    assert p["deltanet_kernel"] == "none" and p["deltanet_conv"] == "none" and p["narrow_gemv"] is False
    assert p["stock_gemv"] == "mv" and p["raw_gemv"] == "twin"


def test_arms_that_report_no_route_or_two_routes_make_no_record(monkeypatch):
    """The arms refuse a record whose arms routed differently before bench
    sees it (arms.refuse_unless_routed_alike); bench holds the same line
    at its own boundary, and a torch report with no route at all cannot
    name its kernels."""
    from test_bench_record_shape import _build_record, _fake_raw

    raw = _fake_raw()
    for arm in ("stock", "twin", "compressed"):
        raw.pop(f"{arm}_routing", None)
    monkeypatch.setattr("test_bench_record_shape._fake_raw", lambda: raw)
    with pytest.raises(ValueError, match="routing"):
        _build_record(monkeypatch)
    raw = _fake_raw()
    raw["stock_routing"] = {"deltanet_kernel": "torch", "narrow_gemv": True, "narrow_count": 96}
    raw["twin_routing"] = raw["compressed_routing"] = {"deltanet_kernel": "fla", "narrow_gemv": True,
                                                       "narrow_count": 96}
    monkeypatch.setattr("test_bench_record_shape._fake_raw", lambda: raw)
    with pytest.raises(ValueError, match="alike"):
        _build_record(monkeypatch)


def test_the_mlx_record_writes_the_metal_form(monkeypatch):
    from test_bench_record_shape import _build_record_mlx

    r = _build_record_mlx(monkeypatch)
    assert r["environment"]["engine"] == f"drinkme {__version__} / mlx 0.32.2"
    assert bench.parse_engine(r["environment"]["engine"])["runtime"] == "mlx"
    assert r["environment"]["platform"] == "metal"


# --------------------------------------------------------- the public words --


def test_the_lexicon_carries_the_grammar():
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    engine = lex["defs"]["environment"]["properties"]["engine"]["description"]
    assert GRAMMAR_TORCH in engine and GRAMMAR_MLX in engine, engine
    raw = lex["defs"]["main"]["record"]["properties"]["raw"]["description"]
    assert "routing" in raw, raw


def test_raw_routing_is_untouched_per_arm():
    """The per-arm detail stays where it was: run_arms still assigns
    <arm>_routing for each arm, and bench does not rewrite it."""
    import inspect

    src = inspect.getsource(arms.run_arms)
    for arm in ("stock", "twin", "compressed"):
        assert f'report["{arm}_routing"]' in src, arm


def test_an_moe_record_names_its_stock_experts_after_decode():
    """An MoE tree's routing record carries stock_experts (kernel_route:
    what the stock arm's bf16 experts ran), written as a ninth segment after
    decode and read back; a dense record carries none and keeps eight. The
    impls are swap.STOCK_EXPERTS_MODES' "gemv" and the transformers
    implementations; another value, or no decode segment to follow, writes
    no string."""
    from drinkme.codec.swap import STOCK_EXPERTS_MODES

    assert "gemv" in STOCK_EXPERTS_MODES and set(bench.STOCK_EXPERTS_IMPLS) >= {"gemv", "grouped_mm"}
    base = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 96,
            "stock_gemv": "triton", "raw_gemv": "twin", "moe_router": "stable"}
    dense = bench.engine_string("torch", "2.12.0", base, decode="eager")
    assert dense.endswith(" / raw-gemv twin / decode eager") and "stock_experts" not in bench.parse_engine(dense)
    for impl in bench.STOCK_EXPERTS_IMPLS:
        s = bench.engine_string("torch", "2.12.0", dict(base, stock_experts=impl), decode="eager")
        assert s == f"{dense} / stock-experts {impl}"
        p = bench.parse_engine(s)
        assert p["stock_experts"] == impl and p["decode"] == "eager" and p["raw_gemv"] == "twin"
    with pytest.raises(ValueError, match="stock_experts"):
        bench.engine_string("torch", "2.12.0", dict(base, stock_experts="deepgemm"), decode="eager")
    with pytest.raises(ValueError, match="decode"):
        bench.engine_string("torch", "2.12.0", dict(base, stock_experts="gemv"))
    for bad in (f"{dense} / stock-experts sonic", f"{dense} / experts gemv",
                f"{dense} / stock-experts gemv / x y",
                dense.replace(" / decode eager", "") + " / stock-experts gemv / decode eager"):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


def test_a_fused_record_names_its_fusions_last():
    """kernel_route's "fused" (serving/fusion.py's names that ran, joined by
    "+") is written as the last segment, after decode and after an MoE's
    stock-experts, and read back; a record without it fused nothing and
    keeps its string. The names are fusion.FUSIONS in their order, each once."""
    from drinkme.serving import fusion

    assert bench.FUSED_NAMES == fusion.FUSIONS
    base = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 96,
            "stock_gemv": "triton", "raw_gemv": "twin"}
    dense = bench.engine_string("torch", "2.12.0", base, decode="eager")
    moe = bench.engine_string("torch", "2.12.0", dict(base, stock_experts="gemv"), decode="eager")
    for fused in ("norm", "norm+attn", "attn+moe", "norm+attn+moe+deltanet"):
        for head, extra in ((dense, {}), (moe, {"stock_experts": "gemv"})):
            s = bench.engine_string("torch", "2.12.0", dict(base, fused=fused, **extra), decode="eager")
            assert s == f"{head} / fused {fused}"
            p = bench.parse_engine(s)
            assert p["fused"] == fused and p.get("stock_experts") == extra.get("stock_experts")
    assert "fused" not in bench.parse_engine(moe)
    for bad in ("attn+norm", "norm+norm", "rope", ""):
        if bad:
            with pytest.raises(ValueError, match="fused"):
                bench.engine_string("torch", "2.12.0", dict(base, fused=bad), decode="eager")
    with pytest.raises(ValueError, match="decode"):
        bench.engine_string("torch", "2.12.0", dict(base, fused="norm"))
    for bad in (f"{dense} / fused rope", f"{moe} / fused norm / stock-experts gemv",
                f"{dense} / fused norm / fused attn", f"{dense} / fused attn+norm",
                f"{moe.replace(' / stock-experts gemv', '')} / fused norm / x y"):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


GRAMMAR_MAMBA = "[ / mamba-prefill <fla <ver> | torch>]"


def test_the_mamba_prefill_segment_comes_last_and_parses_back():
    """kernel_route's "mamba_prefill" (serving/mamba_prefill.route: fla or
    torch; absent for a model without Mamba2 mixers, which writes no
    segment) is written after
    decode, after an MoE's stock-experts and after fused, and read back;
    fla carries the version every fla segment carries. It does not pair
    with deltanet / conv: those stay DeltaNet's (deltanet none pairs with
    conv none whatever the Mamba2 prefill ran). Another value, or no
    decode segment to follow, writes no string."""
    base = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 96,
            "stock_gemv": "triton", "raw_gemv": "twin"}
    for extra in ({}, {"stock_experts": "gemv"}, {"fused": "moe+mamba"}, {"stock_experts": "gemv", "fused": "mamba"}):
        head = bench.engine_string("torch", "2.12.0", dict(base, **extra), decode="eager")
        for impl, seg in (("fla", "fla 0.5.2"), ("torch", "torch")):
            s = bench.engine_string("torch", "2.12.0", dict(base, mamba_prefill=impl, **extra),
                                    fla_version="0.5.2", decode="eager")
            assert s == f"{head} / mamba-prefill {seg}"
            p = bench.parse_engine(s)
            assert p["mamba_prefill"] == impl and p["deltanet_conv"] == "none"
            assert p.get("fla_version") == ("0.5.2" if impl == "fla" else None)
            assert p.get("fused") == extra.get("fused") and p.get("stock_experts") == extra.get("stock_experts")
    # beside fla's DeltaNet kernels: one fla, one version
    hybrid = dict(base, deltanet_kernel="fla", deltanet_conv="fla", mamba_prefill="fla")
    s = bench.engine_string("torch", "2.12.0", hybrid, fla_version="0.5.2", decode="eager")
    assert bench.parse_engine(s)["fla_version"] == "0.5.2"
    with pytest.raises(ValueError, match="fla versions"):
        bench.parse_engine(s.replace("mamba-prefill fla 0.5.2", "mamba-prefill fla 0.5.3"))
    # a legacy routing dict's "none" writes no segment: the string is the dense one
    for extra in ({}, {"stock_experts": "gemv"}, {"fused": "moe"}):
        assert (bench.engine_string("torch", "2.12.0", dict(base, mamba_prefill="none", **extra), decode="eager")
                == bench.engine_string("torch", "2.12.0", dict(base, **extra), decode="eager"))
    with pytest.raises(ValueError, match="mamba_prefill"):
        bench.engine_string("torch", "2.12.0", dict(base, mamba_prefill="cuda"), decode="eager")
    with pytest.raises(ValueError, match="decode"):
        bench.engine_string("torch", "2.12.0", dict(base, mamba_prefill="torch"))
    head = bench.engine_string("torch", "2.12.0", dict(base, stock_experts="gemv", fused="moe"), decode="eager")
    for bad in (f"{head} / mamba-prefill fla", f"{head} / mamba-prefill cuda", f"{head} / mamba-prefill",
                f"{head} / mamba-prefill torch / mamba-prefill torch", f"{head} / mamba-prefill none / x y",
                f"{head} / experts grouped / mamba-prefill torch",
                f"{head} / mamba-prefill torch reference",
                head.replace(" / fused moe", " / mamba-prefill torch / fused moe"),
                head.replace(" / stock-experts gemv", " / mamba-prefill torch / stock-experts gemv"),
                head.replace(" / decode eager", " / mamba-prefill torch / decode eager"),
                bench.engine_string("torch", "2.12.0", base) + " / mamba-prefill torch"):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


def test_strings_from_before_the_mamba_prefill_segment_still_parse():
    """A record written before the segment existed (here N4's Lightning
    bench record, verbatim) parses, with no mamba_prefill: it ran the torch
    references."""
    n4 = ("drinkme 1.2.0 / torch 2.12.0a0+rocm7.13.0a20260411 / deltanet none / conv none / narrow-gemv triton"
          " / stock-gemv triton / raw-gemv twin / decode eager / stock-experts gemv / fused moe+mamba")
    p = bench.parse_engine(n4)
    assert p["fused"] == "moe+mamba" and p["stock_experts"] == "gemv" and "mamba_prefill" not in p
    for s in (n4.rsplit(" / ", 1)[0], n4.rsplit(" / ", 2)[0], n4.rsplit(" / ", 3)[0]):
        assert "mamba_prefill" not in bench.parse_engine(s)


def test_strings_written_before_the_mamba_only_segment_still_parse():
    """`mamba-prefill none` was written on every record from the Mamba2
    prefill route's introduction until the segment became Mamba-only; it
    still parses, with or without the experts segment after it."""
    dense = ("drinkme 1.2.0 / torch 2.12.0+cu128 / deltanet none / conv none / narrow-gemv triton"
             " / stock-gemv linear / raw-gemv stock / decode eager")
    for tail, experts in ((" / mamba-prefill none", None), (" / stock-experts gemv / mamba-prefill none", None),
                          (" / stock-experts gemv / mamba-prefill none / experts grouped", "grouped"),
                          (" / stock-experts gemv / fused moe / mamba-prefill none / experts pair", "pair")):
        p = bench.parse_engine(dense + tail)
        assert p["mamba_prefill"] == "none" and p.get("experts_prefill") == experts


def test_the_lexicon_carries_the_mamba_prefill_segment():
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    engine = lex["defs"]["environment"]["properties"]["engine"]["description"]
    assert GRAMMAR_MAMBA in engine and "mamba-prefill is" in engine, engine


GRAMMAR_EXPERTS = "[ / mamba-prefill <fla <ver> | torch>][ / experts <grouped | pair>]"


def test_the_experts_segment_comes_last_on_an_moe_record():
    """kernel_route's "experts_prefill" (an MoE tree's: the route the codec
    arms' experts took below the transient switch, codec/swap_experts.py's
    grouped route or the per-pair GEMVs) is written last, after the
    mamba-prefill segment when the tree has Mamba2 mixers and straight after
    the decode / stock-experts / fused segments when it has none (Qwen3-30B),
    and read back; a dense record carries none. Another value, or no decode
    segment to follow, writes no string; a string with it anywhere else does
    not parse."""
    base = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 96,
            "stock_gemv": "triton", "raw_gemv": "twin"}
    for extra in ({"stock_experts": "gemv"}, {"stock_experts": "gemv", "fused": "norm+attn+moe"},
                  {"stock_experts": "gemv", "fused": "moe+mamba", "mamba_prefill": "fla"}):
        head = bench.engine_string("torch", "2.12.0", dict(base, **extra), fla_version="0.5.2", decode="eager")
        for route in bench.EXPERTS_ROUTES:
            s = bench.engine_string("torch", "2.12.0", dict(base, experts_prefill=route, **extra),
                                    fla_version="0.5.2", decode="eager")
            assert s == f"{head} / experts {route}"
            assert ("mamba-prefill" in s) == ("mamba_prefill" in extra)
            p = bench.parse_engine(s)
            assert p["experts_prefill"] == route and p["stock_experts"] == "gemv"
            assert p.get("mamba_prefill") == extra.get("mamba_prefill") and p.get("fused") == extra.get("fused")
        assert "experts_prefill" not in bench.parse_engine(head)
    assert bench.EXPERTS_ROUTES == ("grouped", "pair")
    with pytest.raises(ValueError, match="experts_prefill"):
        bench.engine_string("torch", "2.12.0", dict(base, experts_prefill="union"), decode="eager")
    with pytest.raises(ValueError, match="decode"):
        bench.engine_string("torch", "2.12.0", dict(base, experts_prefill="grouped"))
    head = bench.engine_string("torch", "2.12.0", dict(base, stock_experts="gemv", fused="moe",
                                                       mamba_prefill="torch"), decode="eager")
    for bad in (f"{head} / experts union", f"{head} / experts", f"{head} / experts grouped / experts pair",
                f"{head} / experts grouped / x y", f"{head} / experts-prefill grouped",
                head.replace(" / mamba-prefill torch", " / experts grouped / mamba-prefill torch"),
                head.replace(" / fused moe", " / experts grouped / fused moe"),
                head.replace(" / stock-experts gemv", " / experts grouped / stock-experts gemv")):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


def test_the_longest_moe_string_fits_the_lexicon():
    """The lexicon caps environment.engine at its maxLength: the longest
    string a menu MoE model writes on gfx1151 (Qwen3.6-35B-A3B's: fla's
    DeltaNet kernels, four fusions, the experts segment, ROCm torch's long
    version) fits, with a two-digit drinkme minor to spare (231 of 256), and so
    does Lightning's, the longest now: no DeltaNet, but fla's mamba-prefill
    segment with its version (234 of 256)."""
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    cap = lex["defs"]["environment"]["properties"]["engine"]["maxLength"]
    routing = {"deltanet_kernel": "fla", "deltanet_conv": "fla", "narrow_gemv": True, "narrow_count": 120,
               "stock_gemv": "triton", "raw_gemv": "twin", "stock_experts": "gemv",
               "fused": "norm+attn+moe+deltanet", "experts_prefill": "grouped"}
    s = bench.engine_string("torch", "2.12.0a0+rocm7.13.0a20260411", routing, fla_version="0.5.2",
                            decode="eager").replace(f"drinkme {__version__}", "drinkme 1.10.0")
    assert len(s) <= cap, (len(s), s)
    assert bench.parse_engine(s)["experts_prefill"] == "grouped"
    lightning = {"deltanet_kernel": "none", "deltanet_conv": "none", "narrow_gemv": True, "narrow_count": 96,
                 "stock_gemv": "triton", "raw_gemv": "twin", "stock_experts": "gemv", "fused": "moe+mamba",
                 "mamba_prefill": "fla", "experts_prefill": "grouped"}
    s = bench.engine_string("torch", "2.12.0a0+rocm7.13.0a20260411", lightning, fla_version="0.5.2",
                            decode="eager").replace(f"drinkme {__version__}", "drinkme 1.10.0")
    assert len(s) <= cap and s.endswith(" / mamba-prefill fla 0.5.2 / experts grouped"), (len(s), s)
    assert bench.parse_engine(s)["mamba_prefill"] == "fla"
    # a non-Mamba MoE (Qwen3-30B-A3B) writes no mamba-prefill segment
    qwen = {k: v for k, v in lightning.items() if k != "mamba_prefill"} | {"fused": "norm+attn+moe"}
    s = bench.engine_string("torch", "2.12.0a0+rocm7.13.0a20260411", qwen, decode="eager")
    assert s.endswith(" / stock-experts gemv / fused norm+attn+moe / experts grouped") and "mamba" not in s


def test_the_ngram_segment_comes_last_and_parses_back():
    """kernel_route's "ngram_table" (a tree with an n-gram table:
    ngram_table.live's answer) is written last, after the qsa segment, as
    `ngram mapped|device`, and read back; a string without it (any other
    model, and a Qwen4 record from before the segment) still parses and has
    no ngram_table. Another value, or no decode segment to follow, writes no
    string; the segment anywhere but last, or misspelt, does not parse."""
    from drinkme.serving import ngram_layout

    assert set(bench.NGRAM_PLACEMENTS) == set(ngram_layout.PLACEMENTS)
    base = {"deltanet_kernel": "fla", "deltanet_conv": "fla", "narrow_gemv": True, "narrow_count": 0,
            "stock_gemv": "triton", "raw_gemv": "twin", "moe_router": "stable", "stock_experts": "gemv",
            "experts_prefill": "grouped", "qsa": "batched"}
    head = bench.engine_string("torch", "2.12.0", base, fla_version="0.5.2", decode="eager")
    assert head.endswith(" / experts grouped / qsa batched") and "ngram_table" not in bench.parse_engine(head)
    for where in bench.NGRAM_PLACEMENTS:
        s = bench.engine_string("torch", "2.12.0", dict(base, ngram_table=where), fla_version="0.5.2",
                                decode="eager")
        assert s == f"{head} / ngram {where}"
        p = bench.parse_engine(s)
        assert p["ngram_table"] == where and p["qsa"] == "batched" and p["experts_prefill"] == "grouped"
        # the segment follows whatever precedes it; it needs no qsa segment
        bare = {k: v for k, v in base.items() if k not in ("qsa", "experts_prefill", "stock_experts")}
        s = bench.engine_string("torch", "2.12.0", dict(bare, ngram_table=where), fla_version="0.5.2",
                                decode="eager")
        assert s.endswith(f" / decode eager / ngram {where}") and bench.parse_engine(s)["ngram_table"] == where
    with pytest.raises(ValueError, match="ngram_table"):
        bench.engine_string("torch", "2.12.0", dict(base, ngram_table="host"), decode="eager")
    with pytest.raises(ValueError, match="decode"):
        bench.engine_string("torch", "2.12.0", dict(base, ngram_table="mapped"))
    for bad in (f"{head} / ngram host", f"{head} / ngram", f"{head} / ngram mapped / ngram device",
                f"{head} / ngram mapped / x y", f"{head} / ngram-table mapped", f"{head} / ngram mapped extra",
                head.replace(" / qsa batched", " / ngram mapped / qsa batched"),
                head.replace(" / experts grouped", " / ngram mapped / experts grouped")):
        with pytest.raises(ValueError):
            bench.parse_engine(bad)


def test_arms_that_held_the_ngram_table_differently_write_no_record():
    """A stock arm that holds the table on the device (--stock-loader
    from_pretrained always does) beside a compressed arm that mapped it:
    arms.refuse_unless_routed_alike refuses the record, each arm's placement
    and the knob that pins it in the message."""
    from drinkme import exitcodes

    rec = {"deltanet_kernel": "torch", "deltanet_conv": "torch", "narrow_gemv": True, "narrow_count": 0,
           "stock_gemv": "linear", "raw_gemv": "stock", "qsa": "batched"}
    arms.refuse_unless_routed_alike("toy", {"stock": dict(rec, ngram_table="mapped"),
                                            "compressed": dict(rec, ngram_table="mapped")})
    with pytest.raises(exitcodes.Refused) as e:
        arms.refuse_unless_routed_alike("toy", {"stock": dict(rec, ngram_table="device"),
                                                "compressed": dict(rec, ngram_table="mapped")})
    assert "stock deltanet torch" in str(e.value) and ", ngram device;" in str(e.value)
    assert str(e.value).count("ngram mapped") == 1 and "DRINKME_NGRAM_TABLE" in str(e.value)


def test_the_longest_qwen4_string_with_its_ngram_segment_fits_the_lexicon():
    """Qwen4-35B-A3B (qwen4_moe: DeltaNet layers, MoE experts, a QSA
    indexer, an n-gram table) with the ngram segment, every segment at its
    longest value the family can take, fits the lexicon's maxLength, as
    test_the_longest_moe_string_fits_the_lexicon measures the menu's
    (Lightning's, 234: no menu model has an n-gram table, so none gains the
    segment). The longest values: fla's DeltaNet kernels with fla's version,
    ROCm torch's long version, a two-digit drinkme minor, every stock-experts
    impl, both experts routes, both qsa routes, both placements; decode
    eager only (the CUDA-graph step refuses a QSA cache, serving/
    cudagraph.py); fused at most `moe` (the norm, attn, deltanet and mamba
    fusions bind by class and know no Qwen4 class, which the toy shows;
    moe binds through the experts on an accelerator, as on gfx1151 on
    2026-12-06), and no mamba-prefill. Beside it, the string the routes of
    the 2026-12-06 gate on gfx1151 compose (its `[qwen4] stock routes:`
    line: deltanet fla, stock gemv triton, raw gemv twin, stock experts
    gemv, fused moe, experts prefill pair, qsa batched)."""
    import itertools

    from drinkme.serving import fusion
    from tests.qwen4_toys import tiny_qwen4_exp

    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    cap = lex["defs"]["environment"]["properties"]["engine"]["maxLength"]
    assert cap == 256
    for family in ("qwen4_moe", "qwen4_exp"):
        model, _cfg = tiny_qwen4_exp(family=family)
        for name in ("norm", "attn", "deltanet", "mamba"):
            install, _undo = fusion._ROUTES[name]
            assert install(model) == 0, (family, name)

    def string(fused=None, **routing):
        rec = {"narrow_gemv": True, "narrow_count": 0, "moe_router": "stable", **routing}
        if fused:
            rec["fused"] = fused
        return bench.engine_string("torch", "2.12.0a0+rocm7.13.0a20260411", rec, fla_version="0.5.2",
                                   decode="eager").replace(f"drinkme {__version__}", "drinkme 1.10.0")

    longest = max((string(deltanet_kernel=k, deltanet_conv=c, narrow_gemv=n, stock_gemv=sg, raw_gemv=rg,
                          fused=f, stock_experts=se, experts_prefill=ep, qsa=q, ngram_table=t)
                   for k, c, n, sg, rg, f, se, ep, q, t in itertools.product(
                       ("fla", "torch"), ("fla", "torch"), (True, False), bench.STOCK_GEMV_IMPLS,
                       bench.RAW_GEMV_IMPLS, (None, "moe"), bench.STOCK_EXPERTS_IMPLS,
                       bench.EXPERTS_ROUTES, bench.QSA_ROUTES, bench.NGRAM_PLACEMENTS)), key=len)
    assert len(longest) <= cap and bench.parse_engine(longest)["ngram_table"] in bench.NGRAM_PLACEMENTS, \
        (len(longest), longest)
    gfx1151 = string(deltanet_kernel="fla", deltanet_conv="fla", stock_gemv="triton", raw_gemv="twin",
                     fused="moe", stock_experts="gemv", experts_prefill="pair", qsa="batched",
                     ngram_table="mapped")
    assert gfx1151.endswith(" / stock-experts gemv / fused moe / experts pair / qsa batched / ngram mapped")
    print(f"Qwen4-35B-A3B's longest: {len(longest)} of {cap}: {longest}")
    print(f"Qwen4-35B-A3B on the 2026-12-06 gfx1151 routes: {len(gfx1151)} of {cap}: {gfx1151}")


def test_the_lexicon_carries_the_experts_segment():
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    engine = lex["defs"]["environment"]["properties"]["engine"]["description"]
    assert GRAMMAR_EXPERTS in engine and "experts, on an MoE model only, is" in engine, engine


def test_the_lexicon_carries_the_qsa_segment():
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    engine = lex["defs"]["environment"]["properties"]["engine"]["description"]
    assert "[ / qsa <batched | reference>][ / ngram" in engine, engine
    assert "qsa, on a Qwen4 model only (qwen4_exp or qwen4_moe), is" in engine, engine


def test_the_lexicon_carries_the_ngram_segment():
    lex = json.loads((ROOT / "lexicons" / "wtf.petrichor.drinkme.measurement.json").read_text())
    engine = lex["defs"]["environment"]["properties"]["engine"]["description"]
    assert "[ / ngram <mapped | device>]]` for the torch runtime" in engine, engine
    assert "ngram, on a model with a PLE n-gram table only (qwen4_exp or qwen4_moe), written last, is" in engine, engine
