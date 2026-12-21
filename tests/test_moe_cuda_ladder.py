"""bench/moe_cuda_ladder.py's pure parts: the rungs, the knobs each sets,
where two greedy runs part and the per-rung summary. The ladder itself runs on
a CUDA card (bench/modal_grouped_k1.py plan "ladder")."""

from __future__ import annotations

import importlib.util
import os

import pytest

pytest.importorskip("torch")

from drinkme import bench  # noqa: E402
from drinkme.serving import fusion  # noqa: E402

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "moe_cuda_ladder.py")


@pytest.fixture(scope="module")
def ladder():
    spec = importlib.util.spec_from_file_location("moe_cuda_ladder", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_rungs_cross_fused_with_the_bench_steps(ladder):
    assert set(ladder.LADDER_FUSIONS) == set(fusion.FUSIONS)  # a rung binds those the tree has
    assert {step for _f, step in ladder.RUNGS.values()} == set(bench.DECODE_STEPS)
    assert sorted(ladder.RUNGS.values()) == sorted((f, s) for f in (False, True) for s in bench.DECODE_STEPS)
    assert next(iter(ladder.RUNGS)) == "eager-unfused"  # the first rung is the eager, unfused CUDA decode


def test_a_rung_sets_every_ladder_knob(ladder):
    assert ladder.fusion_env(True) == {fusion.ENV[n]: "1" for n in ladder.LADDER_FUSIONS}
    assert ladder.fusion_env(False) == {fusion.ENV[n]: "0" for n in ladder.LADDER_FUSIONS}


def test_first_part_and_summary(ladder):
    assert ladder.first_part([1, 2, 3], [1, 2, 3]) is None
    assert ladder.first_part([1, 2, 3], [1, 9, 3]) == 1
    assert ladder.first_part([1, 2], [1, 2, 3]) == 2
    rows = [{"rung": "a", "samples": [1.0, 3.0]}, {"rung": "a", "samples": [2.0]}, {"rung": "b", "samples": [5.0]}]
    assert ladder.summarize(rows) == {"a": 2.0, "b": 5.0}


def test_set_warps_copies_each_row_and_puts_it_back(ladder):
    shared = {"gemv_tiles": 0, "gemv_warps": 4}
    recs = [{"rx_launch": shared}, {"rx_launch": shared}, {}]
    saved = ladder.set_warps(recs, 1)
    assert [r["rx_launch"]["gemv_warps"] for r in recs] == [1, 1, 1]
    assert shared == {"gemv_tiles": 0, "gemv_warps": 4}  # the shared row is not edited in place
    assert recs[0]["rx_launch"]["gemv_tiles"] == 0
    ladder.set_warps(recs, None, saved)
    assert recs[0]["rx_launch"] is shared and recs[1]["rx_launch"] is shared and recs[2]["rx_launch"] is None
