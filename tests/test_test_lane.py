"""The suite's lanes (tests/conftest.py, docs/testing.md): DRINKME_TEST_LANE
refuses a run whose box is the other lane, and every run names its lane in
its last lines. Each case is a fresh pytest over this file alone, collection
only, with the accelerator hidden, so the answers are the same on every host."""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pytest(lane: str, *args: str, **extra_env: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "DRINKME_TEST_LANE": lane, "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.path.join(ROOT, "src"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           **extra_env}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args,
                           os.path.join("tests", os.path.basename(__file__))],
                          capture_output=True, text=True, cwd=ROOT, env=env, timeout=300)


def _collect(lane: str) -> subprocess.CompletedProcess:
    return _pytest(lane, "--collect-only")


def test_the_gpu_lane_refuses_a_box_with_no_accelerator_visible():
    # judged by the output: a ROCm torch can exit 0 after a failure
    r = _collect("gpu")
    assert "DRINKME_TEST_LANE=gpu, but torch sees no accelerator" in r.stderr, r.stdout + r.stderr
    assert "tests collected" not in r.stdout


def test_the_cpu_lane_runs_and_names_itself():
    r = _collect("cpu")
    assert "tests collected" in r.stdout, r.stdout + r.stderr
    assert "drinkme lane: cpu (torch sees no CUDA or ROCm device" in r.stdout


def test_an_unknown_lane_is_refused():
    assert "DRINKME_TEST_LANE='tpu': expected cpu, gpu or unset" in _collect("tpu").stderr


def test_a_pytest_a_test_starts_is_not_held_to_the_lane():
    """The lane is the run's own: tests/test_mlx_tests_collect_without_torch.py
    starts a pytest with torch blocked, which a GPU lane's variable would
    refuse. Run with the probe set, this test is that inner run's view."""
    if os.environ.get("DRINKME_LANE_PROBE"):
        assert "DRINKME_TEST_LANE" not in os.environ
        return
    r = _pytest("cpu", "-k", "is_not_held_to_the_lane", DRINKME_LANE_PROBE="1")
    assert "1 passed" in r.stdout, r.stdout + r.stderr
