"""bench/modal_moe_plan.py, the plan, price model and spend cap of the 1.3.0
MoE CUDA sweep, and that the Modal driver (bench/modal_grouped_k1.py, read as
source: `modal` is not a dependency of the suite) agrees with it. Nothing here
touches Modal."""

from __future__ import annotations

import ast
import importlib.util
import os
import re

import pytest

from drinkme.codec.experts import EXPERT_FAMILIES
from drinkme.suggest import MODELS

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")


@pytest.fixture(scope="module")
def mp():
    spec = importlib.util.spec_from_file_location("modal_moe_plan", os.path.join(BENCH, "modal_moe_plan.py"))
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["modal_moe_plan"] = mod  # dataclasses resolves string annotations through it
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def driver_src():
    with open(os.path.join(BENCH, "modal_grouped_k1.py")) as f:
        return f.read()


def _literal(src: str, name: str):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not assigned")


def test_the_models_are_exactly_the_menus_moe_rows(mp):
    menu = {m.name: m.model_type for m in MODELS if m.model_type in EXPERT_FAMILIES}
    assert set(mp.NOT_SWEPT) <= set(menu), "NOT_SWEPT names a row that is not a menu MoE row"
    assert {m.name: m.family for m in mp.MODELS} == {k: v for k, v in menu.items() if k not in mp.NOT_SWEPT}


def test_every_call_fits_its_timeout_with_startup(mp):
    for tier in ("core", "all"):
        for c in mp.calls(tier=tier):
            assert c.est_s + mp.STARTUP_S < mp.TIMEOUT, c.name


def test_dependencies_name_earlier_calls(mp):
    seen = set()
    for c in mp.calls():
        assert set(c.after) <= seen, c.name
        seen.add(c.name)


def test_a_family_is_gated_once_and_bitpin_runs_once(mp):
    cs = mp.calls()
    k1 = [c for c in cs if "k1-switch" in c.steps]
    assert [c.model for c in k1] == ["NVIDIA-Nemotron-3.5-Lightning-30B-A3B", "Qwen3.6-35B-A3B"]
    assert sum("bitpin" in c.steps for c in cs) == 1
    assert not any("k1-switch" in c.steps or "bitpin" in c.steps for c in mp.calls(tier="core"))


def test_prices_are_the_listed_ones_and_cpu_alone_is_tripled(mp):
    assert mp.PRICE_GPU["A100-80GB"] == 0.000747
    gpu = 0.000747 + 8 * 0.0000131 + 48 * 0.00000222
    assert mp.rate_gpu_call() == pytest.approx(gpu)
    assert mp.rate_cpu_call() == pytest.approx(3 * (16 * 0.0000131 + 64 * 0.00000222))
    e = mp.estimate()
    assert e["usd"] == pytest.approx(e["gpu_usd"] + e["cpu_usd"])
    assert e["stress_usd"] == pytest.approx(3 * e["usd"])
    assert e["usd"] < e["worst_usd"]


def test_the_dry_run_prints_without_a_cap_and_says_whether_the_estimate_fits(mp, capsys):
    assert mp.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "A100-80GB" in out and "non-preemptible" in out and "estimate: $" in out
    est = mp.estimate()["usd"]
    assert "DOES NOT FIT" in mp.format_plan(cap=est - 1) and "fits" in mp.format_plan(cap=est + 1)


def test_the_ledger_stops_spawning_and_trips_the_cap(mp):
    c = mp.calls()[1]  # a GPU call
    led = mp.Ledger(cap=c.worst_usd() + 1)
    assert led.may_start(c, 0.0)
    led.start("a", c.rate(), 0.0)
    assert not led.may_start(c, 0.0)  # the running call can still add its whole timeout
    assert not led.over(100)
    t = (led.cap / c.rate()) + 1
    assert led.over(t)
    cost = led.finish("a", 600.0)
    assert cost == pytest.approx((600 + mp.STARTUP_S) * c.rate()) and led.accrued(600.0) == cost


def test_the_driver_agrees_with_the_plan(mp, driver_src):
    assert _literal(driver_src, "GPU") == mp.GPU
    assert _literal(driver_src, "TIMEOUT") == mp.TIMEOUT
    plans, expand = set(_literal(driver_src, "PLANS")), _literal(driver_src, "SWEEP_EXPAND")
    for c in mp.calls():
        for word in c.steps:
            assert set(expand.get(word, [word])) <= plans, word
    gpu = re.search(r"@app\.function\(image=image, gpu=GPU, cpu=(\d+), memory=(\d+) \* 1024", driver_src)
    cpu = re.search(r"@app\.function\(image=image, cpu=(\d+), memory=(\d+) \* 1024[^)]*nonpreemptible=True", driver_src)
    assert (int(gpu[1]), int(gpu[2])) == (mp.GPU_CALL["cpu"], mp.GPU_CALL["mem_gib"])
    assert (int(cpu[1]), int(cpu[2])) == (mp.CPU_CALL["cpu"], mp.CPU_CALL["mem_gib"])


def test_the_driver_stops_the_app_with_yes_and_spawns_instead_of_running(driver_src):
    assert '"app", "stop", "--yes"' in driver_src
    assert ".spawn(" in driver_src and "modal run" not in driver_src.replace("`modal run`", "")
    gpu_fn = driver_src[driver_src.index("gpu=GPU, cpu="):].split("\n", 2)[0:2]
    assert "nonpreemptible" not in " ".join(gpu_fn)  # Modal refuses it on a GPU function


def test_the_llama_ruler_converts_the_menus_snapshot(driver_src):
    """The llama plan's conversion runs under the image's own python, so the
    driver copies each model's repo and revision: they are the menu's (the
    K1 model's among them), and the image is a pinned upstream build (a tag
    with its build number, never a moving one)."""
    llama = _literal(driver_src, "LLAMA_MODELS")
    assert _literal(driver_src, "MODEL") in llama
    rows = {m.name: m for m in MODELS}
    for name, (repo, revision) in llama.items():
        assert (repo, revision) == (rows[name].hf_repo, rows[name].revision), name
    assert re.fullmatch(r"ghcr\.io/ggml-org/llama\.cpp:full-cuda(1[23])?-b\d+", _literal(driver_src, "LLAMA_IMAGE"))
    flags = _literal(driver_src, "LLAMA_BENCH_FLAGS").split()
    assert flags[flags.index("-p") + 1] == "512" and flags[flags.index("-fa") + 1] == "on"


def test_the_cuda_perf_plans_are_driver_plans(driver_src):
    plans = _literal(driver_src, "PLANS")
    new = ("ladder", "graph-gate", "parity-cuda", "pack-gulp", "gate-gulp", "llama",
           "graph-gate-decode", "ladder-compressed", "parity-cuda-verify")  # the last three: cuda-families
    assert set(new) <= set(plans)
    for p in new:
        assert f'plan == "{p}"' in driver_src, p
    # the CUDA arm is a new agreement arm: the 10-27 run's "compressed" arm
    # (route off, unfused) is on the volume and an arm resumes by name
    assert '"--name", "cuda-defaults"' in driver_src


def test_every_report_names_the_arm_it_gates(driver_src):
    """moe_agreement report judges ARM_CONFIGS plus --arms; a --gate-arm it
    did not load is INCOMPLETE (11-01: the cuda-defaults report, re-run with
    --arms). Every report step that gates an arm outside ARM_CONFIGS names it."""
    for m in re.finditer(r'"--gate-arm", "([a-z-]+)"', driver_src):
        arm = m.group(1)
        if arm == "compressed":
            continue
        window = driver_src[max(0, m.start() - 400):m.start()]
        listed = re.findall(r'"--arms",\s*"([^"]+)"', window)
        assert listed and arm in listed[-1].split(","), arm


def test_the_sm80_moe_knobs_are_sm80s_qwen3_moe_defaults(driver_src):
    """SM80_MOE_KNOBS spells what an A100 runs for qwen3_moe by default, so
    another card's bench-sm80 / anatomy-sm80 runs the same routes."""
    from drinkme.codec import swap, swap_experts as sx
    from drinkme.serving import fusion

    src = driver_src.replace("GROUPED_ENV:", repr(sx.GROUPED_ENV) + ":")
    knobs = _literal(src, "SM80_MOE_KNOBS")
    # a qwen3_moe tree has no DeltaNet or Mamba2 layer: those fusions, on for
    # sm80's hybrid families, bind nothing there
    fused = {n for n in fusion.FUSIONS if "sm80" in fusion.DEFAULTS[n]
             and "qwen3_moe" in fusion.TARGET_FAMILIES.get("sm80", {"qwen3_moe"})} - {"deltanet", "mamba"}
    assert fused == {"norm", "attn", "moe"}
    assert {k for k, v in knobs.items() if k.startswith("DRINKME_FUSED_") and v == "1"} == {fusion.ENV[n] for n in fused}
    assert "qwen3_moe" in swap.STOCK_EXPERTS_FAMILIES["sm80"]
    assert knobs[swap.STOCK_EXPERTS_ENV] == swap.STOCK_EXPERTS["sm80"]
    assert "sm80" in sx.GROUPED_TARGETS and "qwen3_moe" in sx.GROUPED_TARGET_FAMILIES["sm80"]
    assert knobs[sx.GROUPED_ENV] == "1"
    assert int(knobs[sx.PREFILL_MIN_ENV]) == sx.GROUPED_TARGET_PREFILL_MIN["sm80"]["qwen3_moe"]
    assert set(knobs) == {fusion.ENV[n] for n in fused} | {swap.STOCK_EXPERTS_ENV, sx.GROUPED_ENV, sx.PREFILL_MIN_ENV}


def test_the_l40s_functions_have_the_gpu_calls_shape(mp, driver_src):
    """l40s_run / l40s_llama_run bill as the plan's GPU call at the L40S's
    price: the same cores and memory, preemptible, on the L40S."""
    assert _literal(driver_src, "L40S") == "L40S" and "L40S" in mp.PRICE_GPU
    for image in ("image", "llama_image"):
        m = re.search(rf"@app\.function\(image={image}, gpu=L40S, cpu=(\d+), memory=(\d+) \* 1024([^)]*)\)", driver_src)
        assert m, image
        assert (int(m[1]), int(m[2])) == (mp.GPU_CALL["cpu"], mp.GPU_CALL["mem_gib"])
        assert "nonpreemptible" not in m[3]
    for plan in ("bench-nospec", "bench-sm80", "anatomy-sm80", "anatomy-sm80-compressed"):
        assert plan in _literal(driver_src, "PLANS") and f'"{plan}"' in driver_src


def test_the_preemptible_cpu_function_is_cpu_runs_shape_at_the_list_rate(mp, driver_src):
    """cpu_pre_run (cuda-families): cpu_run's cores and memory, preemptible
    (so CPU and memory at the list rate, not NONPREEMPTIBLE x), spawned by
    --cpu --preemptible."""
    m = re.search(r"@app\.function\(image=image, cpu=(\d+), memory=(\d+) \* 1024([^)]*)\)\ndef cpu_pre_run",
                  driver_src)
    assert m
    assert (int(m[1]), int(m[2])) == (mp.CPU_CALL["cpu"], mp.CPU_CALL["mem_gib"])
    assert "nonpreemptible" not in m[3]
    assert '"cpu_pre_run" if a.preemptible else "cpu_run"' in driver_src


def test_every_agreement_stock_step_takes_the_expandable_allocator(driver_src):
    """The agreement's stock-tree steps lay the experts out again as
    [E+1, R, C] buffers on the card (cuda-families, 11-02: the 71.9 GB tree
    ran out of memory to fragmentation without expandable segments)."""
    steps = re.findall(r'agree \+ \["stock".*?\]\s*,\s*([^)\]]*?)\)', driver_src)
    assert steps and all("STOCK_TREE_ENV" in env for env in steps), steps
    assert _literal(driver_src, "STOCK_TREE_ENV") == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def test_the_sm80_hybrid_knobs_are_sm80s_hybrid_moe_defaults(driver_src):
    """SM80_HYBRID_KNOBS spells what an A100 runs by default for the Qwen3.5
    MoE and nemotron_h (every fusion, the stock experts GEMV, no grouped
    route), so another card's bench-sm80-hybrid runs the same routes."""
    from drinkme.codec import swap, swap_experts as sx
    from drinkme.serving import fusion

    knobs = _literal(driver_src, "SM80_HYBRID_KNOBS")
    for fam in ("qwen3_5_moe_text", "nemotron_h"):
        assert {n for n in fusion.FUSIONS if "sm80" in fusion.DEFAULTS[n]
                and fam in fusion.TARGET_FAMILIES["sm80"]} == set(fusion.FUSIONS)
        assert fam in swap.STOCK_EXPERTS_FAMILIES["sm80"]
        assert fam not in sx.GROUPED_TARGET_FAMILIES["sm80"]
    assert knobs == {**{fusion.ENV[n]: "1" for n in fusion.FUSIONS}, swap.STOCK_EXPERTS_ENV: swap.STOCK_EXPERTS["sm80"]}


def test_the_agreement_work_dirs_are_tagged_with_the_locked_transformers(driver_src):
    """moe_agreement resumes any prompt whose file is in --work, so a work
    dir made under another transformers would be reused silently: the
    driver's AGREEMENT_TAG is the transformers uv.lock pins (qwen4-cuda,
    12-20: /vol held 5.19.0 references)."""
    with open(os.path.join(os.path.dirname(BENCH), "uv.lock")) as f:
        lock = f.read()
    version = re.search(r'\nname = "transformers"\nversion = "([^"]+)"', lock)[1]
    major, minor = version.split(".")[:2]
    assert _literal(driver_src, "AGREEMENT_TAG") == f"tf{major}{minor}"
    assert 'f"{VOL}/agreement-{AGREEMENT_TAG}-{model}"' in driver_src
    assert 'f"{VOL}/agreement-{model}"' not in driver_src


def test_the_image_builds_the_project_and_carries_what_the_suite_reads(driver_src):
    """The image's `uv sync` builds the project, and hatchling refuses one
    whose license-files are missing; the suite plan needs pytest (the dev
    extra) and the tree's tests, docs and site."""
    import tomllib

    with open(os.path.join(os.path.dirname(BENCH), "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    for path in project["license-files"]:
        assert f'f"{{REPO}}/{path}"' in driver_src, path
    assert "--group cuda --extra dev" in driver_src and "dev" in project["optional-dependencies"]
    assert {"src", "tests", "docs", "site"} <= set(_literal(driver_src, "ARCHIVE_PATHS"))
    assert 'USE_HUB_KERNELS="NO"' in driver_src
