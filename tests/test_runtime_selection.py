"""Runtime-aware model selection: the runtime
is resolved FIRST and every selection door reads one runtime-capability
predicate, drinkme.runtimes.

Before: the no-model picker built the same menu for every runtime, so with
an empty pack cache a 44 or 48 GiB Mac was proposed Qwen3.8-27B — the
hybrid DeltaNet family engine_mlx refuses — and a 120 GiB one Qwen2.5-72B
(qwen2, not served by MLX either); `serve --model Qwen3.8-27B --runtime mlx`
downloaded and packed before the loader refused. These are picker
reproductions with mocked Mac budgets, not Mac hardware runs.
"""

from __future__ import annotations

import json

import pytest

from drinkme import cli, exitcodes, packs, serve
from drinkme.bootstrap import BootstrapOutcome


@pytest.fixture(autouse=True)
def pinned_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DRINKME_DEVICE", "cpu")
    monkeypatch.setenv("DRINKME_HOME", str(tmp_path))  # an empty pack cache
    monkeypatch.delenv("DRINKME_RUNTIME", raising=False)
    monkeypatch.setattr("drinkme.bootstrap.ensure_accelerator",
                        lambda: BootstrapOutcome("ok"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)


def _mac(monkeypatch, gib: float):
    monkeypatch.setattr(packs, "hardware_budget", lambda: (gib, f"mlx working set {gib:.1f} GiB"))


def _capture_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(serve, "run", lambda repo, rev, **kw: seen.update(repo=repo, rev=rev, kw=kw) or 0)
    return seen


def _menu_model_type(repo: str) -> str | None:
    from drinkme.suggest import MODELS

    return next(m.model_type for m in MODELS if m.hf_repo == repo)


# ------------------------------------------------------- the no-model pick --


@pytest.mark.parametrize("gib, expect", [(44.0, "Qwen/Qwen3.8-27B"), (48.0, "Qwen/Qwen3.8-27B"),
                                         (120.0, "Qwen/Qwen3-32B")])
def test_a_mac_is_offered_a_model_its_runtime_serves(monkeypatch, capsys, gib, expect):
    """Three Mac budgets on
    the mlx runtime — the pick is a family MLX serves and offers. The hybrid
    27B IS offered since 2026-10-16 (Nina: "48gb mac offering the 27B is
    correct even if we have not tested this"); the 72B never is, and the
    excluded rows are named in the summary."""
    _mac(monkeypatch, gib)
    seen = _capture_run(monkeypatch)
    assert cli.main(["serve", "--runtime", "mlx"]) == 0
    assert seen["repo"] == expect  # never 'Qwen/Qwen2.5-72B-Instruct' at 120
    from drinkme import runtimes

    assert runtimes.supported("mlx", _menu_model_type(seen["repo"]))
    assert seen["kw"]["runtime"] == "mlx"
    err = capsys.readouterr().err
    assert "runtime: mlx" in err
    assert "not offered on the mlx runtime: Qwen3.8-27B" not in err
    assert "not offered on the mlx runtime: Qwen2.5-72B — model_type 'qwen2' is not one the mlx runtime serves" in err


def test_the_platform_default_runtime_is_resolved_before_the_pick(monkeypatch):
    """No --runtime: DRINKME_RUNTIME (then the host) decides, and the
    pick follows the resolved runtime."""
    _mac(monkeypatch, 48.0)
    seen = _capture_run(monkeypatch)
    monkeypatch.setenv("DRINKME_RUNTIME", "mlx")
    assert cli.main(["serve"]) == 0
    assert seen["repo"] == "Qwen/Qwen3.8-27B"  # the hybrid family is offered on mlx since 2026-10-16


def test_the_torch_runtime_still_picks_the_showcase(monkeypatch):
    _mac(monkeypatch, 48.0)
    seen = _capture_run(monkeypatch)
    assert cli.main(["serve", "--runtime", "torch"]) == 0
    assert seen["repo"] == "Qwen/Qwen3.8-27B"


def test_when_nothing_the_runtime_serves_fits_the_refusal_names_it(monkeypatch, capsys):
    _mac(monkeypatch, 48.0)
    monkeypatch.setattr(serve, "run", lambda *a, **k: pytest.fail("must not serve"))
    monkeypatch.setattr(packs, "build_candidates", lambda local, gemma_ok=False: [
        packs.Candidate("Qwen3-Next-80B-A3B", "Qwen/Qwen3-Next-80B-A3B-Instruct", None, 38.0, False, None,
                        True, None, None, model_type="qwen3_next")])  # refused on mlx (qwen3_5 is offered since 10-16)
    assert cli.main(["serve", "--runtime", "mlx"]) == 2
    err = capsys.readouterr().err
    assert "no candidate the mlx runtime serves (1 excluded above)" in err
    assert "pass --model to override" in err


def test_filter_for_runtime_is_the_one_predicate():
    from drinkme import runtimes

    cands = [packs.Candidate("a", "x/a", None, 1.0, False, None, True, None, None, model_type="qwen3"),
             packs.Candidate("b", "x/b", None, 1.0, False, None, True, None, None, model_type="qwen3_5"),
             packs.Candidate("c", "x/c", None, 1.0, False, None, True, None, None, model_type=None),
             packs.Candidate("d", "x/d", None, 1.0, False, None, True, None, None, model_type="llama"),
             packs.Candidate("e", "x/e", None, 1.0, False, None, True, None, None, model_type="qwen3_next")]
    kept, excluded = packs.filter_for_runtime(cands, "mlx")
    assert [c.name for c in kept] == ["a", "b"]
    assert [(c.name, r == runtimes.offer_refusal("mlx", c.model_type)) for c, r in excluded] == \
        [("c", True), ("d", True), ("e", True)]
    # the pick's door is the loader's plus the not-offered families (none since 2026-10-16)
    assert runtimes.refusal("mlx", "qwen3_5") is None
    assert [c.name for c, r in excluded if r != runtimes.refusal("mlx", c.model_type)] == []
    kept, excluded = packs.filter_for_runtime(cands, "torch")
    assert len(kept) == 5 and excluded == []


def test_a_local_pack_carries_its_config_model_type(tmp_path, monkeypatch):
    """A locally packed model off the menu: its family comes from the
    cached config (packs._local_config), so the same filter applies."""
    monkeypatch.setattr(packs, "_local_config", lambda repo, rev, pdir: {"model_type": "qwen3_next"})
    monkeypatch.setattr(packs, "_mtp_head_gib", lambda pdir: None)
    local = [packs.LocalPack("some/hybrid", None, str(tmp_path), 10 * packs.GIB, True, None,
                             10 * packs.GIB, False)]
    cands = packs.build_candidates(local)
    assert [c.model_type for c in cands if c.hf_repo == "some/hybrid"] == ["qwen3_next"]  # a family mlx refuses
    kept, excluded = packs.filter_for_runtime(cands, "mlx")
    assert "some/hybrid" in [c.name for c, _ in excluded]
    assert "some/hybrid" not in [c.name for c in kept]


# ------------------------------------------------- serve --model's door --


def test_an_explicit_unsupported_model_is_refused_before_any_download_or_pack(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "ensure_pack", lambda *a, **k: pytest.fail("packed before the door"))
    monkeypatch.setattr(serve, "build_engine", lambda *a, **k: pytest.fail("loaded before the door"))
    d = tmp_path / "next"  # a local checkpoint dir: the door reads its config, no hub
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_next"}))
    with pytest.raises(SystemExit) as ei:
        serve.run(str(d), None, runtime="mlx")
    assert "model_type 'qwen3_next' is a hybrid DeltaNet family the mlx runtime does not serve" \
        in str(ei.value)
    with pytest.raises(SystemExit) as ei:
        serve.run("Qwen/Qwen2.5-72B-Instruct", None, runtime="mlx")
    assert "model_type 'qwen2' is not one the mlx runtime serves" in str(ei.value)


@pytest.mark.parametrize("kw, env", [
    ({"rope_scaling": {"rope_type": "yarn", "factor": 2.0}}, None),
    ({}, {"DRINKME_ROPE_SCALING": "yarn:2"})])
def test_mlx_unsupported_flags_are_a_usage_error_before_any_pack(monkeypatch, kw, env):
    # not a ValueError traceback from deep in the loader, and not after a
    # download or a pack
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(serve, "ensure_pack", lambda *a, **k: pytest.fail("packed before the flag door"))
    monkeypatch.setattr(serve, "build_engine", lambda *a, **k: pytest.fail("loaded before the flag door"))
    with pytest.raises(exitcodes.Usage, match="not implemented on the MLX engine"):
        serve.run("Qwen/Qwen3-8B", None, runtime="mlx", **kw)


def test_prefix_slots_pass_the_mlx_flag_door(monkeypatch):
    # served on mlx since 1.3.0: the door must not refuse it
    class Reached(Exception):
        pass

    monkeypatch.setattr(serve, "ensure_pack", lambda *a, **k: (_ for _ in ()).throw(Reached()))
    with pytest.raises(Reached):
        serve.run("Qwen/Qwen3-8B", None, runtime="mlx", prefix_slots=2)


def test_a_supported_explicit_model_passes_the_door(monkeypatch):
    class Reached(Exception):
        pass

    monkeypatch.setattr(serve, "ensure_pack", lambda *a, **k: (_ for _ in ()).throw(Reached()))
    with pytest.raises(Reached):
        serve.run("Qwen/Qwen3-8B", None, runtime="mlx")
    with pytest.raises(Reached):  # the hybrid family: served on mlx when named
        serve.run("Qwen/Qwen3.8-27B", None, runtime="mlx")
    with pytest.raises(Reached):  # torch refuses nothing here; the loader decides
        serve.run("Qwen/Qwen3.8-27B", None, runtime="torch")


def test_refusal_for_repo_reads_a_local_checkpoint_dir_and_falls_toward_the_working_path(tmp_path, monkeypatch):
    from drinkme import runtimes

    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_next", "architectures": ["X"]}))
    assert runtimes.refusal_for_repo("mlx", str(d), None).startswith(f"{d}: model_type 'qwen3_next'")
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "architectures": ["X"]}))
    assert runtimes.refusal_for_repo("mlx", str(d), None) is None
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    assert runtimes.refusal_for_repo("mlx", str(d), None) is None
    assert runtimes.refusal_for_repo("torch", str(d), None) is None
    # off the menu, not cached, hub unreachable: None — the loader refuses later, by name
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    assert runtimes.refusal_for_repo("mlx", "nobody/unknown-model", None) is None
    # a config handed in directly wins
    assert runtimes.refusal_for_repo("mlx", "nobody/x", None, config={"model_type": "llama"}) \
        == "nobody/x: " + runtimes.refusal("mlx", "llama")


# ---------------------------------------------------- the predicate itself --


def test_the_predicate_matches_the_mlx_loaders_tables():
    from drinkme import runtimes

    assert runtimes.refusal("torch", None) is None and runtimes.refusal("torch", "anything") is None
    assert runtimes.refusal("mlx", "qwen3") is None
    assert runtimes.refusal("mlx", "qwen3_5") is None and runtimes.refusal("mlx", "qwen3_5_text") is None
    # serving/experts_mlx.py over the expert records
    for mt in ("qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", "nemotron_h"):
        assert runtimes.refusal("mlx", mt) is None
    for mt in ("qwen4_exp", "qwen4_exp_text"):
        assert "mlx-lm has no qwen4_exp model" in runtimes.refusal("mlx", mt)
        assert "(the Qwen4 preview)" in runtimes.refusal("mlx", mt)
    assert runtimes.offer_refusal("mlx", "qwen3_5") is None  # offered since 2026-10-16
    assert runtimes.offer_refusal("torch", "qwen3_5") is None and runtimes.offer_refusal("mlx", "qwen3") is None
    assert "hybrid DeltaNet" in runtimes.refusal("mlx", "qwen3_next")
    assert "not one the mlx runtime serves" in runtimes.refusal("mlx", "qwen2")
    assert "family unknown" in runtimes.refusal("mlx", None)
    with pytest.raises(ValueError):
        runtimes.refusal("cuda", "qwen3")
    engine_mlx = pytest.importorskip("drinkme.serving.engine_mlx")
    assert engine_mlx.SUPPORTED_MODEL_TYPES is runtimes.MLX_SUPPORTED_MODEL_TYPES
    assert engine_mlx.HYBRID_MODEL_TYPES is runtimes.MLX_HYBRID_MODEL_TYPES
    with pytest.raises(ValueError, match="hybrid DeltaNet"):
        engine_mlx.refuse_unsupported({"model_type": "qwen3_next"})
    engine_mlx.refuse_unsupported({"model_type": "qwen3_5"})  # served



@pytest.mark.parametrize("mt", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_is_refused_on_mlx_by_its_own_name(mt):
    """Qwen4-35B-A3B (transformers 5.26 qwen4_moe, the preview's code renamed)
    has no mlx trunk either: refused naming its own family, served on torch."""
    from drinkme import runtimes

    why = runtimes.refusal("mlx", mt)
    assert why and f"model_type {mt!r} (Qwen4 MoE)" in why and "mlx-lm has no qwen4_moe model" in why
    assert "qwen4_exp" not in why
    assert not runtimes.supported("mlx", mt) and runtimes.supported("torch", mt)

def test_every_menu_row_names_its_family():
    from drinkme.suggest import MODELS

    assert all(m.model_type for m in MODELS), [m.name for m in MODELS if not m.model_type]


@pytest.mark.parametrize("system, machine, expect", [
    ("Darwin", "arm64", True), ("Darwin", "x86_64", False), ("Linux", "aarch64", False),
    ("Linux", "x86_64", False)])
def test_apple_silicon_is_a_mac_on_arm(monkeypatch, system, machine, expect):
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr("platform.machine", lambda: machine)
    assert serve.apple_silicon() is expect
    monkeypatch.delenv("DRINKME_RUNTIME", raising=False)
    assert serve.resolve_runtime() == ("mlx" if expect else "torch")


def _serve_until_bootstrap(monkeypatch, argv):
    """cli.main(argv) up to the accelerator bootstrap, which is the first
    thing serve does after the notice; stopped there so nothing installs,
    resolves or loads."""
    class Stop(Exception):
        pass

    def stop(**k):
        raise Stop

    monkeypatch.setattr("drinkme.bootstrap.ensure_accelerator", stop)
    with pytest.raises(Stop):
        cli.main(argv)


@pytest.mark.parametrize("apple, argv", [
    (True, ["serve", "--model", "Qwen3-0.6B"]), (True, ["serve"]),
    (False, ["serve", "--model", "Qwen3-0.6B", "--runtime", "mlx"])])
def test_serve_on_the_mlx_runtime_says_what_it_lacks_before_anything_else(
        monkeypatch, capsys, apple, argv):
    # what the mlx runtime lacks (image input, sleep/wake), which the default
    # flags never surface: serve says so first, ahead of the
    # bootstrap's install lines, the no-model picker and the revision pin,
    # all of which print before serve.run is reached.
    monkeypatch.setattr(serve, "apple_silicon", lambda: apple)
    _serve_until_bootstrap(monkeypatch, argv)
    out, err = capsys.readouterr()
    assert out.splitlines() == [serve.MLX_RUNTIME_NOTICE]
    assert err == ""


@pytest.mark.parametrize("apple, argv, env", [
    (False, ["serve", "--model", "Qwen3-0.6B"], None),
    (True, ["serve", "--model", "Qwen3-0.6B", "--runtime", "torch"], None),
    (True, ["serve", "--model", "Qwen3-0.6B"], "torch"),
    (True, ["serve", "--model", "Qwen3-0.6B"], "metal")])
def test_serve_on_the_torch_runtime_prints_no_mlx_notice(monkeypatch, capsys, apple, argv, env):
    # the last case is a DRINKME_RUNTIME serve.run refuses by name; the
    # notice does not guess at it
    monkeypatch.setattr(serve, "apple_silicon", lambda: apple)
    if env is not None:
        monkeypatch.setenv("DRINKME_RUNTIME", env)
    _serve_until_bootstrap(monkeypatch, argv)
    assert serve.MLX_RUNTIME_NOTICE not in capsys.readouterr().out


def test_serve_run_does_not_repeat_the_notice(monkeypatch, capsys):
    # cli.main owns the line; run() printing it too would say it twice
    monkeypatch.setattr(serve, "apple_silicon", lambda: True)

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setattr(serve, "_advertised_ctx_from_env", stop)
    with pytest.raises(Stop):
        serve.run("Qwen/Qwen3-0.6B", None)
    assert serve.MLX_RUNTIME_NOTICE not in capsys.readouterr().out


def test_no_pack_and_no_torch_names_the_bootstrap(monkeypatch):
    # every lane installs torch now, the metal lane included, so an
    # environment without it predates that or was made by hand: the one line
    # names the command that installs this machine's lane, not a one-off pip
    # install outside the lock
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "torch" else real(name, *a))
    with pytest.raises(SystemExit) as ei:
        serve.ensure_pack("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
                          None, auto_pack=True)
    msg = str(ei.value)
    assert msg.startswith("drinkme serve: no pack at ")
    assert "packing needs torch" in msg and "drinkme bootstrap" in msg
    assert "pip install" not in msg
