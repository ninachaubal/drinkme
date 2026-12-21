"""bench/moe_agreement.py's host side, on the CPU: the committed prompt set
is the generator's output, the per-position statistics, the spec's pass
rule and the forks it reports. No GPU, no weights."""

from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def ma():
    spec = importlib.util.spec_from_file_location(
        "moe_agreement_under_test", os.path.join(HERE, "..", "bench", "moe_agreement.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_prompts_are_the_generators_32(ma):
    with open(ma.PROMPTS) as f:
        committed = json.load(f)
    assert committed == json.loads(json.dumps(ma.build_prompts()))
    assert committed["seed"] == ma.SEED == 215 and committed["tokens"] == ma.N_TOKENS == 256
    by = {}
    for p in committed["prompts"]:
        by.setdefault(p["category"], []).append(p["id"])
    assert {c: len(v) for c, v in by.items()} == {c: 8 for c in ma.CATEGORIES}
    assert len({p["id"] for p in committed["prompts"]}) == 32
    # the recall documents differ by seed, and each holds its vault code once
    docs = [p["messages"][0]["content"] for p in committed["prompts"] if p["category"] == "recall"]
    assert len(set(docs)) == 8 and all(d.count(" set the vault access code to ") == 1 for d in docs)


def test_the_stats_are_kl_top1_and_router_overlap(ma):
    g = torch.Generator().manual_seed(0)
    n, V, L, k = 5, 50, 3, 4
    ref = torch.randn(n, V, generator=g).to(torch.bfloat16)
    same = ma._stats(ref.clone(), ref, torch.zeros(n, L, k, dtype=torch.uint8),
                     torch.zeros(n, L, k, dtype=torch.uint8), eos=[0])
    assert np.all(same["kl"] == 0) and same["top1"].all()
    arm = (ref.float() + 0.3 * torch.randn(n, V, generator=g)).to(torch.bfloat16)
    sets = torch.tensor([[0, 1, 2, 3]] * L, dtype=torch.uint8).expand(n, L, k).contiguous()
    rsets = sets.clone()
    rsets[:, 0] = torch.tensor([0, 1, 2, 9], dtype=torch.uint8)  # layer 0: 3 of 4 shared
    st = ma._stats(arm, ref, sets, rsets, eos=[0])
    p, q = torch.log_softmax(ref.double(), -1), torch.log_softmax(arm.double(), -1)
    assert np.allclose(st["kl"], (p.exp() * (p - q)).sum(-1).numpy()) and np.all(st["kl"] > 0)
    assert np.array_equal(st["top1"], (arm.float().argmax(-1) == ref.float().argmax(-1)).numpy())
    assert np.allclose(st["router_overlap"], [0.75, 1, 1]) and np.allclose(st["router_exact"], [0, 1, 1])
    masked = arm.float().clone()
    masked[:, 0] = float("-inf")
    assert np.array_equal(st["pick"], masked.argmax(-1).numpy())
    assert len(set(st["digest"])) == n and list(st["digest"]) == list(ma._stats(
        arm, ref, sets, rsets, eos=[0])["digest"])


def _summary(kl_by_prompt, top1=1.0):
    return {"kl_mean": float(np.mean([np.mean(v) for v in kl_by_prompt.values()])), "top1": top1,
            "prompt_kl": {k: float(np.mean(v)) for k, v in kl_by_prompt.items()}}


def test_the_pass_rule(ma):
    """Pooled mean KL at most twice the floor's, top-1 no more than 0.5 pp
    under the floor's, and no prompt's mean KL above ten times the floor's
    pooled mean."""
    floor = {"kl_mean": 1e-3, "top1": 0.98, "prompt_kl": {"a": 1e-3}}
    ok = ma.verdict({"kl_mean": 2e-3, "top1": 0.975, "prompt_kl": {"a": 1e-2, "b": 1e-3}}, floor)
    assert ok["pass"] and ok["worst_prompt"] == "a" and ok["kl_mean_ratio"] == pytest.approx(2.0)
    assert not ma.verdict({"kl_mean": 2.1e-3, "top1": 0.99, "prompt_kl": {"a": 1e-3}}, floor)["pass"]
    assert not ma.verdict({"kl_mean": 1e-3, "top1": 0.974, "prompt_kl": {"a": 1e-3}}, floor)["pass"]
    v = ma.verdict({"kl_mean": 1e-3, "top1": 0.99, "prompt_kl": {"a": 1e-3, "b": 1.1e-2}}, floor)
    assert not v["pass"] and not v["prompt_ok"] and v["worst_prompt"] == "b"


def test_summaries_pool_positions_and_split_by_category(ma):
    per = {"chat-0": {"kl": np.array([1.0, 3.0]), "top1": np.array([True, True])},
           "code-0": {"kl": np.array([2.0, 2.0]), "top1": np.array([True, False])}}
    s = ma.summarize(per, {"chat-0": "chat", "code-0": "code"})
    assert s["positions"] == 4 and s["kl_mean"] == 2.0 and s["top1"] == 0.75
    assert s["by_category"]["chat"]["kl_mean"] == 2.0 and s["by_category"]["code"]["top1"] == 0.5
    assert set(s["by_category"]) == {"chat", "code"}


def test_the_fork_is_the_first_teacher_forced_part(ma):
    """Teacher-forced picks equal the arm's own greedy run up to its first
    part, so agreement.fork over them is the free-running fork."""
    rec = ma.fork([5, 6, 7, 8], [5, 6, 9, 8], [2.0, 1.0, 0.25, 3.0], [2.0, 1.0, 0.125, 3.0])
    assert rec["at"] == 2 and rec["tokens"] == [7, 9] and rec["near_tie"] is True
    assert ma.fork([1, 2], [1, 2], [1.0, 1.0], [1.0, 1.0]) == {"at": None}


def test_the_report_judges_a_second_arm_beside_compressed(ma, tmp_path, monkeypatch):
    """`arm --name` stores a second arm of the same pack (the fused decode
    kernels) as its own config; `report --arms <name> --gate-arm <name>`
    reports it against the same floors and gives the verdict for it."""
    monkeypatch.setattr(ma, "N_TOKENS", 4)
    g = torch.Generator().manual_seed(1)
    n, V, L, k = 4, 30, 2, 2
    ids = ["chat-0", "code-0"]
    with open(tmp_path / "prompts.json", "w") as f:
        json.dump([{"id": pid, "category": pid.split("-")[0], "ids": [1, 2]} for pid in ids], f)
    os.makedirs(tmp_path / "ref")
    sets = torch.zeros(n, L, k, dtype=torch.uint8)
    meta = {"step": "x", "eos_masked_ids": [0], "seconds": 1.0}
    for pid in ids:
        ref = torch.randn(n, V, generator=g).to(torch.bfloat16)
        torch.save({"ids": [1, 2], "tokens": ref.float().argmax(-1).tolist(), "logits": ref, "sets": sets,
                    "eos_masked": []}, tmp_path / "ref" / f"{pid}.pt")
        for config, noise in (("twin", 0.2), ("compressed", 0.2), ("fused", 0.25)):
            arm = (ref.float() + noise * torch.randn(n, V, generator=g)).to(torch.bfloat16)
            ma._save(str(tmp_path), config, pid, ma._stats(arm, ref, sets, sets, eos=[0]), dict(meta, config=config))
    out = tmp_path / "r.json"
    ma.main(["report", "--work", str(tmp_path), "--json", str(out), "--arms", "fused", "--gate-arm", "fused"])
    r = json.loads(out.read_text())
    assert set(r["configs"]) == {"twin", "compressed", "fused"} and r["gate_arm"] == "fused"
    assert set(r["verdicts"]) == {"compressed", "fused"}
    assert r["verdict"] == ("PASS" if r["verdicts"]["fused"]["twin"]["pass"] else "FAIL")


# ---- the families: the harness reads each tree its own way ----

def _qwen3_moe(root):
    from tests.moe_toys import MOE, write_qwen3_moe_toy
    from tests.test_moe_pack import COMMIT, REPO, _pack, _snapshot

    from drinkme import arms

    snap = _snapshot(root)
    write_qwen3_moe_toy(snap, layout="per_expert", sharded=True)
    pack = _pack(snap, os.path.join(root, "pack"))
    return (arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap), pack, MOE["LAYERS"], MOE["K"],
            ("gate_up_proj", "down_proj"))


def _qwen3_5_moe(root):
    from tests.moe_toys import MOE35, write_qwen3_5_moe_toy
    from tests.test_moe_pack import COMMIT, REPO, _pack, _snapshot

    from drinkme import arms

    snap = _snapshot(root)
    write_qwen3_5_moe_toy(snap, sharded=True)
    pack = _pack(snap, os.path.join(root, "pack"))
    return (arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap), pack, MOE35["LAYERS"],
            MOE35["K"], ("gate_up_proj", "down_proj"))


def _nemotron_h(root):
    from tests.moe_toys_nemotron import LIGHTNING, write_lightning_toy
    from tests.test_nemotron_pack import _pack, _snapshot, _stock

    repo = "toy/lightning"
    snap = _snapshot(root, repo)
    write_lightning_toy(snap, sharded=True)
    pack = _pack(repo, snap, os.path.join(root, "pack"))
    return (_stock(repo, snap), pack, LIGHTNING["LAYERS"].count("moe"), LIGHTNING["K"],
            ("up_proj", "down_proj"))


FAMILIES = {"qwen3_moe": _qwen3_moe, "qwen3_5_moe": _qwen3_5_moe, "nemotron_h": _nemotron_h}


@pytest.fixture
def _torch_delta_rules():
    """The Qwen3.5 MoE toy's GatedDeltaNet recurrences as transformers'
    pure-torch references (tests/test_moe_qwen3_5.py: fla's kernels, bound
    at import, cannot take CPU tensors)."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod

    from tests.torch_refs import torch_reference

    names = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
    saved = {n: getattr(mod, n) for n in names}
    for n, fn in saved.items():
        setattr(mod, n, torch_reference(fn))
    yield
    for n, fn in saved.items():
        setattr(mod, n, fn)


def test_every_router_class_says_where_its_ids_are(ma):
    from drinkme.serving.moe_router import ROUTERS, STABLE

    assert set(ROUTERS.values()) <= set(ma.ROUTER_IDS) and set(STABLE) <= set(ma.ROUTER_IDS)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_stock_tree_and_session_read_each_familys_tree(ma, family, tmp_path, _torch_delta_rules):
    """On each family's toy (the CPU): the stock tree finds every experts
    module with its own layout's fused parameters (nemotron_h's non-gated
    up/down), the session hooks the family's routers and reads k selected
    ids per layer and position, and every stock-tree config runs; off the
    accelerator each config's route is transformers' forward over the same
    bits, so all but eager give the reference's logits and sets bit for bit,
    and restore() gives the stock tree back. full() is one forward over the
    prompt and the teacher's tokens."""
    model, pack, layers, k, params = FAMILIES[family](str(tmp_path))
    with open(os.path.join(pack, "meta.json")) as f:
        plan = {n: {"codec": i["codec"], "widths": i.get("widths")} for n, i in json.load(f)["tensorInfo"].items()}
    tree = ma.StockTree(model, plan, device="cpu")
    sess = ma.Session(model, [0], device="cpu")
    n_moe = len(tree.experts)
    assert n_moe == len(sess.routers) == sum(1 for name, _ in model.named_modules() if name.endswith(".experts"))
    assert 0 < n_moe <= layers
    assert {tree.fused[n] for n in tree.experts} == {params} and sess.k == k
    assert all(set(tree.params[n]) == set(params) for n in tree.experts)
    assert tree.linears and not any(n.rpartition(".")[0] in tree.experts for n in tree.linears)
    ids, n = [(7 * i + 3) % 60 + 1 for i in range(12)], 4
    tree.apply("stock")
    ref, toks, ref_sets, _ = sess.run(ids, n=n)
    E = int(sess.routers[0].weight.shape[0])
    assert ref.shape == (n, model.config.vocab_size) and ref_sets.shape == (n, n_moe, k)
    assert ref_sets.dtype == torch.uint8 and int(ref_sets.max()) < E
    assert all(len(set(row.tolist())) == k for row in ref_sets.reshape(-1, k))
    for config in ma.STOCK_CONFIGS:
        tree.apply(config)
        logits, _t, sets, _ = sess.run(ids, teacher=toks, n=n)
        if config == "eager":
            assert torch.allclose(logits.float(), ref.float(), atol=0.25), config
        else:
            assert torch.equal(logits, ref) and torch.equal(sets, ref_sets), config
    tree.restore()
    again, _t, sets, _ = sess.run(ids, teacher=toks, n=n)
    assert torch.equal(again, ref) and torch.equal(sets, ref_sets)
    full, full_sets = sess.full(ids, toks, n=n)
    assert full.shape == ref.shape and full.dtype == torch.bfloat16 and full_sets.shape == ref_sets.shape


def test_a_router_over_256_experts_keeps_its_ids_whole(ma):
    assert ma.set_dtype(128) == torch.uint8 and ma.set_dtype(256) == torch.uint8
    assert ma.set_dtype(257) == torch.int16  # Bolt-74B-A9B has up to 496 experts a layer


def test_the_end_of_turn_ids(ma, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 7}))
    assert ma.eos_ids(str(tmp_path)) == [7]  # no generation config: config.json's
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [2, 11]}))
    assert ma.eos_ids(str(tmp_path)) == [2, 11]
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "generation_config.json").write_text("{}")
    with pytest.raises(SystemExit):
        ma.eos_ids(str(tmp_path))


def test_the_reference_and_floors_are_measured_unfused(ma, monkeypatch):
    """The stock and calib steps pin every fusion off whatever fusion.DEFAULTS
    says and a Mamba2 tree's prefill to the torch references, and refuse a
    knob set on; a suffixed stock step (a config re-measured beside a fused
    arm) takes the knobs as given."""
    from drinkme.serving import fusion, mamba_prefill

    for name in (*fusion.ENV.values(), mamba_prefill.ENV):
        monkeypatch.delenv(name, raising=False)
    knobs = ma.pin_unfused("")
    assert all(os.environ[n] == "0" for n in fusion.ENV.values())
    assert all(not fusion.wanted(n, "cuda") for n in fusion.FUSIONS) and knobs[fusion.ENV["mamba"]] == "0"
    assert os.environ[mamba_prefill.ENV] == knobs[mamba_prefill.ENV] == "torch"
    monkeypatch.setenv(fusion.ENV["mamba"], "1")
    with pytest.raises(SystemExit):
        ma.pin_unfused("")
    monkeypatch.setenv(fusion.ENV["mamba"], "0")
    monkeypatch.setenv(mamba_prefill.ENV, "fla")
    with pytest.raises(SystemExit, match="DRINKME_MAMBA_PREFILL=fla"):
        ma.pin_unfused("")
    monkeypatch.setenv(fusion.ENV["mamba"], "1")
    monkeypatch.delenv(fusion.ENV["moe"])
    knobs = ma.pin_unfused("-fused")
    assert knobs[fusion.ENV["mamba"]] == "1" and knobs[fusion.ENV["moe"]] is None
    assert knobs[mamba_prefill.ENV] == "fla"


def test_the_report_carries_the_calibration_pair(ma, tmp_path, monkeypatch):
    """With a full-sequence reference made (fullseq/), the report summarizes
    every calib-<config> against it and applies the diagnostic's rule (2x the
    pair's mean KL, no prompt over 10x) to each one beside the pair."""
    monkeypatch.setattr(ma, "N_TOKENS", 4)
    g = torch.Generator().manual_seed(2)
    n, V, L, k = 4, 30, 2, 2
    ids = ["chat-0", "code-0"]
    with open(tmp_path / "prompts.json", "w") as f:
        json.dump([{"id": pid, "category": pid.split("-")[0], "ids": [1, 2]} for pid in ids], f)
    os.makedirs(tmp_path / "ref")
    os.makedirs(tmp_path / ma.CALIB_REF)
    sets = torch.zeros(n, L, k, dtype=torch.uint8)
    meta = {"step": "x", "eos_masked_ids": [0], "seconds": 1.0}
    for pid in ids:
        ref = torch.randn(n, V, generator=g).to(torch.bfloat16)
        full = (ref.float() + 0.1 * torch.randn(n, V, generator=g)).to(torch.bfloat16)
        torch.save({"ids": [1, 2], "tokens": ref.float().argmax(-1).tolist(), "logits": ref, "sets": sets,
                    "eos_masked": []}, tmp_path / "ref" / f"{pid}.pt")
        torch.save({"logits": full, "sets": sets}, tmp_path / ma.CALIB_REF / f"{pid}.pt")
        for config in ("twin", "compressed"):
            ma._save(str(tmp_path), config, pid, ma._stats(ref, ref, sets, sets, eos=[0]), dict(meta, config=config))
        for config, noise in (("calib-stock", 0.0), ("calib-twin", 0.2), ("calib-compressed", 0.2)):
            arm = (ref.float() + noise * torch.randn(n, V, generator=g)).to(torch.bfloat16)
            ma._save(str(tmp_path), config, pid, ma._stats(arm, full, sets, sets, eos=[0]), dict(meta, config=config))
    out = tmp_path / "r.json"
    ma.main(["report", "--work", str(tmp_path), "--json", str(out)])
    cal = json.loads(out.read_text())["calibration"]
    assert set(cal["configs"]) == {"calib-stock", "calib-twin", "calib-compressed"} and cal["pair"] == "calib-twin"
    assert set(cal["against_pair"]) == {"calib-stock", "calib-compressed"}
    v = cal["against_pair"]["calib-compressed"]
    assert v["kl_mean_ratio"] == pytest.approx(cal["configs"]["calib-compressed"]["kl_mean"]
                                               / cal["configs"]["calib-twin"]["kl_mean"])
    assert v["pass"] == (v["kl_mean_ratio"] <= 2 and v["worst_prompt_ratio"] <= 10)
