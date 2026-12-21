"""bench/qwen4_agreement.py on the CPU: its frozen corpus and the prompts it
cuts, the per-position numbers and their near-tie split, floor-tieorder's
one change to the reference tree, and the gate end to end on a qwen4_moe
toy: its --out arrays against its summary, and its --sets 1 lines against
the script's at 38a9a12. No GPU, no download."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import string
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from tests.qwen4_toys import write_qwen4_exp_toy  # noqa: E402
from tests.test_moe_pack import _pack, _snapshot  # noqa: E402
from tests.test_qwen4_exp import _torch_delta_rules  # noqa: E402,F401  (the module's autouse fixture)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, "bench", "qwen4_agreement.py")
# the corpus's bytes: docs/*.md at 38a9a12, sorted, joined by "\n\n"
CORPUS_SHA256 = "eb7fb78801ae4cee632880ec3b148ee393d91ee1bb842c6173cf1fa6aa378c6a"
# the commit whose script and docs cut the 2026-12-05 runs' prompts
OLD = "38a9a12"


@pytest.fixture(scope="module")
def qa():
    spec = importlib.util.spec_from_file_location("qwen4_agreement_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(*args) -> bytes | None:
    try:
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _has_old() -> bool:
    return _git("cat-file", "-e", f"{OLD}^{{commit}}") is not None


# ------------------------------------------------------------ the corpus ---

def test_the_corpus_is_the_pinned_bytes(qa):
    with open(qa.CORPUS, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == CORPUS_SHA256
    assert qa.corpus()[1] == CORPUS_SHA256


@pytest.mark.skipif(not _has_old(), reason=f"this clone has no commit {OLD}")
def test_the_corpus_is_the_docs_the_old_script_read():
    """The 2026-12-05 runs' corpus_ids: docs/*.md of the tree, in sorted order, joined by a blank
    line. At 38a9a12 those bytes are the frozen corpus's."""
    names = sorted(n for n in _git("ls-tree", "--name-only", OLD, "docs/").decode().split()
                   if n.endswith(".md"))
    assert len(names) == 22
    text = "\n\n".join(_git("show", f"{OLD}:{n}").decode() for n in names)
    with open(os.path.join(ROOT, "bench", "qwen4_agreement_corpus.txt"), "rb") as f:
        assert text.encode() == f.read()


class _Chars:
    """A tokenizer whose ids are the characters' code points."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_sets_are_consecutive_cuts_and_a_short_corpus_is_refused(qa, tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_bytes(bytes(range(32, 127)) * 2)  # 190 characters
    ids = list(range(32, 127)) * 2
    one, two = qa.prompts(_Chars(), 10, 1, str(path)), qa.prompts(_Chars(), 10, 2, str(path))
    assert qa.cut_lengths(10) == (5, 20, 40)
    assert [len(p) for p in two] == [5, 20, 40] * 2 and two[:3] == one
    assert sum(two, []) == ids[:130]
    with pytest.raises(ValueError, match=r"--sets 3: 3 set\(s\) of \[5, 20, 40\] tokens need 195 tokens, "
                                         r"and the corpus \(.*corpus.txt\) is 190 tokens with this tokenizer: "
                                         r"at window 10 it holds at most --sets 2"):
        qa.prompts(_Chars(), 10, 3, str(path))
    with pytest.raises(ValueError, match=r"--sets 0"):
        qa.prompts(_Chars(), 10, 0, str(path))


def test_a_prompt_hash_is_over_its_ids_in_decimal(qa):
    assert qa.ids_sha256([1, 22, 333]) == hashlib.sha256(b"1,22,333").hexdigest()


# ----------------------------------------------- per-position, near-ties ---

def test_the_near_tie_split_on_a_constructed_case(qa):
    """Four positions with known reference margins: 0.25 (a near-tie), 1.0 (above), 1.5 once the
    end id above it is masked (agreed), and exactly the margin, 0.5 (a near-tie: at most)."""
    V, end = 8, 2
    ref = torch.zeros(4, V, dtype=torch.float64)
    got = torch.zeros(4, V, dtype=torch.float64)
    ref[0, 5], ref[0, 3] = 10.0, 9.75
    got[0, 3], got[0, 5] = 4.0, 3.0           # parts: gap 1.0
    ref[1, 4], ref[1, 1] = 10.0, 9.0
    got[1, 1], got[1, 4] = 7.0, 4.5           # parts: gap 2.5
    ref[2, end], ref[2, 6], ref[2, 0] = 10.4, 10.5, 9.0
    got[2, 6] = 1.0                           # agrees
    ref[3, 7], ref[3, 0] = 10.0, 9.5
    got[3, 0], got[3, 7] = 2.0, 1.875         # parts: gap 0.125
    beyond = torch.tensor([False, True, True, True])
    token, margin = qa.reference_margins(ref, {end})
    assert token.tolist() == [5, 4, 6, 7]
    assert margin.dtype == torch.float64 and margin.tolist() == [0.25, 1.0, 1.5, 0.5]
    kl, agree = qa.compare(ref, got)
    assert agree.tolist() == [False, False, True, False]
    g = qa.gaps(ref, got)
    # the config's gap to the reference's pick, and the reference's to the config's
    assert g[:, 0].tolist() == [1.0, 2.5, 0.0, 0.125] and g[:, 1].tolist() == [0.25, 1.0, 0.0, 0.5]
    sp = qa.split(agree, margin, beyond, g)
    assert qa.NEAR_TIE_MARGIN == 0.5
    keys = ("positions", "agree", "disagree", "near_tie", "above_margin", "above_either")
    # position 0 is a near-tie on the reference's margin, above it on the config's gap
    assert {k: sp["all"][k] for k in keys} == {"positions": 4, "agree": 1, "disagree": 3, "near_tie": 2,
                                               "above_margin": 1, "above_either": 2}
    assert {k: sp["beyond"][k] for k in keys} == {"positions": 3, "agree": 1, "disagree": 2, "near_tie": 1,
                                                  "above_margin": 1, "above_either": 1}
    assert sp["dense"]["near_tie"] == 1 and sp["dense"]["above_margin"] == 0 and sp["dense"]["above_either"] == 1
    lo, hi = sp["all"]["top1_wilson95"]
    assert (lo, hi) == pytest.approx(qa.wilson(1, 4)) and lo < 0.25 < hi
    floor = torch.tensor([True, False, True, False])
    pr = qa.paired(agree, floor, beyond)["all"]
    assert (pr["both"], pr["only_floor"], pr["only_config"], pr["neither"]) == (1, 1, 0, 2)


def test_the_interval_the_sign_test_and_the_proposed_slack(qa):
    z2 = qa.WILSON_Z ** 2
    assert qa.wilson(0, 96) == pytest.approx((0.0, z2 / (96 + z2)))
    assert qa.wilson(96, 96)[1] == 1.0
    lo, hi = qa.wilson(366, 384)
    assert lo < 366 / 384 < hi and hi - lo == pytest.approx(0.0437, abs=1e-3)
    assert qa.sign_test(0, 0) == 1.0 and qa.sign_test(3, 3) == 1.0
    assert qa.sign_test(0, 6) == pytest.approx(2 / 64) and qa.sign_test(6, 0) == pytest.approx(2 / 64)
    # no above-margin disagreement in the widest floor allows 3, at 14 clear positions or 1,536
    assert qa.proposed_top1(3, 0, 96) == (True, 3) and qa.proposed_top1(4, 0, 96) == (False, 3)
    assert qa.proposed_top1(3, 0, 1536) == (True, 3) and qa.proposed_top1(3, 0, 14) == (True, 3)
    assert qa.proposed_top1(0, 0, 13)[1] == 2 and qa.proposed_top1(0, 10, 384)[1] == 18
    ok, allowed = qa.proposed_top1(0, 10, 1536)
    assert ok and allowed == int(1536 * qa.wilson(10, 1536)[1])


# --------------------------------------------------------- the tie order ---

@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """(snapshot, pack dir, tokenizer.json): the qwen4_moe text toy (12 experts, top 2), its
    pack, and a character-level tokenizer over its 64 ids."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace

    root = str(tmp_path_factory.mktemp("qwen4-agreement"))
    snap = _snapshot(root)
    write_qwen4_exp_toy(snap, composite=False, family="qwen4_moe")
    pack = _pack(snap, os.path.join(root, "pack"))
    chars = string.ascii_letters + string.digits[:9]
    vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2, **{c: 3 + i for i, c in enumerate(chars)}}
    tok = Tokenizer(BPE(vocab, [], unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = os.path.join(root, "tokenizer.json")
    tok.save(tok_path)
    return snap, pack, tok_path


IDS = torch.tensor([[3, 17, 5, 30, 22, 9, 41, 2, 33, 11, 7, 50, 1, 4, 55, 28] * 3])


def _routers(model):
    return [m for m in model.modules() if type(m).__name__ == "Qwen4MoeTextTopKRouter"]


def test_tieorder_changes_the_routers_forward_and_nothing_else(qa, toy):
    """TieOrder binds moe_router's stable forward on the four routers and adds only a read-only
    hook: every parameter and buffer is the reference's bit for bit, every other module keeps its
    class's forward, and on the toy (no router row that ties and selects another set) the
    logits are the plain reference's bit for bit."""
    from drinkme.serving import moe_router

    snap, _pack_dir, _tok = toy
    plain, tied = qa.load_reference(snap, "cpu"), qa.load_reference(snap, "cpu")
    t = qa.TieOrder(tied)
    assert (t.routers, t.cls) == (4, "Qwen4MoeTextTopKRouter")
    a = dict(plain.named_parameters()) | dict(plain.named_buffers())
    b = dict(tied.named_parameters()) | dict(tied.named_buffers())
    assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) and a[n].dtype == b[n].dtype for n in a)
    for (name, mp), (_, mt) in zip(plain.named_modules(), tied.named_modules()):
        changed = getattr(mt.forward, "__func__", None) is not getattr(mp.forward, "__func__", None)
        assert changed == (type(mt).__name__ == "Qwen4MoeTextTopKRouter"), name
        assert len(mt._forward_hooks) == (1 if changed else len(mp._forward_hooks)), name
    for r in _routers(tied):
        assert r.forward.__func__ is moe_router.stable_topk_forward
    with torch.no_grad():
        want, got = plain(IDS).logits, tied(IDS).logits
    s = t.stats()
    assert s["pooled"]["rows"] == 4 * IDS.shape[1] and s["pooled"]["differ"] == 0
    assert torch.equal(got, want)
    t.remove()
    assert all(not r._forward_hooks for r in _routers(tied))


def test_a_router_row_without_a_tie_is_topks_bit_for_bit_and_a_forced_tie_parts(qa, toy):
    """One router, the plain forward against the tie-order one, row by row: half the rows' hidden
    states zeroed, so their logits are all 0 and every expert ties. An untied row's weights and
    experts are topk's bit for bit; every tied row ties at the boundary, and where torch.topk
    did not pick experts 0 and 1, it selects another set (the CPU's topk returns 9 and 7 of 12
    equal values). Then the same tie forced on the model: the logits part from the reference."""
    snap, _pack_dir, _tok = toy
    plain, tied = qa.load_reference(snap, "cpu"), qa.load_reference(snap, "cpu")
    t = qa.TieOrder(tied)
    rp, rt = _routers(plain)[0], _routers(tied)[0]
    g = torch.Generator().manual_seed(0)
    h = torch.randn(16, rp.hidden_dim, generator=g).to(torch.bfloat16)
    h[8:] = 0
    with torch.no_grad():
        lp, wp, ip = rp(h)
        lt, wt, it = rt(h)
    assert torch.equal(lp, lt)
    assert torch.equal(wp[:8], wt[:8]) and torch.equal(ip[:8], it[:8])
    assert it[8:].tolist() == [[0, 1]] * 8
    differ = [sorted(r) != [0, 1] for r in ip[8:].tolist()]
    assert any(differ)
    s = t.stats()["per_layer"]
    layer = next(n for n, m in tied.named_modules() if m is rt)
    assert s[layer]["rows"] == 16 and s[layer]["tied"] >= 8 and s[layer]["differ"] == sum(differ)
    # forced on the model: layer 0's router weight zeroed in both trees, every row ties
    for m in (plain, tied):
        _routers(m)[0].weight.data.zero_()
    t.rows.clear()
    with torch.no_grad():
        want, got = plain(IDS).logits, tied(IDS).logits
    s = t.stats()["per_layer"][layer]
    assert s["tied"] == s["rows"] == IDS.shape[1] and s["differ"] > 0
    assert not torch.equal(got, want)


# ------------------------------------------------------------ end to end ---

def _env():
    env = dict(os.environ)
    env.update(PYTHONPATH=os.path.join(ROOT, "src"), CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
               DRINKME_NO_AUTO_DEPS="1", DRINKME_SLOT_DIR="off", PYTHONWARNINGS="ignore")
    return env


def _gate(script, toy, *extra, fp32: bool = False) -> subprocess.CompletedProcess:
    snap, pack, tok = toy
    return subprocess.run([sys.executable, script, "--snap", snap, "--pack", pack, "--tokenizer", tok,
                           *(() if fp32 else ("--no-fp32",)), "--device", "cpu", "--new", "3", *extra],
                          capture_output=True, text=True, env=_env(), timeout=900)


def _gated(stdout: str) -> list[str]:
    """The lines a verdict rests on: each config's JSON line (its timing left out, as a time) and
    the gated `[qwen4] <config> <part>: kl ...` lines and VERDICT."""
    keep = []
    for line in stdout.splitlines():
        if line.startswith('{"config"') or line.startswith("VERDICT:"):
            keep.append(line)
        elif line.startswith("[qwen4] ") and ": kl " in line and " (floor A " in line \
                and not line.startswith("[qwen4] proposed "):
            keep.append(line)
    return keep


def test_the_gate_end_to_end_on_the_toy(qa, toy, tmp_path):
    """--sets 2 on the toy, floor B (fp32) included: six prompts, and --out's per-position arrays
    are the summary's numbers pooled (KL mean, top-1, the near-tie split, the paired counts), the
    per-prompt numbers are their slices, and the prompt hashes are the prompts'. Both verdict
    lines print, VERDICT last; floor-tieorder's row and its router counts are there."""
    out = tmp_path / "out.json"
    r = _gate(SCRIPT, toy, "--sets", "2", "--out", str(out), fp32=True)
    assert r.returncode in (0, 1), r.stderr[-3000:]
    lines = r.stdout.splitlines()
    assert lines[-1].startswith("VERDICT: ") and lines[-2].startswith("PROPOSED (not the gate): ")
    assert f"sha256 {CORPUS_SHA256}" in lines[0]
    assert any(line.startswith("[qwen4] floor-tieorder routers: 4 x Qwen4MoeTextTopKRouter") for line in lines)
    d = json.loads(out.read_text())
    assert d["sets"] == 2 and d["corpus"]["sha256"] == CORPUS_SHA256 and d["prompts"] == [5, 22, 44] * 2
    snap, _p, tok_path = toy
    from transformers import PreTrainedTokenizerFast

    ps = qa.prompts(PreTrainedTokenizerFast(tokenizer_file=tok_path), d["window"], 2)
    assert d["prompt_sha256"] == [qa.ids_sha256(p) for p in ps]
    P = 6 * 3
    pos = d["positions"]
    assert {k: len(v) for k, v in pos.items()} == {k: P for k in ("prompt", "step", "beyond", "ref_token",
                                                                  "ref_margin")}
    assert pos["prompt"] == [i for i in range(6) for _ in range(3)] and pos["step"] == [0, 1, 2] * 6
    configs = ["floor-self", "floor-eager", "floor-experts", "floor-tieorder", "floor-fp32", "stock",
               "stock-refqsa", "stock-plain", "compressed"]
    assert list(d["per_position"]) == configs
    far = torch.tensor(pos["beyond"], dtype=torch.bool)
    margin = torch.tensor(pos["ref_margin"], dtype=torch.float64)
    assert d["router_ties"]["pooled"]["rows"] == 4 * sum(len(p) + 2 for p in ps)
    for c in configs:
        pp = d["per_position"][c]
        assert {k: len(v) for k, v in pp.items()} == {"kl": P, "agree": P, "gap": P, "ref_gap": P}
        kl = torch.tensor(pp["kl"], dtype=torch.float64)
        agree = torch.tensor(pp["agree"], dtype=torch.bool)
        for key in ("gap", "ref_gap"):
            assert all((g is None) == bool(a) for g, a in zip(pp[key], pp["agree"]))
            assert all(g >= 0 for g in pp[key] if g is not None)
        # the reference's gap to another pick is at least its top-1 minus top-2 margin
        assert all(g >= mg for g, mg in zip(pp["ref_gap"], pos["ref_margin"]) if g is not None)
        for part, m in (("all", torch.ones_like(far)), ("dense", ~far), ("beyond", far)):
            s, sp = d["results"][c][part], d["agreement"][c][part]
            assert s["positions"] == sp["positions"] == int(m.sum())
            assert s["kl_mean"] == float(kl[m].mean())
            assert s["top1"] == float(agree[m].double().mean()) == sp["top1"]
            assert sp["agree"] == int(agree[m].sum())
            near = int((~agree[m] & (margin[m] <= qa.NEAR_TIE_MARGIN)).sum())
            assert (sp["near_tie"], sp["above_margin"]) == (near, int((~agree[m]).sum()) - near)
            assert d["clear_positions"][part] == int((m & (margin > qa.NEAR_TIE_MARGIN)).sum())
        for i, q in enumerate(d["per_prompt"][c]):
            assert q["kl_mean"] == float(kl[3 * i:3 * i + 3].mean())
            assert q["top1"] == float(agree[3 * i:3 * i + 3].double().mean())
    for c in ("stock", "stock-refqsa", "compressed"):
        assert list(d["paired"][c]) == ["floor-self", "floor-eager", "floor-experts", "floor-tieorder",
                                        "floor-fp32"]
        a = torch.tensor(d["per_position"][c]["agree"], dtype=torch.bool)
        for fl, q in d["paired"][c].items():
            f = torch.tensor(d["per_position"][fl]["agree"], dtype=torch.bool)
            assert (q["all"]["both"], q["all"]["only_floor"], q["all"]["only_config"], q["all"]["neither"]) == \
                (int((a & f).sum()), int((f & ~a).sum()), int((a & ~f).sum()), int((~a & ~f).sum()))
            assert sum(v for k, v in q["all"].items() if k != "sign_test_p") == P
        assert set(d["proposed"]["configs"][c]) == {"all", "beyond"}
        for part, v in d["proposed"]["configs"][c].items():
            assert v["clear_positions"] == d["clear_positions"][part]
            assert v["allowed"] == qa.proposed_top1(0, v["floor_above_margin"], v["clear_positions"])[1]
    assert d["verdict"] in ("PASS", "FAIL") and lines[-1] == f"VERDICT: {d['verdict']}"


def test_too_many_sets_are_refused_by_name(toy):
    r = _gate(SCRIPT, toy, "--sets", "100000")
    assert r.returncode == 2 and "--sets 100000: " in r.stderr and "it holds at most --sets " in r.stderr


@pytest.mark.skipif(not _has_old(), reason=f"this clone has no commit {OLD}")
def test_sets_1_prints_the_gated_lines_of_the_script_at_38a9a12(toy, tmp_path):
    """The script and its docs at 38a9a12, and this one with --sets 1, on the same toy: every
    config's JSON line, the gated lines and VERDICT are the same text."""
    old = tmp_path / "old"
    old.mkdir()
    archive = _git("archive", OLD, "bench/qwen4_agreement.py", "docs")
    subprocess.run(["tar", "-x", "-C", str(old)], input=archive, check=True)
    r_old = _gate(str(old / "bench" / "qwen4_agreement.py"), toy)
    r_new = _gate(SCRIPT, toy, "--sets", "1")
    assert r_old.returncode in (0, 1), r_old.stderr[-3000:]
    assert r_new.returncode == r_old.returncode, r_new.stderr[-3000:]
    old_lines, new_lines = _gated(r_old.stdout), _gated(r_new.stdout)
    assert len(old_lines) == 7 + 6 + 1 and old_lines[-1].startswith("VERDICT: ")
    new_lines = [x for x in new_lines if not x.startswith('{"config": "floor-tieorder"')]
    assert new_lines == old_lines
    assert r_new.stdout.splitlines()[0].startswith(r_old.stdout.splitlines()[0])
