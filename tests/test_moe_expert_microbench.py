"""bench/moe_expert_microbench.py's host side, on the CPU: the index tables
its grouped launches read (the contract T3's CompressedExperts inherits)
and the synthetic-route sampler. No GPU, no weights.

The tables are checked by replaying the two launch structures' semantics
in numpy -- `pairs` (one M=1 program per (token, expert) pair's row, x by
the pair's token for gate_up and by the pair for down) and `union` (one
program per touched expert's row, applied to its group's columns through
xcol / ocol) -- against the per-pair product they must equal.
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

pytest.importorskip("triton")  # the bench defines its kernels at import

HERE = os.path.dirname(os.path.abspath(__file__))


def _bench():
    spec = importlib.util.spec_from_file_location(
        "moe_expert_microbench_under_test", os.path.join(HERE, "..", "bench", "moe_expert_microbench.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mb():
    return _bench()


def _replay(mb, idx, E=11, R_gu=6, R_dn=5, C_gu=7, C_dn=3, seed=0):
    """Both structures' outputs from the tables, and the per-pair truth."""
    rng = np.random.default_rng(seed)
    T, k = idx.shape
    W_gu = rng.standard_normal((E * R_gu, C_gu))
    W_dn = rng.standard_normal((E * R_dn, C_dn))
    x = rng.standard_normal((T, C_gu))
    h = rng.standard_normal((T * k, C_dn))
    t = mb.pair_tables(idx)
    P = T * k
    truth_gu = np.stack([W_gu[e * R_gu:(e + 1) * R_gu] @ x[p // k] for p, e in enumerate(idx.reshape(-1))])
    truth_dn = np.stack([W_dn[e * R_dn:(e + 1) * R_dn] @ h[p] for p, e in enumerate(idx.reshape(-1))])
    # pairs: program i is row rows[i]; its x row is xrow[i // R] (gate_up) or i // R (down)
    rows = mb.expert_rows(t["pair_expert"], R_gu)
    pairs_gu = np.array([W_gu[r] @ x[t["pair_token"][i // R_gu]] for i, r in enumerate(rows)]).reshape(P, R_gu)
    rows = mb.expert_rows(t["pair_expert"], R_dn)
    pairs_dn = np.array([W_dn[r] @ h[i // R_dn] for i, r in enumerate(rows)]).reshape(P, R_dn)
    # union: program i is row rows[i] of group g = i // R; column j reads x row
    # xcol[g, j] and writes out row ocol[g, j] (-1: nothing)
    union = []
    for W, R, src, xc, oc in ((W_gu, R_gu, x, t["gu_xcol"], t["gu_ocol"]),
                              (W_dn, R_dn, h, t["dn_xcol"], t["dn_ocol"])):
        out = np.full((P, R), np.nan)
        for i, r in enumerate(mb.expert_rows(t["group_expert"], R)):
            g = i // R
            for j in range(xc.shape[1]):
                if oc[g, j] >= 0:
                    out[oc[g, j], i % R] = W[r] @ src[xc[g, j]]
        union.append(out)
    return t, (truth_gu, truth_dn), (pairs_gu, pairs_dn), tuple(union)


@pytest.mark.parametrize("idx", [
    np.array([[3, 1, 9, 4]]),                                  # B=1: union == pairs
    np.array([[3, 1, 9, 4], [3, 2, 9, 10], [1, 2, 3, 0]]),     # shared experts across tokens
    np.tile(np.array([[5, 6, 7, 8]]), (19, 1)),                # an expert picked 19 times: 3 groups
], ids=["one-token", "shared", "split"])
def test_both_structures_compute_every_pair(mb, idx):
    t, truth, pairs, union = _replay(mb, idx)
    for got in (pairs, union):
        np.testing.assert_allclose(got[0], truth[0], rtol=1e-12)
        np.testing.assert_allclose(got[1], truth[1], rtol=1e-12)
    # the union reads each touched expert once, except an expert picked by
    # more than 8 tokens, which splits into ceil(n / 8) groups
    counts = np.bincount(idx.reshape(-1))
    want = sum(-(-int(c) // 8) for c in counts if c)
    assert len(t["group_expert"]) == want
    assert list(t["experts"]) == sorted(set(idx.reshape(-1).tolist()))
    assert t["mc"] <= 8 and t["gu_xcol"].shape[1] == t["mc"]


def test_expert_rows_are_the_records_rows(mb):
    assert mb.expert_rows(np.array([2, 0]), 3).tolist() == [6, 7, 8, 0, 1, 2]
    rows = mb.expert_rows(np.array([127]), 1536)
    assert rows.dtype == np.int32 and rows[0] == 127 * 1536 and rows[-1] == 128 * 1536 - 1


def test_topk_draw_is_k_distinct_experts(mb):
    rng = np.random.default_rng(1)
    p = mb.family_weights("dirichlet", 0.8, rng.permutation(32))
    assert abs(p.sum() - 1) < 1e-12 and (p > 0).all()
    sets = mb.topk_draw(np.log(p), rng.gumbel(size=(500, 32)), 8)
    assert sets.shape == (500, 8)
    assert all(len(set(row)) == 8 for row in sets.tolist())


def test_uniform_coverage_matches_the_formula(mb):
    rng = np.random.default_rng(2)
    E, k, B, D = 128, 8, 8, 4000
    p = mb.family_weights("zipf", 0.0, np.arange(E))
    sets = mb.topk_draw(np.log(p), rng.gumbel(size=(D * B, E)), k).reshape(D, B, k)
    cov = mb.coverage_of(sets, E).mean()
    assert abs(cov - (1 - (1 - k / E) ** B)) < 0.005


def test_gamma_quantiles_at_shape_one_are_exponential(mb):
    q = mb.gamma_quantiles(1.0, 16)
    u = (np.arange(16)[::-1] + 0.5) / 16
    np.testing.assert_allclose(q, -np.log1p(-u), rtol=1e-6)
