"""A dense pack's bytes are pinned: the MoE pack plumbing (expert records,
the meta.json `experts` block, docs/pack-format.md) must leave every pack
of a model without experts exactly as drinkme 1.2.0 wrote it.

The toy (tests/moe_toys.write_dense_toy) is bit patterns from a seeded
NumPy generator and a hand-written config.json, in a fabricated hub-cache
layout bound to a fixed commit, so the pack is the same bytes on any
machine: every npz file (their sha256s are inside the manifest digest), the
embedded checkpoint (its file hashes too) and the source identity. The
digests below were computed by this test's code on main at 6556717
(drinkme 1.2.0's pack code), before the MoE plumbing existed.

meta.json is pinned too, less its three machine-dependent fields: the
two timings and the encoder's name (native and numpy write the same bytes).
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

pytest.importorskip("torch")

from tests.moe_toys import write_dense_toy  # noqa: E402

REPO = "source/dense"
COMMIT = "d" * 40
VOLATILE = ("packSeconds", "radixEncodeSeconds", "radixEncoder")

GOLDEN_MANIFEST = "0954b593beac35bb011c434e5d78fa5166fa639f850ed17ba24c3c014865f602"
GOLDEN_META = "65507c89d561a06853d099c49d2ba039facaf5b39c2a7913877e6b92e6a49675"


def _meta_digest(meta: dict) -> str:
    kept = {k: v for k, v in meta.items() if k not in VOLATILE}
    blob = json.dumps(kept, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def pack_dense_toy(tmp_path) -> dict:
    from drinkme import arms
    from drinkme.codec.pack import pack_model
    from drinkme.serving import checkpoint

    snap = os.path.join(str(tmp_path), "hub", "models--source--dense", "snapshots", COMMIT)
    write_dense_toy(snap)
    resolve = lambda repo, revision=None: repo if os.path.isdir(repo) else snap  # noqa: E731
    out = os.path.join(str(tmp_path), "pack")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checkpoint, "snapshot_dir", resolve)
        mp.setattr(arms, "snapshot_dir", resolve)
        pack_model(REPO, COMMIT, out, progress=lambda *_: None)
    with open(os.path.join(out, "meta.json")) as f:
        return json.load(f)


def test_a_dense_pack_is_the_bytes_drinkme_1_2_0_wrote(tmp_path):
    meta = pack_dense_toy(tmp_path)
    assert "experts" not in meta
    assert meta["tensorCount"] == 5 and meta["radixTensorCount"] == 5
    assert meta["manifestSha256"] == GOLDEN_MANIFEST
    assert _meta_digest(meta) == GOLDEN_META
