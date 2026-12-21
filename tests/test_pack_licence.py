"""A pack retains the model's licence text. OpenMDW-1.1 (NVIDIA Nemotron) and
Apache-2.0 both require a distributor to keep a copy of the agreement, and a
pack redistributes the model, so what `drinkme pack` fetches and embeds must
include the upstream LICENSE/NOTICE files byte for byte
(serving/checkpoint.SNAPSHOT_PATTERNS fetches them, codec/pack._EMBED_PATTERNS
embeds them)."""

from __future__ import annotations

import fnmatch
import json
import os

import pytest

torch = pytest.importorskip("torch")

from drinkme.codec.pack import EMBED_SUBDIR, _EMBED_PATTERNS, pack_model  # noqa: E402
from drinkme.serving.checkpoint import SNAPSHOT_PATTERNS  # noqa: E402
from tests.test_pack_identity import _toy_checkpoint  # noqa: E402

OPENMDW_HEAD = b"OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)\n"


def _matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


@pytest.mark.parametrize("name", ["LICENSE", "LICENSE.md", "LICENSE.txt", "NOTICE", "NOTICE.txt"])
def test_every_licence_file_a_fresh_snapshot_fetches_is_embeddable(name):
    assert _matches(name, SNAPSHOT_PATTERNS)
    assert _matches(name, _EMBED_PATTERNS)


def test_a_pack_embeds_the_upstream_licence_byte_for_byte(tmp_path):
    model = str(tmp_path / "model")
    _toy_checkpoint(model, seed=5)
    text = b"Copyright (c) 2026 NVIDIA CORPORATION\n\n" + OPENMDW_HEAD + b"retain a copy of this agreement\n"
    with open(os.path.join(model, "LICENSE"), "wb") as f:
        f.write(text)
    pack = str(tmp_path / "pack")
    pack_model(model, None, pack, progress=lambda *_a, **_k: None)
    with open(os.path.join(pack, "meta.json")) as f:
        meta = json.load(f)
    assert "LICENSE" in meta["embedded"]["files"]
    with open(os.path.join(pack, EMBED_SUBDIR, "LICENSE"), "rb") as f:
        assert f.read() == text
