"""Where the PLE n-gram table lives (DRINKME_NGRAM_TABLE), and where its rows
sit in the checkpoint's safetensors files. No torch: the serve picker and the
fit arithmetic (packs.py, suggest.py) charge a pack before torch loads, and
read the knob and the table's size from here; the table itself
(serving/ngram_table.MappedTable) is torch's.

The Qwen4 families (qwen4_exp, qwen4_moe) carry one n-gram embedding table per
PLE layer: on Qwen4-35B-A3B 160,003,584 rows of 128 bf16 values, 40.96 GB of a
91.6 GB pack, of which a token reads 16 rows (4,096 bytes). The checkpoint
stores it split into pieces `...ngram_embedding.shard_{k}.weight`, joined in
numeric order of k (arms._SPLIT_PARAMS), or whole as `...ngram_embedding.weight`.

  mapped  the loader never allocates it: each lookup reads its rows from the
          checkpoint file, opened read-only (serving/ngram_table.py). The
          same bytes are read, so it is lossless; the cost is cold reads.
  device  the table is a parameter on the serving device, filled piece by
          piece by serving/engines.stream_checkpoint

placement() is the one decision, for the loader (ngram_table.plan), the fit
charge (mapped_bytes) and the bench and gate scripts alike. With the knob
unset a tree with a table serves it mapped on Linux when the checkpoint
stores it in the form MappedTable reads (locate's), and on the device
otherwise, the boot line saying why; `device` and `mapped` are explicit, and
an explicit `mapped` the checkpoint cannot serve is refused by name. A tree
without a table has no placement.

In the pack the pieces are raw bytes in `checkpoint/remainder.safetensors`,
NOT in numeric order and NOT all adjacent (Qwen4-35B-A3B: shard_10 and
shard_11 sit after shard_1, and one gap of 4,210,688 bytes), each starting at
a file offset that is 200 mod 256, so a row's place is always its piece's
header offset plus its row within the piece, never arithmetic on one base.
"""

from __future__ import annotations

import glob
import json
import os
import re
import struct
import sys
from typing import NamedTuple

from .. import exitcodes

ENV = "DRINKME_NGRAM_TABLE"
PLACEMENTS = ("device", "mapped")
# where the table is mapped by default: Linux, where it was measured
# (Qwen4-35B-A3B on gfx1151, docs/models.md "Qwen4's n-gram table")
DEFAULT_MAPPED_PLATFORMS = ("linux",)
# the transformers classes that hold the table as `ngram_embedding`
# (transformers 5.26: modeling_qwen4_exp, and modeling_qwen4_moe's copy of it)
NGRAM_CLASSES = frozenset({"Qwen4ExpTextNGramEmbedding", "Qwen4MoeTextNGramEmbedding"})
# a checkpoint name of one piece of the table, or of the whole table
_TABLE_NAME = re.compile(r"(.+\.ngram_embedding)(?:\.shard_(\d+))?\.weight")
# safetensors dtype -> bytes per value; the table is BF16 in every checkpoint
# of these families, and the mapped lookup serves BF16 only
_DTYPE_BYTES = {"BF16": 2}


def setting() -> str | None:
    """DRINKME_NGRAM_TABLE as set: "device" or "mapped", None when unset or
    empty (placement() decides); any other value is refused by name."""
    raw = os.environ.get(ENV, "").strip().lower()
    if raw == "":
        return None
    if raw in PLACEMENTS:
        return raw
    raise exitcodes.CantRunHere(f"[drinkme] {ENV}={raw!r} is not one of {'/'.join(PLACEMENTS)}")


class Placement(NamedTuple):
    """Where a tree's n-gram tables are served ("device" or "mapped") and
    why, in the words the boot line carries."""
    where: str
    why: str


def placement(table: bool, refused: str | None = None, platform: str | None = None) -> Placement | None:
    """THE placement of the n-gram tables, for the loader, the fit charge
    and the scripts alike. `table`: the tree (or checkpoint) has one;
    `refused`: why the checkpoint's table cannot be mapped (locate's or the
    loader's refusal), None when it can or was not looked at; `platform`:
    sys.platform unless given.

      knob      table  platform   refused  ->
      any       no     any        any         None (no placement)
      device    yes    any        any         device
      mapped    yes    any        None        mapped
      mapped    yes    any        a reason    refused by name (ValueError)
      unset     yes    not Linux  any         device, the reason said
      unset     yes    Linux      None        mapped
      unset     yes    Linux      a reason    device, the reason said

    An unknown knob value is refused (setting()) whatever the tree. A
    caller may ask first with `refused` None and read the checkpoint only
    when the answer is mapped, then ask again with what it found."""
    knob = setting()
    if not table:
        return None
    if knob == "device":
        return Placement("device", f"{ENV}=device")
    if knob == "mapped":
        if refused is not None:
            raise ValueError(refused)
        return Placement("mapped", f"{ENV}=mapped")
    plat = sys.platform if platform is None else platform
    if plat not in DEFAULT_MAPPED_PLATFORMS:
        return Placement("device", f"the default off Linux ({plat}); {ENV}=mapped maps it")
    if refused is not None:
        return Placement("device", f"the default, but the table cannot be mapped: {refused}")
    return Placement("mapped", f"the default on Linux; {ENV}=device holds it on the device")


class Piece(NamedTuple):
    """One stored piece of a table: `rows` rows of `cols` values starting at
    byte `offset` of file `path` (the safetensors header's data offset plus
    the header's own length and the 8-byte prefix)."""
    path: str
    offset: int
    rows: int
    cols: int
    name: str


def read_header(path: str) -> tuple[int, dict]:
    """(byte offset of the data section, header dict) of one safetensors
    file, opened read-only."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def locate(files, place) -> dict[str, list[Piece]]:
    """{skeleton path of a table's module: its pieces in row order} off the
    safetensors headers of `files` alone (no tensor bytes read). `place`
    maps a checkpoint tensor name to (module path, piece index) for a piece
    of a table, (module path, None) for a table stored whole, or None for
    any other tensor. A table's piece indices must run 0..n-1, every piece
    must be BF16 [rows, cols] with one `cols`, and a table stored whole is
    one piece; anything else is refused by name."""
    found: dict[str, dict] = {}
    for path in files:
        data, header = read_header(path)
        for tname, info in header.items():
            if tname == "__metadata__":
                continue
            hit = place(tname)
            if hit is None:
                continue
            base, k = hit
            if info["dtype"] not in _DTYPE_BYTES or len(info["shape"]) != 2:
                raise ValueError(f"{path}: {tname} is {info['dtype']} {info['shape']}; the mapped "
                                 f"n-gram table reads 2D {'/'.join(_DTYPE_BYTES)} only")
            rows, cols = (int(x) for x in info["shape"])
            a, b = (int(x) for x in info["data_offsets"])
            if b - a != rows * cols * _DTYPE_BYTES[info["dtype"]]:
                raise ValueError(f"{path}: {tname} spans {b - a} bytes, not {rows} x {cols} "
                                 f"{info['dtype']}")
            pieces = found.setdefault(base, {})
            key = -1 if k is None else k
            if key in pieces:
                raise ValueError(f"{tname}: piece {k} of {base} is stored twice")
            pieces[key] = Piece(path, data + a, rows, cols, tname)
    out = {}
    for base, pieces in found.items():
        ks = sorted(pieces)
        if -1 in pieces and len(pieces) > 1:
            raise ValueError(f"{base} is stored both whole and in pieces")
        if ks != [-1] and ks != list(range(len(ks))):
            raise ValueError(f"checkpoint pieces of {base}.weight are {ks[:8]}..., not 0..{len(ks) - 1}")
        cols = {p.cols for p in pieces.values()}
        if len(cols) != 1:
            raise ValueError(f"the pieces of {base}.weight have {sorted(cols)} columns, not one width")
        out[base] = [pieces[k] for k in ks]
    return out


def _checkpoint_files(pack_dir: str) -> list[str]:
    from ..codec.pack import embedded_dir

    return sorted(glob.glob(os.path.join(embedded_dir(pack_dir), "*.safetensors")))


def placement_from_env() -> str:
    """placement()'s answer for a tree with a table before any checkpoint
    is read ("mapped" or "device"; it may still fall back to device once
    the table is read). Kept for bench/qwen4_agreement.py as of 38a9a12,
    which tests/test_qwen4_agreement.py runs beside today's; a caller with
    the checkpoint at hand asks checkpoint_placement."""
    return placement(True).where


def _by_name(tname: str):
    """locate's `place` off a checkpoint name alone: (the table's name
    without `.weight`, its piece index or None) for every
    `...ngram_embedding[.shard_k].weight`, None for any other tensor."""
    m = _TABLE_NAME.fullmatch(tname)
    if m is None:
        return None
    return m.group(1), None if m.group(2) is None else int(m.group(2))


def checkpoint_placement(files) -> Placement | None:
    """placement() for the checkpoint `files` (safetensors paths) off their
    headers alone: whether they store an n-gram table, and whether locate
    reads it (asked only when the answer could be mapped). None for files
    without a table, or with a header that does not parse (the loader
    refuses that one by name)."""
    try:
        table = any(_TABLE_NAME.fullmatch(t) for path in files for t in read_header(path)[1])
    except (OSError, ValueError, struct.error):
        table = False
    chosen = placement(table)
    if chosen is None or chosen.where != "mapped":
        return chosen
    try:
        locate(files, _by_name)
    except ValueError as e:
        return placement(True, str(e))
    return chosen


def pack_placement(pack_dir: str) -> Placement | None:
    """checkpoint_placement() of a self-contained pack's embedded checkpoint;
    None for a pack without one (the loader then reads the snapshot)."""
    return checkpoint_placement(_checkpoint_files(pack_dir))


def table_bytes(pack_dir: str) -> int:
    """The n-gram tables' bytes in a self-contained pack's embedded
    checkpoint (every tensor named `...ngram_embedding[.shard_k].weight`,
    off the headers), 0 for a pack without one, without an embedded
    checkpoint, or with a header that does not parse (the loader refuses
    that one by name; the fit charges the table as resident meanwhile)."""
    total = 0
    for path in _checkpoint_files(pack_dir):
        try:
            _data, header = read_header(path)
        except (OSError, ValueError, struct.error):
            return 0
        for tname, info in header.items():
            if tname != "__metadata__" and _TABLE_NAME.fullmatch(tname):
                a, b = info["data_offsets"]
                total += int(b) - int(a)
    return total


def mapped_bytes(pack_dir: str) -> int:
    """What serving the pack leaves off the device under the placement the
    loader will choose (pack_placement): the n-gram tables' bytes
    (table_bytes) when mapped, 0 when on the device or for a pack without a
    table. A pack whose raw tensors are not embedded charges its tables as
    resident (an over-charge, never an under-charge), and so does one whose
    table DRINKME_NGRAM_TABLE=mapped cannot read: the loader refuses that
    pack by name, and a scan of the packs (packs.local_packs) never raises."""
    try:
        chosen = pack_placement(pack_dir)
    except ValueError:
        return 0
    if chosen is None or chosen.where != "mapped":
        return 0
    return table_bytes(pack_dir)
