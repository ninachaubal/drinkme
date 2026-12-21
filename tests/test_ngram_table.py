"""DRINKME_NGRAM_TABLE (serving/ngram_layout.py, serving/ngram_table.py): the
Qwen4 PLE n-gram table either read from the checkpoint file on each lookup
(mapped: the default on Linux when the checkpoint stores it in the form the
lookup reads) or a parameter on the device.

  rows     the mapped lookup's rows are an independent oracle's (a plain
           pread at the header's offset, written here apart from the
           lookup's own offset code) bit for bit, on a split table stored
           out of numeric order, not adjacent, across two files and off
           any alignment: the first and last row of every piece and every
           row that crosses a page
  load     the qwen4_moe toys (both layouts) packed and loaded under each
           placement: under mapped no tensor of the table exists in the
           tree, the pack's file is opened read-only, and the logits are
           the device tree's bit for bit through a prefill and decode steps
  engine   the same through HFEngine: a conversation that extends its
           slot, a regenerated turn restored from a context checkpoint, and
           n-gram speculation with rejected drafts rewound; every logit row
           and every token identical between the placements
  knob     the decision table (ngram_layout.placement): platform, table,
           knob and a table the lookup cannot read; an unknown value
           refused by name; the loader under the default maps the table,
           holds a table it cannot map on the device with the reason on the
           boot line, and refuses it under an explicit mapped; a tree
           without a table is unchanged; the fit charge follows the default
           and leaves out a mapped table and only a mapped one
  fixes    a table collected without close() closes its descriptors, and
           a close()d one closes nothing twice; the decode step's
           posix_fadvise is skipped where the os module has none (macOS)
"""

from __future__ import annotations

import fcntl
import gc
import glob
import json
import os
import re
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.qwen4_toys import write_qwen4_exp_toy  # noqa: E402
from tests.test_moe_pack import COMMIT, REPO, _pack, _resolver, _snapshot  # noqa: E402
from tests.test_qwen4_exp import _torch_delta_rules  # noqa: E402,F401 (autouse, module scope)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ENV = "DRINKME_NGRAM_TABLE"
COLS = 128  # the real table's width: 256-byte rows
PAGE = 4096
BASE = "model.layers.1.ple.ple_embedding.ngram_embedding"
# rows of piece k; where each piece is stored: two files, out of numeric order
SIZES = [37, 52, 40, 33, 41, 64, 29]
STORED = {"a.safetensors": [5, 0, 3, 6], "b.safetensors": [2, 4, 1]}


# ------------------------------------------------------------- the oracle ---
# Written apart from serving/ngram_layout and ngram_table: its own header
# read, its own offset, a plain pread.

def _oracle(path: str, tensor: str, row: int) -> tuple[bytes, int]:
    """(the bytes of row `row` of `tensor` in safetensors file `path`, its
    file offset)."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(n))[tensor]
    width = info["shape"][1] * 2
    at = 8 + n + info["data_offsets"][0] + row * width
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.pread(fd, width, at), at
    finally:
        os.close(fd)


def _write(path: str, entries) -> None:
    """A safetensors file of `entries` ((name, dtype, shape, bytes)) stored
    in the order given, its data section starting at 200 mod 256 as the
    real pack's does."""
    header, blobs, pos = {}, [], 0
    for name, dtype, shape, blob in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(blob)]}
        blobs.append(blob)
        pos += len(blob)
    raw = json.dumps(header).encode()
    raw += b" " * ((200 - 8 - len(raw)) % 256)
    with open(path, "wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw + b"".join(blobs))


def _split_table(root: str):
    """The table's pieces in two files (STORED), each piece followed by a
    filler tensor (768 bytes, and once 77, so the pieces after it sit at
    odd offsets); the files made read-only. Returns ({piece: (file,
    tensor)}, the whole table as uint16 [rows, COLS])."""
    rng = np.random.default_rng(7)
    pieces = [rng.integers(0, 1 << 16, (r, COLS), dtype=np.uint16) for r in SIZES]
    where = {}
    for fname, ks in STORED.items():
        path = os.path.join(root, fname)
        entries = []
        for i, k in enumerate(ks):
            tname = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
            entries.append((tname, "BF16", [SIZES[k], COLS], pieces[k].tobytes()))
            fill = 77 if (fname, i) == ("a.safetensors", 1) else 768
            entries.append((f"model.language_model.filler_{fname[0]}{i}", "U8", [fill], bytes(fill)))
            where[k] = (path, tname)
        _write(path, entries)
        os.chmod(path, 0o444)
    return where, np.concatenate(pieces)


def _mapped(where):
    from drinkme.arms import split_param
    from drinkme.serving.ngram_layout import locate
    from drinkme.serving.ngram_table import MappedTable

    def place(tname):
        hit = split_param("qwen4_moe", tname.replace("model.language_model.", "model."))
        return None if hit is None else (hit[0], hit[2])

    found = locate(sorted({p for p, _ in where.values()}), place)
    assert list(found) == [BASE]
    return MappedTable(found[BASE], sum(SIZES), BASE)


def _bits(t) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).numpy().view(np.uint16)


def test_the_mapped_rows_are_the_oracles_bit_for_bit(tmp_path):
    """Every piece's first and last row, every row that crosses a page and
    200 more drawn at random, asked for one id at a time (the decode path)
    and all at once in a [1, T, 16] batch (the pool), are the oracle's
    bytes; the table holds the rows in numeric piece order."""
    from drinkme.serving import ngram_table

    where, full = _split_table(str(tmp_path))
    table = _mapped(where)
    starts = np.cumsum([0] + SIZES[:-1])
    want, crossing, odd = {}, 0, 0
    for k, (path, tname) in where.items():
        for r in range(SIZES[k]):
            blob, at = _oracle(path, tname, r)
            cross = at // PAGE != (at + 2 * COLS - 1) // PAGE
            if r in (0, SIZES[k] - 1) or cross:
                want[int(starts[k] + r)] = blob
                crossing += cross
                odd += at % 2
    rng = np.random.default_rng(1)
    for g in rng.integers(0, sum(SIZES), 200):
        k = int(np.searchsorted(starts, g, side="right") - 1)
        want[int(g)] = _oracle(*where[k], int(g - starts[k]))[0]
    assert crossing >= 8 and odd > 0 and len(want) > 2 * len(SIZES)
    ids = np.array(sorted(want), dtype=np.int64)
    one = [_bits(table(torch.tensor([[[int(g)]]])))[0, 0, 0].tobytes() for g in ids]
    assert one == [want[int(g)] for g in ids]
    T = -(-ids.size // 16)
    batch = np.resize(rng.permutation(ids), T * 16).reshape(1, T, 16)
    assert batch.size > ngram_table.SMALL
    got = _bits(table(torch.from_numpy(batch)))
    assert got.shape == (1, T, 16, COLS)
    assert [got[0, t, h].tobytes() for t in range(T) for h in range(16)] \
        == [want[int(g)] for g in batch.reshape(-1)]
    # the whole table, through the pool, in numeric piece order
    every = torch.arange(sum(SIZES)).view(1, -1, 1)
    assert np.array_equal(_bits(table(every)).reshape(-1, COLS), full)
    print(f"oracle rows equal: {len(ids)} one at a time, {batch.size} batched "
          f"({crossing} crossing a page, {odd} at odd offsets), {full.shape[0]} whole")


def test_the_table_is_opened_read_only_and_refuses_ids_outside_it(tmp_path):
    where, _full = _split_table(str(tmp_path))
    table = _mapped(where)
    assert table._fds and all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
                              for fd in table._fds)
    for bad in (-1, sum(SIZES)):
        with pytest.raises(IndexError, match="out of range"):
            table(torch.tensor([[[bad]]]))
    assert not isinstance(table.weight, torch.Tensor) and table.weight.device.type == "cpu"
    assert list(table.parameters()) == [] and list(table.buffers()) == []
    table.close()


def test_a_misnumbered_piece_is_refused_by_name(tmp_path):
    from drinkme.serving.ngram_layout import locate

    where, _full = _split_table(str(tmp_path))
    files = sorted({p for p, _ in where.values()})

    def skip_three(tname):
        m = re.search(r"\.shard_(\d+)\.weight$", tname)
        return None if m is None or m.group(1) == "3" else (BASE, int(m.group(1)))

    with pytest.raises(ValueError, match=r"pieces of .*ngram_embedding.weight are \[0, 1, 2, 4"):
        locate(files, skip_three)


def _fds_on(paths) -> list[int] | None:
    """This process's descriptors open on any of `paths` (/proc/self/fd),
    None where there is no /proc/self/fd."""
    if not os.path.isdir("/proc/self/fd"):
        return None
    want = {os.path.realpath(p) for p in paths}
    out = []
    for name in os.listdir("/proc/self/fd"):
        try:
            if os.path.realpath(os.readlink(f"/proc/self/fd/{name}")) in want:
                out.append(int(name))
        except OSError:
            pass
    return sorted(out)


def _closed(fd: int, st: os.stat_result) -> bool:
    """Descriptor `fd` no longer names the file `st` was taken of: closed,
    or its number reused for another file."""
    try:
        now = os.fstat(fd)
    except OSError:
        return True
    return (now.st_dev, now.st_ino) != (st.st_dev, st.st_ino)


def test_a_table_collected_without_close_closes_its_descriptors(tmp_path):
    """A MappedTable dropped without close(), after lookups on both paths
    (the pool started): del + gc.collect() closes its descriptors (and the
    mappings' own), and so does a table whose __init__ refused a piece
    after opening the files."""
    from drinkme.serving.ngram_layout import Piece
    from drinkme.serving.ngram_table import MappedTable

    where, full = _split_table(str(tmp_path))
    paths = sorted({p for p, _ in where.values()})
    before = _fds_on(paths)
    table = _mapped(where)
    every = torch.arange(sum(SIZES)).view(1, -1, 1)
    assert np.array_equal(_bits(table(every)).reshape(-1, COLS), full) and table._pool is not None
    table(torch.tensor([[[3]]]))
    fds = {fd: os.fstat(fd) for fd in table._fds}
    assert len(fds) == len(paths) and table._release.alive
    if before is not None:
        assert set(fds) <= set(_fds_on(paths))
    del table
    gc.collect()
    assert all(_closed(fd, st) for fd, st in fds.items())
    if before is not None:
        assert _fds_on(paths) == before

    bad = [Piece(paths[0], 1 << 30, 4, COLS, "past.the.end")]
    with pytest.raises(ValueError, match="runs past the end"):
        MappedTable(bad, 4, "bad")
    gc.collect()
    if before is not None:
        assert _fds_on(paths) == before


def test_close_then_collection_closes_nothing_twice(tmp_path):
    """close() runs the finalizer itself: the descriptors closed once, a
    second close() and the table's collection close nothing, so a
    descriptor number reused after close() stays open."""
    where, _full = _split_table(str(tmp_path))
    table = _mapped(where)
    n = len(table._fds)
    table.close()
    assert table._fds == [] and table._maps == [] and not table._release.alive
    table.close()
    other = [os.open(where[0][0], os.O_RDONLY) for _ in range(n + 2)]
    try:
        stats = {fd: os.fstat(fd) for fd in other}
        del table
        gc.collect()
        assert not any(_closed(fd, st) for fd, st in stats.items())
    finally:
        for fd in other:
            os.close(fd)


def test_the_decode_steps_fadvise_where_the_os_has_it(tmp_path, monkeypatch):
    """A decode step's rows (at most SMALL ids) are announced with
    posix_fadvise(WILLNEED), one call per row at its own file offset and
    descriptor, in the ids' order per file, then gathered; with the os
    module's posix_fadvise taken away (macOS has none) the same rows come
    back and nothing is announced."""
    from drinkme.serving import ngram_table

    where, full = _split_table(str(tmp_path))
    table = _mapped(where)
    ids = np.array([0, 40, 100, 200, 3, sum(SIZES) - 1], dtype=np.int64)
    assert ids.size <= ngram_table.SMALL
    calls, real = [], os.posix_fadvise
    monkeypatch.setattr(os, "posix_fadvise", lambda *a: calls.append(a) or real(*a))
    got = _bits(table(torch.from_numpy(ids).view(1, -1, 1))).reshape(-1, COLS)
    assert np.array_equal(got, full[ids])
    off, files = table.offsets(ids)
    assert len(set(files.tolist())) == 2  # both files, so both descriptors
    assert calls == [(table._fds[f], int(o), 2 * COLS, os.POSIX_FADV_WILLNEED)
                     for f in range(len(table._fds)) for o, g in zip(off, files) if g == f]
    calls.clear()
    monkeypatch.delattr(os, "posix_fadvise")
    assert not hasattr(os, "posix_fadvise")
    got = _bits(table(torch.from_numpy(ids).view(1, -1, 1))).reshape(-1, COLS)
    assert np.array_equal(got, full[ids]) and calls == []
    table.close()


# --------------------------------------------------------------- the toys ---

def _table_rows(snap: str) -> int:
    from tests.qwen4_toys import ngram_rows

    with open(os.path.join(snap, "config.json")) as f:
        cfg = json.load(f)
    return ngram_rows(cfg.get("text_config", cfg))


@pytest.fixture(scope="module", params=["composite", "text"])
def toy_pack(request, tmp_path_factory):
    """(snapshot, pack dir): the qwen4_moe toy in a layout, packed, every
    safetensors file of the snapshot and the pack made read-only."""
    root = str(tmp_path_factory.mktemp(f"qwen4_moe-{request.param}"))
    snap = _snapshot(root)
    write_qwen4_exp_toy(snap, composite=request.param == "composite", family="qwen4_moe")
    pack_dir = _pack(snap, os.path.join(root, "pack"))
    for f in glob.glob(os.path.join(snap, "*.safetensors")) + glob.glob(
            os.path.join(pack_dir, "**", "*.safetensors"), recursive=True):
        os.chmod(f, 0o444)
    return snap, pack_dir


def _load(snap: str, pack_dir: str, placement: str):
    from drinkme.serving import checkpoint
    from drinkme.serving.engines import build_compressed_model

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(ENV, placement)
        mp.setattr(checkpoint, "snapshot_dir", _resolver(snap))
        model, *_ = build_compressed_model(REPO, COMMIT, pack_dir, device="cpu")
    return model


def _decode(model, ids, steps: int):
    """Logits of a prefill of `ids` and of `steps` greedy decode steps over
    one cache, and the tokens chosen."""
    from drinkme.serving.kvcache import LiveStaticCache

    cache = LiveStaticCache(config=model.config, max_cache_len=128)
    out, toks = [], []
    with torch.no_grad():
        logits = model(ids, cache=cache, use_cache=True).logits
        for _ in range(steps):
            out.append(logits[0].float())
            toks.append(int(logits[0, -1].argmax()))
            logits = model(torch.tensor([[toks[-1]]]), cache=cache, use_cache=True).logits
    out.append(logits[0].float())
    return out, toks


def test_mapped_serves_the_device_trees_logits_from_the_packs_file_read_only(toy_pack, capsys):
    """The toy packed, loaded under each placement: mapped holds a
    MappedTable over the pack's own checkpoint file, opened O_RDONLY, and no
    tensor of the table's size anywhere in the tree (the trees differ by
    exactly the table's elements); the boot line names the placement; the
    logits of a prefill and four decode steps are bit for bit the device
    tree's, and so are the tokens."""
    from drinkme.codec.pack import embedded_dir
    from drinkme.serving.ngram_table import MappedTable

    snap, pack_dir = toy_pack
    capsys.readouterr()
    dev = _load(snap, pack_dir, "device")
    dev_out = capsys.readouterr().out
    mapped = _load(snap, pack_dir, "mapped")
    map_out = capsys.readouterr().out
    assert re.search(r"n-gram table: device, \S+ngram_embedding \[\d+, \d+\] bfloat16", dev_out)
    assert "n-gram table: mapped" not in dev_out
    assert re.search(r"n-gram table: mapped \(MappedTable\), \S+ngram_embedding .* not resident",
                     map_out)

    rows = _table_rows(snap)
    table = mapped.get_submodule(BASE)
    assert isinstance(table, MappedTable) and table.num_embeddings == rows
    assert not isinstance(dev.get_submodule(BASE), MappedTable)
    cols = int(dev.get_submodule(BASE).weight.shape[1])
    assert table.embedding_dim == cols
    tensors = list(mapped.parameters()) + list(mapped.buffers())
    assert not [t.shape for t in tensors if t.numel() == rows * cols or t.shape[:1] == (rows,)]
    count = lambda m: sum(t.numel() for t in list(m.parameters()) + list(m.buffers()))  # noqa: E731
    assert count(dev) - count(mapped) == rows * cols
    assert table.paths and all(os.path.dirname(p) == os.path.normpath(embedded_dir(pack_dir))
                               for p in table.paths)
    assert all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY for fd in table._fds)

    ids = torch.tensor([[3, 17, 5, 30, 22, 9, 41, 2, 33, 11, 7, 50, 1, 4, 55, 28] * 2])
    (a, ta), (b, tb) = _decode(dev, ids, 4), _decode(mapped, ids, 4)
    assert ta == tb
    assert len(a) == len(b) == 5
    for i, (x, y) in enumerate(zip(a, b)):
        assert torch.isfinite(x).all() and torch.equal(x, y), i
    print(f"logits bit-identical: prefill {ids.shape[1]} + {len(ta)} decode steps, tokens {ta}")


# ------------------------------------------------------------- the engine ---

@pytest.fixture(scope="module")
def tiny_snap(tmp_path_factory):
    """The serving tests' tiny Qwen4MoeForCausalLM (tests/qwen4_toys.
    tiny_qwen4_exp) written as a bf16 checkpoint snapshot, its n-gram table
    split into four pieces `shard_{k}` (stored in name order: shard_0 ..
    shard_3 here, and joined by number), the files read-only."""
    from safetensors.torch import save_file

    from tests.qwen4_toys import tiny_qwen4_exp

    model, cfg = tiny_qwen4_exp(family="qwen4_moe")
    snap = _snapshot(str(tmp_path_factory.mktemp("tiny-qwen4_moe")))
    tensors = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
               for k, v in model.state_dict().items()}
    table = tensors.pop(f"{BASE}.weight")
    for k, piece in enumerate(table.chunk(4)):
        tensors[f"{BASE}.shard_{k}.weight"] = piece.clone()
    save_file(tensors, os.path.join(snap, "model.safetensors"), metadata={"format": "pt"})
    conf = cfg.to_dict()
    conf.update(architectures=["Qwen4MoeForCausalLM"], dtype="bfloat16")
    with open(os.path.join(snap, "config.json"), "w") as f:
        json.dump(conf, f)
    os.chmod(os.path.join(snap, "model.safetensors"), 0o444)
    return snap


def _engine(snap: str, placement: str):
    """HFEngine over the tiny checkpoint's streamed tree (stream_checkpoint,
    the loader the knob lives in) under `placement`."""
    from drinkme import arms
    from drinkme.serving import qsa
    from drinkme.serving.engines import HFEngine
    from tests.qwen4_toys import word_tokenizer

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(ENV, placement)
        model = arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)
        mp.delenv("DRINKME_PREFIX_SLOTS", raising=False)
        assert qsa.install(model) == "batched"
        eng = HFEngine(model, word_tokenizer(), model_id="toy", arm="test", meta={}, ctx=512)
    return eng, model


def _record(model):
    """Every logit row the model computes and every n-gram lookup's rows,
    appended in call order."""
    seen = []
    model.lm_head.register_forward_hook(lambda m, a, out: seen.append(("logits", out.detach().clone())))
    ple = model.get_submodule(BASE.rpartition(".")[0])
    ple.register_forward_hook(lambda m, a, out: seen.append(("ngram", out.detach().clone())))
    return seen


# a prompt the tiny bf16 model continues for 24 tokens without stopping
REP = " ".join(["w5 w6 w7 w8 w9 w10"] * 8)


def _greedy(eng, msgs, n: int = 10):
    from drinkme.serving.engine import GenerationRequest, SampleParams, complete

    return complete(eng, GenerationRequest(msgs, SampleParams(temperature=0.0, max_tokens=n)),
                    lambda d: True)


def _conversation(eng, planted):
    """A greedy conversation through `eng`: three turns that extend the slot,
    a regenerated last turn (restored from a context checkpoint), then REP
    under n-gram speculation whose proposer is `planted` (tests/
    test_mtp_mlx.py's oracle: the serial continuation, every other draft's
    third token wrong). Returns each request's (text, cached tokens,
    completion tokens)."""
    from drinkme.serving import ngram

    base = " ".join(f"w{(i * 7) % 90 + 3}" for i in range(30))
    convo, out = [{"role": "user", "content": base}], []
    for t in range(3):
        res = _greedy(eng, convo)
        out.append((res.text, res.cached_tokens, res.completion_tokens))
        convo += [{"role": "assistant", "content": res.text},
                  {"role": "user", "content": f"w{t + 5} w9 w{t + 11} " * 3}]
    res = _greedy(eng, convo[:-3] + [{"role": "user", "content": "w40 w41 w42 w43 " * 3}])
    out.append((res.text, res.cached_tokens, res.completion_tokens))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ngram.NgramProposer, "propose", planted)
        res = _greedy(eng, [{"role": "user", "content": REP}], n=24)
    out.append((res.text, res.cached_tokens, res.completion_tokens))
    return out


def _oracle_proposer(ref: list[int], n_prompt: int):
    calls = []

    def propose(self, k):
        g = len(self.index.ids) - n_prompt  # tokens generated so far
        got = list(ref[g:g + min(k, self.k)])
        if len(got) >= 3 and len(calls) % 2:
            got[2] = (got[2] + 1) % 90 + 3  # planted: rejected at row 2
        calls.append(len(got))
        self.asked += 1
        self.proposed += len(got)
        self.matched += bool(got)
        return got

    return propose


def test_the_engine_serves_identical_logits_and_tokens_under_both_placements(tiny_snap, capsys,
                                                                             monkeypatch):
    """Through HFEngine on the tiny model: prefill, decode, a slot extended
    turn by turn, a context-checkpoint restore, and n-gram speculation with
    drafts accepted and rejected (each rejection a rewind): every logit row
    and every n-gram lookup's rows bit-identical between device and mapped,
    in the same order, and the same text and cache hits."""
    from drinkme.serving.ngram_table import MappedTable
    from tests.qwen4_toys import word_tokenizer

    eng, _model = _engine(tiny_snap, "device")  # DRINKME_SPEC=mtp: headless, serial
    serial = _greedy(eng, [{"role": "user", "content": REP}], n=24)
    ref = word_tokenizer()(serial.text.strip(), add_special_tokens=False)["input_ids"]
    assert len(ref) == serial.completion_tokens == 24
    monkeypatch.setenv("DRINKME_SPEC", "ngram")
    runs = {}
    for placement in ("device", "mapped"):
        eng, model = _engine(tiny_snap, placement)
        assert isinstance(model.get_submodule(BASE), MappedTable) == (placement == "mapped")
        seen = _record(model)
        capsys.readouterr()
        out = _conversation(eng, _oracle_proposer(ref, serial.prompt_tokens))
        log = capsys.readouterr()
        spec = re.findall(r"(\d+)/(\d+) drafts accepted", log.out + log.err)
        runs[placement] = (out, seen, spec)
    (a, sa, pa), (b, sb, pb) = runs["device"], runs["mapped"]
    assert a == b
    assert all(c > 0 for _t, c, _n in a[1:4]), a  # the slot reused, then restored
    assert a[4][0] == serial.text, (a[4], serial.text)  # speculation serves the serial tokens
    acc, drafted = (int(x) for x in pa[-1])
    assert pa == pb and 0 < acc < drafted, pa  # drafts accepted and rejected
    assert [k for k, _ in sa] == [k for k, _ in sb] and len(sa) > 20
    for i, ((k, x), (_k, y)) in enumerate(zip(sa, sb)):
        assert torch.equal(x, y), (i, k)
    n = sum(k == "logits" for k, _ in sa)
    print(f"engine: {len(a)} requests, {n} logit tensors and {len(sa) - n} n-gram lookups "
          f"bit-identical; speculation {acc}/{drafted} drafts accepted")


# --------------------------------------------------------------- the knob ---

def test_the_default_and_the_knob_decide_the_placement(monkeypatch):
    """ngram_layout.placement's whole table: unset (or empty) maps a table
    on Linux unless the checkpoint's table cannot be mapped, and holds it on
    the device off Linux, each with its reason; device and mapped are
    explicit on every platform, and mapped refuses a table that cannot be
    mapped by name (the refusal's own words); no table, no placement; an
    unknown value refused by name whatever the tree."""
    from drinkme import exitcodes
    from drinkme.serving.ngram_layout import Placement, placement, placement_from_env

    why = "x.weight is F32 [4, 8]; the mapped n-gram table reads 2D BF16 only"
    rows = 0
    for knob in (None, "", "device", "mapped", " Mapped ", "host"):
        if knob is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, knob)
        for plat in ("linux", "darwin", "win32"):
            for table in (True, False):
                for refused in (None, why):
                    rows += 1
                    ask = lambda: placement(table, refused, plat)  # noqa: E731
                    if knob == "host":
                        with pytest.raises(exitcodes.CantRunHere,
                                           match=r"DRINKME_NGRAM_TABLE='host' is not one of device/mapped"):
                            ask()
                        continue
                    if not table:
                        assert ask() is None
                        continue
                    if knob == "device":
                        assert ask() == Placement("device", "DRINKME_NGRAM_TABLE=device")
                    elif knob is not None and knob.strip().lower() == "mapped":
                        if refused is None:
                            assert ask() == Placement("mapped", "DRINKME_NGRAM_TABLE=mapped")
                        else:
                            with pytest.raises(ValueError, match=re.escape(why)):
                                ask()
                    elif plat != "linux":
                        assert ask() == Placement(
                            "device", f"the default off Linux ({plat}); DRINKME_NGRAM_TABLE=mapped maps it")
                    elif refused is None:
                        assert ask() == Placement(
                            "mapped", "the default on Linux; DRINKME_NGRAM_TABLE=device holds it on the device")
                    else:
                        assert ask() == Placement(
                            "device", f"the default, but the table cannot be mapped: {why}")
    assert rows == 6 * 3 * 2 * 2
    # the platform defaults to the running one; placement_from_env is its answer before a
    # checkpoint is read
    monkeypatch.delenv(ENV)
    assert placement(True) == placement(True, None, sys.platform)
    assert placement_from_env() == placement(True).where


def _ngram_tree(**emb):
    """A tree holding only a Qwen4 n-gram module at BASE, its table a meta
    nn.Embedding(sum(SIZES), cols) built with `emb` (cols defaults to COLS)."""
    ngram = type("Qwen4MoeTextNGramEmbedding", (torch.nn.Module,), {})()
    cols = emb.pop("cols", COLS)
    with torch.device("meta"):
        ngram.ngram_embedding = torch.nn.Embedding(sum(SIZES), cols, **emb)
    tree = ngram
    for name in reversed(BASE.split(".")[:-1]):
        tree = torch.nn.ModuleDict({name: tree})
    return tree


def test_a_table_the_tree_cannot_map_falls_back_under_the_default(tmp_path, monkeypatch):
    """plan() over the split files: a plain table is mapped under the
    default; one install() could not replace (max_norm set, or narrower
    than the checkpoint's rows) is held on the device under the default,
    install()'s refusal as the reason, and refused by that name under
    mapped."""
    from drinkme.serving import ngram_table
    from drinkme.serving.ngram_layout import Placement

    where, _full = _split_table(str(tmp_path))
    files = sorted({p for p, _ in where.values()})
    to_skel = lambda t: t.replace("model.language_model.", "model.")  # noqa: E731
    monkeypatch.delenv(ENV, raising=False)
    got = ngram_table.plan(_ngram_tree(), files, to_skel, "qwen4_moe")
    assert list(got.found) == [BASE] and got.placement.where == "mapped"
    for emb, why in (({"max_norm": 1.0}, f"{BASE} is not a plain nn.Embedding; it cannot be mapped"),
                     ({"cols": 64}, f"the checkpoint's {BASE}.weight has {COLS} columns, the tree's 64")):
        monkeypatch.delenv(ENV, raising=False)
        assert ngram_table.plan(_ngram_tree(**emb), files, to_skel, "qwen4_moe") == (
            {}, Placement("device", f"the default, but the table cannot be mapped: {why}"))
        monkeypatch.setenv(ENV, "mapped")
        with pytest.raises(ValueError, match=re.escape(why)):
            ngram_table.plan(_ngram_tree(**emb), files, to_skel, "qwen4_moe")


def test_a_tree_without_a_table_is_unchanged_by_mapped(monkeypatch):
    from drinkme.serving import ngram_table

    model = torch.nn.Sequential(torch.nn.Embedding(8, 4), torch.nn.Linear(4, 4))
    for knob in ("mapped", "device", None):
        if knob is None:
            monkeypatch.delenv(ENV)
        else:
            monkeypatch.setenv(ENV, knob)
        assert ngram_table.table_paths(model) == []
        assert ngram_table.plan(model, [], lambda t: t, "qwen3") == ({}, None)
        assert ngram_table.describe(model) == [] and ngram_table.live(model) is None
    stub = types.SimpleNamespace(config=None)  # route_kernels' stub trees have no modules
    assert ngram_table.table_paths(stub) == [] and ngram_table.live(stub) is None


def test_the_fit_charges_the_table_only_on_the_device(toy_pack, monkeypatch):
    """served_resident_bytes less the table's bytes when the loader will map
    it (the default on Linux, or mapped), the full residentBytes under
    device and under the default off Linux; packs.local_packs charges the
    same, and pack_placement says what the loader will say."""
    from drinkme import packs
    from drinkme.fit import served_resident_bytes
    from drinkme.serving import ngram_layout
    from drinkme.serving.ngram_layout import mapped_bytes, pack_placement, table_bytes

    snap, pack_dir = toy_pack
    with open(os.path.join(pack_dir, "meta.json")) as f:
        meta = json.load(f)
    rows = _table_rows(snap)
    tb = table_bytes(pack_dir)
    assert tb > 0 and tb % (2 * rows) == 0  # rows x cols bf16
    monkeypatch.setenv(ENV, "device")
    assert mapped_bytes(pack_dir) == 0
    full = served_resident_bytes(meta, True, mapped_bytes(pack_dir))
    monkeypatch.setenv(ENV, "mapped")
    assert mapped_bytes(pack_dir) == tb
    assert served_resident_bytes(meta, True, mapped_bytes(pack_dir)) == full - tb
    monkeypatch.delenv(ENV)
    assert sys.platform == "linux"  # the CPU suite's machines
    assert pack_placement(pack_dir).where == "mapped" and mapped_bytes(pack_dir) == tb
    with monkeypatch.context() as mp:
        mp.setattr(ngram_layout, "sys", types.SimpleNamespace(platform="darwin"))
        assert pack_placement(pack_dir).why.startswith("the default off Linux (darwin)")
        assert mapped_bytes(pack_dir) == 0
    assert pack_placement(os.path.dirname(pack_dir)) is None  # no embedded checkpoint: no table

    home = os.path.dirname(pack_dir)
    link = os.path.join(home, "packs", "toy--moe@aaaaaaaaaaaa")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.exists(link):
        os.symlink(pack_dir, link)
    got = {}
    for placement in ("device", "mapped", None):
        if placement is None:
            monkeypatch.delenv(ENV)
        else:
            monkeypatch.setenv(ENV, placement)
        (lp,) = [p for p in packs.local_packs(home) if os.path.realpath(p.pack_dir) == os.path.realpath(pack_dir)]
        got[placement] = lp.resident_bytes
    assert got["device"] - got["mapped"] == tb and got[None] == got["mapped"]


def test_the_fit_charge_reads_the_placement_off_the_headers(tmp_path, monkeypatch):
    """pack_placement and mapped_bytes over a pack's embedded checkpoint
    alone (headers, no torch): a BF16 table is charged as mapped under the
    default and under mapped; a float32 one is held on the device under the
    default with locate's refusal as the reason, refused by name under
    mapped, and charged as resident under every knob (mapped_bytes never
    raises for it: packs.local_packs must not); a checkpoint without a
    table has no placement."""
    from drinkme.codec.pack import embedded_dir
    from drinkme.serving.ngram_layout import mapped_bytes, pack_placement, table_bytes

    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    packs = {}
    for kind, entries in (
            ("bf16", [(f"{name}.shard_1.weight", "BF16", [3, COLS], bytes(3 * 2 * COLS)),
                      (f"{name}.shard_0.weight", "BF16", [5, COLS], bytes(5 * 2 * COLS))]),
            ("f32", [(f"{name}.weight", "F32", [4, COLS], bytes(4 * 4 * COLS))]),
            ("none", [("model.language_model.norm.weight", "BF16", [COLS], bytes(2 * COLS))])):
        pack_dir = str(tmp_path / kind)
        os.makedirs(embedded_dir(pack_dir))
        _write(os.path.join(embedded_dir(pack_dir), "remainder.safetensors"), entries)
        packs[kind] = pack_dir
    assert table_bytes(packs["bf16"]) == 8 * 2 * COLS and table_bytes(packs["f32"]) == 4 * 4 * COLS
    monkeypatch.delenv(ENV, raising=False)
    assert pack_placement(packs["bf16"]).where == "mapped" and mapped_bytes(packs["bf16"]) == 8 * 2 * COLS
    got = pack_placement(packs["f32"])
    assert got.where == "device" and re.fullmatch(
        r"the default, but the table cannot be mapped: \S+remainder.safetensors: \S+ngram_embedding.weight "
        r"is F32 \[4, 128\]; the mapped n-gram table reads 2D BF16 only", got.why), got.why
    assert pack_placement(packs["none"]) is None
    for knob in (None, "device", "mapped"):
        if knob is not None:
            monkeypatch.setenv(ENV, knob)
        assert mapped_bytes(packs["f32"]) == 0 and mapped_bytes(packs["none"]) == 0
        assert mapped_bytes(packs["bf16"]) == (0 if knob == "device" else 8 * 2 * COLS)
    with pytest.raises(ValueError, match=r"ngram_embedding.weight is F32 \[4, 128\]"):
        pack_placement(packs["f32"])


@pytest.fixture(scope="module")
def f32_snap(tmp_path_factory):
    """tiny_snap's model with its n-gram table stored whole in float32: a
    table the device path loads (cast to bf16) and the mapped lookup cannot
    read (locate refuses anything but 2D BF16)."""
    from safetensors.torch import save_file

    from tests.qwen4_toys import tiny_qwen4_exp

    model, cfg = tiny_qwen4_exp(family="qwen4_moe")
    snap = _snapshot(str(tmp_path_factory.mktemp("tiny-qwen4_moe-f32")))
    tensors = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
               for k, v in model.state_dict().items()}
    tensors[f"{BASE}.weight"] = tensors[f"{BASE}.weight"].float()
    save_file(tensors, os.path.join(snap, "model.safetensors"), metadata={"format": "pt"})
    conf = cfg.to_dict()
    conf.update(architectures=["Qwen4MoeForCausalLM"], dtype="bfloat16")
    with open(os.path.join(snap, "config.json"), "w") as f:
        json.dump(conf, f)
    return snap


def _stream(snap: str):
    from drinkme import arms

    return arms.load_stock_streaming(REPO, COMMIT, device="cpu", snap=snap)


def test_the_loader_takes_the_default_and_says_why(tiny_snap, f32_snap, monkeypatch, capsys):
    """Through stream_checkpoint with the knob unset: on Linux a BF16 table
    is mapped, the boot line naming the default; off Linux it is held on the
    device, the line saying so; a table the lookup cannot read (float32) is
    held on the device under the default with locate's refusal on the boot
    line, and refused by that name under an explicit mapped. route_kernels
    records which ("ngram_table"), as the engine string's segment."""
    from drinkme.serving import kernel_route, ngram_layout, ngram_table
    from drinkme.serving.ngram_table import MappedTable

    monkeypatch.delenv(ENV, raising=False)
    capsys.readouterr()
    model = _stream(tiny_snap)
    out = capsys.readouterr().out
    assert isinstance(model.get_submodule(BASE), MappedTable)
    assert re.search(r"n-gram table: mapped \(MappedTable\), \S+ngram_embedding .* not resident "
                     r"\(the default on Linux; DRINKME_NGRAM_TABLE=device holds it on the device\)", out), out
    rec = kernel_route.route_kernels(model, "cpu")
    assert rec["ngram_table"] == ngram_table.live(model) == "mapped"
    assert kernel_route.describe(rec).endswith(", qsa batched, ngram mapped")

    with monkeypatch.context() as mp:
        mp.setattr(ngram_layout, "sys", types.SimpleNamespace(platform="darwin"))
        model = _stream(tiny_snap)
    out = capsys.readouterr().out
    assert not isinstance(model.get_submodule(BASE), MappedTable) and ngram_table.live(model) == "device"
    assert kernel_route.route_kernels(model, "cpu")["ngram_table"] == "device"
    assert re.search(r"n-gram table: device, \S+ngram_embedding \[\d+, \d+\] bfloat16, .* resident on cpu "
                     r"\(the default off Linux \(darwin\); DRINKME_NGRAM_TABLE=mapped maps it\)", out), out

    model = _stream(f32_snap)
    out = capsys.readouterr().out
    assert not isinstance(model.get_submodule(BASE), MappedTable)
    assert model.get_submodule(BASE).weight.dtype == torch.bfloat16
    assert re.search(r"n-gram table: device, \S+ngram_embedding .* resident on cpu \(the default, but the "
                     r"table cannot be mapped: \S+model.safetensors: \S+ngram_embedding.weight is F32 "
                     r"\[\d+, \d+\]; the mapped n-gram table reads 2D BF16 only\)", out), out
    monkeypatch.setenv(ENV, "mapped")
    with pytest.raises(ValueError, match=r"ngram_embedding.weight is F32 \[\d+, \d+\]; the mapped n-gram "
                                         r"table reads 2D BF16 only"):
        _stream(f32_snap)
