"""The cost of reading a Qwen4 pack's n-gram table from its file (the mapped
placement, serving/ngram_table.py: the default on Linux) instead of holding
it on the device: cold and warm lookups for a prefill and a decode step, per
way of reading the rows, on the real table, read-only. The table is mapped
here whatever the placement; the output's "placement" is the one serving
this pack would take on this machine under this environment
(ngram_layout.pack_placement), and why.

Builds ONLY the PLE layer's n-gram module (transformers' own class, on the
meta device, its three I64 buffers read from the checkpoint) and the mapped
table: never the model, never the table in memory. The module's own forward
hashes the token ids into n-gram ids; the lookups are then timed on those.

    python bench/qwen4_ngram_table.py --pack <pack dir> --ids <strings.jsonl> \\
        [--device cpu|cuda] [--tokens 32768] [--short 2048] [--repeats 3] \\
        [--strategies mmap,madvise,fadvise,pread,threads,threads_sorted] [--out f.json]

`--ids`: a JSONL file whose lines carry token ids under `--field` (default
"R"), concatenated in file order to `--tokens`; or a JSON list of ids.

The ways of reading the rows (each returns [n, row_bytes] uint8 in the ids'
order, from the same offsets, MappedTable.offsets):

  mmap            one mapping (MADV_RANDOM), one fancy-index gather
  madvise         the touched pages announced first (madvise WILLNEED on
                  each run of adjacent pages), then the gather
  fadvise         the same with posix_fadvise(WILLNEED) on the descriptor
  pread           os.preadv of each distinct row, at sorted offsets, from
                  a pool of --threads threads (pread drops the GIL)
  threads         the shipped path: MappedTable.gather (past SMALL ids the
                  ids in coarse file order, split over its pool; one
                  gather below); threads@N the same with N threads
  threads_plain   the gather split over --threads threads in the ids'
                  own order
  threads_sorted  the shipped gather over the distinct offsets, sorted,
                  then expanded to the ids' order

COLD means the file's pages were evicted first: this process's own page
table entries dropped (madvise DONTNEED on its mappings: a mapped page is not
evicted by fadvise) and then posix_fadvise(DONTNEED) on the whole file. Each
cold record carries its proof: the file's resident bytes by `fincore` before
and after the eviction, and this process's /proc/self/io read_bytes during
the run beside the bytes the rows needed (distinct rows x row bytes, and
distinct pages x 4096). Each timing records /proc/loadavg and
/proc/pressure/io taken just before it. Prints one JSON object.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

PAGE = 4096
STRATEGIES = ("mmap", "madvise", "fadvise", "pread", "threads_plain", "threads_sorted", "threads")


# ------------------------------------------------------------ the module ---

def _family_module(cfg):
    import importlib

    family = cfg.model_type
    return importlib.import_module(f"transformers.models.{family}.modeling_{family}")


def _read_i64(path: str, header: tuple[int, dict], name: str):
    data, h = header
    info = h[name]
    if info["dtype"] != "I64":
        raise ValueError(f"{name} is {info['dtype']}, not I64")
    a, b = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data + a)
        raw = f.read(b - a)
    return torch.from_numpy(np.frombuffer(raw, dtype="<i8").copy()).view(info["shape"])


class _Capture(torch.nn.Module):
    """Stands where ngram_embedding is during the hashing forward: keeps the
    n-gram ids, answers zeros (the table is not read to hash)."""

    def __init__(self, cols: int):
        from drinkme.serving.ngram_table import Where

        super().__init__()
        self.cols = cols
        self.weight = Where(torch.device("cpu"), torch.bfloat16, torch.Size([0, cols]))
        self.ids = None

    def forward(self, ids):
        self.ids = ids.clone()
        return torch.zeros(*ids.shape, self.cols, dtype=torch.bfloat16)


def build(pack: str):
    """(n-gram module with a capture in place of its table, text config,
    the table's pieces, seconds to open the mapped table, the MappedTable)."""
    from transformers import AutoConfig

    from drinkme.arms import ckpt_to_skel, split_param
    from drinkme.codec.pack import embedded_dir
    from drinkme.serving.ngram_layout import NGRAM_CLASSES, locate, read_header
    from drinkme.serving.ngram_table import MappedTable

    ckpt = embedded_dir(pack)
    cfg = AutoConfig.from_pretrained(ckpt)
    text = cfg.get_text_config()
    files = sorted(os.path.join(ckpt, f) for f in os.listdir(ckpt) if f.endswith(".safetensors"))
    to_skel = ckpt_to_skel(cfg, vision=False)
    layer = text.ple_layer_ids[0] - 1  # the first PLE layer (Qwen4-35B-A3B has one)
    base = f"model.layers.{layer}.ple.ple_embedding.ngram_embedding"

    def place(tname):
        sname = to_skel(tname)
        hit = None if sname is None else split_param(cfg.model_type, sname)
        return (hit[0], hit[2]) if hit is not None and hit[0] == base else None

    modeling = _family_module(cfg)
    cls = next(getattr(modeling, n) for n in NGRAM_CLASSES if hasattr(modeling, n))
    with torch.device("meta"):
        mod = cls(text, text.ple_embed_dim, layer, 0)
    rows, cols = (int(x) for x in mod.ngram_embedding.weight.shape)
    # what the loader pays to map the table: the headers read, the file
    # opened and mapped (ngram_table.plan + install)
    t0 = time.perf_counter()
    found = locate(files, place)
    table = MappedTable(found[base], rows, base)
    open_s = time.perf_counter() - t0

    owner = base.rpartition(".")[0]
    for path in files:
        header = read_header(path)
        for buf in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            names = [n for n in header[1] if n != "__metadata__" and to_skel(n) == f"{owner}.{buf}"]
            if names:
                mod._buffers[buf] = _read_i64(path, header, names[0])
    if any(b.is_meta for b in mod.buffers()):
        raise ValueError(f"the checkpoint does not carry every buffer of {owner}")
    # the module's own lists against the buffers it was given
    assert mod.ngram_heads_vocab_sizes.tolist() == mod.head_vocab_sizes
    assert mod.ngram_heads_offsets.tolist() == mod.head_offsets
    mod.ngram_embedding = _Capture(cols)
    return mod, text, found[base], open_s, table


def hash_ids(mod, tokens):
    """The module's own forward over `tokens` (no cache): the n-gram ids
    [1, T, heads]."""
    with torch.no_grad():
        mod(torch.tensor([tokens], dtype=torch.long), None)
    return mod.ngram_embedding.ids


def load_tokens(path: str, field: str, n: int) -> list[int]:
    out: list[int] = []
    with open(path) as f:
        if path.endswith(".json"):
            out = list(json.load(f))
        else:
            for line in f:
                if line.strip():
                    out.extend(json.loads(line)[field])
                if len(out) >= n:
                    break
    if len(out) < n:
        raise ValueError(f"{path} holds {len(out)} ids, fewer than {n}")
    return [int(t) for t in out[:n]]


# ------------------------------------------------------- the strategies ---

def _one(table):
    if len(table._windows) != 1:
        raise ValueError("these strategies read one file; the table spans several")
    return table._windows[0], table._maps[0], table._fds[0]


def _runs(off: np.ndarray, rb: int):
    """(start, length) in bytes of each run of adjacent pages the rows touch."""
    pages = np.unique(np.concatenate([off // PAGE, (off + rb - 1) // PAGE]))
    breaks = np.flatnonzero(np.diff(pages) != 1) + 1
    first = pages[np.r_[0, breaks]]
    last = pages[np.r_[breaks - 1, pages.size - 1]]
    return first * PAGE, (last - first + 1) * PAGE


def s_mmap(table, ids):
    win, _mm, _fd = _one(table)
    off, _f = table.offsets(ids)
    out = np.empty((ids.size, table.row_bytes), np.uint8)
    out[:] = win[off]
    return out


def s_madvise(table, ids):
    win, mm, _fd = _one(table)
    off, _f = table.offsets(ids)
    for a, n in zip(*_runs(off, table.row_bytes)):
        mm.madvise(mmap.MADV_WILLNEED, int(a), int(n))
    out = np.empty((ids.size, table.row_bytes), np.uint8)
    out[:] = win[off]
    return out


def s_fadvise(table, ids):
    win, _mm, fd = _one(table)
    off, _f = table.offsets(ids)
    for a, n in zip(*_runs(off, table.row_bytes)):
        os.posix_fadvise(fd, int(a), int(n), os.POSIX_FADV_WILLNEED)
    out = np.empty((ids.size, table.row_bytes), np.uint8)
    out[:] = win[off]
    return out


_POOL = {}


def _pool(threads: int):
    from concurrent.futures import ThreadPoolExecutor

    if threads not in _POOL:
        _POOL[threads] = ThreadPoolExecutor(threads, thread_name_prefix="bench-pread")
    return _POOL[threads]


def s_pread(table, ids, threads: int = 16):
    _win, _mm, fd = _one(table)
    off, _f = table.offsets(ids)
    uniq, inv = np.unique(off, return_inverse=True)  # sorted; each row read once
    rb = table.row_bytes
    buf = np.empty((uniq.size, rb), np.uint8)
    flat = memoryview(buf.reshape(-1))
    at = uniq.tolist()
    step = max(1, -(-len(at) // threads))

    def part(a: int) -> None:
        for i in range(a, min(a + step, len(at))):
            if os.preadv(fd, [flat[i * rb:(i + 1) * rb]], at[i]) != rb:
                raise OSError(f"short read at {at[i]}")

    list(_pool(threads).map(part, range(0, len(at), step)))
    return buf[inv.reshape(-1)]


def s_threads(table, ids):
    return table.gather(*table.offsets(ids))


def _shipped_at(threads: int):
    """The shipped gather with its pool at `threads` threads."""
    def run(table, ids):
        if table.threads != threads:
            if table._pool is not None:
                table._pool.shutdown()
            table._pool, table.threads = None, threads
        return table.gather(*table.offsets(ids))
    return run


def s_threads_plain(table, ids, threads: int = 16):
    """The gather split over `threads` threads in the ids' own order (no
    file order): the first shipped candidate."""
    win, _mm, _fd = _one(table)
    off, _f = table.offsets(ids)
    out = np.empty((ids.size, table.row_bytes), np.uint8)
    step = -(-ids.size // threads)

    def part(a: int) -> None:
        out[a:a + step] = win[off[a:a + step]]

    list(_pool(threads).map(part, range(0, ids.size, step)))
    return out


def s_threads_sorted(table, ids):
    off, f = table.offsets(ids)
    uniq, inv = np.unique(off, return_inverse=True)
    return table.gather(uniq, np.zeros_like(uniq))[inv.reshape(-1)]


FUNCS = {"mmap": s_mmap, "madvise": s_madvise, "fadvise": s_fadvise, "pread": s_pread,
         "threads": s_threads, "threads_sorted": s_threads_sorted, "threads_plain": s_threads_plain,
         **{f"threads@{n}": _shipped_at(n) for n in (8, 16, 32, 64, 128)}}


# ---------------------------------------------------------- the ruler ---

def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as e:
        return f"unreadable: {e}"


def conditions() -> dict:
    return {"loadavg": _read("/proc/loadavg"), "pressure_io": _read("/proc/pressure/io")}


def read_bytes() -> int:
    for line in _read("/proc/self/io").splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    raise RuntimeError("/proc/self/io has no read_bytes")


def rss_file_kb() -> int:
    for line in _read("/proc/self/status").splitlines():
        if line.startswith("RssFile:"):
            return int(line.split()[1])
    return -1


def fincore(path: str) -> int:
    """The file's bytes resident in the page cache (util-linux fincore)."""
    out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", path],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def evict(table) -> dict:
    """Drop this process's mappings of the file's pages, then the file's
    page cache; fincore before and after."""
    before = {p: fincore(p) for p in table.paths}
    for mm in table._maps:
        mm.madvise(mmap.MADV_DONTNEED)
    for p in table.paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return {"fincore_before_evict": sum(before.values()),
            "fincore_after_evict": sum(fincore(p) for p in table.paths)}


def need(table, ids: np.ndarray) -> dict:
    off, _f = table.offsets(ids)
    uniq = np.unique(off)
    pages = np.unique(np.concatenate([uniq // PAGE, (uniq + table.row_bytes - 1) // PAGE]))
    return {"ids": int(ids.size), "distinct_rows": int(uniq.size),
            "row_bytes_needed": int(uniq.size) * table.row_bytes,
            "distinct_pages": int(pages.size), "page_bytes_needed": int(pages.size) * PAGE}


def timed(fn, table, ids, cold: bool, sync=None) -> dict:
    rec = {"conditions": conditions()}
    if cold:
        rec.update(evict(table))
    r0 = read_bytes()
    t0 = time.perf_counter()
    out = fn(table, ids)
    if sync is not None:
        sync()
    rec["seconds"] = time.perf_counter() - t0
    rec["read_bytes"] = read_bytes() - r0
    if cold:
        rec["fincore_after_run"] = sum(fincore(p) for p in table.paths)
    rec["_out"] = out
    return rec


def series(fn, table, ids, cold: bool, repeats: int, check=None, sync=None) -> dict:
    """`repeats` timings (each cold run evicts first; a warm series runs once
    untimed first), their median, every record."""
    if not cold:
        fn(table, ids)
    runs = []
    for _ in range(repeats):
        rec = timed(fn, table, ids, cold, sync)
        out = rec.pop("_out")
        if check is not None:
            check(out)
        runs.append(rec)
    return {"median_s": statistics.median(r["seconds"] for r in runs), "runs": runs}


# ------------------------------------------------------------ the oracle ---

def oracle(table, ids: np.ndarray, sample: int = 2000) -> dict:
    """The shipped lookup's rows against a plain pread at the header's
    offset, worked out here apart from ngram_layout / ngram_table: every
    piece's first and last row, `sample` of `ids`, and which of them cross a
    page. Run after the timings (it warms what it reads)."""
    import re
    import struct

    pieces = []
    for path in table.paths:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        for name, info in header.items():
            m = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if m and table.name.rsplit(".", 1)[0] in name.replace("language_model.", ""):
                pieces.append((int(m.group(1)), path, 8 + n + info["data_offsets"][0],
                               info["shape"][0], info["shape"][1] * 2))
    pieces.sort()
    first, starts = 0, []
    for _k, _p, _o, rows, _w in pieces:
        starts.append(first)
        first += rows
    want = set()
    for s0, (_k, _p, _o, rows, _w) in zip(starts, pieces):
        want.update((s0, s0 + rows - 1))
    rng = np.random.default_rng(0)
    want.update(int(g) for g in rng.choice(ids, size=min(sample, ids.size), replace=False))
    got = table(torch.tensor(sorted(want)).view(1, -1, 1)).view(torch.int16).numpy()
    fds = {p: os.open(p, os.O_RDONLY) for p in table.paths}
    equal = crossing = 0
    try:
        for i, g in enumerate(sorted(want)):
            j = max(i for i, s0 in enumerate(starts) if s0 <= g)
            _k, path, off, _rows, width = pieces[j]
            at = off + (g - starts[j]) * width
            crossing += at // PAGE != (at + width - 1) // PAGE
            equal += os.pread(fds[path], width, at) == got[0, i, 0].tobytes()
    finally:
        for fd in fds.values():
            os.close(fd)
    return {"rows_checked": len(want), "equal": equal, "crossing_a_page": crossing,
            "pieces": len(pieces)}


# ------------------------------------------------------------- the run ---

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--field", default="R")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--short", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--threads", type=int, default=16, help="the pread pool's threads")
    ap.add_argument("--standin-rows", type=int, default=1_250_028,
                    help="rows of the in-memory nn.Embedding floor (default one piece: 320 MB)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    from drinkme.serving import ngram_table
    from drinkme.serving.ngram_layout import pack_placement

    dev = torch.device(a.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else None
    result: dict = {"pack": os.path.abspath(a.pack), "device": str(dev),
                    "argv": sys.argv[1:], "torch": torch.__version__,
                    "threads": {"shipped": ngram_table.THREADS, "pread": a.threads},
                    "small": ngram_table.SMALL, "start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    served = pack_placement(a.pack)
    result["placement"] = served._asdict() if served is not None else None
    print(f"[bench] serving this pack here: n-gram table "
          f"{served.where + ' (' + served.why + ')' if served else 'none in its embedded checkpoint'}",
          file=sys.stderr, flush=True)
    mod, text, pieces, open_s, table = build(a.pack)
    result["open_s"] = open_s
    result["table"] = {"rows": table.num_embeddings, "cols": table.embedding_dim,
                       "bytes": table.nbytes, "pieces": len(pieces), "files": table.paths,
                       "piece_offsets_mod_256": sorted({p.offset % 256 for p in pieces})}
    tokens = load_tokens(a.ids, a.field, a.tokens)
    t0 = time.perf_counter()
    nids = hash_ids(mod, tokens)  # [1, T, heads]
    result["hash_s"] = time.perf_counter() - t0
    heads = int(nids.shape[-1])
    long_ids = nids.reshape(-1).numpy().astype(np.int64)
    short_ids = nids[:, :a.short].reshape(-1).numpy().astype(np.int64)
    step_ids = nids[:, -1:].reshape(-1).numpy().astype(np.int64)
    result["ids"] = {"tokens": a.tokens, "heads": heads, "long": need(table, long_ids),
                     "short": need(table, short_ids), "step": need(table, step_ids)}

    # the rows every strategy must return: the shipped gather, warm, once
    ref_long = None

    def check_with(ref):
        def check(out):
            if not np.array_equal(out, ref):
                raise AssertionError("a strategy returned other rows than the shipped gather")
        return check

    per: dict = {}
    for name in a.strategies.split(","):
        fn = FUNCS[name]
        if name in ("pread", "threads_plain"):
            fn = lambda t, i, _f=FUNCS[name]: _f(t, i, a.threads)  # noqa: E731
        if ref_long is None:
            ref_long = s_threads(table, long_ids)
            ref_short = ref_long[:short_ids.size]
            ref_step = ref_long[-step_ids.size:]
        rec: dict = {}
        rec["cold_long"] = series(fn, table, long_ids, True, a.repeats, check_with(ref_long))
        rec["rss_file_kb_after_cold_long"] = rss_file_kb()
        rec["warm_long"] = series(fn, table, long_ids, False, a.repeats, check_with(ref_long))
        rec["warm_step"] = series(fn, table, step_ids, False, max(a.repeats, 5), check_with(ref_step))
        rec["cold_step"] = series(fn, table, step_ids, True, max(a.repeats, 5), check_with(ref_step))
        rec["cold_short"] = series(fn, table, short_ids, True, a.repeats, check_with(ref_short))
        per[name] = rec
        print(f"[bench] {name}: cold {a.tokens} {rec['cold_long']['median_s']:.3f}s, warm "
              f"{rec['warm_long']['median_s']:.4f}s, cold {a.short} {rec['cold_short']['median_s']:.3f}s, "
              f"step cold {rec['cold_step']['median_s'] * 1e3:.2f}ms warm "
              f"{rec['warm_step']['median_s'] * 1e6:.0f}us", file=sys.stderr, flush=True)
    result["strategies"] = per

    # the module call as served: ids on the device in, rows on the device out
    _shipped_at(ngram_table.THREADS)(table, step_ids)
    ids_dev = nids.to(dev)
    call = lambda t, i: t(i)  # noqa: E731
    result["forward"] = {
        "cold_long": series(call, table, ids_dev, True, a.repeats, sync=sync),
        "warm_long": series(call, table, ids_dev, False, a.repeats, sync=sync),
        "cold_step": series(call, table, ids_dev[:, -1:], True, max(a.repeats, 5), sync=sync),
        "warm_step": series(call, table, ids_dev[:, -1:], False, max(a.repeats, 5), sync=sync)}
    result["rss_file_kb_end"] = rss_file_kb()

    # the floor: the same ids through an in-memory nn.Embedding of a small
    # stand-in table on the device (ids modulo its rows)
    emb = torch.nn.Embedding(a.standin_rows, table.embedding_dim, dtype=torch.bfloat16, device=dev)
    floor_long = (nids % a.standin_rows).to(dev)
    floor_step = floor_long[:, -1:]
    lookup = lambda e, i: e(i)  # noqa: E731
    with torch.no_grad():
        result["floor"] = {"standin_rows": a.standin_rows,
                           "standin_bytes": a.standin_rows * table.embedding_dim * 2,
                           "long": series(lookup, emb, floor_long, False, a.repeats, sync=sync),
                           "step": series(lookup, emb, floor_step, False, max(a.repeats, 5), sync=sync)}
    result["oracle"] = oracle(table, long_ids)
    result["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    text_out = json.dumps(result, indent=1, default=str)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text_out)
    print(text_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
