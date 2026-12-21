"""The PLE n-gram table served from the checkpoint file (the default on
Linux, DRINKME_NGRAM_TABLE=mapped elsewhere; serving/ngram_layout.py says what
the placements are, which one a tree gets and where the rows sit).

transformers' n-gram module (Qwen4MoeTextNGramEmbedding.forward, 5.26) hashes
the token history into ids [B, T, 16] and ends

    self.ngram_embedding(ngram_ids.to(execution_device)).to(ngram_ids.device)

with `execution_device` the device of `ngram_embedding.weight`. That one call
is the only way to the table: drinkme's MTP verify wraps the PLE layer's
forward (mtp._install_ple_capture) and calls it unchanged, the slot, rewind
and context-checkpoint paths save and restore the cache's conv states (the
token history), never rows of the table, and the static CUDA-graph step
refuses a QSA cache (cudagraph.py), so no Qwen4 forward is ever captured.
MappedTable answers that call: ids in, rows [*ids.shape, cols] bf16 out,
read from a read-only mapping of the file. Its `weight` is not a tensor; it
says where the lookup runs (the host) so transformers hands it host ids and
moves the rows to the ids' device once.

THE LOOKUP: each id becomes (piece, row) by a search over the pieces' first
rows, then the piece's header offset plus row * row bytes; the rows are
gathered from the mapping by fancy index over a sliding window of the
file's bytes (any offset, no alignment assumed). A batch is put in file
order (coarsely, by radix) and split across a thread pool, so its page
faults are in flight together, one thread per stretch of the file (numpy
drops the GIL inside the gather). A call of at most SMALL ids (a decode
step's 16) announces its pages (posix_fadvise WILLNEED, where the os
module has it: not on macOS) and takes one gather on the calling thread: no
pool, no sort.
bench/qwen4_ngram_table.py measures this against the other ways to read
the rows, on the real table.
"""

from __future__ import annotations

import mmap
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from .ngram_layout import NGRAM_CLASSES, Piece, Placement, locate, placement

# at most this many ids are gathered on the calling thread: a decode step
# reads 16 rows (heads_per_ngram 8 x two n-gram orders)
SMALL = 64
# the gather threads for a larger call (a prefill chunk): each thread's page
# faults are one more read in flight on the backing device. Measured on
# Qwen4-35B-A3B's table on an NVMe (bench/qwen4_ngram_table.py, a cold
# 32,768-token prefill, 268,781 pages): 8 threads 2.59 s, 16 1.42 s, 32
# 0.93 s, 64 0.87 s, 128 1.03 s; warm 17 to 23 ms at every count
THREADS = 32


class Where(NamedTuple):
    """What MappedTable answers for `weight`: where the lookup runs, and the
    table's shape and dtype. Not a tensor; no tensor of the table exists."""
    device: torch.device
    dtype: torch.dtype
    shape: torch.Size


def _close_fds(fds: list[int]) -> None:
    """Close and forget each descriptor in `fds` (MappedTable's finalizer,
    and the last step of its close(): the list is emptied, so a second call
    closes nothing)."""
    while fds:
        os.close(fds.pop())


class MappedTable(torch.nn.Module):
    """An n-gram table read from its checkpoint file on each lookup: the
    pieces (ngram_layout.Piece, in row order) of a [rows, cols] BF16 table,
    each at its own header offset in one or more safetensors files, opened
    O_RDONLY and mapped read-only. A table collected without close() has
    its descriptors closed by a finalizer (each mapping holds its own
    descriptor, closed with the mapping)."""

    def __init__(self, pieces: list[Piece], rows: int, name: str = "ngram_embedding"):
        super().__init__()
        cols = pieces[0].cols
        if sum(p.rows for p in pieces) != rows:
            raise ValueError(f"the pieces of {name}.weight hold {sum(p.rows for p in pieces)} rows, "
                             f"not {rows}")
        self.name = name
        self.num_embeddings, self.embedding_dim = int(rows), int(cols)
        self.row_bytes = 2 * self.embedding_dim
        self.weight = Where(torch.device("cpu"), torch.bfloat16, torch.Size([rows, cols]))
        self.paths = sorted({p.path for p in pieces})
        self._fds, self._maps, self._windows = [], [], []
        # the finalizer holds the list, not the table: a table collected
        # without close() (or one whose __init__ raised below) closes them
        self._release = weakref.finalize(self, _close_fds, self._fds)
        for path in self.paths:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            self._fds.append(fd)
            size = os.fstat(fd).st_size
            for p in pieces:
                if p.path == path and p.offset + p.rows * self.row_bytes > size:
                    raise ValueError(f"{p.name} runs past the end of {path} ({size} bytes)")
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            # no readahead around a fault: a row is 256 bytes, its neighbours
            # are other n-grams' rows
            mm.madvise(mmap.MADV_RANDOM)
            self._maps.append(mm)
            raw = np.frombuffer(mm, dtype=np.uint8)
            # row i of the window is the row_bytes bytes at file offset i
            self._windows.append(np.lib.stride_tricks.as_strided(
                raw, shape=(raw.size - self.row_bytes + 1, self.row_bytes), strides=(1, 1),
                writeable=False))
        self._starts = np.cumsum([0] + [p.rows for p in pieces[:-1]], dtype=np.int64)
        self._base = np.array([p.offset for p in pieces], dtype=np.int64)
        self._file = np.array([self.paths.index(p.path) for p in pieces], dtype=np.int64)
        self.threads = THREADS
        self._pool: ThreadPoolExecutor | None = None

    @property
    def nbytes(self) -> int:
        """The table's bytes in the file (none of them resident)."""
        return self.num_embeddings * self.row_bytes

    def extra_repr(self) -> str:
        return (f"{self.num_embeddings}, {self.embedding_dim}, bf16, mapped from "
                f"{', '.join(os.path.basename(p) for p in self.paths)}")

    def offsets(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(file byte offset, file index) of each id's row (int64 ids, any
        shape); an id outside the table is an IndexError, as nn.Embedding's."""
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.num_embeddings):
            raise IndexError(f"{self.name}: n-gram id out of range [0, {self.num_embeddings})")
        k = np.searchsorted(self._starts, ids, side="right") - 1
        return self._base[k] + (ids - self._starts[k]) * self.row_bytes, self._file[k]

    def gather(self, off: np.ndarray, files: np.ndarray) -> np.ndarray:
        """The rows at file offsets `off` (in files `files`), [n, row_bytes]
        uint8, in the order given."""
        out = np.empty((off.size, self.row_bytes), dtype=np.uint8)
        if len(self._windows) == 1:
            self._gather(0, off, out)
            return out
        for f in range(len(self._windows)):
            hit = files == f
            if hit.any():
                part = np.empty((int(hit.sum()), self.row_bytes), dtype=np.uint8)
                self._gather(f, off[hit], part)
                out[hit] = part
        return out

    def _gather(self, f: int, off: np.ndarray, out: np.ndarray) -> None:
        win = self._windows[f]
        n = off.size
        if n <= SMALL:
            # a decode step: its rows' pages asked of the disk together
            # (WILLNEED starts the reads and returns), then one gather that
            # waits on reads already in flight. A step's n-grams are mostly
            # rows never read before; measured cold 0.41 ms against 1.25 ms
            # faulting them one by one, warm 30 us against 6. macOS's os
            # module has no posix_fadvise: there the gather faults them
            if hasattr(os, "posix_fadvise"):
                for a in off.tolist():
                    os.posix_fadvise(self._fds[f], a, self.row_bytes, os.POSIX_FADV_WILLNEED)
            out[:] = win[off]
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.threads, thread_name_prefix="drinkme-ngram")
        # the ids in file order by 1/65536th of the file (a stable sort of
        # 16-bit keys, which numpy does by radix): each thread then takes a
        # contiguous stretch of the file, so no two threads wait on one
        # page's read and each walks its pages in order
        shift = max(0, (win.shape[0] - 1).bit_length() - 16)
        order = np.argsort((off >> shift).astype(np.uint16), kind="stable")
        step = -(-n // self.threads)

        def part(a: int) -> None:
            idx = order[a:a + step]
            out[idx] = win[off[idx]]

        list(self._pool.map(part, range(0, n, step)))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.is_cuda and torch.cuda.is_current_stream_capturing():
            # a captured graph would replay this call's host read as a stale copy
            raise RuntimeError(f"{self.name}: the mapped n-gram table is read on the host and "
                               "cannot be captured into a CUDA graph")
        host = ids.reshape(-1).to("cpu", torch.int64).numpy()
        rows = self.gather(*self.offsets(host))
        out = torch.from_numpy(rows).view(torch.bfloat16).view(*ids.shape, self.embedding_dim)
        return out.to(ids.device)

    def close(self) -> None:
        """Release the mappings and the file descriptors."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        self._windows.clear()
        for mm in self._maps:
            mm.close()
        self._maps.clear()
        self._release()  # the descriptors; a no-op once it has run


def table_paths(model) -> list[str]:
    """The skeleton path of every n-gram module's `ngram_embedding` in the
    tree (ngram_layout.NGRAM_CLASSES); [] for a family without one, and for
    a stub without modules (route_kernels takes the tests' stubs, as
    qsa.indexers does)."""
    named = getattr(model, "named_modules", None)
    if named is None:
        return []
    return [f"{name}.ngram_embedding" for name, mod in named() if type(mod).__name__ in NGRAM_CLASSES]


class Plan(NamedTuple):
    """plan()'s answer: the tables to map ({} unless mapped) and the
    placement the tree's tables get (None for a tree without one)."""
    found: dict[str, list[Piece]]
    placement: Placement | None


def plan(model, files, to_skel, model_type, only=None) -> Plan:
    """Where the n-gram tables of the tree (under `only`,
    stream_checkpoint's prefix or prefixes) are served, decided by
    ngram_layout.placement, and when mapped each table's pieces in the
    checkpoint `files`, for the walker to skip and install() to map. The
    checkpoint is read (headers only) only when the answer could be mapped;
    a table it does not store, stores in a form locate refuses, or that
    install() could not put in place, is refused by name under
    DRINKME_NGRAM_TABLE=mapped and held on the device under the default,
    with the reason in the placement."""
    from ..arms import split_param

    bases = {b for b in table_paths(model) if only is None or b.startswith(only)}
    chosen = placement(bool(bases))
    if chosen is None or chosen.where != "mapped":
        return Plan({}, chosen)

    def place(tname):
        sname = to_skel(tname)
        if sname is None:
            return None
        hit = split_param(model_type, sname)
        if hit is not None:
            return (hit[0], hit[2]) if hit[0] in bases and hit[1] == "weight" else None
        base, _, leaf = sname.rpartition(".")
        return (base, None) if leaf == "weight" and base in bases else None

    try:
        found = locate(files, place)
        missing = sorted(bases - set(found))
        if missing:
            raise ValueError(f"the checkpoint stores no n-gram table for {missing}")
        for base, pieces in found.items():
            _mappable(model, base, pieces)
    except ValueError as e:
        return Plan({}, placement(True, str(e)))
    return Plan(found, chosen)


def live(model) -> str | None:
    """Where the tree's n-gram tables are, as loaded: "mapped" when every
    one is a MappedTable, "device" when none is, None for a tree without
    one (the routing record's "ngram_table", serving/kernel_route.py)."""
    kinds = {isinstance(model.get_submodule(b), MappedTable) for b in table_paths(model)}
    if not kinds:
        return None
    if len(kinds) > 1:
        raise ValueError("some of the tree's n-gram tables are mapped and some are not")
    return "mapped" if kinds == {True} else "device"


def _mappable(model, base: str, pieces: list[Piece]) -> int:
    """The rows of the tree's table at `base` when a MappedTable over
    `pieces` can stand in its place: a plain nn.Embedding (no max_norm) as
    wide as the checkpoint's rows. Anything else is a ValueError, by name."""
    emb = model.get_submodule(base)
    if not isinstance(emb, torch.nn.Embedding) or emb.max_norm is not None:
        raise ValueError(f"{base} is not a plain nn.Embedding; it cannot be mapped")
    rows, cols = (int(x) for x in emb.weight.shape)
    if pieces[0].cols != cols:
        raise ValueError(f"the checkpoint's {base}.weight has {pieces[0].cols} columns, "
                         f"the tree's {cols}")
    return rows


def install(model, found: dict[str, list[Piece]]) -> None:
    """Put a MappedTable in place of each table plan() found (its module
    still the skeleton's meta nn.Embedding, never allocated)."""
    for base, pieces in found.items():
        rows = _mappable(model, base, pieces)
        parent_path, _, leaf = base.rpartition(".")
        setattr(model.get_submodule(parent_path), leaf, MappedTable(pieces, rows, base))


def describe(model, chosen: Placement | None = None) -> list[str]:
    """The boot lines saying where each n-gram table of the tree lives, and
    why when `chosen` (plan()'s placement) is given; [] for a tree without
    one."""
    why = f" ({chosen.why})" if chosen is not None else ""
    lines = []
    for base in table_paths(model):
        t = model.get_submodule(base)
        if isinstance(t, MappedTable):
            lines.append(f"[drinkme] n-gram table: mapped ({MappedTable.__name__}), {base} "
                         f"[{t.num_embeddings}, {t.embedding_dim}] bf16, {t.nbytes / 1e9:.2f} GB "
                         f"read from {', '.join(t.paths)} on each lookup, not resident{why}")
        else:
            w = t.weight
            lines.append(f"[drinkme] n-gram table: device, {base} {list(w.shape)} "
                         f"{str(w.dtype).removeprefix('torch.')}, "
                         f"{w.numel() * w.element_size() / 1e9:.2f} GB resident on {w.device}{why}")
    return lines
