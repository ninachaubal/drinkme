"""THE EXPERT CODEC ON REAL WEIGHTS, ON THE CPU: one MoE layer's fused
experts parameters encoded by the radix encoder `drinkme pack` uses for a
2D Linear (pack._pack_one -> radix_pack.pack_weight_radix ->
pack_array_radix -> radix_native.encode), two ways, then decoded back and
addressed expert by expert. Measures; changes no format and no code path.

    # CPU only. The shard is the one checkpoint file that holds the layer's
    # experts (Qwen3-30B-A3B-Instruct-2507: model-00008-of-00016 holds layer 24).
    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python \\
        bench/moe_expert_codec.py --shard model-00008-of-00016.safetensors --layer 24 \\
        [--config config.json] --out verification/moe_expert_codec.json
    ... bench/moe_expert_codec.py --shard ... --selftest     # must print VERDICT: FAIL

THE RECORDS. transformers (5.19) holds a qwen3_moe layer's experts as two
fused 3D parameters, built on load from the per-expert 2D checkpoint
tensors by its qwen2_moe converter (MergeModulelist(dim=0) then
Concatenate(dim=1), gate before up):

    gate_up_proj [E, 2I, H]   gate_up_proj[e] = [gate_proj_e ; up_proj_e]
    down_proj    [E, H, I]    down_proj[e]    = down_proj_e

both in nn.Linear orientation (out, in). fuse() builds exactly that from
the shard, and toy_layout_check() holds fuse() and upstream_rows() against
transformers' own loader on a toy checkpoint (tests/test_moe_expert_layout.py
runs it, and the per-family layout pins, with no weights). The records are
the row-major reshapes, a view:

    gate_up  [E*2I, H]   expert e = rows [e*2I, (e+1)*2I)
    down     [E*H, I]    expert e = rows [e*H, (e+1)*H)

THE ARMS (each the profile's radix tensor, or the raw fallback when radix
would expand it — none does here, and the run says so):

    A1       one tensor per record, one palette: 2 tensors per layer
    A2       one tensor per expert per fused parameter, a palette each:
             gate_up[e] [2I, H] and down[e] [H, I], 2E tensors per layer
    A2-disk  one tensor per on-disk tensor (gate, up, down per expert),
             3E per layer: the checkpoint's own granularity, for reference

Each reports stored bytes (palette + block directory + streams, what a
radix tensor's `bpw` counts), their ratio to the BF16 bytes, bits per
weight, the device-resident bytes (pack.resident_bytes of the runtime dict
the loader builds), the npz bytes PackWriter writes (written to a scratch
pack that is aborted, never published), the encode wall time (the
encoder's own CPU round trip included, as `drinkme pack` pays it) and the
phase's peak RSS (VmHWM, reset per phase through /proc/self/clear_refs).

THE CHECKS (each must pass for VERDICT: PASS):

  bit-exact    every A1 record decoded whole by the native decoder
               (radix_pack.decode_back_radix) == its source bits, and again
               by the numpy oracle (radix.decode, which also validates the
               directory) as the concatenation of the per-expert decodes
               below; every A2 tensor decoded == its source
  addressing   for every expert e of each record, its blocks are the
               directory's [e*R*NB, (e+1)*R*NB) (block = row * NB + tile,
               the GPU readers' `row * NB + tile`), contiguous words
               [offsets[e*R*NB], offsets[(e+1)*R*NB]) of rx_data, and:
               (a) the numpy oracle over a pack CARVED to exactly that
                   directory slice and those words == expert e's source rows;
               (b) the native decoder over the whole record's directory,
                   rows [e*R, (e+1)*R) only, with every rx_data word OUTSIDE
                   the expert's range bit-inverted == expert e's source rows
                   (the control: expert 0 with its own words inverted as
                   well must fail to decode or differ)
               so expert e decodes alone and reads no other expert's bytes
  upstream     every on-disk per-expert tensor of the layer, rebuilt as a
               row slice of the A1 records' native decode (upstream_rows),
               == the shard's bytes, read straight from the file through its
               own safetensors header (not through the loader that built
               the records); the layer's on-disk expert tensors are exactly
               upstream_rows' names
  layout       toy_layout_check(); with --config, the real config's meta
               model holds gate_up_proj/down_proj at the fused shapes

--selftest flips one bit in one expert's addressed decode and one bit in
one rebuilt upstream tensor before the comparisons; the run must end
VERDICT: FAIL. The last line is `VERDICT: PASS` or `VERDICT: FAIL: <checks>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager

import numpy as np

PROJ = ("gate_proj", "up_proj", "down_proj")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------- layout --

def expert_prefix(layer: int) -> str:
    """qwen3_moe's on-disk (and in-memory) path of a layer's experts."""
    return f"model.layers.{layer}.mlp.experts"


def fuse(get, prefix: str, E: int) -> tuple[np.ndarray, np.ndarray]:
    """The per-expert on-disk tensors -> transformers' fused parameters, as
    uint16 bit patterns: gate_up [E, 2I, H] with gate_up[e] = [gate_e ; up_e]
    and down [E, H, I] with down[e] = down_e. transformers' qwen2_moe
    converter does the same (stack over experts in numeric order, then
    concatenate gate and up along dim 1, in its declared source order).
    `get(name)` returns a tensor's uint16 [R, C] bits."""
    g0 = get(f"{prefix}.0.gate_proj.weight")
    I, H = g0.shape
    gate_up = np.empty((E, 2 * I, H), dtype=np.uint16)
    down = np.empty((E, H, I), dtype=np.uint16)
    for e in range(E):
        gate_up[e, :I] = g0 if e == 0 else get(f"{prefix}.{e}.gate_proj.weight")
        gate_up[e, I:] = get(f"{prefix}.{e}.up_proj.weight")
        down[e] = get(f"{prefix}.{e}.down_proj.weight")
    return gate_up, down


def records(gate_up: np.ndarray, down: np.ndarray) -> dict[str, np.ndarray]:
    """The A1 records: each fused [E, R, C] as its row-major [E*R, C] view."""
    return {"gate_up": gate_up.reshape(-1, gate_up.shape[2]),
            "down": down.reshape(-1, down.shape[2])}


def upstream_rows(prefix: str, E: int, I: int, H: int) -> dict[str, tuple[str, int, int]]:
    """On-disk tensor name -> (record, first row, stop row): the on-disk
    per-expert tensors as row ranges of the A1 records."""
    out = {}
    for e in range(E):
        out[f"{prefix}.{e}.gate_proj.weight"] = ("gate_up", e * 2 * I, e * 2 * I + I)
        out[f"{prefix}.{e}.up_proj.weight"] = ("gate_up", e * 2 * I + I, (e + 1) * 2 * I)
        out[f"{prefix}.{e}.down_proj.weight"] = ("down", e * H, (e + 1) * H)
    return out


def _bits(t) -> np.ndarray:
    """A bf16 torch tensor's bits as uint16 numpy."""
    import torch

    if t.dtype != torch.bfloat16:
        raise TypeError(f"{t.dtype} is not bf16")
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def toy_layout_check(workdir: str, E: int = 12, H: int = 24, I: int = 8) -> dict:
    """fuse() and upstream_rows() against transformers' own loader: a tiny
    Qwen3MoeForCausalLM, its experts written per expert under the on-disk
    names, loaded by from_pretrained (which runs the qwen2_moe converter).
    E >= 11 so the numeric expert order differs from the string order
    ("10" < "2"); H, I and 2I distinct so a transpose cannot pass."""
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(vocab_size=32, hidden_size=H, intermediate_size=16, moe_intermediate_size=I,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         num_experts=E, num_experts_per_tok=2, norm_topk_prob=True)
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    sd = {n: p.contiguous().clone() for n, p in model.state_dict().items()
          if not n.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj"))}
    g = torch.Generator().manual_seed(1)
    for L in range(cfg.num_hidden_layers):
        for e in range(E):
            for proj, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                sd[f"{expert_prefix(L)}.{e}.{proj}.weight"] = torch.randn(shape, generator=g).to(torch.bfloat16)
    d = tempfile.mkdtemp(prefix="moe-toy-", dir=workdir)
    save_file(sd, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    cfg.save_pretrained(d)
    loaded = Qwen3MoeForCausalLM.from_pretrained(d, dtype=torch.bfloat16, use_kernels=False)  # arms.load_cpu
    out = {"E": E, "H": H, "I": I, "layers": []}
    ok = True
    for L in range(cfg.num_hidden_layers):
        ex = loaded.model.layers[L].mlp.experts
        prefix = expert_prefix(L)
        gu, dn = fuse(lambda n: _bits(sd[n]), prefix, E)
        rec = records(_bits(ex.gate_up_proj.data), _bits(ex.down_proj.data))
        up_ok = all(np.array_equal(rec[r][a:b], _bits(sd[n]))
                    for n, (r, a, b) in upstream_rows(prefix, E, I, H).items())
        row = {"layer": L,
               "gate_up_proj": list(ex.gate_up_proj.shape), "down_proj": list(ex.down_proj.shape),
               "fuse_equals_transformers": bool(np.array_equal(_bits(ex.gate_up_proj.data), gu)
                                                and np.array_equal(_bits(ex.down_proj.data), dn)),
               "upstream_rows_equal_checkpoint": bool(up_ok),
               "flags": {k: bool(getattr(ex, k)) for k in
                         ("has_gate", "has_bias", "is_transposed", "is_concatenated")}}
        row["ok"] = (row["fuse_equals_transformers"] and up_ok
                     and row["gate_up_proj"] == [E, 2 * I, H] and row["down_proj"] == [E, H, I]
                     and row["flags"] == {"has_gate": True, "has_bias": False,
                                          "is_transposed": False, "is_concatenated": True})
        ok &= row["ok"]
        out["layers"].append(row)
    out["ok"] = bool(ok)
    return out


def meta_layout(config_path: str, layer: int) -> dict:
    """The real config's experts parameters in the meta-device skeleton
    `drinkme pack` builds (arms.skeleton; no weight bytes)."""
    from transformers import AutoConfig

    from drinkme.arms import skeleton

    with open(config_path) as f:
        d = json.load(f)
    cfg = AutoConfig.for_model(d.pop("model_type"), **d)
    model = skeleton(cfg, vision=False)
    ex = model.get_submodule(expert_prefix(layer))
    return {"class": type(ex).__name__, "gate_up_proj": list(ex.gate_up_proj.shape),
            "down_proj": list(ex.down_proj.shape), "dtype": str(ex.gate_up_proj.dtype),
            "flags": {k: bool(getattr(ex, k)) for k in ("has_gate", "has_bias", "is_transposed",
                                                         "is_concatenated")},
            "experts_implementation": model.config._experts_implementation}


# ---------------------------------------------------------------- shard --

def read_header(path: str) -> tuple[dict, int]:
    """A safetensors file's JSON header and the byte where its data starts."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def file_bits(mm: np.ndarray, header: dict, start: int, name: str) -> np.ndarray:
    """A BF16 tensor's bytes straight from the file, as uint16 [R, C]."""
    h = header[name]
    if h["dtype"] != "BF16" or len(h["shape"]) != 2:
        raise ValueError(f"{name}: {h['dtype']} {h['shape']}, expected 2D BF16")
    a, b = h["data_offsets"]
    return mm[start + a:start + b].view("<u2").reshape(h["shape"])


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------- memory --

def _status(field: str) -> int:
    with open("/proc/self/status") as f:
        return int(re.search(rf"^{field}:\s+(\d+) kB", f.read(), re.M).group(1)) * 1024


@contextmanager
def phase(log: dict, name: str):
    """Wall time and peak RSS of one phase: VmHWM reset on entry (writing 5
    to /proc/self/clear_refs resets the peak to the current RSS)."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    rec = {"rss_start_bytes": _status("VmRSS")}
    t = time.perf_counter()
    yield rec
    rec["seconds"] = time.perf_counter() - t
    rec["peak_rss_bytes"] = _status("VmHWM")
    rec["peak_over_start_bytes"] = rec["peak_rss_bytes"] - rec["rss_start_bytes"]
    log[name] = rec
    print(f"  [{name}] {rec['seconds']:.2f}s, peak RSS {rec['peak_rss_bytes'] / 2**30:.2f} GiB "
          f"(+{rec['peak_over_start_bytes'] / 2**30:.2f} over the phase's start)", flush=True)


# ---------------------------------------------------------------- codec --

def stored_bytes(p: dict) -> int:
    """palette + directory + streams: what a radix tensor's `bpw` counts."""
    if p["codec"] != "radix":
        return int(p["raw_bits"].nbytes)
    return int(p["rx_palette"].nbytes + p["rx_offsets"].nbytes + p["rx_data"].nbytes)


def encode(U: np.ndarray, name: str, profile: str) -> tuple[dict, float]:
    """`drinkme pack`'s per-tensor call (pack._pack_one) on uint16 bits."""
    import torch

    from drinkme.codec import pack

    w = torch.from_numpy(U.view(np.int16)).view(torch.bfloat16)
    t = time.perf_counter()
    p = pack._pack_one(w, profile, name=name)
    return p, time.perf_counter() - t


def carve(p: dict, first_row: int, rows: int):
    """A RadixPack over ONLY rows [first_row, first_row + rows) of a radix
    tensor: its directory slice (block = row * NB + tile) rebased to zero
    and exactly the words that slice spans. What the result decodes, it
    decodes from those words alone."""
    from drinkme.codec import radix

    C, B = int(p["C"]), int(p["block_size"])
    nb = (C + B - 1) // B
    off = np.asarray(p["rx_offsets"], dtype=np.uint32)
    b0, b1 = first_row * nb, (first_row + rows) * nb
    w0, w1 = int(off[b0]), int(off[b1])
    return radix.RadixPack((rows, C), "bf16", B, tuple(int(w) for w in p["widths"]),
                           np.asarray(p["rx_palette"], dtype=np.uint8),
                           (off[b0:b1 + 1] - np.uint32(w0)).astype("<u4"),
                           np.asarray(p["rx_data"][w0:w1], dtype="<u4")), (b0, b1, w0, w1)


def native_rows(p: dict, data: np.ndarray, first_row: int, rows: int) -> np.ndarray:
    """The native CPU decoder (radix_native.cpp `decode`, op 2) over rows
    [first_row, first_row + rows) of a radix tensor, reading `data` in place
    of its streams. The decoder walks the directory at row * NB + block for
    those rows only."""
    from drinkme.codec import radix_native, radix_pack

    R, C = int(p["R"]), int(p["C"])
    widths = tuple(int(w) for w in p["widths"])
    tables = np.ascontiguousarray(radix_pack.padded_palette_words(p)).view(np.uint8)
    out = np.empty((rows, C), dtype=np.uint16)
    radix_native._call(2, out, R, C, widths, tables, np.ascontiguousarray(p["rx_offsets"]),
                       data, first_row, rows)
    return out


def arm_sizes(packs: list[dict], weights: int, U_bytes: int) -> dict:
    """Bytes and ratios over a list of pack dicts covering `weights` weights."""
    from drinkme.codec import pack as pk

    stored = sum(stored_bytes(p) for p in packs)
    resident = sum(pk.resident_bytes(pk._runtime_dict(p)) for p in packs)
    return {"tensors": len(packs), "weights": weights, "bf16_bytes": U_bytes,
            "stored_bytes": stored, "ratio": stored / U_bytes, "bpw": 8 * stored / weights,
            "resident_bytes": resident, "resident_ratio": resident / U_bytes,
            "raw_fallbacks": sum(p["codec"] != "radix" for p in packs),
            "palettes": len({bytes(np.asarray(p["rx_palette"])) for p in packs if p["codec"] == "radix"})}


def npz_bytes(scratch: str, tag: str, named: dict[str, dict]) -> int:
    """The npz bytes PackWriter writes for these tensors, in a scratch pack
    that is aborted (its staging dir removed), never published."""
    from drinkme.codec.pack import PackWriter

    w = PackWriter(os.path.join(scratch, tag), list(named))
    try:
        total = 0
        for n, p in named.items():
            w.add(n, p)
            total += os.path.getsize(w.file_path(n))
        return total
    finally:
        w.abort()


# ----------------------------------------------------------------- main --

def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)), timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return re.search(r"^model name\s*:\s*(.+)$", f.read(), re.M).group(1)
    except (OSError, AttributeError):
        return platform.processor()


def run(a, receipt: dict, failed: list) -> None:
    import safetensors
    import torch
    import transformers
    from safetensors import safe_open

    import drinkme
    from drinkme.codec import radix, radix_native, radix_pack, radix_schedule

    def check(name: str, ok: bool, detail: str = "") -> None:
        receipt["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"check {name}: {'PASS' if ok else 'FAIL'}{' — ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    profile = radix_pack.resolve_compression_profile(a.profile)
    encoder = radix_pack._encoder("bench/moe_expert_codec.py")
    diag = radix_native.diagnose()
    receipt["environment"] = {
        "drinkme": drinkme.__version__, "git_head": _git_head(),
        "drinkme_from_this_tree": os.path.samefile(os.path.dirname(drinkme.__file__),
                                                   os.path.join(ROOT, "src", "drinkme")),
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "transformers": transformers.__version__, "safetensors": safetensors.__version__,
        "cuda_available": torch.cuda.is_available(), "cpu": _cpu(), "encoder": encoder,
        "compiler": diag.version if diag and diag.ok else None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    receipt["codec"] = {"profile": profile, "widths": list(radix_pack.widths_of(profile)),
                        "block_size": radix_pack.RADIX_BLOCK,
                        "encoder_call": "drinkme.codec.pack._pack_one -> radix_pack.pack_weight_radix "
                                        "-> radix_pack.pack_array_radix -> radix_native.encode"}
    print(f"drinkme {drinkme.__version__} from {drinkme.__file__}; transformers {transformers.__version__}, "
          f"torch {torch.__version__} (cuda available: {torch.cuda.is_available()}); {encoder} encoder, "
          f"profile {profile}", flush=True)
    if torch.cuda.is_available():
        raise RuntimeError("an accelerator is visible: run with HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=")
    os.makedirs(a.scratch, exist_ok=True)
    phases = receipt["phases"] = {}

    # ---- layout: transformers' loader on a toy, and the real config on meta
    with phase(phases, "layout"):
        toy = toy_layout_check(a.scratch)
    receipt["layout"] = {"toy": toy}
    check("layout_toy", toy["ok"], "fuse() and upstream_rows() == transformers' qwen3_moe load of a "
          f"per-expert toy checkpoint (E={toy['E']}, H={toy['H']}, I={toy['I']}, 2 layers)")

    # ---- the shard
    header, start = read_header(a.shard)
    meta = header.pop("__metadata__", None)
    prefix = expert_prefix(a.layer)
    pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.({'|'.join(PROJ)})\.weight$")
    on_disk = {n for n in header if pat.match(n)}
    E = 1 + max(int(pat.match(n).group(1)) for n in on_disk)
    I, H = header[f"{prefix}.0.gate_proj.weight"]["shape"]
    size = os.path.getsize(a.shard)
    print(f"shard {os.path.basename(a.shard)}: {size:,} bytes, {len(header)} tensors; layer {a.layer}: "
          f"{len(on_disk)} expert tensors, E={E}, I={I}, H={H}", flush=True)
    receipt["source"] = {"repo": a.repo, "revision": a.revision, "file": os.path.basename(a.shard),
                         "bytes": size, "tensors_in_shard": len(header), "metadata": meta,
                         "layer": a.layer, "E": E, "I": I, "H": H,
                         "expert_tensors_on_disk": len(on_disk)}
    if a.sha256:
        with phase(phases, "sha256"):
            digest = sha256_file(a.shard)
        receipt["source"]["sha256"] = digest
        if a.expect_sha256:
            check("shard_sha256", digest == a.expect_sha256, f"{digest}")
    if a.config:
        ml = meta_layout(a.config, a.layer)
        receipt["layout"]["meta_real_config"] = ml
        check("layout_meta", ml["gate_up_proj"] == [E, 2 * I, H] and ml["down_proj"] == [E, H, I]
              and not ml["flags"]["is_transposed"] and ml["flags"]["is_concatenated"],
              f"{ml['class']} gate_up_proj {ml['gate_up_proj']}, down_proj {ml['down_proj']}, flags {ml['flags']}")

    # ---- fuse as transformers does, through the loader pack_model reads with
    with phase(phases, "read_and_fuse"):
        with safe_open(a.shard, framework="pt") as sf:
            gate_up, down = fuse(lambda n: _bits(sf.get_tensor(n)), prefix, E)
    rec = records(gate_up, down)
    R_of = {"gate_up": 2 * I, "down": H}  # rows per expert
    receipt["records"] = {k: {"fused_shape": list((gate_up if k == "gate_up" else down).shape),
                              "record_shape": list(v.shape), "rows_per_expert": R_of[k],
                              "blocks_per_row": -(-v.shape[1] // radix_pack.RADIX_BLOCK),
                              "ragged_rows": v.shape[1] % radix_pack.RADIX_BLOCK != 0,
                              "shape_class_record": radix_schedule.shape_class(*v.shape),
                              "shape_class_per_expert": radix_schedule.shape_class(R_of[k], v.shape[1])}
                          for k, v in rec.items()}
    for k, v in rec.items():
        print(f"record {k}: {list(v.shape)} ({v.size:,} weights, {v.nbytes:,} BF16 bytes)", flush=True)

    # ---- A1: one tensor per record
    a1 = {}
    for k, U in rec.items():
        with phase(phases, f"encode_A1_{k}") as ph:
            p, dt = encode(U, f"{prefix}.{k}", profile)
        ph["encode_seconds"] = dt
        a1[k] = p
        print(f"A1 {k}: {stored_bytes(p):,} bytes, {8 * stored_bytes(p) / U.size:.4f} bpw, "
              f"codec {p['codec']}, encode {dt:.2f}s", flush=True)

    # ---- A2: one tensor per expert per fused parameter
    a2 = {"gate_up": [], "down": []}
    for k, fused in (("gate_up", gate_up), ("down", down)):
        with phase(phases, f"encode_A2_{k}") as ph:
            total = 0.0
            for e in range(E):
                p, dt = encode(fused[e], f"{prefix}.{e}.{k}", profile)
                a2[k].append(p)
                total += dt
        ph["encode_seconds"] = total
        print(f"A2 {k}: {sum(map(stored_bytes, a2[k])):,} bytes over {E} tensors, encode {total:.2f}s",
              flush=True)

    # ---- A2-disk: the checkpoint's own tensors, for reference
    a2d = {"gate_proj": [], "up_proj": [], "down_proj": []}
    with phase(phases, "encode_A2_disk") as ph:
        total = 0.0
        for e in range(E):
            for proj, U in (("gate_proj", gate_up[e, :I]), ("up_proj", gate_up[e, I:]), ("down_proj", down[e])):
                p, dt = encode(U, f"{prefix}.{e}.{proj}.weight", profile)
                a2d[proj].append(p)
                total += dt
    ph["encode_seconds"] = total

    # ---- sizes
    def sizes(groups: dict[str, list[dict]], weights_of: dict[str, int]) -> dict:
        out = {k: arm_sizes(v, weights_of[k], 2 * weights_of[k]) for k, v in groups.items()}
        all_p = [p for v in groups.values() for p in v]
        w = sum(weights_of.values())
        out["combined"] = arm_sizes(all_p, w, 2 * w)
        return out

    w_of = {k: int(v.size) for k, v in rec.items()}
    with phase(phases, "sizes"):
        A1 = sizes({k: [p] for k, p in a1.items()}, w_of)
        A2 = sizes(a2, w_of)
        A2D = sizes(a2d, {"gate_proj": E * I * H, "up_proj": E * I * H, "down_proj": E * H * I})
    for arm, enc_names in ((A1, ["encode_A1_gate_up", "encode_A1_down"]),
                           (A2, ["encode_A2_gate_up", "encode_A2_down"])):
        for k, n in zip(("gate_up", "down"), enc_names):
            arm[k]["encode_seconds"] = phases[n]["encode_seconds"]
            arm[k]["encode_peak_rss_bytes"] = phases[n]["peak_rss_bytes"]
            arm[k]["encode_peak_over_start_bytes"] = phases[n]["peak_over_start_bytes"]
        arm["combined"]["encode_seconds"] = sum(phases[n]["encode_seconds"] for n in enc_names)
    A2D["combined"]["encode_seconds"] = phases["encode_A2_disk"]["encode_seconds"]
    if not a.no_npz:
        with phase(phases, "npz"):
            A1["combined"]["npz_bytes"] = npz_bytes(a.scratch, "a1", {f"{prefix}.{k}": p for k, p in a1.items()})
            A2["combined"]["npz_bytes"] = npz_bytes(a.scratch, "a2", {f"{prefix}.{e}.{k}": p for k, v in a2.items()
                                                                       for e, p in enumerate(v)})
        for arm in (A1, A2):
            arm["combined"]["npz_ratio"] = arm["combined"]["npz_bytes"] / arm["combined"]["bf16_bytes"]
    receipt["A1"], receipt["A2"], receipt["A2_disk"] = A1, A2, A2D
    delta = {k: A1[k]["ratio"] - A2[k]["ratio"] for k in ("gate_up", "down", "combined")}
    receipt["A1_minus_A2"] = {"ratio": delta, "bpw": {k: 16 * v for k, v in delta.items()},
                              "bytes": {k: A1[k]["stored_bytes"] - A2[k]["stored_bytes"]
                                        for k in ("gate_up", "down", "combined")},
                              "gate": a.gate}
    print("\n           ratio A1   ratio A2   A1-A2      bpw A1    bpw A2", flush=True)
    for k in ("gate_up", "down", "combined"):
        print(f"  {k:9s}  {A1[k]['ratio']:.6f}   {A2[k]['ratio']:.6f}   {delta[k]:+.6f}  "
              f"{A1[k]['bpw']:.4f}   {A2[k]['bpw']:.4f}", flush=True)
    print(f"  A2-disk combined {A2D['combined']['ratio']:.6f} ({A2D['combined']['bpw']:.4f} bpw)\n", flush=True)
    for k in ("gate_up", "down", "combined"):
        check(f"a1_vs_a2_{k}", abs(delta[k]) <= a.gate, f"A1 - A2 = {delta[k]:+.6f} (gate |.| <= {a.gate})")
    if a.reference_a2_bytes:
        got = A2["combined"]["stored_bytes"]
        receipt["reference"] = {"A2_stored_bytes": a.reference_a2_bytes, "source": a.reference_source,
                                "ratio": a.reference_a2_bytes / A2["combined"]["bf16_bytes"],
                                "measured": got, "equal": got == a.reference_a2_bytes}
        print(f"reference A2 bytes {a.reference_a2_bytes:,} ({a.reference_source or 'source not given'}; ratio "
              f"{receipt['reference']['ratio']:.6f}) vs measured {got:,}: "
              f"{'equal' if got == a.reference_a2_bytes else 'DIFFERENT'} (recorded, not a check)", flush=True)

    # ---- palettes and the per-expert cost of sharing one. A block's size
    # depends on which tier each exponent's code is in, not on its position
    # within the tier (every code of a tier has the tier's width), so two
    # palettes with the same tier MEMBERSHIP encode every block to the same
    # words; only a different membership can cost or save bytes.
    def tiers(palette) -> tuple:
        palette, out, at = [int(x) for x in np.asarray(palette)], [], 0
        for w in radix_pack.widths_of(profile)[:-1]:
            out.append(frozenset(palette[at:at + (1 << w) - 1]))
            at += (1 << w) - 1
        return tuple(out)

    pal = {}
    for k, p in a1.items():
        nb = -(-int(p["C"]) // int(p["block_size"]))
        off = np.asarray(p["rx_offsets"], dtype=np.int64)
        R = R_of[k]
        # expert e's share of the record: its words and its directory entries
        shared = np.array([(off[(e + 1) * R * nb] - off[e * R * nb]) * 4 + R * nb * 4 for e in range(E)])
        own = np.array([stored_bytes(q) for q in a2[k]])
        n = R * int(p["C"])
        dbpw = 8 * (shared - own) / n
        mine = tiers(p["rx_palette"])
        other = [e for e, q in enumerate(a2[k]) if tiers(q["rx_palette"]) != mine]
        pal[k] = {"record_palette": [int(x) for x in np.asarray(p["rx_palette"])],
                  "experts_with_the_record_palette": sum(bytes(np.asarray(q["rx_palette"])) ==
                                                         bytes(np.asarray(p["rx_palette"])) for q in a2[k]),
                  "experts_with_another_tier_membership": {
                      str(e): {"palette": [int(x) for x in np.asarray(a2[k][e]["rx_palette"])],
                               "A1_minus_A2_bytes": int(shared[e] - own[e]),
                               "A1_minus_A2_bpw": float(dbpw[e])} for e in other},
                  "per_expert_bpw_A1_minus_A2": {"min": float(dbpw.min()), "max": float(dbpw.max()),
                                                  "mean": float(dbpw.mean())},
                  "note": "per expert: its A1 words and directory entries against its A2 tensor's stored "
                          "bytes (palette, directory with its sentinel, streams)"}
        print(f"palette {k}: record {pal[k]['record_palette']}; {len(other)} of {E} experts' own palettes put "
              f"other exponents in a tier: {other}; per-expert A1-A2 bpw "
              f"{dbpw.min():+.6f}..{dbpw.max():+.6f}", flush=True)
    receipt["palettes"] = pal

    # ---- bit-exact: A1 whole, native
    from drinkme.codec.radix_pack import as_radixpack, decode_back_radix

    decoded = {}
    for k, U in rec.items():
        with phase(phases, f"decode_A1_{k}_native"):
            radix.validate(as_radixpack(a1[k]))
            decoded[k] = decode_back_radix(a1[k], "native")
        check(f"bitexact_A1_{k}_native", decoded[k].shape == U.shape and np.array_equal(decoded[k], U),
              f"{list(U.shape)} native decode == source bits")
    # ---- bit-exact: A2 and A2-disk, native
    with phase(phases, "decode_A2_native"):
        ok2 = all(np.array_equal(decode_back_radix(p, "native"), (gate_up if k == "gate_up" else down)[e])
                  for k, v in a2.items() for e, p in enumerate(v))
        srcs = {"gate_proj": lambda e: gate_up[e, :I], "up_proj": lambda e: gate_up[e, I:],
                "down_proj": lambda e: down[e]}
        ok2d = all(np.array_equal(decode_back_radix(p, "native"), srcs[k](e))
                   for k, v in a2d.items() for e, p in enumerate(v))
    check("bitexact_A2_native", ok2, f"{2 * E} per-expert tensors")
    check("bitexact_A2_disk_native", ok2d, f"{3 * E} per-on-disk-tensor tensors")

    # ---- addressing, every expert, both decoders; the numpy halves together
    # are a second whole decode of each record
    addr = receipt["addressing"] = {}
    flip = a.selftest
    for k, U in rec.items():
        p, R = a1[k], R_of[k]
        data = np.asarray(p["rx_data"], dtype=np.uint32)
        poisoned = ~data
        rows_np = np.empty_like(U)
        bad_carved, bad_native, ranges = [], [], []
        with phase(phases, f"address_A1_{k}"):
            for e in range(E):
                cp, (b0, b1, w0, w1) = carve(p, e * R, R)
                got = radix.decode(cp)
                if flip and e == E // 2:
                    got[0, 0] ^= 1
                    flip = False
                rows_np[e * R:(e + 1) * R] = got
                if not np.array_equal(got, U[e * R:(e + 1) * R]):
                    bad_carved.append(e)
                poisoned[w0:w1] = data[w0:w1]
                got_n = native_rows(p, poisoned, e * R, R)
                poisoned[w0:w1] = ~data[w0:w1]
                if not np.array_equal(got_n, U[e * R:(e + 1) * R]):
                    bad_native.append(e)
                ranges.append((b0, b1, w0, w1))
        # the control: with expert 0's own words inverted too, its decode must
        # fail or differ, so an inverted word the decoder DID read would show
        try:
            control = not np.array_equal(native_rows(p, poisoned, 0, R), U[:R])
        except ValueError:  # the native decoder refused a stream it could not parse
            control = True
        sizes_e = np.array([(w1 - w0) * 4 for _, _, w0, w1 in ranges])
        addr[k] = {"rows_per_expert": R, "blocks_per_expert": ranges[0][1] - ranges[0][0],
                   "experts": E, "carved_numpy_mismatches": bad_carved,
                   "native_poisoned_mismatches": bad_native, "poison_control_detected": control,
                   "expert_payload_bytes": {"min": int(sizes_e.min()), "max": int(sizes_e.max()),
                                            "mean": float(sizes_e.mean())},
                   "examples": {str(e): {"rows": [e * R, (e + 1) * R], "blocks": [ranges[e][0], ranges[e][1]],
                                         "rx_data_words": [ranges[e][2], ranges[e][3]]}
                                for e in sorted({0, 1, E // 2, E - 1})}}
        check(f"address_A1_{k}_numpy_carved", not bad_carved,
              f"{E} experts, each decoded from its own directory slice and words only"
              + (f"; mismatched: {bad_carved}" if bad_carved else ""))
        check(f"address_A1_{k}_native_poisoned", not bad_native and control,
              f"{E} experts, rows [e*{R}, (e+1)*{R}) with every other expert's words inverted"
              + (f"; mismatched: {bad_native}" if bad_native else "")
              + ("" if control else "; CONTROL FAILED: expert 0 decoded from its own inverted words"))
        check(f"bitexact_A1_{k}_numpy", np.array_equal(rows_np, U),
              "the numpy oracle's per-expert decodes, concatenated == source bits")
        del rows_np, poisoned

    # ---- upstream: on-disk tensors as row slices of the decoded records
    mapping = upstream_rows(prefix, E, I, H)
    mm = np.memmap(a.shard, dtype=np.uint8, mode="r")
    bad_up = []
    with phase(phases, "upstream"):
        names_ok = set(mapping) == on_disk
        for i, (n, (k, r0, r1)) in enumerate(sorted(mapping.items())):
            want = file_bits(mm, header, start, n)
            got = decoded[k][r0:r1]
            if a.selftest and i == 0:
                got = got.copy()
                got[0, 0] ^= 1
            if want.shape != got.shape or not np.array_equal(want, got):
                bad_up.append(n)
    del mm
    receipt["upstream"] = {
        "rule": {"gate_proj e": f"gate_up rows [e*{2 * I}, e*{2 * I}+{I})",
                 "up_proj e": f"gate_up rows [e*{2 * I}+{I}, (e+1)*{2 * I})",
                 "down_proj e": f"down rows [e*{H}, (e+1)*{H})"},
        "examples": {n: list(mapping[n]) for n in (f"{prefix}.0.gate_proj.weight", f"{prefix}.0.up_proj.weight",
                                                   f"{prefix}.0.down_proj.weight",
                                                   f"{prefix}.{E - 1}.gate_proj.weight",
                                                   f"{prefix}.{E - 1}.up_proj.weight",
                                                   f"{prefix}.{E - 1}.down_proj.weight")},
        "tensors": len(mapping), "names_equal_shard": names_ok, "mismatches": bad_up}
    check("upstream_names", names_ok, f"{len(mapping)} mapped names == the shard's {len(on_disk)} layer-{a.layer} "
          "expert tensors")
    check("upstream_bytes", not bad_up, f"{len(mapping)} on-disk tensors rebuilt from the A1 decode == the "
          "shard's bytes" + (f"; mismatched: {bad_up[:4]}" if bad_up else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", required=True, help="the safetensors shard holding the layer's experts")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--config", default=None, help="the checkpoint's config.json: check the meta model's shapes")
    ap.add_argument("--repo", default="Qwen/Qwen3-30B-A3B-Instruct-2507", help="recorded, never fetched")
    ap.add_argument("--revision", default=None, help="recorded, never fetched")
    ap.add_argument("--profile", default="sip", choices=("sip", "balanced", "gulp"))
    ap.add_argument("--gate", type=float, default=0.003, help="|A1 ratio - A2 ratio| allowed")
    ap.add_argument("--reference-a2-bytes", type=int, default=None,
                    help="an earlier A2 measurement's stored bytes, compared and recorded")
    ap.add_argument("--reference-source", default=None,
                    help="what the reference measured (checkpoint, revision, layer), recorded with it")
    ap.add_argument("--sha256", action="store_true", help="hash the shard and record it")
    ap.add_argument("--expect-sha256", default=None, help="with --sha256: the digest the shard must have")
    ap.add_argument("--no-npz", action="store_true", help="skip writing the scratch npz files")
    ap.add_argument("--scratch", default="verification/moe_expert_codec_scratch",
                    help="the toy checkpoint and the aborted scratch packs")
    ap.add_argument("--selftest", action="store_true", help="flip one addressed bit and one upstream bit: must FAIL")
    ap.add_argument("--out", default="verification/moe_expert_codec.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    # paths as file names: the receipt names what was read, not where it sat on one machine
    argv = [os.path.basename(x) if os.path.exists(x) else x for x in sys.argv[1:]]
    receipt = {"tool": "moe_expert_codec", "argv": argv, "selftest": a.selftest,
               "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": {}}
    failed: list[str] = []
    if a.selftest:
        print("SELFTEST: one addressed bit and one upstream bit are flipped on purpose; this run MUST end "
              "VERDICT: FAIL", flush=True)
    try:
        run(a, receipt, failed)
    except Exception as e:  # noqa: BLE001 — the verdict line is the contract
        receipt["error"] = f"{type(e).__name__}: {e}"
        receipt["traceback"] = traceback.format_exc()
        print(f"ERROR {receipt['error']}\n{receipt['traceback']}", flush=True)
        failed.append("error")
    wall = time.perf_counter() - t0
    verdict = "VERDICT: PASS" if not failed else f"VERDICT: FAIL: {', '.join(failed)}"
    receipt.update(wall_seconds=wall, failed=failed, verdict=verdict)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(receipt, f, indent=1, default=str)
        print(f"wrote {a.out}", flush=True)
    if a.selftest:
        print(f"SELFTEST {'PASSED: the corruption was caught' if failed else 'FAILED: the corruption was NOT caught'}",
              flush=True)
    print(f"wall time {wall:.1f}s", flush=True)
    print(verdict, flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
