"""ONE MoE LAYER'S EXPERT GEMVs ON THE GPU: the kernels the
compressed MoE forward will be built from, timed on one real
Qwen3-30B-A3B-Instruct-2507 layer (24: E=128, H=2048, I=768) over synthetic
routes. A scoping instrument, not serving code: the grouped kernels below
are this file's, for T3 to promote.

THREE STEPS, each its own process (the first two are CPU only):

    PY="PYTHONPATH=src .venv/bin/python"
    # 1. synthetic routes, fitted to the measured layer-24 coverage
    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= $PY bench/moe_expert_microbench.py routes \\
        --coverage coverage.json --out verification/moe_expert_microbench_routes.npz
    # 2. the layer's two A1 expert records, through the packer's own functions
    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= $PY bench/moe_expert_microbench.py build \\
        --shard model-00008-of-00016.safetensors --layer 24 --profile sip --out records-sip
    # 3. the GPU run (take the GPU lock; it reads the records, the shard
    #    again for the raw twin and stock arms, and the routes)
    flock -n /tmp/drinkme-gpu.lock $PY bench/moe_expert_microbench.py run \\
        --shard model-00008-of-00016.safetensors --records records-sip \\
        --routes verification/moe_expert_microbench_routes.npz \\
        --config config.json --out verification/moe_expert_microbench.json
    ... run ... --selftest        # flips one bit of a twin output: must end VERDICT: FAIL
    flock -n /tmp/drinkme-gpu.lock $PY bench/moe_expert_microbench.py kv --shard ... --layer 24 \\
        --out verification/moe_expert_microbench_kv.json   # optional: k/v at [512, 2048]

INPUTS. --shard is the checkpoint file holding the whole layer
(model-00008-of-00016 holds layer 24 of Qwen3-30B-A3B-Instruct-2507);
--coverage is the measured coverage, a coverage.json built outside the
tree (decode.<B>.per_layer[24] at B = 2..64); --config the checkpoint's
config.json (for transformers' Qwen3MoeExperts in the stock arms).

THE ROUTES (`routes`). Synthetic: per-expert pick weights from a
one-parameter skewed family placed on the E experts by a fixed random
permutation -- a Dirichlet(alpha) draw's expected shape (Gamma(alpha)
quantiles at evenly spaced probabilities: the draw without its noise), or a
Zipf law (1 + rank)^-s; each token's top-8 drawn WITHOUT replacement in
proportion to p (the Gumbel-top-k draw, which is exactly successive
sampling); the parameter fitted by golden-section search so the synthetic
coverage (the mean fraction of the E experts the union of B tokens' top-8
touches) matches the measured layer-24 coverage at B = 2, 4, 8, 16, 32, 64
in least squares, Monte Carlo with common random numbers. Both families
are fitted and reported; the better fit is used (--family: on layer 24
the Dirichlet shape lands within 0.002 of every B, Zipf misses by up to
0.055). The file holds 256 steps per configuration:
B=1 (one token), M=5 (five tokens of ONE stream, an MTP verify step, drawn
INDEPENDENTLY: real consecutive tokens share experts more, so its union is
the pessimistic case), B=8 and B=32 (independent streams); and top-8
weights (any fixed positive values: timing and the bitwise checks do not
depend on them). Seeds fixed; the fit table rides in the npz and the
receipt.

THE RECORDS (`build`). The layer's two A1 expert records exactly as
`drinkme pack` makes them (codec/experts.py, docs/pack-format.md#expert-records):
experts.plan_sources over the shard's header -> pack._gather_record ->
pack._pack_one (the encoder's own round trip included) ->
pack.PackWriter, a two-tensor pack directory with an `experts` block.
`run` reads it back through pack.iter_pack_dir -> swap.to_device_radix,
the loader's path:

    gate_up_proj  [E*2I, H] = [196608, 2048]   expert e = rows [e*2I, (e+1)*2I),
                                               its gate rows then its up rows
    down_proj     [E*H, I]  = [262144, 768]    expert e = rows [e*H, (e+1)*H);
                                               every row one RAGGED block
                                               (768 of the 1024-weight block)

THE ARMS (`run`). Per layer step: gate_up for the selected experts, then
down; the activation in between is fixed bf16 values (not computed from
gate_up: the time and the bits checked do not depend on them), the outputs
fp32. Each arm's step is the launch group it times:

  <profile>      the grouped row-subset GEMVs over the records (`sip_*`, or
                 `gulp_*` over gulp records), at the launch schedule
                 to_device_radix gives them (radix_schedule.select; on
                 gfx1151 every sip class is the whole row at one warp):
                   B=1  _gemv_rows_x twice: gate_up over the 8 experts' 1536
                        rows each (12288 rows) against the one shared x,
                        then down over their 2048 rows each with x indexed
                        BY ROW GROUP (the slot's activation row: the "one-line
                        variant" of radix_ops._gemv_rows, XG below)
                   M>1  two structures. `pairs`: _gemv_rows_x per (token,
                        expert) pair, x indexed by the pair's token (gate_up)
                        and by the pair (down) -- re-reads an expert two
                        tokens share. `union`: _gemv_rows_mc, the multi-column
                        program (radix_ops._gemv_mc) over each touched
                        expert's rows ONCE, applied to the <= 8 tokens that
                        picked it through per-group column tables (an expert
                        picked by more than 8 tokens at B=32 is split into
                        groups of 8, each a re-read)
                 The down projection under BOTH decoders: `sched` (what
                 radix_ops._decoder serves a ragged row on ROCm) and `lean`
                 (radix_kernel_gpu._decode_sip_lean, forced, as
                 DRINKME_RADIX_DECODER=lean would on an aligned ragged row);
                 gate_up's whole-block rows take the lean decoder either way.
  twin           the same kernels with RAW=True over the raw bf16 records
                 (radix_kernel_gpu._raw_weight: the order-matched twin,
                 swap.to_device_twin's), at three launches: `twin@same`,
                 the codec arm's own -- the identical launch structure, its
                 outputs asserted BITWISE equal to the codec arm's
                 (torch.equal, every step of every configuration);
                 `twin@own`, the box class's twin row
                 (radix_schedule.select_twin: the whole row at eight warps
                 on gfx1151), the bench's raw-bandwidth control; and
                 `twin@best`, each projection at the warps the sweep below
                 found fastest for raw rows: the strictest raw control
  @best          a codec arm at the sweep's warps, where they beat the
                 table's row by more than 2% on a projection
  fullstep       the T3-shaped step at T <= 8: the served pairs launches plus
                 what a CompressedExperts forward adds on the device (rows
                 from top_k_index, the SiLU gate, the weighted combine);
                 the router stays transformers' and is not timed
  grouped_mm     transformers' own experts forward (Qwen3MoeExperts under
  batched_mm     config._experts_implementation; integrations/moe.py) over
  eager          the raw parameters [E, 2I, H] / [E, H, I]: the whole forward
                 (sort, offsets, both projections, the SiLU gate, the
                 combine). What grouped_mm runs on this box is recorded from
                 a profile of its kernels and host syncs
  linear_loop    the naive stock reference: F.linear per touched expert
                 (gate_up, then down over its tokens' activation rows), the
                 expert ids known on the host
  empty          the launch floor: an empty Triton kernel at each grouped
                 launch's grid, at one and at eight warps

THE SWEEP (--sweep-warps). Each projection alone, as its own launch group,
in the distractor mode, the whole row per program at each warp count, for
the codec (each down decoder) and the twin; the codec's output bitwise the
twin's at every swept launch (16 steps). The table rows were measured on
dense shapes; expert rows are 2048 (gate_up) and 768 (down) wide.

THE TIMING PROTOCOL. No triton.testing.do_bench (its memset before every
call makes bandwidth-bound kernels look 1.4-1.6x slow on this APU). Steps
run in passes of --per-pass, routes cycling through the 256 steps of the
configuration; ONE event pair around each launch group (the step, and for
the grouped arms gate_up alone and down alone as groups of their own: an
event record costs a few us of GPU timeline on ROCm, so an event between
the two would inflate both arms and compress their ratio), the host's
enqueue time beside it.
A pass opens with torch.cuda._sleep (no memory traffic) long enough for
the host to enqueue the whole pass, so the events time the device, not
the host's launch jitter -- except where an arm syncs inside its step,
whose host gap is then in its time, as it is in a model. Each
configuration runs twice:
  (a) back-to-back: one step after another. A one-layer replay re-reads
      one layer, so popular experts can sit in the last-level cache from
      step to step, which the model (47 other layers in between) never
      sees;
  (b) distractor: before each step, untimed, a GEMV over --distractor-mb of
      other memory (the twin kernel over a raw bf16 matrix: a real read,
      not a memset), which evicts the layer.
(b) is the one the gates read. Arms are interleaved in --rounds rounds with
the order rotated. The wall is drinkme.probe.measure_bandwidth's
read_bytes_s (the bench's read_gb_s: a full reduction) in the same process,
--wall-reps readings at --probe-mb.

BYTES. The weight bytes a step must read: for each DISTINCT expert it
touches, its rows' payload words and directory entries (sip) or its rows'
bf16 (raw). GB/s and the fraction of the wall are over those bytes and the
step's device time. `issued` bytes count every launch's rows (a pairs
step's shared experts again; a union step's split groups); a re-read can
hit the cache, so the bytes from memory lie between the two.

THE CHECKS (each must hold for VERDICT: PASS, with the T1 gates):
  records      each record decoded on the device (radix_ops.decode_bits,
               both decoders on down) == the shard's bits
  served       _gemv_rows_x with the x shared == radix_ops.gemv_rows (the
               served row-subset GEMV) bitwise, on gate_up at B=1
  bitwise      codec == twin@same, gate_up and down outputs, every step of
               every configuration, structure and decoder (torch.equal)
  reference    every grouped output against an fp32 F.linear over the raw
               experts (relative error <= 1e-3: a wrong row cannot pass)
  gates        the T1 gates (gates() says which rows enter the
               verdict): codec >= 1.25x twin per layer step at B=1 and M=5
               (distractor mode, median step time), against every twin;
               twin >= 0.8 of the wall; grouped_mm's real path recorded
The last line is `VERDICT: PASS` or `VERDICT: FAIL: <what>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E_DEFAULT, H_DEFAULT, I_DEFAULT, K_DEFAULT = 128, 2048, 768, 8
COVERAGE_B = (2, 4, 8, 16, 32, 64)
CONFIGS = {"B1": (1, False), "M5": (5, True), "B8": (8, False), "B32": (32, False)}  # name: (tokens, one stream)
ROUTE_STEPS = 256
GATE_RATIO = 1.25
GATE_WALL = 0.8


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001 — provenance is a nicety
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "bench", "src"],
                             capture_output=True, text=True, timeout=10).stdout
        return bool(out.strip())
    except Exception:  # noqa: BLE001
        return None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _argv() -> list[str]:
    """argv with path arguments reduced to file names (no machine paths in
    a committed receipt)."""
    return [os.path.basename(a) if os.sep in a else a for a in sys.argv[1:]]


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=_jsonable)
        f.write("\n")
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o)} is not JSON serialisable")


# ================================================================ routes ==

def gamma_quantiles(alpha: float, n: int) -> np.ndarray:
    """Gamma(alpha)'s quantiles at (i + 1/2) / n, i = 0..n-1, descending: the
    expected shape of a Dirichlet(alpha) draw's sorted values, without the
    draw's noise (torch.special.gammainc inverted by bisection in log x)."""
    import torch

    u = torch.tensor((np.arange(n)[::-1] + 0.5) / n, dtype=torch.float64)
    lo, hi = torch.full_like(u, -200.0), torch.full_like(u, 10.0)
    a = torch.full_like(u, float(alpha))
    for _ in range(200):
        mid = (lo + hi) / 2
        below = torch.special.gammainc(a, torch.exp(mid)) < u
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return torch.exp((lo + hi) / 2).numpy()


def family_weights(family: str, param: float, perm: np.ndarray) -> np.ndarray:
    """Per-expert pick weights, summing to 1: the family's descending shape
    placed on the experts by `perm` (perm[0] the hottest).
      dirichlet  p ~ Gamma(param) quantiles (gamma_quantiles): a Dirichlet
                 draw's expected shape, param the concentration
      zipf       p ~ (1 + rank)^-param"""
    n = perm.size
    if family == "dirichlet":
        shape = gamma_quantiles(param, n)
    elif family == "zipf":
        shape = (1.0 + np.arange(n)) ** (-float(param))
    else:
        raise ValueError(f"route family {family!r}: dirichlet or zipf")
    w = np.empty(n)
    w[perm] = shape
    return w / w.sum()


def topk_draw(logp: np.ndarray, gumbel: np.ndarray, k: int) -> np.ndarray:
    """Each row of `gumbel` [T, E] -> that token's k experts drawn without
    replacement in proportion to exp(logp): the k largest of logp + G, in
    descending order (the Gumbel-top-k draw is successive sampling)."""
    keys = logp[None, :] + gumbel
    top = np.argpartition(-keys, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(keys, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)


def coverage_of(sets: np.ndarray, E: int) -> np.ndarray:
    """sets [D, B, k] -> per draw the fraction of the E experts the union of
    its B tokens' sets touches."""
    D = sets.shape[0]
    hit = np.zeros((D, E), dtype=bool)
    np.put_along_axis(hit, sets.reshape(D, -1), True, axis=1)
    return hit.mean(axis=1)


def synthetic_coverage(family: str, s: float, perm: np.ndarray, gumbels: dict, k: int) -> dict:
    """{B: mean coverage} under the family at parameter s, each B over its
    own fixed Gumbel draws (common random numbers across s)."""
    logp = np.log(family_weights(family, s, perm))
    E = perm.size
    out = {}
    for B, g in gumbels.items():
        D = g.shape[0] // B
        sets = topk_draw(logp, g, k).reshape(D, B, k)
        out[B] = float(coverage_of(sets, E).mean())
    return out


FAMILY_RANGE = {"dirichlet": (0.05, 5.0), "zipf": (0.0, 3.0)}


def fit_family(family: str, targets: dict, perm: np.ndarray, k: int, draws: int, seed: int,
               iters: int = 40) -> dict:
    """Golden-section search for the family's parameter s minimising
    sum_B (cov_s(B) - target_B)^2."""
    rng = np.random.default_rng(seed)
    E = perm.size
    gumbels = {B: rng.gumbel(size=(draws * B, E)) for B in sorted(targets)}
    lo, hi = FAMILY_RANGE[family]

    def loss(s):
        cov = synthetic_coverage(family, s, perm, gumbels, k)
        return sum((cov[B] - targets[B]) ** 2 for B in targets), cov

    phi = (5 ** 0.5 - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = loss(c)[0], loss(d)[0]
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)[0]
    s = (a + b) / 2
    final, cov = loss(s)
    uniform = synthetic_coverage("zipf", 0.0, perm, gumbels, k)
    return {"family": family, "s": s, "loss": final, "coverage": cov, "uniform_sampled": uniform,
            "draws_per_B": draws}


def draw_routes(p: np.ndarray, tokens: int, steps: int, k: int, rng) -> np.ndarray:
    """[steps, tokens, k] expert ids, every token drawn independently."""
    g = rng.gumbel(size=(steps * tokens, p.size))
    return topk_draw(np.log(p), g, k).reshape(steps, tokens, k).astype(np.uint8)


def cmd_routes(a) -> int:
    with open(a.coverage) as f:
        cov = json.load(f)
    targets = {B: float(cov["decode"][str(B)]["per_layer"][a.layer]) for B in COVERAGE_B}
    uniform_ref = {B: float(cov["decode"][str(B)]["uniform"]) for B in COVERAGE_B}
    E, k = a.experts, a.top_k
    perm = np.random.default_rng(a.seed).permutation(E)
    fits = {fam: fit_family(fam, targets, perm, k, a.draws, a.seed + 1) for fam in FAMILY_RANGE}
    fit = fits[a.family] if a.family != "best" else min(fits.values(), key=lambda f: f["loss"])
    p = family_weights(fit["family"], fit["s"], perm)
    rng = np.random.default_rng(a.seed + 2)
    arrays = {"perm": perm.astype(np.int16), "p": p}
    union = {}
    for name, (tokens, _one) in CONFIGS.items():
        idx = draw_routes(p, tokens, ROUTE_STEPS, k, rng)
        w = rng.random(size=idx.shape).astype(np.float32) + 0.05
        w /= w.sum(axis=2, keepdims=True)
        arrays[f"idx_{name}"] = idx
        arrays[f"w_{name}"] = w
        sizes = np.array([np.unique(step).size for step in idx])
        union[name] = {"tokens": tokens, "mean": float(sizes.mean()), "p10": float(np.percentile(sizes, 10)),
                       "p50": float(np.median(sizes)), "p90": float(np.percentile(sizes, 90)),
                       "min": int(sizes.min()), "max": int(sizes.max()),
                       "coverage_mean": float(sizes.mean() / E)}
    table = [{"B": B, "target_layer": targets[B], "synthetic": fit["coverage"][B],
              "diff": fit["coverage"][B] - targets[B], "uniform_formula": 1 - (1 - k / E) ** B,
              "uniform_coverage_json": uniform_ref[B], "uniform_sampled": fit["uniform_sampled"][B]}
             for B in COVERAGE_B]
    every = np.concatenate([arrays[f"idx_{n}"].reshape(-1, k) for n in CONFIGS])
    picks = np.bincount(every.reshape(-1), minlength=E) / every.shape[0]
    meta = {"family": fit["family"], "family_doc": family_weights.__doc__.split("\n", 2)[2].strip(),
            "draw": "top-k without replacement in proportion to p (Gumbel-top-k)",
            "s": fit["s"], "loss_sum_sq": fit["loss"], "fit": table, "layer": a.layer,
            "alternatives": {f["family"]: {"s": f["s"], "loss_sum_sq": f["loss"],
                                           "diff": {B: f["coverage"][B] - targets[B] for B in COVERAGE_B}}
                             for f in fits.values()},
            "experts": E, "top_k": k, "seeds": {"perm": a.seed, "fit": a.seed + 1, "routes": a.seed + 2},
            "draws_per_B": a.draws, "steps": ROUTE_STEPS,
            "pick_rate_hottest": float(picks.max()), "pick_rate_coldest": float(picks.min()),
            "experts_below_quarter_uniform": int((picks < 0.25 * k / E).sum()),
            "effective_experts_exp_entropy": float(np.exp(-(p * np.log(p)).sum())),
            "union": union,
            "label": "synthetic routes; M5 is 5 independent draws (pessimistic: real consecutive "
                     "tokens of one stream overlap more)"}
    arrays["meta"] = np.array([json.dumps(meta)])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **arrays)
    for f in fits.values():
        print(f"{f['family']}: s = {f['s']:.4f}  (sum sq {f['loss']:.2e}, {a.draws} draws per B)")
    print(f"using {fit['family']} s = {fit['s']:.4f}")
    print("   B  target(L24)  synthetic   diff     uniform")
    for r in table:
        print(f"{r['B']:4d}  {r['target_layer']:.4f}      {r['synthetic']:.4f}    {r['diff']:+.4f}   "
              f"{r['uniform_formula']:.4f}")
    for name, u in union.items():
        print(f"{name}: union {u['mean']:.1f} experts [p10 {u['p10']:.0f}, p90 {u['p90']:.0f}]")
    print(f"routes -> {a.out}  sha256 {_sha256(a.out)}")
    return 0


def load_routes(path: str) -> tuple[dict, dict]:
    with np.load(path) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"][0]))
    return arrays, meta


# ================================================================ build ==

def layer_records(layer: int, E: int, H: int, I: int) -> dict:
    """{name: experts.Record} for a qwen3_moe layer's two fused parameters."""
    from drinkme.codec.experts import Record

    module = f"model.layers.{layer}.mlp.experts"
    recs = [Record(module, "gate_up_proj", E, 2 * I, H), Record(module, "down_proj", E, H, I)]
    return {r.name: r for r in recs}


def plan_layer(shard: str, layer: int, E: int, H: int, I: int) -> tuple[dict, dict]:
    """The packer's source plan for one layer's records, from the one
    shard's header (pack._shard_headers over its directory reads headers
    only; the layer must sit wholly in that shard: plan_sources refuses an
    uncovered row)."""
    from drinkme.codec import experts, pack

    headers = {n: h for n, h in pack._shard_headers(os.path.dirname(os.path.abspath(shard))).items()
               if h[2] == os.path.abspath(shard)}
    records = layer_records(layer, E, H, I)
    plan = experts.plan_sources(headers, lambda n: n, records, experts.family_parts("qwen3_moe"))
    return records, plan


def gather(shard: str, layer: int, E: int, H: int, I: int) -> dict:
    """{gate_up, down}: the records' raw bf16 [E*R, C] on the host, gathered by
    pack._gather_record from the plan."""
    from drinkme.codec import pack

    records, plan = plan_layer(shard, layer, E, H, I)
    out = {}
    for name, rec in records.items():
        out[rec.param] = pack._gather_record(rec, plan[name], "local-shard")
    return out


def cmd_build(a) -> int:
    from drinkme.codec import experts, pack

    records, plan = plan_layer(a.shard, a.layer, a.experts, a.hidden, a.intermediate)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: remove it or choose another --out")
    writer = pack.PackWriter(a.out, list(records))
    info = {}
    try:
        for name in sorted(records):
            rec = records[name]
            t = time.perf_counter()
            w = pack._gather_record(rec, plan[name], "local-shard")
            t_g = time.perf_counter() - t
            t = time.perf_counter()
            p = pack._pack_one(w, a.profile, name=name)
            t_e = time.perf_counter() - t
            writer.add(name, p)
            info[name] = {"R": int(p["R"]), "C": int(p["C"]), "codec": p["codec"], "bpw": float(p["bpw"]),
                          "widths": [int(x) for x in p.get("widths", ())], "sources": len(plan[name]),
                          "gather_s": round(t_g, 3), "encode_s": round(t_e, 3)}
            print(f"{name}: {p['codec']} {p['R']}x{p['C']} bpw {p['bpw']:.4f} "
                  f"(from {len(plan[name])} checkpoint tensors; gather {t_g:.2f}s, encode {t_e:.2f}s)",
                  flush=True)
            del w, p
        meta = {"profile": a.profile, "experts": experts.experts_block(records.values()),
                "note": "T1 microbench: one layer's expert records, not a servable pack",
                "source": {"shard": os.path.basename(a.shard), "layer": a.layer}}
        writer.finish(meta)
    except BaseException:
        writer.abort()
        raise
    print(f"records -> {a.out}: {json.dumps(info)}")
    return 0


# ======================================================== GPU: kernels ===
# Defined at import (triton is importable on the CPU; nothing here launches).

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from drinkme.codec.radix_kernel_gpu import _decode_weight, _raw_weight, _widen  # noqa: E402
from drinkme.codec.radix_ops import _mc_add, _mc_total, _mc_zero  # noqa: E402


@triton.jit
def _gemv_rows_x(out, x, xrow, rows, data, offsets, palette, schedule, scale, C: tl.constexpr,
                 M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                 DECODER: tl.constexpr, TILES: tl.constexpr, SPLITS: tl.constexpr,
                 XG: tl.constexpr, XIDX: tl.constexpr, RAW: tl.constexpr):
    """radix_ops._gemv_rows (no bias) with the activation row chosen per ROW
    GROUP and a RAW twin. Program (i, split) is _gemv_rows' program for row
    rows[i]; its activation row is:
      XG == 0          x's batch row (grid axis 1, one wide): x shared by
                       every row, _gemv_rows' own expression
      XG > 0, XIDX     xrow[i // XG]: a table per group of XG rows (a pairs
                       step's gate_up: the pair's token)
      XG > 0, !XIDX    i // XG: x holds one row per group (down: the slot's
                       activation) -- the one-line variant
    RAW=True reads the raw bf16 record through radix_kernel_gpu._raw_weight
    in place of the decoder, everything else the same source (the
    order-matched twin)."""
    program = tl.program_id(0)
    sub = program // SPLITS
    row = tl.load(rows + sub)
    start = program % SPLITS * TILES
    batch = tl.program_id(1)
    if XG == 0:
        xb = x + batch.to(tl.int64) * C
    elif XIDX:
        xb = x + tl.load(xrow + sub // XG).to(tl.int64) * C
    else:
        xb = x + (sub // XG).to(tl.int64) * C
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    NB: tl.constexpr = triton.cdiv(C, B)
    FULL: tl.constexpr = NB if C % B == 0 else C // B
    for tile in range(start, tl.minimum(start + TILES, FULL)):
        col = tile * B + lane
        if RAW:
            weight = _raw_weight(data, row, col, x, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                    tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        value = _widen(tl.load(xb + col, mask=col < C, other=0), DECODER)
        if C % B == 0:
            acc += tl.where(col < C, value * weight, 0)
        else:
            acc += value * weight
    if C % B != 0:
        if start + TILES > FULL:
            col = FULL * B + lane
            if RAW:
                weight = _raw_weight(data, row, col, x, C)
            else:
                weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + FULL,
                                        C - FULL * B, row, col, C, M, E, WIDTHS, B, DECODER)
            value = _widen(tl.load(xb + col, mask=col < C, other=0), DECODER)
            acc += tl.where(col < C, value * weight, 0)
    value = tl.sum(acc)
    tl.store(out + batch.to(tl.int64) * tl.num_programs(0) + program, value)


@triton.jit
def _gemv_rows_mc(out, x, xcol, ocol, rows, data, offsets, palette, schedule, scale, C: tl.constexpr,
                  M: tl.constexpr, E: tl.constexpr, WIDTHS: tl.constexpr, B: tl.constexpr,
                  DECODER: tl.constexpr, TILES: tl.constexpr, RG: tl.constexpr, MC: tl.constexpr,
                  RAW: tl.constexpr, SCALAR: tl.constexpr):
    """radix_ops._gemv_mc over a row subset in groups of RG rows (one
    expert's rows of a record): program i decodes row rows[i]'s blocks ONCE
    and applies them to its group's MC columns, column j's activation row
    xcol[g * MC + j] of x and its output row ocol[g * MC + j] of `out`
    ([*, RG] fp32; -1: no column, nothing stored; its x row is a real row,
    its products wasted). The whole row per program (TILES = the row's
    blocks: no split-K, the schedule this box's sip mc row has); SCALAR is
    the schedule's mc_scalar, as in _gemv_mc."""
    tl.static_assert(MC <= 8, "_gemv_rows_mc holds at most 8 columns")
    program = tl.program_id(0)
    row = tl.load(rows + program)
    g = program // RG
    r = program % RG
    lane = tl.arange(0, B)
    tab = g * MC
    x0 = x + tl.load(xcol + tab).to(tl.int64) * C
    x1 = x0
    x2 = x0
    x3 = x0
    x4 = x0
    x5 = x0
    x6 = x0
    x7 = x0
    if MC > 1:
        x1 = x + tl.load(xcol + tab + 1).to(tl.int64) * C
    if MC > 2:
        x2 = x + tl.load(xcol + tab + 2).to(tl.int64) * C
    if MC > 3:
        x3 = x + tl.load(xcol + tab + 3).to(tl.int64) * C
    if MC > 4:
        x4 = x + tl.load(xcol + tab + 4).to(tl.int64) * C
    if MC > 5:
        x5 = x + tl.load(xcol + tab + 5).to(tl.int64) * C
    if MC > 6:
        x6 = x + tl.load(xcol + tab + 6).to(tl.int64) * C
    if MC > 7:
        x7 = x + tl.load(xcol + tab + 7).to(tl.int64) * C
    a0 = _mc_zero(B, SCALAR)
    a1 = _mc_zero(B, SCALAR)
    a2 = _mc_zero(B, SCALAR)
    a3 = _mc_zero(B, SCALAR)
    a4 = _mc_zero(B, SCALAR)
    a5 = _mc_zero(B, SCALAR)
    a6 = _mc_zero(B, SCALAR)
    a7 = _mc_zero(B, SCALAR)
    NB: tl.constexpr = triton.cdiv(C, B)
    for tile in range(0, tl.minimum(TILES, NB)):
        col = tile * B + lane
        inb = col < C
        if RAW:
            weight = _raw_weight(data, row, col, x, C)
        else:
            weight = _decode_weight(data, offsets, palette, schedule, scale, row * NB + tile,
                                    tl.minimum(C - tile * B, B), row, col, C, M, E, WIDTHS, B, DECODER)
        value = _widen(tl.load(x0 + col, mask=inb, other=0), DECODER)
        a0 = _mc_add(a0, value * weight, inb, SCALAR)
        if MC > 1:
            value = _widen(tl.load(x1 + col, mask=inb, other=0), DECODER)
            a1 = _mc_add(a1, value * weight, inb, SCALAR)
        if MC > 2:
            value = _widen(tl.load(x2 + col, mask=inb, other=0), DECODER)
            a2 = _mc_add(a2, value * weight, inb, SCALAR)
        if MC > 3:
            value = _widen(tl.load(x3 + col, mask=inb, other=0), DECODER)
            a3 = _mc_add(a3, value * weight, inb, SCALAR)
        if MC > 4:
            value = _widen(tl.load(x4 + col, mask=inb, other=0), DECODER)
            a4 = _mc_add(a4, value * weight, inb, SCALAR)
        if MC > 5:
            value = _widen(tl.load(x5 + col, mask=inb, other=0), DECODER)
            a5 = _mc_add(a5, value * weight, inb, SCALAR)
        if MC > 6:
            value = _widen(tl.load(x6 + col, mask=inb, other=0), DECODER)
            a6 = _mc_add(a6, value * weight, inb, SCALAR)
        if MC > 7:
            value = _widen(tl.load(x7 + col, mask=inb, other=0), DECODER)
            a7 = _mc_add(a7, value * weight, inb, SCALAR)
    o = tl.load(ocol + tab)
    tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a0, SCALAR), mask=o >= 0)
    if MC > 1:
        o = tl.load(ocol + tab + 1)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a1, SCALAR), mask=o >= 0)
    if MC > 2:
        o = tl.load(ocol + tab + 2)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a2, SCALAR), mask=o >= 0)
    if MC > 3:
        o = tl.load(ocol + tab + 3)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a3, SCALAR), mask=o >= 0)
    if MC > 4:
        o = tl.load(ocol + tab + 4)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a4, SCALAR), mask=o >= 0)
    if MC > 5:
        o = tl.load(ocol + tab + 5)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a5, SCALAR), mask=o >= 0)
    if MC > 6:
        o = tl.load(ocol + tab + 6)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a6, SCALAR), mask=o >= 0)
    if MC > 7:
        o = tl.load(ocol + tab + 7)
        tl.store(out + o.to(tl.int64) * RG + r, _mc_total(a7, SCALAR), mask=o >= 0)


@triton.jit
def _empty(out):
    """The launch floor: a program that does nothing (the store never runs)."""
    if tl.program_id(0) < 0:
        tl.store(out, 0)


# ====================================================== GPU: step plans ===

def pair_tables(idx: np.ndarray) -> dict:
    """One step's routes idx [T, k] -> the index tables both structures
    launch from (all int32). Pair p = t * k + slot, token-major (the order
    top_k_index.flatten() gives, and the combine reads).

      pairs:  pair_expert [P], pair_token [P]
      union:  groups of <= 8 (token, pair) columns per touched expert, in
              ascending expert order: group_expert [G], gu_xcol/gu_ocol and
              dn_xcol/dn_ocol [G, MCg] (MCg = the widest group), padded with
              x row 0 / out row -1
    """
    T, k = idx.shape
    pe = idx.reshape(-1).astype(np.int64)
    pt = np.repeat(np.arange(T), k)
    experts = np.unique(pe)
    groups = []
    for e in experts:
        ps = np.nonzero(pe == e)[0]
        for i in range(0, ps.size, 8):
            groups.append((int(e), ps[i:i + 8]))
    mcg = max(g[1].size for g in groups)
    G = len(groups)
    gu_x = np.zeros((G, mcg), np.int32)
    gu_o = np.full((G, mcg), -1, np.int32)
    dn_x = np.zeros((G, mcg), np.int32)
    dn_o = np.full((G, mcg), -1, np.int32)
    for gi, (e, ps) in enumerate(groups):
        gu_x[gi, :ps.size] = pt[ps]
        gu_o[gi, :ps.size] = ps
        dn_x[gi, :ps.size] = ps
        dn_o[gi, :ps.size] = ps
    return {"pair_expert": pe.astype(np.int32), "pair_token": pt.astype(np.int32),
            "experts": experts.astype(np.int32), "group_expert": np.array([g[0] for g in groups], np.int32),
            "gu_xcol": gu_x, "gu_ocol": gu_o, "dn_xcol": dn_x, "dn_ocol": dn_o, "mc": int(mcg)}


def expert_rows(experts: np.ndarray, R: int) -> np.ndarray:
    """The record rows of each listed expert, concatenated: e*R .. e*R+R-1."""
    return (experts.astype(np.int64)[:, None] * R + np.arange(R)[None, :]).reshape(-1).astype(np.int32)


# ========================================================= GPU: the run ===

MANT, EXPB = 7, 8  # bf16's mantissa / exponent bits (radix_ops.MANT, EXP)


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def amd_sensors() -> dict | None:
    """The amdgpu hwmon readings (sclk MHz, edge temperature C, package
    power W) and the DPM level, from sysfs; None off an amdgpu box."""
    import glob

    for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
        hw = sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))
        if not hw or not os.path.exists(os.path.join(hw[0], "freq1_input")):
            continue

        def read(name, scale):
            try:
                with open(os.path.join(hw[0], name)) as f:
                    return int(f.read().strip()) / scale
            except (OSError, ValueError):
                return None
        level = None
        try:
            with open(os.path.join(dev, "power_dpm_force_performance_level")) as f:
                level = f.read().strip()
        except OSError:
            pass
        return {"sclk_mhz": read("freq1_input", 1e6), "temp_c": read("temp1_input", 1e3),
                "power_w": read("power1_average", 1e6), "dpm_level": level}
    return None


def stats(xs) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {}
    return {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "mean": float(a.mean()), "n": int(a.size)}


class Kernels:
    """The launch side: a record's runtime dict -> the grouped launches,
    every Triton argument resolved once (a step only launches)."""

    def __init__(self, torch, radix_ops, select_twin):
        self.torch = torch
        self.ro = radix_ops
        self.select_twin = select_twin

    def args(self, p: dict, decoder: int | None) -> tuple:
        args = list(self.ro._args(p))
        if decoder is not None and not self.ro._raw(p):
            args[-1] = decoder
        return tuple(args)

    def rows_x(self, p, out, x, rows, xrow, XG, XIDX, decoder=None):
        """One _gemv_rows_x launch (plus _finish when the schedule splits a
        row) -> a closure. `out` fp32 [K]."""
        torch, ro = self.torch, self.ro
        nb, tiles, splits, warps = ro._splits(p, "gemv")
        K = int(rows.numel())
        args = self.args(p, decoder)
        raw = ro._raw(p)
        xr = xrow if xrow is not None else rows
        if splits == 1:
            def launch():
                _gemv_rows_x[(K, 1)](out, x, xr, rows, *args, tiles, splits, XG, XIDX, raw,
                                     num_warps=warps, enable_fp_fusion=ro.FUSION)
            return launch, 1
        partial = torch.empty((K, splits), dtype=torch.float32, device=out.device)
        P2 = triton.next_power_of_2(splits)

        def launch():
            _gemv_rows_x[(K * splits, 1)](partial, x, xr, rows, *args, tiles, splits, XG, XIDX, raw,
                                          num_warps=warps, enable_fp_fusion=ro.FUSION)
            ro._finish[(triton.cdiv(K, 128),)](out, partial, args[0], K, K, splits, P2, False, num_warps=4)
        return launch, 2

    def rows_mc(self, p, out, x, rows, xcol, ocol, RG, MC, decoder=None):
        """One _gemv_rows_mc launch -> a closure: the whole row per program
        at the schedule's mc warps and accumulator (this box's sip mc row is
        the whole row already; a row the schedule splits runs whole here)."""
        ro = self.ro
        nb, tiles, splits, warps = ro._splits(p, "mc")
        tiles = nb  # the whole row per program, whatever the schedule's mc_tiles (gulp's row splits it)
        K = int(rows.numel())
        args = self.args(p, decoder)
        raw = ro._raw(p)
        scalar = bool(ro.launch_of(p).get("mc_scalar", False))

        def launch():
            _gemv_rows_mc[(K,)](out, x, xcol, ocol, rows, *args, tiles, RG, MC, raw, scalar,
                                num_warps=warps, enable_fp_fusion=ro.FUSION)
        return launch, 1


def decode_check(torch, ro, p: dict, raw2d, decoder: int) -> bool:
    """The record decoded whole on the device by radix_kernel_gpu._dense at
    `decoder` == the raw bits."""
    from drinkme.codec.radix_kernel_gpu import _dense

    R, C, B = int(p["R"]), int(p["C"]), int(p["block_size"])
    out = torch.empty((R, C), dtype=torch.uint16, device=raw2d.device)
    args = list(ro._args(p))
    args[-1] = decoder
    _dense[(R * triton.cdiv(C, B),)](out, *args, False, num_warps=ro.NUM_WARPS)
    ok = bool(torch.equal(out.view(torch.int16), raw2d.view(torch.int16)))
    del out
    return ok


def expert_bytes(pack_np: dict, R: int) -> np.ndarray:
    """Per expert: the payload words and directory entries its rows read,
    in bytes (radix_ops.read_bytes' terms for a row range; the palette's few
    bytes and the reach past a block's end are left out)."""
    off = np.asarray(pack_np["rx_offsets"], dtype=np.int64)
    C, B = int(pack_np["C"]), int(pack_np["block_size"])
    nb = -(-C // B)
    E = int(pack_np["R"]) // R
    starts = off[np.arange(E + 1) * R * nb]
    return (np.diff(starts) * 4 + R * nb * 4).astype(np.int64)


class Timer:
    """The protocol (module docstring): passes opened by a sleep that lets
    the host enqueue the pass; an event pair per step (and one between
    gate_up and down); optionally the distractor before each step."""

    def __init__(self, torch, distractor, per_pass: int, passes: int):
        self.torch = torch
        self.distractor = distractor
        self.per_pass = per_pass
        self.passes = passes

    def warm(self, fns, seconds: float = 0.3) -> float:
        """Compile and settle; returns the host's enqueue time per step (us)."""
        torch = self.torch
        for fn in fns[:4]:
            fn()
        torch.cuda.synchronize()
        t_end = time.perf_counter() + seconds
        host = []
        i = 0
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            fns[i % len(fns)]()
            host.append(time.perf_counter() - t0)
            i += 1
            if i % 16 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        return float(np.median(host)) * 1e6

    def run(self, fns, mode: str, host_us: float, start: int = 0) -> dict:
        torch = self.torch
        Ev = torch.cuda.Event
        out = {"step_us": [], "host_us": []}
        lead_us = self.per_pass * (max(host_us, 20.0) + 20.0) * 1.5 + 500.0
        n = len(fns)
        for pi in range(self.passes):
            evs = [(Ev(enable_timing=True), Ev(enable_timing=True)) for _ in range(self.per_pass)]
            torch.cuda._sleep(int(lead_us * 100))  # s_memrealtime: 100 MHz on gfx1151
            for i in range(self.per_pass):
                fn = fns[(start + pi * self.per_pass + i) % n]
                if mode == "distractor":
                    self.distractor()
                s, e = evs[i]
                s.record()
                t0 = time.perf_counter()
                fn()
                out["host_us"].append((time.perf_counter() - t0) * 1e6)
                e.record()
            torch.cuda.synchronize()
            for s, e in evs:
                out["step_us"].append(s.elapsed_time(e) * 1e3)
        return out


def profile_steps(torch, fns, n: int = 4) -> dict:
    """Kernels and host syncs per step under torch.profiler, over n steps."""
    from torch.profiler import ProfilerActivity, profile

    for fn in fns[:n]:
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for fn in fns[:n]:
            fn()
        torch.cuda.synchronize()
    kernels, memcpy, sync_ops = {}, 0, {}
    for ev in prof.events():
        dev = str(ev.device_type).endswith("CUDA")
        name = ev.name
        if dev:
            if "memcpy" in name.lower() or "Memcpy" in name:
                memcpy += 1
            else:
                kernels[name] = kernels.get(name, 0) + 1
        else:
            low = name.lower()
            if any(t in low for t in ("_local_scalar_dense", "aten::item", "memcpywithstream", "hipmemcpy",
                                      "streamsynchronize", "devicesynchronize", "aten::nonzero",
                                      "aten::tolist", "hipmemcpyasync")):
                sync_ops[name] = sync_ops.get(name, 0) + 1
    total = sum(kernels.values())
    short = {}
    for k, v in sorted(kernels.items(), key=lambda kv: -kv[1]):
        short[k[:160]] = v / n
    return {"steps": n, "kernels_per_step": total / n, "memcpy_per_step": memcpy / n,
            "host_sync_ops_per_step": {k: v / n for k, v in sync_ops.items()}, "kernels": short}


def build_inputs(torch, cfg_name: str, idx_all: np.ndarray, w_all: np.ndarray, H: int, I: int,
                 dev, seed: int = 7) -> dict:
    """Per configuration: the fixed activations and every step's index tables
    on the device (sliced per step before any timing)."""
    steps, T, k = idx_all.shape
    P = T * k
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    h = (torch.randn((P, I), generator=g) * 0.1).to(torch.bfloat16).to(dev)
    per = []
    for s in range(steps):
        t = pair_tables(idx_all[s])
        d = {"tables": t,
             "gu_rows_p": torch.from_numpy(expert_rows(t["pair_expert"], 2 * I)).to(dev),
             "dn_rows_p": torch.from_numpy(expert_rows(t["pair_expert"], H)).to(dev),
             "pair_token": torch.from_numpy(t["pair_token"]).to(dev),
             "gu_rows_u": torch.from_numpy(expert_rows(t["group_expert"], 2 * I)).to(dev),
             "dn_rows_u": torch.from_numpy(expert_rows(t["group_expert"], H)).to(dev),
             "topk_idx": torch.from_numpy(idx_all[s].astype(np.int64)).to(dev),
             "topk_w": torch.from_numpy(w_all[s]).to(torch.bfloat16).to(dev)}
        MC = min(8, T)
        for kind in ("gu", "dn"):
            for col in ("xcol", "ocol"):
                tab = t[f"{kind}_{col}"]
                full = np.full((tab.shape[0], MC), -1 if col == "ocol" else 0, np.int32)
                full[:, :tab.shape[1]] = tab
                d[f"{kind}_{col}"] = torch.from_numpy(full).to(dev)
        per.append(d)
    return {"x": x, "h": h, "T": T, "P": P, "MC": min(8, T), "steps": per}


def cmd_run(a) -> int:
    avail = mem_available_gb()
    if avail < 40.0:
        print(f"MemAvailable {avail:.1f} GB < 40 GB: refusing to run")
        print("VERDICT: FAIL: memory")
        return 1
    import torch

    torch.set_grad_enabled(False)
    import drinkme
    from drinkme import probe
    from drinkme.codec import pack, radix_ops as ro, swap
    from drinkme.codec.radix_schedule import box_class, select_twin

    print(f"drinkme {drinkme.__file__} ({getattr(drinkme, '__version__', '?')})", flush=True)
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    receipt = {"what": "moe_expert_microbench run", "git_head": _git_head(), "git_dirty_bench_src": _git_dirty(),
               "drinkme_from_this_tree": os.path.abspath(drinkme.__file__).startswith(os.path.join(ROOT, "src")),
               "argv": _argv(), "selftest": bool(a.selftest),
               "machine": {"device": torch.cuda.get_device_name(0), "arch": getattr(props, "gcnArchName", None),
                           "cus": props.multi_processor_count, "torch": torch.__version__,
                           "hip": getattr(torch.version, "hip", None), "triton": triton.__version__,
                           "box_class": box_class(), "cpu": platform.processor() or platform.machine(),
                           "mem_available_gb_start": avail, "load1_start": os.getloadavg()[0]},
               "label": "synthetic routes"}
    failed: list[str] = []
    checks: dict = {}

    def check(name: str, ok: bool, detail=None):
        checks[name] = {"ok": bool(ok), **({"detail": detail} if detail is not None else {})}
        if not ok:
            failed.append(name)
        print(f"  check {name}: {'ok' if ok else 'FAIL'}{'' if detail is None else '  ' + str(detail)}", flush=True)

    receipt["machine"]["sensors_start"] = amd_sensors()
    # ---- the wall, on an empty device, as `drinkme bench` measures read_gb_s
    walls = []
    for _ in range(a.wall_reps):
        r = probe.measure_bandwidth(probe_bytes=a.probe_mb * 2 ** 20, device="cuda")
        walls.append(r["read_bytes_s"])
        print(f"wall read {r['read_bytes_s'] / 1e9:.1f} GB/s (copy {r['copy_bytes_s'] / 1e9:.1f})", flush=True)
    receipt["wall_start"] = {"probe_bytes": a.probe_mb * 2 ** 20, "read_bytes_s": walls}

    # ---- the records, as the loader reads them; the raw records from the shard
    E, H, I = a.experts, a.hidden, a.intermediate
    rt, ebytes, meta_rec = {}, {}, {}
    for name, p in pack.iter_pack_dir(a.records):
        param = name.rsplit(".", 1)[1]
        R = 2 * I if param == "gate_up_proj" else H
        ebytes[param] = expert_bytes(p, R)
        meta_rec[param] = {"R": int(p["R"]), "C": int(p["C"]), "bpw": float(p["bpw"]),
                           "widths": [int(w) for w in p["widths"]], "profile": p.get("profile")}
        rt[param] = swap.to_device_radix(p, "cuda")
        del p
    raw_host = gather(a.shard, a.layer, E, H, I)
    raw2d = {"gate_up_proj": raw_host["gate_up_proj"].to(dev), "down_proj": raw_host["down_proj"].to(dev)}
    del raw_host
    widths = tuple(meta_rec["gate_up_proj"]["widths"])
    profile = meta_rec["gate_up_proj"]["profile"]
    prof = profile  # the codec arms' name prefix
    receipt["records"] = {**meta_rec, "launch": {k: v["rx_launch"] for k, v in rt.items()}}
    raw_ebytes = {"gate_up_proj": 2 * I * H * 2, "down_proj": H * I * 2}
    print(f"records: {profile} {json.dumps(meta_rec)}", flush=True)
    sip_dec = {param: ro._args(rt[param])[-1] for param in rt}
    lean_dec = ro.DECODER_SIP_LEAN if profile == "sip" else ro.DECODER_GULP_LEAN
    receipt["decoders_served"] = {k: int(v) for k, v in sip_dec.items()}

    for param in ("gate_up_proj", "down_proj"):
        decs = sorted({int(sip_dec[param]), int(ro.DECODER_SCHEDULED), int(lean_dec)})
        for d in decs:
            check(f"records_{param}_decoder{d}", decode_check(torch, ro, rt[param], raw2d[param], d))
    torch.cuda.empty_cache()

    # ---- twins: the identical launch (sip's row), and the box's twin row
    twin = {}
    for param in rt:
        base = {"weight": raw2d[param], "R": rt[param]["R"], "C": rt[param]["C"], "widths": widths,
                "block_size": rt[param]["block_size"], "NBK": rt[param]["NBK"], "codec": swap.TWIN, "layout": 0}
        twin[("at_sip", param)] = dict(base, rx_launch=rt[param]["rx_launch"])
        twin[("own", param)] = dict(base, rx_launch=select_twin(int(base["R"]), int(base["C"]),
                                                                 int(base["block_size"]), widths).as_dict())
    receipt["twin_launch_own"] = {p: twin[("own", p)]["rx_launch"] for p in rt}
    K = Kernels(torch, ro, select_twin)

    # ---- the distractor: the twin GEMV over other memory
    dR = a.distractor_mb * 2 ** 20 // (4096 * 2)
    dW = torch.randn((dR, 4096), device=dev, dtype=torch.bfloat16)
    dX = torch.randn((4096,), device=dev, dtype=torch.bfloat16)
    dP = {"weight": dW, "R": dR, "C": 4096, "widths": (3, 8), "block_size": 1024, "codec": swap.TWIN,
          "layout": 0, "rx_launch": select_twin(dR, 4096, 1024, (3, 8)).as_dict()}

    def distractor():
        ro.gemv_fused(dP, dX, None, torch.float32)

    distractor()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(5):
        distractor()
    e.record()
    torch.cuda.synchronize()
    d_us = s.elapsed_time(e) * 1e3 / 5
    receipt["distractor"] = {"bytes": int(dR * 4096 * 2), "us": d_us,
                             "gb_s": dR * 4096 * 2 / d_us / 1e3,
                             "kernel": "radix_ops.gemv_fused, twin dict (RAW), select_twin's row"}
    print(f"distractor: {dR * 4096 * 2 / 2 ** 20:.0f} MiB GEMV, {d_us:.0f} us "
          f"({dR * 4096 * 2 / d_us / 1e3:.1f} GB/s)", flush=True)

    # ---- stock: transformers' experts module over the raw parameters
    import copy

    from transformers import AutoConfig
    from transformers.integrations import moe as tmoe
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    with open(a.config) as f:
        cj = json.load(f)
    cfg = AutoConfig.for_model(cj.pop("model_type"), **cj)
    stock = {}
    for impl in a.stock_impls:
        c = copy.deepcopy(cfg)
        c._experts_implementation = impl
        with torch.device("meta"):
            ex = Qwen3MoeExperts(c)
        ex.gate_up_proj = torch.nn.Parameter(raw2d["gate_up_proj"].view(E, 2 * I, H), requires_grad=False)
        ex.down_proj = torch.nn.Parameter(raw2d["down_proj"].view(E, H, I), requires_grad=False)
        ex.eval()
        stock[impl] = ex
    Wgu = raw2d["gate_up_proj"].view(E, 2 * I, H)
    Wdn = raw2d["down_proj"].view(E, H, I)
    gm_w = Wgu.transpose(-2, -1)
    receipt["grouped_mm_dispatch"] = {
        "F.grouped_mm": hasattr(torch.nn.functional, "grouped_mm"),
        "torch._grouped_mm": hasattr(torch, "_grouped_mm"),
        "capability": list(torch.cuda.get_device_capability(0)),
        "transformers_can_use_grouped_mm": bool(tmoe._can_use_grouped_mm(
            torch.empty((8, H), device=dev, dtype=torch.bfloat16), gm_w,
            torch.zeros(E, device=dev, dtype=torch.int32))),
        "transformers_calls": ("torch.nn.functional.grouped_mm" if hasattr(torch.nn.functional, "grouped_mm")
                               else "torch._grouped_mm")}

    routes, rmeta = load_routes(a.routes)
    receipt["routes"] = {"file": os.path.basename(a.routes), "sha256": _sha256(a.routes), **rmeta}
    timer = Timer(torch, distractor, a.per_pass, a.passes)
    receipt["protocol"] = {"per_pass": a.per_pass, "passes": a.passes, "rounds": a.rounds,
                           "steps_per_arm_mode": a.per_pass * a.passes * a.rounds,
                           "distractor_mb": a.distractor_mb, "lead": "torch.cuda._sleep per pass"}

    # the event pair's own floor: two records around nothing
    nothing = [lambda: None]
    timer.warm(nothing, 0.05)
    ev = timer.run(nothing, "b2b", 5.0)
    receipt["event_floor_us"] = stats(ev["step_us"])
    print(f"event pair around nothing: {receipt['event_floor_us']['median']:.1f} us", flush=True)

    configs = {}
    raw_samples: dict = {}
    for cname in a.configs:
        T, one_stream = CONFIGS[cname]
        idx_all, w_all = routes[f"idx_{cname}"], routes[f"w_{cname}"]
        inp = build_inputs(torch, cname, idx_all, w_all, H, I, dev)
        P, MC = inp["P"], inp["MC"]
        x, h = inp["x"], inp["h"]
        gu_out = torch.empty((P, 2 * I), device=dev, dtype=torch.float32)
        dn_out = torch.empty((P, H), device=dev, dtype=torch.float32)
        print(f"\n=== {cname}: {T} token(s){' of one stream' if one_stream else ''}, {P} pairs, "
              f"union mean {np.mean([len(d['tables']['experts']) for d in inp['steps']]):.1f} experts", flush=True)

        # --- the grouped arms' launch closures per step
        def proj_launch(d, p, proj, structure, dec, out):
            """One projection's launch for one step -> (closure, launches)."""
            if structure == "pairs":
                if proj == "gate_up":
                    if T == 1:
                        return K.rows_x(p, out.view(-1), x, d["gu_rows_p"], None, 0, False, dec)
                    return K.rows_x(p, out.view(-1), x, d["gu_rows_p"], d["pair_token"], 2 * I, True, dec)
                return K.rows_x(p, out.view(-1), h, d["dn_rows_p"], None, H, False, dec)
            if proj == "gate_up":
                return K.rows_mc(p, out, x, d["gu_rows_u"], d["gu_xcol"], d["gu_ocol"], 2 * I, MC, dec)
            return K.rows_mc(p, out, h, d["dn_rows_u"], d["dn_xcol"], d["dn_ocol"], H, MC, dec)

        def grouped_one(d, p_gu, p_dn, structure, dec_dn, go, do):
            l1, n1 = proj_launch(d, p_gu, "gate_up", structure, None, go)
            l2, n2 = proj_launch(d, p_dn, "down", structure, dec_dn, do)

            def fn():
                l1()
                l2()
            return fn, n1 + n2, l1, l2

        def grouped(arm, go=gu_out, do=dn_out):
            fns, gus, dns = [], [], []
            for d in inp["steps"]:
                fn, nl, l1, l2 = grouped_one(d, arm["p"][0], arm["p"][1], arm["structure"], arm["dec"], go, do)
                fns.append(fn)
                gus.append(l1)
                dns.append(l2)
            return fns, nl, gus, dns

        def with_warps(p, structure, w):
            key = "gemv" if structure == "pairs" else "mc"
            return dict(p, rx_launch=dict(p["rx_launch"], **{f"{key}_tiles": 0, f"{key}_warps": int(w)}))

        structures = ["pairs"] + (["union"] if T > 1 else [])
        dec_names = {"sched": int(ro.DECODER_SCHEDULED), "lean": int(lean_dec)}
        arms = {}
        for st in structures:
            for dn_name, dn_dec in dec_names.items():
                arms[f"{prof}_{st}_{dn_name}"] = dict(kind="codec", structure=st, dn=dn_name, dec=dn_dec,
                                                      p=(rt["gate_up_proj"], rt["down_proj"]),
                                                      launch="the table's (to_device_radix)")
            arms[f"twin_{st}@same"] = dict(kind="twin", structure=st, dec=None,
                                           p=(twin[("at_sip", "gate_up_proj")], twin[("at_sip", "down_proj")]),
                                           launch="the codec arm's own (identical launch structure)")
            arms[f"twin_{st}@own"] = dict(kind="twin", structure=st, dec=None,
                                          p=(twin[("own", "gate_up_proj")], twin[("own", "down_proj")]),
                                          launch="radix_schedule.select_twin's (the bench's twin row)")

        # bytes per step: distinct experts (needed) and every launch's rows (issued)
        uniq = [d["tables"]["experts"] for d in inp["steps"]]
        sip_need = np.array([ebytes["gate_up_proj"][u].sum() + ebytes["down_proj"][u].sum() for u in uniq])
        raw_need = np.array([len(u) * (raw_ebytes["gate_up_proj"] + raw_ebytes["down_proj"]) for u in uniq])
        pe = [d["tables"]["pair_expert"] for d in inp["steps"]]
        ge = [d["tables"]["group_expert"] for d in inp["steps"]]
        sip_issued = {"pairs": np.array([ebytes["gate_up_proj"][q].sum() + ebytes["down_proj"][q].sum() for q in pe]),
                      "union": np.array([ebytes["gate_up_proj"][q].sum() + ebytes["down_proj"][q].sum() for q in ge])}
        raw_issued = {"pairs": np.array([len(q) for q in pe]) * (raw_ebytes["gate_up_proj"] + raw_ebytes["down_proj"]),
                      "union": np.array([len(q) for q in ge]) * (raw_ebytes["gate_up_proj"] + raw_ebytes["down_proj"])}
        cres = {"tokens": T, "one_stream": one_stream, "pairs": P, "MC": MC, "profile": prof,
                "union": {"mean": float(np.mean([len(u) for u in uniq])),
                          "p10": float(np.percentile([len(u) for u in uniq], 10)),
                          "p90": float(np.percentile([len(u) for u in uniq], 90))},
                "groups_mean": float(np.mean([len(q) for q in ge])),
                "bytes_needed": {prof: stats(sip_need), "raw": stats(raw_need)},
                "arms": {}, "checks": {}}

        # --- outputs and checks (untimed), step by step: sip == twin@sip
        # bitwise on every step; every arm against an fp32 reference on some
        bufs = {name: (torch.empty((P, 2 * I), device=dev, dtype=torch.float32),
                       torch.empty((P, H), device=dev, dtype=torch.float32)) for name in arms}
        tally = {}
        worst = 0.0
        n_steps = len(inp["steps"])
        ref_every = max(1, n_steps // 8)
        for si, d in enumerate(inp["steps"]):
            for name, arm in arms.items():
                fn, nl, _l1, _l2 = grouped_one(d, arm["p"][0], arm["p"][1], arm["structure"], arm["dec"],
                                               *bufs[name])
                fn()
                arm["launches"] = nl
            if a.selftest and si == 3:
                bufs["twin_pairs@same"][1].view(torch.int32)[min(5, P - 1), 7] ^= 1
            for st in structures:
                for dn_name in dec_names:
                    sg, sd = bufs[f"{prof}_{st}_{dn_name}"]
                    for tw in ("same", "own"):
                        tg, td = bufs[f"twin_{st}@{tw}"]
                        key = (st, dn_name, tw)
                        t = tally.setdefault(key, {"gate_up_equal": True, "down_equal": True,
                                                   "steps_differing": 0, "steps": 0})
                        ge_ = bool(torch.equal(sg, tg))
                        de_ = bool(torch.equal(sd, td))
                        t["gate_up_equal"] &= ge_
                        t["down_equal"] &= de_
                        t["steps_differing"] += int(not (ge_ and de_))
                        t["steps"] += 1
            if T > 1:
                t = tally.setdefault(("union_vs_pairs", "sched", prof), {"gate_up_equal": True, "down_equal": True})
                t["gate_up_equal"] &= bool(torch.equal(bufs[f"{prof}_union_sched"][0], bufs[f"{prof}_pairs_sched"][0]))
                t["down_equal"] &= bool(torch.equal(bufs[f"{prof}_union_sched"][1], bufs[f"{prof}_pairs_sched"][1]))
            t = tally.setdefault(("down_lean_vs_sched", "pairs", prof), {"down_equal": True})
            t["down_equal"] &= bool(torch.equal(bufs[f"{prof}_pairs_lean"][1], bufs[f"{prof}_pairs_sched"][1]))
            if si == 0 and T == 1:
                served = ro.gemv_rows(rt["gate_up_proj"], x[0], d["gu_rows_p"], out_dtype=torch.float32)
                check("served_gemv_rows_B1",
                      bool(torch.equal(served.reshape(-1), bufs[f"{prof}_pairs_sched"][0].reshape(-1))))
            if si % ref_every == 0:
                tb = d["tables"]
                pex = torch.from_numpy(tb["pair_expert"]).long().to(dev)
                ptk = torch.from_numpy(tb["pair_token"]).long().to(dev)
                for c0 in range(0, P, 16):
                    sl = slice(c0, min(P, c0 + 16))
                    ref_gu = torch.einsum("prc,pc->pr", Wgu[pex[sl]].float(), x[ptk[sl]].float())
                    ref_dn = torch.einsum("prc,pc->pr", Wdn[pex[sl]].float(), h[sl].float())
                    for name in arms:
                        for got, ref in ((bufs[name][0][sl], ref_gu), (bufs[name][1][sl], ref_dn)):
                            worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
                    del ref_gu, ref_dn
        for (st, dn_name, tw), t in tally.items():
            if st in ("pairs", "union") and tw == "same":
                check(f"bitwise_{cname}_{st}_{dn_name}", t["gate_up_equal"] and t["down_equal"], t)
            else:
                cres["checks"][f"{st}_{dn_name}_vs_{tw}"] = t
        check(f"reference_{cname}", worst <= 1e-3, {"max_rel_err": worst})
        del bufs
        torch.cuda.empty_cache()

        # --- the warp sweep: each projection alone, whole row per program,
        # distractor mode; the best per (structure, projection, kind) makes
        # the @best arms. Bitwise codec == twin at every swept launch.
        sweep = {}
        if a.sweep_warps:
            stimer = Timer(torch, distractor, a.per_pass, a.sweep_passes)
            sbuf = {"gate_up": (torch.empty((P, 2 * I), device=dev, dtype=torch.float32),
                                torch.empty((P, 2 * I), device=dev, dtype=torch.float32)),
                    "down": (torch.empty((P, H), device=dev, dtype=torch.float32),
                             torch.empty((P, H), device=dev, dtype=torch.float32))}
            for st in structures:
                for proj, param in (("gate_up", "gate_up_proj"), ("down", "down_proj")):
                    kinds = [("twin", None)] + ([(prof, None)] if proj == "gate_up" else
                                                [(f"{prof}_{dn}", dec) for dn, dec in dec_names.items()])
                    so, so2 = sbuf[proj]
                    for kind, dec in kinds:
                        for w in a.sweep_warps:
                            pw = with_warps(twin[("at_sip", param)] if kind == "twin" else rt[param], st, w)
                            fl = [proj_launch(d, pw, proj, st, dec, so)[0] for d in inp["steps"]]
                            same = None
                            if kind != "twin":
                                tw_ = with_warps(twin[("at_sip", param)], st, w)
                                same = True
                                for d in inp["steps"][:16]:
                                    proj_launch(d, pw, proj, st, dec, so)[0]()
                                    proj_launch(d, tw_, proj, st, None, so2)[0]()
                                    same &= bool(torch.equal(so, so2))
                            hu = stimer.warm(fl, 0.1)
                            r = stimer.run(fl, "distractor", hu)
                            sweep[f"{st}/{proj}/{kind}/w{w}"] = {"us": stats(r["step_us"]), "bitwise_twin": same}
                            print(f"  sweep {st} {proj} {kind} w{w}: {np.median(r['step_us']):.1f} us"
                                  f"{'' if same is None else ' bitwise ' + str(same)}", flush=True)
            del sbuf

            def best_w(st, proj, kind):
                cand = {w: sweep[f"{st}/{proj}/{kind}/w{w}"]["us"]["median"] for w in a.sweep_warps}
                return min(cand, key=cand.get)
            cres["sweep_best"] = {}
            for st in structures:
                wg, wd = best_w(st, "gate_up", "twin"), best_w(st, "down", "twin")
                cres["sweep_best"][f"twin_{st}"] = {"gate_up": wg, "down": wd}
                arms[f"twin_{st}@best"] = dict(
                    kind="twin", structure=st, dec=None,
                    p=(with_warps(twin[("at_sip", "gate_up_proj")], st, wg),
                       with_warps(twin[("at_sip", "down_proj")], st, wd)),
                    launch=f"swept best: gate_up w{wg}, down w{wd}, whole row")
                key = "gemv" if st == "pairs" else "mc"
                table_w = (int(rt["gate_up_proj"]["rx_launch"][f"{key}_warps"]),
                           int(rt["down_proj"]["rx_launch"][f"{key}_warps"]))
                for dn_name, dn_dec in dec_names.items():
                    cg, cd = best_w(st, "gate_up", prof), best_w(st, "down", f"{prof}_{dn_name}")
                    # a codec @best arm only where the sweep beat the table row by > 2% on a projection
                    for proj, kind, wt in (("gate_up", prof, table_w[0]), ("down", f"{prof}_{dn_name}", table_w[1])):
                        tbl = sweep.get(f"{st}/{proj}/{kind}/w{wt}")
                        bst = sweep[f"{st}/{proj}/{kind}/w{cg if proj == 'gate_up' else cd}"]
                        if tbl is not None and bst["us"]["median"] > 0.98 * tbl["us"]["median"]:
                            if proj == "gate_up":
                                cg = wt
                            else:
                                cd = wt
                    cres["sweep_best"][f"{prof}_{st}_{dn_name}"] = {"gate_up": cg, "down": cd}
                    if (cg, cd) != table_w:
                        arms[f"{prof}_{st}_{dn_name}@best"] = dict(
                            kind="codec", structure=st, dn=dn_name, dec=dn_dec,
                            p=(with_warps(rt["gate_up_proj"], st, cg), with_warps(rt["down_proj"], st, cd)),
                            launch=f"swept best: gate_up w{cg}, down w{cd}, whole row")
        cres["sweep"] = sweep
        for name, arm in arms.items():
            if "launches" not in arm and arm["kind"] in ("codec", "twin"):
                arm["launches"] = grouped_one(inp["steps"][0], arm["p"][0], arm["p"][1], arm["structure"],
                                              arm["dec"], gu_out, dn_out)[1]

        # --- timed arms
        fns_of, proj_of = {}, {}
        for name, arm in arms.items():
            fns_of[name], _, gus, dns = grouped(arm)
            if a.split_projections:
                proj_of[name] = {"gate_up": gus, "down": dns}
        for impl, ex in stock.items():
            if impl == "batched_mm" and T > a.batched_max_tokens:
                continue
            fl = []
            for d in inp["steps"]:
                def fn(ex=ex, ti=d["topk_idx"], tw=d["topk_w"]):
                    ex(x, ti, tw)
                fl.append(fn)
            fns_of[f"stock_{impl}"] = fl
            arms[f"stock_{impl}"] = dict(kind="stock", structure="transformers", impl=impl)
        fl = []
        for d in inp["steps"]:
            t = d["tables"]
            items = []
            for e in t["experts"]:
                ps = np.nonzero(t["pair_expert"] == e)[0]
                toks = t["pair_token"][ps]
                xs = x[int(toks[0]):int(toks[0]) + 1] if ps.size == 1 else x[torch.from_numpy(toks).long().to(dev)]
                hs = h[int(ps[0]):int(ps[0]) + 1] if ps.size == 1 else h[torch.from_numpy(ps).long().to(dev)]
                items.append((Wgu[int(e)], Wdn[int(e)], xs, hs))

            def fn(items=items):
                F = torch.nn.functional
                for wg, _wd, xs, _hs in items:
                    F.linear(xs, wg)
                for _wg, wd, _xs, hs in items:
                    F.linear(hs, wd)
            fl.append(fn)
        fns_of["linear_loop"] = fl
        arms["linear_loop"] = dict(kind="stock", structure="per expert F.linear")

        # --- the T3-shaped step: the served pairs launches plus what a
        # CompressedExperts forward adds on the device (rows from
        # top_k_index, the SiLU gate, the weighted combine); the router is
        # transformers' and not here
        if T <= 8:
            ar_gu = torch.arange(2 * I, device=dev, dtype=torch.int32)
            ar_dn = torch.arange(H, device=dev, dtype=torch.int32)
            gu_rows_buf = torch.empty((P, 2 * I), device=dev, dtype=torch.int32)
            dn_rows_buf = torch.empty((P, H), device=dev, dtype=torch.int32)
            act = torch.empty((P, I), device=dev, dtype=torch.bfloat16)
            prod = torch.empty((P, I), device=dev, dtype=torch.float32)
            ptok = inp["steps"][0]["pair_token"]  # token-major pairs: p // k for every step
            dserved = int(sip_dec["down_proj"])
            l1, n1 = (K.rows_x(rt["gate_up_proj"], gu_out.view(-1), x, gu_rows_buf.view(-1), None, 0, False)
                      if T == 1 else
                      K.rows_x(rt["gate_up_proj"], gu_out.view(-1), x, gu_rows_buf.view(-1), ptok, 2 * I, True))
            l2, n2 = K.rows_x(rt["down_proj"], dn_out.view(-1), act, dn_rows_buf.view(-1), None, H, False, dserved)
            F = torch.nn.functional
            fl = []
            for d in inp["steps"]:
                def fn(ti=d["topk_idx"], tw=d["topk_w"]):
                    t32 = ti.reshape(-1, 1).to(torch.int32)
                    torch.add(ar_gu, t32, alpha=2 * I, out=gu_rows_buf)
                    torch.add(ar_dn, t32, alpha=H, out=dn_rows_buf)
                    l1()
                    torch.mul(F.silu(gu_out[:, :I]), gu_out[:, I:], out=prod)
                    act.copy_(prod)
                    l2()
                    return (dn_out.view(T, -1, H) * tw.float().unsqueeze(-1)).sum(1).to(torch.bfloat16)
                fl.append(fn)
            fns_of[f"{prof}_fullstep"] = fl
            arms[f"{prof}_fullstep"] = dict(kind="codec", structure="pairs+rows+act+combine",
                                            launch="the table's; served down decoder")
            # sanity: the full step against transformers' grouped_mm forward
            if "grouped_mm" in stock:
                worst = 0.0
                for d, fn in list(zip(inp["steps"], fl))[:8]:
                    ours = fn().float()
                    ref = stock["grouped_mm"](x, d["topk_idx"], d["topk_w"]).float()
                    worst = max(worst, float((ours - ref).abs().max() / ref.abs().max()))
                cres["checks"]["fullstep_vs_grouped_mm_max_rel"] = worst

        # profiles: kernels and syncs per step (also the launch count)
        for name in arms:
            pr = profile_steps(torch, fns_of[name])
            arms[name]["profile"] = pr
            if "launches" not in arms[name]:
                arms[name]["launches"] = pr["kernels_per_step"]
            print(f"  {name}: {pr['kernels_per_step']:.1f} kernels/step, {pr['memcpy_per_step']:.1f} memcpy, "
                  f"syncs {pr['host_sync_ops_per_step']}", flush=True)

        groups = {(name, "step"): fns_of[name] for name in arms}
        for name, pj in proj_of.items():
            for proj, fl in pj.items():
                groups[(name, proj)] = fl
        host_of = {key: timer.warm(fl) for key, fl in groups.items()}
        samples = {key: {"b2b": None, "distractor": None} for key in groups}
        keys = list(groups)
        for rnd in range(a.rounds):
            order = keys[rnd % len(keys):] + keys[:rnd % len(keys)]
            for key in order:
                for mode in ("b2b", "distractor"):
                    r = timer.run(groups[key], mode, host_of[key], start=rnd * a.per_pass * a.passes)
                    acc = samples[key][mode]
                    if acc is None:
                        samples[key][mode] = r
                    else:
                        for k2 in acc:
                            acc[k2].extend(r[k2])
            print(f"  round {rnd + 1}/{a.rounds} done", flush=True)

        for name, arm in arms.items():
            res = {k: v for k, v in arm.items() if k not in ("p",)}
            raw_arm = arm["kind"] != "codec"
            need = (raw_need if raw_arm else sip_need)
            issued = None
            if arm.get("structure") in ("pairs", "union"):
                issued = (raw_issued if raw_arm else sip_issued)[arm["structure"]]
            for mode in ("b2b", "distractor"):
                r = samples[(name, "step")][mode]
                st = np.asarray(r["step_us"])
                # per-sample bytes: the route step each sample timed
                order_idx = np.concatenate([(rnd * a.per_pass * a.passes + np.arange(a.per_pass * a.passes)) % n_steps
                                            for rnd in range(a.rounds)])
                gbs = need[order_idx] / st / 1e3
                res[mode] = {"step_us": stats(st), "host_us": stats(r["host_us"]),
                             "gb_s": stats(gbs), "gb_s_at_median": float(np.median(need) / np.median(st) / 1e3)}
                raw_samples.setdefault(cname, {}).setdefault(name, {})[mode] = {
                    "step_us": [round(v, 2) for v in st.tolist()], "route_step": order_idx.tolist(),
                    "host_us": [round(v, 1) for v in r["host_us"]]}
                if name in proj_of:
                    for proj in ("gate_up", "down"):
                        rp = samples[(name, proj)][mode]
                        res[mode][f"{proj}_us"] = stats(rp["step_us"])
                        res[mode][f"{proj}_host_us"] = stats(rp["host_us"])
                        raw_samples[cname][name][mode][f"{proj}_us"] = [round(v, 2) for v in rp["step_us"]]
            res["bytes_needed"] = stats(need)
            if issued is not None:
                res["bytes_issued"] = stats(issued)
            res["host_enqueue_us_warm"] = host_of[(name, "step")]
            cres["arms"][name] = res

        # empty-launch floor at this configuration's grids
        floor = {}
        dummy = torch.zeros(1, device=dev, dtype=torch.float32)
        for st in structures:
            d0 = inp["steps"][0]
            for proj, rows in (("gate_up", d0["gu_rows_p" if st == "pairs" else "gu_rows_u"]),
                               ("down", d0["dn_rows_p" if st == "pairs" else "dn_rows_u"])):
                Kr = int(rows.numel())
                for w in (1, 8):
                    one = [lambda Kr=Kr, w=w: _empty[(Kr,)](dummy, num_warps=w)]
                    two = [lambda Kr=Kr, w=w: (_empty[(Kr,)](dummy, num_warps=w), _empty[(Kr,)](dummy, num_warps=w))]
                    hu = timer.warm(one, 0.1)
                    r = timer.run(one, "b2b", hu)
                    r2 = timer.run(two, "b2b", 2 * hu)
                    floor[f"{st}_{proj}_K{Kr}_w{w}"] = {"device_us": stats(r["step_us"]), "host_us": stats(r["host_us"]),
                                                        "two_launches_device_us": stats(r2["step_us"])}
        cres["empty_launch"] = floor
        configs[cname] = cres
        receipt["configs"] = configs
        _write_json(a.out, receipt)
        if a.samples_out:
            _write_json(a.samples_out, raw_samples)
        print(summary_lines(cname, cres, walls), flush=True)
        del inp
        torch.cuda.empty_cache()

    # the wall again, after
    walls2 = []
    del dW
    torch.cuda.empty_cache()
    for _ in range(a.wall_reps):
        walls2.append(probe.measure_bandwidth(probe_bytes=a.probe_mb * 2 ** 20, device="cuda")["read_bytes_s"])
    receipt["wall_end"] = {"read_bytes_s": walls2}
    wall = float(np.median(walls + walls2))
    receipt["wall_read_bytes_s"] = wall
    receipt["machine"]["load1_end"] = os.getloadavg()[0]
    receipt["machine"]["sensors_end"] = amd_sensors()
    receipt["machine"]["mem_available_gb_end"] = mem_available_gb()
    gates(receipt, wall, failed, raw_samples)
    receipt["checks"] = checks
    receipt["failed"] = failed
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ", ".join(failed)
    _write_json(a.out, receipt)
    print(f"\nwall {wall / 1e9:.1f} GB/s (median of {len(walls) + len(walls2)} readings)")
    print(f"receipt -> {a.out}")
    print(f"VERDICT: {receipt['verdict']}")
    return 0


def summary_lines(cname: str, cres: dict, walls) -> str:
    wall = float(np.median(walls))
    lines = [f"--- {cname} (synthetic routes): arm, launches, (a) b2b us, (b) distractor us [p10, p90], "
             f"GB/s (b), wall frac (b), host us, (b) gate_up / down us alone"]
    for name, r in cres["arms"].items():
        b, d = r["b2b"]["step_us"], r["distractor"]["step_us"]
        gbs = r["distractor"]["gb_s_at_median"]
        proj = ""
        if "gate_up_us" in r["distractor"]:
            proj = f"  {r['distractor']['gate_up_us']['median']:7.1f} / {r['distractor']['down_us']['median']:7.1f}"
        lines.append(f"  {name:28s} {r.get('launches', 0):6.1f}  {b['median']:9.1f}  {d['median']:9.1f} "
                     f"[{d['p10']:.1f}, {d['p90']:.1f}]  {gbs:6.1f}  {gbs * 1e9 / wall:5.3f}  "
                     f"{r['distractor']['host_us']['median']:7.1f}{proj}")
    return "\n".join(lines)


def gates(receipt: dict, wall: float, failed: list, raw_samples: dict) -> None:
    """Spec section 6 T1's gates, on distractor-mode medians, at B=1 and M=5:
      ratio  the twin's step time / the codec arm's >= GATE_RATIO, for each
             structure and down decoder against each twin -- twin@same (the
             identical launch structure, the brief's twin), twin@own (the
             box's twin row), twin@best (each projection at its swept best
             warps: the strictest raw control)
      wall   the twin's GB/s >= GATE_WALL of the wall. Over the bytes its
             launches issue (a pairs step re-reads an expert two tokens
             share, so over the distinct experts' bytes it is lower by the
             structure, not by the kernel); both are reported
    The verdict takes the served structure (pairs, the served down decoder)
    against every twin; the rest are reported. `paired` is the median of
    per-step ratios over the same route steps."""
    out = {}
    prof = receipt["records"]["gate_up_proj"]["profile"]
    served_dn = "sched" if receipt.get("decoders_served", {}).get("down_proj") == 2 else "lean"
    for cname in ("B1", "M5"):
        c = receipt["configs"].get(cname)
        if c is None:
            continue
        arms = c["arms"]
        rs = raw_samples[cname]
        for st in ("pairs", "union"):
            for dn in ("sched", "lean"):
                for best in ("", "@best"):
                    cname_arm = f"{prof}_{st}_{dn}{best}"
                    sip = arms.get(cname_arm)
                    if sip is None:
                        continue
                    for tw in ("same", "own", "best"):
                        t = arms.get(f"twin_{st}@{tw}")
                        if t is None:
                            continue
                        ratio = t["distractor"]["step_us"]["median"] / sip["distractor"]["step_us"]["median"]
                        paired = float(np.median(np.asarray(rs[f"twin_{st}@{tw}"]["distractor"]["step_us"])
                                                 / np.asarray(rs[cname_arm]["distractor"]["step_us"])))
                        b2b = t["b2b"]["step_us"]["median"] / sip["b2b"]["step_us"]["median"]
                        out[f"ratio_{cname}_{cname_arm}_vs_twin@{tw}"] = {
                            "ratio": ratio, "paired_median": paired, "ratio_b2b": b2b,
                            "pass": ratio >= GATE_RATIO,
                            "in_verdict": st == "pairs" and dn == served_dn and not best}
            for tw in ("same", "own", "best"):
                t = arms.get(f"twin_{st}@{tw}")
                if t is None:
                    continue
                us = t["distractor"]["step_us"]["median"]
                need = t["distractor"]["gb_s_at_median"]
                issued = t["bytes_issued"]["median"] / us / 1e3
                out[f"wall_{cname}_twin_{st}@{tw}"] = {
                    "gb_s_issued": issued, "fraction_issued": issued * 1e9 / wall,
                    "gb_s_needed": need, "fraction_needed": need * 1e9 / wall,
                    "pass": issued * 1e9 / wall >= GATE_WALL, "in_verdict": st == "pairs"}
    for name, g in out.items():
        if g["in_verdict"] and not g["pass"]:
            failed.append("gate_" + name)
    receipt["gates"] = out
    receipt["gate_rule"] = {"ratio": GATE_RATIO, "wall": GATE_WALL, "mode": "distractor",
                            "served_down_decoder": served_dn, "doc": gates.__doc__}


def cmd_kv(a) -> int:
    """Decision 9 (min-dim 512): the layer's attention k_proj and v_proj
    ([512, 2048] each) at M=1, sip against the raw paths. Today they fail
    the codec's min-dim rule and ride raw through swap.NarrowLinear's
    kernel (radix_ops.gemv_narrow, BLOCK 512 at 4 warps). One step is k
    then v against one x, the same protocol as `run`; one layer's 4 MB sit
    in the last-level cache back to back, so the distractor mode is the
    model's."""
    avail = mem_available_gb()
    if avail < 40.0:
        print(f"MemAvailable {avail:.1f} GB < 40 GB: refusing to run")
        print("VERDICT: FAIL: memory")
        return 1
    import torch

    torch.set_grad_enabled(False)
    import drinkme
    from drinkme import probe
    from drinkme.codec import pack, radix_ops as ro, swap
    from drinkme.codec.radix_schedule import select_twin
    from safetensors import safe_open

    print(f"drinkme {drinkme.__file__}", flush=True)
    dev = torch.device("cuda")
    receipt = {"what": "moe_expert_microbench kv (decision 9: min-dim 512)", "git_head": _git_head(),
               "git_dirty_bench_src": _git_dirty(),
               "drinkme_from_this_tree": os.path.abspath(drinkme.__file__).startswith(os.path.join(ROOT, "src")),
               "argv": _argv(), "machine": {"device": torch.cuda.get_device_name(0),
                                            "sensors_start": amd_sensors(), "load1_start": os.getloadavg()[0]}}
    walls = [probe.measure_bandwidth(probe_bytes=a.probe_mb * 2 ** 20, device="cuda")["read_bytes_s"]
             for _ in range(a.wall_reps)]
    rt, raw, tw_same, tw_own, info = {}, {}, {}, {}, {}
    with safe_open(a.shard, framework="pt") as sf:
        for proj in ("k_proj", "v_proj"):
            name = f"model.layers.{a.layer}.self_attn.{proj}.weight"
            w = sf.get_tensor(name)
            p = pack._pack_one(w, "sip", name=name)
            info[proj] = {"shape": list(w.shape), "codec": p["codec"], "bpw": float(p["bpw"]),
                          "ratio": float(p["bpw"]) / 16}
            rt[proj] = swap.to_device_radix(p, "cuda")
            info[proj]["launch"] = rt[proj]["rx_launch"]
            info[proj]["bytes_sip"] = int(ro.read_bytes(rt[proj]))
            info[proj]["bytes_raw"] = int(w.numel() * 2)
            raw[proj] = w.to(dev)
            base = {"weight": raw[proj], "R": rt[proj]["R"], "C": rt[proj]["C"], "widths": rt[proj]["widths"],
                    "block_size": rt[proj]["block_size"], "codec": swap.TWIN, "layout": 0}
            tw_same[proj] = dict(base, rx_launch=rt[proj]["rx_launch"])
            tw_own[proj] = dict(base, rx_launch=select_twin(int(base["R"]), int(base["C"]), 1024, (3, 8)).as_dict())
            info[proj]["twin_launch_own"] = tw_own[proj]["rx_launch"]
    receipt["tensors"] = info
    x = (torch.randn((1, 2048), generator=torch.Generator().manual_seed(3)) * 0.5).to(torch.bfloat16).to(dev)
    dR = a.distractor_mb * 2 ** 20 // (4096 * 2)
    dP = {"weight": torch.randn((dR, 4096), device=dev, dtype=torch.bfloat16), "R": dR, "C": 4096,
          "widths": (3, 8), "block_size": 1024, "codec": swap.TWIN, "layout": 0,
          "rx_launch": select_twin(dR, 4096, 1024, (3, 8)).as_dict()}
    dX = torch.randn((4096,), device=dev, dtype=torch.bfloat16)

    def distractor():
        ro.gemv_fused(dP, dX, None, torch.float32)

    def warps(p, w):
        return dict(p, rx_launch=dict(p["rx_launch"], gemv_tiles=0, gemv_warps=int(w)))
    arms = {"sip": lambda: [ro.gemv_fused(rt[q], x, None, torch.float32) for q in ("k_proj", "v_proj")],
            "twin@same": lambda: [ro.gemv_fused(tw_same[q], x, None, torch.float32) for q in ("k_proj", "v_proj")],
            "twin@own": lambda: [ro.gemv_fused(tw_own[q], x, None, torch.float32) for q in ("k_proj", "v_proj")],
            "narrow (today)": lambda: [ro.gemv_narrow(raw[q], x, None, swap.NarrowLinear.BLOCK,
                                                      swap.NarrowLinear.NUM_WARPS) for q in ("k_proj", "v_proj")],
            "F.linear": lambda: [torch.nn.functional.linear(x, raw[q]) for q in ("k_proj", "v_proj")]}
    for w in a.sweep_warps:
        arms[f"sip@w{w}"] = (lambda w=w: [ro.gemv_fused(warps(rt[q], w), x, None, torch.float32)
                                          for q in ("k_proj", "v_proj")])
        arms[f"twin@w{w}"] = (lambda w=w: [ro.gemv_fused(warps(tw_same[q], w), x, None, torch.float32)
                                           for q in ("k_proj", "v_proj")])
    same = all(torch.equal(sv, tv) for sv, tv in zip(arms["sip"](), arms["twin@same"]()))
    receipt["bitwise_sip_twin_same"] = bool(same)
    timer = Timer(torch, distractor, a.per_pass, a.passes)
    res = {}
    for name, fn in arms.items():
        hu = timer.warm([fn], 0.2)
        r = {mode: timer.run([fn], mode, hu) for mode in ("b2b", "distractor")}
        need = sum(info[q]["bytes_sip" if name.startswith("sip") else "bytes_raw"] for q in info)
        res[name] = {mode: {"step_us": stats(r[mode]["step_us"]), "host_us": stats(r[mode]["host_us"]),
                            "gb_s_at_median": need / np.median(r[mode]["step_us"]) / 1e3} for mode in r}
        res[name]["bytes"] = need
        print(f"  {name:16s} b2b {res[name]['b2b']['step_us']['median']:7.1f} us   distractor "
              f"{res[name]['distractor']['step_us']['median']:7.1f} us  ({res[name]['distractor']['gb_s_at_median']:.1f}"
              f" GB/s)  host {res[name]['distractor']['host_us']['median']:.1f} us", flush=True)
    receipt["arms"] = res
    walls += [probe.measure_bandwidth(probe_bytes=a.probe_mb * 2 ** 20, device="cuda")["read_bytes_s"]
              for _ in range(a.wall_reps)]
    receipt["wall_read_bytes_s"] = float(np.median(walls))
    receipt["machine"]["sensors_end"] = amd_sensors()
    today = res["narrow (today)"]["distractor"]["step_us"]["median"]
    best_sip = min(v["distractor"]["step_us"]["median"] for k, v in res.items() if k.startswith("sip"))
    receipt["verdict_line"] = (f"k+v at M=1: sip {res['sip']['distractor']['step_us']['median']:.1f} us "
                               f"(best warps {best_sip:.1f}) vs today's narrow GEMV {today:.1f} us per layer")
    receipt["verdict"] = "PASS" if same else "FAIL: bitwise_sip_twin_same"
    _write_json(a.out, receipt)
    print(receipt["verdict_line"])
    print(f"receipt -> {a.out}")
    print(f"VERDICT: {receipt['verdict']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("routes")
    r.add_argument("--coverage", required=True)
    r.add_argument("--layer", type=int, default=24)
    r.add_argument("--experts", type=int, default=E_DEFAULT)
    r.add_argument("--top-k", type=int, default=K_DEFAULT)
    r.add_argument("--draws", type=int, default=1500)
    r.add_argument("--seed", type=int, default=217)
    r.add_argument("--family", default="best", choices=("best", *FAMILY_RANGE))
    r.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--shard", required=True)
    b.add_argument("--layer", type=int, default=24)
    b.add_argument("--experts", type=int, default=E_DEFAULT)
    b.add_argument("--hidden", type=int, default=H_DEFAULT)
    b.add_argument("--intermediate", type=int, default=I_DEFAULT)
    b.add_argument("--profile", default="sip")
    b.add_argument("--out", required=True)
    u = sub.add_parser("run")
    u.add_argument("--shard", required=True)
    u.add_argument("--records", required=True, help="the `build` output directory")
    u.add_argument("--routes", required=True)
    u.add_argument("--config", required=True, help="the checkpoint's config.json")
    u.add_argument("--out", required=True)
    u.add_argument("--samples-out", default=None, help="every timed sample, JSON (optional)")
    u.add_argument("--layer", type=int, default=24)
    u.add_argument("--experts", type=int, default=E_DEFAULT)
    u.add_argument("--hidden", type=int, default=H_DEFAULT)
    u.add_argument("--intermediate", type=int, default=I_DEFAULT)
    u.add_argument("--configs", type=lambda v: v.split(","), default=["B1", "M5"])
    u.add_argument("--per-pass", type=int, default=32)
    u.add_argument("--passes", type=int, default=8)
    u.add_argument("--rounds", type=int, default=2)
    u.add_argument("--distractor-mb", type=int, default=512)
    u.add_argument("--probe-mb", type=int, default=2048)
    u.add_argument("--wall-reps", type=int, default=3)
    u.add_argument("--stock-impls", type=lambda v: v.split(","), default=["grouped_mm", "batched_mm", "eager"])
    u.add_argument("--batched-max-tokens", type=int, default=8,
                   help="batched_mm gathers every pair's weights: skip it above this many tokens")
    u.add_argument("--selftest", action="store_true")
    u.add_argument("--sweep-warps", type=lambda v: [int(w) for w in v.split(",")] if v else [], default=[1, 2, 4, 8],
                   help="warps per program to sweep each projection at ('' to skip)")
    u.add_argument("--sweep-passes", type=int, default=4)
    u.add_argument("--no-split-projections", dest="split_projections", action="store_false",
                   help="skip timing gate_up and down as their own launch groups")
    k = sub.add_parser("kv")
    k.add_argument("--shard", required=True)
    k.add_argument("--layer", type=int, default=24)
    k.add_argument("--out", required=True)
    k.add_argument("--per-pass", type=int, default=32)
    k.add_argument("--passes", type=int, default=8)
    k.add_argument("--distractor-mb", type=int, default=512)
    k.add_argument("--probe-mb", type=int, default=2048)
    k.add_argument("--wall-reps", type=int, default=2)
    k.add_argument("--sweep-warps", type=lambda v: [int(w) for w in v.split(",")] if v else [], default=[2, 4, 8])
    a = ap.parse_args()
    if a.cmd == "kv":
        try:
            return cmd_kv(a)
        except BaseException:
            traceback.print_exc()
            print("VERDICT: FAIL: exception")
            return 1
    if a.cmd == "run":
        try:
            return cmd_run(a)
        except BaseException:
            traceback.print_exc()
            print("VERDICT: FAIL: exception")
            return 1
    if a.cmd == "routes":
        return cmd_routes(a)
    if a.cmd == "build":
        return cmd_build(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
