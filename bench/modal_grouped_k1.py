"""K1's CUDA gate: the grouped experts route (codec/swap_experts.py,
THE GROUPED ROUTE) on one rented NVIDIA A100 80GB, so that GROUPED_TARGETS
can be judged beyond gfx1151. The model is Qwen3-30B-A3B-Instruct-2507, the
gated qwen3_moe family (Apache-2.0, ungated on the hub).

One app, `drinkme-engineering-moe-k1-cuda`, deployed once. Each plan is a
spawned call collected by its id, so a run outlives the local client (a run
started by `modal run` dies with its client):

    ~/.local/bin/modal deploy bench/modal_grouped_k1.py
    PY=~/.local/share/uv/tools/modal/bin/python     # the modal tool's interpreter
    $PY bench/modal_grouped_k1.py spawn --plan pack --name prep --cpu
    $PY bench/modal_grouped_k1.py spawn --plan identity,bitpin,selftest --name gates
    $PY bench/modal_grouped_k1.py peek --name gates            # the log so far, off the volume
    $PY bench/modal_grouped_k1.py collect --name gates --wait 540
    ~/.local/bin/modal app stop --yes drinkme-engineering-moe-k1-cuda

The card is gpu="A100-80GB", exactly the 80 GB part (Modal's bare "A100"
may be either size; the 80 GB part is SXM4 or PCIe silicon, which
nvidia-smi names). Modal refuses nonpreemptible=True on a GPU function
("Non-preemptible is not supported for GPU workloads", modal 1.5.5,
2026-10-27), so the GPU calls run preemptible at the list rate; the CPU
function runs nonpreemptible. A preempted call restarts its plan: the
agreement steps resume from the volume, and every step's receipts are
committed when it ends. One container per call (single_use_containers, so
no idle window is billed), at most one container per function. The card has 80 GB because the gate's stock BF16 tree is
~61 GB.

The image is the tree's cuda lane resolved from uv.lock at image build, as
in bench/modal_radix.py: debian slim, g++ for the radix native encoder,
and `uv sync --frozen --no-default-groups --group cuda` into /opt/venv. That
is a disposable image build and must never be copied to a development box
(AGENTS.md). The source is `git archive HEAD` of ARCHIVE_PATHS, cut where
the app is deployed, so only committed code runs. The archive carries its
commit in ARCHIVE_COMMIT. It is extracted to /root/drinkme in the
container and put first on PYTHONPATH, and each call prints drinkme.__file__.

One volume, `drinkme-moe-k1-cuda`, at /vol:

  hf/                  HF_HOME: the snapshot at the menu's revision
                       (src/drinkme/suggest.py), downloaded inside Modal by
                       the pack step
  packs/<model>-sip    the sip pack `drinkme pack` cuts from it
  agreement-<tag>-<model>/  bench/moe_agreement.py's --work (references,
                       floors, arms; resumable, so a restart continues);
                       <tag> is AGREEMENT_TAG (the 10-27 run's agreement/
                       and 11-01's agreement-<model>/ are 5.19.0's)
  out/<name>/          each call's receipts and log.txt, committed after
                       every step and every COMMIT_EVERY_S, so `peek` reads
                       a running call's log

Plans (comma-separated, run in order in one container):

  pack      CPU (--cpu): `drinkme pack --model <model> --sip` onto the
            volume (skipped when its meta.json is there), then du
  identity  nvidia-smi, torch / triton / CUDA / transformers, drinkme's
            file, the device's name and capability, GROUPED_TARGETS and
            what grouped_wanted says unset, probe.measure_bandwidth, the
            host CPU and memory
  bitpin    bench/radix_twin_bitpin.py --only experts --no-real --profiles
            sip under DRINKME_EXPERTS_GROUPED=1
  selftest  the same over --only grouped with --selftest: must print FAIL
  prefill   bench/moe_grouped_prefill_ab.py, T = PREFILL_TOKENS, route on
            vs off
  switch    bench/moe_grouped_switch.py at SWITCH_TOKENS: the grouped /
            transient crossover on this card
  decode    the bench's compressed decode (arms.timed_decode on bench.PROMPT,
            the step arms.decode_step picks) with the route off and on,
            alternating (DECODE_PY)
  ref       moe_agreement stock --configs twin: the reference and floor B
  eager     moe_agreement stock --configs eager: floor A
  twin      moe_agreement stock --configs twin-served --suffix=-grouped,
            route on: the twin the grouped arm must equal bitwise
  grouped   moe_agreement arm --name grouped, route on
  off       moe_agreement arm --name compressed under
            DRINKME_EXPERTS_GROUPED=0: the route off, the per-pair and
            transient routes
  proposed  moe_agreement arm --name proposed with no knob: the archive's
            own default on this card (the proposed sm80 entry and switch,
            codec/swap_experts.py GROUPED_TARGETS)
  ptwin     moe_agreement stock --configs twin-served --suffix=-proposed,
            no knob: the twin the proposed arm must equal bitwise
  report    moe_agreement report over every config present (CPU or GPU)
  route     bench/moe_grouped_route.py on one layer (the middle) at the
            routes bench/moe_prefill_scope.py recorded on gfx1151 (put on
            the volume at scope/qwen-scope), chunks of 64 at 1, 2 and 4 warps
            against the per-pair and transient routes

cuda-l40s (2026-11-01) adds THE SECOND CARD, an L40S (`spawn --card l40s`:
l40s_run, l40s_llama_run), and plans for one model on both cards:

  bench-nospec   `drinkme bench --no-spec`: decode and prefill of every arm
                 that fits, without the speculation pass
  bench-sm80     the same under SM80_MOE_KNOBS (sm80's qwen3_moe defaults)
  anatomy-sm80   bench/decode_launches.py's census, compressed and twin,
                 under SM80_MOE_KNOBS (anatomy-sm80-compressed: compressed
                 only, for a model whose twin does not fit the card)
  llama          converts and times any model in LLAMA_MODELS

cuda-families (2026-11-02) adds, for the Qwen3.5 MoE and nemotron_h rows:

  graph-gate-decode  the graph gate at the decode step only (M = 1, serve
                     speculation off), both arms, and their compare: a
                     Mamba2 tree never speculates (serving/mtp.py), so its
                     verify widths are never replayed
  ladder-compressed  the ladder over the compressed arm, one round: the
                     eager unfused decode up to the graph-fused one
  parity-cuda-verify the agreement arm through the verify's trunk forward,
                     6 rows a step (--verify-rows 6), at the archive's
                     defaults, and its report
  bench-sm80-hybrid  `drinkme bench --no-spec` under SM80_HYBRID_KNOBS
                     (sm80's hybrid-MoE defaults), for the L40S

qwen4-cuda (2026-12-20, 1.3.0 on transformers 5.26) adds a second volume,
`drinkme-qwen4-cuda` at /vol_q4, mounted beside /vol on every function, so
one deployment serves the cached MoE packs and Qwen4-35B-A3B (whose 113 GB
snapshot and 92 GB pack would push /vol past Modal's 1 TiB free tier), and
these plans:

  suite      the GPU lane of the test suite (docs/testing.md#the-gpu-lane)
             with DRINKME_REQUIRE_TOKS=1, its junit under out/<name>/
  q4-pack    CPU: Qwen4-35B-A3B at QWEN4's revision (off the menu, so
             pack_model, not `drinkme pack --model`) onto /vol_q4, then du
  q4-verify  CPU: `drinkme verify --upstream` over that pack, and the
             licence retained in it
  q4-serve   bench/qwen4_cuda_serve.py: the pack served with
             DRINKME_NGRAM_TABLE unset (the mapped table, the Linux
             default), the dialect smoke, decode and prefill rates, and
             the bench's greedy ids
  q4-tok     tests/test_qwen4_chat.py, test_tokenizer_engine.py and
             test_serving_qwen4_dialect.py with the real Qwen4 snapshot in
             HF_HOME (their real-tokenizer tests skip without it)
  q4-ngram   bench/qwen4_ngram_table.py: the mapped table's cold and warm
             lookups read off the volume
  q4-local   one container: the pack served off the volume and off a copy
             on the container's disk (spec off; and auto off the copy),
             and the table's lookups timed on both files

Every agreement work dir is AGREEMENT_TAG'd by the transformers the lock
carries: the dirs the 10-27 and 11-01 runs left on /vol hold 5.19.0
references, and moe_agreement resumes any prompt whose file is there.

The agreement steps pass --min-available-gb 8. The 80 GB default guards
unified memory, where the model shares host RAM; on this card the model
sits in VRAM, and the container's own memory is smaller than 80 GB.

THE VOLUME PROBE. A GPU call whose plans read the model off the volume first
times the volume on its host: a sequential read of up to PROBE_BYTES of the
pack, and an mmap walk (one byte a page) of up to PROBE_BYTES of a snapshot
shard, the way safetensors' get_tensor reads it. Below PROBE_MIN_BYTES_S
(sequential, mmap) the call runs no step but identity and says so; spawn it
again. One host
(2026-10-27, an A100-SXM4-80GB) read the pack at ~73 MB/s and spent 25
minutes paging the raw remainder out of the snapshot, a load another host
did in 69 s.

Verdicts come from the printed lines and the receipts, never from exit
codes.
"""

import argparse
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

import modal

APP_NAME = os.environ.get("K1_APP", "drinkme-engineering-moe-k1-cuda")  # the sweep deploys its own
VOL_NAME = "drinkme-moe-k1-cuda"
# qwen4-cuda's volume (module docstring), a fixed name like VOL_NAME: the
# container imports this module without the client's environment, so a
# name read from it there would bind another volume than the deploy did
VOL_Q4_NAME = "drinkme-qwen4-cuda"
GPU = "A100-80GB"
MODEL = "Qwen3-30B-A3B-Instruct-2507"  # the menu name: suggest.py pins its revision
app = modal.App(APP_NAME)
# THE OUTSIDE RULER (moe-cuda-perf): llama.cpp's own CUDA image, upstream and
# pinned, converting the menu's BF16 snapshot already on the volume (the K1
# model at the menu's revision, src/drinkme/suggest.py; drinkme is not in
# that image, so the two are copied here and tests/test_modal_moe_plan.py
# holds them to the menu) and timing it with the flags of the ROCm ruler
# (-ngl 99, flash attention on, pp512, tg64 and tg256, five reps)
LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-b10991"
# menu name -> (repo, revision) of each model the llama plan converts
# (cuda-l40s, 11-01: Marco-Nano-Instruct, the qwen3_moe row whose stock arm
# fits a 48 GB card)
LLAMA_MODELS = {
    "Qwen3-30B-A3B-Instruct-2507": ("Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"),
    "Marco-Nano-Instruct": ("ATH-MaaS/Marco-Nano-Instruct", "4ff10d07e506d5d492a70b1d3be1a4e2ee6a1823"),
    # cuda-families (11-02): the Qwen3.5 MoE and nemotron_h rows, which
    # llama.cpp converts as Qwen3_5MoeForConditionalGeneration (its text
    # model) and NemotronHForCausalLM
    "Qwen3.6-35B-A3B": ("Qwen/Qwen3.6-35B-A3B", "995ad96eacd98c81ed38be0c5b274b04031597b0"),
    "Ornith-1.5-35B-A3B": ("ornith-ai/Ornith-1.5-35B-A3B", "10fbf86fed7ecee4a061f8b499a618f46001cac1"),
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                                              "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"),
}
LLAMA_BENCH_FLAGS = "-ngl 99 -fa on -p 512 -n 64,256 -r 5"
# THE SECOND CARD (cuda-l40s, 11-01): Modal's "L40S" (Ada, sm89, 48 GB
# GDDR6 at 864 GB/s, 91.6 FP32 TFLOPS per nvidia.com/en-us/data-center/l40s,
# read 11-01), the functions l40s_run and l40s_llama_run. sm89 is on none of
# the MoE target tables, so a plan that should run what sm80 runs by default
# sets SM80_MOE_KNOBS
L40S = "L40S"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
# where the local side keeps the archive and the collected receipts
SCRATCH = os.path.expanduser(os.environ.get("K1_SCRATCH", "~/tmp/moe-k1-cuda"))
VENV = "/opt/venv"
LOCK_DIR = "/opt/drinkme-lock"
PY = f"{VENV}/bin/python"
REMOTE_TAR = "/root/drinkme-src.tar"
REMOTE_REPO = "/root/drinkme"
VOL = "/vol"
HF_HOME = f"{VOL}/hf"
PACK = f"{VOL}/packs/{MODEL}-sip"
# the transformers uv.lock pins, as a tag on every agreement work dir
# (module docstring); tests/test_modal_moe_plan.py holds it to uv.lock
AGREEMENT_TAG = "tf526"
VOL_Q4 = "/vol_q4"
HF_HOME_Q4 = f"{VOL_Q4}/hf"
# Qwen4-35B-A3B is served by repo name, not from the menu (CHANGELOG 1.3.0);
# the revision is the one its Strix Halo gate and pack were made at
QWEN4_NAME = "Qwen4-35B-A3B"
QWEN4 = ("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920")
PACK_Q4 = f"{VOL_Q4}/packs/{QWEN4_NAME}-sip"


def paths(model: str) -> tuple[str, str]:
    """(pack dir, agreement work dir) of a model on the volumes. The K1
    model keeps the pack the 10-27 run wrote; every work dir is
    AGREEMENT_TAG'd, so no reference of another transformers is resumed."""
    if model == QWEN4_NAME:
        return PACK_Q4, f"{VOL_Q4}/agreement-{AGREEMENT_TAG}-{model}"
    pack = PACK if model == MODEL else f"{VOL}/packs/{model}-sip"
    return pack, f"{VOL}/agreement-{AGREEMENT_TAG}-{model}"


def hf_home(model: str) -> str:
    """The HF_HOME holding `model`'s snapshot: Qwen4's is on its own volume."""
    return HF_HOME_Q4 if model == QWEN4_NAME else HF_HOME
def gulp_pack(model: str) -> str:
    """The gulp pack of a menu model on the volume (moe-cuda-perf's graph
    gate on the second public profile, serving/cudagraph_fit.GATED_PROFILES)."""
    return f"{VOL}/packs/{model}-gulp"


def llama_gguf(model: str) -> str:
    """The BF16 GGUF the llama plan converts `model`'s snapshot to."""
    return f"{VOL}/gguf/{model}-BF16.gguf"


OUT = f"{VOL}/out"
TIMEOUT = 3600            # every function's; the cost ceiling of one call
DEADLINE_MARGIN_S = 150   # a step is killed this long before the timeout, so receipts return
COMMIT_EVERY_S = 240
# docs, tests and site: the suite plan runs tests/, which reads files under
# site/ and docs/ (and the gates cut prompts from docs/*.md)
ARCHIVE_PATHS = ("src", "bench", "pyproject.toml", "uv.lock", "README.md", "LICENSE", "lexicons", "docs", "tests",
                 "site")
GROUPED_ENV = "DRINKME_EXPERTS_GROUPED"  # codec/swap_experts.GROUPED_ENV
ON = {GROUPED_ENV: "1"}
FUSED_ON = {f"DRINKME_FUSED_{n}": "1" for n in ("NORM", "ATTN", "MOE", "DELTANET", "MAMBA")}  # serving/fusion.FUSIONS
# sm80's qwen3_moe serving defaults spelled as knobs: the norm, attn and moe
# fusions (serving/fusion.DEFAULTS, TARGET_FAMILIES), the stock arm's
# experts on the row-group GEMV (codec/swap.STOCK_EXPERTS), the grouped route
# with sm80's switch (codec/swap_experts.GROUPED_TARGETS,
# GROUPED_TARGET_PREFILL_MIN). On another card they run the routes an A100
# runs by default; on sm80 they change no route at the token counts the
# bench times (decode, the 9-token prompt, the 512-token prefill), though
# the switch knob also moves the stock experts' transient switch from 128 to
# 200 tokens. tests/test_modal_moe_plan.py holds them to those tables
SM80_MOE_KNOBS = {"DRINKME_FUSED_NORM": "1", "DRINKME_FUSED_ATTN": "1", "DRINKME_FUSED_MOE": "1",
                  "DRINKME_STOCK_EXPERTS": "gemv", GROUPED_ENV: "1", "DRINKME_EXPERTS_PREFILL_MIN": "200"}
# the allocator for the agreement's stock-tree steps (cuda-families, 11-02):
# a 71.9 GB Qwen3.5 MoE tree on the 80 GB card ran out of memory when
# moe_agreement's StockTree laid each layer's experts out as one [E+1, R, C]
# buffer per parameter (the shared expert's slot), 65.4 GiB allocated and
# 12.6 GiB reserved but unallocated: each torch.cat's buffer is a little
# larger than the [E, R, C] block it frees. Expandable segments map pages to
# a growing segment instead of keeping fixed-size blocks; the arithmetic is
# the same
STOCK_TREE_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
# sm80's defaults for the hybrid MoE families (cuda-families: the Qwen3.5
# MoE and nemotron_h) spelled as knobs, for another card: every fusion (a
# tree binds the ones it has) and the stock experts on the row-group GEMV.
# Not the grouped route, which sm80 runs for qwen3_moe only.
# tests/test_modal_moe_plan.py holds them to those tables
SM80_HYBRID_KNOBS = {"DRINKME_FUSED_NORM": "1", "DRINKME_FUSED_ATTN": "1", "DRINKME_FUSED_MOE": "1",
                     "DRINKME_FUSED_DELTANET": "1", "DRINKME_FUSED_MAMBA": "1", "DRINKME_STOCK_EXPERTS": "gemv"}
PROBE_BYTES = 1 << 30
PROBE_MIN_BYTES_S = {"sequential_bytes_s": 150e6, "mmap_bytes_s": 300e6}
# the plans that read the model off the volume (the probe's)
VOLUME_PLANS = {"prefill", "switch", "decode", "ref", "eager", "twin", "grouped", "off", "proposed", "ptwin",
                "route", "bench", "ladder", "graph-gate", "parity-cuda", "gate-gulp", "llama", "rows", "anatomy", "graph-long",
                "bench-nospec", "bench-sm80", "anatomy-sm80", "anatomy-sm80-compressed",
                "graph-gate-decode", "ladder-compressed", "parity-cuda-verify", "bench-sm80-hybrid",
                "q4-serve", "q4-ngram", "q4-local"}
PREFILL_TOKENS = "32,64,128,256,512,1024,2048"
SWITCH_TOKENS = "16,32,64,128,256,512,768,1024,1536,2048,3072,4096"


def _archive() -> str:
    """`git archive HEAD` of ARCHIVE_PATHS under SCRATCH, named by the
    commit, with the commit in ARCHIVE_COMMIT. Runs where the app is
    deployed, never in the container (which has no .git)."""
    sha = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    os.makedirs(SCRATCH, exist_ok=True)
    path = os.path.join(SCRATCH, f"drinkme-src-{sha[:12]}.tar")
    subprocess.run(["git", "-C", REPO, "archive", "--format=tar", f"--add-virtual-file=ARCHIVE_COMMIT:{sha}\n",
                    "-o", path, "HEAD", *ARCHIVE_PATHS], check=True)
    return path


LOCAL_TAR = _archive() if modal.is_local() else REMOTE_TAR

def _drinkme_lane(base):
    """`base` with the tree's cuda lane in /opt/venv and the archive: the
    image every drinkme plan runs in (module docstring)."""
    return (
        base
        .apt_install("git", "curl", "g++")
        .run_commands("curl -LsSf https://astral.sh/uv/install.sh | sh")
        .env({"UV_PROJECT_ENVIRONMENT": VENV})
        .add_local_file(f"{REPO}/pyproject.toml", f"{LOCK_DIR}/pyproject.toml", copy=True)
        .add_local_file(f"{REPO}/uv.lock", f"{LOCK_DIR}/uv.lock", copy=True)
        .add_local_file(f"{REPO}/README.md", f"{LOCK_DIR}/README.md", copy=True)
        .add_local_file(f"{REPO}/LICENSE", f"{LOCK_DIR}/LICENSE", copy=True)
        # the wheel force-includes the lexicon (pyproject [tool.hatch...force-include])
        .add_local_file(f"{REPO}/lexicons/wtf.petrichor.drinkme.measurement.json",
                        f"{LOCK_DIR}/lexicons/wtf.petrichor.drinkme.measurement.json", copy=True)
        # pyproject's license-files name the vendored Qwen4 encoder's licence
        # and notice: hatchling refuses to build the project without them
        .add_local_file(f"{REPO}/src/drinkme/serving/vendor/qwen4/LICENSE",
                        f"{LOCK_DIR}/src/drinkme/serving/vendor/qwen4/LICENSE", copy=True)
        .add_local_file(f"{REPO}/src/drinkme/serving/vendor/qwen4/NOTICE",
                        f"{LOCK_DIR}/src/drinkme/serving/vendor/qwen4/NOTICE", copy=True)
        .run_commands(
            f"mkdir -p {LOCK_DIR}/src/drinkme && touch {LOCK_DIR}/src/drinkme/__init__.py",
            # THE BARE `uv sync` OF A DISPOSABLE IMAGE BUILD (module docstring);
            # the dev extra is pytest and jsonschema, for the suite plan
            f"cd {LOCK_DIR} && /root/.local/bin/uv sync --frozen --no-default-groups --group cuda --extra dev",
            f"{VENV}/bin/python -c 'import torch, triton, transformers, toks; "
            f"print(torch.__version__, torch.version.cuda, triton.__version__, transformers.__version__, "
            f"\"toks\", toks.__version__)'",
        )
        .add_local_file(LOCAL_TAR, REMOTE_TAR)
    )


image = _drinkme_lane(modal.Image.debian_slim(python_version="3.12"))
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True, version=2)
vol_q4 = modal.Volume.from_name(VOL_Q4_NAME, create_if_missing=True, version=2)
VOLUMES = {VOL: vol, VOL_Q4: vol_q4}
# llama.cpp's image with the drinkme lane added, so the outside ruler and
# drinkme's own arms run in ONE container, on one card: Modal's "A100-80GB"
# hands out the 80GB PCIe and the SXM4 part (10-27, 11-01), and a ratio
# across two containers could compare two SKUs. The image's ENTRYPOINT
# (/app/tools.sh) is cleared so Modal runs the function; the conversion runs
# under the image's own /usr/bin/python3 (its deps), drinkme under /opt/venv
llama_image = _drinkme_lane(modal.Image.from_registry(LLAMA_IMAGE, add_python="3.12").entrypoint([]))

IDENTITY_SH = (
    "nvidia-smi; nvidia-smi -L; "
    "nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version,vbios_version,power.limit,"
    "clocks.max.sm,clocks.max.mem,compute_cap --format=csv; "
    "nvidia-smi -q | head -60; lscpu | head -25; nproc; free -g; head -3 /proc/meminfo; "
    f"df -h {VOL} {VOL_Q4} /root /tmp | cat; uname -a")

VERSIONS_PY = """
import json, sys
import torch, triton, transformers
import drinkme
from drinkme import probe
from drinkme.codec import radix_schedule as rs, swap, swap_experts as sx
from drinkme.serving import fusion
p = torch.cuda.get_device_properties(0)
d = {"drinkme_file": drinkme.__file__, "drinkme": getattr(drinkme, "__version__", None),
     "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
     "cudnn": torch.backends.cudnn.version(), "triton": triton.__version__,
     "transformers": transformers.__version__, "toks": __import__("toks").__version__,
     "device": torch.cuda.get_device_name(0),
     "capability": list(torch.cuda.get_device_capability(0)), "total_memory": p.total_memory,
     "sm_count": p.multi_processor_count, "box_class": rs.box_class(), "arch": rs._arch(),
     "grouped_targets": list(sx.GROUPED_TARGETS),
     "grouped_wanted_unset_qwen3_moe": sx.grouped_wanted("cuda", "qwen3_moe"), "target": sx.grouped_target(),
     "fusions_qwen3_moe": [n for n in ("norm", "attn", "moe") if fusion.wanted(n, "cuda", "qwen3_moe")],
     "stock_experts_qwen3_moe": swap.stock_experts_mode("cuda", "qwen3_moe"),
     "host_cpu": probe.host_cpu(), "gpu_state": probe.gpu_state()}
print("VERSIONS " + json.dumps(d), flush=True)
bw = probe.measure_bandwidth()
print("BANDWIDTH " + json.dumps(bw), flush=True)
"""

# the bench's compressed decode (arms.run_arms' compressed arm: timed_decode
# on bench.PROMPT at the step decode_step picks, under inference_mode) with
# every CompressedExperts' `grouped` flag as route_kernels set it (on) and
# cleared (off), alternating
DECODE_PY = """
import json, os, statistics, sys, traceback
import torch
import drinkme
from drinkme import arms
from drinkme.bench import PROMPT
from drinkme.codec import swap_experts as sx
from drinkme.serving.checkpoint import resolve_source, tokenizer
from drinkme.serving.kernel_route import describe, route_kernels
pack, path = os.environ["K1_PACK"], os.environ["K1_JSON"]
print(f"drinkme {drinkme.__file__}", flush=True)
out = {"bench": "modal_grouped_k1 decode: the bench's compressed decode, route off / on",
       "drinkme_file": drinkme.__file__, "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
       "prompt": PROMPT, "n_new": arms.N_NEW, "reps": arms.DECODE_REPS, "warmup_rep": arms.WARMUP_REP}
try:
    meta = json.load(open(os.path.join(pack, "meta.json")))
    repo, rev = meta["hfRepo"], meta["revision"]
    snap, resolved = resolve_source(repo, rev, pack)
    tok = tokenizer(snap, None)
    out.update(repo=repo, revision=resolved)
    with torch.inference_mode():
        model, _stats, _ = arms.load_pack_compressed(repo, rev, pack, "cuda", snap=snap)
        route = route_kernels(model, "cuda")
        out["routing"] = route
        print(f"loaded; {describe(route)}", flush=True)
        exps = [m for m in model.modules() if isinstance(m, sx.CompressedExperts)]
        flags = [m.grouped for m in exps]
        if not all(flags):
            raise SystemExit("the experts are not on the grouped route (DRINKME_EXPERTS_GROUPED?)")
        ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()
        out["prompt_tokens"] = int(ids.shape[1])
        step = arms.decode_step(model)
        out["decode_step"] = step
        rows, toks = [], {}
        for rname in ("off", "on", "off", "on"):
            for m, f in zip(exps, flags):
                m.grouped = f if rname == "on" else False
            ran = {}
            t, s = arms.timed_decode(model, ids, step=step, ran=ran)
            toks.setdefault(rname, t[0].tolist())
            rows.append({"route": rname, "tok_s": statistics.median(s), "samples": s, "step": ran.get("step")})
            print(f"decode route {rname}: {statistics.median(s):.2f} tok/s {s} ({ran.get('step')})", flush=True)
        out["rows"] = rows
        out["same_tokens"] = toks["off"] == toks["on"]
    for rname in ("off", "on"):
        v = [r["tok_s"] for r in rows if r["route"] == rname]
        print(f"SUMMARY decode route {rname}: {v} tok/s (median of each run's {arms.DECODE_REPS})", flush=True)
    print(f"SUMMARY same greedy tokens off == on: {out['same_tokens']}", flush=True)
except BaseException as e:
    traceback.print_exc()
    out["error"] = f"{type(e).__name__}: {e}"
    print(f"FAIL: {out['error']}", flush=True)
with open(path, "w") as f:
    json.dump(out, f, indent=1)
sys.stdout.flush()
os._exit(1 if "error" in out else 0)
"""

CLI = "import sys; from drinkme.cli import entry; sys.exit(entry())"


def steps_for(plan: str, out: str, model: str = MODEL) -> list:
    """The steps [(label, argv, extra env)] of one plan for `model`, writing under `out`."""
    PACK_, WORK_ = paths(model)
    agree = [PY, "bench/moe_agreement.py"]
    common = ["--pack-dir", PACK_, "--work", WORK_, "--budget-s", "3300", "--min-available-gb", "8"]
    if plan == "pack":
        return [("pack", ["bash", "-c", f"test -f {PACK_}/meta.json && echo 'pack present: skipped' || "
                          f"{PY} -c '{CLI}' pack --model {model} --sip -o {PACK_}"],
                 {"HF_HUB_OFFLINE": "0", "HF_XET_HIGH_PERFORMANCE": "1"}),
                ("pack facts", ["bash", "-c", f"du -sb {PACK_}; du -sb {HF_HOME}; ls {PACK_} | wc -l; "
                                f"cp {PACK_}/meta.json {out}/pack_meta.json"], {})]
    if plan == "identity":
        return [("identity", ["bash", "-c", IDENTITY_SH], {}), ("versions", [PY, "-c", VERSIONS_PY], {})]
    if plan == "bitpin":
        return [("bitpin", [PY, "bench/radix_twin_bitpin.py", "--only", "experts", "--no-real", "--profiles", "sip",
                            "--json", f"{out}/radix_twin_bitpin_experts_grouped.json"], ON)]
    if plan == "selftest":
        return [("selftest", [PY, "bench/radix_twin_bitpin.py", "--only", "grouped", "--no-real", "--profiles",
                              "sip", "--selftest", "--json", f"{out}/radix_twin_bitpin_grouped_selftest.json"], ON)]
    if plan == "prefill":
        return [("prefill", [PY, "bench/moe_grouped_prefill_ab.py", "--pack-dir", PACK_, "--tokens", PREFILL_TOKENS,
                             "--json", f"{out}/moe_grouped_prefill_ab.json"], ON)]
    if plan == "switch":
        return [("switch", [PY, "bench/moe_grouped_switch.py", "--pack-dir", PACK_, "--tokens", SWITCH_TOKENS,
                            "--seqs", "4", "--json", f"{out}/moe_grouped_switch.json"], ON)]
    if plan == "decode":
        return [("decode", [PY, "-c", DECODE_PY], {**ON, "K1_PACK": PACK_, "K1_JSON": f"{out}/decode_ab.json"})]
    if plan == "ref":
        return [("agreement ref + twin", agree + ["stock", *common, "--configs", "twin"], STOCK_TREE_ENV)]
    if plan == "eager":
        return [("agreement eager", agree + ["stock", *common, "--configs", "eager"], STOCK_TREE_ENV)]
    if plan == "twin":
        return [("agreement twin-served-grouped",
                 agree + ["stock", *common, "--configs", "twin-served", "--suffix=-grouped"], {**ON, **STOCK_TREE_ENV})]
    if plan == "grouped":
        return [("agreement arm grouped", agree + ["arm", *common, "--name", "grouped"], ON)]
    if plan == "off":
        return [("agreement arm compressed (route off)", agree + ["arm", *common, "--name", "compressed"],
                 {GROUPED_ENV: "0"})]
    if plan == "proposed":
        return [("agreement arm proposed (no knob)", agree + ["arm", *common, "--name", "proposed"], {})]
    if plan == "ptwin":
        return [("agreement twin-served-proposed (no knob)",
                 agree + ["stock", *common, "--configs", "twin-served", "--suffix=-proposed"], STOCK_TREE_ENV)]
    if plan == "report":
        return [("agreement report", agree + ["report", "--work", WORK_, "--json",
                                              f"{out}/moe_agreement_grouped.json", "--arms",
                                              "grouped,twin-served-grouped,proposed,twin-served-proposed",
                                              "--gate-arm", "grouped"], {})]
    if plan == "route":
        return [("route", [PY, "bench/moe_grouped_route.py", "--pack-dir", PACK_, "--scope", f"{VOL}/scope/qwen-scope",
                           "--tokens", "16,64,128,192,256,512", "--maxm", "64", "--warps", "1,2,4",
                           "--json", f"{out}/moe_grouped_route_qwen3_30b.json"], ON)]
    # ---- the 1.3.0 sweep's plans (bench/modal_moe_plan.py) ----
    if plan == "verify":
        return [("verify --upstream", [PY, "-c", CLI, "verify", "--pack-dir", PACK_, "--upstream"],
                 {"HF_HUB_OFFLINE": "0"})]
    if plan == "licence":
        return [("licence retained", ["bash", "-c",
                 f"ls {PACK_}/checkpoint | grep -i -E '^(LICENSE|NOTICE)' && echo LICENCE-PRESENT || "
                 "{ echo LICENCE-MISSING; exit 1; }"], {})]
    if plan == "bench":
        return [("drinkme bench", [PY, "-c", CLI, "bench", "--model", model, "--pack-dir", PACK_,
                                   "-o", f"{out}/bench.json"], {})]
    # ---- cuda-l40s (2026-11-01): one model on two cards, the bench without its speculation pass ----
    if plan == "bench-nospec":
        return [("drinkme bench --no-spec", [PY, "-c", CLI, "bench", "--model", model, "--pack-dir", PACK_,
                                             "--no-spec", "-o", f"{out}/bench_nospec.json"], {})]
    if plan == "bench-sm80":
        return [("drinkme bench --no-spec (sm80's MoE defaults as knobs)",
                 [PY, "-c", CLI, "bench", "--model", model, "--pack-dir", PACK_, "--no-spec",
                  "-o", f"{out}/bench_sm80.json"], SM80_MOE_KNOBS)]
    if plan in ("anatomy-sm80", "anatomy-sm80-compressed"):
        arms_ = ("compressed", "twin") if plan == "anatomy-sm80" else ("compressed",)
        return [(f"anatomy {arm} (sm80's MoE defaults as knobs)",
                 [PY, "bench/decode_launches.py", "--pack-dir", PACK_, "--arm", arm, "--no-floor",
                  "--min-available-gb", "8", "--json", f"{out}/decode_launches_sm80_{arm}.json"], SM80_MOE_KNOBS)
                for arm in arms_]
    if plan == "bench-fused":
        return [("drinkme bench (every fusion on)", [PY, "-c", CLI, "bench", "--model", model, "--pack-dir", PACK_,
                                                     "-o", f"{out}/bench_fused.json"], FUSED_ON)]
    if plan == "parity-mamba":
        return [("agreement arm mamba (Mamba2 prefill through FLA)",
                 agree + ["arm", *common, "--name", "mamba"], {"DRINKME_MAMBA_PREFILL": "fla"}),
                ("agreement report mamba", agree + ["report", "--work", WORK_, "--json",
                                                    f"{out}/moe_agreement_mamba.json", "--arms", "mamba",
                                                    "--gate-arm", "mamba"], {})]
    if plan == "parity-ref":
        return [("agreement reference + twin floor", agree + ["stock", *common, "--configs", "twin"], STOCK_TREE_ENV),
                ("agreement eager floor", agree + ["stock", *common, "--configs", "eager"], STOCK_TREE_ENV)]
    if plan == "parity-arm":
        return [("agreement arm compressed (serve defaults)", agree + ["arm", *common, "--name", "compressed"], {})]
    if plan == "parity-fused":
        return [("agreement arm fused (every DRINKME_FUSED_* = 1)",
                 agree + ["arm", *common, "--name", "fused"], FUSED_ON)]
    if plan == "parity-report":
        return [("agreement report compressed", agree + ["report", "--work", WORK_, "--json",
                                                         f"{out}/moe_agreement_compressed.json"], {}),
                ("agreement report fused", agree + ["report", "--work", WORK_, "--json",
                                                    f"{out}/moe_agreement_fused.json", "--arms", "fused",
                                                    "--gate-arm", "fused"], {})]
    if plan == "k1-switch":
        return steps_for("switch", out, model) + steps_for("prefill", out, model)
    if plan == "k1-arms":
        return (steps_for("twin", out, model) + steps_for("grouped", out, model)
                + [("agreement report grouped", agree + [
                    "report", "--work", WORK_, "--json", f"{out}/moe_agreement_grouped.json", "--arms",
                    "grouped,twin-served-grouped", "--gate-arm", "grouped"], {})])
    # ---- moe-cuda-perf (2026-11-01): MoE decode on CUDA, one model ----
    gate = [PY, "bench/cuda_graph_gate.py", "--model", model, "--rows", "1", "2", "3", "4", "5", "6",
            "--lengths", "4096", "--assume-verified"]
    if plan == "ladder":
        return [("ladder compressed", [PY, "bench/moe_cuda_ladder.py", "--model", model, "--arm", "compressed",
                                       "--pack-dir", PACK_, "--json", f"{out}/ladder_compressed.json"], {}),
                ("ladder stock", [PY, "bench/moe_cuda_ladder.py", "--model", model, "--arm", "stock",
                                  "--pack-dir", PACK_, "--stock-experts-gemv", "--json", f"{out}/ladder_stock.json"],
                 {})]
    if plan == "rows":
        sweep = ["--rungs", "graph-fused", "--rounds", "1", "--census-steps", "0", "--sweep-expert-warps", "1,2,4,8"]
        return [("rows compressed", [PY, "bench/moe_cuda_ladder.py", "--model", model, "--arm", "compressed",
                                     "--pack-dir", PACK_, *sweep, "--json", f"{out}/rows_compressed.json"], {}),
                ("rows stock", [PY, "bench/moe_cuda_ladder.py", "--model", model, "--arm", "stock",
                                "--pack-dir", PACK_, *sweep, "--json", f"{out}/rows_stock.json"], {})]
    if plan == "anatomy":
        return [(f"anatomy {arm}", [PY, "bench/decode_launches.py", "--pack-dir", PACK_, "--arm", arm, "--no-floor",
                                    "--min-available-gb", "8", "--json", f"{out}/decode_launches_{arm}.json"], {})
                for arm in ("compressed", "twin")]
    if plan == "graph-long":
        # the gate's long-live-length check at 16k (the bar's second length), the decode step only
        return [(f"graph gate long {arm}", [PY, "bench/cuda_graph_gate.py", "--model", model, "--rows", "1",
                                            "--lengths", "16384", "--assume-verified", "--arm", arm,
                                            "--pack-dir", PACK_, "--json", f"{out}/gate_long_{arm}.json"], {})
                for arm in ("compressed", "stock")]
    if plan == "graph-gate":
        return [("graph gate compressed", gate + ["--arm", "compressed", "--pack-dir", PACK_, "--memory", "6",
                                                  "--engine-specs", "off", "ngram",
                                                  "--json", f"{out}/gate_compressed.json"], {}),
                ("graph gate stock", gate + ["--arm", "stock", "--pack-dir", PACK_, "--engine-specs", "off", "ngram",
                                             "--json", f"{out}/gate_stock.json"], {}),
                ("graph gate compare", [PY, "bench/cuda_graph_gate.py", "--compare", f"{out}/gate_stock.json",
                                        f"{out}/gate_compressed.json"], {})]
    # ---- cuda-families (2026-11-02): the Qwen3.5 MoE and nemotron_h ----
    if plan == "graph-gate-decode":
        dgate = [PY, "bench/cuda_graph_gate.py", "--model", model, "--rows", "1", "--lengths", "4096",
                 "--assume-verified", "--engine-specs", "off"]
        return [("graph gate compressed (decode)", dgate + ["--arm", "compressed", "--pack-dir", PACK_, "--memory", "1",
                                                            "--json", f"{out}/gate_compressed.json"], {}),
                ("graph gate stock (decode)", dgate + ["--arm", "stock", "--pack-dir", PACK_,
                                                       "--json", f"{out}/gate_stock.json"], {}),
                ("graph gate compare", [PY, "bench/cuda_graph_gate.py", "--compare", f"{out}/gate_stock.json",
                                        f"{out}/gate_compressed.json"], {})]
    if plan == "ladder-compressed":
        return [("ladder compressed (one round)", [PY, "bench/moe_cuda_ladder.py", "--model", model, "--arm",
                                                   "compressed", "--pack-dir", PACK_, "--rounds", "1",
                                                   "--json", f"{out}/ladder_compressed.json"], {})]
    if plan == "bench-sm80-hybrid":
        return [("drinkme bench --no-spec (sm80's hybrid-MoE defaults as knobs)",
                 [PY, "-c", CLI, "bench", "--model", model, "--pack-dir", PACK_, "--no-spec",
                  "-o", f"{out}/bench_sm80_hybrid.json"], SM80_HYBRID_KNOBS)]
    if plan == "parity-cuda-verify":
        # the verify widths' semantic check: the
        # teacher's tokens fed 6 rows at a time through the speculative
        # verify's trunk forward at the archive's defaults (n-gram's 5
        # drafts plus one, cudagraph_fit.NGRAM_ROWS), judged as any arm
        return [("agreement arm cuda-defaults-v6 (verify rows 6, no knob)",
                 agree + ["arm", *common, "--name", "cuda-defaults-v6", "--verify-rows", "6"], {}),
                ("agreement report cuda-defaults-v6", agree + ["report", "--work", WORK_, "--json",
                                                               f"{out}/moe_agreement_cuda_defaults_v6.json",
                                                               "--arms", "cuda-defaults,cuda-defaults-v6",
                                                               "--gate-arm", "cuda-defaults-v6"], {})]
    if plan == "parity-cuda":
        return [("agreement arm cuda-defaults (no knob: the archive's sm80 defaults)",
                 agree + ["arm", *common, "--name", "cuda-defaults"], {}),
                ("agreement report cuda-defaults", agree + ["report", "--work", WORK_, "--json",
                                                            f"{out}/moe_agreement_cuda_defaults.json",
                                                            "--arms", "cuda-defaults", "--gate-arm", "cuda-defaults"],
                  {})]
    if plan == "pack-gulp":
        G = gulp_pack(model)
        return [("pack gulp", ["bash", "-c", f"test -f {G}/meta.json && echo 'pack present: skipped' || "
                               f"{PY} -c '{CLI}' pack --model {model} --gulp -o {G}"],
                 {"HF_HUB_OFFLINE": "0", "HF_XET_HIGH_PERFORMANCE": "1"}),
                ("pack gulp facts", ["bash", "-c", f"du -sb {G}; cp {G}/meta.json {out}/pack_gulp_meta.json"], {})]
    if plan == "gate-gulp":
        return [("graph gate compressed (gulp)", gate + ["--arm", "compressed", "--pack-dir", gulp_pack(model),
                                                         "--engine-specs", "off", "--json",
                                                         f"{out}/gate_compressed_gulp.json"], {})]
    # ---- qwen4-cuda (2026-12-20): the GPU lane, and Qwen4-35B-A3B on /vol_q4 ----
    if plan == "suite" or plan in SUITE_SHARDS:
        # a shard is every SUITE_SHARDS-th test file in sorted order: the whole
        # lane took ~70 min in a Modal container (18% in 13 min, 12-20), past
        # one call's deadline, so it runs as parallel calls on their own cards
        k = SUITE_SHARDS.index(plan) if plan in SUITE_SHARDS else None
        files = ("tests/" if k is None else
                 f"$(ls tests/test_*.py | sort | awk 'NR % {len(SUITE_SHARDS)} == {(k + 1) % len(SUITE_SHARDS)}')")
        tag = "" if k is None else f"-{k + 1}of{len(SUITE_SHARDS)}"
        return [(f"GPU lane{tag}", ["bash", "-c", "set -o pipefail; DRINKME_TEST_LANE=gpu DRINKME_REQUIRE_TOKS=1 "
                                    "DRINKME_NO_AUTO_DEPS=1 USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 "
                                    f"DRINKME_HOME=$(mktemp -d) {PY} -m pytest -q -rs --junitxml {out}/junit-gpu{tag}.xml "
                                    f"{files} 2>&1 | tee {out}/suite{tag}.log"], {})]
    q4 = {"HF_HOME": HF_HOME_Q4}
    if plan == "q4-pack":
        repo, revision = QWEN4
        return [("pack qwen4", ["bash", "-c", f"test -f {PACK_Q4}/meta.json && echo 'pack present: skipped' || "
                                f"{PY} -c \"from drinkme.codec.pack import pack_model; "
                                f"pack_model('{repo}', '{revision}', '{PACK_Q4}')\""],
                 {**q4, "HF_HUB_OFFLINE": "0", "HF_XET_HIGH_PERFORMANCE": "1"}),
                ("pack qwen4 facts", ["bash", "-c", f"du -sb {PACK_Q4}; du -sb {HF_HOME_Q4}; ls {PACK_Q4} | wc -l; "
                                      f"ls -l {PACK_Q4}/checkpoint; cp {PACK_Q4}/meta.json {out}/pack_meta.json"], q4)]
    if plan == "q4-verify":
        return [("verify qwen4 --upstream", [PY, "-c", CLI, "verify", "--pack-dir", PACK_Q4, "--upstream"],
                 {**q4, "HF_HUB_OFFLINE": "0"}),
                ("licence qwen4 retained", ["bash", "-c",
                 f"ls {PACK_Q4}/checkpoint | grep -i -E '^(LICENSE|NOTICE)' && echo LICENCE-PRESENT || "
                 "{ echo LICENCE-MISSING; exit 1; }"], {})]
    if plan == "q4-serve":
        return [("qwen4 served, table at its default", [PY, "bench/qwen4_cuda_serve.py", "--pack", PACK_Q4,
                                                       "--out", out, "--port", "3219"], q4)]
    if plan == "q4-tok":
        return [("qwen4 tokenizer tests, real snapshot", ["bash", "-c", "set -o pipefail; DRINKME_REQUIRE_TOKS=1 "
                 f"DRINKME_HOME=$(mktemp -d) {PY} -m pytest -q -rs --junitxml {out}/junit-q4tok.xml "
                 f"tests/test_qwen4_chat.py tests/test_tokenizer_engine.py tests/test_serving_qwen4_dialect.py "
                 f"2>&1 | tee {out}/q4tok.log"], q4)]
    if plan == "q4-local":
        # the same container serves the pack off the volume and off a copy on
        # its own disk, and times the mapped table's lookups on both files
        local = "/tmp/q4pack"
        ngram = [PY, "bench/qwen4_ngram_table.py", "--ids", f"{out}/q4_ngram_ids.json", "--device", "cuda",
                 "--tokens", "32768", "--short", "2048", "--repeats", "3", "--strategies", "mmap,threads"]
        return [("qwen4 served off the volume and off a local copy",
                 [PY, "bench/qwen4_cuda_serve.py", "--pack", PACK_Q4, "--out", out, "--port", "3219",
                  "--parts", "ids,off,local-off,local-auto", "--local-dir", local], q4),
                ("qwen4 n-gram table off the local copy", ngram + ["--pack", local, "--out",
                                                                   f"{out}/qwen4_ngram_table_local.json"], q4),
                ("qwen4 n-gram table off the volume", ngram + ["--pack", PACK_Q4, "--out",
                                                               f"{out}/qwen4_ngram_table_vol.json"], q4)]
    if plan == "q4-ngram":
        return [("qwen4 n-gram table, cold and warm off the volume",
                 [PY, "bench/qwen4_ngram_table.py", "--pack", PACK_Q4, "--ids", f"{out}/q4_ngram_ids.json",
                  "--device", "cuda", "--tokens", "32768", "--short", "2048", "--repeats", "3",
                  "--strategies", "mmap,threads", "--out", f"{out}/qwen4_ngram_table.json"], q4)]
    if plan == "llama":
        repo, revision = LLAMA_MODELS[model]
        snap = f"{HF_HOME}/hub/models--{repo.replace('/', '--')}/snapshots/{revision}"
        gguf = llama_gguf(model)
        return [("llama.cpp identity", ["bash", "-c", "nvidia-smi --query-gpu=name,memory.total,driver_version,"
                                        "compute_cap --format=csv; ls /app | head -80; nproc; free -g"], {}),
                ("gguf convert", ["bash", "-c", f"mkdir -p {VOL}/gguf; test -f {gguf} && echo 'gguf present: "
                                  f"skipped' || {{ /usr/bin/python3 /app/convert_hf_to_gguf.py {snap} --outtype bf16 "
                                  f"--outfile {gguf}.part && mv {gguf}.part {gguf}; }}; "
                                  f"ls -l {gguf}"], {}),
                # the image's libraries sit beside its binaries (/app), which
                # Modal's process environment does not put on the loader's path
                ("llama-bench", ["bash", "-c", f"LD_LIBRARY_PATH=/app:$LD_LIBRARY_PATH /app/llama-bench "
                                 f"-m {gguf} {LLAMA_BENCH_FLAGS} -o json "
                                 f"> {out}/llama_bench.json; e=$?; cat {out}/llama_bench.json; exit $e"], {})]
    raise ValueError(f"no plan {plan!r}")


PLANS = ("pack", "identity", "bitpin", "selftest", "prefill", "switch", "decode", "ref", "eager", "twin",
         "grouped", "off", "proposed", "ptwin", "report", "route", "verify", "licence", "bench", "parity-ref",
         "parity-arm", "parity-fused", "parity-mamba", "parity-report", "k1-switch", "k1-arms", "bench-fused",
         "ladder", "graph-gate", "parity-cuda", "pack-gulp", "gate-gulp", "llama", "rows", "anatomy",
         "graph-long", "bench-nospec", "bench-sm80", "anatomy-sm80", "anatomy-sm80-compressed",
         "graph-gate-decode", "ladder-compressed", "parity-cuda-verify", "bench-sm80-hybrid",
         "suite", "q4-pack", "q4-verify", "q4-serve", "q4-tok", "q4-ngram", "suite1of3", "suite2of3", "suite3of3",
         "q4-local")
SUITE_SHARDS = ("suite1of3", "suite2of3", "suite3of3")


def probe_volume(pack: str = PACK, hf: str = HF_HOME) -> dict:
    """The volume's read rates on this host (THE VOLUME PROBE): sequential
    over the pack's files, and an mmap walk of one snapshot shard under `hf`."""
    import glob
    import mmap

    out = {}
    t0, n = time.time(), 0
    for path in sorted(glob.glob(f"{pack}/t*.npz")):
        with open(path, "rb", buffering=0) as f:
            while n < PROBE_BYTES:
                b = f.read(16 << 20)
                if not b:
                    break
                n += len(b)
        if n >= PROBE_BYTES or time.time() - t0 > 30:
            break
    out["sequential_bytes_s"] = n / max(time.time() - t0, 1e-9)
    shards = sorted(glob.glob(f"{hf}/hub/models--*/snapshots/*/*.safetensors"))
    if shards:
        with open(shards[-1], "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            size = min(len(m), PROBE_BYTES)
            t0, total, off = time.time(), 0, 0
            while off < size and time.time() - t0 < 30:
                total += m[off]
                off += 4096
            out["mmap_bytes_s"] = off / max(time.time() - t0, 1e-9)
            m.close()
    out["ok"] = all(out.get(k, 0) >= v for k, v in PROBE_MIN_BYTES_S.items())
    return out


def run_plan(card: str, plans: list, name: str, cpu: int, model: str = MODEL) -> dict:
    """Run `plans` in order in this container; returns per-step exits and
    seconds, the log's tail and every receipt under out/<name>/."""
    T0 = time.time()
    deadline = T0 + TIMEOUT - DEADLINE_MARGIN_S
    out = f"{OUT}/{name}"
    os.makedirs(out, exist_ok=True)
    shutil.rmtree(REMOTE_REPO, ignore_errors=True)
    os.makedirs(REMOTE_REPO)
    if os.path.exists(REMOTE_TAR):
        with tarfile.open(REMOTE_TAR) as t:
            t.extractall(REMOTE_REPO, filter="data")
        with open(f"{REMOTE_REPO}/ARCHIVE_COMMIT") as f:
            commit = f.read().strip()
    else:  # the llama.cpp image (llama_run) carries no drinkme
        commit = "none (no drinkme archive in this image)"
    env = dict(os.environ, PATH="/root/.local/bin:" + os.environ["PATH"], UV_PROJECT_ENVIRONMENT=VENV,
               PYTHONPATH=f"{REMOTE_REPO}/src", HF_HOME=HF_HOME, DRINKME_HOME="/root/dmh",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               DRINKME_NO_AUTO_DEPS="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS=str(cpu),
               MKL_NUM_THREADS=str(cpu), USE_HUB_KERNELS="NO")
    env.pop(GROUPED_ENV, None)
    # the n-gram table at its default placement (serving/ngram_layout.py) unless a step sets it
    env.pop("DRINKME_NGRAM_TABLE", None)
    report = {"card": card, "plans": plans, "name": name, "commit": commit, "steps": {}, "step_order": [],
              "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    logf = open(f"{out}/log.txt", "a")
    tail: list[str] = []
    lock = threading.Lock()

    def log(text: str) -> None:
        text = text if text.endswith("\n") else text + "\n"
        print(text, end="", flush=True)
        with lock:
            logf.write(text)
            tail.append(text)
            if len(tail) > 20000:
                del tail[:5000]

    def commit_vol() -> None:
        with lock:
            logf.flush()
        for v in VOLUMES.values():
            try:
                v.commit()
            except Exception as e:  # noqa: BLE001 — a failed commit is logged, the run goes on
                log(f"[k1] volume commit failed: {type(e).__name__}: {e}")

    stop = threading.Event()

    def committer():
        while not stop.wait(COMMIT_EVERY_S):
            commit_vol()

    threading.Thread(target=committer, daemon=True).start()
    log(f"[k1] {name}: plans {plans} of {model} on {card}, archive commit {commit}")

    def run(label, cmd, extra):
        if time.time() > deadline - 60:
            report["steps"][label] = {"skipped": "too close to the deadline"}
            report["step_order"].append(label)
            log(f"=== {label}: skipped, too close to the deadline")
            return
        shown = [c if len(c) < 200 else c[:60] + "...(inline script)" for c in cmd]
        log(f"\n=== [{time.time() - T0:7.1f}s] {label}: {' '.join(shown)} {json.dumps(extra)}")
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=REMOTE_REPO, env={**env, **extra}, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
        killed = {"at": None}

        def reaper():
            while p.poll() is None:
                if time.time() >= deadline:
                    killed["at"] = round(time.time() - T0, 1)
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    return
                time.sleep(2)

        threading.Thread(target=reaper, daemon=True).start()
        for line in p.stdout:
            log(line.rsplit("\r", 1)[-1])
        p.wait()
        dt = time.time() - t0
        report["steps"][label] = {"exit": p.returncode, "seconds": round(dt, 1), "killed_at_deadline": killed["at"]}
        report["step_order"].append(label)
        log(f"=== {label}: exit {p.returncode} after {dt:.1f}s (killed {killed['at']})")
        commit_vol()

    if card != "cpu" and VOLUME_PLANS & set(plans):
        report["volume_probe"] = probe_volume(paths(model)[0], hf_home(model))
        log(f"[k1] volume probe: {json.dumps(report['volume_probe'])}")
        if not report["volume_probe"]["ok"]:
            report["aborted"] = f"the volume reads below {PROBE_MIN_BYTES_S} bytes/s on this host"
            log(f"[k1] ABORTED: {report['aborted']}; no step but identity ran: spawn again")
            plans = [p for p in plans if p == "identity"]
    for plan in plans:
        for label, cmd, extra in steps_for(plan, out, model):
            run(label, cmd, extra)
    stop.set()
    report["wall_s"] = round(time.time() - T0, 1)
    files = {}
    for root, _dirs, names in os.walk(out):
        for n in names:
            path = os.path.join(root, n)
            if n != "log.txt" and os.path.getsize(path) < 50_000_000:
                with open(path, errors="replace") as f:
                    files[os.path.relpath(path, out)] = f.read()
    report["files"] = files
    log(f"[k1] {name}: done after {report['wall_s']} s")
    commit_vol()
    report["log_tail"] = "".join(tail)[-3_000_000:]
    return report


# up to six A100s at once (qwen4-cuda): the GPU lane's shards, Qwen4 and
# the MoE re-gates are independent calls, each on its own card; a ratio is
# only ever taken within one call (one card). The sweep keeps one call per
# function itself
@app.function(image=image, gpu=GPU, cpu=8, memory=48 * 1024, timeout=TIMEOUT, volumes=VOLUMES,
              single_use_containers=True, max_containers=6)
def gpu_run(plans: list, name: str, model: str = MODEL) -> dict:
    return run_plan(GPU, plans, name, 8, model)


@app.function(image=image, cpu=16, memory=64 * 1024, timeout=TIMEOUT, volumes=VOLUMES,
              nonpreemptible=True, single_use_containers=True, max_containers=1)
def cpu_run(plans: list, name: str, model: str = MODEL) -> dict:
    return run_plan("cpu", plans, name, 16, model)


# cpu_run at the list rate (cuda-families, 11-02): preemptible, a third of
# cpu_run's price on its CPU and memory, for the pack, verify and licence
# plans. A preempted call restarts its plan, which repeats only what had not
# finished: `pack` skips a pack whose meta.json is there (the writer commits
# meta.json last, by one rename: codec/pack.py), and verify and licence only
# read. Two containers, so two models pack at once (each into its own
# packs/ dir and snapshot)
@app.function(image=image, cpu=16, memory=64 * 1024, timeout=TIMEOUT, volumes=VOLUMES,
              single_use_containers=True, max_containers=2)
def cpu_pre_run(plans: list, name: str, model: str = MODEL) -> dict:
    return run_plan("cpu", plans, name, 16, model)


@app.function(image=llama_image, gpu=GPU, cpu=8, memory=48 * 1024, timeout=TIMEOUT, volumes=VOLUMES,
              single_use_containers=True, max_containers=1)
def llama_run(plans: list, name: str, model: str = MODEL) -> dict:
    return run_plan(GPU, plans, name, 8, model)


# the L40S (THE SECOND CARD): the same shape as gpu_run and llama_run
@app.function(image=image, gpu=L40S, cpu=8, memory=48 * 1024, timeout=TIMEOUT, volumes=VOLUMES,
              single_use_containers=True, max_containers=1)
def l40s_run(plans: list, name: str, model: str = MODEL) -> dict:
    return run_plan(L40S, plans, name, 8, model)


@app.function(image=llama_image, gpu=L40S, cpu=8, memory=48 * 1024, timeout=TIMEOUT, volumes=VOLUMES,
              single_use_containers=True, max_containers=1)
def l40s_llama_run(plans: list, name: str, model: str = MODEL) -> dict:
    return run_plan(L40S, plans, name, 8, model)


# ---- the local side: spawn, collect, peek, status (each call bounded) ----

def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dir(name: str) -> str:
    d = os.path.join(SCRATCH, "out", name)
    os.makedirs(d, exist_ok=True)
    return d


def cmd_spawn(a) -> int:
    plans = [p for p in a.plan.split(",") if p]
    bad = [p for p in plans if p not in PLANS]
    if bad:
        raise SystemExit(f"no plan {bad}; plans: {PLANS}")
    path = os.path.join(_dir(a.name), "call.json")
    if os.path.exists(path) and not a.again:
        raise SystemExit(f"{path} exists: a call of that name was spawned (--again to spawn another)")
    fname = ("cpu_pre_run" if a.preemptible else "cpu_run") if a.cpu else {("a100", False): "gpu_run", ("a100", True): "llama_run",
                                     ("l40s", False): "l40s_run", ("l40s", True): "l40s_llama_run"}[a.card, a.llama]
    fn = modal.Function.from_name(APP_NAME, fname)
    fc = fn.spawn(plans, a.name, a.model)
    sha = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"call_id": fc.object_id, "function": fname, "plans": plans, "name": a.name, "spawned": _now(),
           "local_head": sha}
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[k1] spawned {fname}({plans}, {a.name}) -> {fc.object_id}", flush=True)
    return 0


def cmd_collect(a) -> int:
    d = _dir(a.name)
    rec = json.load(open(os.path.join(d, "call.json")))
    fc = modal.FunctionCall.from_id(rec["call_id"])
    t0 = time.time()
    try:
        rep = fc.get(timeout=min(a.wait, 540))
    except TimeoutError:
        print(f"[k1] {a.name}: still running after {time.time() - t0:.0f}s of waiting (spawned {rec['spawned']}, "
              f"now {_now()})", flush=True)
        return 3
    except Exception as e:  # noqa: BLE001 — the function raised, timed out or its container died
        with open(os.path.join(d, "FAILED.json"), "w") as f:
            json.dump({"error": f"{type(e).__name__}: {e}", "collected": _now(), "call": rec}, f, indent=1)
        print(f"[k1] {a.name}: FAILED: {type(e).__name__}: {e}", flush=True)
        return 1
    _pull(d, rep)
    print(f"[k1] {a.name}: collected -> {d}", flush=True)
    return _print_report(rep)


def _pull(d: str, rep: dict) -> None:
    """Write a collected call's receipts, log and result.json under `d`."""
    for rel, text in rep.pop("files", {}).items():
        p = os.path.join(d, "files", rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
    with open(os.path.join(d, "log.txt"), "w") as f:
        f.write(rep.pop("log_tail", ""))
    rep["collected"] = _now()
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump(rep, f, indent=1)


def _print_report(rep: dict) -> int:
    if rep.get("volume_probe"):
        print(f"  volume probe: {rep['volume_probe']}", flush=True)
    if rep.get("aborted"):
        print(f"  ABORTED: {rep['aborted']}", flush=True)
    for label in rep["step_order"]:
        print(f"  {label}: {rep['steps'][label]}", flush=True)
    return 0


def cmd_cancel(a) -> int:
    rec = json.load(open(os.path.join(_dir(a.name), "call.json")))
    modal.FunctionCall.from_id(rec["call_id"]).cancel(terminate_containers=True)
    print(f"[k1] {a.name}: cancelled {rec['call_id']}", flush=True)
    return 0


def cmd_peek(a) -> int:
    v = modal.Volume.from_name(VOL_NAME, version=2)
    try:
        data = b"".join(v.read_file(f"out/{a.name}/log.txt"))
    except Exception as e:  # noqa: BLE001
        print(f"[k1] no log yet for {a.name}: {type(e).__name__}: {e}", flush=True)
        return 2
    lines = data.decode(errors="replace").splitlines()
    print("\n".join(lines[-a.lines:]), flush=True)
    return 0


def cmd_status(a) -> int:
    root = os.path.join(SCRATCH, "out")
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        call = os.path.join(root, name, "call.json")
        if not os.path.exists(call):
            continue
        rec = json.load(open(call))
        state = ("collected" if os.path.exists(os.path.join(root, name, "result.json"))
                 else "FAILED" if os.path.exists(os.path.join(root, name, "FAILED.json")) else "outstanding")
        print(f"{name:20s} {rec['call_id']} {rec['function']} {rec['plans']} spawned {rec['spawned']} · {state}")
    return 0


# ---- the 1.3.0 MoE sweep: one command (bench/modal_moe_plan.py is the plan) ----

SWEEP_APP = "drinkme-engineering-moe-cuda-sweep"
MODAL_CLI = os.path.expanduser("~/.local/bin/modal")
SWEEP_EXPAND = {"bitpin": ["bitpin", "selftest"]}  # a plan word that is two driver plans
POLL_S = 45


def _app_stop(app: str) -> None:
    """`modal app stop --yes` (without --yes it fails silently in a script), then the
    container list as the check that nothing is left running."""
    for cmd in ([MODAL_CLI, "app", "stop", "--yes", app], [MODAL_CLI, "container", "list"]):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        print(f"[sweep] {' '.join(cmd[1:])}: exit {r.returncode} {(r.stdout + r.stderr).strip()[-400:]}", flush=True)


def cmd_sweep(a) -> int:
    sys.path.insert(0, HERE)
    import modal_moe_plan as mp

    models = mp.MODELS
    if a.models:
        want = [w for w in a.models.split(",") if w]
        bad = [w for w in want if w not in {m.name for m in mp.MODELS}]
        if bad:
            raise SystemExit(f"not an MoE menu row: {bad}")
        models = tuple(m for m in mp.MODELS if m.name in want)
    if a.dry_run:
        print(mp.format_plan(models, a.tier, mp.GPU, a.cap_usd))
        print(f"\n[sweep] --dry-run: nothing deployed, spawned or spent. A real run: "
              f"{sys.executable} bench/modal_grouped_k1.py sweep --cap-usd N [--tier {a.tier}]")
        return 0
    if a.cap_usd is None:
        raise SystemExit("--cap-usd is required (a real run has a hard dollar cap)")
    est = mp.estimate(models, a.tier)
    if est["usd"] > a.cap_usd:
        raise SystemExit(f"the estimate ${est['usd']:.2f} is over --cap-usd {a.cap_usd}: raise it, or use "
                         f"--tier core / --models")
    prefix = a.prefix or "sweep-" + datetime.datetime.now(datetime.timezone.utc).strftime("%m%d-%H%M")
    todo = {c.name: c for c in mp.calls(models, a.tier)}
    ledger = mp.Ledger(cap=a.cap_usd)
    state = {n: "pending" for n in todo}
    live: dict = {}  # call name -> (FunctionCall, scratch name)
    attempts = {n: 0 for n in todo}
    t0 = time.monotonic()

    def log(msg):
        print(f"[sweep {time.monotonic() - t0:7.0f}s ${ledger.accrued(time.monotonic()):6.2f}] {msg}", flush=True)

    def stop_all(why):
        log(f"STOPPING: {why}")
        for name, (fc, _scratch) in list(live.items()):
            try:
                fc.cancel(terminate_containers=True)
            except Exception as e:  # noqa: BLE001 — stopping must go on
                log(f"cancel {name}: {type(e).__name__}: {e}")
            ledger.finish(name, time.monotonic())
            state[name] = "cancelled"
        live.clear()
        _app_stop(SWEEP_APP)

    stopped = {"done": False}

    def on_signal(signum, _frame):
        if not stopped["done"]:
            stopped["done"] = True
            stop_all(f"signal {signum}")
        sys.exit(130)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    rc = 0
    try:
        log(f"deploying {SWEEP_APP} (an image build: CPU only, a few cents)")
        env = dict(os.environ, K1_APP=SWEEP_APP)
        r = subprocess.run([MODAL_CLI, "deploy", os.path.join(HERE, "modal_grouped_k1.py")], env=env,
                           capture_output=True, text=True)
        print((r.stdout + r.stderr)[-1500:], flush=True)
        if r.returncode:
            raise SystemExit("modal deploy failed")
        while True:
            now = time.monotonic()
            if ledger.over(now):
                stop_all(f"the ledger ${ledger.accrued(now):.2f} passed the cap ${a.cap_usd}")
                stopped["done"] = True
                rc = 4
                break
            for name, (fc, scratch) in list(live.items()):
                try:
                    rep = fc.get(timeout=0)
                except TimeoutError:
                    continue
                except Exception as e:  # noqa: BLE001 — the call raised, timed out or its container died
                    cost = ledger.finish(name, time.monotonic())
                    state[name] = "failed"
                    del live[name]
                    with open(os.path.join(_dir(scratch), "FAILED.json"), "w") as f:
                        json.dump({"error": f"{type(e).__name__}: {e}", "collected": _now()}, f, indent=1)
                    log(f"{name}: FAILED {type(e).__name__}: {e} (${cost:.2f})")
                    continue
                cost = ledger.finish(name, time.monotonic())
                del live[name]
                _pull(_dir(scratch), rep)
                bad = [k for k, v in rep["steps"].items()
                       if v.get("killed_at_deadline") or v.get("skipped")] + (["volume probe"] if rep.get("aborted") else [])
                if bad and attempts[name] <= a.retries:
                    state[name] = "pending"
                    log(f"{name}: collected (${cost:.2f}) but {bad} did not finish: spawning again "
                        f"(the agreement steps resume from the volume)")
                else:
                    state[name] = "done"
                    log(f"{name}: collected (${cost:.2f}); {bad or 'every step ran'}")
            for name, c in todo.items():
                if state[name] != "pending":
                    continue
                if any(state[d] in ("failed", "cancelled", "skipped") for d in c.after):
                    state[name] = "skipped"
                    log(f"{name}: skipped (a call it needs did not finish)")
                    continue
                if any(state[d] != "done" for d in c.after):
                    continue
                if any(todo[n].function == c.function for n in live):
                    continue  # one container per function (max_containers=1)
                now = time.monotonic()
                if not ledger.may_start(c, now):
                    state[name] = "skipped"
                    log(f"{name}: NOT spawned, its worst case ${c.worst_usd():.2f} would pass the cap")
                    continue
                plans = [w for p in c.steps for w in SWEEP_EXPAND.get(p, [p])]
                scratch = f"{prefix}-{name}" + (f"-r{attempts[name] + 1}" if attempts[name] else "")
                fname = "cpu_run" if c.function == "cpu" else "gpu_run"
                fc = modal.Function.from_name(SWEEP_APP, fname).spawn(plans, scratch, c.model)
                with open(os.path.join(_dir(scratch), "call.json"), "w") as f:
                    json.dump({"call_id": fc.object_id, "function": fname, "plans": plans, "name": scratch,
                               "model": c.model, "spawned": _now()}, f, indent=1)
                live[name] = (fc, scratch)
                attempts[name] += 1
                ledger.start(name, c.rate(), now)
                state[name] = "running"
                log(f"{name}: spawned {fname}({plans}) {fc.object_id}")
            if not live and not any(v == "pending" for v in state.values()):
                break
            time.sleep(POLL_S)
        log("states: " + json.dumps(state))
    finally:
        if not stopped["done"]:
            stopped["done"] = True
            stop_all("the sweep is over" if not live else "leaving with calls outstanding")
        print(f"[sweep] results: {os.path.join(SCRATCH, 'out')}/{prefix}-*/ ; spend check: {MODAL_CLI} billing "
              f"report --for today -r h --show-resources (UTC days; the ledger above is an estimate)", flush=True)
    return rc or (0 if all(v == "done" for v in state.values()) else 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("spawn")
    s.add_argument("--plan", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--cpu", action="store_true", help="the CPU-only function (pack, report)")
    s.add_argument("--preemptible", action="store_true", help="with --cpu: cpu_pre_run, at the list rate")
    s.add_argument("--llama", action="store_true", help="the llama.cpp image's GPU function (plan llama)")
    s.add_argument("--again", action="store_true")
    s.add_argument("--model", default=MODEL, help="a menu model name (default: the K1 gate's)")
    s.add_argument("--card", choices=("a100", "l40s"), default="a100", help="the GPU functions' card")
    c = sub.add_parser("collect")
    c.add_argument("--name", required=True)
    c.add_argument("--wait", type=int, default=540)
    p = sub.add_parser("peek")
    p.add_argument("--name", required=True)
    p.add_argument("--lines", type=int, default=40)
    sub.add_parser("status")
    w = sub.add_parser("sweep", help="the 1.3.0 MoE sweep on one A100-80GB (bench/modal_moe_plan.py)")
    w.add_argument("--dry-run", action="store_true", help="print the plan and the estimate; spend nothing")
    w.add_argument("--cap-usd", type=float, default=None, help="hard dollar cap (required for a real run)")
    w.add_argument("--tier", choices=("core", "all"), default="all")
    w.add_argument("--models", default=None, help="comma-separated subset of the menu's MoE rows")
    w.add_argument("--retries", type=int, default=1, help="respawns of a call whose steps hit the deadline")
    w.add_argument("--prefix", default=None)
    k = sub.add_parser("cancel")
    k.add_argument("--name", required=True)
    a = ap.parse_args()
    return {"spawn": cmd_spawn, "collect": cmd_collect, "peek": cmd_peek, "status": cmd_status,
            "cancel": cmd_cancel, "sweep": cmd_sweep}[a.verb](a)


if __name__ == "__main__":
    sys.exit(main())
