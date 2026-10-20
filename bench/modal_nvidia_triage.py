"""NVIDIA performance triage on Modal: gulp's CUDA launch row, the
compressed arm's cost on gemma-4's ragged rows, and the stock arm's
container-to-container spread, on an L4, an H100 or an A100.

The image, the volumes and the step runner are bench/modal_cuda_graphs.py's
(the cuda environment resolved from the lock at image build, the checkout
mounted minus what git does not track, `drinkme-nvidia-speed` with the
Qwen3-8B snapshot and its sip/gulp packs, `drinkme-radix-27b` with the 27B
snapshot); this app adds `drinkme-gemma4-31b` (gemma-4-31B-it's snapshot,
and the sip pack `prep` cuts from it) at /volg. One app,
`drinkme-engineering-nvidia-triage-1016`, deployed once; each plan is a
spawned call collected by id, so a run outlives the local client:

    ~/.local/bin/modal deploy bench/modal_nvidia_triage.py
    PY=~/.local/share/uv/tools/modal/bin/python
    $PY bench/modal_nvidia_triage.py spawn --plan sweep8b --card L4 --out DIR
    $PY bench/modal_nvidia_triage.py collect --out DIR --wait 540
    $PY bench/modal_nvidia_triage.py status --out DIR

Plans (each a list of steps in one container; `--plan` takes several,
comma-separated):

  identity    probe.host_cpu / probe.gpu_state, nvidia-smi -q (clocks,
              performance, power, ECC), the topology, whether the driver
              restricts profiling counters and whether ncu is present
  sweep8b     bench/roofline_wall.py, then bench/parity_rotation.py over
              Qwen3-8B layers 0 and 18 + lm_head: gulp over tiles {1, 2, 4,
              row} x warps {1, 2, 4, 8}, sip at its CUDA row (trow/w4) as the
              in-session reference, the mc arm at M = 2, 4, 8
  graphsweep  bench/decode_step_profile.py's graph-mode sweep of gulp's
              launch row on the 8B (--sweep)
  stock       bench/decode_step_profile.py --arm stock on Qwen3-8B: the
              eager bench loop, the profiler's host and GPU time per step,
              eager-static against a CUDA graph
  twinragged  bench/radix_twin_bitpin.py --no-real over its fixtures and
              synthetic ragged widths (gemma-4-31B's and -12B's C = 5376
              and 3840, Qwen2.5-7B's 3584 and 18944), at the shipped decoder
              selection and with radix_ops._decoder made to give ragged rows
              the lean decoders (the experiment, patched in-process)
  abbench     `drinkme bench --pack-dir --no-spec` once per --arms entry
              (an env per arm, --arm-env), in order, on --model/--profile
  gemmabench  `drinkme bench --model gemma-4-31B-it --pack-dir
              /volg/packs/gemma-4-31B-it-sip --no-spec` once per --arms entry;
              the arm `before` runs it with radix_ops._decoder told no
              ragged row is aligned (BEFORE_PY)
  gemmalean   bench/radix_lean_gate.py over the gemma pack (and its selftest)
  twingate    bench/radix_twin_bitpin.py as shipped (+ its selftest)
  codecgates  bench/radix_gemv_bitpin.py, radix_mc_bitpin.py (synthetic and
              --pack-dir on the 8B sip pack), radix_schedule_bitpin.py, with
              their selftests
  ncu         (card H100-ncu: the ncu_image) Nsight Compute's full set over one
              launch each of the radix M=1 GEMV, gulp and sip, on Qwen3-8B
              layer 0's gate, k and down projections and the twin (NCU_PY)
  qwen4b      the twin gate at Qwen3-4B's and Muse-Glimmer-30B's widths, then
              Qwen3-4B packed in the container and benched once per --arms
              entry (`before`: BEFORE_PY)
  prep        CPU only: `drinkme pack --sip` of gemma-4-31B-it onto /volg,
              then `drinkme verify`

Every step is killed 150 s before the container timeout so the function
returns receipts; run_steps also writes them to the 8B volume under
cg-out/<name>. Verdicts come from the printed lines, never exit codes.
"""

import datetime
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
# locally this file sits beside modal_cuda_graphs.py; in the container Modal
# mounts the entry module at /root/ and the checkout at /root/drinkme
sys.path.insert(0, HERE)
sys.path.insert(0, "/root/drinkme/bench")
import modal_cuda_graphs as cg  # noqa: E402

APP_NAME = "drinkme-engineering-nvidia-triage-1016"
app = modal.App(APP_NAME)
REPO = cg.REPO
PY = cg.PY
OUT = cg.OUT_DIR
VOLG_PATH = "/volg"
volg = modal.Volume.from_name("drinkme-gemma4-31b", create_if_missing=False)
VOLUMES = {**cg.VOLUMES, VOLG_PATH: volg}
GEMMA = ("gemma-4-31B-it", f"{VOLG_PATH}/hf", f"{VOLG_PATH}/packs/gemma-4-31B-it-sip")

# "H100!": exactly an H100 (Modal otherwise may hand out an H200); "A100-80GB"
# draws SXM4 or PCIe silicon, which the record's gpuInfo names
SHAPES = {
    "L4": {"gpu": "L4", "memory": 32 * 1024, "cpu": 8, "timeout": 3600, "witness": "L4"},
    "H100": {"gpu": "H100!", "memory": 96 * 1024, "cpu": 16, "timeout": 3600, "witness": "H100"},
    "A100": {"gpu": "A100-80GB", "memory": 32 * 1024, "cpu": 8, "timeout": 2400, "witness": "A100"},
}
# run_steps reads its card's witness from modal_cuda_graphs.SHAPES
for _card, _shape in SHAPES.items():
    cg.SHAPES.setdefault(_card, _shape)

SNAP8 = cg.SNAPSHOTS["Qwen3-8B"]
PACK8 = {p: cg.pack_dir("Qwen3-8B", p) for p in cg.PROFILES}
PARITY_ENV = {"DRINKME_PARITY_PACK_SIP": PACK8["sip"], "DRINKME_PARITY_PACK_GULP": PACK8["gulp"],
              "DRINKME_PARITY_SNAPSHOT": SNAP8, "HF_HOME": f"{cg.VOL_PATH}/hf"}

IDENTITY_PY = (
    "import json, subprocess; from drinkme import probe; "
    "print('HOST_CPU', json.dumps(probe.host_cpu())); print('GPU_STATE', json.dumps(probe.gpu_state()))")
IDENTITY_SH = (
    "nvidia-smi -q -d CLOCK,PERFORMANCE,POWER,ECC | head -150; nvidia-smi topo -m; "
    "grep -i -E 'RmProfilingAdminOnly|NVreg' /proc/driver/nvidia/params | head -20; "
    "(command -v ncu nsys || echo 'no ncu/nsys on PATH'); uname -a; cat /proc/cmdline 2>/dev/null | head -c 300; echo")

# the twin gate with gemma-4's and Qwen2.5-7B's ragged widths in place of its
# synthetic set (R does not change the CUDA row: every class shares one row
# per family), at the shipped decoder selection, or (LEAN_RAGGED=1) with
# radix_ops._decoder told every row is whole-block, so ragged rows get the
# lean decoders. The decoded bits are the scheduled decoder's either way
# (bench/radix_lean_interp.py); the gate says whether the GEMV stays bitwise
# the twin's and, per mismatch, whether fp fusion off makes it so.
TWIN_RAGGED_PY = """
import os, sys
sys.argv = ["bench/radix_twin_bitpin.py", "--no-real", "--profiles", "sip", "gulp", "--json", os.environ["TWIN_JSON"]]
sys.path[:0] = ["src", "bench"]
import radix_twin_bitpin as T
from drinkme.codec import radix_ops as O
T.REAL_WIDTHS = {"gemma-4-31b": ((2048, 5376),), "gemma-4-12b": ((2048, 3840),),
                 "qwen2.5-7b": ((2048, 3584), (2048, 18944))}
if os.environ.get("LEAN_RAGGED") == "1":
    shipped = O._decoder
    O._decoder = lambda widths, whole_blocks=True: shipped(tuple(widths), True)
    print("LEAN_RAGGED: ragged rows take the lean decoders", flush=True)
rc = T.main()
sys.stdout.flush()
os._exit(rc)
"""


# `drinkme bench` with radix_ops._decoder told no ragged row is aligned: the
# decoder selection before aligned ragged rows took the lean decoders (the
# `before` arm of gemmabench, in-process, so every arm of the run has it)
BEFORE_PY = """
import sys
from drinkme.codec import radix_ops as O
shipped = O._decoder
O._decoder = lambda widths, whole_blocks=True, aligned=False: shipped(tuple(widths), whole_blocks, False)
print("BEFORE: ragged rows keep the scheduled decoder", flush=True)
from drinkme.cli import main
sys.exit(main(sys.argv[1:]))
"""


# Nsight Compute in modal_cuda_graphs.py's environment: its recipe with NVIDIA's
# Debian 12 repository and the newest nsight-compute package before the
# checkout mount (Modal's driver here does not restrict profiling counters:
# /proc/driver/nvidia/params RmProfilingAdminOnly: 0)
ncu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "g++")
    .run_commands(
        "curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb"
        " -o /tmp/keyring.deb && dpkg -i /tmp/keyring.deb && apt-get update"
        " && pkg=$(apt-cache pkgnames nsight-compute- | grep -E '^nsight-compute-[0-9]' | sort -V | tail -1)"
        " && echo installing $pkg && apt-get install -y --no-install-recommends $pkg"
        " && ln -sf $(ls -d /opt/nvidia/nsight-compute/*/ | sort -V | tail -1)ncu /usr/local/bin/ncu && ncu --version")
    .run_commands("curl -LsSf https://astral.sh/uv/install.sh | sh")
    .env({"UV_PROJECT_ENVIRONMENT": cg.VENV})
    .add_local_file(f"{REPO}/pyproject.toml", f"{cg.LOCK_DIR}/pyproject.toml", copy=True)
    .add_local_file(f"{REPO}/uv.lock", f"{cg.LOCK_DIR}/uv.lock", copy=True)
    .add_local_file(f"{REPO}/README.md", f"{cg.LOCK_DIR}/README.md", copy=True)
    .add_local_file(f"{REPO}/LICENSE", f"{cg.LOCK_DIR}/LICENSE", copy=True)
    .add_local_file(f"{REPO}/lexicons/wtf.petrichor.drinkme.measurement.json",
                    f"{cg.LOCK_DIR}/lexicons/wtf.petrichor.drinkme.measurement.json", copy=True)
    .run_commands(
        f"mkdir -p {cg.LOCK_DIR}/src/drinkme && touch {cg.LOCK_DIR}/src/drinkme/__init__.py",
        # THE BARE `uv sync` OF A DISPOSABLE IMAGE BUILD (bench/modal_radix.py)
        f"cd {cg.LOCK_DIR} && /root/.local/bin/uv sync --frozen --no-default-groups --group cuda",
        f"{cg.VENV}/bin/python -c 'import torch, triton; print(torch.__version__, triton.__version__)'",
    )
    .add_local_dir(REPO, remote_path=cg.REMOTE_REPO, ignore=cg.MOUNT_IGNORE)
)

# one profiled launch per (arm, tensor) after a warm-up launch: the radix
# M=1 GEMV at its table row, gulp (DECODER 5) and sip (the lean sip
# decoder) on Qwen3-8B layer 0's gate, k and down projections, and the twin
# (RAW=True) over gate_proj at each profile's row; NVTX names each
NCU_PY = """
import sys, torch
sys.path[:0] = ["src", "bench"]
import numpy as np
import parity_common as pc
from drinkme.codec import radix_ops as O
from drinkme.codec.swap import to_device_radix, to_device_twin
names = ["model.layers.0.mlp.gate_proj", "model.layers.0.self_attn.k_proj", "model.layers.0.mlp.down_proj"]
def run(label, p, C):
    x = torch.randn(C, device="cuda", dtype=torch.bfloat16)
    O.gemv_fused(p, x, None, torch.bfloat16); torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(label); O.gemv_fused(p, x, None, torch.bfloat16); torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    print("PROFILED", label, p.get("rx_launch"), flush=True)
for arm in ("gulp", "sip"):
    packs = pc.load_pack_dicts(pc.PACKS[arm], names)
    for n in names:
        p = to_device_radix(packs[n], "cuda")
        run(f"{arm}:{pc.short(n)}", p, int(p["C"]))
    W = torch.from_numpy(pc.source_bits(names[0]).view(np.int16).copy()).view(torch.bfloat16)
    tw = to_device_twin(W, packs[names[0]]["widths"], "cuda")
    tw["rx_launch"] = to_device_radix(packs[names[0]], "cuda")["rx_launch"]
    run(f"twin@{arm}:{pc.short(names[0])}", tw, int(W.shape[1]))
"""


def ncu_steps() -> list:
    rep = f"{OUT}/gemv"
    return [("ncu --version", ["sh", "-c", "ncu --version; ls /opt/nvidia/nsight-compute"], {}),
            ("ncu profile", ["ncu", "--set", "full", "--nvtx", "--kernel-name", "regex:^_gemv", "--clock-control", "none",
                             "--launch-skip", "0", "--launch-count", "64", "-f", "-o", rep, PY, "-c", NCU_PY], PARITY_ENV),
            ("ncu details", ["sh", "-c", f"ncu --import {rep}.ncu-repz --page details --print-units base --print-nvtx-rename kernel"
                                         f" > {OUT}/gemv_details.txt; wc -l {OUT}/gemv_details.txt;"
                                         f" ncu --import {rep}.ncu-repz --page raw --csv > {OUT}/gemv_raw.csv; wc -c {OUT}/gemv_raw.csv;"
                                         f" head -c 400 {OUT}/gemv_details.txt; rm -f {rep}.ncu-repz"], {})]


# the twin gate at the widths of the other menu models whose rows are ragged
# and 8-aligned (the lean decoders take them on CUDA): Qwen3-4B's 2560 and
# 9728, Muse-Glimmer-30B's 6656 and 19968
TWIN_WIDTHS_PY = """
import os, sys
sys.argv = ["bench/radix_twin_bitpin.py", "--no-real", "--profiles", "sip", "gulp", "--json", os.environ["TWIN_JSON"]]
sys.path[:0] = ["src", "bench"]
import radix_twin_bitpin as T
T.REAL_WIDTHS = {"qwen3-4b": ((2560, 2560), (2560, 9728)), "muse-glimmer-30b": ((2048, 6656), (2048, 19968))}
rc = T.main()
sys.stdout.flush()
os._exit(rc)
"""


def qwen4b_steps(arms: list) -> list:
    """Qwen3-4B (every row ragged: C = 2560, 9728): the twin gate at its and
    Glimmer's widths, the sip pack cut in the container from the hub, then
    `drinkme bench --pack-dir --no-spec` once per arm (`before`: BEFORE_PY)."""
    pd, hf = "/root/p4b", "/root/hf"
    e = {"HF_HOME": hf, "HF_HUB_OFFLINE": "0"}
    steps = [("twin gate (4B, Glimmer widths)", [PY, "-c", TWIN_WIDTHS_PY], {"TWIN_JSON": f"{OUT}/twin_widths.json"}),
             ("drinkme pack Qwen3-4B --sip", ["uv", "run", "--no-sync", "drinkme", "pack", "--model", "Qwen3-4B", "--sip",
                                              "-o", pd, "--replace"], {**e, "OMP_NUM_THREADS": "8"})]
    for i, arm in enumerate(arms):
        argv = ["bench", "--model", "Qwen3-4B", "--pack-dir", pd, "--no-spec", "-o", f"{OUT}/bench_4b_{arm}_{i}.json"]
        cmd = [PY, "-c", BEFORE_PY, *argv] if arm == "before" else ["uv", "run", "--no-sync", "drinkme", *argv]
        steps.append((f"drinkme bench 4B ({arm} #{i})", cmd, {**e, "DRINKME_BENCH_WARMUP": "1"}))
    return steps


def identity_steps() -> list:
    return [("identity (probe)", [PY, "-c", IDENTITY_PY], {"PYTHONPATH": "src"}),
            ("identity (nvidia-smi)", ["sh", "-c", IDENTITY_SH], {})]


def sweep8b_steps(passes: int = 20, repeats: int = 3) -> list:
    return [
        ("wall", [PY, "bench/roofline_wall.py", f"{OUT}/wall.json"], {}),
        ("rotation gulp grid", [PY, "bench/parity_rotation.py", "--json", f"{OUT}/rotation.json",
                                "--wall", f"{OUT}/wall.json", "--layers", "0", "18", "--lm-head",
                                "--passes", str(passes), "--repeats", str(repeats),
                                "--tiles", "1", "2", "4", "0", "--warps", "1", "2", "4", "8",
                                "--radix-arms", "sip", "gulp", "--grid-arms", "gulp",
                                "--fixed-configs", "sip=trow/w4",
                                "--mc-Ms", "2", "4", "8", "--mc-configs", "t1/w2", "t1/w1", "t1/w4", "t1/w8",
                                "--primer"], PARITY_ENV),
    ]


def graphsweep_steps(specs: list) -> list:
    return cg.sweep_steps("Qwen3-8B", {}, specs, "gulp")


def stock_steps(tag: str = "") -> list:
    return [(f"stock profile{tag}", [PY, "bench/decode_step_profile.py", "--model", "Qwen3-8B", "--arm", "stock",
                                     "--json", f"{OUT}/stock{tag}.json", "--no-naive"], cg.model_env("Qwen3-8B"))]


def twinragged_steps() -> list:
    return [(f"twin gate ragged ({label})", [PY, "-c", TWIN_RAGGED_PY],
             {"TWIN_JSON": f"{OUT}/twin_ragged_{label}.json", "LEAN_RAGGED": flag})
            for label, flag in (("shipped", "0"), ("lean", "1"))]


def twingate_steps() -> list:
    """bench/radix_twin_bitpin.py as shipped (every profile, its fixtures and
    synthetic widths, the real Qwen3-8B tensors off both packs), then its
    selftest (must FAIL)."""
    g = f"{OUT}/gates"
    return [("mkdir gates", ["mkdir", "-p", g], {}),
            ("twin gate", [PY, "bench/radix_twin_bitpin.py", "--json", f"{g}/twin.json"], PARITY_ENV),
            ("twin gate selftest", [PY, "bench/radix_twin_bitpin.py", "--fixtures-only", "--selftest",
                                    "--json", f"{g}/twin_selftest.json"], PARITY_ENV)]


def codecgates_steps() -> list:
    """The codec gates (docs/checks.md): bench/radix_gemv_bitpin.py,
    radix_mc_bitpin.py (synthetic, and on the 8B sip pack) and
    radix_schedule_bitpin.py, each followed by its selftest where it has one
    (must FAIL)."""
    g = f"{OUT}/gates"
    steps = [("mkdir gates", ["mkdir", "-p", g], {})]
    for script, flags in (("radix_gemv_bitpin", ()), ("radix_mc_bitpin", ()),
                          ("radix_mc_bitpin", ("--pack-dir", PACK8["sip"])), ("radix_schedule_bitpin", ())):
        tag = script + ("_pack" if flags else "")
        steps.append((f"gate {tag}", [PY, f"bench/{script}.py", *flags, "--json", f"{g}/{tag}.json"], PARITY_ENV))
        if not flags:
            steps.append((f"gate {tag} selftest", [PY, f"bench/{script}.py", "--selftest",
                                                   "--json", f"{g}/{tag}_selftest.json"], PARITY_ENV))
    return steps


def abbench_steps(model: str, profile: str, arms: list, arm_env: dict) -> list:
    e = cg.model_env(model)
    pd = cg.pack_dir(model, profile)
    return [(f"drinkme bench ({arm} #{i})", ["uv", "run", "--no-sync", "drinkme", "bench", "--model", model,
                                             "--pack-dir", pd, "--no-spec", "-o", f"{OUT}/bench_{arm}_{i}.json"],
             {**e, "DRINKME_BENCH_WARMUP": "1", **arm_env.get(arm, {})})
            for i, arm in enumerate(arms)]


def gemmabench_steps(arms: list, arm_env: dict) -> list:
    """gemma over a merged HF cache (the 8B's snapshot and gemma's): bench's
    menu stops at no-ratio-model-fits unless it can size a ratio model from
    the local cache, and --no-gemma (the license probe needs the network)
    leaves gemma off the menu, so the 8B is that model; --model still names
    gemma."""
    name, hf, pd = GEMMA
    merged = cg.MERGED_HF
    link = ("merged HF cache", ["sh", "-c", f"mkdir -p {merged}/hub && ln -sf {cg.VOL_PATH}/hf/hub/models--* "
                                            f"{hf}/hub/models--* {merged}/hub/ && ls -l {merged}/hub"], {})
    steps = [link]
    for i, arm in enumerate(arms):
        argv = ["bench", "--model", name, "--pack-dir", pd, "--no-spec", "--no-gemma",
                "-o", f"{OUT}/bench_gemma_{arm}_{i}.json"]
        cmd = [PY, "-c", BEFORE_PY, *argv] if arm == "before" else ["uv", "run", "--no-sync", "drinkme", *argv]
        steps.append((f"drinkme bench gemma ({arm} #{i})", cmd,
                      {"HF_HOME": merged, "DRINKME_BENCH_WARMUP": "1", **arm_env.get(arm, {})}))
    return steps


def gemmalean_steps() -> list:
    """bench/radix_lean_gate.py on the gemma pack: every radix tensor's lean
    decode and GEMV (M=1, mc) against the scheduled decoder's, bitwise, the
    checkpoint's bits on a sample, and each decoder's GEMV time per shape
    class (its selftest first: must FAIL)."""
    name, hf, pd = GEMMA
    e = {"HF_HOME": hf}
    return [("mkdir gates", ["mkdir", "-p", f"{OUT}/gates"], {}),
            ("lean gate gemma selftest", [PY, "bench/radix_lean_gate.py", "--model", name, "--pack-dir", pd,
                                          "--limit", "2", "--no-timing", "--selftest",
                                          "--json", f"{OUT}/gates/lean_gemma_selftest.json"], e),
            ("lean gate gemma", [PY, "bench/radix_lean_gate.py", "--model", name, "--pack-dir", pd,
                                 "--seconds", "2.5", "--json", f"{OUT}/gates/lean_gemma.json"], e)]


def _gpu(card: str):
    s = SHAPES[card]
    return app.function(image=cg.image, gpu=s["gpu"], cpu=s["cpu"], memory=s["memory"], timeout=s["timeout"],
                        volumes=VOLUMES)


@_gpu("L4")
def gpu_L4(steps: list, name: str = "") -> dict:
    return cg.run_steps("L4", steps, SHAPES["L4"]["timeout"], name)


@_gpu("H100")
def gpu_H100(steps: list, name: str = "") -> dict:
    return cg.run_steps("H100", steps, SHAPES["H100"]["timeout"], name)


@_gpu("A100")
def gpu_A100(steps: list, name: str = "") -> dict:
    return cg.run_steps("A100", steps, SHAPES["A100"]["timeout"], name)


@app.function(image=ncu_image, gpu="H100!", cpu=8, memory=64 * 1024, timeout=1800, volumes=VOLUMES)
def ncu_H100(steps: list, name: str = "") -> dict:
    return cg.run_steps("H100", steps, 1800, name)


@app.function(image=cg.image, cpu=32, memory=128 * 1024, timeout=3600, volumes=VOLUMES)
def prep_gemma() -> dict:
    name, hf, pd = GEMMA
    os.makedirs(os.path.dirname(pd), exist_ok=True)
    steps = []
    if not os.path.exists(os.path.join(pd, "meta.json")):
        steps.append(("drinkme pack --sip", ["uv", "run", "--no-sync", "drinkme", "pack", "--model", name, "--sip",
                                             "-o", pd, "--replace"], {"OMP_NUM_THREADS": "32", "HF_HOME": hf}))
    steps.append(("drinkme verify", ["uv", "run", "--no-sync", "drinkme", "verify", "--pack-dir", pd],
                  {"HF_HOME": hf}))
    rep = cg.run_steps(None, steps, 3600, "prep_gemma-4-31B-it-sip")
    volg.commit()
    rep["du"] = subprocess.run(["du", "-sb", pd], capture_output=True, text=True).stdout.strip()
    return rep


# ------------------------------------------------------------ local side --

FUNCS = {"L4": "gpu_L4", "H100": "gpu_H100", "A100": "gpu_A100", "H100-ncu": "ncu_H100"}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def build_steps(a) -> list:
    arm_env = json.loads(a.arm_env) if a.arm_env else {}
    steps = []
    for plan in a.plan.split(","):
        if plan == "identity":
            steps += identity_steps()
        elif plan == "sweep8b":
            steps += sweep8b_steps(a.passes, a.repeats)
        elif plan == "graphsweep":
            steps += graphsweep_steps(a.sweep.split())
        elif plan == "stock":
            steps += stock_steps(a.tag)
        elif plan == "twinragged":
            steps += twinragged_steps()
        elif plan == "abbench":
            steps += abbench_steps(a.model, a.profile, a.arms.split(","), arm_env)
        elif plan == "gemmabench":
            steps += gemmabench_steps(a.arms.split(","), arm_env)
        elif plan == "gemmalean":
            steps += gemmalean_steps()
        elif plan == "twingate":
            steps += twingate_steps()
        elif plan == "codecgates":
            steps += codecgates_steps()
        elif plan == "ncu":
            steps += ncu_steps()
        elif plan == "qwen4b":
            steps += qwen4b_steps(a.arms.split(","))
        else:
            raise SystemExit(f"unknown plan {plan!r}")
    return steps


def spawn(a) -> int:
    os.makedirs(a.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    if a.plan == "prep":
        fn = modal.Function.from_name(APP_NAME, "prep_gemma")
        fc = fn.spawn()
        rec = {"call_id": fc.object_id, "function": "prep_gemma", "plan": "prep", "spawned": _now(),
               "commit": _commit(), "name": f"prep_{stamp}"}
    else:
        steps = build_steps(a)
        name = f"{a.plan.replace(',', '+')}_{a.card}{'_' + a.tag if a.tag else ''}_{stamp}"
        fn = modal.Function.from_name(APP_NAME, FUNCS[a.card])
        fc = fn.spawn(steps, name)
        rec = {"call_id": fc.object_id, "function": FUNCS[a.card], "card": a.card, "plan": a.plan, "name": name,
               "spawned": _now(), "commit": _commit(), "steps": steps}
    path = os.path.join(a.out, f"{rec['name']}.call.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[triage] spawned {rec['function']} {rec['name']} -> {fc.object_id} · {path}", flush=True)
    return 0


def _calls(out: str) -> list:
    return sorted(os.path.join(out, n) for n in os.listdir(out) if n.endswith(".call.json"))


def collect(a) -> int:
    pending = 0
    for cpath in _calls(a.out):
        rec = json.load(open(cpath))
        stem = cpath[:-len(".call.json")]
        if os.path.exists(stem + ".meta.json") or os.path.exists(stem + ".FAILED.json"):
            continue
        if a.name and rec["name"] != a.name:
            continue
        fc = modal.FunctionCall.from_id(rec["call_id"])
        try:
            rep = fc.get(timeout=a.wait)
        except TimeoutError:
            print(f"[triage] {rec['name']}: still running ({_now()}, spawned {rec['spawned']})", flush=True)
            pending += 1
            continue
        except Exception as e:  # noqa: BLE001 — the function raised, timed out or died
            with open(stem + ".FAILED.json", "w") as f:
                json.dump({"error": f"{type(e).__name__}: {e}", "call": rec, "collected": _now()}, f, indent=1)
            print(f"[triage] {rec['name']}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        files = rep.pop("files", {}) or {}
        with open(stem + ".log", "w") as f:
            f.write(rep.pop("log", "") or "")
        for rel, text in files.items():
            with open(f"{stem}__{rel.replace('/', '__')}", "w") as f:
                f.write(text)
        with open(stem + ".meta.json", "w") as f:
            json.dump({**rep, "files": sorted(files), "call": rec, "collected": _now()}, f, indent=1)
        print(f"[triage] {rec['name']}: collected · steps {json.dumps(rep.get('steps'))} · host "
              f"{json.dumps(rep.get('host_cpu'))} · nvidia-smi {rep.get('nvidia_smi')!r} · wall {rep.get('wall_s')} s"
              + (f" · ERROR {rep['error']}" if rep.get("error") else ""), flush=True)
    return 3 if pending else 0


def status(a) -> int:
    for cpath in _calls(a.out):
        rec = json.load(open(cpath))
        stem = cpath[:-len(".call.json")]
        state = ("collected" if os.path.exists(stem + ".meta.json")
                 else "FAILED" if os.path.exists(stem + ".FAILED.json") else None)
        if state is None:
            try:
                modal.FunctionCall.from_id(rec["call_id"]).get(timeout=0)
                state = "done, not collected"
            except TimeoutError:
                state = "running"
            except Exception as e:  # noqa: BLE001
                state = f"raised {type(e).__name__}"
        print(f"{rec['name']:60s} {rec['call_id']} spawned {rec['spawned']} · {state}", flush=True)
    return 0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    sp = sub.add_parser("spawn")
    sp.add_argument("--plan", required=True)
    sp.add_argument("--card", choices=sorted(FUNCS), default="L4")
    sp.add_argument("--out", required=True)
    sp.add_argument("--tag", default="")
    sp.add_argument("--passes", type=int, default=20)
    sp.add_argument("--repeats", type=int, default=3)
    sp.add_argument("--sweep", default="t1/w2 t1/w4 t2/w2 t2/w4 t4/w4 trow/w4 trow/w8",
                    help="graph-sweep launch specs (the table row is always timed first)")
    sp.add_argument("--model", default="Qwen3-8B")
    sp.add_argument("--profile", default="gulp")
    sp.add_argument("--arms", default="")
    sp.add_argument("--arm-env", default="", help='JSON {arm: {VAR: value}}')
    co = sub.add_parser("collect")
    co.add_argument("--out", required=True)
    co.add_argument("--wait", type=int, default=30)
    co.add_argument("--name", default="")
    st = sub.add_parser("status")
    st.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"spawn": spawn, "collect": collect, "status": status}[a.verb](a)


if __name__ == "__main__":
    raise SystemExit(main())
