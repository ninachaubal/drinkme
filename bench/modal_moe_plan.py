"""The plan, the price model and the spend cap of the 1.3.0 MoE CUDA sweep
(`bench/modal_grouped_k1.py sweep`). No modal import: the driver imports this,
the CPU suite tests it (tests/test_modal_moe_plan.py), and
`python bench/modal_moe_plan.py --dry-run` prints the plan with nothing
deployed and nothing spent.

WHAT RUNS. For each MoE row of the menu (MODELS below; the suite holds the
list to src/drinkme/suggest.py), in this order on ONE card:

  cpu  pack       `drinkme pack --sip` from a hub download onto the volume
       verify     `drinkme verify --pack-dir P --upstream`: every source
                  weight file rebuilt from the pack and hashed against the
                  Hub's sha256 (bit-exact; the printed MATCH lines are the
                  verdict, not the exit status), and the model's licence
                  file present in the pack (OpenMDW-1.1 and Apache-2.0 both
                  require a distribution to retain it)
  gpu  bench      `drinkme bench --model M --pack-dir P`: decode AND prefill
                  of the stock arm, the twin and the compressed arm, at the
                  card's defaults (on CUDA: no fusion, eager decode, 16 tok/s
                  on Qwen3-30B in the K1 run)
  gpu  bench-fused the same with every fusion forced on (DRINKME_FUSED_*=1):
                  the number a CUDA default for the fusions would be judged on
  gpu  parity     bench/moe_agreement.py: the BF16 reference and both floors,
                  then the compressed arm at the card's serve defaults, then
                  the same arm with every fusion forced on (DRINKME_FUSED_*=1,
                  off by default on CUDA), judged against the floors; for
                  Lightning also the arm with Mamba2 prefill through FLA
                  (DRINKME_MAMBA_PREFILL=fla, off by default off ROCm)
  gpu  k1         (tier k1, the families the grouped route was NOT gated on
                  for sm80: everything but qwen3_moe) the crossover, the
                  prefill A/B, the grouped arm and its served twin
  gpu  bitpin     once, with the first model: the experts twin bitpin and the
                  grouped selftest, which must print FAIL

THE CARD. A100-80GB, not H100: the biggest MoE row (Qwen3.6-35B-A3B and
Ornith-1.5-35B-A3B, 71.9 GB BF16) fits the 80 GB part with the stock arm, an
H100 has the same 80 GB at $3.95/h against $2.50/h, and sm80 is the target
the grouped route's K1 gate was accepted on, so a family that passes joins
swap_experts.GROUPED_TARGET_FAMILIES["sm80"] with evidence from the same
silicon. H100 (sm90) would need its own entry in every table, so it is a
later sweep. Pin it exactly ("H100!" if it is ever used: "H100" becomes an
H200). "A100-80GB" still hands out two SKUs (PCIe and SXM4; machine note
10-27): every call records nvidia-smi, and a comparison is within one SKU.
The stock arm of a 71.9 GB row leaves ~13 GB of the card; a refusal with the
fit arithmetic printed is a legitimate outcome, and the next card up is an
H200 (141 GB).

THE PRICES (modal.com/pricing as saved 2026-12-06, per second): A100 80 GB
$0.000747; H100 $0.001192 (H200 $0.001386, RTX PRO 6000 $0.000942, L40S
$0.000553 for the record); CPU $0.0000131 a physical core; memory
$0.00000222 a GiB. The 2026-10-30 read had the A100 at $0.000694, so a
ledger on it under-counts today's bill by about 8% on the GPU. CPU and memory bill ON TOP of the GPU, on
max(requested, used). The listed prices are PREEMPTIBLE; non-preemptible
execution is 3x, and for CPU and memory ("a 3x multiplier is applied to the
CPU and Memory list price for non-preemptible resources"). Modal refuses
nonpreemptible=True on a GPU function (modal 1.5.5, 2026-10-27), so a GPU
call is at the list rate and the pack function (CPU only, nonpreemptible) is
at 3x on its CPU and memory. Region pinning would be 1.15-1.75x (not used).

THE CAP. `--cap-usd` is required for a real run. The ledger accrues every
call's wall clock (spawn to collection, plus a startup allowance) at its rate
above; a call is not spawned when the ledger plus that call's worst case (its
whole timeout) would pass the cap; a running sweep whose ledger passes the cap
cancels its calls with their containers and stops the app. It is an estimate
from the clock and the list prices, not the bill: read `modal billing report`
afterwards (the sweep prints the command).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

GPU = "A100-80GB"
# $ per second, modal.com/pricing as saved 2026-12-06
PRICE_GPU = {"A100-80GB": 0.000747, "H100!": 0.001192, "H200": 0.001386, "L40S": 0.000553}
PRICE_CPU_CORE = 0.0000131
PRICE_GIB = 0.00000222
NONPREEMPTIBLE = 3.0  # on CPU and memory; not available on a GPU function
TIMEOUT = 3600  # every call's; the worst case of one call
STARTUP_S = 120  # image pull, volume mount and loading, billed beyond the steps
GPU_CALL = {"cpu": 8, "mem_gib": 48}   # bench/modal_grouped_k1.py gpu_run
CPU_CALL = {"cpu": 16, "mem_gib": 64}  # cpu_run


def rate_gpu_call(gpu: str = GPU) -> float:
    return PRICE_GPU[gpu] + GPU_CALL["cpu"] * PRICE_CPU_CORE + GPU_CALL["mem_gib"] * PRICE_GIB


def rate_cpu_call() -> float:
    return NONPREEMPTIBLE * (CPU_CALL["cpu"] * PRICE_CPU_CORE + CPU_CALL["mem_gib"] * PRICE_GIB)


@dataclass(frozen=True)
class Model:
    name: str         # the menu name (suggest.py)
    family: str       # the experts' config.model_type
    bf16_gb: float
    k1_gated: bool    # the grouped route's sm80 gate already covers the family
                      # (a family also counts once an earlier row of the sweep gated it)


# the MoE rows of the menu, in run order: the family already gated on sm80
# first (its bench is the one with a K1 receipt to compare), then the rest
# Menu MoE rows deliberately left out of the CUDA sweep, each with its reason. The suite holds
# MODELS + NOT_SWEPT to exactly the menu's MoE rows, so a new row has to be placed on purpose.
NOT_SWEPT = {
    "Marco-Nano-Instruct": "the mlx MoE bring-up vehicle (not auto_eligible); qwen3_moe on CUDA is covered by Qwen3-30B-A3B",
}

MODELS = (
    Model("Qwen3-30B-A3B-Instruct-2507", "qwen3_moe", 61.1, True),
    Model("NVIDIA-Nemotron-3.5-Lightning-30B-A3B", "nemotron_h", 65.8, False),
    Model("Qwen3.6-35B-A3B", "qwen3_5_moe", 71.9, False),
    Model("Ornith-1.5-35B-A3B", "qwen3_5_moe", 71.9, False),
)
REFERENCE_GB = 61.1  # the K1 gate's model, whose step times anchor the table

# seconds at REFERENCE_GB, scaled by size; anchors are the K1 CUDA run's
# (2026-10-27): pack 519 s download + pack,
# agree1 3080 s (reference, floors, twin, a grouped arm), agree2c 1521 s
# (two arms and a twin), agree3 2314 s (eager floor, prefill A/B, crossover,
# route); the bench and verify times have no CUDA receipt and are guesses
# marked as such in the plan
STEP_S = {"pack": 520, "verify": 600, "licence": 5, "identity": 60, "bench": 1800, "bench-fused": 1800,
          "parity-ref": 2400, "parity-arm": 1300, "parity-mamba": 800, "k1": 2500, "bitpin": 700}


@dataclass
class Call:
    name: str
    function: str      # "cpu" | "gpu"
    model: str
    steps: tuple       # plan words the driver runs in order
    est_s: float
    guessed: bool = False
    after: tuple = ()  # call names that must be collected first

    def rate(self, gpu: str = GPU) -> float:
        return rate_cpu_call() if self.function == "cpu" else rate_gpu_call(gpu)

    def est_usd(self, gpu: str = GPU) -> float:
        return (self.est_s + STARTUP_S) * self.rate(gpu)

    def worst_usd(self, gpu: str = GPU) -> float:
        return TIMEOUT * self.rate(gpu)


def _short(model: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in model.lower()).strip("-")[:40]


def calls(models=MODELS, tier: str = "all") -> list[Call]:
    """Every call of the sweep in dispatch order. Tier "core" is the pack,
    verify, bench and parity of each model at the card's serve defaults;
    "all" adds the K1 gates for the families not yet gated on sm80 and the
    bitpin once."""
    if tier not in ("core", "all"):
        raise ValueError(f"tier {tier!r}: core or all")
    out: list[Call] = []
    first = True
    gated = {m.family for m in MODELS if m.k1_gated}  # plus each family as its row runs
    for m in models:
        s = m.bf16_gb / REFERENCE_GB
        tag = _short(m.name)
        cpu = Call(f"{tag}-cpu", "cpu", m.name, ("pack", "verify", "licence"),
                   (STEP_S["pack"] + STEP_S["verify"] + STEP_S["licence"]) * s, True)
        a = Call(f"{tag}-bench", "gpu", m.name, ("identity", "bench"),
                 (STEP_S["identity"] + STEP_S["bench"]) * s, True, (cpu.name,))
        f = Call(f"{tag}-bench-fused", "gpu", m.name, ("bench-fused",), STEP_S["bench-fused"] * s, True,
                 (cpu.name,))
        b = Call(f"{tag}-parity-ref", "gpu", m.name, ("parity-ref",), STEP_S["parity-ref"] * s, False,
                 (cpu.name,))
        mamba = m.family == "nemotron_h"  # the Mamba2 trees: FLA prefill is a route of its own
        c = Call(f"{tag}-parity-arm", "gpu", m.name,
                 ("parity-arm", "parity-fused") + (("parity-mamba",) if mamba else ()) + ("parity-report",),
                 (STEP_S["parity-arm"] + (STEP_S["parity-mamba"] if mamba else 0)) * s, mamba, (b.name,))
        out += [cpu, a, f, b, c]
        if tier == "all":
            need = m.family not in gated  # a family shared with an earlier row (Ornith, Qwen3.6) runs once
            gated.add(m.family)
            steps = (("bitpin",) if first else ()) + (("k1-switch", "k1-arms") if need else ())
            if steps:
                est = (STEP_S["bitpin"] if first else 0) + (STEP_S["k1"] * s if need else 0)
                out.append(Call(f"{tag}-k1", "gpu", m.name, steps, est, True, (b.name,)))
        first = False
    return out


@dataclass
class Ledger:
    """Accrued spend in dollars, by clock: finished calls' wall plus the
    elapsed time of the running ones."""

    cap: float
    done: float = 0.0
    running: dict = field(default_factory=dict)  # call name -> (started monotonic, rate)

    def start(self, name: str, rate: float, now: float) -> None:
        self.running[name] = (now, rate)

    def finish(self, name: str, now: float) -> float:
        t0, rate = self.running.pop(name)
        cost = (now - t0 + STARTUP_S) * rate
        self.done += cost
        return cost

    def accrued(self, now: float) -> float:
        return self.done + sum((now - t0 + STARTUP_S) * r for t0, r in self.running.values())

    def may_start(self, call: Call, now: float, gpu: str = GPU) -> bool:
        """Whether the call's worst case (its whole timeout) fits under the cap
        on top of what is accrued and what the running calls can still add."""
        pending = sum(max(TIMEOUT - (now - t0), 0) * r for t0, r in self.running.values())
        return self.accrued(now) + pending + call.worst_usd(gpu) <= self.cap

    def over(self, now: float) -> bool:
        return self.accrued(now) > self.cap


def estimate(models=MODELS, tier: str = "all", gpu: str = GPU) -> dict:
    cs = calls(models, tier)
    gpu_s = sum(c.est_s + STARTUP_S for c in cs if c.function == "gpu")
    cpu_s = sum(c.est_s + STARTUP_S for c in cs if c.function == "cpu")
    gpu_usd = sum(c.est_usd(gpu) for c in cs if c.function == "gpu")
    cpu_usd = sum(c.est_usd(gpu) for c in cs if c.function == "cpu")
    return {"calls": len(cs), "gpu_hours": gpu_s / 3600, "cpu_hours": cpu_s / 3600,
            "gpu_usd": gpu_usd, "cpu_usd": cpu_usd, "usd": gpu_usd + cpu_usd,
            # the same hours with every rate at 3x: the reading where the
            # observed 10-27 bill ($2.80/h GPU wall) turns out wrong
            "stress_usd": 3 * (gpu_usd + cpu_usd),
            # one retry of every GPU call that overran
            "worst_usd": sum(c.worst_usd(gpu) for c in cs)}


def format_plan(models=MODELS, tier: str = "all", gpu: str = GPU, cap: float | None = None) -> str:
    cs = calls(models, tier)
    e = estimate(models, tier, gpu)
    lines = [f"drinkme MoE CUDA sweep: {len(models)} models, tier {tier}, one {gpu}, "
             f"{e['calls']} calls (each <= {TIMEOUT} s)", ""]
    lines.append(f"{'call':44s} {'on':3s} {'est s':>6s} {'est $':>6s}  steps")
    for c in cs:
        mark = "~" if c.guessed else " "
        lines.append(f"{c.name:44s} {c.function:3s} {c.est_s:6.0f}{mark}{c.est_usd(gpu):6.2f}  "
                     f"{' '.join(c.steps)}")
    lines += ["", "~ = a guess with no CUDA receipt; the rest scale the K1 run's step times by checkpoint size",
              "",
              "prices (modal.com/pricing 2026-12-06, per second): "
              f"{gpu} {PRICE_GPU[gpu]}, CPU {PRICE_CPU_CORE}/core, memory {PRICE_GIB}/GiB",
              f"  GPU call  = GPU + {GPU_CALL['cpu']} cores + {GPU_CALL['mem_gib']} GiB on top "
              f"= {rate_gpu_call(gpu):.6f}/s = ${rate_gpu_call(gpu) * 3600:.2f}/h (preemptible: Modal refuses "
              "non-preemptible on a GPU function)",
              f"  CPU call  = ({CPU_CALL['cpu']} cores + {CPU_CALL['mem_gib']} GiB) x {NONPREEMPTIBLE:g} "
              f"non-preemptible = {rate_cpu_call():.6f}/s = ${rate_cpu_call() * 3600:.2f}/h",
              f"  each call also bills ~{STARTUP_S} s of startup beyond its steps; single-use containers "
              "have no idle window",
              "",
              f"estimate: ${e['usd']:.2f}  (GPU ${e['gpu_usd']:.2f} over {e['gpu_hours']:.1f} h, "
              f"CPU ${e['cpu_usd']:.2f} over {e['cpu_hours']:.1f} h)",
              f"  if every rate were 3x (the unresolved reading of the 10-27 bill): ${e['stress_usd']:.2f}",
              f"  if every call ran to its {TIMEOUT} s timeout: ${e['worst_usd']:.2f}"]
    if cap is not None:
        verdict = "fits" if e["usd"] <= cap else "DOES NOT FIT"
        lines.append(f"cap ${cap:.2f}: the estimate {verdict}; the sweep stops spawning when "
                     f"accrued + the next call's worst case would pass it")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", required=True, help="print the plan; nothing is spent")
    ap.add_argument("--tier", choices=("core", "all"), default="all")
    ap.add_argument("--cap-usd", type=float, default=None)
    ap.add_argument("--models", default=None, help="comma-separated subset of the menu's MoE rows")
    a = ap.parse_args(argv)
    models = MODELS
    if a.models:
        want = [w for w in a.models.split(",") if w]
        bad = [w for w in want if w not in {m.name for m in MODELS}]
        if bad:
            raise SystemExit(f"not an MoE menu row: {bad}")
        models = tuple(m for m in MODELS if m.name in want)
    print(format_plan(models, a.tier, GPU, a.cap_usd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
