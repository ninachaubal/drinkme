#!/usr/bin/env python3
"""The MoE parity gate: an MoE model's arms
teacher-forced on stock's own greedy continuations, judged by KL and top-1
agreement against BF16 noise floors measured first. Never token identity:
bit-exactness is the pack's claim (`drinkme verify --upstream`), serving's
is agreement.

The procedure
  32 fixed prompts (bench/moe_agreement_prompts.json: 8 each of chat, code,
  tool-call JSON and long-context recall, written by `prompts` from seed
  215 and committed), chat-templated by the snapshot's tokenizer. The
  reference is the stock tree's greedy continuation, 256 tokens with the
  end-of-turn ids masked from the pick (min_new_tokens: every prompt gives
  256 positions; the masked positions are recorded). Every other config is
  teacher-forced on those tokens and, per position, gives KL(p_stock ||
  p_arm) (float64 over the raw logits) and whether its top-1 is stock's.

The decode route
  Teacher forcing runs exactly as decode serves: the prompt is prefilled
  as one forward (as serve prefills it: the experts take the transient
  route at T >= swap_experts.prefill_min(), 128, which is transformers'
  forward over the records' decoded bytes, and every Linear at M >= 9 is
  F.linear over them), then each of the 255 later positions is ONE T = 1
  forward over the KV cache: every compressed Linear on its M = 1 GEMV and
  every CompressedExperts on its decode route (the per-pair row-subset
  GEMVs). So 255 of 256 positions measure the decode route itself, and the
  first measures what prefill serves. A whole-sequence forward would put
  the experts on the transient route and every Linear on F.linear,
  bitwise stock by construction (KL = 0, T3); DRINKME_EXPERTS_PREFILL_MIN=0
  would force the experts' GEMVs but leave the Linears on F.linear, which
  decode never runs. The step asserts prefill_min() is the served default.

The configs
  stock        the reference: the stock arm's tree (bf16, streamed, routed by
               route_kernels: the stable router, the stock GEMV on its
               Linears) with its experts on transformers' own forward,
               grouped_mm, the model's reference implementation
               (DRINKME_STOCK_EXPERTS=transformers for this step)
  eager        floor A: the same tree, experts on transformers' eager
               forward (a bf16 index_add_ over the k = 8 experts, per-expert
               F.linear); a legitimate BF16 forward of the same model
  stock-gemv   the bench's stock arm: the experts on the stock experts route
               (swap.make_experts_stock: the raw row-group GEMV at the
               expert twin rows)
  twin         floor B, the bench's twin arm: every packed Linear a
               RadixTwinLinear at the twin rows, every experts module
               make_experts_twin at the expert twin rows, over the same bf16
               bytes: drinkme's kernels with the decode replaced by a raw read
  twin-served  the twin at the compressed tensors' own launch rows
               (DRINKME_TWIN_SCHEDULE=served): the compressed arm's
               arithmetic over raw bytes (expected bitwise compressed)
  compressed   the arm under test: the pack through the serve loader

  All but compressed are built in place on ONE loaded stock tree (views
  of the same parameters, no copy), per prompt, so the floors and the
  reference share their load; compressed is its own step. Where the
  compressed arm's records carry the block's shared expert as their last
  slot (the Qwen3.5 MoE: codec/experts.py, THE SHARED EXPERT), the stock
  tree's experts parameters and shared-expert weights are laid out once,
  after the load, as views of one [E+1, R, C] buffer per fused parameter,
  so the twins read the slot k+1 record the compressed arm reads, with no
  second copy; the reference and the floors still run transformers' block
  over the same bytes.

The family
  Any family codec/experts.EXPERT_FAMILIES packs (qwen3_moe, qwen3_5_moe,
  nemotron_h): the router is the tree's family's class in
  serving/moe_router.ROUTERS, its selected ids hooked where ROUTER_IDS says
  its output holds them, k is codec/experts.top_k; the experts modules are
  swap.is_experts_module's that the pack's plan names, each with its own
  layout's fused parameters (codec/experts.module_params: gate_up_proj and
  down_proj, or nemotron_h's non-gated up_proj and down_proj); the
  end-of-turn ids are generation_config.json's (else config.json's,
  eos_ids).

The fusions
  The reference and both floors are transformers' forwards: the stock and
  calib steps pin every fusion off (pin_unfused: DRINKME_FUSED_<NAME>=0
  whatever serving/fusion.DEFAULTS says, as every receipt before the
  fusions measured them), a Mamba2 tree's prefill to transformers'
  torch references (DRINKME_MAMBA_PREFILL=torch, serving/mamba_prefill.py:
  every receipt before that route measured them so too), and the twins'
  experts to the per-pair route below 128 tokens (DRINKME_EXPERTS_GROUPED=0,
  codec/swap_experts.py THE GROUPED ROUTE: likewise). An arm runs under
  the knobs as given, so a fused arm is `arm --name <name>` with its knobs
  set (the Mamba2 prefill route on by default on ROCm), and its bitwise
  twin at the served rows is `stock --configs twin-served
  --suffix=-<name>` under the same knobs (stored as twin-served-<name>;
  the references must already exist).

The gate
  Pass: pooled mean KL <= 2x the floor's, pooled top-1 >= the floor's -
  0.5 pp, and no prompt's mean KL above 10x the floor's pooled mean KL. The
  gate's floor is floor B, stock vs twin: the compressed decode route IS a
  twin-kernel summation order (bitwise its raw twin at the same launches,
  bench/radix_twin_bitpin.py and tests/test_moe_experts.py), so the twin
  at its own rows is the legitimate BF16 forward of the route under test.
  Floor A only re-orders the experts' combine and keeps hipBLASLt's GEMMs,
  so it does not span the GEMV order every expert and Linear of the
  decode route has. The verdict is reported against both.

Diagnostics (reported, not gated)
  router overlap  per layer, the mean |S_stock ∩ S_arm| / k of the selected
                  experts at each position, and the share of positions whose
                  sets are equal
  fork            agreement.fork: where each arm's greedy pick (end-of-turn
                  masked, as the reference's) first parts from stock's, the
                  two margins there, and whether it is a near-tie. Teacher-
                  forced picks equal the arm's own greedy run up to its first
                  part, so this is the free-running fork
  bitwise         per-position digests of each config's logits, so any two
                  configs' identity is checked, not assumed

Steps (each its own process under the GPU lock, resumable: `--budget-s`
stops between prompts so one step fits a foreground call; run it again to
continue)

    PY=.venv/bin/python
    W=<work dir> P=~/.cache/drinkme/packs/Qwen--Qwen3-30B-A3B-Instruct-2507@0d7cf23991f4
    $PY bench/moe_agreement.py prompts                      # writes the committed prompt file
    flock -n /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_agreement.py stock --pack-dir $P --work $W [--rerun-reference]
    flock -n /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_agreement.py arm --pack-dir $P --work $W
    $PY bench/moe_agreement.py report --work $W --json verification/moe_agreement.json

The MTP-served path (`arm --verify-rows M`, VerifySession): the same pack
with the teacher's tokens fed M rows at a time through the speculative
verify's trunk forward over serve's cache, every row kept, so each judged
position after the first is a verify row — what an MTP cycle at depth M - 1
computes when its drafts are the teacher's tokens. Stored under its own
name and judged against the same floors:

    $PY bench/moe_agreement.py arm --pack-dir $P --work $W --name mtp-v5 --verify-rows 5

A second arm over the same pack (the fused decode kernels, serving/fusion.py)
is stored beside compressed and judged against the same floors:

    DRINKME_FUSED_NORM=1 ... $PY bench/moe_agreement.py arm --pack-dir $P --work $W --name fused-norm
    $PY bench/moe_agreement.py report --work $W --json out.json --arms fused-norm --gate-arm fused-norm

CALIBRATION (the `calib` step: Bolt's diagnostic).
A model whose stock tree cannot be resident is judged against a
full-sequence BF16 reference, transformers' forward over the whole
teacher-forced sequence, not a stepwise one. That pair carries the
prefill path against the decode path (chunked scan against recurrence,
grouped_mm against GEMV) on top of the kernels, so it is calibrated on a
model that has both: per prompt, the stock tree's one forward with no
cache over the prompt and the reference's 255 tokens (kept whole under
fullseq/), and against it calib-stock (the stepwise reference), calib-twin
(the twin stepwise, the pair) and, from an arm step run after it,
calib-<arm>. The report gives each against the full-sequence reference and
the diagnostic's rule against the pair (calibration()):

    flock -n /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_agreement.py calib --pack-dir $P --work $W

The reference logits are kept whole (bf16, lossless: the head's output
dtype) under --work, 78 MB a prompt; the configs' stats are small.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agreement import NEAR_TIE_MARGIN, fork  # noqa: E402

PROMPTS = os.path.join(HERE, "moe_agreement_prompts.json")
SEED = 215
N_TOKENS = 256
CATEGORIES = ("chat", "code", "tool-json", "recall")
# the stock tree's configs after the reference; "stock" itself re-run
# (--rerun-reference) checks the reference is reproducible run to run
STOCK_CONFIGS = ("eager", "stock-gemv", "twin", "twin-served")
ARM_CONFIGS = ("compressed",)
GATE_FLOOR = "twin"
FLOORS = {"twin": "B: stock vs twin (the decode route's kernels over raw bf16)",
          "eager": "A: stock grouped_mm vs eager (transformers' two experts forwards)"}
KL_FACTOR, TOP1_SLACK, PROMPT_FACTOR = 2.0, 0.005, 10.0
# CALIBRATION: the full-sequence reference's directory, the stats' prefix
# (calib-<config>: judged against it), and the stock-tree configs stepped
# against it beside the stepwise reference (the spec's pair: twin stepwise)
CALIB_REF, CALIB_PREFIX, CALIB_CONFIGS = "fullseq", "calib-", ("twin",)
# each router class (serving/moe_router.ROUTERS) -> the position of the
# selected experts' ids [T, k] in its forward's output tuple, transformers'
# and moe_router.STABLE's alike: (logits, weights, ids) for every class so
# far; a family whose router returns another tuple gets its own entry
ROUTER_IDS = {"Qwen3MoeTopKRouter": 2, "Qwen3_5MoeTopKRouter": 2, "NemotronHTopkRouter": 2,
              "Qwen4ExpTextTopKRouter": 2, "Qwen4MoeTextTopKRouter": 2}
# the step refuses to load below this MemAvailable (--min-available-gb):
# the 30B's stock tree is 61 GB; pass more for a larger model (the 35B-A3B
# family's stock tree is 72 GB, run at 100)
MIN_AVAILABLE_GB = 80


# ---------------------------------------------------------------- prompts ---

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_flights", "description": "Search flights between two airports on a date.",
        "parameters": {"type": "object", "properties": {
            "origin": {"type": "string"}, "destination": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM-DD"}, "passengers": {"type": "integer"}},
            "required": ["origin", "destination", "date"]}}},
    {"type": "function", "function": {
        "name": "create_calendar_event", "description": "Create a calendar event.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601"},
            "end": {"type": "string", "description": "ISO 8601"},
            "attendees": {"type": "array", "items": {"type": "string"}}},
            "required": ["title", "start", "end"]}}},
    {"type": "function", "function": {
        "name": "convert_currency", "description": "Convert an amount between currencies.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}},
            "required": ["amount", "from", "to"]}}},
    {"type": "function", "function": {
        "name": "lookup_stock", "description": "Latest price of a stock ticker in USD.",
        "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}},
                       "required": ["symbol"]}}},
]


def _u(text):
    return {"role": "user", "content": text}


CHAT = [
    [_u("Explain how a refrigerator works, step by step, for a curious 12-year-old. "
        "Use at least five paragraphs.")],
    [_u("I'm planning a three-day trip to Kyoto in late autumn. Draft a detailed day-by-day "
        "itinerary with food suggestions and practical tips.")],
    [_u("Write a short story of about 400 words about a lighthouse keeper who finds a message "
        "in a bottle.")],
    [_u("Compare renting versus buying a home. Give the main financial and lifestyle trade-offs, "
        "with a worked numerical example.")],
    [_u("What were the main causes of the fall of the Western Roman Empire? Discuss at least four "
        "factors in depth.")],
    [{"role": "system", "content": "You are a patient mathematics tutor."},
     _u("Can you explain what a derivative is?"),
     {"role": "assistant", "content": "A derivative measures how fast a function changes at a point: "
      "the slope of its tangent line there, the limit of (f(x+h) - f(x)) / h as h goes to 0."},
     _u("Now explain the chain rule, with two fully worked examples.")],
    [_u("Give me a detailed weekly training plan for a beginner preparing for a 10 km run in eight "
        "weeks, and explain the reasoning behind it.")],
    [_u("Write a persuasive letter to a city council arguing for more protected bike lanes. "
        "Include likely counterarguments and your responses.")],
]

CODE = [
    [_u("Write a Python function that parses an ISO 8601 duration string (like P3DT4H12M) into "
        "total seconds, with a docstring, type hints, and pytest unit tests.")],
    [_u("Implement an LRU cache class in TypeScript with get, put and a configurable capacity. "
        "Explain the time complexity of each operation.")],
    [_u("Write a SQL schema for a library (books, authors, members, loans) and five example "
        "queries, including one that uses a window function.")],
    [_u("Here is a buggy Python function. Find the bugs, explain them, and give a corrected "
        "version:\n```python\ndef merge_sorted(a, b):\n    i = j = 0\n    out = []\n"
        "    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            out.append(a[i]); i += 1\n"
        "        else:\n            out.append(b[j]); i += 1\n    return out + a[i:]\n```")],
    [_u("Write a Rust program that reads a text file named on the command line and prints the ten "
        "most frequent words with their counts. Handle errors properly.")],
    [_u("Write a bash script that backs up a directory into a dated tar.gz archive, keeps only "
        "the last seven backups, and logs what it did.")],
    [_u("Explain what this C code does line by line, then rewrite it to be safe against buffer "
        "overflows:\n```c\nvoid copy(char *dst, const char *src) {\n    while (*src) *dst++ = *src++;\n}\n```")],
    [_u("Implement Dijkstra's shortest-path algorithm in Go for a graph given as an adjacency "
        "list, with a small example in main().")],
]

_CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"type": "function", "function": {"name": "get_weather",
                                      "arguments": {"city": "Lisbon", "unit": "celsius"}}}]}
TOOL_JSON = [
    ([_u("What's the weather in Tokyo, Paris, New York and Sydney right now? Use Celsius.")], True),
    ([_u("Create a meeting called 'Q4 planning' tomorrow, 2026-10-23, from 10:00 to 11:30 with "
         "alice@example.com and bob@example.com, and check the weather in Berlin.")], True),
    ([_u("Find flights from SFO to JFK on 2026-11-14 for two passengers, and convert 450 USD to "
         "EUR and to JPY.")], True),
    ([_u("What's the weather in Lisbon?"), _CALL,
      {"role": "tool", "content": "{\"temp_c\": 21, \"condition\": \"sunny\", \"humidity\": 0.55}"},
      _u("Great. Now check Madrid and Rome too, and then tell me which of the three is warmest.")], True),
    ([_u("Extract every person, organization and date from this text and return JSON with the "
         "keys people, organizations and dates, each a list of objects with the name and the "
         "sentence it appears in:\n\nOn 3 March 2024, Maria Okafor, chief engineer at Helix "
         "Robotics, met Tomas Lindqvist of the Nordic Energy Agency in Oslo. They agreed that Helix "
         "would deliver twelve inspection drones by 15 September 2024. A follow-up review with the "
         "agency's director, Ingrid Hal, is planned for 1 December 2024, after which the Oslo city "
         "council will vote on funding.")], False),
    ([_u("Return a JSON array of 10 objects describing fictional products, each with id, name, "
         "category, price_usd, in_stock and tags (an array of strings). Output only the JSON.")], False),
    ([{"role": "system", "content": "You output only valid JSON, no prose."},
      _u("Convert this recipe into a JSON object with title, servings, ingredients (each with "
         "name, quantity and unit) and steps (an array of strings):\n\nLemon garlic pasta, serves "
         "4. Boil 400 g spaghetti in salted water. Meanwhile warm 60 ml olive oil, add 4 sliced "
         "garlic cloves and a pinch of chili flakes, cook 2 minutes. Add the zest and juice of 2 "
         "lemons and 50 g butter. Toss the drained pasta with the sauce, 40 g grated parmesan and "
         "a handful of chopped parsley. Season with salt and pepper and serve at once.")], False),
    ([_u("Look up the current prices of AAPL, MSFT, NVDA, GOOGL and AMZN, then convert each to "
         "EUR.")], True),
]

_NAMES = ["Ana Ruiz", "Ben Okoye", "Chen Wei", "Dara Novak", "Eli Brandt", "Fatima Zahra", "Goran Ilic",
          "Hana Sato", "Ivo Petrov", "Jun Park", "Kai Larsen", "Lena Moss"]
_INSTR = ["anemometer", "seismometer", "spectrometer", "magnetometer", "rain gauge", "barometer"]
_PLACES = ["the north ridge", "the lower hut", "the glacier edge", "the east mast", "the lake buoy"]
_FILLER = ["Winds were light and visibility was good.", "Snow fell intermittently through the shift.",
           "The generator was refuelled at the end of the shift.", "A supply drone arrived late.",
           "Two hikers passed the station and were logged.", "The team reviewed the safety checklist.",
           "Radio contact with the valley was intermittent.", "Coffee supplies are running low."]
_RECALL_Q = [
    "Which technicians recalibrated the anemometer, on which days, and what readings did they "
    "record? Then summarize the log in a paragraph.",
    "List every entry that mentions the north ridge, in order, with the day, the technician and "
    "the reading. Then describe any trend you notice.",
    "What was the highest seismometer reading in the log, who recorded it, and on what day? "
    "Then give a short overview of the station's month.",
    "What is the vault access code mentioned in the log, and who set it? Then list the five "
    "earliest entries in your own words.",
    "How many entries did Hana Sato and Kai Larsen each log, and what instruments did they work "
    "on? Then summarize the supply situation.",
    "Which instruments were worked on at the glacier edge, and by whom? Then write a handover "
    "note for the next team.",
    "Give the day and reading of every barometer entry, then explain what the readings suggest "
    "about the weather.",
    "Who logged the last five entries, and what did each one do? Then point out anything unusual "
    "in the log.",
]


def _station_log(rng: random.Random, entries: int = 60) -> str:
    code = f"{rng.randrange(10 ** 5, 10 ** 6)}"
    setter, at = rng.choice(_NAMES), rng.randrange(entries // 3, 2 * entries // 3)
    lines, day = [], 1
    for i in range(1, entries + 1):
        day += rng.choice((0, 1, 1, 2))
        who, what, where = rng.choice(_NAMES), rng.choice(_INSTR), rng.choice(_PLACES)
        reading = round(rng.uniform(0.5, 99.5), 1)
        line = (f"Entry {i} (day {day}): {who} recalibrated the {what} at {where}; the reading was "
                f"{reading}. {rng.choice(_FILLER)}")
        if i == at:
            line += f" {setter} set the vault access code to {code}."
        lines.append(line)
    return "Operations log, Halvard research station:\n\n" + "\n".join(lines)


def build_prompts() -> dict:
    """The 32 prompts, deterministic from SEED (the recall documents are
    drawn from random.Random(SEED + i))."""
    out = []
    for i, msgs in enumerate(CHAT):
        out.append({"id": f"chat-{i}", "category": "chat", "messages": msgs})
    for i, msgs in enumerate(CODE):
        out.append({"id": f"code-{i}", "category": "code", "messages": msgs})
    for i, (msgs, tools) in enumerate(TOOL_JSON):
        out.append({"id": f"tool-json-{i}", "category": "tool-json", "messages": msgs,
                    **({"tools": TOOLS} if tools else {})})
    for i, q in enumerate(_RECALL_Q):
        doc = _station_log(random.Random(SEED + i))
        out.append({"id": f"recall-{i}", "category": "recall", "messages": [_u(f"{doc}\n\n{q}")]})
    return {"seed": SEED, "tokens": N_TOKENS, "generator": "bench/moe_agreement.py prompts",
            "prompts": out}


# ------------------------------------------------------------- the device ---

def _available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def _git_head() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    return {"head": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--", ":/src", ":/bench/moe_agreement.py"))}


def router_family(model) -> tuple[str, int]:
    """The tree's router class (serving/moe_router.ROUTERS, by the served
    tree's model_type) and where its forward's output tuple holds the
    selected experts' ids [T, k] (ROUTER_IDS)."""
    from drinkme.serving.moe_router import ROUTERS

    mt = getattr(getattr(model, "config", None), "model_type", None)
    cls = ROUTERS.get(mt)
    if cls is None:
        raise SystemExit(f"model_type {mt!r}: no router in serving/moe_router.ROUTERS, so no MoE gate")
    if cls not in ROUTER_IDS:
        raise SystemExit(f"{cls}: where its output holds the expert ids is not in ROUTER_IDS")
    return cls, ROUTER_IDS[cls]


def set_dtype(num_experts: int):
    """The routers' selected-id sets' dtype: uint8 while every id fits."""
    torch = __import__("torch")
    return torch.uint8 if num_experts <= 256 else torch.int16


class Session:
    """One loaded tree, its routers hooked: run() prefills a prompt and
    steps it T = 1 at a time, teacher-forced on `teacher` (or greedy with
    the end-of-turn ids masked when None), and returns the per-position
    logits (bf16 [n, V] on the device), the picks and each position's
    selected experts per layer. full() is one forward over the prompt and
    the teacher's tokens (CALIBRATION in the module docstring)."""

    def __init__(self, model, eos_ids, device: str = "cuda"):
        import torch

        from drinkme.codec.experts import top_k

        self.torch, self.model, self.eos, self.device = torch, model, list(eos_ids), device
        cls, self.ids_at = router_family(model)
        self.routers = [m for m in model.modules() if type(m).__name__ == cls]
        if not self.routers:
            raise RuntimeError(f"no {cls} in the tree")
        self.k = top_k(model.config)
        self.dtype = set_dtype(int(self.routers[0].weight.shape[0]))
        self._rows: list = []
        for r in self.routers:
            r.register_forward_hook(lambda _m, _i, out: self._rows.append(out[self.ids_at]))

    def _calls(self):
        if len(self._rows) != len(self.routers):
            raise RuntimeError(f"{len(self._rows)} router calls for {len(self.routers)} routers")

    def _step(self, ids, past):
        torch = self.torch
        self._rows.clear()
        out = self.model(ids, past_key_values=past, use_cache=True, logits_to_keep=1)
        self._calls()
        sets = torch.stack([r[-1] for r in self._rows]).sort(-1).values.to(self.dtype)
        return out.logits[0, -1], out.past_key_values, sets

    def full(self, prompt_ids, teacher, n=N_TOKENS):
        """One forward, no cache, over the prompt and teacher[:n - 1]: the
        logits that predict teacher[0..n) (bf16 [n, V]) and their positions'
        selected experts [n, L, k]."""
        torch = self.torch
        ids = torch.tensor([list(prompt_ids) + [int(t) for t in teacher[:n - 1]]], device=self.device)
        with torch.inference_mode():
            self._rows.clear()
            out = self.model(ids, use_cache=False, logits_to_keep=n)
            self._calls()
            sets = torch.stack([r[-n:] for r in self._rows], 1).sort(-1).values.to(self.dtype)
            return out.logits[0].to(torch.bfloat16), sets

    def run(self, prompt_ids, teacher=None, n=N_TOKENS):
        torch = self.torch
        dev = self.device
        V = self.model.config.vocab_size
        logits = torch.empty(n, V, dtype=torch.bfloat16, device=dev)
        sets = torch.empty(n, len(self.routers), self.k, dtype=self.dtype, device=dev)
        toks, masked = [], []
        with torch.inference_mode():
            row, past, s = self._step(torch.tensor([prompt_ids], device=dev), None)
            for p in range(n):
                logits[p], sets[p] = row, s
                if teacher is None:
                    m = row.float().clone()
                    m[self.eos] = float("-inf")
                    t = int(m.argmax())
                    if int(row.argmax()) in self.eos:
                        masked.append(p)
                else:
                    t = int(teacher[p])
                toks.append(t)
                if p + 1 < n:
                    row, past, s = self._step(torch.tensor([[t]], device=dev), past)
        return logits, toks, sets, masked


class VerifySession(Session):
    """Session over the MTP-served path: the prompt prefilled into serve's
    cache (serving/kvcache.LiveStaticCache, as the engine allocates it),
    then the teacher's tokens fed `rows` at a time through the speculative
    verify's own trunk forward (serving/mtp.forward_with_hidden under a
    DeltaNet capture, the verify's suffix bias over the live cache: the
    rows an MTP cycle verifies when every draft is the teacher's token), so
    position p + 1 + j's logits are row j of an M-row verify. Every row is
    kept (a full accept: nothing to rewind). The routers' sets are every
    row's."""

    def __init__(self, model, eos_ids, rows: int, device: str = "cuda"):
        super().__init__(model, eos_ids, device)
        from drinkme.serving import mtp

        mtp.install_deltanet_capture(model)  # the capture and the suffix attention adapter
        self.rows = rows

    def run(self, prompt_ids, teacher=None, n=N_TOKENS):
        torch = self.torch
        from drinkme.serving import mtp
        from drinkme.serving.kvcache import LiveStaticCache

        if teacher is None:
            raise ValueError("the verify-rows session is teacher-forced only")
        dev = self.device
        V = self.model.config.vocab_size
        L = len(self.routers)
        logits = torch.empty(n, V, dtype=torch.bfloat16, device=dev)
        sets = torch.empty(n, L, self.k, dtype=self.dtype, device=dev)
        with torch.inference_mode():
            cache = LiveStaticCache(config=self.model.config, max_cache_len=len(prompt_ids) + n + 8)
            self._rows.clear()
            out = self.model(torch.tensor([prompt_ids], device=dev), past_key_values=cache, use_cache=True,
                             logits_to_keep=1)
            logits[0] = out.logits[0, -1]
            sets[0] = torch.stack([a[-1] for a in self._rows]).sort(-1).values.to(self.dtype)
            w, p = len(prompt_ids), 0
            while p + 1 < n:
                m = min(self.rows, n - 1 - p)
                ids = torch.tensor([[int(t) for t in teacher[p:p + m]]], device=dev)
                cap = mtp._Capture()
                mtp._snapshot_sliding(cache, cap, m)
                self._rows.clear()
                mtp._ACTIVE = cap
                try:
                    _h, lg = mtp.forward_with_hidden(self.model, ids, cache,
                                                     torch.arange(w, w + m, device=dev))
                finally:
                    mtp._ACTIVE = None
                self._calls()
                logits[p + 1:p + 1 + m] = lg
                sets[p + 1:p + 1 + m] = torch.stack(self._rows, 1).sort(-1).values.to(self.dtype)
                w += m
                p += m
        return logits, list(teacher[:n]), sets, []


def _digests(logits) -> list[str]:
    raw = logits.contiguous().view(dtype=__import__("torch").int16).cpu().numpy()
    return [hashlib.sha1(r.tobytes()).hexdigest()[:16] for r in raw]


def _top(logits, eos, k=4):
    """Top-k of each row, raw, and the pick and top-1 minus top-2 margin with
    the end-of-turn ids masked (the reference's rule)."""
    f = logits.float()
    v, i = f.topk(k, -1)
    m = f.clone()
    m[:, eos] = float("-inf")
    mv, mi = m.topk(2, -1)
    return v.cpu().numpy(), i.cpu().numpy(), mi[:, 0].cpu().numpy(), (mv[:, 0] - mv[:, 1]).cpu().numpy()


def _stats(logits, ref_logits, sets, ref_sets, eos) -> dict:
    """Per-position KL(p_ref || p_arm) in float64, top-1 agreement on the
    raw logits, the masked picks and margins, the router overlap per layer."""
    import numpy as np

    torch = __import__("torch")
    p = torch.log_softmax(ref_logits.double(), -1)
    q = torch.log_softmax(logits.double(), -1)
    kl = (p.exp() * (p - q)).sum(-1).clamp_min(0)
    top1 = logits.float().argmax(-1) == ref_logits.float().argmax(-1)
    topv, topi, pick, margin = _top(logits, eos)
    k = sets.shape[-1]
    inter = (sets[..., :, None] == ref_sets[..., None, :]).any(-1).sum(-1)  # [n, L]
    return {"kl": kl.cpu().numpy(), "top1": top1.cpu().numpy(), "topv": topv, "topi": topi,
            "pick": pick, "margin": margin,
            "router_overlap": (inter.double() / k).mean(0).cpu().numpy(),
            "router_exact": (inter == k).double().mean(0).cpu().numpy(),
            "sets": sets.cpu().numpy(), "digest": np.array(_digests(logits))}


# ---------------------------------------------------- the stock tree's configs

class StockTree:
    """The stock tree and the in-place configs over its parameters (module
    docstring). `plan` {packed tensor: {codec, widths}} is the pack's
    meta.json tensorInfo: which Linears the twin swaps, at what widths."""

    def __init__(self, model, plan, device: str = "cuda"):
        from drinkme.codec.experts import module_params
        from drinkme.codec.swap import is_experts_module

        self.model, self.plan, self.device = model, plan, device
        # {experts name: its fused parameters} by the module's own layout
        # (codec/experts.module_params: gated, or non-gated for nemotron_h)
        self.fused = {n: module_params(m) for n, m in model.named_modules() if is_experts_module(m)}
        self.experts = {n: m for n, m in model.named_modules()
                        if n in self.fused and all(f"{n}.{p}" in plan for p in self.fused[n])}
        # {experts name: (block, the shared MLP, its path, {param: [E+1, R, C]})}
        self.shared = self._shared_layout()
        self.params = {n: {p: m._parameters[p] for p in self.fused[n]} for n, m in self.experts.items()}
        self.linears = {}
        for name in plan:
            if name.rpartition(".")[0] in self.experts:
                continue
            self.linears[name] = model.get_submodule(name)
        self.applied = None

    def _shared_layout(self) -> dict:
        """Each experts module whose block's shared expert rides in the
        pack's records (swap.shared_expert_of, the rule eligible_experts
        applies): its parameters and the shared expert's three weights
        become views of one [E+1, R, C] buffer per fused parameter, the
        shared expert's rows last (module docstring). One layer's buffers
        at a time, the old parameters released (and the allocator's cache
        with them) before the next."""
        import torch

        from drinkme.codec.experts import family_shared
        from drinkme.codec.swap import shared_expert_of
        from drinkme.codec.swap_experts import shared_rows

        attrs = family_shared(getattr(self.model.config, "model_type", None))
        out = {}
        if attrs is None:
            return out
        for name, m in self.experts.items():
            parent = name.rpartition(".")[0]
            block = self.model.get_submodule(parent)
            mlp = shared_expert_of(block, m, attrs)
            if mlp is None:
                continue
            rows = shared_rows(mlp)
            E = int(m._parameters[self.fused[name][0]].shape[0])
            bufs = {}
            for p in self.fused[name]:
                bufs[p] = torch.cat([m._parameters[p].detach(), rows[p]], 0)
                m._parameters[p] = torch.nn.Parameter(bufs[p][:E], requires_grad=False)
            I = int(bufs["down_proj"].shape[-1])
            gu, dn = bufs["gate_up_proj"][E], bufs["down_proj"][E]
            for part, w in (("gate_proj", gu[:I]), ("up_proj", gu[I:]), ("down_proj", dn)):
                getattr(mlp, part)._parameters["weight"] = torch.nn.Parameter(w, requires_grad=False)
            del rows
            torch.cuda.empty_cache()
            out[name] = (block, mlp, f"{parent}.{attrs[0]}", bufs)
        return out

    def _detached_mlp(self, name):
        """A copy of the shared MLP's shell whose Linears have their own
        parameter tables (CompressedExperts empties the one it is given)."""
        mlp = self.shared[name][1]
        m = copy.copy(mlp)
        m._modules = {}
        for child, lin in mlp._modules.items():
            c = copy.copy(lin)
            c._parameters = dict(lin._parameters)
            m._modules[child] = c
        return m

    def _set(self, name, mod):
        parent, _, child = name.rpartition(".")
        setattr(self.model.get_submodule(parent) if parent else self.model, child, mod)

    def _detached(self, name):
        """A shallow copy of the original experts module with its own
        parameter table (CompressedExperts empties the table it is given)."""
        m = copy.copy(self.experts[name])
        m._parameters = dict(self.params[name])
        return m

    def restore(self):
        for name, mod in self.experts.items():
            mod._parameters.update(self.params[name])
            self._set(name, mod)
        for name, (block, mlp, path, _bufs) in self.shared.items():
            block._modules[path.rpartition(".")[2]] = mlp
            block.__dict__.pop("forward", None)  # swap_experts.install_shared_slot's binding
        for name, mod in self.linears.items():
            self._set(name, mod)
        self.model.set_experts_implementation("grouped_mm")
        self.applied = None

    def apply(self, config: str):
        from drinkme.codec import radix_schedule as rs
        from drinkme.codec.swap import make_twin
        from drinkme.codec.swap_experts import install_shared_slot, make_experts_stock, make_experts_twin

        self.restore()
        dev = self.device
        if config == "stock":
            pass
        elif config == "eager":
            self.model.set_experts_implementation("eager")
        elif config == "stock-gemv":
            for name in self.experts:
                if name in self.shared:  # the bench's stock arm: slot k+1 over the [E+1] buffers
                    block, _mlp, path, bufs = self.shared[name]
                    stock = make_experts_stock(self._detached(name), dev, shared=self._detached_mlp(name),
                                               shared_path=path, weights=bufs)
                    self._set(name, stock)
                    install_shared_slot(block, stock)
                    continue
                self._set(name, make_experts_stock(self._detached(name), dev))
        elif config in ("twin", "twin-served"):
            prev = os.environ.get(rs.TWIN_ENV)
            os.environ[rs.TWIN_ENV] = "served" if config == "twin-served" else "twin"
            try:
                for name, lin in self.linears.items():
                    info = self.plan[name]
                    mod, _ = make_twin(lin.weight.detach(), lin.bias, dev, codec=info["codec"],
                                       widths=info.get("widths"))
                    self._set(name, mod)
                for name in self.experts:
                    widths = tuple(self.plan[f"{name}.{self.fused[name][0]}"].get("widths") or (3, 8))
                    if name in self.shared:  # slot k+1: the [E+1] buffers, the compressed arm's records
                        block, _mlp, path, bufs = self.shared[name]
                        twin = make_experts_twin(self._detached(name), bufs, widths, None, dev,
                                                 shared=self._detached_mlp(name), shared_path=path)
                        self._set(name, twin)
                        install_shared_slot(block, twin)
                        continue
                    self._set(name, make_experts_twin(self._detached(name),
                                                      {p: w.detach() for p, w in self.params[name].items()},
                                                      widths, None, dev))
            finally:
                if prev is None:
                    os.environ.pop(rs.TWIN_ENV, None)
                else:
                    os.environ[rs.TWIN_ENV] = prev
            from drinkme.serving.kernel_route import route_kernels

            route_kernels(self.model, dev)  # the twin's raw fallbacks get the raw GEMV, as the bench's twin
        else:
            raise ValueError(f"no stock-tree config {config!r}")
        impl = self.model.config._experts_implementation
        want = "eager" if config == "eager" else "grouped_mm"
        if impl != want:
            raise RuntimeError(f"{config}: experts implementation {impl!r}, want {want!r}")
        self.applied = config


# ------------------------------------------------------------------ steps ---

def _load_prompts(work, tok) -> list[dict]:
    with open(PROMPTS) as f:
        spec = json.load(f)
    if spec["seed"] != SEED or spec["tokens"] != N_TOKENS:
        raise SystemExit(f"{PROMPTS}: seed/tokens {spec['seed']}/{spec['tokens']}, this script "
                         f"{SEED}/{N_TOKENS}")
    out = []
    for p in spec["prompts"]:
        kw = {"tools": p["tools"]} if p.get("tools") else {}
        ids = tok.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=True, **kw)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = [int(t) for t in ids]
        out.append({**p, "ids": ids, "n_prompt": len(ids),
                    "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
    with open(os.path.join(work, "prompts.json"), "w") as f:
        json.dump([{k: v for k, v in p.items() if k not in ("messages", "tools")} for p in out], f)
    return out


def _done(work, config, pid) -> bool:
    return os.path.exists(os.path.join(work, config, f"{pid}.npz"))


def _save(work, config, pid, st: dict, meta: dict):
    import numpy as np

    os.makedirs(os.path.join(work, config), exist_ok=True)
    tmp = os.path.join(work, config, f"{pid}.tmp.npz")
    np.savez(tmp, **st, meta=json.dumps(meta))
    os.replace(tmp, os.path.join(work, config, f"{pid}.npz"))


def _ref_path(work, pid):
    return os.path.join(work, "ref", f"{pid}.pt")


def _full_path(work, pid):
    return os.path.join(work, CALIB_REF, f"{pid}.pt")


def eos_ids(snap: str) -> list[int]:
    """The ids the reference's greedy pick masks: generation_config.json's
    eos_token_id (Qwen3: <|im_end|> and <|endoftext|>; Nemotron 3.5: </s>
    and <|im_end|>), else config.json's when a checkpoint ships no
    generation config."""
    for fn in ("generation_config.json", "config.json"):
        path = os.path.join(snap, fn)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            eos = json.load(f).get("eos_token_id")
        if eos is not None:
            return [int(e) for e in (eos if isinstance(eos, list) else [eos])]
    raise SystemExit(f"{snap}: no eos_token_id in generation_config.json or config.json")


def pin_unfused(suffix: str) -> dict:
    """The stock tree's fusions (serving/fusion.py) and Mamba2 prefill
    (serving/mamba_prefill.py) for this step: with no suffix every fusion
    OFF, each DRINKME_FUSED_<NAME>=0, and DRINKME_MAMBA_PREFILL=torch, so
    the reference and the floors are transformers' forwards whatever
    fusion.DEFAULTS and the ROCm default say (every receipt so far measured
    them so, before the fusions and the route existed); a knob set on then
    refuses. With a suffix (a config re-measured under the knobs as given:
    the twin at the served rows beside a fused arm) the environment
    stands. Returns the knobs as the step ran."""
    from drinkme.codec.swap_experts import GROUPED_ENV
    from drinkme.serving import fusion, mamba_prefill

    if not suffix:
        on = [f"{n}=1" for n in (*fusion.ENV.values(), GROUPED_ENV) if os.environ.get(n, "").strip() == "1"]
        if os.environ.get(mamba_prefill.ENV, "").strip().lower() == "fla":
            on.append(f"{mamba_prefill.ENV}=fla")
        if on:
            raise SystemExit(f"{', '.join(on)}: the reference and floors are measured on transformers' "
                             "forwards; re-measure a fused config with --suffix")
        for n in fusion.ENV.values():
            os.environ[n] = "0"
        os.environ[mamba_prefill.ENV] = "torch"
        # the twins' experts on the per-pair route below 128 tokens, as every
        # floor before the grouped route was measured (codec/swap_experts.py)
        os.environ[GROUPED_ENV] = "0"
    return _knobs()


def _setup(a, step):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    avail = _available_gb()
    if not avail >= a.min_available_gb:
        raise SystemExit(f"MemAvailable {avail:.1f} GB < {a.min_available_gb} GB: not loading the model")
    import torch

    import drinkme
    from drinkme.codec import swap_experts
    from drinkme.serving.checkpoint import resolve_source, tokenizer

    torch.set_grad_enabled(False)
    print(f"drinkme {drinkme.__file__}; MemAvailable {avail:.1f} GB", flush=True)
    with open(os.path.join(a.pack_dir, "meta.json")) as f:
        meta = json.load(f)
    repo, rev = meta["hfRepo"], meta["revision"]
    snap, resolved = resolve_source(repo, rev, a.pack_dir)
    tok = tokenizer(snap, None)
    os.makedirs(a.work, exist_ok=True)
    prompts = _load_prompts(a.work, tok)
    if swap_experts.prefill_min() != swap_experts.PREFILL_MIN_TOKENS:
        raise SystemExit(f"{swap_experts.PREFILL_MIN_ENV} is set: this gate measures the served routes")
    eos = eos_ids(snap)
    run_meta = {"step": step, "git": _git_head(), "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0), "repo": repo, "revision": resolved,
                "pack_manifest": meta.get("manifestSha256"), "eos_masked_ids": eos,
                "prefill_min": swap_experts.prefill_min(), "mem_available_gb": round(avail, 1),
                "load1": os.getloadavg()[0], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return torch, meta, repo, rev, snap, prompts, eos, run_meta


def _selected(prompts, only):
    if not only:
        return prompts
    keep = set(only.split(","))
    return [p for p in prompts if p["id"] in keep]


def _stock_configs(a) -> tuple[str, ...]:
    """The stock-tree configs this step measures: --configs, or every one of
    STOCK_CONFIGS (and the reference's re-run with --rerun-reference)."""
    if a.configs:
        configs = tuple(a.configs.split(","))
        bad = [c for c in configs if c not in STOCK_CONFIGS + ("stock",)]
        if bad:
            raise SystemExit(f"--configs {bad}: not stock-tree configs {STOCK_CONFIGS + ('stock',)}")
        return configs
    return STOCK_CONFIGS + (("stock",) if a.rerun_reference else ())


def _load_stock_tree(a, torch, meta, repo, rev, snap, eos, run_meta):
    from drinkme import arms
    from drinkme.codec.swap import STOCK_EXPERTS_ENV
    from drinkme.serving.kernel_route import route_kernels

    t0 = time.time()
    model = arms.load_stock_streaming(repo, rev, device="cuda", snap=snap)
    os.environ[STOCK_EXPERTS_ENV] = "transformers"  # the reference's experts: transformers' own
    route = route_kernels(model, "cuda")
    run_meta["load_s"] = round(time.time() - t0, 1)
    run_meta["routing"] = route
    plan = {n: {"codec": i["codec"], "widths": i.get("widths")} for n, i in meta["tensorInfo"].items()}
    tree = StockTree(model, plan)
    sess = Session(model, eos)
    print(f"loaded in {run_meta['load_s']} s; {len(tree.experts)} experts modules, "
          f"{len(tree.linears)} packed Linears; route {route}", flush=True)
    return tree, sess


def step_stock(a) -> int:
    knobs = pin_unfused(a.suffix)
    torch, meta, repo, rev, snap, prompts, eos, run_meta = _setup(a, "stock")
    run_meta["fusion_knobs"] = knobs
    configs = _stock_configs(a)
    names = {c: c + a.suffix for c in configs}
    todo = [p for p in _selected(prompts, a.only)
            if not all(_done(a.work, names[c], p["id"]) for c in configs)]
    if not todo:
        print("stock step: every prompt done", flush=True)
        return 0
    if a.suffix:
        missing = [p["id"] for p in todo if not os.path.exists(_ref_path(a.work, p["id"]))]
        if missing:
            raise SystemExit(f"--suffix {a.suffix!r}: no reference for {missing[:4]}; references are made "
                             "unfused, by a stock step without --suffix")
    tree, sess = _load_stock_tree(a, torch, meta, repo, rev, snap, eos, run_meta)
    work0 = time.time()
    for p in todo:
        if time.time() - work0 > a.budget_s:
            print(f"budget {a.budget_s} s spent: stopping before {p['id']}", flush=True)
            break
        pid = p["id"]
        if not os.path.exists(_ref_path(a.work, pid)):
            tree.apply("stock")
            t = time.time()
            logits, toks, sets, masked = sess.run(p["ids"])
            os.makedirs(os.path.join(a.work, "ref"), exist_ok=True)
            torch.save({"ids": p["ids"], "tokens": toks, "logits": logits.cpu(), "sets": sets.cpu(),
                        "eos_masked": masked}, _ref_path(a.work, pid) + ".tmp")
            os.replace(_ref_path(a.work, pid) + ".tmp", _ref_path(a.work, pid))
            print(f"{pid}: reference {len(toks)} tokens in {time.time() - t:.1f} s "
                  f"(prompt {p['n_prompt']}, end-of-turn masked at {masked[:4]}{'...' if len(masked) > 4 else ''})",
                  flush=True)
        ref = torch.load(_ref_path(a.work, pid))
        ref_logits, ref_sets = ref["logits"].cuda(), ref["sets"].cuda()
        for config in configs:
            name = names[config]
            if _done(a.work, name, pid):
                continue
            tree.apply(config)
            t = time.time()
            logits, toks, sets, _ = sess.run(p["ids"], teacher=ref["tokens"])
            secs = time.time() - t
            st = _stats(logits, ref_logits, sets, ref_sets, eos)
            _save(a.work, name, pid, st, dict(run_meta, config=name, seconds=round(secs, 1)))
            print(f"{pid} {name:12s} KL {st['kl'].mean():.3e} top-1 {st['top1'].mean():.4f} "
                  f"router {st['router_overlap'].mean():.4f} ({secs:.1f} s)", flush=True)
        tree.restore()
    left = [p["id"] for p in prompts if not all(_done(a.work, names[c], p["id"]) for c in configs)]
    print(f"stock step: {len(prompts) - len(left)} of {len(prompts)} prompts done"
          + (f"; run again for {len(left)} more" if left else ""), flush=True)
    return 0


def _knobs() -> dict:
    """Every fusion knob (serving/fusion.py), the Mamba2 prefill's
    (serving/mamba_prefill.py) and the grouped experts route's
    (codec/swap_experts.py) as this process has them."""
    from drinkme.codec.swap_experts import GROUPED_ENV
    from drinkme.serving import fusion, mamba_prefill

    return {n: os.environ.get(n) for n in (*fusion.ENV.values(), mamba_prefill.ENV, GROUPED_ENV)}


def step_arm(a) -> int:
    torch, meta, repo, rev, snap, prompts, eos, run_meta = _setup(a, "arm")
    from drinkme import arms
    from drinkme.serving.kernel_route import route_kernels

    run_meta["fusion_knobs"] = _knobs()
    name, calib = a.name, CALIB_PREFIX + a.name

    def wants(pid):  # its stats, and its calibration pair's once the full-sequence reference exists
        return not _done(a.work, name, pid) or (os.path.exists(_full_path(a.work, pid))
                                                and not _done(a.work, calib, pid))
    todo = [p for p in _selected(prompts, a.only) if wants(p["id"])]
    missing = [p["id"] for p in todo if not os.path.exists(_ref_path(a.work, p["id"]))]
    if missing:
        raise SystemExit(f"no reference for {missing[:4]}: run the stock step first (the floors come first)")
    if not todo:
        print("arm step: every prompt done", flush=True)
        return 0
    t0 = time.time()
    model, _stats_list, _ = arms.load_pack_compressed(repo, rev, a.pack_dir, device="cuda", snap=snap)
    route = route_kernels(model, "cuda")
    run_meta["load_s"] = round(time.time() - t0, 1)
    run_meta["routing"] = route
    run_meta["verify_rows"] = a.verify_rows
    sess = VerifySession(model, eos, a.verify_rows) if a.verify_rows > 1 else Session(model, eos)
    print(f"loaded in {run_meta['load_s']} s; route {route}", flush=True)
    work0 = time.time()
    for p in todo:
        if time.time() - work0 > a.budget_s:
            print(f"budget {a.budget_s} s spent: stopping before {p['id']}", flush=True)
            break
        pid = p["id"]
        ref = torch.load(_ref_path(a.work, pid))
        t = time.time()
        logits, toks, sets, _ = sess.run(p["ids"], teacher=ref["tokens"])
        secs = time.time() - t
        st = _stats(logits, ref["logits"].cuda(), sets, ref["sets"].cuda(), eos)
        _save(a.work, name, pid, st, dict(run_meta, config=name, seconds=round(secs, 1)))
        print(f"{pid} {name:12s} KL {st['kl'].mean():.3e} top-1 {st['top1'].mean():.4f} "
              f"router {st['router_overlap'].mean():.4f} ({secs:.1f} s)", flush=True)
        if os.path.exists(_full_path(a.work, pid)):
            full = torch.load(_full_path(a.work, pid))
            st = _stats(logits, full["logits"].cuda(), sets, full["sets"].cuda(), eos)
            _save(a.work, calib, pid, st, dict(run_meta, config=calib, seconds=round(secs, 1)))
            print(f"{pid} {calib:12s} KL {st['kl'].mean():.3e} top-1 {st['top1'].mean():.4f} "
                  f"(against the full-sequence reference)", flush=True)
    left = [p["id"] for p in prompts if wants(p["id"])]
    print(f"arm step: {len(prompts) - len(left)} of {len(prompts)} prompts done"
          + (f"; run again for {len(left)} more" if left else ""), flush=True)
    return 0


def step_calib(a) -> int:
    """CALIBRATION (module docstring): per prompt, the stock tree's one
    forward over the prompt and the reference's tokens (kept whole under
    fullseq/), then calib-stock (the stepwise reference itself) and each
    CALIB_CONFIGS config stepped as the stock step steps it, each judged
    against that full-sequence forward."""
    knobs = pin_unfused("")
    torch, meta, repo, rev, snap, prompts, eos, run_meta = _setup(a, "calib")
    run_meta["fusion_knobs"] = knobs
    names = [CALIB_PREFIX + "stock"] + [CALIB_PREFIX + c for c in CALIB_CONFIGS]
    todo = [p for p in _selected(prompts, a.only) if not all(_done(a.work, n, p["id"]) for n in names)]
    missing = [p["id"] for p in todo if not os.path.exists(_ref_path(a.work, p["id"]))]
    if missing:
        raise SystemExit(f"no reference for {missing[:4]}: run the stock step first")
    if not todo:
        print("calib step: every prompt done", flush=True)
        return 0
    tree, sess = _load_stock_tree(a, torch, meta, repo, rev, snap, eos, run_meta)
    work0 = time.time()
    for p in todo:
        if time.time() - work0 > a.budget_s:
            print(f"budget {a.budget_s} s spent: stopping before {p['id']}", flush=True)
            break
        pid = p["id"]
        ref = torch.load(_ref_path(a.work, pid))
        if not os.path.exists(_full_path(a.work, pid)):
            tree.apply("stock")
            t = time.time()
            logits, sets = sess.full(p["ids"], ref["tokens"])
            secs = time.time() - t
            os.makedirs(os.path.join(a.work, CALIB_REF), exist_ok=True)
            torch.save({"ids": p["ids"], "tokens": ref["tokens"], "logits": logits.cpu(), "sets": sets.cpu(),
                        "seconds": round(secs, 2)}, _full_path(a.work, pid) + ".tmp")
            os.replace(_full_path(a.work, pid) + ".tmp", _full_path(a.work, pid))
            print(f"{pid}: full-sequence forward over {len(p['ids']) + N_TOKENS - 1} tokens in {secs:.1f} s",
                  flush=True)
        full = torch.load(_full_path(a.work, pid))
        f_logits, f_sets = full["logits"].cuda(), full["sets"].cuda()
        steps = [("stock", None)] + [(c, c) for c in CALIB_CONFIGS]
        for config, apply in steps:
            name = CALIB_PREFIX + config
            if _done(a.work, name, pid):
                continue
            t = time.time()
            if apply is None:  # the stepwise reference, as the stock step stored it
                logits, sets = ref["logits"].cuda(), ref["sets"].cuda()
            else:
                tree.apply(apply)
                logits, _toks, sets, _ = sess.run(p["ids"], teacher=ref["tokens"])
            secs = time.time() - t
            st = _stats(logits, f_logits, sets, f_sets, eos)
            _save(a.work, name, pid, st, dict(run_meta, config=name, seconds=round(secs, 1)))
            print(f"{pid} {name:12s} KL {st['kl'].mean():.3e} top-1 {st['top1'].mean():.4f} "
                  f"router {st['router_overlap'].mean():.4f} ({secs:.1f} s)", flush=True)
        tree.restore()
    left = [p["id"] for p in prompts if not all(_done(a.work, n, p["id"]) for n in names)]
    print(f"calib step: {len(prompts) - len(left)} of {len(prompts)} prompts done"
          + (f"; run again for {len(left)} more" if left else ""), flush=True)
    return 0


# ----------------------------------------------------------------- report ---

def verdict(arm: dict, floor: dict) -> dict:
    """The spec's pass rule for one arm against one floor, each
    {"kl_mean", "top1", "prompt_kl": {id: mean}} over the same positions."""
    kl_ok = arm["kl_mean"] <= KL_FACTOR * floor["kl_mean"]
    top1_ok = arm["top1"] >= floor["top1"] - TOP1_SLACK
    worst = max(arm["prompt_kl"], key=arm["prompt_kl"].get)
    prompt_ok = arm["prompt_kl"][worst] <= PROMPT_FACTOR * floor["kl_mean"]
    return {"pass": bool(kl_ok and top1_ok and prompt_ok),
            "kl_mean_ratio": arm["kl_mean"] / floor["kl_mean"] if floor["kl_mean"] else float("inf"),
            "kl_ok": bool(kl_ok), "top1_ok": bool(top1_ok), "top1_delta_pp": 100 * (arm["top1"] - floor["top1"]),
            "worst_prompt": worst, "worst_prompt_ratio": (arm["prompt_kl"][worst] / floor["kl_mean"]
                                                          if floor["kl_mean"] else float("inf")),
            "prompt_ok": bool(prompt_ok)}


def summarize(per_prompt: dict, categories: dict) -> dict:
    """Pooled stats over every prompt's positions, per category, and per
    prompt. `per_prompt` {id: {"kl": array, "top1": array}}."""
    import numpy as np

    kl = np.concatenate([v["kl"] for v in per_prompt.values()])
    top1 = np.concatenate([v["top1"] for v in per_prompt.values()])
    out = {"positions": int(kl.size), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
           "kl_p99": float(np.quantile(kl, 0.99)), "kl_max": float(kl.max()), "top1": float(top1.mean()),
           "prompt_kl": {k: float(v["kl"].mean()) for k, v in per_prompt.items()},
           "prompt_top1": {k: float(v["top1"].mean()) for k, v in per_prompt.items()}}
    out["by_category"] = {}
    for cat in CATEGORIES:
        ids = [k for k in per_prompt if categories.get(k) == cat]
        if ids:
            ck = np.concatenate([per_prompt[k]["kl"] for k in ids])
            ct = np.concatenate([per_prompt[k]["top1"] for k in ids])
            worst = max(ids, key=lambda k: out["prompt_kl"][k])
            out["by_category"][cat] = {"prompts": len(ids), "kl_mean": float(ck.mean()),
                                       "top1": float(ct.mean()), "worst_prompt": worst,
                                       "worst_prompt_kl": out["prompt_kl"][worst]}
    return out


def step_report(a) -> int:
    import numpy as np

    with open(os.path.join(a.work, "prompts.json")) as f:
        prompts = json.load(f)
    ids = [p["id"] for p in prompts]
    cats = {p["id"]: p["category"] for p in prompts}
    import torch

    configs = {}
    extra = tuple(c for c in (a.arms.split(",") if a.arms else ()) if c not in ARM_CONFIGS)
    for config in STOCK_CONFIGS + ARM_CONFIGS + extra:
        files = {pid: os.path.join(a.work, config, f"{pid}.npz") for pid in ids}
        if not all(os.path.exists(f) for f in files.values()):
            print(f"{config}: {sum(os.path.exists(f) for f in files.values())} of {len(ids)} prompts; "
                  "left out", flush=True)
            continue
        configs[config] = {pid: dict(np.load(f, allow_pickle=False)) for pid, f in files.items()}
    if not configs:
        raise SystemExit("no config has every prompt: nothing to report")
    eos = json.loads(str(next(iter(next(iter(configs.values())).values()))["meta"]))["eos_masked_ids"]
    refs = {}
    for pid in ids:
        r = torch.load(_ref_path(a.work, pid))
        f = r["logits"].float()
        f[:, eos] = float("-inf")
        v = f.topk(2, -1).values
        # the reference's masked pick is its token; its margin there is the fork's stock side
        refs[pid] = {"tokens": r["tokens"], "eos_masked": r["eos_masked"],
                     "margin": [round(float(x), 4) for x in (v[:, 0] - v[:, 1])]}
    receipt = {"what": "MoE parity gate: teacher-forced KL and top-1 against "
                       "stock's greedy continuation, per config, against two BF16 noise floors",
               "procedure": {"prompts": len(ids), "tokens": N_TOKENS, "seed": SEED,
                             "prompt_file": "bench/moe_agreement_prompts.json",
                             "decode_route": "prompt prefilled as served (one forward; experts on the "
                                             "transient route at T >= 128), then 255 T = 1 steps over the "
                                             "KV cache: every Linear on its M = 1 GEMV, every "
                                             "CompressedExperts on its decode route",
                             "reference": "stock tree, experts on transformers' grouped_mm, routed by "
                                          "route_kernels (stable router); greedy, end-of-turn ids masked",
                             "kl": "KL(p_stock || p_arm), float64 over the raw logits",
                             "pass_rule": f"pooled mean KL <= {KL_FACTOR}x floor; top-1 >= floor - "
                                          f"{100 * TOP1_SLACK} pp; no prompt's mean KL > {PROMPT_FACTOR}x "
                                          "floor's pooled mean KL",
                             "gate_floor": GATE_FLOOR, "floors": FLOORS},
               "prompts": [{k: v for k, v in p.items() if k != "ids"} for p in prompts],
               "steps": {}, "configs": {}, "verdicts": {}, "router": {}, "forks": {},
               "bitwise": {}}
    for config, per in configs.items():
        any_meta = json.loads(str(next(iter(per.values()))["meta"]))
        receipt["steps"][config] = {k: any_meta.get(k) for k in ("step", "git", "torch", "device", "revision",
                                                                  "pack_manifest", "routing", "prefill_min",
                                                                  "eos_masked_ids", "load_s", "fusion_knobs")}
        receipt["steps"][config]["seconds"] = sum(json.loads(str(v["meta"]))["seconds"] for v in per.values())
        receipt["configs"][config] = summarize(per, cats)
        ov = np.stack([v["router_overlap"] for v in per.values()]).mean(0)
        ex = np.stack([v["router_exact"] for v in per.values()]).mean(0)
        receipt["router"][config] = {"overlap_mean": float(ov.mean()), "exact_mean": float(ex.mean()),
                                     "overlap_min_layer": int(ov.argmin()), "overlap_min": float(ov.min()),
                                     "per_layer_overlap": [round(float(x), 5) for x in ov],
                                     "per_layer_exact": [round(float(x), 5) for x in ex]}
        forks = {pid: fork(refs[pid]["tokens"], [int(x) for x in v["pick"]], refs[pid]["margin"],
                           [round(float(x), 4) for x in v["margin"]]) for pid, v in per.items()}
        parts = [r["at"] for r in forks.values() if r["at"] is not None]
        receipt["forks"][config] = {
            "parted": len(parts), "of": len(forks),
            "near_tie": sum(1 for r in forks.values() if r.get("near_tie") is True),
            "above_margin": sum(1 for r in forks.values() if r.get("near_tie") is False),
            "first_part_median": float(np.median(parts)) if parts else None,
            "per_prompt": forks}
    receipt["forks"]["near_tie_margin"] = NEAR_TIE_MARGIN
    # bitwise identity between configs, per position
    names = list(configs)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            same = [int((configs[x][pid]["digest"] == configs[y][pid]["digest"]).sum()) for pid in ids]
            receipt["bitwise"][f"{x} == {y}"] = {"positions_equal": sum(same), "of": N_TOKENS * len(ids)}
    for arm in [c for c in configs if c not in FLOORS]:
        receipt["verdicts"][arm] = {floor: verdict(receipt["configs"][arm], receipt["configs"][floor])
                                    for floor in FLOORS if floor in receipt["configs"]}
    # the reference re-run, on the prompts it was asked for: reproducible run to run?
    rerun = {pid: dict(np.load(os.path.join(a.work, "stock", f"{pid}.npz"))) for pid in ids
             if os.path.exists(os.path.join(a.work, "stock", f"{pid}.npz"))}
    if rerun:
        receipt["reference_rerun"] = {"prompts": sorted(rerun), "kl_max": max(float(v["kl"].max()) for v in rerun.values()),
                                      "top1": float(np.mean([v["top1"].mean() for v in rerun.values()])),
                                      "router_exact": float(np.mean([v["router_exact"].mean() for v in rerun.values()]))}
    receipt["calibration"] = calibration(a.work, ids, cats)
    receipt["gate_arm"] = a.gate_arm
    gate = receipt["verdicts"].get(a.gate_arm, {}).get(GATE_FLOOR)
    receipt["verdict"] = ("PASS" if gate and gate["pass"] else "FAIL" if gate else "INCOMPLETE")
    receipt["eos_masked_positions"] = {pid: refs[pid]["eos_masked"] for pid in ids if refs[pid]["eos_masked"]}
    with open(a.json, "w") as f:
        json.dump(receipt, f, indent=1, default=float)
    _print_report(receipt)
    return 0


def calibration(work, ids, cats) -> dict | None:
    """CALIBRATION's receipt: every calib-<config> with every prompt,
    summarized against the full-sequence reference; the rule a diagnostic
    of the same form is judged by against the pair (calib-twin), and that
    rule applied to each other calib config here. None when no
    full-sequence reference was made."""
    import numpy as np

    if not os.path.isdir(os.path.join(work, CALIB_REF)):
        return None
    per = {}
    for d in sorted(os.listdir(work)):
        if not d.startswith(CALIB_PREFIX):
            continue
        files = {pid: os.path.join(work, d, f"{pid}.npz") for pid in ids}
        if all(os.path.exists(f) for f in files.values()):
            per[d] = {pid: dict(np.load(f, allow_pickle=False)) for pid, f in files.items()}
        else:
            print(f"{d}: {sum(os.path.exists(f) for f in files.values())} of {len(ids)} prompts; left out",
                  flush=True)
    pair = CALIB_PREFIX + CALIB_CONFIGS[0]
    out = {"reference": "the stock tree (routed as the stock step's; experts on transformers' grouped_mm, "
                        "every fusion off) in ONE forward with no cache over the prompt and the stepwise "
                        "reference's tokens: the prefill path (Mamba2's chunked scan, a DeltaNet's chunked "
                        "recurrence, grouped_mm, F.linear) at every position",
           "kl": "KL(p_fullseq || p_config), float64 over the raw logits",
           "pair": pair, "rule": f"a diagnostic of this form (a served arm stepwise against a full-sequence "
                                  f"BF16 reference) passes at pooled mean KL <= {KL_FACTOR}x the pair's and no "
                                  f"prompt's mean KL above {PROMPT_FACTOR}x the pair's pooled mean",
           "configs": {}, "router": {}, "against_pair": {}}
    for name, cfg in per.items():
        out["configs"][name] = summarize(cfg, cats)
        ov = np.stack([v["router_overlap"] for v in cfg.values()]).mean(0)
        ex = np.stack([v["router_exact"] for v in cfg.values()]).mean(0)
        out["router"][name] = {"overlap_mean": float(ov.mean()), "exact_mean": float(ex.mean())}
    if pair in out["configs"]:
        for name, s in out["configs"].items():
            if name != pair:
                v = verdict(s, out["configs"][pair])
                out["against_pair"][name] = {k: v[k] for k in ("kl_mean_ratio", "worst_prompt",
                                                               "worst_prompt_ratio", "kl_ok", "prompt_ok")}
                out["against_pair"][name]["pass"] = bool(v["kl_ok"] and v["prompt_ok"])
    return out


def _print_report(r):
    print(f"{'config':12s} {'mean KL':>10s} {'median':>10s} {'p99':>10s} {'max':>9s} {'top-1':>7s} "
          f"{'worst prompt':>22s} {'router':>7s} {'exact':>6s} {'forks':>6s}")
    for c, s in r["configs"].items():
        worst = max(s["prompt_kl"], key=s["prompt_kl"].get)
        fk = r["forks"].get(c, {})
        print(f"{c:12s} {s['kl_mean']:10.3e} {s['kl_median']:10.3e} {s['kl_p99']:10.3e} {s['kl_max']:9.2e} "
              f"{s['top1']:7.4f} {worst:>12s} {s['prompt_kl'][worst]:9.2e} "
              f"{r['router'][c]['overlap_mean']:7.4f} {r['router'][c]['exact_mean']:6.3f} "
              f"{fk.get('parted', 0):>2}/{fk.get('of', 0)}")
    for arm, by in r["verdicts"].items():
        for floor, v in by.items():
            tag = " (the gate)" if floor == GATE_FLOOR and arm == r.get("gate_arm", "compressed") else ""
            print(f"{arm} vs floor {floor}{tag}: {'PASS' if v['pass'] else 'FAIL'} — KL {v['kl_mean_ratio']:.3f}x "
                  f"(<= {KL_FACTOR}), top-1 {v['top1_delta_pp']:+.3f} pp (>= -{100 * TOP1_SLACK}), worst prompt "
                  f"{v['worst_prompt']} {v['worst_prompt_ratio']:.2f}x (<= {PROMPT_FACTOR})")
    for k, v in r["bitwise"].items():
        print(f"bitwise {k}: {v['positions_equal']} of {v['of']} positions")
    cal = r.get("calibration")
    if cal:
        for c, s in cal["configs"].items():
            worst = max(s["prompt_kl"], key=s["prompt_kl"].get)
            print(f"calibration {c:16s} vs full-sequence: mean KL {s['kl_mean']:.3e} p99 {s['kl_p99']:.3e} "
                  f"top-1 {s['top1']:.4f} worst {worst} {s['prompt_kl'][worst]:.2e}")
        for c, v in cal["against_pair"].items():
            print(f"calibration {c} against the pair {cal['pair']}: KL {v['kl_mean_ratio']:.3f}x, worst prompt "
                  f"{v['worst_prompt']} {v['worst_prompt_ratio']:.2f}x: {'PASS' if v['pass'] else 'FAIL'}")
    print(f"VERDICT: {r['verdict']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("prompts", help="write the committed prompt file")
    for name in ("stock", "arm", "calib"):
        s = sub.add_parser(name)
        s.add_argument("--pack-dir", required=True)
        s.add_argument("--work", required=True)
        s.add_argument("--budget-s", type=float, default=420.0,
                       help="stop between prompts after this much work (a step fits one call)")
        s.add_argument("--only", default=None, help="comma-separated prompt ids")
        s.add_argument("--min-available-gb", type=float, default=MIN_AVAILABLE_GB,
                       help="refuse to load below this MemAvailable (default %(default)s)")
        if name == "stock":
            s.add_argument("--rerun-reference", action="store_true",
                           help="also teacher-force the reference config itself (KL 0 if reproducible)")
            s.add_argument("--configs", default=None,
                           help=f"comma-separated stock-tree configs (default: {','.join(STOCK_CONFIGS)})")
            s.add_argument("--suffix", default="",
                           help="store each config as <config><suffix>, measured under the fusion knobs as "
                                "given (without it every fusion is pinned off); the references must exist")
        elif name == "arm":
            s.add_argument("--name", default="compressed",
                           help="the config the arm's results are stored as (another name keeps a second "
                                "arm beside compressed: the same pack under other DRINKME_* knobs, e.g. "
                                "the fused decode kernels)")
            s.add_argument("--verify-rows", type=int, default=0,
                           help="M >= 2: the MTP-served path, the teacher's tokens fed M rows at a time "
                                "through the speculative verify's forward over serve's cache "
                                "(VerifySession); 0, the decode route one token at a time")
    r = sub.add_parser("report")
    r.add_argument("--work", required=True)
    r.add_argument("--json", required=True)
    r.add_argument("--arms", default=None, help="comma-separated arm configs to report beside compressed")
    r.add_argument("--gate-arm", default="compressed", help="the arm the verdict is the gate's for")
    a = ap.parse_args(argv)
    if a.step == "prompts":
        with open(PROMPTS, "w") as f:
            json.dump(build_prompts(), f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(f"wrote {PROMPTS}")
        return 0
    return {"stock": step_stock, "arm": step_arm, "calib": step_calib, "report": step_report}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
