"""The suffix cache's real-model gate (src/drinkme/serving/suffix_cache.py,
docs/serve.md#suffix-cache-reuse): realistic mid-context edits, each served
by a server WITHOUT --suffix-cache (the full re-prefill, the reference) and
by one WITH it, compared by what matters: whether the answer is still right
(semantic agreement) and how much sooner the first token came.

Every text here is synthetic, written for this gate: a coding agent's
transcript over a made-up repository, and a planning conversation with a
made-up user. No session log, private or otherwise, is used.

Each scenario is two requests on one conversation:
  1. WARM: the history up to a question, max_tokens 1. The slot then holds
     exactly that prompt.
  2. EDITED: the same history with one edit (an early tool result
     truncated or replaced, the system prompt's memory block rewritten, a
     rule added to it, the first user message corrected, early turns
     compacted into a summary), then a canned reply to the warm question
     and a new question whose answer the scenario knows. Thinking is off
     and temperature 0, so the answer is short and checkable.
On the exact server the edited request is plain prefix reuse: everything
after the edit is prefilled again. On the suffix-cache server the history
after the edit is moved, and only the edit and the new turn are prefilled.

A reply is RIGHT when it matches every `expect` pattern and no `forbid`
pattern (case-insensitive). The comparison never asks for the same text:
the suffix cache reuses states computed under the old context, so replies
can differ in wording; it reports how many scenarios each server got right,
and in how many the two agree on right or wrong. The mechanics verdict is
separate and is the only one the exit status carries: the same prompts on
both servers, and on the suffix-cache server every edited request reusing
more of its prompt than the exact server did.

Run on a test port (never 3215), one server at a time, the same model:

    drinkme serve --model <model> --port 3299 > exact.log 2>&1 &
    PYTHONPATH=src .venv/bin/python bench/suffix_cache_gate.py --port 3299 \\
        --arm exact --out scr-exact.json --server-log exact.log
    # stop it, then
    drinkme serve --model <model> --port 3299 --suffix-cache > scr.log 2>&1 &
    PYTHONPATH=src .venv/bin/python bench/suffix_cache_gate.py --port 3299 \\
        --arm scr --out scr-on.json --server-log scr.log
    PYTHONPATH=src .venv/bin/python bench/suffix_cache_gate.py \\
        --compare scr-exact.json scr-on.json

`--arm exact` refuses a server whose /health reports the suffix cache on,
and `--arm scr` one whose /health does not. Each arm first runs a short
rehearsal scenario, not reported, so one-time kernel compiles land on
neither side of the comparison.

`--probe MODEL_DIR` needs no server and no weights: with the model's own
tokenizer and chat template it prints, per scenario, where the edited
prompt parts from the warm one, what plain prefix reuse keeps (the warm
request's context checkpoints at or below that point), and the suffix
cache's plan at its default price of a forward, or why it declines.
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import http.client
import json
import re
import sys
import time

# ------------------------------------------------------- the synthetic texts --

AGENT_SYSTEM = (
    "You are a careful software agent working in the `relay` repository, a small service "
    "that exports nightly data to object storage. You can read files with the read_file "
    "tool. Read before you conclude; never guess at a file's contents. When you answer, "
    "be brief and specific: name the file, the value and the line that matters.")
AGENT_TASK = ("The nightly export job failed last night for the eu-west region. Find out why "
              "and tell me what to fix. Start with the region configuration.")
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file of the repository.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]

_REGIONS = ["us-east", "us-west", "us-central", "ca-central", "sa-east", "eu-west", "eu-north",
            "eu-central", "eu-south", "uk-south", "me-central", "af-south", "ap-south",
            "ap-east", "ap-northeast", "ap-southeast", "au-east", "nz-north", "in-west",
            "jp-central", "kr-central", "sg-central", "id-west", "mx-central"]
_OWNERS = ["data-platform", "storage-core", "billing-infra", "analytics", "growth-data"]


def regions_yaml(eu_west_owner: str = "data-platform") -> str:
    """config/regions.yaml: one block per region, eu-west's among them."""
    out = ["# Export regions. Edited by hand; validated by tools/check_regions.py.",
           "defaults:", "  retention_days: 30", "  compression: zstd", "  max_part_mb: 256",
           "regions:"]
    for k, name in enumerate(_REGIONS):
        out += [f"  {name}:",
                f"    endpoint: https://storage.{name}.example.net",
                f"    export_bucket: exports-{name}-{1 + k % 3}",
                f"    retention_days: {30 + 15 * (k % 4)}",
                f"    owner: {eu_west_owner if name == 'eu-west' else _OWNERS[k % len(_OWNERS)]}",
                f"    window_utc: \"{(k * 7) % 24:02d}:00-{(k * 7 + 2) % 24:02d}:00\"",
                f"    enabled: {'false' if k % 11 == 10 else 'true'}"]
    return "\n".join(out) + "\n"


def export_py(max_retries: int) -> str:
    """jobs/export.py, with MAX_RETRIES as given."""
    out = ['"""Nightly export: read the day\'s partitions and write them as parquet parts."""',
           "", "import logging", "import time", "", "from relay import storage, partitions", "",
           "log = logging.getLogger(__name__)", "",
           f"MAX_RETRIES = {max_retries}  # per part, with exponential backoff",
           "BACKOFF_S = 2.0", "WRITER_ROLE = \"export-writer-v2\"", "",
           "REGION_ALIASES = {"]
    out += [f"    \"{name}\": \"{name}-{1 + k % 3}\"," for k, name in enumerate(_REGIONS)]
    out += ["}", ""]
    helpers = ["count_rows", "estimate_bytes", "split_parts", "part_name", "checksum",
               "write_manifest", "mark_done", "load_watermark", "save_watermark",
               "skip_empty"]
    for k, h in enumerate(helpers):
        out += [f"def {h}(day, region):",
                f'    """Step {k + 1} of the export for one region and day."""',
                f"    return partitions.step({k + 1}, day, REGION_ALIASES.get(region, region))", ""]
    out += ["def bucket_for(region):",
            '    """The bucket a region exports to: the alias decides the suffix."""',
            "    return f\"exports-{REGION_ALIASES[region]}\"", "",
            "def export(day, region):",
            "    bucket = bucket_for(region)",
            "    for part in split_parts(day, region):",
            "        for attempt in range(MAX_RETRIES):",
            "            try:",
            "                storage.put(bucket, part_name(day, part), part, role=WRITER_ROLE)",
            "                break",
            "            except storage.Throttled:",
            "                time.sleep(BACKOFF_S * 2 ** attempt)",
            "    write_manifest(day, region)", ""]
    return "\n".join(out)


def nightly_log() -> str:
    """logs/nightly-2026-10-15.log, with the eu-west failure in it."""
    out = []
    for k, name in enumerate(_REGIONS):
        t = f"2026-10-15T0{k % 6}:{(k * 13) % 60:02d}:{(k * 29) % 60:02d}Z"
        if name == "eu-west":
            out += [f"{t} INFO  export {name}: 14 parts planned, bucket exports-eu-west-1",
                    f"{t} INFO  export {name}: part-0001.parquet written (231 MB)",
                    f"{t} INFO  export {name}: part-0002.parquet written (229 MB)",
                    f"{t} ERROR export {name}: AccessDenied writing "
                    "s3://exports-eu-west-1/2026-10-15/part-0003.parquet "
                    "(role export-writer-v2): bucket policy allows export-writer-v1 only",
                    f"{t} ERROR export {name}: giving up after the first AccessDenied; "
                    "manifest not written"]
        else:
            out += [f"{t} INFO  export {name}: {8 + k % 9} parts planned",
                    f"{t} INFO  export {name}: done, manifest written"]
    return "\n".join(out) + "\n"


def agent_history(regions: str, export: str) -> list[dict]:
    """The agent's transcript: three tool calls and their results."""
    calls = [("config/regions.yaml", regions), ("jobs/export.py", export),
             ("logs/nightly-2026-10-15.log", nightly_log())]
    msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": AGENT_TASK}]
    notes = ["Reading the region configuration first.",
             "eu-west exports to exports-eu-west-2 by its config entry. Now the export job.",
             "The job builds the bucket from REGION_ALIASES. Now last night's log."]
    for k, ((path, body), note) in enumerate(zip(calls, notes)):
        msgs.append({"role": "assistant", "content": note, "tool_calls": [{
            "id": f"call_{k}", "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{k}", "content": body})
    return msgs


AGENT_WARM_Q = "Before you go on: summarize what you have found so far in two sentences."
AGENT_WARM_A = ("The eu-west export failed with AccessDenied while writing a part to its bucket. "
                "The log points at the bucket policy and the role the job writes with, so the "
                "fix is in the policy or in the job's settings.")

MEMORY = ("<memory_blocks>\n<human>\nName: {name}.\nRole: lead of a four-person data "
          "team at a regional grocery chain.\nPrefers short answers with a concrete example.\n"
          "Preferred programming language: {lang}.\nTimezone: {tz}.\n</human>\n<project>\n"
          "Building a nightly sales pipeline: point-of-sale exports land in object storage, "
          "are cleaned, aggregated per store and per day, and loaded into the reporting "
          "warehouse before 07:00 local time.\n</project>\n</memory_blocks>")
PLANNER_SYSTEM = ("You are a planning assistant for data engineering projects. Use what the "
                  "memory blocks say about the user. {rule}\n\n" + MEMORY)

PLANNER_TURNS = [
    ("I want to plan the nightly sales pipeline end to end. Can we start with ingestion? The "
     "stores upload CSV exports from the tills between 23:00 and 01:00.",
     "Start ingestion as a sensor on the landing bucket rather than a fixed schedule: each "
     "store's upload lands as one object per till, and the run begins once every store has "
     "written its end-of-day marker or at 01:30, whichever comes first. Keep the raw files "
     "untouched in a raw/ prefix, partitioned by business date and store id, so a bad clean "
     "step can always be replayed from the originals."),
    ("Good. How big should the batches be when we clean the files? Some stores send tiny "
     "files and the flagship store sends huge ones.",
     "Clean in batches of 512 files, regardless of size, and split any single file over 2 GB "
     "into 256 MB chunks before it enters a batch. That keeps each worker's memory flat, and "
     "512 is small enough that a failed batch costs a few minutes to redo. We settled the "
     "batch size at 512 for that reason; revisit it only if the store count doubles."),
    ("What checks should run during cleaning?",
     "Four checks, in this order: the header matches the till firmware's schema; every row "
     "has a store id, a till id, a timestamp and an amount; amounts parse as decimals with two "
     "places; and timestamps fall inside the business date. Rows that fail go to a quarantine "
     "table with the check's name, so the store operations team can see which tills send "
     "malformed data. A batch with more than 2 percent quarantined rows stops the run."),
    ("And the aggregation step?",
     "Aggregate twice: per store per day, and per store per hour for the staffing reports. "
     "Write both as partitioned tables keyed by business date. Use the clean rows only, and "
     "carry a row count and a checksum of the amounts into a small audit table, so the "
     "warehouse load can verify it received exactly what was aggregated."),
    ("How long should we keep each layer?",
     "Keep raw files for 30 days, cleaned rows for 90 days, and the aggregates indefinitely; "
     "the quarantine table keeps 180 days because store audits look back two quarters. The "
     "30-day raw retention is the one that matters for cost, and it is enough to replay any "
     "month-end close."),
    ("What about the warehouse load itself?",
     "Load with a merge on (business date, store id), never an append, so a rerun replaces a "
     "day instead of doubling it. Run the load after the audit table check passes, and post "
     "the row counts to the team channel. If the load has not finished by 06:30 local time, "
     "page the on-call engineer: the 07:00 deadline is when store managers open the reports."),
    ("Who should be on call for this?",
     "Rotate weekly across the team, with the person who last changed the pipeline as the "
     "secondary for the following week. Keep the runbook next to the code: how to replay a "
     "day from raw, how to release quarantined rows after a fix, and how to rerun the load "
     "for a single store."),
    ("Last planning question: how do we test changes before they reach production?",
     "Keep a fixture day: a full business date from twelve representative stores, anonymised, "
     "checked into the test data bucket. Every change runs the whole pipeline on it and "
     "compares the aggregates and the audit counts to the stored expected output. A change "
     "that moves any count must say why in its description."),
]
_CITIES = ["Rotterdam", "Utrecht", "Leiden", "Delft", "Gouda", "Haarlem", "Zwolle", "Breda",
           "Arnhem", "Tilburg", "Almere", "Amersfoort", "Dordrecht", "Alkmaar", "Hilversum"]


def store_list() -> str:
    """The store list a user pastes: 60 stores, store 017 the flagship."""
    rows = ["store | city | tills | opens | closes | upload window", "--- | --- | --- | --- | --- | ---"]
    for k in range(1, 61):
        tills = 24 if k == 17 else 3 + (k * 7) % 9
        city = "Rotterdam" if k == 17 else _CITIES[k % len(_CITIES)]
        rows.append(f"{k:03d} | {city} | {tills} | 0{7 + k % 2}:00 | "
                    f"{20 + k % 3}:00 | 23:{(k * 11) % 60:02d}-00:{(k * 17) % 60:02d}")
    return "\n".join(rows)


PLANNER_TURNS.insert(1, (
    "For reference, here is the store list operations sent me:\n\n" + store_list(),
    "Thanks. Sixty stores; store 017 in Rotterdam is the flagship with 24 tills, and the "
    "upload windows all close by 01:00, which fits the 01:30 cut-off for the ingestion run."))
PLANNER_WARM_Q = "Thanks. Can you list the stages we have agreed on, as one line each?"
PLANNER_WARM_A = ("Ingestion by sensor into raw/; cleaning in batches of 512 with four checks and "
                  "a quarantine table; aggregation per store per day and per hour with an audit "
                  "table; a merge load into the warehouse with a 06:30 page; weekly on-call; "
                  "a fixture day for testing.")


def planner_history(lang: str = "Python", tz: str = "UTC+2", rule: str = "",
                    name: str = "Robin Achterberg") -> list[dict]:
    msgs = [{"role": "system", "content": PLANNER_SYSTEM.format(lang=lang, tz=tz, rule=rule,
                                                                name=name)}]
    for u, a in PLANNER_TURNS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs


LEDGER_TASK = ("Set up the deployment plan for the `ledger` service. Requirements: it listens "
               "on port {port}, uses PostgreSQL {pg} with a dedicated database named ledger_main, "
               "runs two replicas behind the internal load balancer, and reads its secrets from "
               "the vault path kv/ledger/prod. Ask me before assuming anything else.")
LEDGER_TURNS = [
    ("Let's go through it piece by piece. First, the container image.",
     "Build the image from the service's Dockerfile on every merge to main, tag it with the "
     "commit hash and the semantic version, and push it to the internal registry. Scan it "
     "for known vulnerabilities in the same pipeline and block the release on any critical "
     "finding. Keep the last ten tags; older ones are pruned weekly."),
    ("How should the database migrations run?",
     "Run migrations as a separate job before the new replicas start, using the same image "
     "with the migrate entrypoint. Each migration must be backward compatible with the "
     "previous release, so the old replicas keep working while the new ones roll out. A "
     "failed migration stops the rollout and leaves the old replicas serving."),
    ("What health checks do we need?",
     "A liveness check that only confirms the process answers, and a readiness check that "
     "also opens a database connection and reads one row from a heartbeat table. The load "
     "balancer only sends traffic to replicas that pass readiness. Both checks answer on the "
     "service's admin path, not on the public API."),
    ("And the rollout itself?",
     "Roll out one replica at a time: start the new one, wait for readiness plus thirty "
     "seconds of clean error rates, then stop an old one. With two replicas that means the "
     "service never drops below one healthy instance. Abort and roll back automatically if "
     "the error rate doubles during the window."),
    ("How do we handle secrets rotation?",
     "The service reads its secrets at start and again whenever the vault lease is renewed, "
     "so a rotation needs no redeploy. Rotate the database password every thirty days; the "
     "vault policy for the service only grants read on its own path."),
    ("What should we monitor after launch?",
     "Request rate, error rate and latency percentiles per endpoint; database connection pool "
     "saturation; and the replication lag of the read replica the reports use. Alert on "
     "error rate and on pool saturation above 80 percent for five minutes."),
    ("Anything about backups?",
     "Take a full database backup nightly and keep write-ahead logs for point-in-time recovery "
     "over the last seven days. Restore the backup into a scratch database every Monday and "
     "run the service's smoke tests against it, so we know the backups actually restore."),
]
def ledger_env() -> str:
    """The environment file a user pastes: settings for the service."""
    names = ["HTTP_TIMEOUT_S", "POOL_MIN", "POOL_MAX", "LOG_LEVEL", "TRACE_SAMPLE", "CACHE_TTL_S",
             "RATE_LIMIT_RPS", "BATCH_LIMIT", "AUDIT_TOPIC", "FX_SOURCE", "REPORT_BUCKET",
             "FEATURE_FLAGS"]
    rows = []
    for env in ("dev", "staging", "prod"):
        for k, n in enumerate(names):
            rows.append(f"{env.upper()}_{n}={(k + 3) * (1 + len(env))}"
                        if n not in ("LOG_LEVEL", "AUDIT_TOPIC", "FX_SOURCE", "REPORT_BUCKET",
                                     "FEATURE_FLAGS")
                        else f"{env.upper()}_{n}={env}-{n.lower().replace('_', '-')}")
        rows.append("")
    return "\n".join(rows)


LEDGER_TURNS.insert(0, (
    "Here is the current environment file, so you know what is configured:\n\n" + ledger_env(),
    "Thanks. Three environments with the same twelve settings each; prod's pool is 20 to 25 "
    "connections by those numbers, and the audit topic is per environment."))
LEDGER_WARM_Q = "Good. What is still open in this plan?"
LEDGER_WARM_A = ("Mostly operational details: who owns the on-call rotation, the exact alert "
                 "thresholds per endpoint, and the capacity numbers for peak days.")


def ledger_history(port: int, pg: int = 16) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a deployment planning assistant."},
            {"role": "user", "content": LEDGER_TASK.format(port=port, pg=pg)},
            {"role": "assistant", "content": "Understood. Where do you want to start?"}]
    for u, a in LEDGER_TURNS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs


# --------------------------------------------------------------- scenarios --


@dataclasses.dataclass
class Scenario:
    name: str
    edit: str  # what the edit is, for the report
    warm: list  # messages ending with the warm question
    edited: list  # the edited history, the canned reply and the new question
    expect: list  # patterns a right answer matches, all of them
    forbid: list = dataclasses.field(default_factory=list)  # patterns it must not match
    key: str = ""  # the conversation key (prompt_cache_key), or none
    tools: bool = False


def _then(history, warm_q, warm_a, question):
    return history + [{"role": "user", "content": warm_q}, {"role": "assistant", "content": warm_a},
                      {"role": "user", "content": question}]


def _replace_tool(msgs, k, content):
    out, seen = [], 0
    for m in msgs:
        if m.get("role") == "tool":
            if seen == k:
                m = dict(m, content=content)
            seen += 1
        out.append(m)
    return out


def scenarios() -> list[Scenario]:
    agent = agent_history(regions_yaml(), export_py(7))
    planner = planner_history()
    ledger = ledger_history(8080)
    pruned = "[truncated by the harness to save context: config/regions.yaml, 1 file]"
    return [
        Scenario(
            "agent-truncate", "the first tool result (regions.yaml) truncated",
            agent + [{"role": "user", "content": AGENT_WARM_Q}],
            _then(_replace_tool(agent, 0, pruned), AGENT_WARM_Q, AGENT_WARM_A,
                  "Which role was the job writing with when it failed, and what is MAX_RETRIES "
                  "set to in jobs/export.py?"),
            expect=[r"export-writer-v2", r"\b7\b"], tools=True),
        Scenario(
            "agent-replace-asked", "jobs/export.py replaced by a newer version (MAX_RETRIES 7 -> 3)",
            agent + [{"role": "user", "content": AGENT_WARM_Q}],
            _then(_replace_tool(agent, 1, export_py(3)), AGENT_WARM_Q, AGENT_WARM_A,
                  "What is MAX_RETRIES set to in jobs/export.py? Answer with the number."),
            expect=[r"\b3\b"], forbid=[r"\b7\b"], tools=True),
        Scenario(
            "agent-replace-later", "regions.yaml replaced by a short excerpt; asked about the log",
            agent + [{"role": "user", "content": AGENT_WARM_Q}],
            _then(_replace_tool(agent, 0, "eu-west:\n  export_bucket: exports-eu-west-2\n"),
                  AGENT_WARM_Q, AGENT_WARM_A,
                  "Which part file was being written when the error happened, and which role "
                  "does the bucket policy allow?"),
            expect=[r"part-0003", r"export-writer-v1"], tools=True),
        Scenario(
            "agent-config-replaced", "regions.yaml replaced: eu-west's owner changed (asked)",
            agent + [{"role": "user", "content": AGENT_WARM_Q}],
            _then(_replace_tool(agent, 0, regions_yaml("platform-security")), AGENT_WARM_Q,
                  AGENT_WARM_A,
                  "According to config/regions.yaml, which team owns the eu-west region? "
                  "Answer with the team name only."),
            expect=[r"platform-security"], forbid=[r"data-platform"], tools=True),
        Scenario(
            "memory-name-asked", "memory block: the user's name Robin Achterberg -> Sam Okafor",
            planner + [{"role": "user", "content": PLANNER_WARM_Q}],
            _then(planner_history(name="Sam Okafor"), PLANNER_WARM_Q, PLANNER_WARM_A,
                  "What is my name, according to what you know about me? Name only."),
            expect=[r"\bsam\b", r"okafor"], forbid=[r"robin", r"achterberg"]),
        Scenario(
            "first-message-version", "the first user message: PostgreSQL 16 -> 17 (a keyed client)",
            ledger + [{"role": "user", "content": LEDGER_WARM_Q}],
            _then(ledger_history(8080, pg=17), LEDGER_WARM_Q, LEDGER_WARM_A,
                  "Which PostgreSQL version does the ledger service use? Number only."),
            expect=[r"\b17\b"], forbid=[r"\b16\b"], key="gate-ledger-pg"),
        Scenario(
            "memory-edit-asked", "memory block: language Python -> Rust, timezone UTC+2 -> UTC-5",
            planner + [{"role": "user", "content": PLANNER_WARM_Q}],
            _then(planner_history("Rust", "UTC-5"), PLANNER_WARM_Q, PLANNER_WARM_A,
                  "From what you know about me: which programming language should an example "
                  "for me use, and what is 09:00 UTC in my timezone? Two short lines."),
            expect=[r"\brust\b", r"\b0?4[:.]00\b|\b4\s*(am|a\.m\.)"], forbid=[r"\bpython\b"]),
        Scenario(
            "memory-edit-unrelated", "memory block: timezone UTC+2 -> UTC+1; asked about the plan",
            planner + [{"role": "user", "content": PLANNER_WARM_Q}],
            _then(planner_history(tz="UTC+1"), PLANNER_WARM_Q, PLANNER_WARM_A,
                  "Remind me: what batch size did we settle on for cleaning, and how long do we "
                  "keep the raw files?"),
            expect=[r"\b512\b", r"\b30\b"]),
        Scenario(
            "system-rule-added", "a rule added to the system prompt (always reply in French)",
            planner + [{"role": "user", "content": PLANNER_WARM_Q}],
            _then(planner_history(rule="Always reply in French, whatever language the user "
                                       "writes in."),
                  PLANNER_WARM_Q, PLANNER_WARM_A,
                  "When does the on-call engineer get paged if the load is late?"),
            expect=[r"0?6\s*[:.h]\s*30", r"\b(le|la|les|si|est|sera|chargement|heure|astreinte)\b"],
            forbid=[r"\b(the|is|if|when)\b"]),
        Scenario(
            "first-message-corrected", "the first user message: port 8080 -> 9090 (a keyed client)",
            ledger + [{"role": "user", "content": LEDGER_WARM_Q}],
            _then(ledger_history(9090), LEDGER_WARM_Q, LEDGER_WARM_A,
                  "Remind me: which port must the ledger service listen on, and which "
                  "PostgreSQL version does it use?"),
            expect=[r"\b9090\b", r"\b16\b"], forbid=[r"\b8080\b"], key="gate-ledger"),
        Scenario(
            "compacted", "the first five messages compacted into one summary (a keyed client)",
            planner + [{"role": "user", "content": PLANNER_WARM_Q}],
            _then([planner[0], {"role": "user", "content":
                                "Summary of our earlier conversation: ingestion is a sensor on "
                                "the landing bucket keeping raw files under raw/, and cleaning "
                                "runs in fixed batches with four checks."},
                   {"role": "assistant", "content": "Yes, that is where we are."}] + planner[5:],
                  PLANNER_WARM_Q, PLANNER_WARM_A,
                  "How long do we keep the quarantine table, and why that long?"),
            expect=[r"\b180\b", r"audit|two quarters"], key="gate-planner"),
    ]


def rehearsal() -> Scenario:
    """A short edit, run first and not reported: one-time compiles."""
    hist = [{"role": "system", "content": "You are helpful. Version A."},
            {"role": "user", "content": "Rehearsal. " + " ".join(f"item {k}." for k in range(300))},
            {"role": "assistant", "content": "Noted."}]
    edited = [dict(hist[0], content="You are helpful. Version B, edited.")] + hist[1:]
    return Scenario("rehearsal", "", hist + [{"role": "user", "content": "And?"}],
                    edited + [{"role": "user", "content": "And?"},
                              {"role": "assistant", "content": "Yes."},
                              {"role": "user", "content": "Say ok."}], expect=[r"."])


# ------------------------------------------------------------------ driving --


def right(text: str, sc: Scenario) -> bool:
    t = text.strip()
    return (all(re.search(p, t, re.I | re.M) for p in sc.expect)
            and not any(re.search(p, t, re.I) for p in sc.forbid))


def health(port: int) -> dict | None:
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/health")
        r = c.getresponse()
        body = json.loads(r.read().decode() or "{}")
        c.close()
        return body if r.status == 200 else None
    except (OSError, ValueError):
        return None


def send(port: int, body: dict) -> dict:
    """One streamed request -> the reply and its timings: TTFT to the first
    reasoning or content delta (bench/serve_drive.py's definition)."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit(f"[gate] HTTP {r.status}: {r.read()[:400]!r}")
    t_first = None
    content, reasoning, usage, finish, buf = [], [], {}, None, b""
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        now = time.perf_counter()
        buf += chunk
        while b"\n\n" in buf:
            frame, buf = buf.split(b"\n\n", 1)
            if not frame.startswith(b"data: ") or frame[6:] == b"[DONE]":
                continue
            obj = json.loads(frame[6:])
            usage = obj.get("usage") or usage
            for ch in obj.get("choices", []):
                d = ch.get("delta", {})
                finish = ch.get("finish_reason") or finish
                if (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")) \
                        and t_first is None:
                    t_first = now
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or "")
    wall = time.perf_counter() - t0
    c.close()
    details = usage.get("prompt_tokens_details") or {}
    return {"content": "".join(content), "reasoning": "".join(reasoning), "finish": finish,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens", 0),
            "completion_tokens": usage.get("completion_tokens"),
            "ttft_s": None if t_first is None else t_first - t0, "wall_s": wall}


def body_for(model: str, sc: Scenario, messages: list, max_tokens: int) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if sc.tools:
        body["tools"] = TOOLS
    if sc.key:
        body["prompt_cache_key"] = sc.key
    return body


SCR_LINE = re.compile(r"\[drinkme\.engine\] suffix cache.*")


def log_lines(path: str | None, offset: int) -> tuple[list[str], int]:
    """The server log's suffix-cache lines since `offset`, and the new offset."""
    if not path:
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    return SCR_LINE.findall(data.decode(errors="replace")), offset + len(data)


def run_arm(port: int, model: str, max_tokens: int, log: str | None = None,
            send_fn=send, rehearse: bool = True, only=None) -> list[dict]:
    """Every scenario's warm and edited requests, in order (`only`: the
    names to run, all by default)."""
    offset = log_lines(log, 0)[1] if log else 0
    out = []
    todo = ([rehearsal()] if rehearse else []) + [
        sc for sc in scenarios() if not only or sc.name in only]
    for sc in todo:
        warm = send_fn(port, body_for(model, sc, sc.warm, 1))
        _, offset = log_lines(log, offset)
        edited = send_fn(port, body_for(model, sc, sc.edited, max_tokens))
        lines, offset = log_lines(log, offset)
        if sc.name == "rehearsal":
            print(f"[gate] rehearsal: warm ttft {warm['ttft_s']:.2f} s, edited cached "
                  f"{edited['cached_tokens']}/{edited['prompt_tokens']}", flush=True)
            continue
        rec = {"name": sc.name, "edit": sc.edit, "warm": warm, "edited": edited,
               "right": right(edited["content"], sc), "server": lines}
        out.append(rec)
        print(f"[gate] {sc.name}: warm prompt {warm['prompt_tokens']} ttft "
              f"{warm['ttft_s']:.2f} s; edited prompt {edited['prompt_tokens']}, cached "
              f"{edited['cached_tokens']}, ttft {edited['ttft_s']:.2f} s, "
              f"{'RIGHT' if rec['right'] else 'WRONG'}: {edited['content'].strip()[:160]!r}",
              flush=True)
        for line in lines:
            print("        " + line, flush=True)
    return out


def compare(exact: list, scr: list) -> tuple[bool, list[str]]:
    """(the mechanics verdict, the report's lines)."""
    lines = ["scenario                 prompt  cached exact -> scr   ttft exact -> scr (s)   "
             "right exact/scr  same text  similarity"]
    ok = len(exact) == len(scr) and len(exact) > 0
    saved_s, ratios, agree, right_e, right_s, same_n = 0.0, [], 0, 0, 0, 0
    for a, b in zip(exact, scr):
        ea, eb = a["edited"], b["edited"]
        if a["name"] != b["name"] or ea["prompt_tokens"] != eb["prompt_tokens"]:
            ok = False
            lines.append(f"  {a['name']}: not the same prompt ({ea['prompt_tokens']} vs "
                         f"{eb['prompt_tokens']} tokens)")
            continue
        if eb["cached_tokens"] <= ea["cached_tokens"]:
            ok = False
        ta, tb = ea["ttft_s"] or 0.0, eb["ttft_s"] or 0.0
        saved_s += ta - tb
        if tb > 0:
            ratios.append(ta / tb)
        right_e += a["right"]
        right_s += b["right"]
        agree += a["right"] == b["right"]
        same = ea["content"].strip() == eb["content"].strip()
        same_n += same
        sim = difflib.SequenceMatcher(None, ea["content"], eb["content"]).ratio()
        lines.append(f"  {a['name']:<22} {ea['prompt_tokens']:>6}   {ea['cached_tokens']:>6} -> "
                     f"{eb['cached_tokens']:<6}     {ta:6.2f} -> {tb:<6.2f}       "
                     f"{'R' if a['right'] else 'W'}/{'R' if b['right'] else 'W'}"
                     f"            {'yes' if same else 'no ':<3}        {sim:.2f}")
    n = len(scr)
    gm = 1.0
    for r in ratios:
        gm *= r
    gm = gm ** (1 / len(ratios)) if ratios else 0.0
    lines.append(f"time to first token saved: {saved_s:.2f} s over {n} edited requests "
                 f"(geometric mean speed-up {gm:.2f}x)")
    lines.append(f"semantic: right on {right_s}/{n} with the suffix cache, {right_e}/{n} with a "
                 f"full re-prefill; the two agree (both right or both wrong) on {agree}/{n}; "
                 f"identical text on {same_n}/{n} (reported, never required)")
    lines.append("MECHANICS PASS" if ok else
                 "MECHANICS FAIL: not the same prompts, or an edited request the suffix cache "
                 "did not reuse more of")
    return ok, lines


def probe(model_dir: str) -> list[str]:
    """--probe: each scenario's edited request against its warm one,
    rendered by drinkme's template code with the model's tokenizer."""
    from transformers import AutoTokenizer

    from drinkme.serving import ctx_checkpoints, prefill, suffix_cache
    from drinkme.serving.engine import GenerationRequest, SampleParams
    from drinkme.serving.engines import HFEngine
    from drinkme.serving.template import render_prompt

    tok = AutoTokenizer.from_pretrained(model_dir)
    kw = {"enable_thinking": False}
    chunk = prefill.chunk_from_env()

    from drinkme.serving.http import _normalize_messages

    def render(msgs, sc, gen=True):
        msgs = _normalize_messages(msgs)[0]  # what the chat route renders
        return render_prompt(tok, msgs, add_generation_prompt=gen, template_kwargs=kw,
                             tools=TOOLS if sc.tools else None).ids

    def user_start(msgs, sc):
        k = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=0)
        if k == 0:
            return None
        try:
            head = render(msgs[:k], sc, gen=False)
        except Exception:  # noqa: BLE001 — the engine's own posture
            return None
        return len(head) if render(msgs, sc)[:len(head)] == head else None

    def opening(msgs):
        return HFEngine._opening(GenerationRequest(_normalize_messages(msgs)[0], SampleParams()))

    out = [f"(a forward priced at {suffix_cache.PASS_TOKENS} tokens, prefill chunk {chunk}, "
           f"each middle widened by {suffix_cache.MARGIN} tokens: the hybrid default, carry)"]
    for sc in scenarios():
        slot, new = render(sc.warm, sc), render(sc.edited, sc)
        stops = ctx_checkpoints.positions(len(slot), 0, user=user_start(sc.warm, sc))
        common = 0
        for x, y in zip(slot, new):
            if x != y:
                break
            common += 1
        plain = max([c for c in stops if c <= min(common, len(new) - 1)], default=0)
        scope = (f"key {sc.key!r}" if sc.key else
                 "same first user message" if opening(sc.warm) == opening(sc.edited) else
                 "FIRST USER MESSAGE DIFFERS: refused without a key")
        plan, why = suffix_cache.plan(slot, new, len(new), common, plain, linear=True,
                                      pass_tokens=suffix_cache.PASS_TOKENS, chunk=chunk,
                                      margin=suffix_cache.MARGIN)  # the default, carry
        out.append(f"{sc.name}: warm {len(slot)}, edited {len(new)}, parts at {common}; "
                   f"prefix reuse keeps {plain}; {scope}")
        if plan is None:
            out.append(f"    suffix cache declines: {why}")
        else:
            out.append(f"    suffix cache: reuses {plan.reused} ({plan.surviving} moved in "
                       f"{len(plan.spans)} span(s)), prefills {plan.prefilled} in "
                       f"{plan.forwards(chunk)} forward(s), {plan.dropped} slot token(s) past "
                       f"the anchor; prefix reuse prefills {len(new) - plain}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int)
    ap.add_argument("--model", default=None, help="the model id to ask for (default: /health's)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--arm", choices=["exact", "scr"])
    ap.add_argument("--out", help="where an arm writes its results")
    ap.add_argument("--compare", nargs=2, metavar=("EXACT", "SCR"))
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--no-rehearsal", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated scenario names to run")
    ap.add_argument("--probe", metavar="MODEL_DIR",
                    help="no server: each scenario's plan, from the model's tokenizer")
    a = ap.parse_args(argv)
    if a.probe:
        print("\n".join(probe(a.probe)))
        return 0
    if a.compare:
        exact, scr = (json.load(open(p))["results"] for p in a.compare)
        ok, lines = compare(exact, scr)
        print("\n".join(lines))
        return 0 if ok else 1
    if a.port is None or a.port == 3215:
        raise SystemExit("[gate] --port: a test port, never 3215")
    if not a.arm or not a.out:
        ap.error("--arm and --out, or --compare")
    h = health(a.port)
    if not h:
        raise SystemExit(f"[gate] no /health on :{a.port}")
    on = bool((h.get("prefix_cache") or {}).get("suffix_cache"))
    if a.arm == "exact" and on:
        raise SystemExit("[gate] REFUSING: this server has the suffix cache on; the exact arm "
                         "needs one without --suffix-cache")
    if a.arm == "scr" and not on:
        raise SystemExit("[gate] REFUSING: this server's /health does not report the suffix "
                         "cache on; start it with --suffix-cache")
    out = run_arm(a.port, a.model or h.get("model"), a.max_tokens, a.server_log,
                  rehearse=not a.no_rehearsal, only=set(filter(None, a.only.split(","))))
    with open(a.out, "w") as f:
        json.dump({"arm": a.arm, "health": h, "results": out}, f, indent=1)
    print(f"[gate] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
