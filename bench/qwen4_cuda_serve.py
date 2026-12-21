"""Qwen4-35B-A3B served off its pack on a CUDA card with DRINKME_NGRAM_TABLE
unset, so the n-gram table takes its default placement (mapped from the
pack's file on Linux, serving/ngram_layout.placement), for the Modal A100
run (bench/modal_grouped_k1.py plan q4-serve). Each part holds the model
alone, in its own process:

  serve auto  `drinkme serve` at its default speculation (auto: n-gram
              lookup on this family, which has no MTP serving), its boot
              lines kept, nvidia-smi's memory.used sampled the whole time;
              bench/serve_dialect_smoke.py against it; then the wire
              timings below
  serve off   the same server with --spec off, the wire timings only
  bench       in-process, the bench's compressed arm off the pack
              (arms.load_pack_compressed, the loader serve runs):
              arms.timed_decode on bench.PROMPT, 64 greedy tokens, one
              untimed and three timed runs, speculation off, and the greedy
              ids; arms.timed_prefill over arms.build_prefill_ids (512);
              torch.cuda.max_memory_allocated after the load and at the end;
              and the ids file q4-ngram reads (docs/*.md, tokenized)

  local-*    (--parts local-off, local-auto) the same boot over a copy of
              the pack on the container's own disk (--local-dir), so the
              mapped table's lookups read a local file instead of the
              volume; the copy is timed. A pack's files must resolve inside
              its directory (codec/pack.py refuses a symlink out), so the
              whole pack is copied

THE WIRE TIMINGS, per prompt: one untimed and three timed chat requests,
temperature 0, thinking off, 64 tokens, streamed. Decode tok/s is
(completion tokens - 1) / (end - first delta), so the prompt's prefill is
not in it (arms._spec_rep's definition). The prefill row is a ~512-token
user turn behind a fresh nonce each time (no prefix slot holds it), one
token asked for: prompt tokens / time to the first delta. The first request
after the boot is the cold one for the mapped table's pages; it is kept
apart from the warm ones.

    python bench/qwen4_cuda_serve.py --pack <pack dir> --out <dir> [--port 3219] \\
        [--parts auto,off,bench] [--local-dir /tmp/q4pack]

Writes <out>/qwen4_cuda_serve.json, <out>/serve-<spec>.log and
<out>/qwen4-a100-dialect.json. Verdicts come from the printed lines and the
receipt, never from the exit status.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CLI = "import sys; from drinkme.cli import entry; sys.exit(entry())"
N_NEW = 64
REPS = 3
PREFILL_TARGET = 512
# the prompts timed over the wire: the bench's own, and one whose answer
# repeats its context (n-gram lookup's case)
PASSAGE = ("Lossless compression of model weights stores every bf16 value exactly, so the model that "
           "serves is bit for bit the model that was trained. The codec spends fewer bits on the "
           "common exponents and keeps the rare ones whole. ")


def _post(base: str, path: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(base: str, path: str, timeout: float = 30) -> str:
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return r.read().decode()


def _chat(base: str, model: str, text: str, max_tokens: int) -> dict:
    """One streamed greedy chat request: its first-delta and end times,
    its token counts and its text."""
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0,
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    first, usage, content, reasoning = None, None, [], []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    if first is None:
                        first = time.perf_counter()
                    content.append(d.get("content") or "")
                    reasoning.append(d.get("reasoning_content") or "")
    end = time.perf_counter()
    n = (usage or {}).get("completion_tokens")
    out = {"ttft_s": round(first - t0, 4) if first else None, "wall_s": round(end - t0, 4),
           "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": n,
           "content": "".join(content), "reasoning_content": "".join(reasoning) or None}
    if n and n > 1 and first and end > first:
        out["decode_tok_s"] = round((n - 1) / (end - first), 2)
    return out


def _spec_counts(base: str) -> dict:
    """drinkme_spec_{proposed,accepted}_tokens_total off /metrics."""
    text = _get(base, "/metrics")
    got = {}
    for k in ("proposed", "accepted"):
        m = re.search(rf"^drinkme_spec_{k}_tokens_total(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)$", text, re.M)
        got[k] = float(m[1]) if m else 0.0
    return got


class SmiSampler(threading.Thread):
    """nvidia-smi memory.used (MiB) every `every` seconds: the peak and the
    last sample."""

    def __init__(self, every: float = 2.0):
        super().__init__(daemon=True)
        self.every, self.peak, self.last, self.stop = every, 0, None, threading.Event()

    def run(self):
        while not self.stop.wait(self.every):
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=20)
                v = int(r.stdout.strip().splitlines()[0])
            except Exception:  # noqa: BLE001 — a missed sample is not a failure
                continue
            self.last, self.peak = v, max(self.peak, v)


def serve_part(a, spec: str, smoke: bool, pack: str | None = None, label: str | None = None) -> dict:
    pack, label = pack or a.pack, label or spec
    env = dict(os.environ)
    env.pop("DRINKME_NGRAM_TABLE", None)
    log_path = os.path.join(a.out, f"serve-{label}.log")
    cmd = [sys.executable, "-c", CLI, "serve", "--model", a.repo, "--pack-dir", pack, "--host", "127.0.0.1",
           "--port", str(a.port), "--no-auto-pack", "--yes"] + ([] if spec == "auto" else ["--spec", spec])
    base = f"http://127.0.0.1:{a.port}"
    rec: dict = {"spec": spec, "pack": pack, "argv": cmd[3:],
                 "DRINKME_NGRAM_TABLE": os.environ.get("DRINKME_NGRAM_TABLE")}
    smi = SmiSampler()
    smi.start()
    t0 = time.time()
    boot_lines: list[str] = []
    with open(log_path, "w") as logf:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", start_new_session=True)

        def pump():
            for line in p.stdout:
                logf.write(line)
                logf.flush()
                if "[drinkme]" in line or "Traceback" in line or "Error" in line:
                    boot_lines.append(line.rstrip())
                    print(f"  [serve {label}] {line.rstrip()}", flush=True)

        threading.Thread(target=pump, daemon=True).start()
        try:
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"the server exited {p.returncode} before it answered /health")
                if time.time() - t0 > a.boot_timeout:
                    raise RuntimeError(f"no /health after {a.boot_timeout} s")
                try:
                    health = json.loads(_get(base, "/health", timeout=5))
                    if health.get("ok"):
                        break
                except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                    pass
                time.sleep(3)
            rec["boot_s"] = round(time.time() - t0, 1)
            rec["health"] = health
            rec["smi_mib_after_boot"] = smi.last
            models = json.loads(_get(base, "/v1/models"))
            rec["models"] = models
            model = models["data"][0]["id"]
            print(f"[q4] serve {label}: up after {rec['boot_s']} s, model {model}, "
                  f"nvidia-smi {smi.last} MiB", flush=True)
            if smoke:
                r = subprocess.run([sys.executable, os.path.join(HERE, "serve_dialect_smoke.py"), "--base-url", base,
                                    "-o", os.path.join(a.out, "qwen4-a100-dialect.json")],
                                   capture_output=True, text=True, timeout=3600)
                print(r.stdout + r.stderr, flush=True)
                rec["dialect_smoke"] = {"exit": r.returncode,
                                        "lines": [ln for ln in r.stdout.splitlines() if ln.startswith("[smoke]")]}
            per_tok = _post(base, "/tokenize", {"prompt": PASSAGE})["count"]
            reps = -(-PREFILL_TARGET // max(per_tok, 1))
            prompts = {"bench": "The key idea of lossless weight compression is",
                       "repeat": "Repeat the following text exactly, word for word, and say nothing else:\n\n"
                                 + PASSAGE * 3}
            rec["prompts"] = prompts
            timed: dict = {}
            for name, text in prompts.items():
                before = _spec_counts(base)
                runs = [_chat(base, model, text, N_NEW) for _ in range(1 + REPS)]
                after = _spec_counts(base)
                timed[name] = {"untimed": runs[0], "timed": runs[1:],
                               "decode_tok_s": [r.get("decode_tok_s") for r in runs[1:]],
                               "median_decode_tok_s": statistics.median([r.get("decode_tok_s") or 0
                                                                         for r in runs[1:]]),
                               "spec_proposed": after["proposed"] - before["proposed"],
                               "spec_accepted": after["accepted"] - before["accepted"],
                               "same_text": len({r["content"] for r in runs}) == 1}
                print(f"[q4] serve {label} decode {name}: {timed[name]['decode_tok_s']} tok/s "
                      f"(untimed {runs[0].get('decode_tok_s')}), {runs[1]['completion_tokens']} tokens, "
                      f"spec accepted {timed[name]['spec_accepted']:.0f} of {timed[name]['spec_proposed']:.0f} "
                      f"proposed, same text {timed[name]['same_text']}", flush=True)
            pre = []
            for i in range(1 + REPS):
                r = _chat(base, model, f"[{time.time_ns()}-{i}] " + PASSAGE * reps, 1)
                r["prefill_tok_s"] = round(r["prompt_tokens"] / r["ttft_s"], 1) if r["ttft_s"] else None
                pre.append(r)
            timed["prefill"] = {"untimed": pre[0], "timed": pre[1:],
                                "prefill_tok_s": [r["prefill_tok_s"] for r in pre[1:]],
                                "prompt_tokens": pre[1]["prompt_tokens"]}
            print(f"[q4] serve {label} prefill {pre[1]['prompt_tokens']} tokens: "
                  f"{timed['prefill']['prefill_tok_s']} tok/s (untimed {pre[0]['prefill_tok_s']})", flush=True)
            rec["timed"] = timed
            rec["health_after"] = json.loads(_get(base, "/health"))
            rec["metrics_tail"] = [ln for ln in _get(base, "/metrics").splitlines()
                                   if ln.startswith("drinkme_") and "bucket" not in ln][:80]
        except Exception as e:  # noqa: BLE001 — recorded, the next part still runs
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"[q4] serve {label}: FAIL {rec['error']}", flush=True)
        finally:
            rec["smi_mib_peak"] = smi.peak
            smi.stop.set()
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    rec["boot_lines"] = boot_lines
    print(f"[q4] serve {label}: nvidia-smi peak {smi.peak} MiB", flush=True)
    return rec


def write_ids(a, tok=None) -> int:
    """<out>/q4_ngram_ids.json, the ids bench/qwen4_ngram_table.py reads:
    docs/*.md tokenized, the first 40,000."""
    import glob

    from drinkme.serving import tokenizer_engine

    if tok is None:
        from drinkme.serving.checkpoint import resolve_source, tokenizer

        meta = json.load(open(os.path.join(a.pack, "meta.json")))
        tok = tokenizer(resolve_source(meta["hfRepo"], meta["revision"], a.pack)[0], None)
    text = "".join(open(p, encoding="utf-8", errors="replace").read()
                   for p in sorted(glob.glob(os.path.join(HERE, "..", "docs", "*.md"))))
    ids = tokenizer_engine.encode(tok, text, add_special_tokens=False)[:40000]
    with open(os.path.join(a.out, "q4_ngram_ids.json"), "w") as f:
        json.dump(ids, f)
    return len(ids)


def bench_part(a) -> dict:
    import torch

    import drinkme
    from drinkme import arms
    from drinkme.bench import PROMPT
    from drinkme.serving import ngram_layout, tokenizer_engine
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    rec: dict = {"drinkme_file": drinkme.__file__, "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
                 "prompt": PROMPT, "n_new": arms.N_NEW, "reps": arms.DECODE_REPS, "warmup_rep": arms.WARMUP_REP,
                 "DRINKME_NGRAM_TABLE": os.environ.get(ngram_layout.ENV)}
    try:
        meta = json.load(open(os.path.join(a.pack, "meta.json")))
        repo, rev = meta["hfRepo"], meta["revision"]
        snap, resolved = resolve_source(repo, rev, a.pack)
        tok = tokenizer(snap, None)
        rec.update(repo=repo, revision=resolved)
        rec["ngram_ids"] = write_ids(a, tok)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.inference_mode():
            model, _stats, _ = arms.load_pack_compressed(repo, rev, a.pack, "cuda", snap=snap)
            rec["load_s"] = round(time.time() - t0, 1)
            rec["max_memory_allocated_after_load"] = torch.cuda.max_memory_allocated()
            rec["memory_allocated_after_load"] = torch.cuda.memory_allocated()
            route = route_kernels(model, "cuda")
            rec["routing"] = route
            print(f"[q4] bench: loaded in {rec['load_s']} s, "
                  f"{rec['max_memory_allocated_after_load'] / 2**30:.2f} GiB peak; {describe(route)}", flush=True)
            ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()  # as arms.run_arms encodes it
            rec["prompt_ids"] = ids[0].tolist()
            step = arms.decode_step(model)
            ran: dict = {}
            t1 = time.time()
            out, samples = arms.timed_decode(model, ids, step=step, ran=ran)
            rec["decode"] = {"step": ran.get("step"), "tok_s": samples, "median_tok_s": statistics.median(samples),
                             "wall_s": round(time.time() - t1, 1)}
            rec["greedy_ids"] = out[0, ids.shape[1]:].tolist()
            rec["greedy_text"] = tok.decode(rec["greedy_ids"])
            print(f"[q4] bench decode ({ran.get('step')}): {samples} tok/s, median {statistics.median(samples)}",
                  flush=True)
            print(f"[q4] bench greedy ids ({len(rec['greedy_ids'])}): {rec['greedy_ids']}", flush=True)
            pids = torch.tensor([arms.build_prefill_ids(tok)], device="cuda")
            ps = arms.timed_prefill(model, pids)
            rec["prefill"] = {"tokens": int(pids.shape[1]), "tok_s": ps, "median_tok_s": statistics.median(ps)}
            print(f"[q4] bench prefill {pids.shape[1]}: {ps} tok/s", flush=True)
            rec["max_memory_allocated_end"] = torch.cuda.max_memory_allocated()
            print(f"[q4] bench: torch.cuda.max_memory_allocated {rec['max_memory_allocated_end'] / 2**30:.2f} GiB",
                  flush=True)
    except BaseException as e:  # noqa: BLE001 — recorded in the receipt
        import traceback

        traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"
        print(f"[q4] bench: FAIL {rec['error']}", flush=True)
    return rec


def local_copy(a) -> dict:
    """The pack copied whole to --local-dir (once), timed, with the disk's
    free space before."""
    import shutil

    rec = {"src": a.pack, "dst": a.local_dir}
    if os.path.exists(os.path.join(a.local_dir, "meta.json")):
        rec["skipped"] = "already copied"
        return rec
    rec["df_before"] = subprocess.run(["df", "-B1", os.path.dirname(a.local_dir) or "/"], capture_output=True,
                                      text=True).stdout
    t0 = time.time()
    shutil.copytree(a.pack, a.local_dir)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["bytes"] = sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(a.local_dir) for f in fs)
    print(f"[q4] local copy: {rec['bytes'] / 1e9:.2f} GB in {rec['seconds']} s "
          f"({rec['bytes'] / max(rec['seconds'], 1e-9) / 1e6:.0f} MB/s) -> {a.local_dir}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--port", type=int, default=3219)
    ap.add_argument("--boot-timeout", type=float, default=1800)
    ap.add_argument("--part", choices=("all", "bench"), default="all")
    ap.add_argument("--parts", default="auto,off,bench",
                    help="comma-separated, in order: auto (with the dialect smoke), off, bench, local-off, local-auto, "
                         "ids (the q4-ngram ids file alone)")
    ap.add_argument("--local-dir", default="/tmp/q4pack")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.part == "bench":
        rec = bench_part(a)
        with open(os.path.join(a.out, "qwen4_bench_part.json"), "w") as f:
            json.dump(rec, f, indent=1)
        sys.stdout.flush()
        os._exit(1 if "error" in rec else 0)
    path = os.path.join(a.out, "qwen4_cuda_serve.json")
    receipt: dict = {"pack": a.pack, "repo": a.repo, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        receipt["pack_meta"] = {k: v for k, v in json.load(open(os.path.join(a.pack, "meta.json"))).items()
                                if k not in ("tensors", "tensorInfo", "experts")}
    except OSError as e:
        receipt["pack_meta"] = f"{type(e).__name__}: {e}"

    def save():
        with open(path, "w") as f:
            json.dump(receipt, f, indent=1)

    for part in [p for p in a.parts.split(",") if p]:
        if part in ("auto", "off"):
            receipt[f"serve_{part}"] = serve_part(a, part, smoke=part == "auto")
        elif part in ("local-off", "local-auto"):
            receipt.setdefault("local_copy", local_copy(a))
            spec = part.split("-", 1)[1]
            receipt[f"serve_{part}"] = serve_part(a, spec, smoke=False, pack=a.local_dir, label=part)
        elif part == "ids":
            receipt["ngram_ids"] = write_ids(a)
        elif part == "bench":
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--part", "bench", "--pack", a.pack,
                                "--out", a.out, "--repo", a.repo], timeout=3000)
            try:
                receipt["bench"] = json.load(open(os.path.join(a.out, "qwen4_bench_part.json")))
            except OSError as e:
                receipt["bench"] = {"error": f"no bench receipt (exit {r.returncode}): {e}"}
        else:
            raise SystemExit(f"no part {part!r}")
        save()
    receipt["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(f"[q4] receipt -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
