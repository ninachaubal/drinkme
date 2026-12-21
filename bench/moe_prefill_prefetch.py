#!/usr/bin/env python3
"""A PREFETCHED TRANSIENT, PROTOTYPED (a scoping instrument): does
decoding the next MoE layer's expert records on a second stream, while the
current stream runs everything between, hide the transient's decode? On the
served tree of a compressed pack, by monkeypatching one bench process's
CompressedExperts._weights (no serving code changes):

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/moe_prefill_prefetch.py \\
        --pack-dir <pack> --json out.json [--tokens 128,...,4096] [--reps 5]

THE PREFETCH. Two resident ping-pong buffers per record shape (one layer's
transient more than serving holds). At each forward's start the side stream
decodes MoE layers 0 and 1 into slots 0 and 1; after layer j's experts
forward the main stream records an event, and the side stream, once that
event has fired, decodes layer j + 2 into slot j % 2; layer j's _weights
makes the main stream wait for its slot's decode and returns views of it.
The decode is radix_ops.decode_bits' own launch (radix_kernel_gpu._dense at
the served warps, the served decoder) into the slot, so the transient holds
the same bits and transformers' forward runs over them unchanged: the logits
must be torch.equal to the serial route's (checked at every T, the full
sequence's logits at the first). Prefetch never sees the routes before it
decodes, so it decodes every expert (a touched-only decode cannot be
prefetched).

ARMS per T (the bench prompt, arms.build_prefill_ids; and concat-0 of
bench/moe_prefill_scope.py's real prompts when --scope is given):
  serial    the served transient route (prefill_min at its default)
  prefetch  the same with the prefetch bound
Forwards alternate arm by arm, --reps each after one warm call;
logits_to_keep=1, no cache (arms.timed_prefill's call). Medians.

The last line is `VERDICT: PASS <json>` (every logits check bitwise) or
`VERDICT: FAIL: <why>`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

TOKENS = (128, 256, 512, 1024, 2048, 4096)


class Prefetch:
    """The ping-pong prefetch over `exps` (the tree's CompressedExperts in
    forward order)."""

    def __init__(self, exps, torch, ro, triton):
        self.torch, self.ro, self.triton = torch, ro, triton
        self.exps = exps
        self.n = len(exps)
        self.side = torch.cuda.Stream()
        m0 = exps[0]
        self.params = m0.params
        self.bufs = [{p: torch.empty((int(getattr(m0, p)["R"]), int(getattr(m0, p)["C"])), dtype=torch.uint16,
                                     device="cuda") for p in self.params} for _ in range(2)]
        self.ready = [None] * self.n
        self.done = [None, None]
        self.on = False
        self.misses = 0
        self.orig = {}
        for j, m in enumerate(exps):
            for p in self.params:
                r = getattr(m, p)
                if (int(r["R"]), int(r["C"])) != tuple(self.bufs[0][p].shape):
                    raise ValueError(f"layer {j} {p}: [{r['R']}, {r['C']}] is not layer 0's shape")
            self.orig[j] = m._weights
            m._weights = (lambda j: (lambda route: self.weights(j, route)))(j)
            m.register_forward_hook((lambda j: (lambda mod, args, out: self.post(j)))(j))

    def _launch(self, j: int) -> None:
        torch, ro, triton = self.torch, self.ro, self.triton
        slot = j % 2
        m = self.exps[j]
        with torch.cuda.stream(self.side):
            if self.done[slot] is not None:
                self.side.wait_event(self.done[slot])
            for p in self.params:
                r = getattr(m, p)
                R, C, B = int(r["R"]), int(r["C"]), int(r["block_size"])
                ro._dense[(R * triton.cdiv(C, B),)](self.bufs[slot][p], *ro._args(r), False, num_warps=ro.NUM_WARPS)
            ev = torch.cuda.Event()
            ev.record(self.side)
        self.ready[j] = ev

    def start(self) -> None:
        """A forward begins: layers 0 and 1 onto the side stream."""
        self.ready = [None] * self.n
        if self.on:
            for j in range(min(2, self.n)):
                self._launch(j)

    def weights(self, j: int, route: str) -> dict:
        if not self.on or route != "prefill":
            return self.orig[j](route)
        if self.ready[j] is None:  # not prefetched (a forward that skipped start)
            self.misses += 1
            self._launch(j)
        self.torch.cuda.current_stream().wait_event(self.ready[j])
        m = self.exps[j]
        return {p: self.bufs[j % 2][p].view(self.torch.bfloat16).view(m._shape(p)) for p in self.params}

    def post(self, j: int) -> None:
        if not self.on or self.ready[j] is None:
            return
        ev = self.torch.cuda.Event()
        ev.record(self.torch.cuda.current_stream())
        self.done[j % 2] = ev
        if j + 2 < self.n:
            self._launch(j + 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--scope", default=None, help="bench/moe_prefill_scope.py's out dir, for concat-0's ids")
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    import torch
    import triton

    import drinkme
    from drinkme import arms
    from drinkme.codec import radix_ops as ro
    from drinkme.codec import swap_experts as sx
    from drinkme.serving.checkpoint import resolve_source, tokenizer
    from drinkme.serving.kernel_route import describe, route_kernels

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from moe_prefill_scope import SEQ_LEN, chat_ids, concat

    print(f"drinkme {drinkme.__file__}", flush=True)
    rec = {"bench": "moe_prefill_prefetch", "drinkme_file": drinkme.__file__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "pack_dir": a.pack_dir, "argv": sys.argv[1:],
           "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), "load1_start": os.getloadavg()[0]}
    bad = []
    try:
        meta = json.load(open(os.path.join(a.pack_dir, "meta.json")))
        repo, rev = meta["hfRepo"], meta["revision"]
        snap, _ = resolve_source(repo, rev, a.pack_dir)
        tok = tokenizer(snap, None)
        with torch.inference_mode():
            t0 = time.time()
            model, _stats, _ = arms.load_pack_compressed(repo, rev, a.pack_dir, "cuda", snap=snap)
            route = route_kernels(model, "cuda")
            rec["load_s"] = round(time.time() - t0, 1)
            rec["routing"] = route
            exps = [m for m in model.modules() if isinstance(m, sx.CompressedExperts)]
            for m in exps:  # the routes it was built for: the transient from 128 tokens, never the grouped route
                m.grouped = False
            pf = Prefetch(exps, torch, ro, triton)
            model.register_forward_pre_hook(lambda mod, args: pf.start())
            rec["allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
            print(f"loaded in {rec['load_s']} s; {describe(route)}; {len(exps)} CompressedExperts; allocated "
                  f"{rec['allocated_gb']} GB with the two prefetch slots; prefill_min {sx.prefill_min()}", flush=True)
            seqs = {"bench": arms.build_prefill_ids(tok, SEQ_LEN)}
            if a.scope:
                seqs["concat-0"] = concat(chat_ids(tok), 0, SEQ_LEN)

            def fwd(ids, keep=1):
                torch.cuda.synchronize()
                t = time.perf_counter()
                out = model(ids, logits_to_keep=keep).logits
                torch.cuda.synchronize()
                return time.perf_counter() - t, out

            rows = []
            first = True
            for T in (int(x) for x in a.tokens.split(",")):
                for sname, s in seqs.items():
                    ids = torch.tensor([s[:T]], device="cuda")
                    keep = 0 if first else 1  # 0: every position's logits
                    pf.on = False
                    _, ref = fwd(ids, keep)
                    pf.on = True
                    _, got = fwd(ids, keep)
                    same = bool(torch.equal(ref, got))
                    if not same:
                        bad.append((T, sname))
                    first = False
                    del ref, got
                    times = {"serial": [], "prefetch": []}
                    for i in range(a.reps):
                        for arm in (("serial", "prefetch") if i % 2 == 0 else ("prefetch", "serial")):
                            pf.on = arm == "prefetch"
                            times[arm].append(fwd(ids)[0])
                    pf.on = False
                    s_ms, p_ms = (statistics.median(times[k]) for k in ("serial", "prefetch"))
                    rows.append({"T": T, "seq": sname, "serial_s": round(s_ms, 4), "prefetch_s": round(p_ms, 4),
                                 "saved_s": round(s_ms - p_ms, 4), "serial_tok_s": round(T / s_ms, 1),
                                 "prefetch_tok_s": round(T / p_ms, 1), "logits_equal": same,
                                 "times": {k: [round(x, 4) for x in v] for k, v in times.items()}})
                    print(f"T {T:5d} {sname:8s}: serial {s_ms:.3f} s ({T / s_ms:.0f} tok/s), prefetch {p_ms:.3f} s "
                          f"({T / p_ms:.0f} tok/s), saved {s_ms - p_ms:.3f} s; logits bitwise "
                          f"{'equal' if same else 'DIFFERENT'}", flush=True)
            rec["rows"] = rows
            rec["misses"] = pf.misses
        rec["load1_end"] = os.getloadavg()[0]
        rec["verdict"] = f"FAIL: logits differ at {bad}" if bad else f"PASS {a.json}"
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        rec["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    with open(a.json, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"VERDICT: {rec['verdict']}", flush=True)
    return 0 if rec["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
