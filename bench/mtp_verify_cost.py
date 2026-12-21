"""THE VERIFY'S COST PER ROW: one speculative verify's trunk forward at M
rows (serving/mtp.forward_with_hidden under a DeltaNet capture, over serve's
cache, rewound after), timed on a real pack, with the verify's fused pieces
(docs/serve-kernels.md#the-speculative-verify) added one at a time.

    # on a GPU (hold the GPU lock; ROCm torch can exit 0 after a failure,
    # so read the verdict line):
    PYTHONPATH=src flock /tmp/drinkme-gpu.lock .venv/bin/python bench/mtp_verify_cost.py \\
        --pack-dir <pack> --model <repo> [--ms 1,2,3,4,5,8] [--pad 4000] --json out.json

The engine is serve's (drinkme.serve.build_engine, speculation off, so no
head loads), the prompt one of the speculation prompts (`--prompt`), padded
with `--pad` tokens' worth of this repo's docs for a long context. Its
greedy serial continuation is computed first; each verify then feeds the
next M tokens of it from the current position, keeps one row (_restore_rows
to 1, so the cache advances one token a verify and every M sees nearly the
same context), and the configurations are interleaved per M:

  base      the multi-row forwards a verify took before the fused pieces:
            transformers' attention and DeltaNet capture, per-pair experts
  +dn       the DeltaNet glue fused (mtp._deltanet_forward_capturing_fused)
  +union    and the experts' union route (codec/swap_experts.py THE VERIFY
            ROUTE)
  +attn     and the T-row attention (fusion._fused_attention_rows): every
            piece, as served before the grouped experts route
  +grouped  and the experts' grouped route from GROUPED_MIN_TOKENS rows
            (codec/swap_experts.py THE GROUPED ROUTE; the union keeps 2..4):
            as served where route_kernels set it (gfx1151)

(`--configs served` times only the last; `--configs grouped` the last two,
the grouped route's A/B.) Every forward is synchronized
before and after; the first two cycles are a warm-up. Every other cycle the
routers' top-k ids over one more verify per M are recorded, untimed, for the
distinct experts per layer and for bench/moe_verify_routes.py
(`--routes-npz`: written beside the receipt as <json>_routes.npz).
The last line is `VERDICT: ...` with each M's served median.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = ("base", "+dn", "+union", "+attn", "+grouped")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ms", default="1,2,3,4,5,8")
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--prompt", default="chat")
    ap.add_argument("--pad", type=int, default=0, help="about this many tokens of filler before the prompt")
    ap.add_argument("--configs", choices=("all", "served", "grouped"), default="all")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    os.environ["DRINKME_SPEC"] = "off"
    os.environ["DRINKME_PREFIX_SLOTS"] = "0"
    import numpy as np
    import torch

    sys.path.insert(0, os.path.join(ROOT, "src"))
    import drinkme
    from drinkme.codec import swap_experts
    from drinkme.serve import build_engine
    from drinkme.serving import fusion, mtp, prefill
    from drinkme.spec_pass import PROMPTS

    torch.set_grad_enabled(False)
    ms = [int(m) for m in a.ms.split(",")]
    configs = {"all": CONFIGS, "served": CONFIGS[-1:], "grouped": CONFIGS[-2:]}[a.configs]
    receipt = {"bench": "mtp_verify_cost", "drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
               "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "pack_dir": a.pack_dir,
               "model": a.model, "ms": ms, "configs": list(configs), "argv": sys.argv[1:]}
    real_capture, real_rows = mtp._fused_capture, fusion._rows_target

    grouped: list = []  # the codec experts route_kernels put on the grouped route

    def set_config(i: int) -> None:
        """CONFIGS[i] and every one before it on (the served stack at the last)."""
        swap_experts._UNION = i >= 2
        mtp._fused_capture = real_capture if i >= 1 else (lambda *_a, **_k: False)
        fusion._rows_target = real_rows if i >= 3 else (lambda *_a, **_k: None)
        for m in grouped:
            m.grouped = i >= 4

    try:
        eng = build_engine(a.model, None, a.pack_dir, stock=False, ctx=a.ctx)
        model, tok, dev = eng.model, eng.tok, eng.device
        mtp.install_deltanet_capture(model)
        grouped += [m for m in model.modules() if isinstance(m, swap_experts.CompressedExperts) and m.grouped]
        receipt["grouped_modules"] = len(grouped)
        if "+grouped" in configs and not grouped:
            raise SystemExit("no experts module is on the grouped route (DRINKME_EXPERTS_GROUPED?)")
        text = PROMPTS[a.prompt]
        if a.pad:
            with open(os.path.join(ROOT, "docs", "serve-speculation.md")) as f:
                filler = f.read()
            text = "Here is a document:\n\n" + (filler * 16)[: a.pad * 4] + "\n\n" + text
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      enable_thinking=False)
        ids = list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)
        receipt["prompt"], receipt["prompt_tokens"] = a.prompt, len(ids)
        verifies = a.cycles * len(ms) * (len(configs) + 1) + 2 * max(ms) + 16
        cache = eng._cache(len(ids) + verifies + 64)
        logits = prefill.run(model, ids, 0, cache, dev, 4096)
        cont, t, w = [], int(logits.argmax()), len(ids)
        for _ in range(verifies):
            cont.append(t)
            o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True,
                      cache_position=torch.arange(w, w + 1, device=dev))
            w += 1
            t = int(o.logits[0, -1].argmax())
        cache = eng._cache(len(ids) + verifies + 64)
        prefill.run(model, ids, 0, cache, dev, 4096)
        w, seq = len(ids), ids + cont
        routers = [m for n, m in model.named_modules() if n.endswith("mlp.gate")]
        seen: list = []

        def verify(M: int):
            rows = torch.tensor([seq[w:w + M]], device=dev)
            if rows.shape[1] != M:
                raise RuntimeError("the continuation ran out: raise the verify budget")
            cap = mtp._Capture()
            mtp._snapshot_sliding(cache, cap, M)
            mtp._ACTIVE = cap
            try:
                mtp.forward_with_hidden(model, rows, cache, torch.arange(w, w + M, device=dev))
            finally:
                mtp._ACTIVE = None
            cap.rows = M
            return cap

        times = {(M, c): [] for M in ms for c in configs}
        distinct = {M: [] for M in ms}
        routes: dict = {}
        offset = len(CONFIGS) - len(configs)
        for cyc in range(a.cycles):
            for M in (ms if cyc % 2 == 0 else list(reversed(ms))):
                for ci in (range(len(configs)) if cyc % 2 == 0 else reversed(range(len(configs)))):
                    set_config(ci + offset)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    cap = verify(M)
                    torch.cuda.synchronize()
                    if cyc >= 2:
                        times[(M, configs[ci])].append((time.perf_counter() - t0) * 1e3)
                    mtp._restore_rows(cache, cap, 1)
                    w += 1
            if cyc % 2 == 0 and routers:
                hooks = [r.register_forward_hook(lambda _m, _i, out: seen.append(out[2].detach()))
                         for r in routers]
                for M in ms:
                    seen.clear()
                    mtp._restore_rows(cache, verify(M), 1)
                    w += 1
                    distinct[M].append(st.mean(int(x.unique().numel()) for x in seen))
                    routes.setdefault(M, []).append(torch.stack(seen).cpu().numpy().astype("int16"))
                for h in hooks:
                    h.remove()
            print(f"cycle {cyc} at {w}: " + " ".join(f"M{M}{c}={times[(M, c)][-1]:.1f}"
                                                     for M in ms for c in configs if times[(M, c)]), flush=True)
        set_config(len(CONFIGS) - 1)
        receipt["median_ms"] = {f"{M}{c}": round(st.median(times[(M, c)]), 3) for M in ms for c in configs}
        receipt["min_ms"] = {f"{M}{c}": round(min(times[(M, c)]), 3) for M in ms for c in configs}
        receipt["distinct_experts_per_layer"] = {M: round(st.mean(v), 2) for M, v in distinct.items() if v}
        receipt["times_ms"] = {f"{M}{c}": v for (M, c), v in times.items()}
        if a.json and routes:
            np.savez(a.json.replace(".json", "") + "_routes.npz",
                     **{f"M{M}": np.stack(v) for M, v in routes.items()})
        last = configs[-1]
        receipt["verdict"] = "served: " + ", ".join(f"M={M} {receipt['median_ms'][f'{M}{last}']} ms" for M in ms)
    except BaseException as e:  # noqa: BLE001 — the verdict line is the contract
        receipt["verdict"] = f"FAIL: {type(e).__name__}: {e}"
        traceback.print_exc()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1)
        print(f"wrote {a.json}", flush=True)
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not receipt["verdict"].startswith("FAIL") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
