#!/usr/bin/env python3
"""The MoE parity gate on the mlx runtime (bench/moe_agreement.py's protocol on
Apple silicon): an MoE model's codec arms teacher-forced on stock mlx-lm's own
greedy continuations, judged by KL and top-1 agreement against BF16 noise
floors measured first. Never token identity: bit-exactness is the pack's
claim (`drinkme verify --upstream`), serving's is agreement.

The procedure
  The 32 committed prompts (bench/moe_agreement_prompts.json: 8 each of
  chat, code, tool-call JSON and long-context recall), chat-templated by the
  snapshot's tokenizer. The reference is the stock arm's greedy
  continuation, 256 tokens with the end-of-turn ids masked from the pick
  (every prompt gives 256 positions). The stock arm is mlx-lm's own
  qwen3_moe over the BF16 checkpoint (engine_mlx.load_stock_mlx): the Mac
  community's arithmetic, its router mlx-lm's (argpartition, bf16
  renormalisation, a bf16 sum over the slots).

The decode route
  Each config runs as decode serves: the prompt prefilled as one forward
  (engine_mlx.last_row_logits, the head over its last row: the codec arms'
  experts on the grouped route below the switch), then each later position
  ONE T = 1 forward over the KV cache (the experts' decode program, every
  packed Linear's M = 1 GEMV). 255 of 256 positions measure the decode
  route; the first measures what prefill serves.

The configs (each its own process: the arms do not fit the M6 together)
  stock        the reference (and its logits, stored per prompt)
  stock-full   floor A: the stock tree over prompt + continuation in ONE
               forward, the head over the continuation's rows: mlx-lm's own
               prefill arithmetic (its GEMMs, gather_mm sorted) against its
               own decode, the accumulation-order noise of the BF16 model
  twin         floor B: the bench's twin arm (engine_mlx path "twin"): every
               packed Linear the reference matmul over its pack decoded once
               (bitwise stock's Linears), every experts module the RAW form
               of the compressed arm's launches over the records decoded
               once, the compressed sum order (bitwise the compressed arm's
               experts), the codec arms' router: drinkme's MoE arithmetic
               over the source's exact BF16 bytes
  compressed   the arm under test: the pack through the serve loader, fused
               (the prompt's prefill on the grouped route below the switch)
  compressed-transient
               the same arm with DRINKME_MLX_EXPERTS_GROUPED=0: every T >= 2
               on the transient (MX2's prefill before MX3), so the grouped
               route's own effect on the first position and the KV cache
               it leaves is the difference between the two rows

The gate (bench/moe_agreement.py's thresholds)
  Pass: pooled mean KL <= 2x the floor's, pooled top-1 >= the floor's -
  0.5 pp, and no prompt's mean KL above 10x the floor's pooled mean KL. The
  gate's floor is floor B (the twin: the compressed arm's MoE route at BF16);
  the verdict is also reported against floor A.

Diagnostics (reported, not gated)
  fork      where the arm's greedy pick first parts from stock's (agreement.
            fork: both margins there, near-tie or not) — teacher-forced picks
            equal the arm's own greedy run up to its first part, so this is
            the free-running fork
  free      `free` step: each arm's own greedy run (no teacher), 64 tokens
            over the first prompts, decoded, for a human to read

Steps

    PY=.venv/bin/python; W=<work dir>
    P=~/.cache/drinkme/packs/ATH-MaaS--Marco-Nano-Instruct@4ff10d07e506
    $PY bench/moe_agreement_mlx.py stock --work $W --repo ATH-MaaS/Marco-Nano-Instruct --revision <sha>
    $PY bench/moe_agreement_mlx.py arm --config stock-full --work $W ...
    $PY bench/moe_agreement_mlx.py arm --config twin --work $W --pack $P ...
    $PY bench/moe_agreement_mlx.py arm --config compressed --work $W --pack $P ...
    $PY bench/moe_agreement_mlx.py arm --config compressed-transient --work $W --pack $P ...
    $PY bench/moe_agreement_mlx.py gate --work $W --json out.json
    $PY bench/moe_agreement_mlx.py free --config compressed --work $W --pack $P ...

Each step is resumable (a prompt's result is one file), and prints a
`VERDICT:` line (gate) or a summary (the rest).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

PROMPTS = os.path.join(HERE, "moe_agreement_prompts.json")
N_TOKENS = 256
CONFIGS = ("stock-full", "twin", "compressed", "compressed-transient")
FLOORS = {"A": "stock-full", "B": "twin"}
GATE_FLOOR = "B"
KL_X, TOP1_PP, WORST_X = 2.0, 0.5, 10.0


def _bf16_to_f64(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _kl_top1(ref_bits: np.ndarray, arm_bits: np.ndarray, picks: np.ndarray, eos: list[int]):
    """Per position: KL(p_ref || p_arm) in float64 over the raw logits; the
    arm's pick (end-of-turn masked) == the reference's; both margins."""
    kls, agree, arm_pick, arm_margin, ref_margin = [], [], [], [], []
    for a in range(0, ref_bits.shape[0], 32):
        r = _bf16_to_f64(ref_bits[a:a + 32])
        q = _bf16_to_f64(arm_bits[a:a + 32])
        lp, lq = _log_softmax(r), _log_softmax(q)
        kls.append((np.exp(lp) * (lp - lq)).sum(axis=-1))
        for row_r, row_q, j in zip(r, q, range(a, a + r.shape[0])):
            row_q = row_q.copy()
            row_r = row_r.copy()
            row_q[eos] = -np.inf
            row_r[eos] = -np.inf
            top_q = np.argsort(-row_q, kind="stable")[:2]
            top_r = np.argsort(-row_r, kind="stable")[:2]
            arm_pick.append(int(top_q[0]))
            agree.append(int(top_q[0]) == int(picks[j]))
            arm_margin.append(float(row_q[top_q[0]] - row_q[top_q[1]]))
            ref_margin.append(float(row_r[top_r[0]] - row_r[top_r[1]]))
    return (np.concatenate(kls), np.array(agree), np.array(arm_pick), np.array(arm_margin),
            np.array(ref_margin))


def _prompts(tok) -> list[dict]:
    with open(PROMPTS) as f:
        spec = json.load(f)
    if spec["tokens"] != N_TOKENS:
        raise SystemExit(f"{PROMPTS}: {spec['tokens']} tokens, this script {N_TOKENS}")
    out = []
    for p in spec["prompts"]:
        kw = {"tools": p["tools"]} if p.get("tools") else {}
        text = tok.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=False, **kw)
        ids = [int(t) for t in tok.encode(text, add_special_tokens=False)]
        out.append({"id": p["id"], "category": p.get("category"), "ids": ids,
                    "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
    return out


def _engine(args, config: str):
    from drinkme.serving import checkpoint
    from drinkme.serving.engine_mlx import TWIN, load_compressed_mlx, load_stock_mlx

    if config in ("stock", "stock-full"):
        snap = checkpoint.snapshot_dir(args.repo, args.revision)
        return load_stock_mlx(args.repo, args.revision, snap=snap, prefix_slots=0)
    if not args.pack:
        raise SystemExit(f"{config}: --pack is required")
    path = TWIN if config == "twin" else "fused"
    if config == "compressed-transient":
        from drinkme.metal import route

        os.environ[route.EXPERTS_GROUPED_ENV] = "0"
    return load_compressed_mlx(args.repo, args.revision, args.pack, path=path, prefix_slots=0)


def _eos(eng) -> list[int]:
    ids = set(int(i) for i in eng.meta.get("eos_token_ids") or [])
    t = getattr(eng.tok, "eos_token_id", None)
    if isinstance(t, int):
        ids.add(t)
    return sorted(ids)


def _serial_logits(eng, prompt: list[int], forced: list[int] | None, n: int, eos: list[int]):
    """Prefill `prompt` as one forward, then one row per forward: the forced
    tokens (teacher forcing), or the greedy pick with end-of-turn masked.
    Returns (picks or forced, logits as bf16 bits [n, V])."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving.engine_mlx import last_row_logits

    cache = make_prompt_cache(eng.model)
    rows, picks = [], []
    step = prompt
    mask = None
    for i in range(n):
        lg = last_row_logits(eng.model, step, cache).astype(mx.bfloat16)
        mx.eval(lg)
        bits = np.array(lg.view(mx.uint16)).reshape(-1)
        rows.append(bits)
        if forced is not None:
            tok = int(forced[i])
        else:
            if mask is None:
                mask = np.zeros(bits.shape[0], bool)
                mask[eos] = True
            f = _bf16_to_f64(bits)
            f[mask] = -np.inf
            tok = int(np.argmax(f))
        picks.append(tok)
        step = [tok]
    return np.array(picks, np.int64), np.stack(rows)


def _full_logits(eng, prompt: list[int], forced: list[int]):
    """The stock tree over prompt + continuation in ONE forward, the head
    over the n positions that predict the continuation."""
    import mlx.core as mx

    from drinkme.serving.engine_mlx import _head, forward_hidden

    from mlx_lm.models.cache import make_prompt_cache

    seq = [int(t) for t in prompt] + [int(t) for t in forced[:-1]]
    h = forward_hidden(eng.model, mx.array([seq], dtype=mx.int32), make_prompt_cache(eng.model))
    n0 = len(prompt) - 1
    h = h[:, n0:n0 + len(forced)]
    lg = _head(eng.model, h).astype(mx.bfloat16)[0]
    mx.eval(lg)
    return np.array(lg.view(mx.uint16))


def step_stock(args) -> None:
    eng = _engine(args, "stock")
    eos = _eos(eng)
    ps = _prompts(eng.tok)
    os.makedirs(os.path.join(args.work, "stock"), exist_ok=True)
    with open(os.path.join(args.work, "prompts.json"), "w") as f:
        json.dump({"repo": args.repo, "revision": args.revision, "eos": eos,
                   "prompts": [{k: v for k, v in p.items() if k != "ids"} | {"n_prompt": len(p["ids"])}
                               for p in ps]}, f, indent=1)
    t0 = time.time()
    for p in ps[:args.limit]:
        out = os.path.join(args.work, "stock", f"{p['id']}.npz")
        if os.path.exists(out):
            continue
        picks, bits = _serial_logits(eng, p["ids"], None, N_TOKENS, eos)
        np.savez(out + ".tmp.npz", picks=picks, logits=bits, prompt=np.array(p["ids"], np.int64))
        os.replace(out + ".tmp.npz", out)
        print(f"stock {p['id']}: {len(p['ids'])} prompt tokens, {N_TOKENS} greedy "
              f"({time.time() - t0:.0f}s)", flush=True)


def step_arm(args) -> None:
    eng = _engine(args, args.config)
    with open(os.path.join(args.work, "prompts.json")) as f:
        meta = json.load(f)
    eos = meta["eos"]
    d = os.path.join(args.work, args.config)
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    for p in meta["prompts"][:args.limit]:
        out = os.path.join(d, f"{p['id']}.json")
        ref_path = os.path.join(args.work, "stock", f"{p['id']}.npz")
        if os.path.exists(out) or not os.path.exists(ref_path):
            continue
        ref = np.load(ref_path)
        prompt, picks, ref_bits = [int(t) for t in ref["prompt"]], ref["picks"], ref["logits"]
        if args.config == "stock-full":
            bits = _full_logits(eng, prompt, list(picks))
        else:
            _, bits = _serial_logits(eng, prompt, list(picks), N_TOKENS, eos)
        kl, agree, arm_pick, arm_m, ref_m = _kl_top1(ref_bits, bits, picks, eos)
        from agreement import fork

        fk = fork([int(t) for t in picks], [int(t) for t in arm_pick], list(ref_m), list(arm_m))
        rec = {"id": p["id"], "category": p.get("category"), "n_prompt": len(prompt), "positions": len(kl),
               "kl_mean": float(kl.mean()), "kl_max": float(kl.max()), "top1": float(agree.mean()),
               "kl": [float(v) for v in kl], "fork": fk,
               "logits_sha256": hashlib.sha256(bits.tobytes()).hexdigest()}
        with open(out, "w") as f:
            json.dump(rec, f)
        print(f"{args.config} {p['id']}: KL {rec['kl_mean']:.3e} top-1 {100 * rec['top1']:.1f}% "
              f"fork {fk.get('at')} ({time.time() - t0:.0f}s)", flush=True)


def _pooled(work: str, config: str) -> dict | None:
    d = os.path.join(work, config)
    if not os.path.isdir(d):
        return None
    recs = [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")]
    if not recs:
        return None
    kl = np.concatenate([np.array(r["kl"]) for r in recs])
    n = sum(r["positions"] for r in recs)
    agree = sum(r["top1"] * r["positions"] for r in recs) / n
    worst = max(recs, key=lambda r: r["kl_mean"])
    forks = [r["fork"] for r in recs if r["fork"].get("at") is not None]
    return {"prompts": len(recs), "positions": n, "kl_mean": float(kl.mean()), "top1": float(agree),
            "worst_prompt": {"id": worst["id"], "kl_mean": worst["kl_mean"]},
            "per_prompt_kl": {r["id"]: r["kl_mean"] for r in recs},
            "forks": len(forks), "forks_not_near_tie": sum(1 for f in forks if f.get("near_tie") is False),
            "first_forks": {r["id"]: r["fork"] for r in recs if r["fork"].get("at") is not None}}


def _verdict(arm: dict, floor: dict) -> dict:
    kl_ok = arm["kl_mean"] <= KL_X * floor["kl_mean"]
    top_ok = arm["top1"] >= floor["top1"] - TOP1_PP / 100
    worst_ok = arm["worst_prompt"]["kl_mean"] <= WORST_X * floor["kl_mean"]
    return {"kl_ratio": arm["kl_mean"] / floor["kl_mean"] if floor["kl_mean"] else None,
            "kl_ok": kl_ok, "top1_ok": top_ok, "worst_ok": worst_ok,
            "pass": bool(kl_ok and top_ok and worst_ok)}


def step_gate(args) -> None:
    res = {c: _pooled(args.work, c) for c in CONFIGS}
    out = {"configs": res, "thresholds": {"kl_x_floor": KL_X, "top1_pp_below_floor": TOP1_PP,
                                          "worst_prompt_x_floor_kl": WORST_X},
           "gate_floor": f"{GATE_FLOOR} ({FLOORS[GATE_FLOOR]})"}
    for name, cfg in FLOORS.items():
        for arm in ("twin", "compressed", "compressed-transient"):
            if arm == cfg or res.get(arm) is None or res.get(cfg) is None:
                continue
            out[f"{arm}_vs_floor_{name}"] = _verdict(res[arm], res[cfg])
    for c in CONFIGS:
        r = res.get(c)
        if r:
            print(f"{c:11s} {r['prompts']} prompts / {r['positions']} positions: KL {r['kl_mean']:.4e}  "
                  f"top-1 {100 * r['top1']:.2f}%  worst {r['worst_prompt']['id']} "
                  f"{r['worst_prompt']['kl_mean']:.3e}  forks {r['forks']} "
                  f"({r['forks_not_near_tie']} not near-tie)")
    for arm in ("compressed", "compressed-transient"):
        v = out.get(f"{arm}_vs_floor_{GATE_FLOOR}")
        if v is None:
            print(f"VERDICT ({arm}): INCOMPLETE ({arm} or the gate's floor has no results)")
            continue
        alt = out.get(f"{arm}_vs_floor_A")
        print(f"VERDICT ({arm}): {'PASS' if v['pass'] else 'FAIL'} — KL {v['kl_ratio']:.3f}x floor "
              f"{GATE_FLOOR} (kl {v['kl_ok']}, top-1 {v['top1_ok']}, worst prompt {v['worst_ok']})"
              + (f"; against floor A {alt['kl_ratio']:.3f}x ({'pass' if alt['pass'] else 'fail'})"
                 if alt else ""))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


def step_free_text(args) -> None:
    """Each arm's own greedy run over the first --limit prompts, --tokens
    tokens (stopping at end-of-turn), decoded: the free-run sanity read."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from drinkme.serving.engine_mlx import last_row_logits

    eng = _engine(args, args.config)
    eos = set(_eos(eng))
    out = {}
    for p in _prompts(eng.tok)[:args.limit]:
        cache = make_prompt_cache(eng.model)
        step, toks = p["ids"], []
        for _ in range(args.tokens):
            nxt = int(mx.argmax(last_row_logits(eng.model, step, cache)))
            if nxt in eos:
                break
            toks.append(nxt)
            step = [nxt]
        out[p["id"]] = {"tokens": toks, "text": eng.tok.decode(toks)}
        print(f"--- {args.config} {p['id']}\n{out[p['id']]['text']}\n", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("stock", "arm", "gate", "free"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default="ATH-MaaS/Marco-Nano-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pack", default=None)
    ap.add_argument("--config", choices=("stock",) + CONFIGS, default="compressed")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    {"stock": step_stock, "arm": step_arm, "gate": step_gate, "free": step_free_text}[args.step](args)


if __name__ == "__main__":
    main()
