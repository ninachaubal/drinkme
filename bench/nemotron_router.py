"""NEMOTRON-H's ROUTER LOGITS ON THE GPU: transformers'
F.linear(h.type(fp32), W.type(fp32)) against a GEMV that reads the bf16
router weight and accumulates in fp32, on layer 1's real router (Lightning-
30B-A3B: [128, 2688]; Bolt-74B-A9B: [240, 4096]) and its real input (the
embeddings and layer 0 over the repository's docs, layer 1's RMSNorm).
Changes no code path.

    PY=.venv/bin/python
    flock /tmp/drinkme-gpu.lock choom -n 1000 -- $PY bench/nemotron_router.py \\
        --config config.json --shard model-00001-of-00014.safetensors [--shard ...] \\
        --tokenizer tokenizer.json --json verification/nemotron_router_lightning.json

NemotronHTopkRouter (transformers 5.19) scores sigmoid(logits) +
e_score_correction_bias, the bias F32 as shipped (_keep_in_fp32_modules_
strict), and picks the top k of that. Its logits come from an fp32 copy of
the [E, H] weight made on every call. A bf16 x bf16 product is exact in
fp32, so a GEMV over the bf16 weight with fp32 accumulation computes the
same products and differs only in the order of the sum.

THE LOGITS:

  type32     transformers' own: F.linear(h.float(), W.float()) (the fp32
             copy of W made per call, then rocBLAS/hipBLASLt in fp32)
  cached32   F.linear(h.float(), W32), the fp32 copy made once (the copy's
             memory: E * H * 4 bytes a layer)
  gemv       radix_ops.gemv_narrow(W, h.float()): swap.NarrowLinear's
             Triton GEMV, the bf16 weight read once, the sum in fp32, fp32
             out (the fused MoE router's GEMV, serving/fusion.py); at most
             MC_MAX = 8 rows a launch, so a prefill runs it in 8-row slices
  bf16       F.linear(h, W).float(): the logits rounded to bf16 (what a
             router that kept the model dtype would score)

For each: how many logits are bitwise type32's, the largest difference,
and the tokens whose expert SET differs from type32's (selection by a
stable descending sort of sigmoid(logits) + bias, lower id first among
equals, the bias F32), with type32's own k-th-place margin at those
tokens. Timed at T = 1 (decode: each arm's one call, back-to-back, the
order rotated, --steps calls between one event pair, median of --rounds)
and over a --prefill-token prefill. The whole router forward (top-k,
gather, normalize, x routed_scaling_factor) is timed and counted too, as
transformers runs it and with the gemv's logits.

THE CHECKS (VERDICT: PASS needs all): the router input reproduces
transformers' own router logits (type32 == the module's) and its top-k
sets; gemv's expert sets equal type32's on every token whose type32 k-th
margin exceeds --tie-margin (an exact-product GEMV may only move ties).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", action="append", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--tie-margin", type=float, default=1e-5)
    ap.add_argument("--scratch", default="/tmp")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    receipt: dict = {"argv": [os.path.basename(x) if os.sep in x else x for x in sys.argv[1:]], "checks": {}}
    failed: list[str] = []
    try:
        run(a, receipt, failed)
    except Exception:  # noqa: BLE001 — the verdict line is the contract
        traceback.print_exc()
        receipt["error"] = traceback.format_exc()
        failed.append("exception")
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(failed)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(receipt, f, indent=1, default=str)
        print(f"receipt: {a.json}")
    print(f"VERDICT: {receipt['verdict']}", flush=True)
    return 0 if not failed else 1


def run(a, receipt: dict, failed: list) -> None:
    import torch
    import torch.nn.functional as F
    import transformers
    import triton

    import drinkme
    from drinkme.codec import radix_ops
    from drinkme.codec.ops import MC_MAX
    from drinkme.codec.swap import NarrowLinear
    from nemotron_activations import build
    from nemotron_mamba import census, doc_tokens, time_arms

    torch.set_grad_enabled(False)

    def check(name, ok, detail=""):
        receipt["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"check {name}: {'PASS' if ok else 'FAIL'}{' — ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    receipt["environment"] = {"drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
                              "git_head": _git_head(), "torch": torch.__version__, "triton": triton.__version__,
                              "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
                              "python": platform.python_version(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    model, text, prefix, rep = build(a.config, a.shard)
    check("weights_complete", not rep["missing"] and not rep["left_on_meta"], str(rep["missing"])[:200])
    for m in model.modules():
        if type(m).__name__ == "NemotronHMamba2Mixer":
            m.time_step_limit = (0.0, float("inf"))
    model.embeddings.cuda()
    model.layers[0].cuda()
    blk = model.layers[1]
    blk.cuda()
    router = blk.mixer.gate
    W, bias = router.weight, router.e_score_correction_bias
    E, H, k = W.shape[0], W.shape[1], router.top_k
    receipt["router"] = {"weight": [E, H], "weight_dtype": str(W.dtype), "bias_dtype": str(bias.dtype), "k": k,
                         "routed_scaling_factor": router.routed_scaling_factor, "n_group": router.num_group,
                         "topk_group": router.topk_group, "norm_topk_prob": router.norm_topk_prob}
    print(f"router {receipt['router']}", flush=True)
    check("bias_fp32", bias.dtype == torch.float32, str(bias.dtype))
    ids = torch.tensor(doc_tokens(a.tokenizer, a.tokens), device="cuda")[None]
    hs = []
    for s in range(0, a.tokens, 4096):  # layer 0 over 4096-token windows (each its own sequence)
        h = model.layers[0](model.embeddings(ids[:, s:s + 4096]))
        hs.append(blk.norm(h.to(blk.norm.weight.dtype)))
    hn = torch.cat(hs, 1)[0].contiguous()                                # [T, H] bf16: the router's input
    T = hn.shape[0]

    def type32(x):
        return F.linear(x.type(torch.float32), W.type(torch.float32))

    W32 = W.float()

    def cached32(x):
        return F.linear(x.type(torch.float32), W32)

    def gemv(x):
        x = x.float()
        if x.shape[0] <= MC_MAX:
            return radix_ops.gemv_narrow(W, x, None, NarrowLinear.BLOCK, NarrowLinear.NUM_WARPS)
        return torch.cat([radix_ops.gemv_narrow(W, x[i:i + MC_MAX], None, NarrowLinear.BLOCK, NarrowLinear.NUM_WARPS)
                          for i in range(0, x.shape[0], MC_MAX)], 0)

    def bf16(x):
        return F.linear(x, W).float()

    def select(logits):
        scores = torch.sigmoid(logits) + bias
        v, i = torch.sort(scores, dim=-1, descending=True, stable=True)
        return i[:, :k], (v[:, k - 1] - v[:, k])

    # the module's own logits and choice on the same input
    mod_logits, mod_w, mod_ids = router(hn)
    ref = type32(hn)
    check("input_reproduces_module", torch.equal(ref, mod_logits), "type32(h) == NemotronHTopkRouter(h) logits")
    ref_ids, ref_margin = select(ref)
    same_set_mod = (torch.sort(ref_ids, -1).values == torch.sort(mod_ids, -1).values).all(-1)
    check("module_sets", bool(same_set_mod.float().mean() >= 0.999),
          f"{int((~same_set_mod).sum())} of {T} tokens differ between the stable sort and transformers' topk")
    receipt["module_vs_stable_sort"] = {"tokens_differing": int((~same_set_mod).sum()), "tokens": T,
                                        "margins_there": ref_margin[~same_set_mod].tolist()[:32]}
    arms = {"type32": type32, "cached32": cached32, "gemv": gemv, "bf16": bf16}
    out = {"tokens": T, "arms": {}}
    for name, fn in arms.items():
        lg = fn(hn) if name != "gemv" else torch.cat([gemv(hn[i:i + 1]) for i in range(T)], 0)  # decode's M = 1
        ii, _ = select(lg)
        diff = (torch.sort(ii, -1).values != torch.sort(ref_ids, -1).values).any(-1)
        r = {"bitwise_logits": float((lg.view(torch.int32) == ref.view(torch.int32)).double().mean()),
             "max_abs_logit_diff": float((lg - ref).abs().max()),
             "tokens_set_differs": int(diff.sum()),
             "share_set_differs": float(diff.double().mean()),
             "type32_margin_at_differing": sorted(ref_margin[diff].tolist())[:32],
             "type32_margin_p1_all": float(torch.quantile(ref_margin.double(), 0.01))}
        if name == "gemv":
            m8 = gemv(hn)  # the 8-row slices a prefill would run
            r["m8_bitwise_m1"] = bool(torch.equal(m8, lg))
        out["arms"][name] = r
        print(f"{name:9s} logits bitwise type32 {r['bitwise_logits']:.6f}, max |d| {r['max_abs_logit_diff']:.3e}; "
              f"expert set differs on {r['tokens_set_differs']} of {T} tokens "
              f"(type32 k-th margins there: {r['type32_margin_at_differing'][:6]})", flush=True)
    g = out["arms"]["gemv"]
    big = [m for m in g["type32_margin_at_differing"] if m > a.tie_margin]
    check("gemv_moves_only_ties", not big, f"{len(big)} differing tokens with a k-th margin above {a.tie_margin}")
    check("gemv_rows_independent", g["m8_bitwise_m1"], "8-row launches == 1-row launches bit for bit")
    receipt["selection"] = out

    # timing: one decode token, then a prefill
    x1 = hn[:1].contiguous()
    t1 = time_arms({n: (lambda fn=fn: fn(x1)) for n, fn in arms.items()}, a.steps, a.rounds)
    receipt["decode_us"] = {n: {"us": round(v["us"], 2), "host_us": round(v["host_us"], 2)} for n, v in t1.items()}
    for n, v in t1.items():
        print(f"decode T=1 logits {n:9s} {v['us']:8.2f} us a call back-to-back (host {v['host_us']:.2f} us)", flush=True)

    def tail(logits):
        scores = logits.sigmoid()
        choice = scores + bias
        idx = torch.sort(choice, dim=-1, descending=True, stable=True)[1][:, :k]
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
        return w * router.routed_scaling_factor, idx

    fwd = {"transformers forward (type32 + topk)": lambda: router(x1),
           "gemv + stable tail": lambda: tail(gemv(x1))}
    tf = time_arms(fwd, a.steps, a.rounds)
    receipt["decode_router_forward_us"] = {n: {"us": round(v["us"], 2), "host_us": round(v["host_us"], 2)}
                                           for n, v in tf.items()}
    receipt["decode_router_census"] = {}
    for n, fn in fwd.items():
        c = census(fn, 20, os.path.join(a.scratch, f"rt{os.getpid()}.json"))
        c["by_kernel"] = c["by_kernel"][:20]
        receipt["decode_router_census"][n] = c
        print(f"decode router {n:40s} {tf[n]['us']:8.2f} us back-to-back; {c['kernels']} kernels, GPU busy "
              f"{c['busy_us']} us", flush=True)
    P = min(a.prefill_tokens, T)
    xp = hn[:P].contiguous()
    tp = time_arms({n: (lambda fn=fn: fn(xp)) for n, fn in arms.items()}, 1, a.rounds)
    receipt["prefill_us"] = {"tokens": P, **{n: round(v["us"], 1) for n, v in tp.items()}}
    print(f"prefill {P} logits: { {n: round(v['us'], 1) for n, v in tp.items()} } us", flush=True)


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
