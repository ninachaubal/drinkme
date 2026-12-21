"""NEMOTRON-H's FIRST THREE LAYERS ON REAL TEXT, ON THE CPU: the
embeddings, layer 0 (Mamba2), layer 1 (MoE) and layer 2 (Mamba2) of
Lightning-30B-A3B or Bolt-74B-A9B, loaded from the checkpoint's first
shard(s) into transformers' native nemotron_h classes (Bolt's layer 1
built from its own block_configs entry, as the puzzle builder does), run
in bf16 over real prompts. Measures two numerics questions of the
Nemotron spec; changes no code path.

    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python \\
        bench/nemotron_activations.py --config config.json \\
        --shard model-00001-of-00014.safetensors [--shard ...] \\
        --tokenizer tokenizer.json --chat-template chat_template.jinja \\
        [--ranges ranges.safetensors] --out verification/nemotron_activations_lightning.json

Layer 0's input is the embedding of the token itself, so these are the
model's own activations, not a proxy: nothing upstream of layer 2 is
missing. The text is bench/moe_agreement_prompts.json's 32 prompts in the
model's chat template (generation prompt added): 24 short chat, code,
reasoning and tool prompts and 8 ~2,500-token recall prompts (synthetic
operations logs), plus --doc (default docs/architecture.md) cut to
--doc-tokens, as one long sequence. The blocks run straight from the
embeddings (no attention layer among them, so NemotronHModel.forward's
position bookkeeping, which needs one, is bypassed; masks are None for
unpadded input, as there).

THE dt CLAMP (spec §4a). Native transformers clamps
softplus(dt + dt_bias) >= time_step_min (1e-3) in its chunked prefill
scan only; its decode update and NVIDIA's CUDA path (time_step_limit
(0, inf)) never clamp. For both Mamba layers: how often the clamp binds
on these activations, per head, computed as native computes it (bf16 add,
bf16 softplus) and in fp32; for layer 0 also over the whole vocabulary
(its dt is a function of the token alone). Then what the clamp changes:
each layer's mixer and block outputs under

    A  native prefill (chunked scan, clamp at 1e-3)
    B  chunked scan with the clamp off (NVIDIA's CUDA semantics)
    C  native decode, one token at a time over the cache (no clamp), the
       first --decode-tokens tokens of every sequence

    D  decode as C, with the clamp applied after softplus (NVIDIA's torch
       path's semantics), token 0 through the clamped scan

    E  B's scan at twice the chunk size, every token: only the summation
       order differs from B

|A - B| is the clamp's effect; |B - C| is the chunked-vs-recurrent noise
of one bf16 implementation, the floor to read it against; |A - D| is the
same floor with the clamp on both sides, so A's scan is known to compute
the clamped recurrence it stands for. C and D cover each sequence's head
only; |B - E| is the floor over every token, the long positions too.

THE ROUTER BIAS (spec §4b). e_score_correction_bias ships F32 and
transformers keeps it F32 (_keep_in_fp32_modules_strict); drinkme's
stream_checkpoint rounds every float tensor to bf16. On layer 1's real
router logits: the expert sets chosen with the F32 bias against the
bf16-rounded one, the routing weight that moves, the MoE output that
changes, and how often the F32 choice itself is tied at the k-th place.
--ranges (a file of every layer's e_score_correction_bias, dt_bias and
A_log) adds the static view of every layer.

THE CHECKS (the instrument's own consistency; VERDICT: PASS needs all):
the shard tensors fill every parameter of the three layers; the F32-bias
selection recomputed here equals transformers' router's own, as sets, on
every token; the per-vocabulary dt table reproduces the dt the in_proj
hook saw for the same tokens. The last line is `VERDICT: PASS` or
`VERDICT: FAIL: <checks>`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import platform
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from moe_expert_codec import _cpu, _git_head  # noqa: E402

LAYERS = 3
# keys of Bolt's llm_config that are not NemotronHConfig fields, plus the stale globals
# (num_experts / num_local_experts = 512) that native attribute_map would send to every
# layer's n_routed_experts
DROP = ("block_configs", "blockwise_members", "mtp_block_configs", "architectures", "auto_map",
        "model_type", "_megatron_bridge_hf_prefix", "num_experts", "num_local_experts", "transformers_version")
CLAMP_MIN = 1e-3


def dec(o):
    """transformers' config.json encodes inf as {"__float__": "Infinity"}."""
    return float(o["__float__"]) if set(o) == {"__float__"} else o


def build(config_path: str, shards: list[str]):
    """The first LAYERS layers of the model, native classes, real weights (bf16; the router
    bias stays F32 as shipped). Returns (model, text config dict, checkpoint prefix, report)."""
    import torch
    from safetensors import safe_open
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h import modeling_nemotron_h as MH

    with open(config_path) as f:
        cfg = json.load(f, object_hook=dec)
    omni = cfg.get("model_type") == "nemotron_h_omni"
    text = dict(cfg["llm_config"] if omni else cfg)
    prefix = "language_model.backbone." if omni else "backbone."
    blocks = text.get("block_configs")
    types = [b["block_type"] for b in blocks] if blocks else list(text["layers_block_type"])
    g = {k: v for k, v in text.items() if k not in DROP}
    g["layers_block_type"] = types[:LAYERS]
    g["num_nextn_predict_layers"] = 0
    g.pop("mtp_layers_block_type", None)
    g.pop("num_hidden_layers", None)
    gcfg = NemotronHConfig(**g)
    gcfg._experts_implementation = "eager"
    gcfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = MH.NemotronHModel(gcfg)
        for i in range(LAYERS):
            if blocks and blocks[i]["block_type"] == "moe":
                lk = dict(g)
                lk.update({k: v for k, v in blocks[i].items() if k != "block_type"})
                lcfg = NemotronHConfig(**lk)
                lcfg._experts_implementation = "eager"
                lcfg._attn_implementation = "eager"
                model.layers[i] = MH.NemotronHBlock(lcfg, layer_idx=i)
    sd, experts = {}, collections.defaultdict(dict)
    dtypes = {}
    for s in shards:
        with safe_open(s, "pt") as f:
            for n in f.keys():
                if not n.startswith(prefix):
                    continue
                k = n[len(prefix):]
                m = re.match(r"layers\.(\d+)\.", k)
                if (m and int(m.group(1)) >= LAYERS) or (not m and not k.startswith("embeddings.")):
                    continue
                t = f.get_tensor(n)
                dtypes[k] = str(t.dtype)
                em = re.match(r"(layers\.\d+\.mixer\.experts)\.(\d+)\.(up_proj|down_proj)\.weight$", k)
                if em:
                    experts[(em.group(1), em.group(3))][int(em.group(2))] = t
                else:
                    sd[k] = t
    for (base, p), d in experts.items():
        assert sorted(d) == list(range(len(d))), (base, p, len(d))
        sd[f"{base}.{p}"] = torch.stack([d[e] for e in range(len(d))])   # MergeModulelist(dim=0)
    sd["norm_f.weight"] = torch.ones(gcfg.hidden_size, dtype=torch.bfloat16)  # not in these shards; unused
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    left_meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    model.eval()
    report = {"missing": list(missing), "unexpected": list(unexpected), "left_on_meta": left_meta,
              "router_bias_dtype_on_disk": sorted({v for k, v in dtypes.items() if "e_score" in k}),
              "experts": {f"{b}.{p}": list(sd[f"{b}.{p}"].shape) for (b, p) in experts},
              "layer_types": [model.layers[i].block_type for i in range(LAYERS)]}
    return model, text, prefix, report


def chat_sequences(tok, template: str, prompts_path: str):
    with open(prompts_path) as f:
        prompts = json.load(f)["prompts"]
    out = []
    for p in prompts:
        ids = tok.apply_chat_template(p["messages"], chat_template=template, tokenize=True,
                                      add_generation_prompt=True, return_dict=False)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        out.append((p["id"], list(ids)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", action="append", required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json")
    ap.add_argument("--chat-template", required=True, help="the model's chat_template.jinja")
    ap.add_argument("--prompts", default=os.path.join(HERE, "moe_agreement_prompts.json"))
    ap.add_argument("--doc", default=os.path.join(ROOT, "docs", "architecture.md"))
    ap.add_argument("--doc-tokens", type=int, default=2048)
    ap.add_argument("--decode-tokens", type=int, default=256,
                    help="tokens of each sequence also run one at a time over the cache (arm C)")
    ap.add_argument("--ranges", default=None, help="every layer's router bias / dt_bias / A_log (range-read)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    receipt: dict = {"argv": [os.path.basename(x) if os.path.sep in x else x for x in sys.argv[1:]], "checks": {}}
    failed: list[str] = []
    try:
        run(a, receipt, failed)
    except Exception:
        traceback.print_exc()
        receipt["error"] = traceback.format_exc()
        failed.append("exception")
    receipt["verdict"] = "PASS" if not failed else "FAIL: " + ",".join(failed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(receipt, f, indent=1, default=str)
    print(f"receipt: {a.out}")
    print(f"VERDICT: {receipt['verdict']}")
    return 0 if not failed else 1


def run(a, receipt: dict, failed: list) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import PreTrainedTokenizerFast

    import drinkme

    torch.set_grad_enabled(False)

    def check(name, ok, detail=""):
        receipt["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"check {name}: {'PASS' if ok else 'FAIL'}{' — ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    receipt["environment"] = {"drinkme": drinkme.__version__, "drinkme_file": drinkme.__file__,
                              "git_head": _git_head(), "torch": torch.__version__,
                              "transformers": transformers.__version__, "cpu": _cpu(),
                              "cuda_available": torch.cuda.is_available(), "threads": torch.get_num_threads(),
                              "python": platform.python_version(), "revision": a.revision}
    print(f"drinkme {drinkme.__version__} from {drinkme.__file__}; cuda_available={torch.cuda.is_available()}",
          flush=True)
    t0 = time.time()
    model, text, prefix, rep = build(a.config, a.shard)
    receipt["model"] = rep
    print(f"built layers {rep['layer_types']} in {time.time() - t0:.1f}s; experts {rep['experts']}", flush=True)
    check("weights_complete", not rep["missing"] and not rep["left_on_meta"],
          f"missing {rep['missing']}, on meta {rep['left_on_meta'][:5]}")
    mamba = [i for i in range(LAYERS) if model.layers[i].block_type == "linear_attention"]
    moe = [i for i in range(LAYERS) if model.layers[i].block_type == "moe"]
    nh = text["mamba_num_heads"]

    # ------------------------------------------------------------ text --
    tok = PreTrainedTokenizerFast(tokenizer_file=a.tokenizer)
    with open(a.chat_template) as f:
        template = f.read()
    seqs = chat_sequences(tok, template, a.prompts)
    with open(a.doc) as f:
        doc = tok(f.read(), add_special_tokens=False)["input_ids"][:a.doc_tokens]
    seqs.append(("doc", list(doc)))
    n_tok = sum(len(s) for _, s in seqs)
    receipt["text"] = {"prompts": len(seqs) - 1, "prompt_tokens": n_tok - len(doc), "doc": os.path.basename(a.doc),
                       "doc_tokens": len(doc), "total_tokens": n_tok,
                       "prompt_lengths": [len(s) for _, s in seqs[:-1]]}
    print(f"text: {len(seqs) - 1} chat prompts ({n_tok - len(doc)} tokens) + {os.path.basename(a.doc)} "
          f"({len(doc)} tokens)", flush=True)

    # ----------------------------------------------------------- hooks --
    cap: dict = collections.defaultdict(list)

    def hook(key):
        def f(mod, inp, out):
            if key.startswith("dt"):
                cap[key].append(out[0, :, -nh:].clone())
            elif key.startswith("gate"):
                cap[key].append((inp[0].reshape(-1, inp[0].shape[-1]).clone(), out[0].clone(), out[1].clone(),
                                 out[2].clone()))
            else:
                cap[key].append(out[0].float().clone() if out.dim() == 3 else out.float().clone())
        return f

    handles = []
    for i in mamba:
        handles.append(model.layers[i].mixer.in_proj.register_forward_hook(hook(f"dt{i}")))
    for i in moe:
        handles.append(model.layers[i].mixer.gate.register_forward_hook(hook(f"gate{i}")))
    for i in range(LAYERS):
        handles.append(model.layers[i].mixer.register_forward_hook(hook(f"mixer{i}")))
        handles.append(model.layers[i].register_forward_hook(hook(f"block{i}")))

    def set_clamp(on: bool):
        for i in mamba:
            model.layers[i].mixer.time_step_limit = (CLAMP_MIN if on else 0.0, float("inf"))

    from transformers import DynamicCache

    def forward(ids, cache=None):
        h = model.embeddings(torch.tensor([ids]))
        for blk in model.layers:
            h = blk(h, past_key_values=cache, attention_mask=None, use_cache=cache is not None)
        return h

    def prefill_all():
        cap.clear()
        for _, ids in seqs:
            forward(ids)
        return {k: (torch.cat(v) if not k.startswith("gate") else v) for k, v in cap.items()}

    arms = {}
    t0 = time.time()
    set_clamp(True)
    arms["A"] = prefill_all()
    tA = time.time() - t0
    set_clamp(False)
    arms["B"] = prefill_all()
    for i in mamba:
        model.layers[i].mixer.chunk_size *= 2
    arms["E"] = prefill_all()
    for i in mamba:
        model.layers[i].mixer.chunk_size //= 2
    print(f"prefill arms A, then B and E, over {n_tok} tokens: {tA:.1f}s, {time.time() - t0 - tA:.1f}s", flush=True)
    # arm C: one token at a time over the cache, every prompt plus the document's head
    t0 = time.time()
    cap.clear()
    dec_seqs = [(n, s[:a.decode_tokens]) for n, s in seqs]
    for _, ids in dec_seqs:
        pk = DynamicCache(config=model.config)
        for t in range(len(ids)):   # token 0 fills the cache through the scan, clamp off: B's semantics
            forward(ids[t:t + 1], pk)
    arms["C"] = {k: (torch.cat(v) if not k.startswith("gate") else v) for k, v in cap.items()}
    # arm D: the same decode with the clamp after softplus, as NVIDIA's torch path does it
    from transformers.models.nemotron_h import modeling_nemotron_h as MH
    orig = MH.mamba2_selective_state_update

    def clamped(state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None, **kw):
        if dt_bias is not None:
            dt = dt + dt_bias.to(dt.dtype)
        if dt_softplus:
            dt = F.softplus(dt)
        return orig(state, hidden_states, torch.clamp(dt, min=CLAMP_MIN), A, B, C, D, dt_bias=None,
                    dt_softplus=False, z=z, **kw)

    set_clamp(True)
    MH.mamba2_selective_state_update = clamped
    try:
        cap.clear()
        for _, ids in dec_seqs:
            pk = DynamicCache(config=model.config)
            for t in range(len(ids)):
                forward(ids[t:t + 1], pk)
    finally:
        MH.mamba2_selective_state_update = orig
    arms["D"] = {k: (torch.cat(v) if not k.startswith("gate") else v) for k, v in cap.items()}
    for h in handles:
        h.remove()
    # the token positions arm C covers, inside A's and B's concatenation
    sel, off = [], 0
    for (n, s), (_, d) in zip(seqs, dec_seqs):
        sel.extend(range(off, off + len(d)))
        off += len(s)
    sel = torch.tensor(sel)
    receipt["decode_tokens"] = len(sel)
    print(f"decode arm C over {len(sel)} tokens: {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------ dt census --
    def census(dt_raw, i):
        """dt_raw [T, H] bf16 from in_proj. Native: dt + dt_bias in bf16, softplus in bf16."""
        mix = model.layers[i].mixer
        sp16 = F.softplus(dt_raw + mix.dt_bias.to(dt_raw.dtype))
        sp32 = F.softplus(dt_raw.float() + mix.dt_bias.float())
        bound16 = sp16 < CLAMP_MIN
        bound32 = sp32 < CLAMP_MIN
        A = -torch.exp(mix.A_log.float())
        per_head = []
        for h in range(nh):
            b = bound16[:, h]
            row = {"head": h, "dt_bias": float(mix.dt_bias[h]), "A": float(A[h]),
                   "bound_frac": float(b.float().mean()),
                   "softplus_median": float(sp16[:, h].float().median()),
                   "softplus_min": float(sp16[:, h].float().min())}
            if b.any():
                d = sp16[:, h][b].float().clamp_min(1e-30)
                # what the clamp does to that step: input injection x (1e-3/dt), decay exp(dt*A) -> exp(1e-3*A)
                row["inject_scale_median"] = float((CLAMP_MIN / d).median())
                row["decay_unclamped_median"] = float(torch.exp(d * A[h]).median())
                row["decay_clamped"] = float(math.exp(CLAMP_MIN * float(A[h])))
            per_head.append(row)
        frac16 = float(bound16.float().mean())
        return {"tokens": int(dt_raw.shape[0]), "heads": nh, "bound_frac_native_bf16": frac16,
                "bound_count_native_bf16": int(bound16.sum()), "bound_frac_fp32": float(bound32.float().mean()),
                "bf16_vs_fp32_disagree": int((bound16 != bound32).sum()),
                "heads_ever_bound": int(bound16.any(0).sum()),
                "heads_bound_over_half": int((bound16.float().mean(0) > 0.5).sum()),
                "tokens_with_any_head_bound": float(bound16.any(1).float().mean()),
                "per_head": per_head}

    cen = {}
    for i in mamba:
        cen[f"layer{i}"] = {"A_native": census(arms["A"][f"dt{i}"], i), "B_no_clamp_upstream": None}
        cen[f"layer{i}"]["B_no_clamp_upstream"] = {
            k: v for k, v in census(arms["B"][f"dt{i}"], i).items() if k != "per_head"}
        c = cen[f"layer{i}"]["A_native"]
        print(f"dt census layer {i}: {c['bound_count_native_bf16']} of {c['tokens'] * nh} (token, head) "
              f"= {c['bound_frac_native_bf16']:.4%} bound (fp32 {c['bound_frac_fp32']:.4%}); heads ever bound "
              f"{c['heads_ever_bound']}/{nh}, over half the tokens {c['heads_bound_over_half']}; tokens with "
              f"any head bound {c['tokens_with_any_head_bound']:.2%}", flush=True)
        for r in sorted(c["per_head"], key=lambda r: -r["bound_frac"])[:c["heads_ever_bound"]][:12]:
            print(f"    head {r['head']:3d} dt_bias {r['dt_bias']:7.3f} A {r['A']:11.4g} bound {r['bound_frac']:.3f} "
                  f"softplus median {r['softplus_median']:.2e}; at a bound step decay {r.get('decay_unclamped_median', 1):.4f}"
                  f" -> {r.get('decay_clamped', 1):.4f} clamped, input x{r.get('inject_scale_median', 1):.1f}", flush=True)
    # layer 0 over the whole vocabulary: dt is a function of the token alone there
    i0 = mamba[0]
    blk = model.layers[i0]
    W = blk.mixer.in_proj.weight[-nh:]
    vocab_sp, V = [], blk.mixer.in_proj.weight.new_empty(0)
    emb = model.embeddings.weight
    for s in range(0, emb.shape[0], 8192):
        x = blk.norm(emb[s:s + 8192].to(blk.norm.weight.dtype))
        vocab_sp.append(F.linear(x, W))
    vocab_dt = torch.cat(vocab_sp)
    vsp = F.softplus(vocab_dt + blk.mixer.dt_bias.to(vocab_dt.dtype))
    vb = vsp < CLAMP_MIN
    all_ids = torch.tensor([t for _, s in seqs for t in s])
    same = (vocab_dt[all_ids] == arms["A"][f"dt{i0}"]).float().mean().item()
    check("vocab_table_matches_hook", same > 0.999, f"{same:.6f} of (token, head) dt values bit-equal")
    cen[f"layer{i0}"]["vocabulary"] = {
        "tokens": int(vb.shape[0]), "bound_frac": float(vb.float().mean()),
        "tokens_with_any_head_bound": float(vb.any(1).float().mean()),
        "per_head_bound_frac": [round(float(x), 5) for x in vb.float().mean(0)],
        "dt_table_equals_hook_frac": same}
    print(f"layer {i0} over all {vb.shape[0]} vocabulary entries: {float(vb.float().mean()):.4%} of (token, head) "
          f"bound; {float(vb.any(1).float().mean()):.2%} of tokens bind some head", flush=True)

    # ---------------------------------------------- what the clamp does --
    def diff(x, y):
        d = (x - y)
        return {"rel_l2": float(d.norm() / y.norm()), "max_abs": float(d.abs().max()),
                "ref_max_abs": float(y.abs().max()),
                "min_token_cos": float(F.cosine_similarity(x, y, dim=-1).min())}

    effects = {}
    for i in range(LAYERS):
        for what in ("mixer", "block"):
            k = f"{what}{i}"
            A_, B_, C_, D_ = arms["A"][k], arms["B"][k], arms["C"][k], arms["D"][k]
            effects[k] = {"A_vs_B_clamp_effect_all_tokens": diff(A_, B_),
                          "B_vs_E_chunk_size_floor_all_tokens": diff(arms["E"][k], B_),
                          "A_vs_B_on_decoded_tokens": diff(A_[sel], B_[sel]),
                          "B_vs_C_chunked_vs_recurrent_floor": diff(B_[sel], C_),
                          "A_vs_D_chunked_vs_recurrent_floor_clamped": diff(A_[sel], D_),
                          "C_vs_D_clamp_effect_in_decode": diff(D_, C_),
                          "A_vs_C_native_prefill_vs_decode": diff(A_[sel], C_)}
            e = effects[k]
            print(f"  {k:7s} clamp |A-B| rel {e['A_vs_B_on_decoded_tokens']['rel_l2']:.3e} (decode |D-C| "
                  f"{e['C_vs_D_clamp_effect_in_decode']['rel_l2']:.3e}) | floors |B-C| "
                  f"{e['B_vs_C_chunked_vs_recurrent_floor']['rel_l2']:.3e}, |A-D| "
                  f"{e['A_vs_D_chunked_vs_recurrent_floor_clamped']['rel_l2']:.3e} | native |A-C| rel "
                  f"{e['A_vs_C_native_prefill_vs_decode']['rel_l2']:.3e} || every token: clamp |A-B| "
                  f"{e['A_vs_B_clamp_effect_all_tokens']['rel_l2']:.3e}, floor |B-E| "
                  f"{e['B_vs_E_chunk_size_floor_all_tokens']['rel_l2']:.3e}", flush=True)
    receipt["dt_clamp"] = {"census": cen, "effects": effects}
    # does layer 0's clamp move layer 1's routing? Read against the same two floors
    for i in moe:
        s_ = {x: torch.sort(torch.cat([g[3] for g in arms[x][f"gate{i}"]]), 1).values for x in "ABCDE"}
        flip = lambda x, y: float((x != y).any(1).float().mean())  # noqa: E731
        receipt["dt_clamp"][f"layer{i}_routing"] = r = {
            "A_vs_B_all_tokens": flip(s_["A"], s_["B"]), "A_vs_B_on_decoded_tokens": flip(s_["A"][sel], s_["B"][sel]),
            "B_vs_E_floor_all_tokens": flip(s_["B"], s_["E"]),
            "B_vs_C_floor": flip(s_["B"][sel], s_["C"]), "A_vs_D_floor_clamped": flip(s_["A"][sel], s_["D"]),
            "C_vs_D_clamp_in_decode": flip(s_["C"], s_["D"]), "A_vs_C_native_prefill_vs_decode": flip(s_["A"][sel], s_["C"])}
        print(f"  layer {i} routing, tokens whose expert set differs: clamp A-B {r['A_vs_B_on_decoded_tokens']:.2%} "
              f"(all tokens {r['A_vs_B_all_tokens']:.2%}) | floors B-C {r['B_vs_C_floor']:.2%}, A-D "
              f"{r['A_vs_D_floor_clamped']:.2%} | native A-C {r['A_vs_C_native_prefill_vs_decode']:.2%} || every "
              f"token: floor B-E {r['B_vs_E_floor_all_tokens']:.2%}", flush=True)

    # ------------------------------------------------------ router bias --
    rb = {}
    for i in moe:
        gate = model.layers[i].mixer.gate
        k, E = gate.top_k, gate.num_experts
        bias = gate.e_score_correction_bias
        h = torch.cat([g[0] for g in arms["A"][f"gate{i}"]])
        logits = torch.cat([g[1] for g in arms["A"][f"gate{i}"]])
        idx_tf = torch.cat([g[3] for g in arms["A"][f"gate{i}"]])
        scores = logits.sigmoid()
        b16 = bias.to(torch.bfloat16).float()

        def select(b):
            ch = scores + b
            order = torch.sort(ch, dim=1, descending=True, stable=True)
            return ch, order.indices[:, :k], order.values

        ch32, sel32, val32 = select(bias)
        ch16, sel16, _ = select(b16)
        s32, s16 = torch.sort(sel32, 1).values, torch.sort(sel16, 1).values
        # transformers' torch.topk(sorted=False) against the stable descending sort: equal as sets
        # wherever the F32 choice is not tied at the k-th place; at a tie either may take either
        tie = (val32[:, k - 1] == val32[:, k])
        mism = (torch.sort(idx_tf, 1).values != s32).any(1)
        check(f"router_recompute_L{i}", bool(not (mism & ~tie).any()),
              f"F32-bias stable selection == transformers' own top-k as sets on every untied token "
              f"({int(mism.sum())} differ, all {int((mism & tie).sum())} at an exact F32 tie)")
        tie_pick = []
        for t in torch.nonzero(mism).flatten().tolist():
            tied = torch.nonzero(ch32[t] == val32[t, k - 1]).flatten().tolist()
            tf_has = sorted(set(idx_tf[t].tolist()) & set(tied))
            st_has = sorted(set(sel32[t].tolist()) & set(tied))
            tie_pick.append({"tied_experts": tied, "transformers_took": tf_has, "stable_sort_took": st_has})
        diff_tok = (s32 != s16).any(1)
        n_diff = torch.tensor([k - len(set(a.tolist()) & set(b.tolist())) for a, b in zip(s32, s16)])

        def weights(sel):
            w = scores.gather(1, sel)
            w = w / (w.sum(1, keepdim=True) + 1e-20) * gate.routed_scaling_factor
            return torch.zeros(len(sel), E).scatter_(1, sel, w)

        w32, w16 = weights(sel32), weights(sel16)
        moved = (w32 - w16).abs().sum(1) / (2 * gate.routed_scaling_factor)
        ulp = torch.finfo(torch.float32).eps * 2 ** math.floor(math.log2(float(bias.abs().max()) + 1))
        near = (val32[:, k - 1] - val32[:, k]) <= ulp
        # the MoE output with the rounded bias, on the same inputs
        mixer = model.layers[i].mixer
        x_in = h.reshape(1, -1, h.shape[-1])
        out32 = mixer(x_in)[0].float()
        saved = gate.e_score_correction_bias.clone()
        gate.e_score_correction_bias.copy_(b16)
        out16 = mixer(x_in)[0].float()
        gate.e_score_correction_bias.copy_(saved)
        margin = (val32[:, k - 1] - val32[:, k])
        rb[f"layer{i}"] = {
            "E": E, "k": k, "tokens": int(h.shape[0]), "scaling": gate.routed_scaling_factor,
            "bias_dtype_in_model": str(bias.dtype),
            "bias_min": float(bias.min()), "bias_max": float(bias.max()), "bias_spread": float(bias.max() - bias.min()),
            "bf16_ulp_at_bias": float(2 ** (math.floor(math.log2(float(bias.abs().max()))) - 7)),
            "bias_distinct_f32": int(bias.unique().numel()), "bias_distinct_after_bf16": int(b16.unique().numel()),
            "bias_round_err_max": float((b16 - bias).abs().max()),
            "sigmoid_score_range": [float(scores.min()), float(scores.max())],
            "kth_margin_f32_quantiles": [float(x) for x in margin.quantile(torch.tensor([0.0, 0.01, 0.5, 0.99]))],
            "tokens_with_different_set": float(diff_tok.float().mean()),
            "experts_changed_per_token_mean": float(n_diff.float().mean()),
            "experts_changed_hist": torch.bincount(n_diff, minlength=k + 1).tolist(),
            "routing_weight_moved_mean": float(moved.mean()),
            "routing_weight_moved_max": float(moved.max()),
            "moe_output_rel_l2": float((out16 - out32).norm() / out32.norm()),
            "moe_output_min_token_cos": float(F.cosine_similarity(out16, out32, dim=-1).min()),
            "f32_kth_place_exact_ties": int(tie.sum()), "f32_kth_place_within_1ulp": int(near.sum()),
            "f32_ulp_at_bias": ulp,
            "transformers_topk_vs_stable_sort_differ": int(mism.sum()), "tie_picks": tie_pick[:20],
        }
        r = rb[f"layer{i}"]
        print(f"router L{i} (E {E}, k {k}, {r['tokens']} tokens): bias {r['bias_min']:.4f}..{r['bias_max']:.4f} "
              f"(spread {r['bias_spread']:.4f}, bf16 ulp {r['bf16_ulp_at_bias']}); {r['bias_distinct_f32']} distinct "
              f"F32 values -> {r['bias_distinct_after_bf16']} in bf16. Tokens whose set changes: "
              f"{r['tokens_with_different_set']:.2%}, {r['experts_changed_per_token_mean']:.2f} of {k} experts each; "
              f"weight moved {r['routing_weight_moved_mean']:.3f}; MoE output rel {r['moe_output_rel_l2']:.3f}; "
              f"F32 ties at k {r['f32_kth_place_exact_ties']}, within 1 ulp {r['f32_kth_place_within_1ulp']}", flush=True)
    receipt["router_bias"] = rb

    # -------------------------------------------- every layer, statically --
    if a.ranges:
        from safetensors import safe_open
        stat = {"router_bias": {}, "dt_bias": {}}
        with safe_open(a.ranges, "pt") as f:
            for n in sorted(f.keys(), key=lambda s: int(re.search(r"layers\.(\d+)\.", s).group(1))
                            if re.search(r"layers\.(\d+)\.", s) else -1):
                m = re.search(r"layers\.(\d+)\.mixer\.(gate\.e_score_correction_bias|dt_bias|A_log)$", n)
                if not m:
                    continue
                L, what = int(m.group(1)), m.group(2)
                t = f.get_tensor(n)
                if what.startswith("gate"):
                    b16 = t.to(torch.bfloat16).float()
                    stat["router_bias"][L] = {"dtype": str(t.dtype), "min": float(t.min()), "max": float(t.max()),
                                              "spread": float(t.max() - t.min()),
                                              "distinct_f32": int(t.unique().numel()),
                                              "distinct_bf16": int(b16.unique().numel())}
                elif what == "dt_bias":
                    sp = F.softplus(t.float())
                    stat["dt_bias"].setdefault(L, {}).update({
                        "min": float(t.float().min()), "median": float(t.float().median()),
                        "heads_softplus_bias_below_1e-3": int((sp < CLAMP_MIN).sum()), "heads": int(t.numel())})
                else:
                    stat["dt_bias"].setdefault(L, {})["A_min"] = float(-torch.exp(t.float()).max())
        receipt["every_layer"] = stat
        rbs = list(stat["router_bias"].values())
        print(f"every layer: router bias {min(r['min'] for r in rbs):.3f}..{max(r['max'] for r in rbs):.3f}, "
              f"per-layer spread {min(r['spread'] for r in rbs):.4f}..{max(r['spread'] for r in rbs):.4f}, "
              f"distinct after bf16 {min(r['distinct_bf16'] for r in rbs)}..{max(r['distinct_bf16'] for r in rbs)} "
              f"of E; heads with softplus(dt_bias) < 1e-3 per Mamba layer: "
              f"{[v['heads_softplus_bias_below_1e-3'] for v in stat['dt_bias'].values()]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
