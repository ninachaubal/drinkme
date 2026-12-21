#!/usr/bin/env python3
"""The qwen4_exp agreement gate: drinkme's served forward against
transformers' Qwen4ExpForCausalLM on one checkpoint of the family, judged
by KL and top-1 against BF16 noise floors measured beside it. Never token
identity: bit-exactness is the pack's claim (`drinkme verify`), serving's
is agreement (docs/checks.md).

The procedure
  Prompts are cut from a frozen corpus, bench/qwen4_agreement_corpus.txt:
  the bytes this tree's docs/*.md made at 38a9a12 (sorted, joined by a
  blank line), so a doc edit no longer moves the prompts or the floors, and
  a tree without docs/ cuts the same ones. The header and --out give its
  sha256 and each prompt's (prompt_sha256: over its ids written in decimal,
  comma-separated), so two runs' prompts can be matched. The corpus is
  tokenized by the checkpoint's tokenizer and cut at lengths around QSA's
  dense window W = indexer_budget + indexer_compress_ratio - 1
  (serving/qsa.py): W / 2 (every query dense), 2 W and 4 W (the indexer
  prunes). --sets N takes N consecutive such cuts, 3 N prompts (set 0 is
  the 2026-12-05 runs' three, token for token), and refuses a corpus too
  short for N rather than wrap. The reference is transformers' BF16 forward
  with its own indexer over its DynamicCache: its greedy continuation of
  --new tokens, end ids masked from the pick. Every config is then
  teacher-forced on those tokens as decode serves them, the prompt
  prefilled in one forward and each later position one T = 1 forward over
  the config's cache, and gives per position KL(p_ref || p_config) (float64
  over the raw logits) and whether its top-1 is the reference's. Positions
  are reported split at the dense window (a query that sees at most W
  tokens, against one that sees more).

The configs
  floor-self    the reference teacher-forced a second time, same process,
                same inputs: transformers' own run-to-run noise (floor A0;
                on gfx1151 a 2-layer Flash-Next slice measured KL 4.7e-4
                against itself, its router's top-k ties among them)
  floor-eager   transformers' BF16 forward with eager attention: a
                legitimate BF16 forward of the same weights (floor A1)
  floor-experts transformers' BF16 forward with its experts on the eager
                implementation (bench/moe_agreement.py's floor A: a bf16
                index_add_ over the k experts, per-expert F.linear) (floor
                A2). Floor A is the widest of A0, A1 and A2 per statistic: drinkme
                serves its own kernels for both the attention mask's
                overlay and the experts, so either is BF16 noise it may show
  floor-tieorder transformers' BF16 forward with its routers' top-k ties
                broken the other way: serving/moe_router.route alone (the
                one router step of kernel_route.route_kernels), so a tie at
                the k-th probability goes to the lower expert id where
                torch.topk picks its own (arbitrary) one. Nothing else is
                installed; a router row without a tie selects what topk
                selects, bit for bit. Qwen4-35B-A3B's bf16 router logits
                over 256 experts tie at the top-k boundary on 30 to 40 % of
                rows, and two tie orders sit about as far apart as drinkme
                from the reference (its stable router is this order), so
                this floor is the tie-order component floor A lacks. Not in
                the VERDICT's floor A; the PROPOSED line's floor includes it.
                Its run also counts, per router, the rows tied at the
                boundary and those whose selected set differs from topk's
  floor-fp32    transformers' forward loaded at fp32 (the bf16 weights upcast): how
                far BF16 itself sits from its fp32 twin (floor B, the scale)
  stock         drinkme's stock tree (arms.load_stock_streaming, routed by
                kernel_route.route_kernels: the batched indexer, the stable
                router, the stock GEMV and experts routes) over the engine's
                cache (kvcache.LiveStaticCache)
  stock-refqsa  the same tree with DRINKME_QSA=reference: transformers'
                indexer over drinkme's cache, to split a disagreement
                between the cache and the indexer
  stock-plain   a diagnostic, not gated: a fresh stock tree with drinkme's
                kernel knobs off (DRINKME_FUSED_MOE=0, DRINKME_STOCK_EXPERTS=
                transformers, DRINKME_NARROW_GEMV=0, DRINKME_STOCK_GEMV=linear)
                over drinkme's cache with the batched indexer: what is left
                when only the cache and the indexer are drinkme's
  compressed    the pack (--pack) through the serve loader, routed alike

  VERDICT: PASS when every gated drinkme config's (stock, stock-refqsa,
  compressed) mean KL is at most 2x floor A's (or 1e-4 nats, whichever is
  larger) and its top-1 agreement at least floor A's less one point, on all
  positions and on those past the window. This rule and floor A (A0, A1,
  A2) are the 2026-12-05 runs' and the exit status is theirs.

  PROPOSED (not the gate): a second verdict from the same run, printed
  above VERDICT for a decision on the rule, never the exit status. KL as
  VERDICT's against floor A with floor-tieorder in it; top-1 judged on the
  disagreements above the near-tie margin only (agreement.NEAR_TIE_MARGIN,
  on the reference's own top-1 minus top-2 margin there): over the n
  positions where that margin is above it (the reference had a clear pick),
  a config passes when its count of disagreements is at most n x U, U the
  95 % Wilson upper bound of the widest floor's rate there (proposed_top1).
  The slack, n x U less the floor's count, is 3 positions when the floor
  has none (at any n from 14 up) and grows about as 2 sqrt(count) + 2 (8
  at a count of 10, 13 at 40, at n = 384), so a config inside the
  binomial noise of the floor's rate passes, and one that parts where the
  reference had a clear pick, at a rate the floor does not show, fails.

What else it reports
  Per prompt, every config's KL mean and top-1 (one line a config, the
  worst prompt by KL named). Per config, top-1 with its 95 % Wilson
  interval and the disagreements split into near-ties (the reference's
  top-1 minus top-2 logit, end ids masked as the greedy pick masks them, at
  most agreement.NEAR_TIE_MARGIN) and above the margin, and beside them the
  count agreement.row_fork's convention gives (either pick's gap in either
  row above the margin: it also counts a pick the reference ranked far
  below a near-tie of two others). How many positions the reference picked
  clearly (margin above the near-tie margin) is printed once. For each
  gated config against each floor, the paired counts on the same positions
  (both agree, only the floor, only the config, neither) and an exact sign
  test on the two discordant counts. --out holds every position: its
  prompt, step, whether it is past the window, the reference's token and
  margin, and per config its KL, agree (0 / 1) and, at a disagreement, the
  config's own gap (its top-1 logit minus its logit at the reference's
  top-1) and the reference's (its top-1 logit minus its logit at the
  config's top-1). Positions are ordered prompt by prompt as the prompts
  are cut.

The timing
  The stock tree's prefill of the longest prompt, the indexer route only
  changed (batched against reference), median of 3 after a warmup, same
  tree, same cache class, synchronized: what the batched indexer's chunked
  scoring and dense shortcut cost or buy against transformers' one-piece
  scoring at that length.

The reference's loader
  --reference-loader from_pretrained (the default) loads the reference and
  every floor with transformers' from_pretrained, which holds about twice
  the model in host memory while it loads and always holds the n-gram
  table resident. --reference-loader stream builds the same model empty and
  fills it with drinkme's streaming walker (load_reference_streamed): the
  same tensors, bit for bit, the table read from its file where the loader
  maps it (the default on Linux, serving/ngram_layout.placement), and one
  model resident at a time, so a
  checkpoint too large for from_pretrained on the machine can still be
  gated. It is bf16 only, so floor B needs --no-fp32. The header and --out
  name the loader and the table's placement.

GPU work: take the lock (flock /tmp/drinkme-gpu.lock), run under choom,
keep the model small. Prints one JSON line per config and the VERDICT.
`--device cpu` runs the same procedure on the CPU (the timing then times
the CPU): a shadow of the gate, not the gate.
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from agreement import NEAR_TIE_MARGIN  # noqa: E402

from drinkme.serving import qsa  # noqa: E402

# docs/*.md at 38a9a12, sorted, joined by "\n\n", as the 2026-12-05 runs cut
# their prompts; tests/test_qwen4_agreement.py pins its sha256
CORPUS = os.path.join(HERE, "qwen4_agreement_corpus.txt")
FLOORS_A = ("floor-self", "floor-eager", "floor-experts")
GATED = ("stock", "stock-refqsa", "compressed")
WILSON_Z = 1.959964  # two-sided 95 %


def corpus(path: str = CORPUS) -> tuple[str, str]:
    """(the corpus text, the sha256 of its bytes): read as bytes and decoded
    as UTF-8, no newline translation, so the hash is of what is tokenized."""
    with open(path, "rb") as f:
        raw = f.read()
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def ids_sha256(ids) -> str:
    """A prompt's sha256: over its token ids written in decimal, joined by
    commas, no spaces."""
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def cut_lengths(window: int) -> tuple[int, int, int]:
    return window // 2, 2 * window, 4 * window


def prompts(tok, window: int, sets: int = 1, path: str = CORPUS) -> list[list[int]]:
    """3 x `sets` prompts: `sets` consecutive cuts of cut_lengths(window)
    tokens from the start of the corpus. ValueError, naming the largest
    --sets that fits, when the corpus is too short; never wraps."""
    ids = tok(corpus(path)[0], add_special_tokens=False)["input_ids"]
    lengths = cut_lengths(window)
    need = sets * sum(lengths)
    if sets < 1 or need > len(ids):
        raise ValueError(f"--sets {sets}: {sets} set(s) of {list(lengths)} tokens need {need} tokens, and "
                         f"the corpus ({os.path.relpath(path)}) is {len(ids)} tokens with this tokenizer: "
                         f"at window {window} it holds at most --sets {len(ids) // sum(lengths)}")
    out, at = [], 0
    for _ in range(sets):
        for n in lengths:
            out.append(ids[at:at + n])
            at += n
    return out


def load_reference(snap: str, device, dtype=torch.bfloat16, attn: str = "sdpa"):
    """transformers' own model of `snap` as from_pretrained builds it at `dtype`, on `device`: loaded
    AT that dtype and only moved, never cast after, so the tensors transformers keeps in float32
    (the rotary embedding's inv_freq) stay float32; a `.to(dtype=bfloat16)` would round them and
    move every reference position's RoPE angle. No Hub kernels (arms.load_cpu)."""
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(snap, dtype=dtype, attn_implementation=attn, use_kernels=False)
    return m.to(device).eval()


def load_reference_streamed(snap: str, device, attn: str = "sdpa"):
    """load_reference's model at bf16, built another way: the same class built empty on the meta
    device (arms.skeleton, its vision tower left out as AutoModelForCausalLM leaves it) and filled
    on `device` one tensor at a time by drinkme's walker (engines.stream_checkpoint, as
    arms.load_stock_streaming fills the stock arm), so the host never holds the model twice and,
    where the loader maps it (ngram_layout.placement: the default on Linux), the PLE n-gram
    table is read from its file per lookup instead of resident (serving/ngram_table.py). The walker casts floats to bf16 as
    from_pretrained(dtype=bfloat16) does, keeps its float32 tensors float32 and constructs the
    rotary inv_freq in float32; nothing else is installed: no kernel_route, fusion, QSA or
    router change. Bf16 only: there is no fp32 twin of this loader (floor B)."""
    from transformers import AutoConfig

    from drinkme import arms
    from drinkme.serving.engines import stream_checkpoint

    cfg = AutoConfig.from_pretrained(snap)
    cfg._attn_implementation = attn  # what from_pretrained's attn_implementation= sets
    m = arms.skeleton(cfg, vision=False)
    stream_checkpoint(m, snap, cfg, device, name=snap)
    return m.eval()


class TieOrder:
    """floor-tieorder's one change to a reference tree, and its count of the ties it rests on.

    serving/moe_router.route binds the stable top-k forward (torch.sort(stable=True) in place of
    torch.topk: the same logits, probabilities and renormalization; at an exact tie the lower
    expert id first) onto every router of the tree's family, and nothing else: it is the one
    router step of kernel_route.route_kernels, none of the other eight. A forward hook on each
    router reads its output and changes nothing: from the router logits it recomputes the
    probabilities as the forward does (an fp32 softmax) and counts the rows whose k-th and
    (k+1)-th probabilities are equal (a tie at the top-k boundary) and the rows whose selected
    expert set differs from torch.topk's on the same probabilities."""

    def __init__(self, model):
        from drinkme.serving import moe_router

        self.routers, self.cls = moe_router.route(model)
        self.rows: dict[str, list[int]] = {}
        self._handles = [mod.register_forward_hook(self._hook(name))
                         for name, mod in model.named_modules() if type(mod).__name__ == self.cls]

    def _hook(self, name):
        def hook(mod, args, out):
            logits, _weights, ids = out
            probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
            k = mod.top_k
            top = probs.sort(dim=-1, descending=True, stable=True).values
            tied = top[:, k - 1] == top[:, k]
            theirs = probs.topk(k, dim=-1).indices.sort(-1).values
            differ = (ids.sort(-1).values != theirs).any(-1)
            r = self.rows.setdefault(name, [0, 0, 0])
            r[0] += int(probs.shape[0])
            r[1] += int(tied.sum())
            r[2] += int(differ.sum())
        return hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def stats(self) -> dict:
        """{"routers", "class", "per_layer": {name: {rows, tied, differ}}, "pooled": {rows, tied,
        differ, tied_frac, differ_frac}}."""
        per = {n: {"rows": r[0], "tied": r[1], "differ": r[2]} for n, r in self.rows.items()}
        rows, tied, differ = (sum(r[i] for r in self.rows.values()) for i in range(3))
        return {"routers": self.routers, "class": self.cls, "per_layer": per,
                "pooled": {"rows": rows, "tied": tied, "differ": differ,
                           "tied_frac": tied / rows if rows else None,
                           "differ_frac": differ / rows if rows else None}}


def free():
    """Release a model just deleted before the next one loads. A routed tree holds reference
    cycles (kernel_route binds forwards to its own modules: qsa.install's batched indexer, the
    stable router), so `del` alone leaves those modules to the cyclic collector's schedule: on
    the CPU qwen4_moe toy, 7 of a routed tree's 129 parameters, the routers' gate weights among
    them, stay alive after `del` until gc.collect(). The collect makes each release certain."""
    gc.collect()
    torch.cuda.empty_cache()


def end_ids(cfg) -> set[int]:
    e = cfg.eos_token_id
    return set(e if isinstance(e, list) else [e]) - {None}


@torch.no_grad()
def greedy(model, prompt: list[int], new: int, ends: set[int], device) -> list[int]:
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    logits = model(torch.tensor([prompt], device=device), past_key_values=cache, use_cache=True).logits[0, -1]
    out = []
    for _ in range(new):
        logits = logits.float()
        for e in ends:
            logits[e] = float("-inf")
        t = int(logits.argmax())
        out.append(t)
        logits = model(torch.tensor([[t]], device=device), past_key_values=cache, use_cache=True).logits[0, -1]
    return out


@torch.no_grad()
def forced(model, prompt: list[int], cont: list[int], device, cache) -> torch.Tensor:
    """[len(cont), V] float64 logits: the prompt prefilled, then T = 1 steps."""
    rows = [model(torch.tensor([prompt], device=device), past_key_values=cache, use_cache=True).logits[0, -1]]
    for t in cont[:-1]:
        rows.append(model(torch.tensor([[t]], device=device), past_key_values=cache, use_cache=True).logits[0, -1])
    return torch.stack(rows).double()


def dynamic(model):
    from transformers import DynamicCache

    return DynamicCache(config=model.config)


def live(model, n: int):
    from drinkme.serving.kvcache import LiveStaticCache

    return LiveStaticCache(config=model.config, max_cache_len=n)


def compare(ref: torch.Tensor, got: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lp, lq = torch.log_softmax(ref, -1), torch.log_softmax(got, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return kl, ref.argmax(-1) == got.argmax(-1)


def reference_margins(ref: torch.Tensor, ends) -> tuple[torch.Tensor, torch.Tensor]:
    """([P] the reference's top-1, the token compare() judges against; [P] float64 its top-1
    minus top-2 logit with the end ids masked, as greedy masks them from the pick)."""
    masked = ref.double().clone()
    if ends:
        masked[:, sorted(ends)] = float("-inf")
    v = masked.topk(2, dim=-1).values
    return ref.argmax(-1), v[:, 0] - v[:, 1]


def gaps(ref: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    """[P, 2] float64, the two picks read in both rows (agreement.row_fork's gaps): [:, 0] the
    config's top-1 logit minus its logit at the reference's top-1, [:, 1] the reference's top-1
    logit minus its logit at the config's top-1; both 0 where they agree."""
    ref, got = ref.double(), got.double()
    mine = got.max(-1).values - got.gather(-1, ref.argmax(-1, keepdim=True)).squeeze(-1)
    theirs = ref.max(-1).values - ref.gather(-1, got.argmax(-1, keepdim=True)).squeeze(-1)
    return torch.stack([mine, theirs], -1)


def summary(kls, tops, beyond) -> dict:
    kl, top, far = torch.cat(kls), torch.cat(tops), torch.cat(beyond)

    def part(m):
        if not bool(m.any()):
            return None
        k = kl[m]
        return {"positions": int(m.sum()), "kl_mean": float(k.mean()), "kl_p99": float(k.quantile(0.99)),
                "kl_max": float(k.max()), "top1": float(top[m].double().mean())}

    every = torch.ones_like(far)
    return {"all": part(every), "dense": part(~far), "beyond": part(far)}


def wilson(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """The Wilson score interval of k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, c - h), min(1.0, c + h)


def sign_test(b: int, c: int) -> float:
    """Two-sided exact binomial p of b against c discordant pairs at even odds (McNemar's exact
    test)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


PARTS = ("all", "dense", "beyond")


def part_mask(beyond: torch.Tensor, part: str) -> torch.Tensor:
    return {"all": torch.ones_like(beyond), "dense": ~beyond, "beyond": beyond}[part]


def split(agree: torch.Tensor, margin: torch.Tensor, beyond: torch.Tensor, gap: torch.Tensor) -> dict:
    """Per part: positions, agreements, top-1 with its 95 % Wilson interval, and the
    disagreements split by the reference's top-1 minus top-2 margin there: near_tie (at most
    NEAR_TIE_MARGIN) and above_margin; and above_either, the disagreements agreement.row_fork
    calls above the margin (either of the two gaps, `gap` [P, 2], above it), which also counts
    a pick the reference ranked far below a near-tie of two others."""
    out = {}
    for part in PARTS:
        m = part_mask(beyond, part)
        n = int(m.sum())
        if not n:
            out[part] = None
            continue
        a, miss = agree[m], ~agree[m]
        near = int((miss & (margin[m] <= NEAR_TIE_MARGIN)).sum())
        either = int((miss & (gap[m].max(-1).values > NEAR_TIE_MARGIN)).sum())
        k = int(a.sum())
        lo, hi = wilson(k, n)
        out[part] = {"positions": n, "agree": k, "top1": k / n, "top1_wilson95": [lo, hi],
                     "disagree": n - k, "near_tie": near, "above_margin": n - k - near,
                     "above_either": either}
    return out


def paired(cfg_agree: torch.Tensor, floor_agree: torch.Tensor, beyond: torch.Tensor) -> dict:
    """Per part, the same positions' agreements counted in pairs: both agree, only the floor,
    only the config, neither; and sign_test of the two discordant counts."""
    out = {}
    for part in PARTS:
        m = part_mask(beyond, part)
        if not bool(m.any()):
            out[part] = None
            continue
        a, f = cfg_agree[m], floor_agree[m]
        b, c = int((f & ~a).sum()), int((a & ~f).sum())
        out[part] = {"both": int((a & f).sum()), "only_floor": b, "only_config": c,
                     "neither": int((~a & ~f).sum()), "sign_test_p": sign_test(b, c)}
    return out


def proposed_top1(above: int, floor_above: int, n: int) -> tuple[bool, int]:
    """The PROPOSED top-1 rule: (pass, the count allowed). n is the positions where the
    reference's margin is above NEAR_TIE_MARGIN, the only ones an above-margin disagreement can
    happen at; a config's above-margin disagreements pass when at most floor(n x U), U the 95 %
    Wilson upper bound of the widest floor's rate floor_above / n."""
    allowed = math.floor(n * wilson(floor_above, n)[1] + 1e-9)
    return above <= allowed, allowed


def dump(obj, path: str) -> None:
    """JSON at indent 2, each list of scalars on one line (the per-position arrays)."""
    flat = {}

    def mark(x):
        if isinstance(x, dict):
            return {k: mark(v) for k, v in x.items()}
        if isinstance(x, list):
            if x and all(not isinstance(v, (dict, list)) for v in x):
                key = f"@@{len(flat)}@@"
                flat[key] = json.dumps(x, separators=(",", ":"))
                return key
            return [mark(v) for v in x]
        return x

    text = json.dumps(mark(obj), indent=2)
    for key, s in flat.items():
        text = text.replace(f'"{key}"', s, 1)
    with open(path, "w") as f:
        f.write(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snap", required=True, help="a qwen4_exp checkpoint directory (bf16)")
    ap.add_argument("--pack", help="its drinkme pack, for the compressed config")
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--sets", type=int, default=1,
                    help="how many consecutive cuts of (W/2, 2W, 4W) tokens to take from the corpus "
                    "(default 1, the 2026-12-05 runs' prompts): 3 x SETS prompts, each continued for "
                    "--new tokens, so 3 x SETS x NEW positions, SETS x NEW of them inside the dense "
                    "window while NEW <= W/2 + 1. Qwen4-35B-A3B's tokenizer (W = 2051) makes the "
                    "corpus 146,153 tokens, 10 sets; more is refused by name")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tokenizer", help="the tokenizer.json to cut the prompts with (default: the "
                    "checkpoint's own; Qwen4-35B-A3B keeps its HF one in tokenizer-compat/)")
    ap.add_argument("--out", help="write the results as JSON here")
    ap.add_argument("--no-fp32", action="store_true",
                    help="skip floor B (an fp32 copy of the model: twice its BF16 bytes)")
    ap.add_argument("--reference-loader", choices=("from_pretrained", "stream"), default="from_pretrained",
                    help="how the reference and floors are loaded: transformers' from_pretrained "
                    "(load_reference), or built empty and streamed by drinkme's walker "
                    "(load_reference_streamed: the same model, one model resident at a time, the "
                    "n-gram table mapped where the loader maps it); bf16 only")
    args = ap.parse_args()
    if args.reference_loader == "stream" and not args.no_fp32:
        ap.error("--reference-loader stream loads bf16 only: floor B (fp32) needs from_pretrained; "
                 "pass --no-fp32")
    torch.set_grad_enabled(False)
    from transformers import AutoConfig, PreTrainedTokenizerFast

    from drinkme import arms
    from drinkme.serving import kernel_route
    from drinkme.serving.ngram_layout import checkpoint_placement, pack_placement

    dev = args.device
    tok = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer or os.path.join(args.snap, "tokenizer.json"))

    def sync():
        if torch.device(dev).type != "cpu":
            torch.cuda.synchronize()
    cfg = AutoConfig.from_pretrained(args.snap)
    window = qsa.dense_window(cfg)
    try:
        ps = prompts(tok, window, args.sets)
    except ValueError as e:
        ap.error(str(e))
    corpus_sha = corpus()[1]
    prompt_sha = [ids_sha256(p) for p in ps]
    print(f"[qwen4] dense window {window}; prompts {[len(p) for p in ps]}; {args.new} new tokens each; "
          f"corpus {os.path.relpath(CORPUS, os.path.join(HERE, '..'))} sha256 {corpus_sha}")
    print(f"[qwen4] {args.sets} set(s), {len(ps) * args.new} positions; prompt sha256 "
          f"{' '.join(s[:12] for s in prompt_sha)}")
    # the n-gram table's placement as the loader decides it (ngram_layout.placement): for the
    # checkpoint on every tree streamed from it (the stock arms, and the reference under stream),
    # for the pack's embedded checkpoint on the compressed tree (the checkpoint's when the pack
    # embeds none); from_pretrained's reference always holds its table resident
    chosen = checkpoint_placement(sorted(glob.glob(os.path.join(args.snap, "*.safetensors"))))
    table = chosen.where if chosen is not None else "none"
    why = chosen.why if chosen is not None else "the checkpoint stores no n-gram table"
    packed = (pack_placement(args.pack) or chosen) if args.pack else None
    print(f"[qwen4] reference loader: {args.reference_loader}; n-gram table: {table} on the streamed "
          f"trees ({why}), {table if args.reference_loader == 'stream' else 'device'} on the reference "
          f"and floors" + (f", {packed.where} on the compressed tree ({packed.why})" if packed else ""),
          flush=True)

    def hf(dtype=torch.bfloat16, attn="sdpa"):
        if args.reference_loader == "stream":
            return load_reference_streamed(args.snap, dev, attn)
        return load_reference(args.snap, dev, dtype, attn)

    ref_model = hf()
    ends = end_ids(ref_model.config)
    conts = [greedy(ref_model, p, args.new, ends, dev) for p in ps]
    refs = [forced(ref_model, p, c, dev, dynamic(ref_model)) for p, c in zip(ps, conts)]
    beyond = [torch.tensor([len(p) + i > window for i in range(len(c))]) for p, c in zip(ps, conts)]
    marks = [(t.cpu(), mg.cpu()) for t, mg in (reference_margins(r, ends) for r in refs)]
    results = {}
    # per config, per prompt: KL, agree and gap tensors (the per-position record)
    rows: dict[str, dict[str, list[torch.Tensor]]] = {}

    def keep(name, kls, tops, gs):
        rows[name] = {"kl": kls, "agree": tops, "gap": gs}
        results[name] = summary(kls, tops, beyond)
        print(json.dumps({"config": name, **results[name]}))

    kls, tops, gs = [], [], []
    for p, c, r in zip(ps, conts, refs):
        got = forced(ref_model, p, c, dev, dynamic(ref_model))
        kl, top = compare(r, got)
        kls.append(kl.cpu())
        tops.append(top.cpu())
        gs.append(gaps(r, got).cpu())
    keep("floor-self", kls, tops, gs)
    del ref_model
    free()

    def run(name, model, cache_of):
        kls, tops, gs = [], [], []
        for p, c, r in zip(ps, conts, refs):
            got = forced(model, p, c, dev, cache_of(model, len(p) + len(c)))
            kl, top = compare(r, got)
            kls.append(kl.cpu())
            tops.append(top.cpu())
            gs.append(gaps(r, got).cpu())
        keep(name, kls, tops, gs)

    m = hf(attn="eager")
    run("floor-eager", m, lambda mm, n: dynamic(mm))
    del m
    free()
    m = hf()
    m.set_experts_implementation("eager")
    run("floor-experts", m, lambda mm, n: dynamic(mm))
    del m
    free()
    m = hf()
    ties = TieOrder(m)
    run("floor-tieorder", m, lambda mm, n: dynamic(mm))
    ties.remove()
    router_ties = ties.stats()
    del m, ties
    free()
    tp = router_ties["pooled"]
    if tp["rows"]:
        fr = [(v["tied"] / v["rows"], v["differ"] / v["rows"]) for v in router_ties["per_layer"].values()]
        print(f"[qwen4] floor-tieorder routers: {router_ties['routers']} x {router_ties['class']}, the lower "
              f"expert id first at a tie; of {tp['rows']} router rows {100 * tp['tied_frac']:.1f} % tie at the "
              f"top-k boundary (per layer {100 * min(f[0] for f in fr):.1f} to {100 * max(f[0] for f in fr):.1f} "
              f"%), {100 * tp['differ_frac']:.1f} % select another set than torch.topk (per layer "
              f"{100 * min(f[1] for f in fr):.1f} to {100 * max(f[1] for f in fr):.1f} %)", flush=True)
    else:
        print(f"[qwen4] floor-tieorder: no router in the tree ({router_ties['routers']} routed): the plain "
              "reference again", flush=True)
    if not args.no_fp32:
        m = hf(dtype=torch.float32)
        run("floor-fp32", m, lambda mm, n: dynamic(mm))
        del m
        free()

    stock = arms.load_stock_streaming(args.snap, None, device=dev, snap=args.snap)
    route = kernel_route.route_kernels(stock, dev)
    print(f"[qwen4] stock routes: {kernel_route.describe(route)}")
    run("stock", stock, live)
    qsa.install(stock, "reference")
    run("stock-refqsa", stock, live)

    timing = {}
    longest = max(ps, key=len)
    for route_name in ("reference", "batched"):
        qsa.install(stock, route_name)
        samples = []
        for rep in range(4):
            cache = live(stock, len(longest) + 1)
            sync()
            t0 = time.perf_counter()
            stock(torch.tensor([longest], device=dev), past_key_values=cache, use_cache=True)
            sync()
            if rep:
                samples.append(time.perf_counter() - t0)
        timing[route_name] = {"median_s": statistics.median(samples), "samples_s": samples}
    print(json.dumps({"timing": f"stock tree prefill of {len(longest)} tokens, indexer route only",
                      **timing}))
    del stock
    free()
    plain = {"DRINKME_FUSED_MOE": "0", "DRINKME_STOCK_EXPERTS": "transformers",
             "DRINKME_NARROW_GEMV": "0", "DRINKME_STOCK_GEMV": "linear"}
    saved = {k: os.environ.get(k) for k in plain}
    os.environ.update(plain)
    try:
        stock = arms.load_stock_streaming(args.snap, None, device=dev, snap=args.snap)
        print(f"[qwen4] stock-plain routes: {kernel_route.describe(kernel_route.route_kernels(stock, dev))}")
        run("stock-plain", stock, live)
        del stock
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    free()

    if args.pack:
        from drinkme.serving.engines import build_compressed_model

        comp, *_ = build_compressed_model(args.snap, None, args.pack, device=dev)
        route_c = kernel_route.route_kernels(comp, dev)
        print(f"[qwen4] compressed routes: {kernel_route.describe(route_c)}")
        run("compressed", comp, live)

    # what each position is, and every config's per-position, per-prompt and split numbers
    far = torch.cat(beyond)
    token = torch.cat([t for t, _ in marks])
    margin = torch.cat([mg for _, mg in marks])
    positions = {"prompt": [i for i, c in enumerate(conts) for _ in c],
                 "step": [j for c in conts for j in range(len(c))],
                 "beyond": [int(b) for b in far], "ref_token": [int(t) for t in token],
                 "ref_margin": [float(x) for x in margin]}
    # the positions where the reference had a clear pick: the PROPOSED top-1 rule's trials
    clear = {part: int((part_mask(far, part) & (margin > NEAR_TIE_MARGIN)).sum()) for part in PARTS}
    print(f"[qwen4] reference: {clear['all']} of {len(margin)} positions have a top-1 minus top-2 margin above "
          f"{NEAR_TIE_MARGIN} ({clear['beyond']} of {int(far.sum())} past the window); the rest are near-ties")
    per_position, per_prompt, split_by = {}, {}, {}
    for name, rec in rows.items():
        agree = torch.cat(rec["agree"])
        gap = torch.cat(rec["gap"])
        per_position[name] = {"kl": [float(x) for x in torch.cat(rec["kl"])],
                              "agree": [int(a) for a in agree],
                              "gap": [None if a else float(g) for a, g in zip(agree, gap[:, 0])],
                              "ref_gap": [None if a else float(g) for a, g in zip(agree, gap[:, 1])]}
        per_prompt[name] = [{"positions": len(k), "kl_mean": float(k.mean()), "top1": float(t.double().mean())}
                            for k, t in zip(rec["kl"], rec["agree"])]
        split_by[name] = split(agree, margin, far, gap)
        worst = max(range(len(ps)), key=lambda i: per_prompt[name][i]["kl_mean"])
        print(f"[qwen4] {name} per prompt: kl " + " ".join(f"{q['kl_mean']:.3g}" for q in per_prompt[name])
              + "; top-1 " + " ".join(f"{q['top1']:.3f}" for q in per_prompt[name])
              + f"; worst kl prompt {worst}")
    for name, sp in split_by.items():
        for part in ("all", "beyond"):
            s = sp[part]
            if s is None:
                continue
            lo, hi = s["top1_wilson95"]
            print(f"[qwen4] {name} {part}: top-1 {s['agree']}/{s['positions']} = {s['top1']:.4f} (95 % "
                  f"{lo:.4f} to {hi:.4f}); {s['disagree']} disagreements: {s['near_tie']} near-tie, "
                  f"{s['above_margin']} above the margin {NEAR_TIE_MARGIN} ({s['above_either']} by either "
                  "gap, agreement.row_fork's)")
    floors_all = [f for f in (*FLOORS_A, "floor-tieorder", "floor-fp32") if f in rows]
    pairs = {}
    for name in (n for n in GATED if n in rows):
        a = torch.cat(rows[name]["agree"])
        pairs[name] = {}
        for fl in floors_all:
            pairs[name][fl] = paired(a, torch.cat(rows[fl]["agree"]), far)
            print(f"[qwen4] paired {name} against {fl} (both agree / only the floor / only {name} / neither, "
                  "sign test p): " + "; ".join(
                      f"{part} {q['both']} / {q['only_floor']} / {q['only_config']} / {q['neither']}, "
                      f"p {q['sign_test_p']:.3g}"
                      for part, q in pairs[name][fl].items() if part != "dense" and q is not None))

    def wider(a, b):
        if a is None or b is None:
            return a or b
        return {k: (min(a[k], b[k]) if k == "top1" else max(a[k], b[k])) for k in a}

    floor = {part: wider(wider(results["floor-self"][part], results["floor-eager"][part]),
                         results["floor-experts"][part])
             for part in ("all", "dense", "beyond")}
    results["floor-A"] = floor

    # PROPOSED (not the gate): floor A with floor-tieorder in it for KL; above-margin
    # disagreements against the widest floor's, with its Wilson slack
    floor_t = {part: wider(floor[part], results["floor-tieorder"][part]) for part in PARTS}
    prop_floors = (*FLOORS_A, "floor-tieorder")
    proposed = {"rule": f"mean KL <= max(2 x floor A', 1e-4), floor A' the widest of {', '.join(prop_floors)}; "
                        f"disagreements above the near-tie margin ({NEAR_TIE_MARGIN}, the reference's top-1 "
                        "minus top-2 logit) <= floor(n x U), U the 95 % Wilson upper bound of the widest "
                        "floor's above-margin rate over the n positions whose reference margin is above the "
                        "near-tie margin; on all positions and beyond",
                "floor": floor_t, "configs": {}}
    prop_ok = True
    for name in (n for n in GATED if n in results):
        proposed["configs"][name] = {}
        for part in ("all", "beyond"):
            got, fl = results[name][part], floor_t[part]
            if got is None:
                continue
            kl_ok = got["kl_mean"] <= max(2 * fl["kl_mean"], 1e-4)
            widest = max(prop_floors, key=lambda f: split_by[f][part]["above_margin"])
            fa = split_by[widest][part]["above_margin"]
            above = split_by[name][part]["above_margin"]
            n = clear[part]
            top_ok, allowed = proposed_top1(above, fa, n)
            prop_ok &= kl_ok and top_ok
            proposed["configs"][name][part] = {"kl_mean": got["kl_mean"], "floor_kl_mean": fl["kl_mean"],
                                               "kl_ok": kl_ok, "above_margin": above, "clear_positions": n,
                                               "widest_floor": widest, "floor_above_margin": fa,
                                               "allowed": allowed, "slack": allowed - fa, "top1_ok": top_ok}
            print(f"[qwen4] proposed {name} {part}: kl {got['kl_mean']:.3g} (floor A+tieorder "
                  f"{fl['kl_mean']:.3g}) above-margin disagreements {above} of {n} clear positions (widest "
                  f"floor {widest} {fa}, allowed {allowed}: slack {allowed - fa}) "
                  f"{'ok' if kl_ok and top_ok else 'OUTSIDE'}")
    proposed["pass"] = prop_ok

    ok = True
    for name in GATED:
        if name not in results:
            continue
        for part in ("all", "beyond"):
            got, fl = results[name][part], floor[part]
            if got is None:
                continue
            kl_ok = got["kl_mean"] <= max(2 * fl["kl_mean"], 1e-4)
            top_ok = got["top1"] >= fl["top1"] - 0.01
            ok &= kl_ok and top_ok
            fb = results.get("floor-fp32", {}).get(part)
            print(f"[qwen4] {name} {part}: kl {got['kl_mean']:.3g} (floor A {fl['kl_mean']:.3g}, "
                  f"B {fb['kl_mean'] if fb else float('nan'):.3g}) top-1 {got['top1']:.4f} "
                  f"(floor A {fl['top1']:.4f}) {'ok' if kl_ok and top_ok else 'OUTSIDE'}")
    if args.out:
        dump({"snap": args.snap, "pack": args.pack, "reference_loader": args.reference_loader,
              "ngram_table": table, "ngram_table_why": why, "window": window,
              "prompts": [len(p) for p in ps], "new": args.new, "results": results,
              "timing": timing, "verdict": "PASS" if ok else "FAIL",
              "corpus": {"path": "bench/qwen4_agreement_corpus.txt", "sha256": corpus_sha},
              "sets": args.sets, "prompt_sha256": prompt_sha, "near_tie_margin": NEAR_TIE_MARGIN,
              "clear_positions": clear,
              "router_ties": router_ties, "agreement": split_by, "per_prompt": per_prompt,
              "paired": pairs, "proposed": proposed,
              "positions": positions, "per_position": per_position}, args.out)
    print(f"PROPOSED (not the gate): {'PASS' if prop_ok else 'FAIL'} (KL against floor A with "
          f"floor-tieorder; top-1 on disagreements above the near-tie margin {NEAR_TIE_MARGIN} against the "
          "widest floor's, with its 95 % Wilson slack)")
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
