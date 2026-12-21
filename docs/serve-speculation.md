# Speculative decoding

The torch runtime proposes several tokens, then verifies them with the main
model in a batched forward. It can use a checkpoint's multi-token-prediction
(MTP) head or n-gram lookup in the current context. Both use
[`serving/speculative.py`](../src/drinkme/serving/speculative.py).
The mlx runtime speculates the same way, with two drafts per cycle by default ([Metal](metal.md#limitations)).

## Configuration

```sh
drinkme serve --model Qwen3-8B --spec ngram
```

`--spec` overrides `DRINKME_SPEC`.

| Mode | With an MTP head | Without a head |
|---|---|---|
| `auto` (default) | MTP | N-gram |
| `off` | Serial decode | Serial decode |
| `mtp` | MTP | Serial decode |
| `ngram` | N-gram; head is not loaded | N-gram |
| `ngram+mtp` | Lookup first; MTP on lookup misses | N-gram |

A tree with Mamba2 mixers (Nemotron 3.5) decodes serially in every mode
(`mtp.no_rewind`). The Qwen3.5 MoE's `auto` loads its head on gfx1151 only
(`mtp.FAMILY_TARGETS`) and uses n-gram lookup elsewhere
([below](#the-qwen35-moe)). The Qwen4 preview carries its MTP head raw and
does not serve it; n-gram lookup runs on it. On an A100 a speculating
`qwen3_moe` request decodes eager (its verify widths are not graphed), and
the Qwen3.5 MoE's head is opt-in there (`--spec mtp`) and was not gated on
CUDA.

The Qwen3.8-27B head has about 0.4B parameters (the Qwen3.5 MoE's, one MoE
layer, [below](#the-qwen35-moe)). Its default reduced pack uses
approximately 0.6 GiB; `DRINKME_MTP_DIET=0` loads the raw approximately 0.75 GiB
head. It runs a small forward per draft token. N-gram lookup needs no model
weights, but its index consumes host memory.

`--spec off` (`DRINKME_SPEC=off`) is the only off switch, for both
proposers. `DRINKME_MTP_DEPTH=k` pins the MTP draft depth (at most 7: a
larger `k` is held to 7, with a warning), and loads the head where `auto`
would not (past the fit check's skip; the Qwen3.5 MoE off gfx1151). It is
not an off switch.
The `DRINKME_MTP_*` variables apply to the MTP head only; the audit, which
covers both proposers, is `DRINKME_SPEC_AUDIT`.

| N-gram variable | Default | Purpose |
|---|---|---|
| `DRINKME_NGRAM_TOKENS` | 5 | Maximum proposed tokens |
| `DRINKME_NGRAM_MAX` | 4 | Maximum match length |
| `DRINKME_NGRAM_MIN` | 3 | Minimum match length |

## Verification and numerical behavior

A cycle verifies k proposals using a k+1-position main-model forward.
At positive temperature, rejection sampling preserves the target distribution.
For a lookup proposal, q is a point mass: accept draft d with probability p[d],
otherwise sample from p with d removed. Histogram tests in
`tests/test_serving_ngram.py` check the emitted distribution against the serial
sampler across seeded draws.

At temperature zero, a draft is accepted when it matches the corresponding
main-model argmax. Batched and single-token forwards can accumulate sums in
different orders, so near-ties may produce different transcripts.
`tests/spec_agree.py` checks argmax agreement where the reference's top-two
margin is outside that near-tie region. N-gram mode leaves prefill unchanged.

### Sliding-window cache rewind

After a rejected draft, the engine must restore every cache state affected by
verification. Gemma-4 sliding-attention layers have two counters, and a full
ring buffer can discard old rows while writing drafts. Rewind restores both
counters and saves/restores the rows that a cycle may shift out.

`serving/mtp.py` describes the implementation;
`tests/test_serving_gemma_spec.py` covers the ring regimes.
`bench/ngram_agreement_gate.py` compares live-server greedy output with
speculation off and on. Without logits on the wire, transcript agreement is
informational rather than a correctness verdict on a divergent near-tie.

## Performance

A lookup miss performs one normal decode forward plus a dictionary lookup.
A match widens the verification batch, which costs time even if the drafts
are rejected. For M≤8, the compressed multi-column kernel reads each weight
once for the batch.

The minimum match length controls weak proposals. A Qwen3-8B tokenizer probe
measured proposals per emitted token:

| `prompt_lookup_min` | uniform random ids | prose (a README) | agent transcript | code re-edit |
| --- | --- | --- | --- | --- |
| 1 (vLLM's default) | 0.054 | 3.244 | 4.886 | 4.907 |
| 2 | 0.000 | 1.152 | 4.768 | 4.756 |
| 3 (drinkme's default) | 0.000 | 0.457 | 4.683 | 4.562 |
| 4 | 0.000 | 0.241 | 4.620 | 4.411 |


In maintainer timing on Strix Halo (Qwen3-8B), a minimum of three kept chat
roughly neutral and helped agent-style workloads, while a minimum of one lost
about 15% on chat. On Qwen3.8-27B, MTP beat lookup on every workload tested,
which is why `auto` prefers the head. `ngram+mtp` remains an explicit
experiment.

<a id="the-cycles-cost-measured"></a>

## Draft and verification timing

`bench/mtp_cycle_floor.py` times draft and verification steps in the engine's
own loop. It can replace compressed kernels with no-op stubs to estimate host
overhead. The draft-cost coefficient `c` is the time for one draft step divided
by the time for one main-model step. In Leviathan's wall-time factor,
`(1−α^{γ+1}) / ((1−α)(γc+1))`, α is acceptance probability and γ is draft depth.

In maintainer runs (a sip pack of a Qwen3.8-27B fine-tune with its shapes, Strix Halo, depth 4, the chat
prompt), a draft step cost about 0.06 of a trunk step, most of the draft
chain's time going to reading the full-vocabulary `lm_head` four times, and
the M=5 verification cost 1.13× an M=1 step: 207 ms against 183 ms. It
cost 1.26× (244 ms against 193 ms) before gfx1151 took the lean sip decoder
and the multi-column kernel's scalar accumulators
([launch schedule](pack-format.md#the-launch-schedule)); the BF16
checkpoint's verification costs about 1.06×, because `F.linear` reads the
weights once at any M up to 8 and does no decoding.

<a id="reduced-draft-vocabulary"></a>

### Reduced draft vocabulary

`DRINKME_MTP_DRAFT_VOCAB` (an [instrument setting](../bench/README.md#instrument-only-settings))
has each draft step pick its argmax over a subset of the vocabulary: `<K>`
for the K lowest token ids plus the config's special ids, or a JSON file of
ids. Verification still runs the full `lm_head` over every row, so the
subset can cost acceptance but does not change which tokens are emitted. On
a radix-packed head on a GPU the draft reads only the subset's rows, in
place (`radix_ops.gemv_rows`, bitwise the full GEMV's rows:
`bench/radix_subset_bitpin.py`); an uncompressed head gathers the rows into
a copy; a raw-fallback head and the CPU route keep the full vocabulary and
say so on stderr.

Qwen3.8's vocabulary (248,320 rows) holds its Latin-script and code tokens
below id 95,700 and CJK and other scripts above it. On a sip pack of a
Qwen3.8-27B fine-tune with that vocabulary (`bench/ngram_gpu_ab.py` with arms `mtp-dv=<K>`, the bench's three prompts,
three reps of 256 tokens on one engine build):

| prompt | full head, tok/s | K = 96000 | K = 32768 | accepted/drafted: full · 96000 · 32768 |
|---|---|---|---|---|
| agent transcript | 10.51 | 11.33 | 11.49 | 165/353 · 165/353 · 163/363 |
| chat | 12.55 | 13.56 | 11.78 | 177/306 · 177/306 · 162/369 |
| code | 14.86 | 15.82 | 14.25 | 189/262 · 189/262 · 179/302 |

At K = 96000 acceptance was the full head's on all three prompts (the same
accepted and drafted counts in the same number of cycles), and so was the
text, at 6.5–8.0% more tokens per second: the draft chain went from
44 to 25 ms per cycle and `c` from 0.061 to 0.035. At K = 32768 acceptance
fell and two of the three prompts got slower. Text in the scripts above id
95,700 was not measured; at K = 96000 a draft cannot propose those tokens.

<a id="the-qwen35-moe"></a>

## The Qwen3.5 MoE

Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B carry an MTP head whose one decoder
layer is the family's MoE layer: full attention, a 256-expert router, the
experts and a shared expert. drinkme builds it from transformers'
`Qwen3_5MoeDecoderLayer` and serves its experts as [expert
records](pack-format.md#the-mtp-head-sub-pack) in the pack's `mtp/` sub-pack,
through the trunk's MoE routes. It shares the trunk's embedding and
compressed `lm_head`. Resident, the packed head is about 1.2 GB; raw it is
1.69 GB.

A verify on this trunk costs more per row than on the dense 27B, because
each row routes to its own experts: on Ornith at a short context, before the
fused verify pieces ([the speculative verify](serve-kernels.md#the-speculative-verify)),
a 2-row verify took 37.0 ms and a 5-row one 57.7 against 23.8 for one token;
with them, 30.1 and 43.5 for 2 and 4 rows (5 rows and more take the
[grouped experts route](serve-kernels.md#moe-experts) where it is on, gfx1151
for this family, and the per-pair route elsewhere). At a 4,640-token context
the 2-row verify went from 62.2 to 30.1 ms, most of it the attention.

So the auto depth for this family is 1 (`mtp.FAMILY_DEPTH`), where the dense
families keep 4, and `auto` loads the head only on gfx1151
(`mtp.FAMILY_TARGETS`), where the fused verify pieces run and it was
measured to win; on another accelerator `auto` keeps n-gram lookup, as before
the head was served, and `--spec mtp` or `DRINKME_MTP_DEPTH=k` loads it.

Decode tok/s as served (`bench/ngram_gpu_ab.py`: the packed head, 256
tokens, three reps after a warm-up, median; greedy, and sampled at each
checkpoint's `generation_config.json`, temperature 1.0, top_p 0.95, top_k
20, which `drinkme serve` applies):

| Model, prompt | off | `auto` (depth 1) | depth 2 | n-gram | off, sampled | `auto`, sampled | n-gram, sampled |
|---|---|---|---|---|---|---|---|
| Ornith, chat | 41.53 | 53.30 (1.28×) | 52.20 (1.26×) | 40.60 (0.98×) | 40.63 | 49.51 (1.22×) | 39.23 (0.97×) |
| Ornith, code | 41.75 | 53.16 (1.27×) | 54.77 (1.31×) | 41.42 (0.99×) | 40.77 | 52.06 (1.28×) | 40.44 (0.99×) |
| Ornith, agent transcript | 41.59 | 50.14 (1.21×) | 47.60 (1.15×) | 39.42 (0.95×) | 40.44 | 48.07 (1.19×) | 35.75 (0.88×) |
| Qwen3.6, chat | 41.56 | 54.27 (1.31×) | 54.04 (1.30×) | 40.96 (0.99×) | 40.54 | 51.78 (1.28×) | 39.90 (0.98×) |
| Qwen3.6, code | 41.62 | 54.59 (1.31×) | 58.28 (1.40×) | 40.37 (0.97×) | 40.88 | 54.25 (1.33×) | 41.30 (1.01×) |
| Qwen3.6, agent transcript | 41.48 | 50.80 (1.23×) | 50.83 (1.23×) | 40.53 (0.98×) | 40.55 | 49.77 (1.23×) | 41.03 (1.01×) |

N-gram lookup was this family's `auto` before the head was served. A sweep of
the depth on the raw head (two reps; sampled ratios against a sampled run
with speculation off):

| Model | depth 1 | depth 2 | depth 3 | depth 4 | depth 1, sampled | depth 2, sampled | depth 3, sampled |
|---|---|---|---|---|---|---|---|
| Ornith, chat / code / agent | 1.27 / 1.29 / 1.21× | 1.25 / 1.28 / 1.14× | 1.22 / 1.27 / 1.05× | 0.97 / 1.15 / 0.88× | 1.22 / 1.28 / 1.17× | 1.15 / 1.25 / 1.03× | 1.07 / 1.19 / 1.01× |
| Qwen3.6, chat / code / agent | 1.30 / 1.32 / 1.23× | 1.29 / 1.39 / 1.21× | 1.24 / 1.43 / 1.13× | 1.03 / 1.30 / 1.08× | 1.25 / 1.31 / 1.22× | 1.28 / 1.35 / 1.21× | 1.17 / 1.53 / 1.08× |

(Qwen3.6's chat ratios in that sweep are against its second speculation-off
rep, 41.8 tok/s: the first ran at 31.7.) Depth 1 held at least 1.17× in every
cell; depth 2 gains a few percent on Qwen3.6, whose head stays accurate
deeper, and loses up to 0.14× on Ornith's agent transcript. Acceptance by
draft position (greedy, depth 4): Ornith 0.82, 0.56, 0.28, 0.18 on chat,
0.86, 0.66, 0.48, 0.32 on code, 0.77, 0.46, 0.22, 0.13 on the agent
transcript; Qwen3.6 0.82, 0.58, 0.36, 0.25, then 0.90, 0.76, 0.61, 0.52, then
0.80, 0.65, 0.45, 0.29.

llama.cpp (build 2857e5114, ROCm, the BF16 GGUFs, `--spec-type draft-mtp`)
runs the same heads: through its server on the same three prompts, greedy,
its best draft length was also 1, at 33.7, 34.8 and 31.8 tok/s on Ornith
(25.5–25.7 without speculation) and 35.2, 35.6 and 32.9 on Qwen3.6
(26.2–26.3), its first drafts accepted 75–91% of the time; at length 2 it
was slower on every prompt but Qwen3.6's code. drinkme's `auto` above is
1.53–1.58× that.

A reduced draft vocabulary of 96,000 ids ([above](#reduced-draft-vocabulary))
added 4 to 10% at depths 1 and 2 on both models (Ornith depth 1: 55.48, 56.59
and 52.08 tok/s; Qwen3.6 depth 2: 58.42, 62.66 and 54.48). It cannot propose
a token above id 96,000, the vocabulary's CJK and other scripts, and stays an
instrument setting, as on the 27B.

## Adaptive bail and re-arm

MTP draft forwards cost time even when their tokens are rejected. To avoid
sustained overhead, the engine tracks acceptance over the last
`DRINKME_MTP_BAIL_WINDOW` drafted positions (default 64). If acceptance over a
full window falls below `DRINKME_MTP_BAIL_FLOOR` (default 0.08), it switches
the request to serial decoding and logs the rate, window, and threshold.
Break-even acceptance on this denominator is about 5–7% for a four-draft cycle.

Both settings are read once per engine, at its first generation. Unparseable values, a window
below 1, or a floor outside 0..1 produce a stderr warning and use the default.
`DRINKME_MTP_BAIL_FLOOR=0` disables the switch to serial decoding.

The denominator includes every **drafted position**. If a cycle drafts four
tokens and rejects the first, all four count as rejected, including the three
positions verification never reached. A request reporting about 70% acceptance
among decided positions can therefore show about 47% in the rolling window.
A low-acceptance region, such as code within prose, can trigger the switch.
Longer windows average over more positions; lower thresholds allow acceptance
to approach break-even before switching.

`bench/bail_sweep.sh` serves each configuration in turn, and
`bench/bail_sweep_table.py` formats the results. A maintainer sweep on a
Qwen3.8-27B sip pack compared a 32/0.15 window/floor with the 64/0.08
defaults. The former triggered in most ordinary sampled free-text runs; the
latter triggered in none of 40 runs across two prompts. Neither prompt produced sustained low acceptance, so this sweep did not test
that case.

After `DRINKME_MTP_REARM` serial tokens (default 64), the engine clears the
window and tries drafting again. If acceptance falls below the threshold
again, the next serial interval doubles: 64, 128, 256, then a cap of 512.
This limits the cost of retrying on consistently poor drafts while allowing
speculation to resume after a temporary low-acceptance region. If acceptance
stays above the threshold for two windows of drafted positions (128 at the
default size), the interval resets. `DRINKME_MTP_REARM=0` keeps the rest of
the request in serial mode.

Serial intervals use the normal one-token step and retain its hidden state.
On resuming, the engine rebuilds the head's attention history in one batched
pass, without an extra trunk forward. Switching modes only controls whether
to draft; rejection sampling, audit counters, and greedy comparison are
unchanged. Audit counters accumulate across the whole request. The n-gram
proposer does not use this mechanism because a lookup miss already performs
a normal decode step.

The log carries one line per trip (`adaptive bail at +41: … serial for the
next 64 tokens`, the number being the generated position) and per re-arm
(`re-armed at +105 after 64 serial tokens`), and the per-request summary ends
with `bailed to serial N× (last at R% rolling), re-armed M×`. `/metrics`
counts both as `drinkme_mtp_bail_trips_total` and
`drinkme_mtp_rearms_total`.

## Counters and index

The log reports emitted tokens, cycles, accepted/proposed drafts, and lookup
match rate. `/metrics` exposes lifetime totals as
`drinkme_spec_proposed_tokens_total` and `drinkme_spec_accepted_tokens_total`,
which count both proposers. `drinkme_mtp_bail_trips_total` and
`drinkme_mtp_rearms_total` are MTP-only.

[`serving/ngram.py`](../src/drinkme/serving/ngram.py) maintains one dictionary
per match length, mapping each n-gram to its latest position. Each context
position is inserted once, giving amortized constant work per token. Measurements
found 1–2 µs/token and about 518 bytes of host memory per context token at
minimum length one (roughly 130 MiB at 262k context). A minimum of four used
about 33 MiB; the default of three lies between them.
