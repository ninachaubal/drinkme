# Changelog

Notable changes to drinkme, newest first. Versions follow
[docs/versioning.md](docs/versioning.md): the major version is the pack format,
so packs and measurement records are comparable across every minor and patch
release of one major version.

## Unreleased

## 1.2.0 — 2026-10-19

A minor release ([versioning](docs/versioning.md)): the pack format is still
1, so packs from any 1.x release load unchanged and measurement records stay
comparable. On Apple silicon the mlx runtime serves the Qwen3.5 and Qwen3.8
text models and decodes speculatively. Compressed decode is faster on NVIDIA
cards for models whose rows are not whole 1024-weight blocks (gemma-4-31B,
Qwen3-4B), on ROCm for sip packs, and in the speculative verify on gfx1151
(Strix Halo). `drinkme serve --suffix-cache` lets an agent that edits its
context reuse the prefill after the edit.

### Added

- The Qwen3.5 / Qwen3.8 text models run on the mlx runtime (Apple silicon;
  images are refused), with their GatedDeltaNet layers on mlx-lm's Metal
  gated-delta kernel. On an M6, Qwen3.5-9B `sip` prefilled 1,024 tokens at
  904–912 tok/s and 4,096 at 1,014–1,019, with an MLX peak of 15.10 GiB for
  the 4,096-token prompt, and decoded at 13.4 tok/s
  ([the hybrid family on Metal](docs/metal.md#the-hybrid-family-on-metal)).
  The serve picker offers the 27B on Macs from a 44 GiB budget, unmeasured
  there.
- Speculative decoding on the mlx runtime: MTP for checkpoints with an MTP
  head, n-gram otherwise, on by default (`auto`), at MTP depth 2; `--spec
  off` keeps the serial loop. The verify step runs a multi-column radix GEMV
  on Metal (2 to 8 rows, each column bitwise the M=1 kernel's). On an M6, a
  compressed Qwen3.5-9B decoded at 18.9, 21.3 and 21.4 tok/s on the bench's
  agent, chat and code prompts against 12.9 serial (1.46–1.65×). Dense Qwen3
  now speculates with n-gram lookup by default (Qwen3-8B: −1% to +19%), so
  greedy text can part from speculation-off at a near-tie.
- `drinkme serve --suffix-cache` (or `DRINKME_SUFFIX_CACHE=1`), off by default:
  when a prompt parts from a prefix slot holding the same conversation, the
  keys and values of what survives after the edit are moved to their new
  positions instead of prefilled again (Shao et al., arXiv 2609.37725, §4.3).
  A speed/agreement trade-off for agents that edit their context: on eleven
  synthetic mid-context edits the first token came 3.0x sooner on Qwen3.8-27B
  and 4.1x on Qwen3.5-9B, and answers were right as often as on a full
  re-prefill (10 of 11), with the wording sometimes changed
  ([suffix cache reuse](docs/serve.md#suffix-cache-reuse)). A slot is used
  only for its own conversation: `prompt_cache_key` or the Anthropic
  `metadata.user_id` when the client sends one, else the same first user
  message. On hybrid models the edit is written into the linear-attention
  state (`DRINKME_SUFFIX_CACHE_LINEAR=carry`); the paper's rule, `snapshot`,
  answered questions about edited values with the old value. Benchmark
  records never use it.
- `DRINKME_MTP_DRAFT_VOCAB` works on a radix-packed `lm_head` on a GPU: the
  draft reads only the subset's rows of the packed head
  (`radix_ops.gemv_rows`, bitwise the full head's rows). On that pack,
  `=96000` (Qwen3.8's Latin-script and code tokens) kept the full head's
  acceptance and added 6.5–8.0% MTP tok/s; it is still an instrument setting,
  off by default ([reduced draft vocabulary](docs/serve-speculation.md#reduced-draft-vocabulary)).
- Bench: `radix_subset_bitpin.py` (the row-subset gate),
  `verify_rows_linear.py --kernel-arms` and `--subset`, `mtp-dv=<K>` arms
  and fork margins in `ngram_gpu_ab.py`, `:scalar` multi-column configs in
  `parity_rotation.py`, and a checkpoint directory for `radix_lean_gate.py
  --model`.

### Changed

- On CUDA builds the lean decoders also serve ragged rows whose width is a
  multiple of 8: gemma-4-31B's 5376-wide projections (66% of its text
  weights), every row of Qwen3-4B, Muse-Glimmer-30B's 6656- and 19968-wide
  rows and Qwen2.5-72B's down_proj. On an H100 their GEMVs were bitwise the
  scheduled decoder's on all 600 tensors of a gemma-4-31B-it sip pack, and
  that pack went from 12.10 to 17.24 compressed tok/s; on an L4, Qwen3-4B sip
  went from 21.3 to 30.0 tok/s. ROCm builds keep the scheduled decoder on
  ragged rows; `DRINKME_RADIX_DECODER=lean` reaches the aligned ones on either
  build, for A/B runs.
- ROCm builds decode sip tensors with whole 1024-weight rows through the lean
  sip decoder, as CUDA builds already did: the same bits from fewer
  instructions per weight. On the Strix Halo, serial decode on a sip pack of
  a Qwen3.8-27B fine-tune (its shapes and vocabulary) went from 4.96–5.09 to
  5.19–5.38 tok/s with the same greedy text.
- On gfx1151 the sip profile's multi-column kernel (the speculative verify's
  2 to 8 rows) runs the whole row in one program at one warp with scalar
  accumulators. A depth-4 MTP verify on that pack's Linears went from 1.21× to
  1.08× an M=1 step's, and MTP decode from 9.18–13.00 to 10.51–14.86 tok/s
  over the bench's three prompts. A multi-column column is within the
  float64-oracle bound of the M=1 kernel's result but no longer bitwise it.
  [Launch schedule](docs/pack-format.md#the-launch-schedule).
- transformers 5.19.0 (`>=5.19.0,<5.20`, which imports the `qwen4_exp`
  preview architecture), huggingface-hub 1.33.0 (`>=1.31,<2`) and tokenizers
  0.23.3. Default-rope logits are unchanged. At rounding level:
  `--rope-scaling yarn` tables are built on the CPU, as transformers'
  `from_pretrained` builds them; Muse-Glimmer's image position embeddings
  differ by up to one bf16 step; and the torch reference DeltaNet recurrence
  (`DRINKME_DELTANET_KERNEL=torch`, and the CPU) normalizes in fp32. Prefix
  slots persisted under 5.15 are recomputed once.
- Torch benchmark records carry the host CPU's identity (`raw.host_cpu`)
  and, on NVIDIA, nvidia-smi's clocks, power, temperature, P-state,
  clock-event reasons and ECC mode before and after each arm's timing
  (`raw.gpu_state`); the summary prints both. An eager decode step on an HBM
  card is bound by host-side launches, so the host CPU sets the eager arms'
  speed; CUDA graphs remove most of that spread.
- [docs/testing.md](docs/testing.md#the-gpu-lane) describes the GPU lane: the
  same test suite with the accelerator visible, which a release runs beside
  the CPU suite. `DRINKME_TEST_LANE=cpu|gpu` makes a run refuse to start on
  the other lane, and every run's last lines name its lane.

### Fixed

- On a Mac, the fit check counts the file cache macOS keeps in its active
  queue as available (`vm_stat`'s file-backed pages beyond the inactive and
  speculative counts). A model whose own files had been read a few times was
  refused against its own cache: on an M4, the counters recorded when a 4B
  bench was refused at 10.9 GiB now read 14.62 GiB. The serve picker reads
  the same number.
- `drinkme serve` on a qwen3_5 checkpoint without an MTP head: after a
  level-2 sleep and wake, n-gram speculation failed the first request whose
  draft was rejected (`no captured DeltaNet state`, a 500). A wake now
  re-reads the speculation plan for the reloaded model.
- `bench/sleep_wake_verify.py` refused on any model that loads an MTP head
  (`no prefill row captured`): the head's prefill skips the wrapper its logits
  tap reads. It now turns speculation off for the run, as
  `bench/prefix_slots_verify.py` does; the head never reaches the logits it
  compares.

## 1.1.2 — 2026-10-14

### Added

- [docs/rocm.md](docs/rocm.md#unified-memory-on-strix-halo) explains how much
  memory a Strix Halo machine exposes to the GPU: a stock kernel gives about
  half of RAM, and `ttm.pages_limit` and `ttm.page_pool_size` raise it. The
  docs no longer imply every Strix Halo has 124 GiB.
- `drinkme bench --detect-only` and `bench` print a note when an AMD unified
  part's GTT is under 75% of RAM.
- [docs/metal.md](docs/metal.md) covers running drinkme on Apple silicon:
  decode results on an M4 and an M6 (Qwen3-1.7B and 4B on both, Qwen3-8B on
  the M6), what was checked over HTTP, the mlx runtime's limitations, and
  known traps (where a copied pack must go, file cache and the fit check, a
  Mac that sleeps).

### Changed

- The mlx runtime is no longer described as a work in progress. On it,
  `drinkme serve` prints a one-line note in place of the warning: no prefix
  cache, so every request prefills its whole prompt, and no speculative
  decoding. The note prints when the runtime resolves to mlx, so a Mac
  serving `--runtime torch` does not print it.
- Docs: `drinkme publish` sends Metal records like any other (docs/cli.md
  said it refused them), and on the mlx runtime `--spec` and
  `--sleep-on-idle` are accepted and have no effect (docs/cli.md said they
  were refused).

## 1.1.1 — 2026-10-06

### Changed

- Docs and docstrings: bit-exactness is described as a property of packs.
  Serving features (speculative decoding, prefix reuse, CUDA graphs) are
  described by what they do, with output that agrees up to near-ties.
- Bench gates report where two runs' output parts, with the logit margin
  there when they have logits, and no longer fail on a near-tie difference
  (`NEAR_TIE_MARGIN` in `bench/agreement.py`). They still fail on crashes,
  bookkeeping errors, malformed output, and a part above that margin.
- `DRINKME_MTP_DEPTH` past the fused verify window now warns about the cost
  on a pack (a transient BF16 copy of each weight per verify pass) rather
  than about near-tie differences.

## 1.1.0 — 2026-10-04

### Added

- Video input: `drinkme serve` accepts `video_url` parts (vLLM's shape) on
  Chat Completions for models whose processor reads video, today the Qwen3.5
  architecture (Qwen3.8-27B, MiMo-V2.6-Distill-Qwen-9B). MP4 and WebM are
  decoded with PyAV, sampled and resized as transformers' Qwen3-VL video
  processor does (checked against it), with a timestamp for every pair of
  frames. Install the `video` extra (`drinkme[video]`); without it a video
  request is refused with that instruction. See
  [video input](docs/serve.md#video-input).
- Context checkpoints at the end of each image or video
  (`DRINKME_MEDIA_CHECKPOINTS`, default 2), so a new question about media
  already in the conversation reuses the prefill through it.
- A vision tower output cache (`--tower-cache-gib`, default 0.5): an image or
  video sent again skips the tower, in any conversation.

## 1.0.1 — 2026-10-04

### Added

- Apple silicon: `drinkme bench` on the MLX lane records `stock_decode_read_gb`
  and `compressed_decode_read_gb`, the bytes one decode step reads, as the
  CUDA and ROCm lanes already did.

### Changed

- Results site: the aggregator checks a record that carries no decode-read
  figure against the arm's resident weight size instead, which is the stricter
  bound, so earlier Apple silicon records stay on the chart.
- Apple M4 figures in the docs now come from re-measured records
  (Qwen3-1.7B 1.21×, Qwen3-4B 1.25× MLX-LM's BF16 decode speed).
- The measurement lexicon is documented as published, as a
  `com.atproto.lexicon.schema` record named by `_lexicon.drinkme.petrichor.wtf`.
- The results site links the GitHub mirror beside Tangled.

## 1.0.0 — 2026-10-01

First public release.

- Lossless BF16 weight compression with two profiles, `sip` (the default) and
  `gulp`, in pack format 1. Every packed tensor is checked bit for bit against
  the source checkpoint.
- `drinkme serve`: OpenAI Chat Completions, Responses and Anthropic Messages
  APIs, image input on models with a vision tower, tool calling, a prefix
  cache with slots persisted to disk, speculative decoding and sleep/wake.
- Runs on AMD (ROCm) and NVIDIA (CUDA) GPUs; Apple silicon support is in
  progress.
- Published packs on Hugging Face, fetched automatically by `serve`.
- `drinkme bench` and `drinkme publish`: measurements published as
  `wtf.petrichor.drinkme.measurement` records to your own atproto account,
  charted on the [results site](https://drinkme.petrichor.wtf).
