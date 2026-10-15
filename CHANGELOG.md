# Changelog

Notable changes to drinkme, newest first. Versions follow
[docs/versioning.md](docs/versioning.md): the major version is the pack format,
so packs and measurement records are comparable across every minor and patch
release of one major version.

## Unreleased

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
