# Apple silicon: MLX and Metal

drinkme serves and benches on Apple silicon through MLX. It reads the same
packs as CUDA and ROCm, and its own Metal kernels decode the BF16 codec.
The mlx runtime serves dense Qwen3 text models and the Qwen3.5 / Qwen3.8
text models, with speculative decoding on both. It is tested on two machines, both on MLX 0.32.2:

- an Apple M4 with 24 GB, macOS 15.7.7;
- a Mac mini with an Apple M6 (12-core GPU) and 32 GB, macOS 27.0.1.

The first half of this page is for running drinkme on a Mac. The second half,
from [Engine and loading](#engine-and-loading), is for developers testing or
extending the MLX runtime and its Metal kernels.

## Results

Decode speed in tokens per second, from the published `sip` records on the
[results site](https://drinkme.petrichor.wtf). Weights are each arm's
resident weights in GB, MLX-LM's BF16 then drinkme's pack:

| Machine | Model | MLX-LM BF16 | drinkme | Ratio | Weights, GB |
|---|---|---:|---:|---:|---|
| M4, 24 GB | Qwen3-1.7B | 28.32 | 34.24 | 1.21× | 3.44 → 2.61 |
| M4, 24 GB | Qwen3-4B | 12.42 | 15.53 | 1.25× | 8.05 → 5.92 |
| M6, 32 GB | Qwen3-1.7B | 43.63 | 55.03 | 1.26× | 3.44 → 2.61 |
| M6, 32 GB | Qwen3-4B | 18.65 | 24.03 | 1.29× | 8.05 → 5.92 |
| M6, 32 GB | Qwen3-8B | 10.10 | 13.82 | 1.37× | 16.38 → 12.01 |

Every record passed the bit-exact gate before it was written. On the M6 the
drift bands were 0.1% to 0.3%, and the min-of-n ratios 1.264×, 1.289× and
1.368×. Metal records publish like any other ([local records](bench.md#local-records)).

Prefill is slower than MLX-LM's: at M > 1 each packed Linear is decoded to a
BF16 transient before `mx.matmul` ([limitations](#limitations)). On the M6,
drinkme prefilled at 73% to 76% of MLX-LM's rate: Qwen3-8B at 893 against
1,228 tok/s, a time to first token of 0.57 s against 0.42 s. On the M4 it was
90%.

With the `gulp` profile, the M4 decoded at MLX-LM's speed: 29.02 against 28.6
tok/s on Qwen3-1.7B, and 12.46 against 12.47 on Qwen3-4B. Its weights were 3%
smaller than `sip`'s (2.53 and 5.73 GB).

### Speculative decoding

On the M6, Qwen3.5-9B (`sip`, its MTP head served from the pack's `mtp/`
sub-pack on the compressed arm and raw on stock), greedy, 256 new tokens,
`enable_thinking` off, the [bench's speculation prompts](bench.md#speculation),
median of three reps interleaved with plain decode:

| Arm | Prompt | Plain | `--spec mtp`, 2 drafts | Ratio | Drafts accepted |
|---|---|---:|---:|---:|---:|
| drinkme | agent | 12.91 | 18.88 | 1.46× | 62% |
| drinkme | chat | 12.93 | 21.33 | 1.65× | 75% |
| drinkme | code | 12.97 | 21.40 | 1.65× | 76% |
| MLX-LM BF16 | agent | 9.19 | 15.00 | 1.63× | 57% |
| MLX-LM BF16 | chat | 9.27 | 17.37 | 1.87× | 73% |
| MLX-LM BF16 | code | 9.23 | 18.31 | 1.98× | 81% |

The stock arm ran at `--ctx 4096` to fit beside the desktop's applications.
Two drafts per cycle is the mlx runtime's default (`engine_mlx.MTP_DEPTH`):
four drafts, the torch runtime's default, gave 14.9 to 18.2 tok/s on drinkme
and 14.8 to 20.1 on MLX-LM BF16. Greedy text with speculation on first
differed from speculation off at a near-tie (top-2 margin 0 to 0.125 logits)
on the agent and chat prompts on drinkme and on all three on MLX-LM BF16;
drinkme's code transcript was identical. These numbers are from drinkme
1.2.0, whose hybrid models run MLX-LM's Metal gated-delta kernel
([the hybrid family on Metal](#the-hybrid-family-on-metal)).

Qwen3-8B has no MTP head, so the default is n-gram lookup: on drinkme it went
from 13.54 to 15.08 tok/s on the agent prompt, 13.85 to 16.53 on code, and
13.47 to 13.29 on chat, with the same token ids as speculation off.

## Supported scope

The mlx runtime serves dense Qwen3 text models (`model_type` `qwen3`) from
BF16 packs, `sip` or `gulp` ([pack format](pack-format.md)). Qwen3-1.7B,
4B and 8B have run end to end on a Mac (the records above). Qwen3-0.6B, 14B
and 32B are the same family and the loader accepts them, but none of them has
a Mac record. CUDA, ROCm, and Metal use the same on-disk pack format.

It also serves the Qwen3.5 / Qwen3.8 text models (`model_type` `qwen3_5`)
when they are named with `--model`: MLX-LM's own `qwen3_5` text model, its
GatedDeltaNet layers on MLX-LM's Metal kernel, with every packed Linear read
by drinkme's kernels. The vision tower is not built, so images are refused as
on the dense models. Qwen3.5-9B has run end to end on the M6 (the
[speculation results](#speculative-decoding)); Qwen3.8-27B has not run on a
Mac. The no-model picker offers this family on the mlx runtime too (since
2026-10-16), even though the 27B has not been measured on a Mac yet; numbers
from anyone who runs it are welcome.

Everything else is refused by name before any download or pack: qwen3_next
and the Qwen3.5 MoE, every other `model_type`, FP8 checkpoints, and
unsupported pack versions. The no-model picker lists Qwen2.5-72B as
unavailable on this runtime ([models](models.md)).

The engine defaults to MLX on Darwin/arm64. `--runtime mlx` or
`DRINKME_RUNTIME=mlx` selects it explicitly. `/v1/models` reports
`drinkme.runtime: "mlx"` and `drinkme.computePath`; hardware runs should
report the `fused` path.

On the M6, against Qwen3-8B, these worked over HTTP: Chat Completions, plain
and streamed; tool calls out and tool results back in, streamed and not;
the Responses API; Anthropic Messages with `tool_use`;
`/v1/messages/count_tokens`; `json_schema` structured output; and thinking
split into `reasoning_content` with nothing leaking into `content`
(`bench/serve_dialect_smoke.py`, [hardware evidence](#hardware-evidence)).

## Limitations

- **No prefix cache.** Every request prefills its whole prompt, and
  `cached_tokens` is zero. `--prefix-slots` above 1 and `--ctx-checkpoints`
  are refused. A long conversation pays its whole prefill on every turn: on
  the M6, a 16,266-token prompt to Qwen3-8B took 26 s to its first token.
- **Speculation, with differences from torch.** `--spec` and `DRINKME_SPEC`
  work as on the torch runtime ([speculative decoding](serve-speculation.md)):
  `auto` uses the checkpoint's MTP head when the model has one, otherwise
  n-gram lookup. AUTO drafts two tokens per cycle here, not four. Bench
  records carry the speculation pass in `raw.spec` but no
  `<arm>_spec_decode_tok_s_*` metrics ([speculation](bench.md#speculation)).
- **No sleep/wake.** `/sleep` and `/wake_up` return 501. `--sleep-on-idle`
  prints its boot line, but the server never sleeps.
- **No rope scaling.** `--rope-scaling` is refused at load; the server stops
  with a `ValueError`.
- **No image or video input.** Every image part is refused by name
  ([image input](serve.md#image-input) is torch-only).
- **Prefill takes the dense arm.** M > 1 (prefill) decodes each packed Linear
  to a BF16 transient and runs it through `mx.matmul`. Only a speculative
  verify's 2 to 8 rows use the multi-column kernel, which reads each weight
  once for every row.
- **Packing runs on the CPU through torch.** Loading a pack with MLX does not
  use torch.

On the mlx runtime, `drinkme serve` names the first in its first line.

## Setup

For a new Mac environment, follow the [project setup](../README.md#run-the-server).
First-run bootstrap installs the Metal dependency group: `mlx`, `mlx-lm`, and
PyPI's torch wheel, which `drinkme pack` reads checkpoints through, so `serve`
can pack a model on first use. drinkme's MLX code does not use torch, but
transformers loads it once installed (mlx-lm imports its tokenizer classes),
which adds about 0.2 GB and 0.7 s to the server's start on an M4. An
environment set up before the group included torch gets it from
`uv run --no-sync drinkme bootstrap`; without it, serve a pack copied from
another machine. A pack carries its raw weights and tokenizer and needs
nothing else — see
[the embedded checkpoint](pack-format.md#the-embedded-checkpoint).

Packing also needs a C++ compiler: on macOS, the Xcode Command Line Tools
(`xcode-select --install`). Serving or benching an existing pack does not:
`serve` looks for a compiler only when it has to pack, and
`bench --runtime mlx` never packs.

Check the runtime before testing:

```sh
.venv/bin/python -c 'import mlx.core as mx; print(mx.__version__, mx.metal.is_available(), mx.device_info())'
```

Metal should be available. Record the device name, memory size, and
`max_recommended_working_set_size`: on the M6 these were `Apple M6`,
34,359,738,368 bytes and 26,800,603,136 bytes (24.96 GiB). Use
`uv run --no-sync` for subsequent commands; read [AGENTS.md](../AGENTS.md)
before changing an existing environment.

```sh
uv run --no-sync drinkme serve --model Qwen3-4B --pack-dir /path/to/pack --port 3216
curl http://127.0.0.1:3216/health
curl http://127.0.0.1:3216/v1/models
```

If `computePath` is `reference`, check `DRINKME_MLX_PATH` and Metal availability.
The MLX reference compute path may run on either CPU or GPU; it is not the fused-kernel
performance path. If the fit check refuses the load, its message names the
budget that bound and the largest `--ctx` that fits; otherwise choose a smaller
model, close applications, or see [known traps](#known-traps).

## Known traps

**A copied pack is found only in the pack cache.** `serve --model` and
`bench` find a pack only at `$DRINKME_HOME/packs/<org>--<model>@<revision>`,
where `<revision>` is the first 12 characters of the source commit: for the
menu's Qwen3-8B, `~/.cache/drinkme/packs/Qwen--Qwen3-8B@b968826d9c46`. Copy a
pack there. `serve` also takes `--pack-dir`; `bench` on the mlx runtime does
not.

**File cache counts as available.** macOS keeps a file read more than once,
a model's own snapshot or pack included, as active file cache until
something needs the memory. The fit check's host budget (`fit.parse_vm_stat`)
is `vm_stat`'s free, inactive, speculative and purgeable pages plus that
cache: the file-backed pages beyond what the inactive and speculative counts
can hold. drinkme 1.1.2 and earlier left it out and refused loads that fit.
On the M6, MLX-LM's BF16 Qwen3-8B (18.54 GiB × 1.1 headroom) was refused at
19.0 GiB host available with 13.8 GiB of file-backed pages, until
`sudo purge` dropped the cache (26.0 GiB). On an M4, a 4B snapshot read three
times held the check near 10.9 GiB for 20 minutes; the counters recorded
then now read 14.62 GiB.

**A Mac nobody is using decodes at about half speed.** With no display or
user activity, the M6 sat in dark wake between sleeps, woken by network
traffic, and under `caffeinate -i` Qwen3-8B decoded at 7.95 tok/s. Under
`caffeinate -s -i` the same run decoded at 14.3 tok/s. `pmset -g log` showed
"Dark Wake Thermal Emergency" sleeps during the slow runs. Benchmark under
`caffeinate -s -i`.

**A sleeping Mac pauses the server.** On the M6, which had gone to sleep,
`caffeinate -i` did not keep the machine awake. macOS woke it for about 25 s
at a time on network traffic (`pmset -g log` shows a DarkWake, then a
Maintenance Sleep), and a 256-token completion took 1,011 s instead of 18 s.
`caffeinate -s`, which prevents system sleep on AC power, kept it awake:

```sh
caffeinate -s -i uv run --no-sync drinkme serve --port 3216
```

## Engine and loading

[`engine_mlx.py`](../src/drinkme/serving/engine_mlx.py) implements the shared
Engine interface over mlx-lm. Each packed Linear becomes a `RadixLinear` or
`RawLinear` by its tensor's scalars, after the registry has confirmed the
tensor has a Metal path. Embeddings, norms, and ineligible
projections stream through `mx.load`, one tensor evaluated at a time.
The loader preserves tied weights and refuses parameters left uninitialized.
It maps Transformers' `rope_parameters` to mlx-lm's rotary config fields.
The loader rejects unsupported pack versions before reading tensors.

### The hybrid family on Metal

The Qwen3.5 / Qwen3.8 text models run mlx-lm's own `qwen3_5` text model. Its
GatedDeltaNet layers call mlx-lm's Metal gated-delta kernel only outside
training mode (`use_kernel=not self.training` in mlx-lm 0.31.3); in training
mode they run `gated_delta_ops`, a Python loop over the prompt. MLX builds
every module in training mode, and `mlx_lm.load` calls `model.eval()`.
drinkme builds its own tree, so `engine_mlx.build_skeleton` calls it, and
`MLXEngine` calls it again over the tree as served, after the packed modules
and the MTP head are swapped in. The development builds before drinkme
1.2.0, the first release to serve this family on the mlx runtime, made
neither call.

On the M6, Qwen3.5-9B `sip` on the fused path, speculation off, two runs of
each build in ABBA order (the prefill is `engine._logits` over a fresh
cache, as `serve` runs it; decode is 64 greedy steps after the 1,024-token
prefill):

| Build | Prefill, 1,024 tokens | Prefill, 4,096 tokens | MLX peak at 1,024 / 4,096 | Decode |
|---|---:|---:|---|---:|
| 1.2.0 (Metal kernel) | 904–912 tok/s | 1,014–1,019 tok/s | 13.60 / 15.10 GiB | 13.40–13.46 tok/s |
| earlier build (`gated_delta_ops`) | 311 tok/s | 317–319 tok/s | 15.09 / 22.44 GiB | 13.01–13.07 tok/s |

mlx-lm's BF16 model through the stock arm prefilled 1,024 tokens at 319
tok/s on the earlier build and 1,095 on 1.2.0 (peak 19.47 and 17.65 GiB),
and 4,096 tokens at 745 tok/s on 1.2.0.

The kernel changes the arithmetic, and the two builds agree up to near-ties.
Against the earlier build's greedy transcripts of 20 prompts, 1.2.0's
teacher-forced top-1 agreed at 98.7% (the earlier build against its own
transcripts, 99.1%), with a mean KL of 0.0006 nats and every disagreement at
a top-1 minus top-2 margin of 0.125 logits or less. 15 of the 20
free-running transcripts were identical, and the other five parted where
the earlier build's margin was 0. `tests/test_mtp_mlx.py` checks on Metal
that a prefill and a decode step reach the kernel.

When a checkpoint includes bias, every module adds it to the fp32 accumulator
before rounding once to BF16, matching plain `F.linear` and torch's
`CompressedLinear`. The fused GEMV does this in-kernel; dense and reference
paths, `RawLinear`, and `BiasedLinear` use `engine_mlx.biased_matmul`.

`mx.addmm` gives this behavior at M ≥ 2. At M=1, MLX's GEMV rounds to BF16
before adding bias. On M4 with MLX 0.32.2, the cancellation case
`1 + 1/256` with bias `-1` returned `0.0` instead of `0.00390625`.
For a single row, drinkme therefore uses fp32 matmul, requiring a transient
4 bytes per weight. Dense Qwen3 models have no bias and do not incur this cost.

mlx-lm's Qwen3 creates Linears without bias slots regardless of `attention_bias`.
For biased checkpoints, both benchmark arms replace unpacked projections with
`BiasedLinear` as their biases load. `bench/radix_mlx_toy_build.py --bias --reference`
builds a biased toy and a torch reference for Mac tests of both compute paths.
`tests/test_serving_engine_mlx.py` checks the cancellation case at unit level.

The tokenizer, chat template, pack verification, source binding, capability
probe, stop scanning, tool parsers, and checkpoint sampling defaults are shared
with the torch runtime. Sampling reproduces the torch pipeline with float32
NumPy operations and a per-request seeded generator. Structured output uses
the same grammar with a NumPy ban-and-resample loop.

A request's memory on unified memory:

- The prefill applies the output head to the last hidden row only.
  mlx-lm's `Model.__call__` applies it to every prompt position, and MLX
  does not push a later slice back through the matmul, so an 8k prompt to
  Qwen3-4B built 2.2 GiB of logits (prompt × vocab × 2 bytes) to keep one
  row. On MLX CPU the new row is bitwise the old one; on Metal an M=1 head
  may round differently from row T−1 of an M=T GEMM.
- MLX caches every buffer it frees, on Metal up to its memory limit (1.5×
  the working set by default) for the life of the process: an M4 server
  held the 12 GB peak of an 8k request until it exited. The engine calls
  `mx.clear_cache()` after a request's first token, when the prefill's
  transients are free and the fused path's decode never reuses them, and
  again when the request ends, including when the client disconnects. The
  next request re-allocates what it uses, about 0.11 s per GiB on MLX CPU;
  the Metal cost is not measured. `DRINKME_MLX_KEEP_CACHE=1` keeps
  MLX's default, for comparing the two.
- Each request logs MLX's own account:
  `[drinkme.engine] mlx memory: <n>-token prompt, peak <x> GiB active;
  cache returned: <y> GiB after prefill, <z> GiB at the end`. The peak is
  `mx.get_peak_memory()`, reset when the request starts.

The fit check uses `fit.py`'s accounting: one memory pool containing
resident weights, one transient tensor, the KV cache and the prefill's
activations at the full context, and headroom (`suggest.FIT_HEADROOM`).
The budget is the smaller of Metal's recommended working set and the memory
macOS would give the process now: `vm_stat`'s free, inactive, speculative
and purgeable pages and the active file cache, plus what MLX already holds.
The working set alone is 16 GiB on a 24 GB M4 however much of it other
applications use. The serve
picker without `--model` (`packs.hardware_budget`) takes the same minimum,
reading `vm_stat` through `fit.host_available_bytes`, and its one-line
description names the bound: `host available 10.0 GiB, the smaller of mlx
working set 16.0 GiB and host available 10.0 GiB`. The check runs at two
stages:

1. Before allocating weights, `engine_mlx.estimate_load_bytes` reads pack member
   sizes from zip directories and raw tensor sizes from safetensors headers,
   using the loader's BF16 conversion rules. It adds the larger of the biggest
   raw tensor staged during loading and the biggest packed Linear's dense
   M>1 BF16 transient; on the `reference` path, which decodes every plane
   while the graph is built, it adds the sum of the planes. A model
   exceeding the budget is rejected before allocation.
   The benchmark's twin path charges each coded tensor's BF16 weight as
   resident and one tensor's decode as the transient. Those are the planes
   the reference path builds on every forward, held once, so the twin is
   not charged their sum again.
2. After loading, the engine repeats the calculation using actual module storage.

The prefill term is 8 × (hidden + intermediate) bytes per token
(`engine_mlx.prefill_bytes_per_token`). The MLP's live set, measured on MLX
CPU, is 4 × (hidden + intermediate) bytes per token; Metal holds each
command buffer's buffers until the buffer completes, and an M4 measured
7.9 × (hidden + intermediate) bytes per token in an 8k prefill of
Qwen3-4B. For the same reason several dense transients can be alive at
once: a Python variable going out of scope does not free its GPU buffer.
MLX CPU's attention fallback builds the full attention scores, which
Metal's fused kernel does not, so the formula does not describe the CPU.

On the M6, Qwen3-8B served at `--ctx 17408` logged these peaks. The charge at
a prompt's length is the resident 11.18 GiB, the 1.16 GiB transient, and the
KV and prefill terms at that many tokens:

| Prompt tokens | Peak (`mlx memory` line) | Fit charge at that length |
|---:|---:|---:|
| 1,938 | 12.38 GiB | 12.84 GiB |
| 8,072 | 13.41 GiB | 14.43 GiB |
| 16,266 | 15.30 GiB | 16.56 GiB |

The charge exceeded each peak, by 0.46 to 1.26 GiB. Between the 8k and 16k
prompts the peak grew by about 248 KB per token: 147 KB of KV cache and
about 100 KB, 6.1 × (hidden + intermediate), of activations.

Boot logs label the stages `fit check (estimate)` and `(measured)` and print
both budgets. A refusal names the one that bound and the largest `--ctx`
that fits; when the host's free memory is the bound, closing applications
also helps. Without Metal, the engine skips the check and reports that it
did so.

<a id="the-codecs-dense-arm-m1-on-metal"></a>

## BF16 kernels

The BF16 codec's Metal kernels are
[The BF16 codec on Metal](#the-bf16-codec-on-metal) below. The raw fallback
(a tensor the codec would have expanded, stored as its BF16 bits) needs no
kernel: `RawLinear` runs the bits through `mx.matmul`.

## The BF16 codec on Metal

[`metal/gemv_radix.py`](../src/drinkme/metal/gemv_radix.py) and
[`metal/dense_radix.py`](../src/drinkme/metal/dense_radix.py) serve the BF16
codec (`codec/radix_pack.py`; the CPU oracle is `codec/radix.py`) two ways:
a fused decode+GEMV at M=1 and a decode-to-BF16 transient for M>1 through
`mx.matmul`. `RadixLinear` in
`serving/engine_mlx.py` holds one resident dict (the block streams, the word
directory, the padded per-tier palette tables) and dispatches on the same
`fused`/`reference` switch; `make_module_mlx` picks it by the tensor's
`codec` scalar. The registry rows `(radix, 0, dense|gemv, metal)` are enabled
on the evidence under [Hardware evidence](#hardware-evidence).

The GEMV program is one SIMD group per output row. Each of the 32 threads
holds 32 consecutive weights of a 1024-weight block, so its literals are eight
consecutive words and its tier-0 codes exactly `W0` consecutive words (three
for the sip compression profile) — decoded from registers. The rank of an escape flag (its
position in the next stream) is a popcount within the thread's escape mask
plus a `simd_prefix_exclusive_sum` across the SIMD group. A thread's escaped
lanes hold consecutive ranks, so their codes (and terminal exponents) are
consecutive bits of the next stream: the words holding them are read once,
before the lanes, and each escaped lane takes the next field off a cursor,
with one load per lane only for the rare thread whose codes overrun those
words. Chained tiers (gulp) repeat the scan per tier, and a chained
profile's terminal tier is skipped for a SIMD step none of whose blocks
carries a terminal stream. Gulp's 4-bit tier 2 runs with no branch per lane, as
the ROCm lean gulp decoder does: a thread's lanes are four groups of eight, each
group's codes are the 32 bits of the stream from its first one, and a lane takes
the code at its rank within the group. Gulp's tiers leave each lane a palette
index, and one byte load per lane reads every lane's exponent after tier 2. Each thread uses four fp32 accumulators and a fixed
`simd_shuffle_down` reduction tree. Bias is added in fp32, followed by one
rounding to BF16 using integer operations. `x` is read as BF16 bits. The kernel
supports blocks of 32..1024 lanes and 2..4 tiers and rejects other configurations.
The dense kernel uses the same chunk decoder with a store in place of the multiply.

`bench/radix_bitpin_mlx.py` and `tests/test_metal_radix.py` check all 65,536 BF16
patterns through every compression profile at 32- and 1024-weight blocks. They also cover
ragged and production shapes against a float64 dot product with a
cancellation-aware bound, the fused epilogue, and module dispatch.
With `--fixture`, the gate compares real Qwen3-8B tensors against safetensors
digests; build the fixture on a torch machine with `bench/radix_fixture_build.py`.
The gate's `--selftest` must report FAIL after deliberately flipping a decoded bit.

`bench/radix_metal_timing.py` compares fused GEMV with `mx.matmul` per tensor,
measures bandwidth, and computes the parity report's projection
([results](#hardware-evidence)).

The reference path for a coded tensor decodes on the CPU
(`radix_pack.decode_back_radix`, native when a C++ compiler is present) on
every forward. This reference is intended for correctness checks and is
unsuitable for serving: on an M4 it spent 0.85 s per token on Qwen3-0.6B
with the native decoder, and the numpy decoder that runs without a
compiler is far slower.

The benchmark's twin arm uses a third path, `twin`. `RadixTwinLinear` in
`serving/engine_mlx.py` decodes each coded tensor once, at load, with
[`metal/twin_radix.py`](../src/drinkme/metal/twin_radix.py): the radix
decode in generic MLX ops, vectorised over the tensor's blocks, sharing no
code with the fused kernel. It keeps the BF16 weight and runs the reference
path's matmul over it, so its outputs are the reference path's bit for bit
and it holds the stock arm's 2 bytes per weight. `tests/test_twin_radix.py`
checks the decoder against the CPU oracle on every BF16 pattern, ragged
blocks and every profile, through MLX and through a NumPy stand-in in the
CPU suite. `bench/mlx_twin_bitpin.py --pack <dir>` checks every tensor of a
real pack against the oracle; its `--selftest` must report FAIL.

## Hardware verification

Run on a separate server port. CPU tests alone do not validate Metal kernels.

First build the toys and the Qwen3-8B fixture on a machine with torch and a
C++ compiler, and copy them to the Mac:

```sh
PYTHONPATH=src python bench/radix_mlx_toy_build.py --out /path/to/radix_toy --reference --identity
PYTHONPATH=src python bench/radix_mlx_toy_build.py --out /path/to/radix_toy/bias --bias --reference
PYTHONPATH=src python bench/radix_fixture_build.py --snapshot /path/to/Qwen3-8B/snapshot --out qwen3_8b_fixture.npz
```

Then, on the Mac (the metal lane does not install pytest; add it with
`uv pip install pytest`):

```sh
DRINKME_RADIX_MLX_TOY=/path/to/radix_toy uv run --no-sync pytest \
  tests/test_metal_radix.py tests/test_serving_engine_mlx.py \
  tests/test_identity_torch_free.py tests/test_pack_identity.py -v
uv run --no-sync pytest tests/test_mtp_mlx.py -v
uv run --no-sync python bench/radix_bitpin_mlx.py --fixture qwen3_8b_fixture.npz
uv run --no-sync python bench/radix_bitpin_mlx.py --selftest
uv run --no-sync python bench/mlx_twin_bitpin.py --pack /path/to/pack
uv run --no-sync python bench/mlx_twin_bitpin.py --pack /path/to/pack --selftest
uv run --no-sync python bench/serve_dialect_smoke.py \
  --base-url http://127.0.0.1:3216 -o smoke-metal.json
```

Check that the pytest run reports no skips: without `DRINKME_RADIX_MLX_TOY`,
the end-to-end tests skip and the run still looks green. The two
`--selftest` runs must report FAIL. `serve_dialect_smoke.py` runs six probes
with the model's thinking on, up to 1,500 tokens each.

- `bench/radix_bitpin_mlx.py`: the BF16 codec's kernels (all BF16 patterns, GEMV bound,
  module routes, real 8B tensors with `--fixture`) and a corruption self-test.
- `bench/mlx_twin_bitpin.py`: the twin arm's MLX decoder against the CPU
  oracle on every tensor of a real pack, and a corruption self-test.
- `DRINKME_RADIX_MLX_TOY`: the toy Qwen3 BF16 packs (`model/` + `pack/`, the
  `identity/` fixture and the `bias/` twin) for the four test files'
  end-to-end loads; those tests skip when it is unset.
- `tests/test_mtp_mlx.py`: the hybrid family's toy with its MTP head, built
  in-process with the metal lane's torch (`bench/mtp_mlx_toy_build.py`, or a
  prebuilt one through `DRINKME_MTP_MLX_TOY`). On Metal it also checks that
  the GatedDeltaNet layers run mlx-lm's kernel
  ([the hybrid family on Metal](#the-hybrid-family-on-metal)).

Do not loosen tolerances to make a new device pass. For a failure, record the
tensor, seed, MLX version, and device, then compare fused and reference paths
with corrections enabled and disabled. Check the textual verdict and skipped
tests as well as the process status.

### Hardware evidence

On the M6, with MLX 0.32.2:

- `bench/radix_bitpin_mlx.py --fixture` passed 56 cases: all 65,536 BF16
  patterns through three profiles at 32- and 1024-weight blocks, and eight
  real Qwen3-8B tensors bitwise the safetensors digests. `--selftest`
  reported FAIL.
- `bench/mlx_twin_bitpin.py` found every radix tensor bitwise the CPU oracle:
  253 of 253 in the Qwen3-8B pack (7,568,097,280 weights) and 196 of 196 in
  the Qwen3-1.7B pack. `--selftest` reported FAIL.
- The four Metal test files above: 132 passed, none skipped, at drinkme
  1.2.0; `tests/test_mtp_mlx.py`: 22 passed, none skipped.
- `bench/radix_metal_timing.py`: on the 8B's layer-0 projections and its
  output head's first 4,096 rows, the fused GEMV read 154 to 170 GB/s,
  against 159.5 GB/s for a plain 1 GiB read reduction. Its projected
  GEMV-only ceiling for Qwen3-8B is 15.3 tok/s, against 10.9 for `mx.matmul`
  over the BF16 weights; the bench measured 13.82 and 10.10.
- `bench/serve_dialect_smoke.py` against Qwen3-8B: all six probes held.
  Three 256-token completions over HTTP took 18.11 to 18.18 s each.
- Qwen3.5-9B (`sip`), at drinkme 1.2.0: `bench/mlx_twin_bitpin.py` found all
  311 radix tensors of the pack bitwise the CPU oracle, and
  `bench/serve_dialect_smoke.py` held on all six probes with MTP on.

On the M4 with 24 GB, MLX 0.32.2: the BF16 codec's gate passed (all 65,536
BF16 patterns through every compression profile, eight real Qwen3-8B tensors
bitwise the safetensors digests), and the fused GEMV reached 81–91% of the
measured 105 GB/s read bandwidth on the 8B's large tensors.

A sequential timing sweep on an M1 Air drifted 6.51 to 9.32 ms
under thermal load, which is why the timing instruments interleave their
measurements.

### Benchmark development

`drinkme bench --runtime mlx --model <row>` runs stock mlx-lm, the
twin, and the fused compute path over a BF16 pack. The twin decodes the pack
once at load ([above](#the-bf16-codec-on-metal)), outside the timed passes,
and holds BF16 weights, so it needs the memory the stock arm needs. Record
the compute path, memory, minimum/median samples, and drift band; a
difference smaller than the drift band is unresolved.

### Not yet verified

- Qwen3-0.6B, 14B and 32B on a Mac.
- The Metal cost of re-allocating after `mx.clear_cache()`.
- Prefix reuse, sleep/wake, rope scaling and image input do not exist on
  the mlx runtime ([limitations](#limitations)).
