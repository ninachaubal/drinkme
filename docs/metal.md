# Apple silicon: MLX and Metal

On a Mac, drinkme serves through MLX. It reads the same compressed packs as
the CUDA and ROCm builds, and its own Metal kernels decode the weights inside
the matrix multiply.

- **Tested on:** an Apple M4 with 24 GB (macOS 15.7.7) and a Mac mini with
  an Apple M6 (12-core GPU) and 32 GB (macOS 27.0.1), both on MLX 0.32.2.
  The tile kernel for 3 to 32 rows needs an M5 or later on macOS 26.2 or
  later.
- **Install:** the [quick start](../README.md#quick-start). The first run
  installs the `metal` dependency group (mlx, mlx-lm, and torch for
  packing). Packing needs `xcode-select --install`; serving a pack does not.
- **Run whole on a Mac:** Qwen3-1.7B, 4B and 8B; Qwen3.5-9B; Ornith-1.5-9B;
  Marco-Nano-Instruct (MoE, by name only). Accepted but never run on a Mac:
  Qwen3-0.6B, 14B and 32B, Qwen3.8-27B, Qwen3-30B-A3B. The Qwen3.5 MoE and
  Nemotron 3.5 need more than 32 GB and were checked on 2–3-layer slices
  only.
- **Speed:** decode 1.21–1.37× MLX-LM's BF16 on Qwen3 (Qwen3-8B on the M6:
  13.82 against 10.10 tok/s), 1.415× on Ornith-1.5-9B, 1.23–1.25× on
  Marco-Nano-Instruct. Dense prefill is slower: 73–76% of MLX-LM's on the
  M6. Marco-Nano-Instruct's MoE prefill is faster than MLX-LM's up to 4,096
  tokens.
- **Works:** the OpenAI and Anthropic APIs, tool calls, structured output,
  speculative decoding (not on Nemotron), an in-memory prefix cache.
- **Does not:** image or video input, sleep/wake, rope scaling, a disk
  prefix tier, `--suffix-cache`, the Qwen4 models.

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

Before each record was written, every packed tensor was checked to decode to
the checkpoint's exact bits. On the M6 the
drift bands were 0.1% to 0.3%, and the min-of-n ratios 1.264×, 1.289× and
1.368×. Metal records publish like any other ([local records](bench.md#local-records)).

Dense prefill is slower than MLX-LM's: past 32 rows each packed Linear is
decoded to a BF16 transient before `mx.matmul` ([limitations](#limitations)). On the M6,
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

With the [tile route](#the-tile-kernel) on (the default on the M6), the
three-row verify runs on the tile kernel instead of the multi-column one.
Qwen3.5-9B `sip` at two drafts then decoded 19.99, 22.24 and 23.79 tok/s on
the agent, chat and code prompts, against 19.40, 21.94 and 22.10 with the
route off, alternating in one process; plain decode was unchanged. On the
code prompt part of the gain is a different acceptance rate: its transcript
parted from the route-off one, as all three did.
The tile also changes which depth is best. At three drafts (a four-row
verify) the tile route gave 20.83, 22.78 and 25.45 tok/s, against 17.30,
19.71 and 21.22 with the route off; at four drafts 19.82, 21.63 and 26.07
against 15.26, 17.30 and 18.73. Off the route two drafts stay best; on it
three drafts beat two on all three prompts, though acceptance rates differ
between the arms once their transcripts part. `MTP_DEPTH` is still two.

Qwen3-8B has no MTP head, so the default is n-gram lookup: on drinkme it went
from 13.54 to 15.08 tok/s on the agent prompt, 13.85 to 16.53 on code, and
13.47 to 13.29 on chat, with the same token ids as speculation off.

### Prefix cache

The mlx runtime keeps prefix slots as the torch runtime does
([prefix cache](serve-prefix-slots.md)): `--prefix-slots N` (default 1, `0`
off) whole cache states in memory, each holding a conversation's prompt and
the tokens generated after it, picked by the same code
([`serving/prefix_slots.py`](../src/drinkme/serving/prefix_slots.py)). A
prompt that shares a prefix with a slot is served up to it. Dense Qwen3
rewinds its KV cache by length. Qwen3.5 restores a
[context checkpoint](serve-prefix-slots.md#context-checkpoints) taken at the
torch runtime's positions (`--ctx-checkpoints`, default 32), which holds the
GatedDeltaNet layers' conv window and recurrent state by reference
([`serving/prefix_mlx.py`](../src/drinkme/serving/prefix_mlx.py)). The MTP
head's KV is kept with its slot. `usage.prompt_tokens_details.cached_tokens`
reports the reused tokens. A request evaluates everything it leaves in its
slot before handing the slot back, and a packed Linear's resident arrays
are evaluated when it is built: mlx binds an unevaluated graph to the stream
of the thread that built it, and `drinkme serve` loads on its main thread
and runs each connection on a thread of its own. Before both, a request that
ran the MTP head over a reused prefix failed with "There is no Stream(gpu,
N) in current thread".

On the M6, a 7,700-token system prompt followed by a new 200-token user
message (a new conversation over the same system prompt), five runs each,
`sip` packs, speculation at its default:

| Model | Time to first token, cold | Warm | Reused | Decode tok/s, `--spec off`, cold / warm |
|---|---:|---:|---:|---:|
| Qwen3-4B | 5.76 s | 0.291 s | 7,708 of 7,913 | 20.24 / 20.32 |
| Qwen3.5-9B | 12.25 s | 0.970 s | 7,399 of 7,915 | 13.04 / 13.00 |

With `--prefix-slots 0` the same requests took 5.51 s and 12.06 s cold and
decoded at 20.23 and 12.86 tok/s; cold times drift about 3% from run to run.
The 9B's peak memory footprint was 19.04 GB with the slot and 19.31 GB
without.

Qwen3.5-9B restores the checkpoint 516 tokens before the previous prompt's
end, not the one at the user message: its chat template refuses to render
a history with no user message, so the start of a first user message is not
found ([`_last_user_start`](../src/drinkme/serving/engine_mlx.py); the torch
runtime has the same gap). On the hybrid, every prefill is split at its
checkpoint positions, up to four forwards instead of one.

Warm and cold agree to reduction order. A warm request is bit for bit a
cold request whose prefill was split where the slot was written: at the
reuse point, at the earlier request's checkpoint spans, and one decode step
per token the model generated (`bench/mlx_prefix_cache.py agree`, 20 cases
per model, all 40 identical to that rebuild). Teacher-forced over 64 tokens
against one cold forward, top-1 agreed on 99.2% of rows on Qwen3-4B and
99.7% on Qwen3.5-9B. The slots-off serial loop's own rows agree with a
teacher-forced prefill of its tokens at about the same rate (99.3% and
99.5%). `--prefix-slots 0` serves the per-request cache this runtime always
had: on both models the transcripts, picks and logits rows were byte for
byte those of the code before the prefix cache.

The load's fit check charges each slot at the full context: its KV (and the
MTP head's), the hybrid's recurrent state, and the most checkpoints a slot
can hold, five at a context of 8,192. One slot of Qwen3.5-9B is 305 MiB of KV
and state plus 32 MiB of head KV, and up to 246 MiB of checkpoints of
49.1 MiB each. With the default single slot that is the KV and state a
request already needed, and is kept between requests. If the default's
checkpoints alone would tip the load, the engine serves without them. Not
on this runtime: the disk tier, `--suffix-cache`, and sleep.

<a id="ornith"></a>

### Ornith-1.5-9B

ornith-ai's Ornith-1.5-9B (MIT), a coding and agent model, is the
Qwen3.5-9B architecture with its MTP head; it stores every tensor in BF16,
`A_log` and the gated norms included, where Qwen3.5-9B keeps those in F32.
Packed on the M6 at `sip`, it is 11.259 bits per weight and 14.2 GB on disk
against the checkpoint's 19.3 GB, and `drinkme verify --upstream` rebuilt
all four shards to the Hub's sha256. `drinkme bench --runtime mlx --model
Ornith-1.5-9B`, a local record:

| Arm | Decode, tok/s | Prefill, 512 tokens | Time to first token | Weights, GB | Of the bandwidth bound |
|---|---:|---:|---:|---:|---:|
| MLX-LM BF16 | 9.42 | 1,096 tok/s | 0.467 s | 18.39 | 96% |
| drinkme | 13.33 | 823 tok/s | 0.623 s | 13.55 | 96% |

Decode ran at 1.415× (min-of-n 1.413×, drift band 0.6%) against a measured
read of 155.5 GB/s. With MTP at two drafts the
[speculation prompts](bench.md#speculation) decoded at 20.9, 22.0 and 23.1
tok/s on drinkme (agent, chat, code) and 15.8, 17.8 and 18.2 on MLX-LM BF16.
MLX-LM's own 8-bit quantization of the checkpoint, a lossy format, decoded
at 17.28 tok/s through the same loop.

Against MLX-LM BF16's greedy transcripts of the 20 agreement prompts
(thinking off, 128 tokens each), drinkme's decode route agreed at 99.67%
top-1, a mean KL of 0.00059 nats from MLX-LM BF16's full forward, where
MLX-LM BF16's own decode route is 0.00048 from it. Every disagreement sat at
a near-tie (`bench/agreement.NEAR_TIE_MARGIN`); 17 of the 20 free-running
transcripts were identical, the other three parting where the reference's
top two logits were equal, and all ten checked answers were right on both
arms. Served at its defaults (MTP on), the
[dialect probes](#hardware-verification) all held: thinking went to
`reasoning_content` and tool calls parsed as Qwen XML. The checkpoint ships
no `generation_config.json`, so the menu row supplies the card's coding
sampling (temperature 0.6, top_p 0.95, top_k 20) as the default
([sampling defaults](models.md#sampling-defaults)).

## Supported scope

The mlx runtime serves dense Qwen3 text models (`model_type` `qwen3`) from
BF16 packs, `sip` or `gulp` ([pack format](pack-format.md)). Qwen3-1.7B,
4B and 8B have run end to end on a Mac (the records above). Qwen3-0.6B, 14B
and 32B are the same family and the loader accepts them, but none of them has
a Mac record. CUDA, ROCm, and Metal use the same on-disk pack format.

It also serves the Qwen3.5 / Qwen3.8 text models (`model_type` `qwen3_5`):
MLX-LM's own `qwen3_5` text model, its
GatedDeltaNet layers on MLX-LM's Metal kernel, with every packed Linear read
by drinkme's kernels. The vision tower is not built, so images are refused as
on the dense models. Qwen3.5-9B and Ornith-1.5-9B have run end to end on the
M6 (the [speculation results](#speculative-decoding), [Ornith-1.5-9B](#ornith));
Qwen3.8-27B has not run on a Mac. The no-model picker offers this family on
the mlx runtime too: on a 16–24 GB budget, such as the M4's, it picks
Ornith-1.5-9B in Qwen3-8B's place, and it can offer the 27B on a larger
Mac, though the 27B has not been measured on one; numbers from anyone who
runs it are welcome.

Three MoE families are served too, off the pack's expert records
([MoE on Metal](#moe-on-metal)): `qwen3_moe`, the Qwen3.5 MoE (`qwen3_5_moe`:
Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B) and Nemotron 3.5 (`nemotron_h`:
NVIDIA-Nemotron-3.5-Lightning-30B-A3B). No full Qwen3.5 MoE or Nemotron
model has run on a Mac: neither fits a 32 GB Mac beside its own BF16 arm.
Their gates ran on two- and three-layer slices of the real checkpoints
([the Qwen3.5 MoE and Nemotron](#the-qwen35-moe-and-nemotron-on-metal)).
Everything else is refused by name before any download or pack: qwen3_next,
the Qwen4 preview and Qwen4-35B-A3B (`qwen4_exp`, `qwen4_moe`: mlx-lm has no model for them), every other
`model_type`, FP8 checkpoints, and unsupported pack versions. The no-model
picker lists Qwen2.5-72B as unavailable on this runtime ([models](models.md)).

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

- **The prefix cache is in memory only** ([prefix cache](#prefix-cache)).
  There is no disk tier, so a restart starts every slot cold, and
  `--suffix-cache` is refused.
- **Speculation, with differences from torch.** `--spec` and `DRINKME_SPEC`
  work as on the torch runtime ([speculative decoding](serve-speculation.md)):
  `auto` uses the checkpoint's MTP head when the model has one, otherwise
  n-gram lookup. The Qwen3.5 MoE's head is declined, so it takes n-gram
  lookup, and Nemotron decodes serially (`mtp_mlx.no_rewind`). AUTO drafts
  two tokens per cycle here, not four. Bench records carry the speculation
  pass in `raw.spec` but no `<arm>_spec_decode_tok_s_*` metrics
  ([speculation](bench.md#speculation)).
- **No sleep/wake.** `/sleep` and `/wake_up` return 501. `--sleep-on-idle`
  prints its boot line, but the server never sleeps.
- **No rope scaling.** `--rope-scaling` is refused before the pack step, as
  a usage error (exit 2), and so is `DRINKME_ROPE_SCALING`.
- **No image or video input.** Every image part is refused by name
  ([image input](serve.md#image-input) is torch-only).
- **Prompts longer than 32 tokens lose the speedup on dense models.**
  drinkme decodes each compressed weight to a temporary BF16 copy and
  multiplies with `mx.matmul`, which is slower than MLX-LM. Shorter batches
  have their own kernels: a two-token speculative check reads each weight
  once for both rows (the multi-column kernel), and on an M5 or later 3 to 32
  rows use the [tile kernel](#the-tile-kernel); on an earlier Mac a verify's
  2 to 8 rows use the multi-column kernel and every other batch the
  transient. MoE experts take their own routes, and Marco-Nano-Instruct's
  prefill is faster than MLX-LM's up to 4,096 tokens ([MoE on
  Metal](#moe-on-metal)).
- **Packing runs on the CPU through torch.** Loading a pack with MLX does not
  use torch.

On the mlx runtime, `drinkme serve`'s first line names the missing image
input and sleep/wake.

## Setup

For a new Mac environment, follow the [project setup](../README.md#quick-start).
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

<a id="the-tile-kernel"></a>

### The tile kernel

[`metal/tile_radix.py`](../src/drinkme/metal/tile_radix.py) multiplies 3 to
32 activation rows. Past two rows the multi-column kernel is limited by its
scalar multiply-adds, not by reading the weights, and the dense arm writes and
re-reads 2 bytes per weight; on the M6 both lose to MLX-LM's BF16 matmul once
a few rows share a step. The tile kernel decodes each weight once and hands
the multiply to the matrix hardware:

- A threadgroup owns 16 output rows. For each step of 1,024 input lanes, each
  of its eight SIMD groups decodes two rows' blocks with the GEMV's chunk
  decoder and stores the BF16 patterns into a 32 KB threadgroup tile. A row
  whose last block is at most half full decodes two rows' tails in one step,
  as the GEMV does.
- After a barrier the SIMD groups split the step's input lanes and multiply
  the tile against the activation rows, accumulating in FP32. The partial
  sums meet in threadgroup memory, are added in a fixed order and rounded
  once to BF16. There are no atomics: the kernel is deterministic.
- On a GPU with neural accelerators (`tile_radix.nax_available()`: the M5
  family on, macOS 26.2 or later) the multiply is Metal Performance
  Primitives' `matmul2d`, 16 weight rows by 16 activation rows by 32 inputs
  per op, two ops past 16 rows. Elsewhere it is `simdgroup_matrix` 8×8. In a
  probe on the M6 the first reached 18.0 TFLOPS and the second 4.2; MLX's own
  BF16 matmul, which runs on the accelerators, reached 19.3.

[`metal/route.py`](../src/drinkme/metal/route.py) is the table of which
kernel a fused `RadixLinear` runs for M rows:

| Rows | Tile route on | Tile route off |
|---|---|---|
| 1 | the GEMV | the GEMV |
| 2 | multi-column inside a speculative cycle, else dense | the same |
| 3 | tile; multi-column for a row ending in a partial block | multi-column inside a speculative cycle, else dense |
| 4 to 32 | tile | multi-column inside a speculative cycle (to 8), else dense |
| 33 and more | dense | dense |

`DRINKME_MLX_TILE` sets the route: `auto` (the default) turns it on where
the accelerators are, the only place it was measured to win; `1` turns it on
anywhere Metal runs (the `simdgroup_matrix` backend has not been measured
against the multi-column kernel off the M6); `0` keeps the earlier routes,
output for output. At exactly three rows of Qwen3-4B's 2,560- and
9,728-wide inputs, whose rows end in a half-full block, the multi-column
kernel stays 3 to 6% ahead of the tile, so those keep it.

The tile kernel sums in a different order from the M=1 GEMV, so its outputs
are not the GEMV's bits, but a row's bits are the same at every M from 3 to
32. With the route on, a prompt of 3 to 32 tokens therefore no longer
prefills to the reference path's bits, and a speculative verify's rows are no
longer the decode step's. Bit-exactness is the pack's claim; the routed path
is judged by agreement ([evidence](#hardware-evidence)).

`bench/radix_tile_bitpin_mlx.py` gates it on every backend the GPU runs. The
tile over the streams equals its twin, the same launch reading the raw BF16
weight, bit for bit: on all 65,536 BF16 patterns through every compression
profile at 32- and 1024-weight blocks (at 3, 8, 16, 17 and 32 rows), and on
ten ragged and production shapes at every M from 3 to 32. The FP32 sums stay
within the GEMV's float64 bound, the BF16 output is their single rounding,
and each row is the same at every M. Its `--selftest` must report FAIL.
`bench/radix_tile_timing.py` times the tile against MLX-LM's matmul, the
multi-column kernel and the dense arm on a real pack's Linears, and
`bench/moe_grouped_tile.py` times its grouped form, many experts per launch,
on the MoE expert shapes, which [MoE on Metal](#moe-on-metal) serves.

### The MoE experts kernels

[`metal/experts_radix.py`](../src/drinkme/metal/experts_radix.py) runs one
MoE layer's experts call, its k routed slots and the shared expert where the
records carry one, over a pack's [expert records](pack-format.md#expert-records)
read in place: no repack and no per-expert copy. The mlx runtime's MoE
families (`serving/experts_mlx.FAMILIES`) serve through it
([MoE on Metal](#moe-on-metal)).

- **One token** takes two launches and no plan. The first is gate and up
  for each slot with the activation applied in the store: SiLU over the
  `[gate; up]` rows, or relu² over a non-gated family's up rows
  (Nemotron's). The second is down for every slot, with each slot's output
  times its routing weight summed in FP32 and rounded once.
- **Two tokens or more** take five launches. One threadgroup sorts the
  pairs by expert on the device and writes a chunk table: each expert's pairs
  in chunks of up to 32, with empty entries past the last chunk, so the grid
  never depends on the routes and the host never waits. x is gathered into
  that order, gate/up and down each run as one launch over the table, and a
  combine adds each token's slots in slot order.
- In those launches a threadgroup covers 16 weight rows of its chunk's
  expert. A chunk of one or two pairs takes the GEMV's program, the weights
  multiplied into each pair's own accumulators (column j is the M=1 GEMV's
  bits). A longer chunk takes the [tile kernel](#the-tile-kernel)'s program.
  The two sum in different orders, so a pair's output can differ in its last
  bits by whether its expert had more than two pairs in the batch: on 0.01%
  of outputs over the records of four of the menu's MoE packs.
- A row whose last block holds 513 to 768 weights (Qwen3-30B-A3B's down
  rows hold 768) decodes that block 24 weights a thread. At 32 a thread a
  quarter of the SIMD group sat idle, and those rows read at 0.77 of the
  gate and up rows' rate. This needs the sip profile, which MoE packs use
  by default.

Measured on the M6 over Qwen3-30B-A3B's layer 24 with real routes replayed
(`bench/moe_experts_mlx.py`, three runs, MLX 0.32.2). Each figure is the
experts call's speed against MLX-LM's BF16 `SwitchGLU`, with the weighted sum
included in both:

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Speed vs `SwitchGLU` | 1.27–1.36× | 1.31–1.34× | 1.34–1.37× | 1.73–1.79× | 1.76–1.78× | 1.83–1.89× | 1.95–1.99× |

At one token the call reads its 53 MB in about 390 µs against `SwitchGLU`'s
510. The gate and up launch streams at 154 GB/s, against 159.5 GB/s for a
plain read reduction; the 768-weight down rows run below that rate. Host
time is 8 to 17 µs per call.

Over all 48 layers, each with its own routes, the one-token call is 1.29×
`SwitchGLU`'s summed time, and 1.76× at eight tokens. The one-token figure
varies by layer, from 1.22× to 1.35×. Layer 0 is the least compressible
(0.729 of BF16, against 0.702 to 0.706 for the others) and the slowest.

`bench/moe_experts_bitpin_mlx.py` gates it on every backend the GPU runs.
Each launch over the records equals its twin bit for bit, the same launch
reading the raw BF16 experts decoded by `metal/twin_radix`. The FP32 sums
stay within the GEMV's float64 bound. It covers, on real records of the
Qwen3-30B-A3B, Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B and Lightning packs:

- every chunk size from 1 to 32 pairs;
- the whole call at 1 to 64 tokens;
- the shared slot;
- relu²;
- Marco-Nano-Instruct's shapes, cut from a gated layer (`--vehicle`).

Its `--selftest` must report FAIL.

### MoE on Metal

The mlx runtime serves three MoE families off a pack's
[expert records](pack-format.md#expert-records)
([`serving/experts_mlx.py`](../src/drinkme/serving/experts_mlx.py),
`FAMILIES`): `qwen3_moe`, the Qwen3.5 MoE and `nemotron_h`
([below](#the-qwen35-moe-and-nemotron-on-metal)). For `qwen3_moe` the loader
builds mlx-lm's `qwen3_moe` and swaps each sparse block for drinkme's:

- **The router** keeps the block's `[E, H]` gate as a raw BF16 Linear. Its
  top-k is one launch ([`metal/router.py`](../src/drinkme/metal/router.py)):
  an FP32 softmax, the k largest in descending order with the lower expert
  id first at an exact tie, renormalised in FP32, rounded once to BF16. That
  is the torch runtime's selection (`serving/moe_router.py`), not mlx-lm's,
  which picks an unordered top-k by `argpartition` and renormalises and sums
  the slots in BF16.
- **The experts** are [the experts kernels](#the-moe-experts-kernels) over
  the records, read in place, by the number of tokens T in the forward:
  - T = 1 (decode): two launches.
  - 2 ≤ T < 16,384 on a GPU with neural accelerators (the M5 family and
    later; the M6 here): the long route. The pairs are sorted by expert in
    one plan for the whole prompt, and an expert's run is cut into chunks
    of up to 256 pairs. A chunk of more than 32 pairs takes the long program: the
    expert's rows are decoded into threadgroup memory once and every SIMD
    group multiplies its own 16 pairs against them on the matrix units.
    Shorter chunks take the grouped program's multi-column or tile program.
  - 2 ≤ T < 2,304 elsewhere: the grouped program, chunks of at most 32
    pairs, one plan for the whole prompt.
  - From the switch up: the transient. Both records are decoded whole to
    BF16, then mlx-lm's `gather_mm` arithmetic runs over them and the
    kernels' combine sums the slots. The fit check charges one layer's
    transient (0.51 GiB on Marco-Nano-Instruct).

  A plan of more than 4,096 pairs (512 tokens at k = 8) sorts on the device
  (`experts_radix.plan_wide`: each pair keyed by expert and pair index, so
  any sort gives the one order). Before this, a longer prompt was planned in
  512-token slabs and every expert re-decoded per slab.
- **The stock arm** is mlx-lm's own block. Its per-expert checkpoint
  tensors are stacked into `SwitchGLU` as mlx-lm's `sanitize` stacks them.

`DRINKME_MLX_EXPERTS_GROUPED=0` sends every T ≥ 2 to the transient, and
`DRINKME_MLX_EXPERTS_PREFILL_MIN=N` moves the switch for a run. A bench
record's engine string names the route: `/ experts long` on the M6,
`/ experts grouped` without the long program, `/ experts transient` with the
grouped route off ([the engine string](bench.md#the-engine-string)).

The switch is measured (`bench/moe_grouped_switch_mlx.py`, whole-model
prefill, one forward, the head over the last row, best of three, the arms
alternating in one process; stock in its own process). On the M6 over
Marco-Nano-Instruct's sip pack, 2026-11-01, in tok/s (the tree before the
paired 24-lane tail, which decodes two rows' short last blocks in one step at
24 lanes a thread and changes only the multi-column programs:
`metal/experts_radix.py`, THE 24-LANE TAIL; the final
tree measured 1,368, 3,447, 6,354 and 6,174 at 128, 512, 2,048 and 8,192):

| Prompt tokens | 128 | 512 | 1,024 | 2,048 | 3,072 | 4,096 | 8,192 | 12,288 | 16,384 |
|---|---|---|---|---|---|---|---|---|---|
| long (chunks to 256) | 1,356 | 3,441 | 4,984 | 6,342 | 6,810 | 6,916 | 6,168 | 5,336 | 4,417 |
| grouped, one plan (chunks of 32) | 1,354 | 3,387 | 4,427 | 4,913 | 4,973 | 5,001 | 4,529 | 4,047 | 3,543 |
| transient | 373 | 1,246 | 2,200 | 3,622 | 4,593 | 5,088 | 5,507 | 5,083 | 4,352 |
| stock MLX-LM BF16 | 837 | 2,338 | 3,522 | 4,951 | — | 6,133 | 6,219 | 5,540 | 4,631 |

The long route beats the transient at every length measured, by 1.5% at
16,384, so the long route's switch is 16,384: the last point measured, not
a crossing. The grouped program with chunks of 32 crosses the transient
between 3,072 and 4,096 here. Its switch stays at the 2,304 measured with
512-token slabs, for the Macs without neural accelerators, where nothing has
been measured. Before the one-prompt plan and the long program (the code
before this change, same M6 and pack), the grouped program levelled off near 3,700
tok/s: 1,343 at 128, 3,361 at 512, 3,777 at 2,048, and at 8,192 the
transient's 5,514.

Against stock, compressed prefill is 1.62× at 128 tokens, 1.47× at 512,
1.42× at 1,024, 1.28× at 2,048 and 1.13× at 4,096. It is level at 8,192
(0.99×) and behind at 12,288 (0.96×) and 16,384 (0.95×). Attention, which
the compression does not touch, is a growing share of a long prompt's time.

`drinkme bench --model Marco-Nano-Instruct --runtime mlx` on the M6 (MLX
0.32.2, 153–155 GB/s read), 2026-11-01, the two trees interleaved in one
session (before, after, before, after). Before is the code before these
changes; after adds the long route, [the coded tied head](#the-coded-tied-head), the
layer-by-layer decode and the paired 24-lane tail below. The stock arm is
mlx-lm's own `qwen3_moe` over the BF16 checkpoint, run through drinkme's
decode loop, so the layer-by-layer decode speeds it up too:

| | Stock MLX-LM BF16, before | Compressed (sip), before | Stock MLX-LM BF16, after | Compressed (sip), after |
|---|---|---|---|---|
| Decode, tok/s | 98.36 / 98.49 | 105.78 / 106.19 (1.075–1.078×) | 102.30 / 102.56 | 127.32 / 127.39 (1.242–1.245×) |
| Prefill, 512 tokens, tok/s | 2,365 / 2,364 | 3,415 / 3,415 (1.44×) | 2,362 / 2,352 | 3,504 / 3,501 (1.48–1.49×) |
| TTFT, 512 tokens | 0.216–0.217 s | 0.150 s | 0.217–0.218 s | 0.146–0.147 s |
| Read per decode token | 1.205 GB | 0.948 GB | 1.205 GB | 0.855 GB |
| MLX peak in the arm's pass | 19.65 GiB | 10.92 GiB | 19.65 GiB | 10.83 GiB |

The twin arm went from 102.11 / 100.79 to 107.41 / 107.52 tok/s. Two more
runs of the after tree alone gave compressed 127.90 / 127.73 against stock
103.67 / 103.57 (1.233–1.234×). Weights are 16.00 GB stock and 11.40 GB in
the pack.

Where a compressed decode step's time went before
(a one-off timing script, not in the tree, that replaces one part at a time; 9.13 ms a
token): the experts call 3.58 ms (127 µs a layer against an 88 µs read
bound), the router 0.38 ms, and the rest 5.2 ms, of which the raw tied head
read 0.31 of the step's 0.95 GB. After, the same timer reads 7.53 ms: the
experts call 3.22 ms, the router 0.31 ms, the rest 4.0 ms. An in-process
A/B before the paired 24-lane tail (a one-off script, not in the tree; best of five, a short
prompt, 96 tokens) gives the coded head's and the layer-by-layer decode's
shares; the tail then took the bench from 124.5–124.8 to 127.7–127.9 tok/s:

| Compressed arm | tok/s |
|---|---|
| Raw head, one graph per step (before) | 110.20 |
| Coded head | 118.21 |
| Layer-by-layer decode | 120.48 |
| Both | 130.17 |

The stock arm's layer-by-layer A/B was 104.07 → 108.35. The greedy tokens
were the same in every arm of each A/B.

- **The layer-by-layer decode.** `last_row_logits` hands the graph to the GPU
  every two layers (`mx.async_eval`), so the host builds the next layers
  while the GPU runs the last ones. Its loop restates `Qwen3Model.__call__`;
  `Qwen3MoeModel.__call__` is the same forward, so `qwen3_moe` takes it now.
  The ops and their order are unchanged, so are the bits. The compressed arm
  gains more than stock because its layers have more launches for the host
  to build.
- **The experts call** is small at this model's shapes: 8 experts of
  768 × 1024 and 1024 × 384 a layer. Before, its 384-wide down rows decoded
  at about 94 GB/s against gate and up's 146: two rows' 384-lane tails shared
  one SIMD step, a quarter of it idle. They now decode at 24 lanes a thread,
  every thread busy (`experts_radix`'s T24P). Decode's down and combine on
  layer 14 went from 70.3 to 63.3 µs and the whole call from 139.5 to
  132.9 µs, 1.15× `SwitchGLU` at one token (`bench/moe_experts_mlx.py
  --sweep`). More row pairs a threadgroup for the down launch measured no
  gain (70.9 µs at 2, 72.7 at 4, 77.7 at 8).

The semantic gate is `bench/moe_agreement_mlx.py`, the torch MoE gate's
protocol. It uses the 32 committed prompts and stock's 256-token greedy
continuations, teacher-forced as decode serves: each prompt prefilled in one
forward (the 8 recall prompts, 2,475–2,498 tokens, on the long route), then
one token at a time. On Marco-Nano-Instruct, 2026-11-01, with every change
above:

| Config | Mean KL | Top-1 | Worst prompt |
|---|---|---|---|
| Floor A: stock over prompt and continuation in one forward | 4.27e-3 | 98.27% | chat-4 7.5e-3 |
| Floor B: the twin (drinkme's router and experts launches over the BF16 bytes) | 1.02e-2 | 97.47% | recall-1 3.5e-2 |
| Compressed | 1.06e-2 (1.03× floor B) | 97.42% | recall-6 4.5e-2 |

Two baselines. Floor A is MLX-LM's BF16 against itself; floor B is
drinkme's router and experts kernels over the uncompressed weights. The
compressed model passes when its mean KL is at most 2× floor B's, its top-1
is within 0.5 points, and no prompt exceeds 10×. It scored 1.03× floor B, so
compression adds almost nothing. Its distance from floor A (2.5×, the twin's
2.4×) comes from the router and combine arithmetic, which floor B shares.
The gate moves between runs whose sum orders differ: before the paired
24-lane tail (the same day), floor B
was 1.11e-2 and 97.38% and compressed 9.95e-3 (0.89×) and 97.51%; before all
of these changes (2026-10-30), floor B 9.96e-3 and 97.44%, compressed
9.50e-3 (0.95×) and 97.41%, 2.2× floor A. A free greedy run of all 32
prompts, 96 tokens each, read as coherent text and code.

### The Qwen3.5 MoE and Nemotron on Metal

Two of the torch runtime's other three MoE families run on the mlx runtime
too, over the same expert records and the same experts kernels as
`qwen3_moe` (`serving/experts_mlx.FAMILIES`); the Qwen4 preview
(`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`) are refused, since mlx-lm
has no model for them:

- **The Qwen3.5 MoE** (`qwen3_5_moe`: Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B).
  The loader builds mlx-lm's `qwen3_5` text model, the
  [hybrid family's](#the-hybrid-family-on-metal) trunk with a sparse block in
  every layer, and swaps each block for drinkme's. The router is the
  `qwen3_moe` launch, renormalised always, as transformers'
  `Qwen3_5MoeTopKRouter` is. The shared expert rides in the records as their
  last slot ([the shared expert](pack-format.md#expert-records)) and is slot
  k + 1 of every launch, weighted by BF16(sigmoid) of the block's
  `shared_expert_gate`. The k + 1 products are summed in FP32 and rounded
  once, the torch fused route's arithmetic; mlx-lm rounds the routed sum
  before adding the shared product. A shared expert whose width is not the
  routed experts' stays mlx-lm's own MLP beside the records, added as mlx-lm
  adds it. The checkpoint's MTP head is a decoder layer with the family's
  sparse block, which the mlx head does not build: it is declined by name,
  and `auto` speculation falls back to n-gram lookup.
- **Nemotron 3.5** (`nemotron_h`: NVIDIA-Nemotron-3.5-Lightning-30B-A3B).
  The loader builds mlx-lm's `nemotron_h` (Mamba-2, attention and MoE
  layers; the Mamba-2 mixers on mlx-lm's own `ssm`) under the checkpoint's
  `backbone.*` names, every tensor at its stored dtype; the pack's `model.*`
  names map onto them. The router is one launch
  ([`metal/router.py`](../src/drinkme/metal/router.py), `sigmoid_topk`): FP32
  logits over FP32 copies of x and the weight, sigmoid, the k best of score +
  the FP32 correction bias in descending order (the lower id first at a tie),
  the unbiased scores normalised and scaled, FP32 weights. That is
  `moe_router.stable_sigmoid_forward`; mlx-lm takes BF16 logits and an
  unordered top-k. The experts are relu² over the non-gated up record, and
  the combine keeps each slot's y × w in FP32, as torch promotes BF16 y times
  FP32 w (`experts_radix`'s WF32 form). The shared MLP is mlx-lm's, on the
  block's input, its Linears packed. A group-limited router (`n_group` > 1)
  is refused by name. Speculation decodes serially under every proposer
  (`mtp_mlx.no_rewind`, the torch rule): the verify rewinds GatedDeltaNet
  state only, not Mamba-2's.

The stock arm is mlx-lm's own block in both families: the Qwen3.5 MoE's fused
3D experts split into `SwitchGLU`, Nemotron's per-expert tensors stacked into
`SwitchMLP`'s `fc1` and `fc2`, as mlx-lm's `sanitize` does.

**These two families were checked on partial models.** Neither the Qwen3.5
MoE (71.9 GB BF16) nor Nemotron (65.8 GB) fits a 32 GB Mac next to its BF16
reference, so each check used 2 or 3 real layers of the released checkpoint
plus the real embedding, head and final norm:

| Slice | Layers | BF16 | sip pack |
|---|---|---|---|
| Qwen3.6-35B-A3B@995ad96e | 2 (GatedDeltaNet) and 3 (full attention), both MoE, and the vision tower | 6.29 GB | 4.5 GB, 120 radix tensors (4 expert records of 257 slots), 11.271 bpw weighted |
| Ornith-1.5-35B-A3B@10fbf86f | the same layers | 6.29 GB | 4.5 GB, 11.271 bpw weighted |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24 | 0 (Mamba-2), 1 (MoE), 5 (attention) | 4.13 GB | 3.0 GB, 9 radix tensors (2 expert records), 11.377 bpw weighted |

Each slice was cut from the model's self-contained pack, whose rebuilt shards
hashed to the Hub's published SHA-256 (its `upstream-verified.json`): the
tensors' bytes come from the same `upstream._Pack` path, so they are the
release's bits. Each slice was then packed fresh by `drinkme pack` on the CPU
and shipped with `rsync -c`. The slicer was a one-off script, not in the
tree. A slice's text is not meaningful, but its logits are the real layers'
arithmetic.

On the M6 (MLX 0.32.2, mlx-lm 0.31.3), 2026-11-01, every check passed:

| Slice | `drinkme verify` | twin bitpin (every radix tensor vs the CPU oracle) | experts bitpin (`bench/moe_experts_bitpin_mlx.py`) |
|---|---|---|---|
| Qwen3.6 | 120 files | 120/120 | 458 cases, 0 mismatched (the shared slot in every launch) |
| Ornith | 120 files | 120/120 | 458 cases, 0 mismatched |
| Lightning | 9 files | 9/9 | 233 cases, 0 mismatched (relu², FP32 weights at T = 1 and 8) |

Each bitpin's `--selftest` failed as it must.

The semantic gate (`bench/moe_agreement_mlx.py`, the protocol above: 32
prompts × 256 positions, stock mlx-lm's greedy continuation teacher-forced):

| Slice | Floor A (stock, one forward) | Floor B (the twin) | Compressed | Compressed, transient | Verdict |
|---|---|---|---|---|---|
| Qwen3.6 | 3.56e-4, 97.79% | 6.18e-4, 97.09% | 6.20e-4, 96.85% (1.003× floor B) | 6.20e-4, 97.00% (1.003×) | PASS; 1.74× floor A |
| Ornith | 3.61e-4, 97.81% | 6.59e-4, 97.31% | 6.75e-4, 96.90% (1.025×) | 6.76e-4, 96.94% (1.027×) | PASS; 1.87× floor A |
| Lightning | 7.51e-4, 98.10% | 4.78e-4, 98.67% | 4.87e-4, 98.82% (1.018×) | 4.87e-4, 98.78% (1.018×) | PASS; 0.65× floor A |

The entries are pooled mean KL and top-1. The twin carries drinkme's router
and combine arithmetic over the BF16 bytes, so its distance from stock is the
router's and the combine's, not the compression's; compressed is within 3%
of it on every slice.

**Against the torch runtime's arithmetic.** The agreement gate holds the
compressed arm to stock mlx-lm, so it cannot see an mlx-lm trunk that departs
from transformers. A cross-check (one-off scripts, not in the tree) ran
drinkme's torch stock arm on a Linux machine's CPU over each slice:
transformers' tree, the stable router, and the GatedDeltaNet recurrences as
their torch references. It covered 8 of the agreement prompts, cut to 512
tokens, and the head over the last 64 positions. On the M6, both mlx arms ran
the same ids in one forward:

| Slice | Stock mlx-lm vs torch, mean KL | Compressed vs torch |
|---|---|---|
| Qwen3.6 | 1.98e-3 | 1.84e-3 |
| Ornith | 1.73e-3 | 1.59e-3 |
| Lightning | 9.17e-4 | 9.97e-4 |

**The switch** (`bench/moe_grouped_switch_mlx.py` over the slices, values in
`metal/route.py`):

- With the long program, the Qwen3.5 MoE is level with the transient at
  16,384 tokens (0.952 of the transient's time on Qwen3.6, 1.004 on Ornith),
  so its switch is 16,384 as for `qwen3_moe`.
- Nemotron's long route is level from 10,240 tokens, and the transient is
  ahead from 14,336 (1.007), its switch.
- With chunks of 32 (the table for Macs without neural accelerators), the
  transient catches the grouped program at 4,096 on Qwen3.6 and between
  4,096 and 6,144 on Lightning. Those are the M6's tile-program numbers; such
  a Mac has not been measured.

**Speed on a slice is indicative only.** A slice's head is a far larger share
of a step than in the model, and two or three layers say little about the
other 38 or 49. Against stock mlx-lm BF16 on the same slice, through drinkme's
decode loop (a one-off script, not in the tree: 96 greedy tokens, best of 5), and the
same switch bench for prefill:

| Slice | Decode, stock / twin / compressed (tok/s) | Prefill 512, stock / compressed | Prefill 4,096 | Prefill 16,384 |
|---|---|---|---|---|
| Qwen3.6 | 118.6 / 119.2 / 169.3 | 11,434 / 16,751 | 27,399 / 29,925 | 25,852 / 25,605 |
| Ornith | 118.6 / 119.1 / 169.2 | 11,484 / 16,514 | 27,153 / 29,922 | 26,658 / 24,467 |
| Lightning | 147.9 / 148.6 / 210.2 | 8,615 / 13,859 | 21,053 / 21,906 | 22,354 / 20,800 |

Neither model has run whole on a Mac, so neither has a published number on
this runtime.

### The coded tied head

A pack holds no embedding table: an embedding is a lookup, and a tied
`lm_head` is the same table ([pack format](pack-format.md)). On a tied model
the decode step's head GEMV therefore read the raw table: 0.31 GB of the
0.95 GB a Marco-Nano-Instruct step reads on the compressed arm.

The fused path codes that table at load with the pack's own codec and
profile (`serving/engine_mlx.py`, `code_tied_head`): the native encoder,
then the CPU decode of the streams checked equal to the table's bits before
the raw table is dropped. The head is then a `RadixLinear` over the coded
table, on the same routes as every packed Linear (the M = 1 GEMV at decode
and on a prompt's last row). The lookup decodes the rows the ids name
(`dense_radix.decode_rows`), so it returns the table's bits exactly. The
pack is not touched.

On Marco-Nano-Instruct the table codes to 11.24 bits a weight, 218.6 MB
against 311.2 MB raw, in 1.0 s at load on the M6. A device check
(a one-off script, not in the tree) decoded all 151,936 rows through the lookup's
kernel and the dense decode, and a permuted gather, and each equalled the
shard's bytes (sha256 273150d7b9e0d63b). The head's logits are the radix
GEMV's sum, not `mx.matmul`'s, so the change is judged by the semantic gate
below, never by token identity. MLX's active memory falls by 0.09 GiB, but
the process's RSS after the load was 14.37–15.55 GiB in three bench runs
against 13.83–14.31 before: the encoder's freed CPU-side temporaries (the
table's copy, its streams) still counted. The fit check does not charge
them.

`DRINKME_MLX_CODED_HEAD` sets it: unset, the families it was measured on
(`qwen3_moe`); `1`, every tied model on the fused path; `0`, none. Without a
native encoder (no C++ compiler) the head stays raw and the load says so. A
bench record's engine string ends `/ head radix` when the compressed arm's
head was coded. The dense tied Qwen3 models (0.6B, 1.7B, 4B) have not been
measured with it, so they keep the raw head by default.

Not on this runtime yet:

- the MTP head of an MoE checkpoint (the Qwen3.5 MoE's is a decoder layer
  with the family's sparse block; it is declined by name and speculation
  falls back to n-gram lookup);
- Nemotron's group-limited router (`n_group` > 1; both Nemotron 3.5
  checkpoints have 1), refused by name, and Bolt-74B-A9B, whose per-layer
  expert counts (`block_configs`) mlx-lm 0.31.3's `nemotron_h` does not build;
- the Qwen4 preview (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`): mlx-lm 0.31.3 has no model for them;
- a model larger than memory (Qwen3-30B-A3B on a 32 GB Mac would need its
  experts streamed from disk);
- a llama.cpp Metal ruler.

Qwen3-30B-A3B-Instruct-2507 takes this code on a Mac whose memory holds its
43 GB pack. It has not been run there.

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

The 1.3.0 Mac checks, each run the same way on the Mac:

- `bench/radix_tile_bitpin_mlx.py`: the tile kernel against its raw-BF16
  twin bit for bit and the float64 bound, on each backend this GPU runs;
  `--selftest` must report FAIL.
- `bench/moe_experts_bitpin_mlx.py`: the experts kernels over a real pack's
  expert records against their raw twin bit for bit; `--selftest` must
  report FAIL.
- `bench/moe_agreement_mlx.py`: the MoE parity gate on the mlx runtime.
- `bench/mlx_prefix_cache.py`: the prefix cache on a real pack.
- `tests/test_metal_experts.py`, `test_metal_gate.py`, `test_metal_radix.py`,
  `test_metal_route.py`, `test_metal_tile.py`, `test_metal_router_nan.py`,
  `test_metal_mma_cache.py` and `test_experts_mlx.py`: the kernels and routes
  on toys; they skip without Metal.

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
- Ornith-1.5-9B (`sip`, packed on the M6): `drinkme verify --upstream`
  matched all four shards; `bench/mlx_twin_bitpin.py` found all 311 radix
  tensors bitwise the CPU oracle and its `--selftest` reported FAIL; and
  `bench/serve_dialect_smoke.py` held on all six probes with MTP on.
- The tile kernel: `bench/radix_tile_bitpin_mlx.py` passed 66 cases on both
  backends at every M from 3 to 32, and its `--selftest` reported FAIL. With
  the tile route off, `bench/mlx_route_identity.py` found RadixLinear's
  outputs byte-identical to the previous release's code on every distinct
  Qwen3.5-9B and Qwen3-4B tensor shape at M = 1 to 33, inside and outside a
  speculative cycle (1,122 cases). With it on, only M = 3 to 32 differed.
- `bench/radix_tile_timing.py`, the sip tile against MLX-LM's BF16 matmul
  over one layer's Linears, each weighted by how many the layer holds:

  | Model | 3 rows | 4 | 5 | 6 | 8 | 16 | 32 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Qwen3.5-9B | 1.24× | 1.22× | 1.19× | 1.30× | 1.35× | 1.79× | 1.50× |
  | Qwen3-8B | 1.20× | 1.17× | 1.16× | 1.26× | 1.30× | 1.70× | 1.44× |
  | Qwen3-4B | 1.15× | 1.14× | 1.15× | 1.19× | 1.23× | 1.69× | 1.43× |

  Over the same layers the multi-column kernel ran 1.14 to 1.19× at 3 rows,
  0.98 to 1.07× at 4 and 0.63 to 0.64× at 8, and the dense arm 0.36 to
  0.48× at every M. The `simdgroup_matrix` backend ran 0.95 to 1.29×; the
  gulp tile ran 0.94 to 1.47×.
- `bench/moe_grouped_tile.py`, 128 experts at the Qwen3-30B-A3B expert shapes
  cut from Qwen3-1.7B's MLP, every expert at m rows: the grouped sip tile ran
  1.78 to 2.44 times MLX's `gather_mm` on the stacked gate and up projection
  and 1.48 to 1.94 times on the down projection for m = 1 to 8. The grouped
  multi-column kernel fell below `gather_mm` at m = 8 (gate and up) and from
  m = 4 (down).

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

- Qwen3-0.6B, 14B and 32B, Qwen3.8-27B and Qwen3-30B-A3B on a Mac.
- MoE on a Mac without neural accelerators: every MoE measurement here is
  the M6's, and so is every other 1.3.0 Mac feature (the tile kernel, the
  prefix cache, Ornith-1.5-9B).
- The 1.3.0 dependency set on a Mac: no Mac run used transformers 5.26 or
  toks.
- Any whole Qwen3.5 MoE or Nemotron model on a Mac: their gates ran on
  slices ([the Qwen3.5 MoE and Nemotron](#the-qwen35-moe-and-nemotron-on-metal)).
- The tile kernel on a Mac without neural accelerators (the M4): its
  `simdgroup_matrix` backend has passed its gate only on the M6, and the tile
  route stays off there by default.
- The Metal cost of re-allocating after `mx.clear_cache()`.
- Sleep/wake, rope scaling, image input and persisted prefix slots do not
  exist on the mlx runtime ([limitations](#limitations)).
