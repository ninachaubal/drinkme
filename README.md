# drinkme

drinkme is a local LLM server that runs BF16 models from losslessly
compressed weights. It stores each weight's exponent in fewer bits, about
11.3 bits per weight instead of 16, and its GPU kernels rebuild the exact
BF16 values inside the matrix multiply. Nothing is quantized: every packed
weight restores to the checkpoint's bits. Smaller weights help in two ways:

- **Bigger models fit.** Weights take about 27% less memory (the KV cache and
  runtime buffers are not compressed). Qwen3.8-27B (54.7 GB in BF16) runs on
  a 48 GB L40S, Qwen3-8B on a 16 GB RX 7600 XT, and the MoE Qwen3-30B-A3B
  (61.1 GB) on the L40S, where none of them fits uncompressed.
- **Decode can be faster.** Generating a token reads every weight once, so
  where memory bandwidth sets the decode rate, reading fewer bytes raises the
  ceiling, by up to about 1.4×. Measured against an uncompressed BF16
  baseline on the same machine (drinkme's own BF16 path; MLX-LM's on a Mac):
  1.06–1.19× on Strix Halo for dense models of 8B and up, 1.21–1.28× for MoE
  models there, 1.21–1.42× on Apple M4 and M6, and 1.08–1.27× on an L4 and
  an L40S.

It is not faster everywhere. On A100 and H100 cards, whose HBM bandwidth is
high, rebuilding the weights costs more than the bytes it saves: decode runs
at 0.52–0.80× BF16, and the reason to use drinkme there is fit. The RX 7600 XT
ran models up to 4B at 0.85–0.98×. Prefill is usually slower than BF16.
Numbers: the [results site](https://drinkme.petrichor.wtf) and the
[changelog](CHANGELOG.md).

The server speaks OpenAI Chat Completions, Responses and Anthropic Messages,
with tool calls, [image input](docs/serve.md#image-input) on six vision
models, [video input](docs/serve.md#video-input) on Qwen3.8-27B and
MiMo-V2.6-Distill-Qwen-9B, speculative decoding and a prefix cache.

## Quick start

drinkme runs on Linux with an NVIDIA or AMD GPU, and on Apple silicon Macs.
Start with Git, Python 3.12+, uv, and a C++ compiler for packing (`c++`,
`g++` or `clang++` on PATH; serving an existing pack needs none). uv's
installer is at [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/).
For the compiler: `sudo apt install g++` (Debian/Ubuntu), `sudo dnf install
gcc-c++` (Fedora), `sudo pacman -S gcc` (Arch), `xcode-select --install`
(macOS).

```sh
git clone https://tangled.org/ninachaubal.com/drinkme
cd drinkme
uv sync                          # the base packages; no PyTorch yet
uv run --no-sync drinkme serve   # detects the GPU, installs PyTorch (or MLX) for it, picks a model
```

The GitHub mirror, `https://github.com/ninachaubal/drinkme`, clones the same
tree.

`uv sync` installs only the base packages. The first `serve` detects your GPU,
installs the PyTorch build for it (MLX on a Mac) into the same `.venv`, and
checks that it runs before serving. A later plain `uv sync` would remove that build
again, so from then on start drinkme with `uv run --no-sync drinkme …`, or
activate the environment (`source .venv/bin/activate`) and run `drinkme …`.
The first install reaches PyPI, github.com (the toks tokenizer wheels), and on
AMD either rocm.nightlies.amd.com (Strix Halo) or download.pytorch.org (other
AMD targets); models and packs come from the Hugging Face Hub.

With no `--model`, `serve` proposes the largest model that fits this machine
and asks before it downloads anything (`--yes`, or a stdin that is not a
terminal, accepts the proposal). It then fetches that model's **pack**,
the compressed model directory drinkme serves from, and listens at
`http://127.0.0.1:3215`:

| Client API | Base URL | Endpoints |
|---|---|---|
| OpenAI-compatible | `http://127.0.0.1:3215/v1` | `/v1/chat/completions`, `/v1/responses`, `/v1/models` |
| Anthropic-compatible | `http://127.0.0.1:3215` | `/v1/messages`, `/v1/messages/count_tokens` |

Model IDs, API keys, a first request, and recipes for Codex, pi and turning
Qwen3 thinking off: [Clients](docs/clients.md).

If the first run stops instead: `uv run --no-sync drinkme bootstrap --dry-run`
prints the install plan without installing anything; `DRINKME_NO_AUTO_DEPS=1` leaves the
accelerator packages to you ([hardware](docs/hardware.md)). With no supported
GPU, drinkme can only serve on the CPU, which is slow; on Linux the PyPI wheel
it installs then is a CUDA build, so `serve` refuses to start until you set
`DRINKME_DEVICE=cpu` to confirm. Operating systems other than Linux and macOS,
Windows included, are untested.

## What runs

| Hardware | Tested on | Notes |
|---|---|---|
| NVIDIA (CUDA) | L4, A10, A10G, L40S, A100, H100 | Dense models (kernel launch rows measured on all but the A100). MoE defaults (fused kernels, grouped prefill) and the Qwen4 preview (Qwen4-35B-A3B, mapped n-gram table) on the A100 only; no MoE pack has run on an H100. Compressed decode is slower than BF16 on the A100 and H100 |
| AMD (ROCm) | Strix Halo (gfx1151), RX 7600 XT (gfx1102) | Strix Halo: dense, vision and MoE models, the fused decode kernels, the Qwen4 preview. RX 7600 XT: dense models. Other gfx targets: [ROCm](docs/rocm.md#install-lanes) |
| Apple silicon (MLX) | M4 24 GB, M6 32 GB | Dense Qwen3 and the Qwen3.5 / Qwen3.8 text models. MoE: Marco-Nano-Instruct run whole on the M6; the Qwen3.5 MoE and Nemotron 3.5 checked on 2–3-layer slices, as neither fits a 32 GB Mac. Speculation (not on Nemotron) and an in-memory prefix cache; no image input; the Qwen4 preview is refused ([Apple silicon](docs/metal.md)) |

The menu ([models](docs/models.md), [hardware](docs/hardware.md)):

- **Dense:** Qwen3 0.6B to 32B, Qwen2.5-72B, gemma-4-31B-it,
  Muse-Glimmer-30B, granite-4.2-8b.
- **Hybrid DeltaNet (the Qwen3.5 architecture):** Qwen3.8-27B, Ornith-1.5-9B,
  MiMo-V2.6-Distill-Qwen-9B, ThinkingCap-Qwen3.6-27B.
- **Image input (torch runtime):** Qwen3.8-27B, MiMo-V2.6-Distill-Qwen-9B,
  gemma-4-31B-it, Muse-Glimmer-30B, Ornith-1.5-35B-A3B, Qwen3.6-35B-A3B.
- **Mixture of experts, by name only** (automatic selection does not pick
  them): Qwen3-30B-A3B-Instruct-2507, Marco-Nano-Instruct, Qwen3.6-35B-A3B,
  Ornith-1.5-35B-A3B, NVIDIA-Nemotron-3.5-Lightning-30B-A3B. A decode step
  reads only the routed experts. No MoE pack is published: the first `serve`
  downloads the BF16 checkpoint (16–72 GB) and packs it locally.
- **Preview, text only, torch runtime:** Qwen4-35B-A3B (`qwen4_moe`), by its
  Hub repo name. Served and gated on Strix Halo; packed, verified upstream and
  served compressed on an A100 80 GB with the n-gram table mapped (47.3 GiB
  allocated; its BF16 reference arm does not fit 80 GB).
- **Anything else:** `drinkme check --model org/repo` says from the repo's
  metadata, without downloading weights, whether drinkme can pack it.

## How it works

A BF16 weight is a sign bit, 8 exponent bits and 7 mantissa bits. In a
trained tensor the mantissa is close to random, but the exponents cluster: a
few values cover most weights. drinkme keeps sign and mantissa as one literal
byte and codes the exponent with a per-tensor palette. At the default
compression profile, `sip`, the 7 most common exponents take 3 bits and the
rest escape to a full 8: 11.25–11.37 bits per weight on the published models.
The `gulp` profile reaches about 10.9 bits but decodes more slowly.

At batch size 1 a decode step reads every weight, so reading about 0.72 of
BF16's bytes raises the bandwidth ceiling by up to about 1.39×. The price is
arithmetic: the GEMV kernel rebuilds each BF16 weight in registers before it
multiplies. Where bandwidth is the limit, the trade wins; on HBM cards the
rebuild costs more than the bytes saved. An MoE model's experts are stored as
expert records, so a decode step reads only the rows of the experts each
token is routed to. Prefill multiplies many tokens per weight read, so it is
not bandwidth-bound, and compression usually makes it slower.

**What is exact and what is not.** The pack is exact: every weight decodes to
the checkpoint's bits, which is checked when the pack is written and by hash
when it loads. Serving is not bit-identical to an uncompressed server,
because drinkme's kernels sum in a different order from PyTorch's, so greedy
output can differ where the top two tokens are nearly tied. Each kernel
change is gated on agreement with the uncompressed model
([checks](docs/checks.md)). The full argument, and how the codec relates to
DFloat11, ZipServ and Brian Bell's Split12: [method](docs/method.md); the
encoding: [pack format](docs/pack-format.md).

## Using it

Examples use `drinkme …` in the activated environment; without it, write
`uv run --no-sync drinkme …`.

```sh
drinkme serve --model Qwen3-8B
drinkme serve --model Qwen3.8-27B --ctx 16384
drinkme check --model org/repo
```

`--model` takes a menu name or a Hugging Face repo id. Gated models need the
model's licence accepted on Hugging Face and a token (`HF_TOKEN` or `hf auth
login`).

When the cache has no pack of the model, `serve` downloads a published pack
if one exists (about 73% of the checkpoint's bytes for Qwen3-8B) and checks it
against the SHA-256 the Hub publishes for each checkpoint file ([published
packs](docs/serve.md#published-packs)). Otherwise it downloads the checkpoint
and packs it, which needs disk space for both. Packs are cached under
`~/.cache/drinkme/packs`. A pack is self-contained: besides the compressed
weights it carries the tensors the codec leaves uncompressed (embeddings,
norms, biases), the model configuration and the tokenizer, and it serves with
no checkpoint and no network. Once a model is packed you can delete its
checkpoint from the Hugging Face cache; to use the pack on another machine,
copy its directory ([the embedded checkpoint](docs/pack-format.md#the-embedded-checkpoint),
[source identity](docs/pack-format.md#source-identity)). A pack contains the
model's tensors and tokenizer, so sharing one is redistributing the model,
under the model's licence.

| Option | Purpose |
|---|---|
| `--model MODEL` | Menu name or HF repo; omit it to choose by available memory |
| `--yes` | Accept the automatic choice without prompting |
| `--host HOST`, `--port PORT` | Listen address; default `127.0.0.1:3215` |
| `--ctx N` | Context to allocate; default capped at 8192 tokens. Memory grows with it |
| `--auth TOKEN` | Require a bearer token on `/v1/*`; `/health` stays open |
| `--pack-dir DIR` | Serve the pack in this directory |
| `--no-auto-pack` | Fail when the pack is missing instead of making one |
| `--no-hub-pack` | Pack locally from the checkpoint instead of downloading a published pack |
| `--prefix-slots N` | Conversations to keep cached in accelerator memory; default 1 |
| `--spec MODE` | Speculative decoding: `auto` (default), `off`, `mtp` (the model's own multi-token-prediction head), `ngram`, or `ngram+mtp` |
| `--sleep-on-idle SEC` | Release accelerator memory after an idle period (torch runtime); off by default |

`drinkme serve --help` and the [CLI reference](docs/cli.md) list every
option and environment variable, including generation profiles and context
extension.

**On Strix Halo,** set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before
serving long prompts ([ROCm attention setup](docs/rocm.md#attention-setup)).
Its GPU-visible memory depends on kernel parameters, not only installed RAM
([unified memory](docs/rocm.md#unified-memory-on-strix-halo)).

**Serving the LAN:** `--host 0.0.0.0` listens on every interface. Set
`--auth TOKEN` with it, and `--no-image-urls`, since the server fetches image
URLs a client names.

**Benchmarking:** `drinkme bench --dry-run` prints the plan without
downloading weights; `drinkme bench --model Qwen3-8B` times the uncompressed
model against the compressed one on this machine, in its own decode loop,
and writes a record to `measurements/`. `drinkme publish` posts records to
your own atproto account; it is optional and separate. The results site
shows the published records ([bench and publish](docs/bench.md)).

## Status

**drinkme is experimental.** We test it heavily, and every packed weight is
checked bit for bit against the original checkpoint, but it is early
software. It hasn't had the years of use and hardening behind mature servers
such as llama.cpp and vLLM, so expect rough edges, and please report what
breaks.

**drinkme is developed with AI coding agents.** People direct the work, test
it on real hardware, and review every change before it merges.

What changed in each version is in the [changelog](CHANGELOG.md).

## Documentation

The full index is [docs/README.md](docs/README.md).

- **Running drinkme:** [models](docs/models.md), [hardware](docs/hardware.md),
  [ROCm](docs/rocm.md), [Apple silicon](docs/metal.md),
  [serving](docs/serve.md), [clients](docs/clients.md),
  [speculative decoding](docs/serve-speculation.md),
  [prefix cache](docs/serve-prefix-slots.md), [CLI reference](docs/cli.md).
- **Kernels and performance:** [serving kernels](docs/serve-kernels.md) (CUDA
  and ROCm: which kernels run by default on each GPU, and the switch for
  each), [Metal kernels](docs/metal.md), [method](docs/method.md),
  [bench and publish](docs/bench.md), [developer instruments](bench/README.md).
- **Changing drinkme:** [AGENTS.md](AGENTS.md) (setup, invariants, tests),
  [CONTRIBUTING.md](CONTRIBUTING.md), [architecture and
  vocabulary](docs/architecture.md), [pack format](docs/pack-format.md),
  [checks by change type](docs/checks.md).

## Contributing

Bug reports, measurements from your hardware, and pull requests are welcome.
[CONTRIBUTING.md](CONTRIBUTING.md) says what to include and how to run the tests.

## License and attribution

Copyright © 2026 Nina Chaubal. Licensed under [Apache-2.0](LICENSE).
Model weights remain subject to their respective licenses.
