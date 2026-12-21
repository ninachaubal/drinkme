# Bench and publish

`drinkme bench` measures local inference and writes a record.
`drinkme publish` shares that record on your atproto PDS. Publishing is optional;
benchmarking needs no atproto account or authentication.

Use the [installation instructions](../README.md#quick-start) first. In an
existing environment:

```sh
uv run --no-sync drinkme bench --dry-run
uv run --no-sync drinkme bench --model Qwen3-8B
uv run --no-sync drinkme publish --handle you.example.com
```

On Apple silicon, bench runs the MLX arms over an existing pack
([Apple silicon](#apple-silicon), [Metal](metal.md)).

## `drinkme bench`

A run detects the device, chooses a model, measures device read bandwidth,
and loads each benchmark arm separately. Decode uses 64 greedy tokens: one
untimed warm-up repetition (Triton compile, first touch, allocator growth),
then three timed repetitions, reporting the median and the timed samples
only. `raw.warmup_rep`
records that the warm-up ran; `DRINKME_BENCH_WARMUP=0` opts out and records
`false`. Stock and compressed arms also measure prefill and time to first
token (TTFT), with the same warm-up. Packed tensors must pass a bit-exact
round trip before a record is written.

Records go to `measurements/<model>_<device>_<date>.json` under the current
directory; a record made with a compression profile other than the default
appends it (`…_<date>_gulp.json`). Repeated runs add `_2`, `_3`, and so on. `-o FILE` chooses another
path when `--model` is given; without `--model` it is ignored with a warning,
since a menu run can produce two records. Records follow the [measurement lexicon](../lexicons/README.md).

The model download can be tens of gigabytes. `--model Qwen3-1.7B` selects a
smaller model. Qwen downloads need no login. Gemma is offered only if an HF
HEAD request confirms access using your token; `--no-gemma` skips that check.

`--pack-dir DIR` (with `--model`, torch runtime) times the compressed arm
using an existing pack through the serving loader instead of re-packing in
memory. Before any arm runs, the shared validation code checks the pack without
importing torch and rejects unsupported format versions or checkpoint mismatches.

All arms read the same snapshot. Before loading the tokenizer or models,
`serving.checkpoint.resolve_source` resolves one source commit. With
`--pack-dir`, it uses the pack's bound commit and rejects a pack bound to a
different commit than the menu entry's pinned revision, naming both identities. Otherwise it resolves the menu's revision
once, so a moving Hub ref cannot give different arms different checkpoints.
The record's `model.revision` contains the measured commit, including for
unpinned menu entries such as Qwen3-0.6B, 14B, and 32B.

<a id="local-records"></a>

### Local records

`model.revision` is the resolved hub commit — the 40-hex sha of the one
snapshot every arm loaded — and the lexicon requires it. A checkpoint that is
not a hub snapshot (a local directory) has no commit to name: `resolve_source`
gives it a structural digest (`local-…`, over headers, config and tokenizer
files — not the weight bytes), which identifies it on this machine but lets
nobody else group or reproduce the run. Such a bench still writes its record —
the operator's own numbers — with no `model.revision`, the digest in
`raw.resolved_revision`, and `raw.unpublishable` saying why; the run's last
line says `drinkme publish` will refuse the file. Bench writes without
validating against the lexicon; publish does the refusing.

Metal records are ordinary records: bench on Darwin/arm64 writes one with
`environment.platform` `metal`, `drinkme publish` checks and sends it like any
other, and the results site's aggregator charts it.

### Torch benchmark scope

The CUDA/ROCm harness in [`arms.py`](../src/drinkme/arms.py) runs three module
trees through the same Hugging Face `model.forward`:

| Arm | Implementation | Purpose |
|---|---|---|
| Stock | Raw BF16 weights through drinkme's runtime: the same [DeltaNet recurrence kernel](serve-kernels.md#deltanet-recurrence-kernel) and [narrow GEMV](serve-kernels.md#narrow-gemv) as the other arms, the [stock GEMV](serve-kernels.md#stock-gemv) for every other Linear and, on an MoE model, the [stock experts](serve-kernels.md#stock-experts) route for its experts, no codec — not transformers' eager path | Baseline runtime |
| Compressed | `pack_weight_served` and `swap.make_module`, using the packer's format and the serving kernels | Measure the compressed representation |
| Twin | `RadixTwinLinear`: the uncompressed BF16 weight through the compressed arm's own kernels, with the decode replaced by a load of the raw weight, at the box's twin rows; a raw-fallback tensor is the same `RawLinear` as in the compressed arm; an MoE model's experts the compressed arm served off records, the same routes over their raw BF16 parameters at the box's expert twin rows | The order-matched control: the same kernels, reading raw BF16 |

The results site plots compressed/stock: the stock arm is closest to what a
user runs without drinkme's compression. The twin/compressed comparison
isolates the effect of reading fewer bytes, and stock/twin the effect of
changing kernels; the twin is for tuning and diagnosis, and records carry
its numbers as data. On small models the stock arm is bound by kernel
launches rather than bandwidth, so compressed/stock there includes the
compressed arm's kernels as well as its smaller reads. Bench prints both
ratios, and each arm's fraction of its bandwidth bound (`read_gb_s` over the
bytes one of the arm's decode steps reads, `<arm>_decode_read_gb`), beside
them.

Repeated runs move a little. In the 1.0.0 records from one Strix Halo, each
model's stock arm ran twice, once per compression profile, and every pair
agrees within about 0.5% (the widest is Qwen3.8-27B, 3.90 and 3.92 tok/s).
Other work on the machine moves them more: CPU memory traffic shares the
bandwidth the GPU reads, and lowers the read probe with it. Both arms of one
run share the conditions, so the ratio moves less than either arm's tok/s.

The twin is order-matched: its gemv and multi-column kernels are the
compressed arm's (`RAW=True` in `radix_kernel_gpu._gemv` and
`radix_ops._gemv_mc`), with the same program decomposition, accumulators,
reductions, split-K pass and bias fusion at any one launch schedule. It
runs its M=1 GEMV at the box's own twin rows
([launch schedule](pack-format.md#the-launch-schedule)): the compressed
rows are tuned for the decoder, and on gfx1151 the one-warp whole-row
program they choose reads raw BF16 1.05–1.6× slower than the eight-warp one
the twin rows name. A box without twin rows runs the twin at the
compressed tensor's row, as does `DRINKME_TWIN_SCHEDULE=served`. It routes by M as the compressed module does, and
its dense route is `F.linear` over the raw weight. In the source only the
weight read differs, so the two arms' outputs should be bitwise equal. The
compiler can still treat the twin's smaller loop differently: on a row whose
width is not a multiple of 1024 it may fuse a multiply and an add that the
served kernel keeps apart, which changes the last bits.
[`bench/radix_twin_bitpin.py`](../bench/radix_twin_bitpin.py) checks bitwise
equality on a GPU at every launch-table row and twin row and records a wider
tiles × warps grid; its `--compile` mode compares the compiled kernels on the
CPU. The twin's weight load is capped at the activation load's vector width,
because Triton takes the loop's register layout from its widest vectorized
load and `tl.sum` adds each thread's share in that layout; the
decoder's loads are gathers, so in the served kernel the activation sets it.
At the twin rows the twin is the fastest this kernel reads raw BF16 on the
box, not the fastest BF16 kernel for the device. It is built from the compressed arm's per-tensor codec and profile,
so it runs after the compressed arm. Bench times the twin's decode only.
[`test_bench_arm_wiring.py`](../tests/test_bench_arm_wiring.py) checks that the
compressed arm's tensors match `pack_model` output byte for byte.

The stock arm is drinkme's own eager BF16 forward, its one-row Linear calls
through the box's [stock GEMV](serve-kernels.md#stock-gemv): the fastest
one-row BF16 call drinkme has on the box, which `drinkme serve --stock` runs
too. On gfx1151 that is the twin arm's own Triton GEMV over the raw weight,
faster on every measured shape than `torch.mv` under hipBLASLt and than
PyTorch's default `F.linear`, which goes to rocBLAS at about a quarter of the
wall on small models
([`bench/stock_blas_knobs.py`](../bench/stock_blas_knobs.py) measures the
knobs). There the stock arm and the twin make the same one-row call on every
Linear, and their decode figures agree. On hosts where decode is launch-bound
the stock arm still runs below the bandwidth wall, so compressed/stock is a
ratio against this runtime's BF16 path, not against the fastest BF16 engine
for the device. The raw Linears the
compressed and twin arms hold, a tied `lm_head`, make their one-row call
through the box's [raw GEMV](serve-kernels.md#raw-gemv), the twin
arm's own kernel on gfx1151. For a comparison against another engine, run an
external engine such as llama.cpp at BF16 on the same model
(`bench/llamacpp_bench.py`).

<a id="moe-models"></a>

### MoE models

An MoE model's compressed arm is its pack on disk: `drinkme pack` writes its
experts as [expert records](pack-format.md#expert-records), and bench reads
them through the serve loader with `--pack-dir`. The in-memory arm packs
Linears only, so without `--pack-dir` bench refuses an MoE menu row before
any arm loads, and names the two commands. Each arm's experts:

| Arm | Experts at decode (fewer tokens than the prefill switch) | Experts at prefill |
|---|---|---|
| Stock | the box's [stock experts](serve-kernels.md#stock-experts) route: on gfx1151 the twin's row-group GEMV over the module's own BF16 parameters at the expert twin rows; elsewhere transformers' experts forward (`grouped_mm`) | transformers' experts forward over the same parameters |
| Compressed | `CompressedExperts`: the per-pair row-subset GEMVs over the routed experts' records at one or two tokens, and on gfx1151 for a gated family, and on sm80 for `qwen3_moe`, the [grouped route](serve-kernels.md#moe-experts) from three (a verify's 2–4 rows on a fused module: the union route) | the records decoded to a transient, then transformers' forward |
| Twin | `make_experts_twin`: the compressed routes over the raw BF16 parameters at the expert twin rows | transformers' forward over the raw parameters |

A Qwen3.5 MoE block's shared expert (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B)
is slot k+1 of the experts call in every arm where that call is drinkme's:
the compressed arm's records carry it as their last slot, and the twin and,
under the stock experts route `gemv`, the stock arm copy its three weights
into their `[E+1]` raw records once per layer at load. Under the stock
experts route `transformers` the stock arm keeps transformers' block and its
shared MLP; the routing record's narrow count leaves that MLP's Linears out,
so the arms still route alike.

On gfx1151 the stock and twin arms therefore run the same experts call bit for
bit, as they run the same Linear call. The routing record carries the stock
experts route as `stock_experts` and the engine string as its `stock-experts`
segment ([the engine string](#the-engine-string)). Each arm's decode-read bytes count
k/E of the experts' bytes (k routed of E; for a record, its rows plus its
palette whole; (k+1)/(E+1) of a record that carries the shared expert) and
the router's `[E, H]` weight whole.

Parity for an MoE model is judged by
[`bench/moe_agreement.py`](../bench/moe_agreement.py), not by the near-tie
rule of the dense gates: two correct BF16 forwards of an MoE can pick
different experts at a near-tie in the router, and the hidden state then
moves by more than a few BF16 steps. It teacher-forces 32 fixed prompts on
stock's greedy continuation, one decode step at a time so the experts run
their decode route, and compares KL and top-1 agreement with a BF16 noise
floor measured first (the twin against stock, and transformers' eager
experts against `grouped_mm`). On Qwen3-30B-A3B-Instruct-2507 the compressed
arm's logits equal the twin's at the compressed tensors' own launch rows at
every position, and the gate passes.

On that model on a Strix Halo (gfx1151), three runs of `drinkme bench
--model Qwen3-30B-A3B-Instruct-2507 --pack-dir <pack>` decoded at 25.0–25.1
tok/s compressed, 21.8 twin and 21.5–21.7 stock: 1.15× the twin. The step is
host-bound: of 39.8 ms a token, 17.5 ms remain with every compressed kernel
stubbed (`bench/host_floor.py --pack-dir`), and a step launches about 4,000
kernels (`bench/decode_step_profile.py`). llama.cpp's BF16 GGUF of the same
revision decoded at 27.2 tok/s on its ROCm backend with flash attention
(`llama-bench`, tg64). Prefill there was 319 tok/s compressed against 440
stock, 0.72×: a 512-token prompt runs the transient route in every layer.

On Ornith-1.5-35B-A3B (the Qwen3.5 MoE, its shared expert as slot k+1)
on the same box, two runs decoded at 25.7 and 26.0 tok/s compressed, 22.5
twin and 22.3–22.5 stock: 1.14–1.15× the twin. llama.cpp's BF16 GGUF of the
same revision decoded at 26.7 tok/s there (tg64, flash attention), so the
compressed arm reached 0.97 of it; prefill was 270 tok/s compressed against
373 stock and 532 llama.cpp. 21.5 ms of its 38.65 ms a token is host time.
Its parity gate passes: mean KL
0.906× the twin floor's, top-1 +0.02 pp;
its floors are about three times the 30B's (mean KL 4.6e-3 against 1.5e-3).
Qwen3.6-35B-A3B, the same architecture, decoded at 25.8 tok/s compressed
against 22.6 twin (1.14×) and 26.0 for llama.cpp (0.99 of it), and passes
its gate at 1.22× the twin floor's mean KL, its worst prompt at 8.2× the
floor against the 10× bound.

Those figures predate the [fused decode kernels](serve-kernels.md#fused-decode-kernels),
which take the host's launches out of the step. With them (the default on
gfx1151, every arm alike) a step launches 689 kernels on Qwen3-30B-A3B and
712 on the two 35B-A3B models, where it launched 4,008 and 3,471, and the
same `drinkme bench` decoded at 38.2 tok/s compressed against 31.6 twin and
31.5 stock (1.21× the twin) on the 30B, 39.9 against 32.7 and 32.7 (1.22×)
on Ornith and 39.8 against 32.6 and 32.6 (1.22×) on Qwen3.6, where
llama.cpp's BF16 decoded at 27.3, 26.5 and 26.7 the same day: 1.40, 1.51
and 1.49 of it. Each fusion passed the
parity gate on all three. The step
now waits on the GPU, and the GPU on the weight reads.

On NVIDIA-Nemotron-3.5-Lightning-30B-A3B (`nemotron_h`: Mamba2 mixers,
non-gated experts, a sigmoid router), with the fusions on, three runs
decoded at 36.8–37.3 tok/s compressed against 29.7–29.8 twin and 29.2–29.7
stock: 1.24–1.25× the twin. llama.cpp's BF16 GGUF of the same revision
decoded at 29.5 tok/s (`llama-bench`, tg64, flash attention), so the
compressed arm reached 1.27 of it. Prefill (512 tokens) was 475 tok/s
compressed against 843 stock and 901 llama.cpp, the transient route
decoding 2.55 GB of records a layer. The [Mamba2
prefill](serve-kernels.md#mamba2-prefill) route since then took a
4,096-token prefill's time to first token from 3.55 to 2.75 s compressed and
from 3.11 to 2.30 s stock; at 512 tokens, 501 and 901 tok/s.
A step launches 1,292 kernels; with every compressed kernel stubbed it takes
6.9 of 26.9 ms. Its parity gate passes with and
without the `mamba` fusion and the router GEMV ([fused decode
kernels](serve-kernels.md#fused-decode-kernels)); its floors are about 4.5
times the 30B's (mean KL 6.9e-3 against 1.5e-3), and every arm's logits
equal the twin's at the compressed tensors' launch rows at every position.
With the Mamba2 prefill route
on as well it passes at 1.06× the twin floor's mean KL and −0.06 pp top-1,
the twin at the served rows still equal to the compressed arm at every
position.

A model whose BF16 stock arm cannot be resident on the box is judged
against a full-sequence BF16 reference instead, transformers' forward over
the whole teacher-forced sequence, which differs from a stepwise one by the
prefill path (Mamba2's chunked scan against its recurrence, `grouped_mm`
against the GEMVs) as well as the kernels. `bench/moe_agreement.py calib`
measures that pair on a model that has both: on Lightning the twin stepwise
against the full-sequence forward had mean KL 8.17e-3 and the stepwise
stock reference 7.53e-3, against floor B's 6.93e-3; the compressed arm,
7.72e-3, was 0.94× the twin's. A diagnostic of that form passes at 2× the
pair's mean KL with no prompt above 10×.

The two 35B-A3B models' MTP heads are served ([the Qwen3.5
MoE](serve-speculation.md#the-qwen35-moe)), and a speculative verify runs
its rows through fused pieces of its own
([the speculative verify](serve-kernels.md#the-speculative-verify)), so the
gate runs on that path too: `bench/moe_agreement.py arm --verify-rows M`
feeds the reference continuation M rows at a time through the verify's
trunk forward over serve's cache. At 2, 3 and 5 rows it passed on Ornith
(mean KL 0.98, 0.98 and 1.06× the twin floor's; top-1 −0.16, −0.18 and
+0.06 pp) and on Qwen3.6 (1.16, 1.15 and 1.10×; −0.09, −0.10 and −0.13 pp),
every prompt within 4.7×.

The [grouped experts route](serve-kernels.md#moe-experts) took the
compressed arm's experts below the transient switch, and that switch to
1,280 tokens on Lightning, 2,400 on Qwen3-30B-A3B and 4,864 on the Qwen3.5
MoE. With it on (`bench/moe_grouped_prefill_ab.py`, the bench prompt) the
compressed prefill at 512 tokens went from 500 to 820 tok/s on Lightning,
from 358 to 857 on Qwen3-30B-A3B and from 284 to 983 on Qwen3.6-35B-A3B,
where llama.cpp's BF16 (`llama-bench` b10770, pp512) ran at 900 and 498;
in one `drinkme bench` run on Lightning, 826 compressed against 899 stock,
decode unchanged at
37.9 tok/s. Its gate passed on all three, the stock step pinning the route
off (`DRINKME_EXPERTS_GROUPED=0`) so the reference and floors stay as they
were measured: mean KL 1.10, 1.46 and 1.42× the twin floor's (the fusions on
for both Qwens), 1.08, 1.57 and 1.18× through 6-, 6- and 5-row verifies,
and the twin at the served
rows equal to the compressed arm at every position under the route.

The harness uses its own greedy loop. It does not exercise the server's
sampler, prefix cache, or HTTP path; only the [speculation pass](#speculation)
runs the server's engine. For client-visible timing,
use `drinkme serve` with the [endpoint instruments](../bench/README.md).

<a id="speculation"></a>

### Speculation

On torch, when the checkpoint has an MTP head (on the menu, Qwen3.8-27B,
Ornith-1.5-35B-A3B and Qwen3.6-35B-A3B; MiMo's config names a head but its
checkpoint carries no `mtp.*` tensors),
bench also times decode with speculation on, the way `drinkme serve --spec
mtp` runs it: the checkpoint's head drafts and the model verifies. The pass
runs on each measured stock and compressed arm after that arm's plain
timings, over the same loaded weights, through the server's engine with the
head serve would load for that arm: the raw BF16 head for stock, the pack's
compressed head under `--pack-dir`, and otherwise the same head packed in
memory as `drinkme pack` writes it. Whether there is a head is the server's
own decision (`engines._mtp_head`), not a reading of the config. The pass
times three of [`ngram_gpu_ab.py`](../bench/ngram_gpu_ab.py)'s prompts (an
agent transcript, a chat turn, a code edit; the text is in
[`spec_pass.py`](../src/drinkme/spec_pass.py)), greedy, 256 new tokens, one
untimed warm-up and then three timed repetitions per prompt, with the prefix
cache off and thinking off. Decode tok/s counts the tokens after the first
over the time after the first, so the prompt's prefill is not in it.

The record carries `stock_spec_decode_tok_s_<prompt>` and
`compressed_spec_decode_tok_s_<prompt>` for `agent`, `chat` and `code`, and
`raw.spec` carries the settings, each prompt's hash and token count, and per
arm and prompt the samples and the mean number of drafts each verify step
accepted. Without a head or under `--no-spec`, there are no such metrics and
`raw.spec.skipped` says why. On the MLX runtime the pass runs the same way and
`raw.spec` carries it, but the record publishes none of these metrics.
The twin arm has none, and a stock arm that was not measured has none. The
plain decode metrics are the same with and without the pass.

The two decode numbers come from different harnesses: plain decode is
bench's own 64-token loop on a short prompt, and the speculation pass is the
server's engine at 256 tokens. Compare `compressed_spec_decode_tok_s_*` with
`stock_spec_decode_tok_s_*`, not with `compressed_decode_tok_s`.

<a id="kernel-routing"></a>

### Kernel routing

After each arm's weights are on the device, the harness applies the same
routine `drinkme serve` applies to a loaded model
([`serving/kernel_route.py`](../src/drinkme/serving/kernel_route.py)): the
DeltaNet decode recurrence is bound to FLA's fused kernel when the startup
probe passes, large ROCm prefill convolutions use FLA after their own probe,
a Mamba2 mixer's prefill on ROCm uses FLA's conv and chunked scan after
theirs ([Mamba2 prefill](serve-kernels.md#mamba2-prefill)), raw Linears
below the codec's row threshold use the Triton GEMV, and the raw Linears at
or above it make their one-row call through the box's stock GEMV, or in the
compressed and twin arms through its
[raw GEMV](serve-kernels.md#raw-gemv). `DRINKME_DELTANET_KERNEL`,
`DRINKME_DELTANET_CONV`, `DRINKME_MAMBA_PREFILL`, `DRINKME_NARROW_GEMV`,
`DRINKME_STOCK_GEMV` and `DRINKME_RAW_GEMV` apply to every arm.
The run prints one line per arm, for example `stock arm: deltanet fla,
narrow 96, conv fla`, and a `routing:` summary beside the ratio; each arm's route is
recorded as `raw.<arm>_routing` with `deltanet_kernel` (`fla`, `torch`, or
`none` for a model without DeltaNet layers), `deltanet_conv` (the same three
values for [prefill convolution](serve-kernels.md#deltanet-prefill-convolution)), `narrow_gemv` (false only under
`DRINKME_NARROW_GEMV=0`), `narrow_count`, `stock_gemv` (`linear`,
`mv` or `triton`), `raw_gemv` (`twin` or `stock`), `mamba_prefill` (`fla` or `torch`, present only for a model with Mamba2 mixers: the [Mamba2 prefill](serve-kernels.md#mamba2-prefill)) and, for an MoE model only, `moe_router` (`stable`: the [MoE router](serve-kernels.md#moe-router)) and `stock_experts` (`gemv`, or transformers' experts implementation: the [stock experts](serve-kernels.md#stock-experts) route). The two GEMV fields and `stock_experts` are the box's
modes, the same in every arm: the stock arm holds no codec tensor for the
raw GEMV to apply to, and the compressed and twin arms no BF16 experts module
for the stock experts route.

Arms that route differently produce no record: the run stops with
`drinkme: refusing to write the record`, naming each arm's route, before the differing arm
is timed. A ratio between a stock arm on the torch recurrence and a compressed
arm on the fused kernel would measure the runtime, not the weight read (about
7% on Qwen3.8-27B in maintainer runs). The twin is routed the same way, since its decode figure is
read against both neighbours.

<a id="the-engine-string"></a>

### The engine string

Because the arms route alike, a record has one routing, and the typed
`environment.engine` names it beside the runtime, in one grammar. Slashes
separate segments; each segment starts with its noun, so the string is
greppable by segment. After the version-carrying segments (drinkme, then the
runtime), every kernel segment is `<noun> <impl>[ <version>]`: the
implementation that ran, or `none`, with the version wherever that
implementation has one:

```
drinkme <semver> / torch <version>[+<accel tag>] / deltanet <fla <ver> | torch | none> / conv <fla <ver> | torch | none> / narrow-gemv <triton | torch> / stock-gemv <mv | linear | triton> / raw-gemv <twin | stock> / decode <eager | cudagraph>[ / stock-experts <gemv | grouped_mm | batched_mm | eager>][ / fused <norm | attn | moe | deltanet | mamba>[+...]][ / mamba-prefill <fla <ver> | torch>][ / experts <grouped | pair>][ / qsa <batched | reference>][ / ngram <mapped | device>]
drinkme <semver> / mlx <version>[ / experts <grouped | long | transient>][ / head radix]
```

The runtime version is `torch.__version__` verbatim, accelerator tag included.
The `deltanet` segment is the recurrence kernel every arm ran — fla's fused
Triton kernel with fla's version, the torch recurrence, or `none` for a model
without DeltaNet layers; `conv` is the prefill convolution kernel every arm
ran — fla's time-major Triton kernel with fla's version, the torch conv1d
fallback, or `none`, which must agree with the `deltanet` segment;
`narrow-gemv` is what ran the sub-threshold raw Linears — `triton` for
drinkme's Triton GEMV, `torch` for `F.linear` under `DRINKME_NARROW_GEMV=0`;
`stock-gemv` is the one-row call of the raw Linears at or above the
threshold, every Linear of the stock arm ([stock GEMV](serve-kernels.md#stock-gemv)) —
`mv` for `torch.mv` with hipBLASLt preferred, `linear` for `F.linear` on
PyTorch's default library, `triton` for the twin arm's Triton GEMV over the
raw BF16 weight; `raw-gemv` is the one-row call of the raw
Linears at or above the threshold that the compressed and twin arms hold,
a tied `lm_head` ([raw GEMV](serve-kernels.md#raw-gemv)) — `twin` for the
twin arm's Triton GEMV, `stock` for the `stock-gemv` call; `decode` is the
step path the decode figures ran on: `cudagraph` when every arm replayed a
captured CUDA graph ([CUDA graphs](serve-kernels.md#cuda-graphs)), `eager`
otherwise; `stock-experts`, on an MoE model only, is what the stock arm's
BF16 experts ran ([stock experts](serve-kernels.md#stock-experts)): `gemv`
for the twin's row-group GEMV at decode, or the transformers experts
implementation. A dense record has no such segment. `fused`, only when any
ran, names the [fused decode kernels](serve-kernels.md#fused-decode-kernels)
every arm ran, joined by `+` in the order `norm`, `attn`, `moe`, `deltanet`,
`mamba`; a record without it fused nothing. `mamba-prefill`, on a model with
Mamba2 mixers only, is the mixers' prefill convolution and chunked scan every
arm ran ([Mamba2 prefill](serve-kernels.md#mamba2-prefill)): FLA's kernels
with FLA's version, or transformers' torch references. It is independent of
`deltanet` and `conv`, which stay DeltaNet's. Reading rule: an absent
`mamba-prefill` segment means the model has no Mamba2 mixers; a Mamba
model's record from a drinkme release before the segment existed ran the
torch references; `mamba-prefill none` appears only on records written
between the Mamba2 prefill route's introduction and the segment becoming
Mamba-only (`parse_engine` still reads it). `experts`, on an MoE model only
(after `mamba-prefill` when
there is one, so Qwen3-30B-A3B's string ends `/ decode eager / stock-experts
gemv / fused norm+attn+moe / experts grouped`), is
the route the compressed and twin arms' experts took below the transient
switch ([MoE experts](serve-kernels.md#moe-experts)): `grouped` for the pairs
sorted by expert on the device and each expert's rows decoded once per
chunk of its tokens, `pair` for the per-pair row-subset GEMVs
(`DRINKME_EXPERTS_GROUPED=0`, and every target but gfx1151 and, for
`qwen3_moe`, sm80). An MoE record
without it ran the per-pair GEMVs. Its noun is short because the lexicon caps
the string at 256 characters and the longest a menu model writes, Lightning's with its mamba-prefill segment, runs to 234 with a two-digit minor.
`qsa`, on a `qwen4_exp` or `qwen4_moe` model only, is the route of its QSA (sparse
attention) indexer: `batched` for drinkme's batched indexer
(`serving/qsa.py`), `reference` for transformers' own indexer
(`DRINKME_QSA=reference`).
`ngram`, on a model with a PLE n-gram table only (`qwen4_exp`, `qwen4_moe`)
and last, is where every arm held that table
([Qwen4's n-gram table](models.md#qwen4s-n-gram-table)): `mapped` for a table
read per lookup from the checkpoint file, `device` for a parameter on the
device. Arms
that held it differently write no record: a stock arm loaded with
`--stock-loader from_pretrained` always holds the table on the device, so
beside the other arms under the Linux default such a run needs
`DRINKME_NGRAM_TABLE=device`. Reading rule: a string without the segment is a
model without the table, or a Qwen4 record written by a 1.3.0 development
build before the segment existed, which held the table on the device unless
that run set `DRINKME_NGRAM_TABLE=mapped` (the record does not show the
setting). Qwen4-35B-A3B, not a menu model, writes at most 250 characters with
the segment and a two-digit minor, and 238 with the routes it took on gfx1151
(`... / stock-experts gemv / fused moe / experts pair / qsa batched / ngram
mapped`).
Records written before
the decode segment existed have seven segments and decoded eager. A run whose arms took different step paths
(a capture that failed on one arm only) is written locally, marked
`raw.unpublishable`, and refused by `drinkme publish`.
For example, `drinkme 1.0.0 / torch 2.12.0a0+rocm7.13.0a20260411 / deltanet
fla 0.5.2 / conv fla 0.5.2 / narrow-gemv triton / stock-gemv triton /
raw-gemv twin` is a hybrid model on fla's kernels under ROCm on gfx1151; `drinkme
1.0.0 / torch 2.12.0+cu128 / deltanet none / conv none / narrow-gemv triton /
stock-gemv linear / raw-gemv stock` a dense model under CUDA; `drinkme 1.3.0 / torch
2.12.0a0+rocm7.13.0a20260411 / deltanet none / conv none / narrow-gemv triton / stock-gemv
triton / raw-gemv twin / decode eager / stock-experts gemv / fused norm+attn+moe / experts grouped`
is Qwen3-30B-A3B on gfx1151, and `drinkme 1.3.0 /
torch 2.12.0a0+rocm7.13.0a20260411 / deltanet none / conv none / narrow-gemv triton / stock-gemv triton /
raw-gemv twin / decode eager / stock-experts gemv / fused moe+mamba / mamba-prefill fla 0.5.2 / experts grouped` is
NVIDIA-Nemotron-3.5-Lightning-30B-A3B on gfx1151. The segments are composed
from `raw.<arm>_routing` by `bench.engine_string`; `bench.parse_engine`
inverts them, refuses a `deltanet`/`conv` disagreement on whether DeltaNet
layers exist, and rejects anything outside the grammar. The MLX arms are not
routed (both routes are torch concepts), so the mlx form names the runtime
(`environment.platform` says `metal`) and, on an MoE model only, the
`experts` segment: `grouped`, `long` or `transient`, the route the compressed
and twin arms' experts took below the transient switch, which the two arms
must agree on (docs/metal.md, "MoE on Metal"); `long` is the grouped route
with the long program, chunks of up to 256 pairs on a GPU with neural
accelerators. Last, `head radix` says the compressed arm's tied embedding
table was coded at load and its head ran the radix GEMV (docs/metal.md, "The
coded tied head"); without it the head was the raw table's matmul, as in every
earlier mlx record. `drinkme 1.3.0 / mlx 0.32.2 / experts long / head radix`
is Marco-Nano-Instruct on an M6. Within a major version, new
segments may be appended to the end of either form; existing segments do not
change meaning.

### Host load

Other work on the host slows the arms unevenly. On an APU the CPU and GPU
share one power budget and one memory bus, and a small model's decode waits
on the host's kernel launches. Bench records the host's 1-minute load
average before and after each arm's timed passes, with the CPU count, as
`raw.host_load`, and prints them under the ratios. When an arm was timed
with the load above a fifth of the CPU count, the summary adds a warning; the
record is still written. On a 32-thread Strix Halo the line is 6.4:
runs at or under it were within 3% of a quiet run on every arm, and Qwen3-8B
runs at loads of 11–27 lost 11–17% on the compressed arm against 2–10% on the
twin and under 6% on stock, so a ratio from a busy host is biased against
compression.
The comment above `probe.HOST_LOAD_WARN_PER_CPU` lists the runs. For a
comparable record, stop other work and run again.

On a rented NVIDIA card the host matters even when it is idle. An eager decode
step on an HBM card waits on kernel launches (an H100 ran Qwen3-8B's stock
step in 18.9 ms against a 4.9 ms bandwidth bound), so the host CPU sets the
eager arms' speed: one L40S ran the 8B's stock arm at 29.81 and 39.72 tok/s
in two containers twelve minutes apart, and the slow run's container saw 21
CPUs where the fast one's saw 32. Bench records the host CPU as
`raw.host_cpu` (vendor, family, model and stepping from `/proc/cpuinfo`; a
sandbox such as Modal's leaves `cpuInfo` as `unknown` but keeps these) and,
on NVIDIA, nvidia-smi's clocks, power and clock-event reasons before and after
each arm's timed passes as `raw.gpu_state`, and prints both under the ratios.
Compare eager records across containers only with the same host CPU; a
graph-mode record (`decode cudagraph` in the engine string) is far less
sensitive to the host.

<a id="the-served-ruler"></a>

### Server timing

Server measurements use the default prefix cache and slot count and state the
`--ctx` value. This includes per-token [cache overhead](serve-prefix-slots.md)
that `drinkme bench`'s forward loop does not measure.

Label any changes to serving defaults, including disabling the cache.
[`bench/serve_drive.py`](../bench/serve_drive.py) enforces
this by default: it reads the running server's `/health` and refuses to
record a run whose prefix cache is off unless `--allow-cache-off` is passed,
in which case the label gets a `-cache-off` suffix. It refuses a server with
the [suffix cache](serve.md#suffix-cache-reuse) on, whatever
the flags, and `drinkme bench` builds its engine with it off: records are
taken on the default configuration, and it is off by default.

### Loaders

All three BF16 arms default to streaming: build the module tree on the meta
device, read one checkpoint tensor, install it on the device, and release the
host copy before reading the next. The compressed arm packs each eligible
Linear as it arrives; the twin installs its BF16 replacement. Embeddings,
norms, biases, and ineligible weights use the shared checkpoint walker.
Tied weights are re-tied, and computed buffers are created by the module.
A vision model is measured with its vision tower, as `drinkme serve` holds
it: all three arms build the tower (`arms._TOWER_BY_DEFAULT`), so the weights
and resident figures and both bits-per-weight figures include it. The record
says so in `raw.vision_tower_included`, and a `--pack-dir` record carries the
pack's `vision` block as `raw.pack.vision`.

On unified memory this limits host loading overhead to one tensor beyond
resident weights. `--stock-loader from_pretrained` selects the alternative
stock loader, whose measured loading transient is approximately twice the
model's resident size on unified memory. Its fit check uses that larger charge.

CPU tests compare logits bitwise between the streaming loaders and the
whole-model ones (transformers' `from_pretrained`; `load_cpu` + `swap_linears`):
[`test_stock_stream_loader.py`](../tests/test_stock_stream_loader.py) and
[`test_stream_compressed_arms.py`](../tests/test_stream_compressed_arms.py).
These cover tied heads, shards, biases, computed buffers, and wrappers with
a vision tower. GPU correctness still requires hardware acceptance tests.

### Apple silicon

The MLX harness in [`arms_mlx.py`](../src/drinkme/arms_mlx.py) loads the
packs the mlx runtime serves — coded BF16 with its raw fallbacks: stock is
mlx-lm, twin is drinkme's reference path over the pack decoded once at load,
and compressed is its fused path.
Every timed forward, prefill, TTFT and decode alike, applies the output head
to the last position only, as serve does (`engine_mlx.last_row_logits`) and
as the torch arms do with `logits_to_keep=1`, so both sides time the same
work. Tokens are unchanged: the last row is the full head's row.
So on MLX, stock is the runtime's own BF16 path but not drinkme's, and the
twin is a correctness check rather than a bandwidth control. Its speed
is not published as a
comparable kernel metric. It decodes the pack once at load with an MLX
decoder that is bitwise the CPU oracle, then runs the reference path's
matmul over the BF16 weights. Measurements include minimum, median, and
thermal drift. See [Metal status and verification](metal.md).

### Automatic model selection

Without `--model`, bench runs the menu's ratio point (stock and compressed fit)
and, when available, a larger fit point (compressed fits and stock is predicted
not to). Each produces a separate record. `--model` selects one menu model, by
name or by its HF repo id. Bench refuses a repository that is not on the menu,
although `serve`, `pack` and `check` accept any HF repo.

A menu entry carries no sizes. A model's BF16 size is its checkpoint's
safetensors bytes, read from the headers when the checkpoint is in the local
Hugging Face cache, and otherwise from the Hub's safetensors metadata for that
revision (one anonymous request, no weights). Its compressed size is the
`residentBytes` of a pack of it on this machine (`--pack-dir`, or the
profile's default pack directory). Without a pack, it is estimated as the BF16
size times the profile's ratio (`suggest.COMP_RATIO`, measured from Strix
Halo records), and the menu and fit-check lines mark it as an estimate.
Bench can't size a model whose checkpoint is neither cached nor reachable, so
it leaves that model out of the menu and says so.

### Memory fit check and fit-point records

Before loading, each arm is charged against available memory with headroom:

| Arm / loader | Unified-memory loading charge |
|---|---|
| Stock, streaming | BF16 checkpoint bytes + largest checkpoint tensor |
| Stock, `from_pretrained` | Approximately 2× BF16 checkpoint bytes |
| Twin, BF16 | BF16 checkpoint bytes + largest checkpoint tensor |
| Compressed | Compressed resident bytes (a pack's own, or the estimate) + largest checkpoint tensor |

The largest tensor comes from cached safetensors headers; without them, the
plan uses a 5 GiB bound. Discrete GPUs use a separate VRAM pool, so stock's
host transient is not charged to VRAM. The checks run again immediately before
allocation against the memory then available. `raw.stock_loader` records the
selected stock loader.

| `stock.outcome` | Meaning | Beside it in `stock` |
|---|---|---|
| `measured` | Stock ran successfully | the `stock_*` metrics are present |
| `skipped_predicted_nonfit` | Fit policy skipped the load | `budgetBytes`, the ceiling it was judged against |
| `failed_load` | The live guard or an out-of-memory error prevented loading | `error`, the message |

Unmeasured stock metrics are omitted. A predicted non-fit is a policy decision;
a different loader or margin might fit, so a skip does not establish that
hardware ran out of memory. Non-memory failures, such as missing dependencies
or an unsupported config, still fail the run.

On torch the BF16 twin publishes its decode as `twin_decode_tok_s` and its
weight footprint as `twin_weights_gb`, beside stock's metrics. The results
site divides the compressed decode by stock's, not the twin's. Its outcome
(`raw.twin_outcome`, `measured` or `skipped_predicted_nonfit`) stays in `raw`.
The twin needs one BF16 copy, so it can run where stock was skipped. When both
stock and twin are skipped,
the record contains compressed metrics only. For example, a Qwen3-8B record
on a 16 GB card has this form.

The compressed arm uses 1.10× headroom. A model fitting only without headroom
is attempted with that reduced margin; a model exceeding the hard budget is refused
before loading. A compressed-arm failure produces no record.
[`fit72b_acceptance.sh`](../bench/fit72b_acceptance.sh) adds an external memory
watchdog for the large unified-memory fit case.

### Units

`raw` values are bytes and bytes per second. Public metrics use decimal GB and
GB/s (10^9), as decimal strings because atproto records do not support
floating-point numbers; `environment.memoryBytes`, `stock.budgetBytes` and the
pack byte counts are integers.

Memory metric scope depends on the runtime: torch reports the caching allocator's
live allocation after loading; MLX reports engine resident-weight accounting.
Neither is total process memory or a working set including KV cache.

`compression.packedBytes` and `compression.residentBytes` are the loaded pack's
`meta.json` numbers (the ones `drinkme pack` wrote): present when the compressed
arm loaded a pack from disk (`--pack-dir` on torch; every MLX run), absent when
the torch arm re-packed in memory. For a vision model both include the
tower.

### `--dry-run`

```sh
drinkme bench --dry-run --model Qwen3-8B
```

Prints JSON with models, predicted sizes, arm loaders, memory charges and
headroom, fit verdicts, record shape, and output filenames. It does not import
torch, bootstrap dependencies, download weights, probe bandwidth, or write files.
For a menu model whose checkpoint is not cached, it reads the checkpoint's
safetensors metadata from the Hub, without a token.
`environment` is the block a record would carry, `detector` the detector's
notes (a record's `raw.detector`). Sizes are decimal GB (`bf16GB`,
`compressedGB`, `…ChargeGB`). `compressedGBEstimated` is true when
`compressedGB` is the ratio estimate rather than a pack's own size, and
`compressedGBFrom` says which. `compressedArmFitsWithoutHeadroom` is true when
the compressed arm fits only without the fit headroom, the knife-edge case.
`--detect-only` stops earlier, after hardware identity and the model menu.

### Naming a discrete AMD card

[`detect.py`](../src/drinkme/detect.py) looks up the PCI device ID and revision
in `_AMD_PCI_NAMES`, using names from libdrm's `amdgpu.ids` and gfx targets from
LLVM's processor table. The table covers RDNA3/RDNA4 discrete GPUs, recent
APUs, and CDNA Instinct devices. Detection coverage is broader than tested
runtime coverage; see [hardware support](hardware.md).

If the table misses, detection tries sysfs `product_name`, `rocminfo`, and
`rocm-smi --showproductname`, then falls back to a name such as `amdgpu 0x7480`.
The table wins on conflicts. A fallback-only name blocks record writing unless
`--allow-unknown-device` is given; filenames retain the PCI ID.

## `drinkme publish`

```sh
drinkme publish --handle you.example.com
drinkme publish                         # newest record, remembered identity
drinkme publish measurements/qwen3-8b_nvidia-geforce-rtx-4090_2026-09-20.json
drinkme publish measurements/*.json     # a set: each record checked, the good ones sent
```

Publish writes a `wtf.petrichor.drinkme.measurement` record to **your own PDS**,
attributed to your DID. The record is self-contained so other atproto apps can
collect, compare, and display records without a drinkme-specific service.
The [lexicon](../lexicons/README.md) defines the fields.

The first run opens your PDS's authorization page; later runs reuse the stored
session. Each step is printed, and a failure stops the operation:

1. **Validate:** a record without a resolved hub commit in `model.revision`
   is refused by name, with the fix in the reason — bench against a hub repo;
   a [local record](#local-records) has only a structural digest and stays
   local. Then the record is checked against the lexicon, including required
   fields, enums, datetime format, and decimal-string numbers. Incomplete runs
   are refused. Refusals are per record: in a set,
   the other records still go, the refused are listed on stderr at the end,
   and the exit status is 3 ([exit codes](cli.md#exit-codes)); a set with
   nothing publishable stops here, before any network. The refusal for a
   local record reads:

   ```
   drinkme publish: measurements/qwen3.8-27b_amd-ryzen-ai-max-395-w-radeon-8060s_2026-09-20.json: no model.revision — the record cannot name the commit its arms loaded, so nobody can group or reproduce it; bench against a hub repo (a --model menu entry, or a --pack-dir bound to a hub commit) so the revision resolves to the 40-hex sha — a local checkpoint directory has only a structural digest (raw.resolved_revision), and its record stays local
   ```
2. **Resolve identity:** resolve the handle to a DID, confirm the DID document
   claims that handle, and find its PDS. `--did` accepts a DID directly;
   `--plc URL` overrides the default `https://plc.directory` for did:plc.
3. **Authorize:** use loopback OAuth with PAR, PKCE, and DPoP. You sign in on the
   PDS's page; drinkme does not receive your password. The redirect must reach
   the temporary listener on this machine's `127.0.0.1`. `--no-browser` prints
   the URL without opening it.
4. **Write:** call `com.atproto.repo.createRecord` and print the `at://` URI.
   Validation is local; the write uses `validate: false` because the PDS may
   not have the lexicon.
5. **Read back:** retrieve the record and compare it with the submitted value
   after JSON canonicalization. A mismatch fails the publish. Steps 4 and 5
   run once per record of a set; identity and authorization happen once.

### Permissions and local state

The requested scopes are `atproto` and
`repo:wtf.petrichor.drinkme.measurement?action=create`. If the authorization
server returns `invalid_scope`, publish retries with `transition:generic`,
which grants broader repository write access, and prints that change before
opening the URL. The publisher itself writes only the record.

The client appears as a localhost development client on the consent screen.
Identity settings are saved in `~/.config/drinkme/publish.json`. Tokens and the
DPoP key are stored in `~/.config/drinkme/session.json` with mode 0600;
`--logout` removes the session. `DRINKME_CONFIG_DIR` relocates these files.

### Site integration

The results site shows the measurement records published on atproto
(`wtf.petrichor.drinkme.measurement`). Its
[aggregator](../site/aggregator/README.md) reads them from the network,
validates and filters them, and writes the page's data, so a record you
publish reaches the page with no further step. `site/data/points.json`,
committed in this repository, is a snapshot of such records. Charts group
comparable records and show median ratios and sample counts. Bandwidth-based
plausibility checks can flag outliers but do not independently verify a
submitted measurement.

## Bandwidth interpretation

The bandwidth wall is the measured read bandwidth divided by the bytes one
decode step reads: the model's Linears, packed or raw, and one row of the
token embedding; on an MoE model also k/E of its experts (the routing-uniform
expectation of the k experts a token reads of E) and its routers' weights. It
is the decode rate if every token read those bytes once.
A vision model's tower and the embedding rows a step does not look up are
resident, so they count toward memory (`<arm>_weights_gb`), but a text
decode step never reads them, so they do not count toward the wall. Each arm
records its own denominator as `<arm>_decode_read_gb`
(`arms.decode_read_bytes`; on MLX `arms_mlx.decode_read_bytes`, for the
stock and compressed arms), and bench prints each arm's decode rate as a
fraction of `read_gb_s / <arm>_decode_read_gb`. Kernel efficiency and other
work keep achieved throughput below the wall. Speculative decoding can
exceed it by producing several tokens per weight read. See
[method](method.md).
