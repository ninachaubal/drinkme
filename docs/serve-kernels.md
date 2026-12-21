# Serving kernels

This page is for the torch runtime (CUDA and ROCm); Apple silicon's Metal
kernels are in [metal.md](metal.md). It lists the GPU kernels `drinkme serve`
chooses around the compressed weights, what runs by default on each GPU, and
how to compare each choice against its reference. Operators need only
[serving operations](serve.md) and the boot log. Most choices below print a
`[drinkme]` line at startup and have an environment variable
([CLI reference](cli.md#environment-variables)) for A/B runs; [kernel routes
by name](#kernel-routes-by-name) lists which.

Words used below:

- **stock**: drinkme serving the uncompressed BF16 checkpoint (`serve
  --stock`, the bench's baseline arm). Published speedups divide by it.
- **compressed**: serving a pack.
- **twin**: the compressed path's own kernels reading uncompressed BF16
  weights instead of decoding ([benchmark arm](architecture.md#vocabulary)).
  Twin against compressed isolates the cost of decoding; twin against stock
  isolates the kernels.
- **twin floor**: the agreement gates' reference, the twin's distance from
  stock: the drift that changing kernels alone causes. A compressed arm
  passes the MoE parity gate at a mean KL within 2× the twin floor's
  ([MoE models](bench.md#moe-models)).
- **transient**: a temporary BF16 copy of a weight, decoded for a long
  prefill and dropped after the multiply.
- **launch row**: the Triton launch shape (row tiles, warps) for a shape
  class of tensor on one GPU, from a measured table
  ([launch schedule](pack-format.md#the-launch-schedule)).
- **near-tie**: a step where the top two logits are within 0.5
  (`bench/agreement.py`'s `NEAR_TIE_MARGIN`); kernels that sum in a different
  order may pick either token there.

What runs by default on each GPU, beyond the codec's own decode kernels:

| GPU | On by default |
|---|---|
| every CUDA and ROCm GPU | the [narrow GEMV](#narrow-gemv) for small raw Linears at up to 8 rows; FLA's [DeltaNet recurrence](#deltanet-recurrence-kernel) where its startup probe passes |
| every ROCm GPU | FLA's [DeltaNet prefill convolution](#deltanet-prefill-convolution) for long windows and its [Mamba2 prefill](#mamba2-prefill), where their probes pass |
| Strix Halo (gfx1151) | the five [fused decode kernels](#fused-decode-kernels), for every family; drinkme's Triton GEMV for one-row BF16 calls ([stock](#stock-gemv) and [raw](#raw-gemv) GEMV) and for BF16 experts ([stock experts](#stock-experts)); the [grouped experts route](#moe-experts) for `nemotron_h`, `qwen3_moe` and the Qwen3.5 MoE |
| RX 7600 XT (gfx1102) | drinkme's Triton GEMV for one-row BF16 calls under `--stock` ([stock GEMV](#stock-gemv)) |
| A100 (sm80) | [CUDA-graph decode](#cuda-graphs) for verified families; for the MoE families only, the five fused decode kernels and the Triton GEMV for BF16 experts; the grouped experts route for `qwen3_moe` |
| other NVIDIA | CUDA-graph decode for verified families |

None of these changes a weight byte. Several change the order of
floating-point sums, so greedy output can differ at near-ties
([numerical behavior](method.md#numerical-behavior)).

## Single-token attention over the live cache

For full-attention and DeltaNet models, the prefix cache returns only the
rows written so far and reports its changing shape to Transformers. An
unpadded, single-token decode can therefore omit the causal mask: every
returned row is visible to that query. This lets SDPA use grouped KV heads
directly instead of copying K and V for every query-head group. The speed
benefit depends on context length and the installed SDPA backend.
Speculative verification still uses multi-token passes, so requests with
high draft acceptance may see little throughput change.

Padding and multi-token suffixes (including speculative verification) keep
their required masks. Mixed caches containing other static attention layer
types, such as sliding-window layers, keep the masked path;
those layers can still return unwritten capacity before their buffers fill.
Packed weights and KV storage are unchanged. SDPA backend selection can
change floating-point accumulation order and near-tie token choices.

`bench/live_cache_attention_ab.py` compares the masked and unmasked
single-token policies on one loaded model over a private HTTP test port, with resident
prefix caching enabled. It records transcript agreement separately from
timing and supports both serial and default speculative decoding.

## MTP suffix attention

Qwen3.5-family MTP verification and head rebuilding use PyTorch's
`causal_lower_right` bias for short GPU passes (2–8 tokens). Each query sees
the existing cache and its own prefix of the new tokens. This lets native
SDPA keep grouped KV heads instead of Transformers expanding them for an
explicit mask. Ordinary `is_causal=True` is upper-left aligned and would
be incorrect for this cached suffix.

The trunk path requires live full-attention cache layers and the Qwen text
model's unpadded MTP entry point. Other model families, padding, sliding
windows, ordinary static caches, and longer passes retain their existing
attention path. PyTorch selects the SDPA backend and materializes an equivalent
mask if a fused SDPA backend is unavailable. On gfx1151 that is MATH over the
materialized mask by default, and AOTriton's flash kernel with
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` ([attention setup](rocm.md#attention-setup)),
which PyTorch calls with `is_causal=True`, lower-right aligned for this
suffix. MATH and the verify's fused T-row kernel
([the speculative verify](#the-speculative-verify)), which runs in their
place where `DRINKME_FUSED_ATTN` is on, come within the bf16 rounding of an
fp64 reference, and flash within 2.2× of it (Ornith-1.5-35B-A3B's and
Qwen3.6-35B-A3B's verifies, gfx1151, 2026-10-25); `tests/test_moe_mtp.py`
checks them in the GPU lane, once under each setting.
Weight tensors and cache storage do not change; attention rounding can still
change near-tie token choices.

Set `DRINKME_MTP_SUFFIX_SDPA=0` to retain explicit suffix masks for comparison.
`bench/mtp_suffix_attention_ab.py` alternates both paths on one loaded model
over a private HTTP port. `--phases` adds separate synchronized draft,
verification, and cycle measurements; these are excluded from throughput
timing.

## Segmented attention over a long cache

Chunking the queries does not bound attention over a long cached prefix:
each kernel program still reads every cached key. When one chunk's attention
would cover more than 8,388,608 query-key pairs, drinkme splits the cached
keys into segments of 33,554,432 query-key pairs each and merges the partial
results by their log-sum-exp, as flash-decoding does. Segments read grouped
KV heads in place, with no explicit mask. Shorter extends keep the
unsegmented attention path. With the defaults, the longest prefill kernel measured at
27B shapes is about 58 ms at every cached length up to 262,144 tokens.

## DeltaNet recurrence kernel

Hybrid models decode each token through a per-layer recurrence over fp32
state. Qwen3.8-27B uses gated DeltaNet in 48 of its 64 layers. Transformers
looks up the recurrence kernel by name in FLA when it imports the model
code. Up to Transformers 5.15 it looked for a name FLA does not export and
fell back to about 40 torch launches per layer per token; on gfx1151 this
accounted for 6% of the 27B's serial step and 9% of an MTP cycle. Since 5.16
it finds FLA's fused kernel and calls it without a check (on every device
up to 5.19; from 5.26 a CPU tensor takes the torch reference).

At load time, drinkme binds the recurrence itself: FLA's fused Triton
implementation, which uses one launch per layer per token, if it passes the
startup probe. Example log (Qwen3.8-27B on gfx1151, Transformers 5.19):

```
[drinkme] deltanet recurrence: fla 0.5.2 fused_recurrent_gated_delta_rule (Triton, one launch per step; probe max |Δ| vs the torch reference 4.8e-07 fp32, 6.1e-05 bfloat16; default — DRINKME_DELTANET_KERNEL=torch for the reference)
```

Before serving, the probe runs both implementations at the model's head shape
in fp32 and in the model's dtype. It checks shapes and dtypes, compares fp32
results against an error threshold, and reports the model-dtype difference
without using it as an acceptance threshold. A compilation, launch, or
validation failure selects the torch reference (Transformers' own recurrence in
torch ops, the ~40 launches above) and logs the reason.

`DRINKME_DELTANET_KERNEL=torch` forces the reference. `=fla` requires the fused
kernel and stops startup if it is unavailable or fails the probe. CPU uses
the reference by default and rejects an explicit `=fla` request.

The implementations use different rounding. Both normalize q/k in fp32 (the
reference has since Transformers 5.19; up to 5.15 it normalized in the model's
dtype, and the example's BF16 difference was 4.4e-03), but the reference
reduces with torch `sum` kernels and the fused kernel in fp32 registers. Both
read identical weights, but near-tie greedy token choices can differ. MTP
verification calls the selected recurrence function for each position.

## DeltaNet prefill convolution

On ROCm, large DeltaNet convolution windows use FLA's Triton kernel after a
startup numerical check. It reads the projection's time-major layout directly,
avoiding the expensive contiguous conversion in the torch conv1d fallback.
Windows shorter than 128 rows, including ordinary MTP verification, retain
their existing path. Single-step decode keeps its separate update kernel.

The convolution still rounds to the model's dtype before SiLU, and the model
continues to own all convolution history updates and MTP rollback. The startup
probe compares the model's actual convolution weights in each distinct
shape/dtype against the upstream function, including a cropped history view.
The boot line starts with `[drinkme] deltanet prefill convolution:`.

`DRINKME_DELTANET_CONV=torch` retains the upstream implementation. `=fla`
requires the Triton implementation and refuses startup if the probe fails.
With the variable unset, ROCm uses FLA when its probe passes; CPU and NVIDIA
retain upstream dispatch. Near-tie token choices can differ because arithmetic
order changes, while weight bytes remain identical.

FLA can compile and autotune a new context-size bucket on its first use. The
startup probe warms a small window, so a previously unseen larger bucket can
still add setup latency to one request. Uncached-prefill measurements with
populated kernel caches do not measure that first-use cost.

## Narrow GEMV

On CUDA and ROCm, drinkme uses Triton GEMV at M ≤ 8 for eligible raw BF16
Linears below the codec's row threshold. Larger batches and CPU execution use
`F.linear`. `DRINKME_NARROW_GEMV=0` selects BF16 `F.linear` for A/B measurements;
startup reports the choice as `[drinkme] narrow gemv:`.

Qwen3.8-27B's 48-row `in_proj_a` and `in_proj_b` require 96 launches per token.
On gfx1151, PyTorch's default `F.linear` (rocBLAS) assigns each projection to
one workgroup and takes 120–145 µs per launch.
[`bench/narrow_linear_knobs.py`](../bench/narrow_linear_knobs.py) times the
Triton GEMV against `F.linear` on rocBLAS and on hipBLASLt and against
`torch.mv`, at M = 1 to 8, on every narrow shape in the model menu: the 27B's,
MiMo-V2.6-Distill-Qwen-9B's 32×4096 and Muse-Glimmer-30B's 256×6656 `k_proj`
and `v_proj`. On gfx1151 the Triton GEMV was fastest at every M on every
shape, in about half of hipBLASLt's time and a tenth of rocBLAS's. On the 27B
that is 1.3 ms per token less than hipBLASLt and 12.5 ms less than rocBLAS,
and about the same for each M = 5 verification. The Triton and BLAS results
differed by at most one BF16 ULP in the measured checks because of fp32
reduction order.

## Stock GEMV

The stock GEMV is the kernel for a one-token matrix-vector product over an
uncompressed BF16 weight. `serve --stock` and the bench's stock arm use it
for every Linear at or above the codec's row threshold, and a pack uses it
for the Linears it leaves raw (a tied `lm_head`) where this GPU's
[raw GEMV](#raw-gemv) is `stock`. Published speedups divide by the stock
arm, so the stock GEMV is the fastest one-row BF16 call drinkme has measured
on each GPU. On gfx1151 that is `triton`, the twin arm's Triton GEMV over the raw weight
(`radix_ops.gemv_fused` with `RAW=True`, at the twin's launch row for the
shape: the whole row at eight warps), the same kernel as the gfx1151
[raw GEMV](#raw-gemv). Its launch row is the twin's, so
`DRINKME_TWIN_SCHEDULE=served` (the compressed tensor's own row) and a
`DRINKME_RADIX_SCHEDULE` experiment move the stock arm's row as they move
the twin's ([launch schedule](pack-format.md#the-launch-schedule)). On
gfx1102 (RX 7600 XT) it is `triton` too: there the kernel took 0.36-0.97x
rocBLAS `F.linear`'s time on every decode shape of Qwen3-0.6B, 1.7B, 4B and
8B, and made the stock arm decode 1.4x faster on the 1.7B and 4B. gfx1102 has
no twin rows of its own, so it runs at the compressed tensor's row; on the
0.6B, whose decode is host-bound there, it measured 4% slower than
`F.linear`. Every other target keeps `F.linear`, as does every call of more
than one row. `DRINKME_STOCK_GEMV=linear` selects `F.linear`
everywhere, `=mv` forces `torch.mv` with hipBLASLt as the preferred BLAS
library for that call only, and `=triton` forces the twin kernel, on any
accelerator. When the route is on, startup reports it as
`[drinkme] stock gemv:`.

On gfx1151, PyTorch's default `F.linear` goes to rocBLAS (hipBLASLt is not
this build's default for the target), which answers a one-row problem with a
128x128-tile GEMM. [`bench/stock_blas_knobs.py`](../bench/stock_blas_knobs.py)
times every knob that needs no kernel of drinkme's across a model's decode
Linears (rocBLAS or hipBLASLt `F.linear`, `torch.mv` under either, and
PyTorch TunableOp), and beside them the `triton` mode. Among the BLAS knobs,
on Qwen3-0.6B, 1.7B and 8B, `torch.mv` under hipBLASLt was the fastest, at
0.66–0.76 of the bandwidth wall against rocBLAS `F.linear`'s 0.26–0.49, with
no tuning step. TunableOp came second there: 7–24 s of first-run tuning per
model, cached in a CSV per machine. It came first only on the 27B's shapes, by
3% after 58 s of tuning. The `triton` mode is faster than `torch.mv` on every
shape of Qwen3-1.7B, Qwen3-8B and MiMo-V2.6-Distill-Qwen-9B (layers 0–3 and
`lm_head`), at 0.63–0.80 of its time per shape. Per token's Linears:

| Model | `torch.mv` (hipBLASLt) | `triton` | Fraction of the wall, `torch.mv` → `triton` |
|---|---|---|---|
| Qwen3-1.7B | 21.95 ms | 15.10 ms | 0.66 → 0.95 |
| Qwen3-8B | 83.00 ms | 63.73 ms | 0.76 → 0.99 |
| MiMo-V2.6-Distill-Qwen-9B | 84.82 ms | 66.24 ms | 0.80 → 1.02 |

Device time (rotation protocol, per-call medians summed) against the
bench's measured 239 GB/s read wall, which the kernel slightly exceeds on
MiMo's shapes. In `drinkme bench` the stock arm's decode went from 34.9 to
47.2 tok/s on Qwen3-1.7B, 10.9 to 13.8 on Qwen3-8B and 10.5 to 13.0 on
MiMo-V2.6-Distill-Qwen-9B, the twin's figure on each. The stock GEMVs are
different kernels, so their results differ in the last bits.

## Raw GEMV

In a codec tree (the compressed arm, the twin, and `drinkme serve` over a
pack) the raw BF16 Linears at or above the row threshold, a tied `lm_head`
or a raw-fallback tensor, make their one-row call through this GPU's raw
GEMV instead of the stock GEMV. On gfx1151 that is the kernel the twin arm
reads raw BF16 with (`radix_ops.gemv_fused` with `RAW=True`, at the twin's
launch row for the shape: the whole row at eight warps), which is also
gfx1151's stock GEMV. Every other target keeps the stock GEMV, as does every
call of more than one row, the stock arm and `drinkme serve --stock`, which
hold no codec tensor.
`DRINKME_RAW_GEMV=stock` selects the stock GEMV and `=twin` forces the twin
kernel on any accelerator. When the route is on, startup reports it as
`[drinkme] raw gemv:`.

[`bench/raw_head_gemv.py`](../bench/raw_head_gemv.py) times the tied
`lm_head` of Qwen3-0.6B, 1.7B and 4B and gemma-4-31B-it under the stock GEMV,
`F.linear` on either library, the twin kernel across a tiles × warps grid
and the narrow GEMV's kernel. On gfx1151 the twin kernel at its own row took
0.84, 0.67, 0.93 and 0.94 of `torch.mv`'s time, within 2% of the grid's best
on each; hipBLASLt `F.linear` took 0.88–0.96. The instrument also checks
that the routed Linear's one-row output is bitwise the twin module's over
the same weight, and that every other row count and the `stock` mode are
bitwise the stock route's. The twin kernel and `torch.mv` reduce in a
different order, so the logits differ from the stock GEMV's in the last
bits, within the float64 reference bound.

These selections, the [DeltaNet recurrence](#deltanet-recurrence-kernel), and
the [prefill convolution](#deltanet-prefill-convolution) are made by one routine
(`serving/kernel_route.py`) for `drinkme serve`,
`drinkme serve --stock`, and every arm of `drinkme bench`, which refuses a record
whose arms were routed differently ([kernel routing](bench.md#kernel-routing)).

## MoE experts

An MoE pack's experts are served by `CompressedExperts` over their [expert
records](pack-format.md#serving-expert-records). For decode and short
prompts, drinkme decodes and multiplies only the rows of the experts each
token was routed to, two GEMV launches a layer (the per-pair route); from
three tokens on gfx1151, and for `qwen3_moe` on the A100, the grouped route
below reads each routed expert once per chunk of its tokens. For long
prompts that stops paying: from a measured token count, the layer's expert
weights are decoded to a transient and transformers' own experts forward
runs over it. The `[drinkme] experts:` boot line gives each expert tensor's
shape, decoder and launch row, that switch point, and the transformers
implementation used above it. The switch was
measured with `bench/moe_experts_threshold.py`, which times both routes over
one real layer per token count; `DRINKME_EXPERTS_PREFILL_MIN` overrides it
for A/B runs (0 keeps the GEMVs at every length).

Below the transient switch a call takes one of three routes by its token
count T:

| Route | When | What runs |
|---|---|---|
| per-pair | T = 1 (decode), and T = 2 | one row-subset GEMV per record over each (token, slot) pair's rows (`radix_ops.gemv_groups`, or the fused decode kernels' two launches): an expert's rows are read once per pair routed to it |
| union | 2 to 4 rows on a fused module | a speculative verify's rows deduplicated by expert ([the speculative verify](#the-speculative-verify)) |
| grouped | from 3 tokens on gfx1151, and on sm80 for `qwen3_moe` | the pairs sorted by expert on the device, each expert's pairs cut into chunks of up to 64, each chunk's expert rows decoded once per block and dotted with every pair of the chunk |

The grouped route (`swap_experts.CompressedExperts._decode_grouped`,
`radix_ops.grouped_plan` / `gemv_grouped` / `experts_grouped`) needs no host
sync: `torch.sort` orders the pairs, one Triton program writes the chunk
table, and the GEMV's grid is the chunk count's bound, its idle programs
reading one word. A program holds two rows (a gated record's gate and up rows,
with the activation in its store, or two adjacent rows), so each activation
block is loaded once for both; the per-block sums go into one fp32 slot per
pair, rounded once. A pair's dot products do not depend on which pairs share
its chunk, so a T-token call is bitwise its tokens' one-token calls of the
same route. It differs from the per-pair route in each dot product's
summation order only, and its RAW twin is bitwise the compressed route at
every expert width (`bench/radix_twin_bitpin.py --only experts`). On one real
layer at real routes (`bench/moe_grouped_route.py`, gfx1151, which prints
each route's time over the grouped route's) it ran 0.94× as fast as the
per-pair route at T = 2 (slower, which is why the route starts at 3), 1.06×
at 3 and 1.67× at 8 on Lightning-30B-A3B's layer 27, then 5.2× at 128 and
8.9× at 512, where it was also 1.95× as fast as the transient route; on
Qwen3-30B-A3B's layer 24 it matched the union route at 2 to 4 tokens, and
ran 1.6–1.8× as fast as the fused per-pair route at 5 to 8 and 3.0× as fast
as the transient route at 512. Chunks of 64 pairs, one
warp and two rows a program were the fastest of 8–128 pairs, 1–4 warps and one
or two rows. `route_kernels` sets the route on the codec's experts on gfx1151
for the families whose MoE parity gate passed with it
(`swap_experts.GROUPED_FAMILIES`: `nemotron_h`, `qwen3_moe` and the Qwen3.5
MoE; [MoE models](bench.md#moe-models)), and on any accelerator and family under
`DRINKME_EXPERTS_GROUPED=1` (`=0` keeps the per-pair route); the stock arm's
experts keep their own routes. It prints `[drinkme] experts prefill:` and
records `experts_prefill`. The MoE parity gate ([MoE models](bench.md#moe-models))
teacher-forces 32 prompts and passes when the compressed model's mean KL
from BF16 is at most 2× the twin floor's. With the grouped route on it
measured 1.10× on Lightning-30B-A3B, 1.46× on Qwen3-30B-A3B and 1.42× on
Qwen3.6-35B-A3B (route off: 1.06×, 1.53×, 1.14×; the fusions on for both
Qwen models), and through 5- and 6-row verifies 1.08×, 1.57× and 1.18×. In
that gate the route's twin was bitwise the compressed arm at every position
(`bench/moe_agreement.py`).

A module on the grouped route switches to the transient route at its
family's `swap_experts.GROUPED_PREFILL_MIN`, where the two cross in whole
forwards of the served model over real chat text (`bench/moe_grouped_switch.py`,
four sequences); a family not measured keeps 128:

| Family | Crossings measured | Switch | Prefill at 512 tokens, transient → grouped |
|---|---|---|---|
| `nemotron_h` (Lightning-30B-A3B) | 1,258–1,303 tokens | 1,280 | 477 → 814 tok/s |
| `qwen3_moe` (Qwen3-30B-A3B-Instruct-2507) | 2,334–2,490 | 2,400 | 323–339 → 836–846 |
| `qwen3_5_moe` (Qwen3.6-35B-A3B) | 4,853–4,867, past serve's 4,096-token prefill chunk | 4,864 | 257–262 → 947–953 |

On CUDA (the route's CUDA gate on Modal's A100 80GB, both the PCIe and the
SXM4 part; `swap_experts.GROUPED_TARGETS`, `GROUPED_TARGET_FAMILIES` and
`GROUPED_TARGET_PREFILL_MIN`) the route is on for `qwen3_moe` on sm80 with a
switch of its own. The transient route's `grouped_mm` runs on the A100's
tensor cores, so a transient forward of Qwen3-30B-A3B costs 210–274 ms from
16 to 256 tokens on the PCIe part and 245–323 ms on the SXM4, while the
grouped route grows by about 1.05 ms a token. The two cross at 201–204 tokens on the PCIe
part and 238–259 on the SXM4, against 2,334–2,490 on gfx1151, and the switch
is 200. Served, against the route off (the per-pair route below 128
tokens, the transient from there), the bench's prefill went from 199 to 354
tok/s at 32 tokens, from 213 to 546 at 64 and from 454 to 697 at 128; from 200
tokens both take the transient route. Under gfx1151's switch the route would
have cost 0.44× the route-off prefill at 512 tokens and 0.14× at 2,048. The
twin bitpin passed at the CUDA launch rows, and the MoE parity gate with
CUDA's other defaults (the fusions off) measured mean KL 1.007× the twin floor
with the route on at gfx1151's switch and 0.978× at sm80's; each arm's twin is
bitwise the arm at every position. Decode is unchanged. The grouped GEMV runs
at the records' CUDA launch row (4 warps); on one layer it was about 2× faster
at 1 warp (`bench/moe_grouped_route.py`, SXM4), which would move the crossing
up, unmeasured in whole forwards. A family not gated on a target with its own
table keeps 128 there, also under `DRINKME_EXPERTS_GROUPED=1`; any other card
keeps the knob-only behavior and gfx1151's switches.

The bench's own prefill (`bench/moe_grouped_prefill_ab.py`, the bench prompt,
`arms.timed_prefill`) went from 499.5 to 820.2 tok/s at 512 tokens on
Lightning and from 358.2 to 857.0 on Qwen3-30B-A3B; TTFT at 512 from 1.04 to
0.65 s and from 1.43 to 0.61 s. At 32–256 tokens it is 1.9–3.1× (Lightning) and
2.5–5.1× (Qwen3-30B-A3B) faster than the per-pair route.

On Qwen3-30B-A3B-Instruct-2507 on gfx1151 the two GEMVs and the gate and
combine cost 0.32 ms a layer at one token, and `bench/host_floor.py --pack-dir`
put the whole served decode at 39.6 ms a token, 16.8 of them host and
framework time with every compressed kernel stubbed: decode is host-bound
there. A decode step there launches about 4,000 kernels, 83 a layer: about
32 for the four RMSNorms, 28 for the attention glue (rotary, the cache
write, `repeat_kv`, casts), 18 for the router, the experts and the residual
adds, and 4 Linears (`bench/decode_step_profile.py`). The [fused decode
kernels](#fused-decode-kernels) take that to 689 launches, 14 a layer.

A Qwen3.5 MoE block (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B) also runs a
sigmoid-gated shared expert on every token. Its records carry it as their
last slot ([the shared expert](pack-format.md#expert-records)), so the
block's decode is the router, its `[1, H]` gate Linear and the same two
row-subset GEMVs over k+1 pairs a token, the shared expert's weight
`sigmoid(gate(x))` in the same combine
(`swap_experts.shared_slot_forward`); transformers' block would add the
shared MLP's three GEMVs, its activation and product, and the gate's
product and add. The boot line says `the shared expert as slot k+1`. On the
prefill and CPU routes the block is transformers' own forward over the
decoded records. On Ornith-1.5-35B-A3B on gfx1151, `bench/host_floor.py
--pack-dir` put the served decode at 38.65 ms a token, 21.5 of them host
time: 40 layers of 30 GatedDeltaNet and 10 attention layers launch more
small kernels per layer than Qwen3-30B-A3B's 48 attention layers; with the
fused decode kernels it launches 712 kernels a token, not 3,471, and 10.7 of
its 25.1 ms are host time.

Nemotron 3.5's experts (`nemotron_h`) are non-gated: an `up_proj` record
of `I` rows per expert, relu² between the two GEMVs where a gated family
has its gated product, and no shared slot (the shared expert is a plain
two-Linear MLP the block adds unweighted, packed as dense Linears). Its
hidden size, 2688, makes 99% of Lightning-30B-A3B's packable bytes ragged
rows, which the lean sip decoder serves on ROCm too
([the launch schedule](pack-format.md#the-launch-schedule)): with the
scheduled decoder there the compressed decode was 0.89× the stock arm's,
with the lean one 1.08×.

The bench's twin reads an expert record raw at this GPU's expert twin row for
its per-expert shape (`radix_schedule.EXPERT_TWIN_ROWS`), not at the twin's
class row: on gfx1151 the raw gate_up `[1536, 2048]` is fastest at four
warps and the raw down `[2048, 768]` at one, where the class row's eight
warps are 4% and 22% slower (`bench/moe_expert_microbench.py`'s warp sweep).
The Qwen3.5 MoE's gate_up `[1024, 2048]` is fastest at four warps and its
down `[2048, 512]` at two, where eight are 2% and 33% slower
(`bench/moe_expert_twin_rows.py` over Ornith-1.5-35B-A3B's layer 20, nine
groups a token, the shared slot included); the codec's own rows, one warp,
are its fastest there too. Lightning-30B-A3B's up `[1856, 2688]` and down
`[2688, 1856]` are fastest at four warps, 1.6% and 1.4% under the class row
(`bench/nemotron_experts.py` over its layer 1, inside the spread but the
same in two runs).

## MoE router

transformers' routers pick each token's experts with `torch.topk` over
probabilities that come from BF16 logits, so exact ties are common, and on
gfx1151 `torch.topk` returns either index of a tie from run to run: two
identical prefills of one arm chose different experts at hundreds of
token-layer selections. Every arm's routers of a family drinkme serves
(`serving/moe_router.ROUTERS`) therefore select by a stable descending sort,
the lower expert id first at a tie, which is `torch.topk`'s answer wherever
there is no tie. Startup prints `[drinkme] moe router:`; there is no switch.

Nemotron 3.5's router (`NemotronHTopkRouter`) scores `sigmoid(logits)` plus
an F32 correction bias, picks the top k of that and weighs the picks by
their unbiased scores, normalized and scaled by `routed_scaling_factor`;
transformers takes `torch.topk(sorted=False)`, whose slot order is
unspecified. drinkme's forward (`moe_router.stable_sigmoid_forward`) is the
same arithmetic with a stable descending sort, so every arm picks the same
experts in the same slot order (the experts' combine sums the slots in
order). Its logits are fp32 end to end: rounding them to BF16 changes
1.4–6.0% of tokens' expert sets (`bench/nemotron_router.py`).

## Stock experts

Uncompressed experts need a fast kernel too, or the BF16 baseline is slow
and the compressed speedup looks larger than it is. A BF16 MoE experts
module (the stock arm's, `drinkme serve --stock`'s) runs this GPU's stock
experts route, `swap.STOCK_EXPERTS`. On gfx1151 that is `gemv`: drinkme runs
the module's own BF16 expert weights in place, not a copy, through the
twin's row-subset GEMV below the prefill switch, and transformers' experts
forward over the same parameters above it
(`swap_experts.make_experts_stock`). transformers' default there,
`grouped_mm`, is ATen's per-group fallback: one hipBLASLt GEMM per routed
expert, a synchronous copy and 256 host `item()` calls a step, 1332 µs for
one token's experts on a Qwen3-30B-A3B layer against 326 µs for the GEMV
(`bench/moe_expert_microbench.py`), so a stock arm on it would measure the
fallback rather than BF16. It is the experts' counterpart of the [stock
GEMV](#stock-gemv) "triton", and on gfx1151 the stock arm's experts and
the twin's make the same kernel call over the same bytes. On sm80 (the A100) the stock
experts of `qwen3_moe`, the Qwen3.5 MoE and `nemotron_h` take `gemv` too
(`swap.STOCK_EXPERTS_FAMILIES`): there transformers' `grouped_mm` decoded
Qwen3-30B-A3B-Instruct-2507 at 8.3 tok/s and could not be captured in a
CUDA graph (its capture copies a host tensor to the device), while the
GEMV route was captured and the stock arm (uncompressed BF16) decoded at
115 tok/s with the fusions (`bench/moe_cuda_ladder.py`); on Qwen3.6-35B-A3B
and NVIDIA-Nemotron-3.5-Lightning-30B-A3B the stock arm's graph decoded the
bench loop at 126.9 and 120.1 tok/s (`bench/cuda_graph_gate.py`). On the
A100 compressed MoE decode runs at 0.67–0.70× this stock arm: the codec's
GEMVs are arithmetic-bound on HBM ([Known
limits](../CHANGELOG.md#known-limits)). Other targets and
families keep `transformers`. `DRINKME_STOCK_EXPERTS=transformers | gemv` overrides it;
startup prints `[drinkme] stock experts:`. A codec tree's experts are
`CompressedExperts` already and are not touched. Non-gated experts
(nemotron_h's) take the same route, relu² between their two GEMVs.

## Mamba2 mixers

Nemotron 3.5's Mamba2 layers (`NemotronHMamba2Mixer`) run transformers'
forward. transformers resolves its five kernel functions at import: Hub
kernels only when asked for (drinkme never asks: from Transformers 5.26
`from_pretrained` asks unless told not to, and drinkme's stock loader tells
it not to), else the `causal_conv1d`
and `mamba_ssm` packages, else its torch references. drinkme's dependency
groups install neither package, so without drinkme's routes a prefill runs
the torch depthwise conv (MIOpen on ROCm) and the fp32 chunked scan. On ROCm
the prefill is the [Mamba2 prefill](#mamba2-prefill) route instead, and a
one-token step on gfx1151 and sm80 is the `mamba`
[fused decode kernel](#fused-decode-kernels): three Triton launches where
the torch references launched 36 between the two projections. Startup
prints `[drinkme] mamba:` with the route each step takes and the `dt` limit,
which is (0, inf) on every tree drinkme builds, so the prefill scan and the
decode recurrence agree.

Speculative decoding needs to rewind a rejected draft's recurrent state, and
the verify captures DeltaNet state only, so a tree with Mamba2 mixers
decodes serially under every proposer; the first request that would have
speculated prints why (`mtp.no_rewind`).

## Mamba2 prefill

On ROCm a Mamba2 mixer's prefill runs on FLA's Triton kernels at every
length, after a startup check
([`serving/mamba_prefill.py`](../src/drinkme/serving/mamba_prefill.py)). The
route replaces two of the modeling module's functions. The convolution is
FLA's causal conv over the projection's time-major layout, through
the [DeltaNet adapter](#deltanet-prefill-convolution), which rounds to BF16
before the SiLU as the torch conv does. The chunked scan is FLA's
`chunk_simple_gla`: Mamba2's SSD is simple gated linear attention with
q = C, k = B (each group's rows repeated over its heads), v = x·dt, a
per-head log decay dt·A and scale 1, with the state in the cache's
[H, P, N] layout. q, k, v and the decay are fp32, as the torch scan computes
them. `dt + dt_bias` and its softplus round in BF16, as there, and `dt` is
clamped only to the limit the mixer passes, which is none on drinkme's
trees. The model keeps every cache write. The conv state is the last four
columns of the window the cache hands the conv, as before. The recurrent
state comes in as the scan's initial state, and the final state, fp32, is
copied back in the cache's dtype. A one-token step never comes here. The
route covers both functions; the [DeltaNet prefill
convolution](#deltanet-prefill-convolution) route stays DeltaNet's.

Like the other kernel routes it applies to every arm alike: `serve`,
`serve --stock` and every bench arm. At startup it checks both functions
against the torch references on the mixers' own weights: the conv over a
window and a cropped history view, the scan from a nonzero state over a
one-chunk and a three-chunk window. The boot line starts with
`[drinkme] mamba prefill:`, and `[drinkme] mamba:` names the prefill's
kernels. `DRINKME_MAMBA_PREFILL=torch` keeps transformers' functions. `=fla`
requires the route and refuses startup if the probe fails. With the
variable unset, ROCm uses FLA when its probe passes, and CPU and NVIDIA
keep transformers' dispatch. The record names the route in the
`mamba_prefill` routing key and in the engine string's `mamba-prefill`
segment ([the engine string](bench.md#the-engine-string)).

On gfx1151, on Lightning's real layers, the route's output and final state
are closer to an fp64 recurrence than the torch references': 0.92–0.93×
their output error and 0.76–0.89× their state error. A prefill in chunks
over the cache, with the state carried, matches one shot within the
references' own difference. One-token steps after it are within 0.99× the
references' error. A
4,096-token mixer takes 46 ms against 80. Lightning's parity gate passes
with the route on: mean KL 1.06× the twin floor's, top-1 −0.06 pp. The twin at
the compressed tensors' rows equals the compressed arm at every position.

| Lightning on gfx1151, route off → on | compressed | stock |
|---|---|---|
| prefill tok/s, 512 tokens | 475 → 501 | 840 → 901 |
| TTFT, 512 tokens | 1.12 → 1.03 s | 0.62 → 0.58 s |
| prefill tok/s, 4,096 tokens | 1,191 → 1,540 | 1,373 → 1,837 |
| TTFT, 4,096 tokens | 3.55 → 2.75 s | 3.11 → 2.30 s |
| the 23 Mamba2 mixers in a 4,096-token prefill | 1.85 → 1.07 s | 1.88 → 1.07 s |

On the same machine llama.cpp's BF16 GGUF prefilled at about 900 tok/s at 512
tokens and 910 at 4,096.
With the route on, the compressed arm's prefill is mostly the routed
experts' transient route: 0.83 of 1.03 s at 512 tokens, 1.21 of 2.67 s at
4,096.

The route takes every length because the measured curve has no crossover
worth keeping. At 2–64 rows the mixer through FLA took 1.26–1.44 ms against
the references' 1.56–1.72. From 160 rows FLA is faster (6.0 against 8.5 ms at
512). Between them the two are within 7%. The references' conv also pays
MIOpen's Find on the first call at every length its find-db lacks. One
mixer's first call took 16–29 ms at most lengths from 2 to 192 rows against
1.6–3.4 ms after it, 56 ms at 512, 114 ms at 1,024 and 263 ms at 2,048.
FLA's kernels do not key on the exact length. The conv compiles and
autotunes once per 1,024-row bucket on first use (96 ms at 2,048 rows), and
Triton's cache keeps that across processes.

Feeding the scan BF16 q, k and v was measured and is not served. On
Lightning it was 1.5× faster again: 30 ms against 46 for a 4,096-token mixer,
and a 4,096-token prefill at 1,770 tok/s against 1,540. It moved the output
error to 0.99–1.07× the references' and the state error to 0.95–1.18×. Its
parity gate passed at 1.22× the twin floor's mean KL, against 1.06× for the
fp32 route.

## Fused decode kernels

On gfx1151 an MoE decode step was bound by the host's kernel launches, not by
the bytes it read. Qwen3-30B-A3B-Instruct-2507 launched 4,008 kernels a token
(83 a layer) and Ornith-1.5-35B-A3B 3,471; with every compressed kernel
stubbed (`bench/host_floor.py --pack-dir`) the step still took 18.2 of 39.6 ms
and 22.1 of 38.6 ms. Most launches were transformers' elementwise chains
around the weight reads: eight for each Qwen3 RMSNorm and ten for each
zero-centred Qwen3.5 one, the rotary and the cache's `torch.cat`, SDPA's
math path, the router's softmax and sort, the experts' gate and combine, and
a GatedDeltaNet's decode convolution and gates.

`serving/fusion.py` binds forwards that run each such chain as one Triton
launch (`serving/fusion_kernels.py`, and the experts' two in
`codec/radix_ops.py`), on every arm alike through `kernel_route.py`:

| Fusion | What runs as one launch | Launches before |
|---|---|---|
| `norm` | every RMSNorm of the Qwen3, Qwen3-MoE, Qwen2, Qwen3.5 and Qwen3.5-MoE classes (input, post-attention, `q_norm`/`k_norm`, the final norm, the DeltaNet gated norm), at any row count | 8, 10 or 12 a call |
| `attn` | at one token with no mask over the bench's `DynamicLayer` or serve's `LiveStaticLayer`: `q_norm`, `k_norm`, the rotary and the cache write; then attention over the cache's grouped KV heads, the Qwen3.5 sigmoid gate in its store | about 28 an attention layer (more past 256 keys) |
| `moe` | the router's softmax, stable top-k and renormalization (its logits through the narrow GEMV); the experts' gate_up with `act(gate) * up`, and their down with the slots' weighted sum, the shared expert as slot k+1 inside both | 11 for the router; 6 for the experts, 4 more to append a shared slot |
| `deltanet` | at one token over a previous state with fla's recurrence routed: the conv state's shift, the depthwise conv, its silu and the beta and g gates; fla's recurrence then reads the grouped key heads without `repeat_interleave` | about 20 a GatedDeltaNet layer |
| `mamba` | at one token over a previous state (three launches): the conv state's shift, the depthwise conv and its silu; the selective state update, the fp32 state read and written once; the gated RMSNorm | 36 a Mamba2 layer between its projections |

Each kernel keeps the chain's roundings: an intermediate the torch chain
rounds to bf16 is rounded to bf16 at the same point. What moves is a
reduction's order (the RMSNorm's sum of squares, the attention's sums, a
GEMV row) and a transcendental's last bit. The fused attention keeps fp32
from the scores to the output, as SDPA's math path does for bf16 inputs
(`allow_fp16_bf16_reduction_math_sdp` off), with an online softmax over the
keys and, past 256 keys a KV head, splits merged by their log-sum-exp; it
reads grouped KV heads in
place, so it never copies K and V per query head. It took 16 µs where
SDPA's math path took 69 µs at 70 cached keys (Qwen3-30B-A3B's head shape),
and 0.27 ms against 9.0 ms at 16,000 (Qwen3.6-35B-A3B's). A `DynamicLayer`'s keys and values become
views of a buffer with spare rows, adopted once and grown by half when full,
where `DynamicLayer.update` concatenated the whole cache every step. Every
other call (prefill, a mask, a sliding or static cache, CPU tensors) runs the
class's own forward; a speculative verify's rows have their own fused path
([below](#the-speculative-verify)). A speculative verify's DeltaNet capture
installs itself over the fused forward and chains to it.

The `moe` fusion takes Nemotron 3.5's sigmoid router too: at up to eight
rows its logits come from the narrow GEMV over the BF16 weight with an fp32
input (exact products, fp32 sums), where Transformers 5.19 copied the weight
to fp32 every call and ran an fp32 GEMM; the selection is the stable sigmoid
router's. Transformers 5.26 holds the router weight in fp32
(`_keep_in_fp32_modules_strict` lists `gate.weight`), and the GEMV takes a
BF16 weight only, so on 5.26 the router runs the stable sigmoid router's
fp32 `F.linear`; the measurements below are 5.19's. On Lightning's real layer 1 over 8,192 tokens that picked the
same experts as transformers' logits on every token (`bench/nemotron_router.py`).
The `mamba` fusion's kernels compute their transcendentals with libdevice's
functions, the ones torch's ROCm kernels call, and keep the torch chain's
roundings with fp fusion off: on Lightning's layers the conv output and the
fp32 state after 1,024 steps were the fallback's bit for bit
(`bench/nemotron_mamba.py`); where MIOpen's conv solver is not the correctly
rounded sum (Bolt's 10,240 channels, 0.07% of outputs) the kernel is.

Each fusion has a switch, `DRINKME_FUSED_NORM`, `DRINKME_FUSED_ATTN`,
`DRINKME_FUSED_MOE`, `DRINKME_FUSED_DELTANET` and `DRINKME_FUSED_MAMBA`: `0`
leaves transformers' own forward in place, and `1` forces the fusion on any
accelerator. Unset, a fusion is on where its parity gate passed
(`fusion.DEFAULTS`, `fusion.TARGET_FAMILIES`; the [defaults
table](#serving-kernels) at the top): every fusion on gfx1151, and on sm80
(the A100) for the MoE families gated there. Elsewhere it is off, dense
families on sm80 and other CUDA cards included, whose captured decode steps
were verified with transformers' forwards. A model binds only the fusions it
has layers for: `qwen3_moe` takes `norm`, `attn` and `moe`; Lightning takes
`moe` and `mamba`. The A100 gates, at the defaults, against the twin floor
(`bench/moe_agreement.py`, A100-SXM4-80GB):

| model | fusions bound | mean KL vs the twin floor | top-1 |
|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 (2026-11-01) | norm, attn, moe | 1.256× | −0.29 pp |
| Qwen3.6-35B-A3B (2026-11-02) | norm, attn, moe, deltanet | 1.240× | +0.04 pp |
| Ornith-1.5-35B-A3B (2026-11-02, an A100 80GB PCIe) | norm, attn, moe, deltanet | 1.059× | −0.04 pp |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B (2026-11-02) | moe, mamba | 0.951× | +0.06 pp |

Startup prints `[drinkme] fused:` with what it bound; the routing record carries
`fused` and the engine string carries `fused <names>`
([the engine string](bench.md#the-engine-string)).

The fusions change floating-point order, so the gates are output agreement,
never token identity. `bench/moe_agreement.py arm --name` runs the fused
pack beside the compressed arm and judges it against the same BF16 noise
floors ([MoE models](bench.md#moe-models)); `bench/fused_agreement.py` runs
the dense gates' near-tie rule, the fusions off against on, over one loaded
pack. `bench/decode_launches.py` counts a step's launches by module and
times the host floor.

On gfx1151 (2026-10-23), one loaded pack, each fusion added in turn:

| Model | Unfused | + `norm` | + `attn` | + `moe` | + `deltanet` |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 | 25.3 tok/s, 4,008 launches | 28.1, 2,657 | 32.0, 1,313 | 38.7, 689 | — |
| Ornith-1.5-35B-A3B | 25.9, 3,471 | 29.3, 2,232 | 30.0, 1,902 | 35.2, 1,222 | 39.8, 712 |
| Qwen3.6-35B-A3B | 25.9, 3,471 | 29.3, 2,232 | 30.0, 1,902 | 35.1, 1,222 | 39.7, 712 |
| Qwen3.5-9B (dense) | 15.9, 2,239 | 16.9, 1,246 | 17.1, 982 | — | 17.9, 574 |

Every step passed the MoE parity gate on all three MoE models
(the final steps' mean KL 1.61×, 1.07× and 1.05× the twin floor's,
bound 2×) and the near-tie rule on Qwen3.5-9B (15 of 32 prompts part within
256 tokens, all at a near-tie). The 30B moves most, at the
RMSNorm: the fused norm is as exact as transformers' (on 8.4M outputs, 52
differed, in both directions, and both matched the exact-variance result
equally often), and an MoE turns a one-ulp reorder into a different expert
at a router near-tie.

On NVIDIA-Nemotron-3.5-Lightning-30B-A3B's sip pack (2026-10-24, a 145-token
prompt, 128 greedy tokens, median of 5, eager, the bench's own arm loaders
and `route_kernels`), each change in turn, the bench's stock arm beside it:

| | compressed | stock | launches a token |
|---|---|---|---|
| ragged rows on the scheduled decoder, no fusion | 20.4 tok/s | 23.1 | 2,073 |
| + Lightning's widths on the lean decoder, its expert twin rows | 25.0 | 23.3 | 2,073 |
| + `mamba` | 29.4 | 26.9 | 1,314 |
| + `moe` (the sigmoid router's GEMV) | 31.5 | 28.2 | 1,291 |

The `mamba` fusion is on by default on gfx1151 since the MoE parity gate
passed on this pack with it and the router GEMV (2026-10-25; [MoE
models](bench.md#moe-models)), and on sm80 since the A100 gate above
(2026-11-02). The sigmoid router's GEMV is bound with the `moe` fusion but
does not run under transformers 5.26, which holds the router weight in fp32
([above](#fused-decode-kernels)); the tables here are 5.19's. Over 8,192 teacher-forced positions against
stock's own greedy continuation (experts on transformers' `grouped_mm`,
the Mamba torch references, every fusion off):

| | mean KL | top-1 | worst prompt (÷ the floor's mean) |
|---|---|---|---|
| floor B, the twin arm | 6.93e-3 | 98.71% | 2.50× |
| floor A, eager experts | 6.83e-3 | 98.73% | 3.31× |
| compressed, no fusion | 6.73e-3 (0.97× B) | 98.82% | 2.26× |
| compressed, `mamba` and the router GEMV | 7.17e-3 (1.03× B) | 98.60% | 2.21× |

Each compressed arm was bitwise the twin at its served rows under the same
fusions at all 8,192 positions. Before the gate could read nemotron_h the
two shipped off (`DRINKME_FUSED_MAMBA=1` and a separate opt-in for the
router turned them on); `DRINKME_FUSED_MAMBA=0` and `DRINKME_FUSED_MOE=0`
turn them off.

## The speculative verify

An MTP or n-gram cycle verifies its drafts in one trunk forward over the
k + 1 rows ([speculative decoding](serve-speculation.md)). On a dense trunk
the multi-column kernel reads each weight once for the batch and the verify
costs little more than a step. On the Qwen3.5 MoE it did not: on
Ornith-1.5-35B-A3B at a 260-token context a 2-row verify took 37.0 ms and a
5-row one 57.0, against 23.9 for one token, because each row brought its own
experts and because the fused one-token kernels above dropped out at two
rows. Three fused pieces serve a verify's 2 to 8 rows:

| Piece | What runs | Switch |
|---|---|---|
| attention | over serve's live cache, when the mask is the verify's own lower-right `CausalBias` ([MTP suffix attention](#mtp-suffix-attention)): the T tokens' `q_norm`, `k_norm`, rotary and cache writes in one launch (`fusion_kernels.qk_rope_cache_rows`, bitwise the one-token kernel per token), then attention for the T × G query rows of each KV head with row (t, g) seeing keys up to the cache's length plus t, split and merged as the one-token step is (`attn_rows`) | `DRINKME_FUSED_ATTN` |
| DeltaNet | the capture's conv window, every row's convolution and the beta and g gates in one launch (`fusion_kernels.deltanet_conv_gates_rows`, bitwise the one-token kernel row by row), then fla's recurrence one position at a time on the grouped key heads, as the one-token step calls it | `DRINKME_FUSED_DELTANET` |
| experts | at 2 to 4 rows, the rows' (token, slot) pairs deduplicated on the device (`radix_ops._union_plan`, one program, no host sync), each distinct expert's gate_up and down rows decoded once and dotted with every row's activation, then each token's slots combined in slot order (`radix_ops.experts_union`); the fused per-pair route's roundings. One row keeps the per-pair route; five or more take the [grouped route](#moe-experts) where it is on, the per-pair route elsewhere | `DRINKME_FUSED_MOE` (the grouped route: `DRINKME_EXPERTS_GROUPED`) |

Off, each piece is the path it replaced: transformers' multi-row forwards
for attention and DeltaNet, the per-pair route for the experts.
`DRINKME_FUSED_VERIFY=0`, an instrument setting, puts all three back on those
paths with every one-token fusion left as it is: the A/B.

On Ornith-1.5-35B-A3B (gfx1151, 2026-10-24; `bench/mtp_verify_cost.py`, each
piece added to the ones before it, milliseconds a verify, median):

| Rows | Context | Before | + DeltaNet | + experts | + attention |
|---|---|---|---|---|---|
| 1 | 27 tokens | 23.78 | 23.67 | 23.68 | 23.82 |
| 2 | 27 tokens | 36.97 | 33.29 | 31.97 | 30.14 |
| 3 | 27 tokens | 43.52 | 39.90 | 37.33 | 35.65 |
| 4 | 27 tokens | 50.26 | 47.08 | 44.36 | 43.53 |
| 2 | 4,640 tokens | 62.23 | 58.58 | 56.48 | 30.14 |
| 3 | 4,640 tokens | 68.61 | 65.17 | 63.88 | 37.04 |

The experts route was chosen per row count on one real layer over recorded
verify routes (`bench/moe_verify_routes.py`): the union took 0.83, 0.79 and
0.74 of the per-pair route's time at 2, 3 and 4 rows on layer 20, 0.91, 0.96
and 0.97 on layer 3, whose rows share fewer experts; from 5 rows it was no
faster, so the per-pair route kept them until the grouped route took them.
On Qwen3.6-35B-A3B (`bench/mtp_verify_cost.py --configs grouped`, a 27-token
context) the grouped route took a whole 5-row verify from 52.3 to 44.9 ms and
an 8-row one from 72.4 to 57.9 ms; 1 to 4 rows did not change. The family's
MTP verifies 2 rows at its default depth (`mtp.FAMILY_DEPTH`), so the grouped
route serves its MTP verify under `DRINKME_MTP_DEPTH` of 4 or more, and the
n-gram proposer's verifies of up to 6 rows (`ngram.DEFAULT_TOKENS`, 5 drafts)
from 5 rows on the Qwen MoE models. Lightning never speculates
([Mamba2 mixers](#mamba2-mixers)). The attention and DeltaNet pieces
key on the dense Qwen3.5 classes too: on Qwen3.5-9B's MTP (depth 4) they
took decode from 1.53, 1.83 and 1.30× speculation off to 1.65, 1.95 and
1.36× on the three speculation prompts, every place its greedy text parted
from serial decode a near-tie.
The prefill route (both records
decoded to a transient) took 14 to 21 ms a layer at every row count up to 8,
against well under 1.3 ms for either decode-side route. The parity gate on
the served path passed on both 35B-A3B models
([MoE models](bench.md#moe-models)).

## CUDA graphs

On NVIDIA an eager decode step is limited by the host: a Qwen3-8B token
launches about 2,000 kernels. On CUDA, `drinkme serve` and every arm of
`drinkme bench` capture the decode step once per cache as a
`torch.cuda.CUDAGraph` and replay it. Speculative verify steps are captured
too, one graph per width. Prefill stays eager. The boot log reports
`[drinkme] decode step:` with the mode. `DRINKME_CUDA_GRAPHS=0` forces eager.
ROCm, Metal and the CPU never capture a graph.

Graph mode is on only for the model families and modes on the `VERIFIED`
list (`serving/cudagraph_fit.py`, which `serving/cudagraph.py` reads). A
family goes on the list once
`bench/cuda_graph_gate.py` has shown three things on a CUDA card: graph
replay is bitwise equal to the same step run eagerly, serve's own generate
in graph mode agrees with eager decode and with the stock arm except at
near-ties, and the step is no slower than the eager step at 4k and 16k live
tokens. The list is keyed by family, not
by compression profile: each family on it passed on a sip pack and on a
gulp pack, the two profiles `drinkme pack` writes (`GATED_PROFILES` in
`serving/cudagraph_fit.py`). `qwen3_moe` is on it for the decode step only:
its speculative verify widths replayed bitwise and agreed with serial
decode within each arm, but across arms one n-gram run parted at a margin
of 0.75 where the stock arm's top two were tied, above the near-tie bound,
so a speculating `qwen3_moe` request decodes eager. Its static step needs
`cudagraph.register_masks`: transformers' `Qwen3MoeModel` builds its mask
from whatever mask it is given, where `Qwen3Model` takes a prepared one.
The Qwen3.5 MoE (`qwen3_5_moe_text`, Qwen3.6-35B-A3B on an A100) is on it
for the decode step and the verify widths: every serve run, within and
across arms, agreed or parted at a near-tie, and the parity gate through
the verify's trunk at 6 rows a step (n-gram's widest) passed at 1.27× the
twin floor's KL. Its MTP head loads by default on gfx1151 only, so on
CUDA it verifies n-gram's widths; `--spec mtp` there was not gated.
`nemotron_h` (Lightning) is on it for the decode step, which is all it
serves: a tree with Mamba2 mixers never speculates. Its static step skips
the empty cache entries transformers gives its MoE layers
(`cudagraph.STATELESS_KINDS`) and snapshots each Mamba2 layer's conv and
recurrent state as it does DeltaNet's.
The list is keyed by family, not by card: the MoE families on it were
gated on an A100 only, but graph mode turns on for them on every CUDA card,
and no MoE pack has run on an H100 ([Known
limits](../CHANGELOG.md#known-limits)). A family that is not on the list,
a cache layout the step cannot take (sliding-window layers), and a failed
capture each decode eager, with one line saying so. A capture failure
never fails a request or a bench run.

The captured step reads the whole KV allocation. Attention gets the live
length as a device tensor through the `seqused_k` argument of torch's flash
kernel, so it reads only the written rows and handles grouped-query heads
without copying K and V. A masked `StaticCache` would attend across the
whole allocation, which is the cost `serving/kvcache.py` avoids. The prefix
cache's rewinds, context checkpoints and slot restores write the same
tensors in place, so a slot's graphs survive them. Sleep drops the slots
and their graphs with them.

All of a cache's graphs share one memory pool, and a DeltaNet hybrid's
verify graphs write each row's recurrent state into one buffer per cache.
A cache's graphs then hold the pool (at most 98 MiB measured) plus, on a
hybrid, 144 MiB per verify row but the last: 674 MiB for Qwen3.8-27B at MTP
depth 4, where one private pool per graph held 2.4 GiB. The server captures
every step a request can replay right after its prefill, so the warm-up
request captures them for the first slot and no width is captured
mid-stream. `serving/cudagraph_fit.py` owns the arithmetic. The load check
charges it per cache beside the prefix slots, and graph mode that would
leave less than the fit check's 10% margin decodes eager with a line
saying so. The serve picker and bench's fit point charge the same bytes on
an NVIDIA card. `DRINKME_CUDA_GRAPHS=0` charges nothing.

Against the eager step, graph mode changes the attention kernel (the flash
kernel over the allocation instead of SDPA over the live window). Near-tie
greedy tokens can therefore differ, the class described in
[numerical behavior](method.md#numerical-behavior). Bench records carry the
mode in the engine string's `decode` segment
([the engine string](bench.md#the-engine-string)), and both arms of a run
take the same step path.

## Attention backend on CUDA

On an H100 (sm90) torch picks cuDNN attention, which builds an execution
plan for every new sequence length and caches it per thread. `drinkme
serve` runs each request on a fresh HTTP handler thread, so an eager
decode paid a plan build at every step: every step is a new length.
Qwen3-8B served eager at 21–41 tok/s, against 71–80 with cuDNN excluded.
Prefill on a fresh thread was slower with cuDNN at 1k, 4k and 16k prompt
tokens on Qwen3-8B and Qwen3.8-27B. On CUDA drinkme therefore turns
torch's cuDNN SDPA flag off for the process (`sdpa.route`, called from
`kernel_route.route_kernels`, so serve and every bench arm run the same
attention), and torch takes flash, then mem-efficient, then math, for
decode and prefill alike. The boot log says `[drinkme] attention: cuDNN
SDPA excluded on CUDA`. ROCm, Metal and the CPU keep torch's choice. On
an L4 torch offers cuDNN attention but picks flash at Qwen3-8B's decode
and prefill shapes, so nothing changes there.

The captured CUDA-graph steps and the MTP suffix bias never took cuDNN,
so graph-mode decode is unchanged; eager decode, prefill and the MTP head
change backend. That changes floating-point order on H100, so near-tie
greedy tokens can differ ([numerical behavior](method.md#numerical-behavior)).
`DRINKME_CUDNN_SDPA=1` keeps torch's choice for A/B runs, everywhere: the
MTP head's attention pays the plan builds again too, and the served
Qwen3.8-27B drops from 68 to 19 tok/s in graph mode;
`bench/serve_fixes.py --what ttft` measures prefill both ways on a fresh
thread.

## QSA indexer

A `qwen4_exp` or `qwen4_moe` model's QSA (sparse attention) layers keep their KV and,
beside it, one pooled key per group of `indexer_compress_ratio` (r) tokens.
Each query scores the groups it sees whole, keeps the top
`indexer_budget / r` of them, and attends to their tokens plus its
incomplete group. transformers 5.26's indexer takes the row's cumulative
valid-token counts and returns KV indices; drinkme serves the same
selection on either of two routes, over the same cache:

- `batched`, the default (`serving/qsa.py`): transformers' projections,
  pooled keys and cache write, then its scores and top-k a chunk of
  queries at a time, each chunk's score tensor at most 128 MiB (transformers
  builds [batch, queries, heads, groups] float32 in one piece: 4.3 GB for a
  32,768-token prefill over 8,192 groups with 4 heads). A forward whose
  queries see at most budget + r - 1 tokens (2,051 on Qwen3.8-Flash-Next)
  keeps every token it sees, so it skips the scoring and returns their
  indices; that is decided from the counts' width, with no device read.
- `reference` (`DRINKME_QSA=reference`): transformers' own indexer.

Where two groups tie at the top-k boundary the routes may keep different
ones, because `torch.topk`'s order within a tie depends on its input's
length. The CPU suite therefore holds the batched route to the reference by
selection on tie-free scores (`tests/test_qwen4_exp.py`).
`bench/qwen4_agreement.py` compares both routes with transformers by KL and
top-1 (its `stock` and `stock-refqsa` configs), and times the prefill on
each route.

The cache layer is `kvcache.LiveStaticCompressedLayer`. Like every full
layer of the prefix slot, it hands attention the live window. Its pooled
keys are sized from the slot's length rather than from the first prompt, so
a slot saved by one request restores into another. Beside the pooled keys
it keeps each token's raw indexer state (key, cos and sin) and the
valid-token count at each position. With them it rewinds by length to any
position, mid-group included, as a rejected draft, a context checkpoint or
a slot cut needs: it rebuilds the incomplete group's tail. Per token of the
slot's length, each QSA layer holds its KV, the raw state
(`indexer_head_dim` + 2 × the rotary dim, BF16), an 8-byte count and
1/r of a pooled key (2,048 + 512 + 8 + 64 bytes at head_dim 256 with 2 KV
heads, `indexer_head_dim` 128, rotary dim 64 and r = 4), which is what
`packs.kv_gib_per_token` charges.

## Kernel routes by name

Each kernel route, and the fused decode kernels, has one name per surface
(the MoE router's selection has no switch and no engine segment, and the QSA
indexer prints no boot line):

| Route | Environment variable | Boot line | `environment.engine` segment | `raw.<arm>_routing` keys |
|---|---|---|---|---|
| [DeltaNet recurrence](#deltanet-recurrence-kernel) | `DRINKME_DELTANET_KERNEL` | `[drinkme] deltanet recurrence:` | `deltanet` | `deltanet_kernel` |
| [DeltaNet prefill convolution](#deltanet-prefill-convolution) | `DRINKME_DELTANET_CONV` | `[drinkme] deltanet prefill convolution:` | `conv` | `deltanet_conv` |
| [Narrow GEMV](#narrow-gemv) | `DRINKME_NARROW_GEMV` | `[drinkme] narrow gemv:` | `narrow-gemv` | `narrow_gemv`, `narrow_count` |
| [Stock GEMV](#stock-gemv) | `DRINKME_STOCK_GEMV` | `[drinkme] stock gemv:` | `stock-gemv` | `stock_gemv` |
| [Raw GEMV](#raw-gemv) | `DRINKME_RAW_GEMV` | `[drinkme] raw gemv:` | `raw-gemv` | `raw_gemv` |
| [Stock experts](#stock-experts) | `DRINKME_STOCK_EXPERTS` | `[drinkme] stock experts:` | `stock-experts` (MoE models only) | `stock_experts` (MoE models only) |
| [Grouped experts](#moe-experts) | `DRINKME_EXPERTS_GROUPED` (the switch: `DRINKME_EXPERTS_PREFILL_MIN`) | `[drinkme] experts prefill:` | `experts` (MoE models only) | `experts_prefill` (MoE models only) |
| [MoE router](#moe-router) | none | `[drinkme] moe router:` | none | `moe_router` (MoE models only) |
| [Fused decode kernels](#fused-decode-kernels) | `DRINKME_FUSED_NORM`, `_ATTN`, `_MOE`, `_DELTANET`, `_MAMBA` | `[drinkme] fused:` | `fused` (when any ran) | `fused` (when any ran) |
| [Mamba2 prefill](#mamba2-prefill) | `DRINKME_MAMBA_PREFILL` | `[drinkme] mamba prefill:` | `mamba-prefill` | `mamba_prefill` |
| [Mamba2 mixers](#mamba2-mixers) | `DRINKME_FUSED_MAMBA` (the one-token step), `DRINKME_MAMBA_PREFILL` (the prefill) | `[drinkme] mamba:` | `fused` names `mamba`; `mamba-prefill` | `fused`, `mamba_prefill` |
| [QSA indexer](#qsa-indexer) | `DRINKME_QSA` (`batched` or `reference`) | none | `qsa` (`qwen4_exp`, `qwen4_moe` models only) | `qsa` (`qwen4_exp`, `qwen4_moe` models only) |
| [N-gram table placement](models.md#qwen4s-n-gram-table) (not a kernel: where the table is held) | `DRINKME_NGRAM_TABLE` (`mapped` or `device`; unset, mapped on Linux) | `[drinkme] n-gram table:` | `ngram` (models with an n-gram table only) | `ngram_table` (models with an n-gram table only) |
