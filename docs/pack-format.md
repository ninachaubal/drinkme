# Pack format

A pack is self-contained: besides eligible Linear weights and metadata, it
carries an [embedded checkpoint](#the-embedded-checkpoint) — the source
checkpoint's config, tokenizer, generation defaults, and the tensors the
codec does not pack (embeddings, norms, biases, ineligible projections) — so
it loads with no source checkpoint and no network. One pack serves every
platform: CUDA, ROCm, and Metal read the same files ([Apple
silicon](metal.md)). The NumPy codec is torch-free at import; model-level
packing uses torch to read checkpoints. The source checkpoint is needed only
to write a pack (`drinkme pack`) and by `drinkme bench`'s stock and twin
comparison arms, which measure against the uncompressed weights on purpose
([below](#the-embedded-checkpoint)); once a pack exists, serving and
`verify` never touch it, so it can be deleted.

This is **pack format 1** (`formatVersion: 1` in `meta.json`; `format_version`
on every loaded tensor dict). The BF16 codec
uses exponent tiers and stores the sign and mantissa unchanged, with decoding
inside the GEMV kernel. See [method](method.md#the-method). The two compression
profiles are **sip** (the default, faster) and **gulp** (smaller).
`meta.json` records the choice as `profile: "sip"` or `profile: "gulp"`.

All pack entry points reject missing or unsupported format versions. This
includes `iter_pack_dir`, `load_pack_dir`, the pack menu, `serve`,
`bench --pack-dir`, and `verify`. The serving loader checks the version before
hashing the files or resolving a snapshot. Packs must be rebuilt; there is no
migration. Each entry point returns the same error:

```text
<dir>: unsupported pack format <n> (this drinkme reads format 1); re-pack with `drinkme pack --model <repo> --replace`
```

where `<n>` is the version seen (`(none declared)` when the field is missing)
and `<repo>` is the pack's own `hfRepo`.

## Per tensor

Every tensor is one `.npz` whose `scalars` blob names its kind. A pack holds
two kinds:

| Kind | Discriminator | Arrays | Scalars |
|---|---|---|---|
| coded | `codec: "radix"` (the tensor-encoding tag: an exponent-radix coded tensor) | `rx_palette` (uint8, the exponents in code order, unpadded), `rx_offsets` (uint32 word directory, one per 1024-weight block plus a final sentinel), `rx_data` (uint32, the concatenated block streams) | `R`, `C`, `bpw`, `profile`, `widths`, `block_size` (1024) |
| raw | `codec: "raw"` | `raw_bits` (uint16 `[R, C]`, the BF16 bit patterns verbatim) | `R`, `C`, `bpw` (16.0) |

**Source dtype.** Packed tensors preserve the checkpoint's BF16 bits without
casting. `drinkme check`, packing, and loading reject a checkpoint if any otherwise
eligible tensor uses another dtype, naming the tensor. This includes FP16 and
FP32 releases and BF16 releases with a single wider eligible Linear. Tensors
outside the packed set (embeddings, norms, biases, and small projections) may
use wider dtypes; the loader converts them to BF16 as
`from_pretrained(dtype=bf16)` would.

A **coded** block is 1024 consecutive weights of one row. Each block stores the
sign+mantissa bytes of its weights literally, then one code stream per
exponent tier: a tier of width *w* has 2^*w* − 1 palette codes for the most
frequent exponents and one escape code to the next tier; the last tier stores
the 8-bit exponent itself. The `widths` tuple is the compression profile; the per-tensor
palette orders the exponents by frequency. Every bit pattern — signed zeros,
subnormals, inf, every NaN payload — round-trips, and every block decodes
independently (the directory is what lets one program own one block, or one
row).

### Compression profiles

Choose one compression profile when packing. `meta.json` stores it as `profile` and
`profileWidths`, and each coded tensor's manifest descriptor repeats it.
Re-encoding a tensor with another compression profile fails both the manifest and file-hash
checks.

| Compression profile | `widths` | Qwen3-8B, weighted bpw | Qwen3-8B resident bytes | How to select | Default pack directory |
|---|---|---|---|---|---|
| sip (default) | (3, 8) | 11.374 | 12,006,244,888 | `drinkme pack --sip`, or nothing | `<org>--<model>@<rev>` |
| gulp | (2, 2, 4, 8) | 10.903 | 11,575,275,304 | `drinkme pack --gulp` | `<org>--<model>-gulp@<rev>` |

Sip has two tiers and no per-block schedule. Gulp has four tiers and uses
about 4% fewer bytes. In maintainer measurements, sip was the faster compression profile
at M=1 on the bandwidth-bound devices tested (Strix Halo, L4, A10G), and
gulp's decoding cost was better absorbed by L40S and H100. On a 48 GB card both
fit Qwen3.8-27B (gulp 37.8 GB resident, sip 39.2 GB), and sip was faster. Use
gulp when sip exceeds the available memory.

The two flags are mutually exclusive. `serve`, `verify`, and the MLX bench
resolve a model to sip's directory (the torch bench re-packs in memory unless
given `--pack-dir`); use `--pack-dir` to serve or bench a gulp pack.

The stored `bpw` covers the payload. Device allocations also include padded
per-tier lookup tables, a zero-filled buffer after the streams, and, for
compression profiles with more than two tiers, a 2-byte-per-block schedule. The schedule
contains nonterminal stream lengths computed at load time. The zero-filled
buffer is as large as the widest possible block; see
[verification](#verification).

`residentBytes` in `meta.json` counts the loader's runtime arrays and all
weights loaded raw. The loaders hold a raw floating tensor in BF16, as
transformers' `from_pretrained(dtype=bfloat16)` does, except one the model
class lists in `_keep_in_fp32_modules_strict`, which `from_pretrained` keeps
in float32 and so do the loaders (`serving/checkpoint.fp32_strict`):
nemotron_h's router bias, `e_score_correction_bias`, stored F32, whose
per-expert differences sit under a large common offset that BF16 rounds
away, and from Transformers 5.26 its router weight, `gate.weight`, stored
BF16 and widened exactly. `residentBytes` charges those at 4 bytes a value
(a nemotron_h pack written under 5.19 charges the router weight at 2). No
other family drinkme serves lists any.

### Raw fallback

If either the stored or device representation would reach the size of the raw
BF16 tensor, the encoder stores that tensor raw. `swap.RawLinear` serves it
through plain `F.linear` on every route. `meta.json` records
`rawFallbackTensorCount` and `rawFallbackBytes`. No tested real checkpoint has
needed this fallback (0 of 253 tensors on Qwen3-8B at every compression profile); an
adversarial toy in the test suite exercises it.

`meanBpw` is the unweighted average of per-tensor costs. `weightedBpw` is
total payload bits divided by packed weight count. Both cover the trunk's
packed population — coded and raw-fallback tensors; they exclude raw weights
and the separately accounted `mtp/` head. Use the weighted figure when
estimating the packed population's size. Outside `meta.json` they go by the
[lexicon](../lexicons/README.md)'s names: `weightedBpw` is `bitsPerWeight`
and `meanBpw` is `meanTensorBitsPerWeight`, in a measurement record's
`compression` block and under `drinkme` on `/v1/models`.

## `meta.json`

| Field | Contents |
|---|---|
| `formatVersion` | 1 |
| `hfRepo`, `revision` | the caller's coordinates: the repo and the revision the pack directory is named for (`source`, below, is the resolved identity) |
| `profile`, `profileWidths`, `blockSize` | compression profile (`sip` or `gulp`), tier widths, and block size; the profile also appears in `/v1/models` as `drinkme.compressionProfile`, boot logs as `profile`, and benchmark records as `compression.profile` |
| `dtype`, `sourceDtype` | `bf16`; `sourceDtype` records the dtype read by the packer, which rejects other dtypes for eligible tensors |
| `tensorCount`, `meanBpw`, `weightedBpw` | the packed population, a vision tower's Linears included; `meanBpw` = `meanTensorBitsPerWeight` and `weightedBpw` = `bitsPerWeight` in the record and on `/v1/models` |
| `radixTensorCount`, `radixBytes` | coded tensors and their npz bytes |
| `rawFallbackTensorCount`, `rawFallbackBytes` | the raw fallbacks |
| `rawTensorCount`, `rawResidentBytes` | tensors the loader streams raw, from the embedded checkpoint |
| `packedBytes`, `residentBytes` | the npz sum; the measured device footprint plus the raw remainder |
| `radixEncoder`, `radixEncodeSeconds`, `packSeconds` | `native` (the C++ encoder, JIT-built) or `numpy`; both write the same bytes |
| `tensors`, `sha256`, `tensorInfo`, `manifestSha256`, `source` | the file hashes and manifest, below |
| `embedded` | the embedded checkpoint: `files` (file name in `checkpoint/` → SHA-256), `tensorCount`, `tensorBytes`, `bytes`; required — a pack missing it is refused at load ([below](#the-embedded-checkpoint)) |
| `mtp*` | the MTP head sub-pack's headline numbers, when the checkpoint has a head |
| `vision` | the vision tower's share of the pack, when it carries one: `tower`, `paths`, `imageTokenId`, `tensorCount`, `packedTensorCount`, `residentBytes` ([below](#the-vision-tower)) |
| `experts` | an MoE pack's expert records, when it has any: `version`, `minDrinkme`, and per experts module its expert count and records ([below](#expert-records)) |

The loader ignores unknown keys.

## The launch schedule

At load time, the decoder selects blocks per program and warps for each tensor
from [`codec/radix_schedule.py`](../src/drinkme/codec/radix_schedule.py).
The table is keyed by box class (`box_class()`), compression profile family, and
tensor shape class. The box class is `cuda` on NVIDIA and an AMD target on
ROCm, identified through `gcnArchName`: `gfx1151` or `gfx1102`, which have
their own rows, and `gfx1151` for any other AMD target.
The schedule is part of the code, so changing it does not require re-packing.

| Class | Rule | Qwen3-8B tensors | sip on gfx1151: M=1 (blocks/program, warps) | sip on cuda: M=1 | sip on gfx1102: M=1 | sip on gfx1151: mc | sip on cuda and gfx1102: mc | scheduled (gulp) on gfx1151 and cuda: M=1 | scheduled on gfx1102: M=1 | scheduled: mc |
|---|---|---|---|---|---|---|---|---|---|---|
| head | R ≥ 32768 | `lm_head` 151,936×4,096 | whole row, 1 | whole row, 4 | 1, 1 | whole row, 1, scalar | 1, 1 | 1, 1 | 1, 2 | 1, 1 |
| narrow | R ≤ 1024 | k/v_proj 1,024×4,096 | whole row, 1 | whole row, 4 | whole row, 2 | whole row, 1, scalar | 1, 1 | 1, 1 | 1, 2 | 1, 1 |
| long | ⌈C/1024⌉ ≥ 8 | down_proj 4,096×12,288 | whole row, 1 | whole row, 4 | 1, 1 | whole row, 1, scalar | 1, 1 | 1, 1 | 1, 2 | 1, 1 |
| wide | R ≥ 8192 | gate/up_proj 12,288×4,096 | whole row, 1 | whole row, 4 | 1, 1 | whole row, 1, scalar | 1, 1 | 1, 1 | 1, 2 | 1, 1 |
| square | else | q/o_proj 4,096×4,096 | whole row, 1 | whole row, 4 | 1, 1 | whole row, 1, scalar | 1, 1 | 1, 1 | 1, 2 | 1, 1 |

"scalar" is the multi-column kernel's accumulator (`mc_scalar` in the row):
each block's products for a column are summed into one FP32 scalar, where
every other row holds a [1024] FP32 vector per column across the program's
blocks. A whole-row multi-column program at one warp spills the vectors from
M = 4 on gfx1151 and holds the scalars without spilling. The scalar sum's
order is not the M=1 kernel's, so a multi-column column is within the
float64-oracle bound of the M=1 result (`bench/radix_mc_bitpin.py`) but not
bitwise it.

The gfx1151 rows come from rotation sweeps on gfx1151. CUDA sip rows use the
same sweep on L4, A10, A10G, L40S, and H100. RX 7600 XT sweeps cover both sip
and gulp. These rows come from maintainer rotation sweeps
(`bench/parity_rotation.py`); the ratios below explain the choices and are not
published results.

On gfx1102, sip is fastest with one block per program and one warp in four
shape classes. The narrow class is fastest with a whole row and two warps.
The gfx1151 configuration takes 1.04–1.08× as long per class. For gulp, one
block and two warps wins every class; the shared scheduled configuration is
5% slower. Other AMD targets use the gfx1151 rows until measured separately.

On gfx1151, sip's whole-row program with one warp takes 0.90–0.95× the time
of the `spike` configuration (one block per program, two warps). On the tested
NVIDIA cards, the whole-row program is fastest with four warps (on the L4, two,
with four within 1–3%) and slowest with one. The reason for this difference is not established. Triton uses 32-lane
warps on gfx10+, including gfx1151, so these configurations assign different
numbers of lanes per row; the choices are based on measured minima.

For compression profiles with a per-block schedule, whole-row programs are 1.3–2.3× slower
than one-block programs on gfx1151 under the scheduled decoder. Under the lean
gulp decoder the whole row at one warp no longer spills and is within 1–3% of
one block per program (2% faster on the head class), so gulp's row stays one
block at one warp. This is why the table has two compression
profile families. On NVIDIA the scheduled family's row is the same one
block per program at one warp, swept for gulp under `_decode_gulp_lean_cuda`
on an L4 and an H100 with Qwen3-8B. Of eight configurations it gave the
fastest decode step in graph mode on both cards (one block at two warps
was next, 1.08× on the L4 and 1.07× on the H100). An eager rotation sweep
found faster rows for single classes: the whole row at one warp took 0.48×
the time on the H100's narrow class (k/v_proj), where it saves the split-K
reduction's second launch. In graph mode `drinkme bench` ran that row at
0.99× the table's compressed tok/s on the H100 and 1.00× on the L4, because
a replayed graph launches the small reduction almost for free, so the row
stays one block at one warp on every class.

For A/B runs, `DRINKME_RADIX_SCHEDULE` accepts `table`, `table=gfx1151`,
`table=gfx1102`, `table=cuda`, `spike`, `tiles=…,warps=…`, a per-class JSON
object, or `@file`. The boot log reports the row and box class used for
each family.

On CUDA and ROCm builds, sip tensors whose rows are whole 1024-weight blocks decode
through a leaner decoder (`radix_kernel_gpu._decode_sip_lean`), on by
default: the same bits as the scheduled decoder from fewer instructions per
weight. It decodes each thread's eight lanes together, ranks their escapes
with integer arithmetic on 3-bit fields rather than per lane, places palette
entries and terminal bytes with shifts, and builds the FP32 weight directly.
`bench/radix_sass_count.py` counts 25.25 instructions per weight per thread
in the sm_89 GEMV loop, against 43.5 for the first lean decoder and 49.6 for
the scheduled one. On NVIDIA the sip decode is bound by instruction issue
rather than memory: under the first lean decoder an L4 held its 72 W cap at
about 1.1 GHz, and an H100 read at 0.20 of its bandwidth. That first lean
decoder took 0.93× the scheduled decoder's GEMV time per shape class on an
L4, and `drinkme bench` on Qwen3-8B went from 13.51 to 14.55 compressed
tok/s. On a CUDA build a ragged row (a width that is not a whole number of
blocks) runs it too when its width is a multiple of 8, as gemma-4-31B's
5376-wide q, k, v, gate and up projections are; a row at any other width
keeps the scheduled decoder. At an odd width the activation load cannot vectorize, so the lean
decoder's own 4-byte load sets the GEMV's register layout and the sum is
added in a different order from the twin's (`radix_ops.LEAN_RAGGED_ALIGN`).
On an H100, `drinkme bench --pack-dir` on gemma-4-31B-it sip went from 12.10
to 17.24 compressed tok/s with the ragged rows on the lean decoder (10.97
with the scheduled decoder on every row; eager decode, stock 22.8–24.2).
ROCm builds keep the scheduled decoder on ragged rows, with one exception:
the lean sip decoder serves the [expert records'](#expert-records) down rows,
whose widths (768, 512 and 704: one partial block each, multiples of 8) are
the ragged widths it has been gated at on AMD
(`radix_ops.LEAN_RAGGED_ROCM`). `bench/radix_twin_bitpin.py --only experts
--grid all --strict` under `DRINKME_RADIX_DECODER=lean` found the compressed
kernels bitwise the twin at each of them on gfx1151, at every launch-table
row, spike and twin row and every warp count (496 cases), and
`bench/moe_expert_microbench.py` timed the lean decoder at 0.88–0.94× the
scheduled one on 768-wide down rows. Nemotron-3.5-Lightning-30B-A3B's
hidden size, 2688, makes 99% of its packable bytes ragged, so its three
widths are in the set too: 1856 (its experts' down rows), 2688 (the experts'
up rows, `in_proj`, `q_proj`, the shared expert's up, the `lm_head`) and 3712
(the shared expert's down), gated the same way (2684 cases, and as served)
and timed by `bench/nemotron_experts.py` at 0.62–0.86× the scheduled
decoder, where the scheduled decoder left the codec slower than its own
twin. Other aligned ragged rows on AMD are not yet measured, and
`DRINKME_RADIX_DECODER=lean` reaches them for A/B runs.

On gfx1151 the lean sip decoder compiles to 25 AMDGCN instructions per weight
per thread against the scheduled decoder's 58 (one block per program, one
warp), and sip's M=1 row, the whole row at one warp, no longer spills (159
VGPRs against 256 with a 12-byte spill). On a sip pack of a Qwen3.8-27B
fine-tune (the 27B's shapes) its
M=1 GEMV took 0.94–0.99× the scheduled decoder's time per shape class under
sustained load, bitwise the scheduled decoder's on all 401 trunk tensors
(`bench/radix_lean_gate.py`), and serial decode went from 4.96–5.09 to
5.19–5.38 tok/s with byte-identical greedy text. Its larger effect is on the
multi-column kernel, which the scheduled decoder left bound on compute: summed
over the 27B's text-decoder radix Linears (`bench/verify_rows_linear.py
--kernel-arms`, each shape rotated over its layers), one M=5 verify step's
Linears took 214.8 ms under the scheduled decoder and the previous mc row
(one block, one warp, vector accumulators), 203.5 ms under the lean decoder
at that row, 188.6 ms with scalar accumulators at one block, and 175.6 ms at
the whole row with scalar accumulators; the M=1 step's took 177.5 ms under
the scheduled decoder and 162.7 ms under the lean one. That is gfx1151's sip
mc row in the table: an M=5 verify costs 1.08× the M=1 step's Linears, where
it cost 1.21×. On Qwen3-8B (`bench/parity_rotation.py`, layers 0 and 18 and
`lm_head`) the same row was the fastest of the three at M=5 (7.44 ms per
set against 7.72 for one block with scalar accumulators and 8.58 for the
previous row) and one block with scalar accumulators was fastest at M=2.
gfx1102 takes the lean sip decoder unmeasured, at its own rows.

On a ROCm build, gulp tensors whose rows are whole 1024-weight blocks decode
through a lean gulp decoder (`radix_kernel_gpu._decode_gulp_lean`), on by
default: the same bits as the scheduled decoder. It decodes each thread's
eight lanes together. Per tier, it reads the eight lanes' codes from one
32-bit window of the stream, keeps their escape flags as one bit per nibble,
gets each lane's rank and the group's total from one multiply, and runs one
prefix sum per block over one element per group. On gfx1151 the scheduled
decoder's gulp GEMV at one block per program and one warp used all 256
VGPRs and spilled to scratch, about 150 AMDGCN instructions per weight per
thread; the lean one compiles to about 65 with no spills (sip's scheduled
GEMV: 58). On Qwen3-8B it took 0.67–0.73× the scheduled decoder's GEMV time
per shape class, and `drinkme bench` went from 10.80 to 14.91 compressed
tok/s (MiMo-9B 10.28 to 14.20, Qwen3-1.7B 38.8 to 48.3). Sip stayed faster
(Qwen3-8B 16.04 tok/s). Ragged rows keep the scheduled decoder on ROCm,
where the lean gulp decoder was measured on whole-block rows only.

On a CUDA build the same rows decode through `radix_kernel_gpu._decode_gulp_lean_cuda`,
on by default: `_decode_gulp_lean`'s bits with fewer SASS instructions. Its
nibble prefixes are 32-bit, each lane's rank is pre-scaled so one funnel
shift takes its field, tiers 0 and 1's palettes are byte-reversed so one
shift places the entry at the exponent's bits, and a lane that stops at a
tier reads a forced escape code and a zero terminal byte at every later
tier, so the tiers OR together without selects. At the CUDA table's
scheduled row (one block per program, one warp) the sm_89 GEMV compiles to
51.0 instructions per weight per thread, against 68.25 for
`_decode_gulp_lean` and 122.0 for the scheduled decoder. In graph mode,
`drinkme bench --pack-dir` on Qwen3-8B gulp went from 6.86 to 14.46
compressed tok/s on an L4 (stock 15.93), from 25.9 to 51.9 on an L40S
(stock 42.0) and from 18.1 to 51.0 on an H100 (stock 96.6), and
Qwen3.8-27B gulp on an L40S, where only the compressed arm fits, from 7.86
to 16.31. Ragged rows whose width is a multiple of 8 run it as they run the
lean sip decoder; other ragged rows keep the scheduled decoder.
`DRINKME_RADIX_DECODER=scheduled` or `=lean` selects one for A/B runs.

The bench's order-matched twin (the same kernels reading raw BF16 in place of
the decode, [bench.md](bench.md#torch-benchmark-scope)) has its own rows
where they have been measured, `radix_schedule.TWIN_TABLES`. They affect only the twin's M=1 GEMV;
its multi-column rows are the compressed tensor's. On gfx1151 the whole row
at eight warps was fastest for raw BF16 in every shape class of Qwen3-0.6B, 1.7B,
8B and the 27B's shapes, where sip's row (one warp) reads raw BF16 1.05–1.6×
slower: a raw load has no decode to bind the program on compute. The same
sweep (`parity_rotation.py --radix-arms sip twin`) left sip's own rows
unchanged. Box classes without twin rows run the twin at the compressed row,
and so does `DRINKME_TWIN_SCHEDULE=served` for A/B runs. The twin gate
(`bench/radix_twin_bitpin.py`) checks the compressed kernels at the twin's
rows too, so at any row the twin runs, it is bitwise the compressed kernel
at that row.

## Verification

Verification has five distinct parts:

1. **Source equality:** at pack time, the encoder decodes each tensor back
   and compares its bits with the source (the native encoder with its own
   decoder, the NumPy encoder with `radix.decode`). Failed tensors are not
   written.
2. **File integrity:** record each file's SHA-256 and a canonical manifest
   binding tensor name, file, hash, shape, dtype, codec descriptors (compression profile,
   widths, block size; `codec: raw`), and source identity. `manifestSha256` hashes that manifest. Loading rechecks hashes
   and rejects mismatches; it does not repeat the source comparison.
3. **Raw-source binding:** raw weights come from the checkpoint identified by
   `source` — a Hub commit, or a local directory's digest, covering headers,
   config, and tokenizer, not its weight payload bytes. At pack time they are
   copied from it byte for byte into the embedded checkpoint, read back and
   compared, and then covered by the file hashes; the embedded config,
   tokenizer and shard headers must recompute `source.digest`.
4. **Kernel correctness on each platform:** device acceptance gates compare decoded weights
   and kernel computations against their references —
   `bench/radix_gemv_bitpin.py` (every BF16 bit pattern, every compression profile, the
   fused epilogue), `bench/radix_mc_bitpin.py` (the multi-column arm against
   a float64 oracle), `bench/radix_schedule_bitpin.py` (every launch-table
   row). CPU tests do not execute the GPU gates.
5. **Upstream equality:** for a pack of a Hub commit, every source weight
   file rebuilt from the pack hashes to the SHA-256 the Hub publishes for
   it ([upstream verification](#upstream-verification)). `drinkme serve`
   runs it on a downloaded pack; `drinkme verify --upstream` on any pack.

All loaders call `iter_pack_dir` to validate tensor descriptors. Before reading
arrays, it checks stream sizes against `R × C`. For coded tensors it then
checks the palette, widths, and directory: offsets start at zero, are
monotone, end at the payload boundary, and describe one entry per block
within the size bounds below. Serving requires 1024-weight blocks, at most
four tiers, and nonterminal widths of 1–4 bits. Raw tensors are shape-checked.

### Hash and validation limits

The pack stores its own hashes and manifest in `meta.json`, alongside its
tensor files. Matching hashes establish file integrity, but an externally
generated pack can have valid hashes over malformed data. Descriptor validation is still required.

Without reading payload words, `radix.validate` checks each block's extent
against `radix.block_word_bounds`. A block must hold at least its fixed streams:
`ceil(n / 4)` literal words and `ceil(n · w₀ / 32)` first-tier words for `n`
weights. Its maximum size allows every stream to be as wide as possible.
For 1024 weights, sip permits 352–608 words and gulp 320–768. Invalid extents,
directory entries into neighboring blocks, and blocks past the payload are
rejected at load.

These checks cannot establish whether data-dependent streams fit their block.
The lengths of later tiers and terminal exponents depend on how many weights
escaped, which requires decoding. Startup does not perform a whole-pack CPU
decode. The CPU decoders report `truncated radix stream` for these malformed
blocks; device readers can return invalid weights without a fault.

To bound those reads, device allocations include zero words after the streams,
enough for the widest block. Readers can reach at most that many words from a
validated block start. `swap.to_device_radix` and `metal/gemv_radix.pad_words`
allocate 4 × 608 bytes per sip tensor or 4 × 768 per gulp tensor. This padding
is included in `residentBytes` and adds about 0.005% (sip) to 0.007% (gulp)
to a Qwen3-8B pack.
Kernels do not check bounds on each load: adding a block-end comparison to
just the terminal read increased sip GEMV time by 2% on an RX 7600 XT.
`tests/test_radix_bounds.py` covers the adversarial cases.

Every pack records its hashes when written. Missing per-file hashes or a manifest digest
indicate an externally written or modified pack. Loading rejects it with
`not verifiable` or `no manifest` and a re-pack command. `drinkme verify` rechecks
file hashes and the manifest against the current metadata without loading a
model or rewriting `meta.json`.

## Upstream verification

Source equality is established on the packer's machine, and a pack's file
hashes prove only that it is the pack its packer wrote. Upstream
verification checks a pack against the checkpoint's publisher instead. The
Hugging Face Hub publishes the SHA-256 of every LFS file at every commit,
and every safetensors shard is an LFS file. A pack holds everything a shard
is made of: its header bytes (`checkpoint/source-identity.json`), its
packed Linears, and every other tensor
(`checkpoint/remainder.safetensors`). `upstream.verify_upstream` rebuilds
each shard the source identity names: the 8-byte header length, the header,
then each tensor's bytes in header order, a packed tensor decoded to its
BF16 bits and any other copied. It streams the result into SHA-256
without writing it out, and compares the digest with the one the Hub lists
for that file at `source.revision`. The embedded small files are compared
too: an LFS file by its SHA-256, any other by its git blob id.

Each file gets one verdict:

| Verdict | Meaning |
|---|---|
| `MATCH` | the rebuilt file hashes to the digest the Hub lists for it |
| `MISMATCH` | it does not; or a pack tensor has another shape or dtype than the header gives it; or an embedded file differs from the Hub's copy or is not in the repository at that commit. The file is named |
| `NOT COVERED` | the pack cannot rebuild the file: a shard holds a tensor the pack does not carry (every one is named), the header leaves bytes outside every tensor, the Hub lists a top-level weight file the pack records no header for, or the Hub lists no LFS hash for it |

A pass is MATCH for every file. `drinkme verify --upstream` exits 0 only
then, 3 for any MISMATCH or NOT COVERED, and 4 when the Hub cannot be asked.

An [expert record](#expert-records) is decoded once per shard that holds
any of it, and each of the shard's tensors that holds its rows (the fused
3D tensor, or a per-expert piece) is rebuilt from those rows.

A tied output embedding is the one tensor a pack leaves out that a
checkpoint may still ship: Qwen3-0.6B and Qwen3-1.7B carry a 311 MB copy of
`lm_head.weight` ([the embedded checkpoint](#the-embedded-checkpoint)).
The rebuild fills it from the input embedding it is tied to, and the file's
hash then shows whether the checkpoint's copy is byte-identical; the MATCH
line says the tensor was rebuilt that way. A vision tower drinkme does not
serve for an architecture is not carried, and a shard holding one is NOT
COVERED, naming its tensors.

Decoding runs on the CPU: the native decoder on up to eight threads when it
is built, NumPy's otherwise. The next tensor decodes while the current one
hashes. Measured 09-29 on a Ryzen AI Max+ 395 (8 threads, sip packs in the
page cache), every file MATCH:

| Model | Weight files | BF16 bytes | Wall time |
|---|---|---|---|
| Qwen3-0.6B | 1 | 1.50 GB | 1.6 s |
| Qwen3-1.7B | 2 | 4.06 GB | 2.5 s |
| Qwen3-8B | 5 | 16.38 GB | 10.9 s |
| Qwen3.8-27B | 18 | 55.56 GB | 47.1 s |

At the 27B's 1.18 GB/s, Qwen2.5-72B-Instruct's 145.4 GB would take about
two minutes; that one is an estimate, not a run. NumPy's decoder, on a
machine that cannot build the native one, took 21.9 s on Qwen3-0.6B, 14
times as long.

### The receipt

A run writes `upstream-verified.json` into the pack directory: the repo and
commit, each file's verdict with the Hub's digest and the rebuilt one, the
overall verdict, the drinkme version, the time and decoder, and the pack's
manifest digests (the trunk's and `mtp/`'s), recomputed from `meta.json`.
A receipt is current while it records MATCH and those digests are
unchanged. They cover every file hash, and the load-time hash check ties
the files on disk to them. `drinkme serve` reads the receipt so a
downloaded pack is checked once rather than at every serve. The receipt is
not in the manifest or the file hashes, and neither is `hub-pack.json`,
which records where a downloaded pack came from. A published pack's own
receipt stays in the pack repo: `serve` does not download it and writes
its own ([published packs](serve.md#published-packs)).

## Source identity

`meta.json` records a source descriptor:

```json
{
  "identityVersion": 1,
  "kind": "hub",
  "repo": "Qwen/Qwen3-8B",
  "revision": "b968826d9c46dd6066d109eabc6255188de91218",
  "digest": "1151b8c0…"
}
```

For `kind: "hub"`, revision is the resolved snapshot commit. For `kind: "local"`,
revision is null. In both cases, the digest covers safetensors headers (names,
dtypes, shapes, byte ranges), config, tokenizer files and the image processor
configs (`preprocessor_config.json`, `processor_config.json`) — it is not a checksum of the weight bytes.
The tokenizer files include those in `tokenizer-compat/`, folded in after
every top-level file, so a checkpoint without that folder has the digest it
had before the folder joined (identity version 1 either way). A local
weight file edited in place without header changes is not covered by this
identity check; a hub checkpoint's identity rests on its resolved commit.
In benchmark records produced with `--pack-dir`, and in every MLX record,
`raw.verified_tensors` counts tensors whose hashes matched at load.
`raw.verification: "pack"` means the run relies on the pack-time source
comparison. Only the in-memory torch arm repeats that comparison and records
`"roundtrip"`.

A pack loads config, tokenizer, raw weights, and the MTP head's raw tensors
from its embedded checkpoint, which is checked against this identity.
An explicit model or revision resolving to another identity is refused before
weight allocation. A moving Hub branch does not change the bound snapshot.
`drinkme pack` always records `source`, and a pack without it also has no
embedded checkpoint, so a normal load refuses it outright ([below](#the-embedded-checkpoint)).
`drinkme bench`, which always needs the real checkpoint, resolves such a
tool-written pack's raw tensors from the caller's coordinates instead,
unpinned, with a warning.

## The MTP head sub-pack

A checkpoint with a trained MTP draft head gets that head's eligible Linears
packed into `<pack>/mtp/` using the trunk's compression profile, raw fallback rules, writer,
and hashing procedure. It has its own `meta.json` (`profile`, `profileWidths`,
`radixTensorCount`, `rawFallbackTensorCount`, the measured `residentBytes`).
The trunk's `meta.json` echoes the head's headline numbers. See
[speculative decoding](serve-speculation.md).

The Qwen3.5 MoE's head (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B) is one
full-attention decoder layer with the family's own sparse block: a
256-expert router, the experts and a shared expert at the routed width.
Its experts are 1.61 of the head's 1.69 GB, so the sub-pack carries them as
[expert records](#expert-records) too, named by the head's paths
(`layers.0.mlp.experts.gate_up_proj`, `[257·1024, 2048]`, and
`layers.0.mlp.experts.down_proj`, `[257·2048, 512]`, the shared expert as
each record's last slot), and its own `meta.json` carries the `experts`
block for them. The two checkpoints store the head's experts differently:
Qwen3.6 as the fused 3D tensors `mtp.layers.0.mlp.experts.gate_up_proj` and
`down_proj`, Ornith one 2D tensor per expert and part
(`mtp.layers.0.mlp.experts.{e}.gate_proj.weight`, ...), though Ornith's trunk
stores them fused. The packer, the loader and [upstream
verification](#upstream-verification) map either form onto the records' rows
(`codec/experts.HEAD_EXPERT_PARTS`). The head's `fc`, `q_proj` and `o_proj`
are Linears in the sub-pack; its norms, router, shared-expert gate and the
sub-bar `k_proj` / `v_proj` ride raw in the embedded checkpoint.

## The vision tower

A vision model's pack carries its vision tower beside the text model: every
subtree the tower spans, at the path the checkpoint names it by. The tower's
Linears pass the same eligibility rule as the text model's and are coded by
the same codec at the same compression profile; the rest of it (the patch
embedding where it is not an eligible Linear, position tables, norms,
biases) goes into the [embedded checkpoint](#the-embedded-checkpoint) raw.
Its coded tensors are in the tensor map, the hashes and the manifest like
any other, and the tower counts in the pack's `tensorCount`, bits per weight
and `residentBytes`. `meta.json`'s `vision` block records its share:

```json
"vision": {
  "tower": "model.visual",
  "paths": ["model.visual"],
  "imageTokenId": 248056,
  "tensorCount": 333,
  "packedTensorCount": 110,
  "residentBytes": 654194412
}
```

| Field | Contents |
|---|---|
| `tower` | the path of the ViT itself |
| `paths` | every subtree the tower spans, the ViT first: `model.visual` (Qwen3.5); `model.vision_tower`, `model.embed_vision` (gemma-4); `model.vision_tower`, `model.vision_adapter`, `model.vision_projection` (Muse-Glimmer). A path can name a single Linear |
| `imageTokenId` | the chat template's image placeholder id, for reference; the loader reads `config.json`'s |
| `tensorCount`, `packedTensorCount` | the tower's tensors, and how many of them are coded (Qwen3.5 333 and 110, gemma-4 356 and 190, Muse-Glimmer 809 and 304) |
| `residentBytes` | the tower's share of the pack's `residentBytes`: what the server holds for it, and what `DRINKME_VISION=0` leaves out of the fit |

The block is what makes a pack serve images. A pack of a model with a tower
and no `vision` block is refused at load, naming the re-pack command and
`DRINKME_VISION=0` ([image input](serve.md#when-images-are-refused)). The manifest binds the
tower's tensors through the tensor map and `embedded`; the block itself is a
summary of them and is not in the manifest. With `DRINKME_VISION=0` the loader
builds no tower and skips its pack tensors by name, never opening their
files; they are hash-checked like the rest.

The image processor configs (`preprocessor_config.json`,
`processor_config.json`) are part of the [source identity](#source-identity)
and are embedded with the rest of the checkpoint's small files, so an edited
processor config changes the digest, and an embedded copy that does not
match is refused (`embedded checkpoint mismatch`). A checkpoint that ships
none (gemma-4-31B-it) is preprocessed with its processor's class defaults.

## Expert records

transformers holds each MoE layer's experts as one module with two fused 3D
parameters in Linear (out, in) orientation: `gate_up_proj` `[E, 2I, H]`, each
expert's gate rows then its up rows, and `down_proj` `[E, H, I]`. A
non-gated family's experts (`has_gate=False`: nemotron_h, Nemotron 3.5's
relu² experts) hold `up_proj` `[E, I, H]` and `down_proj` `[E, H, I]`, where
H is the experts' input width (Bolt-74B-A9B's `moe_latent_size`, 1024). A pack
stores each such parameter as one ordinary tensor of the kinds
[above](#per-tensor), an **expert record**: the parameter's row-major bits
as `[E·R, C]`, named by the parameter's path
(`model.layers.3.mlp.experts.gate_up_proj`). Coded blocks never span rows,
so expert *e* is rows `[e·R, (e+1)·R)`, a contiguous run of directory
entries and payload words that decodes alone. A record is coded at the
pack's profile, verified by decoding it back like every other tensor, and
counted in `tensorCount`, bits per weight, `packedBytes` and
`residentBytes`. On Qwen3-30B-A3B-Instruct-2507's layer 24 at sip, one
record per parameter came to 0.703431 of BF16, the same to six places as one
tensor per expert (`bench/moe_expert_codec.py`).

A family's experts are packed only when drinkme has a layout table for it
(`codec/experts.EXPERT_FAMILIES`; today `qwen3_moe`, Qwen3-30B-A3B,
`qwen3_5_moe`, Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B, its MTP head's
experts by `HEAD_EXPERT_PARTS` in the [`mtp/` sub-pack](#the-mtp-head-sub-pack),
and `nemotron_h`, Nemotron 3.5, whose MTP head is carried raw). An experts module is
found by transformers' `@use_experts_implementation` flags, not by class
name, and is packed only when its layout is its family's (gated, or
non-gated for `nemotron_h`: `codec/experts.fused_params`) and both of its
parameters are BF16 3D tensors with a column count divisible by 4. Otherwise both ride raw in the
[embedded checkpoint](#the-embedded-checkpoint). There is no min-dim rule:
an expert's down rows are 512 to 768 weights long.

A checkpoint stores a record's bytes either as the fused 3D tensor under
the parameter's own name (Qwen3.6, gemma-4) or as one 2D tensor per expert
and part. Qwen3-30B-A3B's `mlp.experts.{e}.gate_proj.weight` `[I, H]` is
rows `[e·2I, e·2I+I)` of `gate_up_proj`, its `up_proj` rows
`[e·2I+I, (e+1)·2I)`, and its `down_proj` `[H, I]` rows `[e·H, (e+1)·H)` of
`down_proj`, the order transformers' converter fuses them in. Nemotron 3.5's
`backbone.layers.L.mixer.experts.{e}.up_proj.weight` `[I, H]` is rows
`[e·I, (e+1)·I)` of `up_proj` and its `down_proj` rows `[e·H, (e+1)·H)` of
`down_proj`, under `model.` in the served tree as transformers renames
`backbone.`; Lightning-30B-A3B's 23 MoE layers and Bolt-74B-A9B's 40 are
each two records, and Bolt's records differ in E and I from layer to layer,
as its `block_configs` do. The packer
gathers a record from wherever its pieces are (14 of Qwen3-30B-A3B's 48
layers spread their experts over two shards) and refuses a checkpoint that
leaves any row uncovered before it reads a byte. The loaders' checkpoint
walker fuses per-expert pieces into the parameter in place, one piece at a
time, for the stock arm too, and [upstream
verification](#upstream-verification) slices each piece back out of its
decoded record. Neither form is carried in the embedded checkpoint once its
record is packed.

**The shared expert.** The Qwen3.5 MoE's sparse block also runs one dense
SwiGLU expert on every token, `mlp.shared_expert`, and adds it to the routed
experts' sum weighted by `sigmoid(mlp.shared_expert_gate(x))`
(`codec/experts.SHARED_EXPERTS`). Where its intermediate size is the routed
experts' (512 and 512 on both 35B-A3B models), each record carries it as one
more expert at its end: `gate_up_proj` rows `[E·2I, E·2I+I)` are
`shared_expert.gate_proj.weight`, `[E·2I+I, (E+1)·2I)` its `up_proj`, and
`down_proj` rows `[E·H, (E+1)·H)` its `down_proj`. The record is then
`[(E+1)·R, C]` and the block names the shared module (`shared`). Its three
Linears are below the [min-dim rule](#per-tensor) as Linears (512 x 2048,
2048 x 512), so a 1.2.0 pack carried them raw; here they are coded with the
experts' palette, and the served decode step reads them as one more slot of
the same two launches ([serving](#serving-expert-records)). The packer, the
loader's walker and upstream verification map the three Linears to those
rows as they map per-expert pieces. A shared expert of another width stays
three Linears, raw, as before. The `[1, H]` gate always rides raw.

`meta.json`'s `experts` block names the records:

```json
"experts": {
  "version": 1,
  "minDrinkme": "1.3.0",
  "modules": {
    "model.layers.0.mlp.experts": {
      "experts": 128,
      "records": {
        "down_proj": {"tensor": "model.layers.0.mlp.experts.down_proj", "rows": 2048, "cols": 768},
        "gate_up_proj": {"tensor": "model.layers.0.mlp.experts.gate_up_proj", "rows": 1536, "cols": 2048}
      }
    }
  }
}
```

| Field | Contents |
|---|---|
| `version` | the block's own version, 1. A block of another version is refused by name at every door, as a pack format is |
| `minDrinkme` | the first drinkme that serves expert records, for a person reading the file |
| `modules` | per experts module path: `experts` (E), `shared` (the block's shared expert's module path, when each record carries it as its last expert; absent otherwise), and per fused parameter its record's `tensor` name and `rows` (R) and `cols` (C) per expert. The parameters are one layout's: `gate_up_proj` and `down_proj`, or a non-gated family's `up_proj` and `down_proj`; a module that names records of both is refused |

The loader checks every record against the experts module the model's
config builds (the same shape `[E, R, C]`, and the same shared expert)
before reading a tensor. The
manifest binds the records through the tensor map; like `vision`, the block
summarises them and is not in the manifest, and a block that disagrees with
the tensors or the config is refused, never followed. The pack format stays
1, but drinkme 1.2.0 and earlier do not read expert records: they fail at
the first one, as a pack tensor that is not a Linear. The non-gated layout
is read at block version 1 too: no released drinkme reads the block, and
its record names say the layout.

### Serving expert records

The loader installs a `CompressedExperts` (`codec/swap_experts.py`) in
place of transformers' experts module. It keeps the module's forward
contract, `experts(hidden [T, H], top_k_index [T, k], top_k_weights [T, k])`,
and its `@use_experts_implementation` flags, so the router and anything the
block combines with the experts stay transformers' code. Both records stay
resident at their runtime size, the size `residentBytes` counts, and each
launches at its per-expert shape's row of the [launch schedule](#the-launch-schedule)
(`[R, C]`, not the record's `[E·R, C]`, which would class as `head`).

A forward takes one of three routes:

| Route | When | What runs |
|---|---|---|
| decode | fewer than `PREFILL_MIN_TOKENS` tokens (128) on the GPU: a decode step, a speculative verify, a short prompt | per (token, expert) pair, the M=1 GEMV over that expert's rows only (`radix_ops.gemv_groups`, two launches a layer), the rows taken from `top_k_index` on the device with no host sync; then the experts class's own gate and transformers' `grouped_mm` combine, in their dtypes. With a shared expert in the records, it is slot k+1 of every token: its id is the record's last slot and its weight `sigmoid(gate(x))`, in the same two launches and the same combine. A speculative verify's 2 to 8 rows can instead read each distinct expert once ([the verify's experts](serve-kernels.md#the-speculative-verify)) |
| prefill | 128 tokens or more on the GPU | both records decoded whole to a transient BF16 `[E, R, C]` (1.21 GB a layer on Qwen3-30B-A3B, 1.61 GB with the 35B-A3B's shared slot), transformers' own experts forward over it (with a shared expert, transformers' own block forward, its shared MLP over the last slot), the transient dropped |
| cpu | on the CPU | both records decoded once, transformers' own forward (block): bitwise the stock module |

A non-gated module (nemotron_h's `up_proj` / `down_proj` records) takes the
same three routes: on the decode route its up record's groups are `I` rows
and the experts' activation (relu² on Nemotron 3.5) sits where a gated
module's gated product does, transformers' own `has_gate=False` branch.

The decode route rounds each GEMV once to BF16, where `F.linear` rounds, so it
differs from transformers' forward only in the GEMVs' order of summation,
and, with a shared expert, in its combine: transformers rounds the routed
sum to BF16 and then adds the shared product; slot k+1 sums the k+1
products once. The
switch between the two GPU routes is measured, by
`bench/moe_experts_threshold.py` on one real layer: on gfx1151 the decode
route costs 0.32 ms at one token and about 0.22 ms for each further token,
the prefill route about 11 ms at one token and 26–29 ms once every expert is
touched, and they cross at 128 tokens with routes skewed like a real layer's
(136 with uniform routes). `DRINKME_EXPERTS_PREFILL_MIN` overrides the switch
for a run; 0 keeps the decode route at every length. The fit check charges
the prefill transient on top of `residentBytes`
(`fit.served_resident_bytes`).

## The embedded checkpoint

`drinkme pack` writes a self-contained pack: `<pack>/checkpoint/` is a small
checkpoint directory holding everything the loaders read besides the packed
Linears, so the pack serves with `HF_HUB_OFFLINE=1` and an empty Hugging Face
cache.

| File | Contents |
|---|---|
| `config.json`, `generation_config.json`, tokenizer files, `chat_template.jinja`, image processor configs | copied verbatim: every top-level `*.json`, `*.jinja`, `*.txt` and `*.model` file of the snapshot (the files `snapshot_dir` fetches), except the shard index |
| `tokenizer-compat/` | the same patterns one level down in this one folder, by name (`EMBED_SUBFOLDERS` in [`codec/identity.py`](../src/drinkme/codec/identity.py)), recorded in `embedded.files` as `tokenizer-compat/<name>`: Qwen4-35B-A3B keeps the Hugging Face tokenizer and chat template drinkme serves it with there ([Qwen4 chat prompts](models.md#qwen4-chat-prompts)). No other subfolder is embedded, and `embedded.files` names no other path with a `/` |
| `LICENSE*`, `NOTICE*`, `*.md` | the license and model card, when the checkpoint ships them |
| `remainder.safetensors` | every tensor the loaders read raw, each copied as the byte range its shard header names, with its dtype and shape. Nothing is decoded or cast; the loaders apply the same BF16 rule (and its float32 exception, [above](#compression-profiles)) to these bytes as to the checkpoint's |
| `source-identity.json` | each source shard's name, size and safetensors header, and the shard index: the inputs of `source.digest` that the directory does not otherwise hold |

The tensors in `remainder.safetensors` are the trunk's (every tensor with a
place in the served tree that the pack does not carry, a vision tower's
included, and the biases of packed Linears) and the MTP head's (every
`mtp.*` tensor the `mtp/` sub-pack does not carry: its norms, an MoE head's
router and sub-bar projections, or the whole raw head for a pack without a
sub-pack; an MoE head's expert records' sources are the sub-pack's). Two kinds are left out because no
loader reads them: a vision tower drinkme does not serve for that
architecture, and a tied output embedding, which the loaders re-tie to the
input embedding (Qwen3-0.6B ships a redundant 311 MB copy).
`DRINKME_MTP_DIET=0` serves the head's packed Linears raw from the source
checkpoint, so it needs the checkpoint.

The tensors are stored as safetensors rather than as `raw` pack tensors: the
remainder holds every dtype and rank a checkpoint ships (1-D norms, F32
biases, integer buffers) where the `raw` kind is a uint16 `[R, C]` plane; a
byte-range copy keeps the source's own encoding, so the served weights are
identical by construction; and both runtimes already read the format.

**Hashes and identity.** `meta.json`'s `embedded.files` records each file's
SHA-256, and the manifest includes the `embedded` block, so
`manifestSha256` binds it like the tensor map. Loading and `drinkme verify`
check every embedded file against its hash, then recompute the source digest
from the embedded `config.json`, tokenizer files and `source-identity.json`
and refuse the pack if it differs from `source.digest`
(`embedded checkpoint mismatch`). At pack time each embedded tensor is read
back and compared with its source bytes, and the recomputed digest must equal
the source's, before the pack is published. `generation_config.json` is
hash-checked but, as for a snapshot, not part of the identity digest.

**Loading.** The serving loaders (torch and MLX) resolve a pack's source to
its `checkpoint/` — never a snapshot, never the network. They make the same
refusals a snapshot load would: a pack cut from another Hub repo, an explicit
commit other than the pack's, a branch or tag that resolves elsewhere in the
local cache (or cannot be resolved without the network), and a `--model`
naming an existing local directory whose digest differs. The prefix-slot
store keys on `source.revision`, or on `local-` and the first 16 hex digits
of `source.digest` for a pack cut from a local directory. `drinkme bench`
resolves the real source snapshot even for a self-contained pack: its stock
and twin arms read the weights the pack compresses, on purpose (measuring
against the uncompressed original), so deleting a checkpoint that packs
still reference only affects `bench`, never `serve` or `verify`.

### Format version

`embedded` is a required field, and the manifest binds it, so it
cannot be stripped or added silently. `vision` is optional: a pack without
it serves text. `experts` is optional: a pack without it has no expert
records.

A pack contains the model's original tensors and tokenizer, so sharing one
is redistributing the model, and the model's license governs it.
Packs are published only for models whose licence allows it
([published packs](serve.md#published-packs)).

## Transactional writes

`PackWriter` stages files in `<dir>.staging-<pid>`, writes `meta.json` atomically,
and publishes the completed pack by rename. Verification failures and incomplete
writes leave the destination unchanged. A non-empty destination requires
`--replace`; the previous pack is retained until the replacement succeeds.
`<dir>.lock` serializes writers. An `mtp/` sub-pack and the embedded
`checkpoint/` are staged and published with the trunk. Never replace a pack
used by a running server.

## Cache paths

Default: `~/.cache/drinkme/packs/<org>--<model>@<revision>`, using the first
12 characters of the revision. A menu model uses its pinned revision. An
off-menu repository is pinned to the commit its default branch resolves to on
this machine: the local cache first, then the Hub. A later push to the branch
is therefore a different pack. `main` is used only when that commit cannot be
resolved, for example offline with nothing cached.
`DRINKME_HOME` changes the root; `serve --pack-dir` loads another location.
Persisted prefix slots use the manifest digest as part of their cache identity,
so re-packing a model starts its slot store cold.
