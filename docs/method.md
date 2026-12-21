# Compression method

## The method

Drinkme uses exponent-radix coding for BF16 weights and decodes them inside
the matrix-vector multiplication (GEMV) kernel. A BF16 weight has one sign bit,
an 8-bit exponent, and a 7-bit mantissa. In a trained tensor, the mantissa is
incompressible, but a few exponent values account for most weights.

The codec stores the sign and mantissa as one literal byte per weight. It
encodes the exponent using a per-tensor palette ordered by frequency. A first
tier of width *w*₁ represents the 2^*w*₁ − 1 most common exponents and escapes
the rest to a second tier. Subsequent tiers follow the same rule; the last
stores the exponent itself. Every BF16 bit pattern round-trips, including
signed zeros, subnormals, infinities, and NaN payloads. Blocks of 1024 weights
along a row decode independently using a word-offset directory, allowing a
kernel program to process one block or a whole row.

The **compression profile** sets the tier widths for a pack. The default, `sip` (3, 8),
uses about 11.4 bits per weight on Qwen3-8B (11.25 to 11.37 across the
published models) and decodes faster than `gulp`. `gulp`
(2, 2, 4, 8) uses about 10.9 bits per weight. Tensors that would grow under
compression are stored raw. The [pack format](pack-format.md) specifies the
layout, measured sizes, and launch schedule.

The compression approach follows DFloat11: encode exponents according to their
frequency and preserve mantissas, yielding roughly 11 bits per weight. Drinkme
uses fixed-width tiers with escapes where DFloat11 uses entropy coding. As in
ZipServ, decoding runs inside the multiplication kernel: the M=1 GEMV and
multi-column speculative verification paths do not materialize BF16 weights.
Longer batches do. On the torch runtime, from 9 rows (a prefill chunk) each
packed Linear is decoded to a temporary BF16 copy, a transient, and
multiplied by the vendor library; an MoE layer above its prefill switch
decodes its expert records to a transient the same way. On Metal, 3 to 32
rows on an M5 or later decode into threadgroup memory inside the tile
kernel, and more rows take a transient. The correctness checks cover every
BF16 bit pattern, compression profile, and launch-table row, and compare GEMV
results against a float64 reference.

An MoE model's experts are packed as expert records: one ordinary format-1
tensor per experts parameter, each expert a block of its rows
([expert records](pack-format.md#expert-records)). Radix rows decode
independently, so a decode step reads only the rows of the experts each
token is routed to, through two row-subset GEMV launches a layer.

A vision model's image encoder is packed the same way: its eligible Linears
are coded with the text model's, and they decode to the checkpoint's bits.
On gfx1151 the tower gate (`bench/vision_bitpin.py`) found the compressed
tower's features equal to the uncompressed tower's on each vision model it
was run on; that is a measured result on one GPU, not a guarantee elsewhere
([checks](checks.md#image-input)).

### Related work

- [DFloat11](https://arxiv.org/abs/2504.11651) uses variable-length entropy
  coding of the exponent and GPU decompression of transformer blocks before
  the matmul. This codec is the same compression class — the exponent coded, the
  mantissa literal, ~11 bits per weight — with fixed-width tiers in place of
  the entropy code and the decode fused into the GEMV instead of a separate
  decompression pass.
- [ZipServ](https://arxiv.org/abs/2603.17435) uses a fixed-length bitmap format
  decoded inside fused GEMM.
- Split12, from Brian Bell's
  [weight-compression](https://github.com/brianbell-x/weight-compression)
  project: BF16 weights split into
  an unchanged low byte and a high byte encoded in four bits through a
  per-tensor exponent window, with exceptions stored separately, decoded
  inside the GEMV at 12 bits per weight plus exceptions.

## Why lossless compression can make decode faster

At batch size 1, generating a token reads every weight of the model once. On
most consumer GPUs and unified-memory machines that read, not the arithmetic,
sets the decode rate.

A compressed weight is about 0.72 of its BF16 bytes (0.72 to 0.74 for models
of 8B and up), so a decode step that is purely bandwidth-bound can run up to
about 1/0.72 ≈ 1.39× faster. The price is arithmetic: the GEMV kernel rebuilds
each BF16 weight in registers, from the palette and the literal byte, before
it multiplies. Which side wins depends on the hardware:

- Where bandwidth is the limit, the trade wins. Against an uncompressed BF16
  baseline on the same machine: 1.06–1.19× on Strix Halo for dense models of
  8B and up, 1.21–1.28× for MoE models there, 1.21–1.42× on Apple M4 and M6
  (against MLX-LM), and 1.08–1.27× on an L4 and an L40S.
- On A100 and H100 cards, whose HBM bandwidth is high, the rebuild costs more
  than the bytes saved: decode runs at 0.52–0.80× BF16. On an A100, each
  compressed GEMV took about twice the device time of its BF16 equivalent
  while reading 0.71× the bytes (the 1.3.0 notes' Known limits). The RX 7600
  XT, a consumer card with more bandwidth per compute unit than Strix Halo,
  ran models up to 4B at 0.85–0.98×.
- Prefill multiplies many tokens per weight read, so it is not
  bandwidth-bound, and compression usually makes it slower (73–76% of MLX-LM's
  rate on the M6, for example; [Apple silicon](metal.md#results)).

The decode ratios are from the published records
([measurements](#measurements-and-records)) and the
[changelog](../CHANGELOG.md). Small models gain less: Qwen3-0.6B's
compressed weights are 0.82 of its BF16 bytes, because its embeddings, a
large share of a small model, stay uncompressed.

## Numerical behavior

Packed weights must reconstruct bit for bit. Kernel outputs can differ because
floating-point sums occur in different orders. Greedy decoding can then choose
different tokens when the leading logits are nearly tied. The same issue
applies to speculative batched verification versus serial decoding.

Use tensor-level decode checks for weight correctness and each platform's
acceptance gates for computation. A divergent transcript alone does not identify a codec
bug; unexplained differences still require investigation. See
[pack verification](pack-format.md#verification) and
[speculative decoding](serve-speculation.md).

## Measurements and records

Measured throughput, bandwidth, and fit numbers belong to the published
network records ([Bench and publish](bench.md)), which carry each run's
device, configuration, and result under a verifiable source identity;
`site/data/points.json` commits a snapshot of them. When reading them:

- Bandwidth is measured on the device during the run.
- Every compressed tensor is verified before a record is written:
  `raw.verification` says whether by a fresh round trip (`roundtrip`) or by
  the pack's hashes, which rest on the round trip at pack time (`pack`).
- Fit estimates are distinct from attempted loads and measured outcomes.
- A vision model's weights, resident bytes and bits per weight include its
  vision tower, which a server holds whenever image input is on
  ([bench](bench.md#loaders)).
- Records are self-reported and attributed to a DID when published. Site
  plausibility checks do not independently reproduce them.
- Compare matching versions, precisions, baselines, and measurement scopes;
  [versioning](versioning.md) defines the compatibility policy.
