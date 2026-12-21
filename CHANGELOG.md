# Changelog

Notable changes to drinkme, newest first. Versions follow
[docs/versioning.md](docs/versioning.md): the major version is the pack format,
so packs and measurement records are comparable across every minor and patch
release of one major version.

## 1.3.0 — 2026-12-20

A minor release ([versioning](docs/versioning.md)): the pack format is still
1, and measurement records stay comparable. It adds mixture-of-experts (MoE)
models, packed bit for bit and served compressed on ROCm (Strix Halo,
gfx1151), CUDA (the A100, sm80) and Apple silicon (the mlx runtime), for
every MoE family the ROCm runtime serves: `qwen3_moe`
(Qwen3-30B-A3B-Instruct-2507, Marco-Nano-Instruct), the Qwen3.5 MoE
(Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B) and `nemotron_h`
(NVIDIA-Nemotron-3.5-Lightning-30B-A3B). It also adds a text-only preview of
the Qwen4 architecture on the torch runtime: `qwen4_exp`, and Qwen4-35B-A3B
(`qwen4_moe`), served by Hub repo name, not from the menu. The MoE models are
on the menu by name only: automatic selection does not pick them. What is
missing is under Known limits, below.

### What runs where

Every pack decodes byte-identical to its source checkpoint (`drinkme verify
--upstream` matched every weight file to the Hub's sha256). Serving is judged
by the MoE parity gate: teacher-forced KL and top-1 against stock over 32
prompts, judged against a BF16 noise floor measured first (it passes at a mean
KL within 2× the floor's, top-1 within 0.5 points of it, and no prompt above
10×; [MoE models](docs/bench.md#moe-models)). The ratios below are the mean
KL's against the floor.

| Family (menu models) | ROCm, Strix Halo (gfx1151) | CUDA, A100 (sm80) | mlx, Apple silicon |
|---|---|---|---|
| `qwen3_moe` (Qwen3-30B-A3B-Instruct-2507, Marco-Nano-Instruct) | served: fused decode kernels, grouped prefill route; gate passed on Qwen3-30B-A3B | served: CUDA-graph decode, the `norm`, `attn` and `moe` fusions, grouped prefill route; gate passed on Qwen3-30B-A3B (1.26× the floor); a speculating request decodes eager | served: gate passed on Marco-Nano-Instruct on an M6 (1.03×); Qwen3-30B-A3B not run on a Mac |
| Qwen3.5 MoE (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B) | served with image input and the MTP head (on by default): fused, grouped; gate passed on both | served: graph decode and graphed n-gram verifies, all four fusions; gate passed on both (1.24×, 1.06×); MTP opt-in, not gated | served without the MTP head; gate passed on two-layer slices of both checkpoints (1.003×, 1.025×) |
| `nemotron_h` (NVIDIA-Nemotron-3.5-Lightning-30B-A3B) | served: `moe` and `mamba` fusions, Mamba2 prefill on FLA, grouped; gate passed | served: graph decode, `moe` and `mamba` fusions; gate passed (0.99×) | served: gate passed on a three-layer slice (1.018×) |
| Qwen4 preview: `qwen4_moe` (Qwen4-35B-A3B, by repo name), `qwen4_exp` | text only; packs bit for bit; Qwen4-35B-A3B served, its full-depth gate passed (1,536 positions) with the n-gram table mapped from the pack's file; `qwen4_exp` gated on a trained 1B checkpoint (below) | Qwen4-35B-A3B packed, verified upstream and served compressed on an A100-80GB with the n-gram table mapped by default (47.3–48.9 GiB allocated, 50.7 GB `nvidia-smi` peak, 5.3–5.6 tok/s eager, 19.6 tok/s on repeats with n-gram speculation, 866 tok/s 512-token prefill; its 3-arm BF16 gate does not fit 80 GB) | refused by name |

The ROCm and CUDA columns' gates were re-run on transformers 5.26, the
release's pin (and Qwen3-30B-A3B and Qwen3.6-35B-A3B re-benched on an
A100-SXM4-80GB at 0.70× stock: 78.2 vs 111.1 and 79.2 vs 113.6 tok/s, without
llama.cpp). The mlx column and the decode table below were measured during
development on transformers 5.19.

Decode, tokens a second, against drinkme's own uncompressed BF16 stock arm in
the same run and llama.cpp's BF16 GGUF of the same revision:

| Model | Machine | Compressed | Stock BF16 | llama.cpp BF16 | vs stock | vs llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B-Instruct-2507 | Strix Halo | 38.2 | 31.5 | 27.3 | 1.21× | 1.40× |
| Ornith-1.5-35B-A3B | Strix Halo | 39.9 | 32.7 | 26.5 | 1.22× | 1.51× |
| Qwen3.6-35B-A3B | Strix Halo | 39.8 | 32.6 | 26.7 | 1.22× | 1.49× |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B | Strix Halo | 36.8–37.3 | 29.2–29.7 | 29.5 | 1.24–1.28× | 1.25–1.27× |
| Qwen3-30B-A3B-Instruct-2507 | A100-SXM4-80GB | 82.7 | 119.0 | 127.5 | 0.70× | 0.65× |
| Qwen3.6-35B-A3B | A100-SXM4-80GB | 86.3 | 128.5 | 121.6 | 0.67× | 0.71× |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B | A100 80GB PCIe | 82.4 | 119.9 | 132.0 | 0.69× | 0.62× |
| Marco-Nano-Instruct | A100 80GB PCIe | 219.9 | 275.7 | 276.6 | 0.80× | 0.79× |
| Marco-Nano-Instruct | L40S (48 GB) | 304.3 | 305.3 | 339.2 | 1.00× | 0.90× |
| Qwen3-30B-A3B-Instruct-2507 | L40S (48 GB) | 82.9 (103.5 with sm80's defaults) | does not fit | not run | | |
| Marco-Nano-Instruct | M6 (mlx) | 127.3–127.9 | 102.3–103.7 | | 1.23–1.25× | |

The protocol is `drinkme bench`'s: its 9-token prompt, 64 new tokens over the
whole greedy wall (the prompt's prefill included), the median of 3 timed runs
after an untimed one, speculation off. The stock arm is the same tree
uncompressed, on the same routes (the experts on the twin's row-group GEMV
where that is the stock experts route); on the mlx runtime it is MLX-LM's own
`qwen3_moe` through drinkme's decode loop. llama.cpp is `llama-bench -ngl 99
-fa on`, tg64: on Strix Halo its ROCm backend, on the NVIDIA cards build
b10991 in the same container as the three arms. The Strix Halo
rows run the fused decode kernels; the Marco-Nano-Instruct NVIDIA rows and the
L40S figure in parentheses ran sm80's MoE defaults set as knobs (the L40S is
not a default target). Prefill, MTP and the grouped route have their own
numbers in the sections below.

### Known limits

- **On HBM cards compressed MoE decode is slower than BF16.** On an A100 the
  compressed arm decodes at 0.67–0.70× drinkme's BF16 stock arm and
  0.62–0.71× llama.cpp's BF16 (above). The radix decoder is arithmetic-bound
  there: at the same launch rows each compressed GEMV takes about twice its
  BF16 twin's device time while reading 0.71× the bytes
  (`bench/decode_launches.py`: 9.6 against 5.7 ms of GPU time a step on
  Qwen3-30B-A3B). On a 48 GB L40S (GDDR6) the same kernels read at 79–94% of
  the card's measured bandwidth, and Marco-Nano-Instruct decodes at 0.997× its
  stock arm. The CUDA case for an MoE pack is fit: Qwen3-30B-A3B-Instruct-2507
  runs compressed on the L40S (43.3 GB resident), where its 61.1 GB of BF16
  does not fit.
- **Of the NVIDIA cards, only sm80 (the A100) has MoE defaults.** The fused
  kernels, the stock experts GEMV and the grouped prefill route are on by
  default there and off elsewhere. CUDA-graph decode is enabled per family, so
  it also runs on other cards, gated on an A100 only. No MoE pack has run on
  an H100. Lightning's pack misses the L40S's fit check by 0.04 GB, and the
  Qwen3.5 MoE's packs (49.7 GB resident) do not fit a 48 GB card.
- **On CUDA the grouped prefill route is `qwen3_moe`'s only.**
  Qwen3.6-35B-A3B's 512-token prefill on an A100 runs at 0.76× its stock arm
  and 0.53× llama.cpp's pp512. A speculating `qwen3_moe` request decodes eager: its
  verify widths are not graphed. The Qwen3.5 MoE's MTP head is opt-in on CUDA
  (`--spec mtp`), was not gated there, and diverged from serial decode at
  depth 4 on a toy DeltaNet tree on an A100 (depth 1 passed).
- **No whole MoE model has run on a Mac** except Marco-Nano-Instruct (16 GB
  BF16, on a 32 GB M6). Qwen3-30B-A3B, the two 35B-A3B models and Lightning
  run the same code on a Mac that holds their packs (43–50 GB resident), but
  have not been run on one; the Qwen3.5 MoE and Nemotron were gated on slices
  of the released checkpoints.
- **The Qwen3.5 MoE's MTP head is not served on mlx.** It is declined by name,
  and `--spec auto` uses n-gram lookup instead.
- **`nemotron_h` never speculates**, on either runtime: a speculative verify's
  rewind restores DeltaNet state only, so a tree with Mamba2 mixers decodes
  serially under every proposer.
- **The Qwen4 preview (`qwen4_exp`, `qwen4_moe`) serves text only:** no MTP
  serving, no image or video input, no CUDA graphs, and the mlx runtime
  refuses it. Its n-gram embedding table is carried raw; on Linux it is read
  from the pack's file by default instead of held on the device
  ([below](#qwen4-preview-qwen4_exp)). Qwen4-35B-A3B passed the full-depth
  agreement gate on Strix Halo (gfx1151, 1,536 positions) with the table
  mapped, and was packed, verified upstream and served compressed on an
  A100-80GB (47.3 GiB allocated; its 3-arm BF16 gate does not fit 80 GB).
  Served runs with `DRINKME_NGRAM_TABLE` unset, the Linux default, mapped the
  table and passed the dialect smoke on both gfx1151 and the A100. `qwen4_exp`'s own full-depth
  gate waits for released `qwen4_exp` weights; until then it was gated on a
  trained 1B checkpoint and a two-layer slice of Qwen3.8-Flash-Next.
- **Older drinkme versions cannot load an MoE pack.** Dense packs are
  unchanged byte for byte.
- **No MoE pack is published to the hub.** A first `drinkme serve` of an MoE
  model downloads its BF16 checkpoint (16–72 GB) and packs it locally.

### Mixture-of-experts models

- MoE packs for `qwen3_moe` (Qwen3-30B-A3B): `drinkme pack` stores each
  fused experts parameter as one ordinary format-1 tensor, an expert record,
  and names the records in an optional `meta.json` `experts` block
  ([expert records](docs/pack-format.md#expert-records)). `drinkme verify
  --upstream` rebuilds MoE shards byte for byte, including Qwen3-30B-A3B's
  per-expert tensors. The streaming loaders fuse per-expert checkpoint
  tensors in place, one at a time, without `from_pretrained`'s 2x host copy.
  `drinkme check`, the fit charge and the bench's bytes-per-token count the
  experts.
- `qwen3_5_moe` (Ornith-1.5-35B-A3B, Qwen3.6-35B-A3B) packs and serves
  compressed, its vision tower included ([MoE models](docs/models.md#moe-models)).
  The sigmoid-gated shared expert rides as one more expert at the end of each
  expert record ([the shared expert](docs/pack-format.md#expert-records)), so
  a decode step reads it as slot k+1 of the same two launches.
  `verify --upstream` matches all 16 shards of Ornith and all 26 of
  Qwen3.6-35B-A3B.
- `nemotron_h` (NVIDIA-Nemotron-3.5-Lightning-30B-A3B): its non-gated relu²
  experts, stored per expert under `backbone.`, become two expert records a
  layer, `up_proj` and `down_proj`. `verify --upstream` rebuilds the shards
  byte for byte; the MTP head rides raw in the embedded checkpoint. Every
  tree drinkme builds for the family runs its Mamba2 mixers with no `dt`
  clamp (`time_step_limit` (0, inf)), as the model was trained and as
  NVIDIA's CUDA path runs it, so its prefill equals its decode
  (transformers' own `NemotronHMamba2Mixer` clamps in the prefill scan
  only). The picker's KV and state charge (from `layers_block_type`) and the
  bench's bytes per token know the family; the bench also reports a decode
  step's Mamba state traffic, `state_bytes`.
- Serving: `drinkme serve` reads only the routed experts' rows in a decode
  step, through two row-subset GEMV launches a layer with no host sync. From
  a measured prompt length on (128 tokens by default; see the grouped route
  below) a layer's records are decoded to a transient and transformers' own
  experts forward runs over them. The fit check charges the prefill
  transient (1.21 GB on Qwen3-30B-A3B). Startup prints the experts' routes
  per experts family ([MoE experts](docs/serve-kernels.md#moe-experts)).
- Sizes, all from `drinkme bench --pack-dir` ([MoE models](docs/bench.md#moe-models)):
  Qwen3-30B-A3B-Instruct-2507 packs to 43.3 GB resident (61.1 GB BF16);
  Ornith-1.5-35B-A3B to 51.45 GB on disk (0.716 of its 71.90 GB BF16) and
  49.81 GB resident; Qwen3.6-35B-A3B to the same size; Lightning to 44.7 GB
  resident of a 65.8 GB checkpoint; Marco-Nano-Instruct to 11.40 GB resident
  (16.00 GB BF16).
- Routers select their experts by a stable sort, on every arm: `torch.topk`
  on gfx1151 returns either index of an exact tie from run to run, which
  made two runs of one arm diverge. Lightning's sigmoid router
  (`NemotronHTopkRouter`) does the same, its logits and F32 correction bias
  in fp32 ([MoE router](docs/serve-kernels.md#moe-router)).
- The streaming loaders keep in float32 every tensor a model class lists in
  `_keep_in_fp32_modules_strict`, as `from_pretrained(dtype=bfloat16)` does:
  nemotron_h's router bias, whose per-expert differences BF16 rounds away.
  No family served before lists any, so their packs and trees are unchanged.
- On ROCm the lean sip decoder serves the expert records' down rows (512,
  704 and 768 wide) and Lightning's ragged rows (1856, 2688 and 3712 wide:
  99% of its packed bytes), gated bitwise against the twin on gfx1151.
- On gfx1151 a BF16 MoE experts module (`serve --stock`, the bench's stock
  arm) runs the twin's row-group GEMV over its own parameters at decode,
  where transformers' `grouped_mm` is ATen's per-group fallback at a quarter
  of the wall ([stock experts](docs/serve-kernels.md#stock-experts)).
  `DRINKME_STOCK_EXPERTS=transformers` keeps transformers' forward. The
  Qwen3.5 MoE's shared expert runs as slot k+1 over its own BF16 weights, as
  the twin does, so the stock and twin arms make the same call.
- Menu rows (not in the automatic pick): Qwen3-30B-A3B-Instruct-2507,
  Qwen3.6-35B-A3B (Apache-2.0), Ornith-1.5-35B-A3B (MIT),
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B (OpenMDW-1.1) and
  Marco-Nano-Instruct (Apache-2.0; `qwen3_moe` at 8B, the MoE that fits a
  32 GB Mac; its tool calls do not parse, on stock and compressed alike). An MoE model's
  compressed arm is its pack: without `--pack-dir`, `drinkme bench` refuses
  it before any arm loads.
- Decode on Strix Halo, before the fused kernels below (three runs of
  `drinkme bench --pack-dir`; [MoE models](docs/bench.md#moe-models)):
  Qwen3-30B-A3B 25.0–25.1 tok/s compressed against 21.8 twin (1.15×) and
  27.2 for llama.cpp's BF16 GGUF (`llama-bench` tg64); Ornith 25.7–26.0
  against 22.5 twin (1.14–1.15×) and 26.7 llama.cpp; Qwen3.6-35B-A3B 25.8
  against 22.6 twin and 26.0 llama.cpp. Those steps were host-bound, 17.5 of
  39.8 ms a token on the 30B (`bench/host_floor.py --pack-dir`).
- The MoE parity gate, `bench/moe_agreement.py`: teacher-forced KL and top-1
  agreement against stock over 32 fixed prompts, judged against BF16 noise
  floors measured first, and the compressed arm's logits against its twin's
  at the same launch rows. Two correct BF16 forwards of an MoE can pick
  different experts at a near-tie in the router, so the dense gates' rule
  does not fit ([how the gate judges](docs/bench.md#moe-models)). Every MoE
  model above passes it; its `arm --verify-rows M` form gates the
  MTP-served path, `stock --configs twin-served` re-measures the twin at the
  served rows beside a fused arm, and `calib` measures the full-sequence
  reference for a model too large for a resident stock arm.

### Fused decode kernels

- On gfx1151 transformers' chains of small launches around the weight reads
  run as one Triton launch each, on every arm alike
  ([fused decode kernels](docs/serve-kernels.md#fused-decode-kernels)).
  `norm`: every RMSNorm of the Qwen3, Qwen3-MoE, Qwen2 and Qwen3.5 families.
  `attn`: at one token, `q_norm`, `k_norm`, the rotary and the cache write in
  one launch, and attention over the cache's grouped KV heads in another.
  `moe`: the router's softmax, stable top-k and renormalization, and the
  experts' gate and combine inside their two GEMV launches, the shared
  expert's slot included. `deltanet`: a GatedDeltaNet's decode convolution
  and gates. `mamba`: a Mamba2 mixer's one-token step through three Triton
  kernels at the torch chain's roundings, with `moe` taking Lightning's
  sigmoid-router logits through the narrow GEMV.
- A decode step went from 4,008 launches to 689 on Qwen3-30B-A3B-Instruct-2507
  and from 3,471 to 712 on Ornith-1.5-35B-A3B (`bench/decode_launches.py`).
  On Strix Halo `drinkme bench` decoded at 38.2, 39.9 and 39.8 tok/s
  compressed on the 30B, Ornith and Qwen3.6-35B-A3B (1.21–1.22× the twin),
  where llama.cpp's BF16 decoded at 27.3, 26.5 and 26.7 the same day: 1.40,
  1.51 and 1.49 of it. Lightning decoded at 36.8–37.3 tok/s against 29.7–29.8
  twin and 29.5 llama.cpp (1.25–1.27×), from 20.4 on its first GPU build
  ([MoE models](docs/bench.md#moe-models)).
- Floating-point order changes, so each fusion was gated on output
  agreement: the MoE parity gate on all four MoE models and the near-tie
  rule on Qwen3.5-9B. `DRINKME_FUSED_NORM`, `_ATTN`, `_MOE`, `_DELTANET` and
  `_MAMBA` switch each one (`0` leaves transformers' own forward in place);
  unset, they are on on gfx1151, on sm80 (the A100) for the MoE families
  ([MoE on CUDA](#moe-on-cuda)), and off elsewhere.
- `bench/decode_launches.py` (launches a decode step by module, with the
  host floor) and `bench/fused_agreement.py` (the near-tie rule, fusions off
  against on).

### Speculative decoding

- MTP on the Qwen3.5 MoE (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B;
  [the Qwen3.5 MoE](docs/serve-speculation.md#the-qwen35-moe)). The
  checkpoints' MTP head is one decoder layer with the family's own sparse
  block. drinkme builds it from transformers' `Qwen3_5MoeDecoderLayer`, packs
  its experts as expert records in the pack's `mtp/` sub-pack (Qwen3.6 stores
  them fused, Ornith per expert; both map onto the same records), and serves
  it through the trunk's MoE routes. `drinkme verify --upstream` rebuilds the
  head's tensors from those records. A pack cut before this release carries
  the head raw in its embedded checkpoint and serves it raw; re-pack, or
  `pack_mtp_head`, for the sub-pack.
- It is on by default on gfx1151, at depth 1 for this family
  (`mtp.FAMILY_DEPTH`; the dense families keep 4). On another accelerator
  `--spec auto` keeps n-gram lookup until the head is measured there, and
  `--spec mtp` loads it. On Strix Halo it decoded 1.21–1.31× speculation off
  greedy and 1.19–1.33× sampled at the checkpoints' own settings, over three
  prompts on each model, where n-gram lookup was 0.88–1.01×
  (`bench/ngram_gpu_ab.py`; [tables](docs/serve-speculation.md#the-qwen35-moe)).
  Its parity gate on the MTP-served path, through 2-, 3- and 5-row verifies,
  passed on both models at 0.98–1.16× the BF16 twin floor's mean KL
  ([MoE models](docs/bench.md#moe-models)).
- A speculative verify's rows take three more fused pieces where their
  fusion is on: the T-row attention over serve's live cache
  (`DRINKME_FUSED_ATTN`), the DeltaNet capture's convolution and gates in one
  launch (`DRINKME_FUSED_DELTANET`), and on an MoE trunk the experts' union
  route at 2 to 4 rows (`DRINKME_FUSED_MOE`), each distinct expert read once
  for every row. On Ornith a 2-row verify went from 37.0 to 30.1 ms at a
  short context and from 62.2 to 30.1 ms at 4,640 tokens; the dense
  Qwen3.5-9B's MTP decoded 4–8% faster
  ([the speculative verify](docs/serve-kernels.md#the-speculative-verify)).
  `DRINKME_FUSED_VERIFY=0` takes all three back off.
- A speculative verify on the Qwen3.5 MoE's GatedDeltaNet layers rewinds
  their state on a rejection, as on Qwen3.5's. The verify capture wrapped
  only the dense family's class, and the first rejection on Ornith failed.
- A tree with Mamba2 mixers decodes serially under every speculative
  proposer: the verify's rewind restores DeltaNet state only, and an n-gram
  draft over Lightning failed its first request before this.
- `bench/mtp_verify_cost.py` (a verify's cost per row, its fused pieces added
  in turn) and `bench/moe_verify_routes.py` (every experts route a verify's
  rows can take, on one real layer); `bench/ngram_gpu_ab.py` gains depth arms
  (`mtp@<k>`, `mtp-dv=<K>@<k>`), per-position acceptance and `--sample`.

### Mamba2 prefill (Nemotron)

- A Mamba2 mixer's prefill runs on FLA's Triton kernels on ROCm, at every
  length: its depthwise conv as FLA's causal conv and its chunked scan as
  FLA's `chunk_simple_gla` over fp32 inputs, after a startup check against
  transformers' torch references, on every arm alike
  ([Mamba2 prefill](docs/serve-kernels.md#mamba2-prefill);
  `DRINKME_MAMBA_PREFILL=torch` keeps transformers'). The torch conv ran
  through MIOpen, which pays a Find on the first call at every new prompt
  length (16–263 ms a length on gfx1151). On real Lightning layers the
  route's output and state are closer to an fp64 recurrence than the torch
  references' (0.92–0.93× and 0.76–0.89× their error). Lightning's
  4,096-token time to first token on Strix Halo went from 3.55 to 2.75 s
  compressed and from 3.11 to 2.30 s stock. Its parity gate passes with the
  route at 1.06× the twin floor's mean KL
  ([MoE models](docs/bench.md#moe-models)).

### Grouped experts route

- Below the transient switch, an MoE layer's (token, slot) pairs are sorted
  by expert on the device and each expert's rows decoded once per chunk of up
  to 64 of its pairs, every pair of the chunk dotted with the decoded block,
  where the per-pair route read an expert once per pair. No host sync; a RAW
  twin, bitwise the compressed route at every expert width. It serves 3
  tokens up to a per-family switch measured where it meets the transient
  route in whole forwards, and a speculative verify's 5 to 8 rows (3 to 8
  where the experts are not fused)
  ([MoE experts](docs/serve-kernels.md#moe-experts)):

  | Target | Family | Switch (tokens) |
  |---|---|---|
  | gfx1151 | `nemotron_h` | 1,280 |
  | gfx1151 | `qwen3_moe` | 2,400 |
  | gfx1151 | `qwen3_5_moe` | 4,864 |
  | A100 (sm80) | `qwen3_moe` | 200 |

  Other families and targets keep 128. On by default for those rows
  (`swap_experts.GROUPED_FAMILIES`, `GROUPED_TARGET_FAMILIES`);
  `DRINKME_EXPERTS_GROUPED=0` keeps the
  per-pair route, `=1` turns it on for any family and target.
- On Strix Halo the bench's 512-token prefill (`bench/moe_grouped_prefill_ab.py`,
  the bench prompt) went from 500 to 820 tok/s on Lightning, from 358 to 857
  on Qwen3-30B-A3B and from 284 to 983 on Qwen3.6-35B-A3B, where llama.cpp's
  BF16 (`llama-bench` b10770, pp512) ran at 900 on Lightning and 498 on
  Qwen3-30B-A3B. Lightning's 512-token prefill was 475 tok/s before the
  Mamba2 prefill route above and about 500 with it
  ([MoE models](docs/bench.md#moe-models)). On an A100 the route ran 1.8–2.6×
  the per-pair route at 32–64 tokens on Qwen3-30B-A3B. Decode is unchanged
  (Lightning 37.9 tok/s in one `drinkme bench` run).
- Its gates: `bench/radix_twin_bitpin.py --only experts` (2,784 cases on
  gfx1151 and 2,634 on an A100, no mismatch) and the MoE parity gate, which
  passed at 1.10× (Lightning), 1.46× (Qwen3-30B-A3B) and 1.42×
  (Qwen3.6-35B-A3B) the twin floor's mean KL on gfx1151, and 0.978×
  (Qwen3-30B-A3B) on an A100 SXM4.
- Bench instruments: `bench/moe_grouped_route.py` (one layer, every experts
  route at real routes), `bench/moe_grouped_switch.py` (where the grouped
  route meets the transient in whole forwards), `bench/moe_grouped_prefill_ab.py`
  and `bench/moe_grouped_spec_ab.py` (the route off against on, prefill and
  speculative decode), `bench/mtp_verify_cost.py --configs grouped`.

### MoE on CUDA

- On sm80 (the A100) every MoE family the ROCm runtime serves decodes as a
  CUDA graph, with every fused decode kernel it has on (`qwen3_moe`: `norm`,
  `attn`, `moe`; the Qwen3.5 MoE those and `deltanet`; Lightning `moe` and
  `mamba`) and the stock arm's experts on the row-group GEMV
  (`fusion.TARGET_FAMILIES`, `swap.STOCK_EXPERTS_FAMILIES`,
  `cudagraph_fit.VERIFIED`). Before, CUDA MoE decode was eager and unfused,
  and no MoE static step had been captured: transformers' `Qwen3MoeModel`
  raised on the graph step's mask (`cudagraph.register_masks` passes it
  through), and Lightning's MoE layers' empty cache entries read as unwritten
  DeltaNet state (`cudagraph.STATELESS_KINDS`; its Mamba2 state is
  snapshotted like DeltaNet's). The Qwen3.5 MoE's speculative verify widths
  are graphed too, so serve's default n-gram speculation replays graphs on
  it; `qwen3_moe`'s are not (across arms one n-gram run parted above the
  near-tie margin), so a speculating request on it decodes eager. Dense
  families on an A100 are unchanged.
- The decode ladder (`bench/moe_cuda_ladder.py`, the bench prompt, 64 new
  tokens, compressed arm): eager and unfused, then fused, then a graph, then
  a graph with the fusions. Qwen3-30B-A3B-Instruct-2507 (A100 80GB PCIe) 13.1,
  25.4, 58.9 and 81.4 tok/s; Qwen3.6-35B-A3B (A100-SXM4-80GB) 9.2, 16.2, 56.4
  and 83.6; Lightning (A100-SXM4-80GB) 15.1, 19.9, 68.0 and 78.0. The
  `qwen3_moe` stock arm was 8.3 tok/s through transformers' `grouped_mm`,
  which cannot be captured, and 115.4 on the GEMV route as a graph with the
  fusions.
- Against each model's stock arm and llama.cpp (the decode table above), the
  512-token prefill, compressed, stock and llama.cpp pp512: Qwen3-30B-A3B
  2,024, 2,809 and 2,777 tok/s; Qwen3.6-35B-A3B 1,374, 1,803 and 2,615;
  Lightning 2,445, 3,839 and 3,862. The decode loss on HBM is the decoder's
  arithmetic, not the routes: the twin (the compressed arm's kernels and
  launch rows over raw BF16) decodes at 1.01–1.03× the stock arm.
- Gates: `drinkme verify --upstream` MATCH on every weight file of
  Qwen3-30B-A3B (16), Qwen3.6-35B-A3B (26), Ornith-1.5-35B-A3B (16) and
  Lightning (14). The MoE parity gate at the sm80 defaults passed at 1.26×
  the twin floor's mean KL on Qwen3-30B-A3B (top-1 −0.29 pp), 1.24× on
  Qwen3.6-35B-A3B (+0.04 pp; 1.27× through the verify's trunk at 6 rows),
  1.06× on Ornith-1.5-35B-A3B (−0.04 pp) and 0.95× on Lightning (+0.06 pp).
  `bench/cuda_graph_gate.py` passed on both arms of each sip pack and on each
  gulp pack's compressed arm: graph replay bitwise equal to the eager static
  step at 1–6 rows, serve's generate agreeing with eager decode or parting at
  a near-tie, and faster than eager at 4k and 16k live tokens.
- Fit on a 48 GB L40S (sm89): Qwen3-30B-A3B-Instruct-2507's sip pack runs
  compressed, 43.3 GB resident, where `drinkme bench` refuses its stock and
  twin arms by the fit check (61.06 GB × 1.15 against 48.31 GB). At the
  card's own defaults it decoded at 82.9 tok/s, prefill 1,473 tok/s at 512
  tokens; with sm80's MoE defaults set as knobs (`DRINKME_FUSED_NORM`,
  `_ATTN`, `_MOE=1`, `DRINKME_EXPERTS_GROUPED=1`,
  `DRINKME_EXPERTS_PREFILL_MIN=200`), 103.5 and 1,410. Lightning's sip pack
  is refused there: 44.65 GB resident plus one layer's 2.55 GB prefill
  transient is 47.20 GB against 47.16 GB of live VRAM. `drinkme serve` was
  not run on the L40S.

### Qwen4 preview (`qwen4_exp`)

- The Qwen4 architecture as transformers 5.26 has it (`qwen4_exp`,
  `qwen4_exp_text`, and `qwen4_moe` for Qwen4-35B-A3B): drinkme packs its
  checkpoints bit for bit and serves their text on the torch runtime. No menu row carries it; `drinkme pack`,
  `serve` and `check` take its Hub repo by name. Its MoE block rides the
  Qwen3.5 MoE's expert records: fused 3D records, the shared expert as slot
  k+1, the stable router.
- Packing: the PLE n-gram embedding table, which a checkpoint stores split
  along rows across shards, is carried raw and joined piece by piece on the
  device as it streams (a missing piece is refused by name); the I64 buffers
  and the MTP head are carried raw, and the vision tower is packed. `drinkme
  verify` passed on four packs (two toy layouts, a trained 1B checkpoint that
  is not public, and a two-layer slice of Qwen3.8-Flash-Next), and `verify
  --upstream` matched on the toys.
- Serving: QSA attention takes drinkme's batched indexer
  (`serving/qsa.py`): block keys once per forward, scores as chunked
  matmuls, one top-k, and an exact dense path while the mask is no wider
  than the indexer's window (2,051 visible tokens on Flash-Next).
  `DRINKME_QSA=reference` keeps transformers' indexer loop. On Strix Halo the
  batched indexer took a prefill from 1.121 to 0.115 s at 1,036 tokens on the
  1B, and from 4.07 to 1.90 s at 8,204 tokens on the slice, against that
  loop. Beyond the window it is exact but no faster than dense attention.
  Context checkpoints, the slot store and the speculative verify's rewind (the
  PLE convolution states, the indexer's keys, the position ids) cover the
  family, so n-gram speculation runs on it.
- On by default on Linux: the PLE n-gram table is served from the pack's
  file instead of the device, read per lookup from a read-only mapping. A
  lookup reads the same bytes either way, so the model computes the same
  values. It applies to the trees drinkme's loader
  streams when `DRINKME_NGRAM_TABLE` is unset and the checkpoint stores the
  table as 2D BF16; otherwise, and off Linux, the table stays on the device
  and the boot line says why.
  `DRINKME_NGRAM_TABLE=device` turns it off, and `=mapped` maps the table on
  any platform and refuses one it cannot read. Qwen4-35B-A3B's resident size
  falls from 91.6 to about 50.7 GB, and the fit check charges that; on
  gfx1151 it took 46.68 GiB on the device against 84.83, picked the same
  tokens over 8 turns at unchanged decode and prefill rates, and the
  full-model gate passed with the table mapped (those runs set
  `DRINKME_NGRAM_TABLE=mapped`); served with `DRINKME_NGRAM_TABLE` unset, the
  Linux default mapped the table and passed the dialect smoke on both gfx1151
  and an A100-SXM4-80GB (47.25 GiB allocated, 50.7 GB `nvidia-smi` peak). The cost is cold reads: a
  decode step's lookup took 0.75 ms cold through the module's forward
  (0.10 ms warm, 0.06 ms with the table on the device), a 32,768-token
  prefill's 0.92 s (17 to 25 ms warm) ([Qwen4's n-gram
  table](docs/models.md#qwen4s-n-gram-table)).
- The gate, `bench/qwen4_agreement.py`: teacher-forced KL and top-1 against
  transformers' BF16 greedy continuation, on prompts of half, twice and four
  times the window. On the 1B the compressed arm's mean KL was 2.55e-4,
  against floors of 3.74e-4 (eager attention) and 3.56e-4 (fp32), top-1
  100%: PASS. On the Flash-Next slice its mean KL, 6.10e-4, passes against
  floor A (transformers against itself, 4.40e-4, and with eager experts,
  8.29e-4), but top-1 was 93.8% against the floor's 95.8%, so the gate's
  top-1 rule (within one point) fails there. Drinkme's stock arm scored 92.7%
  with transformers' kernels over drinkme's cache as with its own, and
  transformers agreed with itself 87.5% top-1 on the dense positions: 96
  positions of a two-layer slice of a 48-layer model do not resolve top-1.
  On Qwen4-35B-A3B on gfx1151 the full-depth gate (1,536 positions) passed
  with the n-gram table mapped ([Qwen4's n-gram
  table](docs/models.md#qwen4s-n-gram-table)); `qwen4_exp`'s waits for
  released `qwen4_exp` weights.
- The gate's prompts no longer move with the docs: they are cut from
  `bench/qwen4_agreement_corpus.txt`, the bytes `docs/*.md` made when the
  first full-depth Qwen4-35B-A3B runs cut theirs, and the header and `--out`
  give its sha256 and each prompt's. `--sets N` cuts N sets of the three
  prompts (set 0 is those runs', token for token) and refuses a corpus too
  short for N. `--out` keeps every position's KL, agreement and the
  reference's top-1 minus top-2 margin; the summary gives top-1 with a 95%
  Wilson interval, the disagreements split at `agreement.NEAR_TIE_MARGIN`,
  and paired counts against each floor. A floor `floor-tieorder` is
  transformers with only its routers' top-k ties broken the other way (the
  lowest expert id first, as drinkme's stable router breaks them). On a
  four-layer slice of Qwen4-35B-A3B on the CPU, 35% of router rows tie at
  the top-k boundary and 22% choose another expert set than `torch.topk`,
  and `floor-tieorder` sits where every drinkme arm sits, bit for bit.
  `VERDICT` keeps its rule and floor; a second line, `PROPOSED (not the
  gate)`, judges KL against a floor A with `floor-tieorder` in it and top-1
  on the disagreements above the near-tie margin only. On that slice the old
  rule fails at 96 positions and passes at 192.

### Qwen4-35B-A3B's tokenizer and chat prompts

- Qwen4-35B-A3B's own tokenizer is tiktoken plus Python in its repository,
  which transformers runs only as remote code; its Hugging Face tokenizer and
  only chat template are in `tokenizer-compat/`. That template rendered to
  one string and tokenized whole gave different ids from the model's
  tokenizer on 173 of 498 test chats, and let message text become control
  tokens: a user could write a system turn of their own.
- drinkme now renders this model's prompts with its own chat encoder,
  `encoding_qwen4.py` copied unchanged into `serving/vendor/qwen4/` (Apache-2.0,
  its licence and a NOTICE beside it; a test pins its sha256). Turn markup is
  tokenized with control tokens recognised and message data with none. No
  model-repository code runs. The ids equal the model's tokenizer's on 4,034
  strings, 498 chats and 5,000 randomized chats, and no message text becomes
  a control token ([Qwen4 chat prompts](docs/models.md#qwen4-chat-prompts)).
- The BPE underneath is toks 0.3.3 when it is installed (a default
  dependency, below) and proves control isolation for the model's
  `tokenizer.json`, else HF tokenizers, with the same ids.
  `DRINKME_TOKENIZER=auto|toks|hf` chooses. A 114,596-token request renders
  in 5.6 ms on toks, 78 ms on HF tokenizers and 111 ms through the template
  (one core, cold).
- Packs embed `tokenizer-compat/`, that one folder by name, and its tokenizer
  files join the source identity after every top-level file, so only a
  checkpoint that has the folder gets a new digest. A Qwen4-35B-A3B pack made
  before this has no `tokenizer-compat/` and is refused at load with a
  re-pack message; a new pack of it has a new source digest and manifest. No
  other model's pack changes. `snapshot_dir` now finds this model's snapshot
  complete offline.
- Qwen4-35B-A3B's replies now put the answer in `content`, the thinking in
  `reasoning_content` (or a `thinking` block) and a tool call in
  `tool_calls` (or `tool_use`). Its vocabulary makes `<think>`, `</think>`,
  `<tool_call>` and `</tool_call>` special tokens, which the serve loop's
  decode stripped before the reasoning splitter and the tool scanner ran, so
  every reply came back whole as reasoning. The `qwen-xml` row now declares
  the four as control tokens; Qwen3.x's vocabularies, where they are plain
  text, resolve to none and decode as before
  ([control tokens](docs/serve-tool-formats.md#control-tokens-and-reasoning)).

### Tokenizer engine

- Every family's text now becomes token ids through one engine per loaded
  tokenizer ([tokenizer engine](docs/models.md#tokenizer-engine)): toks
  0.3.3 where it gives the Hugging Face tokenizer's ids on a probe set at
  load, else the Hugging Face tokenizer as before. No prompt's ids change.
  toks loads what the Hugging Face tokenizer object runs (its fast
  backend's serialization, truncation and padding off as its `encode` sets
  them), so tokens transformers adds from `tokenizer_config.json` and a
  tokenizer class's own pre-tokenizer pattern come with it. A chat prompt
  is rendered by the model's template as before and the string encoded by
  the engine; `/tokenize`'s raw `prompt`, a video's timestamps and the
  bench arms' prompts go through it too. Decoding, special-token ids, the
  template and the capability probes stay on the Hugging Face tokenizer.
- `DRINKME_TOKENIZER=auto|toks|hf`, the knob Qwen4-35B-A3B's chat encoder
  already read, now chooses the engine for every family; `toks` refuses to
  start where toks does not qualify. One boot-log line per tokenizer,
  `[drinkme] tokenizer:`, names the engine and why.
- `bench/tokenizer_engine_ids.py` compares the two engines on every
  tokenizer on a machine. On the first machine all 20 distinct tokenizers
  gave the same ids on at least 2 million tokens each and on the 52 fixture
  chats wherever their template renders them, and load toks, among them
  Qwen3, Qwen3.5, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen4-35B-A3B,
  Ornith-1.5-35B-A3B, gemma-4-31B-it and
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B. With toks loaded from
  `tokenizer.json` instead (`--toks-from file`), nine of them differ,
  because transformers extends or replaces what the file says.
- `DRINKME_REQUIRE_TOKS=1` turns the test suite's toks skips into failures,
  for the release checklist ([testing](docs/testing.md)).

### Engine string and measurement records

The engine string ([the engine string](docs/bench.md#the-engine-string)) gains
segments at the end, which is a minor change under
[versioning](docs/versioning.md); the measurement lexicon's description of the
string was extended to match.

- `stock-experts <impl>`, on an MoE model only: what the stock arm's BF16
  experts ran.
- `fused <names>`, only when any fusion ran: `norm`, `attn`, `moe`,
  `deltanet`, `mamba`, joined by `+`.
- `mamba-prefill <fla <ver> | torch>`, on a model with Mamba2 mixers only. An
  absent segment means no Mamba2 mixers, and a Mamba model's record from a
  release before the segment ran the torch references. The routing record
  has a matching `mamba_prefill` key, absent for other trees. `parse_engine`
  also reads `mamba-prefill none`, which development builds wrote.
- `experts <grouped | pair>`, on an MoE model only, after `mamba-prefill`
  when there is one: the route the compressed and twin arms' experts took
  below the transient switch. An MoE record without it ran the per-pair
  GEMVs. A dense string has no `stock-experts` or `experts` segment;
  Qwen3-30B-A3B ends `/ experts grouped`, Lightning `/ mamba-prefill fla <ver> / experts grouped`. The
  lexicon caps the string at 256 characters; the longest a menu model writes,
  Lightning's, is 234.
- `qsa <batched | reference>`, on a Qwen4 model only (`qwen4_exp`,
  `qwen4_moe`): the route of
  its QSA indexer, drinkme's batched indexer or transformers' loop
  (`DRINKME_QSA=reference`).
- `ngram <mapped | device>`, on a model with a PLE n-gram table only, last:
  where every arm held the table (above). A Qwen4 record without it was
  written by a development build before the segment, with the table on the
  device unless `DRINKME_NGRAM_TABLE=mapped` was set. Qwen4-35B-A3B's string
  is at most 250 characters with it.
- The routing record also carries `stock_experts`, `experts_prefill` and,
  on a Qwen4 tree, `qsa` and `ngram_table`.
- On the mlx form, `experts <grouped | long | transient>` on an MoE model and
  then `head radix` when the compressed arm's tied embedding table was coded
  at load (below).

### Apple silicon (mlx runtime)

- MoE on Metal: the mlx runtime serves `qwen3_moe` packs off their expert
  records ([MoE on Metal](docs/metal.md#moe-on-metal)). The router is one
  launch, with the torch runtime's stable top-k. Decode takes the experts
  kernels' two-launch program. A prompt is planned whole, and on a GPU with
  neural accelerators prefill below 16,384 tokens takes the long route
  (chunks of up to 256 pairs, an expert's rows decoded once for all of them);
  elsewhere the grouped program below 2,304 tokens. Longer prompts decode
  both records to a transient. A tied model's embedding table is coded at
  load with the pack's codec and serves the head through the radix GEMV
  ([the coded tied head](docs/metal.md#the-coded-tied-head); `qwen3_moe` by
  default). A bench record's engine string ends `/ experts long / head
  radix` on the M6. On an M6 with Marco-Nano-Instruct (now a named-only menu
  row, Apache-2.0), against stock MLX-LM BF16 in the same `drinkme bench`
  run (mlx-lm's `qwen3_moe` through drinkme's decode loop):
  - decode 127.3–127.9 tok/s against 102.3–103.7 (1.23–1.25×);
  - 512-token prefill 3,501–3,512 tok/s against 2,352–2,411 (1.46–1.49×),
    with TTFT 0.146–0.147 s against 0.213–0.218 s;
  - 11.40 GB of weights against 16.00, 0.855 GB read a decode token against
    1.205.

  Whole-prompt prefill (`bench/moe_grouped_switch_mlx.py`, one forward)
  against the same stock: 1.42× at 1,024 tokens, 1.28× at 2,048, 1.13× at
  4,096, level at 8,192 (0.99×), 0.95–0.96× at 12,288–16,384. The parity
  gate (`bench/moe_agreement_mlx.py`, the torch gate's protocol) passes
  against its BF16 twin floor: KL 1.03× the floor, top-1 97.42% against
  97.47%.

- The Qwen3.5 MoE (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B) and Nemotron 3.5
  (NVIDIA-Nemotron-3.5-Lightning-30B-A3B) on the mlx runtime, off the same
  expert records and kernels ([the Qwen3.5 MoE and
  Nemotron](docs/metal.md#the-qwen35-moe-and-nemotron-on-metal)). The Qwen3.5
  MoE's shared expert is slot k + 1 of every launch; Nemotron takes mlx-lm's
  Mamba-2 trunk, a one-launch sigmoid router (the torch runtime's stable
  selection, FP32 weights) and relu² experts. The Qwen3.5 MoE's MTP head is
  declined by name; Nemotron decodes serially, as on torch. Gated on the M6
  over slices of the released checkpoints: the packs bit-exact (twin bitpin
  every tensor, experts bitpin 458 / 458 / 233 cases, 0 mismatched), and the
  parity gate passes against the BF16 twin floor on all three: KL 1.003×
  (Qwen3.6), 1.025× (Ornith), 1.018× (Lightning). Speed on a slice is not a
  model's speed, so no number is claimed.
- A Metal tile kernel for 3 to 32 rows
  ([the tile kernel](docs/metal.md#the-tile-kernel)): it decodes each weight
  once into threadgroup memory and multiplies on the GPU's neural
  accelerators (Metal Performance Primitives) or `simdgroup_matrix`. On a GPU
  with neural accelerators (M5, M6) it replaces the multi-column kernel from
  3 rows and the dense arm up to 32 rows, so a speculative verify and a
  prompt of up to 32 tokens take it. `DRINKME_MLX_TILE=0` keeps the earlier
  routes output for output. On the M6, over a layer's Linears of the Qwen3-4B,
  Qwen3-8B and Qwen3.5-9B sip packs, it ran 1.14 to 1.24 times MLX-LM's BF16
  matmul at 3 to 5 rows and 1.19 to 1.79 times at 6 to 32, where the dense
  arm ran 0.36 to 0.48 times (`bench/radix_tile_timing.py`); Qwen3.5-9B
  decoded 1.4 to 7.6% faster with MTP speculation at its default depth. Its
  output is not the M=1 kernel's bits, so the verify's rows and a short
  prompt's prefill no longer match the reference path bit for bit.
- The prefix cache: `--prefix-slots N` (default 1, `0` off) keeps whole
  conversations in memory and picks them by the torch runtime's rules, so a
  conversation that resends its history prefills only what is new. Dense
  Qwen3 rewinds by length; Qwen3.5 restores `--ctx-checkpoints` snapshots of
  its GatedDeltaNet state, and its MTP head keeps its KV with the slot. On the
  M6, a 7,700-token system prompt with a new 200-token user message reached
  its first token in 0.29 s instead of 5.8 s on Qwen3-4B and in 0.97 s
  instead of 12.2 s on Qwen3.5-9B ([Metal](docs/metal.md#prefix-cache)). The
  load's fit check charges each slot at the full context. With
  `--prefix-slots 0` the regression set's transcripts, picks and logits
  (Qwen3-4B, Qwen3.5-9B) are byte for byte those of the code before the
  cache; `drinkme bench
  --runtime mlx` loads its arms with the cache off. There is no disk tier on
  this runtime, and `--suffix-cache` is still refused.
- Ornith-1.5-9B on the menu, by name and auto-eligible (it takes Qwen3-8B's
  seat on 16–24 GB budgets): ornith-ai's coding and agent model (MIT) on the
  Qwen3.5-9B architecture, with its MTP head. On an M6 mini it decoded at
  13.33 tok/s against MLX-LM BF16's 9.42 (1.415×), and at 23.1 with MTP on
  the bench's code prompt; its greedy transcripts agreed with MLX-LM BF16's
  within MLX-LM's own decode-against-prefill noise ([Metal](docs/metal.md#ornith)).
- `drinkme serve --runtime mlx` refuses `--rope-scaling` (and
  `DRINKME_ROPE_SCALING`) as a usage error before the pack step; it used to
  stop with a `ValueError` traceback after the pack was found or built.
  `drinkme bench --runtime mlx` logs the process's RSS and MLX's active,
  cached and peak bytes after each pass and again after its release.

### Menu and sampling defaults

- Menu row `ThinkingCap-Qwen3.6-27B` (BottleCap AI, Apache-2.0): Qwen3.6-27B
  post-trained to think less, on the Qwen3.8-27B architecture. Named-only
  ([models](docs/models.md)). ThinkingCap-Qwen3.8-27B is not on the menu: its
  licence is PolyForm Small Business 1.0.0 with a personal-use grant, not the
  base's Apache-2.0.
- Menu rows can carry a sampling default, used only when the checkpoint ships
  no `generation_config.json`. It ranks below the request, the `--profile`
  overlay and the checkpoint's file, and above drinkme's built-in default, on
  both the torch and mlx runtimes. Ornith-1.5-9B, whose checkpoint ships no
  `generation_config.json`, serves the model card's coding set (temperature
  0.6, top_p 0.95, top_k 20) instead of 1.0 / 1.0 / 0. The
  Ornith-1.5-35B-A3B row carries the same set, but that checkpoint ships a
  `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), which
  ranks above it and is what serves. The card's "general tasks" set is in
  [docs/models.md](docs/models.md#sampling-defaults).

### Other bench instruments

- `bench/host_floor.py --pack-dir` measures the host floor of the tree
  `drinkme serve` builds off a pack, MoE experts included.
- `drinkme bench --model <MoE model> --pack-dir <pack>` measures an MoE
  model's three arms, with the twin's experts the twin of the compressed
  arm's records (the compressed routes over raw BF16 at the box's per-expert
  twin rows) and the decode-read bytes counting the routers' weights.
- Bench instruments for MoE prefill (routes and in-situ timing, coverage, one
  layer's anatomy) live under `bench/`; none changes what the server does.

### Changed

- Docs: two lines of the 1.2.0 notes below were wrong about the mlx runtime.
  Its serve note never said "no speculative decoding", and `--spec` is not
  ignored there: 1.2.0 shipped MTP and n-gram speculation on mlx. Only
  `--sleep-on-idle` is accepted with no effect. docs/cli.md now says so.
- `DRINKME_MTP_DEPTH` past the verify window (7 drafts on the torch runtime,
  `metal/gemv_radix.MC_MAX - 1` on mlx) is held to it, with the warning it
  printed before and "Using depth 7."; it used to be kept. Past the window
  each packed Linear decoded a transient BF16 copy per verify, a raw narrow
  Linear lost its row identity with the serial step, and CUDA graphs
  captured verify widths no gate covered. `DRINKME_NGRAM_TOKENS` was already
  held to the same window.
- `drinkme --help` says what drinkme is and names every verb, `check` and
  `verify` included, and points at the environment-variable reference.
  `--spec auto`'s help names the model's MTP head where drinkme serves it,
  not "mtp if the checkpoint carries a head". The package description no
  longer says compression makes inference faster, which is false on HBM
  cards.

### Fixed

- A pack cut on a machine with no earlier download of the model (a fresh
  rental, a CI box) embedded no `LICENSE`: the snapshot fetch left licence
  files out, and a pack embeds only what the snapshot holds. It now fetches
  `LICENSE*` and `NOTICE*` beside the weights, so every new pack retains the
  model's licence text, which OpenMDW-1.1 (Nemotron 3.5) and Apache-2.0 require
  of a distribution. A pack already on disk is unchanged.
- `tests/test_moe_mtp.py`'s GPU check that a fused speculative verify agrees
  with transformers' failed under `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`,
  the setting a gfx1151 server runs with. The flag moves transformers' verify
  attention from MATH to AOTriton's flash kernel, and the test held the
  DeltaNet capture's conv windows after the full-attention layer bitwise
  across the two attention kernels. Serving was not affected: both kernels
  and the fused T-row kernel are lower-right causal, MATH and the T-row
  kernel within an fp64 reference's own bf16 rounding and flash within 2.2×
  of it, and on Ornith-1.5-35B-A3B and Qwen3.6-35B-A3B every token the
  served MTP verify emitted under either setting was the target's own greedy
  pick or parted from it at a near-tie. The windows are now compared over
  the same attention route, the verify's attention is held to fp64 on both
  paths, and those tests run under both settings in the GPU lane
  ([testing](docs/testing.md#the-gpu-lane)).
- A NaN or infinite router logit makes its row's softmax all NaN, and the
  Triton router (`fusion_kernels._router_topk`) then returned an expert id
  past the expert count; the Metal routers returned one too. No expert
  kernel bounds-checks its ids, so this was an out-of-bounds device read.
  Such a row now picks experts 0 to k-1 with NaN weights, as the stable
  torch route does; a row without NaN selects the same bits as before.
- The fit check's CUDA-graph charge counted MTP's 5 verify rows under
  `DRINKME_SPEC=ngram` on a checkpoint that carries a head, and ignored
  `DRINKME_NGRAM_TOKENS` (up to 8 rows). Each missing row is a DeltaNet
  hybrid's per-row state, 144 MiB on Qwen3.8-27B. It now charges the
  n-gram proposer's rows.
- Boot lines: on an RX 7600 XT the pack line read "no measured row for
  gfx1102: the gfx1102 rows (measured on ) stand in"; the experts line gave
  the per-pair switch, 128 tokens, on modules whose grouped route switches
  at 200 to 4,864; the first-run install banner dropped `uv` from the
  command it printed.
- On Apple silicon the tile route asked the device for its backend (about
  20 µs on the M6) on every packed Linear of a 3- to 32-row verify; it now
  asks once per process.

### Dependencies

- Python 3.12 or newer (`requires-python = ">=3.12"`, was `">=3.10"`).
  transformers 5.26 needs Python 3.11, and on the ROCm lane one lock cannot
  serve 3.11 and 3.12 together: TheRock's torch wheel for each Python names
  its own triton build, and a lock resolved with a 3.11 floor pins the one
  that has no 3.12 wheel.
- transformers 5.26.0 (`>=5.26.0,<5.27`, was `>=5.19.0,<5.20`), with
  huggingface-hub 2.8.0 (`>=2.4,<3`, was `>=1.31,<2`) and `kernels` 0.19.3,
  which transformers 5.26 requires and whose Hub kernels drinkme's
  `from_pretrained` calls turn off (`use_kernels=False`). 5.26.0 is the first
  release with `qwen4_moe`, and it changed what drinkme binds (the module
  forwards' cache keyword, the linear-attention token count).
- The `video` extra is `av>=16,!=19.0.1`, locked at PyAV 19.1.0: 18.1.0,
  19.0.0 and 19.0.1 are yanked on PyPI.
- `pyproject.toml` sets hatchling's `allow-direct-references`: toks is a
  dependency by URL, and without the setting `uv sync`, `pip install .` and
  `uv build` fail. PyPI does not accept a package whose dependencies are
  direct URLs, so drinkme cannot be uploaded there while toks is one.
- `pyproject.toml` names the vendored Qwen4 encoder's `LICENSE` and `NOTICE`
  as licence files, so a wheel carries them in its metadata.
- toks 0.3.3 (Apache-2.0) is a base dependency: twelve wheels from the
  project's GitHub release, installed by URL and pinned by sha256, for
  CPython 3.12 to 3.14 on linux x86_64, linux aarch64 and macOS arm64. PyPI's
  `toks` is a different package. On other platforms nothing is installed and
  drinkme encodes with the Hugging Face tokenizer, with the same ids. The
  optional `toks` extra, never released, is gone.
- `uv.lock` resolves pillow 13.0.0 (`pyproject.toml` still says `pillow>=11`). Under
  pillow 13.0.0 the image path decodes the screenshot smoke's images to the
  same pixels as under 12.3.0, the Qwen3.5-family image processor's output is
  bitwise the same, and on Strix Halo `bench/vision_smoke.py`'s screenshot
  smoke passed under it on Qwen3.8-27B, gemma-4-31B-it, Muse-Glimmer-30B,
  Ornith-1.5-35B-A3B and Qwen3.6-35B-A3B. MiMo-V2.6-Distill-Qwen-9B read both
  tokens through every dialect but misread their punctuation on the Retina
  capture at the default pixel cap, as it does under 12.3.0.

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
