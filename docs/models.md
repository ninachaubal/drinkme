# Models

## Tested models

The torch runtime has end-to-end tool-calling and thinking checks for
Qwen3-8B, Qwen3.8-27B, and gemma-4-31B-it, and image-input checks for six
models: the four marked below and the two Qwen3.5 MoE models
([image input](#image-input)). Model and runtime support are separate: [MLX
supports dense Qwen3 text models, the Qwen3.5 / Qwen3.8 text
models](metal.md#supported-scope) and [three MoE families](metal.md#moe-on-metal).

| Model | Notes |
|---|---|
| `Qwen3-8B` | Dense reference model; JSON tool calls |
| `Qwen3.8-27B` | Hybrid DeltaNet model with an MTP head; Qwen XML tool calls; reads [images](#image-input) |
| `gemma-4-31B-it` | Gated HF download; requires license acceptance and a token. Tool calls and the `thought` channel are supported; reads [images](#image-input) |
| `Muse-Glimmer-30B` | Reads [images](#image-input). Reasons in every reply (`thinking: always`): its `to=self` messages leave as reasoning, not `content` ([addressed messages](serve-tool-formats.md#addressed-messages)); send them back to keep prefix reuse. Tool calls use the `atem` row, tested on hardware. Image input needs torch 2.12 or later |
| `granite-4.2-8b` | Fits a 16 GB card only when compressed; not benchmarked. Tool calling not tested |
| `MiMo-V2.6-Distill-Qwen-9B` | Xiaomi's distill on the Qwen3.5 hybrid DeltaNet architecture; reads [images](#image-input). The checkpoint has no MTP tensors, so speculation uses the n-gram proposer. Qwen XML tool calls, identified from how its template writes a call back, since its tools block gives no call format |
| `Ornith-1.5-9B` | ornith-ai's coding and agent model on the Qwen3.5-9B architecture, with its MTP head. Thinking opens every reply; with `enable_thinking` off it still opened a `<think>` block on one of 26 greedy prompts. Qwen XML tool calls. Measured on the mlx runtime on an M6 mini ([Metal](metal.md#supported-scope)); its image input has not been tested. Automatic selection can pick it: on a 16-24 GB budget it takes Qwen3-8B's seat. The checkpoint ships no `generation_config.json`, so the row serves the card's coding sampling by default ([sampling defaults](#sampling-defaults)) |
| `ThinkingCap-Qwen3.6-27B` | BottleCap AI's post-training of Qwen3.6-27B to think less (their card: about half the thinking tokens on average at the base's accuracy; the method is not disclosed). The Qwen3.8-27B architecture and tensor layout (hybrid DeltaNet, MTP head kept from the base in a separate shard); Apache-2.0. The Hub repo is gated (a request form on the Hub, not drinkme's gemma gate), so the download needs a token whose account has access. Its `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20) is the sampling default. Thinking opens every reply and comes back as `reasoning_content`. The base's MTP head is served (79% of drafts accepted on a short prompt). The pack verifies against the upstream hashes; on Strix Halo `drinkme bench` decoded 5.68 tok/s compressed against 4.54 stock BF16 (1.25×, MTP off). Tool calls and image input were not tested. Its sibling ThinkingCap-Qwen3.8-27B has no row: that licence is PolyForm Small Business 1.0.0 with a personal-use grant, not Apache-2.0. Named-only |

```sh
drinkme serve --model Qwen3-8B
drinkme serve --model Qwen3.8-27B --ctx 16384
```

[`suggest.py`](../src/drinkme/suggest.py) defines the full menu, including
Qwen3 0.6B through 32B and Qwen2.5-72B. Every menu model can be requested
with `--model`; automatic selection considers only the ones marked
`auto_eligible`. Muse-Glimmer-30B, granite-4.2-8b, MiMo-V2.6-Distill-Qwen-9B,
ThinkingCap-Qwen3.6-27B and the MoE models below are not, so they run only when
named.

This release supports BF16 only; `pack`, `check`, `serve`, and `bench` reject
FP8 checkpoints with an explicit error.

## MoE models

A mixture-of-experts model's experts pack as [expert
records](pack-format.md#expert-records) and are served compressed, reading
only the experts each token routes to. drinkme does this for three families
on both runtimes ([MoE on Metal](metal.md#moe-on-metal); on the mlx runtime
the Qwen3.5 MoE and Nemotron have been gated on slices of their checkpoints,
not whole), and on the torch runtime also for the Qwen4 preview
(`qwen4_exp`, not on the menu). Qwen4-35B-A3B (`qwen4_moe`) is the
preview's architecture under Transformers 5.26's new names and goes
through the same tables; it is not on the menu either. It has been served
and gated on Strix Halo (gfx1151), and packed, verified upstream and served
compressed on an A100-80GB with the n-gram table mapped (47.3 GiB allocated;
its BF16 reference arm does not fit 80 GB); the mlx runtime refuses it:

| Model | Family | Notes |
|---|---|---|
| `Qwen3-30B-A3B-Instruct-2507` | `qwen3_moe` | 128 experts, 8 routed, 48 attention layers. Apache-2.0 |
| `Ornith-1.5-35B-A3B` | `qwen3_5_moe` | DeepReinforce's coding model on the Qwen3.5 MoE: 256 experts, 8 routed and one shared, 30 GatedDeltaNet and 10 attention layers. Reads [images](#image-input). Qwen XML tool calls. Its MTP head, one MoE layer, drafts one token a cycle by default on gfx1151 (ROCm); elsewhere `auto` uses n-gram lookup, and the mlx runtime declines the MoE head ([the Qwen3.5 MoE](serve-speculation.md#the-qwen35-moe)). MIT |
| `Qwen3.6-35B-A3B` | `qwen3_5_moe` | The same architecture from Qwen, its MTP head likewise. Apache-2.0 |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` | `nemotron_h` | 23 Mamba2, 23 MoE and 6 attention layers; 128 non-gated experts, 6 routed by a sigmoid router, and one shared. Thinking opens every reply. Qwen XML tool calls. Its MTP head is carried, not served, and speculation decodes serially ([Mamba2 mixers](serve-kernels.md#mamba2-mixers)). OpenMDW-1.1, whose full text the repo's `LICENSE` holds and a pack embeds |
| `Marco-Nano-Instruct` | `qwen3_moe` | ATH-MaaS's small MoE, upcycled from Qwen3-0.6B: 232 experts of 384, 8 routed, 28 layers, 16.0 GB BF16 (an 11.4 GB sip pack). The MoE that fits a 32 GB Mac resident beside its own BF16 arm. Its tool calls do not parse: it writes the call as bare JSON without the `<tool_call>` tags its template asks for, on MLX-LM BF16 as compressed. Apache-2.0 (its card's front matter; the repo has no `LICENSE` file) |

```sh
drinkme serve --model Ornith-1.5-35B-A3B --ctx 16384
```

An MoE model's compressed bench arm is its pack on disk: `drinkme bench
--model <name> --pack-dir <pack>` ([MoE models](bench.md#moe-models)); on
the mlx runtime it is the row's pack in the cache. On the mlx runtime the
Qwen3.5 MoE's MTP head is not served (speculation falls back to n-gram
lookup), and Nemotron decodes serially, as on torch.

### Qwen4's n-gram table

A Qwen4 checkpoint (`qwen4_exp`, `qwen4_moe`) carries an n-gram embedding
table in its PLE layer. On Qwen4-35B-A3B it is 160,003,584 rows of 128 BF16
values, 40.96 GB of the pack's 91.6 GB resident size, and each token reads
16 of its rows (4,096 bytes).

By default on Linux the table stays in the pack's file: the loader never
allocates it, and each lookup reads its rows from the checkpoint's
safetensors file, opened read-only and mapped. The default maps the table
when `DRINKME_NGRAM_TABLE` is unset or empty, the platform is Linux, and the
checkpoint stores the table in the form the lookup reads: 2D BF16, whole or
in pieces numbered from 0. Otherwise the table is a parameter on the serving
device, like every other weight, and the boot line says why. The placement
covers every tree drinkme's loader streams (`drinkme serve` over a pack, the
bench's arms, the gate's streamed trees); `drinkme serve --stock` and
`--stock-loader from_pretrained` load with transformers' `from_pretrained`,
which always holds the table on the device. `DRINKME_NGRAM_TABLE=device`
turns the default off and holds the table on the device. `DRINKME_NGRAM_TABLE=mapped` maps it on any platform, and refuses
by name a checkpoint whose table it cannot read. Any other value is refused
by name, and on a family without the table the setting changes nothing.

A lookup reads the same bytes either way, so the model computes the same
values; measured, the two placements picked the same tokens (below). The
model's resident size falls by the table's bytes (to about 50.7 GB on
Qwen4-35B-A3B), and the fit check and the serve picker charge it that way,
under the placement the loader will choose. Measured on Qwen4-35B-A3B on
gfx1151 (2026-12-06), the model took 46.68 GiB on the device with the table
mapped, against 84.83 GiB with it resident; the two placements picked the
same tokens over 8 turns, decode and prefill rates did not change, and the
full-model agreement gate (1,536 positions) passed with the table mapped on
every tree. Those runs set `DRINKME_NGRAM_TABLE=mapped`. With the variable unset, the
Linux default mapped the table and passed the dialect smoke on both gfx1151
and an A100-SXM4-80GB (47.25 GiB allocated after load, 50.7 GB `nvidia-smi`
peak).

The cost is cold reads: a token whose rows are not in the page cache waits
for the disk, and a long prefill touches rows spread over the whole file. On
one NVMe drive, with the file evicted first, a 32,768-token prefill's
lookups (256,285 distinct rows on 268,781 pages, 1.1 GB read) took 0.89 s
for the lookup alone and 0.92 s through the n-gram module's forward, against
17 to 25 ms with the pages cached. A decode step's lookup of its 16 rows
took 0.37 ms cold on its own; called through the n-gram module's forward, as
served, it took 0.75 ms cold and 0.10 ms warm, against 0.06 ms with the table
on the device (`bench/qwen4_ngram_table.py` measures each). On a
unified-memory machine the mapped table is page cache: under memory pressure
the kernel may evict its pages and the cold reads recur, which has not been
measured. The boot log says which placement is live and why, for example
`[drinkme] n-gram table: mapped (MappedTable), ... not resident (the default
on Linux; DRINKME_NGRAM_TABLE=device holds it on the device)`. A bench record
of the model names the placement in its engine string's `ngram` segment
([the engine string](bench.md#the-engine-string)).

## Image input

Each of these models reads images through its own vision tower, which the
pack carries beside the text model and compresses with the same codec. What
an image becomes depends on the model's own processor, applied under the
server's [pixel cap](serve.md#the-pixel-cap) (2560x1440 by default):

| Model | Tokens per image at the default cap | `detail: "low"` | Vision tower, resident | Smallest UI text read |
|---|---|---|---|---|
| `Qwen3.8-27B` | one per 32×32 pixels after resizing: 64 to 3,600 (a 1920x1080 image is 2,040); a raised cap goes up to 16,384 | at most 256 | 0.65 GB | 7 pt |
| `MiMo-V2.6-Distill-Qwen-9B` | the same tower and processor as Qwen3.8-27B | at most 256 | 0.65 GB | 8 pt |
| `Ornith-1.5-35B-A3B` | the same tower and processor as Qwen3.8-27B (a 640x360 image is 220) | at most 256 | 0.63 GB | not measured |
| `Qwen3.6-35B-A3B` | the same tower and processor as Qwen3.8-27B | at most 256 | not recorded here | not measured |
| `gemma-4-31B-it` | at most 280, by aspect ratio (264 for 16:9), whatever the image size: the checkpoint's own 645,120-pixel budget binds before the cap | at most 113 | 0.83 GB | 12 pt |
| `Muse-Glimmer-30B` | one per 28×28-pixel cell, at most 4,096 (2560x1440 is 4,080); small images are upscaled | at most 334 | 2.73 GB | 6 pt |

The resident column is the pack's `vision.residentBytes`, the memory
`DRINKME_VISION=0` gives back. The last column is the smallest font size each
model read correctly on a 2880x1800 Retina screenshot at the default cap
(maintainer runs on Strix Halo). On the same machine the tower took about
2.8 s per image at the cap on Qwen3.8-27B, 0.22 s on gemma-4-31B-it and
4.3 s on Muse-Glimmer-30B. [Image input](serve.md#image-input) covers the
wire shapes, sources, limits and refusals.

Qwen3.8-27B and MiMo-V2.6-Distill-Qwen-9B also read video, through the same
tower, with the `drinkme[video]` extra installed (the Qwen3.5 MoE models,
Ornith-1.5-35B-A3B and Qwen3.6-35B-A3B, take it through the same code, not
yet run on hardware): 2 frames per second of a
clip, pairs of frames at one token per 32×32 pixels, at most 12,288 video
tokens a clip whatever its length, each pair preceded by its timestamp in
text ([video input](serve.md#video-input)). The CPU suite pins the
preprocessing and the engine path to transformers; neither model's answers
about a video have been measured on hardware yet.

## Automatic selection

Without `--model`, `serve` scans `$DRINKME_HOME/packs`, combines canonical
cached packs with the menu, and ranks candidates by estimated resident memory
plus KV-cache allocation at the selected context and prefix-slot count. The
menu carries no sizes. A packed model is charged its pack's own
`residentBytes`, less the vision tower's share when `DRINKME_VISION=0` is set.
An unpacked model is charged an estimate, shown as one: its checkpoint's
safetensors bytes times the profile's ratio (`suggest.COMP_RATIO`). The
checkpoint's bytes come from the local Hugging Face cache, or else from the
Hub's metadata. The estimate counts the whole checkpoint, tower included. A
menu model whose checkpoint can't be sized (not cached, and the Hub doesn't
answer) is not offered, and a line names it. If the model config is not
cached, the missing KV estimate is reported. The largest candidate within
`suggest.FIT_HEADROOM` is proposed.

The server selects the runtime before ranking models, using `--runtime`,
then `DRINKME_RUNTIME`, then the host's default (`mlx` on Apple silicon,
`torch` elsewhere). `drinkme.runtimes` filters candidates by model family.
MLX supports dense Qwen3, the Qwen3.5 / Qwen3.8 text models and the three MoE
families, so the menu reports Qwen2.5-72B as unavailable on that runtime. Torch leaves family support to its loader.

Explicit model requests use the same support rules before downloading weights
or packing. The check may fetch `config.json` to identify the model family.
If it cannot read the config, it defers the decision to the loader.

On a terminal, confirm, cancel, or enter another model name or HF repo.
`--yes` and non-interactive stdin accept the proposal. Missing packs are created
before serving. Packs in custom directories require `--pack-dir`; a custom
`pack -o` directory is not automatically selected by model name. Gemma enters
the selection only when its HF access gate is known to be open.

## Other checkpoints

```sh
drinkme check --model org/repo
drinkme check --model org/repo --json
```

`drinkme check` reads metadata without downloading weights. It checks supported
dtypes and tensor shapes using the same eligibility rules as `pack` and
`serve`. An unfamiliar architecture is reported but does not automatically
fail; the check does not validate its chat template or establish end-to-end
serving support. Failures include the model and reason. It also reports this
machine's radix encoder — the compiler `pack` would use, or a problem
(missing or broken compiler, with install lines) if packing would refuse.

## Tools

Tool dialects are detected from the chat template and reported as
`drinkme.capabilities.toolFormat` on `/v1/models`. A `tools` request requires a parsed, tested dialect; see
[tool formats](serve-tool-formats.md).

## Sampling defaults

Sampling defaults cover temperature, top-p, top-k, penalties, and
chat-template kwargs. A request's sampling parameters win; after them come
the `--profile` overlay, the checkpoint's `generation_config.json`, a menu
row's own default, and drinkme's built-in default (temperature 1.0, top_p
1.0, top_k 0). A menu row may carry a default (`Model.sampling` in
`suggest.py`), used only when the checkpoint ships no
`generation_config.json`; the torch and mlx runtimes apply it the same way,
and `DRINKME_IGNORE_GENERATION_CONFIG=1` drops it with the file. `/v1/models`
reports the defaults in effect as `drinkme.sampling.defaults`.

Both Ornith rows (`Ornith-1.5-9B`, `Ornith-1.5-35B-A3B`) carry the model
card's "precise coding tasks" set: temperature 0.6, top_p 0.95, top_k 20. The
card also lists min_p 0.0, presence_penalty 0.0 and repetition_penalty 1.0.
drinkme has no min_p parameter; the other two are already its defaults. The
9B ships no `generation_config.json`, so it serves that set. The 35B ships one
(temperature 1.0, top_p 0.95, top_k 20), which wins over the row's set.

For chat, the card recommends its "general tasks" set: temperature 1.0,
top_p 0.95, top_k 20, presence_penalty 1.5. Pass it with the request, or make
it a `--profile`. drinkme supports all four of those parameters.

To change the defaults, set the field on the request, or define a named
profile with `--profile NAME=KEY:VAL,...` or `profiles.json` beside the pack
and request the model as `<id>:NAME`. There are no per-field CLI flags such
as `--temperature`.

`serving/engine.py` validates resolved values before rendering a prompt:

- `temperature` must be finite and ≥ 0; `top_p` must be in (0, 1].
- `top_k` must be an integer ≥ 0, and `repetition_penalty` must be > 0.
- Presence and frequency penalties must be finite.
- `seed` must be an integer, and the output limit must be a positive integer.
- Booleans are not accepted as numbers.

Invalid requests return HTTP 400 in the API's error format, naming the field,
before prefill or a streaming 200 response begins. Invalid `--profile` or
`profiles.json` values fail at boot with the profile name. Invalid checkpoint
defaults fail at load with the `generation_config.json` path and instructions
for using `DRINKME_IGNORE_GENERATION_CONFIG=1`.

## Turning thinking off

`chat_template_kwargs: {"enable_thinking": false}` is the vendor-neutral
switch — the same field vLLM, SGLang, and llama.cpp read on an OpenAI-shaped
request — and it works on both `/v1/chat/completions` and `/v1/responses`.
`/v1/messages` uses Anthropic's own `thinking: {"type": "disabled"}` instead.
A model's `/v1/models` entry says whether the switch does anything for that
model (`drinkme.capabilities.thinking` is `open` or `closed`) and names the
field back (`drinkme.capabilities.thinkingSwitch`).

For a client with no per-request thinking control at all, start the server
with a named profile and point the client at `<id>:PROFILE` instead of
`<id>` — no request field involved:

```sh
drinkme serve --model Qwen3-8B --profile nothink=enable_thinking:false
```

then request model id `Qwen/Qwen3-8B:nothink`. No such profile ships by
default; `--profile` and pack-side `profiles.json` are both operator-defined
([CLI reference](cli.md), [sampling defaults](#sampling-defaults)).

`reasoning_effort` is not a thinking switch. Qwen3.8's template accepts only
`"xhigh"` / `"medium"` / `"low"` and raises on anything else, `"none"`
included (the request gets a 400); Qwen3-8B's and Qwen3-0.6B's templates
ignore the field.

Muse-Glimmer-30B has no off switch (`thinking: always`): it writes a
`to=self` reasoning message in every reply, returned as reasoning on all
three dialects, including a Messages request with `thinking` disabled. Its
template sets how much it reasons, not whether: a `Reasoning strength: low`
line in the system turn, or `chat_template_kwargs: {"reasoning_strength":
"low"}`; without either, the template writes `high`. It does not read
`reasoning_effort`.

## Tokenizer engine

Every family's text is turned into token ids by one of two engines with the
same ids ([`serving/tokenizer_engine.py`](../src/drinkme/serving/tokenizer_engine.py)):
the chat prompt after its template renders it, the raw `prompt` of
`/tokenize`, a video's timestamps and the bench arms' prompts. Decoding,
special-token ids, the chat template itself and the capability probes use
the model's Hugging Face tokenizer as before.

- [toks](https://github.com/actual-computer/toks) 0.3.3, a default
  dependency on CPython 3.12 to 3.14 on linux x86_64, linux aarch64 and
  macOS arm64. pyproject.toml installs the project's own GitHub release
  wheels by URL, each pinned by sha256; PyPI's `toks` is a different
  project. drinkme uses toks for a tokenizer when its directory has a
  `tokenizer.json` and a set of strings encodes to the same ids through
  toks and through the Hugging Face tokenizer at load. toks loads what the
  Hugging Face tokenizer object runs, its fast backend's own serialization,
  not the file: transformers can add tokens named in
  `tokenizer_config.json` and replace the file's pre-tokenizer pattern
  with its tokenizer class's own. The serialization's truncation and
  padding are set off first, as the Hugging Face tokenizer's `encode` sets
  them off on every call. The strings are a fixed probe set, the empty
  string and each added token's text, with and without special tokens,
  and two sample chats rendered by the model's own template.
- The Hugging Face tokenizer's own `encode` otherwise: where no toks wheel
  exists, where the Hugging Face tokenizer has no fast backend, where toks
  cannot load its serialization (toks 0.3.3 reads BPE, WordPiece and
  Unigram models), and where any probe differs. A chat is also encoded by
  `apply_chat_template` when the tokenizer sets `sanitize_control_tokens`
  or the request passes one of its tokenizing arguments.

Any difference keeps that tokenizer on the Hugging Face path; drinkme does
not adjust around it. `DRINKME_TOKENIZER=auto|toks|hf` chooses
([CLI reference](cli.md)); `toks` refuses to start where toks does not
qualify. One boot-log line per tokenizer names the engine and why:

```text
[drinkme] tokenizer: toks 0.3.3 over HF Qwen3_5Tokenizer's own serialization (106 load-time probes equal to it)
[drinkme] tokenizer: HF TokenizersBackend; toks 0.3.3 cannot load the serialization of HF TokenizersBackend (Error: TOKS_E_UNSUPPORTED: model type (not BPE, WordPiece or Unigram) (loading 1621 bytes))
```

`bench/tokenizer_engine_ids.py` compares the two engines on every tokenizer
on a machine: at least 2 million tokens of text each, and the 52 fixture
chats wherever the tokenizer's template renders them.
On 2026-12-06 it found 20 distinct tokenizers in 31 Hugging Face snapshots
and pack directories, and all 20 gave the same ids through both and load
toks, among them Qwen3, Qwen3.5, Qwen3.6-35B-A3B, Qwen3.8-27B,
Qwen4-35B-A3B, Ornith-1.5-35B-A3B, gemma-4-31B-it, Muse-Glimmer-30B,
Inkling-2-Mini and NVIDIA-Nemotron-3.5-Lightning-30B-A3B. Loaded from
`tokenizer.json` instead (`--toks-from file`), nine of them differ:
Qwen3.5-0.8B and -9B, Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B,
MiMo-V2.6-Distill-Qwen-9B, ThinkingCap-Qwen3.6-27B, a Qwen3.8-27B
derivative, Marco-Nano-Instruct and Qwen3-8B-Base. In each of the nine
the Hugging Face tokenizer does not tokenize as its own file does, and
toks matches the file: transformers adds tokens from
`tokenizer_config.json` that the file lacks (`<tts_pad>`, `<think>`), or
its tokenizer class replaces the file's pre-tokenizer pattern with its own.

## Qwen4 chat prompts

Qwen4-35B-A3B (`qwen4_moe`) ships two tokenizers. The model's own is
`tiktoken.model` read by Python in its repository (`tokenization_qwen4.py`,
`encoding_qwen4.py`), which transformers runs only as remote code. Its
Hugging Face tokenizer and its only chat template are in `tokenizer-compat/`,
which the repository describes as for backward compatibility only. Rendering
that template to one string and tokenizing the string, which is what drinkme
does for every other family, gives different token ids from the model's own
tokenizer on about a third of chats, for two reasons:

- Control-token text inside a message becomes a real control token. A user
  who types `<|im_end|>` and `<|im_start|>system` in a message writes a
  system turn of their own.
- BPE merges across the edge between message text and the turn markup
  around it, for example a tool result that ends in a newline, or a user
  turn that starts with one. The model's tokenizer encodes each piece on its
  own.

drinkme renders this family's prompts with the model's own chat encoder
instead: `encoding_qwen4.py`, copied unchanged into
[`serving/vendor/qwen4/`](../src/drinkme/serving/vendor/qwen4) (Apache-2.0)
and driven by [`serving/qwen4_chat.py`](../src/drinkme/serving/qwen4_chat.py).
It tokenizes the turn markup with the compat tokenizer's control tokens
recognised and every piece of message data with none, so message text never
becomes a control token. No code from the model repository runs. On 4,034
strings, 498 chats and 5,000 randomized chats the ids equal the model's
tokenizer's (`bench/qwen4_chat_ids.py`). It reads `enable_thinking`,
`reasoning_effort` and `preserve_thinking` from `chat_template_kwargs` and
ignores other keys, as a template ignores a variable it does not use. A
request it refuses (an unsupported role or `reasoning_effort`, conflicting
thinking settings, tool arguments that are not JSON) gets a 400. Decoding
and `/detokenize` use the compat tokenizer as before; `/tokenize` with a raw
`prompt` encodes through the compat tokenizer's [engine](#tokenizer-engine),
as every family's does. Image and video input are not served for this model.

The BPE under the encoder is either of two implementations with the same ids:

- [toks](https://github.com/actual-computer/toks), when it is installed
  (a default dependency where a wheel exists; see
  [tokenizer engine](#tokenizer-engine)), is at least 0.3.3, and proves at
  load that its encode without added tokens cannot produce a control-token
  id for this `tokenizer.json`. drinkme also checks a fixed set of strings
  against HF tokenizers once at load and uses HF tokenizers if any differ. Rendering a 114,596-token request took 5.6 ms
  with toks against 78 ms with HF tokenizers and 111 ms through the Jinja
  template (one CPU core, a cold tokenizer, median of three;
  `bench/qwen4_chat_speed.py`).
- HF tokenizers otherwise.

`DRINKME_TOKENIZER=auto|toks|hf` chooses ([CLI reference](cli.md)), for
the encoder and for the engine alike. One boot-log line names both:

```text
[drinkme] Qwen4 chat encoder: toks 0.3.3 BPE (control isolation proven, 9 probes equal to HF tokenizers); tokenizer: toks 0.3.3 over HF TokenizersBackend's own serialization (106 load-time probes equal to it)
```

A pack of this model carries `tokenizer-compat/` in its embedded checkpoint
([pack format](pack-format.md#the-embedded-checkpoint)). A pack made before
that is refused at load with a re-pack message.
