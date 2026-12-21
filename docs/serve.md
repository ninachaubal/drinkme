# Serving operations

The server loads lossless BF16 packs. It rejects FP8 checkpoints with
`FP8 checkpoints are not supported in this release (bf16 only)`.
`/v1/models` reports `sourceDtype`, device, capabilities, and context window
under one `drinkme` object (below).
See the [CLI reference](cli.md) for options, [image input](#image-input) and
[video input](#video-input) for the models that read them, [suffix cache
reuse](#suffix-cache-reuse) for edited conversations, [sleep/wake](serve-sleep.md) for memory release,
and [Metal](metal.md) for the MLX runtime's restrictions.
[Serving kernels](serve-kernels.md) covers the attention paths and kernel
choices behind the boot log's `[drinkme]` lines.

## Published packs

`drinkme serve --model M` serves the cached pack of M's commit
([cache paths](pack-format.md#cache-paths)). When there is none, it looks
for a published pack of that commit and compression profile on the pack
hub before it downloads the BF16 checkpoint to pack it locally. A published
pack is about 73% of the checkpoint's bytes for Qwen3-8B and 63% for
Qwen3-0.6B, whose checkpoint ships a copy of its tied embedding that no pack
carries, and it needs no packing time and no C++ compiler.

A downloaded pack is not taken on trust. `serve` checks its file hashes,
then runs [upstream verification](pack-format.md#upstream-verification):
it rebuilds each of the checkpoint's weight files from the pack, byte for
byte, and compares its SHA-256 with the one the Hugging Face Hub publishes
for that file at the pack's commit. The pack enters the cache only when
every file matches:

```text
[drinkme] no pack for Qwen/Qwen3-0.6B yet — downloading the published sip pack from <hub>: 0.95 GB, 63% of the 1.50 GB BF16 checkpoint
[drinkme] checking it against Qwen/Qwen3-0.6B@c1899de289a0's published sha256: rebuilding 1 weight file from the pack
[drinkme] upstream MATCH: 1 of 1 weight files (1.50 GB) rebuilt from the pack hash to Qwen/Qwen3-0.6B@c1899de289a0's published sha256; 6 of 6 embedded files match (1.6s, native decoder)
[drinkme] downloaded and verified in 60s -> ~/.cache/drinkme/packs/Qwen--Qwen3-0.6B@c1899de289a0
```

| What happens | What `serve` does |
|---|---|
| every file matches | moves the pack into the cache with its receipt (`upstream-verified.json`) and `hub-pack.json` (where it came from), and serves it |
| a file does not match (MISMATCH) | refuses the pack on stderr, naming the file, keeps nothing of it, and packs locally |
| a file is NOT COVERED, the pack fails its own file hashes, it is bound to another commit, there is no published pack, or the download fails | one line saying why, then packs locally |
| the Hub cannot be asked for the upstream hashes (offline, `HF_HUB_OFFLINE`) | says so, serves the pack on its file-hash check, and checks it against the upstream hashes at the next serve |

A cached pack is checked against the upstream hashes once: its receipt is
bound to the pack's manifest, so the check runs again only when the pack's
files change. A pack packed on this machine is not checked at serve; the
packer compared every tensor with the source when it wrote the pack.
`drinkme verify --upstream` runs the check on any pack
([CLI](cli.md#drinkme-verify)).

**Where published packs live.** One Hub repo per model,
`<namespace>/<model>-drinkme` (`<model>` is the source repo's name, such as
`Qwen3-8B`), with each pack in its own directory,
`v<version>/<profile>/<source commit>/`, where the version is the pack
format's (a new pack format ships as a new major, so `v1` is drinkme 1.x's). The lookup uses the full
commit this machine resolved, so a moved upstream branch finds a different
pack or none, never a pack cut from another commit. The pack's own
`meta.json` is read first and must name the same repo, commit and profile
before anything else downloads. The namespace is `PACK_HUB_NAMESPACE` in
[`hub_packs.py`](../src/drinkme/hub_packs.py), [`drinkme-packs`](https://huggingface.co/drinkme-packs);
`DRINKME_PACK_HUB` overrides it with another namespace or a whole repo id.
Packs are published only for models whose licence lets us redistribute
them; for any other model there is no published pack, and `serve` packs it
locally from its upstream repo. No MoE pack is published: a first `drinkme
serve` of an MoE model downloads its BF16 checkpoint (16–72 GB) and packs it
locally.

`--no-hub-pack` (`DRINKME_NO_HUB_PACK=1`) skips the lookup and takes the
full flow. `--no-auto-pack` fetches nothing either. `drinkme pack` never
uses a published pack, and `drinkme bench` needs the BF16 checkpoint for its
stock and twin arms regardless.

A published pack redistributes the model, so the model's licence governs
it. drinkme's maintainers publish packs only for models whose licence
allows it, only after upstream verification matched every file, and with
the upstream licence and its text in the repo.

## API capability matrix

Three dialects share one engine: `/v1/chat/completions` (OpenAI Chat
Completions), `/v1/responses` ([OpenAI Responses](serve-responses.md)) and
`/v1/messages` (Anthropic Messages). The table lists supported features and
fields that are ignored. Rejected features return HTTP 400 with the field name.

| Feature | Chat Completions | Responses | Messages |
|---|---|---|---|
| Streaming | SSE, `stream: true` | SSE, `stream: true` | event-named SSE, `stream: true` |
| Tools, model-decided (`auto`) | yes — the family's [wire format](serve-tool-formats.md); a model whose format is unknown is refused (`unsupported_tool_format`) | yes | yes |
| Tools withheld (`none`) | yes | yes | `{type: none}` |
| Forced tool use (`required`, a named function; Anthropic `any` / `tool`) | refused (`unsupported_tool_choice`); constrained decoding for forced calls is not implemented | refused | refused |
| Several calls in one turn | when the model emits them (`tool_calls[]`); `parallel_tool_calls` is not read | when the model emits them; `parallel_tool_calls` accepted and echoed, not enforced | when the model emits them |
| Images ([image input](#image-input)), on a vision model; refused by name otherwise | `image_url` parts in any turn but a system one (data URL, http(s) URL, `file://`), `detail` | `input_image` parts in user turns (`image_url`, `detail`); `file_id` refused | `image` blocks (`base64` or `url` source) in user turns and inside `tool_result`; a `file` source is refused |
| Video ([video input](#video-input)), on a Qwen3.5 model with the `drinkme[video]` extra; refused by name otherwise | `video_url` parts in any turn but a system one (data URL, http(s) URL, `file://`) | — (no video part in the API) | — (no video part in the API) |
| Audio, files | refused by part type (`input_audio`, `file`) | refused (`input_file`, `input_audio`) | refused (`document`) |
| JSON schema output | `response_format` `json_object` / `json_schema` (grammar-constrained by `serving/constrain.py`, which rejects unsupported schema keywords); not combinable with tools; forces thinking off | `text.format`, the same path | `output_config.format` `json_schema`, the same path |
| Thinking | `reasoning_effort`, `chat_template_kwargs.enable_thinking`; leaves as `reasoning_content` | `reasoning.effort`, `chat_template_kwargs.enable_thinking`; leaves as a `reasoning` item | `thinking` enabled / adaptive / disabled, `output_config.effort` (`budget_tokens` recorded, not enforced); leaves as a `thinking` block |
| Token limit | `max_tokens` or `max_completion_tokens` (positive integer; a supplied `0` / `false` is refused) | `max_output_tokens` | `max_tokens` (required) |
| Server-side state (`previous_response_id`, `conversation`, `store`) | — | `previous_response_id` and `conversation` rejected; `store` ignored, always returned as `false` | — |

### Turning thinking off

`chat_template_kwargs: {"enable_thinking": false}` on Chat Completions and
Responses; `thinking: {type: "disabled"}` on Messages. Details, the
`<id>:nothink` profile route, why `reasoning_effort` is not an off switch,
and the model that has no off switch (Muse-Glimmer-30B, `thinking: always`):
[models](models.md#turning-thinking-off).

## Image input

Six menu models read images: Qwen3.8-27B, MiMo-V2.6-Distill-Qwen-9B,
Ornith-1.5-35B-A3B, Qwen3.6-35B-A3B, gemma-4-31B-it and Muse-Glimmer-30B,
each through its own vision tower in the pack ([models](models.md#image-input)
lists what each one makes of an image). The first four share the Qwen3.5
vision tower and image processor (Ornith and Qwen3.6 are the Qwen3.5 MoE,
`qwen3_5_moe`, whose tower is the same under its own class names), called
Qwen3.5 below.
A model's `/v1/models` entry says whether this server reads images for it
(`capabilities.vision`) and, when it does, what it accepts
(`capabilities.imageInput`: `maxPixels`, `formats`, `sources`). On a model
without image input every image part is refused by name, before a token is
generated, with the reason ([below](#when-images-are-refused)). Image input is
torch-only; the MLX runtime refuses images.

### Formats and wire shapes

PNG, JPEG, WebP and GIF are accepted. The magic bytes decide the format, so a
declared media type only has to name one of the four (`image/jpg` is taken
as `image/jpeg`). An animated GIF, WebP or PNG contributes its first frame.
EXIF orientation is applied, and an alpha channel is dropped, not
composited, as transformers' `load_image` does. SVG, HEIC/AVIF, TIFF and
BMP are refused, naming the format.

Chat Completions, an `image_url` part:

```json
{"role": "user", "content": [
  {"type": "text", "text": "What does this screenshot show?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0…", "detail": "auto"}}]}
```

Messages, an `image` block in a user turn or inside a `tool_result`'s
`content` (the shape Claude Code sends a screenshot in):

```json
{"role": "user", "content": [
  {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0…"}},
  {"type": "text", "text": "What does this screenshot show?"}]}
```

A `url` source (`{"type": "url", "url": "https://…"}`) takes the same
routes as an `image_url`.

Responses, an `input_image` part in a user message:

```json
{"role": "user", "content": [
  {"type": "input_text", "text": "What does this screenshot show?"},
  {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0…", "detail": "low"}]}
```

Images go to the template in wire order, turn by turn. An image in a system
turn is refused. So is text, in any turn, that spells one of the model's
image or other modality markers (`<|image_pad|>`, `<|image|>`, `<|patch|>`
and the rest of the tokenizer's set): `image_injection`.

### Sources

| Source | Default | How |
|---|---|---|
| base64 | on | a `data:image/…;base64,` URL, or Messages' `base64` source |
| http(s) URL | on | fetched by the server: one 10 s deadline covers every redirect and the whole body, at most 5 redirects, and a download is aborted as soon as it passes 20 MiB. The images of one turn download concurrently, up to 8 at a time. `--no-image-urls` (`DRINKME_IMAGE_URLS=0`) turns fetching off |
| `file://` path | off | `--media-path DIR` (`DRINKME_MEDIA_PATH`) serves `file://` paths relative to `DIR`. An absolute path, a `..` or empty segment, a missing file, and a symlink that resolves outside `DIR` are refused by name |
| Files API id | never | Messages' `file` source and Responses' `file_id` name a provider's stored file, which this server does not have |

The server fetches a URL from its own network position, with no address
filtering: any address the server can reach, `localhost` and the LAN
included, is fetched when a client names it. On a server other machines can
reach (`--host 0.0.0.0`), start it with `--no-image-urls`. Every source
refusal names the sources this server does accept, and `imageInput.sources`
lists them (`data`, `url`, `file`).

### The pixel cap

Every image is resized to fit the server's pixel cap before the tower reads
it: `--image-max-pixels N` or `WxH` (`DRINKME_IMAGE_MAX_PIXELS`), default
2560x1440 (3,686,400 pixels). Each architecture applies the cap inside its
own resize rule, so an image's token count is what the model's own
processor gives for that budget, and it never exceeds the checkpoint's own
limit. A request's `detail` picks the budget: absent, `auto` and `high`
take the cap; `low` takes 512x512, and never more than the cap. Nothing a
request sends can raise it. Messages has no `detail` field.

At the default cap Qwen3.8-27B read a font-size ladder from 7 pt up on a
2880x1800 Retina capture (maintainer run on Strix Halo); raising the cap to
the capture's full size read the same lines and took 60% longer per request.

### Limits

| Limit | Value | Refusal `code` |
|---|---|---|
| Images per request | 32, counted before anything is decoded | `too_many_images` |
| Encoded size, per image | 20 MiB once decoded, downloaded or read | `image_too_large` |
| Source pixels, per image | 50,000,000, read from the header before decoding | `image_too_many_pixels` |
| Aspect ratio | an image the architecture's resize rule cannot fit (Qwen3.5: a long side over 200 times the short) | `image_aspect_ratio` |
| Request body | 128 MiB (`DRINKME_MAX_BODY_BYTES`), before any image is parsed | HTTP 413 |

Each refusal is a 400 naming the part (`messages[1].content[0]`,
`messages.1.content.0`, `input.1.content.0`). Chat Completions and Responses
carry the `code` in the error object; Anthropic's error shape has no code
field, so Messages carries only the message. The other codes:
`image_url_fetch_off`, `image_file_off`, `image_file_path`,
`image_files_api`, `image_fetch_unreachable`, `image_fetch_timeout`,
`image_fetch_status` (a non-2xx status, a redirect without `Location`, or too
many redirects), `image_url`, `image_data_url`, `image_media_type`,
`image_base64`, `image_format`, `image_decode`, `image_detail` and
`image_injection` (`serving/vision.py`'s `ImageError` lists each).

Images are decoded and preprocessed outside the generation lock, so a slow
download never holds up a running generation. A prepared image stays in host
memory until the tower has read it: at the default cap a Qwen3.5 image is
88 MB of float32 pixel values, so 32 of them hold about 2.8 GB during the
prefill.

### Token counts

An image costs the tokens its model's processor gives it
([models](models.md#image-input)), plus the markers around them.
`/tokenize` and `/v1/messages/count_tokens` count them without running
the tower, and give the number generation reports in `usage`.

### Prefix caching with images

The prefix cache keys an image on its pixel content, not on its placeholder
tokens. A conversation that sends the same image again extends its slot, and
the tower does not run for an image inside the reused prefix; two different
images of the same size never share a slot. The disk tier and sleep/wake
keep the same keys. On Qwen3.8-27B (maintainer run), the third turn of a
conversation about a 2560x1440 screenshot reused 3,702 of 3,728 prompt
tokens and reached its first token in 1.24 s, against 12.9 s cold.

A history that the chat template renders differently from what the model
wrote does not extend the slot. The slot is then reused up to a context
checkpoint at or below the point where the prompt parts from it
([prefix cache](serve-prefix-slots.md)). The engine takes one at the end of
each image and video, past its closing marker, for the last two in a
prompt (`DRINKME_MEDIA_CHECKPOINTS`). So a new question after the same image
or video, in a request of its own, reuses everything through the media and
the tower does not run. Without that checkpoint, a follow-up about a
2,782-token clip on Qwen3.8-27B restored to token 2,062, mid-video, and ran
the tower again. An image or video outside the reused prefix comes from
the [tower output cache](#the-tower-output-cache) when the tower has read it
before.

How an image's tokens may be prefilled depends on how the text model attends
among them. On Qwen3.5 and Muse-Glimmer they are causal like text: chunked
prefill keeps an image that fits the chunk (4,096 tokens by default) in one
forward, cuts a longer one like text, and a restored prefix may end inside
an image. gemma-4's sliding-window layers attend in both directions within
an image, so its image is never split across forwards, and a reusable prefix
that ends inside an image is not reused: the log says `the reusable prefix
(N tokens) ends inside an image; full prefill this turn`.

N-gram speculation never proposes an image position, and text that exists
only as pixels gives it nothing to copy.

### The tower output cache

The engine keeps what the vision tower made of each image and video in host
RAM ([`serving/tower_cache.py`](../src/drinkme/serving/tower_cache.py)). A
request that carries the same image or video again copies those rows back
instead of running the tower, even when it shares no prefix with any slot:
another conversation, another system prompt, the media at another position.
The key is a digest of the exact tensor the tower reads (the pixels after
resizing and normalizing, the frames sampled, the grid), plus the model,
the arm and the tower. Any change to what the tower would see is a
different key. A hit is the tower's own output, copied byte for byte, so the
answer is the one a miss gives. The video is still decoded on every request;
only the tower's forward pass is skipped.

`--tower-cache-gib GIB` (`DRINKME_TOWER_CACHE_GIB`) sets the cap, default
0.5 GiB, least recently used out first; `0` turns the cache off. An entry is
the tower's rows at the model's dtype. On Qwen3.8-27B that is 10,240 B per
token: 36.9 MB for a 3,600-token image, 27 MB for a 2,640-token clip, 126 MB
for a video at the 12,288-token budget. The default holds 14, 19 or 4 of
them. On a unified-memory machine host RAM is memory the model cannot have,
so the default is kept small. A level-2 sleep empties the cache.

### Boot lines and the self-test

A model with image input logs its tower, cap and sources at boot:

```
[drinkme] image input: qwen3_5 tower at model.visual, pixel cap 3,686,400, sources: data, urls on, file:// off; attention bounded at 33,554,432 query-key pairs per dispatch (27 layers)
[drinkme] image input: attention self-test @ 16 heads x 72 (padded to 80), 2,048 queries x 4,096 keys, bidirectional bfloat16, against fp32: unmasked max|diff| 1.56e-02 … — AGREES
```

On an accelerator, the engine then runs the tower's attention once at its
own head width and compares it with an fp32 reference (gemma-4 runs its
masked form too). A kernel that disagrees prints a
`Vision tower attention self-test failed — image input refused.` block: the
server keeps serving text and refuses every image, naming the check. A
level-2 wake rebuilds the engine and checks again. The tower output cache
logs its cap:

```
[drinkme] tower cache: up to 512.0 MiB of the tower's output in host RAM, least recently used out first (DRINKME_TOWER_CACHE_GIB or --tower-cache-gib; 0 turns it off)
```

Each request with images logs one line. Every distinct image is counted once:
the tower ran for it, it lay inside the reused prefix, or it came from the
cache (a hit):

```
[drinkme.engine] images [slot 0]: 1 in the prompt (3600 image tokens); the tower ran 1x, 0 inside the reused prefix; tower cache: 0 hits, 1 miss (35.2 MiB of 512.0 MiB held)
```

With the cache off the line ends at `inside the reused prefix`.

The tower's attention runs in dispatches of at most 33,554,432 query-key
pairs, as [chunked prefill](#chunked-prefill) bounds the text model's. At
the default cap its longest dispatch measured 2.7 ms on gemma-4-31B-it,
13–14 ms on Qwen3.8-27B and MiMo-V2.6-Distill-Qwen-9B, and 21 ms on
Muse-Glimmer-30B (maintainer runs on Strix Halo). `DRINKME_VISION_BOUNDED=0`
runs one attention call per image, a reference for the bit-exactness gates,
not a serving setting.

### When images are refused

`DRINKME_VISION=0` builds no vision tower: its resident share
([models](models.md#image-input)) goes to the KV cache, the pack's tower
tensors are never read, and every image is refused naming the switch. The
reason an image is refused is logged at boot as `image input: off — <reason>`
and repeated in every refusal:

| Reason | Meaning |
|---|---|
| `text-only model` | the checkpoint has no vision config |
| `this server has no image input for <model_type>` | drinkme serves no tower for this architecture (also: gemma-4's per-layer-embedding E models) |
| `disabled by DRINKME_VISION=0` | the switch above |
| `the checkpoint carries no image processor config` | nothing to preprocess with |
| `this server's torch has no LANCZOS resize …` | Muse-Glimmer's preprocessing needs torch 2.12 or later |
| `the vision tower's attention failed its boot self-test on this device (…)` | the self-test above |

## Video input

Qwen3.8-27B and MiMo-V2.6-Distill-Qwen-9B read video, and the Qwen3.5 MoE
models (Ornith-1.5-35B-A3B, Qwen3.6-35B-A3B) take it through the same
registration (not yet exercised on them): the Qwen3.5
architecture's processor takes it (`Qwen3VLVideoProcessor`, the checkpoint's
`video_preprocessor_config.json`), and the same vision tower reads the
frames. Video needs [image input](#image-input) to be on, the torch runtime,
and PyAV, the optional `drinkme[video]` extra: after the lane is installed,
`uv pip install 'av>=19.0.2'` in the server's environment (PyAV, the extra's
one package, FFmpeg included in its wheels; PyPI has yanked 18.1.0, 19.0.0
and 19.0.1). Without it every video part is refused,
naming the extra. A model's `/v1/models` entry says whether this server
reads video for it (`capabilities.video`) and, when it does, what it accepts
(`capabilities.videoInput`).

Chat Completions only, as vLLM's `video_url` part; the Responses and
Messages APIs define no video part:

```json
{"role": "user", "content": [
  {"type": "text", "text": "At what second does the counter first show 7?"},
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAIGZ0eXBpc29t…"}}]}
```

A video takes the [sources](#sources) an image does, under the same
switches: a base64 data URL, an http(s) URL unless `--no-image-urls`, and a
`file://` path under `--media-path`. An http(s) download has a 30 s deadline
and is aborted past 64 MiB. MP4, MOV, WebM and MKV are read; the magic bytes
decide the container (the declared media type only has to name one:
`video/mp4`, `video/quicktime`, `video/webm`, `video/x-matroska`), and any
codec PyAV's FFmpeg decodes is accepted (H.264, MPEG-4 Part 2 and VP9 are
tested). The audio track is not read, and a clip's rotation metadata is not
applied, as transformers' PyAV reader does not apply it. A video in a system
turn is refused.

### Frames, timestamps and tokens

The processor reads 2 frames per second of the clip, by its own frame
rate: `int(frames / fps × 2)` frames, at least 4 and at most 768, at evenly
spaced indices, the first frame and the last always among them. Every frame
is resized to one size under a budget for the whole clip, 25,165,824 pixels
on Qwen3.8-27B, and frames are read in pairs: one video token covers 32×32
pixels over 2 frames, so a clip takes at most 12,288 video tokens. In the
prompt, each pair is `<t seconds>`, `<|vision_start|>`, its tokens and
`<|vision_end|>`, with t the pair's time to a tenth of a second; the
timestamp text takes 6 to 8 tokens. M-RoPE positions each pair as a
one-frame image. This is the layout of the Qwen3-VL release processor and of
vLLM; transformers 5.15.1 keeps an extra `<|vision_start|>`/`<|vision_end|>`
pair around the whole video.

A pair's time is the mean of its two frames' presentation times, measured
from the clip's first frame. For a constant-frame-rate clip that is the
frame index over the frame rate, transformers' own value; a variable-rate
clip (a phone's screen recording) gets the times its frames were shown. A
clip whose container names no frame rate is refused rather than given
transformers' 24 fps fallback, under which every timestamp would be wrong.

| Clip (Qwen3.8-27B) | Frames read | Frame size | Video tokens | Prompt tokens with timestamps |
|---|---|---|---|---|
| 5 s, 640x360 | 10 | 640x352 | 1,100 | 1,140 |
| 10 s, 1280x720 | 20 | 1280x704 | 8,800 | 8,880 |
| 10 s, 1920x1080 | 20 | 1472x832 | 11,960 | 12,040 |
| 60 s, 1920x1080 | 120 | 608x320 | 11,400 | 11,930 |
| 384 s, 1920x1080 | 768 | 224x128 | 10,752 | 14,482 |

Past about 10 s at 1080p the budget binds, so a longer clip costs about the
same tokens at a lower resolution per frame. `/tokenize` and the
[context check](#context-check-and-max_tokens-clamp) count every timestamp,
marker and video token, so a clip that does not fit the window is refused
before a token generates. A prepared video stays in host memory until the
tower has read it: up to 302 MB of float32 at the budget. Frames are resized
as they are decoded, so a long or large source never holds its frames at
full size. The tower runs once per video, and the [prefix
cache](#prefix-caching-with-images) keys a video on its pixel content, as it
keys an image.

### Video limits

| Limit | Value | Refusal `code` |
|---|---|---|
| Videos per request | 4, counted before anything is decoded | `too_many_videos` |
| Encoded size, per video | 64 MiB once decoded, downloaded or read; a data URL also counts against the 128 MiB body cap | `video_too_large` |
| Length | the processor's 768 frames at 2 frames per second: 384 s. A longer clip would be read at fewer frames per second, so it is refused | `video_too_long` |
| Frames | at least 2 (one pair); send one frame as an image | `video_too_short` |
| Source pixels, per frame | 50,000,000, read from the container before decoding | `video_too_many_pixels` |
| Aspect ratio | a long side over 200 times the short | `video_aspect_ratio` |

The other codes mirror the image ones: `video_url_fetch_off`,
`video_file_off`, `video_file_path`, `video_fetch_unreachable`,
`video_fetch_timeout`, `video_fetch_status`, `video_url`, `video_data_url`,
`video_media_type`, `video_base64`, `video_format`, `video_decode` (no video
stream, no frame rate, or a decoder failure) and `video_decoder_missing`
(`serving/video.py`'s `VideoError` lists each). Text that spells
`<|video_pad|>` is refused as `image_injection`, as for every modality
marker. Decoding runs FFmpeg over the bytes a client sent, outside the
generation lock; on a server other machines can reach, the same
`--no-image-urls` posture applies, and FFmpeg's decoders are a larger
surface than Pillow's.

### When video is refused

A model with video input logs it at boot:

```
[drinkme] video input: qwen3_5, 2 fps from the clip's own frame rate, at most 768 frames (384 s), 25,165,824 pixels per clip
```

Otherwise the boot line is `video input: off — <reason>`, and every video
part is refused with it:

| Reason | Meaning |
|---|---|
| the image input's reason | no image input at all ([above](#when-images-are-refused)); `DRINKME_VISION=0` turns video off with it |
| `this server has no video input for <model_type>` | drinkme preprocesses video for Qwen3.5 only |
| `the checkpoint carries no video processor config` | no `video_preprocessor_config.json` |
| `PyAV is not installed; install PyAV, the drinkme[video] extra …` | the extra above |
| `the checkpoint's config names no video_token_id, …` | nothing to expand a video into |

Each request with a video logs the tower's work beside the images. A video
counts once, however many frame groups it has:

```
[drinkme.engine] images [slot 0]: 0 in the prompt (0 image tokens), videos: 1 (10 frame groups, 11960 video tokens); the tower ran 1x, 0 inside the reused prefix; tower cache: 0 hits, 1 miss (116.8 MiB of 512.0 MiB held)
```

A second question after the same video, in a request of its own, restores
the context checkpoint at the video's end and logs `the tower ran 0x, 1
inside the reused prefix`. The same video under another system prompt logs
`the tower ran 0x, 0 inside the reused prefix; tower cache: 1 hit, 0 misses`
([prefix caching with images](#prefix-caching-with-images),
[the tower output cache](#the-tower-output-cache)).

## SDPA backend on ROCm

If the boot log prints `No efficient attention backend — long prompts will
OOM` on an AMD GPU, set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before
starting the server; [ROCm](rocm.md#attention-setup) explains why, the
systemd drop-in, and the limits.

## Chunked prefill

On a desktop APU, the display compositor and drinkme share one GPU. The
amdgpu driver resets the graphics ring when a graphics job waits longer than
its `lockup_timeout` (2 seconds by default), and the reset ends the desktop
session along with every open application. A single GPU kernel that runs for
seconds can trigger it.

In a single forward pass, the longest kernel grows with the prompt. Measured on gfx1151 at Qwen3.8-27B shapes,
the causal attention kernel takes about 1.4e-6 ms × T² for T prompt tokens:
0.38 s at 16,384 tokens and, by that fit, about 24 s at 131,072. The largest
matrix multiply grows linearly and takes 0.1 s at 16,384 tokens.

drinkme prefills the uncached part of a prompt in chunks of
`DRINKME_PREFILL_CHUNK` tokens (default 4096). Each chunk extends the cache
the way a prefix-cache hit does; only the last chunk computes logits. This
applies to serial decoding, n-gram and MTP speculation (the MTP head is
seeded chunk by chunk), and prompts that extend a prefix-cache slot. An
image's tokens are chunked like text on Qwen3.5 and Muse-Glimmer; gemma-4
keeps each image in one forward ([image input](#prefix-caching-with-images)).

Attention over a long cached prefix is split further, into segments of
cached keys ([segmented attention](serve-kernels.md#segmented-attention-over-a-long-cache)).
With the defaults, the longest prefill kernel measured at 27B shapes is about
58 ms at every cached length up to 262,144 tokens.

The boot log states the setting:

```
[drinkme] prefill: chunks of 4096 tokens; attention over a long cache split above 8,388,608 query-key pairs into 33,554,432-pair dispatches (DRINKME_PREFILL_CHUNK=0 for one forward)
```

`DRINKME_PREFILL_CHUNK=0` restores the single-pass prefill for comparison,
including its attention path. Chunked prefill adds in a different order than
a single pass, so a greedy transcript can differ at a near-tie, as a
prefix-cache hit can differ from a cold prefill; weights are unchanged. On the
Qwen3-8B pack, prefill throughput at 4096 tokens is unchanged at the default
and 3.5% lower with 2048-token chunks. Smaller chunks cost more because every
pass decodes each compressed weight once.

Decoding is not chunked. A single-token step and an MTP verification pass
each attend over the whole cache in one kernel; at 262,144 cached tokens and
27B shapes those kernels measured about 104 ms and 78 ms.

## Suffix cache reuse

`drinkme serve --suffix-cache` (or `DRINKME_SUFFIX_CACHE=1`) is off by
default. It is a speed/agreement trade-off for conversations whose history
gets edited in the middle: it can make the first token come much sooner, and
the reply can differ from what a full re-prefill of the same prompt gives.
Turn it on for an agent that edits its own context; leave it off where every
reply must be the one the prompt gives on its own.

### What it does

When a prompt parts from a [prefix slot](serve-prefix-slots.md), plain prefix
reuse keeps the shared prefix and prefills everything after it again, even
when most of it is the same text the slot already holds, moved by the edit.
The suffix cache finds the stretches of the slot that survive after the edit
and reuses their keys and values at their new positions, so only the edit
and the new turn are prefilled. It follows Shao et al., "Context Language
Models" (arXiv 2609.37725, section 4.3 and Appendix B), written from the
paper; the authors' code was not consulted.

### When it helps

It pays when an edit lands early in a long context and most of what follows
survives:

- an agent harness truncates, prunes or replaces an old tool result;
- a memory block in the system prompt is rewritten, or a rule is added to it;
- a client that names its conversation (below) corrects its first message or
  compacts early turns into a summary;
- `preserve_thinking: false` drops every earlier turn's reasoning at a new
  user message.

It does not help, and is not used, when prefix reuse already serves the
prompt: an extended conversation, a regenerated reply, an edited last
message. A client that drops `reasoning_content` from the history saves only
the last answer's tens of tokens per turn, which usually does not pay for
the extra forward (see [when it is used](#when-it-is-used)).

### What it costs in fidelity

A moved token's keys and values were computed under the old context and
still encode it. A full re-prefill of the edited prompt would compute them
again, so the logits differ and a greedy reply can change. The move itself
is exact to rounding: each key is rotated from its old position to its new
one with the model's own rotary angles (on Qwen3.5's M-RoPE, per token and
per row, so images and the text after a resized image move correctly). The
paper's models were trained to read such stale states; the stock models
drinkme serves were not, and on a hybrid that matters
([hybrid models](#hybrid-models)).

What changes is what the moved states remember of the old context. The new
tokens and the new question are prefilled fresh, and they attend to the
edit itself, so a question about the edited text sees the new text. What is
stale is how the surviving text was read: a tool result after a truncated
one still carries the truncated one in its states. On the gate below,
answers stayed right as often as on a full re-prefill and the wording often
changed. Judge the mode by whether answers stay right and how much sooner
they come, not by identical text;
bit-for-bit reconstruction is the pack's claim, not serving's
([numerical behavior](method.md#numerical-behavior)).

A slot served this way keeps its reused states for every later request that
continues it. It is never written to the disk tier, so neither a server
without the flag nor this one after a restart restores it, and a request
that parts from the slot before the edit refills it by prefill.

### Hybrid models

On a hybrid such as Qwen3.8 (gated-DeltaNet layers with a few full-attention
layers), the linear-attention layers keep a fixed-size recurrent state, not
per-token entries, so there is nothing in them to move. They are not
refused: the slot's recurrent and conv states, as they stand at its end, are
the state before the edit, and the request continues from them. Refusing
them would mean recomputing them from the edit on, which needs every
layer's hidden states over the whole suffix: a full prefill of it, which
saves nothing.

What the edit's new tokens do to that state is `DRINKME_SUFFIX_CACHE_LINEAR`:

- `carry`, the default: the new tokens are written into the recurrent state
  after the old sequence, each edit widened by 32 tokens of its context on
  both sides, so the state takes in the edited line ("MAX_RETRIES = 3"), not
  a bare value. The conv state, which holds only the last few tokens, is put
  back to the slot's end, where the new turn follows in the prompt.
- `snapshot`, the paper's rule: the new tokens' writes are discarded, so the
  edit reaches only the full-attention layers (16 of the 27B's 64). The
  paper's models were trained for this. On drinkme's stock models a question
  about a value the edit replaced got the old value (below), because the 48
  linear layers' state still held it.

Either way the slot's last tokens must survive in the prompt, because the
state ends there: a regenerated reply or an edited last message is never
served this way, since the old reply would be in the state.

### Which slot it uses

Only a slot holding the same conversation. On a hybrid this is correctness:
the request continues from the slot's DeltaNet state, which holds that
slot's whole history, so another conversation's slot would answer from that
conversation.

- A request that names its conversation uses only a slot written under the
  same name: OpenAI's `prompt_cache_key` on `/v1/chat/completions` and
  `/v1/responses`, or the Anthropic `metadata.user_id` on `/v1/messages`.
  Use one name per conversation: a name shared by a user's parallel
  conversations lets them serve each other.
- A request without one uses only a slot written without one whose first
  user message is the same message (its content and its images). The system
  prompt may differ, so a memory block edit is served without a name; an
  edit to the first user message needs one. Two conversations that open with
  the same message word for word are not told apart this way.

A slot restored from the disk tier is not used until its conversation's next
request has written it: the slot store keeps neither the name nor the first
message. Plain prefix reuse ignores all of this, since an exact prefix is
the same states whichever conversation computed it.

### When it is used

Each new stretch between moved ones is a prefill forward of its own, and a
forward costs a pass over the weights whatever its length. So a plan is
priced in prompt tokens: what it prefills, plus a price per forward, against
the same price for plain prefix reuse. It is used when it saves at least 16
tokens' worth and a tenth of the plain path's cost; a short stretch that
would only split a prefill in two is prefilled instead. The price is 256
tokens a forward, from a Strix Halo (gfx1151): a forward of more than 8
tokens took 0.75–0.95 s on Qwen3.8-27B, where a prefilled token costs 2.1–2.9
ms, and about 0.3 s on Qwen3.5-9B at 1.2 ms a token.
`DRINKME_SUFFIX_CACHE_PASS_TOKENS` sets it for other hardware, and 0 prices
forwards at nothing. Up to six
stretches of 16 tokens or more are moved, the paper's K. A plan that keeps
less than half of its slot asks the disk tier first, and an exact slot
there that serves as much wins.

It runs on the torch runtime for the dense Qwen3 and Qwen2 families,
Qwen3.5 and the Qwen3.5 MoE (`suffix_cache.FAMILIES`), on caches of
full-attention and gated-DeltaNet layers. It is refused, with the reason on
the boot line, for gemma-4 and Muse-Glimmer (their sliding-window rings),
the `qwen3_moe` models (Qwen3-30B-A3B-Instruct-2507, Marco-Nano-Instruct),
Nemotron 3.5, the Qwen4 preview, other families, rotary scalings whose frequencies depend on the
sequence length, `--prefix-slots 0`, and the mlx runtime. On a hybrid the
linear-attention snapshot is one context checkpoint's worth of memory
(147.75 MiB on Qwen3.8-27B), charged once in the load-time fit check.

### Measured

[`bench/suffix_cache_gate.py`](../bench/suffix_cache_gate.py) on a Strix
Halo (gfx1151) on 2026-10-16. The gate runs eleven synthetic mid-context
edits: an agent's early tool result truncated or replaced, a memory block
rewritten, a rule added to the system prompt, and the first message
corrected or early turns compacted under a conversation key. Each scenario
is a warm request and then the edited one, with thinking off and temperature
0. Each edited request is sent to a server without the flag and to one with
it. The edited prompts were 967–4,917 tokens long. Plain prefix reuse
re-prefilled all of each prompt: no context checkpoint lies below the edits.
Context 32,768, two prefix slots, MTP on.

| | Qwen3.8-27B | Qwen3.5-9B |
|---|---|---|
| time to first token, full re-prefill | 4.2–15.3 s | 1.4–6.8 s |
| time to first token, suffix cache | 2.7–3.0 s | 0.7–0.9 s |
| speed-up, geometric mean | 3.0× (72.7 s saved over 11) | 4.1× (31.8 s saved) |
| right answers: full re-prefill / carry / snapshot | 10 / 10 / 5 of 11 | 10 / 10 / 5 of 11 |
| carry agreeing with the full re-prefill, right or wrong | 11 of 11 | 11 of 11 |
| carry's reply word for word the same | 8 of 11 | 7 of 11 |

With carry, every answer the full re-prefill got right stayed right. The
answer all three got wrong was a rule added to the system prompt ("always
reply in French"), which the model ignored even on a full re-prefill. The
paper's snapshot rule was right on the questions about text the edit left
alone. It was wrong on five of the six questions asking for a value the edit
replaced: a constant in a re-read file, an owner in a replaced config, a
language in a memory block, and a port and a version corrected in the first
message. It answered with the old value, or with a third one ("15" for a
version changed from 16 to 17). On the 27B, carry's wider edit costs about
0.2–0.7 s of the time it saves.

Not measured: thinking on, contexts past 5,000 tokens, real client traffic,
models other than these two, and hardware other than this one.

### What it logs

The boot line says it is on, what it does and its trade-off:

```
[drinkme] suffix cache: on (--suffix-cache). A prompt that parts from a slot holding the same conversation reuses up to 6 surviving spans of 16+ tokens at their new positions instead of prefilling them, when that saves time at 256 tokens a forward (DRINKME_SUFFIX_CACHE_PASS_TOKENS). The trade-off: their keys and values were computed under the old context (the keys re-rotated to the new positions), and the linear-attention state is the slot's own from before the edit, so outputs can differ from a full recompute of the prompt. The linear-attention layers continue from the slot's state, with the edit's new tokens written in (DRINKME_SUFFIX_CACHE_LINEAR); the snapshot it takes is 154,927,104 B (147.8 MiB), charged once.
```

Every request logs one line, what it reused or why it did not:

```
[drinkme.engine] suffix cache [slot 1]: reused 2684 surviving tokens in 1 span, prefilled 141 in 2 forwards (common prefix 2087 of 4912, kept in place; prefix reuse alone would have reused 0; linear-attention state carried from the slot's end with the new tokens written in; moved in 2 ms, 65 middle tokens prefilled in 945 ms)
[drinkme.engine] suffix cache [slot 0]: not used — slot 0: the slot holds another conversation (its first user message differs)
[drinkme.engine] suffix cache: not used — not worth it: 555 tokens to prefill in 2 forwards, against prefix reuse's 534 in 1, at 256 tokens a forward
```

The first two are from the 27B gate. The third is a client that drops the
reasoning from its history, worked out offline by
[`bench/suffix_cache_probe.py`](../bench/suffix_cache_probe.py) from the real
tokenizer and template.

`usage.prompt_tokens_details.cached_tokens` counts the moved tokens with the
prefix, `drinkme_prefix_slot_events_total{event="suffix"}` counts the
requests served this way, and `/health` carries `prefix_cache.suffix_cache:
true`. Benchmark records are taken on the default configuration, so
`drinkme bench` builds its engine with it off and `bench/serve_drive.py`
refuses a server that reports it. The rules in detail are in
[prefix slots](serve-prefix-slots.md#suffix-cache-reuse), and the code's own
account in [`serving/suffix_cache.py`](../src/drinkme/serving/suffix_cache.py).

## `GET /health`

```sh
curl http://127.0.0.1:3215/health
```

Always available, requires no bearer token, and answers even mid-generation
and while asleep ([sleep/wake](serve-sleep.md)). Besides `ok`, `model`, and
`device`, it carries `prefix_cache: {"slots": N}`: `N` is the resident slot
count when the prefix cache is on (the default), 0 when `--prefix-slots 0`
turned it off, and `null` for an engine with no
concept of one. With `--suffix-cache` on it also carries
`"suffix_cache": true` ([suffix cache reuse](#suffix-cache-reuse)),
and the key is absent otherwise. [Bench and publish](bench.md) uses this field to tell a
served number taken against the shipped default from one that switched the
cache off, or turned the suffix cache on. See [prefix cache](serve-prefix-slots.md) for sizing.

## `GET /v1/models`

```sh
curl http://127.0.0.1:3215/v1/models
```

This route does not acquire the generation lock and requires the same
authentication as generation routes (`--auth`). It returns one entry per
served model ID, with OpenAI's four fields at the top level and additional
metadata under `drinkme`. Example response from Qwen3-1.7B on CPU with
`--ctx 4096`:

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen/Qwen3-1.7B",
      "object": "model",
      "created": 1789891263,
      "owned_by": "drinkme",
      "drinkme": {
        "arm": "compressed",
        "runtime": "torch",
        "hfRepo": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "compressionProfile": "sip",
        "bitsPerWeight": 11.263,
        "meanTensorBitsPerWeight": 11.273,
        "sourceDtype": "bf16",
        "contextWindow": 4096,
        "device": "cpu",
        "capabilities": {
          "thinking": "closed",
          "toolFormat": "json",
          "thinkingSwitch": "chat_template_kwargs.enable_thinking",
          "vision": false,
          "video": false
        },
        "sampling": {
          "profile": null,
          "defaults": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0
          }
        }
      }
    }
  ]
}
```

| `drinkme.` | meaning |
|---|---|
| `arm` | `compressed` (a pack), or `stock` under `--stock`, on either runtime |
| `runtime` | `torch` or `mlx` ([Metal](metal.md)); the MLX entry also carries `computePath` |
| `hfRepo`, `revision` | the pack's coordinates (`meta.json`) |
| `compressionProfile` | the pack's `sip` / `gulp` (`meta.json`'s `profile`); `null` on the stock arm |
| `bitsPerWeight`, `meanTensorBitsPerWeight` | the pack's bits per weight as numbers, by the [lexicon](../lexicons/README.md)'s names: weight-weighted (`meta.json`'s `weightedBpw`) and the unweighted mean over tensors (`meta.json`'s `meanBpw`); `null` on the stock arm |
| `sourceDtype` | the released precision the pack serves exactly |
| `contextWindow` | allocated context window; use it to configure client compaction |
| `device` | where the weights sit; the same string as `/health`'s |
| `capabilities` | `thinking`: `open` when the default prompt already ends inside a think block, `closed` when the template reacts to `enable_thinking` but the default prompt does not open a think block (the model may still think; `closed` does not mean off), `always` when the model reasons in every reply and no request field turns it off (Muse-Glimmer-30B's `to=self` messages, returned as reasoning), `none` when the template has no thinking switch; `toolFormat` ([tool formats](serve-tool-formats.md)); `thinkingSwitch` — the request field that flips `thinking` off, or `null` when `thinking` is `always` or `none` and there is nothing to flip; `vision` — whether this server reads images for the model; and, when it does, `imageInput`: `maxPixels` (the [pixel cap](#the-pixel-cap)), `formats` and `sources` (`data`, plus `url` and `file` when [enabled](#sources)); `video` — whether it reads video; and, when it does, `videoInput`: `fps`, `maxFrames`, `maxSeconds`, `maxPixels` (the budget over a clip's frames), `maxBytes`, `formats` and `sources` ([video input](#video-input)) |
| `sampling.defaults` | effective sampling defaults for a request with no overrides ([models](models.md)) |
| `sampling.profile` | `null` here; a `--profile NAME` adds an `<id>:NAME` entry whose `sampling.profile` is `NAME` and whose `defaults` carry the overlay |

The `drinkme` object is camelCase throughout, like the record
[lexicon](../lexicons/README.md). The vLLM-shaped routes (`/health`,
`/tokenizer_info`, `/sleep`, `/wake_up`) keep vLLM's snake_case, with units
as suffixes (`uptime_s`, `parked_bytes`). `/tokenizer_info` repeats the
capabilities as `thinking`, `tool_format`, `thinking_switch`, `vision` and `video`.

Aliases are the menu name when `--model` names a menu entry (`Qwen3-8B`
beside `Qwen/Qwen3-8B`) and any `--served-model-name` or
`DRINKME_SERVED_MODEL_NAMES` names. An alias lists its own entry with the same
`drinkme` object. Compression and generation profiles use separate fields; the
latter is reported as `sampling.profile`.

## `GET /metrics`

`/metrics` is always available and returns Prometheus text. Like `/health`, it
requires no bearer token and remains reachable during generation.

```sh
curl http://127.0.0.1:3215/metrics
```

| drinkme | shape | vLLM analog |
|---|---|---|
| `drinkme_requests_total{route,status}` | counter | `vllm:request_success_total` |
| `drinkme_inflight_requests` | gauge | `vllm:num_requests_running` |
| `drinkme_ttft_seconds` | histogram | `vllm:time_to_first_token_seconds` |
| `drinkme_inter_token_seconds` | histogram | `vllm:time_per_output_token_seconds` |
| `drinkme_generated_tokens_total` | counter | `vllm:generation_tokens_total` |
| `drinkme_spec_proposed_tokens_total` | counter | `vllm:spec_decode_num_draft_tokens_total` |
| `drinkme_spec_accepted_tokens_total` | counter | `vllm:spec_decode_num_accepted_tokens_total` |
| `drinkme_mtp_bail_trips_total` | counter | drinkme-specific (the adaptive bail handing a request to serial decode, [serve-speculation.md](serve-speculation.md#adaptive-bail-and-re-arm)) |
| `drinkme_mtp_rearms_total` | counter | drinkme-specific (speculation resuming after a bail) |
| `drinkme_prefix_slot_events_total{event=hit\|restore\|suffix\|miss\|evict}` | counter | drinkme-specific (N whole-cache slots, not vLLM's block allocator) |
| `drinkme_prefix_slot_occupancy` | gauge | drinkme-specific |
| `drinkme_aborted_streams_total` | counter | drinkme-specific |
| `drinkme_4xx_total{status,reason}` | counter | drinkme-specific |


A prefix-slot `hit` extends a resident conversation, `restore` serves a prompt
that parts from one up to their shared prefix
([context checkpoints](serve-prefix-slots.md#context-checkpoints)), `suffix`
serves one by suffix cache reuse, only with `--suffix-cache`
([suffix cache reuse](#suffix-cache-reuse)), `miss`
fills an empty slot, and `evict` replaces another conversation. TTFT measures time to the
first reasoning or content delta, matching the definition used by
`bench/serve_timing_ab.py`.

[`serving/metrics.py`](../src/drinkme/serving/metrics.py) updates counters under
a small lock and formats text only when scraped. The route does not acquire
the generation lock.

## Advertised context

`--advertised-ctx N` scales Anthropic input-token counts so clients using those
counts for compaction can act before the real context window is full.
It does not change the engine's allocated window.

```sh
drinkme serve --model Qwen3-8B --ctx 32768 --advertised-ctx 8192
```

When `N` is below the real context, `/v1/messages` usage `input_tokens` and
`/v1/messages/count_tokens` are multiplied by `real_ctx / N` and rounded to
the nearest token. The example reports four times the actual input count.
Non-streaming and streaming usage use the same multiplier.

The following remain unscaled:

- OpenAI Chat Completions and Responses usage.
- Anthropic cache-read, cache-creation, and output-token counts.
- `/v1/models`' `drinkme.contextWindow`, engine accounting, metrics, and benchmark counts.

The default is unset. A value at or above the real window also leaves counts
unchanged. `DRINKME_ADVERTISED_CTX` is the environment equivalent; the flag
wins. Boot logs report any scaling and its multiplier.

## Context check and `max_tokens` clamp

Every API checks prompt length against the engine's real window before running
inference. Engines that publish no window skip this check.

| Condition | Result |
|---|---|
| Prompt fills or exceeds the window | HTTP 400, `context_length_exceeded` |
| Prompt fits, requested output exceeds remaining room | Clamp `max_tokens` and generate |
| Prompt and output budget fit | Generate with the requested budget |

A clamped generation uses the normal length stop (`finish_reason: "length"`
or `stop_reason: "max_tokens"`) and reports actual usage, subject to the
Anthropic input scaling above. The server logs the original and clamped budgets.

Set `DRINKME_MAX_TOKENS_CLAMP=0` before starting the server to get HTTP 400
for output-budget overshoot.

## Rope scaling

YaRN is opt-in. Increasing `--ctx` alone does not extend the native window.

```sh
drinkme serve --model Qwen3-8B --rope-scaling yarn:4:32768 --ctx 131072
```

Syntax: `yarn:<factor>[:<original>]`, with positive values. `original` is the
pre-extension window; if omitted, the model's `max_position_embeddings` is used.
For Qwen3-8B, the documented recipe uses 32768 even though its config reports
40960. A factor of four with that original window gives 131072 tokens.
`off` disables scaling. The flag overrides `DRINKME_ROPE_SCALING`.

Transformers applies scaling to rotary embeddings before the context clamp.
It does not alter the pack. The server logs the old and new window. Static
YaRN can affect short-input quality; enable it when the longer window is needed.
The mlx runtime refuses `--rope-scaling` (and `DRINKME_ROPE_SCALING`) as a
usage error, before the pack step.
