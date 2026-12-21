# Prefix cache

The torch runtime keeps whole conversation caches in accelerator memory and
persists evicted slots to disk. Set `--prefix-slots N` or
`DRINKME_PREFIX_SLOTS=N` (default 1; the flag wins); `0` turns the prefix
cache off, so every request builds its own cache. An explicit slot count
above 1 that exceeds the memory budget is refused at load; the default single
slot only warns. The mlx runtime keeps its slots in memory by the same rules, context
checkpoints included, with no disk tier ([Metal](metal.md#prefix-cache)).

When a prompt extends a cached conversation, the engine reuses its state and
prefills the new suffix. When a prompt shares a prefix with a slot and then
parts from it, which is what a re-rendered history does, the engine reuses the
slot up to that prefix through [context checkpoints](#context-checkpoints). It
first checks resident slots, then disk. Eviction writes the old slot;
`SIGTERM` persists live slots for restart.
`usage.prompt_tokens_details.cached_tokens` reports reuse. An opt-in mode,
off by default, also reuses what survives after the point a prompt parts
([suffix cache reuse](#suffix-cache-reuse)).

## Identity and reuse

Persisted slots bind to the pack's manifest digest, checkpoint identity,
Transformers version, and slot format. Mismatches are skipped with a log
message. Re-packing a model changes its key and starts its slot store cold.
See [pack identity](pack-format.md).

## Context checkpoints

A chat template re-renders history differently from what the model wrote.
gemma-4 drops the empty `<|channel>thought\n<channel|>` its thinking-off
generation prompt ends in, Qwen3.5 trims a reply's trailing newline, and
Muse-Glimmer's reply channels come back as another channel. The next prompt
then shares a prefix with the slot and parts from it, a few tokens before or
after the previous prompt's end.

Full-attention KV rewinds to that point by length. Three kinds of state
cannot rewind: a sliding-window layer's ring (gemma-4, Muse-Glimmer), which
shifts rows out once the window is full, and a gated-DeltaNet layer's
recurrent and conv states (Qwen3.5), which have no sequence dimension. A
Mamba2 mixer's conv and SSM states (Nemotron 3.5) are of the same kind, and
the Qwen4 preview adds its PLE convolution states and QSA indexer keys. A
context checkpoint is a snapshot of only those, taken during a prefill
([`serving/ctx_checkpoints.py`](../src/drinkme/serving/ctx_checkpoints.py)).
drinkme follows llama.cpp's `--ctx-checkpoints`; the module's docstring
compares the two rule by rule.

- **Where:** at the start of the request's last user message, at
  `n_prompt - 4 - 512` and `n_prompt - 4` (llama.cpp's two near the end), and
  at `n_prompt` (drinkme's addition, where a history that keeps the whole
  generation prompt parts). The prefill is split at each one, so a checkpoint
  costs up to three extra forwards of a few tokens. A prompt that fits inside
  every sliding window, on a model with no recurrent layer (gemma-4 up to
  1,024 tokens, Muse-Glimmer up to 2,048), is not split: its rings still hold
  every earlier position after the prefill, and the checkpoints are copied
  out of them.
- **Media ends:** a prompt with images or videos also takes one at the end of
  each media item, past its closing marker (`<|vision_end|>` on Qwen3.5), for
  the last two items in the prompt (`DRINKME_MEDIA_CHECKPOINTS`, default 2,
  `0` takes none). A new question after the same image or video parts from
  the slot there, and no other checkpoint is near it: on Qwen3.8-27B a
  follow-up about a 2,782-token clip restored to 2,062, mid-video, and the
  tower ran again. With the checkpoint at the video's end it reuses
  everything through it and the tower does not run. These are not dropped
  for being close to another checkpoint; a slot keeps at most
  `DRINKME_MEDIA_CHECKPOINTS` of them, and a new one replaces the lowest.
- **How many:** up to `--ctx-checkpoints N` per slot (`DRINKME_CTX_CHECKPOINTS`,
  default 32, the flag wins). Other requests' checkpoints closer than 8,192
  tokens to the previous one are dropped, so a slot holds at most five at the
  default context of 8,192, or seven with the two media ends on an engine that
  reads images.
- **Restore:** the newest checkpoint at or below the shared prefix, leaving at
  least one prompt token to compute. A cache of full attention only, or one
  whose rings have not wrapped yet, rewinds by length instead.
- **Slot choice:** llama.cpp's rules. A slot the prompt parts from is used when
  it serves more than a tenth of the prompt; a slot that would keep less than
  half of itself is saved to disk first, and the disk tier is asked for a
  better match. drinkme does not take such a slot while an untouched slot is
  free.
- **Images:** no checkpoint lands inside an image run that a prefill span may
  not cut (gemma-4's bidirectional runs, and causal runs that fit the prefill
  chunk); it moves to the run's start. Images and videos inside the reused
  prefix skip the tower. One outside it that the tower has read before, in
  any conversation, is copied back from the tower output cache instead
  ([`serving/tower_cache.py`](../src/drinkme/serving/tower_cache.py);
  `--tower-cache-gib`, default 0.5 GiB of host RAM, `0` off).
- **Disk and sleep:** a slot's checkpoints are written with it
  (`checkpoints.safetensors` beside `cache.safetensors`) and come back with it,
  including after a sleep. A stored slot the prompt parts from is served up to
  what its checkpoints reach.
- **Off:** `--ctx-checkpoints 0` restores the extends-only rule: a prompt that
  parts from a slot prefills in full.

A checkpoint lives in accelerator memory beside its slot, and the engine's
load-time memory check and the no-model picker charge the most a slot can
hold. One checkpoint of each menu model, measured on the CPU from its real
shapes by `bench/ctx_checkpoint_sizes.py` (sliding rings and conv states in
bf16, recurrent states in float32):

| Model | State a rewind cannot reach | One checkpoint | Most per slot at ctx 8,192 (5) | at 32,768 (8) |
|---|---|---|---|---|
| gemma-4-31B-it | 50 sliding layers, window 1,024 | 800.0 MiB | 3.91 GiB | 6.25 GiB |
| Qwen3.8-27B | 48 DeltaNet layers | 147.75 MiB | 0.72 GiB | 1.15 GiB |
| Muse-Glimmer-30B | 39 sliding layers, window 2,048 | 78.0 MiB | 0.38 GiB | 0.61 GiB |
| MiMo-V2.6-Distill-Qwen-9B | 24 DeltaNet layers | 49.5 MiB | 0.24 GiB | 0.39 GiB |
| Qwen3 dense, Qwen2.5-72B | none | none taken | 0 | 0 |

`drinkme_prefix_slot_events_total{event="restore"}` counts requests served this
way, and the log names the point and the checkpoint.

## Suffix cache reuse

`--suffix-cache` (or `DRINKME_SUFFIX_CACHE=1`), off by default, also reuses
what survives after the point a prompt parts from a slot.
[Serving operations](serve.md#suffix-cache-reuse) says what it is for, what
it costs in fidelity and what it logs; these are its rules in detail
([`serving/suffix_cache.py`](../src/drinkme/serving/suffix_cache.py) has the
derivations):

- **Whose slot:** only a slot holding the same conversation. A request
  naming its conversation (`prompt_cache_key`, the Anthropic
  `metadata.user_id`) uses only a slot written under that name; a request
  without one only a slot written without one whose first user message is
  the same (content and images). A slot restored from disk is not used until
  its conversation's next request has written it.
- **Spans:** runs of at least 16 tokens that appear in both the slot and the
  prompt after their common prefix, in the same order, found longest first
  (Ratcliff/Obershelp), cut back so they neither start nor end inside an
  image. At most six are moved, the paper's K; the rest are prefilled. The
  prompt's last token is always prefilled. A window the slot holds more than
  32 times never starts a match, and the search has a step budget, so
  repetitive content cannot stall the generation lock.
- **The anchor (hybrid models):** the slot's last tokens must survive, in a
  span that ends within 4 tokens of the slot's end (8 tokens at least),
  because the DeltaNet state after the edit is the slot's own. So a
  regenerated reply, or an edited last user message, is not served this
  way: the old reply would be in that state.
- **When:** priced in prompt tokens, each prefill forward (each new stretch
  between spans, the tail, each prefill chunk) at
  `DRINKME_SUFFIX_CACHE_PASS_TOKENS` (default 256), against plain prefix
  reuse priced the same way. Used when it saves at least 16 tokens' worth
  and a tenth of the plain path's cost; a span cheaper to prefill than the
  forward it adds is dropped first; a plan moving nothing is refused. A plan
  keeping less than half of its slot asks the cold tier first (which saves
  the slot when it is exact), and an exact slot there serving as much wins.
- **Positions:** each moved key is rotated from its old position to its new
  one with the model's own rotary angles. On Qwen3.5's M-RoPE the three
  rows (time, height, width) are taken per token: a moved image's tokens
  shift on all three, and text after a replaced image of another size moves
  by its extent too. Values are copied.
- **Linear layers:** the slot's recurrent and conv states, as they stand at
  its end, are the state before the edit, and the request continues from
  them. `DRINKME_SUFFIX_CACHE_LINEAR=carry` (the default) keeps what the new
  tokens between spans write into the recurrent state, each such stretch
  widened by 32 tokens of its context on both sides (the span at the slot's
  end keeps at least 8), and puts the conv state back to the slot's end
  before what follows; `snapshot` (the paper's) discards those writes.
  [Hybrid models](serve.md#hybrid-models) has the measurement that chose
  carry.
- **Images:** an image or video inside a moved span keeps its keys, so the
  tower does not run for it. A slot restored from disk with images in it is
  not used, since its M-RoPE rows are not stored.
- **Memory:** one context checkpoint's worth of device memory for the
  linear-attention snapshot, taken while new tokens between spans run,
  charged once in the load-time fit check: 147.75 MiB on Qwen3.8-27B,
  49.5 MiB on MiMo-V2.6-Distill-Qwen-9B, nothing on a full-attention
  model. The no-model picker charges it only for a family it serves. The
  moves copy at most 1,024 rows of one layer at a time.
- **Models:** the torch runtime, on caches of full-attention and
  gated-DeltaNet layers in the dense Qwen3 and Qwen2 families, Qwen3.5 and
  the Qwen3.5 MoE. Refused with the reason on the boot line: gemma-4 and
  Muse-Glimmer (their sliding-window rings), the `qwen3_moe` models
  (Qwen3-30B-A3B-Instruct-2507, Marco-Nano-Instruct), Nemotron 3.5, the
  Qwen4 preview, other families, rotary scalings whose frequencies
  depend on the sequence length, `--prefix-slots 0`, and the MLX runtime.
- **The disk tier** never receives a slot holding reused states: not on
  eviction, not at `SIGTERM`, not at sleep. A request that reuses the slot
  only up to or below the first edit makes it exact again.

## Storage and sizing

| Variable | Default | Purpose |
|---|---|---|
| `DRINKME_SLOT_DIR` | `~/.cache/drinkme/slots` | Store path; `off` disables persistence |
| `DRINKME_SLOT_DISK_GIB` | `64` | LRU disk cap |
| `DRINKME_SLOT_RAM_GIB` | `0` | Optional unpinned host-memory tier between accelerator and disk |

A slot occupies its allocated width, even for a short conversation:
`fixed state + sliding-window rings + bytes per token × context allocation`.
A sliding-window layer holds `min(window, context)` rows at any context, so
its ring counts at that size. Qwen3.8-27B uses 147.75 MiB of DeltaNet state
(its recurrent state is float32) plus 64 KiB/token: 2.14 GiB at context
32768. The dense Qwen3-8B slot at that context uses 4.50 GiB. gemma-4-31B's
50 rings hold 800 MiB and its 10 full layers take 80 KiB/token: 1.41 GiB at
context 8192, 3.28 GiB at 32768. With an MTP head loaded, a slot also keeps
the head's KV between requests, cropped at the reuse point like the rest of
the slot: 4 KiB/token more on Qwen3.8-27B (2 × 4 KV heads × 256 × 2 bytes),
2.27 GiB at context 32768 in all. The disk tier does not store it, so the
head of a slot restored from disk starts at the reuse point. The boot log's
`prefix cache:` line prints the three terms the engine measured, and the
head's share of the per-token term. On unified memory, a host-memory tier
competes with model residency.

The allocation bounds memory only. Each decode step attends over the tokens
the slot holds, not over the allocation
([`serving/kvcache.py`](../src/drinkme/serving/kvcache.py)): a 204-token
request in a 4096-wide slot decodes at the speed of a 204-wide cache.

For systemd, allow time for persistence on shutdown. `TimeoutStopSec=120`
covered two 27B slots at context 32768 on Strix Halo (maintainer run);
account for your storage speed and slot count.

## Images

A prompt's images are keyed on their pixel content, so a conversation that
sends the same image again extends its slot and skips the vision tower for
it, and two different images of the same size never share a slot. The disk
tier and sleep/wake keep the same keys
([image input](serve.md#prefix-caching-with-images)).

## Qwen3-8B structured-output boundary

Qwen3-8B opens its own thinking tag during generation; Qwen3.8-27B's template
opens it in the prompt. Structured output forces thinking off for that turn
because the JSON grammar cannot accept a thinking preamble.

On the 8B, this inserts an empty `<think></think>` pair which the template
strips when rendering the next turn's history. The prompt parts from the
cached prefix at that pair; the 8B is all full attention, so the next turn
rewinds to it and prefills the rest (with `--ctx-checkpoints 0` it prefills
again in full). The 27B template does not have the same behavior.
`bench/prefix_slots_verify.py` documents the checks.

Changing `enable_thinking` through a profile can likewise re-render history.
Keep that setting consistent within a conversation to preserve prefix reuse.

## gemma-4's history

gemma-4-31B-it's chat template renders a past model turn differently from
what the model wrote, so over the wire no later turn extends a slot: every
request prefills the whole conversation, and every image in it runs the
tower again (about 0.22 s each on Strix Halo, plus the image's share of the
prefill). With thinking off, the generation prompt ends in an empty
`<|channel>thought\n<channel|>` pair, which the model also writes after a
tool response, and the template leaves that pair out of history. With
thinking on and the reasoning sent back, the template adds a newline before
`<channel|>` that the model did not write.

## Muse-Glimmer's reasoning messages

Muse-Glimmer writes its reasoning as a message addressed `to=self`, then its
answer `to=user` ([addressed messages](serve-tool-formats.md#addressed-messages)).
drinkme returns the first as reasoning (`reasoning_content`, a `thinking`
block, a `reasoning` item) and the second as the answer, byte for byte. The
chat template writes a history turn's reasoning message only from
`reasoning_content`, so the next prompt extends the cached slot only when the
client sends the reasoning back unchanged, with the tool calls in a tool loop.

A client that drops the reasoning, or trims its whitespace, re-renders a
turn the model did not write, and the next request prefills the whole
conversation again, re-running the vision tower for every image in it. Two
more shapes cannot be rendered back by the template: an answer message
written before a tool call in the same turn (the template renders no content
beside tool calls), and reasoning and answer messages that alternate within
one turn. `tests/test_serving_glimmer_channel.py` pins where each one leaves
the slot.
