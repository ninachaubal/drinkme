"""MTP speculation on the MLX engine: the checkpoint's draft head and the
verify target, over mlx-lm modules. serving/speculator_np.py is the state
machine both feed (its module docstring says what each object must do);
serving/mtp.py is the torch engine's version of all of this, and the
module docstring there carries what was verified about the head and why
each cache surface needs what it gets.

THE HEAD (MTPHeadMLX). Qwen3.5's `mtp.*` tensors: fc over
cat[pre_fc_norm_embedding(embed(t_{p+1})), pre_fc_norm_hidden(h_p)] (the
embedding half first), one full-attention decoder layer, a final norm whose
output is both what the trunk's head reads for the draft's logits and the
hidden state the next draft step feeds back. The layer is mlx-lm's own
qwen3_5.DecoderLayer built as a full-attention layer, so its attention is
the trunk's (the gated q_proj, q/k norms, partial rotary) and the tensors
stream in name for name. The embedding and the output head are the
trunk's: the head holds a reference to the trunk outside its module tree,
so its parameters are its own 15 tensors. Its KV is one mlx-lm KVCache
for the request; entry p sits at rope position p, which is the cache's
offset. Without a prefix slot that history is entries 0..W-2 of this
request. With one (engine_mlx's prefix cache) the head's KV is kept with the
slot between requests, and a request that reuses r positions of it starts
the head at entry r over the entries the slot's history still holds below
it: HeadKV, a KVCache whose offset is the next entry's position and whose
rows may be fewer, with a hole where no request ran the head (torch's
mtp.HeadKV; a hole costs acceptance, never a token).

The norms: HF stores every Qwen3.5 RMSNorm weight zero-centred (its norm
multiplies by 1 + w), mlx-lm's nn.RMSNorm by w, so each of the head's
seven norm weights is shifted by +1 at load — engine_mlx.sanitize_hybrid's
rule for the trunk's, mlx-lm's own sanitize for the trunk (which drops the
head). On the compressed arm the pack's `mtp/` sub-pack serves the head's
eight Linears as RadixLinear (the head diet, mtp.install_head_pack's rule:
the same codec, one more group of tensors); the stock arm streams them raw.

THE TARGET (MLXTarget). verify(rows, w) is the trunk over the k + 1 rows
in ONE forward against the request's mlx-lm cache — every packed Linear on
the multi-column kernel (engine_mlx.multi_column: the weights decoded once
for the batch, each row the decode step's bits) — returning the post-norm
hidden states and every row's logits. rewind(keep) puts the cache back to
the first `keep` rows of that verify, and it has two surfaces:

  1. the attention layers' KVCache: the offset moves back (KVCache.trim);
     a stale row past it is overwritten by the next write and never read,
     because the mask and the attention read only rows below the offset;
  2. the GatedDeltaNet layers' ArraysCache (the hybrid family): the conv
     window and the delta-rule state cannot be trimmed. The verify records,
     per linear layer, the conv's input (the cached window followed by the
     M rows' qkv) and the recurrence's own arguments — the state as it
     stood before the verify included — by two hooks (install_capture):
     the layer's conv1d is a subclass that notes its input, and mlx-lm's
     qwen3_5 module calls gated_delta_update through a wrapper that notes
     its arguments, each only while a verify is capturing. The forward
     itself is mlx-lm's, unchanged. The window after `keep` rows is a
     slice of the conv input; the state is the recurrence over the first
     `keep` rows from the recorded state — mlx-lm's own gated_delta_update,
     whose Metal kernel keeps the state in fp32 registers across steps and
     stores fp32, so `keep` steps from the recorded state are the steps
     the serial loop would have taken from it (tests/test_mtp_mlx.py pins
     the rewound state against a cache that only ever stepped serially).
     No projection runs again: the recurrence alone, keep - 1 or fewer
     steps per layer, and only on a cycle that rejected something.

step(token, w) is the serial M = 1 step with its hidden state kept (the
adaptive bail's serial stretch, before a re-arm): engine_mlx.forward_hidden
at T = 1 and the head over the one row, which is engine_mlx.last_row_logits
exactly — the engine's own decode step's bits.

KEEPING THE HOT LOOP OFF THE HOST. The greedy draft chain is built as one
lazy mlx graph: each step's argmax feeds the next step's embedding as an
mx array, never a python int, and the chain is handed to the GPU
(mx.async_eval) before the verify's graph is built on top of it, so the
draft, the verify and the logits come back in one evaluation — the cycle's
one device-to-host read (the drafts and the verify's logits rows). mlx has
no preallocated in-place step buffers to keep (torch's step_in / step_pos):
its allocator recycles the same-shaped buffers each cycle. The sampled
draft reads each draft row back to the host to sample it (speculator_np's
`propose`, the request's np.random.Generator), one sync per drafted token,
the price of drawing q with the serial sampler's own transform.
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import engine_mlx as E
from . import ngram, spec_env

_warned: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _warned:
        _warned.add(key)
        print(f"[drinkme.mtp] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------ the DeltaNet capture --

_ACTIVE = None  # the _Capture a verify is recording into, or None


class _Capture:
    """One verify's record, per GatedDeltaNet layer in forward order: the
    conv's input (`conv`) and gated_delta_update's arguments (`gdu`)."""

    __slots__ = ("conv", "gdu")

    def __init__(self):
        self.conv: list = []
        self.gdu: list = []


class _StashConv1d(nn.Conv1d):
    """A GatedDeltaNet's conv1d that notes its input while a verify captures
    (install_capture swaps the instance's class; parameters and forward are
    nn.Conv1d's)."""

    def __call__(self, x):
        if _ACTIVE is not None:
            _ACTIVE.conv.append(x)
        return super().__call__(x)


_GDU_ORIGINAL = None


def _recording_gdu(*args, **kw):
    """mlx-lm qwen3_5's gated_delta_update, noting its arguments while a
    verify captures; the call itself is the original's."""
    if _ACTIVE is not None:
        _ACTIVE.gdu.append((args, kw))
    return _GDU_ORIGINAL(*args, **kw)


def install_capture(model) -> int:
    """The two hooks the hybrid family's rewind needs (module docstring),
    installed once per process for mlx-lm's qwen3_5 module and once per
    model for its conv1d modules. Idempotent. Returns the number of
    GatedDeltaNet layers (0 for the dense family: nothing installed)."""
    global _GDU_ORIGINAL
    layers = [l for l in model.model.layers if getattr(l, "is_linear", False)]
    if not layers:
        return 0
    from mlx_lm.models import qwen3_5

    if _GDU_ORIGINAL is None:
        _GDU_ORIGINAL = qwen3_5.gated_delta_update
        qwen3_5.gated_delta_update = _recording_gdu
    for layer in layers:
        conv = layer.linear_attn.conv1d
        if type(conv) is nn.Conv1d:
            conv.__class__ = _StashConv1d
    return len(layers)


class _capturing:
    def __init__(self, cap):
        self.cap = cap

    def __enter__(self):
        global _ACTIVE
        self._was, _ACTIVE = _ACTIVE, self.cap
        return self.cap

    def __exit__(self, *exc):
        global _ACTIVE
        _ACTIVE = self._was
        return False


# ----------------------------------------------------------------- the target --


def no_rewind(model) -> str | None:
    """Why a verify over `model` could not be rewound, or None (mtp.no_rewind's
    rule on this runtime): a rejected draft is undone by restoring each
    recurrent layer's state to the accepted row, and MLXTarget captures
    GatedDeltaNet state only, so nemotron_h's tree (Mamba-2 mixers) decodes
    serially under every proposer."""
    if E._model_kind(model) == E.NEMOTRON:
        n = sum(1 for layer in E.trunk(model).layers if getattr(layer, "block_type", None) == "M")
        return (f"this model's {n} Mamba-2 layers have no verify rewind on the mlx runtime (the "
                "verify captures GatedDeltaNet state only)")
    return None


class MLXTarget:
    """speculator_np's `target` over one request on an MLX engine: the
    engine's model and the request's mlx-lm prompt cache."""

    def __init__(self, model, cache):
        self.model = model
        self.cache = cache
        layers = model.model.layers
        self._attn = [c for c, l in zip(cache, layers) if not getattr(l, "is_linear", False)]
        self._linear = [i for i, l in enumerate(layers) if getattr(l, "is_linear", False)]
        if self._linear and install_capture(model) != len(self._linear):
            raise RuntimeError("the GatedDeltaNet capture is not installed on every linear layer")
        self._last = None  # (w, rows, capture) of the last verify

    def rows(self, ids) -> mx.array:
        return mx.array([[int(t) for t in ids]], dtype=mx.int32)

    def tolist(self, rows) -> list[int]:
        return [int(t) for t in np.array(rows[0])]

    def verify(self, rows: mx.array, w: int):
        cap = _Capture() if self._linear else None
        with E.multi_column(), _capturing(cap):
            h = E.forward_hidden(self.model, rows, self.cache)
            logits = E._head(self.model, h)[0].astype(mx.float32)
        mx.eval(logits, h)
        m = int(rows.shape[1])
        if cap is not None and (len(cap.conv) != len(self._linear) or len(cap.gdu) != len(self._linear)):
            raise RuntimeError(
                f"the verify recorded {len(cap.conv)} conv inputs and {len(cap.gdu)} recurrences "
                f"for {len(self._linear)} GatedDeltaNet layers: mlx-lm's qwen3_5 forward is not "
                "the one serving/mtp_mlx.py hooks")
        self._last = (w, m, cap)
        return h, np.array(logits)

    def rewind(self, keep: int) -> None:
        w, m, cap = self._last
        if not 1 <= keep <= m:
            raise ValueError(f"rewind to {keep} of a {m}-row verify")
        for c in self._attn:
            over = c.offset - (w + keep)
            if over > 0:
                c.trim(over)
        if cap is None or keep == m:
            return  # every row kept: the forward left each layer's state as it is
        for j, i in enumerate(self._linear):
            c = self.cache[i]
            conv_in = cap.conv[j]
            n_keep = conv_in.shape[1] - m  # the cached window's length (kernel - 1)
            c[0] = mx.contiguous(conv_in[:, keep:keep + n_keep, :])
            args, kw = cap.gdu[j]
            q, k, v, a, b, A_log, dt_bias = args[:7]
            state = args[7] if len(args) > 7 else kw.get("state")
            mask = args[8] if len(args) > 8 else kw.get("mask")
            rest = {key: val for key, val in kw.items() if key not in ("state", "mask")}
            _, c[1] = _GDU_ORIGINAL(q[:, :keep], k[:, :keep], v[:, :keep], a[:, :keep],
                                    b[:, :keep], A_log, dt_bias, state,
                                    None if mask is None else mask[:, :keep], **rest)

    def step(self, token: int, w: int):
        h = E.forward_hidden(self.model, mx.array([[int(token)]], dtype=mx.int32), self.cache)
        row = E._head(self.model, h[:, -1:, :])[0, -1].astype(mx.float32)
        mx.eval(row, h)
        return h, np.array(row)


# ------------------------------------------------------------------- the head --


class _Ref:
    """A reference the head keeps to the trunk, outside its module tree."""

    __slots__ = ("model",)

    def __init__(self, model):
        self.model = model


# the head's RMSNorm weights, every one zero-centred in an HF checkpoint
_HEAD_NORMS = ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "norm.weight",
               "input_layernorm.weight", "post_attention_layernorm.weight",
               "q_norm.weight", "k_norm.weight")


def _headkv_class():
    from mlx_lm.models.cache import KVCache

    class HeadKV(KVCache):
        """The head's KV as a prefix slot keeps it (module docstring, THE HEAD):
        mlx-lm's KVCache with its `offset` the NEXT ENTRY'S position — the
        rope offset mlx-lm's attention reads before it writes, and the
        head's `entries` — and `rows` the rows its buffer holds, which a hole
        makes fewer. `spans` lists the [a, b) entries those rows are, in row
        order. The keys are stored rotated at their own positions
        (qwen3_5.Attention rotates before update_and_fetch), so a hole needs
        no bookkeeping in the rows themselves, and the mask of a multi-row
        run is mlx's bottom-right "causal" over the rows held."""

        def __init__(self):
            super().__init__()
            self.rows = 0
            self.spans: list[list[int]] = []

        @classmethod
        def of(cls, kv) -> "HeadKV":
            """A plain KVCache's rows (entries 0..offset-1) as a HeadKV, by
            reference."""
            h = cls()
            h.keys, h.values, h.rows, h.offset = kv.keys, kv.values, kv.offset, kv.offset
            h.spans = [[0, kv.offset]] if kv.offset else []
            return h

        def update_and_fetch(self, keys, values):
            pos, s = self.offset, int(keys.shape[2])
            self.offset = self.rows  # the buffer's write position
            out = super().update_and_fetch(keys, values)
            self.rows = self.offset
            self.offset = pos + s
            if self.spans and self.spans[-1][1] == pos:
                self.spans[-1][1] = pos + s
            else:
                self.spans.append([pos, pos + s])
            return out

        def size(self):
            return self.rows

        @property
        def state(self):
            return self.keys[..., :self.rows, :], self.values[..., :self.rows, :]

        @state.setter
        def state(self, v):
            raise NotImplementedError("a HeadKV is never loaded from a saved state")

        def trim(self, n):
            """Drop the newest n entries — a speculative cycle's, always in
            the newest span (speculator_np's crops)."""
            n = min(int(n), self.rows)
            if n <= 0:
                return 0
            a, b = self.spans[-1] if self.spans else (0, 0)
            if n > b - a or b != self.offset:
                raise RuntimeError(f"head KV trim of {n} entries crosses a hole "
                                   f"(spans {self.spans}, next entry {self.offset})")
            self.spans[-1][1] = b - n
            if self.spans[-1][1] == a:
                self.spans.pop()
            self.rows -= n
            self.offset -= n
            return n

        def keep_below(self, n: int) -> None:
            """Drop every entry at or past n: the tokens after the reuse point
            are about to change."""
            kept, rows = [], 0
            for a, b in self.spans:
                if a >= n:
                    break
                kept.append([a, min(b, n)])
                rows += min(b, n) - a
            self.spans, self.rows = kept, rows
            self.offset = min(self.offset, n)

        @property
        def entries(self) -> int:
            return sum(b - a for a, b in self.spans)

    return HeadKV


_HEADKV = None


def headkv_class():
    """HeadKV: the head's KV with holes, mlx-lm's KVCache subclassed at first
    use (mlx-lm is imported lazily here, as everywhere on this engine)."""
    global _HEADKV
    if _HEADKV is None:
        _HEADKV = _headkv_class()
    return _HEADKV


class MTPHeadMLX(nn.Module):
    """The draft head (module docstring), speculator_np's `head`.
    Submodules are named as the checkpoint names them under `mtp.`."""

    def __init__(self, args, trunk):
        super().__init__()
        from mlx_lm.models.qwen3_5 import DecoderLayer

        h = args.hidden_size
        self.fc = nn.Linear(2 * h, h, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(h, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(h, eps=args.rms_norm_eps)
        # layer_idx interval - 1: mlx-lm builds that index as full attention
        self.layers = [DecoderLayer(args, layer_idx=args.full_attention_interval - 1)]
        self.norm = nn.RMSNorm(h, eps=args.rms_norm_eps)
        self._trunk = _Ref(trunk)
        self.cache = None
        self.entries = 0

    def reset(self) -> None:
        from mlx_lm.models.cache import KVCache

        self.cache = KVCache()
        self.entries = 0

    def adopt(self, history, start: int) -> None:
        """This request's head KV with a prefix slot (module docstring, THE
        HEAD): the slot's `history` (a KVCache or HeadKV of its earlier
        entries, or None) cut to the entries below `start`, the next entry
        this request runs, which is the head's `entries` from here on."""
        cls = headkv_class()
        if history is None:
            c = cls()
        else:
            c = history if isinstance(history, cls) else cls.of(history)
            c.keep_below(start)
        c.offset = start
        self.cache, self.entries = c, start

    def history(self):
        """The head's KV for a prefix slot to keep (adopt's input next
        time), or None when it holds nothing."""
        c = self.cache
        if c is None or c.offset == 0:
            return None
        return c if isinstance(c, headkv_class()) else headkv_class().of(c)

    def crop(self, n: int) -> None:
        if n > 0:
            self.cache.trim(n)
            self.entries -= n

    def run(self, pieces: list, rows: mx.array, first: int) -> mx.array:
        """The head over entries first..first+T-1: entry p consumes (h_p,
        t_{p+1}) — `pieces` the hidden rows (concatenated), `rows` [1, T]
        the tokens — and sits at rope position p, the KV's offset. Returns
        the post-norm hidden states, unevaluated."""
        from mlx_lm.models.base import create_attention_mask

        if first != self.entries:
            raise RuntimeError(f"head entry {first} appended after {self.entries} entries: "
                               "the speculator's head bookkeeping is wrong")
        hid = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=1)
        trunk = self._trunk.model
        with E.multi_column():
            e = trunk.model.embed_tokens(rows)
            x = self.fc(mx.concatenate([self.pre_fc_norm_embedding(e),
                                        self.pre_fc_norm_hidden(hid)], axis=-1))
            out = self.layers[0](x, create_attention_mask(x, self.cache), self.cache)
        self.entries += int(x.shape[1])
        return self.norm(out)

    def _row(self, hn: mx.array) -> mx.array:
        """The trunk's output head over the last hidden row: [1, 1, V]."""
        return E._head(self._trunk.model, hn[:, -1:, :])

    def draft(self, h, token: int, first: int, k: int) -> mx.array:
        """k greedy draft steps as one lazy chain (module docstring): rows
        [1, k + 1] = [token, d_0 .. d_{k-1}], handed to the GPU unevaluated."""
        tok = mx.array([[int(token)]], dtype=mx.int32)
        out = [tok]
        for i in range(k):
            hn = self.run([h], tok, first + i)
            tok = mx.argmax(self._row(hn), axis=-1).astype(mx.int32)
            out.append(tok)
            h = hn
        rows = mx.concatenate(out, axis=1)
        mx.async_eval(rows)
        return rows

    def draft_sampled(self, h, token: int, first: int, k: int, propose):
        """k sampled draft steps: each draft row read to the host, `propose`
        (speculator_np's: the serial sampler's distribution and one draw)
        picks the token. Returns (rows [1, k + 1], the q rows)."""
        toks, qs = [int(token)], []
        tok = mx.array([[int(token)]], dtype=mx.int32)
        for i in range(k):
            hn = self.run([h], tok, first + i)
            row = self._row(hn)[0, -1].astype(mx.float32)
            mx.eval(row)
            d, q = propose(np.array(row), toks[1:])
            toks.append(int(d))
            qs.append(q)
            tok = mx.array([[int(d)]], dtype=mx.int32)
            h = hn
        return mx.array([toks], dtype=mx.int32), qs


def _diet_enabled() -> bool:
    """DRINKME_MTP_DIET=0 serves the head raw even from a pack that carries
    it packed (mtp.diet_enabled's switch)."""
    return os.environ.get("DRINKME_MTP_DIET", "1") != "0"


def head_tensors(snap: str) -> dict:
    """The checkpoint's `mtp.*` tensors: name -> (dtype, shape, file), off
    the safetensors headers alone."""
    from ..codec.pack import _shard_headers

    return {n: v for n, v in _shard_headers(snap).items() if n.startswith("mtp.")}


def head_bytes(snap: str, pack_dir: str | None) -> int:
    """What load_head will hold, from descriptors alone: the packed Linears'
    member sizes when the pack carries the head (and the diet is on), the
    rest at their stored width."""
    from ..check import _dtype_nbytes
    from ..codec.pack import has_mtp_pack, iter_pack_descriptors, mtp_pack_dir, packed_resident_estimate

    packed: set[str] = set()
    total = 0
    if pack_dir is not None and _diet_enabled() and has_mtp_pack(pack_dir):
        for name, sc, sizes in iter_pack_descriptors(mtp_pack_dir(pack_dir)):
            packed.add(f"mtp.{name}.weight")
            total += packed_resident_estimate(sc, sizes)
    for n, (dtype, shape, _p) in head_tensors(snap).items():
        if n not in packed:
            total += _dtype_nbytes(dtype) * E._numel(shape)
    return total


def head_kv_bytes_per_token(config: dict) -> int:
    """The head's one attention layer's K and V per entry, bf16."""
    t = E.text_config(config)
    head_dim = int(t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"])
    return 2 * int(t["num_key_value_heads"]) * head_dim * 2


def load_head(model, args, snap: str, pack_dir: str | None = None,
              path: str | None = None) -> MTPHeadMLX | None:
    """The checkpoint's MTP head on `model` (the hybrid family's TextModel),
    or None when the checkpoint carries no `mtp.*` tensors. With `pack_dir`
    naming a pack whose `mtp/` sub-pack carries the head (and the diet on),
    its Linears are packed modules on `path`; everything else streams from
    the checkpoint, one tensor at a time, norms shifted (module docstring)."""
    from ..codec.pack import has_mtp_pack, iter_pack_dir, mtp_pack_dir, verify_hashes

    names = head_tensors(snap)
    if not names:
        return None
    head = MTPHeadMLX(args, model)
    expected = E.parameter_paths(head)
    packed: set[str] = set()
    resident = 0
    if pack_dir is not None and _diet_enabled() and has_mtp_pack(pack_dir):
        hp = mtp_pack_dir(pack_dir)
        verify_hashes(hp)
        for name, pack in iter_pack_dir(hp):
            if not isinstance(E._module_at(head, name), nn.Linear):
                raise ValueError(f"head pack tensor {name} is not a Linear on this head")
            lin = E.make_module_mlx(pack, None, path=path, name=f"mtp.{name}")
            E._set_at(head, name, lin)
            packed.add(name)
            resident += lin.resident_bytes()
    attached: set[str] = set()
    for fpath in sorted({f for (_d, _s, f) in names.values()}):
        for cname, arr in mx.load(fpath).items():
            if not cname.startswith("mtp."):
                continue
            name = cname[len("mtp."):]
            mod_path, _, attr = name.rpartition(".")
            if mod_path in packed and attr == "weight":
                continue  # the pack IS this tensor
            mod = E._module_at(head, mod_path) if mod_path else head
            if attr not in mod:
                raise ValueError(f"checkpoint tensor {cname} has no home on the MTP head")
            if arr.ndim == 1 and name.endswith(_HEAD_NORMS):
                arr = arr + 1.0
            mx.eval(arr)
            mod[attr] = arr
            attached.add(name)
            resident += int(arr.nbytes)
    E._check_materialized(expected, attached, packed)
    # inference mode, as the trunk's (engine_mlx.build_skeleton) and the
    # torch head's (mtp.load_head)
    head.eval()
    head.resident_bytes = resident
    print(f"[drinkme.mtp] head loaded: {len(attached) + len(packed)} tensors, "
          f"{len(packed)} packed ({path or 'raw'}), {resident / 2**20:.0f} MiB resident",
          flush=True)
    return head


def moe_head(config: dict) -> bool:
    """The family's MTP head carries a sparse block (the Qwen3.5 MoE's: its
    text config routes experts), which MTPHeadMLX does not build."""
    return bool(E.text_config(config).get("num_experts"))


def head_for_engine(model, args, config: dict, snap: str, pack_dir: str | None,
                    path: str | None, fits) -> MTPHeadMLX | None:
    """The head the engine serves with, or None — engines._mtp_head's
    decision on this runtime. DRINKME_SPEC=off|ngram never calls a head, so
    none is loaded. A pinned DRINKME_MTP_DEPTH loads it and fails loudly.
    AUTO (unset) loads it when the family has one and `fits(head_bytes,
    head_kv_per_token)` says the engine still passes its fit check with it
    (FIT OUTRANKS SPEED: on a knife-edge fit MTP yields, one line), and a
    head that fails to load degrades to no head with one line."""
    if not ngram.wants_head():
        return None
    if not E.is_hybrid(config):
        # the dense family carries no head (mtp.load_head's family line)
        _warn_once("family", f"MTP requested but {config.get('model_type', '?')} has no MTP "
                             "head — decoding without it")
        return None
    pinned = spec_env.depth_from_env(10 ** 9) is not None
    if moe_head(config):
        # the Qwen3.5 MoE's head is a decoder layer with the family's sparse
        # block, its experts records in the pack's `mtp/` sub-pack: not
        # served on this runtime yet (MTPHeadMLX builds the dense layer)
        line = (f"{config.get('model_type')}'s MTP head is an MoE layer, which the mlx runtime does "
                "not serve yet")
        if pinned:
            raise ValueError(f"{line} (DRINKME_MTP_DEPTH is pinned)")
        _warn_once("moe", f"{line} — decoding without it")
        return None
    # a pinned depth (its ceiling is the plan's to judge: none here)
    if pinned:
        return load_head(model, args, snap, pack_dir, path)
    if not head_tensors(snap):
        _warn_once("nohead", f"{snap} carries no mtp.* tensors — decoding without MTP")
        return None
    hb = head_bytes(snap, pack_dir)
    why = fits(hb, head_kv_bytes_per_token(config))
    if why is not None:
        _warn_once("residency", f"MTP head ({hb / 2**30:.2f} GiB) would not leave the fit "
                                f"check's headroom ({why}); MTP yields — DRINKME_MTP_DEPTH=4 forces it")
        return None
    try:
        return load_head(model, args, snap, pack_dir, path)
    except Exception as err:  # noqa: BLE001 — containment is the point (engines._mtp_head)
        _warn_once("autoload", f"MTP auto-load failed ({err}) — decoding without it")
        return None

