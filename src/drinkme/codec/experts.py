"""Expert records: an MoE checkpoint's fused experts parameters as pack
tensors (docs/pack-format.md#expert-records).

transformers (5.x) holds each MoE layer's experts as ONE module carrying the
@use_experts_implementation flags (has_gate, has_bias, is_transposed,
is_concatenated) and two fused 3D parameters in nn.Linear (out, in)
orientation. A gated (SwiGLU) family's are gate_up_proj [E, 2I, H], each
expert's gate rows then its up rows, and down_proj [E, H, I];
tests/test_moe_expert_layout.py pins that layout per family against
transformers' own forward. A non-gated family's (has_gate=False: nemotron_h,
whose experts are relu2 MLPs, transformers 5.19 NemotronHExperts) are
up_proj [E, I, H] and down_proj [E, H, I] (LAYOUT_PARAMS, per family by
fused_params); H is the experts' input width, Bolt's moe_latent_size.

A pack stores each such parameter as ONE ordinary format-1 tensor, an
EXPERT RECORD: the parameter's row-major bytes as a radix tensor (or the raw
fallback) of shape [E*R, C], named by the parameter's path in the served
tree ("model.layers.3.mlp.experts.gate_up_proj"). Radix rows decode
independently, so expert e is rows [e*R, (e+1)*R), a contiguous run of
blocks and payload words that decodes alone (measured on all 128 experts of
a real Qwen3-30B-A3B layer: bench/moe_expert_codec.py). No new tensor kind,
so the pack format stays 1; meta.json's `experts` block (experts_block)
names the records, and a reader older than EXPERTS_MIN_DRINKME does not
know it (it fails at the first record, which is not a Linear).

A checkpoint stores a record's bytes one of two ways, and both map onto
row ranges of the record (piece_rows):

  fused      one 3D tensor under the parameter's own name, [E, R, C]:
             Qwen3.6-35B-A3B, gemma-4-26B-A4B; rows [0, E*R)
  per expert one 2D tensor per expert and part, EXPERT_FAMILIES' table:
             Qwen3-30B-A3B's `...experts.{e}.gate_proj.weight` [I, H] is
             rows [e*2I, e*2I + I) of gate_up_proj, its up_proj
             [e*2I + I, (e+1)*2I), its down_proj [e*H, (e+1)*H) of
             down_proj — transformers' qwen2_moe converter's order
             (MergeModulelist over experts, then Concatenate(dim=1) of the
             listed parts), which qwen3_moe uses. Nemotron 3.5's
             `backbone.layers.L.mixer.experts.{e}.up_proj.weight` [I, H] is
             rows [e*I, (e+1)*I) of up_proj, its down_proj [e*H, (e+1)*H)
             of down_proj (transformers' nemotron_h converter: one
             MergeModulelist per parameter, no Concatenate)

THE SHARED EXPERT. A family whose sparse block also runs one dense
SwiGLU expert on every token, weighted by sigmoid of a [1, H] gate
(SHARED_EXPERTS: the Qwen3.5 MoE's `mlp.shared_expert` and
`mlp.shared_expert_gate`), has it carried as ONE MORE EXPERT at the end of
each record when its intermediate size is the routed experts' (Qwen3.6-35B-
A3B and Ornith-1.5-35B-A3B: 512 and 512): rows [E*R, (E+1)*R), its gate_proj
then up_proj in gate_up_proj (SHARED_PARTS, the same [gate; up] order) and
its down_proj in down_proj. The record then holds E + 1 experts
(Record.slots) and meta.json's block names the shared module (`shared`).
The served decode step reads it as slot k+1 of the same two launches
(codec/swap_experts.py); its Linears, below the codec's min-dim rule as
Linears (512 x 2048, 2048 x 512), are packed with the experts' palette.

The packer gathers a record from its pieces, the loaders' walker fuses them
into the parameter, `drinkme verify --upstream` slices the decoded record
back into each piece: one mapping, here. Torch-free, so upstream
verification and `drinkme check` use it on any lane; which modules of a
built tree are experts is codec/swap.eligible_experts'.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# the fused parameters an experts module carries, in the order a record pair
# is listed, by its layout (the decorator's has_gate flag): a gated expert's
# [gate; up] rows then its down rows, or a non-gated one's up then down
LAYOUT_PARAMS: dict[bool, tuple[str, str]] = {True: ("gate_up_proj", "down_proj"),
                                              False: ("up_proj", "down_proj")}
# the gated layout's pair: every family's but NON_GATED_FAMILIES' (the twin,
# the stock experts route and the bench's MoE instruments serve it alone)
FUSED_PARAMS = LAYOUT_PARAMS[True]
# every fused parameter an expert record can be, over both layouts
RECORD_PARAMS = ("gate_up_proj", "up_proj", "down_proj")
# the families whose experts are non-gated (transformers sets has_gate=False
# on their experts class): Nemotron 3.5 Lightning-30B-A3B and Bolt-74B-A9B's
# text model, whose tree is nemotron_h too
NON_GATED_FAMILIES = frozenset({"nemotron_h"})
# the attribute the experts module sits under in every family transformers
# 5.19 ships (mlp.experts on qwen3_moe / qwen3_5_moe, layers.L.experts on
# gemma4): the header-only estimate (header_eligible) recognises a fused
# tensor by it, having no tree to ask
EXPERTS_LEAF = "experts"

# model_type -> how its checkpoints may store each fused parameter per
# expert: {fused parameter: the on-disk parts, concatenated along rows in
# this order}. A family packs its experts as records only when it is here:
# each entry is a family whose layout has a CPU toy test against
# transformers (tests/test_moe_expert_layout.py, tests/test_moe_pack.py).
# A family whose checkpoints store only the fused 3D tensors gets an empty
# table ({}): the fused name needs no mapping.
EXPERT_FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    # Qwen3-30B-A3B(-Instruct-2507): per expert on disk, `mlp.experts.{e}.
    # {gate,up,down}_proj.weight`; fused [gate; up] on load by transformers'
    # qwen2_moe converter (conversion_mapping.py, qwen3_moe -> qwen2_moe)
    "qwen3_moe": {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)},
    # the Qwen3.5 MoE (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B): fused 3D on
    # disk, under the composite's model.language_model.* (arms._TEXT_WRAP);
    # both spellings, the checkpoint's config.json (qwen3_5_moe) and the
    # served text tree's (qwen3_5_moe_text)
    "qwen3_5_moe": {},
    "qwen3_5_moe_text": {},
    # the Qwen4 preview (Qwen3.8-Flash-Next, transformers 5.19 Qwen4Exp):
    # the Qwen3.5 MoE's sparse block (Qwen3NextSparseMoeBlock: fused 3D
    # experts, a shared expert and its sigmoid gate), fused 3D on disk
    "qwen4_exp": {},
    "qwen4_exp_text": {},
    # Qwen4-35B-A3B (transformers 5.26 qwen4_moe: qwen4_exp's code under
    # Qwen4Moe* names), likewise
    "qwen4_moe": {},
    "qwen4_moe_text": {},
    # Nemotron 3.5 (Lightning-30B-A3B; Bolt-74B-A9B's text tree is nemotron_h
    # too): per expert on disk, `backbone.layers.L.mixer.experts.{e}.
    # {up,down}_proj.weight` (backbone. -> model.: arms._TEXT_WRAP), non-gated
    # (NON_GATED_FAMILIES), one part per fused parameter
    "nemotron_h": {"up_proj": ("up_proj",), "down_proj": ("down_proj",)},
}

# model_type -> how a family's MTP head (serving/mtp.py, under `mtp.` in the
# checkpoint) may store its experts per expert, the same shape of table as
# EXPERT_FAMILIES'. The Qwen3.5 MoE's head is one decoder layer with the
# family's sparse block, and its two checkpoints store its experts both ways:
# Qwen3.6-35B-A3B fused 3D (`mtp.layers.0.mlp.experts.gate_up_proj`
# [256, 1024, 2048]), Ornith-1.5-35B-A3B per expert 2D
# (`mtp.layers.0.mlp.experts.{e}.gate_proj.weight` [512, 2048], up_proj,
# down_proj [2048, 512]) though its trunk's are fused. source_rows takes the
# fused name first and a piece second, so one table serves both; the order
# is transformers' fused layout's ([gate; up] per expert, the experts class's
# `.chunk(2)`). The head's records live in the pack's `mtp/` sub-pack
# (codec/pack.py, MTP_SUBDIR), named by the head's own paths
# ("layers.0.mlp.experts.gate_up_proj"): tests/test_moe_mtp.py packs both
# layouts.
HEAD_EXPERT_PARTS: dict[str, dict[str, tuple[str, ...]]] = {
    "qwen3_5_moe": {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)},
    "qwen3_5_moe_text": {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)},
}
# the MTP head's tensors' prefix in a checkpoint (serving/mtp.py's MTPHead
# names its submodules as the checkpoint does under it)
HEAD_PREFIX = "mtp."

# model_type -> (the shared expert's attribute on the sparse block, its
# [1, H] gate's): a family whose block adds sigmoid(gate(x)) * shared(x) to
# the routed experts' sum (transformers 5.19 Qwen3_5MoeSparseMoeBlock). The
# shared expert rides as its records' last expert where its intermediate
# size is the routed experts' (swap.eligible_experts decides on the tree).
SHARED_EXPERTS: dict[str, tuple[str, str]] = {
    "qwen3_5_moe": ("shared_expert", "shared_expert_gate"),
    "qwen3_5_moe_text": ("shared_expert", "shared_expert_gate"),
    "qwen4_exp": ("shared_expert", "shared_expert_gate"),
    "qwen4_exp_text": ("shared_expert", "shared_expert_gate"),
    "qwen4_moe": ("shared_expert", "shared_expert_gate"),
    "qwen4_moe_text": ("shared_expert", "shared_expert_gate"),
}
# the shared expert's Linears (a SwiGLU MLP: transformers' Qwen3_5MoeMLP)
# per fused parameter, in record row order: gate_proj then up_proj fill its
# gate_up_proj slot, down_proj its down_proj slot
SHARED_PARTS: dict[str, tuple[str, ...]] = {"gate_up_proj": ("gate_proj", "up_proj"),
                                           "down_proj": ("down_proj",)}

# `drinkme bench` without --pack-dir over a family whose experts pack as
# records (bench._run_point, before any arm loads; arms.
# refuse_in_memory_experts over the tree): the in-memory compressed arm
# packs Linears only, so the experts would run as bf16 in an arm the record
# calls compressed
IN_MEMORY_EXPERTS_REFUSAL = (
    "{model}: an MoE model's compressed arm is its pack on disk — the in-memory arm packs "
    "Linears only, so its experts would run as bf16 and the record would call them compressed. "
    "Pack it once (`drinkme pack --model {model}`), then bench with `--pack-dir <the pack>`")

# meta.json's `experts` block: its own version, so a later change to the
# block is refused by name rather than misread, and the first drinkme that
# serves expert records (the pack format is still 1; versioning.md: an
# optional meta block is a minor). The non-gated layout's records (up_proj,
# down_proj) are read at version 1 too: no released drinkme reads the block
# (1.3.0 is its first), its record names say the layout, and a reader built
# before them refuses an up_proj record by name (records_of_block)
EXPERTS_BLOCK_VERSION = 1
EXPERTS_MIN_DRINKME = "1.3.0"


def family_parts(model_type) -> dict[str, tuple[str, ...]] | None:
    """The family's per-expert table (EXPERT_FAMILIES), or None when this
    build does not pack the family's experts."""
    return EXPERT_FAMILIES.get(model_type) if isinstance(model_type, str) else None


def fused_params(model_type) -> tuple[str, str]:
    """The family's fused parameters, in record-pair order: the non-gated
    layout's for NON_GATED_FAMILIES, else the gated one's (LAYOUT_PARAMS)."""
    return LAYOUT_PARAMS[model_type not in NON_GATED_FAMILIES]


def module_params(module) -> tuple[str, str]:
    """An experts module's fused parameters, by its own has_gate flag (a
    module without the flag is read as gated, the decorator's default)."""
    return LAYOUT_PARAMS[bool(getattr(module, "has_gate", True))]


def head_parts(model_type) -> dict[str, tuple[str, ...]] | None:
    """The family's MTP head's per-expert table (HEAD_EXPERT_PARTS), or None
    when this build packs no expert records for the family's head."""
    return HEAD_EXPERT_PARTS.get(model_type) if isinstance(model_type, str) else None


def head_name(tname: str) -> str | None:
    """A checkpoint tensor's name under the MTP head (MTPHead's submodule
    path), or None when it is not the head's."""
    return tname[len(HEAD_PREFIX):] if tname.startswith(HEAD_PREFIX) else None


def family_shared(model_type) -> tuple[str, str] | None:
    """(shared expert attribute, its gate's attribute) for a family whose
    sparse block runs a gated shared expert (SHARED_EXPERTS), else None."""
    return SHARED_EXPERTS.get(model_type) if isinstance(model_type, str) else None


def config_model_type(config) -> str | None:
    """model_type off a config object or a config.json dict."""
    if isinstance(config, dict):
        return config.get("model_type")
    return getattr(config, "model_type", None)


def top_k(config) -> int | None:
    """Experts each token routes to: num_experts_per_tok (qwen3_moe,
    qwen3_5_moe), top_k_experts (gemma4's text config). None when the
    config names neither."""
    for key in ("num_experts_per_tok", "top_k_experts"):
        v = config.get(key) if isinstance(config, dict) else getattr(config, key, None)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


@dataclass(frozen=True)
class Record:
    """One expert record: the fused parameter `param` of the experts module
    at `module`, [experts, rows, cols]; stored as [slots * rows, cols]. With
    `shared` (the path of the block's shared expert, SHARED_EXPERTS) the
    record holds one slot more, the shared expert's rows after the routed
    experts' (module docstring, THE SHARED EXPERT)."""

    module: str
    param: str
    experts: int
    rows: int
    cols: int
    shared: str | None = None

    @property
    def name(self) -> str:
        """The pack tensor's name: the parameter's path."""
        return f"{self.module}.{self.param}"

    @property
    def shape(self) -> tuple[int, int, int]:
        """The fused parameter's shape (the routed experts only)."""
        return (self.experts, self.rows, self.cols)

    @property
    def slots(self) -> int:
        """Experts the record holds: the routed ones, and the shared one."""
        return self.experts + (1 if self.shared else 0)

    @property
    def stored_shape(self) -> tuple[int, int]:
        return (self.slots * self.rows, self.cols)


# ---------------------------------------------------- the meta block ----

def experts_block(records) -> dict:
    """meta.json's `experts` block for a pack's records: the block version,
    the first drinkme that reads it, and per experts module its expert count,
    the shared expert its records carry last (`shared`, its module path;
    absent when none) and, per fused parameter, the record's tensor name and
    [rows, cols] per expert."""
    modules: dict[str, dict] = {}
    for r in sorted(records, key=lambda r: r.name):
        m = modules.setdefault(r.module, {"experts": r.experts, "records": {}})
        if r.shared:
            m.setdefault("shared", r.shared)
        if m["experts"] != r.experts or m.get("shared") != r.shared:
            raise ValueError(f"experts module {r.module}: records disagree on the expert count "
                             "or the shared expert")
        m["records"][r.param] = {"tensor": r.name, "rows": r.rows, "cols": r.cols}
    return {"version": EXPERTS_BLOCK_VERSION, "minDrinkme": EXPERTS_MIN_DRINKME,
            "modules": modules}


def refusal_for_experts_block(meta: dict, path: str | None = None) -> str | None:
    """None when meta.json has no `experts` block or one this build reads,
    else the one-line refusal: a block of another version (a later
    drinkme's MoE pack) or not shaped like one."""
    block = meta.get("experts")
    if block is None:
        return None
    where = path or "<pack>"
    seen = block.get("version") if isinstance(block, dict) else None
    if seen == EXPERTS_BLOCK_VERSION and isinstance(block.get("modules"), dict):
        return None
    need = block.get("minDrinkme") if isinstance(block, dict) else None
    return (f"{where}: an MoE pack whose meta.json `experts` block is version "
            f"{seen!r}; this drinkme reads expert records of version {EXPERTS_BLOCK_VERSION} "
            f"(drinkme >= {EXPERTS_MIN_DRINKME})"
            + (f", and the pack says it needs drinkme >= {need}" if isinstance(need, str) else "")
            + " — upgrade drinkme, or re-pack with this one")


def records_of_block(block, path: str | None = None) -> dict[str, Record]:
    """{record name: Record} off a meta.json `experts` block; {} when there
    is none. Refuses (ValueError, naming the field) a block this build does
    not read or one whose entries are not well formed."""
    if block is None:
        return {}
    line = refusal_for_experts_block({"experts": block}, path)
    if line is not None:
        raise ValueError(line)
    where = path or "<pack>"
    out: dict[str, Record] = {}
    for module, m in block["modules"].items():
        E = m.get("experts") if isinstance(m, dict) else None
        recs = m.get("records") if isinstance(m, dict) else None
        if not _pos_int(E) or not isinstance(recs, dict) or not recs:
            raise ValueError(f"{where}: meta.json `experts` names module {module!r} without a "
                             "positive expert count and its records")
        shared = m.get("shared")
        if shared is not None and (not isinstance(shared, str) or not shared):
            raise ValueError(f"{where}: meta.json `experts` module {module!r} names its shared "
                             f"expert {shared!r}; expected a module path")
        if not any(set(recs) <= set(pair) for pair in LAYOUT_PARAMS.values()):
            raise ValueError(f"{where}: meta.json `experts` module {module!r} names records "
                             f"{sorted(recs)}; an experts module's records are one layout's: "
                             + " or ".join(str(p) for p in LAYOUT_PARAMS.values()))
        for param, r in recs.items():
            if param not in RECORD_PARAMS or not isinstance(r, dict):
                raise ValueError(f"{where}: meta.json `experts` names record {param!r} on "
                                 f"{module!r}; an expert record is one of {RECORD_PARAMS}")
            rec = Record(module, param, E, r.get("rows"), r.get("cols"), shared)
            if not (_pos_int(rec.rows) and _pos_int(rec.cols)) or r.get("tensor") != rec.name:
                raise ValueError(f"{where}: meta.json `experts` record {module}.{param}: "
                                 f"tensor {r.get('tensor')!r}, rows {rec.rows!r}, cols {rec.cols!r} "
                                 f"— expected tensor {rec.name!r} and positive rows and cols")
            out[rec.name] = rec
    return out


def prefill_transient_bytes(block) -> int:
    """The bytes an MoE pack's prefill holds beyond residentBytes: its
    largest experts module's records decoded whole to bf16 [E, R, C] at once
    (codec/swap_experts.CompressedExperts' prefill route, one layer at a
    time), off meta.json's `experts` block; 0 for a dense pack (no block) or
    one this build does not read (it is refused at the door anyway)."""
    if not isinstance(block, dict) or refusal_for_experts_block({"experts": block}) is not None:
        return 0
    best = 0
    for m in block["modules"].values():
        recs = m.get("records") if isinstance(m, dict) else None
        if not _pos_int(m.get("experts") if isinstance(m, dict) else None) or not isinstance(recs, dict):
            continue
        slots = m["experts"] + (1 if m.get("shared") else 0)
        total = sum(2 * slots * r["rows"] * r["cols"] for r in recs.values()
                    if isinstance(r, dict) and _pos_int(r.get("rows")) and _pos_int(r.get("cols")))
        best = max(best, total)
    return best


def _pos_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


# ------------------------------------------- checkpoint tensor -> rows ----

_PIECE = re.compile(r"(?P<module>.+)\.(?P<expert>\d+)\.(?P<part>[A-Za-z0-9_]+)\.weight\Z")


@dataclass(frozen=True)
class Piece:
    """A per-expert checkpoint tensor, parsed: expert `expert`'s part
    `index` of the `count` the fused parameter `param` concatenates. A
    shared expert's Linear (`shared`) is the part of the record's last slot,
    whatever `expert` says (piece_rows)."""

    module: str
    param: str
    expert: int
    index: int
    count: int
    shared: bool = False


def piece_of(sname: str, parts: dict[str, tuple[str, ...]] | None) -> Piece | None:
    """Parse a checkpoint tensor's skeleton name as a per-expert piece of
    the family's table (`parts`, family_parts'), or None. The caller still
    asks the tree (or the pack's records) whether `module` is an experts
    module: under transformers 4.x the same names were ModuleList Linears."""
    if not parts:
        return None
    m = _PIECE.match(sname)
    if m is None:
        return None
    for param, names in parts.items():
        if m["part"] in names:
            return Piece(m["module"], param, int(m["expert"]), names.index(m["part"]), len(names))
    return None


def piece_rows(rec: Record, piece: Piece) -> tuple[int, int]:
    """The record rows [a, b) a per-expert piece holds: expert e's block is
    rows [e*R, (e+1)*R), split evenly among the parts in table order; the
    shared expert's is the last block, e = rec.experts."""
    if piece.shared:
        if not rec.shared:
            raise ValueError(f"{rec.name} carries no shared expert")
        e = rec.experts
    elif piece.expert >= rec.experts:
        raise ValueError(f"checkpoint names expert {piece.expert} of {rec.module}, which has "
                         f"{rec.experts}")
    else:
        e = piece.expert
    if rec.rows % piece.count:
        raise ValueError(f"{rec.name}: {rec.rows} rows per expert do not split into "
                         f"{piece.count} equal parts")
    step = rec.rows // piece.count
    a = e * rec.rows + piece.index * step
    return a, a + step


def shared_modules(records) -> dict[str, str]:
    """{shared expert module path: experts module path} over `records`
    (a Record iterable, or a {name: Record} dict)."""
    recs = records.values() if isinstance(records, dict) else records
    return {r.shared: r.module for r in recs if r.shared}


def shared_piece_of(sname: str, shared: dict[str, str]) -> Piece | None:
    """Parse a checkpoint tensor's skeleton name as one of a shared expert's
    Linears (`<shared module>.<gate_proj|up_proj|down_proj>.weight`,
    SHARED_PARTS) of a record that carries it (`shared`, shared_modules'),
    or None."""
    if not shared or not sname.endswith(".weight"):
        return None
    path, _, part = sname[: -len(".weight")].rpartition(".")
    module = shared.get(path)
    if module is None:
        return None
    for param, names in SHARED_PARTS.items():
        if part in names:
            return Piece(module, param, -1, names.index(part), len(names), shared=True)
    return None


def source_rows(sname: str, records: dict[str, Record], parts,
                shared: dict[str, str] | None = None) -> tuple[Record, int, int] | None:
    """Which record rows the checkpoint tensor named `sname` (skeleton name)
    holds, or None when it is not one of `records`' sources: the record's
    own name (the fused 3D tensor, every routed expert's rows), a per-expert
    piece of the family's table, or a Linear of the shared expert a record
    carries last (`shared`, shared_modules(records); computed when None)."""
    rec = records.get(sname)
    if rec is not None:
        return rec, 0, rec.experts * rec.rows
    piece = piece_of(sname, parts)
    if piece is None:
        piece = shared_piece_of(sname, shared_modules(records) if shared is None else shared)
    if piece is None:
        return None
    rec = records.get(f"{piece.module}.{piece.param}")
    if rec is None:
        return None
    a, b = piece_rows(rec, piece)
    return rec, a, b


def check_source_shape(tname: str, rec: Record, a: int, b: int, shape) -> None:
    """A source tensor's header shape must be the rows it is mapped to:
    [E, R, C] for the fused tensor (a == 0, b == E*R), [b - a, C] for a
    piece. Raises ValueError naming the tensor."""
    shape = [int(x) for x in shape]
    want = list(rec.shape) if (a, b) == (0, rec.experts * rec.rows) and len(shape) == 3 \
        else [b - a, rec.cols]
    if shape != want:
        raise ValueError(f"checkpoint tensor {tname} is {shape}; as rows [{a}, {b}) of "
                         f"{rec.name} [{rec.experts}, {rec.rows}, {rec.cols}] it must be {want}")


@dataclass(frozen=True)
class Source:
    """One checkpoint tensor's place in a record."""

    tensor: str   # the checkpoint's name
    path: str     # its shard
    first: int    # record rows [first, stop)
    stop: int


def plan_sources(headers: dict, to_skel, records: dict[str, Record], parts) -> dict[str, list[Source]]:
    """{record name: its sources, in row order} from the shard headers
    ({checkpoint name: (dtype, shape, shard path)}, pack._shard_headers'):
    every checkpoint tensor that is a record's fused tensor or a per-expert
    piece of it, wherever its shard (Qwen3-30B-A3B splits 14 layers'
    experts, and some single experts' gate/up/down, across two shards).
    Refuses (ValueError) a source of the wrong shape, rows two sources both
    claim, and a record whose rows the checkpoint does not cover — before
    a byte of weight is read."""
    plan: dict[str, list[Source]] = {name: [] for name in records}
    shared = shared_modules(records)
    for tname, (_dtype, shape, path) in headers.items():
        sname = to_skel(tname)
        hit = source_rows(sname, records, parts, shared) if sname is not None else None
        if hit is None:
            continue
        rec, a, b = hit
        check_source_shape(tname, rec, a, b, shape)
        plan[rec.name].append(Source(tname, path, a, b))
    for name, srcs in plan.items():
        srcs.sort(key=lambda s: s.first)
        rec, at = records[name], 0
        for s in srcs:
            if s.first != at:
                what = (f"rows [{at}, {s.first}) are in no checkpoint tensor" if s.first > at
                        else f"{s.tensor} overlaps rows another tensor already holds")
                raise ValueError(f"expert record {name}: {what}")
            at = s.stop
        if at != rec.slots * rec.rows:
            raise ValueError(f"expert record {name}: the checkpoint holds rows [0, {at}) of "
                             f"{rec.slots * rec.rows} — "
                             f"{'no tensor of it' if not srcs else 'its last experts are missing'}"
                             + (f" (the last slot is the shared expert {rec.shared})"
                                if rec.shared and at == rec.experts * rec.rows else ""))
    return plan


# ------------------------------------------------ the header estimate ----

def _shared_rides(config) -> tuple[str, str] | None:
    """The family's (shared expert attribute, gate attribute) when its
    config.json (dict) says the shared expert rides in the records: the
    family has one (SHARED_EXPERTS) and its intermediate size is the routed
    experts' (swap.eligible_experts' exact rule, on the tree)."""
    cfg = config or {}
    shared = family_shared(config_model_type(cfg))
    text = cfg.get("text_config") or cfg if isinstance(cfg, dict) else cfg
    get = text.get if isinstance(text, dict) else (lambda k, d=None: getattr(text, k, d))
    if shared is None or not get("moe_intermediate_size") \
            or get("shared_expert_intermediate_size") != get("moe_intermediate_size"):
        return None
    return shared


def _is_shared_linear(name: str, shared: tuple[str, str] | None) -> bool:
    """`name` is `...<shared attribute>.<a SHARED_PARTS Linear>.weight`."""
    if shared is None or not name.endswith(".weight"):
        return False
    path, _, part = name[: -len(".weight")].rpartition(".")
    return path.rpartition(".")[2] == shared[0] and any(part in v for v in SHARED_PARTS.values())


def header_expert_eligible(name: str, shape, config) -> bool:
    """The header-only estimate (pack.header_eligible's MoE half): is
    checkpoint tensor `name` a source of an expert record the codec will
    pack? Its family packs experts (EXPERT_FAMILIES, by config.json's
    model_type), it is a fused 3D `...experts.<param>`, a per-expert 2D
    piece of the family's table, or a Linear of a shared expert the records
    carry (SHARED_EXPERTS, at the routed experts' width), and its columns
    are a multiple of 4. The MTP head's (`mtp.*`) count by the head's own
    table (HEAD_EXPERT_PARTS: its sub-pack holds records for those families,
    and nothing else's). No min-dim rule: an expert's down rows are 512-768
    weights. The exact rule (the module's flags, every fused parameter's
    columns) is swap.eligible_experts' on the built tree."""
    model_type = config_model_type(config or {})
    head = head_name(name)
    parts = family_parts(model_type) if head is None else head_parts(model_type)
    if parts is None or not shape:
        return False
    if head is not None:
        name = head
    if int(shape[-1]) % 4:
        return False
    if len(shape) == 3:
        module, _, param = name.rpartition(".")
        return param in fused_params(model_type) and module.rpartition(".")[2] == EXPERTS_LEAF
    if len(shape) == 2:
        if _is_shared_linear(name, _shared_rides(config)):
            return True
        piece = piece_of(name, parts)
        return piece is not None and piece.module.rpartition(".")[2] == EXPERTS_LEAF
    return False


def largest_record_bytes(headers: dict, config) -> int:
    """The largest expert record a checkpoint's pieces gather into, in
    bytes, from the headers alone (pieces grouped by module and fused
    parameter, their dtype x shape summed): per-expert pieces, and a fused
    tensor with the shared expert's Linears its record carries last; the
    MTP head's records (HEAD_EXPERT_PARTS) as well as the trunk's. 0 for a
    family this build does not pack, or one stored fused alone (a fused
    record is one header tensor already). The packer and the compressed
    loader hold one whole record on the host at a time
    (serving.checkpoint.largest_tensor_bytes)."""
    from ..check import _dtype_nbytes

    model_type = config_model_type(config or {})
    shared = _shared_rides(config)
    groups: dict[tuple[str, str], int] = {}
    for tname, (dtype, shape, _path) in headers.items():
        head = head_name(tname)
        parts = family_parts(model_type) if head is None else head_parts(model_type)
        if parts is None or (not parts and shared is None):
            continue
        name = tname if head is None else head
        nbytes = _dtype_nbytes(dtype) * math.prod(shape or [0])
        if shared is not None and len(shape or ()) == 3:
            module, _, param = name.rpartition(".")
            if param in fused_params(model_type) and module.rpartition(".")[2] == EXPERTS_LEAF:
                key = (tname[: len(tname) - len(name)] + module, param)
                groups[key] = groups.get(key, 0) + nbytes
            continue
        if _is_shared_linear(name, shared):
            path, _, part = name[: -len(".weight")].rpartition(".")
            module = f"{path.rpartition('.')[0]}.{EXPERTS_LEAF}"
            param = next(p for p, v in SHARED_PARTS.items() if part in v)
            key = (tname[: len(tname) - len(name)] + module, param)
            groups[key] = groups.get(key, 0) + nbytes
            continue
        piece = piece_of(name, parts)
        if piece is None or piece.module.rpartition(".")[2] != EXPERTS_LEAF:
            continue
        key = (tname[: len(tname) - len(name)] + piece.module, piece.param)
        groups[key] = groups.get(key, 0) + nbytes
    return max(groups.values(), default=0)
