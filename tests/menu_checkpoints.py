"""The menu checkpoints' safetensors bytes, for the suite.

suggest.checkpoint_bytes reads a checkpoint's size from its metadata (the
local Hugging Face cache, else the Hub). A test must depend on neither what
this machine has cached nor the network, so conftest.py answers it from
CHECKPOINT_BYTES instead. Each figure is the sum of dtype x shape over the
checkpoint's safetensors headers at the menu row's revision (main for the
unpinned rows), every row a BF16 checkpoint, read 2026-09-26.
"""

CHECKPOINT_BYTES = {
    "Qwen/Qwen3.8-27B": 55_562_855_904,
    "Qwen/Qwen3-8B": 16_381_470_720,
    "google/gemma-4-31B-it": 62_546_177_752,
    "meta-models/Muse-Glimmer-30B": 59_553_253_376,
    "ibm-granite/granite-4.2-8b": 17_583_185_920,
    "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B": 18_819_627_488,
    # read 2026-10-23 at 489cb979 (suggest.checkpoint_bytes over the local cache)
    "ornith-ai/Ornith-1.5-9B": 19_306_208_736,
    "Qwen/Qwen3-0.6B": 1_503_264_768,
    "Qwen/Qwen3-1.7B": 4_063_479_808,
    "Qwen/Qwen3-4B": 8_044_936_192,
    "Qwen/Qwen3-14B": 29_536_614_400,
    "Qwen/Qwen3-32B": 65_524_246_528,
    "Qwen/Qwen2.5-72B-Instruct": 145_412_407_296,
    # read 2026-10-22 at 0d7cf239 (suggest.checkpoint_bytes over the local cache)
    "Qwen/Qwen3-30B-A3B-Instruct-2507": 61_064_245_248,
    # read 2026-10-23 at 10fbf86f and 995ad96e (the stash snapshots' shard headers)
    "ornith-ai/Ornith-1.5-35B-A3B": 71_903_645_408,
    "Qwen/Qwen3.6-35B-A3B": 71_903_645_408,
    # read 2026-10-23 at b66c34e5 (the index's total_size, the same as Qwen3.8-27B's)
    "bottlecapai/ThinkingCap-Qwen3.6-27B": 55_562_855_904,
    # read 2026-10-25 at a9904d24 (the stash snapshot's shard headers, the MTP head included)
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": 65_826_538_624,
    # read 2026-10-30 at 4ff10d07 (the index's total_size)
    "ATH-MaaS/Marco-Nano-Instruct": 16_002_908_160,
}

# The suite's toy row, ToyModel (toy/model), which several bench tests run
# through bench.run: a 1 GB checkpoint.
TOY_CHECKPOINT_BYTES = {"toy/model": 1_000_000_000}


def pin_sizes(monkeypatch, table: dict):
    """Pin suggest.sizes for the rows `table` names: {row name: (bf16_gb,
    comp_gb)}, read at each call, so a test's toy-row helper can add to it
    after this is installed. Each such row answers exactly those sizes, the
    compressed one an estimate, so a test of what bench does with a size can
    name the size. Every other row goes through the real suggest.sizes."""
    from drinkme import suggest

    real = suggest.sizes

    def fake(m, profile=None, vision=True, pack_dir=None):
        if m.name in table:
            return suggest.Sizes(*table[m.name], profile or "sip")
        return real(m, profile, vision, pack_dir)

    monkeypatch.setattr(suggest, "sizes", fake)
