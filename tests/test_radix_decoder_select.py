"""radix_ops._decoder: which block decoder a radix tensor's kernels run.
The lean sip decoder (radix_kernel_gpu._decode_sip_lean) on either build
for sip's (3, 8) whole-block rows, a lean gulp decoder for gulp's
(2, 2, 4, 8) whole-block rows (radix_kernel_gpu._decode_gulp_lean on a ROCm
build, _decode_gulp_lean_cuda on a CUDA one), the scheduled decoder
everywhere else, and DRINKME_RADIX_DECODER as
the A/B override. The kernels themselves are
gated on a GPU (bench/radix_gemv_bitpin.py, radix_lean_gate.py)."""

import pytest

pytest.importorskip("triton")  # radix_ops imports it at module level; a Mac has none

from drinkme.codec import radix_ops, radix_schedule  # noqa: E402

LEAN, SCHED = radix_ops.DECODER_SIP_LEAN, radix_ops.DECODER_SCHEDULED
GULP = radix_ops.DECODER_GULP_LEAN
GULP_CUDA = radix_ops.DECODER_GULP_LEAN_CUDA


@pytest.fixture
def backend(monkeypatch):
    def use(family, env=None):
        monkeypatch.setattr(radix_schedule, "_BACKEND_FAMILY", family)
        if env is None:
            monkeypatch.delenv(radix_ops.DECODER_ENV, raising=False)
        else:
            monkeypatch.setenv(radix_ops.DECODER_ENV, env)
        radix_ops._decoder.cache_clear()
    yield use
    radix_ops._decoder.cache_clear()


def test_cuda_sip_whole_blocks_run_the_lean_decoder(backend):
    backend("cuda")
    assert radix_ops._decoder((3, 8), True) == LEAN


@pytest.mark.parametrize("widths,whole", [((3, 8), False), ((2, 3, 8), True), ((2, 2, 4, 8), False),
                                          ((4, 8), True), ((2, 8), True)])
def test_everything_else_runs_the_scheduled_decoder_on_cuda(backend, widths, whole):
    backend("cuda")
    assert radix_ops._decoder(widths, whole) == SCHED


def test_rocm_sip_whole_blocks_run_the_lean_decoder_too(backend):
    backend("rocm")
    assert radix_ops._decoder((3, 8), True) == LEAN
    assert radix_ops._decoder((3, 8), False) == SCHED  # ragged rows: the twin's order
    backend("rocm", "lean")
    assert radix_ops._decoder((3, 8), True) == LEAN
    assert radix_ops._decoder((3, 8), False) == SCHED  # lean only where it applies
    backend("rocm", "scheduled")
    assert radix_ops._decoder((3, 8), True) == SCHED


def test_rocm_gulp_whole_blocks_run_the_lean_gulp_decoder(backend):
    backend("rocm")
    assert radix_ops._decoder((2, 2, 4, 8), True) == GULP
    assert radix_ops._decoder((2, 2, 4, 8), False) == SCHED  # ragged rows: the twin's order
    for widths in ((2, 3, 8), (2, 2, 4), (2, 2, 3, 8)):
        assert radix_ops._decoder(widths, True) == SCHED
    backend("rocm", "scheduled")
    assert radix_ops._decoder((2, 2, 4, 8), True) == SCHED


def test_cuda_gulp_whole_blocks_run_the_cuda_lean_gulp_decoder(backend):
    backend("cuda")
    assert radix_ops._decoder((2, 2, 4, 8), True) == GULP_CUDA
    assert radix_ops._decoder((2, 2, 4, 8), False) == SCHED  # ragged rows: the twin's order
    backend("cuda", "lean")
    assert radix_ops._decoder((2, 2, 4, 8), True) == GULP_CUDA
    assert radix_ops._decoder((2, 3, 8), True) == SCHED  # lean only where it applies
    backend("cuda", "scheduled")
    assert radix_ops._decoder((2, 2, 4, 8), True) == SCHED


def test_the_override_selects_scheduled_and_refuses_nonsense(backend):
    backend("cuda", "scheduled")
    assert radix_ops._decoder((3, 8), True) == SCHED
    backend("cuda", "fast")
    with pytest.raises(ValueError):
        radix_ops._decoder((3, 8), True)


def test_args_carry_the_decoder_by_row_shape(backend):
    backend("cuda")
    p = {"rx_data": 0, "rx_offsets": 1, "rx_palette": 2, "rx_schedule": 3, "C": 4096, "block_size": 1024,
         "widths": (3, 8)}
    assert radix_ops._args(p)[-1] == LEAN
    assert radix_ops._args({**p, "C": 4097})[-1] == SCHED
    for family, gulp in (("rocm", GULP), ("cuda", GULP_CUDA)):
        backend(family)
        assert radix_ops._args({**p, "widths": (2, 2, 4, 8)})[-1] == gulp
        assert radix_ops._args({**p, "widths": (2, 2, 4, 8), "C": 4097})[-1] == SCHED


def test_cuda_aligned_ragged_rows_run_the_lean_decoders(backend):
    """gemma-4's C = 5376 (5.25 blocks): _gemv accumulates the partial block
    apart, and at a multiple of LEAN_RAGGED_ALIGN the twin shares the lean
    kernels' layout, so the lean decoders serve those rows on CUDA."""
    backend("cuda")
    assert radix_ops._decoder((3, 8), False, True) == LEAN
    assert radix_ops._decoder((2, 2, 4, 8), False, True) == GULP_CUDA
    assert radix_ops._decoder((3, 8), False, False) == SCHED  # an odd C: the twin's layout
    assert radix_ops._decoder((2, 2, 4, 8), False, False) == SCHED
    assert radix_ops._decoder((2, 3, 8), False, True) == SCHED  # no lean decoder reads balanced
    backend("cuda", "scheduled")
    assert radix_ops._decoder((3, 8), False, True) == SCHED


def test_rocm_aligned_ragged_rows_stay_scheduled_unless_asked(backend):
    backend("rocm")
    assert radix_ops._decoder((3, 8), False, True) == SCHED
    assert radix_ops._decoder((2, 2, 4, 8), False, True) == SCHED  # measured on whole blocks only
    backend("rocm", "lean")
    assert radix_ops._decoder((3, 8), False, True) == LEAN
    assert radix_ops._decoder((2, 2, 4, 8), False, True) == GULP
    assert radix_ops._decoder((2, 2, 4, 8), False, False) == SCHED


@pytest.mark.parametrize("C,family,want", [(4096, "cuda", LEAN), (5376, "cuda", LEAN), (3840, "cuda", LEAN),
                                           (5380, "cuda", SCHED), (513, "cuda", SCHED), (5376, "rocm", SCHED)])
def test_args_hands_the_kernels_the_rows_alignment(backend, C, family, want):
    """radix_ops._args (every kernel's argument tail) asks _decoder with the
    row's block and alignment facts."""
    backend(family)
    p = {"codec": "radix", "rx_data": "d", "rx_offsets": "o", "rx_palette": "p", "rx_schedule": "s",
         "C": C, "block_size": 1024, "widths": (3, 8)}
    assert radix_ops._args(p)[-1] == want


@pytest.mark.parametrize("C", sorted(radix_ops.LEAN_RAGGED_ROCM))
def test_rocm_gated_ragged_rows_run_the_lean_sip_decoder(backend, C):
    """The MoE expert records' down rows (C = 512, 704, 768: one aligned
    ragged block) and Nemotron-3.5-Lightning's ragged widths (1856, 2688,
    3712) are the ragged widths bench/radix_twin_bitpin.py gated bitwise
    under the lean sip decoder on gfx1151 (LEAN_RAGGED_ROCM), so a ROCm
    build serves them lean; sip only (the gate ran sip), and the override
    still forces the scheduled decoder."""
    backend("rocm")
    p = {"codec": "radix", "rx_data": "d", "rx_offsets": "o", "rx_palette": "p", "rx_schedule": "s",
         "C": C, "block_size": 1024, "widths": (3, 8)}
    assert radix_ops._args(p)[-1] == LEAN
    assert radix_ops._args({**p, "widths": (2, 2, 4, 8)})[-1] == SCHED
    assert radix_ops._args({**p, "widths": (2, 3, 8)})[-1] == SCHED
    backend("rocm", "scheduled")
    assert radix_ops._args(p)[-1] == SCHED


@pytest.mark.parametrize("C", [32, 520, 776, 1032, 3584, 5376])
def test_rocm_other_aligned_ragged_rows_stay_scheduled(backend, C):
    """Only the gated widths: another aligned ragged row on ROCm keeps the
    scheduled decoder (the dense Linears' C >= 1024 never reach the set)."""
    backend("rocm")
    p = {"codec": "radix", "rx_data": "d", "rx_offsets": "o", "rx_palette": "p", "rx_schedule": "s",
         "C": C, "block_size": 1024, "widths": (3, 8)}
    assert radix_ops._args(p)[-1] == SCHED


def test_the_rocm_lean_set_is_the_gated_widths():
    """The ROCm lean set is exactly the widths the twin gate ran at: the
    expert records' down rows (below one block) and Lightning's three
    (its expert and dense rows), every one aligned and ragged."""
    assert radix_ops.LEAN_RAGGED_ROCM == {512, 704, 768, 1856, 2688, 3712}
    assert all(C % radix_ops.LEAN_RAGGED_ALIGN == 0 and C % 1024 for C in radix_ops.LEAN_RAGGED_ROCM)
