"""fit.parse_vm_stat counts the active file cache as available.

The fit check's host budget on a Mac (engine_mlx._host_budget, the bench's
mlx arms, packs.hardware_budget's picker) is parse_vm_stat of `vm_stat`.
It summed free + inactive + speculative + purgeable, so a model's own files,
cached in the active queue after a few reads, counted against the model.
The fixtures are the M4's recorded outputs; no Mac needed."""

from __future__ import annotations

from drinkme.fit import GIB, fits, parse_vm_stat
from drinkme.suggest import FIT_HEADROOM
from test_serving_engine_mlx_fit_check import MEMORY_PRESSURE_M4, VM_STAT_M4

# The M4, 2026-10-02 09:41, five minutes before the 4B gulp bench was
# refused at 10.94 GiB: the six counters as vm_stat printed them, under the
# M4's header (the operator's capture kept the counters only; the page size
# is the one the M4's full recordings state). The 4B snapshot, read three
# times, held ~5 GiB of the active queue's file pages.
VM_STAT_M4_REFUSED = (
    "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
    "Pages free:                              234292.\n"
    "Pages active:                            475544.\n"
    "Pages inactive:                          453236.\n"
    "Pages speculative:                        21740.\n"
    "Pages purgeable:                           6226.\n"
    "File-backed pages:                       717804.\n"
)
PAGE = 16384
# the refused estimate: resident 7.49 + transient 0.72 + KV 1.12 + prefill 0.75
NEED_4B_GULP = 10.09 * GIB


def test_the_active_file_cache_counts_as_available():
    """free + inactive + speculative + purgeable (10.92 GiB, what the check
    read that morning), plus the file-backed pages the inactive and
    speculative queues cannot hold: 717,804 - 453,236 - 21,740 = 242,828
    pages, 3.71 GiB. Deleting the snapshot showed 15.87 GiB was there."""
    four = (234292 + 453236 + 21740 + 6226) * PAGE
    assert round(four / GIB, 2) == 10.92
    assert parse_vm_stat(VM_STAT_M4_REFUSED) == four + 242828 * PAGE
    assert round(parse_vm_stat(VM_STAT_M4_REFUSED) / GIB, 2) == 14.62


def test_the_refused_bench_now_fits():
    """The 4B gulp's estimate (10.09 GiB x 1.1 headroom = 11.10 GiB) did
    not fit 10.92 GiB and fits 14.62 GiB."""
    assert not fits(NEED_4B_GULP, 0.0, 10.92 * GIB, FIT_HEADROOM)
    assert fits(NEED_4B_GULP, 0.0, parse_vm_stat(VM_STAT_M4_REFUSED), FIT_HEADROOM)


def test_file_cache_the_inactive_queue_can_hold_is_not_counted_twice():
    """The M4's 09-17 recording: 312,941 file-backed pages against 593,554
    inactive + speculative. Every file page may already sit in those two
    queues, so nothing is added: the same 9.79 GiB as before."""
    assert parse_vm_stat(VM_STAT_M4) == (46159 + 586881 + 6673 + 1563) * PAGE
    assert round(parse_vm_stat(VM_STAT_M4) / GIB, 2) == 9.79


def test_no_file_backed_line_reads_as_before():
    """memory_pressure's output (and a vm_stat without the line) has no
    file-backed count: the four counters alone, never an error."""
    assert parse_vm_stat(MEMORY_PRESSURE_M4) == (78444 + 393324 + 173370 + 30310) * PAGE
    no_line = VM_STAT_M4_REFUSED.replace("File-backed pages:                       717804.\n", "")
    assert parse_vm_stat(no_line) == (234292 + 453236 + 21740 + 6226) * PAGE


def test_the_file_cache_never_lowers_the_reading():
    """The added term is at least zero: a reading can only rise."""
    for fb in (0, 1, 474976, 474977, 10 ** 7):
        text = VM_STAT_M4_REFUSED.replace("717804", str(fb))
        assert parse_vm_stat(text) >= (234292 + 453236 + 21740 + 6226) * PAGE
