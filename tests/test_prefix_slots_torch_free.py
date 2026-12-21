"""serving/prefix_slots.py is the one slot rule both runtimes keep their
prefix slots by: the torch engine imports it (and re-exports its names, where
the tests and the benches find them), and the MLX engine imports it on a Mac
whose lane may carry no torch. So it must import with torch AND mlx blocked,
and engines.py must hand out the very same objects, not a copy that drifts.
"""

import os
import subprocess
import sys
import textwrap

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def test_prefix_slots_imports_and_picks_with_torch_and_mlx_blocked():
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "OMP_NUM_THREADS": "4"}
    code = textwrap.dedent("""
        import sys
        for name in ("torch", "mlx", "mlx.core", "mlx_lm"):
            sys.modules[name] = None
        from drinkme.serving import prefix_slots
        from drinkme.serving.ctx_checkpoints import Checkpoints
        a, b = prefix_slots._Slot(0, 32), prefix_slots._Slot(1, 32)
        a.cache, a.alloc, a.ids, a.stamp = "a cache", 64, [1, 2, 3, 4], 1
        a.ckpts.free = True
        slot, n = prefix_slots.pick_slot([a, b], [1, 2, 3, 9, 9], 5, 10)
        assert slot is a and n == 3, (slot.n, n)  # rewound by length to the shared prefix
        slot, n = prefix_slots.pick_slot([a, b], [7, 7, 7], 3, 10)
        assert slot is b and n == 0  # nothing shared: the untouched slot
        assert prefix_slots.slots_from_env(0) == 0 and prefix_slots.DEFAULT_SLOTS == 1
        assert isinstance(a.ckpts, Checkpoints)
        print("ok")
        """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                       timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_the_torch_engine_uses_the_shared_slot_rule():
    pytest.importorskip("torch")
    from drinkme.serving import engines, prefix_slots

    for name in ("pick_slot", "slots_from_env", "_Slot", "_common", "_human", "DEFAULT_SLOTS"):
        assert getattr(engines, name) is getattr(prefix_slots, name), name
