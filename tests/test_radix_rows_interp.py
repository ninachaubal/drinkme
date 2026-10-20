"""radix_ops.gemv_rows (the draft's row-subset GEMV) and the multi-column
kernel's scalar accumulators, run on the CPU under the Triton interpreter
(TRITON_INTERPRET=1, in a subprocess: the interpreter is chosen when triton
is imported).

The interpreter runs each program in numpy: no fp contraction, no register
layout. So this pins what the kernels compute (gemv_rows' entry i is the M=1
GEMV's row rows[i], bit for bit, at the same launch shape, bias in subset
order; the scalar mc stays within the float64-oracle bound), not how a GPU
compiler schedules them: bench/radix_subset_bitpin.py and
bench/radix_mc_bitpin.py are the device gates."""

import os
import subprocess
import sys

import drinkme

SCRIPT = r'''
import os
import numpy as np
import torch
from drinkme.codec import radix_ops, radix_pack as rp
from drinkme.codec.swap import to_device_radix
from drinkme.serving.draft_vocab import SubsetRadix

rng = np.random.default_rng(0)
out = []
for R, C in ((18, 2048), (9, 1500)):
    w = torch.from_numpy((rng.standard_normal((R, C)) * 0.02).astype(np.float32)).to(torch.bfloat16)
    u = w.view(torch.int16).numpy().view(np.uint16)
    p0 = to_device_radix(rp.pack_array_radix(u, "sip", encoder="numpy"), "cpu")
    x = torch.randn(C).to(torch.bfloat16)
    bias = torch.randn(R).to(torch.bfloat16)
    rows = torch.tensor([3, 0, R // 2, R - 1, 5, 5], dtype=torch.int32)
    W = torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16).double()
    xm = torch.randn(5, C).to(torch.bfloat16)
    ref = xm.double() @ W.T
    bound = 2e-6 * (xm.double().abs() @ W.abs().T) + 1e-7
    for env in ("scheduled", "lean"):
        os.environ[radix_ops.DECODER_ENV] = env
        radix_ops._decoder.cache_clear()
        for tiles in (0, 1):
            p = {**p0, "rx_launch": dict(gemv_tiles=tiles, gemv_warps=1, mc_tiles=tiles, mc_warps=1)}
            dec = radix_ops._args(p)[-1]
            for b in (None, bias):
                full = radix_ops.gemv_fused(p, x, b, torch.bfloat16)
                sub = radix_ops.gemv_rows(p, x, rows, None if b is None else b[rows.long()], torch.bfloat16)
                same = torch.equal(sub.view(torch.int16), full[:, rows.long()].view(torch.int16))
                out.append(("rows", R, C, env, dec, tiles, b is not None, same))
            for scalar in (False, True):
                ps = {**p, "rx_launch": {**p["rx_launch"], "mc_scalar": scalar}}
                worst = float(((radix_ops.gemv_mc(ps, xm).double() - ref).abs() / bound).max())
                out.append(("mc", R, C, env, dec, tiles, scalar, worst <= 1.0))

    class Head:  # SubsetRadix's view of a packed lm_head: p, R, bias
        pass

    head = Head()
    head.p, head.R, head.bias = p0, R, bias
    proj = SubsetRadix(head, rows.long())
    got = proj(x.view(1, -1))
    want = radix_ops.gemv_fused(p0, x, bias, torch.bfloat16)[:, rows.long()]
    out.append(("proj", R, C, "", 0, 0, True, torch.equal(got.view(torch.int16), want.view(torch.int16))
                and got.shape == (1, rows.numel()) and abs(proj.read_ratio - rows.numel() / R) < 1e-12))
for case in out:
    print("CASE", *case)
'''


def test_row_subset_gemv_and_scalar_mc_under_the_interpreter():
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    r = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 2 * (2 * 2 * 4) + 2, r.stdout
    failed = [c for c in cases if c[-1] != "True"]
    assert not failed, failed
    # the lean decoder ran on the whole-block tensor, the scheduled one on the ragged
    decs = {(c[0], c[2], c[3], c[4]) for c in cases if c[0] == "rows"}
    assert ("rows", "2048", "lean", "3") in decs and ("rows", "1500", "lean", "2") in decs
