"""metal/experts_radix — the MoE experts call over expert records (MX1, not
wired) — on toy records. Every test dispatches a Metal kernel, so the module
skips on a box without Metal; numpy-only toys (codec/radix.pack_array, the
research encoder). The full gate is bench/moe_experts_bitpin_mlx.py over real
records; this file pins the claims so a regression shows in a pytest run:

  - the device plan == route.experts_plan_reference (the counting sort, the
    chunk table, NONE past the last chunk);
  - every launch over the streams == its RAW twin bit for bit: decode (both
    combines), grouped at T = 2..40 on each backend, silu with the shared
    slot, relu2 without, paired and unpaired tails, ragged rows;
  - the multi-column program's column == gemv_radix's M = 1 GEMV over the
    expert's rows (but on a 24-lane tail); the tile program's rows ==
    tile_radix.matmul's;
  - decode's bits == grouped's for a token whose chunks are all multi-column;
  - the fp32 sums within the GEMV's float64 bound, and the call within bf16
    rounding of a float64 reference.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("every test here dispatches a Metal kernel; no Metal on this machine",
                allow_module_level=True)

from drinkme.codec import radix  # noqa: E402
from drinkme.metal import experts_radix as xr, gemv_radix, route, tile_radix  # noqa: E402

BACKENDS = [tile_radix.NAX, tile_radix.SG8] if tile_radix.nax_available() else [tile_radix.SG8]


def _bf16_of_f32(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _f32(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def _weights(shape, seed, outliers=0.01):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(shape) * 0.02
    mask = rng.random(shape) < outliers
    w[mask] *= rng.choice([1e-6, 1e-3, 30.0, 400.0], size=int(mask.sum()))
    return _bf16_of_f32(w)


def _record(bits, profile="sip"):
    """[S, R, C] bits -> (the record's resident, the twin's)."""
    S, R, C = bits.shape
    rpk = radix.pack_array(bits.reshape(S * R, C), compression_profile=profile, block_size=1024)
    assert not rpk.raw, "the toy must ride the compressed streams"
    rec = {"rx_palette": rpk.palette, "rx_offsets": rpk.offsets.astype(np.uint32),
           "rx_data": rpk.data.astype(np.uint32), "R": S * R, "C": C, "codec": "radix", "profile": profile,
           "widths": list(rpk.widths), "block_size": 1024, "layout": 0, "format_version": 1}
    return xr.record_resident(rec, S), xr.record_twin(bits)


# (name, act, slots incl. shared, shared, H, I, K): gate_up C = H with a 32-lane
# paired tail, down C = I one paired block; relu2 with an unpaired up tail
FAMILIES = {
    "silu_shared": ("silu", 7, True, 1056, 96, 4),
    "silu": ("silu", 9, False, 2048, 64, 3),
    "relu2": ("relu2", 8, False, 1600, 224, 3),
}


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def fam(request):
    act, S, shared, H, I, K = FAMILIES[request.param]
    R_gu = 2 * I if act == "silu" else I
    gu_bits = _weights((S, R_gu, H), 1 + S)
    dn_bits = _weights((S, H, I), 2 + S)
    gu, gu_t = _record(gu_bits)
    dn, dn_t = _record(dn_bits)
    return dict(name=request.param, act=act, S=S, shared=shared, H=H, I=I, K=K, gu=gu, dn=dn, gu_t=gu_t, dn_t=dn_t,
                gu_bits=gu_bits, dn_bits=dn_bits)


def _routes(rng, T, f):
    E = f["S"] - int(f["shared"])
    ids = np.stack([rng.choice(E, f["K"], replace=False) for _ in range(T)]).astype(np.uint32)
    w = _bf16_of_f32(rng.dirichlet(np.ones(f["K"]), size=T).astype(np.float32))
    x = _bf16_of_f32(rng.standard_normal((T, f["H"])).astype(np.float32))
    g = _bf16_of_f32(rng.standard_normal((T,)).astype(np.float32)) if f["shared"] else None
    return ids, w, x, g


def _mx(a16):
    return mx.array(a16).view(mx.bfloat16)


def _call(fn, f, twin, ids, w, x, g, **kw):
    gu, dn = (f["gu_t"], f["dn_t"]) if twin else (f["gu"], f["dn"])
    y = fn(gu, dn, _mx(x), mx.array(ids), _mx(w), _mx(g) if g is not None else None, act=f["act"], **kw)
    mx.eval(y)
    return np.array(y.view(mx.uint16))


def _reference(f, ids, w, x, g):
    """float64 experts call over the bits (no intermediate rounding)."""
    gu, dn = _f32(f["gu_bits"]).astype(np.float64), _f32(f["dn_bits"]).astype(np.float64)
    xs = _f32(x).astype(np.float64)
    T, K = ids.shape
    out = np.zeros((T, f["H"]))
    for t in range(T):
        slots = [(int(e), float(_f32(w[t, s]))) for s, e in enumerate(ids[t])]
        if f["shared"]:
            slots.append((f["S"] - 1, 1.0 / (1.0 + np.exp(-float(_f32(g[t]))))))
        for e, ws in slots:
            h = gu[e] @ xs[t]
            if f["act"] == "silu":
                I = f["I"]
                a = h[:I] / (1.0 + np.exp(-h[:I])) * h[I:]
            else:
                a = np.maximum(h, 0.0) ** 2
            out[t] += ws * (dn[e] @ a)
    return out


def test_plan_matches_the_reference():
    rng = np.random.default_rng(5)
    for T, K, shared, E in ((2, 8, False, 128), (3, 8, True, 256), (17, 6, False, 128), (64, 8, False, 128),
                            (64, 8, True, 256), (40, 2, False, 3), (9, 4, True, 5)):
        ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32)
        if T == 40:   # long runs: one expert past two chunks
            ids[:, 0] = 1
        slots = E + int(shared)
        order, tok, chunks, nch = xr.plan(mx.array(ids), slots, shared)
        mx.eval(order, tok, chunks)
        ro, rt, rc = route.experts_plan_reference(ids.tolist(), K, shared, slots)
        P = T * (K + int(shared))
        assert np.array(order)[:P].tolist() == ro
        assert np.array(tok)[:P].tolist() == rt
        got = np.array(chunks)[:3 * nch].reshape(nch, 3)
        assert nch == len(rc)
        for (e, p0, m), row in zip(rc, got):
            assert int(row[0]) == e
            if e != route.NONE:
                assert (int(row[1]), int(row[2])) == (p0, m)


@pytest.mark.parametrize("chunk", [route.EXPERTS_CHUNK, 128, 256])
def test_the_wide_plan_is_the_plan_and_the_reference(chunk):
    """plan_wide (the device sort, any number of pairs) gives the arrays the
    one-threadgroup plan gives where both run, and the reference's past it."""
    rng = np.random.default_rng(6)
    for T, K, shared, E in ((2, 8, False, 128), (3, 8, True, 256), (64, 8, False, 232), (300, 8, True, 232),
                            (40, 2, False, 3), (1100, 8, False, 232), (700, 8, True, 64)):
        ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32)
        if T == 40:
            ids[:, 0] = 1
        slots = E + int(shared)
        P = T * (K + int(shared))
        wide = xr.plan(mx.array(ids), slots, shared, chunk=chunk, wide=True)
        mx.eval(*wide[:3])
        ro, rt, rc = route.experts_plan_reference(ids.tolist(), K, shared, slots, chunk=chunk)
        assert np.array(wide[0])[:P].tolist() == ro
        assert np.array(wide[1])[:P].tolist() == rt
        assert wide[3] == len(rc)
        got = np.array(wide[2])[:3 * wide[3]].reshape(wide[3], 3)
        for (e, p0, m), row in zip(rc, got):
            assert int(row[0]) == e
            if e != route.NONE:
                assert (int(row[1]), int(row[2])) == (p0, m)
        if P <= route.EXPERTS_PLAN_MAX:
            one = xr.plan(mx.array(ids), slots, shared, chunk=chunk, wide=False)
            mx.eval(*one[:3])
            assert one[3] == wide[3]
            assert np.array_equal(np.array(one[0])[:P], np.array(wide[0])[:P])
            live = got[:, 0] != route.NONE
            assert np.array_equal(np.array(one[2])[:3 * one[3]].reshape(-1, 3)[live], got[live])


@pytest.mark.skipif(not tile_radix.nax_available(), reason="the long program is NAX's")
@pytest.mark.parametrize("C", [1024, 384, 2560, 1600, 768])
def test_the_long_program_is_its_twin_within_the_float64_bound(C):
    """Chunks past TILE_MAX pairs on the long program (lgps 1: to 128, lgps 2:
    to 256), out32 rows: == the twin bit for bit, within the GEMV's float64
    bound; a row's bits do not depend on its chunk mates (the first 33 rows of
    a 33-pair chunk are a 200-pair chunk's first 33). Whole blocks (1024), one
    paired block (384), a paired tail (2560), an unpaired tail (1600), a
    24-lane tail (768); R = 40 (the last tile's rows clamp)."""
    rng = np.random.default_rng(43)
    S, R = 4, 40
    bits = _weights((S, R, C), 9)
    res, twin = _record(bits)
    W = _f32(bits).astype(np.float64)
    for lgps, ms in ((1, (33, 64, 100, 128)), (2, (33, 129, 200, 256))):
        for m in ms:
            x = _bf16_of_f32(rng.standard_normal((S * m, C)).astype(np.float32))
            ch = _chunks([(e, e * m, m) for e in range(S)], S)
            y = xr.rows_launch(res, _mx(x), ch, ch, nch=S, out_rows=S * m, out32=True, lgps=lgps)
            yt = xr.rows_launch(twin, _mx(x), ch, ch, nch=S, out_rows=S * m, out32=True, lgps=lgps)
            mx.eval(y, yt)
            y = np.array(y)
            assert np.array_equal(y.view(np.uint32), np.array(yt).view(np.uint32)), f"C={C} lgps={lgps} m={m}"
            x64 = _f32(x).astype(np.float64)
            for e in range(S):
                xe = x64[e * m:(e + 1) * m]
                err = np.abs(y[e * m:(e + 1) * m] - xe @ W[e].T) / (2e-6 * (np.abs(xe) @ np.abs(W[e]).T) + 1e-7)
                assert np.all(err <= 1), f"C={C} lgps={lgps} m={m}: {err.max():.3f} of the bound"
    x = _bf16_of_f32(rng.standard_normal((200, C)).astype(np.float32))
    full = xr.rows_launch(res, _mx(x), _chunks([(1, 0, 200)], 1), None, nch=1, out_rows=200, out32=True, lgps=2)
    part = xr.rows_launch(res, _mx(x[:33]), _chunks([(1, 0, 33)], 1), None, nch=1, out_rows=33, out32=True, lgps=2)
    mx.eval(full, part)
    assert np.array_equal(np.array(full)[:33].view(np.uint32), np.array(part).view(np.uint32))


@pytest.mark.skipif(not tile_radix.nax_available(), reason="the long program is NAX's")
@pytest.mark.parametrize("lgps", [0, 1, 2])
def test_grouped_long_chunks_equal_their_twin(fam, lgps):
    """grouped over 300 tokens with expert 0 on every one (a run of 300 pairs:
    two long chunks at lgps 1, two at lgps 2, ten tile chunks at lgps 0), the
    other experts' runs past TILE_MAX too: == the twin, within bf16 rounding
    of float64."""
    rng = np.random.default_rng(77 + lgps)
    ids, w, x, g = _routes(rng, 300, fam)
    for t in range(300):
        if 0 not in ids[t]:
            ids[t, 0] = 0
    ref = _reference(fam, ids, w, x, g)
    a = _call(xr.grouped, fam, False, ids, w, x, g, lgps=lgps)
    b = _call(xr.grouped, fam, True, ids, w, x, g, lgps=lgps)
    assert np.array_equal(a, b), f"{fam['name']} lgps={lgps}: grouped != its twin"
    got = _f32(a).astype(np.float64)
    assert np.max(np.abs(got - ref)) <= 2e-2 * np.max(np.abs(ref)) + 1e-6


def test_decode_equals_its_twin_and_both_combines_agree(fam):
    rng = np.random.default_rng(11)
    for _ in range(3):
        ids, w, x, g = _routes(rng, 1, fam)
        a = _call(xr.decode, fam, False, ids, w, x, g)
        b = _call(xr.decode, fam, True, ids, w, x, g)
        c = _call(xr.decode, fam, False, ids, w, x, g, fuse_combine=False)
        h = xr.rows_launch(fam["gu"], _mx(x), xr.gemv_radix._bound(mx.array(ids).reshape(-1)), None, nch=ids.shape[1]
                           + int(fam["shared"]), out_rows=ids.shape[1] + int(fam["shared"]), act=fam["act"], dec=True,
                           x0=True, K=ids.shape[1], NE=fam["S"] - 1 if fam["shared"] else 0, tile=False, gmax=1)
        d16 = xr.decode_down(fam["dn"], h, mx.array(ids), _mx(w), _mx(g) if g is not None else None, split=False)
        mx.eval(d16)
        assert np.array_equal(a, b), f"{fam['name']}: decode != its twin"
        assert np.array_equal(a, c), f"{fam['name']}: the fused combine != down + combine"
        assert np.array_equal(a, np.array(d16.view(mx.uint16))), f"{fam['name']}: the split down != the 16-row down"
        ref = _reference(fam, ids, w, x, g)
        got = _f32(a).astype(np.float64)
        assert np.max(np.abs(got - ref)) <= 2e-2 * np.max(np.abs(ref)) + 1e-6


def test_the_split_downs_row_pairs_do_not_change_its_bits(fam):
    """decode_down's RP row pairs a threadgroup: the same bits at every RP,
    compressed and twin, on the families' rows and on a ragged record (40 rows:
    the last threadgroup's pairs clamp past R and store nothing)."""
    rng = np.random.default_rng(13)
    ids, w, x, g = _routes(rng, 1, fam)
    KK = ids.shape[1] + int(fam["shared"])
    h = _mx(_bf16_of_f32(rng.standard_normal((KK, fam["I"])).astype(np.float32)))
    gg = _mx(g) if g is not None else None
    for dn in (fam["dn"], fam["dn_t"]):
        base = xr.decode_down(dn, h, mx.array(ids), _mx(w), gg, rp=1)
        mx.eval(base)
        for rp in (2, 4, 8, 16):
            got = xr.decode_down(dn, h, mx.array(ids), _mx(w), gg, rp=rp)
            mx.eval(got)
            assert np.array_equal(np.array(got.view(mx.uint16)), np.array(base.view(mx.uint16))), f"rp={rp}"
    bits = _weights((5, 40, 384), 21)
    res, twin = _record(bits)
    ids5 = np.array([[4, 0, 2]], np.uint32)
    w5 = _bf16_of_f32(np.array([[0.5, 0.3, 0.2]], np.float32))
    h5 = _mx(_bf16_of_f32(rng.standard_normal((3, 384)).astype(np.float32)))
    outs = []
    for r in (res, twin):
        for rp in (1, 4, 8):
            y = xr.decode_down(r, h5, mx.array(ids5), _mx(w5), None, rp=rp)
            mx.eval(y)
            outs.append(np.array(y.view(mx.uint16)))
    assert all(np.array_equal(o, outs[0]) for o in outs)


@pytest.mark.parametrize("T", [2, 3, 5, 17, 40])
def test_grouped_equals_its_twin(fam, T):
    rng = np.random.default_rng(100 + T)
    ids, w, x, g = _routes(rng, T, fam)
    if T >= 17:   # expert 0 on every token: a run past 16 pairs (two NAX ops), past one chunk at T = 40
        for t in range(T):
            if 0 not in ids[t]:
                ids[t, 0] = 0
    ref = _reference(fam, ids, w, x, g)
    for mma in BACKENDS:
        a = _call(xr.grouped, fam, False, ids, w, x, g, mma=mma)
        b = _call(xr.grouped, fam, True, ids, w, x, g, mma=mma)
        assert np.array_equal(a, b), f"{fam['name']} T={T} {mma}: grouped != its twin"
        got = _f32(a).astype(np.float64)
        assert np.max(np.abs(got - ref)) <= 2e-2 * np.max(np.abs(ref)) + 1e-6, f"{fam['name']} T={T} {mma}"


def test_decode_bits_are_grouped_bits_in_multi_column_chunks(fam):
    """At T = 2 every chunk holds at most 2 pairs: the multi-column program,
    whose column is the one-row program's — each token's row is its decode."""
    rng = np.random.default_rng(23)
    ids, w, x, g = _routes(rng, 2, fam)
    grp = _call(xr.grouped, fam, False, ids, w, x, g)
    for t in range(2):
        one = _call(xr.decode, fam, False, ids[t:t + 1], w[t:t + 1], x[t:t + 1], g[t:t + 1] if g is not None else None)
        assert np.array_equal(one[0], grp[t]), f"{fam['name']}: token {t}'s decode != its grouped row"


def _chunks(items, nch):
    t = np.full((max(3 * nch, 8),), route.NONE, np.uint32)
    t[:3 * len(items)] = np.array(items, np.uint32).reshape(-1)
    return mx.array(t)


def test_gmc_column_is_the_m1_gemv_and_tile_rows_are_tile_radix(fam):
    """rows_launch over explicit chunks, plain rows (act none): a gmc chunk's
    columns == gemv_radix_step over the expert's own rows (carved out of the
    twin's bits, so the GEMV's resident is another radix tensor of the same
    weights); a tile chunk's rows == tile_radix.matmul's over that expert."""
    rng = np.random.default_rng(31)
    for res_c, res_t, bits in ((fam["gu"], fam["gu_t"], fam["gu_bits"]), (fam["dn"], fam["dn_t"], fam["dn_bits"])):
        S, R, C = bits.shape
        e = S - 1
        own = _record(bits[e:e + 1])[0]
        for m, mma in [(1, None), (2, None)] + [(m, b) for m in (3, 16, 17, 32) for b in BACKENDS]:
            x = _bf16_of_f32(rng.standard_normal((m, C)).astype(np.float32))
            ch = _chunks([(e, 0, m)], 1)
            got = xr.rows_launch(res_c, _mx(x), ch, ch, nch=1, out_rows=m, mma=mma)
            twin = xr.rows_launch(res_t, _mx(x), ch, ch, nch=1, out_rows=m, mma=mma)
            mx.eval(got, twin)
            got = np.array(got.view(mx.uint16))
            assert np.array_equal(got, np.array(twin.view(mx.uint16))), f"{fam['name']} m={m} {mma}: != twin"
            if m <= xr.GMC_MAX:
                if res_c["t24"] or res_c["t24p"]:     # a 24-lane tail sums in another order than the GEMV's
                    continue
                for j in range(m):
                    want = gemv_radix.gemv_radix_step(own, _mx(x[j]), (R,))
                    mx.eval(want)
                    assert np.array_equal(got[j], np.array(want.view(mx.uint16))), f"{fam['name']} m={m}: != M=1 GEMV"
            else:
                want = tile_radix.matmul(tile_radix.raw_resident(bits[e]), _mx(x), m, (m, R), mma=mma)
                mx.eval(want)
                assert np.array_equal(got, np.array(want.view(mx.uint16))), f"{fam['name']} m={m} {mma}: != tile"


@pytest.mark.parametrize("C", [2560, 768, 1792, 1664, 384, 320, 1408, 256])
def test_fp32_sums_within_the_float64_bound_and_ragged_rows(C):
    """A record of 40 rows per expert (not a multiple of 16: the last tile's
    rows clamp and are stored nowhere), every expert at m rows, out32; rows
    ending in a paired 512-lane tail (2560) and in 24-lane tails (768: the
    whole row, Qwen3-30B-A3B's down; 1792 and 1664 after a full block); two
    rows' 257..384-lane tails at 24 lanes a thread (384: Marco-Nano-Instruct's
    down; 320; 1408 after a full block), and a 256-lane tail on the paired
    32-lane form."""
    rng = np.random.default_rng(41)
    S, R = 5, 40
    bits = _weights((S, R, C), 7)
    res, twin = _record(bits)
    tail = C % 1024 or 1024
    assert res["t24"] == (512 < tail <= 768) and res["pair"] == (tail <= 512)
    assert res["t24p"] == (256 < tail <= 384) and twin["t24p"] == res["t24p"]
    W = _f32(bits).astype(np.float64)
    for m, mma in [(1, None), (2, None)] + [(m, b) for m in (3, 32) for b in BACKENDS]:
        x = _bf16_of_f32(rng.standard_normal((S * m, C)).astype(np.float32))
        ch = _chunks([(e, e * m, m) for e in range(S)], S)
        y = xr.rows_launch(res, _mx(x), ch, ch, nch=S, out_rows=S * m, mma=mma, out32=True)
        yt = xr.rows_launch(twin, _mx(x), ch, ch, nch=S, out_rows=S * m, mma=mma, out32=True)
        mx.eval(y, yt)
        y = np.array(y)
        assert np.array_equal(y.view(np.uint32), np.array(yt).view(np.uint32))
        x64 = _f32(x).astype(np.float64)
        for e in range(S):
            xe = x64[e * m:(e + 1) * m]
            err = np.abs(y[e * m:(e + 1) * m] - xe @ W[e].T) / (2e-6 * (np.abs(xe) @ np.abs(W[e]).T) + 1e-7)
            assert np.all(err <= 1), f"m={m} {mma}: {err.max():.3f} of the bound"
