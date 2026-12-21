"""The coded tied head on the mlx runtime (serving/engine_mlx.py, THE CODED
TIED HEAD): a tied embedding table coded at load with the pack's codec, its
lookup through dense_radix.decode_rows and its head through RadixLinear.
Dispatches Metal kernels and needs the native encoder, so the module skips
on a box without either; the policy and the accounting's arithmetic are
plain Python and run everywhere mlx imports.

  - the lookup is the raw table's rows bit for bit, at any ids (repeats, the
    last row, a 2D batch);
  - the head is the radix GEMV over the table (M = 1: gemv_radix_step's
    bits) and within bf16 rounding of the raw table's mx.matmul;
  - the round trip is checked before the raw table is dropped, and a table
    the codec would expand stays raw;
  - the decode-read walk counts the coded table's bytes, not the raw one's;
  - the policy: unset = the measured families, 1 = every tied model, 0 = none.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from drinkme.serving import engine_mlx  # noqa: E402


def _bf16_of_f32(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def test_the_policy_reads_the_env_then_the_families():
    assert engine_mlx.coded_head_on("qwen3_moe", "") is True
    assert engine_mlx.coded_head_on("qwen3", "") is False
    assert engine_mlx.coded_head_on("qwen3", "1") is True
    assert engine_mlx.coded_head_on("qwen3_moe", "0") is False
    with pytest.raises(ValueError, match=engine_mlx.CODED_HEAD_ENV):
        engine_mlx.coded_head_on("qwen3_moe", "yes")


needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="dispatches Metal kernels")


def _native():
    from drinkme.codec import radix_native

    return radix_native.available()


class _Args:
    tie_word_embeddings = True


class _Inner(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.embed_tokens = emb


class _Model(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.model = _Inner(emb)
        self.args = _Args()


def _table(V, H, seed):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((V, H)) * 0.02
    w[rng.random((V, H)) < 0.01] *= 30.0
    return _bf16_of_f32(w)


@needs_metal
@pytest.mark.parametrize("V, H", [(3000, 1024), (517, 2048), (1031, 768)])
def test_the_coded_table_is_the_raw_table(V, H):
    if not _native():
        pytest.skip("no native radix encoder (a C++ compiler) on this machine")
    from drinkme import arms_mlx
    from drinkme.metal import dense_radix, gemv_radix

    bits = _table(V, H, V)
    emb = nn.Embedding(V, H)
    emb.weight = mx.array(bits).view(mx.bfloat16)
    model = _Model(emb)
    raw_reads = arms_mlx.decode_read_bytes(model)
    coded = engine_mlx.code_tied_head(model, "sip")
    assert coded is not None and model.model.embed_tokens is coded
    assert arms_mlx.head_route(model) == "radix"
    # the lookup: the table's rows, bit for bit, whatever the ids' shape
    rng = np.random.default_rng(1)
    for ids in (np.array([[0, V - 1, 5, 5, 17]], np.int32), rng.integers(0, V, (3, 40)).astype(np.int32),
                np.arange(V, dtype=np.int32)[None]):
        got = coded(mx.array(ids))
        mx.eval(got)
        assert got.shape == (*ids.shape, H) and got.dtype == mx.bfloat16
        assert np.array_equal(np.array(got.view(mx.uint16)), bits[ids])
    # the whole table through the row gather equals the dense decode's
    allrows = dense_radix.decode_rows(coded.head._res, mx.arange(V, dtype=mx.uint32))
    dense = dense_radix.decode_dense_resident(coded.head._res)
    mx.eval(allrows, dense)
    assert np.array_equal(np.array(allrows), bits) and np.array_equal(np.array(dense), bits)
    # the head: the M = 1 radix GEMV's bits, within bf16 rounding of the raw table's matmul
    W = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    for seed in range(3):
        h16 = _bf16_of_f32(np.random.default_rng(seed).standard_normal((1, 1, H)).astype(np.float32))
        h = mx.array(h16).view(mx.bfloat16)
        y = coded.as_linear(h)
        step = gemv_radix.gemv_radix_step(coded.head._res, h, (1, 1, V))
        mx.eval(y, step)
        assert y.shape == (1, 1, V)
        assert np.array_equal(np.array(y.view(mx.uint16)), np.array(step.view(mx.uint16)))
        x64 = (h16.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(-1)
        ref = W @ x64
        got = np.array(y.astype(mx.float32)).reshape(-1).astype(np.float64)
        assert np.max(np.abs(got - ref)) <= 2 ** -7 * np.max(np.abs(ref)) + 1e-6
    # a prefill's rows (M > 1) take RadixLinear's routes, also near the raw head
    hm16 = _bf16_of_f32(np.random.default_rng(9).standard_normal((1, 7, H)).astype(np.float32))
    ym = coded.as_linear(mx.array(hm16).view(mx.bfloat16))
    mx.eval(ym)
    refm = (hm16.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(7, H) @ W.T
    assert np.max(np.abs(np.array(ym.astype(mx.float32)).reshape(7, V) - refm)) <= 2 ** -7 * np.max(np.abs(refm)) + 1e-6
    # not a pack tensor: the bench's bit-exact count leaves it out
    assert list(arms_mlx._packed_modules(model)) == []
    # the decode-read walk: the coded table's bytes and one coded row, not the raw table
    reads = arms_mlx.decode_read_bytes(model)
    assert raw_reads["raw_linear_bytes"] == V * H * 2
    assert reads["raw_linear_bytes"] == 0
    assert reads["packed_bytes"] == coded.resident_bytes() < V * H * 2
    assert 0 < reads["embedding_row_bytes"] == coded.row_bytes() < H * 2 + 64


@needs_metal
def test_a_table_the_codec_would_expand_stays_raw():
    if not _native():
        pytest.skip("no native radix encoder (a C++ compiler) on this machine")
    from drinkme import arms_mlx

    V, H = 512, 1024
    bits = np.random.default_rng(3).integers(0, 1 << 16, (V, H), dtype=np.uint16)  # incompressible
    bits[(bits & 0x7F80) == 0x7F80] = 0   # no inf / NaN patterns
    emb = nn.Embedding(V, H)
    emb.weight = mx.array(bits).view(mx.bfloat16)
    model = _Model(emb)
    assert engine_mlx.code_tied_head(model, "sip") is None
    assert model.model.embed_tokens is emb
    assert arms_mlx.head_route(model) is None
