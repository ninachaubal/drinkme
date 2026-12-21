"""serving/fusion.py and serving/fusion_kernels.py: the fused decode kernels.

On the CPU lane the kernels run under the Triton interpreter (TRITON_INTERPRET=1,
in a subprocess: the interpreter is chosen when triton is imported), which
pins what each kernel computes against the transformers forward it replaces,
not how a GPU compiler schedules it: the GPU tests at the bottom run the same
comparisons on the device, and bench/moe_agreement.py is the model-level gate.
"""

import os
import subprocess
import sys
import types

import pytest
import torch

import drinkme
from drinkme.serving import fusion
from tests.torch_refs import torch_reference

GPU = torch.cuda.is_available()


def _interp(script: str, timeout: int = 900) -> list[list[str]]:
    pytest.importorskip("triton")
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    for k in fusion.ENV.values():
        env.pop(k, None)
    r = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]


# ------------------------------------------------------------------ norm ---

NORM_SCRIPT = r'''
import importlib
import torch
from drinkme.serving import fusion, fusion_kernels as fk

torch.manual_seed(0)
MODS = {"Qwen3RMSNorm": "qwen3", "Qwen3MoeRMSNorm": "qwen3_moe", "Qwen2RMSNorm": "qwen2",
        "Qwen3_5RMSNorm": "qwen3_5", "Qwen3_5MoeRMSNorm": "qwen3_5_moe",
        "Qwen3_5RMSNormGated": "qwen3_5", "Qwen3_5MoeRMSNormGated": "qwen3_5_moe"}
FORMS = {"plain": fk.NORM_PLAIN, "centered": fk.NORM_CENTERED, "gated": fk.NORM_GATED}


def err(a, b, dtype):
    """fp32: the largest relative difference; bf16: the largest difference in
    units of the bf16 spacing at |b|."""
    a, b = a.float(), b.float()
    if dtype == torch.float32:
        return ((a - b).abs() / b.abs().clamp_min(1e-30)).max().item()
    return ((a - b).abs() / (b.abs().clamp_min(2.0 ** -126) * 2.0 ** -7)).max().item()


for cls_name, mod_name in MODS.items():
    m = importlib.import_module(f"transformers.models.{mod_name}.modeling_{mod_name}")
    cls = getattr(m, cls_name)
    form = fusion.NORM_CLASSES[cls_name]
    for dtype in (torch.float32, torch.bfloat16):
        for D in (128, 2048, 1000):
            mod = cls(D, eps=1e-6)
            with torch.no_grad():
                mod.weight.copy_(torch.randn(D) * 0.3 + (0.0 if form == "centered" else 1.0))
            mod = mod.to(dtype)
            # a contiguous [T, D] input and q_norm's strided [T, H, D] view (every
            # other head-width slice of a [T, H, 2D] projection)
            cases = {"rows": (torch.randn(3, D) * 4).to(dtype),
                     "strided": (torch.randn(2, 4, 2 * D) * 4).to(dtype)[..., :D]}
            for name, x in cases.items():
                gate = (torch.randn(x.shape) * 2).to(dtype) if form == "gated" else None
                with torch.no_grad():
                    if gate is None:
                        ref = mod(x)
                        got = fk.rmsnorm(x, mod.weight, fusion._eps(mod), FORMS[form],
                                         out_dtype=ref.dtype if form == "plain" else None)
                    else:
                        ref = mod(x.reshape(-1, D), gate.reshape(-1, D)).view(x.shape)
                        got = fk.rmsnorm(x.reshape(-1, D), mod.weight, fusion._eps(mod), FORMS[form],
                                         gate=gate.reshape(-1, D)).view(x.shape)
                print("CASE", cls_name, str(dtype)[6:], D, name, got.dtype == ref.dtype and got.shape == ref.shape,
                      err(got, ref, dtype))
# a layout the kernel does not read: rmsnorm refuses (the forward falls back)
x = torch.randn(4, 8).to(torch.bfloat16).t()
print("CASE refuse - - -", fk.rmsnorm(x, torch.ones(4, dtype=torch.bfloat16), 1e-6, fk.NORM_PLAIN) is None, 0.0)
'''


def test_fused_rmsnorm_matches_each_class_under_the_interpreter():
    """fusion_kernels.rmsnorm against each NORM_CLASSES class's own forward,
    contiguous rows and a strided q_norm view, three widths (one not a power
    of two). In fp32 (no rounding to bf16 anywhere in the chain) within
    1e-5: the form, the weight's use and the gate are each class's. In bf16
    within 2 ulps (3 for the gated form): the interpreter rounds fp32 to
    bf16 toward zero where torch and the device round to nearest (the GPU
    test below holds the device to one ulp), and the chain rounds twice
    (three times)."""
    cases = _interp(NORM_SCRIPT)
    assert len(cases) == len(fusion.NORM_CLASSES) * 2 * 3 * 2 + 1, cases
    assert all(c[-2] == "True" for c in cases), [c for c in cases if c[-2] != "True"]
    # the gated form rounds three times
    bad = [c for c in cases if float(c[-1]) > (1e-5 if c[1] == "float32" else 3.0 if "Gated" in c[0] else 2.0)]
    assert not bad, bad


def test_rows_view_folds_two_leading_strides():
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    from drinkme.serving.fusion_kernels import _rows_view  # noqa: PLC0415 — imports triton

    x = torch.empty(2, 4, 256)[..., :128]
    assert _rows_view(x) == (8, 4, 4 * 256, 256)
    assert _rows_view(torch.empty(3, 128)) == (3, 3, 0, 128)
    assert _rows_view(torch.empty(1, 1, 128)) == (1, 1, 0, 128)
    assert _rows_view(torch.empty(8, 4).t()) is None
    # three leading dims fold when the outer two do
    y = torch.empty(2, 3, 4, 256)[..., :128]
    assert _rows_view(y) == (24, 4, 4 * 256, 256)
    z = torch.empty(2, 6, 4, 256)[:, :3, :, :128]  # the outer two do not fold
    assert _rows_view(z) is None


# ----------------------------------------------------------------- route ---

class _Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(8))
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return x


def _tree():
    root = torch.nn.Module()
    norm_cls = type("Qwen3RMSNorm", (_Norm,), {})
    root.a = norm_cls()
    root.b = norm_cls()
    root.c = torch.nn.Linear(2, 2)
    return root


def test_wanted_reads_the_knob_and_the_target(monkeypatch):
    from drinkme.codec import radix_schedule

    for name in fusion.FUSIONS:
        monkeypatch.delenv(fusion.ENV[name], raising=False)
        for arch in ("gfx1151", "gfx1102", "NVIDIA L4"):
            monkeypatch.setattr(radix_schedule, "_arch", lambda a=arch: a)
            assert fusion.wanted(name, "cuda") == (arch in fusion.DEFAULTS[name])
        assert not fusion.wanted(name, "cpu")
        monkeypatch.setenv(fusion.ENV[name], "1")
        assert fusion.wanted(name, "cuda") and not fusion.wanted(name, "cpu")
        monkeypatch.setenv(fusion.ENV[name], "0")
        assert not fusion.wanted(name, "cuda")
        monkeypatch.setenv(fusion.ENV[name], "yes")
        with pytest.raises(ValueError):
            fusion.wanted(name, "cuda")


def test_route_binds_on_an_accelerator_and_unbinds_when_off(monkeypatch, capsys):
    tree = _tree()
    monkeypatch.setenv(fusion.ENV["norm"], "1")
    assert fusion.route(tree, "cuda") == ["norm"]
    assert tree.a.forward.__func__ is fusion.fused_norm_forward
    assert "c" not in [n for n, m in tree.named_modules() if "forward" in m.__dict__]
    assert "[drinkme] fused: norm (2 x)" in capsys.readouterr().out
    # idempotent
    assert fusion.route(tree, "cuda") == ["norm"]
    capsys.readouterr()
    # flag off: transformers' forward again, nothing left on the instance
    monkeypatch.setenv(fusion.ENV["norm"], "0")
    assert fusion.route(tree, "cuda") == []
    assert "forward" not in tree.a.__dict__ and "forward" not in tree.b.__dict__
    assert capsys.readouterr().out == ""


def test_route_binds_nothing_on_the_cpu(monkeypatch):
    tree = _tree()
    monkeypatch.setenv(fusion.ENV["norm"], "1")
    assert fusion.route(tree, "cpu") == []
    assert "forward" not in tree.a.__dict__


def test_route_on_a_stub_tree():
    assert fusion.route(object(), "cuda") == []


def test_the_routing_record_names_the_fusions_only_when_any_ran(monkeypatch):
    """kernel_route.route_kernels writes "fused" (the names joined by "+")
    when fusion.route bound any, and nothing when none: a record without it
    is the record as before the fusions. describe() says it too."""
    from drinkme.serving import kernel_route

    monkeypatch.setattr(kernel_route.sdpa, "route", lambda device: True)
    monkeypatch.setattr(kernel_route, "_install_narrow", lambda model, device: (True, 0))
    monkeypatch.setattr(kernel_route, "_install_stock_gemv", lambda model, device: ("triton", "twin"))
    monkeypatch.setattr(kernel_route.deltanet, "route", lambda model, device: "none")
    monkeypatch.setattr(kernel_route.deltanet_conv, "route", lambda model, device: "none")
    monkeypatch.setattr(kernel_route.fusion, "route", lambda model, device: ["norm", "attn"])
    rec = kernel_route.route_kernels(object(), "cuda")
    assert rec["fused"] == "norm+attn" and kernel_route.describe(rec).endswith(", fused norm+attn")
    monkeypatch.setattr(kernel_route.fusion, "route", lambda model, device: [])
    rec = kernel_route.route_kernels(object(), "cuda")
    assert "fused" not in rec and "fused" not in kernel_route.describe(rec)


def test_bound_forward_on_cpu_tensors_is_the_class_forward(monkeypatch):
    """A bound module handed a CPU tensor (a CPU tree routed for the
    accelerator, a test) runs its class's forward, bit for bit."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated

    torch.manual_seed(1)
    norm, gated = Qwen3_5RMSNorm(64), Qwen3_5RMSNormGated(64)
    x, g = torch.randn(3, 64).to(torch.bfloat16), torch.randn(3, 64).to(torch.bfloat16)
    want, want_g = norm.to(torch.bfloat16)(x), gated.to(torch.bfloat16)(x, g)
    for m in (norm, gated):
        m.forward = types.MethodType(fusion.fused_norm_forward, m)
    assert torch.equal(norm(x), want) and torch.equal(gated(x, g), want_g)


# ------------------------------------------------------------- GPU lane ---

@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
def test_fused_rmsnorm_on_the_device_within_one_ulp():
    """Each NORM_CLASSES class at decode and prefill row counts on the
    device: the fused kernel within one bf16 ulp of the class's forward
    (two for the gated form), and each row of an 8-row call bitwise the
    same row alone."""
    import importlib

    mods = {"Qwen3MoeRMSNorm": "qwen3_moe", "Qwen3RMSNorm": "qwen3", "Qwen3_5MoeRMSNorm": "qwen3_5_moe",
            "Qwen3_5MoeRMSNormGated": "qwen3_5_moe"}
    torch.manual_seed(2)
    for cls_name, mod_name in mods.items():
        cls = getattr(importlib.import_module(f"transformers.models.{mod_name}.modeling_{mod_name}"), cls_name)
        gated = fusion.NORM_CLASSES[cls_name] == "gated"
        for D in (128, 2048, 4096):
            mod = cls(D, eps=1e-6)
            with torch.no_grad():
                mod.weight.copy_(torch.randn(D) * 0.3 + 1.0)
            mod = mod.to("cuda", torch.bfloat16)
            for T in (1, 8, 512):
                x = (torch.randn(T, D, device="cuda") * 4).to(torch.bfloat16)
                g = (torch.randn(T, D, device="cuda") * 2).to(torch.bfloat16) if gated else None
                with torch.no_grad():
                    ref = mod(x) if g is None else mod(x, g)
                    mod.forward = types.MethodType(fusion.fused_norm_forward, mod)
                    got = mod(x) if g is None else mod(x, g)
                    one = mod(x[:1]) if g is None else mod(x[:1], g[:1])
                    del mod.forward
                spacing = ref.float().abs().clamp_min(2.0 ** -126) * 2.0 ** -7
                # one ulp, two for the gated form (an ulp in the normed row carried
                # through two more roundings)
                bound = 2.0 if gated else 1.0
                assert ((got.float() - ref.float()).abs() / spacing).max().item() <= bound, (cls_name, D, T)
                assert torch.equal(got[:1], one), (cls_name, D, T)


# ------------------------------------------------------------- attention ---

def _attn_module(family: str, device="cpu", dtype=torch.float32, D=None):
    """A transformers attention module of `family` at toy size, its rotary,
    and its config (random weights; norms centred on their form's identity)."""
    torch.manual_seed(3)
    if family == "qwen3_moe":
        from transformers import Qwen3MoeConfig
        from transformers.models.qwen3_moe import modeling_qwen3_moe as M

        cfg = Qwen3MoeConfig(hidden_size=256, num_attention_heads=8, num_key_value_heads=2, head_dim=D or 64,
                             num_hidden_layers=1, vocab_size=64, num_experts=4, num_experts_per_tok=2,
                             moe_intermediate_size=32)
        att, rot = M.Qwen3MoeAttention(cfg, 0), M.Qwen3MoeRotaryEmbedding(cfg)
        centre = 1.0
    else:
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

        cfg = Qwen3_5MoeTextConfig(hidden_size=256, num_attention_heads=8, num_key_value_heads=2, head_dim=D or 64,
                                   num_hidden_layers=2, vocab_size=64, num_experts=4, num_experts_per_tok=2,
                                   moe_intermediate_size=32, layer_types=["full_attention"] * 2)
        att, rot = M.Qwen3_5MoeAttention(cfg, 0), M.Qwen3_5MoeTextRotaryEmbedding(cfg)
        centre = 0.0
    cfg._attn_implementation = "sdpa"
    for p in att.parameters():
        p.data.normal_(0, 0.05)
    att.q_norm.weight.data.normal_(centre, 0.1)
    att.k_norm.weight.data.normal_(centre, 0.1)
    return att.to(device, dtype).eval(), rot.to(device), cfg


def test_attn_route_binds_supported_classes(monkeypatch):
    att, _rot, _cfg = _attn_module("qwen3_moe")
    att5, _rot5, _cfg5 = _attn_module("qwen3_5_moe")
    tree = torch.nn.Module()
    tree.a, tree.b = att, att5
    monkeypatch.setenv(fusion.ENV["attn"], "1")
    monkeypatch.setenv(fusion.ENV["norm"], "0")
    assert "attn" in fusion.route(tree, "cuda")
    assert att.forward.__func__ is fusion.fused_attention_forward
    assert att5.forward.__func__ is fusion.fused_attention_forward
    monkeypatch.setenv(fusion.ENV["attn"], "0")
    fusion.route(tree, "cuda")
    assert "forward" not in att.__dict__ and "forward" not in att5.__dict__


def test_attn_not_bound_where_the_kernels_do_not_fit():
    att, _rot, _cfg = _attn_module("qwen3_moe", D=48)  # not a power of two
    assert not fusion._attn_supported(att)
    att, _rot, cfg = _attn_module("qwen3_moe")
    assert fusion._attn_supported(att)
    att.sliding_window = 128  # read only where the config uses it
    assert fusion._attn_supported(att)
    cfg.use_sliding_window = True
    assert not fusion._attn_supported(att)


def test_fused_attention_on_cpu_tensors_is_the_class_forward():
    """The bound forward handed CPU tensors runs the class's forward with
    the same cache: the same output and the same cache contents."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    from transformers import DynamicCache

    for family in ("qwen3_moe", "qwen3_5_moe"):
        att, rot, cfg = _attn_module(family)
        x = torch.randn(1, 5, 256)
        pe = rot(x, torch.arange(5)[None])
        c1, c2 = DynamicCache(config=cfg), DynamicCache(config=cfg)
        want, _ = att(x, pe, None, past_key_values=c1)
        att.forward = types.MethodType(fusion.fused_attention_forward, att)
        got, _ = att(x, pe, None, past_key_values=c2)
        xt = torch.randn(1, 1, 256)
        pt = rot(xt, torch.tensor([[5]]))
        got1, _ = att(xt, pt, None, past_key_values=c2)
        del att.forward
        want1, _ = att(xt, pt, None, past_key_values=c1)
        assert torch.equal(got, want) and torch.equal(got1, want1)
        assert torch.equal(c1.layers[0].keys, c2.layers[0].keys)


def test_kv_target_adopts_a_dynamic_layer_once_and_grows_it():
    """A DynamicLayer's keys / values become views of a buffer with spare
    rows: adopted once (one copy), written in place after, the views'
    length the layer's; a crop keeps the buffer; past its capacity it grows."""
    from transformers.cache_utils import DynamicLayer

    layer = DynamicLayer()
    k0, v0 = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    layer.update(k0, v0)
    kb, vb, pos, counter, done = fusion._kv_target(layer)
    assert pos == 5 and counter is None and kb.shape == (2, 5 + fusion.KV_SPARE, 8)
    assert torch.equal(kb[:, :5], k0[0]) and torch.equal(vb[:, :5], v0[0])
    kb[:, 5], vb[:, 5] = 1.0, 2.0
    done()
    assert layer.keys.shape == (1, 2, 6, 8) and layer.get_seq_length() == 6
    assert float(layer.keys[0, 0, 5, 0]) == 1.0 and float(layer.values[0, 1, 5, 7]) == 2.0
    kb2, _vb2, pos2, _c, done2 = fusion._kv_target(layer)
    assert pos2 == 6 and kb2.data_ptr() == kb.data_ptr()  # no second copy
    done2()
    layer.crop(-3)
    _kb3, _vb3, pos3, _c, _d = fusion._kv_target(layer)
    assert pos3 == 4 and _kb3.data_ptr() == kb.data_ptr()
    # full: grows by half the length (at least KV_SPARE rows), the rows kept
    layer.keys = layer.values = torch.randn(1, 2, 600, 8)
    kb4, _vb4, pos4, _c, _d = fusion._kv_target(layer)
    assert pos4 == 600 and kb4.shape[1] == 900 and torch.equal(kb4[:, :600], layer.keys[0])


def test_kv_target_on_a_live_static_layer_and_refusals():
    from transformers.cache_utils import DynamicSlidingWindowLayer

    from drinkme.serving.kvcache import LiveStaticLayer

    layer = LiveStaticLayer(max_cache_len=8)
    layer.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    kb, vb, pos, counter, done = fusion._kv_target(layer)
    assert pos == 3 and counter is layer.cumulative_length and kb.data_ptr() == layer.keys.data_ptr()
    done()
    assert layer.live == 4
    layer.live = 8
    assert fusion._kv_target(layer) is None  # full
    layer.live, layer.whole = 4, True
    assert fusion._kv_target(layer) is None  # a captured step
    assert fusion._kv_target(DynamicSlidingWindowLayer(sliding_window=4)) is None
    assert fusion._kv_target(LiveStaticLayer(max_cache_len=8)) is None  # not yet written


ATTN_SCRIPT = r'''
import torch
from drinkme.serving import fusion_kernels as fk

torch.manual_seed(0)
# qk_rope_cache in fp32 against the chain it replaces (fp32: no bf16 rounding,
# which the interpreter does toward zero): the PLAIN and CENTERED norms, full
# and partial rotary, strided heads, the cache row, the counter
for norm, RD in ((fk.NORM_PLAIN, 64), (fk.NORM_CENTERED, 16)):
    Hq, Hkv, D, pos = 4, 2, 64, 3
    qp = torch.randn(Hq, 2 * D)
    q, k, v = qp[:, :D], torch.randn(Hkv, D), torch.randn(Hkv, D)
    qw, kw = torch.randn(D) * 0.1 + (1.0 - norm), torch.randn(D) * 0.1 + (1.0 - norm)
    cos, sin = torch.randn(RD), torch.randn(RD)
    kb, vb = torch.zeros(Hkv, 8, D), torch.zeros(Hkv, 8, D)
    counter = torch.zeros((), dtype=torch.int64)
    out = fk.qk_rope_cache(q, k, v, qw, kw, 1e-6, norm, cos, sin, kb, vb, pos, counter)

    def ref(x, w):
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        h = h * (1 + w) if norm == fk.NORM_CENTERED else w * h
        r, p = h[..., :RD], h[..., RD:]
        rot = torch.cat([-r[..., RD // 2:], r[..., :RD // 2]], -1)
        return torch.cat([r * cos + rot * sin, p], -1)

    e = max((out - ref(q, qw)).abs().max().item(), (kb[:, pos] - ref(k, kw)).abs().max().item())
    print("CASE qk", norm, RD, e < 1e-5, torch.equal(vb[:, pos], v), int(counter) == pos + 1,
          float(kb[:, :pos].abs().sum()) == 0.0)
# attn_decode in fp32 against fp64 softmax attention: one split, several, gated
for Hq, Hkv, D, L in ((8, 2, 64, 40), (8, 2, 64, 700)):
    q = torch.randn(Hq, D)
    kb, vb = torch.randn(Hkv, L + 3, D), torch.randn(Hkv, L + 3, D)
    gate = torch.randn(Hq, 2 * D)[:, D:]
    K = kb[:, :L].double().repeat_interleave(Hq // Hkv, 0)
    V = vb[:, :L].double().repeat_interleave(Hq // Hkv, 0)
    ref = torch.einsum("hn,hnd->hd", (torch.einsum("hd,hnd->hn", q.double(), K) * D ** -0.5).softmax(-1), V)
    for g in (None, gate):
        o = fk.attn_decode(q, kb, vb, L, D ** -0.5, g)
        want = ref if g is None else ref * torch.sigmoid(g.double())
        print("CASE attn", L, "gated" if g is not None else "plain", (o.double() - want).abs().max().item() < 1e-4,
              True, True, True)
'''


def test_attention_kernels_under_the_interpreter():
    """qk_rope_cache (norm, rotary, cache write, counter) and attn_decode
    (one split, several splits merged, the gate) against their references
    in fp32 under the interpreter."""
    cases = _interp(ATTN_SCRIPT)
    assert len(cases) == 2 + 4, cases
    bad = [c for c in cases if "False" in c]
    assert not bad, bad


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
@torch.no_grad()
def test_fused_attention_on_the_device():
    """The fused step against the class's forward over the bench's
    DynamicCache and serve's LiveStaticCache, bf16, both families, a prompt
    and then 20 one-token steps: the cache it writes is the class's (keys
    within one ulp, values bitwise; the length, the live int and the
    device counter advanced alike), its output within a few bf16 ulps of
    the class's (its attention keeps fp32 where SDPA's math path rounds
    scores and weights to bf16)."""
    from transformers import DynamicCache

    from drinkme.serving.kvcache import LiveStaticCache

    for family, D in (("qwen3_moe", 128), ("qwen3_5_moe", 256)):
        att, rot, cfg = _attn_module(family, "cuda", torch.bfloat16, D=D)
        for kind in ("dynamic", "live"):
            T0 = 300 if kind == "dynamic" else 7

            def mk():
                return DynamicCache(config=cfg) if kind == "dynamic" else LiveStaticCache(config=cfg,
                                                                                           max_cache_len=T0 + 30)
            ref, fus = mk(), mk()
            x = torch.randn(1, T0, 256, device="cuda").to(torch.bfloat16)
            pe = rot(x, torch.arange(T0, device="cuda")[None])
            att(x, pe, None, past_key_values=ref)
            att(x, pe, None, past_key_values=fus)
            for t in range(20):
                xt = torch.randn(1, 1, 256, device="cuda").to(torch.bfloat16)
                pt = rot(xt, torch.tensor([[T0 + t]], device="cuda"))
                want, _ = att(xt, pt, None, past_key_values=ref)
                att.forward = types.MethodType(fusion.fused_attention_forward, att)
                got, _ = att(xt, pt, None, past_key_values=fus)
                del att.forward
                rel = (got.float() - want.float()).abs().max() / want.float().abs().max()
                assert rel < 2e-2, (family, kind, t, float(rel))
            lr, lf = ref.layers[0], fus.layers[0]
            n = T0 + 20
            if kind == "live":
                assert lr.live == lf.live == n and int(lr.cumulative_length) == int(lf.cumulative_length) == n
            else:
                assert lr.keys.shape[2] == lf.keys.shape[2] == n
            kr, kf = lr.keys[:, :, :n].float(), lf.keys[:, :, :n].float()
            # within an ulp of each head row's largest element (the rotary's
            # sum cancels, so a per-element ulp is no measure), most bitwise
            scale = kr.abs().amax(-1, keepdim=True) * 2.0 ** -7
            assert ((kf - kr).abs() / scale).max() <= 1.0, (family, kind)
            assert (kf == kr).float().mean() >= 0.95, (family, kind)
            assert torch.equal(lf.values[:, :, :n], lr.values[:, :, :n])


# ------------------------------------------------------------------- moe ---

ROUTER_SCRIPT = r'''
import types
import torch
from drinkme.serving import fusion_kernels as fk
from drinkme.serving.moe_router import stable_topk_forward

torch.manual_seed(0)
for E, k, norm in ((128, 8, True), (256, 8, True), (60, 4, False)):
    logits = torch.randn(5, E)
    logits[1, 3] = logits[1, 9] = logits[1].max() + 1.0   # an exact tie at the top
    logits[2, :] = 0.25                                    # every expert tied
    wts, ids = fk.router_topk(logits.contiguous(), k, norm)
    r = types.SimpleNamespace(hidden_dim=E, top_k=k, norm_topk_prob=norm, weight=torch.eye(E))
    _l, want_w, want_i = stable_topk_forward(r, logits)
    print("CASE router", E, k, norm, torch.equal(ids, want_i), (wts - want_w).abs().max().item() < 1e-6,
          ids.dtype == want_i.dtype and wts.dtype == want_w.dtype)
'''


def test_router_topk_is_the_stable_route_under_the_interpreter():
    """fusion_kernels.router_topk against moe_router.stable_topk_forward on
    the same fp32 logits: the same experts in the same order at exact ties
    (the lower id first), the same weights renormalized or not."""
    cases = _interp(ROUTER_SCRIPT)
    assert len(cases) == 3, cases
    assert all(c[-3:] == ["True", "True", "True"] for c in cases), cases


ROUTER_NAN_SCRIPT = r'''
import types
import torch
from drinkme.serving import fusion_kernels as fk
from drinkme.serving.moe_router import stable_topk_forward

torch.manual_seed(1)
for E, k, norm in ((128, 8, True), (60, 4, False), (8, 8, True)):
    logits = torch.randn(6, E)
    logits[1, 5] = float("nan")             # one NaN logit: the whole row's probabilities are NaN
    logits[2, E - 1] = float("inf")         # inf - inf
    logits[3, :] = float("-inf")            # -inf - -inf
    logits[4, :] = float("nan")
    wts, ids = fk.router_topk(logits.contiguous(), k, norm)
    r = types.SimpleNamespace(hidden_dim=E, top_k=k, norm_topk_prob=norm, weight=torch.eye(E))
    _l, want_w, want_i = stable_topk_forward(r, logits)
    finite = [0, 5]
    bad = [1, 2, 3, 4]
    print("CASE nan", E, k, norm,
          bool((ids >= 0).all() and (ids < E).all()),
          torch.equal(ids, want_i),
          torch.equal(ids[bad], torch.arange(k).expand(len(bad), k)),
          bool(torch.isnan(wts[bad]).all() and torch.isnan(want_w[bad]).all()),
          (wts[finite] - want_w[finite]).abs().max().item() < 1e-6)
'''


def test_router_topk_keeps_a_nan_row_in_bounds_under_the_interpreter():
    """A NaN or infinite router logit makes its row's probabilities NaN,
    which equal no maximum. The kernel must still pick ids below E (an id
    past E is an out-of-bounds read in every expert kernel): experts
    0..k-1 with NaN weights, as moe_router.stable_topk_forward's stable
    sort gives, while the finite rows of the same call keep the stable
    route's experts and weights."""
    cases = _interp(ROUTER_NAN_SCRIPT)
    assert len(cases) == 3, cases
    assert all(c[-5:] == ["True"] * 5 for c in cases), cases


EXPERTS_SCRIPT = r'''
import numpy as np
import torch
from tests.test_moe_experts import _packs, _skeleton_experts
from drinkme.codec import radix_ops
from drinkme.codec.swap import make_experts, to_device_radix, to_device_twin

E, H, I, k = 6, 512, 64, 2
ROW = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=False)
g = torch.Generator().manual_seed(4)
bf = lambda u, s: torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16).view(*s)
silu = lambda v: v / (1 + torch.exp(-v))
# the kernels directly, with and without the shared slot (record slot E), in
# fp32 (no bf16 rounding, which the interpreter does toward zero) against the
# formula in float64; the twin of the same launch bitwise the radix record
for shared in (False, True):
    S = E + int(shared)
    packs, (gu, dn) = _packs(S, H, I, seed=7)
    rec = {p: {**to_device_radix(packs[p], "cpu"), "rx_launch": ROW} for p in packs}
    Wgu, Wdn = bf(gu, (S, 2 * I, H)), bf(dn, (S, H, I))
    tw = {"gate_up_proj": {**to_device_twin(Wgu.reshape(-1, H), (3, 8), "cpu"), "rx_launch": ROW},
          "down_proj": {**to_device_twin(Wdn.reshape(-1, I), (3, 8), "cpu"), "rx_launch": ROW}}
    for T in (1, 3):
        x = torch.randn(T, H, generator=g) * 0.5
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).contiguous()
        w = torch.softmax(torch.randn(T, k, generator=g), -1)
        sg = torch.randn(T, generator=g) if shared else None
        outs = []
        for r in (rec, tw):
            h = radix_ops.experts_gate_up(r["gate_up_proj"], x, ids, k, I, E, shared, torch.float32)
            outs.append(radix_ops.experts_down(r["down_proj"], h, ids, w, sg, k, H, E, torch.float32))
        ref = torch.zeros(T, H, dtype=torch.float64)
        for t in range(T):
            slots = [(int(e), float(w[t, s])) for s, e in enumerate(ids[t])]
            if shared:
                slots.append((E, float(torch.sigmoid(sg[t].double()))))
            for e, wt in slots:
                gg = Wgu[e, :I].double() @ x[t].double()
                uu = Wgu[e, I:].double() @ x[t].double()
                ref[t] += wt * (Wdn[e].double() @ (silu(gg) * uu))
        rel = ((outs[0].double() - ref).abs().max() / ref.abs().max()).item()
        print("CASE kernels", shared, T, rel < 1e-5, torch.equal(outs[0], outs[1]))
# the module: fused and unfused decode routes of one CompressedExperts (fp32 x)
packs, _ = _packs(E, H, I)
comp = make_experts(_skeleton_experts(E, H, I, k), packs, "cpu")
for p in comp.records().values():
    p["rx_launch"] = ROW
for T in (1, 4):
    x = torch.randn(T, H, generator=g) * 0.5
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.softmax(torch.randn(T, k, generator=g), -1)
    unf = comp._forward(x, ids, w, "decode")
    comp.fused = True
    fus = comp._forward(x, ids, w, "decode")
    del comp.fused
    rel = ((fus - unf).abs().max() / unf.abs().max()).item()
    print("CASE module", comp.fusable(), T, rel < 1e-5, fus.dtype == unf.dtype and fus.shape == unf.shape)
'''


def test_fused_experts_under_the_interpreter():
    """radix_ops.experts_gate_up / experts_down (fp32: the formula, in the
    interpreter's rounding-free dtype) against act(gate) * up, down and
    the weighted slot sum in float64, the shared expert as slot k+1 at
    record slot E weighted by sigmoid of its gate; the twin of the same
    launch bitwise the radix record; and CompressedExperts' fused decode
    route against its unfused one."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    src = os.path.dirname(os.path.dirname(os.path.abspath(drinkme.__file__)))
    root = os.path.dirname(src)
    env = dict(os.environ, TRITON_INTERPRET="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([src, root, os.environ.get("PYTHONPATH", "")]))
    env.pop("DRINKME_RADIX_DECODER", None)
    r = subprocess.run([sys.executable, "-c", EXPERTS_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=1200, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    cases = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("CASE ")]
    assert len(cases) == 4 + 2, r.stdout
    assert all(c[-2:] == ["True", "True"] for c in cases), cases
    assert all(c[1] == "True" for c in cases if c[0] == "module"), cases


def test_moe_route_binds_routers_and_fusable_experts(monkeypatch):
    """The router's forward becomes the fused one and back to the stable
    one (never transformers' topk); a fusable CompressedExperts is marked,
    one that is not is left alone, and unrouting clears the mark."""
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    from tests.test_moe_experts import _packs, _skeleton_experts

    from drinkme.codec.swap import make_experts
    from drinkme.serving.moe_router import stable_topk_forward

    tree = torch.nn.Module()
    tree.config = types.SimpleNamespace(model_type="qwen3_moe")
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

    tree.router = Qwen3MoeTopKRouter(Qwen3MoeConfig(hidden_size=32, num_experts=4, num_experts_per_tok=2))
    packs, _ = _packs()
    tree.ok = make_experts(_skeleton_experts(), packs, "cpu")
    for p in tree.ok.records().values():
        p["rx_launch"] = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=False)
    tree.split = make_experts(_skeleton_experts(), packs, "cpu")
    for p in tree.split.records().values():
        p["rx_launch"] = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=False)
    tree.split.act_fn = torch.nn.GELU()  # not the SiLU the fused gate computes
    monkeypatch.setenv(fusion.ENV["moe"], "1")
    assert "moe" in fusion.route(tree, "cuda")
    assert tree.router.forward.__func__ is fusion.fused_router_forward
    assert tree.ok.fused and not tree.split.fused
    monkeypatch.setenv(fusion.ENV["moe"], "0")
    fusion.route(tree, "cuda")
    assert tree.router.forward.__func__ is stable_topk_forward
    assert not tree.ok.fused and "fused" not in tree.ok.__dict__


def test_experts_fusable_wants_one_program_per_row():
    pytest.importorskip("triton")  # radix_ops / fusion_kernels import it; a Mac has none
    from drinkme.codec import radix_ops

    def rec(tiles):
        return {"C": 2048, "block_size": 1024,
                "rx_launch": dict(gemv_tiles=tiles, gemv_warps=1, mc_tiles=tiles, mc_warps=1, mc_scalar=False)}
    assert radix_ops.experts_fusable(rec(0)) and radix_ops.experts_fusable(rec(2))
    assert not radix_ops.experts_fusable(rec(1))  # two programs a row: split-K partials


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
def test_fused_experts_on_the_device():
    """On the device, bf16, the Qwen3-30B-A3B and Qwen3.5-MoE expert shapes
    (a whole-block and an aligned ragged down row), with and without the
    shared slot, T in {1, 3}: the fused decode route bitwise its raw twin at
    the same launches, and within a few bf16 ulps of the unfused route (the
    same roundings; the row sums' order is the fused kernels')."""
    from drinkme.codec import radix_ops
    from drinkme.codec import radix_pack as rp
    from drinkme.codec.swap import to_device_radix, to_device_twin
    from tests.fixtures import realistic_bf16_bits

    import numpy as np

    ROW = dict(gemv_tiles=0, gemv_warps=1, mc_tiles=0, mc_warps=1, mc_scalar=False)
    g = torch.Generator().manual_seed(5)
    for E, H, I, k, shared in ((16, 2048, 768, 8, False), (16, 2048, 512, 8, True)):
        S = E + int(shared)
        gu = realistic_bf16_bits(S * 2 * I, H, seed=1).astype(np.uint16)
        dn = realistic_bf16_bits(S * H, I, seed=2).astype(np.uint16)
        rec = {"gate_up_proj": {**to_device_radix(rp.pack_array_radix(gu, "sip"), "cuda"), "rx_launch": ROW},
               "down_proj": {**to_device_radix(rp.pack_array_radix(dn, "sip"), "cuda"), "rx_launch": ROW}}
        bf = {"gate_up_proj": torch.from_numpy(gu.view(np.int16)).view(torch.bfloat16),
              "down_proj": torch.from_numpy(dn.view(np.int16)).view(torch.bfloat16)}
        tw = {p: {**to_device_twin(bf[p].cuda(), (3, 8), "cuda"), "rx_launch": ROW} for p in bf}
        for T in (1, 3):
            x = (torch.randn(T, H, generator=g) * 0.5).to("cuda", torch.bfloat16)
            ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).cuda()
            w = torch.softmax(torch.randn(T, k, generator=g), -1).to("cuda", torch.bfloat16)
            sg = (torch.randn(T, 1, generator=g)).to("cuda", torch.bfloat16) if shared else None
            outs = []
            for r in (rec, tw):
                h = radix_ops.experts_gate_up(r["gate_up_proj"], x, ids, k, I, E, shared)
                outs.append(radix_ops.experts_down(r["down_proj"], h, ids, w,
                                                   sg.reshape(-1) if shared else None, k, H, E))
            assert torch.equal(outs[0], outs[1]), (E, I, T, shared)
            # the unfused route's ops on the same records
            idx, wt, kk = ids, w, k
            if shared:
                idx = torch.nn.functional.pad(ids, (0, 1), value=E)
                wt = torch.cat([w, torch.sigmoid(sg).to(w.dtype)], 1)
                kk += 1
            flat = idx.reshape(-1).contiguous()
            gu_out = radix_ops.gemv_groups(rec["gate_up_proj"], x, flat, 2 * I, 0 if T == 1 else kk * 2 * I, x.dtype)
            gate, up = gu_out.view(T * kk, 2 * I).chunk(2, dim=-1)
            hh = torch.nn.functional.silu(gate) * up
            y = radix_ops.gemv_groups(rec["down_proj"], hh, flat, H, H, x.dtype)
            want = (y.view(T * kk, H) * wt.reshape(-1, 1)).view(T, kk, H).sum(1).to(x.dtype)
            spacing = want.float().abs().clamp_min(2.0 ** -100) * 2.0 ** -7
            assert ((outs[0].float() - want.float()).abs() / spacing).max() <= 4.0, (E, I, T, shared)


# -------------------------------------------------------------- deltanet ---

def _deltanet_module(device="cpu", dtype=torch.float32, hidden=256):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    cfg = Qwen3_5MoeTextConfig(hidden_size=hidden, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                               num_hidden_layers=2, vocab_size=64, num_experts=4, num_experts_per_tok=2,
                               moe_intermediate_size=32, linear_num_value_heads=8, linear_num_key_heads=4,
                               linear_key_head_dim=32, linear_value_head_dim=32,
                               layer_types=["linear_attention", "full_attention"])
    torch.manual_seed(6)
    dn = M.Qwen3_5MoeGatedDeltaNet(cfg, 0)
    for p in dn.parameters():
        p.data.normal_(0, 0.05)
    dn.A_log.data.uniform_(-1, 1)
    dn.dt_bias.data.normal_(0, 0.5)
    dn.norm.weight.data.normal_(1, 0.1)
    return dn.to(device, dtype).eval(), cfg


def test_deltanet_route_keeps_a_capture_wrapper_and_its_flag(monkeypatch):
    """The route binds the fused forward on a GatedDeltaNet; a capture
    installed over it (serving/mtp.py, which chains to the forward it
    found) is never rebound, still counts as fused, and unrouting turns the
    fusion off through the flag the fused forward reads."""
    from drinkme.serving import mtp

    dn, _cfg = _deltanet_module()
    tree = torch.nn.Module()
    tree.dn = dn
    for name in fusion.FUSIONS:  # the box's defaults aside: deltanet alone
        monkeypatch.setenv(fusion.ENV[name], "1" if name == "deltanet" else "0")
    assert "deltanet" in fusion.route(tree, "cuda")
    assert dn.forward.__func__ is fusion.fused_deltanet_forward and dn._drinkme_fused_dn
    mtp.install_deltanet_capture(tree)
    wrapper = dn.forward
    assert wrapper.__func__ is not fusion.fused_deltanet_forward and fusion._wrapped_ours(dn)
    assert "deltanet" in fusion.route(tree, "cuda")
    assert dn.forward == wrapper
    monkeypatch.setenv(fusion.ENV["deltanet"], "0")
    fusion.route(tree, "cuda")
    assert dn.forward == wrapper and dn._drinkme_fused_dn is False
    # a foreign forward that does not chain to the fused one is left alone and not counted
    dn2, _ = _deltanet_module()
    dn2.forward = lambda *a, **k: None
    tree2 = torch.nn.Module()
    tree2.dn = dn2
    monkeypatch.setenv(fusion.ENV["deltanet"], "1")
    assert fusion.route(tree2, "cuda") == []


def test_fused_deltanet_on_cpu_tensors_is_the_class_forward(monkeypatch):
    from transformers import DynamicCache
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod

    # the pure-torch recurrences: the import binds fla's Triton kernels, which
    # no CPU tensor reaches (tests/test_moe_qwen3_5.py does the same)
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        fn = getattr(mod, name)
        monkeypatch.setattr(mod, name, torch_reference(fn))
    dn, cfg = _deltanet_module()
    x, xt = torch.randn(1, 5, 256), torch.randn(1, 1, 256)
    c1, c2 = DynamicCache(config=cfg), DynamicCache(config=cfg)
    want = [dn(x, cache_params=c1), dn(xt, cache_params=c1)]
    dn.forward = types.MethodType(fusion.fused_deltanet_forward, dn)
    dn._drinkme_fused_dn = True
    got = [dn(x, cache_params=c2), dn(xt, cache_params=c2)]
    assert all(torch.equal(a, b) for a, b in zip(got, want))


DELTANET_SCRIPT = r'''
import torch
import torch.nn.functional as F
from drinkme.serving import fusion_kernels as fk

torch.manual_seed(0)
# fp32 (no bf16 rounding, which the interpreter does toward zero): the conv
# state's shift, the depthwise conv's last output and its silu, the gates,
# against transformers' torch path (causal_conv1d_update, sigmoid, softplus)
for C, KS, HV in ((96, 4, 8), (2100, 4, 32)):
    x, state, w = torch.randn(C), torch.randn(C, KS), torch.randn(C, KS)
    a, b, a_log, dt = torch.randn(HV) * 4, torch.randn(HV), torch.randn(HV), torch.randn(HV)
    a[0] = 30.0  # past softplus's threshold
    new = torch.cat([state, x[:, None]], -1)
    want_state = new[:, -KS:].clone()
    want = F.silu(F.conv1d(new[None], w[:, None, :], groups=C)[0, :, -1])
    st = state.clone()
    out, g, beta = fk.deltanet_conv_gates(x, st, w, a, b, a_log, dt)
    want_g = -a_log.exp() * F.softplus(a + dt)
    print("CASE", C, torch.equal(st, want_state), (out - want).abs().max().item() < 1e-5,
          (beta - b.sigmoid()).abs().max().item() < 1e-6, (g - want_g).abs().max().item() < 1e-5)
'''


def test_deltanet_conv_gates_under_the_interpreter():
    cases = _interp(DELTANET_SCRIPT)
    assert len(cases) == 2, cases
    assert all(c[1:] == ["True"] * 4 for c in cases), cases


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
@torch.no_grad()
def test_fused_deltanet_on_the_device():
    """The fused one-token step against the class's forward (the fla
    recurrence bound by deltanet.route for both), bf16, Ornith-1.5-35B-A3B's
    head counts: after a prompt and 20 steps the conv state is bitwise the
    class's, the recurrent state within fp32 noise, each output within a
    few bf16 ulps."""
    from transformers import DynamicCache

    from drinkme.serving import deltanet

    dn, cfg = _deltanet_module("cuda", torch.bfloat16, hidden=2048)
    tree = torch.nn.Module()
    tree.dn = dn
    if deltanet.route(tree, "cuda") != "fla":
        pytest.skip("fla's recurrence is not routed on this device")
    x = torch.randn(1, 9, 2048, device="cuda").to(torch.bfloat16)
    c1, c2 = DynamicCache(config=cfg), DynamicCache(config=cfg)
    dn(x, cache_params=c1)
    dn(x, cache_params=c2)
    for _ in range(20):
        xt = torch.randn(1, 1, 2048, device="cuda").to(torch.bfloat16)
        want = dn(xt, cache_params=c1)
        dn.forward = types.MethodType(fusion.fused_deltanet_forward, dn)
        dn._drinkme_fused_dn = True
        got = dn(xt, cache_params=c2)
        del dn.forward
        dn._drinkme_fused_dn = False
        assert ((got.float() - want.float()).abs().max() / want.float().abs().max()) < 2e-2
    l1, l2 = c1.layers[0], c2.layers[0]
    assert torch.equal(l1.conv_states[0], l2.conv_states[0])
    r1, r2 = l1.recurrent_states[0], l2.recurrent_states[0]
    assert (r1 - r2).abs().max() <= 1e-2 * r1.abs().max()


# ----------------------------------------------------------------- mamba ---

def _mamba_module(device="cpu", dtype=torch.float32, H=8, P=16, G=2, N=16, hidden=128, seed=7):
    """A nemotron_h Mamba2 mixer (transformers' class) with realistic dt /
    A / D ranges (softplus near its knee, a decaying state) and its config."""
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

    cfg = NemotronHConfig(hidden_size=hidden, mamba_num_heads=H, mamba_head_dim=P, n_groups=G, ssm_state_size=N,
                          conv_kernel=4, chunk_size=16, num_hidden_layers=1, layers_block_type=["mamba"],
                          vocab_size=8, use_conv_bias=True, mamba_proj_bias=False)
    torch.manual_seed(seed)
    mix = NemotronHMamba2Mixer(cfg, layer_idx=0)
    for p in mix.parameters():
        p.data.normal_(0, 0.05)
    mix.conv1d.weight.data.normal_(0, 0.4)
    mix.A_log.data.uniform_(0, 2.5)
    mix.dt_bias.data.normal_(-2.5, 1.5)
    mix.D.data.normal_(1, 0.3)
    mix.norm.weight.data.normal_(1, 0.1)
    mix.time_step_limit = (0.0, float("inf"))  # every tree drinkme builds (arms._DT_LIMIT)
    return mix.to(device, dtype).eval(), cfg


MAMBA_SCRIPT = r'''
import torch
import torch.nn.functional as F
from transformers.models.nemotron_h import modeling_nemotron_h as M
from drinkme.serving import fusion_kernels as fk
from tests.torch_refs import torch_reference

torch.manual_seed(0)
# fp32 (no bf16 rounding, which the interpreter does toward zero): each
# kernel against the torch reference it replaces (transformers' fallbacks,
# called as their torch functions, tests/torch_refs.py)
conv_ref = torch_reference(M.causal_conv1d_update)
ssu_ref = torch_reference(M.mamba2_selective_state_update)
for C, KS in ((96, 4), (2100, 4)):
    x, state, w, b = torch.randn(C), torch.randn(C, KS), torch.randn(C, KS), torch.randn(C)
    st, st_ref = state.clone(), state[None].clone()
    want = conv_ref(x[None, :, None], st_ref, w, b, activation="silu")[0, :, 0]
    got = fk.mamba_conv_update(x, st, w, b)
    print("CASE conv", C, torch.equal(st, st_ref[0]), (got - want).abs().max().item() < 1e-5)
for H, P, G, N in ((8, 16, 2, 16), (4, 40, 1, 32)):
    s0 = torch.randn(H, P, N)
    x, dt, dtb, D = torch.randn(H * P), torch.randn(H), torch.randn(H) - 1.0, torch.randn(H)
    dt[0] = 30.0  # past softplus's threshold
    A = -torch.rand(H) * 3
    B, Cm = torch.randn(G * N), torch.randn(G * N)
    st, st_ref = s0.clone(), s0[None].clone()
    want = ssu_ref(st_ref, x.view(1, H, P), dt[None, :, None].expand(1, H, P), A[:, None, None].expand(H, P, N),
                   B.view(1, G, N), Cm.view(1, G, N), D[:, None].expand(H, P), dt_bias=dtb[:, None].expand(H, P),
                   dt_softplus=True).reshape(-1)
    got = fk.mamba_ssu(st, x, dt, dtb, A, B, Cm, D)
    print("CASE ssu", H * P, ((st - st_ref[0]).abs().max() / st_ref.abs().max()).item() < 1e-6,
          ((got - want).abs().max() / want.abs().max()).item() < 1e-4)  # log(1 + x) for log1p here
from transformers.models.zamba2.modeling_zamba2 import Zamba2RMSNormGated
for Dm, gs in ((256, 64), (1024, 512)):
    norm = Zamba2RMSNormGated(Dm, group_size=gs, eps=1e-5)
    norm.weight.data.normal_(1, 0.1)
    x, z = torch.randn(1, Dm), torch.randn(1, Dm)
    with torch.no_grad():
        want = norm(x, z)
    got = fk.mamba_gated_norm(x, z, norm.weight, 1e-5, gs)
    print("CASE norm", Dm, (got - want).abs().max().item() < 1e-5)
'''


def test_mamba_kernels_under_the_interpreter():
    """The three mamba kernels in fp32 against transformers' torch
    references: the conv state's shift and the conv's silu'd output, the
    state update and y (softplus past its threshold included), the gated
    norm."""
    cases = _interp(MAMBA_SCRIPT)
    assert len(cases) == 6, cases
    assert all(c[2:] == ["True"] * (len(c) - 2) for c in cases), cases


def test_mamba_route_binds_and_unbinds(monkeypatch):
    """The route binds the fused forward on a NemotronHMamba2Mixer behind
    its knob and sets the flag the forward reads; off, the class's forward
    again."""
    mix, _ = _mamba_module()
    tree = torch.nn.Module()
    tree.mix = mix
    for name in fusion.FUSIONS:
        monkeypatch.setenv(fusion.ENV[name], "1" if name == "mamba" else "0")
    assert fusion.route(tree, "cuda") == ["mamba"]
    assert mix.forward.__func__ is fusion.fused_mamba_forward and mix._drinkme_fused_mamba
    monkeypatch.setenv(fusion.ENV["mamba"], "0")
    assert fusion.route(tree, "cuda") == []
    assert "forward" not in mix.__dict__ and mix._drinkme_fused_mamba is False


def test_fused_mamba_on_cpu_tensors_is_the_class_forward():
    from transformers import DynamicCache

    mix, cfg = _mamba_module()
    x, xt = torch.randn(1, 5, 128), torch.randn(1, 1, 128)
    c1, c2 = DynamicCache(config=cfg), DynamicCache(config=cfg)
    with torch.no_grad():
        want = [mix(x, cache_params=c1), mix(xt, cache_params=c1)]
        mix.forward = types.MethodType(fusion.fused_mamba_forward, mix)
        mix._drinkme_fused_mamba = True
        got = [mix(x, cache_params=c2), mix(xt, cache_params=c2)]
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def _as_inference_tensors(mod):
    """mod's parameters and buffers replaced by inference-tensor copies, as a
    tree loaded under torch.inference_mode() holds them (arms.run_arms)."""
    with torch.inference_mode():
        for m in mod.modules():
            for table in (m._parameters, m._buffers):
                for k, v in table.items():
                    if v is not None:
                        table[k] = (torch.nn.Parameter(v.detach().clone(), requires_grad=False)
                                    if isinstance(v, torch.nn.Parameter) else v.detach().clone())
    return mod


def test_the_mamba_a_cache_takes_inference_tensors():
    """-exp(A_log) is held per module and recomputed when A_log is written
    in place; a tree loaded under inference mode (the bench's arms) has no
    version counter on A_log, and the cache keys it by its storage."""
    mix, _ = _mamba_module()
    a = fusion._mamba_a(mix)
    assert torch.equal(a, -torch.exp(mix.A_log.float())) and fusion._mamba_a(mix) is a
    with torch.no_grad():
        mix.A_log.add_(1.0)
    b = fusion._mamba_a(mix)
    assert b is not a and torch.equal(b, -torch.exp(mix.A_log.float()))
    inf = _as_inference_tensors(_mamba_module()[0])
    assert inf.A_log.is_inference()
    c = fusion._mamba_a(inf)
    assert torch.equal(c, -torch.exp(inf.A_log.float())) and fusion._mamba_a(inf) is c


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
def test_fused_mamba_runs_on_a_tree_loaded_under_inference_mode():
    """The bench's arms load and decode under torch.inference_mode(): the
    bound forward over such a mixer's parameters gives the outputs it gives
    over ordinary ones."""
    from transformers import DynamicCache

    mixes = [_mamba_module("cuda", torch.bfloat16)[0] for _ in range(2)]
    _as_inference_tensors(mixes[1])
    cfg = _mamba_module()[1]
    g = torch.Generator(device="cuda").manual_seed(3)
    hid = (torch.randn(1, 6, 128, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    steps = [(torch.randn(1, 1, 128, device="cuda", generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
    outs = []
    with torch.inference_mode():
        for mix in mixes:
            mix.forward = types.MethodType(fusion.fused_mamba_forward, mix)
            mix._drinkme_fused_mamba = True
            c = DynamicCache(config=cfg)
            mix(hid, cache_params=c)
            outs.append([mix(x, cache_params=c) for x in steps])
    assert all(torch.equal(a, b) for a, b in zip(*outs))


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
@torch.no_grad()
def test_fused_mamba_on_the_device_against_the_torch_references():
    """bf16 at Nemotron-3.5-Lightning's mixer dims (64 heads of 64, 8 groups,
    state 128, conv 6,144 channels): each kernel against the torch reference
    it replaces from the same inputs (the selective state update's new
    state bitwise, its y on all but the bmm's summation-order ulps), then
    the bound one-token forward against the class's over a prompt and 32
    steps: the conv state bitwise, the fp32 recurrent state bitwise where
    the depthwise conv is correctly rounded (MIOpen's 6,144-channel solver),
    each output within a few bf16 ulps of the class's."""
    from transformers import DynamicCache
    from transformers.models.nemotron_h import modeling_nemotron_h as M

    from drinkme.serving import fusion_kernels as fk

    H, P, G, N = 64, 64, 8, 128
    mix, cfg = _mamba_module("cuda", torch.bfloat16, H=H, P=P, G=G, N=N, hidden=2688)
    # the kernel: the selective state update from the same inputs
    g = torch.Generator(device="cuda").manual_seed(1)
    s0 = torch.randn(H, P, N, device="cuda", generator=g)
    x = torch.randn(H * P, device="cuda", generator=g).to(torch.bfloat16)
    dt = torch.randn(H, device="cuda", generator=g).to(torch.bfloat16)
    B = torch.randn(G * N, device="cuda", generator=g).to(torch.bfloat16)
    Cm = torch.randn(G * N, device="cuda", generator=g).to(torch.bfloat16)
    A = -torch.exp(mix.A_log.float())
    st, st_ref = s0.clone(), s0[None].clone()
    want = torch_reference(M.mamba2_selective_state_update)(
        st_ref, x.view(1, H, P), dt[None, :, None].expand(1, H, P), A[:, None, None].expand(H, P, N),
        B.view(1, G, N), Cm.view(1, G, N), mix.D[:, None].expand(H, P), dt_bias=mix.dt_bias[:, None].expand(H, P),
        dt_softplus=True).reshape(-1)
    got = fk.mamba_ssu(st, x, dt, mix.dt_bias, A, B, Cm, mix.D)
    assert torch.equal(st, st_ref[0])
    assert (got == want).float().mean() > 0.99
    assert ((got.float() - want.float()).abs().max() / want.float().abs().max()) < 1e-2
    # the bound forward against the class's
    hid = (torch.randn(1, 24, 2688, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    c1, c2 = DynamicCache(config=cfg), DynamicCache(config=cfg)
    mix(hid, cache_params=c1)
    mix(hid, cache_params=c2)
    for _ in range(32):
        xt = (torch.randn(1, 1, 2688, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
        want = mix(xt, cache_params=c1)
        mix.forward = types.MethodType(fusion.fused_mamba_forward, mix)
        mix._drinkme_fused_mamba = True
        got = mix(xt, cache_params=c2)
        del mix.forward
        mix._drinkme_fused_mamba = False
        assert ((got.float() - want.float()).abs().max() / want.float().abs().max()) < 2e-2
    l1, l2 = c1.layers[0], c2.layers[0]
    assert torch.equal(l1.conv_states[0], l2.conv_states[0])
    r1, r2 = l1.recurrent_states[0], l2.recurrent_states[0]
    assert (r1 == r2).float().mean() > 0.999, (r1 == r2).float().mean()
    assert (r1 - r2).abs().max() <= 1e-3 * r1.abs().max()


# ------------------------------------------------------- the whole model ---

@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
def test_gpu_fused_model_agrees_and_its_twin_is_bitwise(tmp_path_factory, monkeypatch):
    """A qwen3_moe toy pack through the serve loader: a prompt and 5
    one-token steps with every fusion on, fed the fusions-off run's greedy
    tokens, agree with that run (logits within bf16 noise of it); and the
    bench's twin at the served rows, every fusion on too, is the compressed
    arm bit for bit at every position: the fusions change the arithmetic's
    order, never what compression changes (the bytes read)."""
    from tests.test_moe_experts import IDS, _compressed, _gpu_toy, _plan
    from tests.test_moe_pack import COMMIT, REPO, _resolver

    from drinkme import arms
    from drinkme.codec import radix_schedule as rs
    from drinkme.serving import checkpoint
    from drinkme.serving.kernel_route import route_kernels

    snap, pack_dir = _gpu_toy(tmp_path_factory, "fusion-toy", "fused")
    comp = _compressed(snap, pack_dir, "cuda")

    def greedy(model, forced=None):
        ids, past, rows = IDS.cuda(), None, []
        with torch.no_grad():
            for i in range(6):
                out = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True)
                past = out.past_key_values
                rows.append(out.logits[0, -1].float().clone())
                nxt = out.logits[:, -1:].argmax(-1) if forced is None else forced[:, IDS.shape[1] + i:][:, :1]
                ids = torch.cat([ids, nxt], -1)
        return torch.stack(rows), ids

    def knobs(on):
        for n in fusion.FUSIONS:
            monkeypatch.setenv(fusion.ENV[n], "1" if on else "0")

    knobs(False)
    assert "fused" not in route_kernels(comp, "cuda")
    off, ids_off = greedy(comp)
    knobs(True)
    rec = route_kernels(comp, "cuda")
    assert rec["fused"] == "norm+attn+moe", rec  # no DeltaNet in a qwen3_moe toy
    on, _ = greedy(comp, ids_off)
    assert ((on - off).abs().max() / off.abs().max()) < 2e-2
    monkeypatch.setenv(rs.TWIN_ENV, "served")
    monkeypatch.setattr(checkpoint, "snapshot_dir", _resolver(snap))
    twin, _ = arms.load_twin_streaming(REPO, COMMIT, "cuda", snap=snap, plan=_plan(snap, pack_dir))
    assert route_kernels(twin, "cuda")["fused"] == "norm+attn+moe"
    tw, _ = greedy(twin, ids_off)
    assert torch.equal(tw, on)
    del comp, twin
    torch.cuda.empty_cache()


# ------------------------------- the fused branches under 5.26's call shape ---
# The fused forwards gate on _on_accelerator, so no CPU test reaches them on
# their own: on transformers 5.26 (whose decoder layers pass the cache as
# `cache=`, where the fused forwards took past_key_values / cache_params)
# every one of them fell back to the class's forward and nothing on the CPU
# lane changed. Here the gate is forced open on a CPU toy and the Triton
# entry points are recorders that return tensors of the shapes the forwards
# consume: what is pinned is that a whole model's decode step reaches each
# fused branch, not what a kernel computes (the interpreter tests above and
# bench/fused_agreement.py on the device are that).

class _Recorder:
    """fusion_kernels' entry points the one-token fused forwards call."""

    NORM_PLAIN, NORM_CENTERED = 0, 1

    def __init__(self):
        self.calls = []

    def qk_rope_cache(self, q, *args):
        self.calls.append("qk_rope_cache")
        return q

    def attn_decode(self, q, *args):
        self.calls.append("attn_decode")
        return q.reshape(-1)

    def deltanet_conv_gates(self, mixed, conv_state, weight, a, b, a_log, dt_bias):
        self.calls.append("deltanet_conv_gates")
        return mixed, torch.zeros(a.shape[-1]), torch.zeros_like(b)

    def mamba_conv_update(self, xbc, *args):
        self.calls.append("mamba_conv_update")
        return xbc

    def mamba_ssu(self, rec, x, *args):
        self.calls.append("mamba_ssu")
        return torch.zeros_like(x)

    def mamba_gated_norm(self, y, *args):
        self.calls.append("mamba_gated_norm")
        return y


def _qwen3_5_toy():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=16,
                            linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                            max_position_embeddings=256, layer_types=["linear_attention", "full_attention"])
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).eval()


def _forced_open(monkeypatch, model):
    """The accelerator gate open, the kernels recorded, and the model's
    delta rules (if any) as the torch references, the decode one labelled
    as fla's adapter so the fused DeltaNet takes it."""
    import sys

    from tests.torch_refs import torch_reference

    rec = _Recorder()
    monkeypatch.setattr(fusion, "_on_accelerator", lambda t: True)
    monkeypatch.setattr(fusion, "_kernels", lambda: rec)
    for mod in {sys.modules[type(m).__module__] for m in model.modules()
                if type(m).__name__ in fusion.DELTANET_CLASSES}:
        monkeypatch.setattr(mod, "torch_chunk_gated_delta_rule", torch_reference(mod.torch_chunk_gated_delta_rule))
        bare = torch_reference(mod.torch_recurrent_gated_delta_rule)

        def labelled(*a, _bare=bare, **k):
            return _bare(*a, **k)
        labelled.route = "fla"
        monkeypatch.setattr(mod, "torch_recurrent_gated_delta_rule", labelled)
    return rec


def _decode(model, steps):
    """A 6-token prefill and `steps` one-token steps over serve's cache."""
    from drinkme.serving.kvcache import LiveStaticCache

    cache = LiveStaticCache(config=model.config, max_cache_len=64)
    with torch.inference_mode():
        model(torch.tensor([[3, 5, 7, 11, 13, 17]]), past_key_values=cache, use_cache=True)
        for t in range(steps):
            model(torch.tensor([[19 + t]]), past_key_values=cache, use_cache=True)
    return cache


@pytest.mark.parametrize("family", ["qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"])
def test_a_decode_step_reaches_the_fused_attention(monkeypatch, family):
    """One family per attention class (ATTN_CLASSES): the model's own
    decoder layer, as transformers 5.26 calls it, reaches the fused one-token
    attention on every full-attention layer, not the class's forward."""
    from test_cudagraph_policy import toy_qwen3, toy_qwen3_5_moe, toy_qwen3_moe

    model = {"qwen3": toy_qwen3, "qwen3_moe": toy_qwen3_moe, "qwen3_5": _qwen3_5_toy,
             "qwen3_5_moe": toy_qwen3_5_moe}[family]()
    n = fusion._route_attn(model)
    assert n == sum(type(m).__name__ in fusion.ATTN_CLASSES for m in model.modules()) > 0
    rec = _forced_open(monkeypatch, model)
    _decode(model, 1)
    assert rec.calls == ["qk_rope_cache", "attn_decode"] * n


def test_decode_steps_reach_the_fused_deltanet_and_count_their_tokens(monkeypatch):
    """Qwen3.5-MoE's GatedDeltaNet layers: each one-token step after the
    prefill takes the fused branch, and each counts its token as 5.26's
    causal_conv1d_forward does (cache.increase_count), so after 3 steps
    every linear layer, and Cache.get_seq_length off layer 0, counts 9."""
    from test_cudagraph_policy import toy_qwen3_5_moe

    model = toy_qwen3_5_moe()
    n = fusion._route_deltanet(model)
    assert n == 3
    rec = _forced_open(monkeypatch, model)
    cache = _decode(model, 3)
    assert rec.calls == ["deltanet_conv_gates"] * (3 * n)
    linear = [layer for layer in cache.layers if hasattr(layer, "cumulative_length_linear")]
    assert len(linear) == n and [int(layer.get_seq_length()) for layer in linear] == [9] * n
    assert int(cache.get_seq_length()) == 9


def test_decode_steps_reach_the_fused_mamba_and_count_their_tokens(monkeypatch):
    """nemotron_h's Mamba2 mixers: each one-token step takes the fused
    branch and counts its token, so after 3 steps each Mamba2 layer, and
    Cache.get_seq_length off layer 0 (a Mamba2 layer), counts 9."""
    from test_cudagraph_policy import toy_nemotron_h

    model = toy_nemotron_h()
    n = fusion._route_mamba(model)
    assert n == 2
    rec = _forced_open(monkeypatch, model)
    cache = _decode(model, 3)
    assert rec.calls == ["mamba_conv_update", "mamba_ssu", "mamba_gated_norm"] * (3 * n)
    linear = [layer for layer in cache.layers if hasattr(layer, "cumulative_length_linear")]
    assert len(linear) == n and [int(layer.get_seq_length()) for layer in linear] == [9] * n
    assert int(cache.get_seq_length()) == 9
