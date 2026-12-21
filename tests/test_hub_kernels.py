"""`kernels` installed, as transformers 5.26 requires: what drinkme relies on.

transformers decorates its delta-rule, conv and SSM functions with
`use_kernel_func_from_hub_with_fallback` (integrations/hub_kernels.py), and
with `kernels` installed each modeling module's global is an instance of
kernels' `Func` nn.Module, whatever USE_HUB_KERNELS says. drinkme's routes
(serving/deltanet.py, deltanet_conv.py, mamba_prefill.py) rebind those
module globals, and the forwards look them up at call time. Pinned here:
that the forwards call what drinkme binds, whatever the global was wrapped
in, and that drinkme finds the torch function inside a Func.
"""
import re
import types

import pytest
import torch

from drinkme.serving import deltanet
from tests.torch_refs import torch_reference
from test_fusion import _deltanet_module, _mamba_module

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _func_of(fn):
    """`fn` as transformers 5.26's hub decorator binds it with `kernels`
    installed: kernels' Func module around the fallback wrapper."""
    from transformers.integrations.hub_kernels import use_kernel_func_from_hub_with_fallback

    wrapped = use_kernel_func_from_hub_with_fallback(fn.__name__, "fla")(fn)
    assert type(wrapped).__name__ == "Func", type(wrapped)
    return wrapped


def test_kernels_is_installed_and_wraps_the_modeling_globals():
    """The premise: on this transformers the hub decorator binds a Func, and
    the modeling modules drinkme routes hold one for each function nothing
    has rebound (the nemotron_h scans; qwen3_5_moe's delta rules)."""
    import kernels  # noqa: F401 — transformers 5.26 requires it
    from transformers.models.nemotron_h import modeling_nemotron_h as nh
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q35m

    for mod, name in ((nh, "mamba2_selective_state_update"), (nh, "causal_conv1d_update"),
                      (q35m, "causal_conv1d_update"), (q35m, "causal_conv1d_forward")):
        assert type(getattr(mod, name)).__name__ == "Func", (mod.__name__, name)
        assert torch_reference(getattr(mod, name)).__name__ == name


def test_drinkme_finds_the_torch_recurrence_inside_a_func():
    """serving/deltanet.torch_reference: the bare torch function, not the
    Func (whose wrapper dispatches to fla's kernel on an accelerator), and
    through an fla adapter installed over it."""
    def torch_recurrent_gated_delta_rule(query, key, value, **kwargs):
        return query

    modeling = types.SimpleNamespace(**{deltanet.NAME: _func_of(torch_recurrent_gated_delta_rule)})
    assert deltanet.torch_reference(modeling) is torch_recurrent_gated_delta_rule
    adapter = deltanet.make_fla_adapter(lambda *a, **k: None, deltanet.torch_reference(modeling))
    setattr(modeling, deltanet.NAME, adapter)
    assert deltanet.torch_reference(modeling) is torch_recurrent_gated_delta_rule


def test_a_func_drinkme_cannot_open_is_refused_not_bound_as_the_reference():
    """A `kernels` whose Func keeps its function somewhere drinkme does not
    look: refused by name. Bound as the torch reference, the Func would
    dispatch to fla's kernel on an accelerator, so
    DRINKME_DELTANET_KERNEL=torch would not be the torch loop and the probe
    would compare fla with itself."""
    class Func(torch.nn.Module):
        def forward(self, query, *args, **kwargs):
            return query

    modeling = types.SimpleNamespace(__name__="toy_modeling", **{deltanet.NAME: Func()})
    with pytest.raises(RuntimeError, match="a kernels Func this route cannot open"):
        deltanet.torch_reference(modeling)


def test_the_cpu_route_binds_the_bare_recurrence_over_a_func(monkeypatch):
    """deltanet.route on the CPU replaces a Func global with the torch
    function itself."""
    dn, _cfg = _deltanet_module()
    modeling = deltanet._modeling_module(dn)
    bare = torch_reference(getattr(modeling, deltanet.NAME))
    monkeypatch.setattr(modeling, deltanet.NAME, _func_of(bare))
    tree = torch.nn.Module()
    tree.dn = dn
    assert deltanet.route(tree, "cpu") == "torch"
    assert getattr(modeling, deltanet.NAME) is bare


class _Spy:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


@pytest.mark.parametrize("name,rows", [("torch_recurrent_gated_delta_rule", 1), ("torch_chunk_gated_delta_rule", 6),
                                       ("causal_conv1d_fn", 6), ("causal_conv1d_update", 1)])
def test_the_gated_deltanet_forward_calls_the_global_drinkme_binds(monkeypatch, name, rows):
    """Qwen3.5-MoE's GatedDeltaNet (qwen3_5's forward under another name)
    looks each function up in its modeling module's globals at call time,
    including inside 5.26's causal_conv1d_forward (itself a Func): a
    binding there is what runs, on a prefill (6 rows) or a cached decode
    step (1)."""
    from transformers import DynamicCache

    dn, cfg = _deltanet_module()
    modeling = deltanet._modeling_module(dn)
    for rule in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(modeling, rule, torch_reference(getattr(modeling, rule)))
    spy = _Spy(torch_reference(getattr(modeling, name)))
    monkeypatch.setattr(modeling, name, spy)
    cache = DynamicCache(config=cfg)
    with torch.inference_mode():
        dn(torch.randn(1, 5, 256), cache=cache)
        before = spy.calls
        dn(torch.randn(1, rows, 256), cache=cache)
    assert spy.calls > before


@pytest.mark.parametrize("name", ["causal_conv1d_fn", "mamba2_chunk_scan"])
def test_the_mamba2_prefill_calls_the_global_drinkme_binds(monkeypatch, name):
    """nemotron_h's Mamba2 mixer: the prefill's conv and scan (the names
    serving/mamba_prefill.py binds) are looked up in the modeling module at
    call time, through 5.26's causal_conv1d_forward and
    mamba2_scan_forward (Funcs both)."""
    import sys

    from transformers import DynamicCache

    mix, cfg = _mamba_module()
    modeling = sys.modules[type(mix).__module__]
    spy = _Spy(torch_reference(getattr(modeling, name)))
    monkeypatch.setattr(modeling, name, spy)
    with torch.inference_mode():
        mix(torch.randn(1, 20, 128), cache=DynamicCache(config=cfg))
    assert spy.calls > 0


def test_the_stock_loader_never_kernelizes(tmp_path, monkeypatch):
    """arms.load_cpu (serve --stock; the bench's from_pretrained stock
    loader) loads transformers' own forward: from 5.26, from_pretrained
    kernelizes unless told not to, and on an accelerator that swaps in Hub
    kernel layers fetched at load (5.19 never did). A CPU load of a toy
    shows the flag, which decides it on every device. USE_HUB_KERNELS is
    unset for the test: a false value (USE_HUB_KERNELS=NO, as a server's
    environment may export) turns transformers' default off, and the test
    asserts that default before showing load_cpu overrides it."""
    from transformers import AutoModelForCausalLM

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)

    from drinkme import arms
    from test_cudagraph_policy import toy_qwen3_5_moe

    toy_qwen3_5_moe().to(torch.bfloat16).save_pretrained(str(tmp_path))  # bf16, as checkpoints are
    assert AutoModelForCausalLM.from_pretrained(str(tmp_path)).use_kernels  # 5.26's default
    model = arms.load_cpu(str(tmp_path), snap=str(tmp_path))
    assert type(model).__name__ == "Qwen3_5MoeForCausalLM"
    assert not model.use_kernels


# what from_pretrained loads that is not a model: no kernelize to ask about
_NOT_A_MODEL = re.compile(r"(Config|Tokenizer\w*|Processor\w*)$")


def _from_pretrained_calls(root):
    """(file:line, receiver, the call's literal keyword names) for every
    `<x>.from_pretrained(...)` call in the .py files under `root`."""
    import ast

    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "from_pretrained":
                yield (f"{path.relative_to(root.parent)}:{node.lineno}", ast.unparse(node.func.value),
                       {k.arg: k.value for k in node.keywords if k.arg})


def test_every_model_drinkme_loads_through_from_pretrained_asks_for_no_hub_kernels():
    """Every from_pretrained call in src/ and bench/ that can load a model
    (any receiver but a config, tokenizer or processor class) passes
    `use_kernels=False` at the call: from 5.26 from_pretrained kernelizes by
    default, which on an accelerator fetches Hub kernel code at load, remote
    code among it (the stock loader's comment, arms.load_cpu). A model load
    that leaves it out, or passes it through **kwargs where no reader can
    see it, fails here."""
    import ast
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    calls = [c for d in ("src", "bench") for c in _from_pretrained_calls(repo / d)]
    models = [(where, recv, kw) for where, recv, kw in calls if not _NOT_A_MODEL.search(recv)]
    assert any(where.startswith("src/drinkme/arms.py") for where, _r, _k in models)  # the stock loader
    missing = [f"{where} {recv}.from_pretrained" for where, recv, kw in models
               if not (isinstance(kw.get("use_kernels"), ast.Constant) and kw["use_kernels"].value is False)]
    assert not missing, missing
