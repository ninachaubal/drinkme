"""The MLX engine serves its model in inference mode.

mlx builds every nn.Module in training mode, and mlx-lm 0.31.3's qwen3_5
GatedDeltaNet calls gated_delta_update(use_kernel=not self.training): a
hybrid model left in training mode prefills and decodes through
gated_delta_ops, a Python loop over the prompt, instead of the Metal
kernel (docs/metal.md#the-hybrid-family-on-metal). mlx_lm.load calls
model.eval(); engine_mlx builds its own tree, so engine_mlx.build_skeleton
calls it, and MLXEngine calls it again over the tree as served, after the
loaders' packed modules and the MTP head have been swapped in (each of them
built in training mode too).

CPU only and mlx-free: mlx is engine_mlx's fixture in
test_serving_engine_mlx_fit_check.py (the real one on a Mac, else a stub of
the surface engine_mlx touches), and mlx-lm's two model modules are
stand-ins installed for the test, whose modules keep mlx's training flag:
built True, set on the whole tree by train(mode) / eval(). The Metal half
(the real mlx-lm tree, and a prefill reaching the kernel) is
tests/test_mtp_mlx.py's.
"""

import sys
import types

import pytest

from test_serving_engine_mlx_fit_check import engine  # noqa: F401 — the fixture by name

HYBRID = {"model_type": "qwen3_5", "tie_word_embeddings": False,
          "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 4,
                          "full_attention_interval": 4}}
DENSE = {"model_type": "qwen3", "num_hidden_layers": 2, "tie_word_embeddings": False}


class _Module:
    """mlx.nn.Module's training flag, restated: True at construction;
    train(mode) sets it on this module and every module under it, and
    eval() is train(False)."""

    def __init__(self, *children):
        self._training = True
        self.children = list(children)

    @property
    def training(self) -> bool:
        return self._training

    def modules(self) -> list:
        out = [self]
        for c in self.children:
            out += c.modules()
        return out

    def train(self, mode: bool = True):
        for m in self.modules():
            m._training = mode
        return self

    def eval(self):
        return self.train(False)


class _GatedDeltaNet(_Module):
    """mlx-lm qwen3_5's GatedDeltaNet, as far as its kernel switch."""

    @property
    def use_kernel(self) -> bool:
        return not self.training


class _Attention(_Module):
    pass


def _stand_in_models() -> dict:
    """mlx_lm.models.qwen3 and .qwen3_5 with the classes build_skeleton
    constructs: a hybrid TextModel of GatedDeltaNet and attention layers
    (layer i is linear unless (i + 1) % interval == 0, mlx-lm's rule) and a
    dense Model of attention layers."""

    class Args(types.SimpleNamespace):
        @classmethod
        def from_dict(cls, d):
            return cls(**d)

    def layers(n, interval):
        return [_GatedDeltaNet() if (i + 1) % interval else _Attention() for i in range(n)]

    q35 = types.ModuleType("mlx_lm.models.qwen3_5")
    q35.TextModelArgs = Args
    q35.TextModel = lambda args: _Module(_Module(*layers(args.num_hidden_layers,
                                                         args.full_attention_interval)), _Module())
    q3 = types.ModuleType("mlx_lm.models.qwen3")
    q3.ModelArgs = Args
    q3.Model = lambda args: _Module(_Module(*[_Attention() for _ in range(args.num_hidden_layers)]),
                                    _Module())
    pkg = types.ModuleType("mlx_lm")
    pkg.__path__ = []
    models = types.ModuleType("mlx_lm.models")
    models.__path__ = []
    models.qwen3, models.qwen3_5 = q3, q35
    pkg.models = models
    return {"mlx_lm": pkg, "mlx_lm.models": models, "mlx_lm.models.qwen3": q3,
            "mlx_lm.models.qwen3_5": q35}


@pytest.fixture
def stand_in_mlx_lm(monkeypatch):
    for name, mod in _stand_in_models().items():
        monkeypatch.setitem(sys.modules, name, mod)


def _in_training(model) -> list:
    return [type(m).__name__ for m in model.modules() if m.training]


@pytest.mark.parametrize("config", [HYBRID, DENSE], ids=["hybrid", "dense"])
def test_build_skeleton_returns_the_tree_in_inference_mode(engine, stand_in_mlx_lm, config):  # noqa: F811
    model, _ = engine.build_skeleton(config)
    assert _in_training(model) == [], "build_skeleton left modules in mlx's training mode"


def test_every_gated_delta_net_of_a_hybrid_skeleton_takes_the_kernel(engine, stand_in_mlx_lm):  # noqa: F811
    model, _ = engine.build_skeleton(HYBRID)
    gdn = [m for m in model.modules() if isinstance(m, _GatedDeltaNet)]
    assert len(gdn) == 3  # 4 layers, every 4th full attention
    assert all(m.use_kernel for m in gdn), "a GatedDeltaNet would run gated_delta_ops"


def test_the_engine_serves_the_whole_tree_in_inference_mode(engine, stand_in_mlx_lm):  # noqa: F811
    """What the loaders hand MLXEngine: the skeleton with modules swapped in
    after build_skeleton (a packed Linear, built in training mode) and an
    MTP head (likewise). The engine's tree and its head are served with no
    module in training mode."""
    model, _ = engine.build_skeleton(HYBRID)
    model.children[0].children[0].children.append(_Module())  # a packed Linear, swapped in
    head = _Module(_Attention())
    assert _in_training(model) and _in_training(head)  # the stand-ins start as mlx's do
    eng = engine.MLXEngine(model, types.SimpleNamespace(eos_token_id=0), model_id="toy",
                           arm="compressed", meta={}, ctx=256, mtp_head=head)
    assert eng.model is model and eng.mtp_head is head
    assert _in_training(model) == []
    assert _in_training(head) == []
