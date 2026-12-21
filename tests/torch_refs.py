"""The pure-torch function behind a transformers modeling module's global.

transformers decorates its delta-rule, conv and SSM functions with
`use_kernel_func_from_hub_with_fallback` (`transformers/integrations/
hub_kernels.py`), which wraps the torch function in a `functools.wraps`
wrapper whose `__wrapped__` is the reference. With `kernels` installed (a
transformers dependency from 5.26) the module global is then an instance of
kernels' `Func` nn.Module, which has neither `__name__` nor `__wrapped__`: it
keeps the wrapper only in `Func.forward`'s closure, as `func`
(`kernels/_internals/layer/layer.py`, `_create_func_module`). transformers
5.19 without `kernels` binds the bare function.

Tests that need the torch reference itself call `torch_reference` on the
module global, whichever of the three shapes it has.
"""


def torch_reference(fn):
    """`fn` with kernels' `Func` module and every `__wrapped__` layer removed."""
    forward = getattr(type(fn), "forward", None)
    if type(fn).__name__ == "Func" and "func" in getattr(getattr(forward, "__code__", None), "co_freevars", ()):
        fn = forward.__closure__[forward.__code__.co_freevars.index("func")].cell_contents
    while getattr(fn, "__wrapped__", None) is not None:
        fn = fn.__wrapped__
    return fn
