"""The default MLX device for each test module.

Some modules compare results that only agree exactly on the CPU. They set ``MLX_DEFAULT_DEVICE = "cpu"``, and the
fixture below makes the CPU the default device for that module's tests only, restoring the previous default after
each test. Setting it at import instead (``mx.set_default_device`` at module level) leaks into every module pytest
imports later, so their results depended on the test order.
"""
import mlx.core as mx
import pytest


@pytest.fixture(autouse=True)
def _mlx_default_device(request):
    want = getattr(request.module, "MLX_DEFAULT_DEVICE", None)
    if want is None:
        yield
        return
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if want == "cpu" else mx.gpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)
