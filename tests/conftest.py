"""The default MLX device for each test module, and which tests need Metal.

Some modules compare results that only agree exactly on the CPU. They set ``MLX_DEFAULT_DEVICE = "cpu"``, and the
fixture below makes the CPU the default device for that module's tests only, restoring the previous default after
each test. Setting it at import instead (``mx.set_default_device`` at module level) leaks into every module pytest
imports later, so their results depended on the test order.

Custom Metal kernels run on the GPU whatever the default device is. ``METAL_TESTS`` skips the tests that use them where
Metal is not available or is reported as such to keep a run off the GPU. It covers modules that do not import pytest,
because they also run as plain scripts; the others can carry their own skip mark.

Every test also runs with an accepted-licence record (tests/license_fixture.py), so the store builders the tests
call on synthetic weights pass the licence check.
"""
import sys
from pathlib import Path

import mlx.core as mx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from license_fixture import _accepted_licence_record, _licence_accepted_for_synthetic_weights  # noqa: E402,F401


# module -> the tests in it that run a Metal kernel, None for all of them
METAL_TESTS = {
    "test_dit_resident": {"test_resident_blocks_with_w8a8_projections"},
    "test_fast_exact_block": None,
    "test_fast_exact_switches": None,
    "test_image_pipeline": {"test_decoder_w8a8_cache"},
    "test_macsol_metal": None,
    "test_video_vae_encode": {"test_same_bits_on_the_gpu"},
    "test_w8a8_splitk": None,
}


def pytest_collection_modifyitems(items):
    if mx.metal.is_available():
        return
    for item in items:
        module = item.module.__name__.rpartition(".")[2]
        if module in METAL_TESTS and (METAL_TESTS[module] is None or item.originalname in METAL_TESTS[module]):
            item.add_marker(pytest.mark.skip(reason="Metal kernels need the GPU"))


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
