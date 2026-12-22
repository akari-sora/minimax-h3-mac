"""The fused SwiGLU kernels write out MLX's SiLU themselves, and its formula depends on the MLX version (metal::exp in
0.32.0, metal::precise::exp in 0.32.4 and later): lora_fused.silu_exp picks the form this MLX has, and when none has
its bits the MLX ops run instead.

Metal kernels: the tests need the GPU and skip without it. Run: pytest tests/test_fused_silu.py"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from minimax_h3_mlx import dit, lora_fused, w8a8  # noqa: E402
from test_fast_exact_block import _block_case, _count, _run, fast_path  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels need the GPU")

F = 8192
FORMS = ("metal::exp", "metal::precise::exp")


@pytest.fixture(autouse=True)
def _fresh_check():
    lora_fused.silu_exp.cache_clear()
    yield
    lora_fused.silu_exp.cache_clear()


def every_gate() -> tuple[mx.array, mx.array]:
    """(fused, delta) [8, 2F]: every bf16 value once as a gate, values around 1, a small LoRA delta on the values."""
    gate = mx.view(mx.arange(65536).astype(mx.uint16), mx.bfloat16).reshape(8, F)
    value = (1 + mx.random.normal((8, F), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16)
    delta = mx.concatenate([mx.zeros((8, F)), mx.random.normal((8, F), key=mx.random.key(2)) * 0.1], axis=1)
    return mx.concatenate([gate, value], axis=1), delta.astype(mx.bfloat16)


def differences(a: mx.array, b: mx.array) -> int:
    """How many bf16 values have other bits; NaN counts as equal to NaN."""
    same = (mx.view(a, mx.uint16) == mx.view(b, mx.uint16)) | (mx.isnan(a) & mx.isnan(b))
    return int(mx.sum(~same).item())


def with_mlx_ops(fused: mx.array, delta: mx.array) -> mx.array:
    total = fused + delta
    return nn.silu(total[:, :F]) * total[:, F:]


def fused_kernels(fused: mx.array, delta: mx.array) -> dict[str, mx.array]:
    _, _, staged = w8a8.quant_lora_swiglu_rows_int8_hadamard(fused, delta, w8a8.hadamard_block(F), diffusers_order=False)
    return {"swiglu": lora_fused.lora_swiglu(fused, delta, F, diffusers_order=False), "swiglu-quant": staged}


def test_the_form_found_has_nn_silus_bits_for_every_value():
    assert lora_fused.silu_exp() in FORMS
    fused, delta = every_gate()
    want = with_mlx_ops(fused, delta)
    for name, got in fused_kernels(fused, delta).items():
        assert differences(got, want) == 0, name


def test_the_other_form_has_other_bits(monkeypatch):
    """Faking the choice reaches both kernels, in either order: the kernels compiled for one form are not reused for
    the other, and the wrong form is caught by this comparison."""
    found = lora_fused.silu_exp()
    fused, delta = every_gate()
    want = with_mlx_ops(fused, delta)
    for form in (*FORMS, *FORMS):
        monkeypatch.setattr(lora_fused, "silu_exp", lambda form=form: form)
        for name, got in fused_kernels(fused, delta).items():
            assert (differences(got, want) == 0) == (form == found), (form, name)
    monkeypatch.undo()


@pytest.mark.parametrize("form", FORMS)
def test_the_check_takes_whichever_form_matches(monkeypatch, form):
    """An MLX whose nn.silu has ``form``: the check finds that form, also when it is not the first one tried."""
    def silu_of_that_mlx(x):
        return mx.fast.metal_kernel(
            name=f"test_silu_{FORMS.index(form)}", input_names=["x"], output_names=["y"], source=lora_fused._SILU_SRC,
            header=lora_fused.sigmoid_header(form),
        )(inputs=[x], template=[("T", x.dtype)], grid=(x.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[x.shape],
          output_dtypes=[x.dtype])[0]

    monkeypatch.setattr(nn, "silu", silu_of_that_mlx)
    assert lora_fused.silu_exp() == form


def test_the_check_does_not_depend_on_the_default_device():
    """The answer is kept for the process, so a first call made under a CPU default must not switch the kernels off."""
    found = lora_fused.silu_exp()
    lora_fused.silu_exp.cache_clear()
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert lora_fused.silu_exp() == found
    finally:
        mx.set_default_device(before)


def test_no_matching_form_runs_the_mlx_ops(fast_path, monkeypatch, capsys):  # noqa: F811
    block, inputs, lora = _block_case("diffusers", 2)
    w8a8.set_w8a8_fused_residual(True)
    w8a8.set_w8a8_fused_swiglu_quant(True)
    want = _run(block, inputs, lora)
    monkeypatch.setattr(lora_fused, "_SILU_EXPS", ())
    lora_fused.silu_exp.cache_clear()
    assert lora_fused.silu_exp() is None
    monkeypatch.setattr(dit, "_fused_fallback_warned", set())
    quant = _count(monkeypatch, "quant_lora_swiglu_rows_int8_hadamard")
    monkeypatch.setattr(dit, "lora_swiglu", lambda *a, **k: pytest.fail("the fused SwiGLU ran"))
    assert mx.array_equal(_run(block, inputs, lora), want).item()
    assert quant[0] == 0
    warned = capsys.readouterr().err
    assert "--w8a8-fused-swiglu-quant requested but not used" in warned
    assert "--lora-fused-swiglu requested but not used" in warned
    with pytest.raises(RuntimeError, match="no form of the fused SiLU"):
        lora_fused.sigmoid_header()


def test_the_check_runs_once(fast_path, monkeypatch):  # noqa: F811
    lora_fused.silu_exp()
    monkeypatch.setattr(lora_fused, "sigmoid_header", lambda exp=None, real=lora_fused.sigmoid_header: real(exp)
                        if exp is None else pytest.fail("the check ran again"))
    block, inputs, lora = _block_case("diffusers", 2)
    _run(block, inputs, lora)
