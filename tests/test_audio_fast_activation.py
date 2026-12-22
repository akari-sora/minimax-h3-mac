"""Bit identity of ``--audio-fast-activation`` (Metal SnakeBeta activation kernels) with the stock path.

Needs the Metal GPU: the kernels reproduce MLX's *GPU* depthwise-convolution arithmetic, so the
comparisons run on the GPU and the module skips cleanly where Metal is unavailable.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np
import pytest

from minimax_h3_mlx import audio_activation_metal as fast
from minimax_h3_mlx.audio_vae import Activation1d, AudioVAE, AudioVAEConfig, SnakeBeta, UpSample1d, DownSample1d

MLX_DEFAULT_DEVICE = "gpu"

pytestmark = pytest.mark.skipif(not fast.available(), reason="needs Metal and mx.fast.metal_kernel")


@pytest.fixture(autouse=True)
def _fresh_switch():
    fast.reset_for_tests()
    yield
    fast.reset_for_tests()


def _activation(channels: int, seed: int) -> Activation1d:
    k1, k2 = mx.random.split(mx.random.key(seed))
    act = Activation1d(SnakeBeta(channels))
    act.act.alpha = mx.random.uniform(-1.5, 1.5, (channels,), key=k1)
    act.act.beta = mx.random.uniform(-1.5, 1.5, (channels,), key=k2)
    return act


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a).view(np.uint32)


def test_self_check_passes_and_switch_turns_on():
    on, detail = fast.set_enabled(True)
    assert on, detail
    assert fast.enabled()
    off, _ = fast.set_enabled(False)
    assert not off and not fast.enabled()


@pytest.mark.parametrize(
    "batch,length,channels",
    [(1, 1, 2), (1, 2, 3), (2, 5, 8), (1, 11, 16), (2, 67, 24), (2, 1035, 512), (1, 4097, 8), (2, 20700, 64)],
)
def test_activation_bit_identical(batch, length, channels):
    act = _activation(channels, seed=length * 131 + channels)
    x = mx.random.normal((batch, length, channels), key=mx.random.key(length + channels)) * 0.7
    same, detail = fast.compare_activation(act, x)
    assert same, detail


def test_special_values_bit_identical():
    act = _activation(16, seed=7)
    x = mx.random.normal((2, 40, 16), key=mx.random.key(3)).reshape(-1)
    specials = mx.array([0.0, -0.0, 1e-40, -1e-40, 1e-45, -1e-45, 1e-38, 5.0, -5.0, 0.0, 0.0, -0.0], dtype=mx.float32)
    x = mx.concatenate([specials, x[specials.size:]]).reshape(2, 40, 16)
    zeros = mx.zeros((1, 9, 16))
    for inp in (x, zeros, -zeros):
        same, detail = fast.compare_activation(act, inp)
        assert same, detail


def test_resamplers_without_snake_match_stock_modules():
    up, down = UpSample1d(2, 12), DownSample1d(2, 12)
    for length in (1, 6, 13, 300):
        x = mx.random.normal((2, length, 8), key=mx.random.key(length))
        ref_u = up(x)
        got_u = fast.up_snake(x, up._filter, up.ratio, None, None)
        assert got_u.shape == ref_u.shape == (2, 2 * length, 8)
        assert np.array_equal(_bits(got_u), _bits(ref_u))
        ref_d = down(ref_u)
        got_d = fast.down(ref_u, down.lowpass._filter, down.lowpass.stride)
        assert got_d.shape == ref_d.shape
        assert np.array_equal(_bits(got_d), _bits(ref_d))


def test_geometry_matches_stock_lengths():
    for length in (1, 2, 7, 1035, 165600):
        assert fast.upsample_geometry(length, 2, 12)[0] == 2 * length
        assert fast.downsample_geometry(2 * length, 2, 12)[0] == length


def _tiny_decoder_model() -> AudioVAE:
    mx.random.seed(11)
    config = AudioVAEConfig(
        encoder_dim=8, encoder_rates=(4, 4), latent_dim=64, latent_channels=8, num_attention_heads=2,
        decoder_dim=64, decoder_rates=(4, 2, 2), decoder_kernel_sizes=(8, 4, 4),
    )
    model = AudioVAE(config)
    from mlx.utils import tree_flatten, tree_unflatten

    params = []
    for key, value in tree_flatten(model.parameters()):
        if key.endswith(".alpha") or key.endswith(".beta"):
            value = mx.random.uniform(-0.8, 0.8, value.shape)
        params.append((key, value))
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("clamp", [True, False])
def test_whole_decode_bit_identical(clamp):
    model = _tiny_decoder_model()
    latents = mx.random.normal((2, 8, 23), key=mx.random.key(5))
    assert not fast.enabled()
    stock = np.array(model.decode(latents, clamp=clamp))
    on, detail = fast.set_enabled(True)
    assert on, detail
    switched = np.array(model.decode(latents, clamp=clamp))
    assert stock.tobytes() == switched.tobytes()


def test_non_float32_input_keeps_stock_path(monkeypatch):
    act = _activation(8, seed=1)
    fast.set_enabled(True)
    called = []
    monkeypatch.setattr(Activation1d, "fast", lambda self, x: called.append(1) or self.stock(x))
    act(mx.random.normal((1, 10, 8)).astype(mx.float16))
    assert not called
    act(mx.random.normal((1, 10, 8)))
    assert called == [1]


def test_single_channel_keeps_stock_path(monkeypatch):
    # groups == 1 leaves MLX's grouped path (TF32 GEMM on Neural-Accelerator GPUs): not reproducible
    act = _activation(1, seed=2)
    fast.set_enabled(True)
    called = []
    monkeypatch.setattr(Activation1d, "fast", lambda self, x: called.append(1) or self.stock(x))
    act(mx.random.normal((1, 10, 1)))
    assert not called


def test_failed_self_check_keeps_switch_off(monkeypatch):
    monkeypatch.setattr(fast, "compare_activation", lambda act, x: (False, "forced mismatch"))
    on, detail = fast.set_enabled(True)
    assert not on and "forced mismatch" in detail
    assert not fast.enabled()


def test_pipeline_hook_follows_overhead_option(capsys, monkeypatch):
    from minimax_h3_mlx.overhead import set_overhead_options
    from minimax_h3_mlx.pipeline import _apply_audio_fast_activation

    try:
        set_overhead_options(audio_fast_activation=True)
        _apply_audio_fast_activation()
        assert fast.enabled()
        set_overhead_options(audio_fast_activation=False)
        _apply_audio_fast_activation()
        assert not fast.enabled()
        fast.reset_for_tests()
        monkeypatch.setattr(fast, "compare_activation", lambda act, x: (False, "forced mismatch"))
        set_overhead_options(audio_fast_activation=True)
        _apply_audio_fast_activation()
        assert not fast.enabled()
        assert "self-check failed" in capsys.readouterr().out
    finally:
        set_overhead_options(audio_fast_activation=False)
