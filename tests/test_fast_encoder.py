"""``--video-vae-encode-matmul`` against the plain convolutions: same shapes and, up to the rounding of float16 products, the same
numbers, for every convolution it takes over and for the whole tiled encode; everything it cannot take runs the plain way.

Small random modules, no weights needed. ``python -I -m pytest tests/test_fast_encoder.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
MLX_DEFAULT_DEVICE = "gpu"

from minimax_h3_mlx import fast_encoder as fast  # noqa: E402
from minimax_h3_mlx.video_vae import CausalConv3d, Downsample3d, ResnetBlock3d  # noqa: E402
from test_video_vae_encode import tiny  # noqa: E402

needs_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels need the GPU")


@pytest.fixture(autouse=True)
def _off_again():
    fast.set_fast_encoder(False)
    yield
    fast.set_fast_encoder(False)


def clip(frames, height, width, channels, seed=0):
    """Smooth content with a mean far from zero and one loud corner, as the activations of the real encoder have."""
    mx.random.seed(seed)
    x = mx.random.normal((1, frames, height, width, channels)) + 3 * mx.sin(mx.arange(width) / 5)[:, None] + 8
    x[:, 0, :2, :2] = 40
    return x


def error(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype == mx.float32
    got, want = np.array(got), np.array(want)
    return float(np.sqrt(((got - want) ** 2).mean()) / want.std()), float(np.abs(got - want).max() / want.std())


def refuse(*_, **__):
    raise AssertionError("not the way this input should take")


@needs_gpu
@pytest.mark.parametrize("frames,height,width,channels,out_channels", [
    (17, 32, 32, 128, 128), (5, 16, 24, 64, 128), (1, 8, 8, 128, 64), (2, 4, 12, 256, 256), (3, 20, 4, 64, 64)])
def test_residual_block(monkeypatch, frames, height, width, channels, out_channels):
    """Norm, activation, both convolutions, the 1x1x1 shortcut and the addition."""
    block, x = ResnetBlock3d(channels, out_channels, num_groups=16), clip(frames, height, width, channels)
    block.norm1.weight, block.norm1.bias = mx.random.uniform(0.5, 2, (channels,)), mx.random.normal((channels,))
    block.conv2.bias = mx.random.normal((out_channels,))
    plain = block(x)
    fast.set_fast_encoder(True)
    monkeypatch.setattr(CausalConv3d, "__call__", refuse)
    rms, worst = error(block(x), plain)
    assert rms < 3e-3 and worst < 5e-2


@needs_gpu
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("frames,height,width", [(17, 16, 24), (5, 8, 8), (4, 12, 8), (2, 6, 10), (1, 4, 4), (9, 7, 9)])
def test_downsampling(monkeypatch, stride, frames, height, width):
    down, x = Downsample3d(32, 48, stride, 2), clip(frames, height, width, 32)
    down.conv.bias = mx.random.normal((48,))
    plain = down(x)
    fast.set_fast_encoder(True)
    monkeypatch.setattr(CausalConv3d, "__call__", refuse)
    rms, worst = error(down(x), plain)
    assert rms < 3e-3 and worst < 5e-2


@needs_gpu
@pytest.mark.parametrize("channels", [3, 4, 6])
def test_first_convolution(channels):
    conv, x = CausalConv3d(channels, 32, 3, spatial_padding=1, temporal_padding=2), clip(6, 9, 14, channels)
    plain = conv(x)
    fast.set_fast_encoder(True)
    assert fast.unfold_fits(conv, x)
    rms, worst = error(fast.unfolded(conv, x), plain)
    assert rms < 3e-3 and worst < 5e-2


@needs_gpu
def test_strips(monkeypatch):
    """A clip too large for one strip is convolved in several rows of blocks. The numbers are the same up to the last bits of the
    matrix product, which MLX computes with another kernel when it has few rows."""
    block, down, x = ResnetBlock3d(64, 64, num_groups=16), Downsample3d(64, 64, 2, 2), clip(5, 40, 24, 64)
    fast.set_fast_encoder(True)
    whole = [block(x), down(x)]
    calls = []
    first = mx.concatenate
    monkeypatch.setattr(mx, "concatenate", lambda parts, **kw: calls.append(len(parts)) or first(parts, **kw))
    for size in (1, 3 << 20, 5 << 20):
        monkeypatch.setattr(fast, "STRIP_BYTES", size)
        for want, module in zip(whole, (block, down)):
            assert error(module(x), want)[1] < 5e-3
    assert calls[:3] == [10, 10, 20]  # one row of blocks at a time: twice in the block, once in the downsampling


@needs_gpu
def test_whole_encode():
    """The tiled encode of a clip with two chunks: the released chunking, a small random encoder."""
    vae = tiny(block_out_channels=(64, 128), norm_num_groups=16)
    mx.random.seed(1)
    x = mx.random.uniform(-2, 2, (1, 3, 22, 24, 32))
    plain = vae.encode(x)
    fast.set_fast_encoder(True)
    rms, worst = error(vae.encode(x), plain)
    assert 0 < rms < 5e-3 and worst < 5e-2


@needs_gpu
def test_sizes_and_types_it_leaves_alone(monkeypatch):
    """Half-precision, batched, narrow and odd-sized inputs run the plain convolution, bit for bit."""
    fast.set_fast_encoder(True)
    block, good = ResnetBlock3d(64, 64, num_groups=16), clip(2, 8, 8, 64)
    assert fast.block_fits(block, good)
    monkeypatch.setattr(fast, "winograd", refuse)
    cases = [(block, x) for x in (good.astype(mx.bfloat16), mx.concatenate([good] * 2), good[:, :, :6], good[:, :, :, :7])]
    cases += [(ResnetBlock3d(64, 64, num_groups=32), good), (ResnetBlock3d(32, 32, num_groups=8), good[..., :32])]
    for module, x in cases:
        got = module(x)
        fast.set_fast_encoder(False)
        assert mx.array_equal(got, module(x))
        fast.set_fast_encoder(True)


@needs_gpu
def test_other_weights_loaded_into_the_module_are_used():
    fast.set_fast_encoder(True)
    block, other = (ResnetBlock3d(64, 64, num_groups=16) for _ in range(2))
    x = clip(2, 8, 8, 64)
    block(x)  # keeps the transformed weights
    block.update(other.parameters())
    assert mx.array_equal(block(x), other(x))


def test_off_by_default_and_never_on_the_cpu(monkeypatch):
    monkeypatch.setattr(fast, "_kernels", refuse)
    vae = tiny(block_out_channels=(64, 64), norm_num_groups=16)
    x = mx.random.uniform(-2, 2, (1, 3, 5, 16, 16))
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        plain = vae.encode(x)
        fast.set_fast_encoder(True)
        assert mx.array_equal(vae.encode(x), plain)
    finally:
        mx.set_default_device(previous)


def test_every_run_of_the_command_sets_it():
    """One process that runs the command line twice does not keep the last run's choice."""
    source = (ROOT / "minimax_h3_mlx" / "generate_cli.py").read_text()
    assert "set_fast_encoder(args.video_vae_encode_matmul)" in source
    from minimax_h3_mlx.generate_cli import build_parser

    parse = build_parser().parse_args
    assert parse(["x", "--video-vae-encode-matmul"]).video_vae_encode_matmul is True
    assert parse(["x"]).video_vae_encode_matmul is parse(["x", "--no-video-vae-encode-matmul"]).video_vae_encode_matmul is False
