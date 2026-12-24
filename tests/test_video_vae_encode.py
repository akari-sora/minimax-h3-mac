"""The video encode runs only the frames its kept latents see, and ``--video-vae-encode-cache-mb`` only changes where buffers
come from: on the GPU both give the bits of the plain encode (whole chunks, trailing latents dropped afterwards). The CPU's
convolution rounds the last bits by the size of its input, so there the shorter chunk is compared closely, not bit for bit.

A small random encoder with the released chunking (17 frames, 5 latents a chunk, 3 dropped, tiled). No weights needed.
``python -I tests/test_video_vae_encode.py`` or pytest.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

MLX_DEFAULT_DEVICE = "cpu"  # tests/conftest.py

from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline  # noqa: E402
from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig  # noqa: E402


def tiny(**change) -> VideoVAE:
    settings = dict(latent_channels=4, block_out_channels=(8, 8), layers_per_block=1, spatial_downsample_factors=(2, 2),
                    temporal_downsample_factors=(2, 2), norm_num_groups=1, decoder_num_layers=1,
                    decoder_num_attention_heads=2, decoder_attention_head_dim=12, decoder_num_register_tokens=1,
                    decoder_ffn_mult=2, decoder_rope_dim_ratio=0.5, clip_length=17, token_drop=3,
                    latents_mean=(0.1,) * 4, latents_std=(0.9,) * 4)
    mx.random.seed(0)
    vae = VideoVAE(VideoVAEConfig(**{**settings, **change}))
    mx.eval(vae.parameters())
    vae.tile_sample_min_height = vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


def whole_chunks(vae: VideoVAE, x: mx.array) -> mx.array:
    """The encode as the reference does it: pad to whole chunks, encode them all, drop the trailing latents."""
    n = vae.config.clip_length
    x = x.transpose(0, 2, 3, 4, 1)
    if x.shape[1] % n:
        pad = -x.shape[1] % n
        x = mx.concatenate([x, mx.broadcast_to(x[:, -1:], (x.shape[0], pad, *x.shape[2:]))], axis=1)
    out = mx.concatenate([vae._encode_clip(x[:, i : i + n]) for i in range(0, x.shape[1], n)], axis=1)
    return (out[:, : -vae.config.token_drop] if vae.config.token_drop else out).transpose(0, 4, 1, 2, 3)


def compare_with_whole_chunks(exact: bool):
    for change in ({}, {"token_drop": 0}, {"token_drop": 4}, {"clip_length": 5, "token_drop": 1}):
        vae = tiny(**change)
        for frames in (1, 3, 5, 17, 20, 22, 39):
            x = mx.random.normal((2 if frames == 22 else 1, 3, frames, 24, 20))
            expected = whole_chunks(vae, x)
            seen, encode_clip = [], vae._encode_clip
            vae._encode_clip = lambda clip: (seen.append(clip.shape[1]), encode_clip(clip))[1]
            got = vae.encode(x)
            del vae._encode_clip
            assert got.shape == expected.shape, (change, frames, got.shape, expected.shape)
            assert float(mx.max(mx.abs(got)).item()) > 0.05
            same = mx.array_equal(got, expected) if exact else mx.allclose(got, expected, rtol=0, atol=1e-6)
            assert same.item(), (change, frames, float(mx.max(mx.abs(got - expected)).item()))
            last = (vae.tokens_chunk_size - vae.config.token_drop - 1) * 4 + 1
            assert seen == [vae.config.clip_length] * (len(seen) - 1) + [last], (change, frames, seen)


def test_the_kept_latents_do_not_need_the_other_frames():
    compare_with_whole_chunks(exact=False)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")
def test_same_bits_on_the_gpu():
    previous = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        compare_with_whole_chunks(exact=True)
    finally:
        mx.set_default_device(previous)


def test_a_reference_video_encodes_five_frames_of_its_last_chunk():
    vae, seen = tiny(), []
    vae._encode_clip = lambda clip: (seen.append(clip.shape[1]), mx.zeros((1, (clip.shape[1] + 3) // 4, 2, 2, 8)))[1]
    assert vae.encode(mx.zeros((1, 3, 124, 8, 8))).shape == (1, 8, 37, 2, 2)  # the 37 latents of a 124-frame clip
    assert seen == [17] * 7 + [5]


def test_dropping_a_whole_chunk_is_refused():
    try:
        tiny(token_drop=5).encode(mx.zeros((1, 3, 17, 16, 16)))
    except ValueError as error:
        assert "token_drop 5" in str(error)
    else:
        raise AssertionError("token_drop 5 of 5 latents was accepted")


def limit_now() -> int:
    limit = mx.set_cache_limit(0)
    mx.set_cache_limit(limit)
    return limit


def test_every_condition_encode_runs_under_the_cache_and_gives_the_limit_back():
    vae = tiny()
    pipe = MiniMaxH3Pipeline(None, None, vae, None)
    pipe._dit_config = SimpleNamespace(patch_size=(1, 2, 2))
    limits, encode_clip = [], vae._encode_clip
    vae._encode_clip = lambda clip: (limits.append(limit_now()), encode_clip(clip))[1]
    from PIL import Image

    rng = np.random.default_rng(1)
    picture = Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
    video = rng.integers(0, 255, (22, 32, 32, 3), dtype=np.uint8)
    prepared = [{"kind": "image", "image": picture, "waveform": None},
                {"kind": "video", "image": None, "frames": video, "waveform": None}]
    context = {"frames": video[:5]}
    previous, runs = mx.set_cache_limit(0), []
    try:
        for cache_mb in (0.0, 64.0):
            pipe._video_vae_encode_cache_mb, limits[:] = cache_mb, []
            rows, _, blocks = pipe._encode_conditions(prepared, context, None)
            frames = pipe._encode_keyframes_cached([picture], 32, 32)
            assert set(limits) == {int(cache_mb * 2**20)} and len(limits) == 1 + 1 + 2 + 1, limits
            assert limit_now() == 0 and mx.get_cache_memory() == 0
            assert [block.kind for block in blocks] == ["image", "video"]
            runs.append((rows, frames))
        def broken(clip):
            raise RuntimeError("encode failed")

        vae._encode_clip = broken
        for encode in (lambda: pipe._encode_conditions(prepared, context, None),
                       lambda: pipe._encode_keyframes_cached([picture], 32, 32)):
            try:
                encode()
            except RuntimeError as error:
                assert "encode failed" in str(error)
            else:
                raise AssertionError("the failed encode went unnoticed")
            assert limit_now() == 0 and mx.get_cache_memory() == 0
    finally:
        mx.set_cache_limit(previous)
    assert all(mx.array_equal(a, b).item() for a, b in zip(*runs))


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
