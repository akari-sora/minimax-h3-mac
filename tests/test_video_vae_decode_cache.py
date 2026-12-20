"""``--video-vae-cache-mb`` must change where decode buffers come from, never the decoded values.

Also checks that the previous cache limit comes back (and is never lowered), and that
``--video-vae-fast-qk-norm`` is off by default and stays close to the reference when on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig, decode_buffer_cache


def config() -> VideoVAEConfig:
    return VideoVAEConfig(
        latent_channels=4,
        block_out_channels=(8,),
        layers_per_block=1,
        spatial_downsample_factors=(2,),
        temporal_downsample_factors=(2,),
        norm_num_groups=1,
        decoder_num_layers=2,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=12,
        decoder_num_register_tokens=1,
        decoder_ffn_mult=2,
        decoder_rope_dim_ratio=0.5,
        clip_length=5,
        token_drop=1,
    )


def model() -> VideoVAE:
    mx.random.seed(0)
    vae = VideoVAE(config())
    # scale1/scale2 and the register tokens initialise to zero, which would make every block the
    # identity and the comparison vacuous
    for block in vae.decoder.transformer_blocks:
        block.scale1 = mx.random.normal(block.scale1.shape)
        block.scale2 = mx.random.normal(block.scale2.shape)
    vae.decoder.register_tokens = mx.random.normal(vae.decoder.register_tokens.shape)
    mx.eval(vae.parameters())
    vae.tile_sample_min_height = vae.tile_sample_min_width = 8
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


def current_cache_limit() -> int:
    limit = mx.set_cache_limit(0)
    mx.set_cache_limit(limit)
    return limit


def test_decode_cache_is_bit_identical_and_restores_the_limit() -> None:
    vae = model()
    latents = mx.random.normal((1, 4, 5, 8, 8))
    mx.eval(latents)
    previous = mx.set_cache_limit(0)
    try:
        stock = vae.decode(latents)
        mx.eval(stock)
        with decode_buffer_cache(256):
            assert current_cache_limit() == 256 * 2**20
            cached = vae.decode(latents)
            mx.eval(cached)
        assert current_cache_limit() == 0, current_cache_limit()
        assert mx.get_cache_memory() == 0, mx.get_cache_memory()
        assert stock.shape == (1, 3, 8, 16, 16), stock.shape
        assert float(mx.max(mx.abs(stock)).item()) > 0.0
        assert mx.array_equal(stock, cached).item(), float(mx.max(mx.abs(stock - cached)).item())

        # a larger existing limit is kept, and nothing is cleared on the way out
        mx.set_cache_limit(1 << 30)
        with decode_buffer_cache(256):
            assert current_cache_limit() == 1 << 30
        assert current_cache_limit() == 1 << 30
        with decode_buffer_cache(0):
            assert current_cache_limit() == 1 << 30
    finally:
        mx.set_cache_limit(previous)


def test_fast_qk_norm_is_off_by_default_and_close() -> None:
    vae = model()
    assert not any(block.attn.fast_qk_norm for block in vae.decoder.transformer_blocks)
    latents = mx.random.normal((1, 4, 5, 8, 8))
    stock = vae.decode(latents)
    vae.set_fast_qk_norm(True)
    assert all(block.attn.fast_qk_norm for block in vae.decoder.transformer_blocks)
    fast = vae.decode(latents)
    vae.set_fast_qk_norm(False)
    again = vae.decode(latents)
    mx.eval(stock, fast, again)
    assert mx.array_equal(stock, again).item()
    assert mx.allclose(stock, fast, rtol=1e-3, atol=1e-3).item(), float(mx.max(mx.abs(stock - fast)).item())


def test_pipeline_decode_applies_both_switches() -> None:
    """The pipeline's decode path: ``MiniMaxH3Pipeline._decode_video`` with the switches set."""
    from types import SimpleNamespace

    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

    class StubVAE:
        config = None

        def __init__(self):
            self.seen_limit = None
            self.fast_qk_norm = None

        def set_fast_qk_norm(self, enabled):
            self.fast_qk_norm = enabled

        def decode(self, latents):
            self.seen_limit = current_cache_limit()
            b, _, f, h, w = latents.shape
            return mx.zeros((b, 3, f, h, w), latents.dtype)

    cfg = config()
    cfg.latents_mean = (0.0,) * cfg.latent_channels
    cfg.latents_std = (1.0,) * cfg.latent_channels
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    pipe._video_config = cfg
    pipe._dit_config = SimpleNamespace(patch_size=(1, 1, 1))
    rows = mx.random.normal((1, 2 * 4 * 4, cfg.latent_channels))
    previous = mx.set_cache_limit(0)
    try:
        for cache_mb, fast in ((0.0, False), (256.0, True)):
            stub = StubVAE()
            pipe.video_vae = stub
            pipe._video_vae_cache_mb = cache_mb
            pipe._video_vae_fast_qk_norm = fast
            frames = pipe._decode_video(rows, 2, 4, 4)
            assert frames.shape == (2, 4, 4, 3), frames.shape
            assert stub.seen_limit == int(cache_mb * 2**20), stub.seen_limit
            assert stub.fast_qk_norm is fast
            assert current_cache_limit() == 0
    finally:
        mx.set_cache_limit(previous)


def main() -> None:
    test_decode_cache_is_bit_identical_and_restores_the_limit()
    test_fast_qk_norm_is_off_by_default_and_close()
    test_pipeline_decode_applies_both_switches()
    print("video VAE decode cache: bit-identical, limit restored, applied by the pipeline; fast q/k norm off by default and close")


if __name__ == "__main__":
    main()
