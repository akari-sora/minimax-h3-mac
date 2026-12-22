"""``VideoVAE.decode_chunks`` against ``decode`` on the GPU, in bfloat16, with P's decode switches.

The CPU tests (``test_stream_mux.py``) prove the chunked stitch equals the whole stitch in float32 on
the CPU. This repeats it where P actually runs: the Metal GPU, bfloat16 parameters and latents, fast
Q/K norm, the rotary cache, the decode buffer cache, the tile options, W8A8 projections when the
tiny decoder supports them, and the decoder with and without per-block evaluation. Each chunk's
stitch is evaluated on its own, as the streamed mux does.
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

from dataclasses import replace  # noqa: E402

from minimax_h3_mlx.video_vae import (  # noqa: E402
    VideoVAE,
    decode_buffer_cache,
    decoder_rope_cache,
    set_decoder_block_eval,
)
from test_video_vae_decode_cache import config, model  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


def _w8a8_sized_model() -> VideoVAE:
    """``model()`` with decoder widths the W8A8 rotation accepts (K % 32 == 0, N % 64 == 0, rotary dims % 6 == 0)."""
    mx.random.seed(0)
    vae = VideoVAE(replace(config(), decoder_attention_head_dim=96))
    for block in vae.decoder.transformer_blocks:
        block.scale1 = mx.random.normal(block.scale1.shape)
        block.scale2 = mx.random.normal(block.scale2.shape)
    vae.decoder.register_tokens = mx.random.normal(vae.decoder.register_tokens.shape)
    mx.eval(vae.parameters())
    vae.tile_sample_min_height = vae.tile_sample_min_width = 8
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


def _bf16_model(w8a8: str):
    vae = model() if w8a8 == "off" else _w8a8_sized_model()
    vae.set_dtype(mx.bfloat16)
    vae.set_fast_qk_norm(True)
    if w8a8 != "off":
        vae.set_decoder_w8a8(w8a8)
    return vae


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32)).view(np.uint32)


@pytest.fixture(params=[True, False], ids=["block-eval", "no-block-eval"])
def block_eval(request):
    """Both decoder schedules: per-block evaluation (default) and --video-vae-no-block-eval."""
    set_decoder_block_eval(request.param)
    yield request.param
    set_decoder_block_eval(True)


@pytest.mark.parametrize("w8a8", ["off", "fused"])
@pytest.mark.parametrize("latents", [5, 8, 11, 12, 13])
@pytest.mark.parametrize("options", [{}, {"decode_overlap": 2, "tight_tiles": True}])
def test_chunked_equals_whole_bf16_gpu(w8a8, latents, options, block_eval):
    try:
        vae = _bf16_model(w8a8)
    except Exception as exc:  # the tiny decoder may not fit the W8A8 tiling
        pytest.skip(f"W8A8 {w8a8} unavailable on the tiny decoder: {exc}")
    z = (mx.random.normal((1, 4, latents, 7, 7), key=mx.random.key(latents)) * 0.8).astype(mx.bfloat16)
    with decode_buffer_cache(64), decoder_rope_cache(True):
        whole = vae.decode(z, **options)
    whole = whole.transpose(0, 2, 3, 4, 1)
    mx.eval(whole)
    pieces = []
    with decode_buffer_cache(64), decoder_rope_cache(True):
        for chunk in vae.decode_chunks(z, **options):
            mx.eval(chunk)  # each chunk's stitch on its own, inside the cache scope, as the stream does
            pieces.append(chunk)
    joined = mx.concatenate(pieces, axis=1)
    assert joined.dtype == whole.dtype == mx.bfloat16
    assert joined.shape == whole.shape
    assert np.array_equal(_bits(joined), _bits(whole))
