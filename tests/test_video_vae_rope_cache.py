"""Small real-MLX CPU checks, no model weights and no GPU."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import mlx.core as mx
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules
from minimax_h3_mlx.video_vae import decoder_rope_cache, ViTRotaryPosEmbed
from minimax_h3_mlx.generate_cli import parse_args
from test_video_vae_decode_cache import model


def test_tiled_chunked_decode_matches_and_reuses():
    vae = model()
    count = [0]
    original = ViTRotaryPosEmbed.__call__
    def counted(self, positions):
        count[0] += 1
        return original(self, positions)
    ViTRotaryPosEmbed.__call__ = counted
    try:
        # Multiple chunks, nine equal spatial tiles per chunk.
        z = mx.random.normal((1, 4, 5, 8, 8))
        stock = vae.decode(z); mx.eval(stock); stock_calls = count[0]
        count[0] = 0
        with decoder_rope_cache(True):
            fast = vae.decode(z); mx.eval(fast); fast_calls = count[0]
        assert stock_calls > 1 and fast_calls == 1, (stock_calls, fast_calls)
        assert mx.array_equal(stock, fast).item()
        # Different batch and spatial tile sizes must not collide. Context ends on exception.
        count[0] = 0
        with decoder_rope_cache(True):
            vae.decoder(mx.random.normal((1, 3, 2, 2, 4)))
            vae.decoder(mx.random.normal((2, 3, 2, 2, 4)))
            vae.decoder(mx.random.normal((1, 3, 2, 3, 4)))
            vae.decoder(mx.random.normal((1, 3, 2, 2, 4)))
        assert count[0] == 3, count[0]
        try:
            with decoder_rope_cache(True):
                vae.decoder(mx.random.normal((1, 3, 2, 2, 4)))
                raise RuntimeError("check cleanup")
        except RuntimeError:
            pass
        before = count[0]
        vae.decoder(mx.random.normal((1, 3, 2, 2, 4)))
        assert count[0] == before + 1
        with decoder_rope_cache(False):
            vae.decoder(mx.random.normal((1, 3, 2, 2, 4)))
            vae.decoder(mx.random.normal((1, 3, 2, 2, 4)))
        assert count[0] == before + 3
        print(f"PASS real tiled/chunked decode identical; rotary constructions {stock_calls} -> {fast_calls}; shape and cleanup checks")
    finally:
        ViTRotaryPosEmbed.__call__ = original


def test_cli_default_and_flag():
    base = ["prompt", "--checkpoint", "unused"]
    assert not parse_args(base, env={}).video_vae_rope_cache
    assert parse_args(base + ["--video-vae-rope-cache"], env={}).video_vae_rope_cache
    print("PASS CLI default and explicit flag")


def test_pipeline_wraps_only_opted_in_decode():
    from types import SimpleNamespace
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
    from minimax_h3_mlx.video_vae import _decoder_rope_cache
    class StubVAE:
        config = None
        def set_fast_qk_norm(self, enabled): pass
        def decode(self, z):
            self.cache_seen = _decoder_rope_cache.get()
            return mx.zeros((1, 3, 2, 4, 4))
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    pipe._video_config = SimpleNamespace(latents_mean=[0]*4, latents_std=[1]*4, latent_channels=4)
    pipe._dit_config = SimpleNamespace(patch_size=(1, 1, 1))
    pipe.video_vae = StubVAE()
    rows = mx.zeros((1, 2 * 4 * 4, 4))
    pipe._decode_video(rows, 2, 4, 4)
    assert pipe.video_vae.cache_seen is None
    pipe._video_vae_rope_cache = True
    pipe._decode_video(rows, 2, 4, 4)
    assert isinstance(pipe.video_vae.cache_seen, dict)
    assert _decoder_rope_cache.get() is None
    print("PASS pipeline enables context only around opted-in decode")


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    test_tiled_chunked_decode_matches_and_reuses()
    test_cli_default_and_flag()
    test_pipeline_wraps_only_opted_in_decode()
