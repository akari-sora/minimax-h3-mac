"""Tiny CPU-only decoding checks, with the real planner and CLI."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import mlx.core as mx
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules
from minimax_h3_mlx.video_vae import VideoVAEConfig, ViTDecoder3d
from minimax_h3_mlx.generate_cli import main, parse_args
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
from test_video_vae_decode_cache import model


class TightTileTests(unittest.TestCase):
    def test_real_geometry(self):
        vae = model()
        vae.config = VideoVAEConfig()
        for size, expected in [
            (480, ([0, 224], [256]*2, [32])),
            (864, ([0, 208, 416, 624], [240]*4, [32]*3)),
        ]:
            self.assertEqual(vae._split_tiles(size, 256, 32, tight=True), expected)
        self.assertEqual(vae._split_tiles(864, 256, 32)[1], [256]*4)

    def test_all_aligned_sizes(self):
        vae = model()
        vae.config = VideoVAEConfig()
        for overlap in range(16, 256, 16):
            for size in range(16, 2561, 16):
                original = vae._split_tiles(size, 256, overlap)
                starts, widths, overlaps = vae._split_tiles(size, 256, overlap, tight=True)
                self.assertEqual(len(starts), len(original[0]))
                self.assertEqual(starts[0], 0)
                self.assertEqual(starts[-1] + widths[-1], size)
                self.assertLessEqual(sum(widths), sum(original[1]))
                self.assertTrue(all(x%16 == 0 for x in starts+widths+overlaps))
                self.assertTrue(all(y > x for x,y in zip(starts,starts[1:])))
                for j,o in enumerate(overlaps):
                    self.assertGreaterEqual(o,overlap)
                    self.assertEqual(starts[j]+widths[j]-starts[j+1],o)
                if len(starts)>1:
                    self.assertLess(sum(widths)-len(widths)*16-overlap*len(overlaps),size)

    def test_real_decode_isolation(self):
        vae = model()
        x = mx.random.normal((1,4,8,7,5))
        image = mx.random.normal((1,3,5,16,16))
        enc0 = vae.encode(image)
        base = vae.decode(x,decode_overlap=2)
        mx.eval(enc0,base)
        calls=[]
        original=ViTDecoder3d.__call__
        def capture(obj,z):
            calls.append(tuple(z.shape[2:4]))
            return original(obj,z)
        with patch.object(ViTDecoder3d,"__call__",capture):
            out=vae.decode(x,decode_overlap=2,tight_tiles=True)
            mx.eval(out)
        self.assertTrue(calls)
        self.assertEqual(set(calls),{(4,3)})
        self.assertEqual(out.shape,base.shape)
        self.assertEqual(tuple(out.shape[-2:]),(14,10))
        self.assertTrue(mx.isfinite(out).all().item())
        self.assertTrue(mx.array_equal(base,vae.decode(x,decode_overlap=2)).item())
        self.assertTrue(mx.array_equal(enc0,vae.encode(image)).item())
        self.assertEqual(vae.tile_sample_min_width,8)
        small=mx.random.normal((1,4,5,4,3))
        self.assertTrue(mx.array_equal(vae.decode(small,tight_tiles=True),vae.decode(small)).item())

    def test_cli_and_pipeline(self):
        base=["prompt","--checkpoint","unused"]
        self.assertIs(parse_args(base,env={}).video_vae_tight_tiles,False)
        class Captured(Exception):pass
        for flags,expected in [([],False),(["--video-vae-tight-tiles"],True)]:
            with patch.object(MiniMaxH3Pipeline,"from_pretrained",side_effect=Captured) as loader:
                with self.assertRaises(Captured):main(base+flags)
                self.assertIs(loader.call_args.kwargs["video_vae_tight_tiles"],expected)
        class Stub:
            def set_fast_qk_norm(self,enabled):pass
            def decode(self,z,**kwargs):
                self.last=kwargs
                return mx.zeros((1,3,2,4,4))
        p=MiniMaxH3Pipeline(None,None,None,None)
        p._video_config=SimpleNamespace(latents_mean=[0]*4,latents_std=[1]*4,latent_channels=4)
        p._dit_config=SimpleNamespace(patch_size=(1,1,1))
        p.video_vae=Stub()
        p._video_vae_tight_tiles=True
        p._video_vae_decode_overlap=32
        p._decode_video(mx.zeros((1,32,4)),2,4,4)
        self.assertEqual(p.video_vae.last,{"decode_overlap":32,"tight_tiles":True})

if __name__=="__main__":
    mx.set_default_device(mx.cpu)
    unittest.main()
