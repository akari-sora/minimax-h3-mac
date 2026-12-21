"""CPU-only tiled decode overlap checks, no model weights."""
import contextlib
import io
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import mlx.core as mx
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules
from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig
from minimax_h3_mlx.generate_cli import parse_args, main
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
from test_video_vae_decode_cache import model


def test_tile_counts_and_invalid_before_work():
    vae = model()
    # Stock geometry's true spatial ratio is 16.
    vae.config = VideoVAEConfig()
    vae.tile_sample_min_height = vae.tile_sample_min_width = 256
    counts = {}
    for overlap in (64, 32, 16):
        counts[overlap] = tuple(len(vae._split_tiles(size, 256, overlap)[0]) for size in (480, 864))
    assert counts == {64:(3,5), 32:(2,4), 16:(2,4)}, counts
    class Untouchable:
        def transpose(self,*args): raise AssertionError("validation happened after work")
    for invalid in (0, -16, 1, 31, 255, 256, 272, True, 1.5):
        try: vae.decode(Untouchable(), decode_overlap=invalid)
        except ValueError: pass
        else: raise AssertionError(invalid)
    print("PASS tile counts", counts, "and validation before work")


def test_real_cpu_decode_and_encoder_isolation():
    vae=model()
    before=(vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width)
    x=mx.random.normal((1,4,5,8,8))
    y=mx.random.normal((1,4,8,6,10))
    a=vae.decode(x); b=vae.decode(x,decode_overlap=4)
    c=vae.decode(x,decode_overlap=2); d=vae.decode(y,decode_overlap=2); e=vae.decode(x)
    mx.eval(a,b,c,d,e)
    assert mx.array_equal(a,b).item() and mx.array_equal(a,e).item()
    assert a.shape==b.shape==c.shape and d.shape[3:]==(12,20)
    assert (vae.tile_sample_min_overlap_height,vae.tile_sample_min_overlap_width)==before
    # Count actual decoder calls for one clip's full 14x14 pixel canvas.
    from minimax_h3_mlx.video_vae import ViTDecoder3d
    calls = [0]
    old_call = ViTDecoder3d.__call__
    def counted(self, z):
        calls[0] += 1
        return old_call(self, z)
    ViTDecoder3d.__call__ = counted
    try:
        count_latents = mx.random.normal((1,4,5,7,7))
        vae.decode(count_latents); stock_tiles = calls[0]; calls[0] = 0
        vae.decode(count_latents, decode_overlap=2); reduced_tiles = calls[0]
        assert (stock_tiles, reduced_tiles) == (9, 4), (stock_tiles, reduced_tiles)
    finally:
        ViTDecoder3d.__call__ = old_call
    print("PASS actual tiny tiled decoder calls",stock_tiles,"->",reduced_tiles)
    image=mx.random.normal((1,3,5,16,16))
    original=vae.encode(image); mx.eval(original)
    vae.decode(x,decode_overlap=2)
    later=vae.encode(image); mx.eval(later)
    assert mx.array_equal(original,later).item()
    # A failed invocation leaves defaults untouched.
    try: vae.decode(x,decode_overlap=8)
    except ValueError: pass
    else: raise AssertionError("tile-sized overlap accepted")
    after=vae.decode(x); mx.eval(after)
    assert mx.array_equal(a,after).item()
    print("PASS real CPU chunked/multiple-size decode, default equality and encoder isolation")


def test_cli_and_main_forward():
    base=["prompt","--checkpoint","unused"]
    assert parse_args(base,env={}).video_vae_decode_overlap is None
    for val in ("16","32","64","240"):
        assert parse_args(base+["--video-vae-decode-overlap",val],env={}).video_vae_decode_overlap==int(val)
    for val in ("0","-16","1","31","255","256","bad"):
        with contextlib.redirect_stderr(io.StringIO()):
            try: parse_args(base+["--video-vae-decode-overlap",val],env={})
            except SystemExit as exc: assert exc.code==2
            else: raise AssertionError(val)
    # Call actual CLI main but intercept before any model load or inference.
    class Reached(Exception): pass
    old=MiniMaxH3Pipeline.__dict__["from_pretrained"]
    seen=[]
    def capture(cls,*args,**kwargs):
        seen.append(kwargs["video_vae_decode_overlap"]); raise Reached()
    MiniMaxH3Pipeline.from_pretrained=classmethod(capture)
    try:
        for extra in ([],["--video-vae-decode-overlap","32"]):
            try: main(base+extra)
            except Reached: pass
            else: raise AssertionError("expected intercepted loader")
        assert seen==[None,32],seen
    finally:
        MiniMaxH3Pipeline.from_pretrained=old
    print("PASS CLI validation and actual main-to-loader forwarding")


def test_pipeline_decode_forward():
    from types import SimpleNamespace
    class Stub:
        def __init__(self): self.calls=[]
        def set_fast_qk_norm(self,enabled): pass
        def decode(self,z,**kwargs): self.calls.append(kwargs); return mx.zeros((1,3,2,4,4))
    pipe=MiniMaxH3Pipeline(None,None,None,None)
    pipe._video_config=SimpleNamespace(latents_mean=[0]*4,latents_std=[1]*4,latent_channels=4)
    pipe._dit_config=SimpleNamespace(patch_size=(1,1,1))
    pipe.video_vae=Stub(); rows=mx.zeros((1,32,4))
    pipe._decode_video(rows,2,4,4)
    pipe._video_vae_decode_overlap=32
    pipe._decode_video(rows,2,4,4)
    assert pipe.video_vae.calls==[{},{"decode_overlap":32}]
    print("PASS pipeline decoder forwarding")


if __name__=="__main__":
    mx.set_default_device(mx.cpu)
    test_tile_counts_and_invalid_before_work()
    test_real_cpu_decode_and_encoder_isolation()
    test_cli_and_main_forward()
    test_pipeline_decode_forward()
