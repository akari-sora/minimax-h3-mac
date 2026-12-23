"""A kept video decoder gives the bytes of a cold run: ``generate_cli.main`` in one worker against one run per clip.

The clips go through the real command line, the real low-memory pipeline call and the real mux (``--stream-mux`` or
the one-shot one). The DiT is a tiny real one and the video VAE a tiny real ``VideoVAE`` with the release's chunking
(17 frames, 4x in time, 16x in space), so whatever a kept decoder could carry from clip to clip (tile sizes, overlap,
dtype, the rotary cache, a finished W8A8 conversion) is there to go wrong. The text encoder and the audio VAE are the
stand-ins of ``test_audio_jobs``. The ``gpu`` tests need Metal: the fused W8A8 decoder is Metal kernels.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import minimax_h3_mlx.dit as dit_module  # noqa: E402
import minimax_h3_mlx.load as load_module  # noqa: E402
import minimax_h3_mlx.pipeline as pipeline_module  # noqa: E402
import minimax_h3_mlx.streaming as streaming_module  # noqa: E402
import minimax_h3_mlx.text_encoder as text_encoder_module  # noqa: E402
from minimax_h3_mlx import vae_w8a8, video_vae  # noqa: E402
from minimax_h3_mlx.config import PipelineConfig  # noqa: E402
from minimax_h3_mlx.media import resolve_ffmpeg  # noqa: E402
from minimax_h3_mlx.overhead import set_overhead_options  # noqa: E402
from minimax_h3_mlx.stream_mux import StreamMux  # noqa: E402
from minimax_h3_mlx.worker import Worker  # noqa: E402
from test_audio_jobs import AudioVAE, RecordingDiT, TextEncoder  # noqa: E402
from test_streaming_block import write_checkpoint  # noqa: E402

FFMPEG = resolve_ffmpeg()
STREAMING_LOADER = streaming_module.load_streaming_dit  # the real one: the fixture replaces it
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")

EXACT = ["--video-vae-no-block-eval", "--audio-fast-activation"]
FUSED = ["--video-vae-w8a8", "fused", "--video-vae-dtype", "bfloat16", "--video-vae-fast-qk-norm",
         "--video-vae-rope-cache", "--video-vae-tight-tiles", "--video-vae-decode-overlap", "16",
         "--video-vae-cache-mb", "64"]
CHIP = {"batch-tiles": ["--video-vae-batch-tiles", "4", "--video-vae-one-pass-kernels"],
        "gemm-tile": ["--video-vae-one-pass-kernels", "--video-vae-gemm-tile",
                      "qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2"]}


def tiny_video_vae() -> video_vae.VideoVAE:
    mx.random.seed(0)
    vae = video_vae.VideoVAE(video_vae.VideoVAEConfig(
        latent_channels=4, block_out_channels=(8, 8, 8, 8), layers_per_block=1, spatial_downsample_factors=(2, 2, 2, 2),
        temporal_downsample_factors=(1, 2, 2, 1), norm_num_groups=1, decoder_num_layers=2,
        decoder_num_attention_heads=2, decoder_attention_head_dim=96, decoder_num_register_tokens=1, decoder_ffn_mult=2,
        decoder_rope_dim_ratio=0.5, latents_mean=(0.1,) * 4, latents_std=(1.1,) * 4))
    for block in vae.decoder.transformer_blocks:  # these start at zero: every block would be the identity
        block.scale1, block.scale2 = mx.random.normal(block.scale1.shape), mx.random.normal(block.scale2.shape)
    vae.decoder.register_tokens = mx.random.normal(vae.decoder.register_tokens.shape)
    mx.eval(vae.parameters())
    vae.tile_sample_min_height = vae.tile_sample_min_width = 64
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 32
    return vae


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    """The pipeline class on tiny parts; yields the log of component loads."""
    loads: list[str] = []

    class LoadedTextEncoder(TextEncoder):
        def __init__(self, *a, **kw):
            super().__init__()

    def load_decoder(root, dtype, decoder_path):
        loads.append("video_vae")
        vae = tiny_video_vae()
        vae.set_dtype(dtype)
        return vae

    monkeypatch.setattr(text_encoder_module, "MiniMaxH3TextEncoder", LoadedTextEncoder)
    monkeypatch.setattr(streaming_module, "load_streaming_dit", lambda *a, **kw: loads.append("dit") or (RecordingDiT(), None))
    monkeypatch.setattr(load_module, "load_audio_vae", lambda path: loads.append("audio_vae") or AudioVAE())
    monkeypatch.setattr(pipeline_module, "_load_decode_video_vae", load_decoder)
    monkeypatch.setattr(pipeline_module, "_video_vae_decode_files", lambda *a: ["decoder file"])

    def from_pretrained(cls, checkpoint, **kw):
        pipe = cls(RecordingDiT(), TextEncoder(), tiny_video_vae(), AudioVAE(), PipelineConfig())
        pipe.dit = pipe.text_encoder = pipe.video_vae = pipe.audio_vae = None
        pipe._low_memory, pipe._checkpoint_root, pipe._text_encoder_path = True, tmp_path, tmp_path
        pipe._video_vae_dtype = pipeline_module._video_vae_dtype(kw["video_vae_dtype"])
        for name in ("cache_mb", "fast_qk_norm", "rope_cache", "decode_overlap", "tight_tiles", "w8a8", "batch_tiles"):
            setattr(pipe, f"_video_vae_{name}", kw[f"video_vae_{name}"])
        return pipe

    monkeypatch.setattr(pipeline_module.MiniMaxH3Pipeline, "from_pretrained", classmethod(from_pretrained))
    yield loads
    set_overhead_options()
    video_vae.set_gpu_post(False)
    video_vae.set_decoder_block_eval(True)
    vae_w8a8.set_decode_gemm_tile(None)
    vae_w8a8.set_one_pass_kernels(False)
    dit_module.set_sdpa_serial_heads(dit_module.SDPA_SERIAL_HEADS_DEFAULT)
    dit_module.set_sdpa_serial_min_rows(0)
    streaming_module.set_dit_resident_gb(0.0)


# canvas A, canvas B, then A again with another seed, and a draft-then-refine clip with a duration of its own
CLIPS = [("a fox", "--resolution", "96x64", "--seed", "3", "--duration", "1"),
         ("a red kite", "--resolution", "128x96", "--seed", "4", "--duration", "1"),
         ("a fox", "--resolution", "96x64", "--seed", "5", "--duration", "1"),
         ("two boats", "--resolution", "64x128", "--draft-resolution", "32x64", "--seed", "6", "--duration", "2")]


def _argv(clip, out, switches):
    return [*clip, "--checkpoint", "models/none", "--low-memory", "--steps", "3", "--ffmpeg", FFMPEG,
            "--output", str(out), *switches]


def _files(out: Path) -> tuple[str, str]:
    return tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (out, out.with_suffix(".wav")))


def _cold_then_worker(loads, tmp_path, switches, streamed=False):
    from minimax_h3_mlx import generate_cli

    if not streamed:  # without a block provider the AdaLN projections cannot be read again for the next clip
        switches = [*switches, "--keep-adaln"]

    cold, warm = [], []
    for name in ("cold", "warm"):
        (tmp_path / name).mkdir()
    for n, clip in enumerate(CLIPS):
        out = tmp_path / "cold" / f"{n}.mp4"
        assert generate_cli.main(_argv(clip, out, switches)) == 0
        cold.append(_files(out))
    assert loads.count("video_vae") == loads.count("audio_vae") == len(CLIPS)
    assert len(set(cold)) == len(CLIPS)  # the clips differ: a repeated file could not pass for the right one
    loads.clear()
    worker = Worker(keep_video_vae=True)
    for n, clip in enumerate(CLIPS):
        out = tmp_path / "warm" / f"{n}.mp4"
        assert worker.run(_argv(clip, out, switches)) == (0, None)
        warm.append(_files(out))
    assert sorted(loads) == ["audio_vae", "dit", "video_vae"]  # each once for all the clips
    assert warm == cold


@pytest.mark.parametrize("mux", [[], ["--decode-audio-first"], ["--stream-mux"]], ids=["one-shot", "audio-first", "stream"])
@pytest.mark.parametrize("post", [[], ["--video-vae-gpu-post"]], ids=["host-post", "gpu-post"])
def test_worker_clips_are_the_cold_runs_files(tiny, tmp_path, mux, post):
    """Four clips on three canvases. The float decoder: this one also runs without a GPU."""
    _cold_then_worker(tiny, tmp_path, [*mux, *post, "--video-vae-no-block-eval", "--video-vae-tight-tiles",
                                       "--video-vae-rope-cache", "--video-vae-cache-mb", "64"])


@gpu
@pytest.mark.parametrize("chip", list(CHIP))
@pytest.mark.parametrize("mux", [[], ["--stream-mux"]], ids=["one-shot", "stream"])
def test_worker_clips_are_the_cold_runs_files_fused_w8a8(tiny, tmp_path, mux, chip):
    """The production decoder: fused W8A8 in bf16, converted once and kept, with the exact and the per-chip switches."""
    _cold_then_worker(tiny, tmp_path, [*mux, *EXACT, "--video-vae-gpu-post", *FUSED, *CHIP[chip]])


@pytest.mark.parametrize("resident", [[], ["--dit-resident-gb", "32"]], ids=["streamed", "resident"])
def test_worker_clips_are_the_cold_runs_files_streamed_dit(tiny, monkeypatch, tmp_path, resident):
    """The DiT as a worker keeps it: blocks streamed from a checkpoint, one attention call over all heads, and with
    --dit-resident-gb the blocks of the first clip's first forward serve every later forward of every clip."""
    root = tmp_path / "dit"
    root.mkdir()
    dit = RecordingDiT()
    write_checkpoint(root, dit._dit, dit.config, quantized=False)
    providers = []

    def load(*a, **kw):
        tiny.append("dit")
        model, provider = STREAMING_LOADER(root)
        providers.append(provider)
        return model, provider

    monkeypatch.setattr(streaming_module, "load_streaming_dit", load)
    _cold_then_worker(tiny, tmp_path, ["--stream-mux", "--video-vae-gpu-post", "--video-vae-no-block-eval", "--stream-blocks",
                                       "--sdpa-serial-heads", "0", "--sdpa-serial-heads-min-rows", "8000",
                                       "--memory-limit-gb", "48", *resident], streamed=True)
    assert dit_module._sdpa_serial_heads == 0
    assert len(providers) == len(CLIPS) + 1  # one per cold run, one for the worker
    kept, blocks = providers[-1], dit.config.num_layers
    if resident:
        assert len(kept._resident) == blocks
        assert kept.resident_hits == sum(p.resident_hits + blocks for p in providers[:-1]) - blocks
    else:
        assert kept.resident_hits == 0


@pytest.mark.parametrize("route", ["default", "audio-first", "stream", "no-audio"])
def test_every_decode_route_keeps_the_decoder_and_reads_no_file_again(tiny, monkeypatch, tmp_path, route):
    """Each branch of the decode stage takes the kept decoder, and neither page-cache warm reads its file again."""
    warmed = []

    class Warm:
        def join(self):
            pass

    monkeypatch.setattr(pipeline_module, "_start_page_cache_warm", lambda files, chunk_mb=64: warmed.append(list(files)) or Warm())
    set_overhead_options(video_vae_prewarm=0.8, audio_first=route in ("audio-first", "stream"))
    options = dict(cache_mb=0.0, fast_qk_norm=False, rope_cache=False, decode_overlap=None, tight_tiles=False,
                   w8a8="off", batch_tiles=1, dtype="float32")
    options = {f"video_vae_{k}": v for k, v in options.items()}

    def call(pipe, seed, name):
        sink = StreamMux(tmp_path / name, FFMPEG, fps=24) if route == "stream" else None
        result = pipe("a fox", height=64, width=96, duration_seconds=1.0, num_inference_steps=3, seed=seed, verbose=False,
                      decode_audio=route != "no-audio", **({"video_sink": sink} if sink else {}))
        if sink:
            assert sink.started
            sink.finish()
        return result

    make = pipeline_module.MiniMaxH3Pipeline.from_pretrained
    cold = [call(make("models/none", **options), seed, f"cold{seed}.mp4") for seed in (1, 2)]
    assert tiny.count("video_vae") == 2 and all(warmed)
    tiny.clear(), warmed.clear()
    pipe = make("models/none", **options)
    pipe.set_keep_loaded(video_vae=True)
    kept = [call(pipe, seed, f"kept{seed}.mp4") for seed in (1, 2)]
    assert tiny.count("video_vae") == 1 and pipe.video_vae is None
    reads = [files for files in warmed if files]
    assert len(reads) == len(warmed) - (route in ("audio-first", "stream"))  # the second clip's only warm reads nothing
    for a, b in zip(cold, kept):
        assert np.array_equal(a.video, b.video)
        assert (a.audio is b.audio is None) or np.array_equal(a.audio, b.audio)
