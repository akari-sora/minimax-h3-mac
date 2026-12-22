"""The real low-memory ``MiniMaxH3Pipeline.__call__`` with ``video_sink`` / ``--warm-video-vae``.

A tiny real DiT and recording stand-ins for the text encoder and both VAEs (the stand-in video VAE has
``decode`` and a matching ``decode_chunks``), with the low-memory loaders patched to return them, so
the decode stage's own branches run: the streamed branch must produce the same frames, sound and MP4
bytes as the default route, load audio before video, and join the page-cache warm before the VAE load.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
MLX_DEFAULT_DEVICE = "cpu"

import minimax_h3_mlx.load as load_module  # noqa: E402
import minimax_h3_mlx.pipeline as pipeline_module  # noqa: E402
import minimax_h3_mlx.streaming as streaming_module  # noqa: E402
import minimax_h3_mlx.text_encoder as text_encoder_module  # noqa: E402
from minimax_h3_mlx.config import PipelineConfig  # noqa: E402
from minimax_h3_mlx.media import resolve_ffmpeg, save_mp4  # noqa: E402
from minimax_h3_mlx.overhead import set_overhead_options  # noqa: E402
from minimax_h3_mlx.stream_mux import StreamMux  # noqa: E402
from test_audio_jobs import AudioVAE, RecordingDiT, TextEncoder  # noqa: E402

FFMPEG = resolve_ffmpeg()
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")


class ChunkedVideoVAE:
    """``decode`` (channels first) and ``decode_chunks`` (channels last, uneven pieces) of one clip."""

    config = SimpleNamespace(latent_channels=4, spatial_compression_ratio=16, latents_mean=[0.0] * 4,
                             latents_std=[1.0] * 4)

    def __init__(self, log):
        self.log = log

    def set_fast_qk_norm(self, flag):
        pass

    def _frames(self, latents):  # (B, C, F, H, W) -> (B, 3, 17n+5 frames, 16H, 16W)
        f = latents.shape[2]
        frames = (f - 2) // 5 * 17 + 5
        x = mx.repeat(mx.repeat(latents[:, :3], 16, axis=3), 16, axis=4)
        x = mx.repeat(x, 4, axis=2)[:, :, :frames]
        return mx.tanh(x * 0.7)

    def decode(self, latents, **kw):
        self.log.append("video_decode")
        return self._frames(latents)

    def decode_chunks(self, latents, **kw):
        self.log.append("video_decode_chunks")
        whole = self._frames(latents).transpose(0, 2, 3, 4, 1)
        total = whole.shape[1]
        for a, b in ((0, 7), (7, 8), (8, 25), (25, total)):
            if a < total:
                yield whole[:, a:min(b, total)]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def low_memory(monkeypatch, tmp_path):
    log: list[str] = []

    class LoadedTextEncoder(TextEncoder):
        def __init__(self, *a, **kw):
            super().__init__()

    def fake_dit(*a, **kw):
        return RecordingDiT(), None

    def fake_audio_vae(path):
        log.append("audio_load")
        return AudioVAE()

    def fake_video_vae(root, dtype, decoder_path):
        log.append("video_load")
        return ChunkedVideoVAE(log)

    warms = []

    class Warm:
        def __init__(self, files):
            self.files, self.joined = files, False
            log.append("warm_start")

        def join(self):
            self.joined = True
            log.append("warm_join")

    def fake_warm(files, chunk_mb=64):
        warms.append(Warm(files))
        return warms[-1]

    monkeypatch.setattr(text_encoder_module, "MiniMaxH3TextEncoder", LoadedTextEncoder)
    monkeypatch.setattr(streaming_module, "load_streaming_dit", fake_dit)
    monkeypatch.setattr(load_module, "load_audio_vae", fake_audio_vae)
    monkeypatch.setattr(pipeline_module, "_load_decode_video_vae", fake_video_vae)
    monkeypatch.setattr(pipeline_module, "_video_vae_decode_files", lambda *a: ["vae.safetensors"])
    monkeypatch.setattr(pipeline_module, "_start_page_cache_warm", fake_warm)

    def make():
        pipe = pipeline_module.MiniMaxH3Pipeline(RecordingDiT(), TextEncoder(), ChunkedVideoVAE(log), AudioVAE(),
                                                 PipelineConfig())
        pipe.dit = pipe.text_encoder = pipe.video_vae = pipe.audio_vae = None
        pipe._low_memory = True
        pipe._checkpoint_root = tmp_path
        pipe._text_encoder_path = tmp_path
        return pipe

    yield make, log, warms
    set_overhead_options(video_vae_prewarm=None, audio_first=False)


ARGS = dict(height=32, width=64, duration_seconds=1.0, num_inference_steps=3, seed=5, verbose=False)


def test_streamed_call_matches_default_route_bytes(low_memory, tmp_path):
    make, log, _ = low_memory
    default = make()("a fox", **ARGS)
    one_shot = tmp_path / "a" / "x.mp4"
    one_shot.parent.mkdir()
    save_mp4(one_shot, default.video, default.fps, default.audio, default.sample_rate, ffmpeg=FFMPEG)
    assert log == ["video_load", "video_decode", "audio_load"]

    log.clear()
    streamed = tmp_path / "b" / "x.mp4"
    streamed.parent.mkdir()
    sink = StreamMux(streamed, FFMPEG, fps=24)
    result = make()("a fox", video_sink=sink, **ARGS)
    assert sink.started
    sink.finish()
    assert log == ["audio_load", "video_load", "video_decode_chunks"]
    assert np.array_equal(result.video, default.video)
    assert np.array_equal(result.audio, default.audio)
    assert _sha(streamed) == _sha(one_shot)
    assert _sha(streamed.with_suffix(".wav")) == _sha(one_shot.with_suffix(".wav"))


def test_sink_is_ignored_without_audio(low_memory, tmp_path):
    make, log, _ = low_memory
    sink = StreamMux(tmp_path / "x.mp4", FFMPEG, fps=24)
    result = make()("a fox", video_sink=sink, decode_audio=False, **ARGS)
    assert not sink.started and result.audio is None and result.video is not None
    assert "video_decode" in log and "video_decode_chunks" not in log


def test_unstartable_ffmpeg_falls_back_to_the_whole_clip(low_memory, tmp_path, capsys):
    make, log, _ = low_memory
    default = make()("a fox", **ARGS)
    log.clear()
    sink = StreamMux(tmp_path / "x.mp4", str(tmp_path / "missing-ffmpeg"), fps=24)
    result = make()("a fox", video_sink=sink, **ARGS)
    assert not sink.started
    assert "stream mux unavailable" in capsys.readouterr().out
    assert log == ["audio_load", "video_load", "video_decode"]
    assert np.array_equal(result.video, default.video)


@pytest.mark.parametrize("stream", [False, True])
def test_warm_video_vae_starts_in_the_last_forward_and_joins_before_the_load(low_memory, tmp_path, stream):
    make, log, warms = low_memory
    set_overhead_options(video_vae_prewarm=0.8)
    sink = StreamMux(tmp_path / "x.mp4", FFMPEG, fps=24) if stream else None
    pipe = make()
    real_dit_call = RecordingDiT.__call__
    forwards = []

    def counting(self, *a, **kw):
        forwards.append(len(warms))
        return real_dit_call(self, *a, **kw)

    RecordingDiT.__call__ = counting
    try:
        pipe("a fox", **({"video_sink": sink} if sink else {}), **ARGS)
    finally:
        RecordingDiT.__call__ = real_dit_call
    if sink is not None:
        sink.finish()
    # resident DiT (no block provider): the warm starts with the last forward, not before
    assert len(forwards) >= 2 and forwards[-1] == 1 and not any(forwards[:-1])
    assert len(warms) == 1 and warms[0].joined
    assert log.index("warm_join") < log.index("video_load")


def test_a_failed_video_vae_load_stops_the_running_ffmpeg(low_memory, tmp_path, monkeypatch):
    make, log, _ = low_memory

    def failing_load(root, dtype, decoder_path):
        log.append("video_load")
        raise MemoryError("no room for the video VAE")

    monkeypatch.setattr(pipeline_module, "_load_decode_video_vae", failing_load)
    sink = StreamMux(tmp_path / "x.mp4", FFMPEG, fps=24)
    aborted = []
    real_abort = sink.abort
    sink.abort = lambda: (aborted.append(sink._process.poll()), real_abort())
    with pytest.raises(MemoryError):
        make()("a fox", video_sink=sink, **ARGS)
    assert sink.started and aborted == [None]  # ffmpeg was still running when the failure stopped it
    assert sink._process.wait(timeout=10) is not None
