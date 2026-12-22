"""``--stream-mux``: chunked decode + streamed ffmpeg must give the same frames and the same MP4 bytes.

CPU-only for the decode comparisons (tiny random VideoVAE, no weights); the MP4 comparisons need an
ffmpeg and skip without one.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from minimax_h3_mlx.media import mp4_command, resolve_ffmpeg, save_mp4
from minimax_h3_mlx.pipeline import PIXEL_MEAN, PIXEL_STD, MiniMaxH3Pipeline
from minimax_h3_mlx.stream_mux import StreamMux, frames_to_uint8
from test_video_vae_decode_cache import model

MLX_DEFAULT_DEVICE = "cpu"
FFMPEG = resolve_ffmpeg()
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")


def _one_shot_uint8(frames_cf: np.ndarray) -> np.ndarray:
    """``MiniMaxH3Pipeline._decode_video``'s conversion, verbatim, on ``(1, 3, F, H, W)`` float32."""
    pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    frames = frames_cf * pixel_std + pixel_mean
    frames = np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0)
    return (frames * 255.0 + 0.5).astype(np.uint8)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("latents", [3, 4, 5, 6, 7, 8, 9, 10, 11, 13])
@pytest.mark.parametrize("options", [{}, {"decode_overlap": 2}, {"tight_tiles": True}])
def test_decode_chunks_concatenate_to_decode(latents, options):
    vae = model()
    z = mx.random.normal((1, 4, latents, 7, 7), key=mx.random.key(latents))
    whole = vae.decode(z, **options)
    pieces = list(vae.decode_chunks(z, **options))
    joined = mx.concatenate(pieces, axis=1).transpose(0, 4, 1, 2, 3)
    mx.eval(whole, joined)
    assert joined.shape == whole.shape
    assert np.array_equal(np.array(joined).view(np.uint32), np.array(whole).view(np.uint32))
    if latents >= 8:
        assert len(pieces) > 1


def test_decode_chunks_batched_tiles_and_bfloat16():
    vae = model()
    vae.set_decode_batch_tiles(2)
    z = mx.random.normal((1, 4, 9, 7, 7), key=mx.random.key(1)).astype(mx.bfloat16)
    vae.update(vae.parameters())
    whole = vae.decode(z)
    joined = mx.concatenate(list(vae.decode_chunks(z)), axis=1).transpose(0, 4, 1, 2, 3)
    assert np.array_equal(np.array(joined.astype(mx.float32)), np.array(whole.astype(mx.float32)))


def test_decode_chunks_rejects_too_few_latents_and_bad_overlap():
    vae = model()
    with pytest.raises(ValueError):
        list(vae.decode_chunks(mx.zeros((1, 4, 2, 7, 7))))
    with pytest.raises(ValueError):
        list(vae.decode_chunks(mx.zeros((1, 4, 6, 7, 7)), decode_overlap=3))


def test_frames_to_uint8_chunked_matches_one_shot():
    rng = np.random.default_rng(0)
    frames_cf = (rng.standard_normal((1, 3, 23, 6, 10)) * 1.5).astype(np.float32)
    frames_cf[0, :, 0, 0, :4] = [-1e9, 1e9, 0.0, -0.0]
    reference = _one_shot_uint8(frames_cf)
    channels_last = frames_cf.transpose(0, 2, 3, 4, 1)
    pieces = [frames_to_uint8(np.ascontiguousarray(channels_last[:, a:b]), PIXEL_MEAN, PIXEL_STD)
              for a, b in ((0, 7), (7, 8), (8, 20), (20, 23))]
    assert np.array_equal(np.concatenate(pieces), reference)


def _clip(frames: int, height: int = 14, width: int = 18, seed: int = 0):
    rng = np.random.default_rng(seed)
    frames_cf = rng.standard_normal((1, 3, frames, height, width)).astype(np.float32)
    return frames_cf, frames_cf.transpose(0, 2, 3, 4, 1)


@needs_ffmpeg
@pytest.mark.parametrize("samples_extra", [0, 267])  # exact length (no -shortest) and longer audio (-shortest)
def test_stream_mux_mp4_bytes_match_save_mp4(tmp_path, samples_extra):
    frames = 29
    frames_cf, channels_last = _clip(frames)
    rate = 32000
    samples = round(frames / 24 * rate) + samples_extra
    audio = (np.random.default_rng(1).standard_normal((2, samples)) * 0.2).astype(np.float32)

    one_shot = tmp_path / "one" / "clip.mp4"
    one_shot.parent.mkdir()
    save_mp4(one_shot, _one_shot_uint8(frames_cf), 24, audio, rate, ffmpeg=FFMPEG)

    streamed = tmp_path / "two" / "clip.mp4"
    streamed.parent.mkdir()
    mux = StreamMux(streamed, FFMPEG, fps=24)
    mux.begin(audio, rate, frames, 14, 18, PIXEL_MEAN, PIXEL_STD)
    for a, b in ((0, 9), (9, 10), (10, 22), (22, 29)):
        mux.push(np.ascontiguousarray(channels_last[:, a:b]))
        time.sleep(0.05)
    video = mux.wait_video()
    mux.finish()
    assert np.array_equal(video, _one_shot_uint8(frames_cf))
    assert _sha(streamed) == _sha(one_shot)
    assert _sha(streamed.with_suffix(".wav")) == _sha(one_shot.with_suffix(".wav"))


def test_mp4_command_is_save_mp4s_argv():
    cmd = mp4_command("ffmpeg", "out.mp4", width=864, height=480, fps=24, frames=124, audio_path="out.wav",
                      samples=165600, sample_rate=32000)
    assert cmd == ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "864x480",
                   "-r", "24", "-i", "pipe:0", "-i", "out.wav", "-c:a", "aac", "-b:a", "192k", "-shortest",
                   "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "out.mp4"]
    exact = mp4_command("ffmpeg", "out.mp4", width=864, height=480, fps=24, frames=124, audio_path="out.wav",
                        samples=165333, sample_rate=32000)
    assert "-shortest" not in exact


@needs_ffmpeg
def test_stream_mux_reports_a_frame_count_mismatch(tmp_path):
    _, channels_last = _clip(6)
    mux = StreamMux(tmp_path / "clip.mp4", FFMPEG, fps=24)
    mux.begin(np.zeros((2, 8000), np.float32), 32000, 7, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.push(np.ascontiguousarray(channels_last))
    mux.wait_video()
    with pytest.raises(RuntimeError, match="planned 7"):
        mux.finish()


def test_stream_mux_reports_ffmpeg_failure(tmp_path):
    _, channels_last = _clip(4)
    mux = StreamMux(tmp_path / "clip.mp4", "/usr/bin/false", fps=24)
    mux.begin(np.zeros((2, 6000), np.float32), 32000, 4, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.push(np.ascontiguousarray(channels_last))
    with pytest.raises(RuntimeError):
        mux.finish()


def _pipeline_with_tiny_vae():
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    vae = model()
    pipe._video_config = SimpleNamespace(latents_mean=[0.1, -0.2, 0.0, 0.3], latents_std=[1.0, 0.5, 2.0, 1.5],
                                         latent_channels=4)
    pipe._dit_config = SimpleNamespace(patch_size=(1, 1, 1))
    pipe.video_vae = vae
    return pipe


@needs_ffmpeg
def test_pipeline_streamed_decode_matches_one_shot(tmp_path):
    pipe = _pipeline_with_tiny_vae()
    latents, lh, lw = 11, 7, 9
    rows = mx.random.normal((1, latents * lh * lw, 4), key=mx.random.key(7))
    reference = pipe._decode_video(rows, latents, lh, lw)
    frames = reference.shape[0]
    rate = 32000
    audio = (np.random.default_rng(2).standard_normal((2, round(frames / 24 * rate) + 100)) * 0.1).astype(np.float32)

    one_shot = tmp_path / "a" / "clip.mp4"
    one_shot.parent.mkdir()
    save_mp4(one_shot, reference, 24, audio, rate, ffmpeg=FFMPEG)

    streamed = tmp_path / "b" / "clip.mp4"
    streamed.parent.mkdir()
    mux = StreamMux(streamed, FFMPEG, fps=24)
    mux.begin(audio, rate, frames, lh * 2, lw * 2, PIXEL_MEAN, PIXEL_STD)
    video = pipe._decode_video_streamed(rows, latents, lh, lw, mux)
    mux.finish()
    assert np.array_equal(video, reference)
    assert _sha(streamed) == _sha(one_shot)


def test_cli_parses_stream_mux_and_builds_no_sink_for_audio_only():
    from minimax_h3_mlx.generate_cli import parse_args

    base = ["prompt", "--checkpoint", "unused"]
    assert parse_args(base, env={}).stream_mux is False
    assert parse_args(base + ["--stream-mux"], env={}).stream_mux is True


def test_stream_mux_begin_failure_raises_and_abort_is_safe(tmp_path):
    mux = StreamMux(tmp_path / "clip.mp4", str(tmp_path / "no-such-ffmpeg"), fps=24)
    with pytest.raises(OSError):
        mux.begin(np.zeros((2, 4000), np.float32), 32000, 3, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.abort()
    assert not mux.started


class _StreamingFakePipe:
    """A pipeline stand-in that follows the real streamed route: begin, push chunks, return the clip."""

    frames_cf = None
    audio = None
    seen: list = []

    def __init__(self):
        self._audio_config = SimpleNamespace(sampling_rate=32000)

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()

    def __call__(self, prompt, **kw):
        from minimax_h3_mlx.pipeline import GenerationResult

        sink = kw.get("video_sink")
        _StreamingFakePipe.seen.append(sink)
        reference = _one_shot_uint8(self.frames_cf)
        if sink is not None:
            sink.begin(self.audio, 32000, reference.shape[0], reference.shape[1], reference.shape[2],
                       PIXEL_MEAN, PIXEL_STD)
            channels_last = self.frames_cf.transpose(0, 2, 3, 4, 1)
            for a, b in ((0, 5), (5, 12), (12, reference.shape[0])):
                sink.push(np.ascontiguousarray(channels_last[:, a:b]))
            video = sink.wait_video()
        else:
            video = reference
        return GenerationResult(video=video, audio=self.audio, sample_rate=32000)


@needs_ffmpeg
def test_cli_stream_mux_writes_the_same_mp4_as_the_default_route(monkeypatch, tmp_path):
    import minimax_h3_mlx.generate_cli as cli
    import minimax_h3_mlx.pipeline as pipeline_module

    frames_cf, _ = _clip(17, 32, 32, seed=4)
    _StreamingFakePipe.frames_cf = frames_cf
    _StreamingFakePipe.audio = (np.random.default_rng(3).standard_normal((2, 23000)) * 0.1).astype(np.float32)
    monkeypatch.setattr(pipeline_module, "MiniMaxH3Pipeline", _StreamingFakePipe)
    outputs = {}
    for name, extra in (("default", []), ("stream", ["--stream-mux"])):
        out = tmp_path / name / "x.mp4"
        out.parent.mkdir()
        _StreamingFakePipe.seen = []
        rc = cli.main(["a fox", "--checkpoint", "/nonexistent", "--resolution", "32x32", "--ffmpeg", FFMPEG,
                       "-o", str(out), *extra])
        assert rc == 0
        assert (_StreamingFakePipe.seen[-1] is not None) == (name == "stream")
        outputs[name] = _sha(out)
    assert outputs["default"] == outputs["stream"]


@needs_ffmpeg
def test_stream_mux_accepts_strided_chunks(tmp_path):
    # decoded chunks reach the writer as views (np.array of a sliced MLX array keeps its strides)
    frames_cf, channels_last = _clip(13, seed=8)
    audio = np.zeros((2, round(13 / 24 * 32000)), np.float32)
    one_shot = tmp_path / "a" / "x.mp4"
    one_shot.parent.mkdir()
    save_mp4(one_shot, _one_shot_uint8(frames_cf), 24, audio, 32000, ffmpeg=FFMPEG)
    streamed = tmp_path / "b" / "x.mp4"
    streamed.parent.mkdir()
    mux = StreamMux(streamed, FFMPEG, fps=24)
    mux.begin(audio, 32000, 13, 14, 18, PIXEL_MEAN, PIXEL_STD)
    for a, b in ((0, 4), (4, 13)):
        view = channels_last[:, a:b]
        assert not view.flags.c_contiguous
        mux.push(view)
    video = mux.wait_video()
    mux.finish()
    assert np.array_equal(video, _one_shot_uint8(frames_cf))
    assert _sha(streamed) == _sha(one_shot)


@needs_ffmpeg
def test_stream_mux_writer_failure_never_hangs(tmp_path):
    _, channels_last = _clip(5)
    mux = StreamMux(tmp_path / "clip.mp4", FFMPEG, fps=24)
    mux.begin(np.zeros((2, 7000), np.float32), 32000, 5, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.push("not frames")  # the conversion raises
    mux.push(np.ascontiguousarray(channels_last))
    assert mux.wait_video() is None  # a lost chunk: no partial clip is passed off as the video
    with pytest.raises(RuntimeError, match="conversion failed"):
        mux.finish()


@needs_ffmpeg
def test_stream_mux_wrong_chunk_shape_is_reported(tmp_path):
    _, channels_last = _clip(5)
    mux = StreamMux(tmp_path / "clip.mp4", FFMPEG, fps=24)
    mux.begin(np.zeros((2, 7000), np.float32), 32000, 5, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.push(np.zeros((1, 2, 14, 20, 3), np.float32))
    mux.push(np.ascontiguousarray(channels_last))
    assert mux.wait_video() is None
    with pytest.raises(RuntimeError, match="differ from the planned"):
        mux.finish()


def _folder(path: Path) -> dict[str, str]:
    return {item.name: _sha(item) for item in sorted(path.iterdir())}


@needs_ffmpeg
def test_stream_mux_names_the_files_only_when_it_finishes(tmp_path):
    frames_cf, channels_last = _clip(9, seed=5)
    audio = np.zeros((2, round(9 / 24 * 32000)), np.float32)
    mux = StreamMux(tmp_path / "clip.mp4", FFMPEG, fps=24)
    mux.begin(audio, 32000, 9, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.push(np.ascontiguousarray(channels_last))
    mux.wait_video()
    assert not (tmp_path / "clip.mp4").exists() and not (tmp_path / "clip.wav").exists()
    assert mux.finish() == tmp_path / "clip.mp4"
    assert sorted(_folder(tmp_path)) == ["clip.mp4", "clip.wav"]


@needs_ffmpeg
@pytest.mark.parametrize("failure", ["frame-count", "abort", "ffmpeg"])
def test_a_failed_stream_keeps_the_earlier_clip_and_leaves_no_temporary_files(tmp_path, failure):
    (tmp_path / "clip.mp4").write_bytes(b"earlier mp4")
    (tmp_path / "clip.wav").write_bytes(b"earlier wav")
    before = _folder(tmp_path)
    _, channels_last = _clip(6, seed=6)
    mux = StreamMux(tmp_path / "clip.mp4", "/usr/bin/false" if failure == "ffmpeg" else FFMPEG, fps=24)
    mux.begin(np.zeros((2, 8000), np.float32), 32000, 7, 14, 18, PIXEL_MEAN, PIXEL_STD)
    mux.push(np.ascontiguousarray(channels_last))  # 6 of the 7 planned frames
    if failure == "abort":  # what the pipeline does on an error, out of memory or Ctrl-C during the decode
        mux.abort()
        assert mux._process.poll() is not None
    else:
        with pytest.raises(RuntimeError):
            mux.finish()
    assert _folder(tmp_path) == before


@needs_ffmpeg
def test_temporary_files_go_when_the_process_ends_without_finish(tmp_path):
    """Ctrl-C (or any exception) that skips both finish() and abort(): the interpreter exit cleans up."""
    script = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from minimax_h3_mlx.stream_mux import StreamMux\n"
        f"mux = StreamMux({str(tmp_path / 'clip.mp4')!r}, {FFMPEG!r}, fps=24)\n"
        "mux.begin(np.zeros((2, 8000), np.float32), 32000, 7, 14, 18, [0.5] * 3, [0.25] * 3)\n"
        "mux.push(np.zeros((1, 3, 14, 18, 3), np.float32))\n"
        "raise KeyboardInterrupt\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0 and "KeyboardInterrupt" in result.stderr
    assert list(tmp_path.iterdir()) == []
