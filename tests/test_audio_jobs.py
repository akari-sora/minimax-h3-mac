"""CPU tests for sound-only output, audio-only references and the locked recording (--drive-audio).

No weights: a tiny real DiT, recording mocks for the encoders and VAEs. The stock path is compared
against the baseline engine (``BASE_COMMIT``, exported next to the tests as ``minimax_h3_mlx_base_<commit>``).

    PYTHONPATH=<pytest> ./.venv/bin/python -m pytest -q tests/test_audio_jobs.py
"""

from __future__ import annotations

import io
import importlib
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

BASE_COMMIT = "96d3a81"

from minimax_h3_mlx import pipeline as new_pipeline  # noqa: E402
from minimax_h3_mlx.config import DiTConfig, PipelineConfig  # noqa: E402
from minimax_h3_mlx.dit import MiniMaxH3DiT  # noqa: E402


@pytest.fixture(scope="session")
def base(tmp_path_factory):
    out = tmp_path_factory.mktemp("base")
    try:
        blob = subprocess.run(["git", "-C", str(ROOT), "archive", BASE_COMMIT, "minimax_h3_mlx"],
                              check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"baseline commit {BASE_COMMIT} is not in this checkout (shallow clone or source export)")
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(out, filter="data")
    # a package name per baseline commit (test_audio_extra exports another baseline; see there)
    name = f"minimax_h3_mlx_base_{BASE_COMMIT[:7]}"
    (out / "minimax_h3_mlx").rename(out / name)
    sys.path.insert(0, str(out))
    base_pipeline = importlib.import_module(f"{name}.pipeline")

    return SimpleNamespace(pipeline=base_pipeline)


# ------------------------------------------------------------------------------------------------ mocks

def tiny_config() -> DiTConfig:
    hidden = 64
    return DiTConfig(
        hidden_size=hidden, num_layers=2, token_refiner_num_layers=2, num_attention_heads=4,
        attention_head_dim=16, ffn_hidden_size=32, latents_dim=4, audio_latents_dim=8, patch_size=(1, 2, 2),
        text_dim=32, timestep_input_dim=16, time_embed_hidden_size=hidden, time_embed_dim=32,
        adaln_out_features=6 * 3 * hidden, final_adaln_out_features=2 * hidden, rope_inv_freq_len=2,
    )


class RecordingDiT:
    """The tiny DiT, with every forward's inputs recorded."""

    def __init__(self):
        mx.random.seed(0)
        self._dit = MiniMaxH3DiT(tiny_config())
        mx.eval(self._dit.parameters())
        self.calls = []

    def __getattr__(self, name):
        return getattr(self._dit, name)

    def __call__(self, video, audio, embeds, table, plan, tags, pos, vidx, aidx, tidx, **kw):
        per_row = np.array(table)[np.array(plan)]
        self.calls.append({"video": np.array(video.astype(mx.float32)), "audio": np.array(audio.astype(mx.float32)),
                           "audio_t": per_row[np.array(aidx)], "video_t": per_row[np.array(vidx)],
                           "seq": int(pos.shape[0])})
        return self._dit(video, audio, embeds, table, plan, tags, pos, vidx, aidx, tidx, **kw)


class TextEncoder:
    def __init__(self):
        self.references = "unset"

    def encode(self, prompt, images=None, references=None):
        self.references = references
        n = 6 + 2 * len(references or ())
        mx.random.seed(len(prompt))
        return mx.random.normal((1, n, 32)), np.ones(n, np.int64)


class VideoVAE:
    config = SimpleNamespace(latent_channels=4, spatial_compression_ratio=16, latents_mean=[0.0] * 4,
                             latents_std=[1.0] * 4)

    def __init__(self):
        self.decodes = 0

    def set_fast_qk_norm(self, flag):
        pass

    def decode(self, latents, **kw):
        self.decodes += 1
        b, c, f, h, w = latents.shape
        x = mx.repeat(mx.repeat(latents[:, :3], 16, axis=3), 16, axis=4)
        return mx.tanh(x)


class AudioVAE:
    config = SimpleNamespace(sampling_rate=32000, hop_length=800, latent_channels=8,
                             latents_mean=[0.1] * 8, latents_std=[2.0] * 8)

    def __init__(self):
        self.encodes, self.decodes = [], 0

    def encode(self, x):  # (2, 1, samples) -> (mean, logvar) as (2, C, T)
        self.encodes.append(np.array(x))
        frames = x[:, 0, :].reshape(x.shape[0], -1, 800)
        mean = mx.stack([frames.mean(-1) * (k + 1) for k in range(8)], axis=1)
        return mean, mx.zeros_like(mean)

    def decode(self, latents, clamp=True):  # (2, C, T) -> (2, 1, T*800)
        self.decodes += 1
        return mx.repeat(mx.tanh(latents.mean(1, keepdims=True)), 800, axis=2)


# 1.0 s snaps up to 39 frames (17n + 5), i.e. 65 audio latents per channel
LATENTS = 65


def make_pipe(module):
    pipe = module.MiniMaxH3Pipeline(RecordingDiT(), TextEncoder(), VideoVAE(), AudioVAE(), PipelineConfig())
    return pipe


def run(module, **kw):
    pipe = make_pipe(module)
    args = dict(height=32, width=64, duration_seconds=1.0, num_inference_steps=3, seed=5, verbose=False)
    args.update(kw)
    return pipe, pipe("a woman speaks", **args)


# ------------------------------------------------------------------------------------------------ tests

def test_stock_call_identical_to_base(base):
    _, old = run(base.pipeline)
    _, new = run(new_pipeline)
    np.testing.assert_array_equal(old.video, new.video)
    np.testing.assert_array_equal(old.audio, new.audio)


def test_decode_video_off_keeps_the_sound_and_skips_the_video_vae():
    pipe0, stock = run(new_pipeline)
    pipe1, sound = run(new_pipeline, decode_video=False)
    assert sound.video is None and pipe1.video_vae.decodes == 0 and pipe0.video_vae.decodes == 1
    np.testing.assert_array_equal(stock.audio, sound.audio)
    for a, b in zip(pipe0.dit.calls, pipe1.dit.calls):
        np.testing.assert_array_equal(a["audio"], b["audio"])


def test_audio_only_references_reach_the_encoder_and_the_layout():
    wave = np.random.default_rng(1).standard_normal((2, 32000 * 3)).astype(np.float32) * 0.1
    pipe, res = run(new_pipeline, references=[{"kind": "audio", "waveform": wave, "sample_rate": 32000}],
                    decode_video=False)
    assert [r[0] for r in pipe.text_encoder.references] == ["audio"]
    # the reference clip is cut to the clip (1 s -> 39 frames -> 65 latents) and rides along clean
    n_ref = pipe.dit.calls[0]["audio"].shape[1] - 2 * LATENTS
    assert n_ref == 2 * LATENTS
    assert all(np.all(c["audio_t"][:n_ref] == 1.0) for c in pipe.dit.calls)
    assert res.audio is not None and res.video is None


def test_drive_audio_is_locked_clean_and_never_stepped():
    rng = np.random.default_rng(2)
    rec = (rng.standard_normal((2, 32000 // 2)) * 0.2).astype(np.float32)  # 0.5 s: shorter than the clip
    pipe, res = run(new_pipeline, drive_audio=rec, decode_audio=False)
    assert res.audio is None and pipe.audio_vae.decodes == 0
    assert len(pipe.audio_vae.encodes) == 1
    encoded = pipe.audio_vae.encodes[0]
    # padded with silence to exactly the clip's audio latents (39 frames -> 65 latents of 800 samples)
    assert encoded.shape == (2, 1, LATENTS * 800)
    np.testing.assert_array_equal(encoded[:, 0, :16000], rec)
    assert not encoded[:, 0, 16000:].any()
    rows = pipe.dit.calls[0]["audio"][0]
    for c in pipe.dit.calls:
        np.testing.assert_array_equal(c["audio"][0], rows)   # the same clean rows at every forward
        assert np.all(c["audio_t"] == 1.0)                    # labelled clean, like a reference clip
    # the rows are the recording's normalised encode: (mean - latents_mean) / latents_std, channel-major
    frames = encoded[:, 0, :].reshape(2, -1, 800).mean(-1)
    want = np.stack([frames * (k + 1) for k in range(8)], axis=-1)  # (2, T, C)
    want = ((want - 0.1) / 2.0).reshape(-1, 8)
    np.testing.assert_allclose(rows, want.astype(np.float32), rtol=0, atol=1e-2)  # bf16 into the DiT
    # the video still denoises from the same seed's noise as an unlocked run
    pipe0, _ = run(new_pipeline)
    np.testing.assert_array_equal(pipe.dit.calls[0]["video"], pipe0.dit.calls[0]["video"])
    assert not np.array_equal(pipe.dit.calls[-1]["video"], pipe0.dit.calls[-1]["video"])


def test_drive_audio_with_the_recording_as_reference():
    rec = (np.random.default_rng(3).standard_normal((2, 32000 * 2)) * 0.2).astype(np.float32)
    pipe, res = run(new_pipeline, drive_audio=rec, decode_audio=False,
                    references=[{"kind": "audio", "waveform": rec, "sample_rate": 32000}])
    # reference rows (cut to the clip) then the locked target rows: the same recording, both clean
    call = pipe.dit.calls[0]
    half = call["audio"].shape[1] // 2
    np.testing.assert_array_equal(call["audio"][0, :half], call["audio"][0, half:])
    assert all(np.all(c["audio_t"] == 1.0) for c in pipe.dit.calls)
    assert res.video is not None


def test_drive_audio_refusals():
    rec = np.zeros((2, 3200), np.float32)
    pipe = make_pipe(new_pipeline)
    for kw in ({"draft_height": 32, "draft_width": 32, "refine_sigma": 0.5}, {"motion_context": {"frames": np.zeros((5, 32, 64, 3))}}):
        with pytest.raises(ValueError):
            pipe("p", height=32, width=64, drive_audio=rec, **kw)
    with pytest.raises(ValueError):
        pipe("p", height=32, width=64, drive_audio=np.zeros(3200, np.float32))


# ------------------------------------------------------------------------------------------------ CLI

def _parse(*extra):
    from minimax_h3_mlx.generate_cli import parse_args

    return parse_args(["a line", "--checkpoint", "/nonexistent", "--resolution", "32x32", *extra], env={})


def test_cli_contract():
    args = _parse("--audio-only", "-o", "x.wav")
    assert args.audio_only and args.drive_audio is None
    args = _parse("--ref-audio", "v.wav", "--audio-only", "-o", "x.wav")   # a voice alone is a request now
    assert args.ref_audio == ["v.wav"]
    args = _parse("--drive-audio", "rec.wav", "--ref-audio", "rec.wav", "-o", "x.mp4")
    assert args.drive_audio == "rec.wav"
    for bad in (("--audio-only", "-o", "x.mp4"),
                ("--audio-only", "--drive-audio", "r.wav", "-o", "x.wav"),
                ("--drive-audio", "r.wav", "-o", "x.wav"),
                ("--drive-audio", "r.wav", "--draft-resolution", "32x32", "--audio-extra-steps", "1", "-o", "x.mp4")):
        with pytest.raises(SystemExit):
            _parse(*bad)


class FakePipe:
    seen = []

    def __init__(self):
        self._audio_config = SimpleNamespace(sampling_rate=32000)

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()

    def __call__(self, prompt, **kw):
        FakePipe.seen.append(kw)
        video = None if kw.get("decode_video") is False else np.zeros((5, 32, 32, 3), np.uint8)
        audio = None if kw.get("decode_audio") is False else np.zeros((2, 6400), np.float32)
        return new_pipeline.GenerationResult(video=video, audio=audio, sample_rate=32000)


def _main(monkeypatch, argv):
    import minimax_h3_mlx.generate_cli as cli
    import minimax_h3_mlx.media as media
    import minimax_h3_mlx.media_input as media_input

    saved = {}
    monkeypatch.setattr(new_pipeline, "MiniMaxH3Pipeline", FakePipe)
    monkeypatch.setattr(media, "save_mp4", lambda path, video, fps, audio=None, sample_rate=32000, **kw:
                        saved.update(mp4=(video.shape, None if audio is None else audio.shape, sample_rate)))
    monkeypatch.setattr(media, "save_wav", lambda path, audio, rate: saved.update(wav=(str(path), audio.shape, rate)))
    monkeypatch.setattr(media_input, "decode_audio", lambda path, rate, ff=None: np.ones((2, rate), np.float32))
    monkeypatch.setattr(media_input, "audio_sample_rate", lambda path, ff=None: 44100)
    FakePipe.seen = []
    rc = cli.main(["a line", "--checkpoint", "/nonexistent", "--resolution", "32x32", *argv])
    return rc, FakePipe.seen[-1], saved


def test_cli_stock_call_passes_no_new_kwargs(monkeypatch, tmp_path):
    rc, kw, saved = _main(monkeypatch, ["-o", str(tmp_path / "x.mp4")])
    assert rc == 0 and not {"decode_video", "decode_audio", "drive_audio"} & set(kw)
    assert saved["mp4"][1] == (2, 6400)


def test_cli_hands_on_the_draft_whose_noise_is_carried(monkeypatch, tmp_path):
    draft = ["--draft-resolution", "32x32", "--resolution", "64x64", "--draft-upsample", "dct"]
    for more, want in (([], None), (["--draft-carry-noise"], True)):
        rc, kw, _ = _main(monkeypatch, ["-o", str(tmp_path / "x.mp4"), *draft, *more])
        assert rc == 0 and (kw["draft_width"], kw["draft_height"], kw["draft_upsample"]) == (32, 32, "dct")
        assert kw.get("draft_carry_noise") is want


def test_cli_audio_only_and_drive(monkeypatch, tmp_path):
    rc, kw, saved = _main(monkeypatch, ["--audio-only", "-o", str(tmp_path / "x.wav")])
    assert rc == 0 and kw["decode_video"] is False and "drive_audio" not in kw
    assert saved["wav"][1:] == ((2, 6400), 32000) and "mp4" not in saved
    rc, kw, saved = _main(monkeypatch, ["--drive-audio", "rec.wav", "-o", str(tmp_path / "x.mp4")])
    assert rc == 0 and kw["decode_audio"] is False and kw["drive_audio"].shape == (2, 32000)
    # the mp4 carries the recording at its own rate, cut / padded to the 5 frames (5/24 s at 44.1 kHz)
    assert saved["mp4"][1] == (2, round(5 / 24 * 44100)) and saved["mp4"][2] == 44100


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_muxed_sound_is_the_recording_sample_for_sample(tmp_path):
    """recording_for_clip (what --drive-audio hands the muxer) is the file's own PCM at its own rate: equal to the
    16-bit samples read straight from the WAV, cut to the clip, then silence."""
    import wave
    from minimax_h3_mlx.media_input import recording_for_clip

    rate, n = 44100, 44100 * 2
    rng = np.random.default_rng(3)
    pcm = (rng.integers(-20000, 20000, size=(n, 2))).astype("<i2")
    path = tmp_path / "rec.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(rate), w.writeframes(pcm.tobytes())
    want = pcm.T.astype(np.float32) / 32768.0
    cut, got_rate = recording_for_clip(path, 1.5)
    assert got_rate == rate and cut.shape == (2, round(1.5 * rate))
    assert np.array_equal(cut, want[:, : cut.shape[1]])
    padded, _ = recording_for_clip(path, 3.0)
    assert np.array_equal(padded[:, :n], want) and not padded[:, n:].any()
