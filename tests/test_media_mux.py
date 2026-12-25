"""A clip-length recording can end a fraction of a sample before its last video frame ends."""
import shutil
import subprocess

import numpy as np
import pytest

from minimax_h3_mlx import media


def test_the_sound_is_as_long_as_the_picture():
    sound = np.arange(1, 104001, dtype=np.float32)
    want = round(73 / 24 * 32000)
    exact, longer = media.fit_sound(sound[:want], 73, 24, 32000), media.fit_sound(sound, 73, 24, 32000)
    assert want == 97333 and np.array_equal(exact, sound[:want]) and np.array_equal(longer, sound[:want])
    mirrored = media.fit_sound(np.stack([sound[:want - 400]] * 2), 73, 24, 32000)      # 12.5 ms are missing
    assert mirrored.shape == (2, want) and np.array_equal(mirrored[1, -400:], sound[want - 800:want - 400][::-1])
    silent = media.fit_sound(sound[:96000], 73, 24, 32000)                             # 42 ms: not ours to invent
    assert len(silent) == want and not silent[96000:].any()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="MP4 round trip requires ffmpeg")
def test_mux_preserves_last_frame_with_rounded_drive_audio(tmp_path):
    # 73 frames at 24 fps need 97333 1/3 samples at 32 kHz. The WAV has 97333.
    frames = np.zeros((73, 32, 32, 3), dtype=np.uint8)
    frames[-1] = 255
    audio = np.zeros((2, round(len(frames) / 24 * 32000)), dtype=np.float32)
    path = media.save_mp4(tmp_path / "clip.mp4", frames, 24, audio, 32000, ffmpeg=shutil.which("ffmpeg"))
    decoded = subprocess.check_output([
        shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-i", str(path),
        "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    assert len(decoded) == frames.nbytes
    assert min(decoded[-frames[-1].nbytes:]) > 230


def test_sharpen_is_off_unless_asked_for():
    size = dict(width=864, height=480, fps=24, audio_path="a.wav")
    plain = media.mp4_command("ffmpeg", "o.mp4", **size)
    assert "-vf" not in plain and media.mp4_command("ffmpeg", "o.mp4", **size, sharpen=0.0) == plain
    asked = media.mp4_command("ffmpeg", "o.mp4", **size, sharpen=0.12)
    at = asked.index("-vf")
    assert asked[at + 1] == "format=yuv420p,unsharp=3:3:0.12:3:3:0" and asked[:at] + asked[at + 2:] == plain


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="MP4 round trip requires ffmpeg")
def test_sharpen_lifts_the_finest_detail_and_leaves_flat_areas_and_colours(tmp_path):
    rng = np.random.default_rng(0)
    frames = np.full((3, 64, 128, 3), (150, 90, 70), dtype=np.int16)
    frames[:, :, 64:] += rng.integers(-20, 21, (1, 64, 64, 1), dtype=np.int16)      # fine detail on the right, brightness only

    def written(name, **kw):
        path = media.save_mp4(tmp_path / name, frames.astype(np.uint8), 24, crf=1, ffmpeg=shutil.which("ffmpeg"), **kw)
        raw = subprocess.check_output([shutil.which("ffmpeg"), "-v", "error", "-i", str(path), "-pix_fmt", "yuv444p", "-f", "rawvideo", "-"])
        return np.frombuffer(raw, np.uint8).reshape(3, 3, 64, 128).astype(np.float32)

    plain, sharp = written("plain.mp4"), written("sharp.mp4", sharpen=0.2)
    luma, lifted = plain[:, 0], sharp[:, 0]
    assert 1.1 < lifted[..., 68:].std() / luma[..., 68:].std() < 1.25
    assert abs(lifted[..., 68:].mean() - luma[..., 68:].mean()) < 0.5                # no brighter
    assert np.abs(lifted[..., :58] - luma[..., :58]).max() <= 1                      # the flat half stays
    assert np.abs(sharp[:, 1:] - plain[:, 1:]).mean() < 0.5                          # so do the colours
