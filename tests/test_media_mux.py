"""A clip-length recording can end a fraction of a sample before its last video frame ends."""
import shutil
import subprocess

import numpy as np
import pytest

from minimax_h3_mlx import media


@pytest.mark.parametrize("samples, shortest", [(97333, False), (96000, True), (104000, True)])
def test_mux_duration_policy(tmp_path, monkeypatch, samples, shortest):
    commands = []
    monkeypatch.setattr(media, "_resolve_executable", lambda *args, **kwargs: "ffmpeg")

    def run(cmd, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(media.subprocess, "run", run)
    frames = np.zeros((73, 32, 32, 3), dtype=np.uint8)
    media.save_mp4(tmp_path / "clip.mp4", frames, 24, np.zeros((2, samples)), 32000)
    assert ("-shortest" in commands[0]) is shortest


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
