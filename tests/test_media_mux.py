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
