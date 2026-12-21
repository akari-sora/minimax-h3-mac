"""Reading reference audio and a clip's tail with ffmpeg, for Ref2VA and clip continuation.

The engine has no audio or video decoder of its own; ffmpeg (the one used for muxing) decodes,
resamples and scales, and hands over raw samples / frames on a pipe.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from .media import _resolve_executable

FPS = 24


def _ffmpeg(explicit: str | Path | None) -> str:
    return _resolve_executable("ffmpeg", explicit, env_var="MINIMAX_H3_FFMPEG")


def decode_audio(path: str | Path, sample_rate: int, ffmpeg: str | Path | None = None) -> np.ndarray:
    """A file's first audio stream as a ``(2, samples)`` float32 waveform at ``sample_rate``."""
    cmd = [_ffmpeg(ffmpeg), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "2", "-ar", str(sample_rate),
           "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode audio from {path}: {proc.stderr.decode()[:300]}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    if samples.size < 2:
        raise ValueError(f"no audio samples in {path}")
    return samples[: samples.size // 2 * 2].reshape(-1, 2).T.copy()


def has_audio(path: str | Path, ffmpeg: str | Path | None = None) -> bool:
    head = subprocess.run([_ffmpeg(ffmpeg), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    return "Audio:" in head


def decode_clip_tail(
    path: str | Path,
    width: int,
    height: int,
    num_frames: int,
    audio_seconds: float,
    sample_rate: int,
    ffmpeg: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """The last ``num_frames`` frames of a clip at 24 fps on a ``width x height`` canvas, and the
    last ``audio_seconds`` of its sound ending at the same instant (``None`` without a soundtrack).

    The soundtrack is cut or padded to the picture's length first, so both windows end together.
    """
    cmd = [_ffmpeg(ffmpeg), "-v", "error", "-i", str(path), "-map", "0:v:0",
           "-vf", f"fps={FPS},scale={width}:{height}:flags=lanczos", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode frames from {path}: {proc.stderr.decode()[:300]}")
    frame_bytes = width * height * 3
    total = len(proc.stdout) // frame_bytes
    if total < num_frames:
        raise ValueError(f"{path} has {total} frames at {FPS} fps, fewer than the {num_frames} to pin")
    frames = np.frombuffer(proc.stdout[: total * frame_bytes], dtype=np.uint8).reshape(total, height, width, 3)
    frames = frames[total - num_frames:].copy()
    if not audio_seconds or not has_audio(path, ffmpeg):
        return frames, None
    wave = decode_audio(path, sample_rate, ffmpeg)
    length = int(round(total / FPS * sample_rate))
    if wave.shape[1] < length:
        wave = np.pad(wave, ((0, 0), (0, length - wave.shape[1])))
    wave = wave[:, :length]
    want = int(round(audio_seconds * sample_rate))
    return frames, wave[:, max(0, length - want):].copy()


def decode_video(path: str | Path, max_frames: int, ffmpeg: str | Path | None = None,
                 max_area: int | None = None) -> np.ndarray:
    """A clip's frames at 24 fps, upright (ffmpeg applies the rotation a phone stores), at its own size or, with
    ``max_area``, scaled down (aspect kept, even sides) to at most that many pixels, so a 4K phone clip is not held
    at full size for the whole run: ``(frames, H, W, 3)`` uint8, at most ``max_frames``. Frames come over a pipe as
    PPM, which carries each frame's size."""
    vf = f"fps={FPS}"
    if max_area:
        k = f"min(1\\,sqrt({int(max_area)}/(iw*ih)))"
        vf += f",scale=w='trunc(iw*{k}/2)*2':h='trunc(ih*{k}/2)*2':flags=lanczos"
    cmd = [_ffmpeg(ffmpeg), "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", vf,
           "-frames:v", str(int(max_frames)), "-f", "image2pipe", "-vcodec", "ppm", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode frames from {path}: {proc.stderr.decode()[:300]}")
    data, frames, pos = proc.stdout, [], 0
    while pos < len(data):
        fields, cursor = [], pos + 2  # "P6", then width, height, maxval as whitespace-separated ASCII
        if data[pos:pos + 2] != b"P6":
            raise RuntimeError(f"unexpected frame data from ffmpeg for {path}")
        while len(fields) < 3:
            while data[cursor:cursor + 1].isspace():
                cursor += 1
            end = cursor
            while not data[end:end + 1].isspace():
                end += 1
            fields.append(int(data[cursor:end]))
            cursor = end
        cursor += 1  # the single whitespace byte after maxval
        width, height = fields[0], fields[1]
        size = width * height * 3
        frames.append(np.frombuffer(data[cursor:cursor + size], dtype=np.uint8).reshape(height, width, 3))
        pos = cursor + size
    if not frames:
        raise ValueError(f"no video frames in {path}")
    return np.stack(frames)


def audio_sample_rate(path: str | Path, ffmpeg: str | Path | None = None) -> int:
    """The sample rate of a file's first audio stream, from ffmpeg's header."""
    head = subprocess.run([_ffmpeg(ffmpeg), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    match = re.search(r"Audio:[^\n]*?(\d{4,6}) Hz", head)
    if not match:
        raise ValueError(f"no audio stream in {path}")
    return int(match.group(1))


def recording_for_clip(path: str | Path, seconds: float, ffmpeg: str | Path | None = None) -> tuple[np.ndarray, int]:
    """A recording as the sound of a clip ``seconds`` long: ``(2, samples)`` float32 at the file's own
    sample rate (no resampling), cut to the clip or padded with silence at the end. Returns
    ``(waveform, sample_rate)``."""
    rate = audio_sample_rate(path, ffmpeg)
    wave = decode_audio(path, rate, ffmpeg)
    samples = int(round(seconds * rate))
    out = np.zeros((wave.shape[0], samples), dtype=np.float32)
    take = min(samples, wave.shape[1])
    out[:, :take] = wave[:, :take]
    return out, rate
