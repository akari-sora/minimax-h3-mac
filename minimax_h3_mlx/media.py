"""Writing MiniMax-H3 output to files.

Deliberately dependency-free: stereo WAV goes through the standard library's ``wave`` module and
video is piped as raw RGB frames into the ``ffmpeg`` binary, so the port needs no imageio,
soundfile or torchvision. If ``ffmpeg`` is absent the frames can still be written as a PNG
sequence.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from minimax_h3_mlx.media_tools import media_tool_error, resolve_media_tool


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write ``(channels, samples)`` float audio in ``[-1, 1]`` as 16-bit PCM."""
    path = Path(path)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None]
    clipped = np.clip(audio, -1.0, 1.0)
    # Interleave channels, which is what WAV expects.
    pcm = (clipped.T * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(audio.shape[0])
        fh.setsampwidth(2)
        fh.setframerate(int(sample_rate))
        fh.writeframes(pcm.tobytes())
    return path


def _resolve_executable(name: str, explicit: str | Path | None = None, *, env_var: str | None = None) -> str:
    """Resolve a media executable through the centralized release-safe resolver."""
    resolution = resolve_media_tool(name, explicit, env_var=env_var, cwd=Path.cwd())
    if not resolution.ok:
        raise RuntimeError(media_tool_error(resolution))
    return str(resolution.command)


def resolve_ffmpeg(explicit: str | Path | None = None) -> str | None:
    """The ffmpeg :func:`save_mp4` would run (explicit path, ``MINIMAX_H3_FFMPEG``, PATH), or None."""
    try:
        return _resolve_executable("ffmpeg", explicit, env_var="MINIMAX_H3_FFMPEG")
    except RuntimeError:
        return None


def save_mp4(
    path: str | Path,
    video: np.ndarray,
    fps: int,
    audio: np.ndarray | None = None,
    sample_rate: int = 32000,
    crf: int = 18,
    ffmpeg: str | Path | None = None,
) -> Path:
    """Encode ``(frames, height, width, 3)`` uint8 video, muxing audio when given.

    Raises if ``ffmpeg`` is unavailable; use :func:`save_frames` only for non-deployment fallbacks.
    An explicit ``ffmpeg`` path or ``MINIMAX_H3_FFMPEG`` env var is honored before PATH.
    """
    ffmpeg_path = _resolve_executable("ffmpeg", ffmpeg, env_var="MINIMAX_H3_FFMPEG")

    path = Path(path)
    video = np.ascontiguousarray(video, dtype=np.uint8)
    frames, height, width, _ = video.shape

    audio_path = None
    if audio is not None:
        audio_path = path.with_suffix(".wav")
        save_wav(audio_path, audio, sample_rate)

    cmd = mp4_command(ffmpeg_path, path, width=width, height=height, fps=fps, frames=frames,
                      audio_path=audio_path, samples=np.asarray(audio).shape[-1] if audio is not None else 0,
                      sample_rate=sample_rate, crf=crf)
    process = subprocess.run(cmd, input=video.tobytes(), capture_output=True)
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {process.stderr.decode()[:500]}")
    return path


def mp4_command(
    ffmpeg_path: str,
    path: str | Path,
    *,
    width: int,
    height: int,
    fps: int,
    frames: int,
    audio_path: str | Path | None,
    samples: int,
    sample_rate: int,
    crf: int = 18,
) -> list[str]:
    """The ffmpeg argv :func:`save_mp4` runs: raw RGB frames on stdin, the WAV as the second input.

    Shared with the streamed mux (``--stream-mux``) so both routes run the same command.
    """
    cmd = [
        str(ffmpeg_path), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
    ]
    if audio_path is not None:
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k"]
        # A recording padded to the clip can round down by half a sample.
        # In that case -shortest would drop the final video frame.
        if samples != round(frames / fps * sample_rate):
            cmd.append("-shortest")
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)]
    return cmd


def save_frames(directory: str | Path, video: np.ndarray, limit: int | None = None) -> Path:
    """Write frames as ``frame_00000.png`` — the fallback when ffmpeg is unavailable."""
    from PIL import Image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    count = len(video) if limit is None else min(limit, len(video))
    for index in range(count):
        Image.fromarray(video[index]).save(directory / f"frame_{index:05d}.png")
    return directory
