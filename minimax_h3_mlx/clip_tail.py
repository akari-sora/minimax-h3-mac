"""Continue a clip from its own latent.

A clip can leave the end of its latent in a small file (``--save-tail``): the last :data:`TAIL_FRAMES` frames and the
sound that goes with them, as the model produced them, before any decoder. The next clip can then start from it
(``--hold-tail``): those latent steps are its first steps and are never denoised, only the rest is generated. Nothing is
encoded or drawn a second time, so the picture and the sound run on across the join.

This differs from ``--context-video``, which encodes the *pixels* of a clip's end and gives them to the model as extra
conditioning rows next to a head that it redraws.

Where things sit in time:

- Picture. A run of ``17 * n + 5`` frames is ``5 * n + 2`` latent frames that cover 1, 4, 4, 4, 4, 1, 4, ... frames. The
  last 22 frames of any clip are its last 7 latent frames, and they start on a new "1".
- Sound. Its latents run at 40 Hz, 5/3 per frame, so the first held frame falls between two of them. The nearest one
  becomes step 0 of the next clip, whose sound is then up to half a step (12.5 ms) off its picture. ``cut_seconds`` is
  where the earlier clip ends, counted from that step: cutting there continues the waveform without a jump.
  ``sound_shift`` carries the offset on, so that it does not add up over a chain of clips.

The idea of holding the earlier clip's latent with a zero noise mask is from the ComfyUI community (Geiru Context by
Roycho, H3 Motion Context by NikoDemon80); this is an independent implementation for this engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .media import fit_sound
from .packing import AUDIO_CHANNELS, AUDIO_LATENTS_PER_SECOND, FPS, video_latent_num_frames

TAIL_FRAMES = 22
FORMAT = "h3-clip-tail-1"


@dataclass
class ClipTail:
    video: np.ndarray  # (1, C, 7, H, W) float32, normalised latent
    audio: np.ndarray  # (2, C, T) float32, normalised latent, one row per stereo channel
    cut_seconds: float  # from the start of ``audio`` to the end of the earlier clip
    gain: float = 1.0  # the gain at the end of the earlier clip's sound; the next clip starts with it
    tone: np.ndarray | None = None  # (3, 4), the change of colour the earlier clip's frames got (picture_tone)
    sharpen: float = 0.0  # --sharpen of the earlier clip; the next one gets the same, so that the join does not show

    @property
    def frames(self) -> int:
        return TAIL_FRAMES

    @property
    def sound_shift(self) -> float:
        """Seconds the next clip's sound runs behind its picture (at most half an audio latent)."""
        return self.cut_seconds - TAIL_FRAMES / FPS


def take_tail(video: np.ndarray, audio: np.ndarray, num_frames: int, gain: float = 1.0,
              sound_shift: float = 0.0) -> ClipTail:
    """The end of a finished clip: ``video`` ``(1, C, F, H, W)`` and ``audio`` ``(2, C, T)``, both normalised latents."""
    steps = video_latent_num_frames(TAIL_FRAMES)
    if video.shape[2] != video_latent_num_frames(num_frames):
        raise ValueError(f"{num_frames} frames do not match {video.shape[2]} latent frames")
    start = (num_frames - TAIL_FRAMES) / FPS + sound_shift  # the first held frame, on the clock of the sound
    end = num_frames / FPS + sound_shift
    first = max(0, int(round(start * AUDIO_LATENTS_PER_SECOND)))
    cut = end - first / AUDIO_LATENTS_PER_SECOND
    last = min(audio.shape[2], first + math.ceil(cut * AUDIO_LATENTS_PER_SECOND - 1e-6))
    if last <= first:
        raise ValueError(f"the clip has no sound at its end ({audio.shape[2]} audio latents, the tail starts at {first})")
    return ClipTail(np.array(video[:, :, -steps:], dtype=np.float32), np.array(audio[:, :, first:last], dtype=np.float32),
                    float(cut), float(gain))


def save_tail(path: str | Path, tail: ClipTail) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(path),
        {"video": mx.array(tail.video), "audio": mx.array(tail.audio),
         **({} if tail.tone is None else {"tone": mx.array(tail.tone)})},
        {"format": FORMAT, "frames": str(TAIL_FRAMES), "cut_seconds": repr(float(tail.cut_seconds)),
         "gain": repr(float(tail.gain)), "sharpen": repr(float(tail.sharpen))},
    )


def load_tail(path: str | Path) -> ClipTail:
    arrays, meta = mx.load(str(path), format="safetensors", return_metadata=True)
    if meta.get("format") != FORMAT or meta.get("frames") != str(TAIL_FRAMES):
        raise ValueError(f"{path} is not a clip tail of this engine")
    tail = ClipTail(np.array(arrays["video"], dtype=np.float32), np.array(arrays["audio"], dtype=np.float32),
                    float(meta["cut_seconds"]), float(meta["gain"]),
                    np.array(arrays["tone"], dtype=np.float32) if "tone" in arrays else None,
                    float(meta.get("sharpen", 0.0)))  # files written before it was there: none
    if tail.video.ndim != 5 or tail.video.shape[:1] + tail.video.shape[2:3] != (1, video_latent_num_frames(TAIL_FRAMES)):
        raise ValueError(f"{path}: unexpected picture shape {tail.video.shape}")
    if tail.audio.ndim != 3 or tail.audio.shape[0] != AUDIO_CHANNELS or not tail.audio.shape[2]:
        raise ValueError(f"{path}: unexpected sound shape {tail.audio.shape}")
    if tail.tone is not None and (tail.tone.shape != (3, 4) or not np.abs(tail.tone).max() < 1):
        raise ValueError(f"{path}: damaged values")
    if not (np.isfinite(tail.video).all() and np.isfinite(tail.audio).all() and 0 < tail.gain < 1e4
            and 0 <= tail.sharpen <= 1 and abs(tail.sound_shift) < 1 / AUDIO_LATENTS_PER_SECOND):
        raise ValueError(f"{path}: damaged values")
    return tail


def held_rows(tail: ClipTail, num_latent_frames: int, latent_height: int, latent_width: int, num_audio_latents: int,
              patch_size: tuple[int, int, int]) -> tuple[mx.array, mx.array, np.ndarray, np.ndarray]:
    """The tail as the first steps of a new clip, in the row order of the model.

    Returns ``(video rows, audio rows, video held, audio held)``: the rows of a whole clip with zeros after the tail, and
    a boolean per row. Both go through the same packing as the clip itself, so no row order is assumed here (audio rows
    are channel by channel: the held ones are not one run).
    """
    from .packing import pack_audio_latents, patchify_video_latents

    channels, steps, height, width = tail.video.shape[1:]
    if (height, width) != (latent_height, latent_width):
        ratio = 16
        raise ValueError(f"the earlier clip is {width * ratio}x{height * ratio}, this one {latent_width * ratio}x"
                         f"{latent_height * ratio}: a latent cannot be resized")
    sound = tail.audio.shape[2]
    if steps * 2 >= num_latent_frames or sound * 2 >= num_audio_latents:
        raise ValueError(f"the clip is too short to continue another one: {num_latent_frames} latent frames, {steps} held")
    video = np.zeros((1, channels, num_latent_frames, height, width), np.float32)
    audio = np.zeros((AUDIO_CHANNELS, tail.audio.shape[1], num_audio_latents), np.float32)
    video_mask, audio_mask = np.zeros_like(video), np.zeros_like(audio)
    video[:, :, :steps], video_mask[:, :, :steps] = tail.video, 1.0
    audio[:, :, :sound], audio_mask[:, :, :sound] = tail.audio, 1.0
    return (
        patchify_video_latents(mx.array(video), patch_size),
        pack_audio_latents(mx.array(audio)),
        np.array(patchify_video_latents(mx.array(video_mask), patch_size)[:, 0]) > 0.5,
        np.array(pack_audio_latents(mx.array(audio_mask))[:, 0]) > 0.5,
    )


GAIN_RAMP_SECONDS = 0.5
GAIN_RAMP_MIN_SECONDS = 0.02
PEAK_LIMIT = 10 ** (-1 / 20)


def carry_gain(raw: np.ndarray, gain: float, cut_seconds: float, sample_rate: int) -> tuple[np.ndarray, float]:
    """The decoder's sound ``(2, samples)`` at the gain of the earlier clip, and the gain at its end.

    That gain was measured on the earlier clip: a quiet one gets a large one, and louder sound after it would clip. The
    level is kept up to the join and then goes down to what the new sound can take: over half a second, or as slowly as
    the loud sounds on the way allow (no faster than in GAIN_RAMP_MIN_SECONDS, which would click).
    """
    level = np.abs(raw[:, int(round(cut_seconds * sample_rate)):]).max(axis=0, initial=0.0).astype(np.float64)
    peak = float(level.max(initial=0.0))
    end = min(gain, PEAK_LIMIT / peak) if peak > 0 else gain
    if end < gain:
        seconds = np.arange(raw.shape[1]) / sample_rate
        over = np.flatnonzero(level * gain > PEAK_LIMIT)  # each of them must have come down enough at its own time
        fits = np.min(over / sample_rate * np.log(gain / end) / np.log(level[over] * gain / PEAK_LIMIT),
                      initial=GAIN_RAMP_SECONDS)
        ramp = min(GAIN_RAMP_SECONDS, max(GAIN_RAMP_MIN_SECONDS, float(fits)))
        gains = np.exp(np.interp(seconds, [cut_seconds, cut_seconds + ramp], np.log([gain, end])))
    else:
        gains = gain
    return np.clip(raw * np.asarray(gains, np.float32), -1.0, 1.0).astype(np.float32), float(end)


def continue_media(tail: ClipTail, video: np.ndarray, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut the held head off the decoded clip, picture ``(F, H, W, 3)`` and sound ``(2, samples)`` together."""
    video = video[tail.frames:]
    sound = audio[:, int(round(tail.cut_seconds * sample_rate)):]
    return video, fit_sound(sound, len(video), FPS, sample_rate)
