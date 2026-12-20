"""Spatial resampling of video latents with explicit target sizes.

Draft-then-refine generation denoises at a small canvas and moves the clean estimate to the full
canvas in latent space. The two latent grids are rarely an integer ratio apart (a 608x352 draft is
38x22 latents, an 864x480 clip 54x30), so a scale-factor upsample can round to the wrong size.
Here every axis gets an ``(out, in)`` weight matrix built on the host for an exact target size, in
the PIL convention: pixel centres at ``i + 0.5``, taps outside the input dropped and each row
renormalised, the kernel widened by the scale factor when shrinking (antialiasing). The frame axis
is never touched.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .packing import patchify_video_latents, unpatchify_video_tokens


def _triangle(x: np.ndarray) -> np.ndarray:
    x = np.abs(x)
    return np.where(x < 1.0, 1.0 - x, 0.0)


def _keys_cubic(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    x = np.abs(x)
    near = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    far = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


def _lanczos3(x: np.ndarray) -> np.ndarray:
    return np.where(np.abs(x) < 3.0, np.sinc(x) * np.sinc(x / 3.0), 0.0)


KERNELS = {
    "bilinear": (_triangle, 1.0),
    "bicubic": (_keys_cubic, 2.0),
    "lanczos3": (_lanczos3, 3.0),
}


def resize_weights(in_size: int, out_size: int, kernel: str = "bilinear") -> np.ndarray:
    """``(out_size, in_size)`` float32 resampling matrix; rows sum to one."""
    if kernel not in KERNELS:
        raise ValueError(f"unknown resize kernel {kernel!r}; expected one of {sorted(KERNELS)}")
    if in_size <= 0 or out_size <= 0:
        raise ValueError(f"sizes must be positive, got {in_size} -> {out_size}")
    if in_size == out_size:
        return np.eye(out_size, dtype=np.float32)
    fn, support = KERNELS[kernel]
    scale = in_size / out_size
    stretch = max(scale, 1.0)
    weights = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        centre = (i + 0.5) * scale
        lo = max(0, int(math.floor(centre - support * stretch)))
        hi = min(in_size, int(math.ceil(centre + support * stretch)) + 1)
        taps = np.arange(lo, hi)
        w = fn((taps + 0.5 - centre) / stretch)
        weights[i, lo:hi] = w / w.sum()
    return weights.astype(np.float32)


def resize_video_latents(latents: mx.array, out_height: int, out_width: int, kernel: str = "bilinear") -> mx.array:
    """Resample ``(B, C, F, H, W)`` latents to ``(B, C, F, out_height, out_width)`` in float32."""
    *_, h, w = latents.shape
    wh = mx.array(resize_weights(h, out_height, kernel))
    ww = mx.array(resize_weights(w, out_width, kernel))
    x = latents.astype(mx.float32) @ ww.T  # (..., H, out_w)
    return wh @ x  # (out_h, H) broadcast over the leading axes -> (..., out_h, out_w)


def resize_video_rows(
    rows: mx.array,
    num_latent_frames: int,
    in_height: int,
    in_width: int,
    out_height: int,
    out_width: int,
    channels: int,
    patch_size: tuple[int, int, int],
    kernel: str = "bilinear",
) -> mx.array:
    """Resample patchified video rows from one latent canvas to another (frames unchanged)."""
    latents = unpatchify_video_tokens(rows, num_latent_frames, in_height, in_width, channels, patch_size)
    resized = resize_video_latents(latents, out_height, out_width, kernel)
    return patchify_video_latents(resized, patch_size)
