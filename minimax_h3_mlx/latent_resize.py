"""Spatial resampling of video latents with explicit target sizes.

Draft-then-refine generation denoises at a small canvas and moves the clean estimate to the full
canvas in latent space. The two latent grids are rarely an integer ratio apart (a 608x352 draft is
38x22 latents, an 864x480 clip 54x30), so a scale-factor upsample can round to the wrong size.
Here every axis gets an ``(out, in)`` weight matrix built on the host for an exact target size, in
the PIL convention: pixel centres at ``i + 0.5``, taps outside the input dropped and each row
renormalised, the kernel widened by the scale factor when shrinking (antialiasing). The frame axis
is never touched.

``dct`` is no kernel but the exact change of size for a picture made of cosines: the result has the
cosines (DCT-II, one half-wave per side of the picture upwards) that the input has, each at its value,
and none above. :func:`carry_noise` moves noise between the canvases in the same basis.

``learned`` is made for this video VAE. A latent cell stands for 16x16 pixels, and its channels say where in them an edge lies.
On a canvas of another size the edge lies elsewhere in its cell, so a kernel, which treats each channel as a picture, puts edges
in the wrong place: thin second outlines along window frames and shelves. Here each cell of the larger canvas is a linear
function of all channels of the ``K x K`` cells of the smaller one around it, fitted to clips encoded at both sizes
(``scripts/fit_latent_enlarge.py``). At a ratio of 2:3 the centres of the larger cells fall on three places in the smaller
ones, per side: one matrix for each pair of places. Canvases near the ratio have centres in between, and take the two matrices
next to each, linearly.

The lowest cosines of the latents say how sharp the whole picture is, and next to the noise that is added after the change of
size they are all the model sees of it. They need more care than the table gives them. The table is fitted to footage; what the
model draws on the small canvas is less sharp than footage of that size, and with the table alone clips come out softer from second
to second. In 13 clips the estimate of the same run on the full canvas lay halfway between the table's answer and the small
latents' own cosines: ``learned`` takes the middle (``LOWEST_SHARE``). A clip that starts from a picture has that picture encoded on
both canvases, and :func:`correct_lowest` takes from it what is missed: how sharp the picture is outweighs the middle.
"""

from __future__ import annotations

import base64
import io
import math
from functools import lru_cache
from pathlib import Path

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
    "dct": None,
    "learned": None,
}
# "2:3" and so on: (places, places, K*K*C + 1, C), the last row constant. An .npz in base64: releases are patches, which are text
LEARNED = Path(__file__).with_name("latent_enlarge.npz.b64")
LEARNED_REACH = 0.05  # how far a side's ratio may be from the table's
LOWEST = 0.125  # "the lowest cosines": this share of each side's
LOWEST_SHARE = 0.5  # how much of the small latents' own ones "learned" takes, the rest from the table
LOWEST_RIDGE = 0.2  # correct_lowest: the ridge, per cell of the canvas and picture


def cosines(n: int, count: int | None = None) -> np.ndarray:
    """``(count, n)`` the first rows of the orthonormal DCT-II of ``n`` samples (default: all of them)."""
    k = np.arange(n if count is None else count)[:, None]
    basis = math.sqrt(2.0 / n) * np.cos(math.pi * k * (np.arange(n)[None] + 0.5) / n)
    basis[0] = math.sqrt(1.0 / n)
    return basis


@lru_cache(maxsize=1)
def learned_tables() -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(base64.b64decode(LEARNED.read_bytes())), allow_pickle=False) as tables:
        return {name: tables[name].astype(np.float32) for name in tables.files}


def learned_ratio(in_size: tuple[int, int], out_size: tuple[int, int]) -> str:
    """The name of the table for this change of size; ``ValueError`` when there is none."""
    for name in learned_tables():
        small, large = map(int, name.split(":"))
        if all(abs(a / b * large / small - 1) <= LEARNED_REACH for a, b in zip(in_size, out_size)):
            return name
    raise ValueError(
        f"the learned change of size is for drafts of about {' or '.join(n.replace(':', '/') for n in learned_tables())} of the "
        f"sides, not {in_size[1]}x{in_size[0]} -> {out_size[1]}x{out_size[0]}"
    )


def places(ratio: str, in_size: int, out_size: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Where the centres of ``out_size`` cells fall among ``in_size``: the place before and the place after each, as ``(cell of the
    smaller canvas, place in it, share)``. A centre on a place takes that one alone (the second share is 0)."""
    small, large = map(int, ratio.split(":"))
    first = min((2 * i + 1) * small % (2 * large) for i in range(large))  # the first place in a cell, in half steps between places
    # in steps from that place: ((2i + 1) in / (2 out) - first / (2 large)) large, in whole numbers
    step, rest = np.divmod((2 * np.arange(out_size) + 1) * in_size * large - first * out_size, 2 * out_size)
    share = (rest / (2 * out_size)).astype(np.float32)
    return [(s // large, s % large, w) for s, w in ((step, 1 - share), (step + 1, share))]


def enlarge_learned(latents: mx.array, out_height: int, out_width: int) -> mx.array:
    """``(B, C, F, H, W)`` latents on a larger canvas, by the fitted table; the edge cells go on outside the canvas."""
    batch, channels, frames, h, w = latents.shape
    name = learned_ratio((h, w), (out_height, out_width))
    table = learned_tables()[name]
    k = math.isqrt((table.shape[2] - 1) // channels)
    around = np.arange(k) - k // 2
    x = latents.astype(mx.float32).transpose(0, 2, 3, 4, 1).reshape(-1, h, w, channels)
    columns = [(mx.array(np.clip(cells[:, None] + around, 0, w - 1)), place, mx.array(share[:, None, None]))
               for cells, place, share in places(name, w, out_width) if share.any()]
    lines = [0.0] * out_height
    for cells, place, share in places(name, h, out_height):
        for row in np.flatnonzero(share):
            rows = x[:, mx.array(np.clip(cells[row] + around, 0, h - 1))]
            for beside, across, column_share in columns:
                near = rows[:, :, beside].transpose(2, 0, 1, 3, 4).reshape(out_width, x.shape[0], -1)  # (out_width, N, K*K*C)
                matrices = mx.array(table[place[row], across])
                lines[row] = lines[row] + float(share[row]) * column_share * (near @ matrices[:, :-1] + matrices[:, -1:])
            mx.eval(lines[row])
    return mx.stack(lines).reshape(out_height, out_width, batch, frames, channels).transpose(2, 4, 3, 0, 1)


def lowest_cosines(out_height: int, out_width: int) -> tuple[np.ndarray, np.ndarray]:
    return tuple(cosines(n, max(1, int(n * LOWEST + 0.5))) for n in (out_height, out_width))


def share_lowest(latents: mx.array, enlarged: mx.array) -> mx.array:
    """``enlarged``, the table's answer to ``latents``, with ``LOWEST_SHARE`` of the lowest cosines from ``latents`` themselves."""
    (*_, h, w), (*_, out_height, out_width) = latents.shape, enlarged.shape
    high, wide = lowest_cosines(out_height, out_width)
    small_high, small_wide = cosines(h, len(high)), cosines(w, len(wide))
    high, wide, small_high, small_wide = (mx.array(c.astype(np.float32)) for c in (high, wide, small_high, small_wide))
    own = small_high @ latents.astype(mx.float32) @ small_wide.T * math.sqrt(out_height * out_width / (h * w))
    return enlarged + LOWEST_SHARE * (high.T @ (own - high @ enlarged @ wide.T) @ wide)


def correct_lowest(latents: mx.array, pictures: mx.array, enlarged: mx.array) -> mx.array:
    """``latents`` ``(1, C, F, H, W)`` with what their enlargement misses in the lowest cosines, learned from the clip's own pictures.

    ``pictures`` ``(1, C, N, H, W)`` are the clip's keyframes encoded on this canvas, ``enlarged`` the same encoded on the
    small canvas and enlarged as the latents were. The difference, a linear function of the enlarged channels and a constant,
    is fitted to the pictures with a ridge and added to every frame. Only the lowest cosines: next to the noise that is added
    after this, the model sees nothing of a picture above them.
    """
    *_, height, width = latents.shape
    high, wide = lowest_cosines(height, width)

    def lowest(x: mx.array) -> np.ndarray:  # (C + 1, cosines of all frames): the last row is the constant
        c = high @ np.array(x[0].astype(mx.float32), np.float64) @ wide.T
        constant = np.zeros((1, *c.shape[1:]))
        constant[..., 0, 0] = math.sqrt(height * width)
        return np.concatenate([c, constant]).reshape(len(c) + 1, -1)

    made, true = lowest(enlarged), lowest(pictures)
    ridge = np.diag([LOWEST_RIDGE * height * width * pictures.shape[2]] * (len(made) - 1) + [1.0])
    fit = np.linalg.solve(made @ made.T + ridge, made @ (true - made)[:-1].T)
    missing = (fit.T @ lowest(latents)).reshape(*latents.shape[1:3], len(high), len(wide))
    return latents + mx.array((high.T @ missing @ wide).astype(np.float32))[None]


def resize_weights(in_size: int, out_size: int, kernel: str = "bilinear") -> np.ndarray:
    """``(out_size, in_size)`` float32 resampling matrix; rows sum to one."""
    if kernel not in KERNELS:
        raise ValueError(f"unknown resize kernel {kernel!r}; expected one of {sorted(KERNELS)}")
    if in_size <= 0 or out_size <= 0:
        raise ValueError(f"sizes must be positive, got {in_size} -> {out_size}")
    if in_size == out_size:
        return np.eye(out_size, dtype=np.float32)
    if kernel == "dct":
        shared = min(in_size, out_size)
        both = cosines(out_size, shared).T @ cosines(in_size, shared)
        return (math.sqrt(out_size / in_size) * both).astype(np.float32)
    if kernel == "learned":
        raise ValueError("the learned change of size is not made of one matrix per axis; use enlarge_learned")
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
    if kernel == "learned" and (h, w) != (out_height, out_width):
        return share_lowest(latents, enlarge_learned(latents, out_height, out_width))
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


def carry_noise(
    full: mx.array,
    draft: mx.array,
    num_latent_frames: int,
    full_size: tuple[int, int],
    draft_size: tuple[int, int],
    channels: int,
    patch_size: tuple[int, int, int],
) -> mx.array:
    """The full canvas's noise rows with the draft canvas's noise in the cosines that both canvases have.

    A normal run denoises one noise from the first forward to the last: what a forward got wrong because of the
    noise is still there, with the same noise, for the next one to put right. With new noise after the draft the full
    canvas finds structure that belongs to nothing in the picture, and draws it: dark strokes and specks, mostly
    on faces in dark, flickering scenes. The basis is orthonormal, so exchanging coefficients of white
    noise for others leaves white noise of the same variance.
    """
    noise = unpatchify_video_tokens(full, num_latent_frames, *full_size, channels, patch_size).astype(mx.float32)
    drafted = unpatchify_video_tokens(draft, num_latent_frames, *draft_size, channels, patch_size).astype(mx.float32)
    shared = [min(a, b) for a, b in zip(full_size, draft_size)]
    high, wide = (mx.array(cosines(n, k).astype(np.float32)) for n, k in zip(full_size, shared))
    low, narrow = (mx.array(cosines(n, k).astype(np.float32)) for n, k in zip(draft_size, shared))
    change = low @ (drafted @ narrow.T) - high @ (noise @ wide.T)
    return patchify_video_latents(noise + high.T @ (change @ wide), patch_size).astype(full.dtype)
