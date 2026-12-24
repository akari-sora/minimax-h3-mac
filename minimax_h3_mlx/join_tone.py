"""Match the tone of a continued clip to the clip before it (``--context-match-tone``).

A clip that continues another one from its last frames (``--context-video``) redraws those frames and goes on in its own
tone: the first new frame can come out up to 10 levels of 255 too bright, and the picture then settles 1 to 6 levels below
the earlier clip. At the join that is a flash and a step in brightness, although the content runs on.

The change is made on the finished frames, not on the latents: a decoder that sees the latent's level jump overshoots, so
shifting the level there moves the flash instead of removing it.

- The first :data:`SETTLE` frames, where the tone still moves, each get the tone of the earlier clip's last frame: one curve
  per colour channel, plus a small difference on a coarse grid, because the flash is not equally strong everywhere.
- From there one fixed curve (the settled tone to the earlier clip's) fades out over :data:`FADE` frames.
- The last :data:`KEEP` frames are never touched: the next clip starts from them.
- A cut is not a join. When the new clip does not go on with the earlier clip's picture, or cuts away before its tone has
  settled, nothing is changed; a later cut ends the fade. A fast pan is not a cut: ending the fade there would leave a step.
- What moves is not told apart from the tone, so the curves are held to what joins need: a lamp that goes on or a person
  who leaves keeps its change, up to the few levels of the limits.

Plain numpy on uint8 frames; only the frames that change are returned.
"""

from __future__ import annotations

import numpy as np

SETTLE = 5  # new frames until the tone stands still
FADE = 36  # frames over which the earlier clip's tone fades out (1.5 s)
KEEP = 22  # frames at the end that the next clip continues from
LIMIT = (24.0, 8.0)  # levels: the most a curve changes a pixel, in the first new frame and in the ones after it (joins: 7.8)
GRID_LIMIT = (16.0, 4.0)  # levels: the most the grid adds, in the first new frame and in the ones after it
SAME_SHOT = 0.35  # correlation of two frames' brightness: joins measured 0.86 and up, fast pans 0.44 and up, cuts inside a clip
# below 0.24; unrelated pictures of like composition reach 0.5
SURE = 0.5  # from here on the first new frame gets the wide limits; below, it may as well be another picture
_POINTS = np.linspace(0, 100, 33)


def _levels(frame: np.ndarray) -> np.ndarray:
    return np.stack([np.percentile(frame[..., k], _POINTS) for k in range(3)], -1).astype(np.float32)


def _curve(source: np.ndarray, target: np.ndarray, limit: float) -> np.ndarray:
    """What to add to each of the 256 levels of each channel to give ``source`` the levels of ``target``: ``(256, 3)``."""
    table, levels = np.empty((256, 3), np.float32), np.arange(256, dtype=np.float32)
    for k in range(3):
        change = np.clip(target[:, k] - source[:, k], -limit, limit)
        at, index = np.unique(source[:, k], return_inverse=True)
        change = np.interp(levels, at, np.bincount(index, change) / np.bincount(index))
        table[:, k] = np.convolve(np.pad(change, 12, mode="edge"), np.full(25, 1 / 25), "valid")  # no steps in the curve
    return table


def _add(frame: np.ndarray, table: np.ndarray) -> np.ndarray:
    return np.stack([table[frame[..., k], k] for k in range(3)], -1)


def _grid(frame: np.ndarray) -> np.ndarray:
    """Mean colours on a coarse grid, six cells along the longer side: ``(rows, columns, 3)``."""
    height, width = frame.shape[:2]
    rows, columns = (6, 4) if height >= width else (4, 6)
    y, x = np.linspace(0, height, rows + 1).astype(int), np.linspace(0, width, columns + 1).astype(int)
    return np.stack([np.stack([frame[y[i]:y[i + 1], x[j]:x[j + 1]].reshape(-1, 3).mean(0) for j in range(columns)])
                     for i in range(rows)])


def _spread(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    """A coarse grid over the whole frame, bilinear between the cells' centres."""
    rows, columns = grid.shape[:2]
    y = np.clip((np.arange(height) + 0.5) / height * rows - 0.5, 0, rows - 1)
    x = np.clip((np.arange(width) + 0.5) / width * columns - 0.5, 0, columns - 1)
    top, left = np.minimum(y.astype(int), rows - 2), np.minimum(x.astype(int), columns - 2)
    fy, fx = (y - top)[:, None, None], (x - left)[None, :, None]
    upper = grid[top][:, left] * (1 - fx) + grid[top][:, left + 1] * fx
    lower = grid[top + 1][:, left] * (1 - fx) + grid[top + 1][:, left + 1] * fx
    return (upper * (1 - fy) + lower * fy).astype(np.float32)


def _same_shot(a: np.ndarray, b: np.ndarray, least: float = SAME_SHOT) -> bool:
    a, b = (np.asarray(f[::8, ::8], np.float32).mean(-1).ravel() for f in (a, b))
    level = abs(float(a.mean() - b.mean()))
    a, b = a - a.mean(), b - b.mean()
    spread = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if spread == 0:  # a plain picture, black for example, has only its level to compare
        return level <= LIMIT[0]
    return float((a * b).sum()) >= least * spread


def match_tone(last: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """The first frames of ``frames`` (uint8 ``(F, H, W, 3)``, the clip after the join) eased in from the tone of ``last``,
    the earlier clip's last frame: ``(n, H, W, 3)``, to be put in the place of the first ``n``. ``n`` is 0 when nothing is
    to be changed. ``frames`` is not written to."""
    last, frames = np.asarray(last), np.asarray(frames)
    count = min(FADE, len(frames) - KEEP)
    if count <= SETTLE or not _same_shot(last, frames[0]):
        return frames[:0]
    fade = count
    for k in range(1, count):
        if not _same_shot(frames[k - 1], frames[k]):
            if k <= SETTLE:
                return frames[:0]
            count = k
            break
    height, width = frames.shape[1:3]
    sure = _same_shot(last, frames[0], SURE)
    settled, goal = frames[SETTLE], _levels(last)
    step = _curve(_levels(settled), goal, LIMIT[1])
    start = _grid(last.astype(np.float32))
    end = _grid(settled + _add(settled, step))
    out = np.empty((count, *frames.shape[1:]), np.uint8)
    for k in range(count):
        weight = 1 - (k + 1) / (fade + 1)
        weight = weight * weight * (3 - 2 * weight)
        frame = frames[k]
        if k >= SETTLE:
            eased = frame + weight * _add(frame, step)
        else:
            later = min(k, 1) if sure else 1
            eased = frame + _add(frame, _curve(_levels(frame), goal, LIMIT[later]))
            way = (k + 1) / (SETTLE + 1)
            limit = GRID_LIMIT[later]
            eased += _spread(np.clip(start * (1 - way) + end * way - _grid(eased), -limit, limit), height, width)
            eased = np.clip(eased, 0, 255)
            eased -= (1 - weight) * _add((eased + 0.5).astype(np.uint8), step)
        out[k] = np.clip(eased + 0.5, 0, 255).astype(np.uint8)
    return out
