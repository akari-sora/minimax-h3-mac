"""Give a clip the colours of the picture it starts from (``--picture-match-tone``).

A two-step adapter has a look of its own: with a first picture the clip comes out a little warmer and harder than the
picture, by 4 to 8 levels of 255 in the darker channels, from the first frame to the last. That difference is one small
linear change of colour. It is measured between the first decoded frame and the picture, and taken back on every frame
of the clip, before the frames become 8-bit.

- Compared are the mean colours of 8 x 8 blocks, so grain and sharpness say nothing.
- Blocks that differ by more than a tone does (something moved, or appeared) count for little.
- The change is held to small ones, and left out when the first frame is not the picture or the change would not help.
"""

from __future__ import annotations

import numpy as np

BLOCK = 8  # pixels
MOVED = 0.12  # of the range [0, 1]: from here on, a difference is content rather than tone
HOLD = 0.02  # how strongly the fit is held to "no change", in units of one block's weight
LIMIT = 0.08  # the most any colour may change, 20 levels of 255
SAME = 0.8  # correlation of the two pictures' brightness; the first frame of a clip gives its picture back at 0.97 and up


def _blocks(frame: np.ndarray) -> np.ndarray:
    height, width = (n // BLOCK * BLOCK for n in frame.shape[:2])
    x = frame[:height, :width].astype(np.float64) / 255.0
    return x.reshape(height // BLOCK, BLOCK, width // BLOCK, BLOCK, 3).mean((1, 3)).reshape(-1, 3)


def tone_change(frame: np.ndarray, picture: np.ndarray) -> np.ndarray | None:
    """What to add to a colour ``c`` in [0, 1] of the clip that starts with ``frame`` to give it the tone of ``picture``:
    ``m`` of shape ``(3, 4)``, used as ``m[:, :3] @ c + m[:, 3]``. Both are uint8 ``(H, W, 3)`` of one size.
    ``None``: leave the clip as it is."""
    frame, picture = np.asarray(frame), np.asarray(picture)
    if frame.shape != picture.shape:
        raise ValueError(f"the picture is {picture.shape}, the frame {frame.shape}")
    ours, goal = _blocks(frame), _blocks(picture)
    a, b = (v.mean(1) - v.mean() for v in (ours, goal))
    if float(a @ b) <= SAME * float(np.sqrt((a @ a) * (b @ b))):
        return None
    change = goal - ours
    weight = np.exp(-((np.abs(change).max(1) / MOVED) ** 2))[:, None]
    basis = np.concatenate([ours, np.ones((len(ours), 1))], 1)
    hold = np.diag([HOLD] * 3 + [HOLD / 10]) * float(weight.sum())
    found = np.linalg.solve((basis * weight).T @ basis + hold, (basis * weight).T @ change)
    corners = np.array([[r, g, b, 1.0] for r in (0, 1) for g in (0, 1) for b in (0, 1)])
    most = float(np.abs(corners @ found).max())
    if most > LIMIT:
        found *= LIMIT / most
    before, after = ((weight * v**2).sum() for v in (change, change - basis @ found))
    return found.T.astype(np.float32) if after < before else None
