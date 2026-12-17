"""Keyframe vision rows must land on the <|image_pad|> positions; the upstream mx.where merge could not."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.text_encoder import merge_vision_rows


def main() -> None:
    L, N, D = 10, 4, 8
    embeds = mx.zeros((1, L, D))
    rows = mx.arange(N * D, dtype=mx.float32).reshape(N, D) + 1
    mask = mx.array([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0]]).astype(mx.bool_)

    # the old expression in MiniMaxH3TextEncoder.encode
    try:
        mx.eval(mx.where(mask[..., None], rows[None], embeds))
        raise AssertionError("the old merge unexpectedly broadcast")
    except ValueError as exc:
        assert "broadcast" in str(exc), exc

    merged = merge_vision_rows(embeds, mask, rows)
    got = np.array(merged[0])
    assert np.array_equal(got[2:6], np.array(rows)), "vision rows not at the pad positions, in order"
    assert not got[[0, 1, 6, 7, 8, 9]].any(), "text rows changed"
    assert not np.array(embeds).any(), "input modified in place"

    try:
        merge_vision_rows(embeds, mask, rows[:3])
        raise AssertionError("a row-count mismatch must be refused")
    except ValueError:
        pass
    print("vision merge: old mx.where fails to broadcast; new merge places 4 rows at pads 2..5, text untouched")


if __name__ == "__main__":
    main()
