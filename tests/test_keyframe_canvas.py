"""Keyframes reach the text encoder already on the canvas (reference behaviour), whatever the source size."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image

from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline


class Stop(Exception):
    pass


class RecordingEncoder:
    def __init__(self):
        self.sizes = None

    def encode(self, prompt, images):
        self.sizes = [image.size for image in images]
        raise Stop


def main() -> None:
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    pipe.text_encoder = RecordingEncoder()
    first = Image.new("RGB", (4000, 3000), (200, 30, 30))   # 4:3 phone still
    last = Image.new("RGB", (1080, 1920), (30, 200, 30))    # portrait
    try:
        pipe("p", images=[first, last], keyframe_anchors=("first", "last"), height=480, width=864)
    except Stop:
        pass
    assert pipe.text_encoder.sizes == [(864, 480), (864, 480)], pipe.text_encoder.sizes
    canvas = Image.new("RGB", (864, 480))
    pipe.text_encoder = RecordingEncoder()
    try:
        pipe("p", images=[canvas], keyframe_anchors=("first",), height=480, width=864)
    except Stop:
        pass
    assert pipe.text_encoder.sizes == [(864, 480)]
    print("keyframes reach the text encoder at the canvas size: 4000x3000 and 1080x1920 -> 864x480")


if __name__ == "__main__":
    main()
