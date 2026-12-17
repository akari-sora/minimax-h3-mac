"""Keyframe preprocessing must work without PyTorch (transformers 5 maps the FL2VA processor to torchvision)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

FL2VA_PREPROCESSOR = {  # MiniMaxAI/MiniMax-H3 FL2VA/processor/preprocessor_config.json
    "size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
    "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor", "image_processor_type": "Qwen2VLImageProcessorFast",
}


def main() -> None:
    assert "torch" not in sys.modules
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "preprocessor_config.json").write_text(json.dumps(FL2VA_PREPROCESSOR))
        stub = SimpleNamespace(_processor_dir=Path(directory), _image_processor=None)
        processor = MiniMaxH3TextEncoder.image_processor.fget(stub)
        out = processor(images=[Image.new("RGB", (864, 480), (40, 80, 120))] * 2, return_tensors="np")
    grid = out["image_grid_thw"].tolist()
    assert grid == [[1, 30, 54], [1, 30, 54]], grid
    assert out["pixel_values"].shape == (2 * 30 * 54, 3 * 2 * 16 * 16), out["pixel_values"].shape
    assert processor.merge_size == 2
    assert "torch" not in sys.modules, "the keyframe path imported torch"
    print(f"{type(processor).__name__}: 864x480 -> grid {grid[0]}, {30 * 54 // 4} vision tokens, no torch")


if __name__ == "__main__":
    main()
