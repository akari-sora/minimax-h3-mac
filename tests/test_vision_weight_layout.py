"""The vision tower's patch_embed is stored as a torch Conv3d; the resident loader must hand MLX channels-last."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_vlm.models.qwen3_vl.config import TextConfig, VisionConfig
from mlx_vlm.models.qwen3_vl.language import Qwen3VLModel
from mlx_vlm.models.qwen3_vl.vision import VisionModel

from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

TEXT = {
    "model_type": "qwen3_vl_text", "num_hidden_layers": 3, "hidden_size": 64, "intermediate_size": 128,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6, "vocab_size": 300,
    "rope_theta": 10000.0, "max_position_embeddings": 4096,
    "rope_scaling": {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default"},
}
VISION = {
    "model_type": "qwen3_vl", "depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
    "out_hidden_size": 64, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
    "in_channels": 3, "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1],
}


def main() -> None:
    mx.random.seed(0)
    language = Qwen3VLModel(TextConfig.from_dict(dict(TEXT)))
    vision = VisionModel(VisionConfig.from_dict(dict(VISION)))
    mlx_weight = vision.patch_embed.proj.weight  # (out, t, h, w, in)
    torch_weight = mlx_weight.transpose(0, 4, 1, 2, 3)  # how the checkpoint stores it: (out, in, t, h, w)
    weights = {f"model.language_model.{k}": v for k, v in tree_flatten(language.parameters())}
    weights.update({f"model.visual.{k}": v for k, v in tree_flatten(vision.parameters())})
    weights["model.visual.patch_embed.proj.weight"] = torch_weight
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        mx.save_safetensors(str(root / "model.safetensors"), weights)
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in weights}}))
        (root / "config.json").write_text(json.dumps({
            "model_type": "qwen3_vl", "text_config": TEXT, "vision_config": VISION,
            "image_token_id": 290, "vision_start_token_id": 291, "vision_end_token_id": 292,
        }))
        encoder = MiniMaxH3TextEncoder(root, num_layers=2, dtype=mx.float32, load_vision=True)
        got = encoder.vision.patch_embed.proj.weight
        assert got.shape == mlx_weight.shape, f"patch_embed loaded as {got.shape}, MLX needs {mlx_weight.shape}"
        assert mx.array_equal(got, mlx_weight).item()
    print(f"vision patch_embed: torch {tuple(torch_weight.shape)} -> MLX {tuple(got.shape)}, values intact")


if __name__ == "__main__":
    main()
