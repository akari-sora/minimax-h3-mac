"""The streamed text encoder with keyframes must equal the resident mlx-vlm Qwen3-VL stack.

A tiny random Qwen3-VL text model is written to disk; the streamed encoder (one layer resident at a time) runs it
with vision rows at the image pads plus deepstack levels, and the reference is mlx-vlm's own resident model with
its own masked_scatter and _deepstack_process.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.qwen3_vl.config import TextConfig
from mlx_vlm.models.qwen3_vl.language import Qwen3VLModel
from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter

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
IMAGE_PAD = 290


def main() -> None:
    mx.random.seed(3)
    reference = Qwen3VLModel(TextConfig.from_dict(dict(TEXT)))
    mx.eval(reference.parameters())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        weights = {f"model.language_model.{k}": v for k, v in tree_flatten(reference.parameters())}
        mx.save_safetensors(str(root / "model.safetensors"), weights)
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in weights}}))
        (root / "config.json").write_text(json.dumps({
            "model_type": "qwen3_vl", "text_config": TEXT, "vision_config": VISION,
            "image_token_id": IMAGE_PAD, "vision_start_token_id": 291, "vision_end_token_id": 292,
        }))
        encoder = MiniMaxH3TextEncoder(root, num_layers=2, dtype=mx.float32, load_vision=False, stream_layers=True)

        ids = [5, 6, 291] + [IMAGE_PAD] * 4 + [292, 7, 8, 9]
        input_ids = mx.array([ids], dtype=mx.int32)
        mask = input_ids == IMAGE_PAD
        positions = mx.broadcast_to(mx.arange(len(ids))[None, None], (3, 1, len(ids)))
        rows = mx.random.normal((4, 64))
        deepstack = [mx.random.normal((4, 64)) for _ in range(2)]

        got = encoder._hidden_states(input_ids, positions, visual_pos_masks=mask,
                                     deepstack_visual_embeds=deepstack, vision_rows=rows)

        h = reference.embed_tokens(input_ids)
        h = masked_scatter(h, mx.broadcast_to(mask[..., None], h.shape), rows)
        attn_mask = create_attention_mask(h, None)
        pos_emb = None
        if not reference.layers[0].self_attn.rotary_emb.fused_apply:
            pos_emb = reference.layers[0].self_attn.rotary_emb(h, positions)
        for i, layer in enumerate(reference.layers[:2]):
            h = layer(h, attn_mask, None, positions, pos_emb)
            h = reference._deepstack_process(h, mask, deepstack[i])
        diff = float(mx.max(mx.abs(got - h)).item())
        assert diff < 1e-4, f"streamed keyframe encoding differs from the resident stack by {diff}"

        plain = encoder._hidden_states(input_ids, positions)  # the same ids without vision: must differ
        assert float(mx.max(mx.abs(plain - got)).item()) > 1e-3
    print(f"streamed TE with vision rows + deepstack == resident mlx-vlm stack (max |diff| {diff:.2e})")


if __name__ == "__main__":
    main()
