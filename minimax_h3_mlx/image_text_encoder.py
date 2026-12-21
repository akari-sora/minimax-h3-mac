# Copyright 2026 Pruna AI, The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified: an MLX port of parts of the P-Image-OSS pipeline in Hugging Face diffusers, changed for this
# engine (see NOTICE).

"""P-Image-OSS text conditioning in MLX: a Qwen3-VL-4B text encoder and its text connector.

P-Image-OSS replaces MiniMax-H3's Qwen3-VL-32B conditioner with a distilled Qwen3-VL-4B and a small
connector that maps it to the 5120-wide conditioning H3's transformer reads:

* the hidden states ``hidden_states[i]`` for ``i`` in the connector's ``hidden_state_indices``
  (13, 19, 25, 31, 36) are concatenated, where ``hidden_states[0]`` is the embedding output,
  ``hidden_states[i]`` the output of decoder layer ``i`` and the last one (36, the stack's depth) the
  **final-normed** state;
* the concatenation is standardized, projected linearly and de-standardized, in float32;
* the first row is an attention sink that gets the same conditioning for every prompt, so it is
  replaced by ``sink_embedding``.

The request presentation is H3's own (no chat template, no special tokens): for an edit each picture
contributes ``"<Picture i>: "`` and a vision block tagged *video*, then the instruction, which is
wrapped as ``"Edit <Picture 1>. {instruction}"`` unless it already names the picture to edit.

The language stack is mlx-vlm's ``qwen3_vl`` (as for H3's encoder), built resident: at 4B it is
small enough to load whole for the conditioning phase and drop before the DiT loads.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np

from .text_encoder import MiniMaxH3TextEncoder, merge_vision_rows

EDIT_TEMPLATE = "Edit <Picture 1>. {}"
# An instruction that already names the picture to edit, or an edit brief from Pruna's prompt upsampler,
# is encoded as written (ComfyUI's rule; diffusers checks only <Picture 1>).
EDIT_VERBATIM = re.compile(r"\s*(Edit <Picture \d+>|subject_definitions:)")


def edit_prompt(prompt: str) -> str:
    """The instruction as P-Image-OSS reads it when pictures are given."""
    return prompt.strip() if EDIT_VERBATIM.match(prompt) else EDIT_TEMPLATE.format(prompt)


def _legacy_rope(text_config: dict) -> dict:
    """transformers 5 writes ``rope_parameters``; mlx-vlm reads ``rope_theta`` + ``rope_scaling`` (same values)."""
    params = text_config.pop("rope_parameters", None)
    if params is not None:
        text_config.setdefault("rope_theta", params["rope_theta"])
        text_config.setdefault("rope_scaling", {k: v for k, v in params.items() if k != "rope_theta"})
    return text_config


class PImageTextConnector:
    """The connector, float32 throughout (as in the released checkpoint)."""

    def __init__(self, connector_dir: str | Path):
        connector_dir = Path(connector_dir)
        cfg = json.loads((connector_dir / "config.json").read_text())
        self.hidden_state_indices = tuple(int(i) for i in cfg["hidden_state_indices"])
        self.text_hidden_size = int(cfg["text_hidden_size"])
        self.out_channels = int(cfg["out_channels"])
        weights = {}
        for f in sorted(connector_dir.glob("*.safetensors")):
            weights.update(mx.load(str(f)))
        need = ("input_mean", "input_std", "proj.weight", "output_mean", "output_std", "sink_embedding")
        missing = [k for k in need if k not in weights]
        if missing:
            raise KeyError(f"text connector at {connector_dir} misses {missing}")
        extra = sorted(set(weights) - set(need))
        if extra:
            raise KeyError(f"text connector at {connector_dir} has unexpected tensors {extra[:4]}")
        self.w = {k: weights[k].astype(mx.float32) for k in need}
        in_channels = len(self.hidden_state_indices) * self.text_hidden_size
        if tuple(self.w["proj.weight"].shape) != (self.out_channels, in_channels):
            raise ValueError(f"connector proj {self.w['proj.weight'].shape} != ({self.out_channels}, {in_channels})")
        mx.eval(list(self.w.values()))

    def __call__(self, states: list[mx.array]) -> mx.array:
        """``states`` in ``hidden_state_indices`` order, each ``(1, N, text_hidden_size)`` -> ``(1, N, out)`` f32."""
        x = mx.concatenate([s.astype(mx.float32) for s in states], axis=-1)
        x = (x - self.w["input_mean"]) / self.w["input_std"]
        x = (x @ self.w["proj.weight"].T) * self.w["output_std"] + self.w["output_mean"]
        sink = mx.broadcast_to(self.w["sink_embedding"].reshape(1, 1, -1), (x.shape[0], 1, x.shape[-1]))
        return mx.concatenate([sink, x[:, 1:]], axis=1)


class PImageTextEncoder(MiniMaxH3TextEncoder):
    """Qwen3-VL-4B, every layer resident, read at the connector's hidden-state indices.

    Reuses H3's encoder for the weight loading (``_wanted`` / ``_load_weights``), the tokenizer and
    image processor, and the request presentation (``build_request``); only the forward differs: it
    keeps several states and applies the final norm for the last one.
    """

    def __init__(
        self,
        model_dir: str | Path,
        connector_dir: str | Path,
        *,
        tokenizer_dir: str | Path | None = None,
        processor_dir: str | Path | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        load_vision: bool = False,
        verbose: bool = False,
    ):
        from mlx_vlm.models.qwen3_vl.config import ModelConfig, TextConfig, VisionConfig
        from mlx_vlm.models.qwen3_vl.language import Qwen3VLModel
        from mlx_vlm.models.qwen3_vl.vision import VisionModel

        model_dir = Path(model_dir)
        raw = json.loads((model_dir / "config.json").read_text())
        depth = int(raw["text_config"]["num_hidden_layers"])
        self.connector = PImageTextConnector(connector_dir)
        if max(self.connector.hidden_state_indices) != depth:
            raise ValueError(
                f"the connector reads hidden_states{list(self.connector.hidden_state_indices)}, but the text encoder "
                f"has {depth} layers: its last index must be the final-normed state, hidden_states[{depth}]")
        # attributes the inherited loading / presentation code reads
        self.num_layers = depth
        self.full_layers = depth
        self.dtype = dtype
        self.stream_layers = False
        self.fast_stream = False
        self.prefetch_layers = 0
        self.text_config = TextConfig.from_dict(_legacy_rope(dict(raw["text_config"])))
        # transformers 5 names the tower's type "qwen3_vl_vision"; mlx-vlm's VisionModel checks for "qwen3_vl"
        vision_raw = {**raw["vision_config"], "model_type": "qwen3_vl"}
        self.vision_config = VisionConfig.from_dict(vision_raw)
        self.model_config = ModelConfig.from_dict({**raw, "text_config": _legacy_rope(dict(raw["text_config"])),
                                                   "vision_config": vision_raw,
                                                   "model_type": raw.get("model_type", "qwen3_vl")})
        self.model_config.text_config = self.text_config
        self.model_config.vision_config = self.vision_config
        self.language = Qwen3VLModel(self.text_config)
        self._stream_layer = None
        self.vision = VisionModel(self.vision_config) if load_vision else None
        self._stream_vision = False
        self._vision_dir = model_dir
        self.quantized = (model_dir / "quant_config.json").exists()
        if self.quantized:
            raise NotImplementedError("a quantized P-Image-OSS text encoder is not supported yet")
        self.quant_config = None
        self._load_weights(model_dir, dtype, verbose)
        self.image_token_id = raw["image_token_id"]
        self.vision_start_token_id = raw["vision_start_token_id"]
        self.vision_end_token_id = raw["vision_end_token_id"]
        self.merge_size = self.vision_config.spatial_merge_size
        self._tokenizer = None
        self._processor = None
        self._model_dir = model_dir
        root = model_dir.parent
        self._tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir is not None else root / "tokenizer"
        self._processor_dir = Path(processor_dir) if processor_dir is not None else root / "processor"

    def _states(self, input_ids, position_ids, inputs_embeds=None, visual_pos_masks=None, deepstack=None):
        from mlx_vlm.models.base import create_attention_mask

        model = self.language
        wanted = set(self.connector.hidden_state_indices)
        h = model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        mask = create_attention_mask(h, None)
        position_embeddings = None
        if position_ids is not None and not model.layers[0].self_attn.rotary_emb.fused_apply:
            position_embeddings = model.layers[0].self_attn.rotary_emb(h, position_ids)
        states = {0: h} if 0 in wanted else {}
        depth = len(model.layers)
        for idx, layer in enumerate(model.layers):
            h = layer(h, mask, None, position_ids, position_embeddings)
            if deepstack is not None and idx < len(deepstack):
                h = model._deepstack_process(h, visual_pos_masks, deepstack[idx])
            if idx + 1 in wanted and idx + 1 != depth:
                states[idx + 1] = h
                mx.eval(h)
        states[depth] = model.norm(h)
        return [states[i] for i in self.connector.hidden_state_indices]

    def encode_states(self, prompt: str, images: list | None = None):
        """``(hidden states in connector order, token tags, input ids)`` for a request.

        ``images`` are the pictures of an edit already sized for the vision tower; ``prompt`` is used as
        given (wrap it with :func:`edit_prompt` first for an edit).
        """
        from mlx_vlm.models.qwen3_vl.language import LanguageModel

        input_ids, token_tags, vision_inputs = self.build_request(prompt, images)
        inputs_embeds = visual_pos_masks = deepstack = grid_thw = None
        if vision_inputs is not None:
            if self.vision is None:
                raise ValueError("this encoder was built with load_vision=False; it cannot take pictures")
            pixel_values, grid_np = vision_inputs
            grid_thw = mx.array(grid_np.astype(np.int32))
            hidden, deepstack = self.vision(mx.array(pixel_values).astype(self.dtype), grid_thw,
                                            output_hidden_states=True)
            inputs_embeds = self.language.embed_tokens(input_ids)
            visual_pos_masks = input_ids == self.image_token_id
            inputs_embeds = merge_vision_rows(inputs_embeds, visual_pos_masks, hidden)
        position_ids, _ = LanguageModel.get_rope_index(self, input_ids, image_grid_thw=grid_thw,
                                                       video_grid_thw=None, attention_mask=None)
        states = self._states(input_ids, position_ids, inputs_embeds, visual_pos_masks, deepstack)
        mx.eval(states)
        return states, token_tags, np.array(input_ids)[0]

    def encode(self, prompt: str, images: list | None = None):
        """``((1, N, 5120) bfloat16 conditioning, (N,) modality tags)``."""
        states, token_tags, _ = self.encode_states(prompt, images)
        embeds = self.connector(states).astype(mx.bfloat16)
        mx.eval(embeds)
        return embeds, token_tags


__all__ = ["EDIT_TEMPLATE", "PImageTextConnector", "PImageTextEncoder", "edit_prompt"]
