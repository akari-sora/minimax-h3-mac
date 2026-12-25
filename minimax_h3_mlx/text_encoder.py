"""MiniMax-H3's Qwen3-VL-32B conditioner, in MLX.

H3 does not use Qwen3-VL as a language model. It reads the **unnormalized** hidden state after the
50th of its 64 decoder layers (``hidden_states[50]``, where ``hidden_states[0]`` is the embedding
output) and feeds that straight into the DiT's ``condition_proj``. The language-model head, the
final norm and the last 14 decoder layers are never evaluated.

That is worth exploiting: the port loads **only the 50 layers it reads**, skipping ``lm_head``
(151936 x 5120) and layers 50-63 entirely. For a text-only request the vision tower is skipped too.

The transformer stack itself is mlx-vlm's ``qwen3_vl`` implementation — it already has the
interleaved M-RoPE, the ``mrope_section`` split and the deepstack visual merge — so this module only
supplies H3's request presentation, the truncated forward, and a loader that reads a subset.

**Request presentation** (from the reference; no chat template and no special tokens anywhere):
each keyframe contributes a ``"<Picture i>: "`` label followed by a vision block
(``<|vision_start|>``, one ``<|image_pad|>`` per merged patch, ``<|vision_end|>``), then the prompt
verbatim. The rows of a vision block are tagged **video**, not text — that tag is what the DiT's
AdaLN modulation keys off.
"""

from __future__ import annotations

import gc
import glob
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .config import TAG_TEXT, TAG_VIDEO
from .packing import TEXT_ENCODER_LAYER


def add_vision_rows(hidden: mx.array, image_mask: mx.array, rows: mx.array) -> mx.array:
    """Deepstack: add a vision-tower level to the hidden state at the image positions (batch 1), as
    mlx-vlm's ``Qwen3VLModel._deepstack_process`` does for the resident stack."""
    positions = mx.array(np.flatnonzero(np.array(image_mask).reshape(-1)), dtype=mx.uint32)
    out = mx.array(hidden)
    out[0, positions] = out[0, positions] + rows.astype(hidden.dtype)
    return out


def merge_vision_rows(inputs_embeds: mx.array, image_mask: mx.array, vision_rows: mx.array) -> mx.array:
    """Put the vision tower's rows at the ``<|image_pad|>`` positions of ``inputs_embeds`` (batch 1).

    ``vision_rows`` holds one row per pad token, in order. A plain ``mx.where(mask, rows[None], embeds)``
    cannot express this: it broadcasts ``(1, L, 1)`` against ``(1, N, D)`` and fails whenever N != L.
    """
    positions = np.flatnonzero(np.array(image_mask).reshape(-1))
    if len(positions) != vision_rows.shape[0]:
        raise ValueError(f"{len(positions)} image pad tokens but {vision_rows.shape[0]} vision rows")
    merged = mx.array(inputs_embeds)
    merged[0, mx.array(positions, dtype=mx.uint32)] = vision_rows.astype(inputs_embeds.dtype)
    return merged


class MiniMaxH3TextEncoder:
    """Qwen3-VL-32B truncated to the layers MiniMax-H3 actually conditions on."""

    def __init__(
        self,
        model_dir: str | Path,
        num_layers: int = TEXT_ENCODER_LAYER,
        dtype: mx.Dtype = mx.bfloat16,
        load_vision: bool = True,
        verbose: bool = False,
        tokenizer_dir: str | Path | None = None,
        processor_dir: str | Path | None = None,
        stream_layers: bool = False,
        vision_dir: str | Path | None = None,
        fast_stream: bool = False,
        prefetch_layers: int = 2,
        resident_layers: bool = False,
    ):
        model_dir = Path(model_dir)
        # resident_layers (fast stream only): keep each layer's loaded weights after the first encode, so later
        # encodes of this object run the same per-layer loop on them instead of reading the shards again
        self.resident_layers = bool(resident_layers)
        early_prefetch = bool(fast_stream) and bool(stream_layers) and not load_vision
        if early_prefetch:
            # Start reading the first layers before the ~1 s mlx_vlm/transformers import below; the
            # keys come from the index here and are checked against the built slot afterwards.
            from .selective_loading import load_weight_map

            self._model_dir = model_dir
            self._weight_map = load_weight_map(model_dir)
            self.quantized = (model_dir / "quant_config.json").exists()
            self.dtype = dtype
            self.num_layers = num_layers
            self.prefetch_layers = max(0, int(prefetch_layers))
            prefix0 = "model.language_model.layers.0."
            self._slot_keys = sorted(k[len(prefix0):] for k in self._weight_map if k.startswith(prefix0))
            self._fast_start_prefetch()

        from mlx_vlm.models.qwen3_vl.config import ModelConfig, TextConfig, VisionConfig
        from mlx_vlm.models.qwen3_vl.language import Qwen3VLDecoderLayer, Qwen3VLModel
        from mlx_vlm.models.qwen3_vl.vision import VisionModel

        with open(model_dir / "config.json") as fh:
            raw = json.load(fh)

        full_layers = raw["text_config"]["num_hidden_layers"]
        if full_layers <= num_layers:
            raise ValueError(
                f"MiniMax-H3 conditions on hidden_states[{num_layers}] of its Qwen3-VL conditioner, "
                f"which needs more than {num_layers} decoder layers, but the checkpoint has "
                f"{full_layers}. The last hidden state of a stack truncated to exactly {num_layers} "
                "layers is post-norm and is not the conditioning MiniMax-H3 expects."
            )

        self.num_layers = num_layers
        self.full_layers = full_layers
        self.dtype = dtype
        self.stream_layers = bool(stream_layers)
        # --text-encoder-fast-stream: same bytes, same per-layer graph; only how they reach the slot
        # changes (MLX's native lazy loader + async prefetch of the next layers while one computes).
        self.fast_stream = bool(fast_stream) and self.stream_layers
        self.prefetch_layers = max(0, int(prefetch_layers))

        text_raw = dict(raw["text_config"])
        # Resident mode builds the 50 evaluated layers. Streamed mode builds only one reusable
        # decoder-layer slot; its original BF16 weights are replaced before every layer forward.
        text_raw["num_hidden_layers"] = 1 if self.stream_layers else num_layers
        self.text_config = TextConfig.from_dict(text_raw)
        self.vision_config = VisionConfig.from_dict(raw["vision_config"])
        self.model_config = ModelConfig.from_dict(
            {
                **raw,
                "text_config": text_raw,
                "vision_config": raw["vision_config"],
                "model_type": raw.get("model_type", "qwen3_vl"),
            }
        )
        self.model_config.text_config = self.text_config
        self.model_config.vision_config = self.vision_config

        self.language = None if self.stream_layers else Qwen3VLModel(self.text_config)
        self._stream_layer = Qwen3VLDecoderLayer(self.text_config, layer_idx=0) if self.stream_layers else None
        # Streamed mode builds the vision tower only inside encode(), for requests with keyframes, from
        # `vision_dir` (the 4-bit build keeps no vision tensors: point it at the BF16 text_encoder), and drops
        # it before the 50 language layers stream through.
        self.vision = VisionModel(self.vision_config) if load_vision and not self.stream_layers else None
        self._stream_vision = bool(load_vision and self.stream_layers)
        self._vision_dir = Path(vision_dir) if vision_dir is not None else Path(model_dir)
        quant_path = model_dir / "quant_config.json"
        self.quantized = quant_path.exists()
        if self.quantized:
            import mlx.nn as nn
            from .quantize import apply_quantized_slots

            with quant_path.open() as handle:
                quant = json.load(handle)
            self.quant_config = quant

            def quantize_language(path, module):
                weight = getattr(module, "weight", None)
                should_quantize = (
                    hasattr(module, "to_quantized")
                    and isinstance(weight, mx.array)
                    and weight.ndim == 2
                    and weight.shape[-1] % int(quant["group_size"]) == 0
                )
                if not should_quantize:
                    return False
                return {
                    "group_size": int(quant["group_size"]),
                    "bits": int(quant["bits"]),
                    "mode": str(quant.get("mode", "affine")),
                }

            apply_quantized_slots(
                self._stream_layer if self.stream_layers else self.language,
                quantize_language,
            )
        if self.stream_layers:
            from .selective_loading import load_weight_map

            self._weight_map = load_weight_map(model_dir)
            if self.fast_stream:
                from mlx.utils import tree_flatten

                slot_keys = sorted(key for key, _ in tree_flatten(self._stream_layer.parameters()))
                if self.__dict__.get("_slot_keys") not in (None, slot_keys):
                    # the index-derived early keys do not match the slot: drop the early reads, the
                    # slot's own keys drive the stream from here (correctness first)
                    self._lazy_shards = {}
                    self._fast_state = {"next": 0, "pending": []}
                self._slot_keys = slot_keys
            self.skipped_tensors = len(self._weight_map) - sum(
                key == "model.language_model.embed_tokens.weight"
                or any(key.startswith(f"model.language_model.layers.{i}.") for i in range(num_layers))
                for key in self._weight_map
            )
            if verbose:
                precision = "quantized" if self.quantized else "full-precision"
                print(f"  text encoder: {precision} weights, streaming {num_layers} layers")
        else:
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
        self._tokenizer_dir = (
            Path(tokenizer_dir)
            if tokenizer_dir is not None
            else (root / "tokenizer" if (root / "tokenizer").exists() else model_dir)
        )
        self._processor_dir = (
            Path(processor_dir)
            if processor_dir is not None
            else (root / "processor" if (root / "processor").exists() else model_dir)
        )

    # -- loading ---------------------------------------------------------------------------

    def _wanted(self, key: str) -> str | None:
        """Map a checkpoint key onto this module's parameter path, or ``None`` to skip it."""
        if key.startswith("lm_head"):
            return None  # never evaluated
        if key.startswith("model.language_model."):
            rest = key[len("model.language_model.") :]
            if rest.startswith("layers."):
                index = int(rest.split(".")[1])
                if index >= self.num_layers:
                    return None  # beyond the conditioning layer
            # `norm` is loaded (it is 5120 floats) to keep the module tree complete, but it is never
            # applied: H3 reads the hidden state *before* the final norm.
            return ("language", rest)
        if key.startswith("model.visual."):
            if self.vision is None:
                return None
            return ("vision", key[len("model.visual.") :])
        return None

    def _load_weights(self, model_dir: Path, dtype: mx.Dtype, verbose: bool) -> None:
        from mlx.utils import tree_flatten, tree_unflatten

        shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No safetensors in {model_dir}.")

        expected = {
            "language": {k for k, _ in tree_flatten(self.language.parameters())},
            "vision": set() if self.vision is None else {k for k, _ in tree_flatten(self.vision.parameters())},
        }
        remaining = {bucket: set(keys) for bucket, keys in expected.items()}
        loaded = 0
        skipped = 0
        for shard in shards:
            updates: dict[str, list[tuple[str, mx.array]]] = {"language": [], "vision": []}
            for key, tensor in mx.load(shard).items():
                target = self._wanted(key)
                if target is None:
                    skipped += 1
                    continue
                bucket, path = target
                if path not in expected[bucket]:
                    skipped += 1
                    continue
                updates[bucket].append(
                    (path, tensor if self.quantized else tensor.astype(dtype))
                )
                remaining[bucket].discard(path)
                loaded += 1

            if self.vision is not None and updates["vision"]:
                # the checkpoint stores patch_embed as a torch Conv3d (out, in, t, h, w); MLX wants channels last
                updates["vision"] = list(self.vision.sanitize(dict(updates["vision"])).items())
            for bucket, module in (("language", self.language), ("vision", self.vision)):
                if module is None or not updates[bucket]:
                    continue
                module.update(tree_unflatten(updates[bucket]))
                mx.eval(*(tensor for _, tensor in updates[bucket]))
            if verbose:
                print(f"  {Path(shard).name}: {loaded} tensors loaded")

        for bucket in ("language", "vision"):
            missing = sorted(remaining[bucket])
            if missing:
                raise KeyError(
                    f"{bucket} encoder missing {len(missing)} tensors, e.g. {missing[:4]}."
                )
        self.skipped_tensors = skipped

    # -- tokenizer / processor -------------------------------------------------------------

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(self._tokenizer_dir))
            required_token_id = max(
                self.image_token_id,
                self.vision_start_token_id,
                self.vision_end_token_id,
            )
            if len(tokenizer) <= required_token_id:
                raise ValueError(
                    f"Tokenizer at {self._tokenizer_dir} has only {len(tokenizer)} tokens, "
                    f"but the checkpoint requires token id {required_token_id}. "
                    "Pass the source FL2VA tokenizer directory via `tokenizer_dir`."
                )
            self._tokenizer = tokenizer
        return self._tokenizer

    @property
    def image_processor(self):
        """Keyframe preprocessing. transformers 5 maps this processor to a torchvision backend (and the full
        Qwen3VLProcessor also builds a video processor) that need PyTorch; the PIL backend does the same
        resize/patching with numpy, so the port stays torch-free."""
        if getattr(self, "_image_processor", None) is None:
            try:
                from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
            except ImportError:  # transformers 4.x: the processor's own (numpy) image processor
                self._image_processor = self.processor.image_processor
            else:
                self._image_processor = Qwen2VLImageProcessorPil.from_pretrained(str(self._processor_dir))
        return self._image_processor

    @property
    def processor(self):
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(str(self._processor_dir))
        return self._processor

    # -- request presentation --------------------------------------------------------------

    def build_request(self, prompt: str, images: list | None = None):
        """Build H3's token sequence and its per-row modality tags.

        Returns ``(input_ids, token_tags, vision_inputs)``; ``vision_inputs`` is ``None`` for a
        text-only request, otherwise the processor's ``pixel_values`` / ``image_grid_thw``.
        """
        if not isinstance(prompt, str):
            raise ValueError(f"`prompt` must be a single string, got {type(prompt).__name__}.")

        token_ids: list[int] = []
        token_tags: list[int] = []
        vision_inputs = None

        if images:
            vision = self.image_processor(images=images, return_tensors="np")
            pixel_values = np.asarray(vision["pixel_values"])
            grid_thw = np.asarray(vision["image_grid_thw"])
            merge = self.image_processor.merge_size**2
            start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
            pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")

            for index in range(len(images)):
                num_image_tokens = int(grid_thw[index].prod()) // merge
                label_ids = self.tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
                vision_ids = [start] + [pad] * num_image_tokens + [end]
                token_ids += label_ids + vision_ids
                # The whole vision block is tagged *video*; only the label stays text.
                token_tags += [TAG_TEXT] * len(label_ids) + [TAG_VIDEO] * len(vision_ids)
            vision_inputs = (pixel_values, grid_thw)

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids += prompt_ids
        token_tags += [TAG_TEXT] * len(prompt_ids)
        if not token_ids:
            raise ValueError(
                "The request produced no input token IDs. Check `tokenizer_dir` and provide "
                "a prompt that tokenizes to at least one token."
            )

        return (
            mx.array(np.array([token_ids], dtype=np.int32)),
            np.array(token_tags, dtype=np.int64),
            vision_inputs,
        )

    def _video_block_patches(self, pair: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """One vision block of a reference video: two sampled frames ``(2, H, W, 3)`` uint8 fill the temporal
        patch (instead of one picture repeated), with the image processor's resize, rescale, normalisation and
        patch order. Returns ``(rows, [1, grid_h, grid_w])``."""
        from PIL import Image
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize  # the torch-free module

        ip = self.image_processor
        patch, merge, temporal = int(ip.patch_size), int(ip.merge_size), int(ip.temporal_patch_size)
        size = ip.size if isinstance(ip.size, dict) else {"shortest_edge": ip.size.shortest_edge,
                                                         "longest_edge": ip.size.longest_edge}
        height, width = pair.shape[1:3]
        rh, rw = smart_resize(height, width, factor=patch * merge,
                              min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
        if (rh, rw) != (height, width):
            pair = np.stack([np.asarray(Image.fromarray(f).resize((rw, rh), Image.Resampling.BICUBIC)) for f in pair])
        x = pair.astype(np.float64) * float(ip.rescale_factor)
        mean = np.asarray(ip.image_mean, np.float64)
        std = np.asarray(ip.image_std, np.float64)
        x = ((x - mean) / std).astype(np.float32).transpose(0, 3, 1, 2)  # (T, C, H, W)
        gh, gw = rh // patch, rw // patch
        x = x.reshape(1, temporal, 3, gh // merge, merge, patch, gw // merge, merge, patch)
        x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * temporal * patch * patch)
        return x, [1, gh, gw]

    def build_reference_request(self, prompt: str, references: list):
        """H3's presentation of a Ref2VA request, in packed order.

        ``references`` holds one ``(kind, media, has_audio)`` per reference. A picture is
        ``"<Picture i>: "`` plus its vision block; an audio clip is ``"<Audio j>: "`` alone (a
        waveform never reaches the conditioner); a video is ``"<Audio j>: "`` first when it carries
        sound, then ``"<Video k>: "`` and, for every pair of its frames sampled at 2 fps,
        ``"<t.t seconds>"`` (the pair's mean timestamp) plus a vision block. Labels are numbered per
        kind. The prompt follows verbatim. Returns what :meth:`build_request` returns.
        """
        if not isinstance(prompt, str):
            raise ValueError(f"`prompt` must be a single string, got {type(prompt).__name__}.")
        start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        merge = self.image_processor.merge_size ** 2
        token_ids: list[int] = []
        token_tags: list[int] = []
        pixel_rows: list[np.ndarray] = []
        grids: list[list[int]] = []

        def text(value: str) -> None:
            ids = self.tokenizer(value, add_special_tokens=False)["input_ids"]
            token_ids.extend(ids)
            token_tags.extend([TAG_TEXT] * len(ids))

        def vision(rows: np.ndarray, grid) -> None:
            grid = [int(g) for g in grid]
            pixel_rows.append(rows)
            grids.append(grid)
            ids = [start] + [pad] * (grid[0] * grid[1] * grid[2] // merge) + [end]
            token_ids.extend(ids)
            token_tags.extend([TAG_VIDEO] * len(ids))

        counts = {"image": 0, "audio": 0, "video": 0}
        for kind, media, has_audio in references:
            if has_audio:
                counts["audio"] += 1
                text(f"<Audio {counts['audio']}>: ")
            if kind == "image":
                counts["image"] += 1
                text(f"<Picture {counts['image']}>: ")
                processed = self.image_processor(images=[media], return_tensors="np")
                vision(np.asarray(processed["pixel_values"]), np.asarray(processed["image_grid_thw"])[0])
            elif kind == "video":
                counts["video"] += 1
                text(f"<Video {counts['video']}>: ")
                frames = np.asarray(media)
                stamps = [i / 2.0 for i in range(len(frames))]
                if len(frames) % 2:  # the last frame repeats to fill the temporal patch
                    frames = np.concatenate([frames, frames[-1:]])
                    stamps.append(stamps[-1])
                for i in range(0, len(frames), 2):
                    # "{:.1f}" rounds half to even: the first block of a 2 fps pair reads "<0.2 seconds>"
                    text(f"<{(stamps[i] + stamps[i + 1]) / 2:.1f} seconds>")
                    vision(*self._video_block_patches(frames[i:i + 2]))
            elif kind != "audio":
                raise ValueError(f"reference kind {kind!r} is not supported by this encoder")
        text(prompt)
        vision_inputs = (np.concatenate(pixel_rows), np.asarray(grids, dtype=np.int64)) if grids else None
        return (
            mx.array(np.array([token_ids], dtype=np.int32)),
            np.array(token_tags, dtype=np.int64),
            vision_inputs,
        )

    # -- forward ---------------------------------------------------------------------------

    def _load_stream_tensor(self, key: str) -> mx.array:
        from .selective_loading import load_selected_mlx_tensors

        if key not in self._weight_map:
            raise KeyError(f"text encoder is missing streamed tensor {key!r}")
        tensor = load_selected_mlx_tensors(self._model_dir, [key])[key]
        return tensor if self.quantized else tensor.astype(self.dtype)

    def _load_stream_layer(self, layer_idx: int) -> None:
        from mlx.utils import tree_flatten, tree_unflatten
        from .selective_loading import load_selected_mlx_tensors

        layer = self._stream_layer
        expected = {key for key, _ in tree_flatten(layer.parameters())}
        # The previous layer's forward has already been evaluated. Remove its arrays before reading
        # the next layer so peak residency is one layer rather than old+new during the handoff.
        layer.update(tree_unflatten([(key, mx.array(0, dtype=mx.uint32)) for key in expected]))
        gc.collect()
        clear_cache = getattr(mx, "clear_cache", None)
        if clear_cache is not None:
            clear_cache()
        prefix = f"model.language_model.layers.{layer_idx}."
        source_by_target = {
            key[len(prefix) :]: key for key in self._weight_map if key.startswith(prefix)
        }
        missing = sorted(expected - source_by_target.keys())
        if missing:
            raise KeyError(f"text encoder layer {layer_idx} is missing tensors, e.g. {missing[:4]}")
        loaded = load_selected_mlx_tensors(
            self._model_dir,
            [source_by_target[key] for key in sorted(expected)],
        )
        updates = [
            (
                key,
                loaded[source_by_target[key]]
                if self.quantized
                else loaded[source_by_target[key]].astype(self.dtype),
            )
            for key in sorted(expected)
        ]
        layer.update(tree_unflatten(updates))
        mx.eval(*(tensor for _, tensor in updates))

    # -- fast stream (--text-encoder-fast-stream) ----------------------------------------------
    #
    # The reference streamed path above reads every tensor through the Python safetensors binding
    # (re-parsing the index and a shard header per key, then copying twice), forces a gc.collect()
    # twice per layer, and only starts reading layer i+1 after layer i has finished computing. On a
    # 24 GB Mac that serializes ~13.7 GB of reads with the forward at ~1.6 GB/s. The fast path keeps
    # the exact same bytes and the exact same per-layer graph, but:
    #   * reads with MLX's native lazy safetensors loader (one header parse per shard),
    #   * issues mx.async_eval() for the next ``prefetch_layers`` layers' weights so the reads run on
    #     the CPU stream while the GPU computes the current layer,
    #   * starts that prefetch before tokenization, and gathers only the prompt's embedding rows
    #     straight from the file instead of reading the whole 151936-row table.

    def _lazy_shard(self, name: str) -> dict:
        shards = self.__dict__.setdefault("_lazy_shards", {})
        if name not in shards:
            shards[name] = mx.load(str(self._model_dir / name))
        return shards[name]

    def _fast_layer_updates(self, layer_idx: int) -> list:
        from mlx.utils import tree_flatten

        keys = self.__dict__.get("_slot_keys")
        if keys is None:
            keys = sorted(key for key, _ in tree_flatten(self._stream_layer.parameters()))
            self._slot_keys = keys
        prefix = f"model.language_model.layers.{layer_idx}."
        updates = []
        for key in keys:
            source = prefix + key
            if source not in self._weight_map:
                raise KeyError(f"text encoder layer {layer_idx} is missing tensor {source!r}")
            tensor = self._lazy_shard(self._weight_map[source]).pop(source)
            updates.append((key, tensor if self.quantized else tensor.astype(self.dtype)))
        return updates

    def _fast_schedule(self) -> None:
        state = self.__dict__.setdefault("_fast_state", {"next": 0, "pending": []})
        if state["next"] >= self.num_layers:
            return
        updates = self._fast_layer_updates(state["next"])
        state["next"] += 1
        mx.async_eval(*(tensor for _, tensor in updates))
        state["pending"].append(updates)

    def _layers_resident(self) -> bool:
        kept = self.__dict__.get("_resident_updates")
        return kept is not None and len(kept) == self.num_layers

    def _fast_start_prefetch(self) -> None:
        if self._layers_resident():
            return
        state = self.__dict__.setdefault("_fast_state", {"next": 0, "pending": []})
        while state["next"] < min(self.num_layers, 1 + self.prefetch_layers):
            self._fast_schedule()

    def _fast_embedding_rows(self, input_ids: mx.array) -> mx.array:
        """``embed_tokens`` rows for ``input_ids`` read straight from the shard, bit-exact."""
        import struct

        ids = np.array(input_ids).astype(np.int64)

        def rows(key: str) -> mx.array:
            path = self._model_dir / self._weight_map[key]
            with path.open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                record = json.loads(handle.read(header_len))[key]
            start, end = (int(v) for v in record["data_offsets"])
            shape = tuple(int(v) for v in record["shape"])
            np_dtype = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}[record["dtype"]]
            table = np.memmap(path, dtype=np_dtype, mode="r", offset=8 + header_len + start, shape=shape)
            picked = np.ascontiguousarray(table[ids])
            del table
            out = mx.array(picked)
            return out.view(mx.bfloat16) if record["dtype"] == "BF16" else out

        weight_key = "model.language_model.embed_tokens.weight"
        if not self.quantized:
            return rows(weight_key).astype(self.dtype)
        stem = weight_key[: -len("weight")]
        return mx.dequantize(
            rows(weight_key),
            rows(stem + "scales"),
            rows(stem + "biases"),
            group_size=int(self.quant_config["group_size"]),
            bits=int(self.quant_config["bits"]),
            mode=str(self.quant_config.get("mode", "affine")),
        )

    def _hidden_states_fast(self, requests, deepstack_visual_embeds, vision_rows):
        """The hidden states of each ``(input_ids, position_ids, visual_pos_masks)``, in one pass over the layers."""
        from mlx.utils import tree_unflatten
        from mlx_vlm.models.base import create_attention_mask

        self._fast_start_prefetch()
        layer = self._stream_layer
        states, given = [], []
        for input_ids, position_ids, visual_pos_masks in requests:
            h = self._fast_embedding_rows(input_ids)
            if vision_rows is not None:
                h = merge_vision_rows(h, visual_pos_masks, vision_rows)
            mx.eval(h)
            mask = create_attention_mask(h, None)
            position_embeddings = None
            if position_ids is not None and not layer.self_attn.rotary_emb.fused_apply:
                position_embeddings = layer.self_attn.rotary_emb(h, position_ids)
            states.append(h)
            given.append((mask, position_ids, position_embeddings, visual_pos_masks))
        resident = self._resident_updates if self._layers_resident() else None
        keep = [] if (self.__dict__.get("resident_layers") and resident is None) else None
        state = self._fast_state if resident is None else None
        for layer_idx in range(self.num_layers):
            if resident is not None:
                updates = resident[layer_idx]
            else:
                updates = state["pending"].pop(0)
                self._fast_schedule()
                if keep is not None:
                    keep.append(updates)
            layer.update(tree_unflatten(updates))
            del updates
            for i, (mask, position_ids, position_embeddings, visual_pos_masks) in enumerate(given):
                h = layer(states[i], mask, None, position_ids, position_embeddings)
                if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                    h = add_vision_rows(h, visual_pos_masks, deepstack_visual_embeds[layer_idx])
                mx.eval(h)
                states[i] = h
        if keep is not None:
            self._resident_updates = keep
        self._lazy_shards = {}
        self._fast_state = {"next": 0, "pending": []}
        return states

    def _stream_vision_features(self, pixel_values: np.ndarray, grid_thw: mx.array) -> tuple[mx.array, list]:
        """Vision tower for a streamed request: built, run and dropped here (BF16 ~1.2 GB for Qwen3-VL-32B)."""
        from mlx.utils import tree_flatten, tree_unflatten
        from mlx_vlm.models.qwen3_vl.vision import VisionModel
        from .selective_loading import load_selected_mlx_tensors, load_weight_map

        prefix = "model.visual."
        keys = [key for key in load_weight_map(self._vision_dir) if key.startswith(prefix)]
        if not keys:
            raise FileNotFoundError(
                f"no vision tower ({prefix}*) in {self._vision_dir}; keyframes need the BF16 text_encoder as vision_dir"
            )
        vision = VisionModel(self.vision_config)
        expected = {key for key, _ in tree_flatten(vision.parameters())}
        loaded = load_selected_mlx_tensors(self._vision_dir, keys)
        weights = vision.sanitize({key[len(prefix):]: tensor.astype(self.dtype) for key, tensor in loaded.items()})
        del loaded
        missing = sorted(expected - weights.keys())
        if missing:
            raise KeyError(f"vision encoder missing {len(missing)} tensors, e.g. {missing[:4]}.")
        vision.update(tree_unflatten([(key, weights[key]) for key in sorted(expected)]))
        mx.eval(vision.parameters())
        del weights
        hidden, deepstack = vision(mx.array(pixel_values).astype(self.dtype), grid_thw, output_hidden_states=True)
        mx.eval(hidden, *deepstack)
        # host copies: nothing may keep the tower's buffers alive once it is dropped
        hidden = mx.array(np.array(hidden.astype(mx.float32)), dtype=self.dtype)
        deepstack = [mx.array(np.array(level.astype(mx.float32)), dtype=self.dtype) for level in deepstack]
        del vision
        gc.collect()
        clear_cache = getattr(mx, "clear_cache", None)
        if clear_cache is not None:
            clear_cache()
        return hidden, deepstack

    def _hidden_states(
        self,
        input_ids: mx.array,
        position_ids: mx.array,
        inputs_embeds: mx.array | None = None,
        visual_pos_masks: mx.array | None = None,
        deepstack_visual_embeds: list | None = None,
        vision_rows: mx.array | None = None,
    ) -> mx.array:
        """Run the truncated stack and return the hidden state **before** the final norm.

        Streamed mode takes the keyframes as ``vision_rows`` (placed at the image pads after the embedding
        lookup) and ``deepstack_visual_embeds`` (added after the first layers), the same arithmetic as the
        resident mlx-vlm stack.
        """
        from mlx_vlm.models.base import create_attention_mask

        if self.stream_layers and self.fast_stream:
            if inputs_embeds is not None:
                raise ValueError("streamed text encoder builds its own embeddings; pass vision_rows instead")
            return self._hidden_states_fast(
                [(input_ids, position_ids, visual_pos_masks)], deepstack_visual_embeds, vision_rows
            )[0]

        if self.stream_layers:
            if inputs_embeds is not None:
                raise ValueError("streamed text encoder builds its own embeddings; pass vision_rows instead")
            embedding_key = "model.language_model.embed_tokens.weight"
            embedding = self._load_stream_tensor(embedding_key)
            if self.quantized:
                from .selective_loading import load_selected_mlx_tensors

                stem = embedding_key[: -len("weight")]
                aux_keys = [stem + "scales", stem + "biases"]
                aux = load_selected_mlx_tensors(self._model_dir, aux_keys)
                # QuantizedEmbedding cannot be used as the streamed layer slot. Select the prompt
                # rows while they are still packed, then dequantize only those rows; dequantizing
                # the complete 151936 x 5120 table would defeat low-memory text streaming.
                h = mx.dequantize(
                    embedding[input_ids],
                    aux[stem + "scales"][input_ids],
                    aux[stem + "biases"][input_ids],
                    group_size=int(self.quant_config["group_size"]),
                    bits=int(self.quant_config["bits"]),
                    mode=str(self.quant_config.get("mode", "affine")),
                )
                del aux
            else:
                h = embedding[input_ids]
            if vision_rows is not None:
                h = merge_vision_rows(h, visual_pos_masks, vision_rows)
            mx.eval(h)
            del embedding
            gc.collect()
            clear_cache = getattr(mx, "clear_cache", None)
            if clear_cache is not None:
                clear_cache()
            mask = create_attention_mask(h, None)
            layer = self._stream_layer
            position_embeddings = None
            if position_ids is not None and not layer.self_attn.rotary_emb.fused_apply:
                position_embeddings = layer.self_attn.rotary_emb(h, position_ids)
            for layer_idx in range(self.num_layers):
                self._load_stream_layer(layer_idx)
                h = layer(h, mask, None, position_ids, position_embeddings)
                if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                    h = add_vision_rows(h, visual_pos_masks, deepstack_visual_embeds[layer_idx])
                # Materialize before replacing this slot with the next layer's weights, ensuring
                # that at most one full decoder layer is resident.
                mx.eval(h)
                gc.collect()
            return h

        model = self.language
        h = model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        mask = create_attention_mask(h, None)

        position_embeddings = None
        if position_ids is not None and not model.layers[0].self_attn.rotary_emb.fused_apply:
            position_embeddings = model.layers[0].self_attn.rotary_emb(h, position_ids)

        for layer_idx, layer in enumerate(model.layers):
            h = layer(h, mask, None, position_ids, position_embeddings)
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                h = model._deepstack_process(h, visual_pos_masks, deepstack_visual_embeds[layer_idx])
        # No `model.norm(h)`: H3 conditions on the unnormalized state.
        return h

    def encode(
        self, prompt: str, images: list | None = None, references: list | None = None, also: str | None = None
    ) -> tuple:
        """Encode a request into ``((1, num_text_tokens, 5120), (num_text_tokens,))``.

        ``images`` are FL2VA keyframes; ``references`` a Ref2VA request (see
        :meth:`build_reference_request`). Not both. ``also`` is another prompt for the same keyframes: its two
        arrays follow the first two, and with ``fast_stream`` the layers are read once for both.
        """
        from mlx_vlm.models.qwen3_vl.language import LanguageModel

        if self.fast_stream and not images and not references:
            # text-only: the layer reads do not depend on the prompt, start them under tokenization
            self._fast_start_prefetch()
        if references is not None:
            if images:
                raise ValueError("pass keyframe `images` or Ref2VA `references`, not both")
            if also is not None:
                raise ValueError("`also` is a second prompt of a text or keyframe request, not of `references`")
            input_ids, token_tags, vision_inputs = self.build_reference_request(prompt, references)
        else:
            input_ids, token_tags, vision_inputs = self.build_request(prompt, images)

        inputs_embeds = None
        visual_pos_masks = None
        deepstack_embeds = None
        grid_thw = None

        vision_rows = None
        if vision_inputs is not None and self.stream_layers:
            if not self._stream_vision:
                raise ValueError("This encoder was built with `load_vision=False`; it cannot take images.")
            pixel_values, grid_np = vision_inputs
            grid_thw = mx.array(grid_np.astype(np.int32))
            vision_rows, deepstack_embeds = self._stream_vision_features(pixel_values, grid_thw)
            visual_pos_masks = input_ids == self.image_token_id
        elif vision_inputs is not None:
            if self.vision is None:
                raise ValueError("This encoder was built with `load_vision=False`; it cannot take images.")
            pixel_values, grid_np = vision_inputs
            grid_thw = mx.array(grid_np.astype(np.int32))
            hidden, deepstack_embeds = self.vision(
                mx.array(pixel_values).astype(self.dtype), grid_thw, output_hidden_states=True
            )
            inputs_embeds = self.language.embed_tokens(input_ids)
            image_mask = input_ids == self.image_token_id
            inputs_embeds = merge_vision_rows(inputs_embeds, image_mask, hidden)
            visual_pos_masks = image_mask

        # Qwen3-VL's 3D M-RoPE index, derived from the vision-start/pad token ids.
        position_ids, _ = LanguageModel.get_rope_index(
            self, input_ids, image_grid_thw=grid_thw, video_grid_thw=None, attention_mask=None
        )

        if also is not None and self.stream_layers and self.fast_stream:
            also_ids, also_tags, _ = self.build_request(also, images)
            also_position_ids, _ = LanguageModel.get_rope_index(
                self, also_ids, image_grid_thw=grid_thw, video_grid_thw=None, attention_mask=None
            )
            hidden_states, also_states = self._hidden_states_fast(
                [(input_ids, position_ids, visual_pos_masks),
                 (also_ids, also_position_ids, None if vision_rows is None else also_ids == self.image_token_id)],
                deepstack_embeds, vision_rows,
            )
            return hidden_states, token_tags, also_states, also_tags

        hidden_states = self._hidden_states(
            input_ids,
            position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_embeds,
            vision_rows=vision_rows,
        )
        mx.eval(hidden_states)
        if also is not None:
            return hidden_states, token_tags, *self.encode(also, images)
        return hidden_states, token_tags

    # `LanguageModel.get_rope_index` reads `self.config`; expose the same attribute.
    @property
    def config(self):
        return self.model_config
