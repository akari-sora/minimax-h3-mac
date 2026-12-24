"""Low-memory, one-block-at-a-time loading for quantized or BF16 MiniMax-H3 DiTs."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .config import DiTConfig
from .dit import (
    DENSE_DEQUANT_PROFILE_OFF,
    MiniMaxH3DiT,
    TransformerBlock,
    apply_dense_dequant_profile_to_block,
    normalize_dense_dequant_profile,
)
from .quantize import (
    QuantConfig,
    _class_predicate,
    apply_quantization_structure,
    apply_quantized_slots,
)


# The rejected exact-key safetensors provider is intentionally not an active
# streamed-block mode. Keep only the reference MLX shard loader on generation paths.
BLOCK_LOAD_MODES = ("mlx",)


def _normalize_block_load_mode(mode: str) -> str:
    if mode not in BLOCK_LOAD_MODES:
        allowed = ", ".join(BLOCK_LOAD_MODES)
        raise ValueError(f"unknown block load mode {mode!r}; expected one of: {allowed}")
    return mode


# --dit-cache-mb: the low-memory route sets the MLX buffer cache to 0, so every DiT intermediate
# (hundreds of MB each at 15k rows, ~20 per block) is a fresh Metal allocation the OS must back with
# zeroed pages. With a bounded cache during the DiT forwards those buffers are recycled across ops and
# blocks. Values are unchanged; only where the buffers come from differs. 0 = off (default).
_DIT_BUFFER_CACHE_MB = 0.0


def set_dit_buffer_cache_mb(limit_mb: float) -> None:
    global _DIT_BUFFER_CACHE_MB
    if float(limit_mb) < 0:
        raise ValueError(f"--dit-cache-mb must be >= 0, got {limit_mb}")
    _DIT_BUFFER_CACHE_MB = float(limit_mb)


def dit_buffer_cache_mb() -> float:
    return _DIT_BUFFER_CACHE_MB


@contextmanager
def dit_buffer_cache_at_least(limit_mb: float):
    """A larger ``--dit-cache-mb`` for forwards over few rows; at 0 every block load empties the cache."""
    before = dit_buffer_cache_mb()
    set_dit_buffer_cache_mb(max(before, float(limit_mb)))
    try:
        yield
    finally:
        set_dit_buffer_cache_mb(before)


# --dit-resident-gb: keep each block's loaded tensors (and its W8A8 projections) after its first forward,
# up to this many GB, so later forwards reuse them instead of reading the checkpoint again. A few forwards
# over a short sequence (a voice line on a 32x32 canvas) are dominated by those re-reads. The tensors are
# the ones a fresh load returns, so the values are unchanged. The provider is dropped with the DiT, so
# nothing stays after the denoising loop. 0 = off (default).
_DIT_RESIDENT_GB = 0.0


def set_dit_resident_gb(limit_gb: float) -> None:
    global _DIT_RESIDENT_GB
    if float(limit_gb) < 0:
        raise ValueError(f"--dit-resident-gb must be >= 0, got {limit_gb}")
    _DIT_RESIDENT_GB = float(limit_gb)


def dit_resident_gb() -> float:
    return _DIT_RESIDENT_GB


class _BlockSlot(nn.Module):
    """One reusable block under the same `blocks.0` path as a checkpoint."""

    def __init__(
        self,
        config: DiTConfig,
        quantization: QuantConfig | None,
        source_block_index: int = 0,
    ) -> None:
        super().__init__()
        self.blocks = [TransformerBlock(config)]
        if quantization is not None:
            apply_quantization_structure(
                self,
                quantization.for_block_slot(source_block_index),
            )


class QuantizedBlockProvider:
    """Load quantized or full-precision transformer blocks lazily from indexed safetensors.

    By default the provider keeps the historical one reusable block slot.  The
    opt-in ``stream_block_group_size`` creates a small group of reusable slots and
    loads adjacent blocks from the same safetensors shard pass before serving them
    one by one.  This changes residency/IO granularity only; block order and math
    are unchanged.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        block_load_mode: str = "mlx",
        stream_block_group_size: int = 1,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.block_load_mode = _normalize_block_load_mode(block_load_mode)
        self.stream_block_group_size = int(stream_block_group_size)
        if self.stream_block_group_size <= 0:
            raise ValueError(f"stream_block_group_size must be positive, got {stream_block_group_size}")
        self.config = DiTConfig.from_json(self.model_dir / "config.json")
        quant_path = self.model_dir / "quant_config.json"
        if quant_path.is_file():
            with quant_path.open() as handle:
                raw_quant = json.load(handle)
            self.quantization: QuantConfig | None = QuantConfig(
                bits=int(raw_quant["bits"]),
                group_size=int(raw_quant["group_size"]),
                mode=str(raw_quant.get("mode", "affine")),
                quantize_adaln=bool(raw_quant.get("quantize_adaln", False)),
                adaln_bits=int(raw_quant.get("adaln_bits") or 8),
                overrides={path: None for path in raw_quant.get("bf16_layers", [])},
            )
        else:
            self.quantization = None
        with (self.model_dir / "model.safetensors.index.json").open() as handle:
            self.weight_map = json.load(handle)["weight_map"]
        initial_indices = [
            min(index, self.config.num_layers - 1)
            for index in range(self.stream_block_group_size)
        ]
        self.slots = [
            _BlockSlot(self.config, self.quantization, source_block_index=index)
            for index in initial_indices
        ]
        self._slot_overrides = [
            self.quantization.for_block_slot(index).overrides
            if self.quantization is not None
            else None
            for index in initial_indices
        ]
        self.slot = self.slots[0]
        self.expected = {key for key, _ in tree_flatten(self.slot.parameters())}
        self.current_index: int | None = None
        self.current_group_start: int | None = None
        self.current_group_end: int | None = None
        self.current_group_load_kind: tuple[bool, bool] | None = None
        self.current_lora = None
        # optional ``hook(index)`` run before each block load (``--warm-video-vae`` uses it to
        # time a page-cache read); never touches the blocks, their order or their math
        self.load_hook = None
        self.turbo_lora = None
        self.refiner_loras = None
        self.final_lora = None
        self.logical_bytes_loaded = 0
        self.group_load_count = 0
        self.shard_load_count = 0
        self.group_cache_hit_count = 0
        self.dense_dequant_profile = DENSE_DEQUANT_PROFILE_OFF
        self.dense_dequant_attention_qkv_tile_size = 2048
        self.dense_dequant_ffn_fc2_tile_size = 1024
        self.dense_dequant_attention_out_tile_size = 2048
        # Opt-in W8A8 projections (--w8a8-weights): converted blocks route qkv/out/fc1/fc2 through the
        # int8 matrix-unit kernels; blocks without converted weights keep the checkpoint path.
        from .w8a8 import W8A8Store, active_linear_capture, active_w8a8_dir

        w8a8_dir = active_w8a8_dir()
        self.w8a8_store = W8A8Store(w8a8_dir) if w8a8_dir else None
        self.linear_capture = active_linear_capture()
        self.w8a8_blocks_loaded = 0
        self.w8a8_prefetch_hits = 0
        self._w8a8_ahead: tuple[int, dict] | None = None
        # --dit-resident-gb: block index -> (its (target key, tensor) updates, its W8A8 projections or None)
        self._resident_budget = int(dit_resident_gb() * 1e9)
        self._resident: dict[int, tuple[list[tuple[str, mx.array]], dict | None]] = {}
        self._resident_bytes = 0
        self.resident_hits = 0

    @contextmanager
    def keep_blocks(self, limit_gb: float):
        """Keep up to ``limit_gb`` of blocks loaded for a while, as ``--dit-resident-gb`` does for a whole run, and let go of
        them at the end. Nothing changes when blocks are kept already."""
        if self._resident_budget:
            yield
            return
        self._resident_budget = int(float(limit_gb) * 1e9)
        try:
            yield
        finally:
            self._resident_budget = self._resident_bytes = 0
            self._resident.clear()

    def set_block_load_mode(self, mode: str) -> None:
        """Validate legacy callers while keeping only the reference mx.load path active."""

        self.block_load_mode = _normalize_block_load_mode(mode)

    def set_dense_dequant_profile(
        self,
        profile: str | None,
        *,
        attention_qkv_tile_size: int = 2048,
        ffn_fc2_tile_size: int = 1024,
        attention_out_tile_size: int = 2048,
    ) -> None:
        """Configure the opt-in/provenance dense-dequant profile for streamed blocks."""

        self.dense_dequant_profile = normalize_dense_dequant_profile(profile)
        self.dense_dequant_attention_qkv_tile_size = int(attention_qkv_tile_size)
        self.dense_dequant_ffn_fc2_tile_size = int(ffn_fc2_tile_size)
        self.dense_dequant_attention_out_tile_size = int(attention_out_tile_size)

    def set_turbo_lora(
        self,
        path: str | Path,
        *,
        alpha: float | None = None,
        scale: float = 1.0,
    ) -> None:
        path = Path(path)
        if path.is_dir():
            from .native_turbo_lora import NativeTurboLoRAProvider

            if alpha is not None:
                raise ValueError(
                    "native Turbo records alpha=rank per target; do not pass a fixed alpha"
                )
            self.turbo_lora = NativeTurboLoRAProvider(
                path,
                num_blocks=self.config.num_layers,
                num_refiner_blocks=self.config.token_refiner_num_layers,
                scale=scale,
            )
            self.final_lora = self.turbo_lora.load_final()
        else:
            from .turbo_lora import TurboLoRAProvider

            self.turbo_lora = TurboLoRAProvider(
                path,
                num_blocks=self.config.num_layers,
                num_refiner_blocks=self.config.token_refiner_num_layers,
                hidden_size=self.config.hidden_size,
                inner_dim=self.config.inner_dim,
                ffn_hidden_size=self.config.ffn_hidden_size,
                alpha=alpha,
                scale=scale,
            )
            self.final_lora = None
        self.refiner_loras = self.turbo_lora.load_refiners()

    @contextmanager
    def other_turbo_lora(self, path: str | Path, *, alpha: float | None = None, scale: float = 1.0):
        """Another adapter for a while. The one before is put back as it is, nothing is read again, so that cannot fail."""
        before = self.turbo_lora, self.final_lora, self.refiner_loras
        try:
            self.set_turbo_lora(path, alpha=alpha, scale=scale)
            yield
        finally:
            self.turbo_lora, self.final_lora, self.refiner_loras = before

    @property
    def block_count(self) -> int:
        return self.config.num_layers

    def _ensure_slot_structure(self, slot_index: int, block_index: int) -> None:
        if self.quantization is None:
            return
        mapped = self.quantization.for_block_slot(block_index)
        if self._slot_overrides[slot_index] != mapped.overrides:
            self.slots[slot_index] = _BlockSlot(
                self.config,
                self.quantization,
                source_block_index=block_index,
            )
            self._slot_overrides[slot_index] = mapped.overrides
        if slot_index == 0:
            self.slot = self.slots[0]
            self.expected = {key for key, _ in tree_flatten(self.slot.parameters())}

    @staticmethod
    def _expected_for_load(
        slot: _BlockSlot,
        *,
        include_adaln: bool,
        adaln_only: bool,
    ) -> set[str]:
        expected = {key for key, _ in tree_flatten(slot.parameters())}
        if adaln_only:
            return {key for key in expected if ".adaln_proj." in key}
        if include_adaln:
            return expected
        return {key for key in expected if ".adaln_proj." not in key}

    def _slot_for_loaded_index(self, index: int) -> _BlockSlot:
        if self.current_group_start is None or self.current_group_end is None:
            raise RuntimeError("no streamed block group is loaded")
        return self.slots[index - self.current_group_start]

    def _prepare_block_slot(self, block: TransformerBlock) -> None:
        clear_fc1_dense_cache = getattr(block.mlp, "clear_fc1_dense_dequant_cache", None)
        if clear_fc1_dense_cache is not None:
            clear_fc1_dense_cache()
        clear_fc2_dense_cache = getattr(block.mlp, "clear_fc2_dense_dequant_cache", None)
        if clear_fc2_dense_cache is not None:
            clear_fc2_dense_cache()
        clear_out_dense_cache = getattr(block.attn, "clear_out_dense_dequant_cache", None)
        if clear_out_dense_cache is not None:
            clear_out_dense_cache()
        apply_dense_dequant_profile_to_block(
            block,
            self.dense_dequant_profile,
            attention_qkv_tile_size=self.dense_dequant_attention_qkv_tile_size,
            ffn_fc2_tile_size=self.dense_dequant_ffn_fc2_tile_size,
            attention_out_tile_size=self.dense_dequant_attention_out_tile_size,
        )

    def _w8a8_replaces(self, block_index: int, adaln_only: bool) -> bool:
        """True when a block's four projections run from converted W8A8 weights only."""
        if self.w8a8_store is None or adaln_only or not self.w8a8_store.has(block_index):
            return False
        # the capture probe measures the checkpoint path, so it needs the original weights
        return self.linear_capture is None or not self.linear_capture.wants(block_index)

    def _set_current_lora(self, index: int, *, adaln_only: bool) -> None:
        del adaln_only
        self.current_lora = (
            self.turbo_lora.load_block(index)
            if self.turbo_lora is not None
            else None
        )

    def load_block(
        self,
        index: int,
        *,
        include_adaln: bool = True,
        adaln_only: bool = False,
    ) -> TransformerBlock:
        if not 0 <= index < self.block_count:
            raise IndexError(f"block index {index} outside 0..{self.block_count - 1}")
        if self.load_hook is not None:
            self.load_hook(index)
        load_kind = (bool(include_adaln), bool(adaln_only))
        if (
            self.current_group_start is not None
            and self.current_group_end is not None
            and self.current_group_load_kind == load_kind
            and self.current_group_start <= index < self.current_group_end
        ):
            self.group_cache_hit_count += 1
            self.current_index = index
            self._set_current_lora(index, adaln_only=adaln_only)
            return self._slot_for_loaded_index(index).blocks[0]

        group_start = (index // self.stream_block_group_size) * self.stream_block_group_size
        group_end = min(group_start + self.stream_block_group_size, self.block_count)
        for offset, block_index in enumerate(range(group_start, group_end)):
            self._ensure_slot_structure(offset, block_index)
        expected_by_slot = [
            self._expected_for_load(
                self.slots[offset],
                include_adaln=include_adaln,
                adaln_only=adaln_only,
            )
            for offset in range(group_end - group_start)
        ]
        updates_by_slot: list[list[tuple[str, mx.array]]] = [[] for _ in range(group_end - group_start)]
        found_by_slot: list[set[str]] = [set() for _ in range(group_end - group_start)]
        # The previous block has already been synchronized by the caller. Drop its arrays before
        # opening the next multi-gigabyte BF16 shard so old and new blocks do not overlap.
        for offset in range(group_end - group_start):
            slot = self.slots[offset]
            if self.w8a8_store is not None:
                from .w8a8 import attach_block

                attach_block(slot.blocks[0], None)
            if self.linear_capture is not None:
                from .w8a8 import attach_capture

                attach_capture(slot.blocks[0], None)
            all_keys = {key for key, _ in tree_flatten(slot.parameters())}
            slot.update(tree_unflatten([(key, mx.array(0, dtype=mx.uint32)) for key in all_keys]))
        mx.synchronize()
        clear_cache = getattr(mx, "clear_cache", None)
        if clear_cache is not None and dit_buffer_cache_mb() <= 0:
            # with --dit-cache-mb the bounded MLX cache keeps the freed buffers for the next block instead
            clear_cache()
        key_routes: dict[str, tuple[int, str]] = {}
        by_shard: dict[str, list[str]] = {}
        # a forward's load (no AdaLN) of a block kept by --dit-resident-gb reuses its tensors
        keep = self._resident_budget > 0 and not include_adaln and not adaln_only
        reused = {i for i in range(group_start, group_end) if keep and i in self._resident}
        for block_index in reused:
            slot_index = block_index - group_start
            updates_by_slot[slot_index] = list(self._resident[block_index][0])
            found_by_slot[slot_index] = {key for key, _ in self._resident[block_index][0]}
            self.resident_hits += 1
        for block_index in range(group_start, group_end):
            slot_index = block_index - group_start
            source_prefix = f"blocks.{block_index}."
            target_prefix = "blocks.0."
            if self._w8a8_replaces(block_index, adaln_only):
                # converted projections come from the W8A8 directory (also for a resident block, whose kept
                # tensors never included them): the checkpoint copy is neither read nor expected
                from .w8a8 import LAYERS

                expected_by_slot[slot_index] = {
                    key for key in expected_by_slot[slot_index]
                    if not key.startswith(tuple(f"{target_prefix}{path}." for path in LAYERS))
                }
            if block_index in reused:
                continue
            source_keys = [key for key in self.weight_map if key.startswith(source_prefix)]
            if adaln_only:
                source_keys = [key for key in source_keys if ".adaln_proj." in key]
            elif not include_adaln:
                source_keys = [key for key in source_keys if ".adaln_proj." not in key]
            if self._w8a8_replaces(block_index, adaln_only):
                from .w8a8 import LAYERS

                skip = tuple(f"{source_prefix}{path}." for path in LAYERS)
                source_keys = [key for key in source_keys if not key.startswith(skip)]
            for source_key in source_keys:
                target_key = target_prefix + source_key[len(source_prefix) :]
                if target_key not in expected_by_slot[slot_index]:
                    raise KeyError(f"streaming slot has no parameter {target_key!r}")
                key_routes[source_key] = (slot_index, target_key)
                by_shard.setdefault(self.weight_map[source_key], []).append(source_key)

        for shard_name, keys in by_shard.items():
            arrays = mx.load(str(self.model_dir / shard_name))
            self.shard_load_count += 1
            for source_key in keys:
                slot_index, target_key = key_routes[source_key]
                tensor = arrays[source_key]
                updates_by_slot[slot_index].append((target_key, tensor))
                found_by_slot[slot_index].add(target_key)
                self.logical_bytes_loaded += tensor.nbytes

        for offset, block_index in enumerate(range(group_start, group_end)):
            missing = sorted(expected_by_slot[offset] - found_by_slot[offset])
            if missing:
                raise KeyError(f"block {block_index} is missing {len(missing)} tensors, e.g. {missing[:4]}")
            slot = self.slots[offset]
            slot.update(tree_unflatten(updates_by_slot[offset]))
            self._prepare_block_slot(slot.blocks[0])
            projections = None
            if self.w8a8_store is not None and not adaln_only and self.w8a8_store.has(block_index):
                from .w8a8 import attach_block

                projections = (self._resident[block_index][1] if block_index in reused
                               else self._take_w8a8(block_index))
                attach_block(slot.blocks[0], projections)
                self.w8a8_blocks_loaded += 1
            if keep and block_index not in reused:
                size = sum(t.nbytes for _, t in updates_by_slot[offset]) + sum(
                    a.nbytes for proj in (projections or {}).values() for a in (proj.codes, proj.scale))
                if self._resident_bytes + size <= self._resident_budget:
                    self._resident[block_index] = (list(updates_by_slot[offset]), projections)
                    self._resident_bytes += size
            if self.linear_capture is not None and not adaln_only and self.linear_capture.wants(block_index):
                from .w8a8 import attach_capture

                attach_capture(slot.blocks[0], self.linear_capture.probe(block_index))

        self.current_group_start = group_start
        self.current_group_end = group_end
        self.current_group_load_kind = load_kind
        self.group_load_count += 1
        self.current_index = index
        self._set_current_lora(index, adaln_only=adaln_only)
        if not adaln_only and group_end < self.block_count and group_end not in self._resident:
            # not past the last block: nothing stays resident after the DiT (the VAE decode needs the memory)
            self._prefetch_w8a8(group_end)
        return self._slot_for_loaded_index(index).blocks[0]

    def all_blocks_loaded(self) -> bool:
        """True while one loaded group spans every block (nothing is rebound until the provider is dropped)."""
        return (self.current_group_start == 0 and self.current_group_end == self.block_count
                and self.current_group_load_kind == (False, False))

    def _take_w8a8(self, block_index: int) -> dict | None:
        ahead, self._w8a8_ahead = self._w8a8_ahead, None
        if ahead is not None and ahead[0] == block_index:
            self.w8a8_prefetch_hits += 1
            return ahead[1]
        return self.w8a8_store.load(block_index)

    def _prefetch_w8a8(self, block_index: int) -> None:
        """``--w8a8-prefetch``: start reading the next block's converted projections now (CPU stream)."""
        from .w8a8 import w8a8_prefetch_enabled

        if self.w8a8_store is None or not w8a8_prefetch_enabled() or not self.w8a8_store.has(block_index):
            return
        # File reads run in the order they were queued: a lazily loaded tensor of the current group (its norms, its
        # LoRA) first needed after this read was queued waits for the whole ~385 MB read, and the GPU waits with it
        # (Apple M6, merged store: 55 ms at the first op of every streamed block, the read never overlapped). Read
        # those small tensors now, so the prefetch overlaps the current block's work as intended. Same arrays.
        pending = [a for slot in self.slots[: self.current_group_end - self.current_group_start]
                   for _, a in tree_flatten(slot.parameters())]
        if self.current_lora is not None:
            lora = getattr(self.current_lora, "tensors", self.current_lora)
            pending += [a for _, a in tree_flatten(lora) if isinstance(a, mx.array)]
        mx.eval(pending)
        projections = self.w8a8_store.load(block_index, stream=mx.cpu)
        mx.async_eval([arr for proj in projections.values() for arr in (proj.codes, proj.scale)])
        self._w8a8_ahead = (block_index, projections)


def load_streaming_dit(
    model_dir: str | Path,
    *,
    turbo_lora_path: str | Path | None = None,
    turbo_lora_alpha: float | None = None,
    turbo_lora_scale: float = 1.0,
    block_load_mode: str = "mlx",
    stream_block_group_size: int = 1,
    verbose: bool = False,
) -> tuple[MiniMaxH3DiT, QuantizedBlockProvider]:
    """Load static DiT weights and leave the 50 main blocks file-backed."""
    model_dir = Path(model_dir)
    provider = QuantizedBlockProvider(
        model_dir,
        block_load_mode=block_load_mode,
        stream_block_group_size=stream_block_group_size,
    )
    model = MiniMaxH3DiT(provider.config, build_blocks=False)

    # Quantized checkpoints need matching packed slots. A source BF16 checkpoint keeps the normal
    # dense MLX module structure and loads the serialized arrays without conversion.
    if provider.quantization is not None:
        predicate = _class_predicate(provider.quantization)

        def static_predicate(path: str, module: nn.Module):
            if path.startswith("blocks."):
                return False
            return predicate(path, module)

        apply_quantized_slots(model, static_predicate)

    expected = {
        key
        for key, _ in tree_flatten(model.parameters())
        if not key.startswith("blocks.")
    }
    source_keys = [key for key in provider.weight_map if not key.startswith("blocks.")]
    by_shard: dict[str, list[str]] = {}
    for key in source_keys:
        by_shard.setdefault(provider.weight_map[key], []).append(key)

    updates: list[tuple[str, mx.array]] = []
    for shard_name, keys in by_shard.items():
        arrays = mx.load(str(model_dir / shard_name))
        for key in keys:
            if key in expected:
                updates.append((key, arrays[key]))

    found = {key for key, _ in updates}
    missing = sorted(expected - found)
    if missing:
        raise KeyError(f"streaming DiT static weights missing {len(missing)} tensors, e.g. {missing[:4]}")
    model.update(tree_unflatten(updates))
    mx.eval(*(tensor for _, tensor in updates))
    if turbo_lora_path is not None:
        provider.set_turbo_lora(
            turbo_lora_path,
            alpha=turbo_lora_alpha,
            scale=turbo_lora_scale,
        )
    if verbose:
        size = sum(tensor.nbytes for _, tensor in updates) / 1e9
        precision = "quantized" if provider.quantization is not None else "BF16/full-precision"
        print(
            f"loaded {len(updates)} static tensors ({size:.2f} GB, {precision}); "
            f"main blocks stream lazily in groups of {provider.stream_block_group_size}"
        )
    return model, provider


__all__ = ["BLOCK_LOAD_MODES", "QuantizedBlockProvider", "load_streaming_dit"]