"""Precomputed AdaLN modulation.

~13B of MiniMax-H3's 33B parameters live in the per-block ``adaln_proj.linear`` projections
(50 blocks x ``[96768, 2688]``). Their input is the timestep embedding alone — it does not depend
on the packed sequence — so for a fixed sampler schedule every modulation tensor the whole
denoising run will ever need can be computed once, up front, and the projections then dropped.
The model card notes this explicitly: *"Because the AdaLN modulation outputs can be precomputed
and cached, these parameters do not need to be loaded for inference-only deployment."*

The saving is large and lopsided. For a 40-step schedule the cache holds

    50 blocks x 6 tensors x (40 timesteps x 3 modalities) x 5376  =  193M values

which is ~387 MB in bfloat16, against ~26 GB for the bfloat16 projections it replaces — a ~67x
reduction, and the resident DiT drops from 33B to ~20B parameters.

Precision note: the cache is built from the float32 timestep embedding through the *unquantized*
projections. Every block reads the same ``temb``, so an error introduced here biases every block's
modulation identically at every sampling step and accumulates coherently along the denoising
trajectory. Building the table before quantization keeps that path exact.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import MODALITY_NUM
from .dit import timestep_embedding


class ModulationCache:
    """Per-block AdaLN modulation, precomputed for a fixed set of distinct timesteps.

    ``timesteps`` must be the union of every distinct noise level the schedule will present to the
    transformer — target video, target audio and any conditioning levels. During sampling the
    packed sequence's ``timestep_indices`` index into exactly this array.
    """

    def __init__(self, tables: list[tuple[mx.array, ...]], timesteps: mx.array):
        self.tables = tables
        self.timesteps = timesteps

    def get(self, block_index: int) -> tuple[mx.array, ...]:
        return self.tables[block_index]

    @property
    def num_timesteps(self) -> int:
        return int(self.timesteps.shape[0])

    def nbytes(self) -> int:
        return sum(t.nbytes for table in self.tables for t in table)

    @classmethod
    def build(
        cls,
        dit,
        timesteps: mx.array,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> "ModulationCache":
        """Precompute the modulation table for every block.

        Args:
            dit: a ``MiniMaxH3DiT`` whose ``adaln_proj`` weights are still loaded.
            timesteps: ``(T,)`` the distinct noise levels, unscaled in ``[0, 1]``.
            dtype: storage dtype of the cache. bfloat16 halves the footprint and matches the
                precision the modulation is consumed at inside the block stack.
        """
        temb = dit.time_embedder(timestep_embedding(timesteps, dit.config.timestep_input_dim))
        mx.eval(temb)

        tables: list[tuple[mx.array, ...]] = []
        for block in dit.blocks:
            table = tuple(t.astype(dtype) for t in block.adaln_proj(temb))
            mx.eval(table)
            tables.append(table)
        return cls(tables, timesteps)

    @classmethod
    def build_streaming(
        cls,
        dit,
        block_provider,
        timesteps: mx.array,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> "ModulationCache":
        """Build the table by loading only one block's AdaLN weights at a time."""
        temb = dit.time_embedder(timestep_embedding(timesteps, dit.config.timestep_input_dim))
        mx.eval(temb)

        tables: list[tuple[mx.array, ...]] = []
        for index in range(block_provider.block_count):
            block = block_provider.load_block(index, adaln_only=True)
            table = tuple(
                t.astype(dtype)
                for t in block.adaln_proj(temb, lora=block_provider.current_lora)
            )
            mx.eval(table)
            tables.append(table)
        return cls(tables, timesteps)

    # -- disk cache (--adaln-disk-cache) -------------------------------------------------------
    #
    # The table is a pure function of (DiT weights, turbo LoRA, timestep table, code, MLX, GPU): it
    # never sees the prompt, the seed or the canvas. The cache stores, per block, the projection's
    # row block ``h`` (``(T * MODALITY_NUM, 6 * hidden)``, at h's own dtype) and rebuilds the six
    # tensors with the exact expression the build uses (`h[..., i*hidden:(i+1)*hidden].astype(dtype)`),
    # so the arrays the DiT reads have the same values, dtype, shape and strides as a fresh build.

    @classmethod
    def build_streaming_with_rows(
        cls,
        dit,
        block_provider,
        timesteps: mx.array,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple["ModulationCache", list[mx.array]]:
        """:meth:`build_streaming`, also returning each block's concatenated projection rows."""
        temb = dit.time_embedder(timestep_embedding(timesteps, dit.config.timestep_input_dim))
        mx.eval(temb)

        tables: list[tuple[mx.array, ...]] = []
        rows: list[mx.array] = []
        for index in range(block_provider.block_count):
            block = block_provider.load_block(index, adaln_only=True)
            raw = block.adaln_proj(temb, lora=block_provider.current_lora)
            table = tuple(t.astype(dtype) for t in raw)
            row = mx.concatenate(raw, axis=-1)
            mx.eval(table, row)
            tables.append(table)
            rows.append(row)
        return cls(tables, timesteps), rows

    @staticmethod
    def save_rows(path, rows: list[mx.array], key: str) -> None:
        import os
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.safetensors")
        mx.save_safetensors(str(tmp), {f"blocks.{i}": r for i, r in enumerate(rows)}, metadata={"key": key})
        os.replace(tmp, path)

    @classmethod
    def load_rows(cls, path, timesteps: mx.array, hidden_size: int, block_count: int, key: str,
                  dtype: mx.Dtype = mx.bfloat16) -> "ModulationCache | None":
        """Rebuild the cache from :meth:`save_rows`; ``None`` when the file does not match ``key``."""
        arrays, metadata = mx.load(str(path), return_metadata=True)
        if metadata.get("key") != key or len(arrays) != block_count:
            return None
        rows_expected = int(timesteps.shape[0]) * MODALITY_NUM
        tables = []
        for index in range(block_count):
            h = arrays[f"blocks.{index}"]
            if tuple(h.shape) != (rows_expected, 6 * hidden_size):
                return None
            tables.append(tuple(h[..., i * hidden_size : (i + 1) * hidden_size].astype(dtype) for i in range(6)))
        mx.eval(tables)
        return cls(tables, timesteps)


def adaln_cache_key(
    dit_path,
    timesteps: mx.array,
    *,
    lora_path=None,
    lora_alpha=None,
    lora_scale: float = 1.0,
    dtype: mx.Dtype = mx.bfloat16,
    extra: dict | None = None,
) -> str:
    """Identity of everything the AdaLN table depends on (conservative: any doubt means a rebuild).

    DiT: config/quant/index bytes plus size, mtime and safetensors header of every shard holding an
    ``adaln_proj`` or static tensor. LoRA: size, mtime and header of its file(s), alpha, scale.
    Timesteps: raw float32 bytes. Code: every module of this package. Runtime: MLX version and GPU.
    """
    import hashlib
    import json
    import platform
    import struct
    from pathlib import Path

    import numpy as np

    digest = hashlib.sha256()

    def add(label: str, value) -> None:
        if isinstance(value, str):
            value = value.encode()
        digest.update(label.encode() + b"\0" + bytes(value) + b"\0")

    def add_file_identity(label: str, path: Path) -> None:
        stat = path.stat()
        add(label, f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}")
        if path.suffix == ".safetensors":
            with path.open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                add(label + ".header", handle.read(header_len))

    add("format", "h3-adaln-cache-v1")
    dit_path = Path(dit_path)
    for name in ("config.json", "quant_config.json", "model.safetensors.index.json"):
        if (dit_path / name).is_file():
            add(f"dit.{name}", (dit_path / name).read_bytes())
    weight_map = json.loads((dit_path / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({shard for key, shard in weight_map.items() if ".adaln_proj." in key or not key.startswith("blocks.")})
    for shard in shards:
        add_file_identity("dit.shard", dit_path / shard)
    if lora_path is not None:
        lora_path = Path(lora_path)
        add("lora.path", str(lora_path.resolve()))
        files = sorted(p for p in lora_path.rglob("*") if p.is_file()) if lora_path.is_dir() else [lora_path]
        for file in files:
            add_file_identity("lora", file)
    add("lora.alpha", repr(lora_alpha))
    add("lora.scale", repr(float(lora_scale)))
    add("timesteps", np.asarray(timesteps.astype(mx.float32)).tobytes())
    add("dtype", str(dtype))
    package = Path(__file__).resolve().parent
    for source in sorted(package.glob("*.py")):
        add(f"code.{source.name}", source.read_bytes())
    add("mlx", mx.__version__)
    info = mx.device_info() if hasattr(mx, "device_info") else {}
    add("gpu", f"{platform.machine()}|{info.get('device_name')}|{info.get('architecture')}")
    add("extra", json.dumps(extra or {}, sort_keys=True))
    return digest.hexdigest()


def final_layer_modulation(dit, timesteps: mx.array, dtype: mx.Dtype = mx.bfloat16):
    """Precompute the output layer's ``shift``/``scale`` table.

    ``final_layer.adaln_proj`` is only ``[10752, 2688]`` (~29M params), so caching it is about
    avoiding a redundant projection per step rather than about memory.
    """
    temb = dit.time_embedder(timestep_embedding(timesteps, dit.config.timestep_input_dim))
    linear = dit.final_layer.adaln_proj.linear
    h = linear(nn.silu(temb).astype(linear.weight.dtype))
    hidden = dit.config.hidden_size
    shift, scale = h[..., :hidden], h[..., hidden:]
    shift, scale = shift.astype(dtype), scale.astype(dtype)
    mx.eval(shift, scale)
    return shift, scale


def drop_adaln_weights(dit) -> int:
    """Delete the per-block ``adaln_proj`` projections after a cache has been built.

    Returns the number of **bytes** freed. Only safe once a :class:`ModulationCache` covering the
    whole schedule exists — the block stack will raise if asked to modulate without one.

    A quantized projection carries ``scales`` and ``biases`` alongside its packed ``weight``;
    dropping only ``weight`` and ``bias`` would strand them and under-report the saving, so every
    array the layer holds is removed.
    """
    freed = 0
    for block in dit.blocks:
        linear = block.adaln_proj.linear
        for name in ("weight", "bias", "scales", "biases"):
            param = getattr(linear, name, None)
            if isinstance(param, mx.array):
                freed += param.nbytes
                delattr(linear, name)
    return freed


def schedule_timesteps(sigmas: mx.array, conditioning_level: float = 0.0) -> mx.array:
    """Build the union of distinct timesteps a full denoising run will present.

    Conditioning rows (reference image, first/last frame, clean audio) sit at a fixed clean noise
    level, so the union is the schedule's own sigmas plus that level.
    """
    values = mx.concatenate([mx.array([conditioning_level], dtype=sigmas.dtype), sigmas])
    # `mx.unique` is not available; sort and de-duplicate on the host, the array is tiny.
    host = sorted({round(float(v), 9) for v in values.tolist()})
    return mx.array(host, dtype=mx.float32)


def modality_row(timestep_index: int, tag: int) -> int:
    """Row of the modulation table addressed by a ``(timestep, modality)`` pair."""
    return timestep_index * MODALITY_NUM + max(tag, 0)
