#!/usr/bin/env python3
"""Convert a ComfyUI-format MiniMax-H3 LoRA into the native MLX streaming adapter layout.

ComfyUI's H3 checkpoints keep the fused QKV rows as ``[q_all; k_all; v_all]``, while the raw
checkpoint this runtime loads stores them per head, interleaved ``(heads, 3, head_dim)``. A LoRA
made for ComfyUI therefore needs its fused-QKV ``lora_B`` rows put back into the per-head order.
Everything else lines up as is: ``mlp.fc1`` is ``[gate; value]`` in both.

A ComfyUI LoRA carries ``alpha`` per projection (``scale = alpha / rank``); the native layout is
``alpha = rank``, so the scale is folded into ``lora_B``. The script refuses a scale that is not a
power of two, which is the only case where folding it into BF16 is exact.

    python scripts/convert_comfy_lora_to_mlx.py --source ref2v_turbo.safetensors \
        --config <Ref2VA>/transformer/config.json --output-dir <out> --source-repo <repo>

Projections the LoRA does not cover (typically AdaLN and the final layer) are listed in the
manifest and left untouched at run time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx import license_gate  # noqa: E402  (standard library only)

KEY_RE = re.compile(
    r"^(?:diffusion_model\.)?(blocks|token_refiner\.blocks)\.(\d+)\."
    r"(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2)|adaln_proj\.linear)\.(lora_A\.weight|lora_B\.weight|alpha)$"
)
FINAL_RE = re.compile(r"^(?:diffusion_model\.)?final_layer\.adaln_proj\.linear\.(lora_A\.weight|lora_B\.weight|alpha)$")
FORMAT = "minimax-h3-mlx-native-turbo-lora-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def qkv_rows_to_interleaved(b: mx.array, heads: int, head_dim: int) -> mx.array:
    """``[q_all; k_all; v_all]`` rows -> per-head ``(heads, 3, head_dim)`` rows."""
    rank = b.shape[1]
    return b.reshape(3, heads, head_dim, rank).transpose(1, 0, 2, 3).reshape(3 * heads * head_dim, rank)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", required=True, help="the DiT config.json the LoRA is applied to")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--source-revision", default="")
    parser.add_argument("--license", default="see the source model card")
    license_gate.add_argument(parser)
    args = parser.parse_args()
    license_gate.gate(args, "converting the LoRA", args.source, args.config)

    source, output_dir = Path(args.source), Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"refusing to write into a non-empty directory: {output_dir}")
    config = json.loads(Path(args.config).read_text())
    heads, head_dim = int(config["num_attention_heads"]), int(config["attention_head_dim"])

    arrays = mx.load(str(source), return_metadata=True)
    arrays, source_metadata = arrays
    groups: dict[tuple[str, int, str], dict[str, mx.array]] = {}
    for key, value in arrays.items():
        match = KEY_RE.fullmatch(key)
        if match:
            family_raw, index, target, part = match.groups()
            family = "block" if family_raw == "blocks" else "refiner"
            groups.setdefault((family, int(index), target), {})[part] = value
            continue
        match = FINAL_RE.fullmatch(key)
        if not match:
            raise ValueError(f"unsupported LoRA tensor: {key}")
        groups.setdefault(("final", 0, "final_layer.adaln_proj.linear"), {})[match.group(1)] = value

    converted: dict[str, mx.array] = {}
    mapping, scales = [], set()
    for (family, index, target), parts in sorted(groups.items()):
        if "lora_A.weight" not in parts or "lora_B.weight" not in parts:
            raise KeyError(f"incomplete LoRA pair {(family, index, target)}")
        a, b = parts["lora_A.weight"], parts["lora_B.weight"]
        rank = int(a.shape[0])
        if int(b.shape[1]) != rank:
            raise ValueError(f"rank mismatch {(family, index, target)}: A{a.shape} B{b.shape}")
        alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
        scale = alpha / rank
        exponent = math.log2(scale)
        if exponent != round(exponent):
            raise ValueError(f"scale {scale} of {(family, index, target)} is not a power of two; folding it is not exact")
        scales.add(scale)
        b_native = b.astype(mx.float32) * scale
        if target == "attn.qkv_proj":
            b_native = qkv_rows_to_interleaved(b_native, heads, head_dim)
        b_native = b_native.astype(mx.bfloat16)
        a_native = a.astype(mx.bfloat16)
        prefix = {"block": f"blocks.{index}.{target}", "refiner": f"token_refiner.blocks.{index}.{target}",
                  "final": "final_layer.adaln_proj.linear"}[family]
        for side, tensor in (("A", a_native), ("B", b_native)):
            key = f"{prefix}.lora_{side}.weight"
            converted[key] = tensor
            mapping.append({"mlx_key": key, "family": family, "index": index, "target": target, "side": side,
                            "shape": list(tensor.shape), "dtype": "BF16", "rank": rank, "source_alpha": alpha,
                            "folded_scale": scale})
        # exactness: undoing the fold and the reorder gives the source back bit for bit
        back = b_native.astype(mx.float32)
        if target == "attn.qkv_proj":
            back = back.reshape(heads, 3, head_dim, rank).transpose(1, 0, 2, 3).reshape(-1, rank)
        if not np.array_equal(np.array(back / scale), np.array(b.astype(mx.float32))):
            raise RuntimeError(f"folding the scale into {(family, index, target)} is not exact")

    targets = {"block": sorted({m["target"] for m in mapping if m["family"] == "block"}),
               "refiner": sorted({m["target"] for m in mapping if m["family"] == "refiner"}),
               "final": sorted({m["target"] for m in mapping if m["family"] == "final"})}
    metadata = {"format": FORMAT, "base_model": "MiniMax-H3", "application": "W_eff = W + lora_B @ lora_A",
                "alpha_policy": "alpha=rank", "runtime_scale": "1.0", "source_repo": args.source_repo,
                "source_revision": args.source_revision, "source_sha256": sha256(source)}
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True)
    weight_map, shard_records = {}, []
    by_component: dict[tuple[str, int], list[str]] = {}
    for row in mapping:
        by_component.setdefault((row["family"], row["index"]), []).append(row["mlx_key"])
    for (family, index), keys in sorted(by_component.items()):
        relative = f"shards/adapter-{family}-{index:03d}.safetensors"
        mx.save_safetensors(str(output_dir / relative), {k: converted[k] for k in keys}, metadata=metadata)
        reread = mx.load(str(output_dir / relative))
        if any(not bool(mx.array_equal(reread[k], converted[k]).item()) for k in keys):
            raise RuntimeError(f"{relative} does not read back exactly")
        shard_records.append({"family": family, "index": index, "file": relative, "tensor_count": len(keys),
                              "bytes": (output_dir / relative).stat().st_size,
                              "sha256": sha256(output_dir / relative)})
        weight_map.update({k: relative for k in keys})
    (output_dir / "adapter.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"format": FORMAT, "total_size": sum(int(v.nbytes) for v in converted.values()),
                      "source_sha256": metadata["source_sha256"]}, "weight_map": weight_map}, indent=2) + "\n")
    manifest = {
        "schema_version": 1,
        "format": FORMAT,
        "source": {"repo": args.source_repo, "revision": args.source_revision, "file": source.name,
                   "bytes": source.stat().st_size, "sha256": metadata["source_sha256"],
                   "metadata": source_metadata, "license": args.license},
        "output": {"tensor_count": len(converted), "dtype": "BF16", "streaming_index": "adapter.safetensors.index.json",
                   "streaming_shard_count": len(shard_records), "streaming_shards": shard_records},
        "contract": {
            "pair_count": len(converted) // 2,
            "targets": targets,
            "alpha_policy": "alpha=rank",
            "runtime_multiplier": 1.0,
            "tensor_transform": "ComfyUI layout -> raw checkpoint layout: alpha/rank folded into lora_B "
                                f"(scales {sorted(scales)}, powers of two, exact); fused-QKV lora_B rows reordered "
                                "from [q_all; k_all; v_all] to per-head (heads, 3, head_dim)",
            "all_source_tensors_consumed": True,
            "post_write_tensor_values_exact": True,
        },
        "mapping": mapping,
    }
    (output_dir / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: {len(converted)} tensors / {len(converted) // 2} pairs, targets {targets}, scales {sorted(scales)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
