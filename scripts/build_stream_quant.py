"""Quantize a DiT checkpoint one shard at a time, for a Mac that cannot hold the whole model in memory.

    ./.venv/bin/python scripts/build_stream_quant.py --src <DiT dir> --out <new dir> [--bits 4 --group-size 64]

Writes the layout ``build_quant.py`` writes (config.json, sharded safetensors, an index and a
``quant_config.json``) and the streaming loader reads, but never loads more than one source shard: the
peak is about one shard (<= 5 GB) instead of the whole DiT. The source may be a BF16 checkpoint or an
MLX-quantized one (its own ``quant_config.json``; quantized layers are dequantized first, so a re-quantized
layer carries both roundings). Which layers get which width is ``QuantConfig.bits_for``, the rule
``load_streaming_dit`` uses to build its slots: the core linears (attention qkv/out, FFN fc1/fc2, in the
blocks and the text refiner) at ``--bits``, the per-block AdaLN projections at ``--adaln-bits`` (only read
to build the modulation table, which ``--adaln-disk-cache`` keeps on disk), everything else as it is.
A layer whose input width is not a multiple of the group size stays unquantized, as the loader expects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimax_h3_mlx.quantize import QuantConfig  # noqa: E402
from minimax_h3_mlx import license_gate  # noqa: E402


def source_quant(src: Path) -> QuantConfig | None:
    path = src / "quant_config.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text())
    return QuantConfig(bits=int(raw["bits"]), group_size=int(raw["group_size"]), mode=str(raw.get("mode", "affine")),
                       quantize_adaln=bool(raw.get("quantize_adaln", False)), adaln_bits=int(raw.get("adaln_bits") or 8),
                       overrides={p: None for p in raw.get("bf16_layers", [])})


def convert_shard(arrays: dict, target: QuantConfig, source: QuantConfig | None, counts: dict) -> dict:
    """One shard's tensors, quantized to ``target``. Modules are complete within a shard (as written by the
    release and by build_quant): a module's weight, scales and biases are always next to each other."""
    out = {}
    modules: dict[str, dict[str, mx.array]] = {}
    for key, value in arrays.items():
        module, _, name = key.rpartition(".")
        modules.setdefault(module, {})[name] = value
    for module, params in sorted(modules.items()):
        weight = params.get("weight")
        src_bits = source.bits_for(module) if (source is not None and "scales" in params) else None
        if weight is None or (weight.ndim != 2 and src_bits is None):
            out.update({f"{module}.{n}": v for n, v in params.items()})
            continue
        if src_bits is not None:
            dense = mx.dequantize(weight, params["scales"], params["biases"], group_size=source.group_size,
                                  bits=src_bits)
        else:
            dense = weight
        bits = target.bits_for(module)
        if bits is not None and dense.shape[-1] % target.group_size:
            bits = None
        extra = {n: v for n, v in params.items() if n not in ("weight", "scales", "biases")}
        if bits is None:
            out[f"{module}.weight"] = dense.astype(mx.bfloat16) if src_bits is not None else weight
            counts["kept"] = counts.get("kept", 0) + 1
        elif src_bits == bits and source.group_size == target.group_size:
            out.update({f"{module}.{n}": params[n] for n in ("weight", "scales", "biases")})
            counts[bits] = counts.get(bits, 0) + 1
        else:
            wq, scales, biases = mx.quantize(dense.astype(mx.bfloat16), group_size=target.group_size, bits=bits)
            out[f"{module}.weight"], out[f"{module}.scales"], out[f"{module}.biases"] = wq, scales, biases
            counts[bits] = counts.get(bits, 0) + 1
        out.update({f"{module}.{n}": v for n, v in extra.items()})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 5, 6, 8))
    ap.add_argument("--group-size", type=int, default=64, choices=(32, 64, 128))
    ap.add_argument("--adaln-bits", type=int, default=8, choices=(4, 8))
    license_gate.add_argument(ap)
    args = ap.parse_args(argv)
    license_gate.gate(args, "building the quantized streaming DiT", args.src)
    src, out = args.src, args.out
    if out.exists():
        sys.exit(f"{out} exists: refusing to overwrite")
    target = QuantConfig(bits=args.bits, group_size=args.group_size, quantize_adaln=True, adaln_bits=args.adaln_bits)
    source = source_quant(src)
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(weight_map.values()))
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    new_map, counts, total, started = {}, {}, 0, time.time()
    for n, shard in enumerate(shards, 1):
        converted = convert_shard(mx.load(str(src / shard)), target, source, counts)
        mx.eval(converted)
        name = f"model-{n:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(tmp / name), converted, metadata={"format": "mlx"})
        total += sum(v.nbytes for v in converted.values())
        new_map.update({k: name for k in converted})
        del converted
        mx.clear_cache()
        print(f"  {n}/{len(shards)} {shard} -> {name}  {time.time() - started:.0f}s", flush=True)
    shutil.copy(src / "config.json", tmp / "config.json")
    if (src / "SOURCE.json").is_file():  # a community model: the engine tells by it which W8A8 store belongs to it
        shutil.copy(src / "SOURCE.json", tmp / "SOURCE.json")
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total},
                                                                  "weight_map": new_map}, indent=2))
    (tmp / "quant_config.json").write_text(json.dumps({
        "schema_version": 3, "profile": f"stream-rtn-{args.bits}bit",
        "algorithm": {"family": "MLX affine round-to-nearest", "tool": "scripts/build_stream_quant.py",
                      "source_requantized": source is not None},
        "bits": args.bits, "group_size": args.group_size, "mode": "affine", "quantize_adaln": True,
        "adaln_bits": args.adaln_bits, "quantized_layers": {str(k): v for k, v in counts.items() if k != "kept"},
        "kept_layers": counts.get("kept", 0), "bf16_layers": [],
        "source": {"dir": src.name, "index_sha256": hashlib.sha256((src / "model.safetensors.index.json").read_bytes()).hexdigest()},
    }, indent=2) + "\n")
    tmp.rename(out)
    print(f"wrote {out}: {total / 1e9:.1f} GB, layers {counts}, {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
