"""Convert an affine-quantized MiniMax-H3 DiT to W8A8 projections for ``--w8a8-weights``.

    ./.venv/bin/python scripts/convert_int8_w8a8.py --transformer <dit dir> --out <w8a8 dir> [--blocks 0-3]

For every selected block, and only for its four big projections (attn.qkv_proj, attn.out_proj,
mlp.fc1, mlp.fc2): dequantize the checkpoint weight (affine g32 int8, or dense), rotate it by the
orthonormal block-Hadamard matrix along K, and quantize symmetric int8 per output channel. Each block
is written to ``block_NNN.safetensors`` (``<path>.codes`` int8 [N, K], ``<path>.scale`` float32 [N]).
Everything else in the checkpoint is untouched; the engine still loads it from the original directory.

Streams one block at a time (peak memory ~3 GB at the H3 shapes). Re-running with more ``--blocks``
adds to the same directory. ``w8a8_manifest.json`` records the sha256 of every source shard read and
of every output file, the recipe and the tool version, so the conversion can be reproduced and checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimax_h3_mlx.config import DiTConfig  # noqa: E402
from minimax_h3_mlx import license_gate  # noqa: E402
from minimax_h3_mlx.w8a8 import FORMAT, LAYERS, MANIFEST_NAME, convert_weight  # noqa: E402


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def parse_blocks(spec: str | None, count: int) -> list[int]:
    if not spec:
        return list(range(count))
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    bad = [i for i in out if not 0 <= i < count]
    if bad:
        raise SystemExit(f"--blocks out of range 0..{count - 1}: {sorted(bad)}")
    return sorted(out)


def git_version() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def made_from(src: Path) -> dict:
    """Which file a DiT made by convert_community_model.py is from, so the engine knows that this store belongs to it."""
    try:
        note = json.loads((src / "SOURCE.json").read_text())
        return {k: note[k] for k in ("title", "repo", "revision", "file", "sha256") if k in note}
    except (OSError, ValueError, TypeError):
        return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--transformer", required=True, help="DiT directory (config.json, model.safetensors.index.json, "
                    "quant_config.json, shards)")
    ap.add_argument("--out", required=True, help="output directory (created; existing blocks are replaced)")
    ap.add_argument("--blocks", default=None, help="blocks to convert, e.g. 0-3 or 0,25,49 (default: all)")
    ap.add_argument("--hadamard-block", type=int, default=256, help="rotation block along K (power of two)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and output size, write nothing")
    license_gate.add_argument(ap)
    args = ap.parse_args(argv)
    if not args.dry_run:
        license_gate.gate(args, "building the W8A8 store", args.transformer)

    src = Path(args.transformer)
    out = Path(args.out)
    config = DiTConfig.from_json(src / "config.json")
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    quant_path = src / "quant_config.json"
    quant = json.loads(quant_path.read_text()) if quant_path.is_file() else None
    num_layers = int(config.num_layers)
    blocks = parse_blocks(args.blocks, num_layers)

    # plan: which shards each block needs and the output size
    plan = {}
    for index in blocks:
        layers = {}
        for path in LAYERS:
            key = f"blocks.{index}.{path}.weight"
            if key not in weight_map:
                raise SystemExit(f"{key} not in the checkpoint index")
            layers[path] = {k: weight_map[f"blocks.{index}.{path}.{k}"]
                            for k in ("weight", "scales", "biases") if f"blocks.{index}.{path}.{k}" in weight_map}
        plan[index] = layers
    hidden, ffn, inner = int(config.hidden_size), int(config.ffn_hidden_size), int(config.inner_dim)
    per_block = hidden * 3 * inner + inner * hidden + hidden * 2 * ffn + ffn * hidden
    per_block += 4 * (3 * inner + hidden + 2 * ffn + hidden)
    total_bytes = per_block * len(blocks)
    print(f"converting {len(blocks)} block(s) of {num_layers} from {src} -> {out}; "
          f"output ~{total_bytes / 1e9:.2f} GB ({per_block / 1e6:.0f} MB per block)", flush=True)
    if args.dry_run:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if manifest and manifest.get("format") != FORMAT:
        raise SystemExit(f"{manifest_path} has format {manifest.get('format')!r}, expected {FORMAT!r}")
    manifest.update({
        "format": FORMAT,
        "recipe": {"rotation": "block-diagonal orthonormal Hadamard along K", "max_hadamard_block": args.hadamard_block,
                   "weights": "symmetric int8 per output channel, scale = absmax / 127",
                   "activations": "symmetric int8 per token after the same rotation (at run time)"},
        "source": {**made_from(src), "config_sha256": sha256_file(src / "config.json"),
                   "quant_config": quant, "num_layers": num_layers},
        "tool": {"script": "scripts/convert_int8_w8a8.py", "git": git_version(), "mlx": mx.__version__},
    })
    shard_hashes = manifest.setdefault("source_shards", {})
    manifest.setdefault("blocks", {})

    gs = int(quant["group_size"]) if quant else 32
    bits = int(quant["bits"]) if quant else 8
    mode = str(quant.get("mode", "affine")) if quant else "affine"
    t_all = time.perf_counter()
    for index in blocks:
        t0 = time.perf_counter()
        layers = plan[index]
        shards = sorted({s for layer in layers.values() for s in layer.values()})
        for shard in shards:
            st = (src / shard).stat()
            cached = shard_hashes.get(shard)
            if not cached or cached.get("bytes") != st.st_size or cached.get("mtime") != int(st.st_mtime):
                shard_hashes[shard] = {"sha256": sha256_file(src / shard), "bytes": st.st_size,
                                       "mtime": int(st.st_mtime)}
        loaded = {shard: mx.load(str(src / shard)) for shard in shards}
        tensors = {}
        layer_meta = {}
        for path, parts in layers.items():
            get = lambda k: loaded[parts[k]][f"blocks.{index}.{path}.{k}"] if k in parts else None  # noqa: E731
            codes, scale, hb = convert_weight(get("weight"), get("scales"), get("biases"), group_size=gs, bits=bits,
                                              mode=mode, max_hb=args.hadamard_block)
            mx.eval(codes, scale)
            tensors[f"{path}.codes"] = codes
            tensors[f"{path}.scale"] = scale
            layer_meta[path] = {"hb": int(hb), "shape": [int(v) for v in codes.shape],
                                "source_quantized": "scales" in parts}
        name = f"block_{index:03d}.safetensors"
        mx.save_safetensors(str(out / name), tensors)
        del tensors, loaded
        mx.clear_cache()
        manifest["blocks"][str(index)] = {
            "file": name, "sha256": sha256_file(out / name), "bytes": (out / name).stat().st_size,
            "source_shards": shards, "layers": layer_meta,
        }
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        print(f"block {index}: {time.perf_counter() - t0:.1f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)
    print(f"done: {len(blocks)} block(s) in {time.perf_counter() - t_all:.1f} s; manifest {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
