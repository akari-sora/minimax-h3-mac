#!/usr/bin/env python3
"""Build a W8A8 projection store for P-Image-OSS from its bf16 diffusers transformer (LoRA already merged).

    python scripts/build_p_image_w8a8.py --source <P-Image-OSS>/transformer --out <dir> [--check <INT8 DiT dir>]
    python scripts/build_p_image_w8a8.py --source-url https://huggingface.co/PrunaAI/P-Image-OSS/resolve/<rev>/transformer \
        --out <dir>

P-Image-OSS is MiniMax-H3 FL2VA with a LoRA merged into the attention / FFN projections of the 50 blocks and the 2
text-refiner blocks; every other tensor equals FL2VA's. The default image path runs FL2VA's W8A8 store plus that LoRA
at run time. This store instead quantizes the merged bf16 projections once (block-diagonal Hadamard along K, int8 per
output channel: the same recipe as scripts/convert_int8_w8a8.py), so a run needs no LoRA and the projections carry a
single quantization instead of the INT8 checkpoint's plus the store's.

Layout: ``block_NNN.safetensors`` as the stock store (``<path>.codes`` / ``<path>.scale``), plus
``refiner_N.safetensors`` for the two refiner blocks, which the image pipeline attaches to the text refiner.
diffusers names map onto the raw checkpoint: ``to_q``/``to_k``/``to_v`` -> ``attn.qkv_proj`` (per-head interleaved
rows), ``to_out.0`` -> ``attn.out_proj``, ``ff.net.0.proj`` (``[value; gate]``) -> ``mlp.fc1`` (``[gate; value]``),
``ff.net.2`` -> ``mlp.fc2``. With ``--check`` every projection is compared with the INT8 FL2VA checkpoint
(dequantized): a layout mistake shows as a relative difference near 1.4, the real difference is about 1 %.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.w8a8 import (  # noqa: E402
    FORMAT, LAYERS, MANIFEST_NAME, convert_weight, hadamard_block, rotate_weight)
from minimax_h3_mlx import license_gate  # noqa: E402

HEADS, HEAD_DIM = 56, 128


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalSource:
    def __init__(self, root: Path):
        self.root = root
        self.index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        self._open: dict[str, dict] = {}

    def get(self, key: str) -> mx.array:
        shard = self.index[key]
        if shard not in self._open:
            self._open = {shard: mx.load(str(self.root / shard))}  # one shard mapped at a time
        return self._open[shard][key]

    def describe(self) -> dict:
        return {"kind": "local", "path": str(self.root),
                "index_sha256": sha256_file(self.root / "diffusion_pytorch_model.safetensors.index.json")}


class HTTPSource:
    """Tensors read by HTTP range from a pinned safetensors shard set (no local copy)."""

    def __init__(self, base: str):
        self.base = base.rstrip("/") + "/"
        raw = self._read(self.base + "diffusion_pytorch_model.safetensors.index.json")
        self.index_sha256 = hashlib.sha256(raw).hexdigest()
        self.index = json.loads(raw)["weight_map"]
        self._headers: dict[str, tuple[dict, int]] = {}

    @staticmethod
    def _read(url: str, start: int | None = None, end: int | None = None) -> bytes:
        headers = {"User-Agent": "w8a8-builder/1.0"}
        if start is not None:
            headers["Range"] = f"bytes={start}-{end}"
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as r:
                    data = r.read()
                if start is not None and len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} of {end - start + 1}")
                return data
            except Exception as exc:  # network hiccup: back off and retry the same range
                if attempt == 5:
                    raise
                print(f"  retry {attempt + 1} after {type(exc).__name__}: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def _header(self, shard: str):
        if shard not in self._headers:
            url = self.base + shard
            n = struct.unpack("<Q", self._read(url, 0, 7))[0]
            self._headers[shard] = (json.loads(self._read(url, 8, 8 + n - 1)), 8 + n)
        return self._headers[shard]

    def get(self, key: str) -> mx.array:
        shard = self.index[key]
        header, base = self._header(shard)
        meta = header[key]
        a, b = meta["data_offsets"]
        raw = self._read(self.base + shard, base + a, base + b - 1)
        if meta["dtype"] != "BF16":
            raise TypeError(f"{key}: expected BF16, got {meta['dtype']}")
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return mx.array(u.view(np.float32).reshape(meta["shape"])).astype(mx.bfloat16)

    def describe(self) -> dict:
        return {"kind": "http", "url": self.base, "index_sha256": self.index_sha256}


def raw_projections(src, prefix: str) -> dict[str, mx.array]:
    """diffusers block ``prefix`` -> the four raw-checkpoint projections (bf16)."""
    q, k, v = (src.get(f"{prefix}.attn.to_{n}.weight") for n in "qkv")
    kdim = q.shape[1]
    qkv = mx.stack([t.reshape(HEADS, HEAD_DIM, kdim) for t in (q, k, v)], axis=1).reshape(3 * HEADS * HEAD_DIM, kdim)
    value, gate = mx.split(src.get(f"{prefix}.ff.net.0.proj.weight"), 2, axis=0)
    return {"attn.qkv_proj": qkv, "attn.out_proj": src.get(f"{prefix}.attn.to_out.0.weight"),
            "mlp.fc1": mx.concatenate([gate, value], axis=0), "mlp.fc2": src.get(f"{prefix}.ff.net.2.weight")}


def int8_reference(check_dir: Path | None):
    if check_dir is None:
        return None
    wm = json.loads((check_dir / "model.safetensors.index.json").read_text())["weight_map"]
    quant = json.loads((check_dir / "quant_config.json").read_text())

    def tensor(name: str) -> mx.array | None:
        # a quantized weight's scales/biases can sit in another shard than the weight itself
        return mx.load(str(check_dir / wm[name]))[name] if name in wm else None

    def get(prefix: str, path: str) -> mx.array:
        key = f"{prefix}.{path}"
        w, scales = tensor(f"{key}.weight"), tensor(f"{key}.scales")
        if scales is not None:
            w = mx.dequantize(w, scales, tensor(f"{key}.biases"),
                              group_size=int(quant["group_size"]), bits=int(quant["bits"]))
        return w.astype(mx.float32)
    return get


def git_version() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", help="local diffusers transformer directory")
    g.add_argument("--source-url", help="base URL of a pinned diffusers transformer directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=None, help="INT8 FL2VA DiT directory: compare every projection")
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--refiners", type=int, default=2)
    ap.add_argument("--weight-bits", type=int, choices=(4, 8), default=8,
                    help="4: codes limited to [-7, 7] (per output channel, after the same rotation) but stored in the "
                         "int8 format, so the existing W8A8 kernel runs a W4A8 store's numbers unchanged (quality "
                         "study for a packed 4-bit store)")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="gpu",
                    help="cpu: exact float32 rotation, so the blocks hash the same on every Mac (gpu matmul is not)")
    ap.add_argument("--max-jobs", type=int, default=0,
                    help="stop after converting this many blocks (0 = all); rerun to continue, so a shared GPU "
                         "can be released between short windows. Exit code 3 means work is left.")
    license_gate.add_argument(ap)
    args = ap.parse_args()
    license_gate.gate(args, "building the merged P-Image-OSS W8A8 store", args.source)  # --check builds too
    if args.device == "cpu":
        mx.set_default_device(mx.cpu)

    src = LocalSource(Path(args.source)) if args.source else HTTPSource(args.source_url)
    ref = int8_reference(Path(args.check) if args.check else None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    described = src.describe()
    if manifest.get("blocks") or manifest.get("refiner"):
        # resuming: every block of one store must come from the same weights and the same rotation device
        before = (manifest.get("source", {}).get("index_sha256"), manifest.get("tool", {}).get("device"))
        if manifest.get("weight_bits", 8) != args.weight_bits:
            raise SystemExit(f"{manifest_path} holds {manifest.get('weight_bits', 8)}-bit codes; use a new --out")
        if before != (described["index_sha256"], args.device):
            raise SystemExit(f"{manifest_path} was started from index {str(before[0])[:12]} on {before[1]}; this run "
                             f"is index {described['index_sha256'][:12]} on {args.device}. Use the same --device and "
                             "source, or a new --out.")
    manifest.update({
        "format": FORMAT,
        "recipe": {"rotation": "block-diagonal orthonormal Hadamard along K", "max_hadamard_block": 256,
                   "weights": "symmetric int8 per output channel, scale = absmax / 127",
                   "activations": "symmetric int8 per token after the same rotation (at run time)"},
        "source": {"model": "P-Image-OSS (MiniMax-H3 FL2VA with its LoRA merged)", **described},
        "merged_lora": True,
        "tool": {"script": "scripts/build_p_image_w8a8.py", "git": git_version(), "mlx": mx.__version__,
                 "device": args.device},
        "weight_bits": args.weight_bits,
    })
    manifest.setdefault("blocks", {})
    manifest.setdefault("refiner", {})
    jobs = [("block", i, f"transformer_blocks.{i}", f"blocks.{i}", f"block_{i:03d}.safetensors")
            for i in range(args.blocks)]
    jobs += [("refiner", i, f"token_refiner.refiner_blocks.{i}", f"token_refiner.blocks.{i}", f"refiner_{i}.safetensors")
             for i in range(args.refiners)]
    t_all = time.perf_counter()
    done_now = 0
    for family, index, src_prefix, raw_prefix, name in jobs:
        section = manifest["blocks" if family == "block" else "refiner"]
        entry = section.get(str(index))
        if entry and (out / name).is_file() and (out / name).stat().st_size == entry["bytes"]:
            continue  # resumable
        if args.max_jobs and done_now >= args.max_jobs:
            print(f"paused after {done_now} blocks in {time.perf_counter() - t_all:.0f} s; rerun to continue", flush=True)
            return 3
        done_now += 1
        t0 = time.perf_counter()
        proj = raw_projections(src, src_prefix)
        tensors, layers = {}, {}
        for path in LAYERS:
            w = proj[path]
            if ref is not None:
                f = ref(raw_prefix, path)
                d = float(mx.linalg.norm((w.astype(mx.float32) - f).reshape(-1)) / mx.linalg.norm(f.reshape(-1)))
                if d > 0.05:
                    raise SystemExit(f"{raw_prefix}.{path}: {d:.3f} away from FL2VA: wrong layout")
                layers_check = round(d, 5)
            else:
                layers_check = None
            if args.weight_bits == 8:
                codes, scale, hb = convert_weight(w)
            else:
                hb = hadamard_block(int(w.shape[1]))
                rotated = rotate_weight(w.astype(mx.float32), hb)
                levels = (1 << (args.weight_bits - 1)) - 1
                scale = mx.maximum(mx.max(mx.abs(rotated), axis=1), 1e-8) / levels
                codes = mx.clip(mx.round(rotated / scale[:, None]), -levels, levels).astype(mx.int8)
            mx.eval(codes, scale)
            tensors[f"{path}.codes"] = codes
            tensors[f"{path}.scale"] = scale
            layers[path] = {"hb": int(hb), "shape": [int(v) for v in codes.shape], "source_quantized": False,
                            **({"rel_vs_int8_fl2va": layers_check} if layers_check is not None else {})}
        mx.save_safetensors(str(out / name), tensors)
        section[str(index)] = {"file": name, "sha256": sha256_file(out / name), "bytes": (out / name).stat().st_size,
                               "layers": layers}
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        tmp.replace(manifest_path)  # a kill mid-write never leaves a truncated manifest
        del tensors, proj
        mx.clear_cache()
        print(f"{family} {index}: {time.perf_counter() - t0:.1f} s"
              + (f", vs INT8 FL2VA {[l.get('rel_vs_int8_fl2va') for l in layers.values()]}" if ref else ""), flush=True)
    print(f"done in {time.perf_counter() - t_all:.0f} s: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
