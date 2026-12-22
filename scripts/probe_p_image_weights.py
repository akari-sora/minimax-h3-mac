"""Probe how P-Image-OSS relates to MiniMax-H3 FL2VA, from a few tensors fetched by HTTP range.

Answers three questions without downloading whole checkpoints (CPU / numpy only, no GPU):

1. Is the full P-Image-OSS transformer FL2VA plus the published LoRA (merged)?
   delta = P - F is compared with (alpha / rank) * B @ A for a few projections.
2. Are the parameters the LoRA does not touch (norms, condition_proj, final layer) unchanged?
3. What ComfyUI's ``int8_convrot`` holds: per-row int8 of ``W @ H.T`` with H comfy-kitchen's regular
   Hadamard (Kronecker powers of a 4x4 regular Hadamard, normalized) in groups of 256 along K. The int8
   file is dequantized, un-rotated with that H and compared with the bf16 weight (int8 noise, about 1 %,
   means the layout is understood). Our W8A8 store uses the Sylvester Hadamard instead, so these files
   cannot be loaded into it without requantizing.

Measured 2026-12-20 (blocks 10 and 40): non-projection tensors bit-identical to FL2VA; projection
deltas move 20-29 % of elements by 1-2 bf16 ulps, always in the sign of the LoRA's B @ A, and 83-87 %
equal round(F + B @ A): the merged transformer is FL2VA + LoRA up to bf16 rounding.

Usage: python scripts/probe_p_image_weights.py [--lora PATH] [--layers 10]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx import license_gate  # noqa: E402  (standard library only)

P_REPO = "https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/resolve/main/"
P_BF16 = P_REPO + "diffusion_models/p-image-oss_bf16.safetensors"
P_INT8 = P_REPO + "diffusion_models/p-image-oss_int8_convrot.safetensors"
P_LORA = P_REPO + "loras/p-image-oss_lora_bf16.safetensors"
F_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
F_REPO = f"https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/{F_REV}/FL2VA/transformer/"

_headers: dict[str, tuple[dict, int]] = {}


def _get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "probe/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def header(url: str) -> tuple[dict, int]:
    if url not in _headers:
        n = struct.unpack("<Q", _get(url, 0, 7))[0]
        _headers[url] = (json.loads(_get(url, 8, 8 + n - 1)), 8 + n)
    return _headers[url]


def to_f32(raw: bytes, dtype: str, shape) -> np.ndarray:
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "I8":
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32).reshape(shape)
    raise ValueError(dtype)


def tensor(url: str, key: str) -> np.ndarray:
    h, base = header(url)
    meta = h[key]
    a, b = meta["data_offsets"]
    return to_f32(_get(url, base + a, base + b - 1), meta["dtype"], meta["shape"])


def fl2va_url(key: str) -> str:
    idx = json.loads(urllib.request.urlopen(F_REPO + "model.safetensors.index.json", timeout=120).read())
    return F_REPO + idx["weight_map"][key]


def local_tensor(path: str, key: str) -> np.ndarray:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        meta = h[key]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        return to_f32(f.read(b - a), meta["dtype"], meta["shape"])


def regular_hadamard(n: int) -> np.ndarray:
    """comfy-kitchen's ConvRot matrix: Kronecker powers of the 4x4 regular Hadamard, normalized (n a power of 4)."""
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float64)
    h = h4
    while h.shape[0] < n:
        h = np.kron(h, h4)
    return h / np.sqrt(n)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=None, help="local LoRA file (default: range-fetch from Hugging Face)")
    ap.add_argument("--layers", default="10", help="comma-separated block indices")
    license_gate.add_argument(ap)
    args = ap.parse_args()
    license_gate.gate(args, "fetching FL2VA and P-Image-OSS tensors", args.lora)

    def lora(key):
        return local_tensor(args.lora, key) if args.lora else tensor(P_LORA, key)

    out = {}
    blocks = [int(x) for x in args.layers.split(",")]
    for i in blocks:
        for proj in ("mlp.fc2", "attn.out_proj", "attn.qkv_proj"):
            key = f"blocks.{i}.{proj}.weight"
            p = tensor(P_BF16, key)
            f = tensor(fl2va_url(key), key)
            if proj == "attn.qkv_proj":  # raw checkpoint: per-head (q, k, v); ComfyUI files: [q_all; k_all; v_all]
                f = f.reshape(56, 3, 128, f.shape[1]).transpose(1, 0, 2, 3).reshape(-1, f.shape[1])
            a = lora(f"diffusion_model.blocks.{i}.{proj}.lora_A.weight")
            b = lora(f"diffusion_model.blocks.{i}.{proj}.lora_B.weight")
            alpha = float(lora(f"diffusion_model.blocks.{i}.{proj}.alpha").reshape(()))
            rank = a.shape[0]
            delta = p - f
            ldelta = (alpha / rank) * (b @ a)
            ldelta_noscale = b @ a
            # bf16 rounding of the merged weight bounds how close a merge can be
            merged_bf16 = to_f32(((f + ldelta).astype(np.float32).view(np.uint32) + 0x8000 >> 16).astype(np.uint16)
                                 .tobytes(), "BF16", f.shape)
            out[key] = {
                "rank": rank, "alpha": alpha,
                "|delta|/|F|": rel(p, f),
                "delta_vs_lora(alpha/r)": rel(ldelta, delta),
                "delta_vs_lora(no scale)": rel(ldelta_noscale, delta),
                "P_vs_bf16(F+lora)": rel(merged_bf16, p),
                "cos(delta, lora)": float((delta * ldelta).sum() / (np.linalg.norm(delta) * np.linalg.norm(ldelta) + 1e-30)),
            }
            print(key, json.dumps(out[key]), flush=True)
        # Comfy int8_convrot: W_rot = W @ H.T, so W = W_rot @ H (H orthonormal and symmetric)
        key = f"blocks.{i}.mlp.fc2.weight"
        q = tensor(P_INT8, key)
        s_ = tensor(P_INT8, f"blocks.{i}.mlp.fc2.weight_scale")
        p = tensor(P_BF16, key)
        n, k = q.shape
        h = regular_hadamard(256).astype(np.float32)
        unrot = ((q * s_.reshape(n, 1)).reshape(n, k // 256, 256) @ h).reshape(n, k)
        out[key + " int8"] = {"unrotated_vs_bf16": rel(unrot, p)}
        print(key + " int8", json.dumps(out[key + " int8"]), flush=True)

    for key in ("condition_proj.weight", "final_layer.video_out.weight", f"blocks.{blocks[0]}.norm1.weight",
                f"blocks.{blocks[0]}.attn.q_norm.weight", "token_refiner.final_norm.weight", "video_patch_proj.weight"):
        p = tensor(P_BF16, key)
        f = tensor(fl2va_url(key), key)
        out[key] = {"P_vs_F": rel(p, f), "max_abs": float(np.abs(p - f).max())}
        print(key, json.dumps(out[key]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
