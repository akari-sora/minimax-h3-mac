#!/usr/bin/env python3
"""Edit-picture VAE encode, float32 vs bfloat16 encoder: seconds (median) and how far the latent moves.

    python scripts/bench_picture_encode.py --checkpoint <MiniMax-H3/FL2VA> --image picture.png [--size 2048] [--repeat 3]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.image_pipeline import PIXEL_MEAN, PIXEL_STD, size_within_area  # noqa: E402
from minimax_h3_mlx.load import load_video_vae  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", type=int, default=2048, help="canvas side; the picture is scaled to its area")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    img = Image.open(args.image).convert("RGB")
    img = img.resize(size_within_area(*img.size, args.size * args.size), Image.Resampling.LANCZOS)
    pixels = (np.asarray(img, np.float32) / 255.0 - np.array(PIXEL_MEAN, np.float32)) / np.array(PIXEL_STD, np.float32)
    out = {}
    for name, dtype in (("float32", None), ("bfloat16", mx.bfloat16)):
        vae = load_video_vae(Path(args.checkpoint) / "video_vae", encoder_only=True, dtype=dtype)
        x = mx.array(pixels)[None, None]
        if dtype is not None:
            x = x.astype(dtype)
        times = []
        for _ in range(args.repeat + 1):
            t0 = time.perf_counter()
            m = vae._encode_clip(x).astype(mx.float32)
            mx.eval(m)
            times.append(time.perf_counter() - t0)
        out[name] = (statistics.median(times[1:]), np.array(m))
        del vae
        mx.clear_cache()
    a, b = out["float32"][1], out["bfloat16"][1]
    c = a.shape[-1] // 2
    rel = float(np.linalg.norm(b[..., :c] - a[..., :c]) / np.linalg.norm(a[..., :c]))
    print(f"{img.size[0]}x{img.size[1]}: float32 {out['float32'][0]:.2f} s, bfloat16 {out['bfloat16'][0]:.2f} s, "
          f"latent mean rel {rel:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
