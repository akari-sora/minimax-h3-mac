#!/usr/bin/env python3
"""How far a draft-canvas latent, upsampled, is from the full-canvas latent of the same clip.

Draft-then-refine (``--draft-resolution``) moves the draft's clean estimate to the full canvas in
latent space and re-noises it. This check takes the first frames of a full-canvas clip, encodes
them at the full canvas and at each draft canvas (lanczos-downscaled pixels), upsamples the draft
latents with every kernel, and reports the RMS error against the full-canvas latent relative to its
RMS: the part of x0 the refine forward has to treat as noise. With ``--decode`` it also decodes
the upsampled latents directly, without any refine, next to the pixel path that decodes on the
draft canvas and upscales the frames (sharpness = Laplacian variance of luma, PSNR vs the
full-latent decode). Needs the released ``video_vae/`` directory and ffmpeg.

    python -I scripts/check_latent_upsample.py clip.mp4 models/MiniMax-H3/FL2VA/video_vae --decode
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np
from PIL import Image

from minimax_h3_mlx.latent_resize import KERNELS, resize_video_latents
from minimax_h3_mlx.load import load_video_vae
from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD


def sharpness(frames: np.ndarray) -> float:
    y = frames.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    lap = -4 * y[:, 1:-1, 1:-1] + y[:, :-2, 1:-1] + y[:, 2:, 1:-1] + y[:, 1:-1, :-2] + y[:, 1:-1, 2:]
    return float(lap.var(axis=(1, 2)).mean())


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 10 * np.log10(255.0**2 / mse)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", help="a clip on the full canvas, e.g. a normal run's output")
    parser.add_argument("video_vae", help="the released video_vae/ directory")
    parser.add_argument("--frames", type=int, default=22, help="leading frames to use (17n + 5)")
    parser.add_argument("--drafts", nargs="+", default=["608x352", "576x320", "640x352"], metavar="WxH")
    parser.add_argument("--decode", action="store_true", help="also decode the upsampled latents (slower)")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()

    first = subprocess.run([args.ffmpeg, "-v", "error", "-i", args.clip, "-frames:v", "1", "-f", "image2pipe",
                            "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    width, height = Image.open(BytesIO(first)).size
    raw = subprocess.run([args.ffmpeg, "-v", "error", "-i", args.clip, "-frames:v", str(args.frames), "-f",
                          "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)

    vae = load_video_vae(args.video_vae, dtype=mx.bfloat16)
    cfg = vae.config
    ratio = cfg.spatial_compression_ratio
    lat_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
    lat_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
    pix_mean, pix_std = np.array(PIXEL_MEAN, np.float32), np.array(PIXEL_STD, np.float32)

    def encode(pixels: np.ndarray) -> mx.array:
        x = mx.array((pixels.astype(np.float32) / 255.0 - pix_mean) / pix_std)[None].transpose(0, 4, 1, 2, 3)
        mean = vae.encode(x.astype(mx.bfloat16))[:, : cfg.latent_channels].astype(mx.float32)
        z = (mean - lat_mean) / lat_std  # the normalised space the DiT denoises in
        mx.eval(z)
        return z

    def decode(z: mx.array) -> np.ndarray:
        out = np.array(vae.decode((z * lat_std + lat_mean).astype(mx.bfloat16)).astype(mx.float32))
        out = out[0].transpose(1, 2, 3, 0) * pix_std + pix_mean
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)

    started = time.perf_counter()
    full = encode(frames)
    full_np = np.array(full)
    spread = float(np.sqrt(((full_np - full_np.mean()) ** 2).mean()))
    print(f"{width}x{height}, {frames.shape[0]} frames -> latent {tuple(full.shape)}, rms {spread:.3f}")
    reference = decode(full) if args.decode else None
    for token in args.drafts:
        draft_w, draft_h = (int(v) for v in token.lower().split("x"))
        small = np.stack([np.asarray(Image.fromarray(f).resize((draft_w, draft_h), Image.LANCZOS)) for f in frames])
        draft = encode(small)
        for kernel in KERNELS:
            try:
                up = resize_video_latents(draft, height // ratio, width // ratio, kernel)
            except ValueError as why:  # the learned one has no table for this change of size
                print(f"{token} {kernel:9s} {why}", flush=True)
                continue
            err = float(np.sqrt(((np.array(up) - full_np) ** 2).mean())) / spread
            line = f"{token} {kernel:9s} latent rel-rms error {err:.3f}"
            if args.decode:
                decoded = decode(up)
                line += f"  decoded directly: sharpness x{sharpness(decoded) / sharpness(reference):.2f}, " \
                        f"psnr {psnr(decoded, reference):.1f} dB"
            print(line, flush=True)
        if args.decode:
            pixel = np.stack([np.asarray(Image.fromarray(f).resize((width, height), Image.LANCZOS))
                              for f in decode(draft)])
            print(f"{token} pixel path (decode on the draft canvas, lanczos up): sharpness "
                  f"x{sharpness(pixel) / sharpness(reference):.2f}, psnr {psnr(pixel, reference):.1f} dB", flush=True)
    print(f"done in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
