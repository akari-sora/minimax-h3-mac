#!/usr/bin/env python3
"""Fit ``--draft-upsample learned``: from a clip's latents on a small canvas to its latents on the full one.

Each clip is encoded twice, shrunk (Lanczos) to the full canvas and to the draft canvas. To both, because the model draws every
canvas as sharp as footage that was shrunk to it. Pairs of a clip at its own size and the same clip shrunk teach something else: that
a sharp small picture belongs to a soft large one, and the clips made with such a table are soft.

Every cell of the full latent is then a linear function of all channels of the cells around it on the small canvas, one matrix per
place where its centre can fall (:func:`minimax_h3_mlx.latent_resize.places`), by least squares. Clips whose name matches
``--hold-out`` are not fitted; the RMS error on them, relative to the latent's RMS, is printed next to the ordinary kernels'.
Takes the video encoder and ffmpeg.

    python -I scripts/fit_latent_enlarge.py models/MiniMax-H3/FL2VA/video_vae minimax_h3_mlx/latent_enlarge.npz.b64 \\
        --table 2:3=864x480:576x320,576x288:384x192 1:2=640x352:320x176,512x256:256x128 \\
        --hold-out '^(street|tv)' -- clips/*.mp4

A clip serves a canvas, lying or upright, when it is ``--shrink`` times as large or more. It gives a pair for every such canvas.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import math
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np
from PIL import Image

from minimax_h3_mlx.fast_encoder import set_fast_encoder
from minimax_h3_mlx.latent_resize import LEARNED_REACH, places, resize_weights
from minimax_h3_mlx.load import load_video_vae
from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD
from minimax_h3_mlx.video_vae import decode_buffer_cache


def inputs(small: np.ndarray, rows: np.ndarray, columns: np.ndarray, cells: int) -> np.ndarray:
    """``(frames x rows x columns, K*K*C + 1)``: the cells around the given ones, in the engine's order."""
    around = np.arange(cells) - cells // 2
    near = [small[:, :, np.clip(rows + i, 0, small.shape[2] - 1)][:, :, :, np.clip(columns + j, 0, small.shape[3] - 1)]
            for i in around for j in around]
    x = np.stack(near).reshape(cells * cells * len(small), -1).T
    return np.concatenate([x, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)


def alike(axis):
    """The cells of an axis (:func:`places`) that take the same shares of the same places."""
    kinds = np.stack([v for _, place, share in axis for v in (np.where(share > 0, place, -1), share.round(6))], axis=1)
    _, which = np.unique(kinds, axis=0, return_inverse=True)
    return [np.flatnonzero(which.ravel() == n) for n in range(which.max() + 1)]


def groups(ratio: str, full_size, small: np.ndarray, cells: int):
    """The cells of the full canvas in groups that are made alike: rows, columns, and ``(matrix, share, inputs)`` of each part."""
    down, across = (places(ratio, a, b) for a, b in zip(small.shape[2:], full_size))
    for lines in alike(down):
        for columns in alike(across):
            yield lines, columns, [
                ((int(a[lines[0]]), int(b[columns[0]])), float(s[lines[0]] * t[columns[0]]),
                 inputs(small, rows[lines], beside[columns], cells))
                for rows, a, s in down for beside, b, t in across if s[lines[0]] * t[columns[0]]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video_vae", help="the released video_vae/ directory")
    parser.add_argument("out", help="the tables to write (an .npz in base64: releases of this engine are text patches)")
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--table", nargs="+", default=["2:3=864x480:576x320"], metavar="RATIO=WxH:WxH,...",
                        help="a table to fit, with its full and draft canvases")
    parser.add_argument("--hold-out", default="^$", metavar="REGEX", help="names of the clips to measure on")
    parser.add_argument("--shrink", type=float, default=1.4, help="how many times larger than the full canvas a clip has to be")
    parser.add_argument("--cells", type=int, default=3, help="cells of the small canvas around each cell, per side (odd)")
    parser.add_argument("--frames", type=int, default=22, help="frames of each clip (17n + 5)")
    parser.add_argument("--ridge", type=float, default=30.0)
    parser.add_argument("--cache", type=Path, default=None, metavar="DIR", help="keep the encoded clips here and read them again")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args(argv)
    if args.cells % 2 == 0:
        parser.error("--cells must be odd")
    canvases = {}
    for token in args.table:
        name, sizes = token.split("=")
        a, b = map(int, name.split(":"))
        canvases[name] = [tuple(tuple(int(v) for v in size.split("x")) for size in one.split(":")) for one in sizes.split(",")]
        for full_size, draft_size in canvases[name]:
            if any(abs(s * b / a / f - 1) > LEARNED_REACH for s, f in zip(draft_size, full_size)):
                parser.error(f"{draft_size[0]}x{draft_size[1]} is not {a}/{b} of {full_size[0]}x{full_size[1]}")

    set_fast_encoder(True)
    vae = load_video_vae(args.video_vae, encoder_only=True)
    cfg = vae.config
    latent_mean, latent_std = (np.array(v, np.float32).reshape(-1, 1, 1, 1) for v in (cfg.latents_mean, cfg.latents_std))

    def encode(frames: np.ndarray) -> np.ndarray:
        x = (frames.astype(np.float32) / 255.0 - np.array(PIXEL_MEAN, np.float32)) / np.array(PIXEL_STD, np.float32)
        with decode_buffer_cache(8192):
            z = vae.encode(mx.array(x)[None].transpose(0, 4, 1, 2, 3))[0, : cfg.latent_channels].astype(mx.float32)
            mx.eval(z)
        return (np.array(z) - latent_mean) / latent_std  # the normalised space the DiT denoises in

    def head(clip: str) -> tuple[int, int, float]:
        said = subprocess.run([args.ffmpeg, "-hide_banner", "-i", clip], capture_output=True, text=True).stderr
        size, length = re.search(r"Video: [^\n]*?(\d{2,5})x(\d{2,5})", said), re.search(r"Duration: (\d+):(\d+):([\d.]+)", said)
        if not size or not length:
            raise SystemExit(f"not a clip: {clip}")
        return int(size[1]), int(size[2]), int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3])

    def pair(clip: str, begin: float, scale: float, full_size: tuple[int, int], draft_size: tuple[int, int]):
        wide, high = (2 * int(side * scale / 2) for side in full_size)
        source = f"{Path(clip).resolve()} {Path(clip).stat().st_size} {args.frames} {wide}x{high}"
        kept = args.cache and args.cache / "{}__{}x{}__{}x{}__{}.npz".format(
            Path(clip).stem, *full_size, *draft_size, hashlib.sha256(source.encode()).hexdigest()[:12])
        if kept and kept.is_file():
            data = np.load(kept)
            return data["full"], data["small"]
        raw = subprocess.run([args.ffmpeg, "-v", "error", "-ss", f"{begin:.2f}", "-i", clip, "-vf", f"crop={wide}:{high}",
                              "-frames:v", str(args.frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        if raw.returncode:
            raise SystemExit(f"{clip}: {raw.stderr.decode(errors='replace').strip()[:400]}")
        frames = np.frombuffer(raw.stdout, np.uint8).reshape(-1, high, wide, 3)
        if len(frames) < args.frames:
            return None
        full, small = (encode(np.stack([np.asarray(Image.fromarray(f).resize(size, Image.LANCZOS)) for f in frames]))
                       for size in (full_size, draft_size))
        if kept:
            args.cache.mkdir(parents=True, exist_ok=True)
            part = kept.with_name(f".{kept.name}")
            np.savez(part, full=full, small=small)
            part.rename(kept)  # whole or not at all
        return full, small

    unknowns = args.cells**2 * cfg.latent_channels + 1
    sums = {}
    for name in canvases:
        n = int(name.split(":")[1])
        sums[name] = np.zeros((n, n, unknowns, n, n, unknowns)), np.zeros((n, n, unknowns, cfg.latent_channels))
    held: dict[str, list] = {name: [] for name in canvases}
    fitted = 0
    started = time.perf_counter()
    for n, clip in enumerate(args.clips, 1):
        name = Path(clip).stem
        width, height, seconds = head(clip)
        begin = random.Random(name).uniform(0, max(0.0, seconds - args.frames / 24 - 0.3))
        for ratio_name, sizes in canvases.items():
            for full_size, draft_size in sizes:
                if (width > height) != (full_size[0] > full_size[1]):
                    full_size, draft_size = full_size[::-1], draft_size[::-1]
                scale = min(width / full_size[0], height / full_size[1])
                both = pair(clip, begin, scale, full_size, draft_size) if scale >= args.shrink else None
                if both is None:
                    continue
                if re.search(args.hold_out, name):
                    held[ratio_name].append(both)
                    continue
                fitted += 1
                full, small = both
                xx, xy = sums[ratio_name]
                for lines, columns, parts in groups(ratio_name, full.shape[2:], small, args.cells):
                    y = full[:, :, lines][:, :, :, columns].reshape(len(full), -1).T
                    for a, share, x in parts:
                        xy[a] += share * (x.T @ y)
                        for b, other, beside in parts:
                            xx[a + (slice(None),) + b] += share * other * (x.T @ beside)
        if n % 20 == 0:
            print(f"{n} of {len(args.clips)} clips, {time.perf_counter() - started:.0f} s", flush=True)

    tables = {}
    for name, (xx, xy) in sums.items():
        n, size = len(xy), len(xy) ** 2 * unknowns
        for a in np.ndindex(n, n):
            if xx[a + (-1,) + a + (-1,)] < 10 * unknowns:
                raise SystemExit(f"{name}: hardly any cell at place {a}: more canvases or clips")
        fit = np.linalg.solve(xx.reshape(size, size) + args.ridge * np.eye(size), xy.reshape(size, -1)).reshape(xy.shape)
        tables[name] = fit.astype(np.float16)
        errors: dict[tuple, dict[str, list]] = {}
        for full, small in held[name]:
            ways = {kernel: np.einsum("ai,cfij,bj->cfab", resize_weights(small.shape[2], full.shape[2], kernel), small,
                                      resize_weights(small.shape[3], full.shape[3], kernel)) for kernel in ("bilinear", "dct")}
            learned = ways["learned"] = np.empty_like(full)
            for lines, columns, parts in groups(name, full.shape[2:], small, args.cells):
                y = sum(share * (x @ tables[name][a].astype(np.float64)) for a, share, x in parts)
                learned[np.ix_(range(full.shape[0]), range(full.shape[1]), lines, columns)] = y.T.reshape(
                    *full.shape[:2], len(lines), len(columns))
            for way, up in ways.items():
                errors.setdefault(tuple(sorted(full.shape[2:])), {}).setdefault(way, []).append(
                    math.sqrt(float(((up - full) ** 2).sum() / (full**2).sum())))
        for size, by in sorted(errors.items()):
            print(f"{name}, {size[1]}x{size[0]} latents, {len(by['learned'])} clips held out, relative RMS error "
                  + ", ".join(f"{way} {np.mean(e):.3f}" for way, e in sorted(by.items())), flush=True)
    npz = io.BytesIO()
    np.savez(npz, **tables)
    Path(args.out).write_bytes(base64.encodebytes(npz.getvalue()))
    print(f"{fitted} fits, {', '.join(f'{k} {v.shape}' for k, v in tables.items())} -> {args.out}, "
          f"{time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
