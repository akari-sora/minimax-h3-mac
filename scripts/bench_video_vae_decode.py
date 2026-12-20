"""Time the video VAE decode on its own and check alternatives against the stock decode.

Decodes one seeded random latent of the real shape (no DiT needed) with the released weights, once
per arm and repetition, interleaved (A B A B ...) in one process so every arm sees the same machine
state. The first ``stock`` run is the reference: every other run is compared with it on the final
uint8 frames the pipeline writes (bit-equality, PSNR) and on the raw decoder output (max abs).

Peak memory is the process's physical footprint, which also counts the buffers MLX keeps cached:
the counter is reset right before each decode, so the number is that decode's own peak.

    python -I scripts/bench_video_vae_decode.py --checkpoint models/MiniMax-H3/FL2VA \\
        --resolution 768x448 --dtype bfloat16 --route-limits --reps 3 --arms stock,cache=512

Arms: ``stock``, or ``+``-joined options: ``cache=<MB>`` (``--video-vae-cache-mb``), ``fastqk``
(``--video-vae-fast-qk-norm``) and ``light`` (the pruned decoder given by ``--decoder``, i.e.
``--video-vae-decoder``). SSIM is the mean over frames of an 11x11 Gaussian (sigma 1.5) SSIM on luma.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import minimax_h3_mlx  # noqa: E402
from minimax_h3_mlx.load import load_pruned_video_decoder, load_video_vae  # noqa: E402
from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD  # noqa: E402
from minimax_h3_mlx.video_vae import decode_buffer_cache  # noqa: E402

_LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_RUSAGE_INFO_V4 = 4
_PHYS_FOOTPRINT = 9  # uint64 index of ri_phys_footprint in rusage_info_v4
_INTERVAL_MAX_FOOTPRINT = 35  # ri_interval_max_phys_footprint


def _rusage() -> ctypes.Array:
    buf = (ctypes.c_uint64 * 64)()
    if _LIBSYSTEM.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(buf)) != 0:
        raise OSError("proc_pid_rusage failed")
    return buf


def reset_footprint_peak() -> None:
    _LIBSYSTEM.proc_reset_footprint_interval(os.getpid())


def footprint_now_gb() -> float:
    return _rusage()[_PHYS_FOOTPRINT] / 1e9


def footprint_peak_gb() -> float:
    return _rusage()[_INTERVAL_MAX_FOOTPRINT] / 1e9


def parse_arm(spec: str) -> dict:
    options = {"cache_mb": 0.0, "fast_qk_norm": False, "light": False}
    if spec == "stock":
        return options
    for part in spec.split("+"):
        if part.startswith("cache="):
            options["cache_mb"] = float(part.split("=", 1)[1])
        elif part == "fastqk":
            options["fast_qk_norm"] = True
        elif part == "light":
            options["light"] = True
        else:
            raise SystemExit(f"unknown arm option {part!r} in {spec!r}")
    return options


def to_uint8(frames: np.ndarray) -> np.ndarray:
    """The pipeline's post-processing (``MiniMaxH3Pipeline._decode_video``), one frame at a time."""
    mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1)
    std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1)
    out = np.empty(frames.shape, np.uint8)
    for f in range(frames.shape[2]):
        out[:, :, f] = (np.clip(frames[:, :, f] * std + mean, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return out


def _blur(x: np.ndarray) -> np.ndarray:
    taps = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    taps /= taps.sum()
    h, w = x.shape
    p = np.pad(x, 5, mode="reflect")
    rows = sum(t * p[i : i + h, :] for i, t in enumerate(taps))
    return sum(t * rows[:, i : i + w] for i, t in enumerate(taps))


def ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    """Windowed SSIM of two ``(3, H, W)`` uint8 frames on luma."""
    weights = np.array([0.299, 0.587, 0.114]).reshape(3, 1, 1)
    x, y = (np.sum(f.astype(np.float64) * weights, axis=0) for f in (a, b))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx_, my = _blur(x), _blur(y)
    sxx, syy, sxy = _blur(x * x) - mx_ * mx_, _blur(y * y) - my * my, _blur(x * y) - mx_ * my
    m = ((2 * mx_ * my + c1) * (2 * sxy + c2)) / ((mx_ * mx_ + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def compare(frames, reference, u8, reference_u8) -> dict:
    """Bit-equality, max abs of the raw output, and uint8 PSNR / max grey-level difference.

    Frame by frame, so no full-size float64 temporaries are made.
    """
    same, max_abs, sse, max_grey, ssims = True, 0.0, 0.0, 0, []
    for f in range(u8.shape[2]):
        if reference is not None:
            a, b = frames[:, :, f], reference[:, :, f]
            same = same and bool(np.array_equal(a, b))
            max_abs = max(max_abs, float(np.max(np.abs(a - b))))
        d = u8[:, :, f].astype(np.int32) - reference_u8[:, :, f].astype(np.int32)
        sse += float(np.sum(d * d))
        max_grey = max(max_grey, int(np.max(np.abs(d))))
        ssims.append(1.0 if not d.any() else ssim_luma(u8[0, :, f], reference_u8[0, :, f]))
    mse = sse / u8.size
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)
    return {"same": same, "max_abs": max_abs, "psnr": psnr, "max_grey": max_grey,
            "u8_same": max_grey == 0, "ssim": float(np.mean(ssims))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="release directory holding video_vae/")
    parser.add_argument("--resolution", default="768x448", help="WIDTHxHEIGHT in pixels")
    parser.add_argument("--latent-frames", type=int, default=37, help="37 latent frames decode to 124 (5 s)")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--arms", default="stock", help="comma-separated arms, run interleaved")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--route-limits",
        action="store_true",
        help="allocator state of --low-memory --memory-pressure-guard: cache limit 0, memory and wired limit",
    )
    parser.add_argument("--memory-limit-gb", type=float, default=16.0)
    parser.add_argument("--decoder", default=None, help="pruned decoder file for the `light` arms")
    parser.add_argument("--save-u8", default=None, help="save the stock arm's uint8 frames here (.npy)")
    parser.add_argument("--ref-u8", default=None, help="also compare every arm with these uint8 frames (.npy)")
    parser.add_argument("--no-compare", action="store_true", help="skip the stock reference (peak-only runs)")
    parser.add_argument("--decode-chunks", type=int, default=0, help="decode only the first N temporal chunks (0 = all)")
    args = parser.parse_args()

    print(f"minimax_h3_mlx: {minimax_h3_mlx.__file__}  mlx {mx.__version__}  {getattr(mx, 'device_info', mx.metal.device_info)().get('device_name', '')}")
    limit = int(args.memory_limit_gb * 1e9)
    if args.route_limits:
        mx.set_cache_limit(0)
        mx.set_memory_limit(limit)
        try:
            mx.set_wired_limit(limit)
        except Exception as exc:  # the wired limit is capped by the machine's recommended working set
            print(f"wired limit not set: {exc}")

    dtype = {"float32": mx.float32, "bfloat16": mx.bfloat16}[args.dtype]
    width, height = (int(v) for v in args.resolution.lower().split("x"))
    arms = args.arms.split(",")
    parsed = {arm: parse_arm(arm) for arm in arms}
    started = time.perf_counter()
    vae = light = None
    if any(not o["light"] for o in parsed.values()):
        vae = load_video_vae(Path(args.checkpoint) / "video_vae", dtype=dtype)
    if any(o["light"] for o in parsed.values()):
        if not args.decoder:
            raise SystemExit("`light` arms need --decoder")
        light = load_video_vae(Path(args.checkpoint) / "video_vae", dtype=dtype, encoder_only=True)
        light = load_pruned_video_decoder(light, args.decoder, dtype=dtype)
        print(f"light decoder: {light.config.decoder_num_layers} blocks from {args.decoder}")
    gc.collect()
    mx.clear_cache()
    print(f"loaded in {time.perf_counter() - started:.1f}s, active {mx.get_active_memory() / 1e9:.2f} GB")

    cfg = (vae or light).config
    ratio = cfg.spatial_compression_ratio
    shape = (1, cfg.latent_channels, args.latent_frames, height // ratio, width // ratio)
    mx.random.seed(args.seed)
    latent = mx.random.normal(shape)
    mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
    std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
    latent = (latent * std + mean).astype(dtype)
    mx.eval(latent)
    if args.decode_chunks:
        frames = cfg.clip_length // cfg.temporal_compression_ratio + 1
        latent = latent[:, :, : args.decode_chunks * frames + (-cfg.token_drop) % frames]
        mx.eval(latent)
    print(f"latent {tuple(latent.shape)} {latent.dtype}, tiles {(vae or light)._split_tiles(height, 256, 64)[0]} x "
          f"{(vae or light)._split_tiles(width, 256, 64)[0]}")
    reference = reference_u8 = None
    external_u8 = np.load(args.ref_u8) if args.ref_u8 else None
    results: dict[str, list] = {arm: [] for arm in arms}
    for rep in range(args.reps):
        for arm in arms:
            options = parsed[arm]
            model = light if options["light"] else vae
            model.set_fast_qk_norm(options["fast_qk_norm"])
            gc.collect()
            mx.clear_cache()
            mx.synchronize()
            mx.reset_peak_memory()
            base_fp = footprint_now_gb()
            reset_footprint_peak()
            t0 = time.perf_counter()
            # as in the pipeline: only the decode call is wrapped; the lazily stitched frames are
            # evaluated after the cache has been emptied
            with decode_buffer_cache(options["cache_mb"]):
                out = model.decode(latent)
            tiles_fp = footprint_peak_gb()
            frames = np.array(out.astype(mx.float32))
            seconds = time.perf_counter() - t0
            peak_fp = footprint_peak_gb()
            peak_mlx = mx.get_peak_memory() / 1e9
            del out
            results[arm].append((seconds, peak_fp, peak_mlx, peak_fp - base_fp))
            if args.no_compare:
                print(f"rep {rep} {arm:22s} {seconds:7.2f} s  footprint before {base_fp:5.2f} / tile loop "
                      f"{tiles_fp:5.2f} / peak {peak_fp:5.2f} GB  mlx peak {peak_mlx:5.2f} GB", flush=True)
                del frames
                continue
            u8 = to_uint8(frames)
            if reference is None:
                if arm != "stock":
                    raise SystemExit("the first arm must be stock: it is the reference")
                reference, reference_u8 = frames, u8
                if args.save_u8:
                    np.save(args.save_u8, u8)
            c = compare(frames, reference, u8, reference_u8)
            extra = ""
            if external_u8 is not None:
                e = compare(None, None, u8, external_u8)
                extra = f"  | vs --ref-u8: psnr {e['psnr']:.2f} dB, ssim {e['ssim']:.4f}, max grey diff {e['max_grey']}"
            print(
                f"rep {rep} {arm:22s} {seconds:7.2f} s  footprint before {base_fp:5.2f} / tile loop {tiles_fp:5.2f} / "
                f"peak {peak_fp:5.2f} GB  mlx peak {peak_mlx:5.2f} GB  array_equal {c['same']}  uint8 equal "
                f"{c['u8_same']}  max_abs {c['max_abs']:.3g}  psnr {c['psnr']:.2f} dB  ssim {c['ssim']:.4f}  max grey diff {c['max_grey']}"
                f"{extra}",
                flush=True,
            )
            del frames, u8

    print(f"\nsummary  {args.resolution} {args.dtype}  n={args.reps}"
          f"  route_limits={args.route_limits}")
    base = statistics.median(r[0] for r in results[arms[0]])
    for arm in arms:
        secs = sorted(r[0] for r in results[arm])
        med = statistics.median(secs)
        p95 = secs[min(len(secs) - 1, int(round(0.95 * (len(secs) - 1))))]
        fp = max(r[1] for r in results[arm])
        rise = max(r[3] for r in results[arm])
        print(f"  {arm:22s} median {med:7.2f} s  p95 {p95:7.2f} s  ({100 * (med / base - 1):+.1f}% vs {arms[0]})"
              f"  max footprint peak {fp:5.2f} GB (max rise over pre-decode {rise:5.2f} GB)")


if __name__ == "__main__":
    main()
