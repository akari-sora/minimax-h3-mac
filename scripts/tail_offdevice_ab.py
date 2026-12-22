#!/usr/bin/env python3
"""Off-device A/B of the low-memory decode tail: one-shot vs ``--stream-mux`` (+ ``--audio-fast-activation``).

Runs the pipeline's own decode methods (``_decode_video`` / ``_decode_video_streamed`` /
``_decode_audio``), its low-memory VAE loaders and the same ffmpeg mux on random latents of the real
shape, in the order each route uses, alternating arms. Reports per-phase seconds and the MP4 sha256
of every run, so a single command shows both the time saved and that the bytes did not change.

    ./.venv/bin/python scripts/tail_offdevice_ab.py --checkpoint models/MiniMax-H3/FL2VA --rounds 2

Arms: ``oneshot`` (P's order: video load, video decode, audio load, audio decode, mux) and
``stream`` (audio load, audio decode, WAV + ffmpeg start, video load, chunked video decode into
ffmpeg, wait). ``--fast-audio`` turns the audio kernels on for both arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from minimax_h3_mlx.load import load_audio_vae, load_video_vae  # noqa: E402
from minimax_h3_mlx.media import resolve_ffmpeg, save_mp4  # noqa: E402
from minimax_h3_mlx.overhead import set_overhead_options  # noqa: E402
from minimax_h3_mlx.packing import FPS, PIXEL_MEAN, PIXEL_STD  # noqa: E402
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline, _load_decode_video_vae  # noqa: E402
from minimax_h3_mlx.stream_mux import StreamMux  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="FL2VA root (video_vae/, audio_vae/)")
    parser.add_argument("--out", type=Path, default=Path("/tmp/h3-tail-ab"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--latents", type=int, default=37, help="video latent frames (37 = 124 frames)")
    parser.add_argument("--audio-latents", type=int, default=207)
    parser.add_argument("--w8a8", default="fused", choices=["off", "fused"])
    parser.add_argument("--fast-audio", action="store_true")
    parser.add_argument("--loudness-lufs", type=float, default=-16.0)
    parser.add_argument("--memory-limit-gb", type=float, default=16.0)
    parser.add_argument("--arms", default="oneshot,stream",
                        help="comma list of oneshot / stream, each optionally +fa (audio kernels on for that arm)")
    parser.add_argument("--random-audio-weights", action="store_true",
                        help="seeded random audio VAE weights (same decode work) for placeholder checkpoints")
    args = parser.parse_args()

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        raise SystemExit("needs ffmpeg")
    mx.set_memory_limit(int(args.memory_limit_gb * 2**30))
    mx.set_cache_limit(0)
    set_overhead_options(video_vae_decoder_only=True, audio_fast_activation=args.fast_audio,
                         video_vae_param_cache_dir=args.out / "vae-params")

    video_config = load_video_vae(args.checkpoint / "video_vae", dtype=mx.bfloat16, encoder_only=True).config
    audio_config = load_audio_vae(args.checkpoint / "audio_vae").config
    mx.clear_cache()
    ratio = video_config.spatial_compression_ratio
    lh, lw = args.height // ratio, args.width // ratio
    rng = np.random.default_rng(0)
    video_rows = mx.array(rng.standard_normal((args.latents * lh * lw, video_config.latent_channels)).astype(np.float32))
    audio_rows = mx.array(rng.standard_normal((2 * args.audio_latents, audio_config.latent_channels)).astype(np.float32))

    def audio_vae_loader():
        model = load_audio_vae(args.checkpoint / "audio_vae")
        if args.random_audio_weights:
            from mlx.utils import tree_flatten, tree_unflatten

            mx.random.seed(1)
            params = [(k, mx.random.uniform(-0.5, 0.5, v.shape) if k.endswith((".alpha", ".beta"))
                       else mx.random.normal(v.shape) * (1.0 / max(v.size // v.shape[0], 1)) ** 0.5)
                      for k, v in tree_flatten(model.parameters())]
            model.update(tree_unflatten(params))
            mx.eval(model.parameters())
        return model

    def pipeline() -> MiniMaxH3Pipeline:
        pipe = MiniMaxH3Pipeline(None, None, None, None)
        pipe._low_memory = True
        pipe._checkpoint_root = args.checkpoint
        pipe._video_config = video_config
        pipe._audio_config = audio_config
        pipe._dit_config = SimpleNamespace(patch_size=(1, 1, 1))
        pipe._video_vae_dtype = mx.bfloat16
        pipe._video_vae_cache_mb = 256.0
        pipe._video_vae_fast_qk_norm = True
        pipe._video_vae_rope_cache = True
        pipe._video_vae_decode_overlap = 32
        pipe._video_vae_tight_tiles = True
        pipe._video_vae_w8a8 = args.w8a8
        pipe._audio_loudness_lufs = args.loudness_lufs
        return pipe

    def release(pipe, name):
        setattr(pipe, name, None)
        mx.clear_cache()

    def run(arm: str, index: int) -> dict:
        set_overhead_options(audio_fast_activation=args.fast_audio or arm.endswith("+fa"))
        out = args.out / f"{index:02d}-{arm}" / "out.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        pipe = pipeline()
        phases = {}

        def timed(name, fn):
            start = time.perf_counter()
            value = fn()
            phases[name] = round(time.perf_counter() - start, 3)
            return value

        started = time.perf_counter()
        if arm.split("+")[0] == "oneshot":
            pipe.video_vae = timed("video_load", lambda: _load_decode_video_vae(args.checkpoint, mx.bfloat16, None))
            video = timed("video_decode", lambda: pipe._decode_video(video_rows, args.latents, lh, lw))
            release(pipe, "video_vae")
            pipe.audio_vae = timed("audio_load", audio_vae_loader)
            audio = timed("audio_decode", lambda: pipe._decode_audio(audio_rows, args.audio_latents))
            release(pipe, "audio_vae")
            timed("mux", lambda: save_mp4(out, video, FPS, audio, audio_config.sampling_rate, ffmpeg=ffmpeg))
        else:
            pipe.audio_vae = timed("audio_load", audio_vae_loader)
            audio = timed("audio_decode", lambda: pipe._decode_audio(audio_rows, args.audio_latents))
            release(pipe, "audio_vae")
            sink = StreamMux(out, ffmpeg, fps=FPS)
            frames = pipe_frames(args.latents)
            timed("mux_begin", lambda: sink.begin(audio, audio_config.sampling_rate, frames, args.height, args.width,
                                                  PIXEL_MEAN, PIXEL_STD))
            pipe.video_vae = timed("video_load", lambda: _load_decode_video_vae(args.checkpoint, mx.bfloat16, None))
            timed("video_decode", lambda: pipe._decode_video_streamed(video_rows, args.latents, lh, lw, sink))
            release(pipe, "video_vae")
            timed("mux", sink.finish)
        total = round(time.perf_counter() - started, 3)
        return {"arm": arm, "round": index, "total_s": total, "phases": phases, "mp4_sha256": sha256(out),
                "wav_sha256": sha256(out.with_suffix(".wav"))}

    def pipe_frames(latents):
        # the planned frame count the pipeline passes (num_frames); 17n+5 frames <-> 5n+2 latents
        n = (latents - 2) // 5
        return 17 * n + 5

    arms = [a for a in args.arms.split(",") if a]
    results = []
    index = 0
    warm = run(arms[0], 0)  # writes the parameter cache and compiles kernels; not counted
    print(json.dumps({"warmup": warm}), flush=True)
    for _ in range(args.rounds):
        for arm in arms:
            index += 1
            result = run(arm, index)
            print(json.dumps(result), flush=True)
            results.append(result)
    by_arm = {}
    for result in results:
        by_arm.setdefault(result["arm"], []).append(result["total_s"])
    shas = {r["mp4_sha256"] for r in results}
    summary = {"median_total_s": {arm: float(np.median(v)) for arm, v in by_arm.items()},
               "all_mp4_identical": len(shas) == 1, "mp4_sha256": sorted(shas)}
    print(json.dumps(summary, indent=1))
    return 0 if len(shas) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
