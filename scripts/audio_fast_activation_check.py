#!/usr/bin/env python3
"""Check and time ``--audio-fast-activation`` against the stock audio decode on this Mac's GPU.

Step 0 of the device A/B: proves, per GPU, that the Metal activation kernels reproduce MLX's stock
depthwise resampling bit for bit before any end-to-end run.

1. Every alias-free activation shape in the release decoder (7 upsample stages + ``activation_post``)
   at the given latent count: stock vs kernel, bitwise.
2. The whole ``AudioVAE.decode`` (``clamp=True`` and ``clamp=False``), bitwise, on the real
   checkpoint when ``--audio-vae`` is given (random release-shaped weights otherwise). The output
   must be finite: an all-zero placeholder checkpoint is refused, since its weight-norm fold
   gives NaN weights whose NaN outputs would compare equal and prove nothing.
3. Timing: the first decode in the process for each path (includes Metal compilation), then the
   median of ``--repeats`` warm decodes.

    ./.venv/bin/python scripts/audio_fast_activation_check.py --audio-vae models/MiniMax-H3/FL2VA/audio_vae

Exit status 0 only when every comparison is bit-identical. Prints one JSON object last.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

from minimax_h3_mlx import audio_activation_metal as fast  # noqa: E402
from minimax_h3_mlx.audio_vae import Activation1d, AudioVAE, AudioVAEConfig, SnakeBeta  # noqa: E402


def random_model(seed: int) -> AudioVAE:
    mx.random.seed(seed)
    model = AudioVAE(AudioVAEConfig())
    params = []
    for key, value in tree_flatten(model.parameters()):
        if key.endswith(".alpha") or key.endswith(".beta"):
            value = mx.random.uniform(-0.5, 0.5, value.shape)
        params.append((key, value))
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


def timed_decode(model: AudioVAE, latents: mx.array, clamp: bool) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    out = np.array(model.decode(latents, clamp=clamp))
    return out, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-vae", type=Path, help="released audio_vae/ directory (real weights)")
    parser.add_argument("--latents", type=int, default=207, help="audio latents (207 = 5 s clip)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    report: dict = {"device": mx.device_info().get("device_name") if hasattr(mx, "device_info") else None,
                    "mlx": mx.__version__, "latents": args.latents}
    ok, detail = fast.set_enabled(True)
    report["self_check"] = {"ok": ok, "detail": detail}
    fast.set_enabled(False)
    if not ok:
        print(json.dumps(report, indent=1))
        return 1

    if args.audio_vae is not None:
        from minimax_h3_mlx.load import load_audio_vae

        model = load_audio_vae(args.audio_vae)
        report["weights"] = str(args.audio_vae)
        probe = model.dec_in_proj.weight
        if not bool(mx.any(probe != 0).item()):
            # placeholder checkpoints (zeros with real headers) fold weight norm into NaN weights;
            # NaN outputs would compare equal and prove nothing
            report["error"] = "checkpoint weights are all zero (placeholder); rerun with real weights or without --audio-vae"
            print(json.dumps(report, indent=1))
            return 1
    else:
        model = random_model(args.seed)
        report["weights"] = "random"
    cfg = model.config

    # 1. every activation shape, bitwise
    stage_results = []
    key = mx.random.key(args.seed + 1)
    length = args.latents
    blocks = model.decoder.resblocks
    for stage, rate in enumerate(cfg.decoder_rates):
        length *= rate
        act = blocks[stage * model.decoder.num_kernels].activations[0]
        channels = act.act.alpha.shape[0]
        key, sub = mx.random.split(key)
        x = mx.random.normal((2, length, channels), key=sub) * 0.5
        same, why = fast.compare_activation(act, x)
        stage_results.append({"stage": stage + 1, "channels": channels, "length": length, "identical": same, "detail": why})
    post = model.decoder.activation_post
    key, sub = mx.random.split(key)
    x = mx.random.normal((2, length, post.act.alpha.shape[0]), key=sub) * 0.5
    same, why = fast.compare_activation(post, x)
    stage_results.append({"stage": "post", "channels": post.act.alpha.shape[0], "length": length, "identical": same, "detail": why})
    report["activations"] = stage_results

    # 2 + 3. whole decode, bitwise, timed (fast first so its first call carries the kernel compile)
    rng = np.random.default_rng(args.seed)
    norm = rng.standard_normal((2, cfg.latent_channels, args.latents)).astype(np.float32)
    mean = np.array(cfg.latents_mean or [0.0] * cfg.latent_channels, np.float32).reshape(1, -1, 1)
    std = np.array(cfg.latents_std or [1.0] * cfg.latent_channels, np.float32).reshape(1, -1, 1)
    latents = mx.array(norm * std + mean)
    timings = {}
    outputs = {}
    for name, on in (("fast", True), ("stock", False)):
        fast.set_enabled(on)
        first_out, first = timed_decode(model, latents, clamp=False)
        warm = []
        for _ in range(args.repeats):
            _, seconds = timed_decode(model, latents, clamp=False)
            warm.append(seconds)
        clamped, _ = timed_decode(model, latents, clamp=True)
        outputs[name] = (first_out, clamped)
        timings[name] = {"first_s": round(first, 4), "warm_median_s": round(statistics.median(warm), 4),
                         "warm_s": [round(t, 4) for t in warm]}
    fast.set_enabled(False)
    raw_same = outputs["fast"][0].tobytes() == outputs["stock"][0].tobytes()
    clamp_same = outputs["fast"][1].tobytes() == outputs["stock"][1].tobytes()
    stock_raw = outputs["stock"][0]
    finite = bool(np.isfinite(stock_raw).all())
    report["decode"] = {"raw_identical": raw_same, "clamped_identical": clamp_same, "output_finite": finite,
                        "output_absmax": float(np.abs(stock_raw).max()) if finite else None,
                        "output_rms": float(np.sqrt(np.mean(stock_raw.astype(np.float64) ** 2))) if finite else None,
                        **timings}
    report["speedup_warm"] = round(timings["stock"]["warm_median_s"] / timings["fast"]["warm_median_s"], 2)
    all_ok = raw_same and clamp_same and finite and all(r["identical"] for r in stage_results)
    report["all_identical"] = all_ok
    print(json.dumps(report, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
