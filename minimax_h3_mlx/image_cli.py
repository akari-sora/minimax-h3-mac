"""Command line for P-Image-OSS text-to-image and editing (up to 8 pictures) on Apple Silicon.

    python -m minimax_h3_mlx.image_cli --prompt "..." --width 2048 --height 2048 --seed 3 --out x.png \
        --p-image <P-Image-OSS dir> --checkpoint <MiniMax-H3/FL2VA> --transformer <INT8 DiT> \
        --lora <P-Image LoRA, PEFT layout> [--w8a8-weights <dir>] [--image picture1.png --image ...]

With ``--image`` the request is an edit of the first picture; the others are references the prompt can
name as ``<Picture 2>``, ``<Picture 3>``, ... Everything else is the engine's own switches, all off by
default. ``--json`` writes the timings and the packed-row accounting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .image_pipeline import DEFAULT_SIGMAS, DEFAULT_SIZE, MAX_PICTURES


def _prog() -> str:
    """The name usage lines show: the command that started this CLI (``minimax-h3-image`` once installed,
    ``scripts/generate_image.py`` by path), or ``python -m minimax_h3_mlx.image_cli`` for the module."""
    name = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""
    return name if name and name not in ("image_cli.py", "__main__.py", "-c", "-m") else "python -m minimax_h3_mlx.image_cli"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=_prog(), description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompt", default=None, help="the prompt, or the edit instruction with --image")
    ap.add_argument("--prompt-file", default=None, help="read the prompt from this UTF-8 file instead")
    ap.add_argument("--width", type=int, default=DEFAULT_SIZE, help="multiple of 32 (default 2912: 8 MP square)")
    ap.add_argument("--height", type=int, default=DEFAULT_SIZE, help="multiple of 32")
    ap.add_argument("--image", action="append", default=[], help=f"edit picture (repeatable, up to {MAX_PICTURES}; "
                    "the first is edited)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", "-o", default=None, help="output image (.png or .jpg)")
    ap.add_argument("--batch", default=None, metavar="JOBS.json", help="several pictures in one process instead of "
                    "--prompt/--out: a JSON list of {prompt | prompt_file, width, height, seed, images: [...], out, "
                    "json?}. Each component loads once; each picture equals its own single run. Other options apply "
                    "to every picture")
    ap.add_argument("--json", default=None, help="write timings, rows and settings here")
    ap.add_argument("--ai-label", action="store_true", help="mark each picture as AI-generated: a PNG tEXt Comment / "
                    "JPEG COM 'AI-generated (MiniMax H3)' plus XMP with the IPTC digital source type; the pixels stay "
                    "the same")
    # weights
    ap.add_argument("--p-image", required=True, help="P-Image-OSS diffusers directory (text_encoder, text_connector, "
                    "tokenizer, processor, vae)")
    ap.add_argument("--checkpoint", required=True, help="MiniMax-H3 FL2VA directory (model_index.json, video_vae, "
                    "audio_vae config)")
    ap.add_argument("--transformer", required=True, help="the FL2VA DiT (MLX INT8 checkpoint directory)")
    ap.add_argument("--lora", default=None, help="the P-Image-OSS LoRA in PEFT layout "
                    "(scripts/convert_p_image_lora.py), optionally merged with a speed LoRA; with a merged W8A8 store "
                    "(scripts/build_p_image_w8a8.py) only a speed LoRA, or none")
    ap.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (default: from the file's metadata)")
    ap.add_argument("--w8a8-weights", default=None, help="W8A8 projection store for the DiT blocks")
    # schedule
    ap.add_argument("--sigmas", default=None, help="comma-separated sigma grid ending at 0 (default: the "
                    "checkpoint's 8-step grid, unshifted)")
    ap.add_argument("--steps", type=int, default=None, help="instead of --sigmas: this many forwards on a "
                    "linspace grid pushed through --sigma-shift (the few-step LoRA recipe)")
    ap.add_argument("--sigma-shift", type=float, default=12.0, help="shift for --steps (default 12)")
    # pictures
    ap.add_argument("--ref-max-pixels", type=float, default=None, help="cap each edit picture's VAE size at this "
                    "many pixels (default: the canvas area, as the Colab graph)")
    ap.add_argument("--extra-ref-max-pixels", type=float, default=None, help="cap pictures 2..N (not picture 1, "
                    "the one edited) at this many pixels for the VAE; fewer rows, faster multi-picture edits (default "
                    "off: every picture at the canvas area)")
    ap.add_argument("--vision-pixels", type=float, default=1_000_000, help="pictures reach the vision tower "
                    "scaled down to this many pixels (default 1 MP)")
    ap.add_argument("--picture-sizing", choices=("comfy", "diffusers"), default="comfy",
                    help="edit picture sizes: the Colab/ComfyUI node's (default) or diffusers' (parity runs)")
    ap.add_argument("--max-rows", type=int, default=None, help="refuse a request that packs more transformer rows")
    # memory / speed (engine switches, all off by default)
    ap.add_argument("--memory-limit-gb", type=float, default=16.0)
    ap.add_argument("--memory-pressure-guard", action="store_true")
    ap.add_argument("--stream-block-group-size", type=int, default=1)
    ap.add_argument("--block-async-eval", action="store_true", help="with every block loaded at once (a group size "
                    "of at least the block count and the memory for it), do not wait for each block before encoding "
                    "the next (same output)")
    ap.add_argument("--dit-resident-gb", type=float, default=0.0, help="keep up to this many GB of streamed blocks "
                    "(with their W8A8 projections) loaded after their first forward (same values; 0 = off)")
    ap.add_argument("--w8a8-prefetch", action="store_true")
    ap.add_argument("--w8a8-tile", default=None, metavar="TM/TN/NSG/SWZ", help="one int8 GEMM tile for every W8A8 "
                    "projection, DiT and image decoder (same output bits; on the Apple M6 128/64/4/2 was slower for a "
                    "2K picture and equal at 1K); default: the per-shape choice")
    ap.add_argument("--w8a8-fc2-split-k", type=int, default=0, metavar="S", help="run fc2 as S K-slices plus one exact "
                    "reduction (2 or 4; same output bits); default 0 = one pass")
    ap.add_argument("--dit-cache-mb", type=float, default=0.0)
    ap.add_argument("--fc2-split-k", type=int, default=0)
    ap.add_argument("--sdpa-serial-heads", type=int, default=1)
    ap.add_argument("--lora-fused-qkv", action="store_true")
    ap.add_argument("--lora-fused-swiglu", action="store_true")
    ap.add_argument("--lora-fused-residual", action="store_true")
    ap.add_argument("--adaln-affine-metal", action="store_true")
    ap.add_argument("--sdpa-out-concat", action="store_true")
    ap.add_argument("--adaln-disk-cache", default=None, metavar="DIR")
    ap.add_argument("--video-vae-param-cache", default=None, metavar="DIR", help="cache of the loaded H3 video VAE "
                    "encoder (edit pictures)")
    ap.add_argument("--vae-w8a8", choices=("off", "ffn", "all", "fused"), default="off",
                    help="decoder projections through W8A8 int8 GEMMs")
    ap.add_argument("--picture-encoder-dtype", choices=("float32", "bfloat16"), default="float32",
                    help="dtype of the VAE encoder for edit pictures (default float32; diffusers runs bfloat16)")
    ap.add_argument("--image-vae-cache", default=None, metavar="DIR", help="with --vae-w8a8 fused: keep the "
                    "converted decoder here and load it on later runs (bit-identical; skips the float32 read and the "
                    "conversion)")
    ap.add_argument("--vae-batch-tiles", type=int, default=1, help="decode this many tiles per decoder pass")
    ap.add_argument("--vae-tight-tiles", action="store_true")
    ap.add_argument("--vae-decode-overlap", type=int, default=None)
    ap.add_argument("--vae-fast-qk-norm", action="store_true")
    ap.add_argument("--forward-profile-json", default=None)
    ap.add_argument("--noise-npz", default=None, help="parity runs: draws exported by the torch reference")
    ap.add_argument("--save-latents", default=None, help="write the final DiT-space latents (.npy)")
    ap.add_argument("--save-velocity", default=None, help="write the first forward's output for the generated rows "
                    "(.npy, packed rows; parity runs)")
    ap.add_argument("--quiet", action="store_true")
    return ap


def parse_sigmas(args) -> tuple[float, ...]:
    if args.sigmas and args.steps:
        raise SystemExit("--sigmas and --steps are exclusive")
    if args.sigmas:
        values = tuple(float(v) for v in args.sigmas.split(","))
    elif args.steps:
        from .scheduler import MiniMaxH3Scheduler

        sched = MiniMaxH3Scheduler(shift=args.sigma_shift)
        sched.set_timesteps(args.steps + 1)
        values = tuple(float(v) for v in sched.sigmas.tolist())
    else:
        return DEFAULT_SIGMAS
    if len(values) < 2 or values[-1] != 0.0 or any(b >= a for a, b in zip(values, values[1:])):
        raise SystemExit("--sigmas must be strictly decreasing and end at 0")
    return values


def load_noise(path: str | None) -> dict | None:
    if not path:
        return None
    import numpy as np

    data = np.load(path)
    out: dict = {}
    for key in ("video", "audio"):
        if key in data:
            out[key] = data[key]
    for key in ("condition", "posterior"):
        items = sorted((k for k in data.files if k.startswith(f"{key}_")), key=lambda k: int(k.rsplit("_", 1)[1]))
        if items:
            out[key] = [data[k] for k in items]
    return out


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(line_buffering=True)
        except (AttributeError, OSError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    if args.batch:
        if args.prompt is not None or args.prompt_file is not None or args.out or args.image:
            raise SystemExit("--batch replaces --prompt/--prompt-file/--image/--out")
        if args.noise_npz or args.save_latents or args.save_velocity:
            raise SystemExit("--noise-npz/--save-latents/--save-velocity are for single runs")
        items = json.loads(Path(args.batch).read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            raise SystemExit("--batch needs a non-empty JSON list")
        for n, it in enumerate(items):
            if ("prompt" in it) == ("prompt_file" in it) or "out" not in it:
                raise SystemExit(f"--batch item {n}: give prompt or prompt_file, and out")
            if len(it.get("images", [])) > MAX_PICTURES:
                raise SystemExit(f"--batch item {n}: at most {MAX_PICTURES} images")
    else:
        if (args.prompt is None) == (args.prompt_file is None):
            raise SystemExit("give exactly one of --prompt / --prompt-file")
        if not args.out:
            raise SystemExit("--out is required")
        if len(args.image) > MAX_PICTURES:
            raise SystemExit(f"at most {MAX_PICTURES} --image")
        items = [{"prompt": args.prompt, "prompt_file": args.prompt_file, "width": args.width, "height": args.height,
                  "seed": args.seed, "images": list(args.image), "out": args.out, "json": args.json}]
    if args.ai_label:
        bad = [it["out"] for it in items if Path(it["out"]).suffix.lower() not in (".png", ".jpg", ".jpeg")]
        if bad:
            raise SystemExit(f"--ai-label writes PNG or JPEG metadata: {bad[0]} is neither")
    sigmas = parse_sigmas(args)
    started = time.perf_counter()

    from .base_fused import set_base_fused_kernels
    from .dit import set_block_async_eval, set_fc2_split_k, set_lora_fused_kernels, set_sdpa_serial_heads
    from .fast_encoder import set_fast_encoder
    from .overhead import set_overhead_options
    from .streaming import set_dit_buffer_cache_mb, set_dit_resident_gb
    from .vae_w8a8 import set_decode_gemm_tile, set_one_pass_kernels

    # the image decoder runs the video decoder's fused blocks: do not keep a video run's switches in this process
    set_decode_gemm_tile(None)
    set_one_pass_kernels(False)
    set_fast_encoder(False)
    set_base_fused_kernels(())
    set_sdpa_serial_heads(args.sdpa_serial_heads)
    set_block_async_eval(args.block_async_eval)
    set_fc2_split_k(args.fc2_split_k)
    set_lora_fused_kernels(swiglu=args.lora_fused_swiglu, residual=args.lora_fused_residual,
                           adaln=args.adaln_affine_metal, qkv=args.lora_fused_qkv, sdpa_out_concat=args.sdpa_out_concat)
    set_dit_buffer_cache_mb(args.dit_cache_mb)
    set_dit_resident_gb(args.dit_resident_gb)
    if args.w8a8_tile:
        from .w8a8 import set_w8a8_tile

        try:
            set_w8a8_tile(args.w8a8_tile)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    if args.w8a8_fc2_split_k:
        from .w8a8 import set_w8a8_fc2_split_k

        try:
            set_w8a8_fc2_split_k(args.w8a8_fc2_split_k)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    merged = False
    from .w8a8 import refuse_mixed_models

    if refused := refuse_mixed_models(args.transformer, args.w8a8_weights):
        raise SystemExit(refused)
    if args.w8a8_weights:
        from .w8a8 import W8A8Store, set_w8a8_prefetch, set_w8a8_weights

        store = W8A8Store(args.w8a8_weights)
        merged = bool(store.manifest.get("merged_lora"))
        set_w8a8_weights(args.w8a8_weights)
        set_w8a8_prefetch(args.w8a8_prefetch)
    elif args.w8a8_prefetch:
        raise SystemExit("--w8a8-prefetch needs --w8a8-weights")
    lora_source = ""
    if args.lora:
        import mlx.core as mx

        lora_source = str(mx.load(args.lora, return_metadata=True)[1].get("source", ""))
    if merged and "p-image" in lora_source.lower():
        raise SystemExit("this W8A8 store already has the P-Image-OSS LoRA merged in; drop --lora (or pass only a "
                         "speed LoRA)")
    if not merged and "p-image" not in lora_source.lower():
        raise SystemExit("P-Image-OSS needs its LoRA (--lora, converted by scripts/convert_p_image_lora.py) or a "
                         "merged W8A8 store (scripts/build_p_image_w8a8.py)")
    set_overhead_options(adaln_cache_dir=Path(args.adaln_disk_cache) if args.adaln_disk_cache else None,
                         video_vae_param_cache_dir=Path(args.video_vae_param_cache) if args.video_vae_param_cache else None)

    from PIL import Image, ImageOps

    from .forward_profile import ForwardPassProfiler, active_profiler
    from .image_pipeline import PImagePipeline

    from .image_pipeline import ImageRequest

    def picture(path):
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

    requests = []
    for it in items:
        text = it["prompt"] if it.get("prompt") is not None else Path(it["prompt_file"]).read_text(
            encoding="utf-8").strip()
        requests.append(ImageRequest(prompt=text, width=int(it.get("width", args.width)),
                                     height=int(it.get("height", args.height)), seed=int(it.get("seed", args.seed)),
                                     images=[picture(x) for x in it.get("images", [])]))
    if not args.batch:
        requests[0].noise = load_noise(args.noise_npz)

    label_errors = []

    def write(index, result):
        it = items[index]
        out = Path(it["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result.image).save(out)
        if args.ai_label:  # like the video CLI: say so, keep going, exit 75 at the end
            from .ai_label import LabelError, label_file

            try:
                label_file(out)
            except (OSError, LabelError) as exc:
                label_errors.append(f"{out}: {type(exc).__name__}: {exc}")
                print(f"--ai-label failed, {out} is NOT labelled: {type(exc).__name__}: {exc}", file=sys.stderr,
                      flush=True)
        if args.save_latents:
            import numpy as np

            np.save(args.save_latents, result.latents)
        if args.save_velocity:
            import numpy as np

            np.save(args.save_velocity, result.first_velocity)
        report = {
            "output": str(out), "width": result.width, "height": result.height, "seed": result.seed,
            "pictures": len(it.get("images", [])), "prompt_encoded": result.prompt, "sigmas": list(sigmas),
            "rows": result.rows, "seconds": {**{k: round(v, 3) for k, v in result.seconds.items()},
                                             "process": round(time.perf_counter() - started, 3)},
            "seconds_per_step": round(result.seconds_per_step, 3),
        }
        if args.batch:
            report["batch"] = {"index": index, "size": len(items)}
        if it.get("json"):
            Path(it["json"]).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out} ({result.width}x{result.height}, {result.rows['total']:,} rows) "
              f"{result.seconds_per_step:.1f}s/step, {result.seconds['total']:.1f}s"
              + (f" [{index + 1}/{len(items)}]" if args.batch else ""), flush=True)

    profiler = ForwardPassProfiler() if args.forward_profile_json else None
    with active_profiler(profiler):
        pipe = PImagePipeline.from_pretrained(
            args.checkpoint, transformer_dir=args.transformer, low_memory=True, stream_blocks=True,
            text_encoder_dir=Path(args.p_image) / "text_encoder", turbo_lora_path=args.lora,
            turbo_lora_alpha=args.lora_alpha, memory_limit_gb=args.memory_limit_gb,
            stream_block_group_size=args.stream_block_group_size, memory_pressure_guard=args.memory_pressure_guard,
            video_vae_fast_qk_norm=args.vae_fast_qk_norm, verbose=not args.quiet)
        if args.w8a8_weights:
            missing = [i for i in range(pipe._dit_config.num_layers) if not store.has(i)]
            if missing:
                raise SystemExit(f"--w8a8-weights covers {pipe._dit_config.num_layers - len(missing)} of "
                                 f"{pipe._dit_config.num_layers} blocks (missing e.g. {missing[:3]})")
            refiners = store.manifest.get("refiner", {})
            if merged and any(str(i) not in refiners for i in range(pipe._dit_config.token_refiner_num_layers)):
                raise SystemExit("this merged W8A8 store has no refiner blocks yet (an unfinished build): rerun "
                                 "scripts/build_p_image_w8a8.py to finish it")
        pipe.set_image_components(args.p_image, vae_w8a8=args.vae_w8a8, vae_batch_tiles=args.vae_batch_tiles,
                                  vae_tight_tiles=args.vae_tight_tiles, vae_decode_overlap=args.vae_decode_overlap,
                                  vae_cache_dir=args.image_vae_cache, picture_encoder_dtype=args.picture_encoder_dtype)
        pipe.generate_images(
            requests, sigmas=sigmas, ref_max_pixels=args.ref_max_pixels, vision_pixels=args.vision_pixels,
            sizing=args.picture_sizing, extra_ref_max_pixels=args.extra_ref_max_pixels, max_rows=args.max_rows,
            keep_latents=bool(args.save_latents), keep_first_velocity=bool(args.save_velocity),
            verbose=not args.quiet, on_image=write)

    if profiler is not None:
        Path(args.forward_profile_json).write_text(json.dumps(profiler.to_dict(include_events=True), indent=1) + "\n")
    total = time.perf_counter() - started
    print(f"done: {len(items)} picture(s) in {total:.1f}s" + (f" ({total / len(items):.1f}s each)" if args.batch else ""),
          flush=True)
    return 75 if label_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
