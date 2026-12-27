"""Generate a MiniMax-H3 clip on Apple Silicon.

The published fast command in one flag (864x480, 5 s, model folders under ./models as in docs/install.md;
--print-argv shows the full command it runs)::

    minimax-h3-generate "a red fox leaps over a mossy log" --preset fast-24gb --output fox.mp4

Release-facing examples::

    ./.venv/bin/python scripts/generate.py "a red fox leaps over a mossy log" \
        --checkpoint models/MiniMax-H3/FL2VA \
        --transformer models/MiniMax-H3-MLX-4bit \
        --text-encoder models/MiniMax-H3/FL2VA/text_encoder \
        --profile balanced --resolution 960x544 --output fox.mp4

Read docs/performance.en.md first: a step at the released 768-pixel canvas is ~8.8
minutes for a 5 s clip and ~1 hour for 15 s on an M3 Ultra, because MiniMax has not released its
sparse-attention implementation. `--height/--width` shrink the canvas for wiring checks, but H3 was
trained for a 768 short edge and anything else is off-distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from minimax_h3_mlx import cli_presets

CHECKPOINT_ENV_VAR = "MINIMAX_H3_CHECKPOINT"
TRANSFORMER_ENV_VAR = "MINIMAX_H3_TRANSFORMER"
TEXT_ENCODER_ENV_VAR = "MINIMAX_H3_TEXT_ENCODER"
TURBO_LORA_ENV_VAR = "MINIMAX_H3_TURBO_LORA"
CANVAS_MULTIPLE = 32
DENSE_DEQUANT_PROFILE_CHOICES = (
    "off",
    "qkv-only-tiled",
    "ffn-fc2-tiled",
    "qkv-fc2-out-resident",
    "qkv-fc2-out-tiled",
)


@dataclass(frozen=True)
class ProfilePreset:
    """Machine-readable release CLI defaults for one invocation profile.

    These presets are invocation contracts only. They do not certify quality or performance; the
    release reports must still attach measured wall time, memory, and quality evidence for each
    profile before promoting any recommendation.
    """

    steps_sigma_points: int
    low_memory: bool
    stream_blocks: bool
    block_cache: bool
    quantization: str
    precision: str
    turbo: str
    cache_strategy: str
    description: str

    @property
    def denoiser_evaluations(self) -> int:
        return self.steps_sigma_points - 1

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["denoiser_evaluations"] = self.denoiser_evaluations
        payload["steps_semantics"] = "sigma grid points; denoiser evaluations = steps_sigma_points - 1"
        return payload


PROFILE_PRESETS: dict[str, ProfilePreset] = {
    "balanced": ProfilePreset(
        steps_sigma_points=5,
        low_memory=True,
        stream_blocks=True,
        block_cache=False,
        quantization="caller-supplied checkpoint/transformer/text-encoder paths; no bundled weights",
        precision="MLX BF16 activations with the precision encoded by the supplied model assets",
        turbo="uses --turbo-lora only when the caller supplies a Turbo LoRA path",
        cache_strategy="low-memory staged load with streamed DiT blocks; residual block cache off",
        description="default portable M4 24GB invocation target; measured release data still required",
    ),
    "quality": ProfilePreset(
        steps_sigma_points=16,
        low_memory=True,
        stream_blocks=True,
        block_cache=False,
        quantization="caller-supplied highest-available precision assets; no bundled weights",
        precision="MLX BF16 activations with the precision encoded by the supplied model assets",
        turbo="uses --turbo-lora only when the caller supplies a Turbo LoRA path",
        cache_strategy="low-memory staged load with streamed DiT blocks; approximate residual cache off",
        description="quality-oriented parser preset; not a measured quality claim by itself",
    ),
    "speed": ProfilePreset(
        steps_sigma_points=5,
        low_memory=True,
        stream_blocks=True,
        block_cache=True,
        quantization="caller-supplied checkpoint/transformer/text-encoder paths; no bundled weights",
        precision="MLX BF16 activations with the precision encoded by the supplied model assets",
        turbo="uses --turbo-lora only when the caller supplies a Turbo LoRA path",
        cache_strategy="low-memory staged load with streamed DiT blocks and residual block cache on",
        description="speed-oriented parser preset; approximate cache effects require measured validation",
    ),
}


def profile_contracts() -> dict[str, dict[str, object]]:
    """Return JSON-serializable profile contracts for release tooling/tests."""

    return {name: preset.to_dict() for name, preset in PROFILE_PRESETS.items()}


def generation_schedule_contract(sigma_points: int) -> dict[str, int | str]:
    """Document the `--steps` mapping without importing the heavy pipeline."""

    if sigma_points < 2:
        raise ValueError(f"--steps must request at least 2 sigma grid points, got {sigma_points}.")
    return {
        "cli_steps_argument": sigma_points,
        "sigma_points": sigma_points,
        "denoiser_evaluations": sigma_points - 1,
        "nfe": sigma_points - 1,
        "steps_semantics": "sigma grid points including terminal zero; pipeline forwards this as num_inference_steps",
    }


def _parse_resolution(value: str) -> tuple[int, int]:
    token = value.strip().lower().replace("×", "x")
    if "x" not in token:
        raise argparse.ArgumentTypeError("resolution must look like WIDTHxHEIGHT, e.g. 960x544")
    width_s, height_s = token.split("x", 1)
    try:
        width, height = int(width_s), int(height_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"resolution dimensions must be integers, got {value!r}") from exc
    _validate_canvas_dimension("width", width)
    _validate_canvas_dimension("height", height)
    return width, height


def _parse_sigmas(value: str) -> list[float]:
    """The picture's noise levels of --sigmas-video: 1 first, falling, above 0 (the closing 0 is not written)."""
    try:
        levels = [float(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"noise levels are numbers with commas between them, e.g. 1,0.96,0.75; got {value!r}") from exc
    if levels[0] != 1.0 or not all(0.0 < b < a for a, b in zip(levels, levels[1:])):
        raise argparse.ArgumentTypeError(f"noise levels start at 1, fall and stay above 0 (the last 0 is left out), got {value!r}")
    return levels


def _parse_sharpen(value: str) -> float:
    try:
        share = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--sharpen takes a number, got {value!r}") from exc
    if not 0.0 <= share <= 1.0:
        raise argparse.ArgumentTypeError(f"--sharpen is between 0 (off) and 1, got {value}")
    return share


def _validate_canvas_dimension(name: str, value: int) -> None:
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{name} must be positive, got {value}")
    if value % CANVAS_MULTIPLE:
        raise argparse.ArgumentTypeError(
            f"{name} must be a multiple of {CANVAS_MULTIPLE}, got {value}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt")
    parser.add_argument("-o", "--output", default="out.mp4")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_PRESETS),
        default="balanced",
        help="release invocation preset; explicit low-level flags override preset defaults",
    )
    # --p and --pr were unique abbreviations of --profile until --preset and --print-argv existed; these hidden
    # spellings keep them working (a default of SUPPRESS leaves --profile's own default in charge).
    parser.add_argument(
        "--p", "--pr", dest="profile", choices=sorted(PROFILE_PRESETS), default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    parser.add_argument("--preset", choices=sorted(cli_presets.PRESETS), default=None, help=cli_presets.PRESET_HELP)
    parser.add_argument(
        "--models-dir",
        default=None,
        metavar="DIR",
        help=f"with --preset: the folder holding the model folders, laid out as in docs/install.md "
        f"(default: {cli_presets.DEFAULT_MODELS_DIR}, relative to the current folder)",
    )
    parser.add_argument(
        "--print-argv",
        action="store_true",
        help="print the full command after --preset and the environment are applied, plus (with --preset) the "
        "version, seed, missing model files and a disk estimate, then exit without generating",
    )
    parser.add_argument(
        "--print-argv-json",
        action="store_true",
        help="--print-argv as one JSON object on stdout (argv list, command, version, seed, missing files, disk)",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help=f"upstream release directory supplying VAEs/text encoder; required unless {CHECKPOINT_ENV_VAR} is set",
    )
    parser.add_argument(
        "-t",
        "--transformer",
        default=None,
        help=f"quantized transformer directory; may also be set with {TRANSFORMER_ENV_VAR}",
    )
    parser.add_argument("-d", "--duration", type=float, default=5.0, help="seconds, 5 to 15")
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=None,
        help="sigma grid points; denoiser forwards are steps - 1 (e.g. --steps 5 -> 4 NFE)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--aspect", type=int, nargs=2, default=(16, 9))
    parser.add_argument(
        "--resolution",
        type=_parse_resolution,
        default=None,
        metavar="WIDTHxHEIGHT",
        help="canvas override as WIDTHxHEIGHT; both dimensions must be positive multiples of 32",
    )
    parser.add_argument("--height", type=int, default=None, help="legacy canvas override, multiple of 32")
    parser.add_argument(
        "--draft-resolution",
        type=_parse_resolution,
        default=None,
        metavar="WIDTHxHEIGHT",
        help="draft-then-refine (off by default; not with --context-video or --hold-tail): denoise the first forwards on "
        "this smaller canvas, upsample the clean estimate in latent space, re-noise it and finish on the full canvas. "
        "Keyframes are encoded on both canvases (stretched onto the draft, like the upsample); references keep their size. "
        "With --draft-upsample learned: the other kinds draw lines over the whole picture of a clip with keyframes (docs/quality.md)",
    )
    parser.add_argument(
        "--draft-steps",
        type=int,
        default=None,
        help="forwards on the draft canvas; the full canvas runs the rest of the same schedule "
        "(default: all but the last). With --refine-sigma the draft runs the whole schedule",
    )
    parser.add_argument(
        "--refine-sigma",
        type=float,
        default=None,
        help="finish the whole draft schedule, then re-noise its result to this sigma in (0, 1) and run "
        "--refine-steps full-canvas forwards down to 0",
    )
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=None,
        help="full-canvas forwards after --refine-sigma (default 1)",
    )
    parser.add_argument(
        "--draft-upsample",
        choices=("bilinear", "bicubic", "lanczos3", "dct", "learned"),
        default="bilinear",
        help="latent resampling from the draft canvas to the full canvas; dct keeps every detail of the draft at its full strength; "
        "learned puts edges where the video VAE has them on the full canvas (drafts of 2/3 or 1/2 of its sides)",
    )
    parser.add_argument(
        "--draft-carry-noise",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --draft-resolution: the full canvas goes on with the draft's noise in its low frequencies instead of new noise "
        "only. Without it, dark scenes with flickering light can come out with dark strokes and specks on faces",
    )
    parser.add_argument(
        "--refine-audio",
        choices=("renoise", "hold"),
        default="renoise",
        help="with --refine-sigma: the refine forwards see the draft's final audio re-noised to the matching "
        "audio sigma (renoise) or clean (hold); the draft's audio is the output either way",
    )
    parser.add_argument(
        "--audio-extra-steps",
        type=int,
        default=0,
        metavar="K",
        help="with --draft-resolution (no --refine-sigma): give audio K more forwards than video "
        "(audio schedule of steps-1+K forwards at --sigma-shift-audio). They run on the draft canvas between "
        "the last draft forward and the full-canvas refine and advance only the audio; 0 (default) is off",
    )
    parser.add_argument(
        "--audio-extra-context",
        choices=("draft", "none"),
        default="draft",
        help="video seen by the --audio-extra-steps forwards: the draft canvas state at the refine sigma "
        "(draft, ~one draft forward each) or no video rows at all (none: text + audio only, far cheaper)",
    )
    parser.add_argument("--width", type=int, default=None, help="legacy canvas override, multiple of 32")
    parser.add_argument("--image", action="append", default=None, help="keyframe image (repeatable)")
    parser.add_argument(
        "--anchor",
        action="append",
        default=None,
        choices=["first", "last"],
        help="anchor for each --image, in order",
    )
    parser.add_argument(
        "--picture-match-tone",
        action="store_true",
        help="with --image as the first frame: give the whole clip the brightness and colours of that picture; the 2-step LoRA "
             "draws it a little warmer and harder (off by default)",
    )
    parser.add_argument(
        "--sharpen",
        type=_parse_sharpen,
        default=None,
        metavar="SHARE",
        help="add this share of the picture's finest detail once more while the mp4 is written, brightness only (0, the default: off). "
             "0.1 to 0.15 makes up for one forward less, 0.3 for what a continued clip (--context-video) loses against the clip before; "
             "the frames themselves are not changed. With --hold-tail the default is what the earlier clip was given",
    )
    parser.add_argument(
        "--ref-image",
        action="append",
        default=None,
        help="Ref2VA reference picture (repeatable; <Picture 1>, <Picture 2>, ... in order); needs the Ref2VA --transformer",
    )
    parser.add_argument(
        "--ref-video",
        action="append",
        default=None,
        help="Ref2VA reference video (repeatable; <Video 1>, ... in order, its sound as an <Audio j> of its own), "
        "decoded with ffmpeg at 24 fps and cut to the clip's length",
    )
    parser.add_argument(
        "--ref-video-size",
        choices=("canvas", "match"),
        default="canvas",
        help="reference video size: canvas (ComfyUI's: the 768-pixel canvas of its aspect ratio, its own size when "
        "smaller) or match (scaled down to the clip's area: about half the rows on a 480P clip)",
    )
    parser.add_argument(
        "--ref-audio",
        action="append",
        default=None,
        help="Ref2VA reference audio file (repeatable; <Audio 1>, ... in order), decoded with ffmpeg; on its own it "
        "makes an audio-only Ref2VA request (a voice reference for a sound-only clip)",
    )
    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="skip the video VAE entirely and write only the sound, as 16-bit WAV, to --output (which must end in "
        ".wav): for voice lines on a small canvas such as 32x32",
    )
    parser.add_argument(
        "--drive-audio",
        default=None,
        metavar="FILE",
        help="lock this recording into the clip: it is encoded once into the target audio rows, labelled clean at "
        "every step and never denoised, so the picture is generated to match it (lip-sync, singing). The mp4's "
        "sound is the recording itself at its own sample rate, cut or padded with silence to the clip. Give the "
        "same file as --ref-audio too to name it <Audio 1> in the prompt",
    )
    parser.add_argument(
        "--ref-image-size",
        choices=("match", "max"),
        default="match",
        help="reference picture size: match = scaled down to the canvas area (ComfyUI's default); max = up to a 2048 px short edge",
    )
    parser.add_argument(
        "--context-video",
        default=None,
        help="continue this clip: its last --context-frames frames (and its sound) are pinned at the head and cut off the output",
    )
    parser.add_argument(
        "--context-frames",
        type=int,
        default=22,
        help="frames of --context-video pinned at the head (17n+5: 5, 22, 39, 56)",
    )
    parser.add_argument(
        "--context-audio-frames",
        type=int,
        default=24,
        help="length of the --context-video audio window, in 24 fps frames, ending where the pinned frames end (0 = no audio)",
    )
    parser.add_argument(
        "--context-match-tone",
        action="store_true",
        help="with --context-video: ease the first 1.5 s in from the brightness and colours of the clip's last frame, so the join "
             "neither flashes nor gets darker (off by default)",
    )
    parser.add_argument(
        "--save-tail",
        default=None,
        metavar="PATH.safetensors",
        help="also save the end of this clip as the latent it was decoded from (last 22 frames and their sound), for --hold-tail",
    )
    parser.add_argument(
        "--hold-tail",
        default=None,
        metavar="PATH.safetensors",
        help="continue the clip this --save-tail file came from: its latent is this clip's start, held and not drawn again, "
        "and cut off the output. Same --resolution as that clip",
    )
    parser.add_argument(
        "--keep-adaln",
        action="store_true",
        help="keep the 13B adaln_proj resident instead of caching and dropping it",
    )
    parser.add_argument(
        "--stream-blocks",
        dest="stream_blocks",
        action="store_true",
        default=None,
        help="load one quantized DiT block at a time from safetensors",
    )
    parser.add_argument(
        "--no-stream-blocks",
        dest="stream_blocks",
        action="store_false",
        help="override the selected profile and keep DiT blocks resident when possible",
    )
    # --no-a ... --no-audio and --no-v ... --no-video were unrecognized before the --no- forms below; argparse
    # would now read them as abbreviations of those switches, so they stay errors that name the full flag.
    for short in ("--no-audio", "--no-video"):
        parser.add_argument(*(short[:end] for end in range(len("--no-a"), len(short) + 1)), action=_NotAnOption)
    # --no-s ... --no-stream- were unique abbreviations of --no-stream-blocks until --no-stream-mux existed.
    parser.add_argument(
        *("--no-stream-blocks"[:end] for end in range(len("--no-s"), len("--no-stream-b"))),
        dest="stream_blocks", action="store_false", default=argparse.SUPPRESS, help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--low-memory",
        dest="low_memory",
        action="store_true",
        default=None,
        help="stage text encoder, streamed DiT, video VAE and audio VAE",
    )
    parser.add_argument(
        "--no-low-memory",
        dest="low_memory",
        action="store_false",
        help="override the selected profile and use the legacy resident-load path",
    )
    parser.add_argument(
        "--text-encoder",
        default=None,
        help=f"H3 text encoder directory; --low-memory defaults to upstream full-precision weights and streams them layer-by-layer; may also be set with {TEXT_ENCODER_ENV_VAR}",
    )
    parser.add_argument(
        "--turbo-lora",
        default=None,
        help=f"MiniMax-H3 Turbo adapter file or native MLX adapter directory; may also be set with {TURBO_LORA_ENV_VAR}; use --steps 5 for 4 NFE",
    )
    parser.add_argument(
        "--turbo-lora-alpha",
        type=float,
        default=None,
        help="legacy PEFT training alpha; omit for native MLX adapters, which record alpha=rank",
    )
    parser.add_argument("--turbo-lora-scale", type=float, default=1.0, help="runtime multiplier for --turbo-lora")
    parser.add_argument(
        "--sigma-shift-video",
        "--video-shift",
        type=float,
        default=None,
        help="video scheduler shift override required by some Turbo adapters",
    )
    parser.add_argument(
        "--sigmas-video",
        type=_parse_sigmas,
        default=None,
        metavar="1,S2,S3,...",
        help="the picture's noise level at each forward, one by one and starting at 1, instead of the grid of --steps and "
        "--sigma-shift-video; sets --steps. The sound keeps its own grid (--sigma-shift-audio). Not with --refine-sigma",
    )
    parser.add_argument(
        "--sigma-shift-audio",
        "--audio-shift",
        type=float,
        default=None,
        help="audio scheduler shift override required by some Turbo adapters",
    )
    parser.add_argument(
        "--sound-lora",
        default=None,
        metavar="PATH",
        help="make the sound first, with this Turbo adapter (the native 4-step one) instead of --turbo-lora, next to a very "
        "small video that is dropped; the picture's forwards then follow it. For the 2-step adapter, whose own sound has a low "
        "rumble and loses words in long clips. Text and --image keyframe runs, not with --audio-extra-steps",
    )
    parser.add_argument(
        "--sound-steps",
        type=int,
        default=5,
        metavar="N",
        help="sigma points of --sound-lora, like --steps: 5 (default) is 4 forwards",
    )
    parser.add_argument(
        "--picture-prompt",
        default=None,
        metavar="TEXT",
        help="another prompt for the picture's forwards; the sound is made from the main one. The same text without the spoken "
        "words keeps the model from writing them into the picture as a subtitle. Needs --sound-lora",
    )
    parser.add_argument("--memory-limit-gb", type=float, default=16.0, help="MLX allocation guideline for --low-memory")
    parser.add_argument(
        "--memory-pressure-guard",
        action="store_true",
        help="experimental disabled-by-default guard: zero MLX cache, set memory/wired limits, and drain caches at stage boundaries",
    )
    parser.add_argument(
        "--vision-encoder",
        default=None,
        help="text-encoder directory that holds the Qwen3-VL vision tower for --image keyframes with --low-memory "
        "(default <checkpoint>/text_encoder; a 4-bit --text-encoder build has none)",
    )
    parser.add_argument(
        "--video-vae-dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="video VAE decode precision; bfloat16 halves its 10.4 GB of weights (the released weights are float32)",
    )
    parser.add_argument(
        "--video-vae-cache-mb",
        type=float,
        default=0.0,
        help="let MLX recycle up to this many MB of freed buffers during the video VAE decode, even when "
        "--low-memory has set the cache limit to 0 (bit-identical output; emptied when the decode ends; "
        "0 = off; the measured knee is 256 for a bfloat16 decode, 512 for float32)",
    )
    parser.add_argument(
        "--video-vae-encode-cache-mb",
        type=float,
        default=0.0,
        help="the same for the encodes of keyframes, reference pictures and videos, and the tail of an extended clip "
        "(same output; emptied when they are done, before the DiT loads; 0 = off; like --video-vae-cache-mb it only "
        "acts where the cache limit is lower, as --low-memory sets it)",
    )
    parser.add_argument(
        "--video-vae-encode-matmul",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="the same encodes with their convolutions as float16 matrix products (Winograd where the stride is 1), about five "
        "times as fast on an M6. Not bit-identical: the latent moves by a few 1e-3 of its spread, less than a sixth of the noise "
        "that its own posterior adds",
    )
    parser.add_argument(
        "--video-vae-decoder",
        default=None,
        help="decode with this pruned ViT decoder instead of the released 36-block one, e.g. LightVAE-Lite's "
        "lightvae-lite-h3-decoder.safetensors (12 blocks, diffusers naming; not the reference decoder)",
    )
    parser.add_argument(
        "--audio-loudness-lufs",
        type=float,
        default=None,
        help="apply one static gain to the decoded audio, before its [-1, 1] clamp, so its integrated loudness "
        "(ITU-R BS.1770) is this many LUFS, e.g. -16 (default: off, audio as decoded)",
    )
    parser.add_argument(
        "--audio-true-peak-db",
        type=float,
        default=-1.0,
        help="with --audio-loudness-lufs: lower the gain so the 4x-oversampled true peak stays at or below this (dBTP)",
    )
    parser.add_argument(
        "--audio-loudness-max-gain-db",
        type=float,
        default=None,
        help="with --audio-loudness-lufs: raise a quiet clip by at most this many dB, e.g. 20, because its noise floor "
        "rises by the same gain; the clip then stays below the loudness target (default: no limit)",
    )
    # --audio-l to --audio-loudness- were abbreviations of --audio-loudness-lufs until --audio-loudness-max-gain-db.
    parser.add_argument(
        *("--audio-loudness-"[:end] for end in range(len("--audio-l"), len("--audio-loudness-") + 1)),
        dest="audio_loudness_lufs",
        type=float,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--video-vae-fast-qk-norm",
        action="store_true",
        help="fused mx.fast.rms_norm for the video VAE decoder's Q/K norm (not bit-identical: in bfloat16 "
        "~7 elements per million of the normed Q/K differ by 1 ulp; in float32 about half by up to 6 ulp)",
    )
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg executable used for MP4 muxing; may be repo-local or an absolute path")
    parser.add_argument("--require-muxed-mp4", action="store_true", help="fail instead of writing frames+WAV fallback if MP4 muxing fails")
    parser.add_argument(
        "--ai-label",
        action="store_true",
        # absent from the namespace unless given, so every existing command line parses exactly as before
        default=argparse.SUPPRESS,
        help="mark the finished file as AI-generated: 'AI-generated (MiniMax H3)' as the MP4 comment plus XMP with the "
        "IPTC digital source type (WAV: an INFO comment), also in the WAV beside the MP4; with --drive-audio that "
        "WAV is your own recording and is not marked. Pictures and sound stay the same, only container bytes change",
    )
    parser.add_argument(
        "--block-cache",
        dest="block_cache",
        action="store_true",
        default=None,
        help="reuse trailing-block residuals on eligible denoising steps",
    )
    parser.add_argument(
        "--stream-block-group-size",
        type=int,
        default=1,
        help=(
            "opt-in streamed DiT residency group size; 1 preserves the default one-block-at-a-time loader"
        ),
    )
    parser.add_argument(
        "--no-block-cache",
        dest="block_cache",
        action="store_false",
        help="override the selected profile and disable residual block cache",
    )
    parser.add_argument("--block-cache-threshold", type=float, default=0.12, help="maximum adjacent sigma delta for block-cache reuse")
    parser.add_argument("--block-cache-depth", type=float, default=0.75, help="fraction of trailing transformer blocks served from cache")
    parser.add_argument("--block-cache-max-consecutive", type=int, default=2, help="maximum cached steps before a forced full refresh")
    parser.add_argument(
        "--cache-text-conditioning",
        action="store_true",
        help="experimental disabled-by-default candidate: precompute refined text rows once per run",
    )
    parser.add_argument(
        "--forward-profile-json",
        default=None,
        help=(
            "disabled-by-default profiling output path; when set, generation records synchronized "
            "load/DiT component/VAE/media timings as JSON"
        ),
    )
    overhead = parser.add_argument_group("overhead stages (opt-in, bit-identical outputs)")
    overhead.add_argument(
        "--text-encoder-fast-stream", action="store_true",
        help="low-memory text encoder: MLX lazy loader + async read-ahead of the next layers (same bytes, same graph)",
    )
    overhead.add_argument(
        "--text-encoder-prefetch-layers", type=int, default=2, metavar="N",
        help="layers read ahead by --text-encoder-fast-stream (each ~0.27 GB at 4-bit; default 2: 8 and 16 measured no faster)",
    )
    overhead.add_argument(
        "--adaln-disk-cache", default=None, metavar="DIR",
        help="store/load the exact AdaLN modulation table keyed by DiT weights, LoRA and timestep table",
    )
    overhead.add_argument(
        "--video-vae-decoder-only", action="store_true",
        help="decode path loads the video VAE without its encoder (never used by decode)",
    )
    overhead.add_argument(
        "--video-vae-param-cache", default=None, metavar="DIR",
        help="store/load the decode video VAE's loaded (cast, channels-last) parameters verbatim",
    )
    overhead.add_argument(
        "--decode-audio-first", action="store_true",
        help="low-memory decode: audio first while a thread warms the video VAE file into the page cache",
    )
    overhead.add_argument(
        "--audio-fast-activation", action=argparse.BooleanOptionalAction, default=False,
        help="audio decode: bit-identical Metal kernels for the anti-aliased SnakeBeta activations (self-checked once per process)",
    )
    overhead.add_argument(
        "--warm-video-vae", nargs="?", type=float, const=0.8, default=None, metavar="FRACTION",
        help="low-memory: read the video VAE file into the page cache once the last DiT forward has loaded FRACTION of its blocks (default 0.8)",
    )
    overhead.add_argument(
        "--stream-mux", action=argparse.BooleanOptionalAction, default=False,
        help="low-memory A/V output: decode audio first, start ffmpeg, and stream each finished video chunk into it (same argv, same bytes)",
    )
    parser.add_argument(
        "--video-vae-tight-tiles", action="store_true",
        help="experimental decoder-only tile fitting with the same tile count and minimum overlap",
    )
    parser.add_argument(
        "--video-vae-decode-overlap", type=int, default=None, metavar="PIXELS",
        help="experimental decoder tile overlap in pixels, a multiple of 16 from 16 to 240 (default 64)",
    )
    parser.add_argument(
        "--video-vae-w8a8", choices=("off", "ffn", "all", "fused"), default="off",
        help="video VAE decoder projections as W8A8 Hadamard int8 GEMMs on the matrix units, converted from the "
        "loaded weights: ffn = ff.w1/ff.w2, all = also attention qkv/out, fused = all plus norms/bias/residual/"
        "Q/K norm+rotary fused around the GEMMs (default off)",
    )
    parser.add_argument(
        "--video-vae-batch-tiles", type=int, default=1, metavar="N",
        help="decode up to N spatial tiles of a clip as one batch (default 1; same output with --video-vae-w8a8 "
        "fused; on the float path slower on an M6 at 864x480)",
    )
    parser.add_argument(
        "--video-vae-no-block-eval", action=argparse.BooleanOptionalAction, default=False,
        help="run the ViT video decoder's blocks as one graph per tile instead of one evaluation per block (same "
        "output; default off; the --no- form turns it off after --preset)",
    )
    parser.add_argument(
        "--video-vae-gemm-tile", default=None, metavar="SPEC",
        help="int8 GEMM tile for the fused W8A8 video decoder only: off | default | TM/TN/NSG/SWZ | "
        "qkv:T,out:T,w1:T,w2:T (overrides --w8a8-tile there; same output bits; default off)",
    )
    parser.add_argument(
        "--video-vae-one-pass-kernels", action=argparse.BooleanOptionalAction, default=False,
        help="fused W8A8 video decoder only: rotate-and-quantize each row in one read and move Q/K rows 16 bytes at a "
        "time (same output bits; default off)",
    )
    parser.add_argument(
        "--video-vae-gpu-post", action=argparse.BooleanOptionalAction, default=False,
        help="convert the decoded frames to uint8 on the GPU: the same float32 operations, byte-identical frames, a "
        "quarter of the bytes copied back (default off)",
    )
    parser.add_argument(
        "--dump-video-latent", default=None, metavar="PATH.npy",
        help="save the final VAE-space video latent (float32 .npy) right before decoding (diagnostic, default off)",
    )
    parser.add_argument(
        "--video-vae-rope-cache", action="store_true",
        help="reuse decoder rotary embeddings for matching tile shapes within one decode (default off)",
    )
    parser.add_argument(
        "--video-vae-stage-profile", action="store_true",
        help="diagnostic decoder stage timings; requires --forward-profile-json; synchronizes and is not headline timing",
    )
    parser.add_argument(
        "--dense-dequant-profile",
        choices=DENSE_DEQUANT_PROFILE_CHOICES,
        default="off",
        help=(
            "disabled-by-default dense-dequant profile: qkv-only-tiled enables only transient "
            "tiled attention qkv_proj; ffn-fc2-tiled enables only transient tiled mlp.fc2 "
            "(tile size defaults to 1024); qkv-fc2-out-* are rejected-for-default provenance "
            "profiles that also choose one attention out_proj path"
        ),
    )
    parser.add_argument(
        "--attention-qkv-tile-size",
        type=int,
        default=2048,
        help="output rows per transient dense-dequant tile for attention qkv_proj when --dense-dequant-profile is enabled",
    )
    parser.add_argument(
        "--ffn-fc2-tile-size",
        type=int,
        default=1024,
        help="output rows per transient dense-dequant tile for mlp.fc2 when --dense-dequant-profile is enabled",
    )
    parser.add_argument(
        "--w8a8-weights",
        default=None,
        help=(
            "directory written by scripts/convert_int8_w8a8.py: streamed blocks found there run "
            "qkv/out/fc1/fc2 as int8 x int8 on the GPU matrix units (Hadamard-rotated, per-token "
            "activations); other blocks keep the checkpoint path. Needs --stream-blocks or --low-memory. "
            "Off by default"
        ),
    )
    parser.add_argument(
        "--w8a8-capture",
        default=None,
        help=(
            "directory: record real inputs of qkv/out/fc1/fc2 for --w8a8-capture-blocks at "
            "--w8a8-capture-calls (.npy rows + metrics.jsonl with current vs W8A8 error); streamed blocks only"
        ),
    )
    parser.add_argument("--w8a8-capture-blocks", default="0,25,49", help="blocks for --w8a8-capture")
    parser.add_argument(
        "--w8a8-capture-calls",
        default="0,3",
        help="which runs of each captured block to record (0 = first forward pass)",
    )
    parser.add_argument("--w8a8-capture-rows", type=int, default=2048, help="token rows kept per record")
    parser.add_argument(
        "--fc2-split-k",
        type=int,
        default=0,
        help=(
            "split the quantized mlp.fc2 matmul into this many input-feature chunks and sum them "
            "(0 = one call, the default; 4 is fastest on M6; output differs by bf16 partial-sum rounding)"
        ),
    )
    parser.add_argument(
        "--sdpa-serial-heads",
        type=int,
        default=1,
        help=(
            "attention heads per SDPA call, run one group after another so each group's K/V stays in "
            "the GPU cache (same output; default 1, fastest on Apple M6; 0 = one call over all heads)"
        ),
    )
    # --sdpa-s ... --sdpa-serial-head were unique abbreviations of --sdpa-serial-heads until
    # --sdpa-serial-heads-min-rows existed; these hidden spellings keep them working.
    parser.add_argument(
        *("--sdpa-serial-heads"[:end] for end in range(len("--sdpa-s"), len("--sdpa-serial-heads"))),
        dest="sdpa_serial_heads", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--w8a8-fused-residual",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --w8a8-weights, a Turbo LoRA and --lora-fused-residual: the out / fc2 GEMM epilogue does the gated "
        "residual, so the projection output is never written and read back (same output; default off; the --no- "
        "form turns it off after --preset)",
    )
    parser.add_argument(
        "--w8a8-fused-swiglu-quant",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --w8a8-fused-residual and --lora-fused-swiglu: the LoRA SwiGLU and fc2's int8 quantization in one "
        "kernel, so the SwiGLU output is never read back (same output; default off)",
    )
    parser.add_argument(
        "--w8a8-fused-adaln-quant",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --w8a8-weights and --adaln-affine-metal: the AdaLN affine and the next projection's int8 "
        "quantization (qkv, fc1) in one kernel (same output; default off)",
    )
    parser.add_argument(
        "--sdpa-serial-heads-min-rows",
        type=int,
        default=0,
        metavar="N",
        help="with --sdpa-serial-heads > 0: below N packed rows run one SDPA call over all heads instead (same output; "
        "Apple M6: one call is faster below about 8,000 rows; default 0 = serial at every size)",
    )
    parser.add_argument(
        "--lora-fused-swiglu",
        action="store_true",
        help="with a Turbo LoRA: one Metal pass for silu(gate + gate_delta) * (value + value_delta) "
        "(bit-identical output; off by default)",
    )
    parser.add_argument(
        "--lora-fused-residual",
        action="store_true",
        help="with a Turbo LoRA: one Metal pass for x + gate[row] * (proj + lora_delta) at both block residuals "
        "(bit-identical output; off by default)",
    )
    parser.add_argument(
        "--base-fused-kernels",
        default="off",
        metavar="LIST",
        help="without a LoRA: fused Metal kernels for the DiT blocks, as the --lora-fused-* and --w8a8-fused-* ones do "
        "with a Turbo LoRA. all, off (default) or a comma-separated list of qkv, swiglu, residual, w8a8-residual, "
        "w8a8-swiglu-quant; the w8a8-* ones need --w8a8-weights (same output)",
    )
    parser.add_argument(
        "--adaln-affine-metal",
        action="store_true",
        help="one Metal pass for the AdaLN gather + affine after each block norm, also with a Turbo LoRA "
        "(bit-identical output; off by default)",
    )
    parser.add_argument(
        "--dit-cache-mb",
        type=float,
        default=0.0,
        help="MLX buffer cache kept during DiT forwards on the low-memory route (MB; 0 = off): recycles "
        "intermediates across ops and blocks instead of fresh allocations (same output; up to that much "
        "extra resident memory)",
    )
    parser.add_argument(
        "--dit-resident-gb",
        type=float,
        default=0.0,
        help="streamed blocks: keep each block's loaded weights after its first forward, up to this many GB, so "
        "later forwards reuse them instead of reading the checkpoint again (same output; 0 = off). For short "
        "sequences over few forwards, e.g. voice lines, on a Mac with the memory for it",
    )
    parser.add_argument(
        "--w8a8-prefetch",
        action="store_true",
        help="with --w8a8-weights and streamed blocks: load the next block's converted projections while the "
        "current block runs (same output; one extra block, ~385 MB, resident; off by default)",
    )
    parser.add_argument(
        "--w8a8-tile",
        default=None,
        metavar="TM/TN/NSG/SWZ",
        help="with --w8a8-weights: one int8 GEMM tile for every W8A8 projection (same output bits; Apple M6 fox fast "
        "path 95.8 -> 92.6 s with 128/64/4/2; default: the per-shape choice)",
    )
    parser.add_argument(
        "--w8a8-fc2-split-k",
        type=int,
        default=0,
        metavar="S",
        help="with --w8a8-weights: run fc2 as S K-slices plus one exact reduction (2 or 4; same output bits; Apple M6 "
        "fc2 1.6x at 15k rows; default 0 = one pass)",
    )
    # --w8a8-f was the unique abbreviation of --w8a8-fc2-split-k until the --w8a8-fused-* switches existed.
    parser.add_argument(
        "--w8a8-f", dest="w8a8_fc2_split_k", type=int, default=argparse.SUPPRESS, metavar="S", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--lora-fused-qkv",
        action="store_true",
        help="with a Turbo LoRA: one Metal pass for the q/k/v LoRA adds, q/k RMSNorm, RoPE and the SDPA layout "
        "(bit-identical output; off by default)",
    )
    parser.add_argument(
        "--sdpa-out-concat",
        action="store_true",
        help="serial-head SDPA: concatenate head outputs straight into the out-projection row layout "
        "(one copy instead of two; bit-identical output; off by default)",
    )
    parser.add_argument(
        "--attention-out-tile-size",
        type=int,
        default=2048,
        help="output rows per transient dense-dequant tile for attention out_proj in the tiled-out profile",
    )
    return parser


ENV_FOR_DEST = {
    "checkpoint": CHECKPOINT_ENV_VAR,
    "transformer": TRANSFORMER_ENV_VAR,
    "text_encoder": TEXT_ENCODER_ENV_VAR,
    "turbo_lora": TURBO_LORA_ENV_VAR,
}
_META_DESTS = frozenset({"preset", "models_dir", "print_argv", "print_argv_json"})


class _NotAnOption(argparse.Action):
    """A hidden spelling that stays an error instead of becoming an abbreviation of a newer flag."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, argparse.SUPPRESS, nargs=0, default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    def __call__(self, parser, namespace, values, option_string=None):
        full = [option for action in parser._actions if not isinstance(action, _NotAnOption)
                for option in action.option_strings if option.startswith(option_string)]
        hint = (f"the only option that starts like this is {full[0]}; type it in full" if len(full) == 1
                else f"options that start like this: {', '.join(full)}; type one in full")
        parser.error(f"unrecognized arguments: {option_string} ({hint})")


@dataclass
class ResolvedCommand:
    """The command that runs once --preset and the environment are applied (what --print-argv shows)."""

    argv: list[str]
    preset: str | None = None
    models_dir: str | None = None
    replaced: list[str] = field(default_factory=list)  # preset flags your own flags replaced
    chip: str | None = None  # with --preset: the chip the per-chip flags were picked for
    chip_flags: list[tuple[str, str | None]] = field(default_factory=list)  # (flag, value or None) per chip flag
    from_env: dict[str, str] = field(default_factory=dict)  # flag -> environment variable it came from
    cell: cli_presets.FastCell | None = None  # with --preset: the measured cell the request falls in
    explicit: frozenset[str] = frozenset()  # with --preset: the destinations your own command line set

    @property
    def command(self) -> str:
        return shlex.join(["minimax-h3-generate", *self.argv])

    @property
    def cell_evidence(self) -> list[str] | None:
        """The cell's 24 GB records, or None once your command line sets anything beyond the prompt, the output,
        --models-dir, the canvas and length the cell was picked by, the keyframes and the print flags, or the
        environment supplies a model path: the records measured the preset's own command."""

        if self.cell is None or self.from_env or self.explicit - _CELL_EVIDENCE_DESTS:
            return None
        return list(self.cell.evidence)


# What a caller may set and still run the command a cell's records measured (allowlist; every other flag drops them).
_CELL_EVIDENCE_DESTS = frozenset({
    "prompt", "output", "preset", "models_dir", "print_argv", "print_argv_json",
    "resolution", "width", "height", "duration",  # the cell's canvas and length, checked to be covered
    "image", "anchor",  # the cell's keyframes, checked to match its mode
})


def _explicit_dests(parser: argparse.ArgumentParser, tokens: list[str]) -> set[str]:
    """Destinations the command line sets itself: parse again with every default suppressed."""

    for action in parser._actions:
        if action.dest != "help":
            action.default = argparse.SUPPRESS
    return set(vars(parser.parse_args(tokens)))


def _drop_options(parser: argparse.ArgumentParser, tokens: list[str], dests: frozenset[str]) -> list[str]:
    """Remove the options for ``dests`` (and their values) from ``tokens``, matching them as argparse does.

    ``tokens`` already parsed cleanly, so a long token is an option exactly when it names one or is the
    unique prefix of one (``allow_abbrev``). Everything after a bare ``--`` is positional.
    """

    by_string = {option: action for action in parser._actions for option in action.option_strings}
    longs = [option for option in by_string if option.startswith("--")]
    kept: list[str] = []
    skip_value = False
    for index, token in enumerate(tokens):
        if skip_value:
            skip_value = False
            continue
        if token == "--":
            kept.extend(tokens[index:])
            break
        action = None
        if token.startswith("--") and len(token) > 2:
            name, sep, _ = token.partition("=")
            action = by_string.get(token) or (by_string.get(name) if sep else None)
            if action is None:
                matches = [option for option in longs if option.startswith(name)]
                action = by_string[matches[0]] if len(matches) == 1 else None
        if action is not None and action.dest in dests:
            skip_value = action.nargs != 0 and "=" not in token
            continue
        kept.append(token)
    return kept


def resolve_args(
    argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None
) -> tuple[argparse.Namespace, ResolvedCommand | None]:
    """Parse a command line; with --preset, expand it first. Returns the namespace and, with --preset or a
    --print-argv flag, the resolved command (otherwise None).

    Without --preset the namespace is exactly what this CLI produced before presets existed. With one, the preset's
    flags go in front of yours and every preset flag whose setting you gave is left out, so yours win; model paths
    from MINIMAX_H3_CHECKPOINT and friends come before the preset's. The result is parsed and checked like any
    hand-written command.
    """

    tokens = list(sys.argv[1:] if argv is None else argv)
    env_map = os.environ if env is None else env
    parser = build_parser()
    args = parser.parse_args(tokens)
    if args.print_argv and args.print_argv_json:
        parser.error("use one of --print-argv and --print-argv-json")
    printing = args.print_argv or args.print_argv_json
    if args.preset is None:
        if args.models_dir is not None:
            parser.error("--models-dir only applies with --preset; without one, pass each model path")
        _validate(parser, args, env_map)
        if not printing:
            return args, None
        explicit = _explicit_dests(build_parser(), tokens)
        resolved = ResolvedCommand(argv=[])
        for dest, variable in ENV_FOR_DEST.items():
            if dest not in explicit and env_map.get(variable):
                flag = "--" + dest.replace("_", "-")
                resolved.argv += [flag, env_map[variable]]
                resolved.from_env[flag] = variable
        resolved.argv += _drop_options(parser, tokens, _META_DESTS)
        return args, resolved

    name = args.preset
    explicit = _explicit_dests(build_parser(), tokens)
    models_dir = os.path.expanduser(args.models_dir) if args.models_dir else cli_presets.DEFAULT_MODELS_DIR
    dest_of = {option: action.dest for action in parser._actions for option in action.option_strings}
    canvas_given = bool({"resolution", "width", "height"} & explicit)
    cell = _preset_cell(parser, args, name, explicit, canvas_given)
    chip = cli_presets.host_chip()
    resolved = ResolvedCommand(argv=[], preset=name, models_dir=models_dir, chip=chip, cell=cell,
                               explicit=frozenset(explicit))
    per_chip = {flag for flag, _ in cli_presets.CHIP_FLAGS.get(chip or "", ())}
    # a preset flag goes too when your own flags take away what it needs: the SwiGLU quantization needs the fused
    # residual, and some video decoder switches were only shown to give the same bytes with the preset's decoder settings
    unmet = set()
    if "w8a8_fused_residual" in explicit and not args.w8a8_fused_residual:
        unmet.add("w8a8_fused_swiglu_quant")
    if any(dest_of[flag] in explicit and str(getattr(args, dest_of[flag])) != cli_presets.preset_default(name, flag)
           for flag in cli_presets.DECODER_CHECKED_WITH):
        unmet |= {dest_of[flag] for flag in cli_presets.DECODER_SWITCHES}
    if args.sound_lora:  # it takes the place of the extra step
        unmet |= {"audio_extra_steps", "audio_extra_context"}
    if args.sigmas_video is not None:  # it gives the number of steps and the picture's schedule
        unmet |= {"steps", "sigma_shift_video"}
    if args.audio_extra_steps:  # and the other way round
        unmet.add("sound_lora")
    for flag, value in cli_presets.preset_flags(name, models_dir, chip, cell):
        dest = dest_of[flag]
        if dest in explicit or dest in unmet or (dest == "resolution" and canvas_given):
            resolved.replaced.append(flag)
            continue
        if flag in per_chip:
            resolved.chip_flags.append((flag, value))
        env_var = ENV_FOR_DEST.get(dest)
        if env_var and env_map.get(env_var):
            value = env_map[env_var]
            resolved.from_env[flag] = env_var
        resolved.argv += [flag] if value is None else [flag, value]
    resolved.argv += _drop_options(parser, tokens, _META_DESTS)

    print_argv, print_argv_json = args.print_argv, args.print_argv_json
    parser = build_parser()
    args = parser.parse_args(resolved.argv)
    args.preset, args.models_dir = name, models_dir
    args.print_argv, args.print_argv_json = print_argv, print_argv_json
    _check_preset_scope(parser, args, name)
    _validate(parser, args, env_map)
    return args, resolved


def _canvas_of(args: argparse.Namespace) -> tuple[int | None, int | None]:
    return tuple(args.resolution) if args.resolution is not None else (args.width, args.height)


def _refuse_cell(
    parser: argparse.ArgumentParser, args: argparse.Namespace, name: str, mode: str | None,
    canvas: tuple[int | None, int | None], frames: int,
) -> None:
    """parser.error naming the first axis no measured cell of preset ``name`` covers."""

    problem = cli_presets.cell_problem(name, mode, args.anchor, canvas, frames)
    if problem is not None:
        axis, value = problem
        if axis == "mode":  # a picture came with it
            way_out = ("its 2-step LoRA does not keep the person in a picture. For a clip from a picture run without --preset, "
                       "with the flags in docs/quality.md, \"Clips that start from a picture\"")
        else:
            way_out = f"take the command from --preset {name} --print-argv without your size, length or images, then edit it"
            if cli_presets.preset_default(name, "--draft-resolution") == cli_presets.preset_default(name, "--resolution"):
                way_out += ("; for another size set --resolution and --draft-resolution both to it, since a smaller draft can "
                            "leave dots on faces")
        parser.error(f"{name} has no 24 GB measurement for {axis}={value}; {way_out}")


def _preset_cell(
    parser: argparse.ArgumentParser, args: argparse.Namespace, name: str, explicit: set[str], canvas_given: bool
) -> cli_presets.FastCell:
    """The measured cell for the caller's own canvas, length and keyframes (the preset's where none is given);
    refuses any other combination before the preset expands. A bad value gets the CLI's own error first."""

    _check_duration_and_aspect(parser, args)
    if "aspect" in explicit:
        parser.error(f"--preset {name} takes its canvas from --resolution; drop --aspect and give --resolution WxH")
    _check_keyframes(parser, args)
    if canvas_given:
        canvas = _canvas_of(args)
    else:
        width, height = cli_presets.preset_default(name, "--resolution").split("x")
        canvas = (int(width), int(height))
    duration = args.duration if "duration" in explicit else float(cli_presets.preset_default(name, "--duration"))
    frames = cli_presets.frames_for(duration)
    mode = cli_presets.mode_for(args.anchor, bool(args.image))
    _refuse_cell(parser, args, name, mode, canvas, frames)
    return cli_presets.find_cell(name, mode, canvas, frames)


def _check_preset_scope(parser: argparse.ArgumentParser, args: argparse.Namespace, name: str) -> None:
    """Refuse settings the preset was not measured with, saying how to get them instead."""

    without = f"or run without --preset: take the full command from `--preset {name} --print-argv` and edit it"
    mode = cli_presets.mode_for(args.anchor, bool(args.image))
    _refuse_cell(parser, args, name, mode, _canvas_of(args), cli_presets.frames_for(args.duration))
    given = [flag for flag, on in (
        ("--ref-image", args.ref_image), ("--ref-video", args.ref_video),
        ("--ref-audio", args.ref_audio), ("--context-video", args.context_video),
    ) if on]
    if given:
        remove = [flag for flag, _ in cli_presets.PRESETS[name]
                  if flag.startswith(("--draft-", "--audio-extra-", "--sound-lora"))]
        parser.error(
            f"--preset {name} takes no references or context clip ({', '.join(given)} given). "
            f"Drop {', '.join(given)}, {without} and remove {', '.join(remove)}"
        )
    if args.drive_audio or args.audio_only:
        flag = "--drive-audio" if args.drive_audio else "--audio-only"
        parser.error(f"--preset {name} makes a clip with its own sound; drop {flag}, {without}")
    if args.block_cache:
        parser.error(
            f"--preset {name} runs with --no-block-cache: the residual block cache approximates DiT blocks and "
            "lowers quality. Drop --block-cache"
        )


def parse_args(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None) -> argparse.Namespace:
    return resolve_args(argv, env=env)[0]


def _check_duration_and_aspect(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.duration > 0:  # NaN too
        parser.error("--duration must be positive")
    if not math.isfinite(args.duration * 24):  # inf, or so long that its frame count overflows
        parser.error("--duration is too large")
    if args.aspect[0] <= 0 or args.aspect[1] <= 0:
        parser.error("--aspect values must be positive")


def _check_keyframes(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """One --anchor per --image, and no --anchor without one."""

    if args.anchor and not args.image:
        parser.error("--anchor needs --image")
    if args.image and len(args.anchor or ()) != len(args.image):
        parser.error(f"--anchor must be given once per --image ({len(args.image)} images, {len(args.anchor or ())} anchors)")
    if args.picture_match_tone and (args.anchor or ())[:1] != ["first"]:
        parser.error("--picture-match-tone needs --image with --anchor first before any other")


def _picture_draft_note(args: argparse.Namespace) -> str | None:
    """What to say about a smaller draft that spoils a clip with a first or last picture; ``None`` when there is nothing to say."""

    if not args.image or args.draft_resolution in (None, (args.width, args.height)) or args.draft_upsample == "learned":
        return None
    return (f"note: with --image, --draft-upsample {args.draft_upsample} draws second outlines or lines over the whole picture; "
            "use learned, with a draft of 2/3 of each side")


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace, env: Mapping[str, str]) -> None:
    """Fill environment and --profile defaults and check the combination (the CLI's checks before --preset)."""

    if args.base_fused_kernels != "off":
        from minimax_h3_mlx.base_fused import base_fused_choice

        try:
            base_fused_choice(args.base_fused_kernels, w8a8=bool(args.w8a8_weights))
        except ValueError as exc:
            parser.error(str(exc))
    if args.video_vae_stage_profile and not args.forward_profile_json:
        parser.error("--video-vae-stage-profile requires --forward-profile-json")
    if args.video_vae_stage_profile and args.video_vae_w8a8 != "off":
        parser.error("--video-vae-stage-profile profiles the float decoder path; it cannot be combined with --video-vae-w8a8")
    if args.video_vae_batch_tiles < 1:
        parser.error("--video-vae-batch-tiles must be >= 1")
    if args.video_vae_gemm_tile == "off":
        args.video_vae_gemm_tile = None
    if args.video_vae_gemm_tile:
        from minimax_h3_mlx.vae_w8a8 import parse_gemm_tile

        try:
            parse_gemm_tile(args.video_vae_gemm_tile)
        except ValueError as exc:
            parser.error(str(exc))
        if args.video_vae_w8a8 != "fused":
            parser.error("--video-vae-gemm-tile applies to --video-vae-w8a8 fused")
    if args.video_vae_one_pass_kernels and args.video_vae_w8a8 != "fused":
        parser.error("--video-vae-one-pass-kernels applies to --video-vae-w8a8 fused")
    if args.w8a8_fused_swiglu_quant and not args.w8a8_fused_residual:
        parser.error("--w8a8-fused-swiglu-quant needs --w8a8-fused-residual")
    if args.video_vae_decode_overlap is not None:
        value = args.video_vae_decode_overlap
        if value <= 0 or value >= 256 or value % 16:
            parser.error("--video-vae-decode-overlap must be a positive multiple of 16 below 256")
    env_map = env

    if args.checkpoint is None:
        args.checkpoint = env_map.get(CHECKPOINT_ENV_VAR)
    if args.transformer is None:
        args.transformer = env_map.get(TRANSFORMER_ENV_VAR)
    if args.text_encoder is None:
        args.text_encoder = env_map.get(TEXT_ENCODER_ENV_VAR)
    if args.turbo_lora is None:
        args.turbo_lora = env_map.get(TURBO_LORA_ENV_VAR)

    preset = PROFILE_PRESETS[args.profile]
    if args.sigmas_video is not None:
        if args.sigma_shift_video is not None or args.refine_sigma is not None:
            parser.error("--sigmas-video gives every noise level of the picture: no --sigma-shift-video and no --refine-sigma")
        points = len(args.sigmas_video) + 1
        if args.steps not in (None, points):
            parser.error(f"--sigmas-video has {points - 1} noise levels, one per forward: --steps must be {points}, or left out")
        args.steps = points
    if args.steps is None:
        args.steps = preset.steps_sigma_points
    if args.low_memory is None:
        args.low_memory = preset.low_memory
    if args.stream_blocks is None:
        args.stream_blocks = preset.stream_blocks
    if args.block_cache is None:
        args.block_cache = preset.block_cache

    if args.checkpoint is None or not str(args.checkpoint).strip():
        parser.error(f"--checkpoint is required (or set {CHECKPOINT_ENV_VAR}); no local model path is assumed")
    try:
        generation_schedule_contract(int(args.steps))
    except ValueError as exc:
        parser.error(str(exc))
    _check_duration_and_aspect(parser, args)
    if args.resolution is not None:
        if args.width is not None or args.height is not None:
            parser.error("--resolution cannot be combined with --width or --height; use one canvas override surface")
        args.width, args.height = args.resolution
    if (args.ref_image or args.ref_video or args.ref_audio or args.context_video) and args.image:
        parser.error("--image keyframes cannot be combined with --ref-image / --ref-video / --ref-audio / --context-video")
    if args.audio_only:
        if Path(args.output).suffix.lower() != ".wav":
            parser.error("--audio-only writes a WAV: --output must end in .wav")
        if args.drive_audio or args.context_video:
            parser.error("--audio-only cannot be combined with --drive-audio or --context-video")
    if getattr(args, "ai_label", False) and not args.audio_only and \
            Path(args.output).suffix.lower() not in (".mp4", ".mov", ".m4v"):
        parser.error("--ai-label writes the label into MP4/MOV files: --output must end in .mp4, .mov or .m4v")
    if args.drive_audio:
        if args.context_video:
            parser.error("--drive-audio cannot be combined with --context-video")
        if args.audio_extra_steps or args.refine_sigma is not None:
            parser.error("--drive-audio is the finished sound: no --audio-extra-steps and no --refine-sigma")
        if Path(args.output).suffix.lower() != ".mp4":
            parser.error("--drive-audio writes an mp4: --output must end in .mp4")
    if args.context_video and (args.context_frames % 17 != 5):
        parser.error("--context-frames must be 17n+5 (5, 22, 39, 56)")
    if args.context_match_tone and not args.context_video:
        parser.error("--context-match-tone needs --context-video")
    if args.hold_tail:
        if args.context_video or args.image or args.drive_audio or args.audio_only or args.draft_resolution is not None:
            parser.error("--hold-tail cannot be combined with --context-video, --image, --drive-audio, --audio-only or --draft-resolution")
        if args.audio_loudness_lufs is not None:
            parser.error("--hold-tail keeps the gain of the clip it continues: no --audio-loudness-lufs")
    if args.save_tail and args.audio_only:
        parser.error("--save-tail needs a picture: not with --audio-only")
    if args.save_tail and Path(args.save_tail).suffix != ".safetensors":  # mlx would add it to any other name
        parser.error("--save-tail writes a safetensors file: the name must end in .safetensors")
    if args.context_audio_frames < 0:
        parser.error("--context-audio-frames must be non-negative")
    if args.audio_extra_steps < 0:
        parser.error("--audio-extra-steps must be >= 0")
    if args.audio_extra_steps and args.refine_sigma is not None:
        parser.error("--audio-extra-steps cannot be combined with --refine-sigma")
    if args.sound_lora:
        for flag, on in (("--ref-image / --ref-video / --ref-audio", args.ref_image or args.ref_video or args.ref_audio),
                         ("--context-video", args.context_video), ("--hold-tail", args.hold_tail),
                         ("--drive-audio", args.drive_audio), ("--audio-only", args.audio_only),
                         ("--audio-extra-steps", args.audio_extra_steps), ("--refine-sigma", args.refine_sigma is not None)):
            if on:
                parser.error(f"--sound-lora cannot be combined with {flag}")
        if args.sound_steps < 2:
            parser.error("--sound-steps must be at least 2")
        if not args.turbo_lora or not (args.low_memory or args.stream_blocks):
            parser.error("--sound-lora needs --turbo-lora for the picture and a streamed transformer (--low-memory or --stream-blocks)")
    if args.picture_prompt is not None:
        if not args.sound_lora:
            parser.error("--picture-prompt needs --sound-lora: the sound is made first, from the main prompt")
        if not args.picture_prompt.strip():
            parser.error("--picture-prompt is empty")
    if args.draft_resolution is None:
        if args.draft_steps is not None or args.refine_sigma is not None or args.refine_steps is not None:
            parser.error("--draft-steps / --refine-sigma / --refine-steps need --draft-resolution")
        if args.audio_extra_steps:
            parser.error("--audio-extra-steps needs --draft-resolution")
        if args.draft_carry_noise:
            parser.error("--draft-carry-noise needs --draft-resolution")
    else:
        if args.context_video:
            parser.error("--draft-resolution does not continue a clip (no --context-video)")
        if (args.ref_image or args.ref_video or args.ref_audio) and (args.audio_extra_steps or args.refine_sigma is not None):
            parser.error("--audio-extra-steps and --refine-sigma support text and --image keyframe runs (no --ref-*)")
        if args.block_cache:
            parser.error("--draft-resolution cannot be combined with the residual block cache; add --no-block-cache")
        if args.draft_steps is not None and args.draft_steps < 1:
            parser.error("--draft-steps must be at least 1")
        if args.refine_sigma is not None and not 0.0 < args.refine_sigma < 1.0:
            parser.error("--refine-sigma must be in (0, 1)")
        if args.refine_steps is not None and args.refine_steps < 1:
            parser.error("--refine-steps must be at least 1")
        if args.draft_upsample == "learned":
            from minimax_h3_mlx.latent_resize import learned_ratio
            from minimax_h3_mlx.packing import resolve_canvas_size

            draft = args.draft_resolution[::-1]
            try:
                canvas = (args.height, args.width) if args.height and args.width else resolve_canvas_size(*args.aspect)
                if draft != canvas:
                    learned_ratio(draft, canvas)
            except ValueError as exc:
                parser.error(f"--draft-upsample learned: {exc}")
    _check_keyframes(parser, args)
    for name in ("width", "height"):
        value = getattr(args, name)
        if value is not None:
            try:
                _validate_canvas_dimension(name, int(value))
            except argparse.ArgumentTypeError as exc:
                parser.error(str(exc))
    if args.audio_loudness_max_gain_db is not None:
        if args.audio_loudness_lufs is None:
            parser.error("--audio-loudness-max-gain-db needs --audio-loudness-lufs")
        if not 0.0 <= args.audio_loudness_max_gain_db < math.inf:
            parser.error("--audio-loudness-max-gain-db must be zero or a positive number")
    if args.memory_limit_gb <= 0:
        parser.error("--memory-limit-gb must be positive")
    for name in ("sigma_shift_video", "sigma_shift_audio"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.block_cache_threshold < 0:
        parser.error("--block-cache-threshold must be non-negative")
    if not 0.0 <= args.block_cache_depth < 1.0:
        parser.error("--block-cache-depth must satisfy 0 <= depth < 1")
    if args.block_cache_max_consecutive < 0:
        parser.error("--block-cache-max-consecutive must be non-negative")
    if args.stream_block_group_size <= 0:
        parser.error("--stream-block-group-size must be positive")
    for name in ("attention_qkv_tile_size", "ffn_fc2_tile_size", "attention_out_tile_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")


def report_resolved(
    args: argparse.Namespace, resolved: ResolvedCommand, *, env: Mapping[str, str] | None = None
) -> int | None:
    """Handle --print-argv / --print-argv-json and, for a --preset run, the header, the model file check and the
    output folder (created if missing, so the one-line command needs no mkdir), all before the first weight loads.

    Returns an exit code to stop with, or None to go on and generate.
    """

    printing = args.print_argv or args.print_argv_json
    memory = cli_presets.host_memory_bytes()
    disk = None
    report: dict[str, object] = {
        "argv": resolved.argv,
        "command": resolved.command,
        "preset": resolved.preset,
        "chip": resolved.chip,
        "chip_flags": resolved.chip_flags,
        **cli_presets.version_info(),
        "seed": args.seed,
        "canvas": f"{args.width}x{args.height}" if args.width and args.height else None,
        "frames": cli_presets.frames_for(args.duration),
        "mode": cli_presets.mode_for(args.anchor, bool(args.image)),
        "cell_evidence": resolved.cell_evidence,
        "steps": args.steps,
        "replaced": resolved.replaced,
        "from_env": resolved.from_env,
        "missing": None,
        "disk": None,
        "memory_bytes": memory,
    }
    missing: list[cli_presets.MissingAsset] = []
    if resolved.preset is not None:
        missing = cli_presets.check_assets(args, env)
        report["missing"] = [item.to_dict() for item in missing]
        disk = cli_presets.disk_report(args, missing, resolved.models_dir or cli_presets.DEFAULT_MODELS_DIR)
        report["disk"] = disk
    if args.print_argv_json:
        print(json.dumps(report, indent=1))
        return 0

    err = sys.stderr
    version = f"{report['version']}" + (f" (git {report['git']})" if report["git"] else "")
    what = f"--preset {resolved.preset}" if resolved.preset else "no preset"
    canvas = report["canvas"] or "canvas from --aspect"
    print(f"minimax-h3-generate {version}: {what}, seed {args.seed}, {canvas}, {report['frames']} frames, "
          f"--steps {args.steps}", file=err)
    if resolved.chip_flags:
        added = " ".join(flag if value is None else f"{flag} {value}" for flag, value in resolved.chip_flags)
        print(f"{resolved.chip}: the preset adds {added} (same output)", file=err)
    if resolved.replaced:
        print(f"your flags replace the preset's {' '.join(resolved.replaced)}", file=err)
    for flag, env_var in resolved.from_env.items():
        print(f"{flag} from {env_var}", file=err)
    if disk is not None:
        print(f"disk (estimate): {cli_presets.gb(disk['to_download_or_build_bytes'])} still to download or build, "
              f"{cli_presets.gb(disk['first_run_cache_bytes'])} of first-run caches; "
              f"{cli_presets.gb(disk['free_bytes'])} free at {disk['free_at']}", file=err)
        need = disk["to_download_or_build_bytes"] + disk["first_run_cache_bytes"]
        if disk["free_bytes"] is not None and need > disk["free_bytes"]:
            print("warning: that is more than the free space", file=err)
    if resolved.preset is not None and memory is not None and memory < 24 * 1024**3:
        print(f"warning: this Mac has {cli_presets.gb(memory)} of memory; --preset {resolved.preset} is measured "
              "on 24 GB Macs and may swap here", file=err)
    if missing:
        print(cli_presets.LICENCE_STEP, file=err)
    for item in missing:
        print(f"missing {item.flag} {item.path}: {item.problem}", file=err)
        for line in item.fix:
            print(f"  {line}", file=err)
    if printing:
        print(resolved.command)
        return 0
    if missing:
        print(f"minimax-h3-generate: error: {len(missing)} model file group(s) or tools missing for --preset "
              f"{resolved.preset} (fixes above); nothing was generated", file=err)
        return 2
    folder = Path(args.output).parent
    if resolved.preset is not None and not folder.is_dir():
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"minimax-h3-generate: error: cannot create the output folder {folder} ({exc}); pick another "
                  "--output", file=err)
            return 2
        print(f"created the output folder {folder}", file=err)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    # Pipes such as `2>&1 | tee generation.log` make Python block-buffer stdout by default, which
    # can leave the log empty until the first explicitly flushed progress line. Keep CLI output
    # line-buffered so model-loading and stage messages are visible immediately in live logs.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(line_buffering=True)
            except (OSError, ValueError):
                pass
    args, resolved = resolve_args(argv)
    if resolved is not None:
        code = report_resolved(args, resolved)
        if code is not None:
            return code

    if args.sound_lora:  # it is read after the text encoder ran: look now
        from minimax_h3_mlx.native_turbo_lora import missing_files

        adapter = Path(args.sound_lora)
        missing = missing_files(adapter) if adapter.is_dir() else []
        if missing or not adapter.exists():
            why = f"without {missing[0]}" + (f" and {len(missing) - 1} more" if missing[1:] else "") if missing else "no such file or folder"
            print(f"minimax-h3-generate: error: --sound-lora {args.sound_lora}: {why}", file=sys.stderr)
            return 2

    from minimax_h3_mlx.base_fused import active_kernels, base_fused_choice, set_base_fused_kernels
    from minimax_h3_mlx.dit import set_fc2_split_k, set_lora_fused_kernels, set_sdpa_serial_heads

    # set every run (also to off), so one process running main() twice does not keep the last run's choice
    from minimax_h3_mlx.vae_w8a8 import set_decode_gemm_tile, set_one_pass_kernels
    from minimax_h3_mlx.video_vae import set_decoder_block_eval, set_gpu_post
    from minimax_h3_mlx.fast_encoder import set_fast_encoder

    set_decoder_block_eval(not args.video_vae_no_block_eval)
    set_gpu_post(args.video_vae_gpu_post)
    set_fast_encoder(args.video_vae_encode_matmul)
    set_decode_gemm_tile(args.video_vae_gemm_tile)
    set_one_pass_kernels(args.video_vae_one_pass_kernels)
    set_sdpa_serial_heads(args.sdpa_serial_heads)
    if args.sdpa_serial_heads_min_rows:
        from minimax_h3_mlx.dit import set_sdpa_serial_min_rows

        set_sdpa_serial_min_rows(args.sdpa_serial_heads_min_rows)
    set_fc2_split_k(args.fc2_split_k)
    set_lora_fused_kernels(
        swiglu=args.lora_fused_swiglu, residual=args.lora_fused_residual, adaln=args.adaln_affine_metal,
        qkv=args.lora_fused_qkv, sdpa_out_concat=args.sdpa_out_concat,
    )
    set_base_fused_kernels(base_fused_choice(args.base_fused_kernels, w8a8=bool(args.w8a8_weights)))
    if active_kernels() and args.turbo_lora:
        print("note: --base-fused-kernels does nothing where a LoRA applies; with --turbo-lora use --lora-fused-* and "
              "--w8a8-fused-*", file=sys.stderr, flush=True)
    if note := _picture_draft_note(args):
        print(note, file=sys.stderr, flush=True)
    from minimax_h3_mlx.streaming import set_dit_buffer_cache_mb, set_dit_resident_gb

    set_dit_buffer_cache_mb(args.dit_cache_mb)
    set_dit_resident_gb(args.dit_resident_gb)
    from minimax_h3_mlx.w8a8 import refuse_mixed_models

    if refused := refuse_mixed_models(args.transformer or Path(args.checkpoint) / "transformer", args.w8a8_weights):
        raise SystemExit(refused)
    if args.w8a8_weights:
        if not (args.stream_blocks or args.low_memory):
            raise SystemExit("--w8a8-weights needs --stream-blocks or --low-memory")
        if args.dense_dequant_profile != "off":
            raise SystemExit("--w8a8-weights replaces the projections; use --dense-dequant-profile off")
        from minimax_h3_mlx.w8a8 import W8A8Store, set_w8a8_prefetch, set_w8a8_weights

        W8A8Store(args.w8a8_weights)  # fail fast on a missing or foreign directory
        set_w8a8_weights(args.w8a8_weights)
        set_w8a8_prefetch(args.w8a8_prefetch)
        if args.w8a8_tile:
            from minimax_h3_mlx.w8a8 import set_w8a8_tile

            try:
                set_w8a8_tile(args.w8a8_tile)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        if args.w8a8_fused_residual:
            from minimax_h3_mlx.w8a8 import set_w8a8_fused_residual

            set_w8a8_fused_residual(True)
        if args.w8a8_fused_adaln_quant:
            from minimax_h3_mlx.w8a8 import set_w8a8_fused_adaln_quant

            set_w8a8_fused_adaln_quant(True)
        if args.w8a8_fused_swiglu_quant:
            if not args.w8a8_fused_residual:
                raise SystemExit("--w8a8-fused-swiglu-quant needs --w8a8-fused-residual")
            from minimax_h3_mlx.w8a8 import set_w8a8_fused_swiglu_quant

            set_w8a8_fused_swiglu_quant(True)
        if args.w8a8_fc2_split_k:
            from minimax_h3_mlx.w8a8 import set_w8a8_fc2_split_k

            try:
                set_w8a8_fc2_split_k(args.w8a8_fc2_split_k)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
    elif args.w8a8_prefetch:
        raise SystemExit("--w8a8-prefetch needs --w8a8-weights")
    elif args.w8a8_tile:
        raise SystemExit("--w8a8-tile needs --w8a8-weights")
    elif args.w8a8_fc2_split_k:
        raise SystemExit("--w8a8-fc2-split-k needs --w8a8-weights")
    if args.w8a8_capture:
        if not (args.stream_blocks or args.low_memory):
            raise SystemExit("--w8a8-capture needs --stream-blocks or --low-memory")
        from minimax_h3_mlx.w8a8 import LinearCapture, set_linear_capture

        set_linear_capture(LinearCapture(
            args.w8a8_capture,
            blocks=[int(v) for v in args.w8a8_capture_blocks.split(",") if v],
            calls=[int(v) for v in args.w8a8_capture_calls.split(",") if v],
            rows=args.w8a8_capture_rows,
        ))

    from minimax_h3_mlx.overhead import set_overhead_options

    if args.text_encoder_prefetch_layers < 0:
        raise SystemExit("--text-encoder-prefetch-layers must be >= 0")
    if args.warm_video_vae is not None and not 0.0 <= args.warm_video_vae <= 1.0:
        raise SystemExit("--warm-video-vae FRACTION must be within [0, 1]")
    set_overhead_options(
        text_encoder_fast_stream=args.text_encoder_fast_stream,
        text_encoder_prefetch_layers=args.text_encoder_prefetch_layers,
        adaln_cache_dir=Path(args.adaln_disk_cache) if args.adaln_disk_cache else None,
        video_vae_decoder_only=args.video_vae_decoder_only,
        video_vae_param_cache_dir=Path(args.video_vae_param_cache) if args.video_vae_param_cache else None,
        audio_first=args.decode_audio_first,
        audio_fast_activation=args.audio_fast_activation,
        video_vae_prewarm=args.warm_video_vae,
    )

    from minimax_h3_mlx.block_cache import BlockCacheConfig
    from minimax_h3_mlx.forward_profile import ForwardPassProfiler, active_profiler, profiled_block
    from minimax_h3_mlx.media import save_frames, save_mp4, save_wav
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

    images = None
    if args.image:
        from PIL import Image, ImageOps

        images = [ImageOps.exif_transpose(Image.open(p).convert("RGB")) for p in args.image]
    anchors = tuple(args.anchor or ())
    references: list[dict] = []
    if args.ref_image:
        from PIL import Image, ImageOps

        references = [{"kind": "image", "image": ImageOps.exif_transpose(Image.open(p)).convert("RGB")}
                      for p in args.ref_image]

    profiler = ForwardPassProfiler() if args.forward_profile_json else None
    if profiler is not None:
        profiler.video_vae_stage_profile = args.video_vae_stage_profile
    profile_write_error: str | None = None
    label_error: str | None = None
    with active_profiler(profiler):
        pipe = MiniMaxH3Pipeline.from_pretrained(
            args.checkpoint,
            transformer_dir=args.transformer,
            load_vision=bool(images),
            stream_blocks=args.stream_blocks or args.low_memory,
            low_memory=args.low_memory,
            text_encoder_dir=args.text_encoder,
            turbo_lora_path=args.turbo_lora,
            turbo_lora_alpha=args.turbo_lora_alpha,
            turbo_lora_scale=args.turbo_lora_scale,
            sigma_shift_video=args.sigma_shift_video,
            sigma_shift_audio=args.sigma_shift_audio,
            memory_limit_gb=args.memory_limit_gb,
            stream_block_group_size=args.stream_block_group_size,
            dense_dequant_profile=args.dense_dequant_profile,
            dense_dequant_attention_qkv_tile_size=args.attention_qkv_tile_size,
            dense_dequant_ffn_fc2_tile_size=args.ffn_fc2_tile_size,
            dense_dequant_attention_out_tile_size=args.attention_out_tile_size,
            memory_pressure_guard=args.memory_pressure_guard,
            video_vae_dtype=args.video_vae_dtype,
            video_vae_cache_mb=args.video_vae_cache_mb,
            video_vae_encode_cache_mb=args.video_vae_encode_cache_mb,
            video_vae_fast_qk_norm=args.video_vae_fast_qk_norm,
            video_vae_rope_cache=args.video_vae_rope_cache,
            video_vae_decode_overlap=args.video_vae_decode_overlap,
            video_vae_tight_tiles=args.video_vae_tight_tiles,
            video_vae_w8a8=args.video_vae_w8a8,
            video_vae_batch_tiles=args.video_vae_batch_tiles,
            dump_video_latent=args.dump_video_latent,
            video_vae_decoder=args.video_vae_decoder,
            audio_loudness_lufs=args.audio_loudness_lufs,
            audio_true_peak_db=args.audio_true_peak_db,
            audio_loudness_max_gain_db=args.audio_loudness_max_gain_db,
            vision_encoder_dir=args.vision_encoder,
        )
        motion_context = None
        if args.ref_video or args.ref_audio or args.context_video:
            from minimax_h3_mlx.media_input import decode_audio, decode_clip_tail, decode_video, has_audio
            from minimax_h3_mlx.packing import align_num_frames, resolve_canvas_size

            rate = pipe._audio_config.sampling_rate
            clip_frames = align_num_frames(int(round(args.duration * 24)))
            ctx_h, ctx_w = (args.height, args.width) if args.height else resolve_canvas_size(*args.aspect)
            for path in args.ref_video or ():  # pictures, then videos, then audio clips: ComfyUI's order
                # never more pixels than the size it is encoded at: the canvas area, or the clip's at "match"
                area = ctx_w * ctx_h if args.ref_video_size == "match" else 768 * 1344
                references.append({"kind": "video", "frames": decode_video(path, clip_frames, args.ffmpeg, area),
                                   "waveform": decode_audio(path, rate, args.ffmpeg) if has_audio(path, args.ffmpeg) else None,
                                   "sample_rate": rate})
            for path in args.ref_audio or ():
                references.append({"kind": "audio", "waveform": decode_audio(path, rate, args.ffmpeg), "sample_rate": rate})
            if args.context_video:
                frames, wave = decode_clip_tail(args.context_video, ctx_w, ctx_h, args.context_frames,
                                                args.context_audio_frames / 24, rate, args.ffmpeg)
                motion_context = {"frames": frames, "waveform": wave}
                if args.context_match_tone:
                    motion_context["match_tone"] = True
        drive_kwargs = {}
        if args.hold_tail:
            from minimax_h3_mlx.clip_tail import load_tail

            drive_kwargs["hold_tail"] = load_tail(args.hold_tail)
        if args.sharpen is None:
            args.sharpen = drive_kwargs["hold_tail"].sharpen if args.hold_tail else 0.0
        if args.save_tail:
            drive_kwargs["save_tail"] = True
        if args.audio_only:
            drive_kwargs["decode_video"] = False
        if args.drive_audio:
            from minimax_h3_mlx.media_input import decode_audio

            drive_kwargs.update(
                drive_audio=decode_audio(args.drive_audio, pipe._audio_config.sampling_rate, args.ffmpeg),
                decode_audio=False,
            )
        video_sink = None
        if args.stream_mux and not args.audio_only and not args.drive_audio:
            from minimax_h3_mlx.media import resolve_ffmpeg
            from minimax_h3_mlx.packing import FPS
            from minimax_h3_mlx.stream_mux import StreamMux

            ffmpeg_path = resolve_ffmpeg(args.ffmpeg)
            if ffmpeg_path is not None:  # otherwise the one-shot mux reports the missing ffmpeg as before
                video_sink = StreamMux(args.output, ffmpeg_path, fps=FPS, sharpen=args.sharpen)
        result = pipe(
            args.prompt,
            duration_seconds=args.duration,
            aspect=tuple(args.aspect),
            num_inference_steps=args.steps,
            seed=args.seed,
            images=images,
            keyframe_anchors=anchors,
            **({"picture_match_tone": True} if args.picture_match_tone else {}),
            height=args.height,
            width=args.width,
            drop_adaln=not args.keep_adaln,
            block_cache_config=(
                BlockCacheConfig(
                    sigma_threshold=args.block_cache_threshold,
                    max_consecutive=args.block_cache_max_consecutive,
                    cache_depth=args.block_cache_depth,
                )
                if args.block_cache
                else None
            ),
            cache_text_conditioning=args.cache_text_conditioning,
            references=references or None,
            ref_image_size=args.ref_image_size,
            ref_video_size=args.ref_video_size,
            motion_context=motion_context,
            draft_height=args.draft_resolution[1] if args.draft_resolution else None,
            draft_width=args.draft_resolution[0] if args.draft_resolution else None,
            draft_steps=args.draft_steps,
            refine_sigma=args.refine_sigma,
            refine_steps=args.refine_steps,
            draft_upsample=args.draft_upsample,
            **({"draft_carry_noise": True} if args.draft_carry_noise else {}),
            refine_audio=args.refine_audio,
            **(
                {"audio_extra_steps": args.audio_extra_steps, "audio_extra_context": args.audio_extra_context}
                if args.audio_extra_steps
                else {}
            ),
            **({"sound_lora": args.sound_lora, "sound_steps": args.sound_steps} if args.sound_lora else {}),
            **({"picture_prompt": args.picture_prompt} if args.picture_prompt else {}),
            **({"sigmas_video": args.sigmas_video} if args.sigmas_video else {}),
            **drive_kwargs,
            **({"video_sink": video_sink} if video_sink is not None else {}),
        )

        output = Path(args.output)
        written = [output]  # the files --ai-label marks
        if args.audio_only:
            with profiled_block("media.save_wav", "media_mux", synchronize=False, metadata={"output": str(output)}):
                save_wav(output, result.audio, result.sample_rate)
            print(f"\nwrote {output} ({result.audio.shape[-1] / result.sample_rate:.2f}s audio, no picture)")
        elif args.drive_audio:
            from minimax_h3_mlx.media_input import recording_for_clip

            # the WAV save_mp4 leaves beside the MP4 is the user's own recording: --ai-label does not mark it
            sound, rate = recording_for_clip(args.drive_audio, result.video.shape[0] / result.fps, args.ffmpeg)
            with profiled_block("media.save_mp4_mux", "media_mux", synchronize=False, metadata={"output": str(output)}):
                save_mp4(output, result.video, result.fps, sound, rate, ffmpeg=args.ffmpeg, sharpen=args.sharpen)
            print(f"\nwrote {output} ({result.video.shape[0]} frames, the recording as its sound: "
                  f"{sound.shape[-1] / rate:.2f}s at {rate} Hz)")
        else:
            try:
                with profiled_block("media.save_mp4_mux", "media_mux", synchronize=False, metadata={"output": str(output)}):
                    if video_sink is not None and video_sink.started:
                        try:
                            video_sink.finish()  # --stream-mux: ffmpeg already has every frame
                        except RuntimeError as exc:
                            print(f"  streamed mux failed ({exc}); muxing the whole clip in one pass", file=sys.stderr)
                            save_mp4(output, result.video, result.fps, result.audio, result.sample_rate, ffmpeg=args.ffmpeg,
                                     sharpen=args.sharpen)
                    else:
                        save_mp4(output, result.video, result.fps, result.audio, result.sample_rate, ffmpeg=args.ffmpeg,
                                     sharpen=args.sharpen)
                print(f"\nwrote {output} ({result.video.shape[0]} frames, "
                      f"{result.audio.shape[-1] / result.sample_rate:.2f}s audio)")
                written.append(output.with_suffix(".wav"))  # both ways to mux leave the sound beside the MP4
            except RuntimeError as exc:
                if args.require_muxed_mp4 or args.ffmpeg:
                    print(f"\nMP4 muxing failed ({exc}); not writing frames+WAV fallback", file=sys.stderr)
                    return 70
                print(f"\nffmpeg unavailable ({exc}); writing frames and wav instead")
                with profiled_block("media.save_frames_wav_fallback", "media_mux", synchronize=False, metadata={"output": str(output)}):
                    save_frames(output.with_suffix(""), result.video)
                    save_wav(output.with_suffix(".wav"), result.audio, result.sample_rate)
                written = [output.with_suffix(".wav"), *sorted(output.with_suffix("").glob("frame_*.png"))]
        if getattr(args, "ai_label", False):
            from minimax_h3_mlx.ai_label import LABEL, LabelError, label_file

            marked = 0
            for path in written:
                try:
                    label_file(path)
                    marked += 1
                except (OSError, LabelError) as exc:
                    label_error = f"{type(exc).__name__}: {exc}"
                    print(f"--ai-label failed, {path} is NOT labelled: {label_error}", file=sys.stderr)
            print(f"--ai-label: marked {marked} file(s) as {LABEL!r}")
        if getattr(result, "tail", None) is not None:  # last: the clip is on disk whatever happens here
            from minimax_h3_mlx.clip_tail import save_tail

            result.tail.sharpen = args.sharpen
            try:
                save_tail(args.save_tail, result.tail)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"the clip's end was not saved ({type(exc).__name__}: {exc}); a later clip cannot continue from it",
                      file=sys.stderr)

    if profiler is not None:
        profile_path = Path(args.forward_profile_json)
        try:
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(json.dumps(profiler.to_dict(include_events=True), indent=2, sort_keys=True) + "\n")
            print(f"wrote forward profile {profile_path}")
        except OSError as exc:
            profile_write_error = f"{type(exc).__name__}: {exc}"
            print(f"failed to write forward profile {profile_path}: {profile_write_error}", file=sys.stderr)

    print(f"{result.seconds_per_step:.1f}s per step, {result.total_seconds / 60:.1f} min total")
    if result.block_cache_stats is not None:
        stats = result.block_cache_stats
        print(
            "block cache: "
            f"full={stats['full_steps']} cached={stats['cache_steps']} "
            f"skipped={stats['skipped_blocks']} blocks "
            f"({100.0 * stats['saved_fraction']:.1f}% of block executions)"
        )
    if profile_write_error is not None:
        return 74
    if label_error is not None:
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
