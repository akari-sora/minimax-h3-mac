"""Named presets for ``minimax-h3-generate --preset`` and the checks that go with them.

A preset is a list of ordinary flags. ``generate_cli`` puts them in front of the caller's own flags and leaves
out every preset flag whose setting the caller gave, so a flag you pass always wins and ``--print-argv`` shows
the exact command that runs. Without ``--preset`` nothing in this module is used.

``fast-24gb`` is the published v0.1.0 fast command: arm ``F`` of ``docs/data/m5-ultra-fox.json`` and the
README's fox command. Text to video at 864x480 for 5 s (124 frames), the pDMD 2-NFE LoRA at 3 sigma points, a
448x256 draft, one extra audio step, the W8A8 DiT store and seed 43. It includes ``--w8a8-fc2-split-k 2``. The
Apple M6 runs that measured 91.5 s came before that flag, which gives the same mp4 and WAV;
``--w8a8-fc2-split-k 0`` gives their flags. Those runs also wrote a profile (``--forward-profile-json FILE``, the
profiler on in both arms of the comparison); add it to time a run the same way.

On top of arm F the preset passes the exact switches (``EXACT_FLAGS``: fused W8A8 epilogues, the ViT decoder without
per-block evaluation, one SDPA call below 8,000 rows, the audio decoder's activations as Metal kernels and the mp4
muxed while the video decodes) and, per chip, ``CHIP_FLAGS``: on the M5 Ultra one SDPA call
over all heads. Each changes only the schedule: the mp4 and WAV are arm F's, byte for byte. A chip gets a flag only
after a run on that chip showed the gain; on the Apple M6 one head per SDPA call stays the fastest. Arm F's own
flags: ``ARM_F_OFF`` turns every one of them off again (plus ``--sdpa-serial-heads 1`` on an M5 Ultra).

A preset is added only for a measured command. Low-memory, quality and automatic presets wait for their
own measurements.

This module imports nothing heavy: ``--print-argv`` and the file checks run before MLX loads.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, TypedDict

DEFAULT_MODELS_DIR = "models"
FAST_24GB = "fast-24gb"

# The canvas, clip length and conditioning the preset was measured with. Other values are refused
# instead of silently running an unmeasured (and possibly worse) setup.
FAST_24GB_CANVAS = (864, 480)
FAST_24GB_FRAMES = 124

# (flag, value) in the published order; "{models}" is replaced by --models-dir (default "models").
_FAST_24GB_FLAGS: tuple[tuple[str, str | None], ...] = (
    ("--seed", "43"),
    ("--checkpoint", "{models}/MiniMax-H3/FL2VA"),
    ("--transformer", "{models}/MiniMax-H3-MLX-Argus-Calibrated-INT8"),
    ("--text-encoder", "{models}/MiniMax-H3-MLX-TextEncoder-4bit"),
    ("--w8a8-weights", "{models}/H3-W8A8-hadamard"),
    ("--turbo-lora", "{models}/pdmd_2NFE_lora/lora_model_0.safetensors"),
    ("--turbo-lora-scale", "1.0"),
    ("--turbo-lora-alpha", "128"),
    ("--profile", "quality"),
    ("--steps", "3"),
    ("--sigma-shift-video", "12"),
    ("--sigma-shift-audio", "6"),
    ("--draft-resolution", "448x256"),
    ("--draft-upsample", "bilinear"),
    ("--audio-extra-steps", "1"),
    ("--audio-extra-context", "none"),
    ("--resolution", "864x480"),
    ("--duration", "5"),
    ("--low-memory", None),
    ("--stream-blocks", None),
    ("--stream-block-group-size", "1"),
    ("--no-block-cache", None),
    ("--memory-limit-gb", "16"),
    ("--memory-pressure-guard", None),
    ("--dense-dequant-profile", "off"),
    ("--fc2-split-k", "4"),
    ("--video-vae-dtype", "bfloat16"),
    ("--video-vae-cache-mb", "256"),
    ("--video-vae-fast-qk-norm", None),
    ("--video-vae-rope-cache", None),
    ("--video-vae-decode-overlap", "32"),
    ("--video-vae-tight-tiles", None),
    ("--video-vae-w8a8", "fused"),
    ("--video-vae-decoder-only", None),
    ("--video-vae-param-cache", "cache/vae-params"),
    ("--text-encoder-fast-stream", None),
    ("--adaln-disk-cache", "cache/adaln"),
    ("--lora-fused-qkv", None),
    ("--sdpa-out-concat", None),
    ("--lora-fused-swiglu", None),
    ("--lora-fused-residual", None),
    ("--adaln-affine-metal", None),
    ("--w8a8-prefetch", None),
    ("--dit-cache-mb", "6144"),
    ("--w8a8-tile", "128/64/4/2"),
    ("--w8a8-fc2-split-k", "2"),
    ("--audio-loudness-lufs", "-16"),
    ("--require-muxed-mp4", None),
)

# Exact switches, every chip: the same mp4 and WAV as the flags above, with less work or more overlap.
EXACT_FLAGS: tuple[tuple[str, str | None], ...] = (
    ("--sdpa-serial-heads-min-rows", "8000"),
    ("--video-vae-no-block-eval", None),
    ("--w8a8-fused-residual", None),
    ("--w8a8-fused-swiglu-quant", None),
    ("--w8a8-fused-adaln-quant", None),
    ("--audio-fast-activation", None),
    ("--stream-mux", None),
)

# Your own flags that undo EXACT_FLAGS, so ``--preset fast-24gb`` plus these runs arm F's flags.
ARM_F_OFF = ("--sdpa-serial-heads-min-rows 0 --no-video-vae-no-block-eval --no-w8a8-fused-residual "
             "--no-w8a8-fused-swiglu-quant --no-w8a8-fused-adaln-quant --no-audio-fast-activation --no-stream-mux")

# Exact switches that pay off on one chip only, keyed by ``sysctl -n machdep.cpu.brand_string``.
CHIP_FLAGS: dict[str, tuple[tuple[str, str | None], ...]] = {
    # one SDPA call over all heads at the refine size; the M6 is faster with one head per call
    "Apple M5 Ultra": (("--sdpa-serial-heads", "0"),),
}

PRESETS: dict[str, tuple[tuple[str, str | None], ...]] = {FAST_24GB: _FAST_24GB_FLAGS + EXACT_FLAGS}

PRESET_HELP = (
    "fast-24gb: the published fast command (README fox example): text to video, 864x480, 5 s, the pDMD 2-NFE "
    "LoRA, W8A8 DiT store, seed 43. Model folders are read from --models-dir as laid out in docs/install.md. Your own "
    "flags replace the preset's, and so do model paths set in MINIMAX_H3_CHECKPOINT, MINIMAX_H3_TRANSFORMER, "
    "MINIMAX_H3_TEXT_ENCODER or MINIMAX_H3_TURBO_LORA (stderr and --print-argv show which); a flag beats the "
    "variable. Other canvases, lengths, keyframes, references, voice driving and the block "
    "cache are refused. It includes --w8a8-fc2-split-k 2; the Apple M6 91.5 s runs came before that flag (same mp4 "
    "and WAV): --w8a8-fc2-split-k 0 gives their flags, and they also passed --forward-profile-json FILE. It also "
    "passes the exact switches (--w8a8-fused-*, --video-vae-no-block-eval, --sdpa-serial-heads-min-rows 8000, "
    "--audio-fast-activation, --stream-mux) and, on an M5 Ultra, --sdpa-serial-heads 0; the mp4 and WAV stay the "
    "same. For the published flags without them add --sdpa-serial-heads-min-rows 0 and the --no- form of the other "
    "six (and --sdpa-serial-heads 1 on an M5 Ultra)."
)

# Pinned sources, the same as the download commands in docs/install.md.
CHECKPOINT_REPO = ("MiniMaxAI/MiniMax-H3", "12253298adb81e36757eabebb81d2ba1c0cc70cc")
TRANSFORMER_REPO = ("water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8", "70505b09c80e298e684d798d8e0f946937dcfad4")
LORA_REPO = ("pdmd2026/pdmd_2NFE_lora", "3bc1bf125da77483a5d7819dae6b745b0404dadf")
LORA_FILE = "lora_model_0.safetensors"
SOURCE_REPO_URL = "https://github.com/akari-sora/minimax-h3-mac"

# Bytes of a complete copy of each asset at the pinned revisions (one reference install). The checkpoint is
# the FL2VA download without its transformer; 66.7 GB of it is the BF16 text encoder the 4-bit one is built from.
ASSET_BYTES = {
    "--checkpoint": 77_770_657_762,
    "--transformer": 37_797_146_892,
    "--turbo-lora": 1_383_684_660,
    "--text-encoder": 14_152_326_853,
    "--w8a8-weights": 19_279_854_495,
}
# First-run caches. The VAE parameter cache holds the decoder's parameters in bfloat16, so it is at most half
# of the 10.4 GB float32 VAE file; the AdaLN tables are about 30 MB.
CACHE_BYTES_ESTIMATE = {
    "--video-vae-param-cache": 5_200_000_000,
    "--adaln-disk-cache": 30_000_000,
}

_CHECKPOINT_FILES = (
    "model_index.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "video_vae/config.json",
    "video_vae/source/config.json",
    "video_vae/source/model.safetensors",
    "audio_vae/config.json",
    "audio_vae/metadata.json",
    "audio_vae/model.safetensors",
)
_W8A8_FORMAT = "minimax-h3-w8a8-hadamard-v1"  # minimax_h3_mlx.w8a8.FORMAT (that module imports MLX)
_W8A8_MANIFEST = "w8a8_manifest.json"


def host_chip() -> str | None:
    """This Mac's chip as ``sysctl -n machdep.cpu.brand_string`` names it (``Apple M5 Ultra``), or None."""

    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def preset_flags(name: str, models_dir: str, chip: str | None = None) -> list[tuple[str, str | None]]:
    """The preset's (flag, value) pairs with model paths under ``models_dir``, plus ``chip``'s own flags."""

    root = models_dir.rstrip("/") or "/"
    flags = PRESETS[name] + CHIP_FLAGS.get(chip or "", ())
    return [(flag, None if value is None else value.replace("{models}", root)) for flag, value in flags]


def frames_for(duration_seconds: float) -> int:
    """Frames the pipeline renders for a duration: 24 fps, snapped up to 17n+5 (``packing.align_num_frames``)."""

    frames = max(1, int(round(duration_seconds * 24)))
    while frames % 17 != 5:
        frames += 1
    return frames


@dataclass(frozen=True)
class MissingAsset:
    flag: str
    path: str
    problem: str
    fix: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {"flag": self.flag, "path": self.path, "problem": self.problem, "fix": list(self.fix)}


def _q(path: str | Path) -> str:
    return shlex.quote(str(path))


def _missing_files(root: Path, names: tuple[str, ...]) -> list[str]:
    return [name for name in names if not (root / name).is_file()]


def _missing_weights(root: Path) -> list[str]:
    """config.json plus every shard the safetensors index names (or at least one .safetensors without one)."""

    missing = _missing_files(root, ("config.json",))
    index = root / "model.safetensors.index.json"
    if index.is_file():
        try:
            weights = json.loads(index.read_text())["weight_map"]
            if not isinstance(weights, dict) or not weights or not all(
                isinstance(name, str) and name for name in weights.values()
            ):
                raise ValueError("invalid weight map")
            shards = sorted(set(weights.values()))
        except (OSError, ValueError, KeyError, TypeError):
            return missing + ["model.safetensors.index.json (unreadable)"]
        missing += [shard for shard in shards if not (root / shard).is_file()]
    elif not any(root.glob("*.safetensors")):
        missing.append("*.safetensors weights")
    return missing


def _missing_w8a8(root: Path) -> list[str]:
    manifest_path = root / _W8A8_MANIFEST
    if not manifest_path.is_file():
        return [_W8A8_MANIFEST]
    try:
        manifest = json.loads(manifest_path.read_text())
        blocks = manifest["blocks"]
        expected = manifest["source"]["num_layers"]
        if type(expected) is not int or expected < 1 or not isinstance(blocks, dict):
            raise ValueError("invalid block table")
        for key, entry in blocks.items():
            if not key.isdecimal() or str(int(key)) != key or int(key) >= expected or not isinstance(entry, dict):
                raise ValueError("invalid block")
            if not isinstance(entry.get("file"), str) or not entry["file"]:
                raise ValueError("invalid block file")
            if "bytes" in entry and (type(entry["bytes"]) is not int or entry["bytes"] < 1):
                raise ValueError("invalid block size")
    except (OSError, ValueError, KeyError, TypeError):
        return [f"{_W8A8_MANIFEST} (unreadable)"]
    if manifest.get("format") != _W8A8_FORMAT:
        return [f"{_W8A8_MANIFEST} (format {manifest.get('format')!r}, expected {_W8A8_FORMAT!r})"]
    missing = []
    if len(blocks) != expected:
        missing.append(f"{expected - len(blocks)} of {expected} blocks not converted")
    for entry in blocks.values():
        path = root / entry["file"]
        if not path.is_file():
            missing.append(entry["file"])
        elif "bytes" in entry and path.stat().st_size != entry["bytes"]:
            missing.append(f"{entry['file']} (size differs from the manifest)")
    return missing


def _summarise(missing: list[str], limit: int = 4) -> str:
    shown = ", ".join(missing[:limit])
    return shown + (f" and {len(missing) - limit} more" if len(missing) > limit else "")


def check_assets(args, env: Mapping[str, str] | None = None) -> list[MissingAsset]:
    """Files the resolved command reads before it can finish, with a fix for each missing one.

    Only existence, index and manifest completeness are checked (no hashing), so it runs in well under a second.
    """

    env_map = os.environ if env is None else env
    found: list[MissingAsset] = []
    clone_note = f"(scripts/ is in a clone of {SOURCE_REPO_URL}, not in the pip package)"

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_dir():
        problems = ["folder not found"]
    else:
        problems = _missing_files(checkpoint, _CHECKPOINT_FILES)
    if problems:
        repo, rev = CHECKPOINT_REPO
        local = checkpoint.parent if checkpoint.name == "FL2VA" else Path("DIR")
        checkpoint_fix = [f'hf download {repo} --revision {rev} --include "FL2VA/*" --exclude "FL2VA/transformer/*" '
                          f"--local-dir {_q(local)}"]
        if checkpoint.name != "FL2VA":
            checkpoint_fix.append("then pass DIR/FL2VA as --checkpoint")
        found.append(MissingAsset("--checkpoint", str(checkpoint), _summarise(problems), tuple(checkpoint_fix)))

    roles = (
        ("--transformer", args.transformer, lambda p: (
            f"hf download {TRANSFORMER_REPO[0]} --revision {TRANSFORMER_REPO[1]} --local-dir {_q(p)}",)),
        ("--text-encoder", args.text_encoder, lambda p: (
            f"python scripts/quantize_text_encoder.py --source {_q(checkpoint / 'text_encoder')} --output {_q(p)} "
            "--bits 4 --group-size 64 --num-layers 50",
            f"{clone_note}; it reads the checkpoint's BF16 text_encoder, so download the checkpoint first")),
    )
    for flag, value, make_fix in roles:
        if not value:
            continue
        root = Path(value)
        problems = ["folder not found"] if not root.is_dir() else _missing_weights(root)
        if problems:
            found.append(MissingAsset(flag, str(root), _summarise(problems), make_fix(root)))

    w8a8 = getattr(args, "w8a8_weights", None)
    if w8a8:
        root = Path(w8a8)
        problems = ["folder not found"] if not root.is_dir() else _missing_w8a8(root)
        if problems:
            source = args.transformer or "TRANSFORMER"
            found.append(MissingAsset("--w8a8-weights", str(root), _summarise(problems), (
                f"python scripts/convert_int8_w8a8.py --transformer {_q(source)} --out {_q(root)}",
                f"{clone_note}; it reads --transformer, so download that first",
            )))

    if args.turbo_lora and not Path(args.turbo_lora).is_file():
        lora = Path(args.turbo_lora)
        repo, rev = LORA_REPO
        fix: tuple[str, ...]
        if lora.name == LORA_FILE:
            fix = (f"hf download {repo} {LORA_FILE} --revision {rev} --local-dir {_q(lora.parent)}",)
        else:
            fix = (f"hf download {repo} {LORA_FILE} --revision {rev} --local-dir DIR",
                   f"then pass DIR/{LORA_FILE} as --turbo-lora")
        found.append(MissingAsset("--turbo-lora", str(lora), "file not found", fix))

    from minimax_h3_mlx.media_tools import resolve_media_tool

    ffmpeg = resolve_media_tool("ffmpeg", args.ffmpeg, env=env_map)
    if not ffmpeg.ok:
        found.append(MissingAsset("--ffmpeg", args.ffmpeg or "ffmpeg", "ffmpeg not found (the mp4 needs it)", (
            "brew install ffmpeg",
            "or pass --ffmpeg /path/to/ffmpeg, or set MINIMAX_H3_FFMPEG",
        )))
    return found


def _nearest_existing(path: Path) -> Path:
    path = path.absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


class DiskReport(TypedDict):
    estimate: bool
    complete_install_bytes: int
    to_download_or_build_bytes: int
    first_run_cache_bytes: int
    free_bytes: int | None
    free_at: str


def disk_report(args, missing: list[MissingAsset], models_dir: str) -> DiskReport:
    """An estimate of the disk space still needed: missing assets plus first-run caches, and the free space."""

    missing_flags = {item.flag for item in missing}
    to_get = sum(size for flag, size in ASSET_BYTES.items() if flag in missing_flags)
    cache_bytes = 0
    for flag, size in CACHE_BYTES_ESTIMATE.items():
        folder = getattr(args, flag.lstrip("-").replace("-", "_"), None)
        if folder and not (Path(folder).is_dir() and any(Path(folder).iterdir())):
            cache_bytes += size
    where = _nearest_existing(Path(models_dir))
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        free = None
    return {
        "estimate": True,
        "complete_install_bytes": sum(ASSET_BYTES.values()) + sum(CACHE_BYTES_ESTIMATE.values()),
        "to_download_or_build_bytes": to_get,
        "first_run_cache_bytes": cache_bytes,
        "free_bytes": free,
        "free_at": str(where),
    }


def version_info() -> dict[str, str | None]:
    """Package version and, in a git checkout, the commit."""

    from minimax_h3_mlx import __version__

    commit = None
    repo = Path(__file__).resolve().parent.parent
    if (repo / ".git").exists():
        try:
            out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True, timeout=5, check=False)
            commit = out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    return {"version": __version__, "git": commit}


def host_memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def gb(value: int | float | None) -> str:
    return "?" if value is None else f"{value / 1e9:.1f} GB"
