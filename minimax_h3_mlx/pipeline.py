"""The MiniMax-H3 text/keyframe -> video+audio pipeline in MLX.

One packed sequence carries text, keyframe conditioning, audio and video rows at once, and a single
transformer forward per step predicts the velocity of every row — video and audio are denoised
*jointly*, on two schedules with different sigma shifts (12.0 and 3.0). The checkpoint is
CFG-distilled, so there is no unconditional pass and no guidance scale.

Conditioning rows are re-imposed by construction rather than by masking: only the generated rows are
ever written back, so keyframe anchors survive the whole loop untouched.

The AdaLN modulation cache is built once over the union of every timestep the run will present, and
the 13B of `adaln_proj` is then dropped — see :mod:`minimax_h3_mlx.adaln`.
"""

from __future__ import annotations

import gc
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from . import base_fused
from .adaln import ModulationCache, drop_adaln_weights
from .block_cache import BlockCacheConfig, BlockResidualCache
from .config import DiTConfig, PipelineConfig
from .dit import (
    DENSE_DEQUANT_PROFILE_OFF,
    apply_dense_dequant_profile_to_block,
    normalize_dense_dequant_profile,
)
from .forward_profile import profiled_call
from .packing import (
    AUDIO_CHANNELS,
    FPS,
    KEYFRAME_NOISE_AUG,
    PIXEL_MEAN,
    PIXEL_STD,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence,
    build_ref2va_packed_sequence,
    build_row_timesteps,
    patchify_video_latents,
    resolve_canvas_size,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from .scheduler import MiniMaxH3Scheduler, explicit_sigmas

if TYPE_CHECKING:
    from .clip_tail import ClipTail


# The video and audio shift the weights were released with, which the 4-step Turbo adapter keeps: the grid of a sound made first
# (``sound_lora``), whatever shifts the picture's adapter needs.
SOUND_SHIFTS = (PipelineConfig.sigma_shift_video, PipelineConfig.sigma_shift_audio)
# Its forwards keep at least this much of the freed buffers (MB; --dit-cache-mb if that is larger), enough for one block and its
# few rows: M5 Ultra, a 10 s clip, 3.4 -> 0.9 s for each forward, no higher peak for the run.
SOUND_CACHE_MB = 2048


def sound_canvas(height: int, width: int) -> tuple[int, int]:
    """The small video of a sound made first, ``(height, width)``: the clip's shape with a short edge of 96 (160x96 for 16:9)."""
    short = min(height, width)
    return tuple(max(96, 32 * round(3 * edge / short)) for edge in (height, width))


def _call_mlx_memory_control(name: str, *args) -> bool:
    """Call an optional MLX allocator/memory-control hook if this MLX build exposes it."""

    for owner in (mx, getattr(mx, "metal", None)):
        if owner is None:
            continue
        func = getattr(owner, name, None)
        if func is None:
            continue
        try:
            func(*args)
            return True
        except Exception:
            continue
    return False


def _drain_mlx_cache() -> None:
    """Synchronize, collect Python references, and return cached Metal buffers to MLX/Metal."""

    gc.collect()
    mx.synchronize()
    _call_mlx_memory_control("clear_cache")


def _apply_mlx_pressure_limits(memory_limit_gb: float) -> None:
    """Apply conservative MLX allocator limits without changing model math."""

    limit_bytes = int(float(memory_limit_gb) * 1e9)
    _call_mlx_memory_control("set_cache_limit", 0)
    _call_mlx_memory_control("set_memory_limit", limit_bytes)
    _call_mlx_memory_control("set_wired_limit", limit_bytes)


@dataclass
class GenerationResult:
    video: np.ndarray | None  # (frames, height, width, 3) uint8; None when decode_video=False
    audio: np.ndarray | None  # (2, samples) float32, in [-1, 1]; None when decode_audio=False
    sample_rate: int
    fps: int = FPS
    seconds_per_step: float = 0.0
    total_seconds: float = 0.0
    block_cache_stats: dict[str, int | float] | None = None
    tail: "ClipTail | None" = None  # the clip's end as a latent (save_tail=True), see clip_tail


def _video_vae_dtype(name: str) -> mx.Dtype:
    """Compute dtype of the video VAE decode: the released float32, or bfloat16 (half the weights)."""
    dtypes = {"float32": mx.float32, "bfloat16": mx.bfloat16}
    if name not in dtypes:
        raise ValueError(f"video_vae_dtype must be one of {sorted(dtypes)}, got {name!r}")
    return dtypes[name]


def _load_decode_video_vae(root: Path, dtype: mx.Dtype, decoder_path: Path | None):
    """The video VAE used for decoding: the released one, or its encoder plus a pruned decoder file
    (``--video-vae-decoder``), in which case the released 9.7 GB decoder is never read."""
    from .load import load_pruned_video_decoder, load_video_vae
    from .overhead import overhead_options

    if decoder_path is None:
        opts = overhead_options()
        return load_video_vae(root / "video_vae", dtype=dtype, decoder_only=opts.video_vae_decoder_only,
                              param_cache_dir=opts.video_vae_param_cache_dir)
    vae = load_video_vae(root / "video_vae", dtype=dtype, encoder_only=True)
    return load_pruned_video_decoder(vae, decoder_path, dtype=dtype)


def _video_vae_decode_files(root: Path, decoder_path: Path | None, dtype: mx.Dtype) -> list[Path]:
    """Files the low-memory decode path's video VAE load will read."""
    from .overhead import overhead_options

    opts = overhead_options()
    if decoder_path is None and opts.video_vae_param_cache_dir is not None:
        from .load import video_vae_param_cache_path

        cached, _ = video_vae_param_cache_path(opts.video_vae_param_cache_dir, root / "video_vae", dtype, False,
                                               opts.video_vae_decoder_only)
        if cached.is_file():
            return [cached]
    files = [root / "video_vae" / "source" / "model.safetensors"]
    if decoder_path is not None:
        files.append(Path(decoder_path))
    return [f for f in files if f.is_file()]


def _start_page_cache_warm(files: list[Path], chunk_mb: int = 64):
    """Read ``files`` sequentially on a daemon thread, discarding the bytes (page-cache warm only).

    Pure file I/O with no MLX or NumPy compute, so it cannot change any result; ``join()`` returns
    once every file has been read (or on the first OSError, which is ignored: warming is advisory).
    """
    import threading

    def run() -> None:
        buffer = bytearray(chunk_mb << 20)
        view = memoryview(buffer)
        for path in files:
            try:
                with open(path, "rb", buffering=0) as handle:
                    while handle.readinto(view):
                        pass
            except OSError:
                return

    thread = threading.Thread(target=run, name="h3-page-cache-warm", daemon=True)
    thread.start()
    return thread


def _apply_audio_fast_activation() -> None:
    """Sync the audio activation kernels with ``--audio-fast-activation`` before an audio decode.

    The first switch-on in a process runs the bitwise self-check (~0.1 s, mostly the kernels' Metal
    compile, which the first decode would pay anyway); a failed check reports once and keeps the
    stock path, so the output never depends on the kernels being right for this GPU.
    """
    from . import audio_activation_metal as fast
    from .overhead import overhead_options

    wanted = overhead_options().audio_fast_activation
    if wanted == fast.enabled():
        return
    on, detail = fast.set_enabled(wanted)
    if wanted and not on:
        print(f"  audio fast activation off: self-check failed ({detail})", flush=True)


def detach_bfloat16(array: mx.array) -> mx.array:
    """Materialize a small BF16 result independently of its phase-owned model graph."""
    host = np.array(array.astype(mx.float16), copy=True)
    detached = mx.array(host).astype(mx.bfloat16)
    mx.eval(detached)
    return detached


class MiniMaxH3Pipeline:
    """Joint video + audio generation."""

    def __init__(
        self,
        dit,
        text_encoder,
        video_vae,
        audio_vae,
        config: PipelineConfig | None = None,
    ):
        self.dit = dit
        self.text_encoder = text_encoder
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.config = config or PipelineConfig()
        self._cache: ModulationCache | None = None
        self._cache_timesteps: tuple[float, ...] | None = None
        self._block_provider = None
        self._low_memory = False
        self._checkpoint_root: Path | None = None
        self._dit_path: Path | None = None
        self._text_encoder_path: Path | None = None
        self._vision_encoder_path: Path | None = None
        self._turbo_lora_path: Path | None = None
        self._turbo_lora_alpha: float | None = None
        self._turbo_lora_scale = 1.0
        self._block_load_mode = "mlx"
        self._stream_block_group_size = 1
        self._dense_dequant_profile = DENSE_DEQUANT_PROFILE_OFF
        self._dense_dequant_attention_qkv_tile_size = 2048
        self._dense_dequant_ffn_fc2_tile_size = 1024
        self._dense_dequant_attention_out_tile_size = 2048
        self._dit_config = getattr(dit, "config", None)
        self._video_config = getattr(video_vae, "config", None)
        self._audio_config = getattr(audio_vae, "config", None)
        self._memory_pressure_guard = False
        self._memory_limit_gb = 16.0
        self._video_vae_dtype = mx.float32
        self._video_vae_cache_mb = 0.0
        self._video_vae_encode_cache_mb = 0.0
        self._video_vae_fast_qk_norm = False
        self._video_vae_rope_cache = False
        self._video_vae_decode_overlap = None
        self._video_vae_tight_tiles = False
        self._video_vae_decoder_path: Path | None = None
        self._video_vae_w8a8 = "off"
        self._video_vae_batch_tiles = 1
        self._dump_video_latent: Path | None = None
        self._audio_gain = 1.0  # the gain at the end of the last decoded sound
        self._audio_join: float | None = None  # a continued clip: where the earlier one ends, in seconds
        self._audio_loudness_lufs: float | None = None
        self._audio_true_peak_db = -1.0
        self._audio_loudness_max_gain_db: float | None = None
        self._prewarm_pending = False
        self._prewarm_thread = None

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        transformer_dir: str | Path | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        load_vision: bool = False,
        stream_blocks: bool = False,
        low_memory: bool = False,
        text_encoder_dir: str | Path | None = None,
        turbo_lora_path: str | Path | None = None,
        turbo_lora_alpha: float | None = None,
        turbo_lora_scale: float = 1.0,
        sigma_shift_video: float | None = None,
        sigma_shift_audio: float | None = None,
        memory_limit_gb: float = 16.0,
        block_load_mode: str = "mlx",
        stream_block_group_size: int = 1,
        dense_dequant_profile: str | None = None,
        dense_dequant_attention_qkv_tile_size: int = 2048,
        dense_dequant_ffn_fc2_tile_size: int = 1024,
        dense_dequant_attention_out_tile_size: int = 2048,
        memory_pressure_guard: bool = False,
        video_vae_dtype: str = "float32",
        video_vae_cache_mb: float = 0.0,
        video_vae_encode_cache_mb: float = 0.0,
        video_vae_fast_qk_norm: bool = False,
        video_vae_rope_cache: bool = False,
        video_vae_decode_overlap: int | None = None,
        video_vae_decoder: str | Path | None = None,
        audio_loudness_lufs: float | None = None,
        audio_true_peak_db: float = -1.0,
        audio_loudness_max_gain_db: float | None = None,
        vision_encoder_dir: str | Path | None = None,
        verbose: bool = True,
        video_vae_tight_tiles: bool = False,
        video_vae_w8a8: str = "off",
        video_vae_batch_tiles: int = 1,
        dump_video_latent: str | Path | None = None,
    ) -> "MiniMaxH3Pipeline":
        """Load a released ``FL2VA/`` (or ``Ref2VA/``) directory.

        Args:
            checkpoint_dir: the upstream release, which supplies the VAEs and the text encoder.
            transformer_dir: load the DiT from here instead of ``<checkpoint_dir>/transformer``.
                This is how a published quant is used: the quantized repository holds only the
                transformer, and everything else still comes from upstream. ``load_dit`` picks up
                the recorded recipe from its ``quant_config.json`` automatically.
        """
        if video_vae_decode_overlap is not None and (
            isinstance(video_vae_decode_overlap, bool) or not isinstance(video_vae_decode_overlap, int)
            or video_vae_decode_overlap <= 0 or video_vae_decode_overlap >= 256
            or video_vae_decode_overlap % 16
        ):
            raise ValueError("video_vae_decode_overlap must be a positive multiple of 16 below 256")
        from .load import (
            load_audio_vae,
            load_dit,
            load_video_vae,
            read_audio_vae_config,
            read_video_vae_config,
        )
        from .streaming import BLOCK_LOAD_MODES, load_streaming_dit
        from .text_encoder import MiniMaxH3TextEncoder

        root = Path(checkpoint_dir)
        dit_path = Path(transformer_dir) if transformer_dir else root / "transformer"
        if block_load_mode not in BLOCK_LOAD_MODES:
            allowed = ", ".join(BLOCK_LOAD_MODES)
            raise ValueError(f"unknown block load mode {block_load_mode!r}; expected one of: {allowed}")
        stream_block_group_size = int(stream_block_group_size)
        if stream_block_group_size <= 0:
            raise ValueError(f"stream_block_group_size must be positive, got {stream_block_group_size}")
        config = PipelineConfig.from_model_index(root / "model_index.json").with_sigma_shift_overrides(
            video=sigma_shift_video,
            audio=sigma_shift_audio,
        )

        if memory_pressure_guard:
            _apply_mlx_pressure_limits(memory_limit_gb)
            _drain_mlx_cache()

        if low_memory:
            mx.set_cache_limit(0)
            mx.set_memory_limit(int(memory_limit_gb * 1e9))
            if memory_pressure_guard:
                _apply_mlx_pressure_limits(memory_limit_gb)
            # Keep conditioning quality at the upstream precision by default. The encoder is
            # instantiated only for the conditioning phase and streams one required decoder layer
            # at a time, so the original BF16 checkpoint does not become resident as a whole.
            text_path = Path(text_encoder_dir) if text_encoder_dir else root / "text_encoder"
            if not (text_path / "config.json").is_file():
                raise FileNotFoundError(f"text encoder checkpoint not found at {text_path}")
            if not (text_path / "model.safetensors.index.json").is_file():
                raise FileNotFoundError(f"indexed text encoder weights not found at {text_path}")
            if not (dit_path / "config.json").is_file():
                raise FileNotFoundError(f"transformer config not found at {dit_path}")
            if not (dit_path / "model.safetensors.index.json").is_file():
                raise FileNotFoundError(f"indexed transformer weights not found at {dit_path}")
            pipeline = cls(None, None, None, None, config)
            pipeline._memory_pressure_guard = bool(memory_pressure_guard)
            pipeline._memory_limit_gb = float(memory_limit_gb)
            pipeline._video_vae_dtype = _video_vae_dtype(video_vae_dtype)
            pipeline._video_vae_cache_mb = float(video_vae_cache_mb)
            pipeline._video_vae_encode_cache_mb = float(video_vae_encode_cache_mb)
            pipeline._video_vae_fast_qk_norm = bool(video_vae_fast_qk_norm)
            pipeline._video_vae_rope_cache = bool(video_vae_rope_cache)
            pipeline._video_vae_decode_overlap = video_vae_decode_overlap
            pipeline._video_vae_tight_tiles = bool(video_vae_tight_tiles)
            pipeline._video_vae_w8a8 = str(video_vae_w8a8)
            pipeline._video_vae_batch_tiles = int(video_vae_batch_tiles)
            pipeline._dump_video_latent = Path(dump_video_latent) if dump_video_latent else None
            pipeline._video_vae_decoder_path = Path(video_vae_decoder) if video_vae_decoder else None
            pipeline._audio_loudness_lufs = audio_loudness_lufs
            pipeline._audio_true_peak_db = float(audio_true_peak_db)
            pipeline._audio_loudness_max_gain_db = audio_loudness_max_gain_db
            pipeline._low_memory = True
            pipeline._checkpoint_root = root
            pipeline._dit_path = dit_path
            pipeline._text_encoder_path = text_path
            # keyframes need the vision tower, which a 4-bit text-encoder build does not keep
            pipeline._vision_encoder_path = Path(vision_encoder_dir) if vision_encoder_dir else root / "text_encoder"
            pipeline._turbo_lora_path = Path(turbo_lora_path) if turbo_lora_path else None
            pipeline._turbo_lora_alpha = turbo_lora_alpha
            pipeline._turbo_lora_scale = turbo_lora_scale
            pipeline._block_load_mode = block_load_mode
            pipeline._stream_block_group_size = stream_block_group_size
            pipeline.set_dense_dequant_profile(
                dense_dequant_profile,
                attention_qkv_tile_size=dense_dequant_attention_qkv_tile_size,
                ffn_fc2_tile_size=dense_dequant_ffn_fc2_tile_size,
                attention_out_tile_size=dense_dequant_attention_out_tile_size,
            )
            pipeline._dit_config = DiTConfig.from_json(dit_path / "config.json")
            pipeline._video_config = read_video_vae_config(root / "video_vae")
            pipeline._audio_config = read_audio_vae_config(root / "audio_vae")
            return pipeline

        def step(label, fn):
            started = time.perf_counter()
            out = profiled_call(f"load.{label}", "load_overhead", fn, eval_output=False)
            if verbose:
                print(f"  {label}: {time.perf_counter() - started:.1f}s")
            return out

        if verbose:
            print(f"loading MiniMax-H3 from {root}")
        text_path = Path(text_encoder_dir) if text_encoder_dir else root / "text_encoder"
        text_encoder = step(
            "text encoder",
            lambda: MiniMaxH3TextEncoder(
                text_path,
                dtype=dtype,
                load_vision=load_vision,
                tokenizer_dir=root / "tokenizer",
                processor_dir=root / "processor",
            ),
        )
        if stream_blocks or turbo_lora_path is not None:
            dit, block_provider = step(
                f"streaming transformer ({dit_path.name})",
                lambda: load_streaming_dit(
                    dit_path,
                    turbo_lora_path=turbo_lora_path,
                    turbo_lora_alpha=turbo_lora_alpha,
                    turbo_lora_scale=turbo_lora_scale,
                    block_load_mode=block_load_mode,
                    stream_block_group_size=stream_block_group_size,
                    verbose=verbose,
                ),
            )
        else:
            dit = step(f"transformer ({dit_path.name})", lambda: load_dit(dit_path))
            block_provider = None
        vae_dtype = _video_vae_dtype(video_vae_dtype)
        decoder_path = Path(video_vae_decoder) if video_vae_decoder else None
        video_vae = step("video vae", lambda: _load_decode_video_vae(root, vae_dtype, decoder_path))
        audio_vae = step("audio vae", lambda: load_audio_vae(root / "audio_vae"))
        pipeline = cls(dit, text_encoder, video_vae, audio_vae, config)
        pipeline._memory_pressure_guard = bool(memory_pressure_guard)
        pipeline._memory_limit_gb = float(memory_limit_gb)
        pipeline._video_vae_dtype = vae_dtype
        pipeline._video_vae_cache_mb = float(video_vae_cache_mb)
        pipeline._video_vae_encode_cache_mb = float(video_vae_encode_cache_mb)
        pipeline._video_vae_fast_qk_norm = bool(video_vae_fast_qk_norm)
        pipeline._video_vae_rope_cache = bool(video_vae_rope_cache)
        pipeline._video_vae_decode_overlap = video_vae_decode_overlap
        pipeline._video_vae_tight_tiles = bool(video_vae_tight_tiles)
        pipeline._video_vae_w8a8 = str(video_vae_w8a8)
        pipeline._video_vae_batch_tiles = int(video_vae_batch_tiles)
        pipeline._dump_video_latent = Path(dump_video_latent) if dump_video_latent else None
        pipeline._video_vae_decoder_path = decoder_path
        pipeline._audio_loudness_lufs = audio_loudness_lufs
        pipeline._audio_true_peak_db = float(audio_true_peak_db)
        pipeline._audio_loudness_max_gain_db = audio_loudness_max_gain_db
        pipeline._block_provider = block_provider
        pipeline._turbo_lora_path = Path(turbo_lora_path) if turbo_lora_path else None
        pipeline._turbo_lora_alpha = turbo_lora_alpha
        pipeline._turbo_lora_scale = turbo_lora_scale
        pipeline._stream_block_group_size = stream_block_group_size
        pipeline.set_dense_dequant_profile(
            dense_dequant_profile,
            attention_qkv_tile_size=dense_dequant_attention_qkv_tile_size,
            ffn_fc2_tile_size=dense_dequant_ffn_fc2_tile_size,
            attention_out_tile_size=dense_dequant_attention_out_tile_size,
        )
        return pipeline

    def set_dense_dequant_profile(
        self,
        profile: str | None,
        *,
        attention_qkv_tile_size: int = 2048,
        ffn_fc2_tile_size: int = 1024,
        attention_out_tile_size: int = 2048,
    ) -> None:
        """Configure an opt-in/provenance dense-dequant profile for main DiT blocks."""

        selected = normalize_dense_dequant_profile(profile)
        self._dense_dequant_profile = selected
        self._dense_dequant_attention_qkv_tile_size = int(attention_qkv_tile_size)
        self._dense_dequant_ffn_fc2_tile_size = int(ffn_fc2_tile_size)
        self._dense_dequant_attention_out_tile_size = int(attention_out_tile_size)
        if self._block_provider is not None:
            set_profile = getattr(self._block_provider, "set_dense_dequant_profile", None)
            if set_profile is not None:
                set_profile(
                    selected,
                    attention_qkv_tile_size=self._dense_dequant_attention_qkv_tile_size,
                    ffn_fc2_tile_size=self._dense_dequant_ffn_fc2_tile_size,
                    attention_out_tile_size=self._dense_dequant_attention_out_tile_size,
                )
        if self.dit is not None and getattr(self.dit, "blocks", None):
            for block in self.dit.blocks:
                apply_dense_dequant_profile_to_block(
                    block,
                    selected,
                    attention_qkv_tile_size=self._dense_dequant_attention_qkv_tile_size,
                    ffn_fc2_tile_size=self._dense_dequant_ffn_fc2_tile_size,
                    attention_out_tile_size=self._dense_dequant_attention_out_tile_size,
                )

    def _memory_guard_boundary(self) -> None:
        """Reassert optional allocator limits and drain reusable MLX/Metal buffers."""
        if self._memory_pressure_guard:
            _apply_mlx_pressure_limits(self._memory_limit_gb)
        _drain_mlx_cache()

    # -- kept components (one process, several clips; off unless set_keep_loaded is called) ------------

    def set_keep_loaded(self, *, dit: bool = False, text_encoder: bool = False, audio_vae: bool = False,
                        video_vae: bool = False) -> None:
        """Keep these low-memory components between calls instead of loading them again for every clip.

        The streamed DiT keeps its block provider (and with ``--dit-resident-gb`` its resident blocks), the
        text encoder its loaded layers (``resident_layers``, fast stream only), the audio VAE its weights, the
        video VAE its decoder (the one the final decode loads; keyframe and reference encoding load their own).
        Each call still runs the same graph on the same weights, so a clip's output does not change.
        """
        self._keep = frozenset(name for name, on in (("dit", dit), ("text_encoder", text_encoder),
                                                     ("audio_vae", audio_vae), ("video_vae", video_vae)) if on)
        self._kept = {name: obj for name, obj in getattr(self, "_kept", {}).items() if name in self._keep}

    def _keeps(self, name: str) -> bool:
        return name in getattr(self, "_keep", ())

    def _obtain(self, name: str, loader):
        """The kept component ``name`` if there is one, else ``loader()`` (kept when asked to)."""
        if not self._keeps(name):
            return loader()
        kept = getattr(self, "_kept", {})
        if name not in kept:
            kept[name] = loader()
            self._kept = kept
        return kept[name]

    def _maybe_arm_video_vae_prewarm(self, forward_index: int, forward_count: int) -> None:
        """Before the last DiT forward: arrange ``--warm-video-vae``'s page-cache read.

        With a streamed DiT the read starts when that forward loads block ``ceil(FRACTION * N)``;
        a resident DiT has no block loads to time it by, so it starts with the forward.
        """
        if not getattr(self, "_prewarm_pending", False) or forward_index != forward_count - 1:
            return
        self._prewarm_pending = False
        from .overhead import overhead_options

        fraction = overhead_options().video_vae_prewarm
        if fraction is None or "video_vae" in getattr(self, "_kept", {}):  # a kept decoder reads no file
            return
        files = _video_vae_decode_files(self._checkpoint_root, self._video_vae_decoder_path, self._video_vae_dtype)

        def start() -> None:
            if self._prewarm_thread is None:
                self._prewarm_thread = _start_page_cache_warm(files)

        provider = self._block_provider
        if provider is None or not hasattr(provider, "load_hook"):
            start()
            return
        threshold = min(int(math.ceil(fraction * provider.block_count)), provider.block_count - 1)

        def hook(index: int) -> None:
            if index >= threshold:
                provider.load_hook = None
                start()

        provider.load_hook = hook

    def _finish_video_vae_prewarm(self) -> None:
        """Wait for the ``--warm-video-vae`` read (if any) before the video VAE load."""
        thread, self._prewarm_thread = getattr(self, "_prewarm_thread", None), None
        if thread is not None:
            thread.join()

    def _release_component(self, name: str) -> None:
        """Drop one phase-owned component and return cached Metal buffers."""
        setattr(self, name, None)
        self._memory_guard_boundary()

    # -- schedule -----------------------------------------------------------------------------

    def _build_schedules(self, num_inference_steps: int, sigmas_video=None):
        """The picture's and the sound's schedule. ``sigmas_video``: the picture's noise level at each forward instead of its
        shifted grid (:func:`~.scheduler.explicit_sigmas`); the sound keeps its own grid of as many forwards."""
        video = MiniMaxH3Scheduler(shift=self.config.sigma_shift_video)
        audio = MiniMaxH3Scheduler(shift=self.config.sigma_shift_audio)
        if sigmas_video is None:
            video.set_timesteps(num_inference_steps)
        else:
            video.set_timesteps(sigmas=explicit_sigmas(sigmas_video, num_inference_steps))
        audio.set_timesteps(num_inference_steps)
        return video, audio

    def _row_timestep_plan(self, layout, video_timesteps, audio_timesteps, held=None):
        """Per-step ``(timestep_indices,)`` against one global timestep table.

        The transformer is handed the same table at every step, so a single
        :class:`ModulationCache` covers the whole run. Conditioning video rows sit at
        ``max(t, 0.999)`` and reference audio rows at ``1.0``, matching the reference. ``held``
        is ``(video, audio)``, a boolean per generated row: rows taken from an earlier clip.
        """
        return self._row_timestep_plan_steps(
            [(layout, t, at) for t, at in zip(video_timesteps.tolist(), audio_timesteps.tolist())], held
        )

    @staticmethod
    def _row_timestep_plan_steps(steps, held=None):
        """:meth:`_row_timestep_plan` over ``(layout, video_t, audio_t)`` per forward.

        The layouts may differ from one forward to the next (a draft canvas, then the full one);
        the table is still the union of every forward, so one modulation cache covers the run.
        """
        per_step = []
        for layout, t, at in steps:
            distinct, inverse = build_row_timesteps(
                layout, float(t), float(at), max(float(t), KEYFRAME_NOISE_AUG), 1.0,
                *(held if held is not None else ()),
            )
            per_step.append((np.array(distinct), np.array(inverse)))

        table = sorted({float(v) for distinct, _ in per_step for v in distinct})
        lookup = {v: i for i, v in enumerate(table)}
        plan = []
        for distinct, inverse in per_step:
            remap = np.array([lookup[float(v)] for v in distinct], dtype=np.int32)
            plan.append(mx.array(remap[inverse].astype(np.int32)))
        return mx.array(np.array(table, dtype=np.float32)), plan

    def _ensure_cache(self, timesteps: mx.array, drop_adaln: bool, verbose: bool):
        key = tuple(round(float(v), 9) for v in timesteps.tolist())
        if self._cache is not None and self._cache_timesteps == key:
            return
        started = time.perf_counter()
        from .overhead import overhead_options

        disk_dir = overhead_options().adaln_cache_dir
        source = "built"
        if disk_dir is not None and self._block_provider is not None:
            from .adaln import adaln_cache_key

            disk_key = adaln_cache_key(
                self._dit_path if self._dit_path is not None else self._block_provider.model_dir,
                timesteps,
                lora_path=self._turbo_lora_path,
                lora_alpha=self._turbo_lora_alpha,
                lora_scale=self._turbo_lora_scale,
                dtype=mx.bfloat16,
                extra={
                    "dense_dequant_profile": str(self._dense_dequant_profile),
                    "tiles": [self._dense_dequant_attention_qkv_tile_size, self._dense_dequant_ffn_fc2_tile_size,
                              self._dense_dequant_attention_out_tile_size],
                },
            )
            disk_path = Path(disk_dir) / f"adaln-{disk_key[:32]}.safetensors"
            loaded = None
            if disk_path.is_file():
                try:
                    loaded = ModulationCache.load_rows(
                        disk_path, timesteps, self._dit_config.hidden_size, self._block_provider.block_count,
                        disk_key, dtype=mx.bfloat16,
                    )
                except Exception as exc:  # unreadable file: rebuild, never trust it
                    print(f"  adaln disk cache unreadable ({type(exc).__name__}: {exc}); rebuilding", flush=True)
                    loaded = None
            if loaded is not None:
                self._cache = loaded
                source = f"disk {disk_path.name}"
            else:
                self._cache, rows = ModulationCache.build_streaming_with_rows(
                    self.dit, self._block_provider, timesteps, dtype=mx.bfloat16
                )
                try:
                    ModulationCache.save_rows(disk_path, rows, disk_key)
                    source = f"built, saved {disk_path.name}"
                except (OSError, RuntimeError) as exc:  # a read-only cache (MLX says RuntimeError): not needed now
                    print(f"  adaln disk cache not saved ({type(exc).__name__}: {exc})", flush=True)
                    source = "built, not saved"
                del rows
        elif self._block_provider is None:
            self._cache = ModulationCache.build(self.dit, timesteps, dtype=mx.bfloat16)
        else:
            self._cache = ModulationCache.build_streaming(
                self.dit,
                self._block_provider,
                timesteps,
                dtype=mx.bfloat16,
            )
        self._cache_timesteps = key
        if verbose:
            print(f"  adaln cache: {len(key)} timesteps, {self._cache.nbytes() / 1e6:.0f} MB "
                  f"in {time.perf_counter() - started:.1f}s" + ("" if source == "built" else f" ({source})"))
        if drop_adaln and self._block_provider is None:
            freed = drop_adaln_weights(self.dit)
            mx.eval(self.dit.parameters())
            if verbose:
                print(f"  dropped adaln projections, freeing {freed / 1e9:.1f} GB")

    # -- sound first --------------------------------------------------------------------------

    @contextmanager
    def _with_lora(self, path):
        """Another Turbo adapter in the streamed DiT for a while. The modulation cache belongs to an adapter, so it is dropped
        on both ways."""
        before = self._turbo_lora_path, self._turbo_lora_alpha, self._turbo_lora_scale
        try:
            with self._block_provider.other_turbo_lora(path):
                self._turbo_lora_path, self._turbo_lora_alpha, self._turbo_lora_scale = Path(path), None, 1.0
                self._cache = self._cache_timesteps = None
                yield
        finally:
            self._turbo_lora_path, self._turbo_lora_alpha, self._turbo_lora_scale = before
            self._cache = self._cache_timesteps = None

    def _denoise_sound(self, lora, num_sigmas, audio_noise, embeds, text_token_tags, num_latent_frames, num_audio_latents,
                       canvas, seed, *, drop_adaln, cache_text_conditioning, verbose):
        """The clip's audio rows from ``audio_noise``, denoised by the adapter at ``lora`` next to a very small video.

        ``num_sigmas - 1`` forwards on the schedules the weights were released with (:data:`SOUND_SHIFTS`). The video
        (:func:`sound_canvas`) is there to give the sound a course of events and is dropped: without one, a line was said twice.
        """
        from .streaming import dit_buffer_cache_at_least, dit_buffer_cache_mb
        from .video_vae import decode_buffer_cache

        video_sched, audio_sched = (MiniMaxH3Scheduler(shift=shift) for shift in SOUND_SHIFTS)
        video_sched.set_timesteps(num_sigmas)
        audio_sched.set_timesteps(num_sigmas)
        pairs = list(zip(video_sched.timesteps.tolist(), audio_sched.timesteps.tolist()))
        ratio, patch_size = self._video_config.spatial_compression_ratio, self._dit_config.patch_size
        height, width = canvas[0] // ratio, canvas[1] // ratio
        layout = build_packed_sequence(text_token_tags, num_latent_frames, height, width, num_audio_latents, patch_size)
        table, plan = self._row_timestep_plan_steps([(layout, t, at) for t, at in pairs])
        # a key of its own: the picture's noise is the one its seed gives without this stage
        shape = (1, self._video_config.latent_channels, num_latent_frames, height, width)
        video = patchify_video_latents(mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.float32), patch_size)
        audio = audio_noise
        if verbose:
            print(f"sound first: {len(pairs)} forwards at {canvas[1]}x{canvas[0]}, {layout.sequence_length:,} rows, "
                  f"{Path(lora).name}", flush=True)
        with self._with_lora(lora), dit_buffer_cache_at_least(SOUND_CACHE_MB):
            self._ensure_cache(table, drop_adaln, verbose)
            refined = None
            if cache_text_conditioning:
                refined = self.dit.precompute_text_conditioning(embeds, block_provider=self._block_provider)
                mx.eval(refined)
            for i, (t, at) in enumerate(pairs):
                started = time.perf_counter()
                # for each forward: the guard below takes the cache away
                with decode_buffer_cache(dit_buffer_cache_mb()):
                    video_pred, audio_pred = profiled_call(
                        "pipeline.dit_forward_step",
                        "dit_forward_total",
                        lambda: self.dit(
                            video[None].astype(mx.bfloat16), audio[None].astype(mx.bfloat16),
                            None if refined is not None else embeds, table, plan[i], layout.token_tags, layout.position_ids,
                            layout.video_indices, layout.audio_indices, layout.text_indices, modulation_cache=self._cache,
                            block_provider=self._block_provider, refined_text=refined,
                        ),
                        metadata={"step_index": i, "stage": "sound", "sequence_length": layout.sequence_length},
                    )
                video = video_sched.step(video_pred[0].astype(mx.float32), t, video)
                audio = audio_sched.step(audio_pred[0].astype(mx.float32), at, audio)
                video_pred = audio_pred = None
                mx.eval(video, audio)
                if self._memory_pressure_guard:
                    self._memory_guard_boundary()
                if verbose:
                    print(f"  sound {i + 1}/{len(pairs)}  {time.perf_counter() - started:.1f}s", flush=True)
        return audio

    # -- draft then refine --------------------------------------------------------------------

    def _matched_audio_sigma(self, video_sigma: float) -> float:
        """Audio sigma at the same point of the base grid as ``video_sigma``.

        Both schedules shift one ``linspace(1, 0, N)`` grid, ``sigma = s*u / (1 + (s-1)*u)``, so a
        video sigma pins ``u`` and with it the audio sigma a normal run pairs it with.
        """
        sv, sa = self.config.sigma_shift_video, self.config.sigma_shift_audio
        u = video_sigma / (sv - (sv - 1.0) * video_sigma)
        return sa * u / (1.0 + (sa - 1.0) * u)

    def _draft_refine_schedule(
        self, num_inference_steps, draft_steps, refine_sigma, refine_steps, refine_audio, audio_extra_steps=0, sigmas_video=None
    ):
        """Split one run into draft forwards (small canvas) and refine forwards (full canvas).

        Without ``refine_sigma`` the normal schedule is cut after ``draft_steps`` forwards (default:
        all but the last) and the full canvas runs the rest of the same grid, so every timestep the
        model sees is one a normal run presents. With ``refine_sigma`` the draft runs the whole
        schedule and ``refine_steps`` forwards go from ``refine_sigma`` down to 0 on a linear grid.

        ``audio_extra_steps`` (``K``, continued-schedule mode only) gives audio ``K`` more forwards
        than video: the audio scheduler is built for ``num_inference_steps + K`` sigmas, and ``K``
        audio-advancing forwards sit between the last draft forward and the first refine forward. Video
        sees the same timesteps as with ``K = 0``; during the extra forwards it is held at the first
        refine timestep (its predictions are discarded), see :meth:`_denoise_draft_refine`.

        ``sigmas_video`` (not with ``refine_sigma``): the picture's noise levels one by one, see :meth:`_build_schedules`.

        Returns ``(video_sched, audio_sched, refine_sched, draft_ts, refine_ts, extra_ts)``:
        ``refine_sched`` is ``None`` when the refine continues ``video_sched``/``audio_sched``; ``*_ts``
        hold one ``(video_t, audio_t)`` per forward; ``extra_ts`` is empty unless ``K > 0``.
        """
        if sigmas_video is not None and refine_sigma is not None:
            raise ValueError("sigmas_video gives every noise level of the picture: no refine_sigma")
        video_sched, audio_sched = self._build_schedules(num_inference_steps, sigmas_video)
        extra = int(audio_extra_steps)
        if extra < 0:
            raise ValueError(f"audio_extra_steps must be >= 0, got {audio_extra_steps}")
        if extra and refine_sigma is not None:
            raise ValueError("audio_extra_steps needs the continued-schedule draft (no refine_sigma)")
        n = video_sched.num_inference_steps
        if extra:
            audio_sched = MiniMaxH3Scheduler(shift=self.config.sigma_shift_audio)
            audio_sched.set_timesteps(int(num_inference_steps) + extra)
            if audio_sched.num_inference_steps != n + extra:
                raise ValueError(
                    f"the audio grid collapsed to {audio_sched.num_inference_steps} forwards; "
                    f"expected {n} + audio_extra_steps={extra}"
                )
        video_ts, audio_ts = video_sched.timesteps.tolist(), audio_sched.timesteps.tolist()
        if refine_sigma is None:
            k = n - 1 if draft_steps is None else int(draft_steps)
            if not 1 <= k <= n - 1:
                raise ValueError(f"draft_steps must be within 1..{n - 1} for a {n}-forward schedule, got {k}")
            if refine_steps is not None and int(refine_steps) != n - k:
                raise ValueError(
                    f"without refine_sigma the full canvas runs the schedule's last {n - k} forward(s); "
                    f"refine_steps={refine_steps} needs refine_sigma"
                )
            if not extra:
                pairs = list(zip(video_ts, audio_ts))
                return video_sched, audio_sched, None, pairs[:k], pairs[k:], []
            draft_pairs = list(zip(video_ts[:k], audio_ts[:k]))
            extra_pairs = [(video_ts[k], audio_ts[k + j]) for j in range(extra)]
            refine_pairs = list(zip(video_ts[k:], audio_ts[k + extra :]))
            return video_sched, audio_sched, None, draft_pairs, refine_pairs, extra_pairs

        # Snapped to float32 like the schedule grid, so `0.8` lands on the grid's own timestep.
        sigma = float(np.float32(refine_sigma))
        if not 0.0 < sigma < 1.0:
            raise ValueError(f"refine_sigma must be in (0, 1), got {refine_sigma}")
        if draft_steps is not None and int(draft_steps) != n:
            raise ValueError(f"refine_sigma refines a finished draft: draft_steps must be {n} (the whole schedule)")
        m = 1 if refine_steps is None else int(refine_steps)
        if m < 1:
            raise ValueError(f"refine_steps must be at least 1, got {refine_steps}")
        refine_sched = MiniMaxH3Scheduler(shift=self.config.sigma_shift_video)
        refine_sched.set_timesteps(sigmas=[sigma * (m - j) / m for j in range(m)] + [0.0])
        refine_video_ts = refine_sched.timesteps.tolist()
        if refine_audio == "hold":
            refine_audio_ts = [1.0] * m
        else:
            refine_audio_ts = [
                float(np.float32(1.0) - np.float32(self._matched_audio_sigma(float(s))))
                for s in refine_sched.sigmas.tolist()[:-1]
            ]
        return (
            video_sched,
            audio_sched,
            refine_sched,
            list(zip(video_ts, audio_ts)),
            list(zip(refine_video_ts, refine_audio_ts)),
            [],
        )

    def _denoise_draft_refine(
        self,
        *,
        schedule,
        timestep_table,
        plan,
        draft_layout,
        layout,
        draft_noise,
        full_noise,
        audio_rows,
        audio_renoise,
        num_latent_frames,
        draft_latent_size,
        latent_size,
        upsample,
        embeds_for_dit,
        refined_text,
        step_times,
        verbose,
        extra_layout=None,
        condition_rows=None,
        draft_condition_rows=None,
        audio_condition_rows=None,
        carry_noise=False,
        keyframes=0,
        audio_locked=False,
    ):
        """Denoise on the draft canvas, move the clean estimate to the full canvas, finish there.

        The video ``x0`` prediction of the last draft forward (``x_t + sigma*v``, the scheduler's
        convention) is resampled over the spatial latent axes only and re-noised to the first refine
        sigma with ``full_noise`` — the full-canvas noise a normal run draws from the same seed —
        because interpolating the noisy state itself would break the noise statistics. With ``carry_noise``
        that noise has the draft's own in its low frequencies (:func:`~.latent_resize.carry_noise`). Audio does
        not depend on the canvas: when the refine continues the schedule it keeps stepping its own
        trajectory untouched; after a finished draft its result is final, and the refine forwards
        see it re-noised to the matching audio sigma (``audio_renoise``) or clean at t = 1.

        Audio-extra forwards (``schedule[5]``, empty by default) run after the last draft forward and
        before the move to the full canvas, and step the audio alone. Their video input is the draft
        canvas's own trajectory state at the first refine timestep — the Euler step the last draft
        forward produced, ``r*x_t + (1 - r)*x0``. After one draft forward from pure noise that is
        exactly the last ``x0`` re-noised to the refine sigma with ``draft_noise`` (``x_t`` *is* that
        noise), so it is deterministic and the video the model sees is the one the draft trajectory
        itself would present next. With ``extra_layout`` (no video rows) the video is dropped instead
        and the forward sees text + audio only. Either way the video predictions are discarded, and
        the move to the full canvas still uses the last draft forward's ``x0`` and ``full_noise``.

        Keyframes: ``draft_condition_rows`` / ``condition_rows`` are the noised keyframe rows of each canvas,
        held at t = 0.999. They go in front of the generated rows of every forward on their canvas, where the
        layouts place them, and are never stepped: only the generated rows are stepped, moved to the full canvas
        and re-noised. The result carries ``condition_rows`` in front again, as a normal run's does. The
        no-video audio-extra layout has neither. With ``upsample="learned"`` the ``keyframes`` pictures, in both
        sizes, correct the enlarged estimate (:func:`~.latent_resize.correct_lowest`). References do not belong to a
        canvas: a clip that has some gives the same rows as both, and the reference sounds as ``audio_condition_rows``,
        which ride in front of the sound in the same way.

        ``audio_locked``: the audio rows are finished (a sound made first): every forward sees them as they are and none steps
        them.
        """
        from .latent_resize import carry_noise as carried, correct_lowest, resize_video_rows

        video_sched, audio_sched, refine_sched, draft_ts, refine_ts = schedule[:5]
        extra_ts = schedule[5] if len(schedule) > 5 else []
        total = len(draft_ts) + len(extra_ts) + len(refine_ts)
        channels = self._video_config.latent_channels
        patch_size = self._dit_config.patch_size

        def forward(video_in, audio_in, lay, i, stage, sigma):
            from .streaming import dit_buffer_cache_mb
            from .video_vae import decode_buffer_cache

            with decode_buffer_cache(dit_buffer_cache_mb()):
                return _forward(video_in, audio_in, lay, i, stage, sigma)

        def _forward(video_in, audio_in, lay, i, stage, sigma):
            return profiled_call(
                "pipeline.dit_forward_step",
                "dit_forward_total",
                lambda: self.dit(
                    video_in[None].astype(mx.bfloat16),
                    with_conditions(audio_condition_rows, audio_in)[None].astype(mx.bfloat16),
                    embeds_for_dit,
                    timestep_table,
                    plan[i],
                    lay.token_tags,
                    lay.position_ids,
                    lay.video_indices,
                    lay.audio_indices,
                    lay.text_indices,
                    modulation_cache=self._cache,
                    block_provider=self._block_provider,
                    refined_text=refined_text,
                ),
                metadata={"step_index": i, "sigma": sigma, "stage": stage, "sequence_length": lay.sequence_length},
            )

        def finish(i, started, stage, *arrays):
            mx.eval(*arrays)
            if self._memory_pressure_guard:
                self._memory_guard_boundary()
            step_times.append(time.perf_counter() - started)
            if verbose:
                print(f"  step {i + 1}/{total} ({stage})  {step_times[-1]:.1f}s", flush=True)

        def with_conditions(conditions, rows):
            return rows if conditions is None else mx.concatenate([conditions, rows])

        def generated(pred, conditions):
            return pred if conditions is None else pred[conditions.shape[0]:]

        x0 = None
        video_rows = draft_noise
        for i, (t, at) in enumerate(draft_ts):
            started = time.perf_counter()
            self._maybe_arm_video_vae_prewarm(i, total)
            video_pred, audio_pred = forward(
                with_conditions(draft_condition_rows, video_rows), audio_rows, draft_layout, i, "draft",
                float(video_sched.sigmas[i].item()),
            )
            video_pred = generated(video_pred[0], draft_condition_rows).astype(mx.float32)
            x0 = video_rows + float(np.float32(1.0) - np.float32(t)) * video_pred
            video_rows = video_sched.step(video_pred, float(t), video_rows)
            if not audio_locked:
                audio_rows = audio_sched.step(generated(audio_pred[0], audio_condition_rows).astype(mx.float32), float(at),
                                              audio_rows)
            video_pred = audio_pred = None
            finish(i, started, "draft", x0, video_rows, audio_rows)

        if extra_ts:
            if extra_layout is None:
                extra_video = with_conditions(draft_condition_rows, video_rows)
                extra_lay, stage = draft_layout, "audio-extra"
            else:
                extra_video = mx.zeros((0, video_rows.shape[-1]), dtype=mx.float32)
                extra_lay, stage = extra_layout, "audio-extra-novideo"
            for j, (t, at) in enumerate(extra_ts):
                i = len(draft_ts) + j
                started = time.perf_counter()
                self._maybe_arm_video_vae_prewarm(i, total)
                _, audio_pred = forward(extra_video, audio_rows, extra_lay, i, stage, float(1.0 - np.float32(t)))
                audio_rows = audio_sched.step(generated(audio_pred[0], audio_condition_rows).astype(mx.float32), float(at),
                                              audio_rows)
                audio_pred = None
                finish(i, started, stage, audio_rows)
            extra_video = None

        (draft_h, draft_w), (full_h, full_w) = draft_latent_size, latent_size
        upsampled = resize_video_rows(
            x0, num_latent_frames, draft_h, draft_w, full_h, full_w, channels, patch_size, upsample
        )
        if upsample == "learned" and keyframes and draft_latent_size != latent_size:
            enlarged = resize_video_rows(
                draft_condition_rows, keyframes, draft_h, draft_w, full_h, full_w, channels, patch_size, upsample
            )
            clip, pictures, enlarged = (
                unpatchify_video_tokens(rows, frames, full_h, full_w, channels, patch_size)
                for rows, frames in ((upsampled, num_latent_frames), (condition_rows, keyframes), (enlarged, keyframes))
            )
            upsampled = patchify_video_latents(correct_lowest(clip, pictures, enlarged), patch_size)
            clip = pictures = enlarged = None
        if carry_noise:
            full_noise = carried(full_noise, draft_noise, num_latent_frames, latent_size, draft_latent_size, channels, patch_size)
        first_t = refine_ts[0][0]
        video_rows = video_sched.scale_noise(upsampled, first_t, full_noise)
        mx.eval(video_rows)
        x0 = upsampled = draft_noise = full_noise = draft_condition_rows = None
        if verbose:
            print(f"  draft -> full canvas: x0 {draft_w}x{draft_h} -> {full_w}x{full_h} latents ({upsample}), "
                  f"re-noised to sigma {1.0 - first_t:.4f}" + (" with the draft's noise" if carry_noise else ""))

        final_audio = audio_rows if refine_sched is not None else None
        for j, (t, at) in enumerate(refine_ts):
            vi = len(draft_ts) + j  # index into the video schedule
            i = vi + len(extra_ts)  # forward index (plan, log)
            started = time.perf_counter()
            if final_audio is None:
                audio_in = audio_rows
            elif audio_renoise is None:
                audio_in = final_audio
            else:
                audio_in = audio_sched.scale_noise(final_audio, at, audio_renoise)
            stepper = refine_sched if refine_sched is not None else video_sched
            sigma = float(stepper.sigmas[j if refine_sched is not None else vi].item())
            self._maybe_arm_video_vae_prewarm(i, total)
            video_pred, audio_pred = forward(with_conditions(condition_rows, video_rows), audio_in, layout, i, "refine",
                                             sigma)
            video_rows = stepper.step(generated(video_pred[0], condition_rows).astype(mx.float32), float(t), video_rows)
            if final_audio is None and not audio_locked:
                audio_rows = audio_sched.step(generated(audio_pred[0], audio_condition_rows).astype(mx.float32), float(at),
                                              audio_rows)
            video_pred = audio_pred = audio_in = None
            finish(i, started, "refine", video_rows, audio_rows)
        return with_conditions(condition_rows, video_rows), with_conditions(audio_condition_rows, audio_rows)

    # -- keyframe conditioning ----------------------------------------------------------------

    def _encode_keyframes(self, images: list, height: int, width: int) -> mx.array:
        """Encode ``fl2va`` keyframes into packed conditioning rows.

        Keyframes are single frames, so they go through the video VAE's **spatial** encoder only —
        none of its 17-frame temporal chunking applies. Two details of the reference are load-bearing
        and easy to miss:

        * the posterior is **sampled**, not taken at its mode, under a generator seeded with 42
          independently of the request seed;
        * the sampled latent is **rounded through float16** before normalization, which is about 11
          bits of every conditioning latent — the released model's conditioning cannot be reproduced
          without it.

        MLX's RNG differs from torch's, so the seed-42 draw is not bit-identical to the reference's;
        the distribution and every other step are.
        """
        from .packing import KEYFRAME_ENCODE_SEED, prepare_keyframe_image

        cfg = self._video_config
        latents_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        latents_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)

        mx.random.seed(KEYFRAME_ENCODE_SEED)
        rows = []
        for index, image in enumerate(images):
            prepared = prepare_keyframe_image(image, height, width, stretch=index == 0)
            pixels = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
            pixels = (pixels / 255.0 - pixel_mean) / pixel_std

            # (1, 3, 1, H, W) -> channels-last for the spatial encoder.
            moments = self.video_vae._encode_clip(mx.array(pixels).transpose(0, 2, 3, 4, 1))
            channels = cfg.latent_channels
            mean, logvar = moments[..., :channels], moments[..., channels:]
            logvar = mx.clip(logvar, -30.0, 20.0)
            std = mx.exp(0.5 * logvar)
            latent = mean + std * mx.random.normal(mean.shape)
            # -> (1, C, 1, H', W'), then the float16 round trip the reference relies on.
            latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
            normalized = (latent - latents_mean) / latents_std
            rows.append(patchify_video_latents(normalized, self._dit_config.patch_size))
        return mx.concatenate(rows)

    def _encode_keyframes_cached(self, images: list, height: int, width: int) -> mx.array:
        """:meth:`_encode_keyframes`, evaluated under ``--video-vae-encode-cache-mb``."""
        from .video_vae import decode_buffer_cache

        with decode_buffer_cache(self._video_vae_encode_cache_mb):
            rows = self._encode_keyframes(images, height, width)
            mx.eval(rows)
        return rows

    # -- Ref2VA references and timeline conditions ---------------------------------------------

    def _encode_visual(self, frames: np.ndarray) -> tuple[mx.array, tuple[int, int, int]]:
        """Encode uint8 ``(F, H, W, 3)`` pixels the way the reference conditions on them.

        One frame goes through the spatial encoder alone; a run of ``17n + 5`` frames through the
        temporal chunking. The posterior is sampled under its own seed-42 draw (a fresh one per
        block, as the reference does per reference) and rounded through float16 before
        normalisation. Returns the patchified rows and ``(latent_frames, latent_h, latent_w)``.
        """
        from .packing import KEYFRAME_ENCODE_SEED

        cfg = self._video_config
        latents_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        latents_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixel_mean = np.array(PIXEL_MEAN, np.float32)
        pixel_std = np.array(PIXEL_STD, np.float32)
        pixels = (np.asarray(frames, dtype=np.float32) / 255.0 - pixel_mean) / pixel_std  # (F, H, W, 3)
        x = mx.array(pixels)[None]  # channels-last (1, F, H, W, 3)
        if x.shape[1] == 1:
            moments = self.video_vae._encode_clip(x)
        else:
            moments = self.video_vae.encode(x.transpose(0, 4, 1, 2, 3)).transpose(0, 2, 3, 4, 1)
        channels = cfg.latent_channels
        mean, logvar = moments[..., :channels], moments[..., channels:]
        std = mx.exp(0.5 * mx.clip(logvar, -30.0, 20.0))
        mx.random.seed(KEYFRAME_ENCODE_SEED)
        latent = mean + std * mx.random.normal(mean.shape)
        latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
        rows = patchify_video_latents((latent - latents_mean) / latents_std, self._dit_config.patch_size)
        mx.eval(rows)
        return rows, (latent.shape[2], latent.shape[3], latent.shape[4])

    def _encode_audio_condition(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        """Encode a stereo ``(2, samples)`` waveform at the audio VAE's rate into channel-major
        conditioning rows (posterior mean, normalised). Returns the rows and the latents per channel."""
        cfg = self._audio_config
        mean, _ = self.audio_vae.encode(mx.array(np.asarray(waveform, np.float32)[:, None, :]))
        latents = mean.transpose(0, 2, 1)  # (2, T, C)
        lat_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, 1, -1)
        lat_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, 1, -1)
        rows = ((latents - lat_mean) / lat_std).reshape(-1, latents.shape[-1]).astype(mx.float32)
        mx.eval(rows)
        return rows, int(latents.shape[1])

    def _encode_drive_audio(self, waveform: np.ndarray, duration_seconds: float) -> mx.array:
        """The locked target audio rows of ``drive_audio``: the recording cut or padded with silence
        to exactly the clip's audio latents (``hop_length`` samples each, so the encoder's strides
        land on whole latents), encoded once as the reference clips are (posterior mean,
        normalised, channel-major). Loads and drops the audio VAE when the pipeline runs low-memory."""
        from .load import load_audio_vae

        num_audio_latents = audio_latent_num_frames(align_num_frames(int(round(duration_seconds * FPS))))
        samples = num_audio_latents * self._audio_config.hop_length
        wave = np.zeros((AUDIO_CHANNELS, samples), dtype=np.float32)
        take = min(samples, waveform.shape[1])
        wave[:, :take] = waveform[:, :take]
        loaded = self.audio_vae is None
        if loaded:
            self.audio_vae = load_audio_vae(self._checkpoint_root / "audio_vae")
        rows, latents = self._encode_audio_condition(wave)
        if loaded and self._low_memory:
            self._release_component("audio_vae")
        if latents != num_audio_latents:
            raise RuntimeError(f"the audio VAE gave {latents} latents for {samples} samples, expected {num_audio_latents}")
        return rows

    def _prepare_references(self, references, height, width, num_frames, ref_image_size, ref_video_size="canvas"):
        """Resolve the request's references into packed order: pictures at their own size
        (``ref_image_size``), videos as 24 fps frames (``ref_video_size``) cut to the clip and down to
        ``17n + 5`` frames, audio as a stereo waveform at the audio VAE's rate cut to the clip."""
        from PIL import Image

        from .packing import (
            MAX_REFERENCE_AUDIOS,
            MAX_REFERENCE_IMAGES,
            MAX_REFERENCE_VIDEOS,
            MAX_REFERENCES,
            reference_image_size,
        )

        kinds = [ref.get("kind") for ref in references]
        if len(kinds) > MAX_REFERENCES or kinds.count("image") > MAX_REFERENCE_IMAGES or (
            kinds.count("audio") > MAX_REFERENCE_AUDIOS or kinds.count("video") > MAX_REFERENCE_VIDEOS
        ):
            raise ValueError("Ref2VA takes at most 9 pictures, 3 videos and 3 audio clips, 12 references in total")
        rate = self._audio_config.sampling_rate
        max_samples = int(num_frames / FPS * rate)

        def stereo(wave):
            wave = np.asarray(wave, np.float32)
            if wave.ndim == 1:
                wave = wave[None]
            if wave.shape[0] == 1:
                wave = np.repeat(wave, AUDIO_CHANNELS, axis=0)
            if wave.shape[0] != AUDIO_CHANNELS or wave.shape[1] == 0:
                raise ValueError(f"reference audio must be a mono or stereo waveform, got {wave.shape}")
            return wave[:, :max_samples]

        prepared = []
        for ref in references:
            kind = ref.get("kind")
            if kind == "image":
                image = ref["image"].convert("RGB")
                ref_h, ref_w = reference_image_size(image.size[0], image.size[1], width, height, ref_image_size)
                if image.size != (ref_w, ref_h):
                    image = image.resize((ref_w, ref_h), Image.Resampling.LANCZOS)
                prepared.append({"kind": "image", "image": image, "waveform": None})
            elif kind == "audio":
                if int(ref.get("sample_rate", rate)) != rate:
                    raise ValueError(f"reference audio must be at {rate} Hz, got {ref.get('sample_rate')}")
                prepared.append({"kind": "audio", "image": None, "waveform": stereo(ref["waveform"])})
            elif kind == "video":
                # ComfyUI ("canvas"): the 768-pixel canvas of the video's own aspect ratio, or its own size snapped
                # to 32 when it is smaller. "match" first scales it down to the clip's area, like a picture.
                frames = np.asarray(ref["frames"], dtype=np.uint8)[:num_frames]
                n = frames.shape[0]
                while n % 17 != 5:
                    n -= 1
                if n < 5:
                    raise ValueError("a reference video needs at least 5 frames at 24 fps")
                frames = frames[:n]
                fh, fw = frames.shape[1:3]
                ch, cw = resolve_canvas_size(fw, fh)
                if ref_video_size == "match":
                    ch, cw = reference_image_size(fw, fh, width, height, "match")
                elif ref_video_size != "canvas":
                    raise ValueError(f"ref_video_size must be 'canvas' or 'match', got {ref_video_size!r}")
                elif fw * fh < cw * ch:
                    ch, cw = max(32, round(fh / 32) * 32), max(32, round(fw / 32) * 32)
                if (fh, fw) != (ch, cw):
                    frames = np.stack([np.asarray(Image.fromarray(f).resize((cw, ch), Image.Resampling.LANCZOS))
                                       for f in frames])
                wave = ref.get("waveform")
                if wave is not None and int(ref.get("sample_rate", rate)) != rate:
                    raise ValueError(f"reference audio must be at {rate} Hz, got {ref.get('sample_rate')}")
                prepared.append({"kind": "video", "image": None, "frames": frames,
                                 "sampled": frames[::FPS // 2],  # what the conditioner sees: 2 fps
                                 "waveform": None if wave is None else stereo(wave)})
            else:
                raise ValueError(f"unsupported reference kind {kind!r}")
        return prepared

    def _encode_conditions(self, prepared, motion_context, timeline):
        """VAE-encode references and the motion-context tail into rows in packed order:
        timeline video, timeline audio, then the references. Loads and drops each VAE when the
        pipeline runs low-memory."""
        from .load import load_audio_vae, load_video_vae
        from .packing import ReferenceBlock
        from .video_vae import decode_buffer_cache

        video_rows, audio_rows, blocks = [], [], []
        needs_video = (motion_context is not None) or any(r["kind"] in ("image", "video") for r in prepared)
        needs_audio = any(r["waveform"] is not None for r in prepared) or (
            motion_context is not None and motion_context.get("waveform") is not None
        )
        if needs_video:
            if self._low_memory:
                self.video_vae = load_video_vae(self._checkpoint_root / "video_vae", encoder_only=True)
            encoded = {}
            with decode_buffer_cache(self._video_vae_encode_cache_mb):
                if motion_context is not None:
                    rows, _ = self._encode_visual(motion_context["frames"])
                    video_rows.append(rows)
                for index, ref in enumerate(prepared):
                    if ref["kind"] == "image":
                        encoded[index] = self._encode_visual(np.asarray(ref["image"], dtype=np.uint8)[None])
                    elif ref["kind"] == "video":
                        encoded[index] = self._encode_visual(ref["frames"])
            if self._low_memory:
                self._release_component("video_vae")
        else:
            encoded = {}
        audio_encoded = {}
        if needs_audio:
            if self._low_memory:
                self.audio_vae = load_audio_vae(self._checkpoint_root / "audio_vae")
            if motion_context is not None and motion_context.get("waveform") is not None:
                rows, _ = self._encode_audio_condition(motion_context["waveform"])
                audio_rows.append(rows)
            for index, ref in enumerate(prepared):
                if ref["waveform"] is not None:
                    audio_encoded[index] = self._encode_audio_condition(ref["waveform"])
            if self._low_memory:
                self._release_component("audio_vae")
        for index, ref in enumerate(prepared):
            sound = 0
            if index in audio_encoded:  # an audio clip, or a video's soundtrack (packed before its frames)
                rows, sound = audio_encoded[index]
                audio_rows.append(rows)
            if ref["kind"] in ("image", "video"):
                rows, (lf, lh, lw) = encoded[index]
                video_rows.append(rows)
                blocks.append(ReferenceBlock(ref["kind"], lf, lh, lw, sound))
            else:
                blocks.append(ReferenceBlock("audio", num_audio_latents=sound))
        host = lambda rows: mx.array(np.array(mx.concatenate(rows)), dtype=mx.float32) if rows else None
        return host(video_rows), host(audio_rows), blocks

    # -- generation ---------------------------------------------------------------------------

    def __call__(
        self,
        prompt: str,
        duration_seconds: float = 5.0,
        aspect: tuple[int, int] = (16, 9),
        num_inference_steps: int = 16,
        seed: int = 0,
        images: list | None = None,
        keyframe_anchors: tuple[str, ...] = (),
        height: int | None = None,
        width: int | None = None,
        drop_adaln: bool = True,
        block_cache_config: BlockCacheConfig | None = None,
        cache_text_conditioning: bool = False,
        references: list | None = None,
        ref_image_size: str = "match",
        ref_video_size: str = "canvas",
        motion_context: dict | None = None,
        verbose: bool = True,
        draft_height: int | None = None,
        draft_width: int | None = None,
        draft_steps: int | None = None,
        refine_sigma: float | None = None,
        refine_steps: int | None = None,
        draft_upsample: str = "bilinear",
        draft_carry_noise: bool = False,
        refine_audio: str = "renoise",
        audio_extra_steps: int = 0,
        audio_extra_context: str = "draft",
        picture_match_tone: bool = False,
        sound_lora: str | Path | None = None,
        sound_steps: int = 5,
        picture_prompt: str | None = None,
        decode_video: bool = True,
        decode_audio: bool = True,
        drive_audio: np.ndarray | None = None,
        video_sink=None,
        hold_tail: "ClipTail | None" = None,
        save_tail: bool = False,
        sigmas_video: list[float] | None = None,
    ) -> GenerationResult:
        """Generate a clip.

        Args:
            duration_seconds: 5 to 15; snapped up to the ``17n + 5`` frame grid the VAE encodes.
            num_inference_steps: the weights are CFG-distilled, so each step is one forward.
            keyframe_anchors: ``"first"`` / ``"last"`` per conditioning keyframe, in packed order.
            height, width: override the canvas ``aspect`` would resolve to. Both must be multiples
                of 32. H3 was released for a 768-pixel short edge only, so anything else is
                off-distribution — useful for exercising the pipeline, not for quality.
            cache_text_conditioning: disabled-by-default candidate that precomputes the refined
                text stream once and reuses it for every denoising DiT call.
            references: Ref2VA references in packed order (needs the Ref2VA transformer), each
                ``{"kind": "image", "image": PIL.Image}`` (EXIF-transposed) or
                ``{"kind": "video", "frames": uint8 (n, H, W, 3) at 24 fps, "waveform": its sound or None,
                "sample_rate": int}`` or ``{"kind": "audio", "waveform": (channels, samples),
                "sample_rate": int}`` at the audio VAE's rate. Pictures are labelled ``<Picture i>``,
                videos ``<Video k>`` (their sound first, as an ``<Audio j>`` of its own), audio ``<Audio j>``.
            ref_image_size: ``"match"`` (default, ComfyUI's) scales a picture down to the canvas
                area; ``"max"`` keeps up to a 2048-pixel short edge (several times more rows).
            ref_video_size: ``"canvas"`` (default, ComfyUI's) puts a reference video on the 768-pixel
                canvas of its own aspect ratio (its own size when smaller); ``"match"`` scales it down
                to the clip's area. A video adds about as many rows as the clip itself at ``"match"``.
            motion_context: continue an earlier clip: ``{"frames": uint8 (n, H, W, 3)`` — its last
                ``17k + 5`` frames at this canvas — ``"waveform": (2, samples) or None`` — its
                audio ending at the same instant, at the audio VAE's rate}. The frames are pinned
                at the head of this clip and the audio window ends where they end; the head is cut
                off the result, so the returned clip is the continuation alone. With ``"match_tone": True``
                its first frames are eased in from the tone of the last pinned one (see ``join_tone``).
            draft_height, draft_width: draft-then-refine (off unless both are given): denoise the
                first ``draft_steps`` forwards on this smaller canvas, upsample the clean estimate in
                latent space, re-noise it and finish on the full canvas, which is decoded once.
                Text and keyframe (``images``) runs, not references or a motion context: keyframes are
                encoded on both canvases and held at t = 0.999. See :meth:`_draft_refine_schedule` for
                ``draft_steps``, ``refine_sigma`` and ``refine_steps``, and :meth:`_denoise_draft_refine`
                for audio.
            draft_upsample: latent resampling kernel, ``"bilinear"`` (default: the smallest error
                against a full-canvas encode of the same clip), ``"bicubic"``, ``"lanczos3"`` or
                ``"dct"`` (every detail of the draft at its full strength), or ``"learned"`` (fitted to the video
                VAE, for drafts of 2/3 or 1/2 of the sides: see :mod:`~.latent_resize`).
            draft_carry_noise: the full canvas goes on with the draft's noise in its low frequencies
                instead of new noise only (off by default). See :func:`~.latent_resize.carry_noise`.
            refine_audio: after a finished draft (``refine_sigma``), the refine forwards see the final
                audio re-noised to the matching audio sigma (``"renoise"``) or clean at t = 1
                (``"hold"``); the draft's audio is the output either way.
            audio_extra_steps: draft-then-refine without ``refine_sigma``: give audio this many more
                forwards than video (0, the default, is off). They run between the last draft forward
                and the refine and step the audio alone; video keeps its exact draft/refine treatment.
            audio_extra_context: what video those extra forwards see: ``"draft"`` (default) the draft
                canvas's trajectory state at the refine timestep, ``"none"`` no video rows at all
                (text + audio only, a far shorter sequence).
            picture_match_tone: give the whole clip the colours of the picture it starts from (off by default): one small
                change of colour, measured on the first decoded frame. See :mod:`.picture_tone`. A saved tail carries
                it on to the clip that continues this one.
            sound_lora: make the sound first (``None``, the default, is off): with this Turbo adapter instead of the run's own,
                in ``sound_steps - 1`` forwards next to a very small video that is dropped. The picture's forwards then see it clean
                (``t = 1``) and never step it, as with ``drive_audio``. For a two-step picture adapter, whose own sound adds a
                rumble and, in long clips, loses words. Text and keyframe runs on a streamed DiT with a Turbo adapter.
            picture_prompt: another prompt for the picture's forwards (``None``, the default, gives them ``prompt``); the
                sound is made from ``prompt``. Without the spoken words in it the picture cannot write them out as a
                subtitle, and the mouth follows the finished sound. Needs ``sound_lora``.
            decode_video: ``False`` skips the video VAE (load and decode): ``result.video`` is
                ``None``. For sound-only requests, e.g. a voice line on a 32x32 canvas.
            decode_audio: ``False`` skips the audio VAE decode: ``result.audio`` is ``None``.
            drive_audio: lock this recording into the clip, ``(2, samples)`` float32 at the audio
                VAE's rate (``None``, the default, is off). It is cut or padded with silence to the
                clip's audio latents, encoded once (posterior mean, normalised) and placed in the
                target audio rows, which are labelled clean (``t = 1``) at every forward and never
                stepped: the model hears the recording where its own audio would be and draws the
                picture to match it. Not with a motion context.
            video_sink: ``--stream-mux``: a :class:`~minimax_h3_mlx.stream_mux.StreamMux`. On the
                low-memory route with both decoders and nothing held or pinned, audio is decoded first,
                ffmpeg is started on it, and every finished chunk of frames is handed to the sink
                while the next one decodes; ``video_sink.started`` tells the caller to
                ``finish()`` it instead of muxing ``result.video`` itself. Ignored elsewhere.
            hold_tail: continue the clip this latent tail was taken from (:mod:`.clip_tail`): its
                frames and sound are the first latent steps here, held instead of generated, and
                they are cut off the result, which starts on the first new frame. The canvas must be
                the earlier clip's. Not with a motion context, keyframes, drive_audio, a loudness
                target or draft-then-refine.
            save_tail: also return this clip's own tail, as ``result.tail``.
            sigmas_video: the picture's noise level at each forward (the first is 1), instead of the grid its shift gives;
                ``num_inference_steps`` is one more than there are. The sound keeps its grid. Not with ``refine_sigma``.
        """
        run_started = time.perf_counter()
        self._prewarm_thread = None
        self._prewarm_pending = bool(self._low_memory and decode_video and self._checkpoint_root is not None)
        self._tone_picture, self._tone = None, None if hold_tail is None else hold_tail.tone
        if picture_match_tone and (not images or tuple(keyframe_anchors)[:1] != ("first",)):
            raise ValueError("picture_match_tone needs a picture for the first frame")
        if drive_audio is not None:
            if audio_extra_steps or refine_sigma is not None:
                raise ValueError("drive_audio is the finished sound: no audio_extra_steps and no refine_sigma")
            if motion_context is not None:
                raise ValueError("drive_audio cannot be combined with a motion context")
            drive_audio = np.asarray(drive_audio, dtype=np.float32)
            if drive_audio.ndim != 2 or drive_audio.shape[0] != AUDIO_CHANNELS or drive_audio.shape[1] == 0:
                raise ValueError(f"drive_audio must be a (2, samples) waveform, got {drive_audio.shape}")
        if hold_tail is not None:
            if motion_context is not None or images or draft_height is not None or draft_width is not None:
                raise ValueError("hold_tail cannot be combined with a motion context, keyframes or draft-then-refine")
            if drive_audio is not None or not decode_video or not decode_audio:
                raise ValueError("hold_tail continues picture and sound: no drive_audio, and both are decoded")
            if self._audio_loudness_lufs is not None:
                raise ValueError("hold_tail keeps the gain of the clip it continues: no loudness target")
        if (not decode_video or not decode_audio) and motion_context is not None:
            raise ValueError("decode_video=False / decode_audio=False cannot be combined with a motion context")
        if sound_lora is not None:
            if references is not None or motion_context is not None or hold_tail is not None or drive_audio is not None:
                raise ValueError("sound_lora makes the sound of a text or keyframe run: no references, context, tail or drive_audio")
            if audio_extra_steps or refine_sigma is not None:
                raise ValueError("sound_lora finishes the sound before the picture: no audio_extra_steps and no refine_sigma")
            if int(sound_steps) < 2:
                raise ValueError(f"sound_steps counts sigmas: at least 2, got {sound_steps}")
            if self._turbo_lora_path is None or not (self._low_memory or self._block_provider is not None):
                raise ValueError("sound_lora needs a Turbo adapter for the picture and streamed blocks")
        if picture_prompt is not None and sound_lora is None:
            raise ValueError("picture_prompt needs sound_lora: the sound has to be made before the picture, from prompt")
        if picture_prompt == prompt:
            picture_prompt = None
        drive_rows = None
        conditioned = references is not None or motion_context is not None or hold_tail is not None
        draft = draft_height is not None or draft_width is not None
        if draft:
            from .latent_resize import KERNELS, learned_ratio

            if draft_height is None or draft_width is None:
                raise ValueError("draft-then-refine needs both draft_height and draft_width")
            if draft_height <= 0 or draft_width <= 0 or draft_height % 32 or draft_width % 32:
                raise ValueError(f"the draft canvas must be positive multiples of 32, got {draft_width}x{draft_height}")
            if motion_context is not None or hold_tail is not None:
                raise ValueError("draft-then-refine does not continue a clip (no motion context, no held tail)")
            if references is not None and (audio_extra_steps or refine_sigma is not None):
                raise ValueError("audio_extra_steps and refine_sigma support text and keyframe runs (no references)")
            if block_cache_config is not None:
                raise ValueError("draft-then-refine cannot be combined with the residual block cache")
            if draft_upsample not in KERNELS:
                raise ValueError(f"draft_upsample must be one of {sorted(KERNELS)}, got {draft_upsample!r}")
            canvas = resolve_canvas_size(*aspect) if height is None or width is None else (height, width)
            if draft_upsample == "learned" and (draft_height, draft_width) != canvas:
                learned_ratio((draft_height, draft_width), canvas)
            if refine_audio not in ("renoise", "hold"):
                raise ValueError(f"refine_audio must be 'renoise' or 'hold', got {refine_audio!r}")
            if audio_extra_context not in ("draft", "none"):
                raise ValueError(f"audio_extra_context must be 'draft' or 'none', got {audio_extra_context!r}")
            # Built (and validated) before anything loads; the schedulers are first stepped in the loop.
            draft_schedule = self._draft_refine_schedule(
                num_inference_steps, draft_steps, refine_sigma, refine_steps, refine_audio, audio_extra_steps, sigmas_video
            )
        elif draft_steps is not None or refine_sigma is not None or refine_steps is not None or audio_extra_steps or draft_carry_noise:
            raise ValueError(
                "draft_steps, refine_sigma, refine_steps, audio_extra_steps and draft_carry_noise need a draft canvas "
                "(draft_height, draft_width)"
            )
        if conditioned and images:
            raise ValueError("keyframe `images` cannot be combined with Ref2VA references or a motion context")
        if len(keyframe_anchors) != len(images or ()):
            raise ValueError(
                f"one keyframe anchor per image: {len(images or ())} images, {len(keyframe_anchors)} anchors"
            )
        prepared_refs, timeline, ref_presentation = [], (), None
        draft_images = draft_condition_rows = None
        if conditioned:
            from .packing import motion_context_conditions

            if height is None or width is None:
                height, width = resolve_canvas_size(*aspect)
            planned_frames = align_num_frames(int(round(duration_seconds * FPS)))
            prepared_refs = self._prepare_references(references or [], height, width, planned_frames, ref_image_size,
                                                     ref_video_size)
            ref_presentation = [(r["kind"], r["sampled"] if r["kind"] == "video" else r["image"],
                                 r["waveform"] is not None) for r in prepared_refs]
            if motion_context is not None:
                context_frames = int(np.asarray(motion_context["frames"]).shape[0])
                if np.asarray(motion_context["frames"]).shape[1:3] != (height, width):
                    raise ValueError("motion-context frames must already be on the canvas")
                if context_frames >= planned_frames:
                    raise ValueError("the pinned head must be shorter than the clip")
                wave = motion_context.get("waveform")
                audio_latents = 0 if wave is None else int(np.asarray(wave).shape[-1]) // self._audio_config.hop_length
                timeline = motion_context_conditions(context_frames, audio_latents)

        if images:
            # As in the reference (before_encoder: keyframes "already prepared onto the target canvas"): the first
            # keyframe is stretched onto the canvas, a later one cover-cropped, *before* the text encoder sees
            # them. Handing the vision tower the raw file instead makes its token count follow the source
            # (a 4000x3000 still: 11,750 vision rows instead of 405 at 864x480) and conditions on another view.
            from .packing import prepare_keyframe_image

            if height is None or width is None:
                height, width = resolve_canvas_size(*aspect)
            images = [prepare_keyframe_image(image, height, width, stretch=index == 0)
                      for index, image in enumerate(images)]
            if picture_match_tone:
                self._tone_picture = np.asarray(images[0], np.uint8)
            if draft:
                # The draft canvas sees every keyframe *stretched* from the full canvas, the same map its clean
                # estimate takes back onto the full canvas (a cover-crop would shift a later keyframe's content).
                draft_images = [prepare_keyframe_image(image, draft_height, draft_width, stretch=True)
                                for image in images]

        if self._low_memory:
            from .overhead import overhead_options
            from .text_encoder import MiniMaxH3TextEncoder

            opts = overhead_options()
            load_vision = bool(images) or any(r[0] in ("image", "video") for r in ref_presentation or ())
            keep_te = self._keeps("text_encoder") and not load_vision and opts.text_encoder_fast_stream

            def load_text_encoder():
                return profiled_call(
                    "load.text_encoder_low_memory",
                    "load_overhead",
                    lambda: MiniMaxH3TextEncoder(
                        self._text_encoder_path,
                        load_vision=load_vision,
                        verbose=verbose,
                        tokenizer_dir=self._checkpoint_root / "tokenizer",
                        processor_dir=self._checkpoint_root / "processor",
                        stream_layers=True,
                        vision_dir=self._vision_encoder_path,
                        fast_stream=opts.text_encoder_fast_stream,
                        prefetch_layers=opts.text_encoder_prefetch_layers,
                        **({"resident_layers": True} if keep_te else {}),
                    ),
                    eval_output=False,
                )

            self.text_encoder = self._obtain("text_encoder", load_text_encoder) if keep_te else load_text_encoder()

        # 1. Text conditioning. Keyframe vision blocks come back tagged as *video* rows.
        prompt_embeds, text_token_tags, *picture_text = profiled_call(
            "pipeline.text_encoder_encode",
            "text_conditioning",
            (lambda: self.text_encoder.encode(prompt, references=ref_presentation))
            if conditioned
            else (lambda: self.text_encoder.encode(prompt, images, **({"also": picture_prompt} if picture_prompt else {}))),
            metadata={"has_images": bool(images), "references": len(prepared_refs)},
        )
        if self._low_memory:
            prompt_embeds = detach_bfloat16(prompt_embeds)
            text_token_tags = np.array(text_token_tags, copy=True)
            if picture_text:
                picture_text = [detach_bfloat16(picture_text[0]), np.array(picture_text[1], copy=True)]
            self._release_component("text_encoder")

            if images:
                # Keyframes go through the video VAE encoder now, while nothing else is resident, and only their
                # conditioning rows stay; the DiT is loaded after. Encoding reads only the encoder (0.7 GB of the
                # 10.4 GB float32 VAE), so the decoder is left out, as for Ref2VA references.
                from .load import load_video_vae

                self.video_vae = profiled_call(
                    "load.video_vae_keyframes_low_memory",
                    "load_overhead",
                    lambda: load_video_vae(self._checkpoint_root / "video_vae", encoder_only=True),
                    eval_output=False,
                )
                early_condition_rows = profiled_call(
                    "pipeline.encode_keyframes",
                    "conditioning_encode",
                    lambda: self._encode_keyframes_cached(images, height, width),
                )
                early_condition_rows = mx.array(np.array(early_condition_rows), dtype=mx.float32)
                if draft_images is not None:
                    draft_condition_rows = profiled_call(
                        "pipeline.encode_keyframes_draft",
                        "conditioning_encode",
                        lambda: self._encode_keyframes_cached(draft_images, draft_height, draft_width),
                    )
                    draft_condition_rows = mx.array(np.array(draft_condition_rows), dtype=mx.float32)
                self._release_component("video_vae")
            if conditioned:
                # references and the motion-context tail are encoded now, while nothing else is
                # resident; the DiT is loaded after
                early_conditions = profiled_call(
                    "pipeline.encode_references",
                    "conditioning_encode",
                    lambda: self._encode_conditions(prepared_refs, motion_context, timeline),
                    eval_output=False,
                )
            if drive_audio is not None:
                drive_rows = profiled_call(
                    "pipeline.encode_drive_audio",
                    "conditioning_encode",
                    lambda: self._encode_drive_audio(drive_audio, duration_seconds),
                    eval_output=False,
                )

            from .streaming import load_streaming_dit

            self.dit, self._block_provider = self._obtain("dit", lambda: profiled_call(
                "load.streaming_transformer_low_memory",
                "load_overhead",
                lambda: load_streaming_dit(
                    self._dit_path,
                    turbo_lora_path=self._turbo_lora_path,
                    turbo_lora_alpha=self._turbo_lora_alpha,
                    turbo_lora_scale=self._turbo_lora_scale,
                    block_load_mode=self._block_load_mode,
                    stream_block_group_size=self._stream_block_group_size,
                    verbose=verbose,
                ),
                eval_output=False,
            ))
            self.set_dense_dequant_profile(
                self._dense_dequant_profile,
                attention_qkv_tile_size=self._dense_dequant_attention_qkv_tile_size,
                ffn_fc2_tile_size=self._dense_dequant_ffn_fc2_tile_size,
                attention_out_tile_size=self._dense_dequant_attention_out_tile_size,
            )
            if self._memory_pressure_guard:
                self._memory_guard_boundary()

        sound_text = prompt_embeds, text_token_tags
        if picture_text:  # from here on the text is the picture's
            prompt_embeds, text_token_tags = picture_text

        # 2. Geometry.
        if height is None or width is None:
            height, width = resolve_canvas_size(*aspect)
        elif height % 32 or width % 32:
            raise ValueError(f"`height` and `width` must be multiples of 32, got {height}x{width}.")
        num_frames = align_num_frames(int(round(duration_seconds * FPS)))
        num_latent_frames = video_latent_num_frames(num_frames)
        ratio = self._video_config.spatial_compression_ratio
        latent_height, latent_width = height // ratio, width // ratio
        num_audio_latents = audio_latent_num_frames(num_frames)
        patch_size = self._dit_config.patch_size
        if drive_audio is not None and drive_rows is None:
            drive_rows = profiled_call(
                "pipeline.encode_drive_audio",
                "conditioning_encode",
                lambda: self._encode_drive_audio(drive_audio, duration_seconds),
                eval_output=False,
            )

        audio_condition_rows = None
        if conditioned:
            if not self._low_memory:
                early_conditions = self._encode_conditions(prepared_refs, motion_context, timeline)
            ref_condition_rows, audio_condition_rows, reference_blocks = early_conditions
            layout = build_ref2va_packed_sequence(
                text_token_tags,
                reference_blocks,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                patch_size,
                timeline,
            )
            if layout.num_condition_audio_rows != (0 if audio_condition_rows is None else audio_condition_rows.shape[0]):
                raise RuntimeError("audio condition rows do not match the packed layout")
        else:
            layout = build_packed_sequence(
                text_token_tags,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                patch_size,
                keyframe_anchors,
            )
        if verbose:
            print(f"canvas {width}x{height}, {num_frames} frames ({num_latent_frames} latent), "
                  f"{num_audio_latents} audio latents")
            print(f"packed sequence: {layout.sequence_length:,} rows "
                  f"({len(text_token_tags):,} text, {layout.num_condition_video_rows:,} condition)")
        if draft:
            draft_latent_height, draft_latent_width = draft_height // ratio, draft_width // ratio
            if conditioned:  # the references keep their own size: the same rows next to either canvas
                draft_layout = build_ref2va_packed_sequence(
                    text_token_tags,
                    reference_blocks,
                    num_latent_frames,
                    draft_latent_height,
                    draft_latent_width,
                    num_audio_latents,
                    patch_size,
                )
            else:
                draft_layout = build_packed_sequence(
                    text_token_tags,
                    num_latent_frames,
                    draft_latent_height,
                    draft_latent_width,
                    num_audio_latents,
                    patch_size,
                    keyframe_anchors,
                )
            if verbose:
                print(f"draft canvas {draft_width}x{draft_height}: {draft_layout.sequence_length:,} rows"
                      + (f" ({draft_layout.num_condition_video_rows:,} condition)" if images or conditioned else ""))
            extra_layout = None
            if draft_schedule[5] and audio_extra_context == "none":
                # No video rows: text + audio only. The audio rows keep the full canvas's rotary
                # coordinates (their width pins follow the clip's aspect), text is unchanged.
                extra_layout = build_packed_sequence(
                    text_token_tags, 0, latent_height, latent_width, num_audio_latents, patch_size
                )
                if verbose:
                    print(f"audio-extra (no video): {extra_layout.sequence_length:,} rows")

        # 3. Keyframe conditioning rows, encoded before any request noise is drawn.
        condition_rows = None
        if conditioned:
            condition_rows = ref_condition_rows
            if layout.num_condition_video_rows != (0 if condition_rows is None else condition_rows.shape[0]):
                raise RuntimeError("video condition rows do not match the packed layout")
        elif images and self._low_memory:
            condition_rows = early_condition_rows  # encoded above, before the DiT was loaded
        elif images:
            condition_rows = profiled_call(
                "pipeline.encode_keyframes",
                "conditioning_encode",
                lambda: self._encode_keyframes_cached(images, height, width),
            )
            if draft_images is not None:
                draft_condition_rows = profiled_call(
                    "pipeline.encode_keyframes_draft",
                    "conditioning_encode",
                    lambda: self._encode_keyframes_cached(draft_images, draft_height, draft_width),
                )
        if draft and not conditioned and draft_layout.num_condition_video_rows != (
            0 if draft_condition_rows is None else draft_condition_rows.shape[0]
        ):
            raise RuntimeError("draft keyframe rows do not match the draft layout")

        # 4. Initial noise. Draw order matches the reference — the conditioning noise comes off the
        #    request generator first, then video, then audio — so a seed reproduces the same run.
        mx.random.seed(seed)
        if condition_rows is not None:
            condition_noise = mx.random.normal(condition_rows.shape).astype(mx.float32)
            # Anchors are not fully clean: they are noised to t = 0.999 and held there every step.
            condition_rows = MiniMaxH3Scheduler(shift=self.config.sigma_shift_video).scale_noise(
                condition_rows, KEYFRAME_NOISE_AUG, condition_noise
            )

        latents = mx.random.normal(
            (1, self._video_config.latent_channels, num_latent_frames, latent_height, latent_width)
        ).astype(mx.float32)
        video_rows = patchify_video_latents(latents, patch_size)
        audio_rows = mx.random.normal(
            (num_audio_latents * AUDIO_CHANNELS, self._audio_config.latent_channels)
        ).astype(mx.float32)
        held = None
        if hold_tail is not None:
            # the end of the earlier clip is this clip's start: known rows, held at the timesteps of a keyframe
            # (picture, with a keyframe's touch of noise) and of a reference clip (sound), never stepped
            from .clip_tail import held_rows

            tail_video, tail_audio, *held = held_rows(
                hold_tail, num_latent_frames, latent_height, latent_width, num_audio_latents, patch_size
            )
            held_v, held_a = (mx.array(mask)[:, None] for mask in held)
            video_rows = mx.where(
                held_v,
                MiniMaxH3Scheduler(shift=self.config.sigma_shift_video).scale_noise(
                    tail_video, KEYFRAME_NOISE_AUG, video_rows
                ),
                video_rows,
            )
            audio_rows = mx.where(held_a, tail_audio, audio_rows)
            if verbose:
                print(f"continuing a clip from its latent: {hold_tail.video.shape[2]} latent frames and "
                      f"{hold_tail.audio.shape[2]} audio latents held, gain {hold_tail.gain:.4f}")
        if drive_rows is not None:
            # the noise is still drawn, so the video noise of a seed is the same with or without a lock
            if drive_rows.shape != audio_rows.shape:
                raise RuntimeError(f"drive audio rows {drive_rows.shape} do not match the clip's {audio_rows.shape}")
            audio_rows = drive_rows
        if condition_rows is not None:
            video_rows = mx.concatenate([condition_rows, video_rows])
        if audio_condition_rows is not None:
            # reference / context audio rides along clean (t = 1.0) and is never written back
            audio_rows = mx.concatenate([audio_condition_rows, audio_rows])
        if draft:
            # Drawn after every normal draw, so the full-canvas video noise (used at the re-noise)
            # and the audio noise are exactly a normal run's.
            draft_video_rows = patchify_video_latents(
                mx.random.normal(
                    (1, self._video_config.latent_channels, num_latent_frames, draft_latent_height, draft_latent_width)
                ).astype(mx.float32),
                patch_size,
            )
            if conditioned:
                draft_condition_rows = condition_rows  # with the noise they have next to the full canvas
            elif draft_condition_rows is not None:
                # The draft keyframes are held at t = 0.999 like the full canvas's. Their noise follows the draft
                # video noise; only the audio re-noise of a finished draft (refine_sigma, "renoise") is drawn after
                # it. A text run has no draft keyframes, so its draws are untouched.
                draft_condition_rows = MiniMaxH3Scheduler(shift=self.config.sigma_shift_video).scale_noise(
                    draft_condition_rows,
                    KEYFRAME_NOISE_AUG,
                    mx.random.normal(draft_condition_rows.shape).astype(mx.float32),
                )

        audio_locked = drive_rows is not None or sound_lora is not None
        if sound_lora is not None:
            audio_rows = self._denoise_sound(
                sound_lora, int(sound_steps), audio_rows, sound_text[0].astype(mx.bfloat16), sound_text[1], num_latent_frames,
                num_audio_latents, sound_canvas(height, width), seed, drop_adaln=drop_adaln,
                cache_text_conditioning=cache_text_conditioning, verbose=verbose,
            )
        sound_text = picture_text = None
        if draft and audio_locked:  # clean at every forward, like a reference clip
            draft_schedule = (*draft_schedule[:3], *([(t, 1.0) for t, _ in ts] for ts in draft_schedule[3:5]), [])

        # 5. Two schedules over one shared forward.
        if draft:
            draft_ts, refine_ts, extra_ts = draft_schedule[3], draft_schedule[4], draft_schedule[5]
            extra_plan_layout = draft_layout if extra_layout is None else extra_layout
            timestep_table, plan = self._row_timestep_plan_steps(
                [(draft_layout, t, at) for t, at in draft_ts]
                + [(extra_plan_layout, t, at) for t, at in extra_ts]
                + [(layout, t, at) for t, at in refine_ts]
            )
            audio_renoise = None
            if draft_schedule[2] is not None and refine_audio == "renoise":
                audio_renoise = mx.random.normal(audio_rows.shape).astype(mx.float32)
            if verbose:
                extra_note = (
                    f" + {len(extra_ts)} audio-extra ({'draft' if extra_layout is None else 'no-video'})"
                    if extra_ts
                    else ""
                )
                print(f"draft-then-refine: {len(draft_ts)} draft{extra_note} + {len(refine_ts)} full-canvas forward(s)")
        else:
            video_sched, audio_sched = self._build_schedules(num_inference_steps, sigmas_video)
            timestep_table, plan = self._row_timestep_plan(
                layout,
                video_sched.timesteps,
                # a locked recording is clean at every forward, like a reference clip
                mx.ones_like(audio_sched.timesteps) if audio_locked else audio_sched.timesteps,
                held,
            )
        profiled_call(
            "pipeline.adaln_cache_build",
            "load_overhead",
            lambda: self._ensure_cache(timestep_table, drop_adaln, verbose),
            eval_output=False,
            metadata={"timestep_count": timestep_table.shape[0], "drop_adaln": drop_adaln},
        )
        if self._memory_pressure_guard:
            self._memory_guard_boundary()

        n_cond_v = layout.num_condition_video_rows
        n_cond_a = layout.num_condition_audio_rows
        embeds = prompt_embeds.astype(mx.bfloat16)
        refined_text = None
        embeds_for_dit = embeds
        if cache_text_conditioning:
            started = time.perf_counter()
            refined_text = self.dit.precompute_text_conditioning(
                embeds,
                block_provider=self._block_provider,
            )
            mx.eval(refined_text)
            # The opt-in cached path no longer needs prompt embeddings during denoising.
            embeds_for_dit = None
            embeds = None
            prompt_embeds = None
            self._memory_guard_boundary()
            if verbose:
                print(
                    f"  text conditioning cache: {refined_text.nbytes / 1e6:.1f} MB "
                    f"in {time.perf_counter() - started:.1f}s"
                )
        block_cache = (
            BlockResidualCache(block_cache_config)
            if block_cache_config is not None
            else None
        )

        # 6. Denoise. One forward per step; only generated rows are written back, so the
        #    conditioning anchors survive without any masking.
        step_times = []
        if draft:
            video_rows, audio_rows = self._denoise_draft_refine(
                schedule=draft_schedule,
                timestep_table=timestep_table,
                plan=plan,
                draft_layout=draft_layout,
                layout=layout,
                draft_noise=draft_video_rows,
                # the full canvas's keyframe rows ride in front; the re-noise only takes the generated rows' noise
                full_noise=video_rows[n_cond_v:] if n_cond_v else video_rows,
                condition_rows=video_rows[:n_cond_v] if n_cond_v else None,
                draft_condition_rows=draft_condition_rows,
                audio_rows=audio_rows[n_cond_a:] if n_cond_a else audio_rows,
                audio_condition_rows=audio_rows[:n_cond_a] if n_cond_a else None,
                audio_renoise=audio_renoise,
                num_latent_frames=num_latent_frames,
                draft_latent_size=(draft_latent_height, draft_latent_width),
                latent_size=(latent_height, latent_width),
                upsample=draft_upsample,
                carry_noise=draft_carry_noise,
                keyframes=len(images or ()),
                audio_locked=audio_locked,
                embeds_for_dit=embeds_for_dit,
                refined_text=refined_text,
                step_times=step_times,
                verbose=verbose,
                extra_layout=extra_layout,
            )
            draft_video_rows = draft_condition_rows = audio_renoise = None
        else:
            from .streaming import dit_buffer_cache_mb
            from .video_vae import decode_buffer_cache

            for i, t in enumerate(video_sched.timesteps.tolist()):
                started = time.perf_counter()
                self._maybe_arm_video_vae_prewarm(i, len(video_sched.timesteps))
                with decode_buffer_cache(dit_buffer_cache_mb()):
                  video_pred, audio_pred = profiled_call(
                    "pipeline.dit_forward_step",
                    "dit_forward_total",
                    lambda i=i: self.dit(
                        video_rows[None].astype(mx.bfloat16),
                        audio_rows[None].astype(mx.bfloat16),
                        embeds_for_dit,
                        timestep_table,
                        plan[i],
                        layout.token_tags,
                        layout.position_ids,
                        layout.video_indices,
                        layout.audio_indices,
                        layout.text_indices,
                        modulation_cache=self._cache,
                        block_cache=block_cache,
                        block_cache_sigma=float(video_sched.sigmas[i].item()),
                        block_cache_step=i,
                        block_cache_total_steps=len(video_sched.timesteps),
                        block_provider=self._block_provider,
                        refined_text=refined_text,
                    ),
                    metadata={"step_index": i, "sigma": float(video_sched.sigmas[i].item())},
                )
                # Rebind rather than assign into a slice: the stepped result is a lazy graph reading the
                # very rows it would overwrite, and with conditioning rows present the two halves must
                # stay distinct. Concatenating is unambiguous and costs nothing next to the forward.
                stepped_video = video_sched.step(
                    video_pred[0, n_cond_v:].astype(mx.float32), float(t), video_rows[n_cond_v:]
                )
                stepped_audio = audio_sched.step(
                    audio_pred[0, n_cond_a:].astype(mx.float32),
                    float(audio_sched.timesteps[i].item()),
                    audio_rows[n_cond_a:],
                ) if not audio_locked else audio_rows[n_cond_a:]
                if held is not None:
                    stepped_video = mx.where(held_v, video_rows[n_cond_v:], stepped_video)
                    stepped_audio = mx.where(held_a, audio_rows[n_cond_a:], stepped_audio)
                video_rows = (
                    mx.concatenate([video_rows[:n_cond_v], stepped_video]) if n_cond_v else stepped_video
                )
                audio_rows = (
                    mx.concatenate([audio_rows[:n_cond_a], stepped_audio]) if n_cond_a else stepped_audio
                )
                mx.eval(video_rows, audio_rows)
                if self._memory_pressure_guard:
                    video_pred = None
                    audio_pred = None
                    stepped_video = None
                    stepped_audio = None
                    self._memory_guard_boundary()
                step_times.append(time.perf_counter() - started)
                if verbose:
                    done = i + 1
                    mean = sum(step_times) / len(step_times)
                    eta = mean * (len(video_sched.timesteps) - done)
                    print(f"  step {done}/{len(video_sched.timesteps)}  "
                          f"{step_times[-1]:.1f}s  eta {eta / 60:.1f} min", flush=True)

        if held is not None:  # decode (and pass on) the earlier clip's own latent, without the keyframe noise
            video_rows = mx.concatenate([video_rows[:n_cond_v], mx.where(held_v, tail_video, video_rows[n_cond_v:])])
            mx.eval(video_rows)
        clip_end = None
        if save_tail:
            clip_end = (
                np.array(unpatchify_video_tokens(video_rows[n_cond_v:], num_latent_frames, latent_height, latent_width,
                                                 self._video_config.latent_channels, patch_size)),
                np.array(unpack_audio_tokens(audio_rows[n_cond_a:], num_audio_latents)),
            )
        self._audio_gain = 1.0 if hold_tail is None else hold_tail.gain
        self._audio_join = None if hold_tail is None else hold_tail.cut_seconds

        # 7. Decode both modalities.
        self._prewarm_pending = False
        if getattr(self._block_provider, "load_hook", None) is not None:
            self._block_provider.load_hook = None  # threshold never reached: nothing left to time
        if verbose and base_fused.active_kernels():
            print(f"  {base_fused.summary()}", flush=True)
        if self._low_memory:
            video_rows = mx.array(np.array(video_rows[n_cond_v:]), dtype=mx.float32)
            audio_rows = mx.array(np.array(audio_rows[n_cond_a:]), dtype=mx.float32)
            provider = self._block_provider
            if verbose and provider is not None and getattr(provider, "_resident_budget", 0):
                print(f"  dit resident: {len(provider._resident)}/{provider.block_count} blocks kept, "
                      f"{provider._resident_bytes / 1e9:.1f} GB, {provider.resident_hits} reused loads", flush=True)
            provider = None
            self._cache = None
            self._cache_timesteps = None
            self._block_provider = None
            self._release_component("dit")

            from .load import load_audio_vae, load_video_vae
            from .overhead import overhead_options

            audio_first = overhead_options().audio_first
            video = audio = None
            stream = (video_sink is not None and decode_video and decode_audio and motion_context is None
                      and hold_tail is None)  # both cut the held head off the decoded clip
            if stream:
                # --stream-mux: audio first (ffmpeg needs the WAV to start), then the video chunks go
                # to ffmpeg as they finish. --decode-audio-first still adds the page-cache warm.
                warm = _start_page_cache_warm(
                    [] if "video_vae" in getattr(self, "_kept", {}) else
                    _video_vae_decode_files(self._checkpoint_root, self._video_vae_decoder_path, self._video_vae_dtype)
                ) if audio_first else None
                self.audio_vae = self._obtain("audio_vae", lambda: profiled_call(
                    "load.audio_vae_low_memory",
                    "load_overhead",
                    lambda: load_audio_vae(self._checkpoint_root / "audio_vae"),
                    eval_output=False,
                ))
                audio = profiled_call(
                    "pipeline.audio_vae_decode",
                    "vae_decode",
                    lambda: self._decode_audio(audio_rows, num_audio_latents),
                    eval_output=False,
                )
                self._release_component("audio_vae")
                try:
                    video_sink.begin(audio, self._audio_config.sampling_rate, num_frames, height, width,
                                     PIXEL_MEAN, PIXEL_STD)
                except Exception as exc:  # e.g. ffmpeg would not start: the caller muxes in one pass
                    video_sink.abort()
                    video_sink.started = False
                    print(f"  stream mux unavailable ({exc}); decoding the whole clip first", flush=True)
                # from here on ffmpeg may be running: any failure, the VAE load included, stops it
                try:
                    if warm is not None:
                        warm.join()
                    self._finish_video_vae_prewarm()
                    self.video_vae = self._obtain("video_vae", lambda: profiled_call(
                        "load.video_vae_low_memory",
                        "load_overhead",
                        lambda: _load_decode_video_vae(
                            self._checkpoint_root, self._video_vae_dtype, self._video_vae_decoder_path
                        ),
                        eval_output=False,
                    ))
                    video = profiled_call(
                        "pipeline.video_vae_decode",
                        "vae_decode",
                        lambda: self._decode_video_streamed(
                            video_rows, num_latent_frames, latent_height, latent_width, video_sink
                        ) if video_sink.started else self._decode_video(
                            video_rows, num_latent_frames, latent_height, latent_width
                        ),
                        eval_output=False,
                    )
                except BaseException:
                    video_sink.abort()
                    raise
                self._release_component("video_vae")
            elif not decode_video or not decode_audio:
                # one decoder or none: no page-cache warm-up, nothing to overlap
                if decode_audio:
                    self.audio_vae = self._obtain("audio_vae", lambda: profiled_call(
                        "load.audio_vae_low_memory",
                        "load_overhead",
                        lambda: load_audio_vae(self._checkpoint_root / "audio_vae"),
                        eval_output=False,
                    ))
                    audio = profiled_call(
                        "pipeline.audio_vae_decode",
                        "vae_decode",
                        lambda: self._decode_audio(audio_rows, num_audio_latents),
                        eval_output=False,
                    )
                    self._release_component("audio_vae")
                if decode_video:
                    self._finish_video_vae_prewarm()
                    self.video_vae = self._obtain("video_vae", lambda: profiled_call(
                        "load.video_vae_low_memory",
                        "load_overhead",
                        lambda: _load_decode_video_vae(
                            self._checkpoint_root, self._video_vae_dtype, self._video_vae_decoder_path
                        ),
                        eval_output=False,
                    ))
                    video = profiled_call(
                        "pipeline.video_vae_decode",
                        "vae_decode",
                        lambda: self._decode_video(video_rows, num_latent_frames, latent_height, latent_width),
                        eval_output=False,
                    )
                    self._release_component("video_vae")
            elif audio_first:
                # --decode-audio-first: the audio decode is GPU work that needs no video VAE; run it
                # first while a plain-Python thread (no MLX calls) reads the video VAE file into the
                # page cache, so the VAE load that follows reads from memory instead of the SSD.
                warm = _start_page_cache_warm(
                    [] if "video_vae" in getattr(self, "_kept", {}) else
                    _video_vae_decode_files(self._checkpoint_root, self._video_vae_decoder_path, self._video_vae_dtype)
                )
                self.audio_vae = self._obtain("audio_vae", lambda: profiled_call(
                    "load.audio_vae_low_memory",
                    "load_overhead",
                    lambda: load_audio_vae(self._checkpoint_root / "audio_vae"),
                    eval_output=False,
                ))
                audio = profiled_call(
                    "pipeline.audio_vae_decode",
                    "vae_decode",
                    lambda: self._decode_audio(audio_rows, num_audio_latents),
                    eval_output=False,
                )
                self._release_component("audio_vae")
                warm.join()

            if decode_video and decode_audio and not stream:
                self._finish_video_vae_prewarm()
                self.video_vae = self._obtain("video_vae", lambda: profiled_call(
                    "load.video_vae_low_memory",
                    "load_overhead",
                    lambda: _load_decode_video_vae(self._checkpoint_root, self._video_vae_dtype, self._video_vae_decoder_path),
                    eval_output=False,
                ))
                video = profiled_call(
                    "pipeline.video_vae_decode",
                    "vae_decode",
                    lambda: self._decode_video(video_rows, num_latent_frames, latent_height, latent_width),
                    eval_output=False,
                )
                self._release_component("video_vae")

            if decode_video and decode_audio and not audio_first and not stream:
                self.audio_vae = self._obtain("audio_vae", lambda: profiled_call(
                    "load.audio_vae_low_memory",
                    "load_overhead",
                    lambda: load_audio_vae(self._checkpoint_root / "audio_vae"),
                    eval_output=False,
                ))
                audio = profiled_call(
                    "pipeline.audio_vae_decode",
                    "vae_decode",
                    lambda: self._decode_audio(audio_rows, num_audio_latents),
                    eval_output=False,
                )
                self._release_component("audio_vae")
        else:
            video = profiled_call(
                "pipeline.video_vae_decode",
                "vae_decode",
                lambda: self._decode_video(video_rows[n_cond_v:], num_latent_frames, latent_height, latent_width),
                eval_output=False,
            ) if decode_video else None
            audio = profiled_call(
                "pipeline.audio_vae_decode",
                "vae_decode",
                lambda: self._decode_audio(audio_rows[n_cond_a:], num_audio_latents),
                eval_output=False,
            ) if decode_audio else None
        if motion_context is not None:
            # the pinned head is the earlier clip's tail, redrawn: cut it off picture and sound
            # together, so the result starts on the first new frame and stays in sync
            head = int(np.asarray(motion_context["frames"]).shape[0])
            rate = self._audio_config.sampling_rate
            video = video[head:]
            audio = audio[:, int(round(head / FPS * rate)):]
            audio = audio[:, : int(round(video.shape[0] / FPS * rate))]
            if motion_context.get("match_tone"):
                from .join_tone import match_tone

                eased = match_tone(np.asarray(motion_context["frames"])[-1], video)
                if len(eased):
                    video = video if video.flags.writeable else video.copy()
                    video[: len(eased)] = eased
                print(f"  join tone: {len(eased)} frames eased in" if len(eased) else
                      "  join tone: left as it is (a cut, or a short clip)", flush=True)
        if hold_tail is not None:
            from .clip_tail import continue_media

            video, audio = continue_media(hold_tail, video, audio, self._audio_config.sampling_rate)
        tail = None
        if clip_end is not None:
            from .clip_tail import take_tail

            tail = take_tail(*clip_end, num_frames, self._audio_gain, 0.0 if hold_tail is None else hold_tail.sound_shift)
            tail.tone = self._tone
        total = time.perf_counter() - run_started
        return GenerationResult(
            video=video,
            audio=audio,
            sample_rate=self._audio_config.sampling_rate,
            seconds_per_step=sum(step_times) / max(len(step_times), 1),
            total_seconds=total,
            block_cache_stats=block_cache.stats() if block_cache is not None else None,
            tail=tail,
        )

    # -- decoding -----------------------------------------------------------------------------

    _tone = None  # the change of colour every frame of this clip gets (picture_tone), or None
    _tone_picture = None  # --picture-match-tone: the first picture, until the first frame has been compared with it

    def _find_tone(self, first_frame) -> None:
        """With the clip's first decoded frame (a function that gives it): the change that brings it to the picture's tone."""
        if self._tone_picture is None:
            return
        from .picture_tone import tone_change

        picture, self._tone_picture = self._tone_picture, None
        self._tone = tone_change(np.array(first_frame())[0], picture)
        print("  picture tone: left as it is" if self._tone is None else
              f"  picture tone: matched, black {self._tone[:, 3] * 255} white {self._tone.sum(1) * 255} levels", flush=True)

    def _decode_video(self, rows, num_latent_frames, latent_height, latent_width) -> np.ndarray:
        decode_latents_fn, tile_options = self._prepare_video_decode(rows, num_latent_frames, latent_height, latent_width)
        from .video_vae import decode_buffer_cache, decoder_rope_cache

        # Only the tile decodes run with the buffer cache: the lazily stitched frames are evaluated
        # by np.array below, after it has been emptied, so the final assembly peaks as before.
        with decode_buffer_cache(self._video_vae_cache_mb), decoder_rope_cache(self._video_vae_rope_cache):
            decoded = self.video_vae.decode(decode_latents_fn(), **tile_options)
        from .video_vae import frames_to_uint8, frames_to_uint8_host, gpu_post_enabled

        self._find_tone(lambda: frames_to_uint8(decoded[:, :, :1], PIXEL_MEAN, PIXEL_STD))
        if gpu_post_enabled() or self._tone is not None:
            # --video-vae-gpu-post: the same float32 post-processing on the GPU; only uint8 frames come back
            return frames_to_uint8_host(decoded, PIXEL_MEAN, PIXEL_STD, tone=self._tone)
        frames = np.array(decoded.astype(mx.float32))
        del decoded
        # The VAE decodes into ImageNet-normalized RGB over a [0, 1] base range.
        pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
        frames = frames * pixel_std + pixel_mean
        frames = np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0)  # -> (F, H, W, 3)
        return (frames * 255.0 + 0.5).astype(np.uint8)

    def _decode_video_streamed(self, rows, num_latent_frames, latent_height, latent_width, sink) -> np.ndarray:
        """``_decode_video`` for ``--stream-mux``: each finished chunk goes to ``sink`` as float32 (as uint8 frames
        with ``--video-vae-gpu-post``).

        Same latents, same tile decodes and the same stitching graph per element; each chunk's
        stitch is evaluated as soon as its tiles are done (inside the buffer cache) and copied to the
        host, and the sink's worker thread does the uint8 conversion and the pipe write while the GPU
        decodes the next chunk. Returns the whole uint8 clip the sink assembled.
        """
        decode_latents_fn, tile_options = self._prepare_video_decode(rows, num_latent_frames, latent_height, latent_width)
        from .video_vae import decode_buffer_cache, decoder_rope_cache, frames_to_uint8, gpu_post_enabled

        gpu_post = gpu_post_enabled()
        with decode_buffer_cache(self._video_vae_cache_mb), decoder_rope_cache(self._video_vae_rope_cache):
            for chunk in self.video_vae.decode_chunks(decode_latents_fn(), **tile_options):
                self._find_tone(lambda: frames_to_uint8(chunk[:, :1], PIXEL_MEAN, PIXEL_STD, channels_last=True))
                if gpu_post or self._tone is not None:
                    # --video-vae-gpu-post: the chunk leaves the GPU as uint8 frames; the sink only writes them
                    sink.push(np.array(frames_to_uint8(chunk, PIXEL_MEAN, PIXEL_STD, channels_last=True, tone=self._tone)))
                else:
                    sink.push(np.array(chunk.astype(mx.float32)))
                del chunk
        video = sink.wait_video()
        if video is None:
            # the writer lost a chunk (never expected): decode the clip again the one-shot way, so the
            # returned frames are always right; finish() reports the stream's failure to the caller
            print("  stream mux lost a chunk; decoding the whole clip again", flush=True)
            return self._decode_video(rows, num_latent_frames, latent_height, latent_width)
        return video

    def _prepare_video_decode(self, rows, num_latent_frames, latent_height, latent_width):
        """Shared set-up of both video decodes: ``(latents-in-VAE-dtype thunk, tile options)``."""
        cfg = self._video_config
        latents = unpatchify_video_tokens(
            rows, num_latent_frames, latent_height, latent_width, cfg.latent_channels, self._dit_config.patch_size
        )
        mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        latents = latents * std + mean
        if self._dump_video_latent is not None:
            # opt-in: the exact VAE-space latent handed to the decoder, for off-device decode A/B
            self._dump_video_latent.parent.mkdir(parents=True, exist_ok=True)
            np.save(self._dump_video_latent, np.array(latents.astype(mx.float32)))

        self.video_vae.set_fast_qk_norm(self._video_vae_fast_qk_norm)
        if hasattr(self.video_vae, "set_decode_batch_tiles"):
            self.video_vae.set_decode_batch_tiles(self._video_vae_batch_tiles)
        if self._video_vae_w8a8 != "off":
            # converts once per loaded VAE (a kept one stays converted); the low-memory route decodes in one mode only,
            # so the float copies of converted projections are freed right away
            self.video_vae.set_decoder_w8a8(self._video_vae_w8a8, drop_float=self._low_memory)
        tile_options = {}
        if self._video_vae_decode_overlap is not None:
            tile_options["decode_overlap"] = self._video_vae_decode_overlap
        if self._video_vae_tight_tiles:
            tile_options["tight_tiles"] = True
        # the cast is built inside the caller's buffer-cache scope, as before the split
        return (lambda: latents.astype(self._video_vae_dtype)), tile_options

    def _decode_audio(self, rows, num_audio_latents) -> np.ndarray:
        _apply_audio_fast_activation()
        cfg = self._audio_config
        latents = unpack_audio_tokens(rows, num_audio_latents)
        mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1)
        std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1)
        latents = latents * std + mean
        if self._audio_join is not None:  # a continued clip starts with the gain of the clip before it
            from .clip_tail import carry_gain

            raw = np.array(self.audio_vae.decode(latents.astype(mx.float32), clamp=False))[:, 0, :].astype(np.float32)
            waveform, end = carry_gain(raw, self._audio_gain, self._audio_join, cfg.sampling_rate)
            if end < self._audio_gain:
                print(f"  audio gain {self._audio_gain:.3f} -> {end:.3f} after the join: the new sound is louder", flush=True)
            self._audio_gain = end
            return waveform
        if self._audio_loudness_lufs is None:
            waveform = np.array(self.audio_vae.decode(latents.astype(mx.float32)))
            return waveform[:, 0, :].astype(np.float32)  # (2, samples), one row per stereo channel
        # --audio-loudness-lufs: one static gain on the raw decoder output, then the usual clamp
        from .loudness import loudness_gain

        raw = np.array(self.audio_vae.decode(latents.astype(mx.float32), clamp=False))[:, 0, :].astype(np.float32)
        gain = loudness_gain(
            raw, cfg.sampling_rate, self._audio_loudness_lufs, self._audio_true_peak_db, self._audio_loudness_max_gain_db
        )
        print(f"  {gain.describe()}", flush=True)
        self._audio_gain = float(gain.gain)
        return np.clip(raw * np.float32(gain.gain), -1.0, 1.0).astype(np.float32)
