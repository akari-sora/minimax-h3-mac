"""Opt-in switches for the non-DiT overhead stages (all default off; outputs stay bit-identical).

Set once by the CLI (``set_overhead_options``) and read by the pipeline, the same process-wide pattern
as ``--w8a8-weights``. Each switch is independent so an on-device A/B can bisect them.

* ``text_encoder_fast_stream`` (``--text-encoder-fast-stream``): stream the 50 conditioner layers
  through MLX's native lazy loader with ``text_encoder_prefetch_layers`` layers read ahead
  (``mx.async_eval`` on the CPU stream while the GPU computes), the first reads issued before the
  mlx_vlm import and tokenization. Same bytes, same per-layer graph.
* ``adaln_cache_dir`` (``--adaln-disk-cache DIR``): the AdaLN modulation table depends only on the
  DiT weights, the turbo LoRA and the timestep table, never on the prompt or seed. Store the exact
  bfloat16 table once and load it on later runs instead of reading ~15 GB of ``adaln_proj`` weights.
* ``video_vae_decoder_only`` (``--video-vae-decoder-only``): the decode path loads the video VAE
  without its encoder/quant_conv (never used by decode), skipping their read and CPU transposes.
* ``video_vae_param_cache_dir`` (``--video-vae-param-cache DIR``): the decode load casts 10.4 GB of
  float32 to bfloat16 tensor by tensor and transposes conv weights on the CPU stream; store the
  resulting parameters once (bit for bit) and load them directly on later runs.
* ``audio_first`` (``--decode-audio-first``): decode audio before video, while a plain-Python thread
  warms the page cache with the video VAE file, so the audio GPU work hides the VAE file read.
* ``audio_fast_activation`` (``--audio-fast-activation``): the audio decoder's 127 alias-free SnakeBeta
  activations run through two Metal kernels that reproduce MLX's depthwise resampling arithmetic
  bit for bit (sequential fma per tap, see ``audio_activation_metal``) instead of an unfold plus a
  one-column GEMM per channel. A once-per-process bitwise self-check against the stock path guards it.
* ``video_vae_prewarm`` (``--warm-video-vae [FRACTION]``): when the last DiT forward has loaded
  that fraction of its blocks (default 0.8), a plain-Python thread starts reading the video VAE
  file(s) into the page cache, so the decode-time VAE load reads memory instead of the SSD. Pure
  file I/O: no MLX memory, no effect on any value.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class OverheadOptions:
    text_encoder_fast_stream: bool = False
    text_encoder_prefetch_layers: int = 2
    adaln_cache_dir: Path | None = None
    video_vae_decoder_only: bool = False
    video_vae_param_cache_dir: Path | None = None
    audio_first: bool = False
    audio_fast_activation: bool = False
    video_vae_prewarm: float | None = None


_OPTIONS = OverheadOptions()


def set_overhead_options(**changes) -> OverheadOptions:
    global _OPTIONS
    _OPTIONS = replace(_OPTIONS, **changes)
    return _OPTIONS


def overhead_options() -> OverheadOptions:
    return _OPTIONS
