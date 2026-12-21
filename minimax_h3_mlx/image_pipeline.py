# Copyright 2026 Pruna AI, The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified: an MLX port of parts of the P-Image-OSS pipeline in Hugging Face diffusers, changed for this
# engine (see NOTICE).

"""P-Image-OSS (text-to-image and editing with up to 8 pictures) on the MiniMax-H3 MLX engine.

P-Image-OSS is MiniMax-H3's FL2VA transformer with a LoRA on the attention and FFN projections
(measured: every other tensor is identical, and Pruna's merged transformer equals FL2VA + LoRA up to
bf16 rounding), a distilled Qwen3-VL-4B text encoder with a connector, and a single-frame decoder for
H3's video VAE. So this pipeline reuses the engine's DiT path unchanged — streamed blocks, W8A8
projections, fused LoRA kernels, the AdaLN cache — and adds the image-specific pieces:

* the request: a still image is one latent frame denoised in one packed sequence with two audio
  latents that are thrown away (the ``t2va`` layout), and an edit is the ``ref2va`` layout with picture
  references held at ``t = 0.999`` (picture 1 is the one edited);
* the schedule: the checkpoint's 8-step grid, unshifted, Euler, no CFG;
* the text conditioning (:mod:`.image_text_encoder`) and the decoder (:mod:`.image_vae`).

Reference pictures go through the H3 video VAE encoder (the P-Image VAE's encoder is the same
network, bit for bit) with H3's conditioning recipe: a seed-42 posterior sample rounded through
float16. Picture sizes follow ComfyUI's ``PH3ImageConditioning`` node (what the Colab skill runs):
each picture is scaled down, never up, to the canvas area for the VAE and to 1 MP for the vision
tower, sides rounded to multiples of 32.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from .forward_profile import profiled_call
from .packing import (
    AUDIO_CHANNELS,
    KEYFRAME_ENCODE_SEED,
    KEYFRAME_NOISE_AUG,
    PIXEL_MEAN,
    PIXEL_STD,
    ReferenceBlock,
    build_packed_sequence,
    build_ref2va_packed_sequence,
    patchify_video_latents,
    unpatchify_video_tokens,
)
from .pipeline import MiniMaxH3Pipeline, detach_bfloat16
from .scheduler import MiniMaxH3Scheduler

# The checkpoint's sampling grid (diffusers `sample_sigmas`; ComfyUI ManualSigmas in the workflows).
DEFAULT_SIGMAS = (1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0)
NUM_AUDIO_LATENTS = 2          # audio latents per channel denoised alongside the image and discarded
CANVAS_MULTIPLE = 32           # VAE /16 x patch 2
DEFAULT_SIZE = 2912            # 8 MP square, the model's best (2048 is the skill's "2K")
VISION_PIXELS = 1_000_000      # pictures reach the vision tower at about 1 MP
MAX_PICTURES = 8


def size_within_area(width: int, height: int, pixels: float, multiple: int = CANVAS_MULTIPLE) -> tuple[int, int]:
    """Aspect-kept scale, down only, to ``pixels``; each side rounded to ``multiple`` (ComfyUI's rule)."""
    scale = min(1.0, math.sqrt(pixels / (width * height)))
    return tuple(max(multiple, round(side * scale / multiple) * multiple) for side in (width, height))


def size_in_area_range(width: int, height: int, low: float, high: float,
                       multiple: int = CANVAS_MULTIPLE) -> tuple[int, int]:
    """diffusers' rule for edit pictures: keep the size unless the area is outside ``[low, high]``."""
    scale = math.sqrt(min(max(width * height, low), high) / (width * height))
    return tuple(max(multiple, round(side * scale / multiple) * multiple) for side in (width, height))


def size_at_area(width: int, height: int, pixels: float, multiple: int = CANVAS_MULTIPLE) -> tuple[int, int]:
    """diffusers' rule for the vision copy: about ``pixels`` (kept when within 20 % and already aligned)."""
    if width % multiple == 0 and height % multiple == 0 and 0.8 * pixels <= width * height <= 1.2 * pixels:
        return width, height
    ratio = width / height
    return (max(multiple, round(math.sqrt(pixels * ratio) / multiple) * multiple),
            max(multiple, round(math.sqrt(pixels / ratio) / multiple) * multiple))


def image_rows(width: int, height: int) -> int:
    """Transformer rows of one picture or canvas: one row per 32 x 32 pixels."""
    return (width // CANVAS_MULTIPLE) * (height // CANVAS_MULTIPLE)


def vision_rows(width: int, height: int) -> int:
    """Rows a picture of this (vision) size adds to the text stream: its merged patches + start/end."""
    return (width // CANVAS_MULTIPLE) * (height // CANVAS_MULTIPLE) + 2


@dataclass
class PreparedPictures:
    """Pictures of an edit, resized for the VAE and for the vision tower."""

    vae: list = field(default_factory=list)      # PIL images at their VAE size
    vision: list = field(default_factory=list)   # PIL images at their vision size

    @property
    def rows(self) -> int:
        return sum(image_rows(*p.size) for p in self.vae) + sum(vision_rows(*p.size) for p in self.vision)


def prepare_pictures(images: list, width: int, height: int, ref_max_pixels: float | None = None,
                     vision_pixels: float = VISION_PIXELS, sizing: str = "comfy",
                     extra_ref_max_pixels: float | None = None) -> PreparedPictures:
    """Resize edit pictures (PIL, RGB).

    ``"comfy"`` (default, what the Colab graph's node does): for the VAE each is scaled down to the canvas
    area (or ``ref_max_pixels`` when smaller), for the vision tower down to ``vision_pixels``.
    ``"diffusers"`` (parity runs): the VAE copy keeps its size within 1-8 MP, the vision copy goes to about
    ``vision_pixels``. Lanczos, as ComfyUI and diffusers both use.
    ``extra_ref_max_pixels`` (comfy sizing, off by default): a lower VAE cap for pictures 2..N only; picture 1, the
    one being edited, keeps the canvas area. Each picture's VAE rows scale with its area, so this is the speed
    lever for edits with several pictures.
    """
    from PIL import Image

    if len(images) > MAX_PICTURES:
        raise ValueError(f"an edit takes at most {MAX_PICTURES} pictures, got {len(images)}")
    if sizing not in ("comfy", "diffusers"):
        raise ValueError(f"sizing must be comfy or diffusers, got {sizing!r}")
    area = float(width * height)
    if ref_max_pixels is not None:
        area = min(area, float(ref_max_pixels))
    out = PreparedPictures()
    for index, image in enumerate(images):
        image = image.convert("RGB")
        if sizing == "comfy":
            cap = area if index == 0 or extra_ref_max_pixels is None else min(area, float(extra_ref_max_pixels))
            vae_size, vision_size = size_within_area(*image.size, cap), size_within_area(*image.size, vision_pixels)
        else:
            vae_size = size_in_area_range(*image.size, 1024**2, 8 * 1024**2)
            vision_size = size_at_area(*image.size, vision_pixels)
        for target, sizes in ((out.vae, vae_size), (out.vision, vision_size)):
            target.append(image if image.size == sizes else image.resize(sizes, Image.Resampling.LANCZOS))
    return out


@dataclass
class ImageResult:
    image: np.ndarray                    # (H, W, 3) uint8
    prompt: str                          # the text the encoder saw (an edit gets its "Edit <Picture 1>." prefix)
    seed: int
    width: int
    height: int
    rows: dict                           # packed-sequence accounting
    seconds: dict                        # per stage
    seconds_per_step: float
    latents: np.ndarray | None = None    # (1, 24, 1, h, w) DiT-space latents, when asked for
    first_velocity: np.ndarray | None = None  # the first forward's generated video rows, float32 (parity runs)


@dataclass
class ImageRequest:
    """One picture of a batch (:meth:`PImagePipeline.generate_images`)."""
    prompt: str
    width: int = DEFAULT_SIZE
    height: int = DEFAULT_SIZE
    images: list = field(default_factory=list)   # PIL, EXIF-transposed; picture 1 is edited
    seed: int = 0
    noise: dict | None = None                    # parity runs only (see generate_image)


class PImagePipeline(MiniMaxH3Pipeline):
    """Low-memory, streamed P-Image-OSS on top of :class:`MiniMaxH3Pipeline`.

    Build it with :meth:`MiniMaxH3Pipeline.from_pretrained` (``low_memory=True``) on the H3 FL2VA
    checkpoint (DiT config, video VAE encoder), the INT8 transformer and the P-Image LoRA as the turbo
    LoRA, then call :meth:`set_image_components` with the P-Image-OSS diffusers directory.
    """

    p_image_dir: Path | None = None
    image_vae_dtype = mx.bfloat16
    image_vae_w8a8 = "off"
    image_vae_batch_tiles = 1
    image_vae_tight_tiles = False
    image_vae_decode_overlap: int | None = None

    def set_image_components(self, p_image_dir: str | Path, *, vae_w8a8: str = "off", vae_batch_tiles: int = 1,
                             vae_tight_tiles: bool = False, vae_decode_overlap: int | None = None,
                             vae_cache_dir: str | Path | None = None, picture_encoder_dtype: str = "float32") -> None:
        p = Path(p_image_dir)
        for sub in ("text_encoder", "text_connector", "tokenizer", "processor", "vae"):
            if not (p / sub).is_dir():
                raise FileNotFoundError(f"{p / sub} not found: --p-image must be the P-Image-OSS diffusers directory")
        if not self._low_memory:
            raise ValueError("P-Image-OSS runs on the low-memory (streamed) route only")
        self.p_image_dir = p
        self.image_vae_w8a8 = vae_w8a8
        self.image_vae_batch_tiles = int(vae_batch_tiles)
        self.image_vae_tight_tiles = bool(vae_tight_tiles)
        self.image_vae_decode_overlap = vae_decode_overlap
        self.image_vae_cache_dir = Path(vae_cache_dir) if vae_cache_dir else None
        if picture_encoder_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"picture_encoder_dtype must be float32 or bfloat16, got {picture_encoder_dtype!r}")
        self.picture_encoder_dtype = picture_encoder_dtype

    # -- conditioning ---------------------------------------------------------------------------

    def _encode_picture(self, image, noise: mx.array | None = None) -> tuple[mx.array, tuple[int, int]]:
        """One picture -> packed conditioning rows (clean, normalized) and its latent ``(h, w)``.

        H3's recipe (as ``_encode_visual`` for one frame): ImageNet-normalized pixels through the spatial
        encoder, the posterior sampled under a fresh seed-42 draw, rounded through float16, standardized.
        ``noise`` replaces the posterior draw (parity runs feed the reference's own draw).
        """
        cfg = self._video_config
        pixels = (np.asarray(image, dtype=np.float32) / 255.0 - np.array(PIXEL_MEAN, np.float32)) / np.array(
            PIXEL_STD, np.float32)
        x = mx.array(pixels)[None, None]
        if getattr(self, "picture_encoder_dtype", "float32") == "bfloat16":
            x = x.astype(mx.bfloat16)
        moments = self.video_vae._encode_clip(x).astype(mx.float32)  # (1, 1, h, w, 2C) channels-last
        c = cfg.latent_channels
        mean, logvar = moments[..., :c], moments[..., c:]
        std = mx.exp(0.5 * mx.clip(logvar, -30.0, 20.0))
        if noise is None:
            mx.random.seed(KEYFRAME_ENCODE_SEED)
            noise = mx.random.normal(mean.shape)
        else:
            noise = noise.reshape(1, c, 1, mean.shape[2], mean.shape[3]).transpose(0, 2, 3, 4, 1)
        latent = (mean + std * noise).transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
        lm = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        ls = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        rows = patchify_video_latents((latent - lm) / ls, self._dit_config.patch_size)
        mx.eval(rows)
        return rows, (int(latent.shape[3]), int(latent.shape[4]))

    # -- generation -----------------------------------------------------------------------------

    def generate_image(
        self,
        prompt: str,
        *,
        width: int = DEFAULT_SIZE,
        height: int = DEFAULT_SIZE,
        images: list | None = None,
        seed: int = 0,
        noise: dict | None = None,
        **options,
    ) -> ImageResult:
        """Generate one image. ``images`` (PIL, EXIF-transposed) turn the request into an edit of picture 1.

        ``noise`` (parity runs only) replaces the draws: ``{"video": (1, 24, 1, h, w), "audio": (4, 32),
        "condition": [(1, 24, 1, h_i, w_i), ...], "posterior": [(1, 24, 1, h_i, w_i), ...]}``. Other keyword
        options are those of :meth:`generate_images`.
        """
        request = ImageRequest(prompt=prompt, width=width, height=height, images=list(images or []), seed=seed,
                               noise=noise)
        return self.generate_images([request], **options)[0]

    def generate_images(
        self,
        requests: list,
        *,
        sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
        ref_max_pixels: float | None = None,
        vision_pixels: float = VISION_PIXELS,
        sizing: str = "comfy",
        extra_ref_max_pixels: float | None = None,
        max_rows: int | None = None,
        keep_latents: bool = False,
        keep_first_velocity: bool = False,
        verbose: bool = True,
        on_image=None,
    ) -> list[ImageResult]:
        """Several images in one process, one stage at a time: every prompt through the text encoder, every edit
        picture through the VAE encoder, every image through the DiT, then every decode. Each component is
        loaded once and only one is resident at a time (the same peak as one image). Each image is seeded on its
        own, so its pixels equal a run with that request alone. ``on_image(index, result)`` is called as soon as
        an image is decoded. Seconds: each result's stages are its own; a load shared by the batch is counted in
        the first image that used it."""
        if self.p_image_dir is None:
            raise RuntimeError("call set_image_components() first")
        for r in requests:
            if r.width % CANVAS_MULTIPLE or r.height % CANVAS_MULTIPLE or r.width <= 0 or r.height <= 0:
                raise ValueError(f"width and height must be positive multiples of {CANVAS_MULTIPLE}, "
                                 f"got {r.width}x{r.height}")
        from .image_text_encoder import PImageTextEncoder, edit_prompt

        states = []
        for r in requests:
            pictures = (prepare_pictures(r.images, r.width, r.height, ref_max_pixels, vision_pixels, sizing,
                                         extra_ref_max_pixels=extra_ref_max_pixels) if r.images else None)
            states.append({"request": r, "pictures": pictures, "text": edit_prompt(r.prompt) if r.images else r.prompt,
                           "seconds": {}, "started": time.perf_counter()})
        p = self.p_image_dir

        # 1. text conditioning (the 4B encoder is resident only for this phase)
        t0 = time.perf_counter()
        encoder = profiled_call(
            "load.p_image_text_encoder", "load_overhead",
            lambda: PImageTextEncoder(p / "text_encoder", p / "text_connector", tokenizer_dir=p / "tokenizer",
                                      processor_dir=p / "processor", load_vision=any(r.images for r in requests),
                                      verbose=False),
            eval_output=False)
        shared = time.perf_counter() - t0
        for st in states:
            t0 = time.perf_counter()
            pictures = st["pictures"]
            embeds, tags = profiled_call("pipeline.text_encoder_encode", "text_conditioning",
                                         lambda: encoder.encode(st["text"], pictures.vision if pictures else None))
            st["embeds"] = detach_bfloat16(embeds)
            st["tags"] = np.array(tags, copy=True)
            st["seconds"]["text"] = time.perf_counter() - t0 + shared
            shared = 0.0
        t0 = time.perf_counter()
        del encoder
        self._memory_guard_boundary()
        states[-1]["seconds"]["text"] += time.perf_counter() - t0

        patch = self._dit_config.patch_size
        for st in states:
            r = st["request"]
            st["rows"] = {"text": int(st["tags"].shape[0]), "target": image_rows(r.width, r.height),
                          "audio": NUM_AUDIO_LATENTS * AUDIO_CHANNELS}
            st["condition_blocks"], st["references"] = [], []

        # 2. edit pictures -> clean conditioning rows (video VAE encoder only)
        editing = [st for st in states if st["request"].images]
        if editing:
            t0 = time.perf_counter()
            from .load import load_video_vae
            from .overhead import overhead_options

            self.video_vae = profiled_call(
                "load.video_vae_encoder", "load_overhead",
                lambda: load_video_vae(self._checkpoint_root / "video_vae", encoder_only=True,
                                       dtype=mx.bfloat16 if getattr(self, "picture_encoder_dtype", "float32")
                                       == "bfloat16" else None,
                                       param_cache_dir=overhead_options().video_vae_param_cache_dir),
                eval_output=False)
            shared = time.perf_counter() - t0
            for st in editing:
                t0 = time.perf_counter()
                r, pictures = st["request"], st["pictures"]
                posterior = (r.noise or {}).get("posterior") or [None] * len(r.images)
                if len(posterior) != len(pictures.vae):
                    raise ValueError(f"noise has {len(posterior)} posterior draws for {len(pictures.vae)} pictures")
                for picture, draw in zip(pictures.vae, posterior):
                    block, (h, w) = profiled_call("pipeline.encode_picture", "conditioning_encode",
                                                  lambda pic=picture, d=draw: self._encode_picture(pic, d),
                                                  eval_output=False)
                    st["condition_blocks"].append(mx.array(np.array(block), dtype=mx.float32))
                    st["references"].append(ReferenceBlock(kind="image", num_latent_frames=1, latent_height=h,
                                                           latent_width=w))
                st["rows"]["references"] = sum(int(b.shape[0]) for b in st["condition_blocks"])
                st["seconds"]["encode_pictures"] = time.perf_counter() - t0 + shared
                shared = 0.0
            t0 = time.perf_counter()
            self._release_component("video_vae")
            editing[-1]["seconds"]["encode_pictures"] += time.perf_counter() - t0
        for st in states:
            st["rows"]["total"] = sum(v for k, v in st["rows"].items() if k != "total")
            if max_rows is not None and st["rows"]["total"] > max_rows:
                raise ValueError(f"the request packs {st['rows']['total']:,} rows, over this host's budget of "
                                 f"{max_rows:,}")

        # 3. the streamed DiT (INT8 checkpoint, W8A8 projections, the P-Image LoRA as the turbo LoRA)
        t0 = time.perf_counter()
        from .streaming import load_streaming_dit

        self.dit, self._block_provider = profiled_call(
            "load.streaming_transformer_low_memory", "load_overhead",
            lambda: load_streaming_dit(self._dit_path, turbo_lora_path=self._turbo_lora_path,
                                       turbo_lora_alpha=self._turbo_lora_alpha, turbo_lora_scale=self._turbo_lora_scale,
                                       block_load_mode=self._block_load_mode,
                                       stream_block_group_size=self._stream_block_group_size, verbose=verbose),
            eval_output=False)
        self._attach_refiner_w8a8()
        self.set_dense_dequant_profile(self._dense_dequant_profile,
                                       attention_qkv_tile_size=self._dense_dequant_attention_qkv_tile_size,
                                       ffn_fc2_tile_size=self._dense_dequant_ffn_fc2_tile_size,
                                       attention_out_tile_size=self._dense_dequant_attention_out_tile_size)
        if self._memory_pressure_guard:
            self._memory_guard_boundary()
        shared = time.perf_counter() - t0
        for st in states:
            st["seconds"]["load_dit"] = shared
            shared = 0.0
            self._denoise_state(st, sigmas, patch, keep_first_velocity, verbose)
        t0 = time.perf_counter()
        self._cache = None
        self._cache_timesteps = None
        self._block_provider = None
        self._release_component("dit")
        released = time.perf_counter() - t0

        # 8. decode (the image decoder is loaded once for the batch)
        t0 = time.perf_counter()
        vae = self._load_image_decoder()
        shared = time.perf_counter() - t0 + released
        results = []
        for index, st in enumerate(states):
            r = st["request"]
            t0 = time.perf_counter()
            image = self._decode_latents(vae, st["latents"])
            st["seconds"]["decode"] = time.perf_counter() - t0 + shared
            shared = 0.0
            st["seconds"]["total"] = sum(v for k, v in st["seconds"].items() if k != "total")
            result = ImageResult(image=image, prompt=st["text"], seed=r.seed, width=r.width, height=r.height,
                                 rows=st["rows"], seconds=st["seconds"],
                                 seconds_per_step=sum(st["step_times"]) / max(len(st["step_times"]), 1),
                                 latents=np.array(st["latents"]) if keep_latents else None,
                                 first_velocity=st["first_velocity"])
            results.append(result)
            if on_image is not None:
                on_image(index, result)
        del vae
        self._memory_guard_boundary()
        return results

    def _denoise_state(self, st: dict, sigmas, patch, keep_first_velocity: bool, verbose: bool) -> None:
        """Stages 4-7 for one request of a batch (layout, noise, schedule, denoise); leaves ``st["latents"]``."""
        r = st["request"]
        rows, tags, references, condition_blocks = st["rows"], st["tags"], st["references"], st["condition_blocks"]
        lh, lw = r.height // 16, r.width // 16
        noise = r.noise

        # 4. layout: [text | pictures | audio | image]
        if references:
            layout = build_ref2va_packed_sequence(tags, references, 1, lh, lw, NUM_AUDIO_LATENTS, patch)
        else:
            layout = build_packed_sequence(tags, 1, lh, lw, NUM_AUDIO_LATENTS, patch)
        if layout.sequence_length != rows["total"]:
            raise RuntimeError(f"layout has {layout.sequence_length} rows, accounting says {rows['total']}")
        if verbose:
            print(f"canvas {r.width}x{r.height}: {layout.sequence_length:,} rows ({rows['text']:,} text, "
                  f"{rows.get('references', 0):,} picture, {rows['target']:,} image)", flush=True)

        # 5. noise: condition rows first, then the image, then the audio (the reference's draw order)
        mx.random.seed(r.seed)
        n_cond = layout.num_condition_video_rows
        if condition_blocks:
            given = (noise or {}).get("condition")
            noised = []
            for i, block in enumerate(condition_blocks):
                if given is not None:
                    draw = patchify_video_latents(mx.array(given[i], dtype=mx.float32), patch)
                else:
                    draw = mx.random.normal(block.shape).astype(mx.float32)
                noised.append(MiniMaxH3Scheduler().scale_noise(block, KEYFRAME_NOISE_AUG, draw))
            condition_rows = mx.concatenate(noised)
        if noise is not None and "video" in noise:
            latents = mx.array(noise["video"], dtype=mx.float32)
        else:
            latents = mx.random.normal((1, self._video_config.latent_channels, 1, lh, lw)).astype(mx.float32)
        video_rows = patchify_video_latents(latents, patch)
        if noise is not None and "audio" in noise:
            audio_rows = mx.array(noise["audio"], dtype=mx.float32)
        else:
            audio_rows = mx.random.normal((NUM_AUDIO_LATENTS * AUDIO_CHANNELS,
                                           self._audio_config.latent_channels)).astype(mx.float32)
        if condition_blocks:
            video_rows = mx.concatenate([condition_rows, video_rows])

        # 6. one sigma grid for both modalities, used as given (no shift)
        video_sched, audio_sched = MiniMaxH3Scheduler(), MiniMaxH3Scheduler()
        video_sched.set_timesteps(sigmas=list(sigmas))
        audio_sched.set_timesteps(sigmas=list(sigmas))
        timestep_table, plan = self._row_timestep_plan(layout, video_sched.timesteps, audio_sched.timesteps)
        t0 = time.perf_counter()
        profiled_call("pipeline.adaln_cache_build", "load_overhead",
                      lambda: self._ensure_cache(timestep_table, True, verbose), eval_output=False)
        st["seconds"]["adaln"] = time.perf_counter() - t0

        # 7. denoise: one forward per step, only the generated rows are written back
        from .streaming import dit_buffer_cache_mb
        from .video_vae import decode_buffer_cache

        embeds = st["embeds"].astype(mx.bfloat16)
        step_times = []
        first_velocity = None
        t0 = time.perf_counter()
        for i, t in enumerate(video_sched.timesteps.tolist()):
            started = time.perf_counter()
            with decode_buffer_cache(dit_buffer_cache_mb()):
                video_pred, audio_pred = profiled_call(
                    "pipeline.dit_forward_step", "dit_forward_total",
                    lambda i=i: self.dit(
                        video_rows[None].astype(mx.bfloat16), audio_rows[None].astype(mx.bfloat16), embeds,
                        timestep_table, plan[i], layout.token_tags, layout.position_ids, layout.video_indices,
                        layout.audio_indices, layout.text_indices, modulation_cache=self._cache,
                        block_provider=self._block_provider),
                    metadata={"step_index": i, "sigma": float(video_sched.sigmas[i].item())})
            if keep_first_velocity and i == 0:
                first_velocity = np.array(video_pred[0, n_cond:].astype(mx.float32))
            stepped = video_sched.step(video_pred[0, n_cond:].astype(mx.float32), float(t), video_rows[n_cond:])
            audio_rows = audio_sched.step(audio_pred[0].astype(mx.float32), float(audio_sched.timesteps[i].item()),
                                          audio_rows)
            video_rows = mx.concatenate([video_rows[:n_cond], stepped]) if n_cond else stepped
            mx.eval(video_rows, audio_rows)
            if self._memory_pressure_guard:
                video_pred = audio_pred = stepped = None
                self._memory_guard_boundary()
            step_times.append(time.perf_counter() - started)
            if verbose:
                print(f"  step {i + 1}/{len(video_sched.timesteps)}  {step_times[-1]:.1f}s", flush=True)
        st["seconds"]["denoise"] = time.perf_counter() - t0
        target = mx.array(np.array(video_rows[n_cond:]), dtype=mx.float32)
        st["latents"] = unpatchify_video_tokens(target, 1, lh, lw, self._video_config.latent_channels, patch)
        mx.eval(st["latents"])
        st["step_times"], st["first_velocity"] = step_times, first_velocity
        st["embeds"] = None  # not needed after the denoise

    def _attach_refiner_w8a8(self) -> None:
        """A store built from P-Image-OSS's merged weights (scripts/build_p_image_w8a8.py) also carries the two
        text-refiner blocks, whose merged projections replace the INT8 checkpoint's FL2VA ones."""
        import json

        from .w8a8 import MANIFEST_NAME, W8A8Projection, active_w8a8_dir, attach_block

        root = active_w8a8_dir()
        if root is None:
            return
        manifest = json.loads((Path(root) / MANIFEST_NAME).read_text())
        for index, entry in sorted(manifest.get("refiner", {}).items()):
            arrays = mx.load(str(Path(root) / entry["file"]))
            projections = {path: W8A8Projection(arrays[f"{path}.codes"], arrays[f"{path}.scale"], int(layer["hb"]))
                           for path, layer in entry["layers"].items()}
            attach_block(self.dit.token_refiner.blocks[int(index)], projections)

    def _load_image_decoder(self):
        from .image_vae import load_image_vae, load_image_vae_w8a8_cached

        cached = self.image_vae_w8a8 == "fused" and getattr(self, "image_vae_cache_dir", None) is not None
        vae = profiled_call("load.image_vae", "load_overhead",
                            lambda: load_image_vae_w8a8_cached(self.p_image_dir / "vae", self.image_vae_cache_dir,
                                                               dtype=self.image_vae_dtype) if cached
                            else load_image_vae(self.p_image_dir / "vae", dtype=self.image_vae_dtype),
                            eval_output=False)
        if self.image_vae_batch_tiles > 1:
            vae.set_decode_batch_tiles(self.image_vae_batch_tiles)
        if self.image_vae_w8a8 != "off" and not cached:
            vae.set_decoder_w8a8(self.image_vae_w8a8, drop_float=True)
        vae.set_fast_qk_norm(self._video_vae_fast_qk_norm)
        return vae

    def _decode_latents(self, vae, latents: mx.array) -> np.ndarray:
        from .image_vae import latents_to_image

        return profiled_call("pipeline.image_vae_decode", "vae_decode",
                             lambda: latents_to_image(vae, latents, tight_tiles=self.image_vae_tight_tiles,
                                                      decode_overlap=self.image_vae_decode_overlap),
                             eval_output=False)

    def _decode_image(self, latents: mx.array) -> np.ndarray:
        vae = self._load_image_decoder()
        image = self._decode_latents(vae, latents)
        del vae
        self._memory_guard_boundary()
        return image


__all__ = ["DEFAULT_SIGMAS", "ImageRequest", "ImageResult", "PImagePipeline", "PreparedPictures", "image_rows", "prepare_pictures",
           "size_at_area", "size_in_area_range", "size_within_area", "vision_rows"]
