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

"""P-Image-OSS image VAE decoder in MLX.

P-Image-OSS (an image model on MiniMax-H3) keeps H3's video VAE encoder bit for bit and replaces the
decoder with a fine-tune of it that turns one latent frame into one image:

* the same ViT decoder (36 blocks, 32 heads x 64, gated FFN, learned layer scales, 4 register tokens
  plus one zero token), but with a temporal patch of 1, so ``proj_out`` maps a token to a 16 x 16
  RGB patch (768 values) instead of 4 frames;
* every token sits at one fixed rotary time coordinate, ``2 * (0.5 / 7) - 1``, instead of the
  ``0.0`` a one-frame grid would give;
* decoded in 256-pixel tiles with at least 64 pixels of overlap, linearly blended, as the
  reference does by default.

The weights are read from the diffusers ``vae/`` directory (separate ``to_q``/``to_k``/``to_v``,
``ff.net.0.proj`` = ``[value; gate]``, ``proj_in``) and mapped onto this port's decoder layout
(per-head interleaved ``to_qkv``, ``ff.w1`` = ``[gate; up]``, ``x_embedder``). The encoder is not
loaded here: reference pictures are encoded by the H3 video VAE encoder, which is identical.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .video_vae import CausalConv3d, VideoVAE, VideoVAEConfig, ViTDecoder3d, decoder_rope_cache, _decoder_rope_cache

# Rotary time coordinate shared by every token of the decoded frame.
FRAME_POSITION = 2.0 * (0.5 / 7) - 1.0
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def read_image_vae_config(vae_dir: str | Path) -> VideoVAEConfig:
    """The decoder geometry from a diffusers ``AutoencoderKLPImageOSS`` config, with a temporal patch of 1."""
    raw = json.loads((Path(vae_dir) / "config.json").read_text())
    return VideoVAEConfig(
        in_channels=raw.get("in_channels", 3),
        out_channels=raw.get("out_channels", 3),
        latent_channels=raw["latent_channels"],
        block_out_channels=tuple(raw["block_out_channels"]),
        layers_per_block=raw["layers_per_block"],
        spatial_downsample_factors=tuple(raw["spatial_downsample_factors"]),
        # the decoder emits one frame per latent; the encoder's temporal factors do not apply to it
        temporal_downsample_factors=tuple(1 for _ in raw["temporal_downsample_factors"]),
        decoder_num_layers=raw["decoder_num_layers"],
        decoder_num_attention_heads=raw["decoder_num_attention_heads"],
        decoder_attention_head_dim=raw["decoder_attention_head_dim"],
        decoder_num_register_tokens=raw.get("decoder_num_register_tokens", 4),
        decoder_ffn_mult=raw.get("decoder_ffn_mult", 4),
        decoder_rope_theta=raw.get("decoder_rope_theta", 100.0),
        decoder_rope_dim_ratio=raw.get("decoder_rope_dim_ratio", 0.75),
        decoder_norm_eps=raw.get("decoder_norm_eps", 1e-5),
        norm_num_groups=raw.get("norm_num_groups", 32),
        latents_mean=tuple(raw["latents_mean"]),
        latents_std=tuple(raw["latents_std"]),
    )


class ImageViTDecoder(ViTDecoder3d):
    """:class:`ViTDecoder3d` for one latent frame at the fixed time coordinate ``FRAME_POSITION``.

    ``proj_out`` runs in float32 (the reference keeps it there so tiles blend at full precision).
    """

    def __call__(self, x: mx.array) -> mx.array:
        """``x`` is ``(B, 1, H, W, C)``; returns ``(B, 1, H*p, W*p, out_channels)``."""
        b, d, h, w, c = x.shape
        if d != 1 or self.patch_size_t != 1:
            raise ValueError(f"the image decoder takes one latent frame with a temporal patch of 1, got {x.shape}")
        tokens = self.x_embedder(x.reshape(b, h * w, c))
        num_patches = tokens.shape[1]
        registers = mx.broadcast_to(self.register_tokens, (b, self.num_register_tokens, tokens.shape[-1]))
        cls_token = mx.zeros((b, 1, tokens.shape[-1]), dtype=tokens.dtype)
        tokens = mx.concatenate([tokens, registers.astype(tokens.dtype), cls_token], axis=1)

        cache = _decoder_rope_cache.get()
        key = (id(self.rope), "image", b, h, w)
        rotary = None if cache is None else cache.get(key)
        if rotary is None:
            hh = mx.broadcast_to((2.0 * ((mx.arange(h, dtype=mx.float32) + 0.5) / h) - 1.0).reshape(h, 1), (h, w))
            ww = mx.broadcast_to((2.0 * ((mx.arange(w, dtype=mx.float32) + 0.5) / w) - 1.0).reshape(1, w), (h, w))
            tt = mx.full((h, w), FRAME_POSITION, dtype=mx.float32)
            position_ids = mx.stack([tt, hh, ww], axis=-1).reshape(1, h * w, 3)
            position_ids = mx.broadcast_to(position_ids, (b, h * w, 3))
            suffix = mx.zeros((b, self.num_register_tokens + 1, 3), dtype=mx.float32)
            rotary = self.rope(mx.concatenate([position_ids, suffix], axis=1))
            if cache is not None:
                cache[key] = rotary

        for block in self.transformer_blocks:
            tokens = block(tokens, rotary)
            mx.eval(tokens)

        normed = self.norm_out(tokens)[:, :num_patches, :]
        tokens = self.proj_out(normed.astype(self.proj_out.weight.dtype))
        p = self.patch_size
        out = tokens.reshape(b, 1, h, w, self.out_channels, 1, p, p)
        out = out.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        return out.reshape(b, 1, h * p, w * p, self.out_channels)


class ImageVAE(VideoVAE):
    """Decoder half of the P-Image-OSS VAE: ``post_quant_conv`` + :class:`ImageViTDecoder`, tiled like
    :class:`VideoVAE` (same tile layout, blend, optional batched tiles and W8A8 projections)."""

    def __init__(self, config: VideoVAEConfig):
        # not VideoVAE.__init__: no encoder, and no temporal chunking (one frame in, one frame out)
        nn.Module.__init__(self)
        self.config = config
        self.encoder = nn.Module()
        self.quant_conv = nn.Module()
        self.decoder = ImageViTDecoder(config)
        self.post_quant_conv = CausalConv3d(config.latent_channels, config.latent_channels, 1)
        self.use_tiling = True
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_overlap_height = 64
        self.tile_sample_min_overlap_width = 64

    def decode_image(self, z: mx.array, *, decode_overlap: int | None = None, tight_tiles: bool = False) -> mx.array:
        """``(B, latent_channels, 1, H, W)`` normalized-space-free latents (already de-standardized)
        -> ``(B, 3, 1, H*16, W*16)`` ImageNet-normalized pixels, float32."""
        if z.shape[2] != 1:
            raise ValueError(f"the image VAE decodes single latent frames, got {z.shape[2]}")
        options = {}
        if decode_overlap is not None:
            options["decode_overlap"] = decode_overlap
        if tight_tiles:
            options["tight_tiles"] = True
        out = self._decode_clip(z.transpose(0, 2, 3, 4, 1), **options)
        return out.transpose(0, 4, 1, 2, 3)


def load_image_vae(vae_dir: str | Path, dtype: mx.Dtype = mx.bfloat16) -> ImageVAE:
    """Load the P-Image-OSS decoder from a diffusers ``vae/`` directory.

    Decoder blocks run in ``dtype`` (the release stores them in bfloat16); ``proj_out`` stays float32.
    """
    vae_dir = Path(vae_dir)
    config = read_image_vae_config(vae_dir)
    vae = ImageVAE(config)
    decoder = vae.decoder
    heads, dim_head = config.decoder_num_attention_heads, config.decoder_attention_head_dim
    files = sorted(vae_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {vae_dir}")
    arrays: dict[str, mx.array] = {}
    for f in files:
        arrays.update(mx.load(str(f)))

    used: set[str] = set()

    def take(key: str, to: mx.Dtype | None = dtype) -> mx.array:
        used.add(key)
        t = arrays[key]
        if to is not None and mx.issubdtype(t.dtype, mx.floating):
            t = t.astype(to)
        return t

    def interleave_qkv(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        parts = [t.reshape(heads, dim_head, *t.shape[1:]) for t in (q, k, v)]
        return mx.stack(parts, axis=1).reshape(3 * heads * dim_head, *q.shape[1:])

    def ffn_in(t: mx.array) -> mx.array:
        value, gate = mx.split(t, 2, axis=0)  # diffusers SwiGLU: [value; gate] -> this port: [gate; up]
        return mx.concatenate([gate, value], axis=0)

    blocks = sorted({int(m.group(1)) for k in arrays if (m := re.match(r"decoder\.transformer_blocks\.(\d+)\.", k))})
    if blocks != list(range(config.decoder_num_layers)):
        raise KeyError(f"{vae_dir}: decoder blocks {blocks[:3]}... do not match {config.decoder_num_layers} layers")
    weights: dict[str, mx.array] = {
        "x_embedder.weight": take("decoder.proj_in.weight"),
        "x_embedder.bias": take("decoder.proj_in.bias"),
        "register_tokens": take("decoder.register_tokens"),
        "norm_out.weight": take("decoder.norm_out.weight"),
        "norm_out.bias": take("decoder.norm_out.bias"),
        "proj_out.weight": take("decoder.proj_out.weight", mx.float32),
        "proj_out.bias": take("decoder.proj_out.bias", mx.float32),
    }
    for i in blocks:
        src, dst = f"decoder.transformer_blocks.{i}.", f"transformer_blocks.{i}."
        for p in ("weight", "bias"):
            weights[f"{dst}attn.to_qkv.{p}"] = interleave_qkv(
                take(f"{src}attn.to_q.{p}"), take(f"{src}attn.to_k.{p}"), take(f"{src}attn.to_v.{p}"))
            weights[f"{dst}attn.to_out.{p}"] = take(f"{src}attn.to_out.0.{p}")
            weights[f"{dst}ff.w1.{p}"] = ffn_in(take(f"{src}ff.net.0.proj.{p}"))
            weights[f"{dst}ff.w2.{p}"] = take(f"{src}ff.net.2.{p}")
        for name in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            weights[f"{dst}{name}"] = take(f"{src}{name}")
    expected = {key for key, _ in tree_flatten(decoder.parameters())}
    if expected != set(weights):
        raise KeyError(f"image decoder mismatch: missing {sorted(expected - set(weights))[:4]}, "
                       f"extra {sorted(set(weights) - expected)[:4]}")
    for key, value in tree_flatten(decoder.parameters()):
        if tuple(weights[key].shape) != tuple(value.shape):
            raise ValueError(f"{key}: file {tuple(weights[key].shape)} vs model {tuple(value.shape)}")
    decoder.update(tree_unflatten(list(weights.items())))
    conv = CausalConv3d(config.latent_channels, config.latent_channels, 1)
    conv.update({"weight": mx.contiguous(take("post_quant_conv.weight").transpose(0, 2, 3, 4, 1)),
                 "bias": take("post_quant_conv.bias")})
    vae.post_quant_conv = conv
    mx.eval(vae.parameters())
    leftover = sorted(k for k in arrays if k not in used and not k.startswith(("encoder.", "quant_conv.")))
    if leftover:
        raise KeyError(f"{vae_dir}: unmapped decoder tensors {leftover[:4]}")
    del arrays
    return vae


IMAGE_VAE_CACHE_FORMAT = "p-image-decoder-w8a8-fused-1"


def _image_vae_cache_key(vae_dir: str | Path, dtype: mx.Dtype) -> str:
    """The VAE files (names, sizes, mtimes), the dtype, the MLX version and the source of the code that converts
    and runs the fused decoder: a change to any of them gives a new key."""
    h = hashlib.sha256(f"{IMAGE_VAE_CACHE_FORMAT}|{dtype}|mlx {mx.__version__}".encode())
    vae_dir = Path(vae_dir)
    for f in sorted(vae_dir.glob("*.safetensors")) + [vae_dir / "config.json"]:
        st = f.stat()
        h.update(f"|{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    here = Path(__file__).resolve().parent
    for name in ("image_vae.py", "vae_w8a8.py", "w8a8.py"):
        h.update(hashlib.sha256((here / name).read_bytes()).digest())
    return h.hexdigest()


def image_vae_cache_path(vae_dir: str | Path, cache_dir: str | Path, dtype: mx.Dtype) -> Path:
    """Where the fused W8A8 decoder of ``vae_dir`` is cached (see ``_image_vae_cache_key``)."""
    return Path(cache_dir) / f"image-decoder-w8a8-{_image_vae_cache_key(vae_dir, dtype)[:24]}.safetensors"


def load_image_vae_w8a8_cached(vae_dir: str | Path, cache_dir: str | Path, dtype: mx.Dtype = mx.bfloat16) -> ImageVAE:
    """The decoder with fused W8A8 blocks (``set_decoder_w8a8("fused", drop_float=True)``), read from
    ``cache_dir`` when an entry exists: the stored int8 codes, scales and biases are the conversion's own
    arrays, so the decode is bit-identical, and the float32 file read, bfloat16 cast and per-run rotation are
    skipped. A miss converts as usual and writes the entry (atomically) for the next run."""
    from .vae_w8a8 import FusedBlock

    key = _image_vae_cache_key(vae_dir, dtype)
    path = Path(cache_dir) / f"image-decoder-w8a8-{key[:24]}.safetensors"
    if path.is_file():
        try:
            return _load_cached_decoder(path, key, vae_dir)
        except (OSError, ValueError, KeyError, RuntimeError) as e:  # unreadable or foreign entry: rebuild it
            print(f"image decoder cache {path.name} not usable ({e}); converting again", file=sys.stderr, flush=True)
    vae = load_image_vae(vae_dir, dtype=dtype)
    vae.set_decoder_w8a8("fused", drop_float=True)
    tensors = {f"decoder.{k}": v for k, v in tree_flatten(vae.decoder.parameters()) if v.size}
    tensors.update({f"post_quant_conv.{k}": v for k, v in tree_flatten(vae.post_quant_conv.parameters())})
    for i, block in enumerate(vae.decoder.transformer_blocks):
        fused = block.__dict__["w8a8_fused"]
        for name in FusedBlock.PROJECTIONS:
            p = getattr(fused, name)
            tensors.update({f"fused.{i}.{name}.codes": p.codes, f"fused.{i}.{name}.scale": p.scale,
                            f"fused.{i}.{name}.bias": p.bias})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.safetensors")
    mx.save_safetensors(str(tmp), tensors, metadata={"format": IMAGE_VAE_CACHE_FORMAT, "key": key})
    os.replace(tmp, path)
    for old in Path(cache_dir).glob("image-decoder-w8a8-*.safetensors"):
        if old != path:  # entries for an older engine/MLX/VAE (2.4 GB each) are never read again
            old.unlink(missing_ok=True)
    return vae


def _load_cached_decoder(path: Path, key: str, vae_dir: str | Path) -> ImageVAE:
    from .vae_w8a8 import FusedBlock, FusedProjection

    arrays, meta = mx.load(str(path), return_metadata=True)
    if meta.get("key") != key:
        raise ValueError("key differs")
    vae = ImageVAE(read_image_vae_config(vae_dir))
    blocks = vae.decoder.transformer_blocks
    dropped = {f"transformer_blocks.{i}.{name}.weight" for i in range(len(blocks))
               for name in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")}
    params = [(k, arrays[f"decoder.{k}"]) for k, _ in tree_flatten(vae.decoder.parameters()) if k not in dropped]
    vae.decoder.update(tree_unflatten(params))
    conv = CausalConv3d(vae.config.latent_channels, vae.config.latent_channels, 1)
    conv.update({"weight": arrays["post_quant_conv.weight"], "bias": arrays["post_quant_conv.bias"]})
    vae.post_quant_conv = conv
    for i, block in enumerate(blocks):
        for linear in (block.attn.to_qkv, block.attn.to_out, block.ff.w1, block.ff.w2):
            linear.weight = mx.zeros((0,), dtype=linear.weight.dtype)
        projections = {name: FusedProjection.from_arrays(*(arrays[f"fused.{i}.{name}.{a}"]
                                                            for a in ("codes", "scale", "bias")))
                       for name in FusedBlock.PROJECTIONS}
        object.__setattr__(block, "w8a8_fused", FusedBlock.from_projections(block, projections))
    vae.decoder_w8a8 = "fused"
    mx.eval(vae.parameters(), [a for b in blocks for n in FusedBlock.PROJECTIONS
                               for a in getattr(b.__dict__["w8a8_fused"], n).arrays()])
    return vae


def latents_to_image(vae: ImageVAE, latents: mx.array, *, tight_tiles: bool = False,
                     decode_overlap: int | None = None, rope_cache: bool = True) -> np.ndarray:
    """De-standardize ``(1, C, 1, h, w)`` DiT-space latents, decode, undo ImageNet normalization and
    return an ``(H, W, 3)`` uint8 image (rounded as diffusers' ``numpy_to_pil``)."""
    cfg = vae.config
    mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
    std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
    z = (latents.astype(mx.float32) * std + mean).astype(vae.post_quant_conv.weight.dtype)
    with decoder_rope_cache(rope_cache):
        pixels = vae.decode_image(z, tight_tiles=tight_tiles, decode_overlap=decode_overlap)
    image = np.array(pixels.astype(mx.float32))[0, :, 0]  # (3, H, W)
    image = image * np.array(PIXEL_STD, np.float32).reshape(3, 1, 1) + np.array(PIXEL_MEAN, np.float32).reshape(3, 1, 1)
    image = np.clip(image, 0.0, 1.0).transpose(1, 2, 0)
    return np.round(image * 255.0).astype(np.uint8)


__all__ = ["FRAME_POSITION", "ImageVAE", "ImageViTDecoder", "image_vae_cache_path", "latents_to_image",
           "load_image_vae", "load_image_vae_w8a8_cached", "read_image_vae_config"]
