"""Checkpoint loading for the MiniMax-H3 MLX port.

The MLX module tree reproduces the original checkpoint names exactly, so loading is a 1:1 key
match — the only tensor the checkpoint carries that the port does not hold is ``rope.inv_freq``,
which is recomputed bit-identically from the config.

MiniMax-H3 ships a **mixed-precision** transformer: the two input patch projections, the timestep
MLP and the two output heads are float32 while everything else (including the AdaLN projections)
is bfloat16. That split is preserved on load — it is not incidental. The timestep MLP feeds every
block's modulation, so rounding it biases all 50 blocks identically at every sampling step and the
error accumulates coherently along the denoising trajectory.
"""

from __future__ import annotations

import dataclasses
import inspect
import marshal
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .config import DiTConfig
from .dit import MiniMaxH3DiT

# Substring matches, mirroring the reference's `_keep_in_fp32_modules`.
FP32_PREFIXES = (
    "video_patch_proj.",
    "audio_patch_proj.",
    "time_embedder.",
    "final_layer.video_out.",
    "final_layer.audio_out.",
)

# Carried by the checkpoint but recomputed by the port.
SKIP_KEYS = ("rope.inv_freq",)


def is_fp32_key(key: str) -> bool:
    return key.startswith(FP32_PREFIXES)


def shard_paths(model_dir: str | Path) -> list[Path]:
    """Resolve the safetensors shards of a transformer directory, in index order."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as fh:
            weight_map = json.load(fh)["weight_map"]
        names = sorted(set(weight_map.values()))
        return [model_dir / name for name in names]
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors found in {model_dir}.")
    return shards


def load_dit(
    model_dir: str | Path,
    dtype: mx.Dtype | None = None,
    strict: bool = True,
    verbose: bool = False,
) -> MiniMaxH3DiT:
    """Load the 33B DiT from a released ``FL2VA/transformer`` (or ``Ref2VA/transformer``) directory.

    Args:
        model_dir: the transformer directory holding ``config.json`` and the shards.
        dtype: cast every tensor to this dtype. ``None`` (default) preserves the checkpoint's
            mixed float32/bfloat16 split, which is what the reference runs.
        strict: raise if the checkpoint and the module tree disagree on any key.
        verbose: print per-shard progress.

    Returns:
        A parameter-loaded :class:`MiniMaxH3DiT`.
    """
    model_dir = Path(model_dir)
    config = DiTConfig.from_json(model_dir / "config.json")
    model = MiniMaxH3DiT(config)

    # A quantized build carries `quant_config.json`. Quantized layers hold packed weights plus
    # scales and biases, so the module tree has to be quantized *before* loading or the keys will
    # not line up — the same recipe is replayed from the file rather than guessed.
    quant_path = model_dir / "quant_config.json"
    if quant_path.exists():
        from .quantize import QuantConfig, apply_quantization_structure

        with open(quant_path) as fh:
            recipe = json.load(fh)
        apply_quantization_structure(
            model,
            QuantConfig(
                bits=recipe["bits"],
                group_size=recipe["group_size"],
                mode=recipe.get("mode", "affine"),
                quantize_adaln=recipe.get("quantize_adaln", False),
                adaln_bits=recipe.get("adaln_bits") or 8,
                overrides={path: None for path in recipe.get("bf16_layers", [])},
            ),
        )
        if verbose:
            print(f"  quantized structure: {recipe['bits']}-bit, group {recipe['group_size']}")

    expected = {key for key, _ in tree_flatten(model.parameters())}
    weights: dict[str, mx.array] = {}
    unexpected: list[str] = []

    for shard in shard_paths(model_dir):
        started = time.perf_counter()
        loaded = mx.load(str(shard))
        for key, tensor in loaded.items():
            if key in SKIP_KEYS:
                continue
            if key not in expected:
                unexpected.append(key)
                continue
            if dtype is not None:
                # Bulk conversion of the whole 33B stack. Done on the CPU stream and materialized
                # per tensor: casting ~130 GB through Metal is enough submissions to trip the
                # command-buffer limits when anything else is using the device, and this path is
                # I/O-dominated anyway.
                with mx.stream(mx.cpu):
                    tensor = tensor.astype(dtype)
                    mx.eval(tensor)
            elif is_fp32_key(key) and tensor.dtype != mx.float32:
                # Only twelve small tensors; not worth a stream switch.
                tensor = tensor.astype(mx.float32)
            weights[key] = tensor
        if verbose:
            gb = sum(t.nbytes for t in loaded.values()) / 1e9
            print(f"  {shard.name}: {len(loaded)} tensors, {gb:.2f} GB, "
                  f"{time.perf_counter() - started:.1f}s")

    missing = sorted(expected - weights.keys())
    if strict and (missing or unexpected):
        raise KeyError(
            f"Checkpoint/module mismatch: {len(missing)} missing (e.g. {missing[:4]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:4]})."
        )

    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return model


def read_video_vae_config(model_dir: str | Path):
    """Read Video VAE metadata without allocating model weights."""
    from .video_vae import VideoVAEConfig

    model_dir = Path(model_dir)
    with open(model_dir / "config.json") as handle:
        wrapper = json.load(handle)
    with open(model_dir / "source" / "config.json") as handle:
        source = json.load(handle)
    channels = source["ch"]
    return VideoVAEConfig(
        in_channels=source["in_channels"],
        out_channels=source["out_ch"],
        latent_channels=source["z_channels"],
        block_out_channels=tuple(channels * multiplier for multiplier in source["ch_mult"]),
        layers_per_block=source["num_res_blocks"],
        spatial_downsample_factors=tuple(source["space_down"]),
        temporal_downsample_factors=tuple(source["time_down"]),
        decoder_num_layers=source["vit_decoder_kwargs"]["num_layers"],
        decoder_num_attention_heads=source["vit_decoder_kwargs"]["heads"],
        decoder_attention_head_dim=source["vit_decoder_kwargs"]["dim_head"],
        decoder_rope_theta=source["vit_decoder_kwargs"]["rope_theta"],
        decoder_rope_dim_ratio=source["vit_decoder_kwargs"]["rope_dim_ratio"],
        clip_length=wrapper.get("vae_clip_length", 17),
        token_drop=wrapper.get("vae_token_drop", 3),
        latents_mean=tuple(wrapper.get("latents_mean", ())),
        latents_std=tuple(wrapper.get("latents_std", ())),
    )


def video_vae_param_cache_path(
    cache_dir: str | Path, model_dir: str | Path, dtype: mx.Dtype | None, encoder_only: bool, decoder_only: bool
) -> tuple[Path, str]:
    """File + key of a ``--video-vae-param-cache`` entry: the loaded parameters, bit for bit.

    Key: wrapper/source config bytes, the weights file's size/mtime_ns/safetensors header, dtype, the
    encoder/decoder selection, the source of :func:`load_video_vae`, MLX version. The names and shapes the model
    expects are compared when an entry is read, so a change elsewhere in the package does not write its 4.8 GB again.
    """
    import hashlib
    import struct

    model_dir = Path(model_dir)
    weights = model_dir / "source" / "model.safetensors"
    digest = hashlib.sha256(b"h3-video-vae-param-cache-v2\0")
    for path in (model_dir / "config.json", model_dir / "source" / "config.json"):
        digest.update(path.read_bytes() + b"\0")
    stat = weights.stat()
    digest.update(f"{stat.st_size}|{stat.st_mtime_ns}\0".encode())
    with weights.open("rb") as handle:
        digest.update(handle.read(struct.unpack("<Q", handle.read(8))[0]) + b"\0")
    digest.update(f"{dtype}|{encoder_only}|{decoder_only}|{mx.__version__}\0".encode())
    digest.update(_LOADER_SOURCE.encode())
    key = digest.hexdigest()
    return Path(cache_dir) / f"video-vae-{key[:32]}.safetensors", key


def load_video_vae(
    model_dir: str | Path, strict: bool = True, dtype: mx.Dtype | None = None, encoder_only: bool = False,
    decoder_only: bool = False, param_cache_dir: str | Path | None = None,
):
    """Load the video VAE from a released ``video_vae/`` directory.

    The weights live in ``source/model.safetensors`` under the original CompVis-style names, which
    the port reproduces. Only the convolution weights move: torch stores
    ``(C_out, C_in, kD, kH, kW)`` and MLX wants ``(C_out, kD, kH, kW, C_in)``.

    ``encoder_only`` leaves the ViT decoder out (9.7 GB of the 10.4 GB of float32 weights): enough to
    encode conditioning, which never decodes.
    """
    from .video_vae import VideoVAE, VideoVAEConfig

    model_dir = Path(model_dir)
    with open(model_dir / "config.json") as fh:
        wrapper = json.load(fh)
    with open(model_dir / "source" / "config.json") as fh:
        source = json.load(fh)

    ch = source["ch"]
    config = VideoVAEConfig(
        in_channels=source["in_channels"],
        out_channels=source["out_ch"],
        latent_channels=source["z_channels"],
        block_out_channels=tuple(ch * m for m in source["ch_mult"]),
        layers_per_block=source["num_res_blocks"],
        spatial_downsample_factors=tuple(source["space_down"]),
        temporal_downsample_factors=tuple(source["time_down"]),
        decoder_num_layers=source["vit_decoder_kwargs"]["num_layers"],
        decoder_num_attention_heads=source["vit_decoder_kwargs"]["heads"],
        decoder_attention_head_dim=source["vit_decoder_kwargs"]["dim_head"],
        decoder_rope_theta=source["vit_decoder_kwargs"]["rope_theta"],
        decoder_rope_dim_ratio=source["vit_decoder_kwargs"]["rope_dim_ratio"],
        clip_length=wrapper.get("vae_clip_length", 17),
        token_drop=wrapper.get("vae_token_drop", 3),
        latents_mean=tuple(wrapper.get("latents_mean", ())),
        latents_std=tuple(wrapper.get("latents_std", ())),
    )
    model = VideoVAE(config)
    if encoder_only and decoder_only:
        raise ValueError("encoder_only and decoder_only are exclusive")
    if encoder_only:
        # drop the decoder before anything is evaluated: its freshly initialised parameters are never materialized
        model.decoder = nn.Module()
    if decoder_only:
        # --video-vae-decoder-only: decode() reads only decoder + post_quant_conv; the encoder's 0.7 GB
        # float32 read and its CPU-stream conv transposes are skipped. Decoder tensors load unchanged.
        model.encoder = nn.Module()
        model.quant_conv = nn.Module()
    shapes = {key: value.shape for key, value in tree_flatten(model.parameters())}
    expected = set(shapes)

    cache_path = cache_key = None
    if param_cache_dir is not None:
        # --video-vae-param-cache: the loaded parameters (cast + channels-last) stored once, verbatim
        cache_path, cache_key = video_vae_param_cache_path(param_cache_dir, model_dir, dtype, encoder_only,
                                                           decoder_only)
        try:
            cached, metadata = mx.load(str(cache_path), return_metadata=True) if cache_path.is_file() else ({}, {})
            if metadata.get("key") == cache_key and {key: value.shape for key, value in cached.items()} == shapes:
                model.update(tree_unflatten(list(cached.items())))
                mx.eval(model.parameters())
                remove_replaced_caches(cache_path, dict(tree_flatten(model.parameters())))
                return model
        except (OSError, RuntimeError, ValueError) as exc:  # removed meanwhile, or cut off: load as usual and write it again
            print(f"  video VAE parameter cache not readable ({type(exc).__name__}: {exc})", flush=True)
        cached = None

    weights: dict[str, mx.array] = {}
    unexpected: list[str] = []
    arrays = mx.load(str(model_dir / "source" / "model.safetensors"))
    for key in list(arrays):
        # pop: once a cast copy is evaluated nothing may still hold its float32 source
        tensor = arrays.pop(key)
        # An all-zero buffer of the masked-autoencoding objective; the decoder never reads it.
        if key == "decoder.mask_token" or (encoder_only and key.startswith("decoder.")):
            continue
        if decoder_only and key.startswith(("encoder.", "quant_conv.")):
            continue
        if key not in expected:
            unexpected.append(key)
            continue
        if dtype is not None and tensor.dtype != dtype and mx.issubdtype(tensor.dtype, mx.floating):
            # Cast one tensor at a time: the released weights are float32 (10.4 GB); casting the
            # whole model afterwards would hold both copies (~15.6 GB) at once.
            tensor = tensor.astype(dtype)
            if tensor.ndim != 5:
                mx.eval(tensor)
        if tensor.ndim == 5:
            # Channels-last conv weights, materialized one at a time **on the CPU stream**.
            #
            # Deferring 10 GB of transposes into a single graph overruns the Metal command-buffer
            # deadline outright. Doing them individually on the GPU is enough on an idle machine but
            # still fails when something else is competing for the device — which is exactly when a
            # user is most likely to be loading a model. The CPU stream has no such deadline. It
            # trades some load time for not failing — a one-time cost on a path that otherwise
            # aborts a multi-hour run at the last component.
            with mx.stream(mx.cpu):
                tensor = mx.contiguous(tensor.transpose(0, 2, 3, 4, 1))
                mx.eval(tensor)
        weights[key] = tensor

    missing = sorted(expected - weights.keys())
    if strict and (missing or unexpected):
        raise KeyError(
            f"Video VAE mismatch: {len(missing)} missing (e.g. {missing[:4]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:4]})."
        )
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    if cache_path is not None and not missing and not unexpected:
        params = dict(tree_flatten(model.parameters()))
        remove_replaced_caches(cache_path, params)  # first, for the room
        save_param_cache(cache_path, params, cache_key)
    return model


def _source_or_code(function) -> str:
    """A function's text, or its compiled code where only .pyc files are installed."""
    try:
        return inspect.getsource(function)
    except (OSError, TypeError):
        return marshal.dumps(function.__code__, 2).hex()  # with its constants; format 2 is the same in every run


_LOADER_SOURCE = _source_or_code(load_video_vae)  # part of the key above: read now, while the file is the code that runs


def save_param_cache(cache_path: Path, params: dict, cache_key: str) -> bool:
    """Write a ``--video-vae-param-cache`` entry atomically. A cache directory this process cannot write (a
    read-only shared cache) is a printed warning, not an error: this load does not need the file."""
    import os

    tmp = cache_path.with_name(f".{cache_path.stem}.{os.getpid()}.tmp.safetensors")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(tmp), params, metadata={"key": cache_key})
        os.replace(tmp, cache_path)
        return True
    except (OSError, RuntimeError) as exc:  # MLX reports an unwritable path as RuntimeError
        print(f"  video VAE parameter cache not saved ({type(exc).__name__}: {exc})", flush=True)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def _safetensors_layout(path: Path) -> dict | None:
    """Names, types and shapes in a safetensors file; None if it cannot be read as one."""
    import struct

    try:
        with path.open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            if length > path.stat().st_size:
                return None
            header = json.loads(handle.read(length))
        return {name: (info["dtype"], info["shape"]) for name, info in header.items() if name != "__metadata__"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return None


def remove_replaced_caches(cache_path: Path, params: dict, unused_s: float = 86400.0, abandoned_s: float = 3600.0) -> list[str]:
    """Mark the entry at ``cache_path`` as used, and delete what it replaces: entries with the tensors of ``params`` under
    another key that nobody used for ``unused_s`` (an older engine, other weights or another MLX; 4.8 GB each), and the partial
    files of writers that were stopped (untouched for ``abandoned_s``). A day, because two engines may share the directory. Returns
    the names. A process still reading an entry keeps it open."""
    import os
    import re

    now, names = time.time(), []
    try:
        os.utime(cache_path)
    except OSError:  # not written yet, or a read-only directory
        pass
    layout = {name: ({mx.bfloat16: "BF16", mx.float16: "F16", mx.float32: "F32"}.get(value.dtype), list(value.shape))
              for name, value in params.items()}
    for old in [*cache_path.parent.glob("video-vae-*.safetensors"), *cache_path.parent.glob(".video-vae-*.tmp.safetensors")]:
        try:
            age, partial = now - old.stat().st_mtime, old.name.startswith(".")
            if partial and age > abandoned_s or (not partial and old != cache_path and age > unused_s
                                                 and re.fullmatch(r"video-vae-[0-9a-f]{32}\.safetensors", old.name)
                                                 and _safetensors_layout(old) == layout):
                old.unlink()
                names.append(old.name)
        except OSError:
            continue
    if names:
        print(f"  video VAE parameter cache: removed {len(names)} file(s) no longer used", flush=True)
    return names


def load_pruned_video_decoder(vae, decoder_path: str | Path, dtype: mx.Dtype | None = None, swap_ffn_halves: bool = True):
    """Swap ``vae``'s ViT decoder for a pruned one, e.g. LightVAE-Lite's 12-block H3 decoder.

    The file is in diffusers naming (``AutoencoderKLMiniMaxH3``): separate ``to_q``/``to_k``/``to_v``,
    ``to_out.0``, ``ff.net.0.proj`` = ``[value; gate]``, ``ff.net.2`` and ``proj_in``. It is mapped
    onto this port's checkpoint layout: ``to_qkv`` per-head interleaved, ``ff.w1`` = ``[gate; up]``,
    ``x_embedder``. The block count comes from the file; everything else is the stock decoder's
    shape. ``post_quant_conv`` is taken from the file when it carries one.
    """
    import re

    from .video_vae import CausalConv3d, ViTDecoder3d

    arrays = mx.load(str(decoder_path))
    blocks = sorted({int(m.group(1)) for k in arrays if (m := re.match(r"decoder\.transformer_blocks\.(\d+)\.", k))})
    if blocks != list(range(len(blocks))) or not blocks:
        raise KeyError(f"{decoder_path}: decoder blocks are not 0..N-1: {blocks[:5]}...")
    config = dataclasses.replace(vae.config, decoder_num_layers=len(blocks))
    heads, dim_head = config.decoder_num_attention_heads, config.decoder_attention_head_dim
    decoder = ViTDecoder3d(config)

    def cast(t: mx.array) -> mx.array:
        return t.astype(dtype) if dtype is not None and mx.issubdtype(t.dtype, mx.floating) else t

    def interleave_qkv(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        # (heads*dh, ...) x3 -> rows ordered (head, {q,k,v}, dh), as attn.to_qkv expects
        parts = [t.reshape(heads, dim_head, *t.shape[1:]) for t in (q, k, v)]
        return mx.stack(parts, axis=1).reshape(3 * heads * dim_head, *q.shape[1:])

    def ffn_in(t: mx.array) -> mx.array:
        if not swap_ffn_halves:
            return t
        value, gate = mx.split(t, 2, axis=0)
        return mx.concatenate([gate, value], axis=0)

    weights: dict[str, mx.array] = {}
    used: set[str] = set()

    def take(key: str) -> mx.array:
        # cast one tensor at a time and drop its float32 source, so the load never holds the whole
        # float32 file next to the cast copy
        used.add(key)
        tensor = cast(arrays.pop(key))
        mx.eval(tensor)
        return tensor

    weights["x_embedder.weight"] = take("decoder.proj_in.weight")
    weights["x_embedder.bias"] = take("decoder.proj_in.bias")
    for name in ("register_tokens", "norm_out.weight", "norm_out.bias", "proj_out.weight", "proj_out.bias"):
        weights[name] = take(f"decoder.{name}")
    for i in blocks:
        src, dst = f"decoder.transformer_blocks.{i}.", f"transformer_blocks.{i}."
        for p in ("weight", "bias"):
            weights[f"{dst}attn.to_qkv.{p}"] = interleave_qkv(
                take(f"{src}attn.to_q.{p}"), take(f"{src}attn.to_k.{p}"), take(f"{src}attn.to_v.{p}")
            )
            weights[f"{dst}attn.to_out.{p}"] = take(f"{src}attn.to_out.0.{p}")
            weights[f"{dst}ff.w1.{p}"] = ffn_in(take(f"{src}ff.net.0.proj.{p}"))
            weights[f"{dst}ff.w2.{p}"] = take(f"{src}ff.net.2.{p}")
        for name in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            weights[f"{dst}{name}"] = take(f"{src}{name}")

    expected = {key for key, _ in tree_flatten(decoder.parameters())}
    if expected != set(weights):
        raise KeyError(f"pruned decoder mismatch: missing {sorted(expected - set(weights))[:4]}, "
                       f"extra {sorted(set(weights) - expected)[:4]}")
    for key, value in tree_flatten(decoder.parameters()):
        if tuple(weights[key].shape) != tuple(value.shape):
            raise ValueError(f"{key}: file {tuple(weights[key].shape)} vs model {tuple(value.shape)}")
    decoder.update(tree_unflatten(list(weights.items())))
    mx.eval(decoder.parameters())
    vae.decoder = decoder
    vae.config = config

    if "post_quant_conv.weight" in arrays:
        conv = CausalConv3d(config.latent_channels, config.latent_channels, 1)
        conv.update({
            "weight": mx.contiguous(take("post_quant_conv.weight").transpose(0, 2, 3, 4, 1)),
            "bias": take("post_quant_conv.bias"),
        })
        mx.eval(conv.parameters())
        vae.post_quant_conv = conv
    ignored = sorted(set(arrays) - {"latents_mean", "latents_std"})
    if ignored:
        raise KeyError(f"{decoder_path}: unmapped tensors {ignored[:4]}")
    del arrays
    return vae


def read_audio_vae_config(model_dir: str | Path):
    """Read Audio VAE metadata without allocating model weights."""
    from .audio_vae import AudioVAEConfig

    model_dir = Path(model_dir)
    with open(model_dir / "metadata.json") as handle:
        kwargs = json.load(handle)["metadata"]["kwargs"]
    with open(model_dir / "config.json") as handle:
        wrapper = json.load(handle)
    return AudioVAEConfig(
        encoder_dim=kwargs["encoder_dim"],
        encoder_rates=tuple(kwargs["encoder_rates"]),
        latent_dim=kwargs["latent_dim"],
        latent_channels=kwargs["vae_latent_channels"],
        decoder_dim=kwargs["decoder_dim"],
        decoder_rates=tuple(kwargs["decoder_rates"]),
        sampling_rate=kwargs["sample_rate"],
        latents_mean=tuple(wrapper.get("latents_mean", ())),
        latents_std=tuple(wrapper.get("latents_std", ())),
    )


def load_audio_vae(model_dir: str | Path, strict: bool = True):
    """Load the audio VAE from a released ``audio_vae/`` directory.

    Weight norm is **folded** here: the checkpoint stores ``weight_g`` / ``weight_v`` and the
    effective weight is ``g * v / ||v||`` with the norm taken over every axis but the first. Folding
    once at load is exactly equivalent to recomputing it on every forward, and it lets the port hold
    a plain weight (proven equivalent by the parity test, which reconstructs the pair).
    """
    from .audio_vae import AudioVAE, AudioVAEConfig

    model_dir = Path(model_dir)
    with open(model_dir / "metadata.json") as fh:
        kwargs = json.load(fh)["metadata"]["kwargs"]
    with open(model_dir / "config.json") as fh:
        wrapper = json.load(fh)

    config = AudioVAEConfig(
        encoder_dim=kwargs["encoder_dim"],
        encoder_rates=tuple(kwargs["encoder_rates"]),
        latent_dim=kwargs["latent_dim"],
        latent_channels=kwargs["vae_latent_channels"],
        decoder_dim=kwargs["decoder_dim"],
        decoder_rates=tuple(kwargs["decoder_rates"]),
        sampling_rate=kwargs["sample_rate"],
        latents_mean=tuple(wrapper.get("latents_mean", ())),
        latents_std=tuple(wrapper.get("latents_std", ())),
    )
    model = AudioVAE(config)
    expected = {key for key, _ in tree_flatten(model.parameters())}

    raw = dict(mx.load(str(model_dir / "model.safetensors")))
    weights: dict[str, mx.array] = {}
    unexpected: list[str] = []

    for key, tensor in raw.items():
        if key.endswith(".filter"):
            continue  # recomputed by kaiser_sinc_filter1d
        if key.endswith(".weight_v"):
            base = key[: -len("_v")]
            g = raw[f"{base}_g"]
            v = tensor
            norm = mx.sqrt(mx.sum(mx.square(v.reshape(v.shape[0], -1)), axis=1)).reshape(-1, 1, 1)
            tensor = g * v / norm
            key = base
        elif key.endswith(".weight_g"):
            continue

        if key not in expected:
            unexpected.append(key)
            continue

        if key.endswith(".weight") and tensor.ndim == 3:
            # Transposed convs are stored (C_in, C_out, kL); plain convs (C_out, C_in, kL).
            tensor = tensor.transpose(1, 2, 0) if ".ups." in key else tensor.transpose(0, 2, 1)
        elif key.endswith(".alpha") and tensor.ndim == 3:
            tensor = tensor.transpose(0, 2, 1)  # (1, C, 1) -> (1, 1, C)

        weights[key] = tensor

    missing = sorted(expected - weights.keys())
    if strict and (missing or unexpected):
        raise KeyError(
            f"Audio VAE mismatch: {len(missing)} missing (e.g. {missing[:4]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:4]})."
        )
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return model


def parameter_summary(model: MiniMaxH3DiT) -> dict[str, object]:
    """Parameter counts and footprint, split by the AdaLN projections that can be dropped."""
    total = adaln = 0
    nbytes = adaln_bytes = 0
    for key, value in tree_flatten(model.parameters()):
        total += value.size
        nbytes += value.nbytes
        if ".adaln_proj." in key and key.startswith("blocks."):
            adaln += value.size
            adaln_bytes += value.nbytes
    return {
        "total_params": total,
        "adaln_params": adaln,
        "core_params": total - adaln,
        "total_gb": nbytes / 1e9,
        "adaln_gb": adaln_bytes / 1e9,
        "core_gb": (nbytes - adaln_bytes) / 1e9,
    }
