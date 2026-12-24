"""Keyframes are encoded with the video VAE's encoder alone (``load_video_vae(encoder_only=True)``).

A tiny random VAE written in the released layout (``config.json``, ``source/config.json``, CompVis-named
``source/model.safetensors`` with torch-layout convolutions) loads three ways: the model it came from, the full load
and the encoder-only load give the same encoder output, bit for bit. Runs on the CPU device; no weights needed.
``python -I tests/test_keyframe_vae_encoder_only.py`` or pytest.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

MLX_DEFAULT_DEVICE = "cpu"  # tests/conftest.py

from minimax_h3_mlx.load import load_video_vae, video_vae_param_cache_path  # noqa: E402
from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig  # noqa: E402

SOURCE = {"in_channels": 3, "out_ch": 3, "z_channels": 4, "ch": 32, "ch_mult": [1, 1], "num_res_blocks": 1,
          "space_down": [2, 2], "time_down": [1, 1],
          "vit_decoder_kwargs": {"num_layers": 1, "heads": 2, "dim_head": 24, "rope_theta": 100.0,
                                 "rope_dim_ratio": 0.5}}


def tiny_vae() -> VideoVAE:
    cfg = VideoVAEConfig(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32),
                         layers_per_block=1, spatial_downsample_factors=(2, 2), temporal_downsample_factors=(1, 1),
                         decoder_num_layers=1, decoder_num_attention_heads=2, decoder_attention_head_dim=24,
                         decoder_rope_theta=100.0, decoder_rope_dim_ratio=0.5, latents_mean=(0.0,) * 4,
                         latents_std=(1.0,) * 4)
    model = VideoVAE(cfg)
    rng = np.random.default_rng(0)
    flat = nn.utils.tree_flatten(model.parameters())
    model.update(nn.utils.tree_unflatten(
        [(key, mx.array((rng.standard_normal(value.shape) * 0.1).astype(np.float32))) for key, value in flat]))
    return model


def released_layout(model, root: Path) -> Path:
    """``model`` as a released ``video_vae/`` directory at ``root``."""
    (root / "source").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"latents_mean": [0.0] * 4, "latents_std": [1.0] * 4}))
    (root / "source" / "config.json").write_text(json.dumps(SOURCE))
    weights = {key: value.transpose(0, 4, 1, 2, 3) if value.ndim == 5 else value
               for key, value in nn.utils.tree_flatten(model.parameters())}
    mx.save_safetensors(str(root / "source" / "model.safetensors"), weights)
    return root


def test_encoder_only_load_encodes_keyframes_bit_identically():
    model = tiny_vae()
    with tempfile.TemporaryDirectory() as directory:
        root = released_layout(model, Path(directory) / "video_vae")
        full = load_video_vae(root)
        encoder_only = load_video_vae(root, encoder_only=True)
    keyframe = mx.array(np.random.default_rng(1).standard_normal((1, 1, 64, 96, 3)).astype(np.float32))
    reference = model._encode_clip(keyframe)
    assert reference.shape == (1, 1, 16, 24, 8)
    assert mx.array_equal(full._encode_clip(keyframe), reference)
    assert mx.array_equal(encoder_only._encode_clip(keyframe), reference)
    names = {key for key, _ in nn.utils.tree_flatten(encoder_only.parameters())}
    assert names and not any(key.startswith("decoder.") for key in names)
    assert any(key.startswith("decoder.") for key, _ in nn.utils.tree_flatten(full.parameters()))


def test_the_parameter_cache_replaces_its_older_entries():
    """--video-vae-param-cache: one file for the decoder and one for the encoder, whatever older engines, other weights or
    stopped writers left there; other files stay, and a cached load gives the same parameters."""
    same = lambda a, b: all(mx.array_equal(x, y) for (_, x), (_, y) in
                            zip(nn.utils.tree_flatten(a.parameters()), nn.utils.tree_flatten(b.parameters()), strict=True))
    with tempfile.TemporaryDirectory() as directory:
        root, cache = released_layout(tiny_vae(), Path(directory) / "video_vae"), Path(directory) / "cache"
        first = load_video_vae(root, decoder_only=True, param_cache_dir=cache)
        (written,) = cache.iterdir()
        encoder = load_video_vae(root, encoder_only=True, param_cache_dir=cache)
        assert len(list(cache.iterdir())) == 2 and written.exists()
        # an entry of an older engine (the same tensors, another key), a stopped writer's part, one that may still be written
        tensors = mx.load(str(written))
        mx.save_safetensors(str(cache / "video-vae-old.safetensors"), tensors, metadata={"key": "old"})
        (cache / "image-decoder-w8a8-x.safetensors").write_bytes(b"other")
        (cache / "video-vae-broken.safetensors").write_bytes(b"no header")
        stopped, writing = cache / ".video-vae-a.1.tmp.safetensors", cache / ".video-vae-a.2.tmp.safetensors"
        for part in (stopped, writing):
            part.write_bytes(b"part")
        os.utime(stopped, (0, 0))
        assert same(load_video_vae(root, decoder_only=True, param_cache_dir=cache), first)  # a hit removes nothing
        assert (cache / "video-vae-old.safetensors").exists()
        os.utime(root / "source" / "model.safetensors", (1, 1))  # another weights file: a new key
        assert same(load_video_vae(root, decoder_only=True, param_cache_dir=cache), first)
        left = {path.name for path in cache.iterdir()}
        assert not {written.name, "video-vae-old.safetensors", stopped.name} & left
        assert {"image-decoder-w8a8-x.safetensors", "video-vae-broken.safetensors", writing.name} < left and len(left) == 5
        # an entry whose shapes are not the model's is not used
        entry, key = video_vae_param_cache_path(cache, root, None, False, True)
        mx.save_safetensors(str(entry), {name: value.reshape(-1) for name, value in tensors.items()}, metadata={"key": key})
        assert same(load_video_vae(root, decoder_only=True, param_cache_dir=cache), first)
        assert same(load_video_vae(root, encoder_only=True, param_cache_dir=cache), encoder)


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    test_encoder_only_load_encodes_keyframes_bit_identically()
    print("ok  test_encoder_only_load_encodes_keyframes_bit_identically")
