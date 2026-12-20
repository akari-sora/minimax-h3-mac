"""``--video-vae-decoder``: a pruned decoder in diffusers naming must load onto this port's layout.

Round trip: a toy decoder is written out the way LightVAE-Lite stores the H3 decoder (separate
q/k/v, ``to_out.0``, ``ff.net.0.proj`` = ``[value; gate]``, ``proj_in``, torch conv layout), with
fewer blocks than the base config. Loaded back, it must decode bit-identically to the original.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.load import load_pruned_video_decoder
from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig


def config(layers: int) -> VideoVAEConfig:
    return VideoVAEConfig(
        latent_channels=4,
        block_out_channels=(8,),
        layers_per_block=1,
        spatial_downsample_factors=(2,),
        temporal_downsample_factors=(2,),
        norm_num_groups=1,
        decoder_num_layers=layers,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=12,
        decoder_num_register_tokens=1,
        decoder_ffn_mult=2,
        decoder_rope_dim_ratio=0.5,
        clip_length=5,
        token_drop=1,
    )


def to_diffusers(vae: VideoVAE) -> dict[str, mx.array]:
    cfg = vae.config
    heads, dh = cfg.decoder_num_attention_heads, cfg.decoder_attention_head_dim
    dec = vae.decoder
    out = {
        "decoder.proj_in.weight": dec.x_embedder.weight,
        "decoder.proj_in.bias": dec.x_embedder.bias,
        "decoder.register_tokens": dec.register_tokens,
        "decoder.norm_out.weight": dec.norm_out.weight,
        "decoder.norm_out.bias": dec.norm_out.bias,
        "decoder.proj_out.weight": dec.proj_out.weight,
        "decoder.proj_out.bias": dec.proj_out.bias,
        "post_quant_conv.weight": vae.post_quant_conv.weight.transpose(0, 4, 1, 2, 3),
        "post_quant_conv.bias": vae.post_quant_conv.bias,
        "latents_mean": mx.zeros((cfg.latent_channels,)),
        "latents_std": mx.ones((cfg.latent_channels,)),
    }
    for i, block in enumerate(dec.transformer_blocks):
        p = f"decoder.transformer_blocks.{i}."
        for kind in ("weight", "bias"):
            qkv = getattr(block.attn.to_qkv, kind)
            qkv = qkv.reshape(heads, 3, dh, *qkv.shape[1:])
            for j, name in enumerate("qkv"):
                out[f"{p}attn.to_{name}.{kind}"] = qkv[:, j].reshape(heads * dh, *qkv.shape[3:])
            out[f"{p}attn.to_out.0.{kind}"] = getattr(block.attn.to_out, kind)
            gate, up = mx.split(getattr(block.ff.w1, kind), 2, axis=0)
            out[f"{p}ff.net.0.proj.{kind}"] = mx.concatenate([up, gate], axis=0)
            out[f"{p}ff.net.2.{kind}"] = getattr(block.ff.w2, kind)
        out[f"{p}norm1.weight"] = block.norm1.weight
        out[f"{p}norm2.weight"] = block.norm2.weight
        out[f"{p}scale1"] = block.scale1
        out[f"{p}scale2"] = block.scale2
    return {k: mx.contiguous(v) for k, v in out.items()}


def test_pruned_decoder_round_trip() -> None:
    mx.random.seed(0)
    pruned = VideoVAE(config(2))
    for block in pruned.decoder.transformer_blocks:
        block.scale1 = mx.random.normal(block.scale1.shape)
        block.scale2 = mx.random.normal(block.scale2.shape)
    pruned.decoder.register_tokens = mx.random.normal(pruned.decoder.register_tokens.shape)
    mx.eval(pruned.parameters())
    pruned.tile_sample_min_height = pruned.tile_sample_min_width = 8
    pruned.tile_sample_min_overlap_height = pruned.tile_sample_min_overlap_width = 4

    base = VideoVAE(config(5))  # the released decoder is deeper than the pruned file
    mx.eval(base.parameters())
    base.tile_sample_min_height = base.tile_sample_min_width = 8
    base.tile_sample_min_overlap_height = base.tile_sample_min_overlap_width = 4

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pruned.safetensors"
        mx.save_safetensors(str(path), to_diffusers(pruned))
        loaded = load_pruned_video_decoder(base, path)
    assert loaded.config.decoder_num_layers == 2
    assert len(loaded.decoder.transformer_blocks) == 2
    latents = mx.random.normal((1, 4, 5, 8, 8))
    expected, got = pruned.decode(latents), loaded.decode(latents)
    mx.eval(expected, got)
    assert float(mx.max(mx.abs(expected)).item()) > 0.0
    assert mx.array_equal(expected, got).item(), float(mx.max(mx.abs(expected - got)).item())


def main() -> None:
    mx.set_default_device(mx.cpu)
    test_pruned_decoder_round_trip()
    print("pruned video decoder: diffusers-named file loads and decodes bit-identically")


if __name__ == "__main__":
    main()
