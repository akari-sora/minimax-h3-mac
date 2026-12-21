"""P-Image-OSS image path: LoRA conversion, picture sizing, prompt wrapping, packing, connector, decoder load.

Everything here is synthetic and small (no checkpoint needed). The packing checks compare against a
direct numpy transcription of diffusers' ``PImageOSSPrepareLayoutStep.build_packed_sequence`` (text to
image) and ``PImageOSSEditPrepareLayoutStep.build_edit_packed_sequence`` (edit), Apache-2.0.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from minimax_h3_mlx.image_pipeline import image_rows, prepare_pictures, size_within_area  # noqa: E402
from minimax_h3_mlx.image_text_encoder import PImageTextConnector, edit_prompt  # noqa: E402
from minimax_h3_mlx.image_vae import FRAME_POSITION, ImageVAE, load_image_vae  # noqa: E402
from minimax_h3_mlx.packing import ReferenceBlock, build_packed_sequence, build_ref2va_packed_sequence  # noqa: E402
from minimax_h3_mlx.video_vae import VideoVAEConfig  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------- reference layouts (diffusers, transcribed)
def _spatial(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32


def _frame(lh, lw):
    s = np.sqrt(lh * lw)
    hg, wg = _spatial(lh, 2, s), _spatial(lw, 2, s)
    gh, gw = np.meshgrid(hg, wg, indexing="ij")
    return np.stack([gh.reshape(-1), gw.reshape(-1)], -1), wg


def ref_t2i(n_text, lh, lw, n_audio=2):
    rows = (lh // 2) * (lw // 2)
    seq = n_text + n_audio * 2 + rows
    pos = np.zeros((seq, 3))
    pos[:n_text, 0] = np.arange(n_text)
    fg, wg = _frame(lh, lw)
    a0, v0 = n_text, n_text + 2 * n_audio
    pos[a0:v0, 0] = np.tile(n_text + np.arange(n_audio), 2)
    pos[a0:v0, 2] = np.concatenate([np.full(n_audio, wg[0]), np.full(n_audio, wg[-1])])
    pos[v0:, 0] = n_text
    pos[v0:, 1:] = fg
    return pos, np.arange(v0, seq), np.arange(a0, v0)


def ref_edit(n_text, cond_shapes, lh, lw, n_audio=2):
    n_cond = sum((h // 2) * (w // 2) for h, w in cond_shapes)
    rows = (lh // 2) * (lw // 2)
    seq = n_text + n_cond + 2 * n_audio + rows
    pos = np.zeros((seq, 3))
    pos[:n_text, 0] = np.arange(n_text)
    cursor, t = n_text, float(n_text)
    for h, w in cond_shapes:
        fg, _ = _frame(h, w)
        pos[cursor:cursor + len(fg), 0] = t
        pos[cursor:cursor + len(fg), 1:] = fg
        cursor += len(fg)
        t += 1.0
    a0, v0 = cursor, cursor + 2 * n_audio
    fg, wg = _frame(lh, lw)
    pos[a0:v0, 0] = np.tile(t + np.arange(n_audio), 2)
    pos[a0:v0, 2] = np.concatenate([np.full(n_audio, wg[0]), np.full(n_audio, wg[-1])])
    pos[v0:, 0] = t
    pos[v0:, 1:] = fg
    video = np.concatenate([np.arange(n_text, a0), np.arange(v0, seq)])
    return pos, video, np.arange(a0, v0)


def test_layouts():
    tags = np.array([1] * 7 + [0] * 5 + [1] * 4)
    lh, lw = 12, 20
    got = build_packed_sequence(tags, 1, lh, lw, 2, (1, 2, 2))
    pos, video, audio = ref_t2i(len(tags), lh, lw)
    check(np.allclose(np.array(got.position_ids), pos.astype(np.float32)), "t2i positions match diffusers")
    check(np.array_equal(np.array(got.video_indices), video) and np.array_equal(np.array(got.audio_indices), audio),
          "t2i row indices match diffusers")
    check(got.num_condition_video_rows == 0 and got.sequence_length == len(tags) + 4 + image_rows(lw * 16, lh * 16),
          "t2i row count = text + 4 audio + image")
    shapes = [(16, 16), (8, 24), (12, 20)]
    refs = [ReferenceBlock("image", 1, h, w) for h, w in shapes]
    got = build_ref2va_packed_sequence(tags, refs, 1, lh, lw, 2, (1, 2, 2))
    pos, video, audio = ref_edit(len(tags), shapes, lh, lw)
    check(np.allclose(np.array(got.position_ids), pos.astype(np.float32)), "edit positions match diffusers")
    check(np.array_equal(np.array(got.video_indices), video) and np.array_equal(np.array(got.audio_indices), audio),
          "edit row indices match diffusers")
    check(got.num_condition_video_rows == sum((h // 2) * (w // 2) for h, w in shapes), "edit condition rows")
    tg = np.array(got.token_tags)
    check(np.array_equal(tg[:len(tags)], tags) and (tg[audio] == 2).all() and (tg[video] == 0).all(), "edit tags")


# ---------------------------------------------------------------- sizes, prompt
def test_sizes_and_prompt():
    from PIL import Image

    check(size_within_area(4000, 3000, 2048 * 2048) == (2368, 1760), "4000x3000 into a 2K canvas area")
    check(size_within_area(800, 600, 2048 * 2048) == (800, 608), "small pictures are never scaled up (sides to 32)")
    check(size_within_area(4000, 3000, 1_000_000) == (1152, 864), "vision copy at ~1 MP")
    pics = prepare_pictures([Image.new("RGB", (4000, 3000)), Image.new("RGB", (500, 900))], 2048, 2048)
    check([p.size for p in pics.vae] == [(2368, 1760), (512, 896)], "VAE sizes per picture")
    check([p.size for p in pics.vision] == [(1152, 864), (512, 896)], "vision sizes per picture")
    capped = prepare_pictures([Image.new("RGB", (4000, 3000))], 2048, 2048, ref_max_pixels=1024 * 1024)
    check(capped.vae[0].size == (1184, 896), "--ref-max-pixels caps the VAE size")
    extra = prepare_pictures([Image.new("RGB", (4000, 3000))] * 3, 2048, 2048, extra_ref_max_pixels=1024 * 1024)
    check([p.size for p in extra.vae] == [(2368, 1760), (1184, 896), (1184, 896)],
          "--extra-ref-max-pixels caps pictures 2..N only")
    check([p.size for p in extra.vision] == [(1152, 864)] * 3, "vision copies unchanged by the extra cap")
    check(edit_prompt("make it red") == "Edit <Picture 1>. make it red", "short instruction is wrapped")
    check(edit_prompt("  Edit <Picture 2>. swap") == "Edit <Picture 2>. swap", "an instruction naming the picture is kept")
    check(edit_prompt("subject_definitions: x") == "subject_definitions: x", "upsampler brief is kept")


# ---------------------------------------------------------------- connector
def test_connector():
    rng = np.random.default_rng(0)
    hs, out_ch, idx = 6, 5, [1, 3, 4]
    w = {"input_mean": rng.normal(size=hs * 3), "input_std": rng.uniform(0.5, 2, size=hs * 3),
         "proj.weight": rng.normal(size=(out_ch, hs * 3)), "output_mean": rng.normal(size=out_ch),
         "output_std": rng.uniform(0.5, 2, size=out_ch), "sink_embedding": rng.normal(size=out_ch)}
    with tempfile.TemporaryDirectory() as d:
        Path(d, "config.json").write_text(json.dumps({"hidden_state_indices": idx, "text_hidden_size": hs,
                                                      "out_channels": out_ch}))
        mx.save_safetensors(str(Path(d, "w.safetensors")), {k: mx.array(v.astype(np.float32)) for k, v in w.items()})
        conn = PImageTextConnector(d)
        states = [rng.normal(size=(1, 4, hs)).astype(np.float32) for _ in idx]
        got = np.array(conn([mx.array(s) for s in states]))
    x = np.concatenate(states, -1)
    ref = ((x - w["input_mean"]) / w["input_std"]) @ w["proj.weight"].T * w["output_std"] + w["output_mean"]
    ref[:, 0] = w["sink_embedding"]
    # float32 matmuls on the GPU of recent Apple chips round like ~1e-3 relative (CPU: exact); bf16 follows anyway
    check(np.allclose(got, ref, rtol=3e-3, atol=3e-3), "connector = standardize, project, destandardize, sink row 0")


# ---------------------------------------------------------------- LoRA conversion
def test_lora_conversion():
    from convert_p_image_lora import from_comfy

    heads, hd, hidden, ffn, r = 2, 4, 6, 5, 3
    inner = heads * hd
    rng = np.random.default_rng(1)
    bf = lambda a: mx.array(a.astype(np.float32)).astype(mx.bfloat16)  # noqa: E731
    tensors = {}
    a_qkv = rng.normal(size=(3 * r, hidden))
    b_qkv = np.zeros((3 * inner, 3 * r))
    for j in range(3):
        b_qkv[j * inner:(j + 1) * inner, j * r:(j + 1) * r] = rng.normal(size=(inner, r))
    lora = {"attn.qkv_proj": (a_qkv, b_qkv, 3 * r), "attn.out_proj": (rng.normal(size=(r, inner)), rng.normal(size=(hidden, r)), 2 * r),
            "mlp.fc1": (rng.normal(size=(r, hidden)), rng.normal(size=(2 * ffn, r)), r),
            "mlp.fc2": (rng.normal(size=(r, ffn)), rng.normal(size=(hidden, r)), r)}
    for t, (a, b, alpha) in lora.items():
        tensors[f"diffusion_model.blocks.0.{t}.lora_A.weight"] = bf(a)
        tensors[f"diffusion_model.blocks.0.{t}.lora_B.weight"] = bf(b)
        tensors[f"diffusion_model.blocks.0.{t}.alpha"] = mx.array(float(alpha))
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "comfy.safetensors")
        mx.save_safetensors(str(src), tensors)
        out = from_comfy(src, heads, hd, ffn)
    deq = lambda t: np.array(t.astype(mx.float32))  # noqa: E731
    a_qkv, b_qkv = deq(tensors["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"]), deq(
        tensors["diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"])
    full = b_qkv @ a_qkv  # Comfy [q_all; k_all; v_all] rows, scale 1
    split = np.concatenate([out[("transformer_blocks", 0, t)][1] @ out[("transformer_blocks", 0, t)][0]
                            for t in ("attn.to_q", "attn.to_k", "attn.to_v")])
    check(np.array_equal(full, split), "block-diagonal qkv splits exactly into to_q/to_k/to_v")
    a, b = deq(tensors["diffusion_model.blocks.0.attn.out_proj.lora_A.weight"]), deq(
        tensors["diffusion_model.blocks.0.attn.out_proj.lora_B.weight"])
    oa, ob = out[("transformer_blocks", 0, "attn.to_out.0")]
    check(np.array_equal(ob @ oa, 2.0 * (b @ a)), "out_proj -> to_out.0 with alpha/rank = 2 folded into B")
    a, b = deq(tensors["diffusion_model.blocks.0.mlp.fc1.lora_A.weight"]), deq(
        tensors["diffusion_model.blocks.0.mlp.fc1.lora_B.weight"])
    fa, fb = out[("transformer_blocks", 0, "ff.net.0.proj")]
    check(np.array_equal(fb[:ffn], b[ffn:]) and np.array_equal(fb[ffn:], b[:ffn]),
          "fc1 [gate; value] -> ff.net.0.proj [value; gate]")
    check(("transformer_blocks", 0, "ff.net.2") in out and len(out) == 6, "six PEFT targets per block")
    b_bad = b_qkv.copy()
    b_bad[0, r] = 1.0
    tensors["diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"] = bf(b_bad)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "comfy.safetensors")
        mx.save_safetensors(str(src), tensors)
        try:
            from_comfy(src, heads, hd, ffn)
            refused = False
        except ValueError:
            refused = True
    check(refused, "a qkv LoRA that is not block diagonal is refused")


# ---------------------------------------------------------------- decoder
def tiny_config() -> VideoVAEConfig:
    return VideoVAEConfig(latent_channels=4, block_out_channels=(8,), layers_per_block=1,
                          spatial_downsample_factors=(2, 2), temporal_downsample_factors=(1, 1), norm_num_groups=1,
                          decoder_num_layers=2, decoder_num_attention_heads=2, decoder_attention_head_dim=12,
                          decoder_num_register_tokens=1, decoder_ffn_mult=2, decoder_rope_dim_ratio=0.5,
                          latents_mean=(0.0,) * 4, latents_std=(1.0,) * 4)


def test_decoder_load_and_time_coordinate():
    cfg = tiny_config()
    vae = ImageVAE(cfg)
    mx.random.seed(3)
    vae.decoder.update({"register_tokens": mx.random.normal(vae.decoder.register_tokens.shape)})
    for blk in vae.decoder.transformer_blocks:
        blk.scale1 = mx.random.normal(blk.scale1.shape)
        blk.scale2 = mx.random.normal(blk.scale2.shape)
    mx.eval(vae.parameters())
    dec = vae.decoder
    heads, dh = cfg.decoder_num_attention_heads, cfg.decoder_attention_head_dim
    out = {"decoder.proj_in.weight": dec.x_embedder.weight, "decoder.proj_in.bias": dec.x_embedder.bias,
           "decoder.register_tokens": dec.register_tokens, "decoder.norm_out.weight": dec.norm_out.weight,
           "decoder.norm_out.bias": dec.norm_out.bias, "decoder.proj_out.weight": dec.proj_out.weight,
           "decoder.proj_out.bias": dec.proj_out.bias,
           "post_quant_conv.weight": vae.post_quant_conv.weight.transpose(0, 4, 1, 2, 3),
           "post_quant_conv.bias": vae.post_quant_conv.bias}
    for i, blk in enumerate(dec.transformer_blocks):
        p = f"decoder.transformer_blocks.{i}."
        for kind in ("weight", "bias"):
            qkv = getattr(blk.attn.to_qkv, kind).reshape(heads, 3, dh, *getattr(blk.attn.to_qkv, kind).shape[1:])
            for j, n in enumerate("qkv"):
                out[f"{p}attn.to_{n}.{kind}"] = qkv[:, j].reshape(heads * dh, *qkv.shape[3:])
            out[f"{p}attn.to_out.0.{kind}"] = getattr(blk.attn.to_out, kind)
            gate, up = mx.split(getattr(blk.ff.w1, kind), 2, axis=0)
            out[f"{p}ff.net.0.proj.{kind}"] = mx.concatenate([up, gate], axis=0)
            out[f"{p}ff.net.2.{kind}"] = getattr(blk.ff.w2, kind)
        for n in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            out[p + n] = blk[n.split(".")[0]].weight if "." in n else getattr(blk, n)
    with tempfile.TemporaryDirectory() as d:
        raw = {"latent_channels": 4, "block_out_channels": [8], "layers_per_block": 1,
               "spatial_downsample_factors": [2, 2], "temporal_downsample_factors": [2, 2],
               "decoder_num_layers": 2, "decoder_num_attention_heads": 2, "decoder_attention_head_dim": 12,
               "decoder_num_register_tokens": 1, "decoder_ffn_mult": 2, "decoder_rope_dim_ratio": 0.5,
               "norm_num_groups": 1, "latents_mean": [0.0] * 4, "latents_std": [1.0] * 4}
        Path(d, "config.json").write_text(json.dumps(raw))
        mx.save_safetensors(str(Path(d, "vae.safetensors")), out)
        loaded = load_image_vae(d, dtype=mx.float32)
    z = mx.random.normal((1, 4, 1, 3, 5))
    a = vae.decode_image(z)
    b = loaded.decode_image(z)
    check(a.shape == (1, 3, 1, 12, 20), f"decoded shape {a.shape}")
    check(bool(mx.allclose(a, b, atol=1e-5).item()), "diffusers-named decoder loads onto the port's layout")
    # the time coordinate: the same tokens at t = 0 must give a different result
    from minimax_h3_mlx import image_vae as iv

    saved = iv.FRAME_POSITION
    iv.FRAME_POSITION = 0.0
    try:
        c = vae.decode_image(z)
    finally:
        iv.FRAME_POSITION = saved
    check(abs(FRAME_POSITION - (2 * (0.5 / 7) - 1)) < 1e-12 and not bool(mx.allclose(a, c, atol=1e-6).item()),
          "fixed rotary time 2*(0.5/7)-1 is used (not the one-frame grid's 0)")


def write_tiny_vae(d: str, head_dim: int, rope_ratio: float = 0.5) -> ImageVAE:
    """A random tiny decoder written as a diffusers ``vae/`` directory; returns the model it came from."""
    cfg = VideoVAEConfig(latent_channels=4, block_out_channels=(8,), layers_per_block=1,
                         spatial_downsample_factors=(2, 2), temporal_downsample_factors=(1, 1), norm_num_groups=1,
                         decoder_num_layers=2, decoder_num_attention_heads=2, decoder_attention_head_dim=head_dim,
                         decoder_num_register_tokens=1, decoder_ffn_mult=2, decoder_rope_dim_ratio=rope_ratio,
                         latents_mean=(0.0,) * 4, latents_std=(1.0,) * 4)
    vae = ImageVAE(cfg)
    mx.random.seed(5)
    vae.decoder.update({"register_tokens": mx.random.normal(vae.decoder.register_tokens.shape)})
    for blk in vae.decoder.transformer_blocks:
        blk.scale1 = mx.random.normal(blk.scale1.shape)
        blk.scale2 = mx.random.normal(blk.scale2.shape)
    mx.eval(vae.parameters())
    dec, heads = vae.decoder, cfg.decoder_num_attention_heads
    out = {"decoder.proj_in.weight": dec.x_embedder.weight, "decoder.proj_in.bias": dec.x_embedder.bias,
           "decoder.register_tokens": dec.register_tokens, "decoder.norm_out.weight": dec.norm_out.weight,
           "decoder.norm_out.bias": dec.norm_out.bias, "decoder.proj_out.weight": dec.proj_out.weight,
           "decoder.proj_out.bias": dec.proj_out.bias,
           "post_quant_conv.weight": vae.post_quant_conv.weight.transpose(0, 4, 1, 2, 3),
           "post_quant_conv.bias": vae.post_quant_conv.bias}
    for i, blk in enumerate(dec.transformer_blocks):
        pre = f"decoder.transformer_blocks.{i}."
        for kind in ("weight", "bias"):
            t = getattr(blk.attn.to_qkv, kind)
            qkv = t.reshape(heads, 3, head_dim, *t.shape[1:])
            for j, n in enumerate("qkv"):
                out[f"{pre}attn.to_{n}.{kind}"] = qkv[:, j].reshape(heads * head_dim, *qkv.shape[3:])
            out[f"{pre}attn.to_out.0.{kind}"] = getattr(blk.attn.to_out, kind)
            gate, up = mx.split(getattr(blk.ff.w1, kind), 2, axis=0)
            out[f"{pre}ff.net.0.proj.{kind}"] = mx.concatenate([up, gate], axis=0)
            out[f"{pre}ff.net.2.{kind}"] = getattr(blk.ff.w2, kind)
        for n in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            out[pre + n] = blk[n.split(".")[0]].weight if "." in n else getattr(blk, n)
    raw = {"latent_channels": 4, "block_out_channels": [8], "layers_per_block": 1,
           "spatial_downsample_factors": [2, 2], "temporal_downsample_factors": [2, 2],
           "decoder_num_layers": 2, "decoder_num_attention_heads": 2, "decoder_attention_head_dim": head_dim,
           "decoder_num_register_tokens": 1, "decoder_ffn_mult": 2, "decoder_rope_dim_ratio": rope_ratio,
           "norm_num_groups": 1, "latents_mean": [0.0] * 4, "latents_std": [1.0] * 4}
    Path(d, "config.json").write_text(json.dumps(raw))
    mx.save_safetensors(str(Path(d, "vae.safetensors")), out)
    return vae


def test_decoder_w8a8_cache():
    """--image-vae-cache: a miss converts and writes the entry, a hit loads it; all three decodes are identical."""
    from minimax_h3_mlx.image_vae import image_vae_cache_path, load_image_vae_w8a8_cached

    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as cache:
        write_tiny_vae(d, head_dim=32, rope_ratio=0.75)  # W8A8: K % 32 == 0, N % 64 == 0; rope dim % 6 == 0
        z = mx.random.normal((1, 4, 1, 3, 5)).astype(mx.bfloat16)
        fresh = load_image_vae(d)
        fresh.set_decoder_w8a8("fused", drop_float=True)
        a = fresh.decode_image(z)
        entry = image_vae_cache_path(d, cache, mx.bfloat16)
        check(not entry.exists(), "no cache entry before the first run")
        b = load_image_vae_w8a8_cached(d, cache).decode_image(z)
        check(entry.is_file(), "a miss writes the entry")
        hit = load_image_vae_w8a8_cached(d, cache)
        c = hit.decode_image(z)
        check(hit.decoder_w8a8 == "fused" and hit.decoder.transformer_blocks[0].ff.w1.weight.size == 0,
              "a hit restores the fused decoder without its float projections")
        check(bool(mx.array_equal(a, b).item()) and bool(mx.array_equal(a, c).item()),
              "decode from the cache is bit-identical to converting")
        entry.write_bytes(b"not a safetensors file")
        e = load_image_vae_w8a8_cached(d, cache).decode_image(z)
        check(bool(mx.array_equal(a, e).item()) and entry.stat().st_size > 100,
              "an unreadable entry is converted again and rewritten")
        Path(d, "vae.safetensors").touch()
        os.utime(Path(d, "vae.safetensors"), ns=(1, 1))
        check(image_vae_cache_path(d, cache, mx.bfloat16) != entry, "a changed VAE file gets a new key")
        load_image_vae_w8a8_cached(d, cache)
        check(sorted(p.name for p in Path(cache).glob("image-decoder-w8a8-*")) ==
              [image_vae_cache_path(d, cache, mx.bfloat16).name], "a new entry replaces the stale one")


def main() -> int:
    for fn in (test_layouts, test_sizes_and_prompt, test_connector, test_lora_conversion,
               test_decoder_load_and_time_coordinate, test_decoder_w8a8_cache):
        print(f"== {fn.__name__}")
        fn()
    print(f"\n{'FAILED ' + str(len(FAILS)) if FAILS else 'all ok'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
