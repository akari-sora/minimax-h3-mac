"""Exact switches for the video fast path: --sdpa-serial-heads-min-rows, --video-vae-no-block-eval and the
--w8a8-fused-* kernels change execution only, never the output bits. Each kernel against the ops it replaces;
tests/test_fast_exact_block.py runs them inside a whole DiT block.

Run: python tests/test_fast_exact_switches.py, or pytest."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from minimax_h3_mlx import dit, video_vae  # noqa: E402
from minimax_h3_mlx.dit import sdpa_serial_head_groups  # noqa: E402
from test_video_vae_eval_boundaries import config  # noqa: E402


def main() -> int:
    mx.random.seed(1)
    q, k, v = (mx.random.normal((1, 8, 300, 64)).astype(mx.bfloat16) for _ in range(3))
    one = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    for g in (1, 2, 4):
        assert mx.array_equal(sdpa_serial_head_groups(q, k, v, scale=0.125, heads_per_group=g), one).item(), g
    assert mx.array_equal(sdpa_serial_head_groups(q, k, v, scale=0.125, heads_per_group=1, concat_bshd=True),
                          one.transpose(0, 2, 1, 3).reshape(1, 300, 8 * 64)).item()
    dit.set_sdpa_serial_min_rows(8000)
    try:
        assert dit._sdpa_serial_min_rows == 8000
    finally:
        dit.set_sdpa_serial_min_rows(0)
    try:
        dit.set_sdpa_serial_min_rows(-1)
        raise AssertionError("negative rows accepted")
    except ValueError:
        pass
    print("ok   one SDPA call and every head grouping give the same bits; the row threshold is settable")

    model = video_vae.VideoVAE(config())
    mx.eval(model.parameters())
    model.tile_sample_min_height = model.tile_sample_min_width = 8
    model.tile_sample_min_overlap_height = model.tile_sample_min_overlap_width = 4
    latents = mx.random.normal((1, 4, 9, 8, 8))
    mx.eval(latents)
    ref = model.decode(latents)
    mx.eval(ref)
    video_vae.set_decoder_block_eval(False)
    try:
        out = model.decode(latents)
        mx.eval(out)
    finally:
        video_vae.set_decoder_block_eval(True)
    assert out.shape == ref.shape and mx.array_equal(out, ref).item()
    print("ok   the ViT decoder without per-block evaluation decodes the same bits")

    from minimax_h3_mlx.lora_fused import lora_gated_residual
    from minimax_h3_mlx.w8a8 import W8A8Projection, convert_weight

    for seq, n, k, split in ((333, 384, 1024, 0), (517, 256, 2048, 2), (517, 256, 2048, 4)):
        codes, scale, hb = convert_weight((mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16))
        proj = W8A8Projection(codes, scale, hb)
        proj.split_k = split
        x = (mx.random.normal((1, seq, k)) * 0.5).astype(mx.bfloat16)
        base = mx.random.normal((1, seq, n)).astype(mx.bfloat16)
        delta = (mx.random.normal((1, seq, n)) * 0.1).astype(mx.bfloat16)
        gate = mx.random.normal((7, n)).astype(mx.bfloat16)
        idx = mx.random.randint(0, 7, (seq,)).astype(mx.int32)
        ref = lora_gated_residual(base, gate, idx, proj(x), delta)
        assert mx.array_equal(proj.gated_residual(x, base, gate, idx, delta), ref).item(), (seq, n, k, split)
    print("ok   --w8a8-fused-residual: GEMM + gated residual in one epilogue = projection then lora_gated_residual")

    from minimax_h3_mlx.lora_fused import lora_swiglu
    from minimax_h3_mlx.w8a8 import hadamard_block, quant_lora_swiglu_rows_int8_hadamard, quant_rows_int8_hadamard

    for m, f, order in ((300, 1024, True), (77, 14336, True), (129, 2048, False)):
        fused = (mx.random.normal((m, 2 * f)) * 2).astype(mx.bfloat16)
        delta = (mx.random.normal((m, 2 * f)) * 0.3).astype(mx.bfloat16)
        hb = hadamard_block(f)
        h_ref = lora_swiglu(fused, delta, f, diffusers_order=order)
        q_ref, s_ref = quant_rows_int8_hadamard(h_ref, hb)
        q, sc, h = quant_lora_swiglu_rows_int8_hadamard(fused, delta, hb, diffusers_order=order)
        assert mx.array_equal(h, h_ref).item() and mx.array_equal(q, q_ref).item() and mx.array_equal(sc, s_ref).item()
    print("ok   --w8a8-fused-swiglu-quant: LoRA SwiGLU + quantization in one kernel = lora_swiglu then the quantization")

    from minimax_h3_mlx.lora_fused import adaln_affine
    from minimax_h3_mlx.w8a8 import quant_adaln_rows_int8_hadamard

    for seq, k in ((333, 1024), (517, 5376)):
        normed = mx.random.normal((1, seq, k)).astype(mx.bfloat16)
        scale = (mx.random.normal((6, k)) * 0.2).astype(mx.bfloat16)
        shift = (mx.random.normal((6, k)) * 0.2).astype(mx.bfloat16)
        idx = mx.random.randint(0, 6, (seq,)).astype(mx.int32)
        hb = hadamard_block(k)
        h_ref = adaln_affine(normed, scale, shift, idx)
        q_ref, s_ref = quant_rows_int8_hadamard(h_ref.reshape(-1, k), hb)
        q, sc, h = quant_adaln_rows_int8_hadamard(normed, scale, shift, idx, hb)
        assert mx.array_equal(h, h_ref).item() and mx.array_equal(q, q_ref).item() and mx.array_equal(sc, s_ref).item()
        codes, wscale, whb = convert_weight((mx.random.normal((256, k)) * 0.02).astype(mx.bfloat16))
        proj = W8A8Projection(codes, wscale, whb)
        ref = proj(h_ref)
        proj.prequant = (h, q, sc)
        assert mx.array_equal(proj(h), ref).item() and proj.prequant is None
        proj.prequant = (h_ref, q, sc)  # another array: not used, and dropped
        assert mx.array_equal(proj(h), ref).item() and proj.prequant is None
    print("ok   --w8a8-fused-adaln-quant: AdaLN + quantization in one kernel = adaln_affine then the quantization")
    print("\nall ok")
    return 0


def test_kernels_give_the_bits_of_the_ops_they_replace():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
