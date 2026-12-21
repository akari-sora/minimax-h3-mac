"""--w8a8-fc2-split-k: split-K int8 GEMM gives the same bits as one pass; attach_block sets it on fc2 only."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx import w8a8  # noqa: E402
from minimax_h3_mlx.w8a8 import W8A8Projection, attach_block, convert_weight, set_w8a8_fc2_split_k  # noqa: E402


def main() -> int:
    mx.random.seed(2)
    n, k, m = 320, 1024, 333
    codes, scale, hb = convert_weight((mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16))
    proj = W8A8Projection(codes, scale, hb)
    x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
    fused = (mx.random.normal((m, 2 * k)) * 0.5).astype(mx.bfloat16)
    ref_x, ref_f = proj(x), proj.swiglu(fused)
    for s in (2, 4):
        proj.split_k = s
        assert mx.array_equal(proj(x), ref_x).item(), s
        assert mx.array_equal(proj.swiglu(fused), ref_f).item(), s
    saved = w8a8._SPLIT_K_MAX_BYTES
    w8a8._SPLIT_K_MAX_BYTES = 1  # over the cap: the one-pass kernel, same bits
    try:
        assert mx.array_equal(proj(x), ref_x).item()
    finally:
        w8a8._SPLIT_K_MAX_BYTES = saved
    print("ok   split-K 2 and 4 and the over-cap fallback give the one-pass bits (plain and SwiGLU input)")
    block = SimpleNamespace(attn=SimpleNamespace(), mlp=SimpleNamespace())
    projs = {path: W8A8Projection(codes, scale, hb) for path in w8a8.LAYERS}
    set_w8a8_fc2_split_k(2)
    try:
        attach_block(block, projs)
        assert block.mlp.w8a8_fc2.split_k == 2
        assert all(projs[p].split_k == 0 for p in w8a8.LAYERS if p != "mlp.fc2")
    finally:
        set_w8a8_fc2_split_k(0)
    for bad in (3, 8, -1):
        try:
            set_w8a8_fc2_split_k(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("ok   attach_block sets the split on fc2 only; other split counts are refused")
    print("\nall ok")
    return 0


def test_split_k_same_bits_and_fc2_only():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
