"""The int8 GEMM tile changes no output bit (int32 accumulation is exact), so tile A/Bs compare speed only."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.w8a8 import convert_weight, int8_gemm, pick_tile, quant_rows_int8_hadamard  # noqa: E402


def main() -> int:
    k, n, m = 512, 384, 300
    mx.random.seed(1)
    codes, scale, hb = convert_weight((mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16))
    qa, sa = quant_rows_int8_hadamard((mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16), hb)
    ref = int8_gemm(qa, codes, sa, scale, **pick_tile(k, n))
    for tm, tn, nsg, swz in ((128, 64, 4, 2), (128, 32, 4, 1), (256, 128, 8, 4)):
        y = int8_gemm(qa, codes, sa, scale, tm=tm, tn=tn, nsg=nsg, swz=swz)
        assert mx.array_equal(y, ref).item(), (tm, tn, nsg, swz)
    print("ok   every tile gives the same output bits")
    print("\nall ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
