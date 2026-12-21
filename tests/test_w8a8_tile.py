"""--w8a8-tile: the tile override is used for every shape it divides, and changes no output bit."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.w8a8 import convert_weight, int8_gemm, pick_tile, quant_rows_int8_hadamard, set_w8a8_tile  # noqa: E402


def main() -> int:
    k, n, m = 512, 384, 300
    default = pick_tile(k, n)
    set_w8a8_tile("128/64/4/2")
    try:
        assert pick_tile(k, n) == dict(tm=128, tn=64, nsg=4, swz=2), pick_tile(k, n)
        set_w8a8_tile("256/128/8/1")
        assert pick_tile(k, 96)["tn"] != 128, "a tile whose tn does not divide N must fall back to the default"
        set_w8a8_tile("128/64/4/2")
        mx.random.seed(1)
        codes, scale, hb = convert_weight((mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16))
        qa, sa = quant_rows_int8_hadamard((mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16), hb)
        ref = int8_gemm(qa, codes, sa, scale, **default)
        for tile in ("128/64/4/2", "128/32/4/1", "256/128/8/4"):
            set_w8a8_tile(tile)
            assert mx.array_equal(int8_gemm(qa, codes, sa, scale, **pick_tile(k, n)), ref).item(), tile
        for bad in ("128/64/4", "64/64/4/2", "a/b/c/d"):
            try:
                set_w8a8_tile(bad)
            except ValueError:
                continue
            raise AssertionError(f"{bad!r} was accepted")
    finally:
        set_w8a8_tile(None)
    assert pick_tile(k, n) == default
    print("ok   --w8a8-tile overrides the tile, falls back when tn does not divide N, same output bits")
    print("\nall ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
