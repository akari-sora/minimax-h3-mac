#!/usr/bin/env python3
"""One DiT block's four projections (qkv, out, fc1, fc2) at a given row count, three ways:

* ``bf16``  - plain ``x @ W.T`` with bfloat16 weights (what a resident BF16 route would run);
* ``w8a8``  - this engine's W8A8 path: rotate+quantize the activations to int8, int8 GEMM on the matrix units;
* ``q8``    - MLX ``quantized_matmul``, 8-bit affine weights, group 64 (the INT8 checkpoint's format);
* ``q4``    - the same at 4 bits (a 4-bit streamed/resident store's format).

    python scripts/bench_block_gemm.py [--rows 1061 4133 7300] [--repeat 5]

Weights are random (speed only). Prints the median milliseconds for the four projections of one block,
and that figure times the number of blocks (50 + 2 refiners), i.e. the projection time of one DiT step.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.config import DiTConfig  # noqa: E402
from minimax_h3_mlx.w8a8 import (  # noqa: E402
    convert_weight,
    int8_gemm,
    pick_tile,
    quant_rows_int8_hadamard,
)


def median_ms(fn, repeat: int) -> float:
    mx.eval(fn())
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        mx.eval(fn())
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[1061, 4133, 7300])
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    c = DiTConfig()
    shapes = {"qkv": (3 * c.inner_dim, c.hidden_size), "out": (c.hidden_size, c.inner_dim),
              "fc1": (2 * c.ffn_hidden_size, c.hidden_size), "fc2": (c.hidden_size, c.ffn_hidden_size)}
    mx.random.seed(0)
    weights = {}
    for name, (n, k) in shapes.items():
        w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
        codes, scale, hb = convert_weight(w)
        wq, sq, bq = mx.quantize(w, group_size=64, bits=8)
        w4, s4, b4 = mx.quantize(w, group_size=64, bits=4)
        mx.eval(w, codes, scale, wq, sq, bq, w4, s4, b4)
        weights[name] = (w, codes, scale, hb, wq, sq, bq, w4, s4, b4)
    blocks = c.num_layers + c.token_refiner_num_layers
    print(f"{'rows':>6} {'bf16 ms':>8} {'w8a8 ms':>8} {'q8 ms':>8} {'q4 ms':>8}   per step (x{blocks}): bf16 / w8a8 / q8 / q4 s")
    for rows in args.rows:
        xs = {name: (mx.random.normal((rows, k)) * 0.5).astype(mx.bfloat16) for name, (n, k) in shapes.items()}
        mx.eval(*xs.values())

        def bf16():
            return [xs[n] @ weights[n][0].T for n in shapes]

        def w8a8():
            out = []
            for n, (w, codes, scale, hb, *_rest) in weights.items():
                q, sx = quant_rows_int8_hadamard(xs[n], hb)
                out.append(int8_gemm(q, codes, sx, scale, **pick_tile(codes.shape[1], codes.shape[0])))
            return out

        def q8():
            return [mx.quantized_matmul(xs[n], weights[n][4], weights[n][5], weights[n][6], transpose=True,
                                        group_size=64, bits=8) for n in shapes]

        def q4():
            return [mx.quantized_matmul(xs[n], weights[n][7], weights[n][8], weights[n][9], transpose=True,
                                        group_size=64, bits=4) for n in shapes]

        t = [median_ms(f, args.repeat) for f in (bf16, w8a8, q8, q4)]
        print(f"{rows:>6} {t[0]:>8.1f} {t[1]:>8.1f} {t[2]:>8.1f} {t[3]:>8.1f}   " +
              " / ".join(f"{v * blocks / 1000:.2f}" for v in t), flush=True)
        del xs
        mx.clear_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
