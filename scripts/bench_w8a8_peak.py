#!/usr/bin/env python3
"""Where the W8A8 projection time goes, and how close it is to the int8 peak of this GPU.

    python scripts/bench_w8a8_peak.py [--rows 4133] [--repeat 5]

For one DiT block's four projections at ``--rows`` tokens it measures, separately:

* the activation kernel (Hadamard rotation + per-token int8 quantization; the fused SwiGLU variant for fc2);
* the int8 GEMM alone (pre-quantized inputs) at the engine's tile choice (``pick_tile``) and at every other
  tile configuration that compiles, reporting the best;

then a large square int8 GEMM (the attainable peak of this kernel) and a large bf16 ``mx.matmul`` (for
attention, which runs in bf16). Prints TOPS for each, and the per-step totals (x 52 blocks).
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.config import DiTConfig  # noqa: E402
from minimax_h3_mlx.w8a8 import (  # noqa: E402
    convert_weight, int8_gemm, pick_tile, quant_rows_int8_hadamard, quant_swiglu_rows_int8_hadamard)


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
    ap.add_argument("--rows", type=int, default=4133)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--square", type=int, default=8192, help="side of the peak GEMMs")
    args = ap.parse_args()
    c, m = DiTConfig(), args.rows
    blocks = c.num_layers + c.token_refiner_num_layers
    shapes = {"qkv": (3 * c.inner_dim, c.hidden_size), "out": (c.hidden_size, c.inner_dim),
              "fc1": (2 * c.ffn_hidden_size, c.hidden_size), "fc2": (c.hidden_size, c.ffn_hidden_size)}
    tiles = [dict(tm=tm, tn=tn, nsg=nsg, swz=swz) for tm, tn, nsg, swz in
             itertools.product((128, 256), (32, 64, 128), (4, 8), (1, 2, 4))]
    mx.random.seed(0)
    total = {"act": 0.0, "gemm_engine": 0.0, "gemm_best": 0.0}
    print(f"rows {m}: per block (ms) and TOPS of the GEMM alone")
    print(f"{'proj':>5} {'act ms':>7} {'gemm ms':>8} {'TOPS':>6} {'best ms':>8} {'TOPS':>6}  best tile")
    for name, (n, k) in shapes.items():
        w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
        codes, scale, hb = convert_weight(w)
        if name == "fc2":
            fused = (mx.random.normal((m, 2 * k)) * 0.5).astype(mx.bfloat16)
            act = lambda: quant_swiglu_rows_int8_hadamard(fused, hb)  # noqa: E731
        else:
            x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
            act = lambda: quant_rows_int8_hadamard(x, hb)  # noqa: E731
        qa, sa = act()
        mx.eval(codes, scale, qa, sa)
        t_act = median_ms(act, args.repeat)
        ops = 2.0 * m * n * k
        base = pick_tile(k, n)
        t_eng = median_ms(lambda: int8_gemm(qa, codes, sa, scale, **base), args.repeat)
        best = (t_eng, base)
        for cfg in tiles:
            if n % cfg["tn"] or cfg == base:
                continue
            try:
                t = median_ms(lambda: int8_gemm(qa, codes, sa, scale, **cfg), max(3, args.repeat // 2))
            except Exception:  # a configuration the compiler or the matrix units reject
                continue
            if t < best[0]:
                best = (t, cfg)
        total["act"] += t_act
        total["gemm_engine"] += t_eng
        total["gemm_best"] += best[0]
        print(f"{name:>5} {t_act:>7.1f} {t_eng:>8.1f} {ops / t_eng / 1e9:>6.1f} {best[0]:>8.1f} "
              f"{ops / best[0] / 1e9:>6.1f}  {best[1]}", flush=True)
        del w, codes, scale, qa, sa
        mx.clear_cache()
    print(f"per step (x{blocks}): activation kernels {total['act'] * blocks / 1000:.2f} s, GEMM at engine tiles "
          f"{total['gemm_engine'] * blocks / 1000:.2f} s, GEMM at best tiles {total['gemm_best'] * blocks / 1000:.2f} s")

    s = args.square
    a = mx.random.randint(-127, 127, (s, s)).astype(mx.int8)
    b = mx.random.randint(-127, 127, (s, s)).astype(mx.int8)
    sa, sb = mx.ones((s,), mx.float32), mx.ones((s,), mx.float32)
    mx.eval(a, b, sa, sb)
    peak = None
    for cfg in tiles:
        try:
            t = median_ms(lambda: int8_gemm(a, b, sa, sb, **cfg), 3)
        except Exception:
            continue
        if peak is None or t < peak[0]:
            peak = (t, cfg)
    print(f"int8 GEMM {s}^3: {peak[0]:.1f} ms = {2.0 * s ** 3 / peak[0] / 1e9:.1f} TOPS ({peak[1]})")
    x, y = (mx.random.normal((s, s)).astype(mx.bfloat16) for _ in range(2))
    mx.eval(x, y)
    t_bf = median_ms(lambda: x @ y, 3)
    print(f"bf16 matmul {s}^3: {t_bf:.1f} ms = {2.0 * s ** 3 / t_bf / 1e9:.1f} TFLOPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
