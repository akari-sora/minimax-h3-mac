#!/usr/bin/env python3
"""SDPA alone, one call over all heads vs one head per call (--sdpa-serial-heads 0 vs 1), per packed row count.

    python scripts/bench_sdpa_heads.py [--rows 1061 4133 7300 ...] [--heads 56] [--head-dim 128] [--repeat 5]

Prints the median milliseconds of one attention (one block) per setting and the ratio; the outputs are
compared too (the split is meant to be bit-identical).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.dit import sdpa_serial_head_groups  # noqa: E402


def timed(fn, repeat: int) -> tuple[float, mx.array]:
    out = fn()
    mx.eval(out)  # warm-up (kernel compile)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[1061, 4133, 7300, 9300, 14300])
    ap.add_argument("--heads", type=int, default=56)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    scale = args.head_dim ** -0.5
    print(f"{'rows':>7} {'one call ms':>12} {'1 head/call ms':>15} {'ratio':>6}  same")
    for rows in args.rows:
        mx.random.seed(rows)
        q, k, v = (mx.random.normal((1, args.heads, rows, args.head_dim)).astype(mx.bfloat16) for _ in range(3))
        mx.eval(q, k, v)
        one, a = timed(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale), args.repeat)
        ser, b = timed(lambda: sdpa_serial_head_groups(q, k, v, scale=scale, heads_per_group=1), args.repeat)
        same = bool(mx.array_equal(a, b).item())
        print(f"{rows:>7} {one:>12.1f} {ser:>15.1f} {ser / one:>6.2f}  {same}", flush=True)
        del q, k, v, a, b
        mx.clear_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
