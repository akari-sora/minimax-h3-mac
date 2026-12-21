#!/usr/bin/env python3
"""SDPA alone at several heads-per-call settings (engine --sdpa-serial-heads N; 0 = all heads in one call), interleaved.

    python scripts/bench_sdpa_groups.py [--rows 4635 15476] [--groups 0 1 2 4 7 8 14] [--rounds 5]

Prints the median ms of one attention (one block) per setting and whether each output equals the one-head-per-call
output bit for bit (each head is computed on its own either way, so grouping is meant to change no bit).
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


def run(q, k, v, scale, g):
    if g == 0:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    return sdpa_serial_head_groups(q, k, v, scale=scale, heads_per_group=g)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[4635, 15476])
    ap.add_argument("--groups", type=int, nargs="+", default=[0, 1, 2, 4, 7, 8, 14])
    ap.add_argument("--heads", type=int, default=56)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    scale = args.head_dim ** -0.5
    for rows in args.rows:
        mx.random.seed(rows)
        q, k, v = (mx.random.normal((1, args.heads, rows, args.head_dim)).astype(mx.bfloat16) for _ in range(3))
        mx.eval(q, k, v)
        ref = run(q, k, v, scale, 1)
        mx.eval(ref)
        same = {}
        for g in args.groups:
            out = run(q, k, v, scale, g)
            same[g] = bool(mx.array_equal(out, ref).item())
        times = {g: [] for g in args.groups}
        for r in range(args.rounds):
            for g in (args.groups if r % 2 == 0 else list(reversed(args.groups))):
                t0 = time.perf_counter()
                mx.eval(run(q, k, v, scale, g))
                times[g].append((time.perf_counter() - t0) * 1000)
        print(f"rows {rows}: ms per attention (median of {args.rounds} interleaved rounds)")
        for g in args.groups:
            print(f"  heads per call {g if g else 'all':>4}: {statistics.median(times[g]):8.1f} ms  same as 1/call: {same[g]}",
                  flush=True)
        del q, k, v, ref
        mx.clear_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
