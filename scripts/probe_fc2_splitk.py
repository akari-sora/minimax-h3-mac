#!/usr/bin/env python3
"""Does split-K help the W8A8 fc2 GEMM (K = 14,336)? The one-pass kernel at the engine tile and at 128/64/4/2 vs
``int8_gemm_splitk`` (S = 2, 4; reduction included) at a few tiles, interleaved, with a bit-identity check.

    python scripts/probe_fc2_splitk.py [--rows 4133 15476] [--rounds 7]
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
from minimax_h3_mlx.w8a8 import int8_gemm, int8_gemm_splitk, pick_tile  # noqa: E402

TILES = [dict(tm=128, tn=64, nsg=4, swz=1), dict(tm=128, tn=64, nsg=4, swz=2), dict(tm=256, tn=32, nsg=4, swz=1)]


def timed(fn, calls: int = 3) -> float:
    t0 = time.perf_counter()
    for _ in range(calls):
        mx.eval(fn())
    return (time.perf_counter() - t0) * 1000 / calls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[4133, 15476])
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    c = DiTConfig()
    n, k = c.hidden_size, c.ffn_hidden_size
    mx.random.seed(0)
    b = mx.random.randint(-127, 127, (n, k)).astype(mx.int8)
    sb = mx.ones((n,), mx.float32)
    mx.eval(b, sb)
    for m in args.rows:
        a = mx.random.randint(-127, 127, (m, k)).astype(mx.int8)
        sa = mx.ones((m,), mx.float32)
        mx.eval(a)
        arms = {"S=1 engine": lambda: int8_gemm(a, b, sa, sb, **pick_tile(k, n)),
                "S=1 128/64/4/2": lambda: int8_gemm(a, b, sa, sb, tm=128, tn=64, nsg=4, swz=2)}
        for s in (2, 4):
            for t in TILES:
                label = f"S={s} {t['tm']}/{t['tn']}/{t['nsg']}/{t['swz']}"
                arms[label] = (lambda s=s, t=t: int8_gemm_splitk(a, b, sa, sb, splits=s, **t))
        ref = arms["S=1 engine"]()
        same = {label: bool(mx.array_equal(fn(), ref).item()) for label, fn in arms.items()}
        for fn in arms.values():
            mx.eval(fn())
        times = {label: [] for label in arms}
        for r in range(args.rounds):
            for label in (list(arms) if r % 2 == 0 else list(reversed(arms))):
                times[label].append(timed(arms[label]))
        ops = 2.0 * m * n * k
        print(f"rows {m}: fc2 GEMM ms (median of {args.rounds} interleaved rounds, split-K includes its reduction)")
        for label in arms:
            t = statistics.median(times[label])
            print(f"  {label:22s} {t:7.1f} ms  {ops / t / 1e9:5.1f} TOPS  identical={same[label]}", flush=True)
        del a
        mx.clear_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
