#!/usr/bin/env python3
"""Interleaved A/B of W8A8 GEMM tile configurations for the four DiT projections.

    python scripts/ab_w8a8_tile.py [--rows 1061 4133 15476] [--rounds 7]

Every round times each candidate once (mean of ``--calls`` back-to-back calls), so clock ramps and
thermal drift land on all candidates alike; the result is the median over rounds. It also checks that
every candidate's output is bit-identical to the engine tile's (int8 products accumulate exactly in
int32, so the tile must not change the numbers).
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
from minimax_h3_mlx.w8a8 import convert_weight, int8_gemm, pick_tile, quant_rows_int8_hadamard  # noqa: E402

CANDIDATES = {
    "128/64/4/2": dict(tm=128, tn=64, nsg=4, swz=2),
    "128/64/4/1": dict(tm=128, tn=64, nsg=4, swz=1),
    "256/64/8/2": dict(tm=256, tn=64, nsg=8, swz=2),
    "256/32/4/1": dict(tm=256, tn=32, nsg=4, swz=1),
}


def timed(fn, calls: int) -> float:
    t0 = time.perf_counter()
    for _ in range(calls):
        mx.eval(fn())
    return (time.perf_counter() - t0) * 1000 / calls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[1061, 4133, 15476])
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--calls", type=int, default=3)
    args = ap.parse_args()
    c = DiTConfig()
    blocks = c.num_layers + c.token_refiner_num_layers
    shapes = {"qkv": (3 * c.inner_dim, c.hidden_size), "out": (c.hidden_size, c.inner_dim),
              "fc1": (2 * c.ffn_hidden_size, c.hidden_size), "fc2": (c.hidden_size, c.ffn_hidden_size)}
    mx.random.seed(0)
    weights = {}
    for name, (n, k) in shapes.items():
        codes, scale, hb = convert_weight((mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16))
        mx.eval(codes, scale)
        weights[name] = (codes, scale, hb)
    for m in args.rows:
        print(f"rows {m}: ms per call, median of {args.rounds} interleaved rounds (TOPS)")
        print(f"{'proj':>5} {'engine':>16} " + " ".join(f"{c:>16}" for c in CANDIDATES) + "  identical")
        per_step = {"engine": 0.0, **{c: 0.0 for c in CANDIDATES}}
        for name, (n, k) in shapes.items():
            codes, scale, hb = weights[name]
            x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
            qa, sa = quant_rows_int8_hadamard(x, hb)
            mx.eval(qa, sa)
            cfgs = {"engine": pick_tile(k, n), **{c: t for c, t in CANDIDATES.items() if n % t["tn"] == 0}}
            ref = int8_gemm(qa, codes, sa, scale, **cfgs["engine"])
            same = []
            for label, cfg in cfgs.items():  # warm up (kernel compile) and check bit-identity
                y = int8_gemm(qa, codes, sa, scale, **cfg)
                same.append(bool(mx.array_equal(y, ref).item()))
            times = {label: [] for label in cfgs}
            for r in range(args.rounds):
                order = list(cfgs) if r % 2 == 0 else list(reversed(cfgs))
                for label in order:
                    cfg = cfgs[label]
                    times[label].append(timed(lambda: int8_gemm(qa, codes, sa, scale, **cfg), args.calls))
            ops = 2.0 * m * n * k
            cells = []
            for label in ["engine", *CANDIDATES]:
                if label not in times:
                    cells.append(f"{'-':>16}")
                    continue
                t = statistics.median(times[label])
                per_step[label] += t
                cells.append(f"{t:>8.1f} ({ops / t / 1e9:>5.1f})")
            print(f"{name:>5} " + " ".join(cells) + f"  {all(same)}", flush=True)
            del x, qa, sa, ref
            mx.clear_cache()
        print("per step (x%d) s: " % blocks + ", ".join(f"{k} {v * blocks / 1000:.2f}" for k, v in per_step.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
