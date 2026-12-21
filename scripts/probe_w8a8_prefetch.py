#!/usr/bin/env python3
"""Does the --w8a8-prefetch read of block i+1 overlap block i's GPU work? Probe on the real W8A8 store.

    python scripts/probe_w8a8_prefetch.py --store ~/h3/models/P-Image-OSS-W8A8 [--rows 1061] [--memory-limit-gb 16]

For a run of blocks it issues the next block's read the way the streamed provider does, then times a fixed GPU
workload of about one block's projections (block 0's qkv/out/fc1/fc2 at ``--rows``) and the wait for the read:

* ``none``    no read at all: the GPU workload alone;
* ``engine``  ``W8A8Store.load(i, stream=mx.cpu)`` + ``async_eval`` of the projections' codes and scales (the engine);
* ``raw``     the same file read on the CPU stream, ``async_eval`` of the loaded arrays only (no derived arrays);
* ``serial``  no prefetch: the block is read on the default stream before the workload (the path without it).

Each variant reads its own blocks, so no variant finds another's blocks in the page cache.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx.w8a8 import W8A8Store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", required=True)
    ap.add_argument("--rows", type=int, default=1061)
    ap.add_argument("--blocks", type=int, default=11, help="blocks per variant")
    ap.add_argument("--memory-limit-gb", type=float, default=16.0)
    ap.add_argument("--cache-mb", type=float, default=6144.0)
    ap.add_argument("--no-wired", action="store_true", help="do not set the wired limit (the engine sets it)")
    args = ap.parse_args()
    limit = int(args.memory_limit_gb * 1e9)
    mx.set_memory_limit(limit)
    if not args.no_wired:
        mx.set_wired_limit(limit)
    mx.set_cache_limit(int(args.cache_mb * 1e6))
    store = W8A8Store(args.store)
    work = store.load(0)
    mx.eval([a for p in work.values() for a in (p.codes, p.scale)])
    xs = {k: (mx.random.normal((args.rows, int(p.codes.shape[1]))) * 0.5).astype(mx.bfloat16) for k, p in work.items()}
    mx.eval(list(xs.values()))

    def workload():
        return [p(xs[k]) for k, p in work.items()]

    mx.eval(workload())
    start = 1
    print(f"rows {args.rows}, memory limit {args.memory_limit_gb} GB, wired limit {'off' if args.no_wired else 'on'}, "
          f"cache {args.cache_mb:.0f} MB; ms per block (median over {args.blocks} blocks)")
    for variant in ("none", "engine", "raw", "serial"):
        gpu, wait, total = [], [], []
        for i in range(start, start + args.blocks):
            t0 = time.perf_counter()
            ahead = None
            if variant == "engine":
                ahead = store.load(i, stream=mx.cpu)
                mx.async_eval([a for p in ahead.values() for a in (p.codes, p.scale)])
                ahead = [a for p in ahead.values() for a in (p.codes, p.scale)]
            elif variant == "raw":
                arrays = mx.load(str(store.root / store.blocks[i]["file"]), stream=mx.cpu)
                ahead = list(arrays.values())
                mx.async_eval(ahead)
            elif variant == "serial":
                blk = store.load(i)
                mx.eval([a for p in blk.values() for a in (p.codes, p.scale)])
            t1 = time.perf_counter()
            mx.eval(workload())
            t2 = time.perf_counter()
            if ahead is not None:
                mx.eval(ahead)
            t3 = time.perf_counter()
            gpu.append((t2 - t1) * 1000)
            wait.append((t3 - t2) * 1000)
            total.append((t3 - t0) * 1000)
            del ahead
        start += args.blocks
        print(f"{variant:>7}: workload {statistics.median(gpu):7.1f}  read wait after it {statistics.median(wait):6.1f}  "
              f"block total {statistics.median(total):7.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
