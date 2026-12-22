#!/usr/bin/env python3
"""Device probe for --base-fused-kernels: one DiT block at the released widths (hidden 5376, 56 heads of 128, FFN
14336) and at a clip's real row count, without a LoRA, each fused kernel off and on.

Every arm's output is compared bit for bit with the unfused block first, and the calls of the fused kernels are
checked; then the arms are timed in interleaved rounds after one warm-up each. The block runs the way the fast
settings run it: W8A8 projections, tile 128/64/4/2, fc2 split in 2, AdaLN fused into the quantization, a 6,144 MB buffer
cache. The weights are random, so no model files are needed; the times do not depend on their values.

One line per arm: median milliseconds per block, the difference from the unfused block, and that difference times 50
blocks in seconds per denoising step.

Rows of a 5 s clip: 15476 at 864x480, 19435 at 1024x512, 4635 at 448x256. Peak memory at 15476 rows is a few GB. Run it
with no other GPU job on the Mac.

Exit status 0 only if every arm gave the same bits and ran the kernels it names.

usage: scripts/base_fused_probe.py [--rows 15476,19435] [--rounds 7] [--sdpa-serial-heads 1] [--no-w8a8]
       [--cache-mb 6144] [--memory-limit-gb 16] [--json FILE]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from minimax_h3_mlx import base_fused, dit, w8a8  # noqa: E402
from minimax_h3_mlx.config import DiTConfig  # noqa: E402

HIDDEN, HEADS, HEAD_DIM, FFN, BLOCKS = 5376, 56, 128, 14336, 50
BF16 = mx.bfloat16

# arm -> (kernels, the calls one block must make)
W8A8_ARMS = {
    "off": ((), {}),
    "qkv": (("qkv",), {"qkv": 1}),
    "swiglu": (("swiglu",), {"swiglu": 1}),
    "residual": (("residual",), {"residual": 2}),
    "w8a8-residual": (("w8a8-residual",), {"w8a8-residual": 2}),
    "w8a8-residual+swiglu-quant": (("w8a8-residual", "w8a8-swiglu-quant"),
                                   {"w8a8-residual": 2, "w8a8-swiglu-quant": 1}),
    "all": (base_fused.KERNELS, {"qkv": 1, "w8a8-residual": 2, "w8a8-swiglu-quant": 1}),
}
FLOAT_ARMS = {name: W8A8_ARMS[name] for name in ("off", "qkv", "swiglu", "residual")}
FLOAT_ARMS["all"] = (("qkv", "swiglu", "residual"), {"qkv": 1, "swiglu": 1, "residual": 2})


def same_bits(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and bool(mx.array_equal(mx.view(a, mx.uint16), mx.view(b, mx.uint16)).item())


def normal(shape, scale: float = 1.0) -> mx.array:
    x = (mx.random.normal(shape) * scale).astype(BF16)
    mx.eval(x)
    return x


def make_block(use_w8a8: bool) -> dit.TransformerBlock:
    cfg = DiTConfig(hidden_size=HIDDEN, num_layers=1, token_refiner_num_layers=1, num_attention_heads=HEADS,
                    attention_head_dim=HEAD_DIM, ffn_hidden_size=FFN, time_embed_hidden_size=64, time_embed_dim=64,
                    adaln_out_features=6 * 3 * HIDDEN, final_adaln_out_features=2 * HIDDEN)
    block = dit.TransformerBlock(cfg)
    block.set_dtype(BF16)
    inner = HEADS * HEAD_DIM
    shapes = {"attn.qkv_proj": (3 * inner, HIDDEN), "attn.out_proj": (HIDDEN, inner), "mlp.fc1": (2 * FFN, HIDDEN),
              "mlp.fc2": (HIDDEN, FFN)}
    made = {}
    for path, (n, k) in shapes.items():
        owner, name = path.split(".")
        layer = getattr(getattr(block, owner), name)
        if use_w8a8:  # the float weight is never read
            codes = mx.random.randint(-127, 128, (n, k)).astype(mx.int8)
            scale = mx.random.uniform(1e-4, 3e-4, (n,))
            mx.eval(codes, scale)
            made[path] = w8a8.W8A8Projection(codes, scale, w8a8.hadamard_block(k))
            layer.weight = mx.zeros((1, 1), dtype=BF16)
        else:
            layer.weight = normal((n, k), k ** -0.5)
    mx.eval(block.parameters())
    if use_w8a8:
        w8a8.attach_block(block, made)
    return block


def probe(rows: int, args, arms) -> dict:
    mx.random.seed(20)
    block = make_block(not args.no_w8a8)
    angles = mx.random.uniform(0, 6.28, (rows, 96))
    inputs = (normal((1, rows, HIDDEN)), tuple(normal((6, HIDDEN), 0.3) for _ in range(6)),
              mx.random.randint(0, 6, (rows,)).astype(mx.int32), (mx.cos(angles), mx.sin(angles)))
    mx.eval(inputs)

    def run() -> tuple[mx.array, float]:
        started = time.perf_counter()
        out = block(*inputs, None, None)
        mx.eval(out)
        return out, 1000 * (time.perf_counter() - started)

    base_fused.set_base_fused_kernels(())
    ref, _ = run()
    ok = {}
    for name, (kernels, calls) in arms.items():
        base_fused.set_base_fused_kernels(kernels)
        out, _ = run()
        ran = dict(base_fused.CALLS) == calls and not base_fused.FALLBACKS
        ok[name] = ("same bits" if same_bits(out, ref) else "BITS DIFFER") if ran else "WRONG KERNELS"
        del out
    del ref
    times = {name: [] for name in arms}
    order = list(arms)
    for r in range(args.rounds):
        for name in order[r % len(order):] + order[:r % len(order)]:
            base_fused.set_base_fused_kernels(arms[name][0])
            times[name].append(run()[1])
    off = statistics.median(times["off"])
    print(f"\n{rows} rows, median of {args.rounds} rounds, peak {mx.get_peak_memory() / 1e9:.1f} GB")
    print(f"{'arm':<28}{'check':>14}{'ms/block':>10}{'min-max':>16}{'vs off':>9}{'s/step':>8}")
    result = {}
    for name in arms:
        mid = statistics.median(times[name])
        print(f"{name:<28}{ok[name]:>14}{mid:>10.1f}"
              f"{f'{min(times[name]):.1f}-{max(times[name]):.1f}':>16}{mid - off:>+9.1f}{(mid - off) * BLOCKS / 1000:>+8.2f}")
        result[name] = {"check": ok[name], "ms": [round(t, 2) for t in times[name]]}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default="15476,19435", help="comma-separated row counts (default 15476,19435)")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--sdpa-serial-heads", type=int, default=1, help="as the CLI's switch (default 1); 0 = one SDPA "
                    "call over all heads, the preset's choice on the M5 Ultra")
    ap.add_argument("--no-w8a8", action="store_true", help="float projections (random bf16 weights, about 3 GB more)")
    ap.add_argument("--cache-mb", type=float, default=6144, help="MLX buffer cache, as --dit-cache-mb")
    ap.add_argument("--memory-limit-gb", type=float, default=16.0)
    ap.add_argument("--json", default=None, help="also write every time to this file")
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("the fused kernels need the GPU")
    if args.rounds < 1:
        ap.error("--rounds must be >= 1")
    mx.set_memory_limit(int(args.memory_limit_gb * 1e9))
    mx.set_cache_limit(int(args.cache_mb * 1e6))
    dit.set_sdpa_serial_heads(args.sdpa_serial_heads)
    dit.set_lora_fused_kernels(adaln=True, sdpa_out_concat=True)
    if not args.no_w8a8:
        w8a8.set_w8a8_tile("128/64/4/2")
        w8a8.set_w8a8_fc2_split_k(2)
        w8a8.set_w8a8_fused_adaln_quant(True)
    arms = FLOAT_ARMS if args.no_w8a8 else W8A8_ARMS
    results = {}
    for rows in (int(part) for part in args.rows.split(",")):
        mx.clear_cache()
        mx.reset_peak_memory()
        results[rows] = probe(rows, args, arms)
    if args.json:
        Path(args.json).write_text(json.dumps({"mlx": mx.__version__, "chip": mx.device_info().get("device_name"),
                                               "settings": vars(args), "rows": results}, indent=1))
    good = all(arm["check"] == "same bits" for by_arm in results.values() for arm in by_arm.values())
    print("\nevery arm: same bits, expected kernels ran" if good else "\nFAILED: see the check column")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
