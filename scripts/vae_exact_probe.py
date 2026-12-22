#!/usr/bin/env python3
"""Device probe for the exact video VAE switches (--video-vae-gemm-tile, --video-vae-one-pass-kernels,
--video-vae-gpu-post, and the existing --video-vae-batch-tiles), on the released weights.

Runs the decode the way ``MiniMaxH3Pipeline._decode_video`` does under ``--preset fast-24gb``: bfloat16 decoder
only, ``--video-vae-w8a8 fused`` with ``--w8a8-tile 128/64/4/2``, fast Q/K norm, rotary cache, overlap 32, tight
tiles, buffer cache 256 MB over an MLX cache limit of 0, no per-block evaluation, uint8 post included.

1. ``sweep``: every int8 GEMM tile for each fused projection at one tile's rows (and at ``--batch-rows``
   multiples), each checked bit for bit against the preset's tile, then timed in interleaved rounds. Prints the
   fastest ``--video-vae-gemm-tile`` spec for this chip, taken from the tiles whose bits matched.
2. ``decode``: whole-clip decodes, arms interleaved round by round after one warm-up decode each; the uint8
   frames of every run are compared byte for byte with one ``P`` decode made first (also when ``--arms`` leaves
   ``P`` out). Arms: ``P``, ``tile`` (the sweep's spec or ``--tile``), ``onepass``, ``gpupost``, ``all`` (the three
   together), ``bt2`` / ``bt4`` (batch tiles).

Run it with no other GPU job on the Mac: another job skews the timings, and the default run is long (hundreds of
GEMM timings and dozens of whole-clip decodes) and holds several GB, which slows that job down too.
``--memory-limit-gb`` caps what MLX may allocate.

Exit status 0 only if every compared output was identical.

usage: scripts/vae_exact_probe.py --video-vae MODELS/MiniMax-H3/FL2VA/video_vae [--latent L.npy] [--parts sweep,decode]
       [--rounds 3] [--arms P,tile,onepass,gpupost,all,bt2,bt4] [--tile SPEC] [--batch-rows 2,4]
       [--memory-limit-gb 16]
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from minimax_h3_mlx import vae_w8a8 as vw  # noqa: E402
from minimax_h3_mlx import w8a8 as w8  # noqa: E402
from minimax_h3_mlx.load import load_video_vae  # noqa: E402
from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD  # noqa: E402
from minimax_h3_mlx.video_vae import (  # noqa: E402
    decode_buffer_cache,
    decoder_rope_cache,
    frames_to_uint8_host,
    set_decoder_block_eval,
)

P_TILE = dict(tm=128, tn=64, nsg=4, swz=2)
ARMS = ("P", "tile", "onepass", "gpupost", "all", "bt2", "bt4")


def numpy_post(decoded: mx.array) -> np.ndarray:
    """``MiniMaxH3Pipeline._decode_video``'s post-processing, verbatim."""
    frames = np.array(decoded.astype(mx.float32))
    pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    frames = frames * pixel_std + pixel_mean
    frames = np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0)
    return (frames * 255.0 + 0.5).astype(np.uint8)


def timed(fn, n=10, warm=2) -> float:
    for _ in range(warm):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def tile_inputs(vae, z, block_index: int):
    """Real activations at ``block_index`` for the first decode tile (7 latent frames x 16 x 15 latents)."""
    dec = vae.decoder
    zc = z.transpose(0, 2, 3, 4, 1)[:, 0:7, 0:16, 0:15, :]
    t_in = vae.post_quant_conv(zc)
    b, d, h, w, c = t_in.shape
    tok = dec.x_embedder(t_in.reshape(b, d * h * w, c))
    reg = mx.broadcast_to(dec.register_tokens, (b, dec.num_register_tokens, tok.shape[-1])).astype(tok.dtype)
    x = mx.concatenate([tok, reg, mx.zeros((b, 1, tok.shape[-1]), tok.dtype)], axis=1)
    grids = [2.0 * ((mx.arange(s, dtype=mx.float32) + 0.5) / s) - 1.0 for s in (d, h, w)]
    pos = mx.stack([mx.broadcast_to(grids[0].reshape(d, 1, 1), (d, h, w)),
                    mx.broadcast_to(grids[1].reshape(1, h, 1), (d, h, w)),
                    mx.broadcast_to(grids[2].reshape(1, 1, w), (d, h, w))], axis=-1).reshape(1, d * h * w, 3)
    pos = mx.concatenate([pos, mx.zeros((1, dec.num_register_tokens + 1, 3))], axis=1)
    rot = dec.rope(pos)
    for blk in dec.transformer_blocks[:block_index]:
        x = blk(x, rot)
    f = dec.transformer_blocks[block_index].w8a8_fused
    bb, n = x.shape[0], x.shape[1]
    x2 = x.reshape(bb * n, -1)
    qa, sa = vw.qrot_norm(x2, f.qkv.hb, f.norm1_eps)
    qkv = vw.gemm_ep(qa, f.qkv.codes, sa, f.qkv.scale, f.qkv.bias, tile=P_TILE)
    q, k, v = vw.qk_norm_rope(qkv, rot[0], rot[1], f.heads, f.dim_head, f.attn_eps, bb, n)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=f.scale).transpose(0, 2, 1, 3).reshape(bb * n, -1)
    qo, so = w8.quant_rows_int8_hadamard(o, f.out.hb)
    qf, sf = vw.qrot_norm(x2, f.w1.hb, f.norm2_eps)
    fz = vw.gemm_ep(qf, f.w1.codes, sf, f.w1.scale, f.w1.bias, tile=P_TILE)
    qs, ss = w8.quant_swiglu_rows_int8_hadamard(fz, f.w2.hb)
    ops = {"qkv": (qa, sa, None), "out": (qo, so, x2), "w1": (qf, sf, None), "w2": (qs, ss, x2)}
    mx.eval(ops)
    return f, ops


def sweep(vae, z, rows_mults, rounds) -> tuple[str, bool]:
    f, ops = tile_inputs(vae, z, 8)
    configs = [dict(tm=tm, tn=tn, nsg=nsg, swz=swz)
               for tm, tn, nsg, swz in itertools.product((128, 256), (32, 64, 128), (4, 8), (1, 2, 4))]
    ok, best_at_1 = True, {}
    for mult in rows_mults:
        print(f"== GEMM tiles at {mult} decode tile(s) of rows", flush=True)
        for name in vw.FusedBlock.PROJECTIONS:
            p = getattr(f, name)
            a, s, r = ops[name]
            if mult > 1:
                a, s = mx.concatenate([a] * mult, axis=0), mx.concatenate([s] * mult, axis=0)
                r = None if r is None else mx.concatenate([r] * mult, axis=0)
            ref = np.array(vw.gemm_ep(a, p.codes, s, p.scale, p.bias, r, tile=P_TILE).view(mx.uint16))
            cands = [t for t in configs if p.codes.shape[0] % t["tn"] == 0]
            same = {}
            for t in cands:
                y = vw.gemm_ep(a, p.codes, s, p.scale, p.bias, r, tile=t)
                same[str(t)] = bool(np.array_equal(np.array(y.view(mx.uint16)), ref))
            times = {str(t): [] for t in cands}
            for _ in range(rounds):
                for t in cands:
                    times[str(t)].append(timed(lambda: vw.gemm_ep(a, p.codes, s, p.scale, p.bias, r, tile=t)))
            med = {key: float(np.median(v)) for key, v in times.items()}
            ranked = sorted((t for t in cands if same[str(t)]), key=lambda t: med[str(t)])
            base = med[str(P_TILE)]
            bad = [t for t in cands if not same[str(t)]]
            ok &= not bad
            fastest = ", ".join(f"{t['tm']}/{t['tn']}/{t['nsg']}/{t['swz']} {med[str(t)]:.3f} ms" for t in ranked[:4])
            shape = f"K={p.codes.shape[1]}, N={p.codes.shape[0]}"
            print(f"  {name} ({shape}): preset tile {base:.3f} ms; fastest: {fastest}"
                  + ("" if not bad else f"; DIFFERENT BITS: {bad}"), flush=True)
            if mult == rows_mults[0]:
                best_at_1[name] = ranked[0]
    spec = ",".join(f"{n}:{t['tm']}/{t['tn']}/{t['nsg']}/{t['swz']}" for n, t in best_at_1.items())
    print(f"fastest --video-vae-gemm-tile {spec}", flush=True)
    return spec, ok


def decode_ab(vae, z, arms, rounds, tile_spec) -> bool:
    options = {"P": {}, "tile": {"tile": tile_spec}, "onepass": {"onepass": True}, "gpupost": {"gpupost": True},
               "all": {"tile": tile_spec, "onepass": True, "gpupost": True}, "bt2": {"bt": 2}, "bt4": {"bt": 4}}

    def run(opt):
        vw.set_decode_gemm_tile(opt.get("tile"))
        vw.set_one_pass_kernels(opt.get("onepass", False))
        vae.set_decode_batch_tiles(opt.get("bt", 1))
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        with decode_buffer_cache(256), decoder_rope_cache(True):
            decoded = vae.decode(z, decode_overlap=32, tight_tiles=True)
        t1 = time.perf_counter()
        u8 = frames_to_uint8_host(decoded, PIXEL_MEAN, PIXEL_STD) if opt.get("gpupost") else numpy_post(decoded)
        t2 = time.perf_counter()
        return u8, t1 - t0, t2 - t1, mx.get_peak_memory() / 2**30

    # warm-up: kernels compiled, rope cache shapes, allocator; the P one is the reference for every later run
    ref, *_ = run(options["P"])
    ok = True
    for name in arms:
        if name != "P":
            ok &= bool(np.array_equal(run(options[name])[0], ref))
    res = {n: [] for n in arms}
    for r in range(rounds):
        order = arms[r % len(arms):] + arms[: r % len(arms)]
        for name in order:
            u8, dt, pt, peak = run(options[name])
            same = bool(np.array_equal(u8, ref))
            ok &= same
            res[name].append((dt + pt, dt, pt, peak))
            print(f"round {r} {name:8s} total {dt + pt:6.2f}s = decode {dt:6.2f} + post {pt:5.2f}  "
                  f"{'same bytes' if same else 'DIFFERENT BYTES'}  peak {peak:.2f} GiB", flush=True)
    base_arm = "P" if "P" in arms else arms[0]
    base = np.array([x[0] for x in res[base_arm]])
    for name, rows in res.items():
        tot = np.array([x[0] for x in rows])
        print(f"{name:8s} median total {np.median(tot):6.2f}s (decode {np.median([x[1] for x in rows]):6.2f}, "
              f"post {np.median([x[2] for x in rows]):5.2f}, peak {max(x[3] for x in rows):.2f} GiB); "
              f"paired vs {base_arm} {np.median(tot - base):+.2f}s", flush=True)
    vw.set_decode_gemm_tile(None)
    vw.set_one_pass_kernels(False)
    vae.set_decode_batch_tiles(1)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-vae", required=True, help="the released video_vae/ directory")
    ap.add_argument("--latent", help="VAE-space latent .npy (B, 24, F, H, W), e.g. from --dump-video-latent; "
                    "default: a seeded random latent of the 864x480 5 s shape (1, 24, 37, 30, 54)")
    ap.add_argument("--parts", default="sweep,decode")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--tile", default=None,
                    help="--video-vae-gemm-tile spec for the tile/all arms (default: the sweep's)")
    ap.add_argument("--batch-rows", default="2,4", help="extra row multiples for the sweep (batch tiles)")
    ap.add_argument("--latent-frames", type=int, default=None,
                    help="decode only the first N latent frames (smoke runs)")
    ap.add_argument("--memory-limit-gb", type=float, default=16.0, help="MLX memory limit in GiB (default 16)")
    args = ap.parse_args()
    # check the specs before the model loads
    parts, arms = set(args.parts.split(",")), args.arms.split(",")
    if not parts <= {"sweep", "decode"}:
        ap.error(f"--parts is a comma list of sweep, decode; got {args.parts!r}")
    if "decode" in parts and not set(arms) <= set(ARMS):
        ap.error(f"--arms is a comma list of {', '.join(ARMS)}; got {args.arms!r}")
    if "decode" in parts and {"tile", "all"} & set(arms) and not args.tile and "sweep" not in parts:
        ap.error("the tile and all arms need --tile or the sweep part")
    try:
        vw.parse_gemm_tile(args.tile)
        rows_mults = [1] + [int(v) for v in args.batch_rows.split(",") if v]
    except ValueError as exc:
        ap.error(str(exc))
    if args.memory_limit_gb <= 0:
        ap.error("--memory-limit-gb must be positive")

    mx.set_memory_limit(int(args.memory_limit_gb * 2**30))
    w8.set_w8a8_tile("128/64/4/2")
    set_decoder_block_eval(False)
    t = time.perf_counter()
    vae = load_video_vae(args.video_vae, dtype=mx.bfloat16, decoder_only=True)
    vae.set_fast_qk_norm(True)
    vae.set_decoder_w8a8("fused", drop_float=True)
    mx.clear_cache()
    mx.set_cache_limit(0)
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    print(f"{info.get('device_name', '?')}, MLX {mx.__version__}: decoder loaded + W8A8 fused in "
          f"{time.perf_counter() - t:.1f}s", flush=True)
    if args.latent:
        z = mx.array(np.load(args.latent)).astype(mx.bfloat16)
    else:
        z = (mx.random.normal((1, 24, 37, 30, 54), key=mx.random.key(0)) * 2.0).astype(mx.bfloat16)
    if args.latent_frames:
        z = z[:, :, : args.latent_frames]
    mx.eval(z)
    ok, spec = True, args.tile
    if "sweep" in parts:
        found, sweep_ok = sweep(vae, z, rows_mults, args.rounds)
        ok &= sweep_ok
        spec = spec or found
    if "decode" in parts:
        ok &= decode_ab(vae, z, arms, args.rounds, spec)
    print("ALL IDENTICAL" if ok else "SOME OUTPUT DIFFERED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
