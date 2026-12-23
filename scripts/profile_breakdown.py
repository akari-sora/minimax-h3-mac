#!/usr/bin/env python3
"""Ranked time breakdown of one generate.py run from its --forward-profile-json, with each stage's distance from the
GPU's measured peaks (fast path: draft / audio-only / refine forwards, then the decodes).

    python scripts/profile_breakdown.py RUN.profile.json [RUN2.profile.json ...] [--wall 91.5]
        [--int8-tops 35.0] [--bf16-tflops 20.0] [--vae-tile-tokens 1680 --vae-tiles 56]

With several files it reports the per-stage median. Work counts (inferred from shapes): the DiT's four W8A8 projections
per block 2*M*(qkv 21504x5376 + out 5376x7168 + fc1 28672x5376 + fc2 5376x14336), 52 blocks; joint attention
4*M^2*7168 per block; the W8A8 ViT video decoder 36 blocks of dim 2048 / FFN 8192 over --vae-tiles tiles of
--vae-tile-tokens tokens (the fox fast path: 7 chunks x 8 tight tiles of about 1,680 tokens).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

BLOCKS = 52
PROJ = 21504 * 5376 + 5376 * 7168 + 28672 * 5376 + 5376 * 14336
VAE_PROJ = 3 * 2048 * 2048 + 2048 * 2048 + 2 * 8192 * 2048 + 2048 * 8192
LINEAR = {"attention.qkv_projection", "attention.out_projection", "ffn.fc1_projection", "ffn.fc2_projection"}
SDPA = {"attention.sdpa_serial_heads", "attention.sdpa", "attention.sdpa_headgroup_split"}
ATTN_GLUE = {"attention.lora_qkv_glue", "attention.qk_norm_v_layout", "attention.rotary_qk", "attention.rotary_qk_metal",
             "attention.sdpa_out_layout", "attention.sdpa_out_layout_metal", "attention.qkv_rmsnorm_sdpa_layout_metal"}


def breakdown(path: str) -> dict[str, float]:
    d = json.load(open(path))
    ev = d["events"]
    out: dict[str, float] = defaultdict(float)
    rows: dict[str, int] = {}
    stage = None
    buf: list[dict] = []
    for e in ev:
        if e["label"] == "pipeline.dit_forward_step":
            st = e["metadata"]["stage"]
            rows[st] = int(e["metadata"]["sequence_length"])
            parts = defaultdict(float)
            for b in buf:
                lab = b["label"]
                key = ("W8A8 linears" if lab in LINEAR else "attention (SDPA)" if lab in SDPA else
                       "attention glue (LoRA, q/k norm, rotary)" if lab in ATTN_GLUE else
                       "block reads (wait)" if lab == "streaming.block_load" else
                       "elementwise (AdaLN, norms, residual, SwiGLU)" if b["category"] in ("adaln_norm_residual", "ffn_swiglu")
                       else "other in forward")
                parts[key] += b["seconds"]
            parts["other in forward"] += max(e["seconds"] - sum(parts.values()), 0.0)
            for k, v in parts.items():
                out[f"DiT {st}: {k}"] += v
            out[f"DiT {st} (total)"] += e["seconds"]
            buf = []
            continue
        top = e["label"].startswith(("load.", "pipeline.", "media.")) and e["label"] != "pipeline.dit_forward_step"
        if top:
            name = {"pipeline.text_encoder_encode": "text encode", "pipeline.video_vae_decode": "video VAE decode",
                    "pipeline.audio_vae_decode": "audio VAE decode", "media.save_mp4_mux": "mp4 mux",
                    "pipeline.adaln_cache_build": "AdaLN table"}.get(e["label"])
            out[name or "loads (TE, DiT static, VAEs)"] += e["seconds"]
        else:
            buf.append(e)
    s = d["summary"]
    out["unprofiled (glue between stages)"] = max(s["elapsed_since_profiler_start_seconds"] - s["non_overlapping_share_denominator_seconds"], 0.0)
    out["_elapsed"] = s["elapsed_since_profiler_start_seconds"]
    for st, m in rows.items():
        out[f"_rows {st}"] = m
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("profiles", nargs="+")
    ap.add_argument("--wall", type=float, default=None, help="process wall seconds (default: the profiler's elapsed)")
    ap.add_argument("--int8-tops", type=float, default=35.0)
    ap.add_argument("--bf16-tflops", type=float, default=20.0)
    ap.add_argument("--vae-tile-tokens", type=int, default=1680)
    ap.add_argument("--vae-tiles", type=int, default=56)
    args = ap.parse_args()
    runs = [breakdown(p) for p in args.profiles]
    keys = sorted({k for r in runs for k in r})
    med = {k: statistics.median([r.get(k, 0.0) for r in runs]) for k in keys}
    wall = args.wall or med["_elapsed"]
    floors = {}
    for st in ("draft", "audio-extra-novideo", "refine"):
        m = med.get(f"_rows {st}")
        if m:
            floors[f"DiT {st}: W8A8 linears"] = 2.0 * m * PROJ * BLOCKS / (args.int8_tops * 1e12)
            floors[f"DiT {st}: attention (SDPA)"] = 4.0 * m * m * 7168 * BLOCKS / (args.bf16_tflops * 1e12)
    t, n = args.vae_tile_tokens, args.vae_tiles
    floors["video VAE decode"] = (2.0 * t * VAE_PROJ * 36 * n / (args.int8_tops * 1e12)
                                  + 4.0 * t * t * 2048 * 36 * n / (args.bf16_tflops * 1e12))
    stages = [(k, v) for k, v in med.items() if not k.startswith("_") and not k.endswith("(total)")]
    stages.sort(key=lambda kv: -kv[1])
    print(f"{len(runs)} run(s); wall {wall:.1f} s; rows: " + ", ".join(f"{k[6:]} {int(v)}" for k, v in med.items() if k.startswith("_rows")))
    print(f"{'stage':58s} {'s':>7} {'share':>6} {'floor s':>8} {'of peak':>8}")
    for k, v in stages:
        f = floors.get(k)
        print(f"{k:58s} {v:7.2f} {v / wall * 100:5.1f}% " + (f"{f:8.2f} {f / v * 100:7.0f}%" if f else f"{'':8s} {'':8s}"))
    for st in ("draft", "audio-extra-novideo", "refine"):
        if f"DiT {st} (total)" in med:
            print(f"  (DiT {st} total {med[f'DiT {st} (total)']:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
