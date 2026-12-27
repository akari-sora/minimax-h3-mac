[Home](../README.md) / [Benchmarks](../README.md#tasks) / Optimizations · English · [繁體中文](optimizations.zh-TW.md) · [简体中文](optimizations.zh-CN.md)

# Optimizations: where the speed comes from

Commands on this page run from the repository root.

### Where the 4.82x comes from

In the [control session](bench-method.md#same-session-control-2026-12-21) of v0.2.0 on the 24 GB M6, the stock command took 441.3 s, the fast
path 94.3 s with default GEMM tiles and 91.5 s with `--w8a8-tile 128/64/4/2`. [Current times](fox-benchmark.md). Every item below is a command-line switch and off by default.
By what they do to the output, they fall into three groups:

| Group | Switches | Output | Measured |
|---|---|---|---|
| **Bit-identical engineering** | a faster text-encoder stream, an AdaLN disk cache, five LoRA-aware fused Metal kernels, the scheduling of the W8A8 path (next-block prefetch, one int8 GEMM tile for every projection; the W8A8 weights themselves are in the next row), a decoder-only VAE load with a parameter cache, a DiT buffer cache | the same mp4 and WAV (md5) with and without each switch, same seed | the GEMM tile in the same session: 94.3 to 91.5 s (n=3); the others in one-run A/Bs on the two-step path ([switch table](optimizations.md#the-switches)) |
| **Approximations, judged against the same model** | W8A8 DiT weights (int8 weights and activations, Hadamard-rotated), an int8 video VAE decoder, tighter VAE decode tiles | changed within [set limits](quality.md#how-quality-was-judged): the W8A8 DiT gives sharpness 1.00x and motion 1.01x on the fox against the dequantised DiT; the fused int8 decoder a raw-frame PSNR of 51.9 dB against bf16; no separate figure for the tiles | the int8 decoder in one-run A/Bs ([switch table](optimizations.md#the-switches)); the W8A8 DiT and the VAE decode tiles not timed alone |
| **Opt-in sampling change** | the pDMD 2-NFE LoRA instead of the 4-step Turbo-v4 LoRA, the first of its two forwards on a 448x256 draft canvas, plus one audio-only step (`--audio-extra-steps 1 --audio-extra-context none`) | a different clip from the same seed (above), judged by model scores (one run per seed) and by eye: speech DNSMOS OVRL 2.84 against 2.85 for stock at seed 44 and 3.10 against 2.62 at seed 43 (2.36 / 2.33 without the audio step); SyncNet offset unchanged (-1 frame), so lip sync is not worse | the audio step: +5.0 s (one run); the two-step sampling not timed apart from the other groups |

How the 4.82x divides between the groups (for example, the stock 4-step command plus the bit-identical switches,
against stock) has not been measured yet, so no share is given here.

![Audio quality: DNSMOS SIG and OVRL](img/perf-audio.svg)

Below: the [stage breakdown](#where-the-time-goes), the [full preset command and the weights](#preset) (official links only)
and the [per-switch A/B](#the-switches). How quality was judged is in [Quality checks](quality.md#how-quality-was-judged),
the timing method and its limits in [Benchmarks and method](bench-method.md#method). One seed was used for timing; the
stock path is unchanged.

## What the fast path is

The fast path has three layers:

1. **Two-step pDMD sampling.** The pDMD 2-NFE LoRA replaces the Turbo-v4 LoRA. It needs two DiT forwards instead of
   four. The first forward runs on a small 448x256 canvas, which is then upsampled to full size. The DiT uses W8A8
   weights (int8 weights and activations, Hadamard-rotated).
2. **An extra audio-only step.** For about 5 s, it brings two-step speech up to the stock level (on par at seed 44,
   above at seed 43).
3. **Bit-identical speedups and an int8 VAE decoder.** The speedups produce md5-identical output. The int8 decoder
   has a PSNR of 41.3 dB against the bf16 decoder.

| Configuration | Fox | Speech | Peak memory |
|---|---:|---:|---:|
| Stock: Turbo-v4 LoRA, 4 NFE, INT8 DiT (earlier session) | 442.5 s | 443.2 s | 8.3 GB |
| Earlier fast path: pDMD 2 NFE + W8A8 + 448x256 draft + tight VAE tiles | 144.3 s | 144.8 s | 8.2-8.4 GB |
| Fast path: the row above + all switches + audio-only step (warm caches) | 113.30, 113.24, 113.22 s | 112.82, 113.02, 113.12 s | 6.1 GB |
| Fast path, cold first run (builds the AdaLN and VAE parameter caches once) | about 118.3 s (3.74x) | about 118.3 s (3.75x) | 6.1 GB |
| Stock, unprofiled check, n=1 | 429.17 s | | |
| Fast path, unprofiled check, n=1 | 114.36 s (3.75x) | | |
| Stock runs interleaved with the fast path (claim control) | 445.65, 443.10, 442.94 s | 448.13, 443.13, 443.90 s | 7.9-8.5 GB |

The claim compares the fast path with stock runs interleaved with it in the same session: n = 3 per
prompt, median shown in the summary. Per pair, the speedup ranged from 3.91x to 3.93x (fox) and 3.92x to 3.97x
(speech); the slowest fast-path run against the fastest control still gives 3.909x and 3.917x. The other rows are single runs from earlier sessions on the same machine, with the same engine flags.
Against the older 480 s stock 4-NFE run in [apple-m6-24gb.md](apple-m6-24gb.md) (earlier engine, seed 42) the fast
path would be 4.24x; the [same-session control](bench-method.md#same-session-control-2026-12-21) is the fairer comparison.

## Where the time goes

![Stage times, earlier fast path vs fast path](img/perf-breakdown.svg)

The two-step path is dominated by one full-canvas DiT forward (57 s) and the video VAE decode (28 s). In the
fast path, the bit-identical switches removed most of the text encoder time (8.4 to 2.1 s) and the AdaLN cache
build (3.0 s to 0 when warm). The fused kernels and prefetch took 16 s off the two DiT forwards, and the int8
decoder took 9 s off the VAE decode. The audio-only step adds 4.9 s.

## Preset

Weights, all from their official sources (this repository mirrors none of them):

| Asset | Source |
|---|---|
| MiniMax-H3 FL2VA checkpoint (VAEs, text encoder, tokenizer) | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| INT8 DiT | [water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8) |
| 4-bit streamed text encoder | built locally with `scripts/quantize_text_encoder.py` ([INT8 route](int8.md#2-build-the-low-memory-mlx-4-bit-text-encoder)) |
| pDMD 2-NFE LoRA | [pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora), revision `3bc1bf125da7`, `lora_model_0.safetensors`, sha256 `3179e630c3fbd96b9ad7aec3a54fe23fa0ddc63e4afb64607f10cdb3d05c862a` |
| W8A8 DiT store | built locally from the INT8 DiT with `scripts/convert_int8_w8a8.py` (below) |

```bash
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora

# int8 weights for the four big projections of every block, rotated by a block-Hadamard matrix;
# streams one block at a time (about 3 GB peak) and writes a manifest with every sha256
python scripts/convert_int8_w8a8.py \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 --out models/H3-W8A8-hadamard
```

The full command, grouped by layer. The flags are those of the measured runs, without `--forward-profile-json` and the ffmpeg path; only the paths are shortened:

```bash
PROMPT="$(cat examples/int8-turbo-768x448/prompt.txt)"

BASE=(--checkpoint models/MiniMax-H3/FL2VA
      --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8
      --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit
      --profile quality --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache
      --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off
      --video-vae-dtype bfloat16 --require-muxed-mp4
      --resolution 864x480 --duration 5 --seed 43)

# 1. two-step pDMD: draft on 448x256, W8A8 DiT, loudness, VAE decode settings
PDMD=(--turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 1.0 --turbo-lora-alpha 128
      --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6
      --draft-resolution 448x256 --draft-upsample bilinear
      --w8a8-weights models/H3-W8A8-hadamard --fc2-split-k 4 --audio-loudness-lufs -16
      --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache
      --video-vae-decode-overlap 32 --video-vae-tight-tiles)

# 2. one extra audio-only denoising forward, with no video rows
AUDIO=(--audio-extra-steps 1 --audio-extra-context none)

# 3. bit-identical speedups, then the int8 VAE decoder
SAME=(--text-encoder-fast-stream --adaln-disk-cache cache/adaln
      --lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal
      --w8a8-prefetch --video-vae-decoder-only --video-vae-param-cache cache/vae-params)
VAE8=(--video-vae-w8a8 all)

python scripts/generate.py "$PROMPT" "${BASE[@]}" "${PDMD[@]}" "${AUDIO[@]}" "${SAME[@]}" "${VAE8[@]}" \
  --output out/fox-fast.mp4
```

The two cache directories are filled on the first run, which takes about 5.1 s longer (about 118.3 s in all). The
cache key depends on the preset, not on the prompt, so every later run with the same preset is warm, as in the
timings above.
`--forward-profile-json FILE` writes the stage profile used for the charts.

`--audio-loudness-lufs -16` applies one gain to the whole sound track, held so the true peak stays at or below
-1 dBTP. A quiet track needs a large gain, and its noise floor rises by the same amount.
`--audio-loudness-max-gain-db 20` limits that gain; the clip then stays below the target, and the log line says
that the limit applied. Without the flag there is no limit. Three quiet clips made without this LoRA (-44 to -55 LUFS
as decoded) would have been raised by 28 to 34 dB, with their noise floor above 5 kHz at -37 to -45 dBFS. With a
limit of 20 dB the floor is -46 to -58 dBFS and the clips end at -24 to -35 LUFS (computed from the finished tracks;
floor = 10th percentile of the 50 ms levels).

**Faster preset.** Adding `--dit-cache-mb 6144` and replacing `--video-vae-w8a8 all` with `--video-vae-w8a8 fused` gives
about 104 s on the fox prompt (104.14 s profiled, about 4.25x; 104.84 s and 106.49 s unprofiled, about 4.06x), with
peak memory about 10 GB instead of 6.1 GB. This is n = 1 and not part of the n = 3 claim.

## The switches

![Per-switch A/B on the fox prompt](img/perf-switches.svg)

Each of the first five rows is one switch alone against the earlier fast path (144.67 s, fox, one run each). All
five together reach 110.64 s, 5.5 s more than the sum of their single effects. The decoder-only row is measured
against all five together, and the two audio rows against the run before them, in a second session. The last two
rows are measured against the fast path, one run each, in a third session.

| Flag | What it does | Fox wall clock | Output |
|---|---|---:|---|
| `--text-encoder-fast-stream` | MLX lazy loading plus asynchronous read-ahead of the next text-encoder layers (same bytes, same graph) | -5.4 s (text encoder about 3 s including its load) | md5-identical |
| `--adaln-disk-cache DIR` | stores the exact AdaLN modulation table on disk, keyed by DiT weights, LoRA and timestep table, and reloads it | -3.1 s warm (+3.4 s on the cold run that builds it) | md5-identical |
| `--lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal` | five LoRA-aware fused Metal kernels: q/k/v LoRA adds + q/k RMSNorm + RoPE + SDPA layout in one pass; head outputs written straight into the out-projection layout; SwiGLU with its LoRA deltas; both gated residuals with the LoRA delta; AdaLN gather + affine | -6.8 s | md5-identical |
| `--w8a8-prefetch` | loads the next block's converted W8A8 projections while the current block computes | -5.1 s | md5-identical |
| `--video-vae-w8a8 all` | video VAE decoder projections as W8A8 Hadamard int8 matrix multiplies, converted from the loaded weights (no extra download) | -8.1 s; peak 8.3 to 6.5 GB | PSNR 41.3 dB vs the bf16 decoder |
| `--video-vae-decoder-only --video-vae-param-cache DIR` | loads the video VAE without its encoder (never used by decode) and stores/reloads the decoder's loaded parameters (cast, channels-last) verbatim (4.8 GB; the file of an older version goes a day after its last use) | -2.8 s | md5-identical |
| `--audio-extra-steps 1 --audio-extra-context none` | one extra audio-only denoising forward with no video rows | +5.0 s | new audio ([Quality](quality.md#audio-quality-why-the-audio-only-step)) |
| `--audio-extra-steps 1 --audio-extra-context draft` | the same forward, with the draft video rows as context | about +15 s | new audio ([Quality](quality.md#audio-quality-why-the-audio-only-step)) |
| `--sound-lora PATH` (instead of `--audio-extra-steps`) | the sound first, in four forwards of the 4-step LoRA next to a 160x96 video; the 2-step LoRA then only draws the picture | +7.8 s against the extra step (96.1 -> 103.9 s, one run each) | new audio ([Quality](quality.md#sound-first-less-rumble-and-the-right-words-in-10-s-clips)) |
| `--picture-prompt TEXT` (with `--sound-lora`) | another prompt for the picture's forwards, encoded in the same pass over the text encoder; the sound keeps the main prompt | none worth measuring | new pictures: no burnt-in subtitles ([Quality](quality.md#spoken-words-that-come-up-as-subtitles)) |
| `--dit-cache-mb 6144` (faster preset) | keeps an MLX buffer cache of up to 6,144 MB during the DiT forwards, so intermediates are recycled instead of freshly allocated | -4.1 s; peak about 9.8 GB | md5-identical |
| `--video-vae-w8a8 fused` instead of `all` (faster preset) | as `all`, plus the norms, bias, residual and Q/K norm + rotary fused around the int8 matrix multiplies | -3.1 s | raw-frame PSNR 51.9 dB vs bf16; WAV identical |
| `--w8a8-tile 128/64/4/2` (full fast settings) | one int8 GEMM tile for every W8A8 projection of the DiT | -2.8 s (94.3 -> 91.5 s, same session, n=3) | md5-identical |
| `--sdpa-serial-heads-min-rows 8000 --video-vae-no-block-eval --w8a8-fused-residual --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --audio-fast-activation --stream-mux` (preset, every chip) | one SDPA call below 8,000 rows; the ViT video decoder evaluated once per tile instead of once per block; the out / fc2 W8A8 GEMM writes the gated residual; LoRA SwiGLU and AdaLN fused into the next projection's int8 quantization; the last two in the next rows | M5 Ultra: the first five -1.16 s (23.33 -> 22.18 s, same session, n=3); all seven with `--sdpa-serial-heads 0` 23.28 -> 18.49 s (same session, n=3). M6: the first five -0.61 s (93.34 -> 92.73 s, same session, n=3, caches off) | md5-identical |
| `--audio-fast-activation` (preset, every chip) | the audio decoder's 127 anti-aliased SnakeBeta activations (2x upsample, activation, 2x downsample) as Metal kernels that give the same bits as the stock convolutions | M5 Ultra: audio decode 1.27 -> 0.22 s (profiled run) | md5-identical |
| `--stream-mux` (preset, every chip) | ffmpeg starts once the audio is decoded and receives each finished video chunk while the next one decodes; the files get their names when the mux finishes | M5 Ultra: video decode + mux 6.68 -> 5.67 s (profiled run). Both switches together: -2.16 s on arm F's flags (23.95 -> 21.79 s) and -1.81 s with the other exact switches (20.29 -> 18.49 s), same session, n=3 each. M6 not yet measured | md5-identical |
| `--sdpa-serial-heads 0` (preset on the M5 Ultra only) | one SDPA call over all heads instead of one head per call | M5 Ultra: a further -1.91 s (22.18 -> 20.26 s, same session, n=3); peak 10.1 -> 9.4 GB. M6: +5.45 s (92.73 -> 98.18 s), so its preset leaves it out | md5-identical |
| `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels` (preset on the M5 Ultra) | the video decoder: frames converted to uint8 on the GPU, four picture tiles per pass, quantization kernels that read each row once | M5 Ultra, on top of the rows above: the GPU conversion about -0.04 s (18.54 -> 18.50 s), close to run-to-run noise, and four tiles -0.33 s (18.50 -> 18.16 s), same session, n=3; the kernels -0.07 s (18.11 -> 18.04 s, another session, n=3); peak stays 9.4 GB | md5-identical |
| `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2 --video-vae-gpu-post` (preset on the M6) | the video decoder: the same kernels and GPU conversion, plus an int8 GEMM tile per projection | M6, on top of the every-chip rows above: about 1% (84.57 -> 83.72 s, same session, n=3), most of it from the GEMM tiles (84.48 -> 83.91 s); the kernels and the GPU conversion are each close to run-to-run noise | md5-identical |

"md5-identical" means the MP4 and WAV files have the same md5 as without the switch, at the same seed.

The last six rows: profiler off, one warm-up then three rotating rounds (M5 Ultra [exact switches](data/m5-ultra-exact-switches.json), [audio and mux](data/m5-ultra-audio-mux.json) and [video decoder](data/m5-ultra-video-decoder.json), M6 [exact switches](data/m6-exact-switches.json) and [video decoder](data/m6-video-decoder.json)); the stage times come from one profiled run per arm. The arms of the M6 exact-switch session ran without the VAE parameter and AdaLN caches, those of the video decoder session with them, so times compare only within a session, not with each other or with the 91.5 s above.

**More exact switches for the video decoder.** Off by default. On an M5 Ultra the preset turns on the first three, with
`--video-vae-batch-tiles 4`; on an M6 it turns on all but `--video-vae-batch-tiles`; on other chips, M6 Pro and M6 Max
included, it adds none of them. The frames stay the same, byte for byte. Timings: the last two rows of the table.

- `--video-vae-gpu-post`: converts the decoded frames to uint8 on the GPU, so only those bytes are copied back, a
  quarter of the float32 frames. It also works with `--stream-mux`.
- `--video-vae-batch-tiles N`: decodes up to N tiles of the picture in one pass; 1 is off. On the M5 Ultra 8 tiles
  were slower than 4 (18.52 vs 18.04 s, same session, n=3).
- `--video-vae-one-pass-kernels` (with `--video-vae-w8a8 fused`): the decoder's quantization kernels read each row once
  instead of twice, and the Q/K norm + rotary kernel moves its rows 16 bytes at a time. Same operations, same order.
- `--video-vae-gemm-tile SPEC` (with `--video-vae-w8a8 fused`): the int8 GEMM tile of the video decoder alone; it wins
  over `--w8a8-tile` there. `SPEC` is one tile such as `128/64/4/2`, one per projection such as
  `qkv:256/64/8/2,w2:128/64/4/4`, `default` for the built-in table, or `off`. A tile that does not fit a projection is
  skipped with a message. `scripts/vae_exact_probe.py` checks every tile on your Mac and prints the fastest spec.

**Reference pictures, reference videos and continued clips.** Three changes to the video encoder, the first two with the same bits:

- Always on: the last chunk of a video runs only the frames that the kept latents see (5 of 17 for the `17n + 5` frames of a
  reference video or of the 22-frame head of a continued clip).
- `--video-vae-encode-cache-mb N`, off by default: the encoder reuses up to N MB of freed memory. It is emptied before the DiT loads.
- `--video-vae-encode-matmul`, off by default, **not** the same bits: the encoder's convolutions run as float16 matrix products
  (Winograd F(4x4, 3x3) where the stride is 1). MLX has one general kernel for a convolution over time and space, and it does not
  use the matrix hardware of the M5 and M6. The decoded frames are at 51 to 54 dB against those of the exact encoder; the noise
  that the encoder adds to its own result puts two seeds at 40 to 45 dB. Against the source both are equal to 0.01 dB (three
  clips). On a 24 GB Mac use it with `--video-vae-encode-cache-mb 2200`; elsewhere keep the larger cache.

| Encode at 480x864, one run each | before | last chunk | and the cache |
|---|---:|---:|---:|
| 124 frames (5 s), M5 Ultra 256 GB | 99.0 s | 93.4 s | 53.6 s with 16,384 (peak 5.4 -> 7.0 GB) |
| 22 frames, M5 Ultra 256 GB | 25.5 s | 18.5 s | 10.5 s with 8,192 |
| 22 frames, M6 24 GB | 84.6 s | 55.2 s | 54.0 s with 4,096: leave it off |

| The same with `--video-vae-encode-matmul` | exact | matrix products |
|---|---:|---:|
| 22 frames, M6 24 GB, cache 2,200 | 54.6 s (peak 7.8 GB) | 10.5 s (peak 5.9 GB) |
| 124 frames, M6 24 GB, cache 2,200 | not measured in this session | 53.1 s (peak 6.4 GB) |
| 22 frames, M5 Ultra 256 GB, cache 16,384 | 9.8 s (peak 7.8 GB) | 1.8 s (peak 5.9 GB) |
| 124 frames, M5 Ultra 256 GB, cache 16,384 | not measured in this session | 8.1 s (peak 6.4 GB) |

**The int8 decoder without the tighter tiles.** `--video-vae-w8a8 fused` on its own, without `--video-vae-decode-overlap 32
--video-vae-tight-tiles`, keeps the tiles of the exact decode. It is slower than the preset's decode and closer to the exact one:

| 480x864, 39 frames, M6 24 GB | Decode | against the exact decode | against the source (exact decode = 0) |
|---|---:|---:|---:|
| exact (bfloat16) | 23.2 s | | 0 |
| `--video-vae-w8a8 fused`, tiles of the exact decode | 11.6 s | 53 to 55 dB | 0 to -0.01 dB |
| the preset's decode (overlap 32, tight tiles) | 5.6 s | 38.6 to 41 dB | -0.2 to -0.65 dB |

At 1280x704 it takes 24.5 instead of 45 s, at 55 to 56 dB against the exact decode. Both tables: `--video-vae-fast-qk-norm
--video-vae-rope-cache` on for the int8 rows, three clips, one run each.

A continued 5 s clip (480x864, two pictures and the last 22 frames of the clip before, four DiT forwards, M6 24 GB) went from
446 to 362 s with the two together.

`--lora-fused-qkv` now also covers adapters with one delta for the whole q/k/v projection (`attn.qkv_proj`), such as Turbo v4 and
the reference adapters; before, it printed a warning and changed nothing there.

All of it together: a clip next to a 5 s reference video (480x864, 5 s, two DiT forwards, W8A8 weights, M5 Ultra 256 GB, one run
each) went from 281.9 to 153.4 s with the same MP4 and WAV. Both runs had `--low-memory --stream-blocks --w8a8-prefetch
--adaln-disk-cache DIR --video-vae-no-block-eval --video-vae-gpu-post --audio-fast-activation --stream-mux`; the second one added
`--text-encoder-fast-stream --video-vae-decoder-only --video-vae-param-cache DIR --video-vae-cache-mb 256 --video-vae-encode-cache-mb 8192 --lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu
--lora-fused-residual --adaln-affine-metal --w8a8-fused-residual --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant
--w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 4 --dit-cache-mb 6144 --dit-resident-gb 24 --memory-limit-gb 32 --sdpa-serial-heads 0`.
The peak rose from 13.6 to 35.7 GB, so this is for Macs with far more than 36 GB.

**Fused DiT kernels for a run without a LoRA.** Off by default and not part of the preset. `--lora-fused-*`,
`--w8a8-fused-residual` and `--w8a8-fused-swiglu-quant` do nothing when no LoRA is loaded, for example with the base model at
20 steps. `--base-fused-kernels LIST` turns on the same passes without the LoRA terms; the output keeps the same bits. No
timing is published yet.

| Name in `LIST` | What becomes one pass |
|---|---|
| `qkv` | q/k RMSNorm, RoPE and the SDPA layout of q, k and v |
| `swiglu` | the SwiGLU of the feed-forward |
| `residual` | both gated residuals |
| `w8a8-residual` | the same residuals, written by the out / fc2 int8 GEMM (needs `--w8a8-weights`) |
| `w8a8-swiglu-quant` | the SwiGLU and fc2's int8 quantization (needs `w8a8-residual`) |

Use `all`, which turns on every kernel that fits the weights; the single names are there to compare kernels. On its own,
`w8a8-residual` raises the peak memory more than any other choice. The log says how often each one ran, and how often one was not eligible.
With `all` and `--w8a8-weights`, `residual` shows 0 and `swiglu` counts only the text refiner, because the `w8a8-*` kernels
do their work in the DiT blocks. `scripts/base_fused_probe.py` compares the bits on your Mac and times each kernel; it needs
no model files.

---

← Prev: [Benchmarks and method](bench-method.md) · Next: [Quality](quality.md) → · [Troubleshooting](troubleshooting.md)
