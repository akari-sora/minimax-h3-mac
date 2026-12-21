# Two-step fast path on an Apple M6 Mac mini, 24 GB

[M5 Ultra and M6 results](fox-benchmark.md) · On a 256 GB M5 Ultra the fox medians were 148.88 s stock and 25.10 s fast (5.93×).

On an Apple M6 Mac mini with 24 GB, the fast path as the skill runs it makes an 864x480, 5-second clip with stereo
audio in **91.5 s instead of 441.3 s (4.82x)** for the fox prompt, against a same-session control (below). Every
switch is a command-line flag and is off by default, so the stock path is unchanged.

The first claim (2026-12-20), with the preset alone, was **113.2 s instead of 443.1 s (3.91x)** for the fox prompt and
**113.0 s instead of 443.9 s (3.93x)** for a speech prompt; most of this page documents that claim and its method.

## Same-session control (2026-12-21)

The stock command and the fast path as the skill runs it, interleaved in one session, n=3 each: fox prompt, seed
43, 864x480, 5 s, the engine command timed with `/usr/bin/time` (real), the profiler on in both arms as the
production tooling runs. Every repeat of an arm gave the same mp4 and WAV (md5).

| Arm | Runs | Median | vs stock |
|---|---|---:|---:|
| Stock: Turbo-v4 LoRA, 4 NFE (same output as the first claim's control) | 441.29, 441.37, 440.22 s | 441.3 s | 1.00x |
| Fast path, default GEMM tiles: the preset below + `--dit-cache-mb 6144` + `--video-vae-w8a8 fused` | 94.13, 95.06, 94.34 s | 94.3 s | 4.68x |
| Fast path as the skill runs it: the same + `--w8a8-tile 128/64/4/2` | 91.38, 91.46, 91.65 s | **91.5 s** | **4.82x** |

The added flags are in the switch table: `--dit-cache-mb 6144` (md5-identical, peak about 9.8 GB instead of
6.1 GB), the fused int8 video decoder (PSNR 51.9 dB against bf16) and the GEMM tile (md5-identical; both fast-path
arms gave the same mp4 and WAV). The prefetch-overlap fix
of `--w8a8-prefetch`, which landed with the image path, took this command from 102.2 s to 95.8 s before this round
(medians of 3 and 4, same output). Since this round the skill also passes `--w8a8-fc2-split-k 2`: the same mp4 and
WAV (md5), and a timing change within run-to-run variation, so it adds no claim and the figures above stand.

![Wall clock: stock vs earlier fast path vs fast path](img/perf-walltime.svg)

![Fox, stock vs fast path, run one after the other](img/m6-fox-stock-vs-fast.webp)

<sub>AI-generated with MiniMax H3. The two runs were made one after the other on the same machine, not at the same
time. Each timer replays that run's measured wall clock at 40x speed (runs of the first claim). Only the fox prompt
is shown.</sub>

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
path would be 4.24x; the same-session control above is the fairer comparison.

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
| 4-bit streamed text encoder | built locally with `scripts/quantize_text_encoder.py` ([README](../README.md#2-build-the-low-memory-mlx-4-bit-text-encoder)) |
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
| `--video-vae-decoder-only --video-vae-param-cache DIR` | loads the video VAE without its encoder (never used by decode) and stores/reloads the decoder's loaded parameters (cast, channels-last) verbatim | -2.8 s | md5-identical |
| `--audio-extra-steps 1 --audio-extra-context none` | one extra audio-only denoising forward with no video rows | +5.0 s | new audio (see below) |
| `--audio-extra-steps 1 --audio-extra-context draft` | the same forward, with the draft video rows as context | about +15 s | new audio (see below) |
| `--dit-cache-mb 6144` (faster preset) | keeps an MLX buffer cache of up to 6,144 MB during the DiT forwards, so intermediates are recycled instead of freshly allocated | -4.1 s; peak about 9.8 GB | md5-identical |
| `--video-vae-w8a8 fused` instead of `all` (faster preset) | as `all`, plus the norms, bias, residual and Q/K norm + rotary fused around the int8 matrix multiplies | -3.1 s | raw-frame PSNR 51.9 dB vs bf16; WAV identical |
| `--w8a8-tile 128/64/4/2` (as the skill runs it) | one int8 GEMM tile for every W8A8 projection of the DiT | -2.8 s (94.3 -> 91.5 s, same session, n=3) | md5-identical |

"md5-identical" means the MP4 and WAV files have the same md5 as without the switch, at the same seed.

## Audio quality: why the audio-only step

With two steps, speech lost clarity: DNSMOS SIG fell from 3.30 (stock) to 2.58 at seed 43, and from 3.38 to 2.76 at
seed 44. A third full forward restores it but
streaks the video. Instead, `--audio-extra-steps 1` runs one more denoising forward on the audio rows only (491
rows instead of 15,476), between the draft and the full-canvas forward. With `--audio-extra-context none`, no video
rows go in, so it costs about 5 s.

![DNSMOS SIG and OVRL, speech prompt, seeds 43 and 44](img/perf-audio.svg)

Speech prompt, one run per configuration and seed; audio normalised to -23 LUFS for scoring (BAK was not recorded
for the seed-43 runs):

| Seed | Configuration | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | Whisper WER | SyncNet LSE-D (lower is better) | SyncNet LSE-C (higher is better) | SyncNet offset |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | Stock (4 steps) | 3.30 | | 2.62 | | 9.30 | 3.87 | -1 |
| 43 | Earlier fast path (2 steps, no audio step) | 2.58 | | 2.33 | | 9.76 | 3.83 | -1 |
| 43 | Fast path, audio step without video rows | **3.55** | | **3.10** | 0 | 8.97 | 4.64 | -1 |
| 43 | Audio step with draft video rows (about 15 s) | 3.38 | | 2.89 | 0 | 9.30 | 4.46 | -1 |
| 44 | Stock (4 steps) | 3.38 | 3.49 | 2.85 | | | | |
| 44 | Earlier fast path (2 steps, no audio step) | 2.76 | 3.47 | 2.36 | | | | |
| 44 | Fast path, audio step without video rows | **3.55** | 3.26 | **2.84** | 0 | | | -1 |

The extra audio step brings two-step speech up to the stock level: on par at seed 44 (OVRL 2.84 against 2.85, with a
higher speech signal and a lower background score) and above it at seed 43 (OVRL 3.10 against 2.62). Every clip with a
SyncNet offset is at -1 frame. SyncNet's own shifted-audio control moves the offset by about 8 frames, so lip sync is
not worse. WER 0 means Whisper's transcript matches the intended line.

On the fox prompt, which asks for no sound, the audio step changes the ambience to a more tonal, low-frequency
sound. It also nudges the joint video latent: against the same run without the step, the video has a PSNR of
28.8 dB, with the same composition to the eye.

## How quality was judged

Two questions are kept apart:

1. **Damage from a shortcut** (draft canvas, W8A8, int8 decoder, tight decode tiles) is judged against the *same model*
   at full canvas and the same seed. The thresholds are sharpness >= 0.80x, optical-flow motion within 0.5-2x,
   flicker <= 1.5x, a clean eye check at 1:1, and DNSMOS SIG/OVRL no more than 0.2 lower. Examples: the W8A8 DiT
   against the dequantised DiT gives sharpness 1.00x and motion 1.01x on the fox (0.89x and 1.04x on speech). The
   int8 decoder gives a PSNR of 41.3 dB. The bit-identical switches are checked by md5.
2. **The model choice** (pDMD 2-NFE against the stock Turbo-v4 LoRA) is judged by eye and by model scores: DNSMOS
   P.835, Whisper WER and SyncNet LSE-D/LSE-C. It is not judged by pixel ratios against the stock clip. Over two
   seeds, the same stock model changed sharpness by 0.29x and motion by 3.18x from composition alone, and pDMD
   frames the subject closer than Turbo-v4. A single-seed sharpness or motion ratio between two models therefore
   says little.

DNSMOS is a model's estimate of a listening test, not a human MOS. It is defined for speech, so it is reported for
the speech prompt only.

## Method

- **Machine:** Mac mini, Apple M6 (12-core GPU), 24 GB unified memory, MLX 0.32.0. `/usr/bin/time` reports 0 swaps
  for every run.
- **Workload:** 864x480, 5 s, 124 frames plus 5.17 s of stereo audio (15,476 packed rows), seed 43. Two prompts:
  the fox of `examples/int8-turbo-768x448/prompt.txt` (no speech), and one person speaking a short line to camera.
  Only fox media is published.
- **Wall clock:** `real` from `/usr/bin/time -l` around the whole `generate.py` process. It includes model loading,
  the text encoder, the DiT, the VAE decode, the audio decode and the MP4 mux. Peak is macOS's peak memory
  footprint.
- **Profiling:** every run, control and candidate alike, used `--forward-profile-json`. It synchronises the GPU
  around each profiled call, so absolute times include that overhead on both sides. The stage charts come from
  these profiles.
- **Control:** the production command line (Turbo-v4 LoRA, 4 NFE, INT8 DiT) on the same engine build as the fast
  path, with all the new switches off.
- **Claim round:** stock and fast-path runs alternate in one session, 3 of each per prompt. The ratio
  is median(stock) / median(fast path). Repeats of each arm gave md5-identical outputs, so the spread between runs is
  timing only.

## Limits

- **One device, one seed for timing, two prompts.** The switch A/B is one run per switch. The claim is
  n = 3 per prompt. Quality was also checked at a second seed. Other Macs,
  resolutions and durations will differ.
- **Warm caches.** The AdaLN and VAE parameter caches are warm in the fast-path timings. The first run with a preset
  builds them once: about 5.1 s more, about 118.3 s in all, which is 3.74x (fox) and 3.75x (speech). The cache key
  does not depend on the prompt.
- **Profiled timing.** Both sides of the claim ran with the profiler on, as the production tooling does. In an
  unprofiled check (n = 1, fox), the stock control took 429.17 s (about 14 s less than profiled) and the fast path
  114.36 s (about 1 s more), which gives 3.75x.
- **Model scores at n = 1 per seed.** The audio scores come from one speech clip at each of two seeds. The fox audio changes
  character with the audio step. pDMD is a different distillation from Turbo-v4, so clips differ in composition, not
  only in detail.
- **The control does not depend on the engine build.** Re-run on the released engine (the production code, without
  any of the new switches), the control took 441.70 s with output md5-identical to the claim control's.
- **Video quality has no single number.** It is judged by eye and by measured comparisons: the fast path is a
  different sampler, so its frames differ from the stock frames, and a fidelity score against them would measure
  that difference rather than quality.
- **Not the default.** Every switch is opt-in. The stock path and its output are unchanged.

## Voice lines, recording-driven clips and images

These three job types came after the fast path. Their full write-ups, with every switch, the quality gates and the
raw tables, are [docs/audio-jobs.md](audio-jobs.md) and [docs/p-image.md](p-image.md); this section collects the
speed on two Macs:

- an Apple M6 Mac mini with 24 GB, where the DiT blocks are streamed from the SSD;
- an Apple M5 Ultra with 256 GB, where the blocks stay loaded where they fit.

Times are the wall clock of the engine process (`/usr/bin/time -l`), warm page cache and warm caches, median of 3
unless n is given. A job runner around the engine adds its own process start and checks. Every switch is off by
default; the stock commands keep their output (md5) on both Macs.

![Each job on two Macs](img/perf-jobs.svg)

### Voice lines

![A 5.1 s voice line, stock command to recipe](img/perf-voice.svg)

A 5.1 s line (17 characters), seed 2, 4 NFE:

| Route | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| Stock command (BF16 DiT streamed, picture decoded, mp4) | 64.3 / 64.7 s (n=2) | 32.4 s |
| The recipe: `--audio-only`, 4-bit Ref2VA DiT, blocks resident, AdaLN cache, fast text stream, fused kernels, no profiler | **15.45 s** | **6.1 s** |
| The recipe on the BF16 DiT (no 4-bit build) | 39.6 s | |
| The recipe with a W8A8 Ref2VA DiT | 24.8 s streamed, 21.1 s with 8 GB of blocks kept (n=3) | 6.04 s (n=3) |
| 15 s line (63 characters): stock command / recipe | 78.0 s (n=1) / 31.5 s | 42.5 s (n=1) / 11.9 s |
| Five lines in one process (`scripts/generate_worker.py`) against five processes | 123.0 s against 128.6 s | 39.4 s against 45.8 s |

The 4-bit DiT is the fastest route on the 24 GB Mac, where only it stays resident. The W8A8 DiT is fastest on the
M5 Ultra. Quality over four voices, two seeds each: character error rate 0 for BF16 and 4-bit, mean DNSMOS SIG 3.27
and 3.26; the W8A8 line is closer to the BF16 voice (speaker similarity 0.990) than the 4-bit line (0.935; four lines at
seed 3 on the M5 Ultra).

### Recording-driven clips

A 5.15 s English speech recording locked with `--drive-audio`, 480x864, 4 NFE, text-only prompt, seed 7, one run
each unless marked:

| Route | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| Plain command | 511.5 s | 150.3 s (median of 5) |
| Same-output switches (fused kernels, buffer recycling, fast text stream, decoder-only VAE) | 461.7 s | |
| + BF16 blocks resident | does not fit | 80.2 s |
| + int8 fused video VAE decode | 397.3 s | 62.8 s (n=3) |
| W8A8 Ref2VA DiT instead of BF16 | **276.8 s** | **53.7-56.7 s** (four clips) |

A picture + voice reference clip (480x864, streamed, one run each): BF16 479.0 s and W8A8 388.0 s on the M6, 136.2 s
and 124.7 s on the M5 Ultra. All seven scorable locked clips (v0.1 Ref2V Turbo) had SyncNet offset 0.
The MP4 contains the recording (correlation 0.99998).

### Images (P-Image-OSS)

Merged W8A8 store, 8 forwards:

| Job | M6 24 GB (blocks streamed) | M5 Ultra 256 GB (resident) |
|---|---:|---:|
| Text to image, 1024x1024 | **27.4 s** | **6.1 s** |
| Text to image, 2048x2048 | **79.8 s** | **17.4 s** |
| Edit with one picture, 2048x2048 | 272.2 s (before the prefetch fix) | 46.0 s |
| diffusers on PyTorch (MPS, BF16), same Mac | | 5.6-5.9 s per 1K image after a 17.7 s load; 22.3 s per 2K image |
| A 1K picture inside `--batch` | | 3.7 s |

On the M6 the image path was limited by block reads until `--w8a8-prefetch` really overlapped them: 1K went from
43.6 to 27.4 s and 2K from 104.2 to 79.8 s, md5 equal (see [docs/p-image.md](p-image.md)).

### Limits of these numbers

- One Mac of each kind, one prompt per job (four voices for the voice-line quality gate), and n as given in each
  table; several figures are single runs.
- The W8A8 and 4-bit DiTs give a different clip or line for the same seed. Their quality was compared by scores
  (SyncNet, DNSMOS, character error rate, speaker similarity, sharpness) and by eye, not by a fidelity number
  against BF16.
- Engine times only. Through a job runner the same voice line takes longer (process start, checks, the cut of the
  lead-in).

## Reproducing the figures

```bash
python scripts/make_perf_figures.py            # docs/img/perf-*.svg from docs/data/*.json
python scripts/make_perf_figures.py --check    # exit 1 if a chart is out of date
scripts/make_fox_compare.sh STOCK.mp4 445.65 FAST.mp4 113.30   # docs/img/m6-fox-stock-vs-fast.webp
scripts/make_fox_compare.sh examples/m6-24gb-fox-fast/fox-864x480-stock.mp4 441.29 \
  examples/m6-24gb-fox-fast/fox-864x480-fast.mp4 91.46 docs/img/m6-fox-same-session.webp
```

The data files hold every number on this page: `docs/data/m6-fast-path.json` (the fast path, with each run's wall
clock and the profile stage times) and `docs/data/new-job-types.json` (the newer job types).
