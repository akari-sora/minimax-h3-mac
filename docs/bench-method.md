[Home](../README.md) / [Benchmarks](../README.md#tasks) / Benchmarks and method · English · [繁體中文](bench-method.zh-TW.md) · [简体中文](bench-method.zh-CN.md)

# Benchmarks and method

Dates on this page are Taipei time (UTC+8).

Commands on this page run from the repository root.

**Apple M5 Ultra · 256 GB** ran the same fox prompt in **25.10 s** with the fast path and 148.88 s with stock Turbo-v4 (5.93×; v0.2.0, profiler on).
[Both Macs, commands and raw times, and v0.3.0 with the profiler off](fox-benchmark.md) · Warm caches, three runs per arm. The two recipes produce different clips.

## New: 4.8x faster on a 24 GB Apple M6 (fast path, opt-in)

![Fox, same prompt and seed: stock 4-step vs fast path, same session](img/m6-fox-same-session.webp)

<sub>AI-generated with MiniMax H3. Same prompt and seed (43), runs of the same-session control (2026-12-21): the stock
4-step command on the left, the fast path on the right. The runs were made one after the other on the same machine,
not at the same time; each timer replays that run's measured wall clock at 40x speed. With sound:
[stock mp4](../examples/m6-24gb-fox-fast/fox-864x480-stock.mp4), [fast-path mp4](../examples/m6-24gb-fox-fast/fox-864x480-fast.mp4).</sub>

On a Mac mini with an Apple M6 and 24 GB, an 864x480, 5-second clip with stereo audio takes **91.5 s instead of
441.3 s** for the fox prompt: **4.82x**. That is a same-session control (2026-12-21): the stock command and the fast
path interleaved, n=3 each, the engine command timed with `/usr/bin/time` (real), the profiler on in both arms as the
production tooling runs, and every repeat of an arm giving the same output (md5). The fast path here uses the full
fast settings: the two-step [preset](optimizations.md#preset) plus `--dit-cache-mb 6144`, `--video-vae-w8a8 fused` and
`--w8a8-tile 128/64/4/2`, on an engine with the prefetch-overlap fix (94.3 s, 4.68x, without the tile). The [agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx) (h3-colab-skill, branch mac-mlx: it picks the settings and runs the jobs on this engine) has since added
`--w8a8-fc2-split-k 2`: same output, timing within run-to-run variation. Its 6 GB buffer cache raises peak memory to about 10 GB (6.1 GB without it; stock 7.9-8.5
GB).

The first claim (2026-12-20), before the three flags above and the prefetch-overlap fix, was 113.2 s against 443.1 s for the fox prompt (3.91x) and
113.0 s against 443.9 s for a speech prompt (3.93x), n=3 interleaved; there a cold first run took about 118 s and an
unprofiled check gave 3.75x.

![Wall clock: stock vs earlier fast path vs fast path](img/perf-walltime.svg)

## Same-session control (2026-12-21)

The stock command and the fast path with the full fast settings, interleaved in one session, n=3 each: fox prompt, seed
43, 864x480, 5 s, the engine command timed with `/usr/bin/time` (real), the profiler on in both arms as the
production tooling runs. Every repeat of an arm gave the same mp4 and WAV (md5).

| Arm | Runs | Median | vs stock |
|---|---|---:|---:|
| Stock: Turbo-v4 LoRA, 4 NFE (same output as the first claim's control) | 441.29, 441.37, 440.22 s | 441.3 s | 1.00x |
| Fast path, default GEMM tiles: the [preset](optimizations.md#preset) + `--dit-cache-mb 6144` + `--video-vae-w8a8 fused` | 94.13, 95.06, 94.34 s | 94.3 s | 4.68x |
| Fast path, full fast settings: the same + `--w8a8-tile 128/64/4/2` | 91.38, 91.46, 91.65 s | **91.5 s** | **4.82x** |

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

### Other Mac ports of MiniMax-H3

Two other projects publish times for the same clip size on Apple Silicon, and both are worth a look: they cover
ComfyUI workflows, larger memory tiers and quality modes that this fork does not. Each row gives that project's own
published figure, read from its README on 2026-12-21; we have not re-run them.

| Project | Whose number | Chip and memory | Clip | Sampling | Wall time |
|---|---|---|---|---|---|
| [MacOS-H3-Speedrun](https://github.com/EvolvingLMMs-Lab/MacOS-H3-Speedrun) (EvolvingLMMs-Lab; ComfyUI, MLX, SolAttn) | its README | Apple M3 Ultra test machine (512 GB); its 24 GB workflow is not yet verified on a physical 24 GB Mac, as its README says | 864x480, about 5 s | Turbo4, 4 steps | 239.27 s (24 GB workflow), 216.60 s (32 GB, resident), 208.98 s (48/64 GB, BF16-pruned) |
| [ComfyUI-MiniMax-H3-MLX-SolAttn](https://github.com/yshenaw/ComfyUI-MiniMax-H3-MLX-SolAttn) (yshenaw; ComfyUI, MLX, SolAttn) | its README | Apple M3 Ultra test host; its 24 GB preset "has not been run on a physical 24 GB Mac" | 864x480, 124 frames | Turbo4, 4 steps | 239.27 s (24 GB preset; the same figure as the row above) |
| This fork | this repository | Apple M6 Mac mini, 24 GB | 864x480, 124 frames (5.17 s) | pDMD, 2 steps (the first on a 448x256 draft) + 1 audio-only step | 91.5 s (fast path); the stock 4-step Turbo command 441.3 s in the same session |

Different chips and step counts; not a like-for-like speed ratio.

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

---

← Prev: [First video](first-video.md) · Next: [Optimizations](optimizations.md) → · [Troubleshooting](troubleshooting.md)
