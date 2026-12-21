# MiniMax-H3 on a Mac: full precision on a 24 GB MacBook, and a two-step fast path on a 24 GB Apple M6

English | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="A silver-white fox in an autumn forest, made with the fast path on a 24 GB Apple M6"></a>
</p>

<p align="center"><sub>AI-generated with MiniMax H3 · click to play the mp4 with sound · 864x480, 5.17 s, stereo audio ·
<b>91.5 s</b> on a Mac mini with an Apple M6 and 24 GB · <b>4.82x</b> against the stock 4-step command (441.3 s) in the
same session</sub></p>

**Apple M5 Ultra · 256 GB** ran the same fox prompt in **25.10 s** with the fast path and 148.88 s with stock Turbo-v4 (5.93×).
[Both Macs, commands and raw times](docs/fox-benchmark.md) · Warm caches, three runs per arm. The two recipes produce different clips.

> This is a fork of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) (Apache-2.0).
> The upstream project, built largely by the [Argus](https://github.com/lbx154/Argus) agent, runs MiniMax-H3 on Apple
> Silicon with MLX weight streaming. This fork (branch `mac-m6`) runs text, keyframe and reference modes on a 24 GB
> Apple M6 Mac mini (see the Ref2VA note below) and adds an opt-in two-step fast path, voice lines, lip-sync to a
> recording and P-Image-OSS images. The [full-precision path](#the-full-precision-path-upstream-guide) further down is
> the upstream guide, kept up to date.

**Built on:** [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax ·
the MLX weight-streaming runtime of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) ·
the early MLX port by [PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) ·
the calibrated INT8 DiT and MLX Turbo-v4 LoRA by [water1234](https://huggingface.co/water1234) ·
the original Turbo LoRA by [larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) ·
the pDMD 2-NFE LoRA by [pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) ·
the Ref2V Turbo v0.1 LoRA by [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) ·
the 768p Turbo and the Ref2V Turbo v1.0 768p LoRA by [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) ·
[P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) by Pruna AI. Licences and details: [NOTICE](NOTICE).

## Quickstart: the fast path

The fox clip above, on an Apple Silicon Mac with 24 GB of memory. You need Python 3.12 and [Homebrew](https://brew.sh)
for ffmpeg. The weights are under the [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE):
read it before downloading. `hf auth login` is optional; it lifts the rate limit on anonymous downloads. The three
downloads come to about 117 GB, 67 GB of it the BF16 text encoder that the 4-bit one is built from; the two stores you
build add to that.

**Install**

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

**Weights** from their official sources at pinned revisions (this repository mirrors none), then the 4-bit text
encoder and the W8A8 DiT store, built once on your Mac:

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "FL2VA/*" --exclude "FL2VA/transformer/*" --local-dir models/MiniMax-H3
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora
python scripts/quantize_text_encoder.py --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit --bits 4 --group-size 64 --num-layers 50
python scripts/convert_int8_w8a8.py --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --out models/H3-W8A8-hadamard
```

**Generate** `out/fox-fast.mp4` (864x480, 5.17 s, stereo audio):

```bash
mkdir -p out
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --seed 43 --output out/fox-fast.mp4 \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --w8a8-weights models/H3-W8A8-hadamard \
  --turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 1.0 --turbo-lora-alpha 128 \
  --profile quality --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6 \
  --draft-resolution 448x256 --draft-upsample bilinear --audio-extra-steps 1 --audio-extra-context none \
  --resolution 864x480 --duration 5 --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache \
  --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off --fc2-split-k 4 \
  --video-vae-dtype bfloat16 --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache \
  --video-vae-decode-overlap 32 --video-vae-tight-tiles --video-vae-w8a8 fused \
  --video-vae-decoder-only --video-vae-param-cache cache/vae-params \
  --text-encoder-fast-stream --adaln-disk-cache cache/adaln --lora-fused-qkv --sdpa-out-concat \
  --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal --w8a8-prefetch \
  --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16 --require-muxed-mp4
```

<details>
<summary>Which flags the 91.5 s needs, the first run, memory, ffmpeg</summary>

- Every flag above was in the measured 91.5 s runs except `--w8a8-fc2-split-k 2`, which came later (the same mp4 and
  WAV, timing within run-to-run variation). Those runs also passed `--forward-profile-json FILE`: the profiler was on
  in both arms of the control. Drop a flag and it is no longer the measured command.
- The command is the [preset](docs/performance.en.md#preset), which groups the flags by layer, plus
  `--dit-cache-mb 6144`, `--video-vae-w8a8 fused` instead of `all`, `--w8a8-tile 128/64/4/2` and
  `--w8a8-fc2-split-k 2`. What each switch does and saves: [the switches](docs/performance.en.md#the-switches).
- The first run builds the AdaLN and VAE parameter caches in `cache/` and takes about 5 s longer. The cache key
  depends on the preset, not on the prompt, so later runs are warm.
- Peak memory is about 10 GB, most of it the 6 GB buffer cache of `--dit-cache-mb 6144`. Without that flag it is
  6.1 GB and about 4 s slower (one run).
- ffmpeg is taken from `PATH`; `--ffmpeg /path/to/ffmpeg` or `MINIMAX_H3_FFMPEG` picks another one.
- The times are for 864x480 and 5 s. For a clip of your own, change the prompt and the seed.

</details>

> **Ref2VA video can drift sideways.** In a 480×864 test with the same picture, prompt and seed, horizontal
> displacement was −182 px with Comfy-Org v0.1 and −0.2 px with LightX2V v1.0 768p (one clip per adapter).
> Reference inputs, extensions and recording-driven video share this path. To try v1.0 manually, follow the
> [conversion instructions](docs/audio-jobs.md#ref2va-the-v10-768p-adapter) and set `--turbo-lora`.
> The published skill still uses v0.1. Audio-only voice lines also use v0.1.

## New: 4.8x faster on a 24 GB Apple M6 (fast path, opt-in)

![Fox, same prompt and seed: stock 4-step vs fast path, same session](docs/img/m6-fox-same-session.webp)

<sub>AI-generated with MiniMax H3. Same prompt and seed (43), runs of the same-session control (2026-12-21): the stock
4-step command on the left, the fast path on the right. The runs were made one after the other on the same machine,
not at the same time; each timer replays that run's measured wall clock at 40x speed. With sound:
[stock mp4](examples/m6-24gb-fox-fast/fox-864x480-stock.mp4), [fast-path mp4](examples/m6-24gb-fox-fast/fox-864x480-fast.mp4).</sub>

On a Mac mini with an Apple M6 and 24 GB, an 864x480, 5-second clip with stereo audio takes **91.5 s instead of
441.3 s** for the fox prompt: **4.82x**. That is a same-session control (2026-12-21): the stock command and the fast
path interleaved, n=3 each, the engine command timed with `/usr/bin/time` (real), the profiler on in both arms as the
production tooling runs, and every repeat of an arm giving the same output (md5). The fast path here is the command
the skill runs: the two-step preset below plus `--dit-cache-mb 6144`, `--video-vae-w8a8 fused` and
`--w8a8-tile 128/64/4/2`, on an engine with the prefetch-overlap fix (94.3 s, 4.68x, without the tile). The skill has since added
`--w8a8-fc2-split-k 2`: same output, timing within run-to-run variation. Its 6 GB buffer cache raises peak memory to about 10 GB (6.1 GB without it; stock 7.9-8.5
GB).

The first claim (2026-12-20), before the three flags above and the prefetch-overlap fix, was 113.2 s against 443.1 s for the fox prompt (3.91x) and
113.0 s against 443.9 s for a speech prompt (3.93x), n=3 interleaved; there a cold first run took about 118 s and an
unprofiled check gave 3.75x.

**Measured on** an Apple M6 Mac mini with 24 GB (the fast path, the modes and the new jobs) and an Apple M5 Ultra with
256 GB (fast path, voice lines, lip-sync and images). Upstream measured its full-precision and INT8 routes on a 24 GB M4 Pro
MacBook Pro. The fast path has not been measured on M1–M4 chips yet; if you run it, please
[send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml).

![Wall clock: stock vs earlier fast path vs fast path](docs/img/perf-walltime.svg)

### Where the 4.82x comes from

In the same-session control on the 24 GB M6, the stock command took 441.3 s, the fast path 94.3 s with default GEMM tiles and 91.5 s
with `--w8a8-tile 128/64/4/2` (n=3 each, interleaved). Every item below is a command-line switch and off by default.
By what they do to the output, they fall into three groups:

| Group | Switches | Output | Measured |
|---|---|---|---|
| **Bit-identical engineering** | a faster text-encoder stream, an AdaLN disk cache, five LoRA-aware fused Metal kernels, the scheduling of the W8A8 path (next-block prefetch, one int8 GEMM tile for every projection; the W8A8 weights themselves are in the next row), a decoder-only VAE load with a parameter cache, a DiT buffer cache | the same mp4 and WAV (md5) with and without each switch, same seed | the GEMM tile in the same session: 94.3 to 91.5 s (n=3); the others in one-run A/Bs on the two-step path ([switch table](docs/performance.en.md#the-switches)) |
| **Approximations, judged against the same model** | W8A8 DiT weights (int8 weights and activations, Hadamard-rotated), an int8 video VAE decoder, tighter VAE decode tiles | changed within [set limits](docs/performance.en.md#how-quality-was-judged): the W8A8 DiT gives sharpness 1.00x and motion 1.01x on the fox against the dequantised DiT; the fused int8 decoder a raw-frame PSNR of 51.9 dB against bf16; no separate figure for the tiles | the int8 decoder in one-run A/Bs ([switch table](docs/performance.en.md#the-switches)); the W8A8 DiT and the VAE decode tiles not timed alone |
| **Opt-in sampling change** | the pDMD 2-NFE LoRA instead of the 4-step Turbo-v4 LoRA, the first of its two forwards on a 448x256 draft canvas, plus one audio-only step (`--audio-extra-steps 1 --audio-extra-context none`) | a different clip from the same seed (above), judged by model scores (one run per seed) and by eye: speech DNSMOS OVRL 2.84 against 2.85 for stock at seed 44 and 3.10 against 2.62 at seed 43 (2.36 / 2.33 without the audio step); SyncNet offset unchanged (-1 frame), so lip sync is not worse | the audio step: +5.0 s (one run); the two-step sampling not timed apart from the other groups |

How the 4.82x divides between the groups (for example, the stock 4-step command plus the bit-identical switches,
against stock) has not been measured yet, so no share is given here.

![Audio quality: DNSMOS SIG and OVRL](docs/img/perf-audio.svg)

The full preset command, the weights (official links only), the per-switch A/B, the stage breakdown, the quality
method and the limits are in **[docs/performance.en.md](docs/performance.en.md)**. All of it was measured on one
device with one seed for timing; the stock path is unchanged.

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

## New: voice lines, lip-sync to a recording, and images (opt-in)

Three kinds of job the stock command line cannot express. Every switch is off by default, and a command that uses
none of them runs the same code (the stock clip keeps its md5). Times are the engine's wall clock, warm, median of 3
unless noted; a job runner adds its own process start and checks on top.

![Voice lines, recording-driven clips and images on two Macs](docs/img/perf-jobs.svg)

### Voice lines

`--audio-only` renders only the sound of a Ref2VA clip, on a 32x32 canvas, and writes a WAV. `--ref-audio` on its
own gives it the voice of up to three reference recordings. With a 4-bit Ref2VA DiT (built one shard at a time by
`scripts/build_stream_quant.py`) whose blocks stay loaded (`--dit-resident-gb`), a 5.1 s line takes **15.45 s on the
24 GB M6** (64.3-64.7 s with the stock command; peak about 12.7 GB) and **6.1 s on an M5 Ultra** (32.4 s). The 4-bit
DiT scores like BF16 over four voices (character error rate 0, mean DNSMOS SIG 3.26 against 3.27) but changes the
voice slightly (speaker similarity 0.91 to the BF16 line at the same seed, one line). `scripts/generate_worker.py` runs several
lines in one process: a batch of five took 14 % less on the M5 Ultra, every WAV identical to its single run.

### Lip-sync to a recording

`--drive-audio FILE` locks a recording (speech or singing) into the clip's own audio rows: they are clean at every
forward and never stepped, and the mp4's sound is the recording itself (correlation 0.99998). The picture is
generated to match it. Measured with the v0.1 Ref2V Turbo adapter (see the Ref2VA note at the top): all seven scorable
locked clips had SyncNet offset 0. In all five text-only pairs the locked clip scored higher
than the unlocked control's picture with the recording muxed in (confidence 5.81-5.98 against 4.74-5.48). A 5 s
480x864 clip takes **276.8 s on the M6** with a W8A8 Ref2VA DiT (404.9 s with BF16; one run each) and **53.7-56.7 s on the M5
Ultra** (62.8 s with BF16 resident). The W8A8 DiT gives another clip for the same seed with similar scores (SyncNet
4.89 against 5.10 over four clips on the M5 Ultra, 6.33 against 6.05 on the M6; sharpness alike).

### Images with P-Image-OSS

`python -m minimax_h3_mlx.image_cli` runs Pruna AI's [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS), an
image model built on MiniMax-H3, on this engine: text to image, and editing with 1 to 8 input pictures. A 1024x1024
image takes **27.4 s on the M6** and **6.1 s on the M5 Ultra**; 2048x2048 takes **79.8 s** and **17.4 s** (merged
W8A8 store). On the same M5 Ultra, diffusers on PyTorch (MPS, BF16) takes 5.6-5.9 s per 1K image after a 17.7 s load
and 22.3 s per 2K image. `--batch` runs several pictures in one process (a 1K picture in a batch: 3.7 s), each PNG
byte-identical to its single run.

![P-Image-OSS: text to image and edits](docs/img/p-image-samples.jpg)

<sub>AI-generated with P-Image-OSS on this engine: a fox in snow (text to image), the same fox with a red scarf
(an edit), the fox wearing the hat of picture 4 (a two-picture edit), and the hat (text to image).</sub>

Weights (official links only; this repository mirrors none):

| Job | Weights | Licence |
|---|---|---|
| Voice lines, lip-sync | MiniMax-H3 Ref2VA transformer ([MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)) and a Ref2V Turbo 4-step LoRA converted with `scripts/convert_comfy_lora_to_mlx.py`: v1.0 768p by LightX2V ([lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)) for video, v0.1 by Comfy-Org ([Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)) for voice lines; a 4-bit store you build with `scripts/build_stream_quant.py` (about 25 GB) or a W8A8 store with `scripts/convert_int8_w8a8.py` (about 18 GB) | MiniMax H3 Community License |
| Images | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) and its LoRA in [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy), pinned in `minimax_h3_mlx/p_image_assets.json` and fetched with `scripts/fetch_p_image.py` (about 15 GB); optionally a merged W8A8 store from `scripts/build_p_image_w8a8.py` | MiniMax H3 Community License; the text encoder's Qwen3-VL-4B parts Apache-2.0 |

Switches, recipes, quality gates and every measurement: [docs/audio-jobs.md](docs/audio-jobs.md),
[docs/p-image.md](docs/p-image.md), and the performance page [docs/performance.en.md](docs/performance.en.md#voice-lines-recording-driven-clips-and-images).

## Text, keyframe and reference modes on a 24 GB Apple M6 Mac mini (branch `mac-m6`)

| Text → video + audio | First frame → video + audio (I2VA) | First + last frame → video + audio (FL2VA) |
|:---:|:---:|:---:|
| ![Text to video](docs/img/m6-24gb-fox-t2va.webp) | ![I2VA](docs/img/m6-24gb-fox-i2va.webp) | ![FL2VA](docs/img/m6-24gb-fox-fl2va.webp) |
| 8 NFE, 650 s, 13.2 GB peak | 4 NFE, 392 s, 12.9 GB peak | 4 NFE, 415 s, 12.9 GB peak |

768x448, 5.17 s at 24 fps with stereo audio, INT8 DiT + native MLX Turbo, on a Mac mini with an Apple M6 and 24 GB
(previews are cropped, silent loops; the [MP4s with sound, prompts and commands](examples/m6-24gb-fox/) are full size).
The keyframes of the two keyframe clips are the first and last frame of the text clip:

![Keyframes and generated frames](docs/img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>Left to right: keyframe given as first frame, generated frame 0 (PSNR 30.0 dB), generated frame 123 (PSNR 31.3 dB), keyframe given as last frame.</sub>

Upstream already had the keyframe modes (I2VA / FL2VA) and could load the Ref2VA weights. This branch fixes the
keyframe path so that it runs in 24 GB and adds the request path for Ref2VA's reference pictures, voice and video and
for continuing a clip (see the Ref2VA note at the top). On the M6 the same INT8 recipe takes 650 s, against 1,378 s on
the M4 Pro below (2.1x):

![Wall clock and peak memory of each mode on the M6](docs/img/m6-24gb-modes.svg)

Measurements, flags and what each fix was: [docs/apple-m6-24gb.md](docs/apple-m6-24gb.md).

## FAQ

**Is it faster only because of fewer steps?** Not only. Part of the speed is the opt-in two-step sampling; part is
engineering that keeps the output bit-identical (same md5) or changes it within measured limits. See
[Where the 4.82x comes from](#where-the-482x-comes-from); how the 4.82x divides between them has not been measured
yet. The two-step clips are checked with DNSMOS (speech quality), SyncNet (lip sync), Whisper speech recognition (the
spoken words) and by eye against the stock clip of the same seed, as in the side-by-side above.

**Why dense attention, not SolAttn?** SolAttn is what the two ComfyUI ports in the table above use. This fork has kept
exact dense attention so far, so that every engineering switch can be checked by md5 against the output without it.
The benchmarks here use dense attention throughout. Experiments with int8 and sparse attention are outside these results.

**Does it run on M1-M4?** MLX runs on any Apple Silicon Mac, so the fast path should work on an M1-M4 Mac with 24 GB
or more, but we have not tested it there (upstream measured its full-precision and INT8 routes on a 24 GB M4 Pro).
If you try it, please [send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml).

**How is this developed and verified?** With AI coding agents, as upstream was built largely by the Argus agent. The
checks are fixed: the 4.82x (24 GB M6) comes from a same-session control (stock and fast path interleaved, n=3 each);
every switch called bit-identical passes an md5 gate (the same mp4 and WAV with and without it); audio and lip sync are
scored with DNSMOS, SyncNet and Whisper; and before each push a separate verifier agent, not the one that wrote the
change, checks the diff and its claims. Single-run figures, such as the per-switch A/B, are labelled as such.

# The full-precision path (upstream guide)

The rest of this README is the upstream guide, kept up to date: the original BF16 DiT and text encoder on a 24 GB M4
Pro MacBook Pro (about 48 minutes for a 1344x768 clip), then the calibrated INT8 route. For the fast path, see the
[Quickstart](#quickstart-the-fast-path).

> **No cloud GPU and no 80 GB discrete VRAM required.** With MLX weight streaming, this project runs the original MiniMax-H3 BF16 DiT and BF16 text encoder on a **24 GB Apple M4 Pro MacBook Pro**, producing 1344×768 video with stereo audio entirely on-device.

## Proven end-to-end on a real MacBook

The full pipeline was measured on:

- **Device:** MacBook Pro (`Mac16,8`)
- **Chip:** Apple M4 Pro, 14-core CPU
- **Unified memory:** 24 GB
- **DiT:** original upstream MiniMax-H3 BF16, approximately 62 GiB
- **Text encoder:** original upstream full-precision BF16 weights
- **Turbo:** LightX2V MiniMax-H3-Turbo v1.0 4-step 768p, BF16
- **Output:** 1344×768, 124 frames, 24 FPS, 5.17 seconds of stereo audio
- **End-to-end time:** **47 minutes 58.7 seconds**
- **Measured peak memory footprint:** approximately **15.8 GB**

### Actual generated result

**Prompt:**

```text
A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement
```

- **[Watch or download the generated 1344×768 video](examples/bf16-turbo-768p/output-bf16-turbo-1344x768-5s.mp4)**
- [Prompt text file](examples/bf16-turbo-768p/prompt.txt)
- Video SHA256: `b52a18e32f58fdfa387798e7cc1425bcb14f795797ec7168323b479e7bd49c85`

The MP4 already contains H.264 video and AAC stereo audio; no separate WAV is required.

---

## What does “full-precision” mean here?

This project supports two deployment routes.

### 1. Original BF16 route

This is the quality-oriented route highlighted in this README:

- The DiT uses the **original BF16 weights published upstream** by MiniMax;
- The text encoder uses the **original upstream BF16 weights**;
- the Turbo LoRA stays BF16 and is neither merged nor requantized;
- the VAEs use the upstream weights;
- attention uses exact dense attention, without a sparse approximation;
- no DiT blocks are skipped, no low-bit reconstruction is introduced, and block execution order is unchanged.

MiniMax-H3 consumes `hidden_states[50]` from its conditioner. The text encoder therefore executes exactly the first 50 layers required by H3 and returns the state before the final norm. The remaining 14 language-model layers are not part of H3 conditioning; executing them would change the conditioning semantics rather than improve precision.

### 2. Calibrated INT8 route

If disk footprint and linear-layer speed matter more, you can use the Argus calibrated INT8 DiT:

- the text encoder can still use the original BF16 weights by default;
- only the DiT changes to calibrated INT8;
- Turbo remains BF16;
- low-memory streamed execution remains available.

---

## How does a 24 GB Mac run a 62 GiB BF16 model?

The key is not to place the complete model in memory. Only the weights required by the current computation remain resident.

### Streamed text encoder

1. Load the BF16 embedding transiently and produce the initial hidden states;
2. release the embedding immediately;
3. keep one reusable decoder-layer slot;
4. load and execute the 50 layers required by H3 one at a time;
5. call `mx.eval()` before releasing each layer’s weights;
6. release the complete text encoder after producing the conditioning, then load the DiT stage.

### Streamed DiT

Each of the 50 original BF16 DiT blocks is approximately 1.29 GB. By default, two adjacent blocks are resident at a time:

```text
1.72 GB static DiT weights
+ 2 × 1.29 GB active BF16 blocks
+ current activations, attention workspace, and Metal buffers
```

Blocks still execute in strict sequence. Once the current group has finished and materialized, it is released before the next group is loaded. Total model size primarily affects disk space and I/O volume rather than peak unified-memory residency.

---

# Full deployment guide: BF16 DiT + BF16 encoder + 768p Turbo

## 1. Install

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
```

`requirements.txt` matches `pyproject.toml`: MLX, mlx-vlm, numpy, Pillow, safetensors, huggingface_hub, transformers and
opencc-python-reimplemented 0.1.7 (Apache-2.0, turns Traditional Chinese voice-line text into Simplified Chinese).

Install and authenticate the Hugging Face CLI:

```bash
pip install -U huggingface_hub
hf auth login
```

Review and accept the [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before downloading or running the upstream assets.

## 2. Download common assets and the BF16 text encoder

```bash
mkdir -p models

hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/*" \
  --exclude "FL2VA/transformer/*" \
  --local-dir models/MiniMax-H3
```

This downloads the tokenizer, processor, original BF16 text encoder, Video VAE, and Audio VAE.

## 3. Download the original BF16 DiT

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/transformer/**" \
  --local-dir models/MiniMax-H3
```

The BF16 transformer occupies about 62 GiB on disk, but it does not need to be resident in unified memory as a whole.

## 4. Download the LightX2V 768p BF16 Turbo adapter

```bash
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --revision e6346777701aa2b64d42ed058cdd71ae00e7cd52 \
  --local-dir models/Minimax-h3-Turbo-v1.0-4step-768p-bf16
```

Pinned artifact information:

- Size: `1,383,677,808` bytes
- SHA256: `1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c`
- Rank: 128
- Alpha: 128, read automatically from safetensors metadata
- Recommended NFE: 4
- Video sigma shift: 6
- Audio sigma shift: 3

## 5. Run a minimal smoke test first

Confirm model paths, memory behavior, and MP4 muxing before starting the production run:

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A red panda waves from a tiny stage" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 64x64 \
  --duration 1 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --output out/bf16-smoke.mp4
```

## 6. Generate a five-second 1344×768 video

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 1344x768 \
  --duration 5 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --forward-profile-json profiles/bf16-turbo-1344x768-5s.json \
  --output out/bf16-turbo-1344x768-5s.mp4
```

### Important arguments

- `--steps 5`: five sigma-grid points, corresponding to **four DiT forwards / 4 NFE**;
- `--sigma-shift-video 6 --sigma-shift-audio 3`: the published LightX2V 768p Turbo schedule;
- `--stream-block-group-size 2`: retain two BF16 DiT blocks, approximately 2.58 GB, at a time;
- `--no-block-cache`: disable approximate residual caching and preserve complete computation;
- `--memory-limit-gb 24`: the setting used for the measured 24 GB M4 Pro run;
- `--turbo-lora-alpha 128` is unnecessary because alpha is read from metadata, though passing it explicitly is equivalent.

## 7. Run in the background and monitor progress

```bash
nohup caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "your prompt" \
  ...other arguments... \
  > generate.log 2>&1 &

echo $! > generate.pid
```

Watch progress:

```bash
tail -f generate.log
```

Typical output:

```text
text encoder: full-precision weights, streaming 50 layers
loaded 34 static tensors (1.72 GB, BF16/full-precision)
main blocks stream lazily in groups of 2
step 1/4 ...
step 2/4 ...
step 3/4 ...
step 4/4 ...
wrote ...mp4
```

Validate the generated file:

```bash
ffmpeg -v error -i out/bf16-turbo-1344x768-5s.mp4 -f null -
```

No error output means the complete video and audio streams decoded successfully.

---

# Measured performance on a 24 GB M4 Pro

The measured run produced 1344×768 output with 124 frames at 24 FPS and 5.17 seconds of stereo audio:

| Stage | Measured time |
|---|---:|
| BF16 text encoder | 30.5 s |
| DiT step 1 | 610.7 s |
| DiT step 2 | 599.9 s |
| DiT step 3 | 593.0 s |
| DiT step 4 | 600.9 s |
| All four DiT steps | 2,404.5 s (40 min 4.5 s) |
| Video VAE decode | 427.4 s (7 min 7.4 s) |
| Audio VAE decode | 1.8 s |
| MP4 mux | 2.1 s |
| **End-to-end** | **2,878.7 s (47 min 58.7 s)** |

Additional measurements:

- Mean DiT forward time: **601.1 seconds**;
- peak memory footprint: approximately **15.8 GB**;
- maximum RSS: approximately **6.9 GB**, while Metal/IOSurface memory follows different accounting;
- attention: approximately **50.1%** of non-overlapping profiled time;
- linear projections: approximately **29.6%**;
- model loading: only approximately **0.6%**;
- output: 1344×768 H.264 with 32 kHz stereo AAC, fully decode-validated.

At 768p, exact dense attention and BF16 linear computation dominate runtime, not storage loading. Increasing block-group residency can reduce some switching overhead, but it cannot execute dependent transformer blocks in parallel.

Actual runtime varies with prompt length, chip model, thermals, storage, and background load.

---

# Smaller and faster: Argus calibrated INT8 + native MLX Turbo

In addition to the original BF16 route above, this repository supports and has measured the following complete configuration:

- **DiT:** [`water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8`](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8);
- **Turbo:** [`water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX`](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX);
- **Text encoder:** truncated to the 50 layers actually consumed by H3 and streamed layer by layer in MLX 4-bit;
- **VAEs, tokenizer, and processor:** the official MiniMax-H3 FL2VA assets.

The Turbo repository is our published **native BF16 MLX streaming directory**, not an on-the-fly conversion. It is neither merged into nor requantized with the INT8 DiT. It preserves all 518 BF16 tensors and 259 LoRA pairs from the Larry v4-step600 EMA adapter, records `alpha=rank`, and splits the weights into 53 component-level shards.

## 1. Download the Argus INT8 DiT and native MLX Turbo

```bash
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8

hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

To use a Hugging Face mirror, set it before downloading:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

The DiT uses group-size-32 MLX affine INT8 for 254 linear layers while retaining four sensitivity-selected projections in BF16. Its effective files occupy approximately 37.8 GB in decimal units and do not include the text encoder or VAEs.

## 2. Build the low-memory MLX 4-bit text encoder

If the text encoder has not been converted yet:

```bash
python scripts/quantize_text_encoder.py \
  --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit \
  --bits 4 \
  --group-size 64 \
  --num-layers 50
```

The streaming route dequantizes only the embedding rows needed by the prompt and then loads the 50 decoder layers one at a time. It never expands the complete quantized vocabulary table or keeps the complete text encoder resident.

## 3. Production INT8 + native MLX Turbo command

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A luminous silver-white fox runs gracefully through an ancient enchanted autumn forest at blue hour, glowing fireflies spiral between moss-covered trees, golden leaves drift slowly through soft volumetric moonlight, cinematic low-angle tracking shot, shallow depth of field, exquisite detailed fur, magical realism, rich teal and amber color grading, smooth coherent natural motion, atmospheric and elegant, no text, no watermark" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --turbo-lora-scale 1.0 \
  --profile quality \
  --low-memory \
  --stream-blocks \
  --resolution 768x448 \
  --duration 5 \
  --steps 9 \
  --seed 42 \
  --memory-pressure-guard \
  --no-block-cache \
  --dense-dequant-profile off \
  --require-muxed-mp4 \
  --forward-profile-json profiles/int8-turbo-768x448-5s.json \
  --output out/int8-turbo-768x448-5s.mp4
```

`--steps 9` produces eight DiT forwards. The native MLX adapter records each component's rank and alpha, so **do not pass** `--turbo-lora-alpha`; the runtime keeps the BF16 LoRA update separate from the INT8 base.

## 4. Measured result on the 24 GB M4 Pro

The command above completed end to end on the same 24 GB M4 Pro MacBook Pro:

| Item | Measured result |
|---|---:|
| Resolution and frames | 768×448, 124 frames, 24 FPS |
| Media duration | 5.1667 s video; 5.152 s stereo audio |
| Text encoder | 23.4 s |
| AdaLN cache | 3.4 s |
| DiT | 8 NFE, mean 154.3 s/NFE |
| **End-to-end** | **1,378.0 s (approximately 23 minutes)** |
| Maximum RSS | **approximately 12.0 GB** |
| Output | H.264 + 32 kHz stereo AAC |

- **[Watch or download the INT8 + MLX Turbo result](examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [View the six-frame contact sheet](examples/int8-turbo-768x448/contact-sheet.jpg)
- [Prompt text file](examples/int8-turbo-768x448/prompt.txt)
- Video SHA256: `9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

The output passed a complete ffmpeg video/audio decode. Its AAC stream is active, non-silent, 32 kHz stereo. This calibrated INT8 release is a measured quality candidate, not a claim of mathematically lossless quantization.

### More measured INT8 + MLX Turbo videos

- **[Nai Long vs. Ultraman Belial: watch or download the 480×864 vertical video](examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [Six-frame contact sheet](examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [Full prompt](examples/nailong-vs-belial-480x864/prompt.txt)
- Configuration: full BF16 text encoder, Argus INT8 DiT, native MLX BF16 Turbo, 4 NFE, 480×864, 6.575-second H.264 + AAC
- SHA256: `9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

## 5. Reproducible Turbo conversion tool

Normally, download `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` directly. To revalidate and package the original Larry release yourself:

```bash
python scripts/convert_turbo_lora_to_mlx.py \
  --source /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json \
  --output-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --source-repo larryvrh/MiniMax-H3-Turbo-Lora \
  --source-revision 43a74557ac3f6539db8e0f2a959d03feb7a81480
```

Conversion changes only the MLX packaging and index layout; it does not change the BF16 tensor values.

---

# Project and model links

- Argus Agent: <https://github.com/lbx154/Argus>
- Upstream project: <https://github.com/Argus-AiTeam/minimax-h3-mac>
- Upstream MiniMax-H3: <https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus calibrated MLX INT8 DiT: <https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus native MLX BF16 Turbo: <https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p, and the Ref2V Turbo 4-step v1.0 768p LoRA (reference-mode video): <https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Original Larry Turbo LoRA release: <https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA (fast path): <https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA (voice lines): <https://huggingface.co/Comfy-Org/MiniMax-H3>
- P-Image-OSS by Pruna AI (images): <https://huggingface.co/PrunaAI/P-Image-OSS>, LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B (P-Image-OSS text encoder base): <https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

---

# Acknowledgements

This project builds on the work of the following projects and teams:

- **Argus:** autonomously completed most of the code adaptation, experiments, validation, and documentation in this repository: <https://github.com/lbx154/Argus>
- **Argus-AiTeam:** repository maintenance and continued Apple Silicon optimization: <https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI:** the MiniMax-H3 model, architecture, and official base weights: <https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork:** the early MiniMax-H3 MLX port and community foundation that provided an important basis for this Mac localization: <https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI:** P-Image-OSS, the image model the image path runs: <https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org:** the Ref2V Turbo v0.1 LoRA used for voice lines: <https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V:** the 768p Turbo and the Ref2V Turbo 4-step v1.0 768p LoRA used for reference-mode video: <https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers** (the P-Image-OSS reference pipeline) and **mlx-vlm** (the Qwen3-VL text encoders in MLX).

Powered by MiniMax H3.

---

## Important notes

- MiniMax-H3 weights remain subject to the upstream license;
- generating five seconds at 1344×768 took nearly 48 minutes on the measured 24 GB M4 Pro and is not real-time inference;
- the open-source path currently uses dense attention because MiniMax’s sparse-attention implementation was not released with the weights;
- “full BF16” means inference uses the original upstream BF16 DiT/text-encoder weights and the complete H3 computation path. It does not alter or bypass the architecture defined by the upstream model.

**A 24 GB MacBook Pro can now run MiniMax-H3 locally, end to end.**

---

# License

- **Code:** Apache-2.0, see [LICENSE](LICENSE). The upstream code is by Argus-AiTeam and its contributors; every file
  this fork added, modified or deleted is listed in [MODIFICATIONS.md](MODIFICATIONS.md).
- **Model weights:** this repository contains no weights; every link points to the official source. MiniMax-H3 is under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), and so are its
  "Model Derivatives" as that licence defines them (such as the INT8 DiT, the Turbo and pDMD LoRAs and the W8A8 store
  you build), in addition to any licence of their own (the pDMD LoRA, for example, is tagged Apache-2.0). P-Image-OSS by Pruna AI
  and the Ref2V Turbo LoRAs (Comfy-Org v0.1, LightX2V v1.0 768p) are under the same MiniMax licence; P-Image-OSS's text encoder is also based on
  Qwen3-VL-4B, whose parts are under Apache-2.0. That licence
  applies only in its "Applicable Territory", which excludes the European Union, the United Kingdom, the Republic of
  Korea and the United States of America. It includes an Acceptable Use Policy. Read it before downloading.
- **Outputs:** the Acceptable Use Policy requires clearly and prominently disclosing machine-generated content shared
  in public. Every clip and frame in this repository is AI-generated with MiniMax H3, and the pictures are
  AI-generated with P-Image-OSS.
- See [NOTICE](NOTICE) for the required notice and attribution.
