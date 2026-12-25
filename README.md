# MiniMax-H3 for Mac

English | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Generate video with stereo sound locally on Apple Silicon. [v0.3.0 release](https://github.com/akari-sora/minimax-h3-mac/releases/tag/v0.3.0)

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="A silver-white fox in an autumn forest, made with the fast path on a 24 GB Apple M6"></a>
</p>

<p align="center"><sub>AI-generated with MiniMax H3 · Silent preview · 864×480 · 5.17 s<br>
<a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><strong>Play with sound</strong></a> · <a href="https://github.com/akari-sora/minimax-h3-mac/raw/refs/heads/mac-m6/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">Download the stereo MP4</a> · <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">File page</a> ·
<a href="examples/m6-24gb-fox-fast/SHA256SUMS">SHA-256</a></sub></p>

## Speed

| Mac | Stock 4-step command | Fast path (opt-in), v0.3.0 | Stock / fast |
|---|---:|---:|---:|
| Apple M6 Mac mini, 24 GB | 427.8 s | **85.2 s** | 5.0× |
| Apple M5 Ultra, 256 GB | 118.9 s | **18.2 s** | 6.5× |

The fox clip is 864×480 with 5.17 s of stereo audio (seed 43). Each row gives the median of three interleaved runs per configuration on that Mac, 2026-12-22, after one warm-up each and with the profiler off; the M6 reads the weights from disk in every run. The two-step pDMD recipe uses INT8 and W8A8 weights and is lossy relative to stock: even with the same seed, it produces a different clip. We have no comparable timings for M1–M4 chips or Macs with less than 24 GB. [Raw runs, commands and checksums](docs/fox-benchmark.md) · [where the speed comes from](docs/optimizations.md) · [quality checks](docs/quality.md)

**Same Mac as [vpipe](https://github.com/tgo-app-dev/vpipe):** <!-- gen:compare-vpipe -->on one Apple M5 Ultra (256 GB; this prompt, one session, median of 3 runs each), our v0.3.0 fast path (lossy) took 18.19 s; our adaptation of vpipe's pi-H3 graph took 29.21 s without its int8 switch (D) and 23.12 s with it (D8, the closer comparison on an M5; lossy per vpipe's docs). Weights and samplers differ, so the pictures do too: [method, memory and caveats](docs/compare-vpipe.md).<!-- /gen:compare-vpipe -->

## Before you start

- **Disk:** about 117 GB of downloads for the fast path, 0.8 GB more for the `clean-24gb` preset, plus two stores built locally ([Choose a Mac](docs/start.md)).
- **Memory:** measured on 24 GB; the fast path peaks at about 10 GB (6.1 GB without its 6 GB buffer cache).
- **Model licence:** the weights are under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE), which applies only in its Applicable Territory (it excludes the EU, the UK, the Republic of Korea and the USA) and requires AI-generated media shared in public to be disclosed as such. [Its obligations in short](docs/credits.md#license). This repository contains no weights.
- **Code:** Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE), [changes from upstream](MODIFICATIONS.md)).

## Quickstart: the fast path

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

Then accept the model licence, download the weights and build the two stores ([Install](docs/install.md)), and make a clip. The quick preset:

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

It can leave small black dots and dark strokes on a face. For a clip with people use the other preset, which takes longer and needs 0.8 GB more ([which preset for what](docs/first-video.md#clips-with-faces)):

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

`--print-argv` prints a preset's full command; the quick one's is on [Your first video](docs/first-video.md). A clip that starts from a picture needs [other flags](docs/quality.md#clips-that-start-from-a-picture).

## Tasks

| I want to | Pages |
|---|---|
| Use ComfyUI | [Six workflows](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac) · GPL-3.0 · [engine pin](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/pin.json) |
| Make my first video | [Choose a Mac](docs/start.md) → [Install](docs/install.md) → [First video](docs/first-video.md) |
| See the numbers | [Benchmarks and method](docs/bench-method.md) · [Optimizations](docs/optimizations.md) · [Quality](docs/quality.md) |
| Animate keyframes, use references | [Keyframes](docs/keyframes.md) · [References and extend](docs/references.md) |
| Make voice lines, lip-sync | [Voice lines](docs/voice.md) · [Lip-sync](docs/lip-sync.md) |
| Make or edit images | [Images](docs/image.md) · [Image edits](docs/image-edit.md) |
| Run full precision, INT8, conversions | [Full precision (BF16)](docs/bf16.md) · [INT8 route](docs/int8.md) · [Conversion tools](docs/conversion.md) |
| Fix a problem, see credits | [Troubleshooting](docs/troubleshooting.md) · [Credits and licence](docs/credits.md) |

An AI agent can set this up for you: [h3-colab-skill, branch mac-mlx](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)
installs the engine and its weights and runs video, voice-line, lip-sync and image jobs on it.

**Known issue:** reference-mode video (Ref2VA) with the default v0.1 Ref2V Turbo adapter can drift sideways; the v1.0
768p adapter is optional and has limits of its own. See [References and extend](docs/references.md).

## Report

[Send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml) ·
[report a bug](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml) ·
[troubleshooting](docs/troubleshooting.md)

## About this fork

A fork of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) (Apache-2.0), developed
with AI coding agents. It fixes the upstream keyframe modes so they run in 24 GB and adds an opt-in two-step fast path,
reference inputs (Ref2VA), voice lines, lip-sync to a recording and P-Image-OSS images; the upstream full-precision
guide lives on in [Full precision (BF16)](docs/bf16.md). Links into the old single-page README: [Moved sections](docs/moved.md).

**Built on:** [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax ·
the MLX weight-streaming runtime of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) ·
the early MLX port by [PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) ·
the calibrated INT8 DiT and MLX Turbo-v4 LoRA by [water1234](https://huggingface.co/water1234) ·
the original Turbo LoRA by [larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) ·
the pDMD 2-NFE LoRA by [pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) ·
the Ref2V Turbo v0.1 LoRA by [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) ·
the 768p Turbo, the Ref2V Turbo v1.0 768p and the FL2V Turbo v1.3 768p LoRA by [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) ·
[P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) by Pruna AI. Licences and details: [NOTICE](NOTICE).
