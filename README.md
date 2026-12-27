# MiniMax-H3 for Mac

English | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Generate video with stereo sound locally on Apple Silicon. [v0.4.0 release](https://github.com/akari-sora/minimax-h3-mac/releases/tag/v0.4.0)

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="A silver-white fox in an autumn forest, made with the fast path on a 24 GB Apple M6"></a>
</p>

<p align="center"><sub>AI-generated with MiniMax H3 · Silent preview · 864×480 · 5.17 s<br>
<a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><strong>Play with sound</strong></a> · <a href="https://github.com/akari-sora/minimax-h3-mac/raw/refs/heads/mac-m6/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">Download the stereo MP4</a> · <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">File page</a> ·
<a href="examples/m6-24gb-fox-fast/SHA256SUMS">SHA-256</a></sub></p>

## Speed

| Mac | Session | Stock 4-step command | `fast-24gb`: quick | `clean-24gb`: clean faces |
|---|---|---:|---:|---:|
| M6, 24 GB | 2026-12-22, v0.3.0 | 427.8 s | **85.2 s** (5.0×) | – |
| M6, 24 GB | 2026-12-25, v0.4.0 | – | 84.5 s | **132 s** |
| M5 Ultra, 256 GB | 2026-12-22, v0.3.0 | 118.9 s | **18.2 s** (6.5×) | – |
| M5 Ultra, 256 GB | 2026-12-26, v0.4.0 | – | 19.1 s | **27.7 s** |

Each row is one session: compare times only within a row; 5.0× and 6.5× are against that row's stock command. The later M5 Ultra session was slower with v0.3.0 too. Medians of three runs in turn after a warm-up, profiler off, for the fox clip: 864×480, 5.17 s of stereo audio, seed 43. Both presets are lossy: the same seed gives a different clip than stock. We have no comparable timings for M1–M4 chips or Macs with less than 24 GB. [Raw runs, commands and checksums](docs/fox-benchmark.md)

**Same Mac as [vpipe](https://github.com/tgo-app-dev/vpipe):** <!-- gen:compare-vpipe -->on one Apple M5 Ultra (256 GB; this prompt, one session, median of 3 runs each), our v0.3.0 fast path (lossy) took 18.19 s; our adaptation of vpipe's pi-H3 graph took 29.21 s without its int8 switch (D) and 23.12 s with it (D8, the closer comparison on an M5; lossy per vpipe's docs). Weights and samplers differ, so the pictures do too: [method, memory and caveats](docs/compare-vpipe.md).<!-- /gen:compare-vpipe -->

## Before you start

- **Disk and memory:** about 117 GB of downloads (0.8 GB more for `clean-24gb`) and two stores built locally; measured on 24 GB, with a peak of about 10 GB ([Choose a Mac](docs/start.md)).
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

## How it fits together

This repository is the engine. Two other projects run it and name the engine version they use:

- **[ComfyUI nodes](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac)** (GPL-3.0): six workflows, run through the skill
- **[Agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)** (h3-colab-skill, MIT): installs engine and weights, and runs the jobs from the command line, a web page on your Mac or an AI agent

[Architecture](docs/architecture.md): from prompt to clip in one picture, every module in one line, what the presets switch on. [Scripts](scripts/README.md): the few you need, and the others.

## Tasks

| I want to | Pages |
|---|---|
| Make my first video | [Choose a Mac](docs/start.md) → [Install](docs/install.md) → [First video](docs/first-video.md) · [several in a row](docs/clip-worker.md) |
| See the numbers | [Benchmarks and method](docs/bench-method.md) · [Optimizations](docs/optimizations.md) · [Quality](docs/quality.md) |
| Animate keyframes, use references | [Keyframes](docs/keyframes.md) · [References and extend](docs/references.md) (known issue: sideways drift) · [video modes on 24 GB](docs/apple-m6-24gb.md) |
| Make voice lines, lip-sync | [Voice lines](docs/voice.md) · [Lip-sync](docs/lip-sync.md) · [switches](docs/audio-jobs.md) |
| Make or edit images | [Images](docs/image.md) · [Image edits](docs/image-edit.md) · [switches](docs/p-image.md) |
| Run full precision, INT8, conversions | [Full precision (BF16)](docs/bf16.md) · [INT8 route](docs/int8.md) · [Conversion tools](docs/conversion.md) · [Community models](docs/community-models.md) |
| Fix a problem, see credits | [Troubleshooting](docs/troubleshooting.md) · [Credits and licence](docs/credits.md) |

## Report

[Send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml) · [report a bug](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml)

## About this fork

A fork of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) (Apache-2.0), developed with AI coding agents. It fixes the
upstream keyframe modes for 24 GB and adds the fast path and the other jobs above. The upstream guide: [Full precision (BF16)](docs/bf16.md). Old README links: [Moved sections](docs/moved.md).

**Built on:** [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax ·
the MLX weight-streaming runtime of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) ·
the early MLX port by [PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) ·
the calibrated INT8 DiT and MLX Turbo-v4 LoRA by [water1234](https://huggingface.co/water1234) ·
the original Turbo LoRA by [larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) ·
the pDMD 2-NFE LoRA by [pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) ·
the Ref2V Turbo v0.1 LoRA by [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) ·
the 768p Turbo, the Ref2V Turbo v1.0 768p and the FL2V Turbo v1.3 768p LoRA by [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) ·
[P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) by Pruna AI. Licences and details: [NOTICE](NOTICE).
