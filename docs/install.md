[Home](../README.md) / [Get started](../README.md#tasks) / Install · English · [繁體中文](install.zh-TW.md) · [简体中文](install.zh-CN.md) · [日本語](install.ja.md)

# Install

Commands on this page run from the repository root.

The fox clip at the top of the README, on an Apple Silicon Mac with 24 GB of memory. You need Python 3.12 and [Homebrew](https://brew.sh)
for ffmpeg. The weights are under the [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE):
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

**MLX and mlx-vlm versions.** `requirements.txt` installs MLX 0.32.0 and mlx-vlm 0.6.10, the versions the M6 times on these
pages were measured with. On the M6, MLX 0.32.5 was 12 % slower and gave a different picture from the same seed
([PSNR 26 dB against 0.32.0](apple-m6-24gb.md)). mlx-vlm runs the text encoder; newer versions have not been compared. The
package itself accepts newer versions of both (`pyproject.toml`); if you upgrade, expect other times and other pictures.

**Licence** first. This shows the licence's key terms (the territories it excludes, section V.4 on outputs, the
AI-generated label, no impersonation, "MiniMax H3" on commercial products, the duties when you pass it on or let others use it (sections III, IV and
V)) and asks you to type `accept`; it records the sha256 of the text you accepted in `~/.config/minimax-h3-mlx/license-accepted.json`.
An agent passes `--accept-license` instead, only after the user agrees; a service or CI job that runs for a user
who agreed sets `MINIMAX_H3_ACCEPT_LICENSE=1` (or `H3MAC_ACCEPT_LICENSE=1`). The store builders below check the same
record and ask if it is missing; where a store built by an earlier version already sits under `models/`, they print
the terms once and go on.

```bash
python scripts/accept_license.py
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

**For `--preset clean-24gb` only** (clips with faces, [First video](first-video.md#clips-with-faces)): the 4-step LoRA that makes its
sound, one more download of about 0.8 GB. `--exclude` leaves out a second copy of the same weights, which the engine does not load:

```bash
hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc --exclude "turbo_lora.safetensors" \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

---

← Prev: [Choose a Mac](start.md) · Next: [First video](first-video.md) → · [Troubleshooting](troubleshooting.md)
