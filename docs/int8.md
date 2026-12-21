[Home](../README.md) / [Full precision and INT8](../README.md#tasks) / INT8 route · English · [繁體中文](int8.zh-TW.md) · [简体中文](int8.zh-CN.md)

# Smaller and faster: Argus calibrated INT8 + native MLX Turbo

Commands on this page run from the repository root.

In addition to the original BF16 route ([Full precision (BF16)](bf16.md)), this repository supports and has measured the following complete configuration:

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

- **[Watch or download the INT8 + MLX Turbo result](../examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [View the six-frame contact sheet](../examples/int8-turbo-768x448/contact-sheet.jpg)
- [Prompt text file](../examples/int8-turbo-768x448/prompt.txt)
- Video SHA256: `9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

The output passed a complete ffmpeg video/audio decode. Its AAC stream is active, non-silent, 32 kHz stereo. This calibrated INT8 release is a measured quality candidate, not a claim of mathematically lossless quantization.

### More measured INT8 + MLX Turbo videos

- **[Nai Long vs. Ultraman Belial: watch or download the 480×864 vertical video](../examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [Six-frame contact sheet](../examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [Full prompt](../examples/nailong-vs-belial-480x864/prompt.txt)
- Configuration: full BF16 text encoder, Argus INT8 DiT, native MLX BF16 Turbo, 4 NFE, 480×864, 6.575-second H.264 + AAC
- SHA256: `9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

---

← Prev: [Full precision (BF16)](bf16.md) · Next: [Conversion tools](conversion.md) → · [Troubleshooting](troubleshooting.md)
