# One fox, three modes, on a 24 GB Apple M6

Mac mini, Apple M6 (12-core GPU), 24 GB, branch `mac-m6`. Same route as the
[INT8 recipe](../../docs/int8.md#3-production-int8--native-mlx-turbo-command):
Argus calibrated INT8 DiT, 4-bit streamed text encoder, native MLX Turbo v4, `--low-memory --stream-blocks
--memory-pressure-guard`, MLX 0.32.0, seed 42. Times are wall clock from `/usr/bin/time -l`, memory its
"peak memory footprint". No run increased swap.

| clip | mode | NFE | VAE decode | packed rows | s / NFE | total | peak |
|---|---|---:|---|---:|---:|---:|---:|
| [`t2va-768x448-8nfe.mp4`](t2va-768x448-8nfe.mp4) | text → video + audio | 8 | float32 | 12,923 | 70.0 | 650 s | 13.2 GB |
| [`i2va-768x448-4nfe.mp4`](i2va-768x448-4nfe.mp4) | first frame → video + audio | 4 | bfloat16 | 13,707 | 78.4 | 392 s | 12.9 GB |
| [`fl2va-768x448-4nfe.mp4`](fl2va-768x448-4nfe.mp4) | first + last frame → video + audio | 4 | bfloat16 | 14,379 | 83.7 | 415 s | 12.9 GB |

All three are 768x448, 124 frames at 24 fps (5.17 s) with stereo audio. The keyframes of the two keyframe runs are
frame 0 and frame 123 of the text clip, so the same fox carries over:

```bash
ffmpeg -i t2va-768x448-8nfe.mp4 -vf "select=eq(n\,0)"   -frames:v 1 first.png
ffmpeg -i t2va-768x448-8nfe.mp4 -vf "select=eq(n\,123)" -frames:v 1 last.png
```

| | first frame vs `first.png` | last frame vs `last.png` |
|---|---|---|
| I2VA | PSNR 30.0 dB, SSIM 0.877 | (free) |
| FL2VA | PSNR 30.0 dB, SSIM 0.880 | PSNR 31.3 dB, SSIM 0.874 |

## Commands

Text clip: the command of the [INT8 recipe](../../docs/int8.md#3-production-int8--native-mlx-turbo-command)
(`prompt-t2va.txt`, `--steps 9`).

Keyframe clips (`prompt-i2va.txt` / `prompt-fl2va.txt`):

```bash
caffeinate -dimsu .venv/bin/python scripts/generate.py "$(cat examples/m6-24gb-fox/prompt-fl2va.txt)" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit \
  --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX --turbo-lora-scale 1.0 \
  --profile quality --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache \
  --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off \
  --video-vae-dtype bfloat16 --resolution 768x448 --duration 5 --steps 5 --seed 42 \
  --image first.png --anchor first --image last.png --anchor last \
  --require-muxed-mp4 --output out/fl2va-768x448-4nfe.mp4
```

For I2VA, use `prompt-i2va.txt` and drop `--image last.png --anchor last`.

`SHA256SUMS` lists the three clips. More modes (reference pictures, voice, video, continuing a clip) and every
setting that was measured: [docs/apple-m6-24gb.md](../../docs/apple-m6-24gb.md).
