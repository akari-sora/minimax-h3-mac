# Measured on Apple M6, 24 GB

Mac mini, Apple M6 (12-core GPU), 24 GB unified memory, macOS 27.3; nothing else loaded, no swap in use.
Route: Argus calibrated INT8 DiT + 4-bit streamed text encoder + native MLX Turbo v4, `--low-memory --stream-blocks`,
`--memory-pressure-guard`, MLX 0.32.0 (the locked version), prompt and seed 42 of `examples/int8-turbo-768x448`.
Times are wall clock from `/usr/bin/time -l`; memory is its "peak memory footprint"; swap stayed at 0 (the
bfloat16-VAE rows ran with 1.2 GB left over from the keyframe test below; it did not grow). Repeated runs on this
machine are bit-identical (PSNR = inf), so differences below come from the setting, not from noise in the output.

Two flags were not measured because they cannot matter here: the `--dense-dequant-profile` variants are skipped for
every layer that carries a LoRA (`... and lora is None` in `dit.py`), which with Turbo is all of them; and
`--cache-text-conditioning` caches the token refiner, which takes about 0.1 s per run.

## 768x448, 5 s (124 frames, 12,923 packed rows)

| setting | NFE | s / NFE | total | peak | result |
|---|---:|---:|---:|---:|---|
| `--steps 9` (README recipe) | 8 | 70.0 | 650 s | 13.2 GB | same composition and motion as the README sample (M4 Pro, 1,378 s); pixels differ, PSNR 18.6 dB / SSIM 0.57 |
| `--steps 5` | 4 | 70.7 | 373 s | 13.4 GB | clean, softer, less motion |
| `--steps 4` | 3 | 70.6 | 302 s | 13.4 GB | stripe artifacts in fur (below the Turbo LoRA's 4-step minimum) |
| `--steps 13` | 12 | 69.9 | 929 s | 13.7 GB | no visible gain over 8 |
| `--steps 9 --block-cache` | 8 (4 cached) | 43.5 avg | 439 s | 13.9 GB | a different clip (PSNR 16.3 dB vs exact), less motion |
| `--steps 5 --block-cache` | 4 (2 cached) | 43.9 avg | 266 s | 14.0 GB | broken: noisy picture, steady tonal bands in the audio |
| BF16 text encoder, `--steps 9` | 8 | 70.0 | 656 s | 15.5 GB | different but not better than 4-bit (PSNR 19.2 dB) |
| `--video-vae-dtype bfloat16`, `--steps 5` | 4 | 68.5 | 343 s | 7.9 GB | PSNR 42.9 dB / SSIM 0.986 vs float32 VAE, frames identical to the eye |

Screened with `--steps 3` (2 NFE): these change nothing measurable.

| setting | s / NFE | total | peak |
|---|---:|---:|---:|
| baseline (group 1, limit 16 GB, guard on), two runs | 70.7 / 71.1 | 235 / 234 s | 13.1 / 13.3 GB |
| `--stream-block-group-size 2` / `4` | 71.4 / 71.0 | 234 / 232 s | 13.9 / 13.5 GB |
| `--memory-limit-gb 19` / `12` | 71.3 / 70.8 | 233 / 232 s | 13.2 / 13.2 GB |
| no `--memory-pressure-guard` | 70.3 | 233 s | 13.1 GB |
| `--forward-profile-json` on | 69.0 | 228 s | 14.0 GB (same output) |
| MLX 0.32.5 (macOS 27 wheel) | 79.2 | 255 s | 13.4 GB (12 % slower, PSNR 26 dB vs 0.32.0) |
| macOS read-ahead of the next block (`F_RDADVISE`) | 74.1 | 239 s | 13.4 GB (5 % slower, not kept) |

Where the time goes (profile of a 2-NFE run): linear projections 55 % of the DiT (INT8 qmm + LoRA), attention 28 %,
block loading ~1 %; the float32 video VAE decode is 74 s (53 s in bfloat16), the text encoder 8 s.

## 864x480 (the skill's 480P), 5 s

`--steps 3`: 92.5 s / NFE, 341 s total, 14.1 GB peak (float32 VAE).

## Keyframes (FL2VA / I2VA) do not run on 24 GB

`--no-low-memory --stream-blocks --image ... --anchor first`, 512x288, 2 s:
with the 4-bit text encoder it stops at `vision encoder missing 351 tensors` (the 4-bit build drops the vision
tower); with the BF16 text encoder the resident 50 layers (~49 GB) push swap past 8 GB within 8 s. The low-memory
path refuses images, and `MiniMaxH3TextEncoder.encode` merges vision rows with an `mx.where` that cannot broadcast
`(1, L, 1)` against `(1, N, D)`.
