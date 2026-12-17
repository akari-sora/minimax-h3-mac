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

## Keyframes (I2VA / FL2VA) on 24 GB

As released, keyframes did not run here. The resident path (`--no-low-memory`) needs the BF16 text encoder's
50 layers resident (~49 GB; swap passed 8 GB within 8 s), and the 4-bit build has no vision tower (`vision
encoder missing 351 tensors`). The low-memory path refused images outright, and three bugs in the keyframe text
path would have stopped it anyway: the `mx.where` row merge (broadcast error), the vision `patch_embed` loaded in
torch layout, and the processor needing PyTorch under transformers 5. A fourth issue: the vision tower saw the raw
file rather than the canvas-prepared keyframe the reference uses. A 4000x3000 photo then gave 11,750 vision rows
instead of 405.

With the fixes on this branch, `--low-memory --image ... --anchor first|last --vision-encoder <BF16 text_encoder>`
streams the 4-bit language layers with the BF16 vision tower and deepstack. It then encodes the keyframes with the
float32 VAE alone in memory and only after that loads the streamed DiT.

The text encoder with two 864x480 keyframes on its own: 12.4 s, peak 2.6 GB (4-bit language); 16.0 s, 4.75 GB (BF16).

Full runs at 864x480, 5 s, `--steps 5`, bfloat16 VAE decode, same prompt and seed. The keyframes are frame 0 and
frame 123 of an earlier text clip:

| run | s / NFE | total | peak | first frame vs keyframe | last frame vs keyframe |
|---|---:|---:|---:|---|---|
| text only (no keyframe) | 92.5 | 480 s | 8.6 GB | | |
| I2VA, 4-bit text encoder | 94.7 | 504 s | 12.2 GB | PSNR 32.4 dB, SSIM 0.861 | |
| I2VA, BF16 text encoder | 94.6 | 508 s | 14.3 GB | PSNR 32.3 dB, SSIM 0.861 | |
| FL2VA, 4-bit text encoder | 101.9 | 537 s | 13.0 GB | PSNR 32.6 dB, SSIM 0.875 | PSNR 34.1 dB, SSIM 0.900 |

- No run increased swap.
- Audio matches video length (5.15 s / 5.16 s). The spectrograms show the prompt's clinks and two spoken lines
  over rain.
- 4-bit and BF16 language layers give the same frames to the eye. The 4-bit build needs 2 GB less memory.
- The peak rises above the text-only run's 8.6 GB because of the float32 VAE encode stage. The DiT is not loaded
  at that point.
