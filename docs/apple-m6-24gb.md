[Home](../README.md) / [Video modes](../README.md#tasks) / Every mode on 24 GB · English only

<a id="measured-on-apple-m6-24-gb"></a>

# Every video mode on 24 GB: settings, memory and times

Dates on this page are Taipei time (UTC+8).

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
| `--steps 9` ([INT8 recipe](int8.md#3-production-int8--native-mlx-turbo-command)) | 8 | 70.0 | 650 s | 13.2 GB | same composition and motion as the sample of that recipe (M4 Pro, 1,378 s); pixels differ, PSNR 18.6 dB / SSIM 0.57 |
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

## Attention: one head per SDPA call (default since 2026-12-19)

One SDPA call over all 56 heads runs the heads side by side, and their K/V compete for the GPU's cache. `--sdpa-serial-heads N`
(default 1) issues the heads N at a time, each group's q depending on the previous group's output (`mx.depends`) so the
groups do not overlap. Each head runs the same kernel, so the output is bit-identical. Issued without that dependency
chain the split is slower than one call (557 ms against 440 ms at 13,707 rows with 8 heads per call), which is why the
older head-group candidate never helped. `--sdpa-serial-heads 0` restores one call.

SDPA alone per block, bf16, q/k/v in the pipeline's layout:

| rows | one call | 1 head per call | 2 | 4 |
|---:|---:|---:|---:|---:|
| 8,000 | 145 ms | 122 | 114 | 126 |
| 13,707 | 499 | 344 | 341 | 367 |
| 16,410 | 761 | 480 | 490 | 629 |
| 20,140 | 1,173 | 721 | 761 | 1,015 |
| 34,454 | 3,768 | 2,235 | 2,631 | 3,346 |

Full runs, 864x480 5 s text (15,476 rows), `--steps 2` (one DiT step), bf16 VAE, seed 42, the two settings interleaved,
n=3 each (median, max):

| setting | DiT step | wall clock | attention per run | peak |
|---|---:|---:|---:|---:|
| one call | 94.7 s (96.1) | 214.0 s (214.4) | 33.0 s | 8.08 GB (8.34) |
| 1 head per call | 84.9 s (85.1) | 203.8 s (204.5) | 23.5 s | 8.05 GB (8.56) |

All six clips have the same video and audio hashes. Peak memory varies by about 0.6 GB between runs of the same setting.
The gain is per DiT step, so a 4-step run saves about 40 s at this size.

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

- At 768x448 with the same settings ([examples/m6-24gb-fox](../examples/m6-24gb-fox/), keyframes taken from the text clip):
  I2VA 78.4 s / NFE, 392 s, 12.9 GB; FL2VA 83.7 s / NFE, 415 s, 12.9 GB; first frame PSNR 30.0 dB, last frame 31.3 dB.
- No run increased swap.
- Audio matches video length (5.15 s / 5.16 s). The spectrograms show the prompt's clinks and two spoken lines
  over rain.
- 4-bit and BF16 language layers give the same frames to the eye. The 4-bit build needs 2 GB less memory.
- The peak rises above the text-only run's 8.6 GB because of the float32 VAE encode stage. The DiT is not loaded
  at that point.

## Ref2VA: reference pictures, videos and audio, and continuing a clip

The Ref2VA DiT is MiniMax's own BF16 release (`Ref2VA/transformer` of MiniMaxAI/MiniMax-H3, 66 GB), streamed block
by block without conversion. Its text encoder, VAEs, tokenizer and processor are byte-identical to FL2VA's (same LFS
hashes), so `--checkpoint` stays the FL2VA folder. Turbo is Comfy-Org's `minimax_h3_ref2v_turbo_4step_v0.1`,
converted with `scripts/convert_comfy_lora_to_mlx.py`. With v0.1 the subject can slide sideways over the clip;
LightX2V's v1.0 768p adapter is an option with limits of its own ([audio-jobs.md](audio-jobs.md#ref2va-the-v10-768p-adapter)). The runs below used v0.1.

```bash
python scripts/convert_comfy_lora_to_mlx.py \
  --source loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors \
  --config models/MiniMax-H3/Ref2VA/transformer/config.json \
  --output-dir models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --source-repo Comfy-Org/MiniMax-H3

python scripts/generate.py "$PROMPT_WITH_<Picture 1>_AND_<Audio 1>" \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3/Ref2VA/transformer \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --steps 5 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --ref-image person.jpg --ref-audio voice.wav --resolution 480x864 --duration 5 --output out.mp4

# continue out.mp4: its last 22 frames and last second of sound are pinned at the head, then cut off again
python scripts/generate.py "$PROMPT" ... --ref-image person.jpg --ref-image out_last_frame.png \
  --context-video out.mp4 --context-frames 22 --context-audio-frames 24 --output next.mp4
```

A clip made here can be continued from its latent instead of its mp4. `--save-tail` keeps the last 22 frames and their
sound as they were before decoding (1 to 5 MB); `--hold-tail` puts them at the head of the next clip and holds them
there, so they are neither encoded again nor drawn again, and cuts them off the output. Both clips need the same size.
Pinned frames cost extra rows in every forward pass; held ones do not. The file also keeps the clip's `--sharpen`, and the clip
that continues it gets the same.

```bash
python scripts/generate.py "$PROMPT" ... --output out.mp4 --save-tail out.tail.safetensors
python scripts/generate.py "$PROMPT" ... --ref-image person.jpg --ref-image out_last_frame.png \
  --hold-tail out.tail.safetensors --output next.mp4 --save-tail next.tail.safetensors
```

Same machine, 480x864, 5 s, `--steps 5` (4 NFE), bfloat16 VAE decode. References are iPhone photos stored landscape
with EXIF orientation 6 (4284x5712 upright), sized like ComfyUI's default (`match`: 544x736, 391 rows).

| run | packed rows | s / NFE | total | peak | result |
|---|---:|---:|---:|---:|---|
| one picture, Ref2V Turbo | 16,410 | 108.3 | 560 s | 13.0 GB* | face, cap, goatee and shirt of the photo; speech in the audio |
| another picture, same settings | 16,412 | 108.9 | 563 s | 13.0 GB* | that person's outfit (pink blazer, chain, loafers) and hair |
| one picture, Turbo v4 (FL2VA LoRA) instead | 16,410 | 107.3 | 556 s | 13.0 GB* | red and green streaks across the frame: not usable |
| picture + reference voice | 16,865 | 102.7 | 536 s | 7.5 GB | voice median F0 148 Hz vs 147 Hz in the reference (211 Hz without it) |
| continuation of the first clip (2 pictures + 22-frame head + 1 s of sound) | 20,140 | 137.8 | 769 s | 17.8 GB* | first new frame continues the last one; speech carries on across the join (F0 151 Hz) |
| a continuation run again after that change (2 pictures + head, other prompt) | ~20,100 | ~138 | 771 s | 8.3 GB | frames on both sides of the join continue; joined clip 9.42 s, new part 4.25 s |

\* before the conditioning encode loaded the video VAE without its decoder. Encoding a picture and a 22-frame tail
with and without the decoder gives bit-identical rows; the stage's peak drops from 16.3 GB to 6.6 GB, so the run's
peak is then set by the DiT (7.5 GB with one picture). No run increased swap.

- BF16 streaming costs about 5 % per step against the INT8 DiT at the same row count; the SSD reads ~40 GB per step
  at ~380 MB/s on top of the compute, so the BF16 release needs no conversion here.
- The continuation's pinned head adds 7 latent frames (2,835 rows at 480x864) and its tail encode took ~90 s
  (34 frames through the float32 encoder). Since 2026-12-24 only the 22 frames the kept latents see are encoded: 84.6 -> 55.2 s, same bits.
- `--ref-image-size max` (2048-pixel short edge) would add ~5,400 picture rows and as many vision tokens per photo:
  not measured here.

### Reference videos

`--ref-video clip.mp4` (repeatable) decodes the clip at 24 fps with ffmpeg (upright: a phone's rotation is applied),
cuts it to the target's length and down to `17n + 5` frames. Its sound, when it has one, becomes an `<Audio j>` of its
own, packed and labelled before `<Video k>`; pictures come first, audio clips last (ComfyUI's order). The text encoder
sees the video at 2 fps, two frames per vision block, each block after a `<t.t seconds>` stamp.

`--ref-video-size canvas` (default, ComfyUI's) puts the video on the 768-pixel canvas of its own aspect ratio, or keeps
its own size when that is smaller. A portrait phone clip lands at 768x1344: next to a 480x864, 5 s target that is about
54k packed rows. `--ref-video-size match` scales it down to the target's area instead (480x864: about 31k rows), which
is what fits this machine:

| run (480x864, 5 s, 4 NFE) | packed rows | s / NFE | total | peak | result |
|---|---:|---:|---:|---:|---|
| one picture + a 5 s 480x864 reference video with speech, `match` | 34,454 (3,265 text, 15,376 condition) | 316.3 | 1,743 s | 13.3 GB | the desk, window, lamp and inking motion of the video with the person of the picture; speech at -17.7 dB |

- The video's VAE encode (124 frames, encoder-only, float32, 256-pixel tiles) took ~330 s at a 7.6 GB peak, a fifth
  of the run. Since 2026-12-24 it runs 124 frames instead of 136 (same bits); not timed again here.
- The clip is decoded at most at the area it is encoded at (the canvas, or the target's at `match`), so a 4K phone
  clip is not held at full size (124 frames of 2160x3840 would be 3 GB) for the whole run.
- Step time grows with rows to the power ~1.45 (108 s at 16.4k rows, 316 s at 34.5k), so a shorter reference clip is
  much cheaper than a longer one. Swap did not grow.
