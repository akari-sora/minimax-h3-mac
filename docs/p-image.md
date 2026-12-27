[Home](../README.md) / [Images](../README.md#tasks) / Switches and measurements · English only

<a id="p-image-oss-on-apple-silicon-text-to-image-and-picture-editing"></a>

# Pictures with P-Image-OSS: switches and measurements

Dates on this page are Taipei time (UTC+8).

`python -m minimax_h3_mlx.image_cli` (or `scripts/generate_image.py`) runs
[PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) with this engine: text to image, and editing
with 1 to 8 input pictures (picture 1 is the one edited; the others are references the prompt names as
`<Picture 2>`, `<Picture 3>`, ...). It is new code beside the video path (`image_*.py`); every switch below is
off by default, and the video commands are unchanged.

## What P-Image-OSS is, and how it runs here

| part | P-Image-OSS | here |
|---|---|---|
| DiT | MiniMax-H3 FL2VA, 50 blocks + 2 token-refiner blocks, with PrunaAI's LoRA merged | the same DiT through this engine's streamed blocks and W8A8 store; the LoRA either applied at run time (rank 128, qkv 3 x 128) or merged into a W8A8 store built from P-Image-OSS's own merged BF16 weights |
| text encoder | Qwen3-VL-4B, hidden states 13/19/25/31 and the final normed 36 | ported to MLX (mlx-vlm), BF16, resident during encoding |
| connector | concat, standardize, 12800 -> 5120, de-standardize, sink row | float32, port of diffusers |
| VAE | FL2VA's encoder (bit-identical) + a fine-tuned 36-layer ViT decoder, `patch_t = 1`, fixed rotary time `2*(0.5/7)-1` | the existing video VAE encoder for edit pictures; the decoder ported (`image_vae.py`), optionally W8A8 |
| schedule | 8 sigmas `1.0 0.984753 0.967905 0.951688 0.925372 0.881923 0.810083 0.528718 0`, Euler, no CFG | the same (`--sigmas`/`--steps` to override) |
| packing | one latent frame + 2 audio latents (T2I), ref2va layout with the edit pictures as conditioning rows | `build_packed_sequence` / `build_ref2va_packed_sequence`, checked against a numpy transcription of diffusers |

`scripts/probe_p_image_weights.py` checks this from a few tensors read by HTTP range: the P-Image-OSS transformer
is FL2VA with the published LoRA merged, and the parameters the LoRA does not touch are unchanged.

One DiT row per 32 x 32 pixels: 1024² = 1,024 rows, 2048² = 4,096, 2720² = 7,225, 2912² = 8,281. Each edit
picture adds its own latent rows (scaled down to the canvas area) and about 980 text rows for its 1 MP vision
copy.

## Setup

```
python scripts/fetch_p_image.py --models <models dir> --dit-config <INT8 FL2VA DiT>/config.json
```

downloads every file listed in `minimax_h3_mlx/p_image_assets.json` from its pinned revision, checks size and
sha256, and derives the run-time LoRA with `scripts/convert_p_image_lora.py` (deterministic; its sha256 is
pinned too). `--check` verifies without downloading. It also needs the engine's existing FL2VA assets
(`model_index.json`, the video VAE, the INT8 DiT) and, for speed, a W8A8 store.

Optional, a W8A8 store with the LoRA merged in (no run-time LoRA):

```
python scripts/build_p_image_w8a8.py --source <P-Image-OSS>/transformer --out <dir> --device cpu \
    [--check <INT8 FL2VA DiT>]     # or --source-url <pinned diffusers transformer URL>, read by HTTP range
```

`--device cpu` rotates in exact float32, so the block files hash the same on every Mac (block 0 built on an M6
from the HTTP source and on an M5 Ultra from a local copy: same sha256); `--max-jobs N` stops after N blocks (rerun
to continue) so a shared machine can be released between short windows; a resume from other weights or another
`--device` is refused. `fetch_p_image.py --check` verifies a present store against the pinned digest.

## Command line

```
python -m minimax_h3_mlx.image_cli --prompt-file p.txt --width 2048 --height 2048 --seed 7 --out x.png --json x.json \
    --p-image <P-Image-OSS> --checkpoint <MiniMax-H3/FL2VA> --transformer <INT8 FL2VA DiT> \
    --lora <P-Image LoRA, PEFT layout> --w8a8-weights <W8A8 store> [--image picture1.png --image ...]
```

- `--prompt` / `--prompt-file`; with `--image` the prompt is wrapped as `Edit <Picture 1>. {prompt}` unless it
  already starts with `Edit <Picture N>` or is an upsampled `subject_definitions:` prompt.
- `--width/--height` multiples of 32 (default 2912); `--seed`; `--out` PNG; `--json` report (rows, seconds per
  stage, seconds per step, peak-relevant settings).
- `--lora` is required with an unmerged store and refused with a merged one (a few-step speed LoRA may still
  be stacked, see `convert_p_image_lora.py --merge`).
- Pictures: `--ref-max-pixels` (cap all), `--extra-ref-max-pixels` (cap pictures 2..N only), `--vision-pixels`
  (default 1 MP), `--picture-sizing comfy|diffusers` (default comfy: scale down to the canvas area),
  `--max-rows` (refuse larger requests).
- Exit code 0 and the PNG on success.

## Speed switches

| switch | effect | output |
|---|---|---|
| `--w8a8-weights DIR` | int8 x int8 projections on the matrix units | quantized (see parity) |
| `--stream-block-group-size 50` + `--memory-limit-gb 120` | every block stays loaded for the whole job (needs about 21-26 GB at 2K) | bit-identical |
| `--block-async-eval` | with every block loaded, the CPU encodes block i+1 while the GPU runs block i | bit-identical |
| `--sdpa-serial-heads 0/1` | one attention call over all heads vs one head per call | bit-identical |
| `--lora-fused-qkv/swiglu/residual`, `--adaln-affine-metal`, `--sdpa-out-concat` | fused kernels | bit-identical |
| `--adaln-disk-cache DIR` | AdaLN tables stored once per timestep set | bit-identical |
| `--vae-w8a8 fused` + `--vae-batch-tiles 16` | W8A8 image decoder, 16 tiles per batch | 54.2 dB vs the BF16 decoder |
| `--image-vae-cache DIR` | the converted decoder stored once | bit-identical |
| `--batch JOBS.json` | several pictures in one process, each component loaded once | each PNG byte-identical to its single run |
| `--dit-resident-gb N` | keep up to N GB of streamed blocks (with their W8A8 projections) after their first forward | same values |
| `--w8a8-prefetch` | read block i+1's W8A8 projections while block i runs (since the prefetch-overlap fix the read really overlaps) | bit-identical |
| `--w8a8-tile TM/TN/NSG/SWZ` | one int8 GEMM tile for every W8A8 projection | bit-identical; slower for 2K pictures, so not used here |
| `--w8a8-fc2-split-k S` | the DiT's fc2 (K = 14,336) as S slices of K, each run as its own threadgroups, plus one exact int32 reduction; above 1 GiB of slices fc2 keeps the one-pass kernel | bit-identical (`tests/test_w8a8_splitk.py`); the skill runs pictures with S = 2: 2048x2048 on the M6 80.18 -> 75.93 s (below) |
| `--extra-ref-max-pixels 1048576` | pictures 2..N at up to 1 MP in the VAE (picture 1 keeps the canvas area) | changed, identical to the eye in the test below |
| `--picture-encoder-dtype bfloat16` | edit-picture encoder in bfloat16 (as diffusers) | latent 1.3 % apart; not used (M6: 24.4 -> 20.4 s per 4 MP picture, `scripts/bench_picture_encode.py`) |
| `--steps N --sigma-shift 12` + a pDMD LoRA stacked on the P-Image LoRA | few-step sampling | different image (eye-checked, see below) |

**fc2 split-K on 2048x2048 pictures.** 24 GB M6, text to image, seed 11, three interleaved runs per arm
on a separate development build (`c3b8bf2`, 2026-12-21). The median fell from **80.18 s with split-K off**
(80.19 / 79.89 / 80.18) to **75.93 s with `--w8a8-fc2-split-k 2`** (75.92 / 76.06 / 75.93), a 5.3% reduction.
Denoising took 70.85 and 66.57 s in the first pair. Both arms peaked at 8.7 GB and all six PNGs had the same MD5. The runs are in
`docs/data/new-job-types.json` (`image_fc2_split_k`).

## Parity with diffusers (PyTorch, MPS, BF16) on the same seed

The reference (`scripts/p_image_reference.py`, diffusers' modular P-Image-OSS pipeline without the prompt
upsampler) records every random draw; `image_cli --noise-npz` replays them, so both sides start from the same
noise; `scripts/p_image_parity.py` compares the two runs stage by stage. 1024², 8 steps, W8A8 store + run-time LoRA:

Text encoder: hidden states rel 1-2 % (cos >= 0.99994), connector output rel 0.13-0.56 %; token ids and tags
identical in every case. The MLX decoder decodes the reference's own latents at 51.7-55.5 dB.

First DiT forward (rel to the reference) and final image PSNR, three routes:

| case | INT8 + LoRA, no W8A8 | W8A8 + run-time LoRA | merged W8A8 store |
|---|---|---|---|
| T2I painting | 4.6 % / 26.6 dB | 5.3 % / 26.6 dB | 6.0 % / 27.6 dB |
| T2I portrait | 4.4 % / 29.0 dB | 4.6 % / 29.7 dB | 3.7 % / 19.7 dB (same scene, head moved) |
| T2I product (hat) | 7.9 % / 15.6 dB | 11.1 % / 15.3 dB | 7.7 % / 23.2 dB |
| edit, 1 picture | 3.7 % / 48.9 dB | 4.5 % / 47.6 dB | 3.1 % / 46.4 dB |
| edit, 2 pictures | 4.8 % / 23.6 dB | 5.1 % / 23.3 dB | 6.0 % / 29.7 dB |
| mean | 5.1 % | 6.1 % | 5.3 % / 29.3 dB |

The final latents depend on the trajectory (one forward's 5 % turns into 1 % or 51 % depending on the prompt),
so the first-forward column is the like-for-like number. W8A8 activations add about one point; the 4-5 % floor
common to all three is the INT8/W8A8 weights and bfloat16 kernels on both sides.

## Measured speed

Wall clock of the whole process from `/usr/bin/time -l` and the `--json` stages; warm page cache; medians.

### Against PyTorch on the same Mac (Apple M5 Ultra, 256 GB)

diffusers + PyTorch MPS, BF16 weights resident (peak 86 GB), warm, three images per process after a 17.7 s
load (`--time-forwards`):

| canvas | PyTorch s / forward | PyTorch per image | this engine s / forward | this engine, whole process |
|---|---:|---:|---:|---:|
| 1024² | 0.556 | 5.6-5.9 s, +17.7 s load per process | 0.524 | 6.1 s |
| 2048² | 2.31 | 22.3-22.4 s, +17.7 s load per process | 1.556 | 16.6 s |

This engine: merged W8A8 store (1024²) / W8A8 + run-time LoRA (2048²; the two are equal there), every block
resident, `--block-async-eval`, one attention call, W8A8 decoder from the cache; n=3 medians. Each of its numbers
includes loading the text encoder, the DiT blocks and the decoder; PyTorch's per-image figure does not.

### Every job (warm, n=3 medians unless noted; 8 forwards; merged store unless noted)

| job | rows | M6 24 GB (streamed) | M5 Ultra 256 GB (resident + async) |
|---|---:|---:|---:|
| T2I 1024² | 1,061 | 43.4 s (4.91 s / forward) | 6.1 s (0.524) |
| T2I 2048² | 4,135 | 102.3 s (11.62) | 17.4 s (1.562; run-time LoRA 16.6 s) |
| T2I 2720² | 7,262 | 193.7 s (22.39; run-time LoRA, n=1) | 30.9 s (3.10) |
| edit, 1 picture, 2048² | 9,193 | 272.2 s (29.57) | 46.0 s (4.18) |
| edit, 2 pictures, 2048² | 14,267 | | 85.3 s (8.13) |
| same, `--extra-ref-max-pixels 1048576` | 11,195 | | 59.3 s (5.66) |
| edit, 8 pictures, 1024², one forward | 16,993 | 66.9 s per forward, 11.7 GB (n=1) | |
| edit, 8 pictures, 2720², 1 MP refs, one forward | 29,395 | 144.4 s per forward, 14.4 GB (n=1) | |

The M6 column was measured before the prefetch-overlap fix (below); with it, T2I 1024² takes 27.4 s (three of four runs;
the first 31.3 s) and T2I 2048² 79.8 s (n=3) on the M6, md5 equal. The M5 Ultra keeps every block loaded, so the fix does not change its
column.

Peak memory on the M6: 8.1 GB (T2I), 9.6 GB (2K edit), about 0.22 GB more per 1,000 rows beyond that; with every
block resident on the M5 Ultra 21-30 GB. Two M5 Ultra samples include a one-time AdaLN rebuild after a code change
(the AdaLN cache key covers the package source): +1.1-1.5 s and a higher peak.

`--extra-ref-max-pixels 1048576` was eye-checked at 1:1 with a product (a hat), a person seated into a scene and a
background swap where picture 2 fills the whole frame: same identity and the same detail in the background (window
lettering, cars, furniture); 85.3 -> 59.4 s (person, M5 Ultra), 467.6 -> 336.9 s (background, M6). A four-picture
edit naming `<Picture 2>`..`<Picture 4>` (person, hat, painting into a scene; 15,221 rows) placed all four: M6 496 s,
10.2 GB. At the row cap (2720², eight pictures, 29,395 rows) one forward takes 25.8 s with every block resident on
the M5 Ultra (30.5 GB peak) and 144 s streamed on the M6 (14.4 GB).

### Several pictures in one process (`--batch`)

`image_cli --batch JOBS.json` runs a list of pictures stage by stage: every prompt through the text encoder,
every edit picture through the VAE encoder, every picture through the DiT, then every decode, so each component
loads once and only one is resident at a time. Each picture reseeds before its own draws, so its PNG is
byte-identical to its single run (gated: 1K T2I, 2K T2I, 2K edit, 2K T2I; three batches, every md5 equal).

| M5 Ultra, resident | 1K | 2K portrait | 2K edit | 2K hat | all four |
|---|---:|---:|---:|---:|---:|
| separate processes (each from start to exit) | 5.4 s | 18.8 s | 49.8 s | 17.2 s | 91.2 s |
| one batch (each picture's own stages) | 3.7 s | 16.7 s | 44.5 s | 15.2 s | 80.8 s (n=3: 80.8-80.9) |

Peak 23.7 GB, the same as one picture. A 1K picture inside a batch takes 3.7 s: warm, against PyTorch's 5.6 s per
image on the same Mac.

On the M6 (24 GB, blocks streamed, 16 GB limit) four 1K pictures (three T2I and one edit of the first) took 203.7 s in
one batch against 215.9 s as four processes (43.9 / 43.7 / 43.8 / 84.5 s); every md5 equal, peak 9.7 GB.

### Merged store vs run-time LoRA

| | M6 1024² | M5 Ultra 1024² | M5 Ultra 2048² |
|---|---:|---:|---:|
| run-time LoRA, s / forward | 5.41 | 0.612 | 1.556 |
| merged store, s / forward | 4.91 | 0.524 | 1.562 |

### Resident vs streamed blocks (M5 Ultra, 2048², interleaved n=3)

| blocks | s / step | total | peak |
|---|---:|---:|---:|
| streamed one at a time (group 1, 16 GB limit) | 2.057 | 21.5 s | 8.3 GB |
| all loaded (group 50, 120 GB limit) | 1.696 | 19.3 s | 21.3 GB |

Output bit-identical. The streamed route re-reads the 18 GB store every step and waits for each block.

On the M6 (24 GB, 16 GB limit) the whole 20 GB store cannot stay loaded: every step reads each block's ~385 MB of
W8A8 projections from the SSD (about 55 ms a block). `--w8a8-prefetch` queues block i+1's read while block i runs, but
before the prefetch-overlap fix the read never overlapped: reads run in queue order, and each block's small norm tensors (loaded lazily,
first needed after the prefetch read was queued) waited for the whole read at the block's first op, with the GPU idle
(forward profiler: 56-61 ms at norm1 on blocks 0-48, 4 ms on block 49, which prefetches nothing). The fix reads those
small tensors before queueing the prefetch; `scripts/probe_w8a8_prefetch.py` measures whether block i+1's read
overlaps block i's GPU work. Interleaved on the M6, md5 equal on every run, peak 8.08 GB on both sides:

| M6 | before the fix | with the fix |
|---|---:|---:|
| 1024², s / step | 4.94, 4.88 | 3.06, 2.90, 2.92, 2.91 |
| 1024², total | 43.7, 43.1 s | 31.3, 27.4, 27.5, 27.4 s |
| 2048², s / step | 11.91 | 8.84, 8.82, 8.91 |
| 2048², total | 104.2 s | 79.8, 79.6, 80.4 s |

`--dit-resident-gb 10` (md5 equal to off) keeps about half the store loaded, which saves those blocks' reads:

| M6 | s / step | total | peak |
|---|---:|---:|---:|
| 1024², streamed, before the fix (n=2) | 4.94 | 43.6 s | 8.1 GB |
| 1024², 10 GB resident, before the fix (n=2) | 3.63 | 33.2 s | 12.5 GB |
| 2048², streamed / 10 GB resident, before the fix | 11.89 / 10.44 | 104.2 / 92.5 s | 8.1 / 13.5 GB |
| 1024², 10 GB resident, with the fix | 2.49 | 24.0 s | 12.5 GB |

With the read overlapping, resident blocks pay only while a block's work is shorter than its read (about 45 ms at
1,061 rows, 180 ms at 4,135). The GEMM tile 128/64/4/2, faster in isolation (below), was slower for pictures once the read
overlapped, so `--w8a8-tile` (default off) is not used for images; the video fast path uses it (95.8 -> 92.6 s): 2048² 9.66 / 9.57 against 8.84 / 8.82 / 8.91 s per step, 1024² 2.93 against 2.91.

### Few-step (pDMD 2-NFE LoRA stacked on the P-Image LoRA, M5 Ultra streamed, 2048²)

| | 8 steps | 2 forwards | 4 forwards |
|---|---:|---:|---:|
| T2I (three prompts) | 21.5-25.0 s | 9.4-11.1 s | 13.4-15.4 s |
| edit, 1 / 2 pictures | 31.9 / 42.5 s | 14.6 / 18.1 s | 20.6 / 25.9 s |

Clean images, but a different look: more contrast and a crisper, over-sharpened texture (skin, wool); one painting
prompt came out in another style. Usable as a draft mode, not as a replacement.

### Projections and attention (microbenchmarks)

`scripts/bench_block_gemm.py`, one block's four projections x 52 blocks = one step:

| rows | M5 Ultra BF16 / W8A8 / 8-bit qmm | M6 BF16 / W8A8 / 8-bit qmm |
|---:|---:|---:|
| 1,061 | 0.55 / 0.33 / 0.60 s | 5.43 / 1.94 / 3.39 s |
| 4,133 | 2.07 / 1.17 / 2.12 s | 20.30 / 8.06 / 13.21 s |
| 7,300 | 3.68 / 1.90 / 3.71 s | 30.46 / 15.44 / 23.00 s |

`scripts/bench_sdpa_heads.py`, one attention call over 56 heads vs one head per call, per block:

| rows | M5 Ultra | M6 |
|---:|---:|---:|
| 1,061 | 1.5 vs 4.9 ms | 3.0 vs 4.3 ms |
| 4,133 | 6.3 vs 16.8 ms | 29.8 vs 35.9 ms |
| 7,300 | 19.2 vs 31.6 ms | 98.3 vs 97.8 ms |
| 14,300 | 72.6 vs 80.4 ms | 456.5 vs 351.7 ms |
| 20,000 | 145.2 vs 181.2 ms | 1,117 vs 758 ms |

So: one call on the M5 Ultra at every size; on the M6 one call below about 8,000 rows and one head per call above.

`scripts/bench_w8a8_peak.py` and `scripts/ab_w8a8_tile.py` (int8 GEMM alone, interleaved, 7 rounds), per step:

| | M5 Ultra | M6 |
|---|---:|---:|
| int8 GEMM peak (8192³, best tile) | 178 TOPS | 35.0 TOPS |
| bf16 `mx.matmul` (8192³) | 96 TFLOPS | 11.4 TFLOPS |
| 4 projections at 4,133 rows, default tiles | 1.09 s (151 TOPS) | 6.63 s (25 TOPS) |
| the same with 128/64/4/2 | | 5.32 s (31 TOPS) |
| 1,061 rows, default -> 128/64/4/2 | | 2.00 -> 1.42 s |
| 15,476 rows, default -> 128/64/4/2 | | 21.74 -> 20.72 s |
| activation kernels (rotation + quantization) at 4,133 rows | 0.08 s | 0.23 s |

fc2 (K = 14,336) stays at 19-22 TOPS on the M6 at every tile; the other three reach 32-35 TOPS with 128/64/4/2.
In the pipeline (forward profiler, 2048², before the fix) the four projections took 6.3 s of a 12.2 s step, attention
2.2 s and the block-read stall 2.9 s.

### Image decoder (M5 Ultra, 2048² latent, decode only, n=3)

| setting | seconds | vs BF16 decoder |
|---|---:|---|
| BF16 | 9.85 | |
| 16 tiles per batch | 5.81 | 59.8 dB |
| W8A8 fused | 5.63 | 54.2 dB |
| W8A8 fused + 16 tiles per batch | 2.94 | 54.2 dB |
| 512-pixel tiles | | 23.8 dB: changes the picture, not used |

## The sample pictures

`docs/img/p-image-samples.jpg` shows four 2048x2048 results of this image path (merged W8A8 store, 8 steps), made
on the M5 Ultra through the skill in one batch job. The requests as the engine received them:

| | task | request | seed | input pictures | engine time |
|---|---|---|---:|---|---:|
| 1 | text to image | A red fox standing in fresh snow in a quiet birch forest, soft morning light, photoreal wildlife photograph, shallow depth of field. | 7 | | 20.7 s |
| 2 | edit | Give the fox in `<Picture 1>` a red knitted scarf around its neck. Keep everything else exactly the same. | 7 | 1 | 46.9 s |
| 3 | two-picture edit | The fox from `<Picture 1>` wearing the straw sun hat from `<Picture 2>`. Keep the fox, the snow and the forest the same. | 7 | 1, then 4 | 60.4 s |
| 4 | text to image | A product photograph of a wide-brimmed straw sun hat with a black ribbon, on a plain white background. | 11 | | |

The times are each picture's own engine time in the batch; the first picture's includes the loads the batch shares.
All four are AI-generated with P-Image-OSS.
