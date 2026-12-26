[Home](../README.md) / [Get started](../README.md#tasks) / First video · English · [繁體中文](first-video.zh-TW.md) · [简体中文](first-video.zh-CN.md) · [日本語](first-video.ja.md)

# Your first video

Commands on this page run from the repository root.

After [installation](install.md), run the command below to make the AI-generated fox clip with MiniMax H3.
It writes 864×480 video with 5.17 s of stereo audio to `out/fox-fast.mp4` (seed 43). Keep the AI label when sharing.

The [published benchmark](fox-benchmark.md) has medians, after a warm-up, of 85.2 s on the 24 GB M6 and 18.2 s on the 256 GB
M5 Ultra (v0.3.0). Your first run takes longer: it builds two caches.

[The example folder](../examples/m6-24gb-fox-fast/) holds this clip, the stock clip of the same seed and their checksums.

**Generate** `out/fox-fast.mp4` (864x480, 5.17 s, stereo audio):

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

`--preset fast-24gb` runs exactly the full command below. Your own flags replace the preset's, and `--print-argv`
prints the full command without generating. The preset makes only this clip's canvas and length (864x480, 5 s,
text to video); if a model folder is missing, it stops before loading anything and prints the command that fixes
it. After `pip install .`, `minimax-h3-generate` does the same from any folder with `--models-dir /path/to/models`.
For clips with people in them there is a [second preset](#clips-with-faces).

<details>
<summary>Full preset command (fox prompt, seed 43)</summary>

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
  --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16 --require-muxed-mp4 \
  --sdpa-serial-heads-min-rows 8000 --video-vae-no-block-eval --w8a8-fused-residual \
  --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --audio-fast-activation --stream-mux
```

</details>

<details>
<summary>How the published timings were measured, cache, memory and ffmpeg</summary>

- The last seven flags are exact switches: fused W8A8 epilogues, the video decoder without one evaluation per block,
  one attention call for short sequences, the audio decoder's activations as Metal kernels and the MP4 written while
  the video decodes. They change only how the work is scheduled; the MP4 and WAV are the
  published ones. On an M5 Ultra the preset also passes `--sdpa-serial-heads 0` (one attention call over all heads)
  and three switches for the video decoder, `--video-vae-gpu-post --video-vae-batch-tiles 4
  --video-vae-one-pass-kernels`, with the same output. On an M6 it also passes three for the video decoder,
  `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2
  --video-vae-gpu-post`: about 1% faster (84.57 -> 83.72 s on the 24 GB M6, n=3), same output files. `--print-argv`
  says what was added. The v0.2.0 timings were measured without these switches. To match those sessions, add
  `--sdpa-serial-heads-min-rows 0 --no-video-vae-no-block-eval --no-w8a8-fused-residual --no-w8a8-fused-swiglu-quant
  --no-w8a8-fused-adaln-quant --no-audio-fast-activation --no-stream-mux` to the preset (on an M5 Ultra also
  `--sdpa-serial-heads 1 --no-video-vae-gpu-post --video-vae-batch-tiles 1 --no-video-vae-one-pass-kernels`, on an M6 also
  `--no-video-vae-one-pass-kernels --video-vae-gemm-tile off --no-video-vae-gpu-post`), or remove them from the
  expanded command. Their timings: [the switches](optimizations.md#the-switches).
- On other chips, M6 Pro and M6 Max included, these video decoder switches are off, also in the preset. What they do:
  [the switches](optimizations.md#the-switches).
- A chip gets its own flags only after we have measured them on that chip; today those are
  the M5 Ultra and the M6. On another Mac, try `--preset fast-24gb --sdpa-serial-heads 0` yourself and compare the
  time: the MP4 and WAV stay the same either way. Your own flag always wins over the preset's, `--sdpa-serial-heads 1`
  included.
- To match the settings of the v0.2.0 timings, add `--forward-profile-json out/fox-fast.profile.json` to the expanded
  command. For the original M6 session only, also remove `--w8a8-fc2-split-k 2`. The M5 Ultra session included it.
  A later M6 check found identical MP4 and WAV files with that flag and no gain beyond run-to-run variation.
- The command is the [preset](optimizations.md#preset), which groups the flags by layer, plus
  `--dit-cache-mb 6144`, `--video-vae-w8a8 fused` instead of `all`, `--w8a8-tile 128/64/4/2` and
  `--w8a8-fc2-split-k 2`. What each switch does and saves: [the switches](optimizations.md#the-switches).
- The first run builds AdaLN and VAE parameter caches in `cache/`. Later runs with the same settings can reuse
  them even if the prompt changes. Setup time depends on the machine and the cache state.
- Peak memory is about 10 GB, most of it the 6 GB buffer cache of `--dit-cache-mb 6144`. Without that flag it is
  6.1 GB and about 4 s slower (one run).
- ffmpeg is taken from `PATH`; `--ffmpeg /path/to/ffmpeg` or `MINIMAX_H3_FFMPEG` picks another one.
- The times are for 864x480 and 5 s. For a clip of your own, change the prompt and the seed.

</details>

## Clips with faces

`fast-24gb` is the quicker preset. On a face it can leave small black dots, like moles, or dark strokes, and its sound has a low
rumble. `clean-24gb` is for clips with people in them:

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

It makes the same size and length (864x480, 5 s, text to video) and takes longer. Both steps run on the full canvas, the 2-step LoRA
works at 0.7 of its strength, and the 4-step LoRA makes the sound first; everything else is as in `fast-24gb`. It needs that LoRA as
one more download, about 0.8 GB ([Install](install.md)).

A clip takes 132 s on the 24 GB M6 and 27.7 s on the 256 GB M5 Ultra (medians of three; `fast-24gb`, taken in turn, 84.5 and 19.1 s).
The first clip took 140 and 31.7 s, because it also builds caches that later clips read. Memory use peaks at 9.6 GB on the M6 and
9.4 GB on the M5 Ultra. On the day of these runs the M5 Ultra was slower than in the session behind the 18.2 s above; the cause is
not known. v0.3.0, run in turn with v0.4.0 on it that day, took about the same time: 18.9 to 20.1 s against 18.8 to 19.9 s.
What was compared, and where the dots come from:
[Quality](quality.md#dots-and-strokes-on-faces).

Both presets make clips from text only. A clip that starts from a picture needs other flags, because the 2-step LoRA draws another
person: [Clips that start from a picture](quality.md#clips-that-start-from-a-picture).

---

← Prev: [Install](install.md) · Next: [Benchmarks and method](bench-method.md) → · [Troubleshooting](troubleshooting.md)
