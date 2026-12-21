[Home](../README.md) / [Get started](../README.md#tasks) / First video · English · [繁體中文](first-video.zh-TW.md) · [简体中文](first-video.zh-CN.md)

# Your first video

Commands on this page run from the repository root.

After [Install](install.md), one command makes the fox clip from the top of the README: 864x480, 5.17 s with stereo
audio, seed 43, written to `out/fox-fast.mp4`. It took 91.5 s on a 24 GB Apple M6 and 25.10 s on a 256 GB M5 Ultra
(medians of 3, warm caches; [Benchmarks and method](bench-method.md)). The clip is AI-generated with MiniMax H3:
say so wherever you share it.

[The example folder](../examples/m6-24gb-fox-fast/) holds this clip, the stock clip of the same seed and their checksums.

**Generate** `out/fox-fast.mp4` (864x480, 5.17 s, stereo audio):

<details open>
<summary>Full reproduction command (fox prompt, seed 43)</summary>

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
  --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16 --require-muxed-mp4
```

</details>

<details>
<summary>Which flags the 91.5 s needs, the first run, memory, ffmpeg</summary>

- Every flag above was in the measured 91.5 s runs except `--w8a8-fc2-split-k 2`, which came later (the same mp4 and
  WAV, timing within run-to-run variation). Those runs also passed `--forward-profile-json FILE`: the profiler was on
  in both arms of the control. Drop a flag and it is no longer the measured command.
- The command is the [preset](optimizations.md#preset), which groups the flags by layer, plus
  `--dit-cache-mb 6144`, `--video-vae-w8a8 fused` instead of `all`, `--w8a8-tile 128/64/4/2` and
  `--w8a8-fc2-split-k 2`. What each switch does and saves: [the switches](optimizations.md#the-switches).
- The first run builds the AdaLN and VAE parameter caches in `cache/` and takes about 5 s longer. The cache key
  depends on the preset, not on the prompt, so later runs are warm.
- Peak memory is about 10 GB, most of it the 6 GB buffer cache of `--dit-cache-mb 6144`. Without that flag it is
  6.1 GB and about 4 s slower (one run).
- ffmpeg is taken from `PATH`; `--ffmpeg /path/to/ffmpeg` or `MINIMAX_H3_FFMPEG` picks another one.
- The times are for 864x480 and 5 s. For a clip of your own, change the prompt and the seed.

</details>

---

← Prev: [Install](install.md) · Next: [Benchmarks and method](bench-method.md) → · [Troubleshooting](troubleshooting.md)
