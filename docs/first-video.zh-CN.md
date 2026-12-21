[首页](../README.zh-CN.md) / [入门](../README.zh-CN.md#任务) / 第一个视频 · [English](first-video.md) · [繁體中文](first-video.zh-TW.md) · 简体中文

# 第一个视频

本页命令都在仓库根目录运行。

完成[安装](install.zh-CN.md)后，一条命令就能生成 README 最上面那段狐狸视频：864x480、5.17 秒、立体声、种子 43，输出到
`out/fox-fast.mp4`。在 24GB 的 Apple M6 上需 91.5 秒，在 256GB 的 M5 Ultra 上需 25.10 秒（3 次的中位数，缓存已热；
[测速与方法](bench-method.zh-CN.md)）。这段视频由 MiniMax H3 以 AI 生成，分享时请注明。

[示例文件夹](../examples/m6-24gb-fox-fast/)（英文）里有这段视频、同一种子的原版视频，以及它们的哈希。

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、立体声）：

<details open>
<summary>完整复现命令（狐狸提示词，种子 43）</summary>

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
<summary>91.5 秒需要哪些参数、第一次运行、内存、ffmpeg</summary>

- 上面每个参数都在实测 91.5 秒的那几次运行里，只有 `--w8a8-fc2-split-k 2` 是之后才加的（mp4 和 WAV 相同，耗时变化在每次
  运行的波动范围内）。那几次运行另外加了 `--forward-profile-json FILE`：对照的两边都开着剖析器。少一个参数，就不再是实测的那条命令。
- 这条命令就是[预设](optimizations.zh-CN.md#预设)（那里按层分组列出参数），再加上 `--dit-cache-mb 6144`、用
  `--video-vae-w8a8 fused` 代替 `all`、`--w8a8-tile 128/64/4/2` 和 `--w8a8-fc2-split-k 2`。每个开关做什么、省多少：
  [各个开关](optimizations.zh-CN.md#各个开关)。
- 第一次运行会在 `cache/` 建立 AdaLN 和 VAE 参数缓存，多花约 5 秒。缓存的键取决于预设，不取决于提示词，所以之后的运行都是热的。
- 峰值内存约 10 GB，大部分是 `--dit-cache-mb 6144` 的 6 GB 缓冲缓存。不加这个参数是 6.1 GB，约慢 4 秒（一次运行）。
- ffmpeg 从 `PATH` 查找；要用别的，加 `--ffmpeg /path/to/ffmpeg` 或设置 `MINIMAX_H3_FFMPEG`。
- 时间是在 864x480、5 秒下测的。要生成自己的视频，换掉提示词和种子。

</details>

---

← 上一步：[安装](install.zh-CN.md) · 下一步：[测速与方法](bench-method.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
