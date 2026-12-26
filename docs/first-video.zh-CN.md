[首页](../README.zh-CN.md) / [入门](../README.zh-CN.md#任务) / 第一个视频 · [English](first-video.md) · [繁體中文](first-video.zh-TW.md) · 简体中文 · [日本語](first-video.ja.md)

# 第一个视频

本页命令都在仓库根目录运行。

完成[安装](install.zh-CN.md)后，用下方命令就能生成首页的狐狸视频。文件会保存到 `out/fox-fast.mp4`，使用种子 43，
画面为 864×480，含 5.17 秒立体声。分享时请标明视频由 MiniMax H3 以 AI 生成。

[公开测速](fox-benchmark.md)（英文）先预热一次之后的中位数：24 GB M6 为 85.2 秒，256 GB M5 Ultra 为 18.2 秒（v0.3.0）。
第一次运行会比较久，因为要建立两个缓存。

[示例文件夹](../examples/m6-24gb-fox-fast/)（英文）里有这段视频、同一种子的原版视频，以及它们的哈希。

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、立体声）：

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

`--preset fast-24gb` 运行的正是下面的完整命令。你自己加的参数会替换预设里的，加 `--print-argv` 则只打印完整命令、
不生成。这个预设只做这段视频的画面尺寸和长度（864x480、5 秒、文生视频）；缺少模型文件夹时，它在加载任何东西之前
就停下，并打印补齐的命令。用 `pip install .` 安装包之后，`minimax-h3-generate` 加上 `--models-dir /path/to/models`
在任何文件夹都能做同样的事。视频里有人的话，另外有[第二个预设](#有人脸的视频)。

<details>
<summary>展开预设的完整命令（狐狸提示词，种子 43）</summary>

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
<summary>测速设置、首次运行、内存与 ffmpeg</summary>

- 最后七个参数是不改变输出的开关：融合的 W8A8 收尾运算、视频解码器不再每个 block 求值一次、短序列的注意力
  一次算完、音频解码器的激活函数改用 Metal 内核，以及边解码视频边写 MP4。
  它们只改变运算调度，MP4 与 WAV 和公开版本相同。在 M5 Ultra 上，预设还会加上
  `--sdpa-serial-heads 0`（所有注意力头一次算完）和视频解码器的三个开关 `--video-vae-gpu-post
  --video-vae-batch-tiles 4 --video-vae-one-pass-kernels`，输出相同。在 M6 上则会加上视频解码器的三个开关
  `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2
  --video-vae-gpu-post`：约快 1%（24GB 的 M6，84.57 -> 83.72 s，n=3），输出文件相同。`--print-argv` 会注明加了哪些。
  v0.2.0 的测速没有这些开关。
  复现那些场次时，在预设后加上 `--sdpa-serial-heads-min-rows 0 --no-video-vae-no-block-eval
  --no-w8a8-fused-residual --no-w8a8-fused-swiglu-quant --no-w8a8-fused-adaln-quant --no-audio-fast-activation
  --no-stream-mux`（M5 Ultra 再加 `--sdpa-serial-heads 1 --no-video-vae-gpu-post
  --video-vae-batch-tiles 1 --no-video-vae-one-pass-kernels`，M6 再加 `--no-video-vae-one-pass-kernels
  --video-vae-gemm-tile off --no-video-vae-gpu-post`），或从展开的命令中删掉它们。各自省多少：[各个开关](optimizations.zh-CN.md#各个开关)。
- 在其他芯片上（包括 M6 Pro 和 M6 Max），视频解码器的这些开关默认关闭，预设也不会加上。用途见[各个开关](optimizations.zh-CN.md#各个开关)。
- 只有我们测过的芯片才会加上专属参数，目前只有 M5 Ultra 和 M6 有。在其他 Mac 上，可以自己试
  `--preset fast-24gb --sdpa-serial-heads 0` 并比较耗时，两种设置的 MP4 和 WAV 都相同。你自己加的参数总是优先于预设，
  包括 `--sdpa-serial-heads 1`。
- 要复现 v0.2.0 的测速，请在展开的命令中加入 `--forward-profile-json out/fox-fast.profile.json`。M6 测速时还没有
  `--w8a8-fc2-split-k 2`，复现该次测试时要移除。M5 Ultra 保留这项参数。M6 补测时，两种设置的 MP4 与 WAV
  完全相同，耗时差在逐次波动范围内。
- 这条命令就是[预设](optimizations.zh-CN.md#预设)（那里按层分组列出参数），再加上 `--dit-cache-mb 6144`、用
  `--video-vae-w8a8 fused` 代替 `all`、`--w8a8-tile 128/64/4/2` 和 `--w8a8-fc2-split-k 2`。每个开关做什么、省多少：
  [各个开关](optimizations.zh-CN.md#各个开关)。
- 第一次运行会在 `cache/` 建立 AdaLN 和 VAE 参数缓存。耗时取决于机器与缓存状态。之后使用相同设置时，
  即使更换提示词也能沿用。
- 峰值内存约 10 GB，大部分是 `--dit-cache-mb 6144` 的 6 GB 缓冲缓存。不加这个参数是 6.1 GB，约慢 4 秒（一次运行）。
- ffmpeg 从 `PATH` 查找；要用别的，加 `--ffmpeg /path/to/ffmpeg` 或设置 `MINIMAX_H3_FFMPEG`。
- 时间是在 864x480、5 秒下测的。要生成自己的视频，换掉提示词和种子。

</details>

## 有人脸的视频

`fast-24gb` 是比较快的预设。它有时会在脸上留下像痣一样的小黑点或黑色笔画，声音底下也有低沉的轰鸣。视频里有人时，用 `clean-24gb`：

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

做出来的画面尺寸和长度一样（864x480、5 秒、文生视频），花的时间更长。区别是：两步都在全尺寸上算，两步 LoRA 只用 0.7 的强度，
声音先由四步 LoRA 做好；其他都和 `fast-24gb` 相同。这个四步 LoRA 要另外下载，约 0.8 GB（[安装](install.zh-CN.md)）。

一段视频在 24 GB M6 上花 132 秒，在 256 GB M5 Ultra 上花 27.7 秒（三次的中位数；轮流跑的 `fast-24gb` 是 84.5 秒和 19.1 秒）。
第一段还要建缓存给之后的视频用，花 140 秒和 31.7 秒。内存用量的峰值，M6 是 9.6 GB，M5 Ultra 是 9.4 GB。
这次量的那天，M5 Ultra 比量出上面 18.2 秒的那一场慢，原因不明。同一天在同一台上轮流跑 v0.3.0 和 v0.4.0，时间差不多：18.9 到 20.1 秒，和 18.8 到 19.9 秒。
比较过哪些视频、黑点从哪里来：[质量](quality.zh-CN.md#脸上的黑点和笔画)。

两个预设都只做文生视频。从一张图开始的视频要用另一组参数，因为两步 LoRA 会画成另一个人：
[从一张图开始的视频](quality.zh-CN.md#从一张图开始的视频)。

---

← 上一步：[安装](install.zh-CN.md) · 下一步：[测速与方法](bench-method.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
