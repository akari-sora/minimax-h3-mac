# 24GB Apple M6 Mac mini 上的两步快速路径

[两台 Mac 的实测和复现命令](fox-benchmark.md) · 256 GB M5 Ultra 狐狸视频的中位数为原版 148.88 秒、快速 25.10 秒（5.93 倍）。

在一台 24GB 内存的 Apple M6 Mac mini 上，skill 实际运行的快速路径生成一段 864x480、5 秒、带立体声音频的视频：
狐狸提示词用时 **91.5 s，而不是 441.3 s（4.82x）**，对照在同一会话中（见下）。每个开关都是命令行参数，默认关闭，
所以原版路径保持不变。

第一次结论（2026-12-20）只用预设：狐狸提示词用时 **113.2 s，而不是 443.1 s（3.91x）**；语音提示词用时
**113.0 s，而不是 443.9 s（3.93x）**。本页大部分内容记录的是那次结论及其方法。

## 同一会话的对照（2026-12-21）

原版命令与 skill 实际运行的快速路径在同一会话中交替运行，各 3 次：狐狸提示词、种子 43、864x480、5 秒，用
`/usr/bin/time`（real）计时引擎命令，两边都像生产工具一样开着剖析器。每组的重复运行，mp4 和 WAV 都相同（md5）。

| 组别 | 各次 | 中位数 | 相对原版 |
|---|---|---:|---:|
| 原版命令：Turbo-v4 LoRA、4 NFE（输出与第一次结论的对照相同） | 441.29, 441.37, 440.22 s | 441.3 s | 1.00x |
| 快速路径，默认 GEMM tile：下面的预设 + `--dit-cache-mb 6144` + `--video-vae-w8a8 fused` | 94.13, 95.06, 94.34 s | 94.3 s | 4.68x |
| skill 实际运行的快速路径：再加 `--w8a8-tile 128/64/4/2` | 91.38, 91.46, 91.65 s | **91.5 s** | **4.82x** |

加上的参数都在开关表里：`--dit-cache-mb 6144`（md5 相同，峰值约 9.8 GB，而不是 6.1 GB）、融合的 int8 视频解码器
（相对 bf16 的 PSNR 51.9 dB）和 GEMM tile（md5 相同；两组快速路径的 mp4 和 WAV 都相同）。`--w8a8-prefetch` 的预取重叠修复随图片路径一起加入，在这一轮之前
已让这个命令从 102.2 s 降到 95.8 s（3 次和 4 次的中位数，输出相同）。这一轮之后 skill 另外加上
`--w8a8-fc2-split-k 2`：mp4 和 WAV 相同（md5），耗时变化在每次运行的波动范围内，所以不另外声明，上面的数字不变。

![耗时：原版、早期快速路径与快速路径](img/perf-walltime.svg)

![狐狸：原版与快速路径，先后运行](img/m6-fox-stock-vs-fast.webp)

<sub>由 MiniMax H3 AI 生成。两次运行在同一台机器上先后进行，并非同时运行。每个计时器以 40 倍速回放该次运行实测的耗时（第一次结论的那两次运行）。
只展示狐狸提示词。</sub>

## 快速路径是什么

快速路径分三层：

1. **两步 pDMD 采样。** 用 pDMD 2-NFE LoRA 替换 Turbo-v4 LoRA，DiT 前向从四次减到两次。第一次前向在 448x256 的小画布上运行，
   再上采样到全尺寸。DiT 使用 W8A8 权重（int8 权重与激活，经 Hadamard 旋转）。
2. **额外一步仅音频的去噪前向。** 约 5 秒，让两步采样的语音达到原版水平（种子 44 时持平，种子 43 时更高）。
3. **逐位一致的加速与 int8 VAE 解码器。** 这些加速的输出 md5 相同。int8 解码器相对 bf16 解码器的 PSNR 为 41.3 dB。

| 配置 | 狐狸 | 语音 | 峰值内存 |
|---|---:|---:|---:|
| 原版：Turbo-v4 LoRA，4 NFE，INT8 DiT（较早的会话） | 442.5 s | 443.2 s | 8.3 GB |
| 早期快速路径：pDMD 2 NFE + W8A8 + 448x256 草稿 + 紧凑 VAE 分块 | 144.3 s | 144.8 s | 8.2-8.4 GB |
| 快速路径：上一行 + 全部开关 + 仅音频的一步（缓存命中） | 113.30, 113.24, 113.22 s | 112.82, 113.02, 113.12 s | 6.1 GB |
| 快速路径，冷启动的第一次运行（一次性构建 AdaLN 与 VAE 参数缓存） | 约 118.3 s（3.74x） | 约 118.3 s（3.75x） | 6.1 GB |
| 原版，不开剖析的检查，n=1 | 429.17 s | | |
| 快速路径，不开剖析的检查，n=1 | 114.36 s（3.75x） | | |
| 与快速路径交替运行的原版（对照组） | 445.65, 443.10, 442.94 s | 448.13, 443.13, 443.90 s | 7.9-8.5 GB |

结论比较的是快速路径与同一会话中与之交替运行的原版：每个提示词 n = 3，开头摘要给出的是中位数。
逐对比较的倍数为 3.91x 到 3.93x（狐狸）和 3.92x 到 3.97x（语音）；最慢的快速路径对最快的对照，仍有 3.909x 和 3.917x。
其他各行是同一台机器上较早会话的单次运行，引擎参数相同。若对比 [apple-m6-24gb.md](apple-m6-24gb.md) 中较旧的
480 s 原版 4-NFE 运行（较早的引擎、种子 42），快速路径是 4.24x；上面同一会话的对照才是更公平的比较。

## 时间花在哪里

![各阶段耗时：早期快速路径与快速路径](img/perf-breakdown.svg)

两步路径的大头是一次全画布 DiT 前向（57 秒）和视频 VAE 解码（28 秒）。在快速路径里，逐位一致的开关去掉了大部分
文本编码器时间（8.4 秒降到 2.1 秒）和 AdaLN 缓存构建（缓存命中时从 3.0 秒降到 0）。融合内核与预取让两次 DiT
前向少了 16 秒，int8 解码器让 VAE 解码少了 9 秒。仅音频的一步增加 4.9 秒。

## 预设

权重全部来自官方来源（本仓库不镜像任何权重）：

| 资源 | 来源 |
|---|---|
| MiniMax-H3 FL2VA 检查点（VAE、文本编码器、分词器） | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| INT8 DiT | [water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8) |
| 4-bit 流式文本编码器 | 用 `scripts/quantize_text_encoder.py` 在本地构建（[README](../README.zh-CN.md)） |
| pDMD 2-NFE LoRA | [pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora)，revision `3bc1bf125da7`，`lora_model_0.safetensors`，sha256 `3179e630c3fbd96b9ad7aec3a54fe23fa0ddc63e4afb64607f10cdb3d05c862a` |
| W8A8 DiT 权重目录 | 用 `scripts/convert_int8_w8a8.py` 从 INT8 DiT 在本地构建（见下） |

```bash
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora

# 每个 block 的四个大投影转成 int8 权重，并用分块 Hadamard 矩阵旋转；
# 一次只处理一个 block（峰值约 3 GB），并写出记录每个 sha256 的清单
python scripts/convert_int8_w8a8.py \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 --out models/H3-W8A8-hadamard
```

完整命令，按层分组。参数与实测运行相同，但省略了 `--forward-profile-json` 和 ffmpeg 路径，并缩短了路径：

```bash
PROMPT="$(cat examples/int8-turbo-768x448/prompt.txt)"

BASE=(--checkpoint models/MiniMax-H3/FL2VA
      --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8
      --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit
      --profile quality --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache
      --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off
      --video-vae-dtype bfloat16 --require-muxed-mp4
      --resolution 864x480 --duration 5 --seed 43)

# 1. 两步 pDMD：448x256 草稿、W8A8 DiT、响度、VAE 解码设置
PDMD=(--turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 1.0 --turbo-lora-alpha 128
      --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6
      --draft-resolution 448x256 --draft-upsample bilinear
      --w8a8-weights models/H3-W8A8-hadamard --fc2-split-k 4 --audio-loudness-lufs -16
      --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache
      --video-vae-decode-overlap 32 --video-vae-tight-tiles)

# 2. 额外一次仅音频的去噪前向，不带视频行
AUDIO=(--audio-extra-steps 1 --audio-extra-context none)

# 3. 逐位一致的加速，然后是 int8 VAE 解码器
SAME=(--text-encoder-fast-stream --adaln-disk-cache cache/adaln
      --lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal
      --w8a8-prefetch --video-vae-decoder-only --video-vae-param-cache cache/vae-params)
VAE8=(--video-vae-w8a8 all)

python scripts/generate.py "$PROMPT" "${BASE[@]}" "${PDMD[@]}" "${AUDIO[@]}" "${SAME[@]}" "${VAE8[@]}" \
  --output out/fox-fast.mp4
```

两个缓存目录在第一次运行时写入，这次运行约多花 5.1 秒（总计约 118.3 秒）。缓存键取决于预设而不是提示词，
所以同一预设之后的每次运行都会命中缓存，就像上面的耗时。
`--forward-profile-json FILE` 会写出图表所用的阶段剖析数据。

**更快的预设。** 再加上 `--dit-cache-mb 6144`，并把 `--video-vae-w8a8 all` 换成 `--video-vae-w8a8 fused`，狐狸提示词约
104 秒（开剖析 104.14 s，约 4.25x；不开剖析 104.84 s 和 106.49 s，约 4.06x），峰值内存约 10 GB，而不是 6.1 GB。
这是 n = 1，不属于 n = 3 的结论。

## 各个开关

![狐狸提示词上逐个开关的 A/B](img/perf-switches.svg)

前五行各自是单独打开一个开关、与早期快速路径（144.67 秒，狐狸，每项一次运行）的对比。五个一起打开时为
110.64 秒，比各自单独效果之和多省 5.5 秒。仅加载解码器那一行是相对五个一起打开的结果，两行音频则相对它前一次运行，都在第二个会话中测得。最后两行相对快速路径，各运行一次，在第三个会话中测得。

| 参数 | 作用 | 狐狸耗时 | 输出 |
|---|---|---:|---|
| `--text-encoder-fast-stream` | MLX 惰性加载，并异步预读接下来的文本编码器层（字节相同，计算图相同） | -5.4 s（文本编码器连同加载约 3 s） | md5 相同 |
| `--adaln-disk-cache DIR` | 把精确的 AdaLN 调制表存到磁盘，以 DiT 权重、LoRA 和时间步表为键，之后直接读回 | 缓存命中 -3.1 s（首次构建缓存的冷运行 +3.4 s） | md5 相同 |
| `--lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal` | 五个感知 LoRA 的融合 Metal 内核：q/k/v 的 LoRA 加法 + q/k RMSNorm + RoPE + SDPA 布局一次完成；各注意力头输出直接写成输出投影的布局；带 LoRA 增量的 SwiGLU；两处带 LoRA 增量的门控残差；AdaLN 的 gather + 仿射 | -6.8 s | md5 相同 |
| `--w8a8-prefetch` | 当前 block 计算时，预先加载下一个 block 转换好的 W8A8 投影 | -5.1 s | md5 相同 |
| `--video-vae-w8a8 all` | 视频 VAE 解码器的投影改用 W8A8 Hadamard int8 矩阵乘法，由已加载的权重转换（无需额外下载） | -8.1 s；峰值 8.3 降到 6.5 GB | 相对 bf16 解码器 PSNR 41.3 dB |
| `--video-vae-decoder-only --video-vae-param-cache DIR` | 加载视频 VAE 时不带编码器（解码从不使用），并原样存储、读回解码器加载后的参数（已转换类型、channels-last） | -2.8 s | md5 相同 |
| `--audio-extra-steps 1 --audio-extra-context none` | 额外一次仅音频的去噪前向，不带视频行 | +5.0 s | 新的音频（见下文） |
| `--audio-extra-steps 1 --audio-extra-context draft` | 同样的前向，以草稿视频行作为上下文 | 约 +15 s | 新的音频（见下文） |
| `--dit-cache-mb 6144`（更快的预设） | 在 DiT 前向期间保留最多 6,144 MB 的 MLX 缓冲缓存，中间结果复用而不重新分配 | -4.1 s；峰值约 9.8 GB | md5 相同 |
| 用 `--video-vae-w8a8 fused` 代替 `all`（更快的预设） | 同 `all`，再把 norm、bias、残差和 Q/K norm + rotary 融合在 int8 矩阵乘法前后 | -3.1 s | 原始帧 PSNR 51.9 dB（相对 bf16）；WAV 相同 |
| `--w8a8-tile 128/64/4/2`（skill 实际使用） | DiT 的每个 W8A8 投影都用同一个 int8 GEMM tile | -2.8 s（94.3 -> 91.5 s，同一会话，n=3） | md5 相同 |

“md5 相同”指在同一个种子下，MP4 和 WAV 文件的 md5 与不开该开关时相同。

## 音频质量：为什么要加仅音频的一步

只用两步时，语音变得不清楚：DNSMOS SIG 在种子 43 从 3.30（原版）掉到 2.58，在种子 44 从 3.38 掉到 2.76。再做一次完整前向能恢复音质，但视频会出现条纹。
因此 `--audio-extra-steps 1` 在草稿前向与全画布前向之间，只对音频行（491 行，而不是 15,476 行）多做一次去噪前向。
配合 `--audio-extra-context none` 时不放入任何视频行，所以只多花约 5 秒。

![DNSMOS SIG 与 OVRL，语音提示词](img/perf-audio.svg)

语音提示词，每个配置在每个种子下各运行一次；评分前音频统一归一化到 -23 LUFS（种子 43 的运行没有记录 BAK）：

| 种子 | 配置 | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | Whisper WER | SyncNet LSE-D（越低越好） | SyncNet LSE-C（越高越好） | SyncNet 偏移 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | 原版（4 步） | 3.30 | | 2.62 | | 9.30 | 3.87 | -1 |
| 43 | 早期快速路径（2 步，无音频步） | 2.58 | | 2.33 | | 9.76 | 3.83 | -1 |
| 43 | 快速路径，不带视频行的音频步 | **3.55** | | **3.10** | 0 | 8.97 | 4.64 | -1 |
| 43 | 带草稿视频行的音频步（约 15 秒） | 3.38 | | 2.89 | 0 | 9.30 | 4.46 | -1 |
| 44 | 原版（4 步） | 3.38 | 3.49 | 2.85 | | | | |
| 44 | 早期快速路径（2 步，无音频步） | 2.76 | 3.47 | 2.36 | | | | |
| 44 | 快速路径，不带视频行的音频步 | **3.55** | 3.26 | **2.84** | 0 | | | -1 |

额外的音频步让两步采样的语音达到原版水平：种子 44 时持平（OVRL 2.84 对 2.85，语音信号分更高、背景分更低），
种子 43 时更高（OVRL 3.10 对 2.62）。有 SyncNet 偏移数据的片段都是 -1 帧。SyncNet 自带的音频错位对照会让偏移
移动约 8 帧，所以口型同步没有变差。WER 0 表示 Whisper 的转写与预定台词一致。

狐狸提示词没有要求声音，加入音频步后，环境音变得更有音调、更偏低频。它也会轻微改变联合的视频潜变量：与不加这一步的
同一次运行相比，视频 PSNR 为 28.8 dB，肉眼看构图相同。

## 质量如何评判

两个问题分开判断：

1. **捷径造成的损伤**（草稿画布、W8A8、int8 解码器、紧凑解码分块）以*同一个模型*在全画布、同一种子下的结果为基准。
   阈值为：清晰度 >= 0.80x，光流运动量在 0.5-2x 之间，闪烁 <= 1.5x，1:1 肉眼检查无问题，DNSMOS SIG/OVRL
   降幅不超过 0.2。例如：W8A8 DiT 相对反量化 DiT，在狐狸上清晰度 1.00x、运动量 1.01x（语音上为 0.89x 和 1.04x）。
   int8 解码器的 PSNR 为 41.3 dB。逐位一致的开关用 md5 检查。
2. **模型的选择**（pDMD 2-NFE 对比原版 Turbo-v4 LoRA）靠肉眼和模型评分判断：DNSMOS P.835、Whisper WER 以及
   SyncNet LSE-D/LSE-C，而不是靠与原版视频的像素比值。在两个种子之间，同一个原版模型仅因构图不同，清晰度就变化了
   0.29x、运动量变化了 3.18x；而且 pDMD 取景比 Turbo-v4 更近。因此两个模型之间的单种子清晰度或运动量比值说明不了什么。

DNSMOS 是模型对听感测试的估计，不是人工 MOS。它针对语音定义，所以只对语音提示词报告。

## 方法

- **机器：** Mac mini，Apple M6（12 核 GPU），24GB 统一内存，MLX 0.32.0。每次运行 `/usr/bin/time` 报告的
  swap 次数都是 0。
- **负载：** 864x480、5 秒、124 帧，外加 5.17 秒立体声音频（15,476 个打包行），种子 43。两个提示词：
  `examples/int8-turbo-768x448/prompt.txt` 的狐狸（无语音），以及一个人对着镜头说一句短台词。只发布狐狸的媒体文件。
- **耗时：** 包住整个 `generate.py` 进程的 `/usr/bin/time -l` 的 `real`。包括模型加载、文本编码器、DiT、VAE 解码、
  音频解码和 MP4 封装。峰值是 macOS 的 peak memory footprint。
- **剖析：** 每次运行（对照组与候选一样）都开启了 `--forward-profile-json`。它会在每个被剖析的调用前后同步 GPU，
  所以两边的绝对时间都包含这部分开销。阶段图表来自这些剖析数据。
- **对照：** 生产环境使用的命令（Turbo-v4 LoRA、4 NFE、INT8 DiT），与快速路径使用同一个引擎版本，新开关全部关闭。
- **结论轮次：** 原版与快速路径在同一会话中交替运行，每个提示词各 3 次。比值为
  median(原版) / median(快速路径)。每组重复运行的输出 md5 都相同，所以各次之间的差异只来自计时。

## 局限

- **一台设备、计时只用一个种子、两个提示词。** 开关 A/B 每个开关只运行一次。结论为每个提示词
  n = 3。质量也在第二个种子上检查过。其他 Mac、分辨率和时长的结果会不同。
- **缓存命中。** 快速路径的计时中，AdaLN 缓存和 VAE 参数缓存都已命中。同一预设的第一次运行会一次性构建缓存：约多 5.1 秒，总计约 118.3 秒，即 3.74x（狐狸）和 3.75x（语音）。缓存键与提示词无关。
- **带剖析的计时。** 结论的两边都开启了剖析器，与生产工具一致。不开剖析的检查（n = 1，狐狸）中，原版对照 429.17 s
  （比开剖析少约 14 s），快速路径 114.36 s（多约 1 s），即 3.75x。
- **每个种子 n = 1 的模型评分。** 音频评分来自两个种子下各一段语音。加入音频步后，狐狸的音频特征会改变。pDMD 与 Turbo-v4
  是不同的蒸馏，所以视频不仅细节不同，构图也不同。
- **对照不受引擎版本影响。** 在已发布的引擎（生产代码，不含任何新开关）上重跑，对照耗时 441.70 s，输出与结论对照的 md5 相同。
- **视频质量没有单一数字。** 通过肉眼和测量对比来评判：快速路径是不同的采样器，帧本来就与原版不同，对它们计算保真度分数，测到的是这种差异而不是质量。
- **不是默认值。** 每个开关都需要手动开启。原版路径及其输出保持不变。

## 配音、录音驱动的视频与图片

这三类任务是在快速路径之后加入的。完整说明（每个开关、质量检查与原始表格）见 [docs/audio-jobs.md](audio-jobs.md) 和
[docs/p-image.md](p-image.md)（英文）；本节汇总两台 Mac 上的速度：

- 一台 24 GB 的 Apple M6 Mac mini，DiT block 从 SSD 流式读取；
- 一台 256 GB 的 Apple M5 Ultra，放得下的 block 常驻内存。

时间是引擎进程的墙钟时间（`/usr/bin/time -l`），页缓存与各项缓存均已预热，除注明 n 外为 3 次运行的中位数。引擎外面的
任务调度器还会加上自己的进程启动与检查时间。每个开关默认关闭；两台 Mac 上原样命令的输出（md5）都保持不变。

![两台 Mac 上的各项任务](img/perf-jobs.svg)

### 配音

![一句 5.1 秒台词：从原样命令到做法](img/perf-voice.svg)

一句 5.1 秒的台词（17 个字），种子 2，4 NFE：

| 路径 | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| 原样命令（BF16 DiT 流式读取，解码画面，输出 mp4） | 64.3 / 64.7 s (n=2) | 32.4 s |
| 做法：`--audio-only`、4-bit Ref2VA DiT、block 常驻、AdaLN 缓存、快速文本流、融合内核、不开剖析器 | **15.45 s** | **6.1 s** |
| 用 BF16 DiT 的做法（不构建 4-bit） | 39.6 s | |
| 用 W8A8 Ref2VA DiT 的做法 | 流式 24.8 s，保留 8 GB block 时 21.1 s (n=3) | 6.04 s (n=3) |
| 15 秒台词（63 个字）：原样命令 / 做法 | 78.0 s (n=1) / 31.5 s | 42.5 s (n=1) / 11.9 s |
| 一个进程里五句（`scripts/generate_worker.py`）对五个进程 | 123.0 s 对 128.6 s | 39.4 s 对 45.8 s |

在 24 GB 的 Mac 上最快的是 4-bit DiT，因为只有它能常驻内存；在 M5 Ultra 上最快的是 W8A8 DiT。四种音色、每种两个种子的
质量：BF16 与 4-bit 的字错误率都是 0，DNSMOS SIG 均值 3.27 与 3.26；W8A8 台词比 4-bit 台词更接近 BF16 的音色（说话人
相似度 0.990 对 0.935；M5 Ultra 上种子 3 的四句台词）。

### 录音驱动的视频

用 `--drive-audio` 锁定一段 5.15 秒的英语讲话录音，480x864，4 NFE，纯文本提示词，种子 7，除注明外每项运行一次：

| 路径 | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| 普通命令 | 511.5 s | 150.3 s（5 次的中位数） |
| 输出相同的开关（融合内核、缓冲区复用、快速文本流、只加载解码器的 VAE） | 461.7 s | |
| + BF16 block 常驻 | 放不下 | 80.2 s |
| + int8 融合视频 VAE 解码 | 397.3 s | 62.8 s (n=3) |
| 用 W8A8 Ref2VA DiT 代替 BF16 | **276.8 s** | **53.7-56.7 s**（四段视频） |

图片 + 音色参考的视频（480x864，流式读取，每项运行一次）：M6 上 BF16 479.0 s、W8A8 388.0 s，M5 Ultra 上 136.2 s 与
124.7 s。7 段可评分的锁定视频（v0.1 Ref2V Turbo 适配器）SyncNet 偏移都是 0；mp4 的声音就是这段录音（相关系数 0.99998）。

### 图片（P-Image-OSS）

合并后的 W8A8 权重目录，8 次前向：

| 任务 | M6 24 GB（block 流式读取） | M5 Ultra 256 GB（常驻） |
|---|---:|---:|
| 文生图，1024x1024 | **27.4 s** | **6.1 s** |
| 文生图，2048x2048 | **79.8 s** | **17.4 s** |
| 用一张图片编辑，2048x2048 | 272.2 s（预取修复之前） | 46.0 s |
| 同一台 Mac 上 PyTorch（MPS，BF16）的 diffusers | | 每张 1K 图片 5.6-5.9 s（另加 17.7 s 加载）；每张 2K 图片 22.3 s |
| `--batch` 中的一张 1K 图片 | | 3.7 s |

在 M6 上，图片路径一直受 block 读取所限，直到 `--w8a8-prefetch` 真正与计算重叠：1K 从 43.6 s 降到 27.4 s，2K 从
104.2 s 降到 79.8 s，md5 相同（见 [docs/p-image.md](p-image.md)）。

### 这些数字的局限

- 每种 Mac 只有一台，每项任务一个提示词（配音的质量检查用四种音色），n 如各表所示；有几项只运行了一次。
- W8A8 与 4-bit DiT 在同一种子下给出不同的视频或台词。它们的质量通过评分（SyncNet、DNSMOS、字错误率、说话人相似度、
  清晰度）和肉眼来比较，而不是用相对 BF16 的保真度数字。
- 只是引擎时间。通过任务调度器运行时，同一句台词会更久（进程启动、检查、切掉开头的引导音）。

## 复现图表

```bash
python scripts/make_perf_figures.py            # 从 docs/data/*.json 生成 docs/img/perf-*.svg
python scripts/make_perf_figures.py --check    # 若有图表过期则以 1 退出
scripts/make_fox_compare.sh STOCK.mp4 445.65 FAST.mp4 113.30   # docs/img/m6-fox-stock-vs-fast.webp
scripts/make_fox_compare.sh examples/m6-24gb-fox-fast/fox-864x480-stock.mp4 441.29 \
  examples/m6-24gb-fox-fast/fox-864x480-fast.mp4 91.46 docs/img/m6-fox-same-session.webp
```

数据文件包含本页的每个数字：`docs/data/m6-fast-path.json`（快速路径，含每次运行的耗时和剖析得到的阶段时间）和
`docs/data/new-job-types.json`（较新的任务类型）。
