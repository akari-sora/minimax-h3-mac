[首页](../README.zh-CN.md) / [测速](../README.zh-CN.md#任务) / 优化 · [English](optimizations.md) · [繁體中文](optimizations.zh-TW.md) · 简体中文

# 优化：速度从哪里来

本页命令都在仓库根目录运行。

### 4.82x 从哪里来

在 v0.1.0 的[对照场次](bench-method.zh-CN.md#同一会话的对照2026-12-21)（24GB M6）中，原版命令 441.3 秒，快速路径用默认 GEMM tile 为 94.3 秒，加上
`--w8a8-tile 128/64/4/2` 为 91.5 秒。[当前的时间](fox-benchmark.md)（英文）。下面每一项都是命令行开关，默认关闭。按它们对输出的影响，分成三组：

| 组别 | 开关 | 输出 | 测量 |
|---|---|---|---|
| **逐位一致的工程优化** | 更快的文本编码器流式加载、AdaLN 磁盘缓存、五个感知 LoRA 的融合 Metal 内核、W8A8 路径的调度（下一个 block 预取、所有投影共用一个 int8 GEMM tile；W8A8 权重本身在下一行）、只加载 VAE 解码器并配合参数缓存、DiT 缓冲缓存 | 开与不开，mp4 和 WAV 都相同（md5），同一种子 | GEMM tile 在同一会话：94.3 → 91.5 秒（各 3 次）；其余是两步路径上各跑一次的 A/B（[开关表](optimizations.zh-CN.md#各个开关)） |
| **近似，对照同一个模型评判** | W8A8 DiT 权重（int8 权重与激活，经 Hadamard 旋转）、int8 视频 VAE 解码器、更紧的 VAE 解码 tile | 输出会变，但在[设定的阈值](quality.zh-CN.md#质量如何评判)内：W8A8 DiT 对反量化 DiT，狐狸的锐度 1.00x、运动 1.01x；融合 int8 解码器对 bf16 的原始帧 PSNR 为 51.9 dB；VAE 解码 tile 没有单独的数字 | int8 解码器是各跑一次的 A/B（[开关表](optimizations.zh-CN.md#各个开关)）；W8A8 DiT 和 VAE 解码 tile 没有单独计时 |
| **需手动开启的采样改动** | 用 pDMD 2-NFE LoRA 代替 4 步 Turbo-v4 LoRA，两次前向的第一次在 448x256 草稿画布上，再加一步仅音频的去噪（`--audio-extra-steps 1 --audio-extra-context none`） | 同一种子下是另一段视频（见上图），用模型分数（每个种子各一次）和肉眼评判：语音 DNSMOS OVRL 在种子 44 为 2.84（原版 2.85），种子 43 为 3.10（原版 2.62），不加音频步时为 2.36 / 2.33；SyncNet 偏移不变（-1 帧），口型同步没有变差 | 音频步：+5.0 秒（一次）；两步采样没有和其他组分开计时 |

4.82x 在这三组之间怎么分（例如原版 4 步命令加上逐位一致的开关，对照原版命令）还没测，所以这里不给比例。

![音频质量：DNSMOS SIG 与 OVRL](img/perf-audio.svg)

以下依次是[阶段耗时拆分](#时间花在哪里)、[完整的预设命令与权重](#预设)（只给官方链接）、[逐个开关的 A/B](#各个开关)。
质量评判方法见[质量检查](quality.zh-CN.md#质量如何评判)，计时方法与局限见[测速与方法](bench-method.zh-CN.md#方法)。
计时只用一个种子；原版路径保持不变。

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
其他各行是同一台机器上较早会话的单次运行，引擎参数相同。若对比 [apple-m6-24gb.md](apple-m6-24gb.md)（英文） 中较旧的
480 s 原版 4-NFE 运行（较早的引擎、种子 42），快速路径是 4.24x；[同一会话的对照](bench-method.zh-CN.md#同一会话的对照2026-12-21)才是更公平的比较。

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
| 4-bit 流式文本编码器 | 用 `scripts/quantize_text_encoder.py` 在本地构建（[INT8 路线](int8.zh-CN.md#2-构建低内存-mlx-4-bit-text-encoder)） |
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

`--audio-loudness-lufs -16` 对整条音轨施加一个固定增益，并保证真峰值不超过 -1 dBTP。很小声的音轨需要很大的增益，
底噪也会跟着提高同样的幅度。`--audio-loudness-max-gain-db 20` 限制这个增益；视频声音会停在目标以下，日志那一行会写明
受到上限限制。不加这个参数就没有上限。三个未使用这个 LoRA 的小声视频（解码后 -44 到 -55 LUFS）原本会提高 28 到 34 dB，
5 kHz 以上的底噪变成 -37 到 -45 dBFS；上限设为 20 dB 时，底噪是 -46 到 -58 dBFS，视频响度停在 -24 到 -35 LUFS
（由完成的音轨计算；底噪取每 50 毫秒音量的第 10 百分位）。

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
| `--video-vae-decoder-only --video-vae-param-cache DIR` | 加载视频 VAE 时不带编码器（解码从不使用），并原样存储、读回解码器加载后的参数（已转换类型、channels-last；4.8 GB；旧版本的文件一天没用到就会删掉） | -2.8 s | md5 相同 |
| `--audio-extra-steps 1 --audio-extra-context none` | 额外一次仅音频的去噪前向，不带视频行 | +5.0 s | 新的音频（[质量](quality.zh-CN.md#音频质量为什么要加仅音频的一步)） |
| `--audio-extra-steps 1 --audio-extra-context draft` | 同样的前向，以草稿视频行作为上下文 | 约 +15 s | 新的音频（[质量](quality.zh-CN.md#音频质量为什么要加仅音频的一步)） |
| `--sound-lora 路径`（代替 `--audio-extra-steps`） | 先做声音：四步 LoRA 在一个 160x96 的视频旁边跑四次前向；之后两步 LoRA 只画画面 | 比多一步的做法 +7.8 s（96.1 -> 103.9 s，各一次） | 新的音频（[质量](quality.zh-CN.md#先做声音低频轰鸣变小10-秒的视频台词正确)） |
| `--picture-prompt 文字`（搭配 `--sound-lora`） | 画面的前向用另一份提示词，和主提示词在文字编码器里一次算完；声音照主提示词 | 量不出差别 | 新的画面：台词不会烧成字幕（[质量](quality.zh-CN.md#台词变成字幕)） |
| `--dit-cache-mb 6144`（更快的预设） | 在 DiT 前向期间保留最多 6,144 MB 的 MLX 缓冲缓存，中间结果复用而不重新分配 | -4.1 s；峰值约 9.8 GB | md5 相同 |
| 用 `--video-vae-w8a8 fused` 代替 `all`（更快的预设） | 同 `all`，再把 norm、bias、残差和 Q/K norm + rotary 融合在 int8 矩阵乘法前后 | -3.1 s | 原始帧 PSNR 51.9 dB（相对 bf16）；WAV 相同 |
| `--w8a8-tile 128/64/4/2`（完整快速设置） | DiT 的每个 W8A8 投影都用同一个 int8 GEMM tile | -2.8 s（94.3 -> 91.5 s，同一会话，n=3） | md5 相同 |
| `--sdpa-serial-heads-min-rows 8000 --video-vae-no-block-eval --w8a8-fused-residual --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --audio-fast-activation --stream-mux`（预设，所有芯片） | 少于 8,000 行时 SDPA 一次调用；ViT 视频解码器每个 tile 求值一次，而不是每个 block 一次；out／fc2 的 W8A8 GEMM 直接写出门控残差；LoRA SwiGLU 与 AdaLN 并入下一个投影的 int8 量化；最后两个见下两行 | M5 Ultra：前五个 -1.16 s（23.33 -> 22.18 s，同一会话，n=3）；七个全开再加 `--sdpa-serial-heads 0` 为 23.28 -> 18.49 s（同一会话，n=3）。M6：前五个 -0.61 s（93.34 -> 92.73 s，同一会话，n=3，不用缓存） | md5 相同 |
| `--audio-fast-activation`（预设，所有芯片） | 音频解码器的 127 个抗混叠 SnakeBeta 激活（2 倍上采样、激活、2 倍下采样）改用 Metal 内核，结果与原来的卷积逐位相同 | M5 Ultra：音频解码 1.27 -> 0.22 s（开启 profiler 的一次运行） | md5 相同 |
| `--stream-mux`（预设，所有芯片） | 音频解码完就启动 ffmpeg，每段视频解码完就送进去，同时解码下一段；mux 完成后文件才换成正式文件名 | M5 Ultra：视频解码 + mux 6.68 -> 5.67 s（开启 profiler 的一次运行）。两个开关合计：在 arm F 的参数上 -2.16 s（23.95 -> 21.79 s），在其他 exact 开关之上 -1.81 s（20.29 -> 18.49 s），各为同一会话，n=3。M6 尚未测量 | md5 相同 |
| `--sdpa-serial-heads 0`（仅 M5 Ultra 的预设） | 所有注意力头一次 SDPA 调用，而不是每个头一次 | M5 Ultra：再 -1.91 s（22.18 -> 20.26 s，同一会话，n=3）；峰值 10.1 -> 9.4 GB。M6：+5.45 s（92.73 -> 98.18 s），所以 M6 的预设不加 | md5 相同 |
| `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels`（M5 Ultra 的预设） | 视频解码器：在 GPU 上把帧转成 uint8、每次解码四个画面分块、量化 kernel 每行只读一次 | M5 Ultra，在以上各行的基础上：GPU 转换约 -0.04 s（18.54 -> 18.50 s），接近逐次波动；四个分块 -0.33 s（18.50 -> 18.16 s），同一会话，n=3；kernel -0.07 s（18.11 -> 18.04 s，另一会话，n=3）；峰值仍是 9.4 GB | md5 相同 |
| `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2 --video-vae-gpu-post`（M6 的预设） | 视频解码器：同样的 kernel 与 GPU 转换，再加上按投影指定的 int8 GEMM tile | M6，在以上所有芯片共用的各行之上：约 1%（84.57 -> 83.72 s，同一会话，n=3），大部分来自 GEMM tile（84.48 -> 83.91 s）；kernel 与 GPU 转换各自都接近逐次波动 | md5 相同 |

“md5 相同”指在同一个种子下，MP4 和 WAV 文件的 md5 与不开该开关时相同。

最后六行：profiler 关闭，先预热一次再轮换三轮（M5 Ultra [exact 开关](data/m5-ultra-exact-switches.json)、[音频与 mux](data/m5-ultra-audio-mux.json)和[视频解码器](data/m5-ultra-video-decoder.json)、M6 [exact 开关](data/m6-exact-switches.json)和[视频解码器](data/m6-video-decoder.json)）；各阶段耗时取自每组一次开启 profiler 的运行。M6 的 exact 开关场次没用 VAE 参数和 AdaLN 缓存，视频解码器场次用了，所以只能在同一场次内比较，不能跨场次比，也不能和上面的 91.5 s 比。

**视频解码器另有几个不改变输出的开关。** 默认关闭。在 M5 Ultra 上，预设会打开前三个（`--video-vae-batch-tiles 4`），
在 M6 上会打开 `--video-vae-batch-tiles` 以外的三个，在其他芯片上（包括 M6 Pro 和 M6 Max）都不加。视频帧逐字节相同。
耗时见上表最后两行。

- `--video-vae-gpu-post`：在 GPU 上把解码后的帧转成 uint8，只复制这些字节回来，是 float32 帧的四分之一。
  也可以配合 `--stream-mux`。
- `--video-vae-batch-tiles N`：一次解码最多 N 个画面分块，1 就是关闭。在 M5 Ultra 上，8 个比 4 个慢
  （18.52 对 18.04 s，同一会话，n=3）。
- `--video-vae-one-pass-kernels`（需要 `--video-vae-w8a8 fused`）：解码器的量化 kernel 每行只读一次，而不是两次；
  Q/K norm + rotary 的 kernel 每次搬 16 字节。运算与顺序都不变。
- `--video-vae-gemm-tile SPEC`（需要 `--video-vae-w8a8 fused`）：只给视频解码器用的 int8 GEMM tile，在那里优先于
  `--w8a8-tile`。`SPEC` 可以是单个 tile，例如 `128/64/4/2`；也可以按投影指定，例如
  `qkv:256/64/8/2,w2:128/64/4/4`；或用 `default` 采用内置表，用 `off` 关闭。不适用于某个投影的 tile 会跳过并打印消息。
  `scripts/vae_exact_probe.py` 会在你的 Mac 上检查每种 tile，并打印最快的设置。

**参考图、参考视频与续写片段。** 视频编码器有三项改动，前两项的输出逐比特相同：

- 始终启用：视频的最后一段只算保留下来的 latent 看得到的帧（参考视频的 `17n + 5` 帧、续写片段开头的 22 帧，最后一段都只需算
  17 帧中的 5 帧）。
- `--video-vae-encode-cache-mb N`（默认关闭）：编码器最多重复利用 N MB 已释放的内存，DiT 加载前会清空。
- `--video-vae-encode-matmul`（默认关闭，**不是**逐比特相同）：编码器的卷积改用 float16 矩阵乘法（步幅为 1 的用 Winograd F(4x4, 3x3)）。
  MLX 对跨时间和空间的卷积只有一个通用 kernel，用不到 M5 和 M6 的矩阵硬件。解码回来的帧和原本的编码器相差 51–54 dB；编码器
  自己加在结果上的噪声，换一个种子就差 40–45 dB。和原片比，两者相差 0.01 dB 以内（三段视频）。24 GB 的 Mac 搭配
  `--video-vae-encode-cache-mb 2200`；其他机器沿用较大的缓存。

| 480x864 的编码，各跑一次 | 之前 | 最后一段的改动 | 再加缓存 |
|---|---:|---:|---:|
| 124 帧（5 秒），M5 Ultra 256 GB | 99.0 s | 93.4 s | 16,384 时 53.6 s（峰值 5.4 -> 7.0 GB） |
| 22 帧，M5 Ultra 256 GB | 25.5 s | 18.5 s | 8,192 时 10.5 s |
| 22 帧，M6 24 GB | 84.6 s | 55.2 s | 4,096 时 54.0 s，不用开 |

| 同样的编码，加上 `--video-vae-encode-matmul` | 原本 | 矩阵乘法 |
|---|---:|---:|
| 22 帧，M6 24 GB，缓存 2,200 | 54.6 s（峰值 7.8 GB） | 10.5 s（峰值 5.9 GB） |
| 124 帧，M6 24 GB，缓存 2,200 | 这一轮没有测 | 53.1 s（峰值 6.4 GB） |
| 22 帧，M5 Ultra 256 GB，缓存 16,384 | 9.8 s（峰值 7.8 GB） | 1.8 s（峰值 5.9 GB） |
| 124 帧，M5 Ultra 256 GB，缓存 16,384 | 这一轮没有测 | 8.1 s（峰值 6.4 GB） |

**int8 解码器，不用较紧的分块。** 只开 `--video-vae-w8a8 fused`、不加 `--video-vae-decode-overlap 32 --video-vae-tight-tiles`，
分块就和原本的解码相同：比 preset 的解码慢，但更接近原本的结果。

| 480x864、39 帧、M6 24 GB | 解码 | 和原本的解码比 | 和原片比（原本的解码 = 0） |
|---|---:|---:|---:|
| 原本（bfloat16） | 23.2 s | | 0 |
| `--video-vae-w8a8 fused`，原本的分块 | 11.6 s | 53–55 dB | 0 到 -0.01 dB |
| preset 的解码（重叠 32、较紧的分块） | 5.6 s | 38.6–41 dB | -0.2 到 -0.65 dB |

1280x704 时从 45 s 降到 24.5 s，和原本的解码相差 55–56 dB。两张表的 int8 都开了 `--video-vae-fast-qk-norm
--video-vae-rope-cache`，三段视频、各跑一次。

两项一起用，一段 5 秒的续写片段（480x864、两张图加上一段的最后 22 帧、四次 DiT 前向、M6 24 GB）从 446 s 降到 362 s。

`--lora-fused-qkv` 现在也支持整个 q/k/v 投影共用一个 delta 的 adapter（`attn.qkv_proj`），例如 Turbo v4 和参考生成的 adapter；
之前遇到它们只会打印警告，没有作用。

全部合起来：加一段 5 秒参考视频的片子（480x864、5 秒、两次 DiT 前向、W8A8 权重、M5 Ultra 256 GB，各跑一次）从 281.9 s 降到
153.4 s，MP4 和 WAV 相同。两次都开了 `--low-memory --stream-blocks --w8a8-prefetch --adaln-disk-cache DIR --video-vae-no-block-eval --video-vae-gpu-post
--audio-fast-activation --stream-mux`；第二次再加上
`--text-encoder-fast-stream --video-vae-decoder-only --video-vae-param-cache DIR --video-vae-cache-mb 256
--video-vae-encode-cache-mb 8192 --lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual
--adaln-affine-metal --w8a8-fused-residual --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --w8a8-tile 128/64/4/2
--w8a8-fc2-split-k 4 --dit-cache-mb 6144 --dit-resident-gb 24 --memory-limit-gb 32 --sdpa-serial-heads 0`。
峰值从 13.6 GB 升到 35.7 GB，所以只适合内存远大于 36 GB 的 Mac。

**没有 LoRA 时的融合 DiT 内核。** 默认关闭，也不在 preset 里。没有加载 LoRA 时（例如基础模型跑 20 步），`--lora-fused-*`、
`--w8a8-fused-residual` 和 `--w8a8-fused-swiglu-quant` 都不起作用。`--base-fused-kernels LIST` 打开同样的合并、但不含 LoRA 项；输出比特不变。目前还没有公布计时。

| `LIST` 里的名称 | 合并成一次的运算 |
|---|---|
| `qkv` | q/k RMSNorm、RoPE，以及 q、k、v 的 SDPA 布局 |
| `swiglu` | 前馈层的 SwiGLU |
| `residual` | 两个带门控的残差 |
| `w8a8-residual` | 同样的残差，由 out / fc2 的 int8 GEMM 直接写出（需要 `--w8a8-weights`） |
| `w8a8-swiglu-quant` | SwiGLU 加上 fc2 的 int8 量化（需要 `w8a8-residual`） |

请用 `all`，它会打开所有适用于当前权重的内核；单独的名称是用来比较各个内核的。只开 `w8a8-residual` 时，内存峰值增加得最多。日志会写出每个内核执行了几次，以及有几次不符合条件。同时使用 `all` 和 `--w8a8-weights` 时，
`residual` 显示 0，`swiglu` 只计入文本 refiner，因为 DiT 块里的工作已由 `w8a8-*` 内核完成。
`scripts/base_fused_probe.py` 会在你的 Mac 上比对比特并给每个内核计时，不需要模型文件。

---

← 上一步：[测速与方法](bench-method.zh-CN.md) · 下一步：[质量](quality.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
