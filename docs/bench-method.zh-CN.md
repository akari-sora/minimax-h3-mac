[首页](../README.zh-CN.md) / [测速](../README.zh-CN.md#任务) / 测速与方法 · [English](bench-method.md) · [繁體中文](bench-method.zh-TW.md) · 简体中文

# 测速与方法

本页日期为台北时间（UTC+8）。

本页命令都在仓库根目录运行。

**Apple M5 Ultra · 256 GB** 使用同一段狐狸提示词，快速路径 **25.10 秒**，原版 Turbo-v4 为 148.88 秒（5.93 倍；v0.2.0，开着性能分析）。
[两台 Mac 的命令和逐次数据，以及 v0.3.0 不开性能分析的数据](fox-benchmark.md)（英文） · 缓存预热后各跑三次，取中位数。原版和快速路径生成的视频不同。

## 新增：24GB Apple M6 上快 4.8x（快速路径，需手动开启）

![狐狸，相同提示词和种子：原版 4 步与快速路径，同一会话](img/m6-fox-same-session.webp)

<sub>由 MiniMax H3 AI 生成。提示词和种子（43）相同，取自同一会话的对照（2026-12-21）：左边是原版 4 步命令，右边是快速路径。
两次运行在同一台机器上先后进行，并非同时运行；每个计时器以 40 倍速回放该次运行实测的耗时。带声音：
[原版 mp4](../examples/m6-24gb-fox-fast/fox-864x480-stock.mp4)、[快速路径 mp4](../examples/m6-24gb-fox-fast/fox-864x480-fast.mp4)。</sub>

在一台 Apple M6、24GB 内存的 Mac mini 上，生成一段 864x480、5 秒、带立体声音频的视频：狐狸提示词用时 **91.5 s，
而不是 441.3 s：4.82x**。这是同一会话的对照（2026-12-21）：原版命令与快速路径交替运行，各 3 次，用
`/usr/bin/time`（real）计时引擎命令，两边都像生产工具一样开着剖析器，每组重复运行的输出都相同（md5）。这里的快速
路径用的是完整快速设置：[两步预设](optimizations.zh-CN.md#预设)加上 `--dit-cache-mb 6144`、`--video-vae-w8a8 fused` 和
`--w8a8-tile 128/64/4/2`，引擎已包含预取重叠的修复（不加 tile 为 94.3 s，4.68x）。[agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)（h3-colab-skill 的 mac-mlx 分支，负责挑选参数并在这个引擎上运行任务）之后另外加上 `--w8a8-fc2-split-k 2`：输出相同，耗时变化在每次运行的
波动范围内。它的 6 GB 缓冲缓存让峰值内存升到约 10 GB（不用它为 6.1 GB；原版命令 7.9-8.5 GB）。

第一次结论（2026-12-20）尚未加入上述三个参数和预取重叠修复：狐狸提示词 113.2 s 对 443.1 s（3.91x），语音提示词 113.0 s 对 443.9 s
（3.93x），各 3 次交替运行；当时冷启动的第一次运行约 118 秒，不开剖析的检查为 3.75x。

![耗时：原版、早期快速路径与快速路径](img/perf-walltime.svg)

## 同一会话的对照（2026-12-21）

原版命令与完整快速设置的快速路径在同一会话中交替运行，各 3 次：狐狸提示词、种子 43、864x480、5 秒，用
`/usr/bin/time`（real）计时引擎命令，两边都像生产工具一样开着剖析器。每组的重复运行，mp4 和 WAV 都相同（md5）。

| 组别 | 各次 | 中位数 | 相对原版 |
|---|---|---:|---:|
| 原版命令：Turbo-v4 LoRA、4 NFE（输出与第一次结论的对照相同） | 441.29, 441.37, 440.22 s | 441.3 s | 1.00x |
| 快速路径，默认 GEMM tile：[预设](optimizations.zh-CN.md#预设) + `--dit-cache-mb 6144` + `--video-vae-w8a8 fused` | 94.13, 95.06, 94.34 s | 94.3 s | 4.68x |
| 快速路径，完整快速设置：再加 `--w8a8-tile 128/64/4/2` | 91.38, 91.46, 91.65 s | **91.5 s** | **4.82x** |

加上的参数都在开关表里：`--dit-cache-mb 6144`（md5 相同，峰值约 9.8 GB，而不是 6.1 GB）、融合的 int8 视频解码器
（相对 bf16 的 PSNR 51.9 dB）和 GEMM tile（md5 相同；两组快速路径的 mp4 和 WAV 都相同）。`--w8a8-prefetch` 的预取重叠修复随图片路径一起加入，在这一轮之前
已让这个命令从 102.2 s 降到 95.8 s（3 次和 4 次的中位数，输出相同）。这一轮之后 skill 另外加上
`--w8a8-fc2-split-k 2`：mp4 和 WAV 相同（md5），耗时变化在每次运行的波动范围内，所以不另外声明，上面的数字不变。

![耗时：原版、早期快速路径与快速路径](img/perf-walltime.svg)

![狐狸：原版与快速路径，先后运行](img/m6-fox-stock-vs-fast.webp)

<sub>由 MiniMax H3 AI 生成。两次运行在同一台机器上先后进行，并非同时运行。每个计时器以 40 倍速回放该次运行实测的耗时（第一次结论的那两次运行）。
只展示狐狸提示词。</sub>

### 其他 Mac 移植

另外两个项目也公开了同样画面大小在 Apple Silicon 上的时间，两者都值得一看：它们提供 ComfyUI 工作流、更大内存的
档位，以及本 fork 没有的质量模式。每一行都是该项目自己公开的数字，取自其 README（2026-12-21）；我们没有重新运行。

| 项目 | 数字出处 | 芯片与内存 | 片段 | 采样 | 耗时 |
|---|---|---|---|---|---|
| [MacOS-H3-Speedrun](https://github.com/EvolvingLMMs-Lab/MacOS-H3-Speedrun)（EvolvingLMMs-Lab；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 测试机（512 GB）；其 README 注明 24 GB 工作流尚未在实体 24 GB Mac 上验证 | 864x480，约 5 秒 | Turbo4，4 步 | 239.27 秒（24 GB 工作流）、216.60 秒（32 GB，常驻）、208.98 秒（48/64 GB，BF16-pruned） |
| [ComfyUI-MiniMax-H3-MLX-SolAttn](https://github.com/yshenaw/ComfyUI-MiniMax-H3-MLX-SolAttn)（yshenaw；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 测试机；其 README 注明 24 GB 预设尚未在实体 24 GB Mac 上运行过 | 864x480，124 帧 | Turbo4，4 步 | 239.27 秒（24 GB 预设；与上一行是同一个数字） |
| 本 fork | 本仓库 | Apple M6 Mac mini，24 GB | 864x480，124 帧（5.17 秒） | pDMD 2 步（第一步在 448x256 草稿上）＋1 次只算声音 | 91.5 秒（快速路径）；同一会话中原版 4 步 Turbo 命令 441.3 秒 |

芯片和步数都不同，不能直接当作速度倍数比较。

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
104.2 s 降到 79.8 s，md5 相同（见 [docs/p-image.md](p-image.md)（英文））。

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

---

← 上一步：[第一个视频](first-video.zh-CN.md) · 下一步：[优化](optimizations.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
