# 在 Mac 上运行 MiniMax-H3：24GB MacBook 跑满精度，24GB Apple M6 跑两步快速路径

[English](README.md) | [繁體中文](README.zh-TW.md) | 简体中文

<p align="center">
  <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="秋天森林里的银白色狐狸，24 GB Apple M6 以快速路径生成"></a>
</p>

<p align="center"><sub>由 MiniMax H3 AI 生成 · 点击播放带声音的 mp4 · 864x480、5.17 秒、立体声 ·
24 GB Apple M6 Mac mini 上 <b>91.5 秒</b> · 同一会话中原版 4 步命令为 441.3 秒，<b>4.82x</b></sub></p>

**Apple M5 Ultra · 256 GB** 使用同一段狐狸提示词，快速路径 **25.10 秒**，原版 Turbo-v4 为 148.88 秒（5.93 倍）。
[两台 Mac 的命令和逐次数据](docs/fox-benchmark.md) · 缓存预热后各跑三次，取中位数。原版和快速路径生成的视频不同。

> 本仓库是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork。
> 上游项目主要由 [Argus](https://github.com/lbx154/Argus) Agent 完成，通过 MLX 权重流式加载在 Apple Silicon 上运行
> MiniMax-H3。这个 fork（`mac-m6` 分支）在 24GB 的 Apple M6 Mac mini 上运行文本、关键帧和参考模式（参考模式请看下面的
> Ref2VA 说明），并加入需手动开启的两步快速路径、配音、对口型和 P-Image-OSS 图片。下方的
> [满精度路径](#满精度路径上游指南)是上游指南，并保持更新。

**基于以下成果：** MiniMax 的 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) ·
[Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) 的 MLX 权重流式运行时 ·
[PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) 较早的 MLX 移植 ·
[water1234](https://huggingface.co/water1234) 的校准 INT8 DiT 与 MLX Turbo-v4 LoRA ·
[larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) 最初发布的 Turbo LoRA ·
[pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) 的 pDMD 2-NFE LoRA ·
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) 的 Ref2V Turbo v0.1 LoRA ·
[LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 的 768p Turbo 与 Ref2V Turbo v1.0 768p LoRA ·
Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)。许可与细节见 [NOTICE](NOTICE)。

## 快速上手：快速路径

在 24GB 内存的 Apple Silicon Mac 上生成上面那段狐狸视频。需要 Python 3.12，以及用来安装 ffmpeg 的
[Homebrew](https://brew.sh)。权重受 [MiniMax-H3 许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)约束，
下载前请先阅读。`hf auth login` 可以省略，登录后就不受匿名下载的速率限制。三个下载合计约 117 GB，其中 67 GB 是用来构建
4-bit 版本的 BF16 文本编码器；你自己构建的两个权重另外占空间。

**安装**

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

**权重**：从官方来源下载固定版本（本仓库不镜像任何权重），再在你的 Mac 上构建一次 4-bit 文本编码器和 W8A8 DiT 权重：

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "FL2VA/*" --exclude "FL2VA/transformer/*" --local-dir models/MiniMax-H3
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora
python scripts/quantize_text_encoder.py --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit --bits 4 --group-size 64 --num-layers 50
python scripts/convert_int8_w8a8.py --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --out models/H3-W8A8-hadamard
```

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、立体声）：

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

<details>
<summary>91.5 秒需要哪些参数、第一次运行、内存、ffmpeg</summary>

- 上面每个参数都在实测 91.5 秒的那几次运行里，只有 `--w8a8-fc2-split-k 2` 是之后才加的（mp4 和 WAV 相同，耗时变化在每次
  运行的波动范围内）。那几次运行另外加了 `--forward-profile-json FILE`：对照的两边都开着剖析器。少一个参数，就不再是实测的那条命令。
- 这条命令就是[预设](docs/performance.zh-CN.md#预设)（那里按层分组列出参数），再加上 `--dit-cache-mb 6144`、用
  `--video-vae-w8a8 fused` 代替 `all`、`--w8a8-tile 128/64/4/2` 和 `--w8a8-fc2-split-k 2`。每个开关做什么、省多少：
  [各个开关](docs/performance.zh-CN.md#各个开关)。
- 第一次运行会在 `cache/` 建立 AdaLN 和 VAE 参数缓存，多花约 5 秒。缓存的键取决于预设，不取决于提示词，所以之后的运行都是热的。
- 峰值内存约 10 GB，大部分是 `--dit-cache-mb 6144` 的 6 GB 缓冲缓存。不加这个参数是 6.1 GB，约慢 4 秒（一次运行）。
- ffmpeg 从 `PATH` 查找；要用别的，加 `--ffmpeg /path/to/ffmpeg` 或设置 `MINIMAX_H3_FFMPEG`。
- 时间是在 864x480、5 秒下测的。要生成自己的视频，换掉提示词和种子。

</details>

> **Ref2VA 视频的主体可能横向漂移。** 在同一张图片、提示词和种子的 480×864 测试中，Comfy-Org v0.1 的水平位移为
> −182 px，LightX2V v1.0 768p 为 −0.2 px（各一段视频）。参考素材、视频续写和录音对口型共用这条路径。
> 如要尝试 v1.0，可按[转换说明](docs/audio-jobs.md#ref2va-the-v10-768p-adapter)手动设置 `--turbo-lora`。
> 目前公开的 skill 仍用 v0.1，纯配音也沿用 v0.1。

## 新增：24GB Apple M6 上快 4.8x（快速路径，需手动开启）

![狐狸，相同提示词和种子：原版 4 步与快速路径，同一会话](docs/img/m6-fox-same-session.webp)

<sub>由 MiniMax H3 AI 生成。提示词和种子（43）相同，取自同一会话的对照（2026-12-21）：左边是原版 4 步命令，右边是快速路径。
两次运行在同一台机器上先后进行，并非同时运行；每个计时器以 40 倍速回放该次运行实测的耗时。带声音：
[原版 mp4](examples/m6-24gb-fox-fast/fox-864x480-stock.mp4)、[快速路径 mp4](examples/m6-24gb-fox-fast/fox-864x480-fast.mp4)。</sub>

在一台 Apple M6、24GB 内存的 Mac mini 上，生成一段 864x480、5 秒、带立体声音频的视频：狐狸提示词用时 **91.5 s，
而不是 441.3 s：4.82x**。这是同一会话的对照（2026-12-21）：原版命令与快速路径交替运行，各 3 次，用
`/usr/bin/time`（real）计时引擎命令，两边都像生产工具一样开着剖析器，每组重复运行的输出都相同（md5）。这里的快速
路径是 skill 实际运行的命令：下面的两步预设加上 `--dit-cache-mb 6144`、`--video-vae-w8a8 fused` 和
`--w8a8-tile 128/64/4/2`，引擎已包含预取重叠的修复（不加 tile 为 94.3 s，4.68x）。skill 之后另外加上 `--w8a8-fc2-split-k 2`：输出相同，耗时变化在每次运行的
波动范围内。它的 6 GB 缓冲缓存让峰值内存升到约 10 GB（不用它为 6.1 GB；原版命令 7.9-8.5 GB）。

第一次结论（2026-12-20）尚未加入上述三个参数和预取重叠修复：狐狸提示词 113.2 s 对 443.1 s（3.91x），语音提示词 113.0 s 对 443.9 s
（3.93x），各 3 次交替运行；当时冷启动的第一次运行约 118 秒，不开剖析的检查为 3.75x。

**测试机器：** 24GB 的 Apple M6 Mac mini（快速路径、各模式和新任务）与 256GB 的 Apple M5 Ultra（快速路径、配音、对口型和图片）。
上游的满精度和 INT8 路线是在 24GB 的 M4 Pro MacBook Pro 上测的。快速路径还没在 M1–M4 芯片上测过；
如果你跑了，请[提交你的耗时](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

![耗时：原版、早期快速路径与快速路径](docs/img/perf-walltime.svg)

### 4.82x 从哪里来

在 24GB M6 上同一会话的对照中，原版命令 441.3 秒，快速路径用默认 GEMM tile 为 94.3 秒，加上 `--w8a8-tile 128/64/4/2` 为 91.5 秒
（各 3 次，交替运行）。下面每一项都是命令行开关，默认关闭。按它们对输出的影响，分成三组：

| 组别 | 开关 | 输出 | 测量 |
|---|---|---|---|
| **逐位一致的工程优化** | 更快的文本编码器流式加载、AdaLN 磁盘缓存、五个感知 LoRA 的融合 Metal 内核、W8A8 路径的调度（下一个 block 预取、所有投影共用一个 int8 GEMM tile；W8A8 权重本身在下一行）、只加载 VAE 解码器并配合参数缓存、DiT 缓冲缓存 | 开与不开，mp4 和 WAV 都相同（md5），同一种子 | GEMM tile 在同一会话：94.3 → 91.5 秒（各 3 次）；其余是两步路径上各跑一次的 A/B（[开关表](docs/performance.zh-CN.md#各个开关)） |
| **近似，对照同一个模型评判** | W8A8 DiT 权重（int8 权重与激活，经 Hadamard 旋转）、int8 视频 VAE 解码器、更紧的 VAE 解码 tile | 输出会变，但在[设定的阈值](docs/performance.zh-CN.md#质量如何评判)内：W8A8 DiT 对反量化 DiT，狐狸的锐度 1.00x、运动 1.01x；融合 int8 解码器对 bf16 的原始帧 PSNR 为 51.9 dB；VAE 解码 tile 没有单独的数字 | int8 解码器是各跑一次的 A/B（[开关表](docs/performance.zh-CN.md#各个开关)）；W8A8 DiT 和 VAE 解码 tile 没有单独计时 |
| **需手动开启的采样改动** | 用 pDMD 2-NFE LoRA 代替 4 步 Turbo-v4 LoRA，两次前向的第一次在 448x256 草稿画布上，再加一步仅音频的去噪（`--audio-extra-steps 1 --audio-extra-context none`） | 同一种子下是另一段视频（见上图），用模型分数（每个种子各一次）和肉眼评判：语音 DNSMOS OVRL 在种子 44 为 2.84（原版 2.85），种子 43 为 3.10（原版 2.62），不加音频步时为 2.36 / 2.33；SyncNet 偏移不变（-1 帧），口型同步没有变差 | 音频步：+5.0 秒（一次）；两步采样没有和其他组分开计时 |

4.82x 在这三组之间怎么分（例如原版 4 步命令加上逐位一致的开关，对照原版命令）还没测，所以这里不给比例。

![音频质量：DNSMOS SIG 与 OVRL](docs/img/perf-audio.svg)

完整的预设命令、权重（只给官方链接）、逐个开关的 A/B、阶段耗时拆分、质量评判方法和局限，见
**[docs/performance.zh-CN.md](docs/performance.zh-CN.md)**。全部结果都在一台设备上测得，计时只用一个种子；
原版路径保持不变。

### 其他 Mac 移植

另外两个项目也公开了同样画面大小在 Apple Silicon 上的时间，两者都值得一看：它们提供 ComfyUI 工作流、更大内存的
档位，以及本 fork 没有的质量模式。每一行都是该项目自己公开的数字，取自其 README（2026-12-21）；我们没有重新运行。

| 项目 | 数字出处 | 芯片与内存 | 片段 | 采样 | 耗时 |
|---|---|---|---|---|---|
| [MacOS-H3-Speedrun](https://github.com/EvolvingLMMs-Lab/MacOS-H3-Speedrun)（EvolvingLMMs-Lab；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 测试机（512 GB）；其 README 注明 24 GB 工作流尚未在实体 24 GB Mac 上验证 | 864x480，约 5 秒 | Turbo4，4 步 | 239.27 秒（24 GB 工作流）、216.60 秒（32 GB，常驻）、208.98 秒（48/64 GB，BF16-pruned） |
| [ComfyUI-MiniMax-H3-MLX-SolAttn](https://github.com/yshenaw/ComfyUI-MiniMax-H3-MLX-SolAttn)（yshenaw；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 测试机；其 README 注明 24 GB 预设尚未在实体 24 GB Mac 上运行过 | 864x480，124 帧 | Turbo4，4 步 | 239.27 秒（24 GB 预设；与上一行是同一个数字） |
| 本 fork | 本仓库 | Apple M6 Mac mini，24 GB | 864x480，124 帧（5.17 秒） | pDMD 2 步（第一步在 448x256 草稿上）＋1 次只算声音 | 91.5 秒（快速路径）；同一会话中原版 4 步 Turbo 命令 441.3 秒 |

芯片和步数都不同，不能直接当作速度倍数比较。

## 新增：配音、对口型和图片（需手动开启）

原样命令行无法表达的三类任务。每个开关默认关闭，不用这些开关的命令运行的仍是原来的代码（原版视频的 md5 不变）。时间是
引擎进程的墙钟时间，缓存已预热，除注明外为 3 次运行的中位数；任务调度器在此之上还会加上自己的进程启动与检查时间。

![两台 Mac 上的配音、录音驱动的视频与图片](docs/img/perf-jobs.svg)

### 配音

`--audio-only` 只生成 Ref2VA 视频的声音，画面为 32x32，输出 WAV。单独使用 `--ref-audio` 时，可用最多三段参考录音的
音色。使用 4-bit 的 Ref2VA DiT（由 `scripts/build_stream_quant.py` 逐个分片构建）并让其 block 常驻内存
（`--dit-resident-gb`），一句 5.1 秒的台词在 **24 GB 的 M6 上需 15.45 秒**（原样命令 64.3-64.7 秒；峰值约 12.7 GB），
**在 M5 Ultra 上需 6.1 秒**（原样命令 32.4 秒）。在四种音色上，4-bit DiT 的得分与 BF16 相当（字错误率 0，DNSMOS SIG
均值 3.26 对 3.27），但音色略有变化（与同一种子下 BF16 台词的说话人相似度为 0.91，一句台词）。`scripts/generate_worker.py`
在一个进程里运行多句台词：五句一批在 M5 Ultra 上少用 14 % 的时间，每个 WAV 都与单独运行的结果完全相同。

### 对口型（录音驱动的视频）

`--drive-audio FILE` 把一段录音（说话或唱歌）锁定在视频自己的音频行里：这些行在每次前向时都是干净的、从不参与去噪
步进，mp4 的声音就是这段录音本身（相关系数 0.99998）。画面则随录音生成。用 v0.1 Ref2V Turbo 适配器测量（见最上面的 Ref2VA 说明）：
7 段可评分的锁定视频 SyncNet 偏移都是 0；在全部五组纯文本对照中，它的得分都高于“未锁定的对照画面再混入录音”的结果（置信度 5.81-5.98 对 4.74-5.48）。一段 5 秒
480x864 的视频，用 W8A8 的 Ref2VA DiT **在 M6 上需 276.8 秒**（BF16 为 404.9 秒；各一次），**在 M5 Ultra 上需 53.7-56.7 秒**
（BF16 常驻为 62.8 秒）。W8A8 DiT 在同一种子下给出另一段视频，得分相近（SyncNet：M5 Ultra 上四段视频 4.89 对 5.10，
M6 上 6.33 对 6.05；清晰度相当）。

### 用 P-Image-OSS 生成图片

`python -m minimax_h3_mlx.image_cli` 在本引擎上运行 Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)
（基于 MiniMax-H3 的图片模型）：文生图，以及用 1 到 8 张输入图片做编辑。1024x1024 的图片 **在 M6 上需 27.4 秒**，
**在 M5 Ultra 上需 6.1 秒**；2048x2048 分别需 **79.8 秒** 和 **17.4 秒**（合并后的 W8A8 权重目录）。在同一台
M5 Ultra 上，PyTorch（MPS，BF16）上的 diffusers 生成一张 1K 图片需 5.6-5.9 秒（另加 17.7 秒加载），一张 2K 图片
需 22.3 秒。`--batch` 在一个进程里运行多张图片（批中一张 1K 图片：3.7 秒），每个 PNG 都与单独运行的结果逐字节相同。

![P-Image-OSS：文生图与改图](docs/img/p-image-samples.jpg)

<sub>由 P-Image-OSS 在本引擎上 AI 生成：雪地里的狐狸（文生图）、同一只狐狸围上红围巾（改图）、戴上第 4 张的帽子（两张图的改图），以及那顶帽子（文生图）。</sub>

权重（只附官方链接；本仓库不镜像任何权重）：

| 任务 | 权重 | 许可证 |
|---|---|---|
| 配音、对口型 | MiniMax-H3 Ref2VA transformer（[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)）与一个用 `scripts/convert_comfy_lora_to_mlx.py` 转换的 Ref2V Turbo 4-step LoRA：视频用 LightX2V 的 v1.0 768p（[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)），配音用 Comfy-Org 的 v0.1（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)）；自己用 `scripts/build_stream_quant.py` 构建的 4-bit 权重目录（约 25 GB），或用 `scripts/convert_int8_w8a8.py` 构建的 W8A8 权重目录（约 18 GB） | MiniMax H3 Community License |
| 图片 | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) 及其 LoRA（[PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy)），版本固定在 `minimax_h3_mlx/p_image_assets.json` 中，用 `scripts/fetch_p_image.py` 下载（约 15 GB）；可选：用 `scripts/build_p_image_w8a8.py` 构建合并后的 W8A8 权重目录 | MiniMax H3 Community License；文本编码器中 Qwen3-VL-4B 的部分为 Apache-2.0 |

开关、做法、质量检查与全部测量：[docs/audio-jobs.md](docs/audio-jobs.md)、[docs/p-image.md](docs/p-image.md)（英文），
以及性能页 [docs/performance.zh-CN.md](docs/performance.zh-CN.md)。

## 24GB Apple M6 Mac mini 上运行文本、关键帧和参考模式（`mac-m6` 分支）

| 文生视频 + 音频 | 首帧 → 视频 + 音频（I2VA） | 首尾帧 → 视频 + 音频（FL2VA） |
|:---:|:---:|:---:|
| ![文生视频](docs/img/m6-24gb-fox-t2va.webp) | ![I2VA](docs/img/m6-24gb-fox-i2va.webp) | ![FL2VA](docs/img/m6-24gb-fox-fl2va.webp) |
| 8 NFE，650 秒，峰值 13.2GB | 4 NFE，392 秒，峰值 12.9GB | 4 NFE，415 秒，峰值 12.9GB |

768×448、24 FPS、5.17 秒立体声，INT8 DiT + 原生 MLX Turbo，设备是 Apple M6、24GB 内存的 Mac mini
（预览为裁切后的无声循环；[带声音的 MP4、提示词与命令](examples/m6-24gb-fox/)为原尺寸）。
两段关键帧视频用的首帧和尾帧，就是文生视频那段的第一帧和最后一帧：

![关键帧与生成帧](docs/img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>从左到右：作为首帧给入的关键帧、生成的第 0 帧（PSNR 30.0 dB）、生成的第 123 帧（PSNR 31.3 dB）、作为尾帧给入的关键帧。</sub>

上游本来就有关键帧模式（I2VA / FL2VA），也能加载 Ref2VA 权重。这个分支修复关键帧路径，让它能在 24GB 内存里跑
（原本跑不了），并新增 Ref2VA 的参考图、参考声音、参考视频与视频续写的请求路径（见最上面的 Ref2VA 说明）。在 M6 上，同一个
INT8 配方要 650 秒，下面的 M4 Pro 要 1,378 秒（2.1 倍）：

![M6 上各模式的耗时与峰值内存](docs/img/m6-24gb-modes.svg)

实测数据、参数与每项修复：[docs/apple-m6-24gb.md](docs/apple-m6-24gb.md)（英文）。

## 常见问题

**快只是因为步数少吗？** 不只。一部分来自需手动开启的两步采样；一部分来自工程优化，输出逐位一致（md5 相同），或在测过的
阈值内改变。见 [4.82x 从哪里来](#482x-从哪里来)；4.82x 在它们之间怎么分还没测。两步采样的视频用 DNSMOS（语音质量）、
SyncNet（口型同步）、Whisper 语音识别（说出的字）检查，并用肉眼对照同一种子的原版视频，就像上面的并排对比。

**为什么用 dense attention，不用 SolAttn？** 上表的两个 ComfyUI 移植用的是 SolAttn。这个 fork 目前为止保留精确的 dense
attention，这样每个工程开关都能用 md5 对照不开它的输出。这里的实测均用 dense attention，未计入 int8 或 sparse attention 的实验结果。

**M1-M4 能跑吗？** MLX 在所有 Apple Silicon Mac 上都能运行，所以快速路径在 24GB 以上的 M1-M4 Mac 上应该可以，但我们还没在
这些机器上测过（上游的满精度和 INT8 路线是在 24GB 的 M4 Pro 上测的）。如果你试了，请[提交你的耗时](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

**这是怎么开发和验证的？** 用 AI 编程代理开发，就像上游主要由 Argus Agent 完成。检查方法是固定的：4.82x（24GB M6）来自同一会话的
对照（原版命令与快速路径交替运行，各 3 次）；每个称为逐位一致的开关都要过 md5 关卡（开与不开，mp4 和 WAV 相同）；
音频和口型同步用 DNSMOS、SyncNet 和 Whisper 评分；每次推送前，由另一个没有写这次改动的验证代理（verifier agent）检查差异和
其中的说法。只跑一次的数字（例如逐个开关的 A/B）都会注明。

# 满精度路径（上游指南）

这份 README 接下来是上游指南，并保持更新：在 24GB 的 M4 Pro MacBook Pro 上用原始 BF16 DiT 和文本编码器（一段 1344x768
的视频约 48 分钟），然后是校准 INT8 路线。快速路径请看[快速上手](#快速上手快速路径)。

> **不用云端 GPU，不用 80GB 显存。** 这个项目让一台 **24GB 内存的 Apple M4 Pro MacBook Pro**，通过 MLX 流式加载，直接运行 MiniMax-H3 原始 BF16 DiT、原始 BF16 Text Encoder，并生成带立体声音频的 1344×768 视频。

## 已经真实跑通

我们在以下设备上完成了端到端实测：

- **设备**：MacBook Pro（Mac16,8）
- **芯片**：Apple M4 Pro，14 核 CPU
- **统一内存**：24GB
- **DiT**：MiniMax-H3 上游原始 BF16，约 62GiB
- **Text Encoder**：上游原始 BF16 全精度权重
- **Turbo**：LightX2V MiniMax-H3-Turbo v1.0 4-step 768p，BF16
- **输出**：1344×768、124 帧、24 FPS、5.17 秒立体声音频
- **总耗时**：**47 分 58.7 秒**
- **实测峰值内存 footprint**：约 **15.8GB**

### 实际生成效果

**提示词：**

```text
A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement
```

- **[点击观看或下载 1344×768 生成视频](examples/bf16-turbo-768p/output-bf16-turbo-1344x768-5s.mp4)**
- [提示词文件](examples/bf16-turbo-768p/prompt.txt)
- 视频 SHA256：`b52a18e32f58fdfa387798e7cc1425bcb14f795797ec7168323b479e7bd49c85`

MP4 内已经包含 H.264 视频和 AAC 立体声音频，不需要额外下载 WAV。

---

## 这里的「满血」是什么意思？

本项目支持两条运行路线：

### 1. 原始 BF16 满精度路线

这是本 README 重点展示的路线：

- DiT 使用 MiniMax 官方发布的**原始 BF16 权重**；
- Text Encoder 使用上游**原始 BF16 权重**；
- Turbo LoRA 保持 BF16，不合并、不重新量化；
- VAE 使用上游原始权重；
- Attention 使用精确 dense attention，没有稀疏近似；
- 不跳过 DiT Block，不做低比特重建，不改变计算顺序。

MiniMax-H3 的条件特征读取 `hidden_states[50]`，因此 Text Encoder 会严格执行模型实际需要的前 50 层，并返回 final norm 之前的状态。后 14 层本来就不属于 H3 的条件计算路径，继续执行反而会改变模型输入语义。

### 2. 校准 INT8 路线

如果更在意磁盘占用和线性层速度，可以使用 Argus 校准 INT8 DiT：

- Text Encoder 默认仍可使用原始 BF16；
- DiT 切换为校准 INT8；
- Turbo 保持 BF16；
- 同样支持低内存流式运行。

---

## 24GB Mac 为什么能装下 62GiB BF16 模型？

关键不是把整个模型塞进内存，而是**只让当前正在计算的权重驻留**。

### Text Encoder 流式加载

1. 临时加载 BF16 Embedding，生成初始 hidden states；
2. 立即释放 Embedding；
3. 使用一个可复用 Decoder Layer 槽位；
4. 逐层加载并执行 H3 需要的 50 层；
5. 每层先 `mx.eval()` 完成计算，再释放权重；
6. 得到文本条件后，释放整个 Text Encoder，再进入 DiT 阶段。

### DiT 流式加载

原始 BF16 DiT 的 50 个主 Block 每个约 1.29GB。默认每次驻留两个：

```text
1.72GB 静态 DiT 权重
+ 2 × 1.29GB 当前 BF16 Block
+ 当前激活、Attention workspace 和 Metal 缓冲区
```

Block 仍然严格顺序执行。当前组计算并物化完成后，立即释放，再加载下一组。模型总大小主要影响磁盘占用和读取量，不再直接决定峰值统一内存。

---

# 完整部署教程：BF16 DiT + BF16 Encoder + 768p Turbo

## 1. 安装环境

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
```

`requirements.txt` 与 `pyproject.toml` 一致：MLX、mlx-vlm、numpy、Pillow、safetensors、huggingface_hub、transformers，
以及 opencc-python-reimplemented 0.1.7（Apache-2.0，把繁体中文台词转成简体）。

安装并登录 Hugging Face CLI：

```bash
pip install -U huggingface_hub
hf auth login
```

运行前需要阅读并接受 [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)。

## 2. 下载官方基础资产与 BF16 Text Encoder

```bash
mkdir -p models

hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/*" \
  --exclude "FL2VA/transformer/*" \
  --local-dir models/MiniMax-H3
```

这里会下载 tokenizer、processor、原始 BF16 Text Encoder、Video VAE 和 Audio VAE。

## 3. 下载官方原始 BF16 DiT

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/transformer/**" \
  --local-dir models/MiniMax-H3
```

BF16 Transformer 大约占用 62GiB 磁盘空间，但运行时不需要整体常驻内存。

## 4. 下载 LightX2V 768p BF16 Turbo

```bash
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --revision e6346777701aa2b64d42ed058cdd71ae00e7cd52 \
  --local-dir models/Minimax-h3-Turbo-v1.0-4step-768p-bf16
```

固定文件信息：

- 大小：`1,383,677,808` bytes
- SHA256：`1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c`
- Rank：128
- Alpha：128（程序会自动从 safetensors metadata 读取）
- 推荐 NFE：4
- Video sigma shift：6
- Audio sigma shift：3

## 5. 先做最小冒烟测试

第一次运行建议先确认模型路径、内存和 MP4 封装全部正常：

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A red panda waves from a tiny stage" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 64x64 \
  --duration 1 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --output out/bf16-smoke.mp4
```

## 6. 正式生成 1344×768、5 秒视频

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 1344x768 \
  --duration 5 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --forward-profile-json profiles/bf16-turbo-1344x768-5s.json \
  --output out/bf16-turbo-1344x768-5s.mp4
```

### 参数重点

- `--steps 5`：5 个 sigma grid points，对应 **4 次 DiT forward / 4 NFE**；
- `--sigma-shift-video 6 --sigma-shift-audio 3`：LightX2V 768p Turbo 的发布配置；
- `--stream-block-group-size 2`：每次驻留两个 BF16 DiT Block，约 2.58GB；
- `--no-block-cache`：关闭近似残差缓存，保留完整计算；
- `--memory-limit-gb 24`：针对本次 24GB M4 Pro 实测配置；
- 不需要手动传 `--turbo-lora-alpha 128`，程序会读取文件 metadata；显式传入也等价。

## 7. 后台运行与查看进度

后台运行：

```bash
nohup caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "你的提示词" \
  ...其余参数... \
  > generate.log 2>&1 &

echo $! > generate.pid
```

查看日志：

```bash
tail -f generate.log
```

典型进度：

```text
text encoder: full-precision weights, streaming 50 layers
loaded 34 static tensors (1.72 GB, BF16/full-precision)
main blocks stream lazily in groups of 2
step 1/4 ...
step 2/4 ...
step 3/4 ...
step 4/4 ...
wrote ...mp4
```

验证生成文件：

```bash
ffmpeg -v error -i out/bf16-turbo-1344x768-5s.mp4 -f null -
```

没有输出错误即表示视频和音频可以完整解码。

---

# 24GB M4 Pro 实测性能

本次实测生成 1344×768、124 帧、24 FPS、5.17 秒立体声音频：

| 阶段 | 实测耗时 |
|---|---:|
| BF16 Text Encoder | 30.5 秒 |
| DiT Step 1 | 610.7 秒 |
| DiT Step 2 | 599.9 秒 |
| DiT Step 3 | 593.0 秒 |
| DiT Step 4 | 600.9 秒 |
| 四次 DiT 合计 | 2,404.5 秒（40 分 4.5 秒） |
| Video VAE 解码 | 427.4 秒（7 分 7.4 秒） |
| Audio VAE 解码 | 1.8 秒 |
| MP4 封装 | 2.1 秒 |
| **端到端总耗时** | **2,878.7 秒（47 分 58.7 秒）** |

其他数据：

- 平均每次 DiT forward：**601.1 秒**；
- 峰值内存 footprint：约 **15.8GB**；
- 最大 RSS：约 **6.9GB**，Metal/IOSurface 使用不同的系统记账口径；
- Attention：约占非重叠 profiling 时间的 **50.1%**；
- 线性投影：约占 **29.6%**；
- 模型加载：仅约占 **0.6%**；
- 输出 MP4：1344×768 H.264 + 32kHz stereo AAC，已通过完整解码验证。

这说明 768p 下的主要瓶颈是 dense attention 和 BF16 线性计算，而不是磁盘加载。增大 Block group size 只能减少少量切换开销，不会让多个 Transformer Block 并行执行。

实际耗时会随提示词长度、芯片型号、温度、SSD 和后台负载变化。

---

# 更省空间、更快：Argus 校准 INT8 + 原生 MLX Turbo

除了上面的原始 BF16 路线，本仓库还完整支持并实测了以下组合：

- **DiT**：[`water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8`](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8)；
- **Turbo**：[`water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX`](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX)；
- **Text Encoder**：截断到 H3 实际使用的前 50 层，并以 MLX 4-bit 逐层流式加载；
- **VAE、tokenizer 与 processor**：来自 MiniMax-H3 官方 FL2VA 资产。

这里的 Turbo 是我们已经转换、校验并发布的 **BF16 原生 MLX 流式目录**，不是运行时临时转换，也不会合并或重新量化进 INT8 DiT。它保留原始 Larry v4-step600 EMA 适配器的全部 518 个 BF16 tensor 和 259 对 LoRA，记录 `alpha=rank`，并拆分为 53 个按组件加载的 shard。

## 1. 下载 Argus INT8 DiT 与原生 MLX Turbo

```bash
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8

hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

需要 Hugging Face 中转站时，在命令前设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

INT8 DiT 使用 group-size 32 的 MLX affine INT8，共 254 个量化 Linear，另外 4 个敏感投影保留 BF16。模型有效文件约 37.8GB（十进制），不包含 Text Encoder 和 VAE。

## 2. 构建低内存 MLX 4-bit Text Encoder

如果尚未转换 Text Encoder：

```bash
python scripts/quantize_text_encoder.py \
  --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit \
  --bits 4 \
  --group-size 64 \
  --num-layers 50
```

流式路径只解量化当前提示词实际使用的 embedding 行，然后逐层加载 50 个 Decoder Layer，不会展开整个量化词表或让完整 Text Encoder 常驻内存。

## 3. INT8 + 原生 MLX Turbo 正式生成命令

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A luminous silver-white fox runs gracefully through an ancient enchanted autumn forest at blue hour, glowing fireflies spiral between moss-covered trees, golden leaves drift slowly through soft volumetric moonlight, cinematic low-angle tracking shot, shallow depth of field, exquisite detailed fur, magical realism, rich teal and amber color grading, smooth coherent natural motion, atmospheric and elegant, no text, no watermark" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --turbo-lora-scale 1.0 \
  --profile quality \
  --low-memory \
  --stream-blocks \
  --resolution 768x448 \
  --duration 5 \
  --steps 9 \
  --seed 42 \
  --memory-pressure-guard \
  --no-block-cache \
  --dense-dequant-profile off \
  --require-muxed-mp4 \
  --forward-profile-json profiles/int8-turbo-768x448-5s.json \
  --output out/int8-turbo-768x448-5s.mp4
```

`--steps 9` 对应 8 次 DiT forward。原生 MLX Turbo 已记录每个组件的 rank/alpha，因此**不要传** `--turbo-lora-alpha`；运行时保持 BF16 LoRA 更新与 INT8 基座分离。

## 4. 24GB M4 Pro 实测结果

上述命令已在同一台 24GB M4 Pro MacBook Pro 上端到端跑通：

| 项目 | 实测结果 |
|---|---:|
| 分辨率与帧数 | 768×448，124 帧，24 FPS |
| 音视频时长 | 视频 5.1667 秒；立体声音频 5.152 秒 |
| Text Encoder | 23.4 秒 |
| AdaLN cache | 3.4 秒 |
| DiT | 8 NFE，平均 154.3 秒/NFE |
| **端到端总耗时** | **1,378.0 秒（约 23 分钟）** |
| 最大 RSS | **约 12.0GB** |
| 输出格式 | H.264 + 32kHz stereo AAC |

- **[点击观看或下载 INT8 + MLX Turbo 生成视频](examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [查看六帧预览图](examples/int8-turbo-768x448/contact-sheet.jpg)
- [提示词文件](examples/int8-turbo-768x448/prompt.txt)
- 视频 SHA256：`9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

输出已经通过 ffmpeg 完整音视频解码检查；AAC 为 32kHz 双声道且有效非静音。该 INT8 是经过激活校准的质量候选，但量化本身不是数学无损。

### 更多 INT8 + MLX Turbo 实测视频

- **[奶龙大战贝利亚：点击观看或下载 480×864 竖屏视频](examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [六帧预览图](examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [完整提示词](examples/nailong-vs-belial-480x864/prompt.txt)
- 配置：完整 BF16 Text Encoder、Argus INT8 DiT、原生 MLX BF16 Turbo、4 NFE、480×864、6.575 秒 H.264 + AAC
- SHA256：`9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

## 5. 可复现的 Turbo 转换工具

通常直接下载上面的 `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` 即可。如果需要从 Larry 原始发布重新验证和打包：

```bash
python scripts/convert_turbo_lora_to_mlx.py \
  --source /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json \
  --output-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --source-repo larryvrh/MiniMax-H3-Turbo-Lora \
  --source-revision 43a74557ac3f6539db8e0f2a959d03feb7a81480
```

转换只改变 MLX 的打包和索引布局，不改变 BF16 tensor 数值。

---

# 模型与项目链接

- Argus Agent：<https://github.com/lbx154/Argus>
- 上游项目：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- MiniMax-H3 官方权重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus 校准 MLX INT8 DiT：<https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus 原生 MLX BF16 Turbo：<https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p，以及 Ref2V Turbo 4-step v1.0 768p LoRA（参考模式视频）：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始发布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路径）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step LoRA（配音、对口型）：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- Pruna AI 的 P-Image-OSS（图片）：<https://huggingface.co/PrunaAI/P-Image-OSS>，LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B（P-Image-OSS 文本编码器的基础）：<https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

---

# 致谢

本项目的发展离不开以下项目与团队的工作：

- **Argus**：自主完成本仓库的大部分代码适配、实验、验证与文档工作：<https://github.com/lbx154/Argus>
- **Argus-AiTeam**：本仓库维护与 Apple Silicon 持续优化：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI**：MiniMax-H3 模型、架构及官方基础权重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork**：MiniMax-H3 的早期 MLX 移植与社区基础实现，为本仓库的 Mac 本地化工作提供了重要基础：<https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI**：图片路径运行的图片模型 P-Image-OSS：<https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org**：配音所用的 Ref2V Turbo v0.1 LoRA：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V**：768p Turbo，以及参考模式视频所用的 Ref2V Turbo 4-step v1.0 768p LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers**（P-Image-OSS 参考管线）与 **mlx-vlm**（MLX 上的 Qwen3-VL 文本编码器）。

Powered by MiniMax H3.

---

## 重要说明

- MiniMax-H3 权重受其原始 License 约束；
- 1344×768、5 秒生成在 24GB M4 Pro 上实测接近 48 分钟，不是实时推理；
- 当前开源路径使用 dense attention，MiniMax 官方稀疏 Attention 实现并未随权重公开；
- “满血 BF16”指推理使用上游原始 BF16 DiT/Text Encoder 权重和完整 H3 计算路径，不代表改变或绕过上游模型本身的架构定义。

**现在，一台 24GB 的 MacBook Pro，也可以在本地完整跑起 MiniMax-H3。**

---

# 许可证

- **代码：** Apache-2.0，见 [LICENSE](LICENSE)。上游代码由 Argus-AiTeam 及其贡献者编写；本 fork 新增、修改或删除的
  每个文件都列在 [MODIFICATIONS.md](MODIFICATIONS.md) 中。
- **模型权重：** 本仓库不包含任何权重，所有链接都指向官方来源。MiniMax-H3 受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
  约束；该许可证所定义的“Model Derivatives”（例如 INT8 DiT、Turbo 与 pDMD LoRA、你自己构建的 W8A8 权重目录）同样
  受其约束，并另受各自的许可证约束（例如 pDMD LoRA 标注为 Apache-2.0）。Pruna AI 的 P-Image-OSS 与
  Ref2V Turbo LoRA（Comfy-Org v0.1、LightX2V v1.0 768p）同样采用 MiniMax 许可证；P-Image-OSS 的文本编码器也基于 Qwen3-VL-4B，其中这部分为 Apache-2.0。该许可证只在其“Applicable Territory”（适用地区）内有效，适用地区不包括欧盟、英国、大韩民国和美利坚合众国。
  许可证中包含可接受使用政策（Acceptable Use Policy）。下载前请先阅读。
- **生成内容：** 可接受使用政策要求，在公开场合发布机器生成的内容时，必须清楚、显著地标明。本仓库中的每段视频和每一帧
  都是由 MiniMax H3 AI 生成的，图片则由 P-Image-OSS AI 生成。
- 必需的声明与署名见 [NOTICE](NOTICE)。
