# MiniMax-H3 for Mac

[English](README.md) | [繁體中文](README.zh-TW.md) | 简体中文 | [日本語](README.ja.md)

在 Apple Silicon Mac 本地生成视频和立体声。 [v0.4.0 发行说明](https://github.com/akari-sora/minimax-h3-mac/releases/tag/v0.4.0)

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="秋天森林里的银白色狐狸，24 GB Apple M6 以快速路径生成"></a>
</p>

<p align="center"><sub>由 MiniMax H3 AI 生成 · 无声预览 · 864×480 · 5.17 秒<br>
<a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><strong>播放有声视频</strong></a> · <a href="https://github.com/akari-sora/minimax-h3-mac/raw/refs/heads/mac-m6/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">下载立体声 MP4</a> · <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">视频文件页</a> ·
<a href="examples/m6-24gb-fox-fast/SHA256SUMS">SHA-256</a></sub></p>

## 速度

| Mac | 场次 | 原版 4 步命令 | `fast-24gb`：快 | `clean-24gb`：脸干净 |
|---|---|---:|---:|---:|
| M6，24 GB | 2026-12-22，v0.3.0 | 427.8 秒 | **85.2 秒** (5.0×) | – |
| M6，24 GB | 2026-12-25，v0.4.0 | – | 84.5 秒 | **132 秒** |
| M5 Ultra，256 GB | 2026-12-22，v0.3.0 | 118.9 秒 | **18.2 秒** (6.5×) | – |
| M5 Ultra，256 GB | 2026-12-26，v0.4.0 | – | 19.1 秒 | **27.7 秒** |

每行一个场次，时间只能在同一行里比；倍数是对同一行的原版命令。M5 Ultra 后一场较慢，v0.3.0 也是。时间是预热一次后轮流跑三次的中位数，不开性能分析；狐狸视频：864×480，5.17 秒立体声，种子 43。两个预设都是有损的：种子相同，视频也和原版的不同。M1–M4 芯片和内存不足 24 GB 的 Mac 暂无同条件实测。[原始时间、命令和哈希](docs/fox-benchmark.md)（英文）

**与 [vpipe](https://github.com/tgo-app-dev/vpipe) 同机比较**：<!-- gen:compare-vpipe -->在一台 Apple M5 Ultra 上（256 GB；同一个提示词、同一场次，各跑 3 次取中位数），我们 v0.3.0 的快速路径（有损）18.19 秒；我们把 vpipe 的 pi-H3 图改成这个视频的设置，不开 int8 开关（D）29.21 秒，打开（D8，在 M5 上是更接近的比较对象，vpipe 文档列为有损）23.12 秒。两边的权重和采样器不同，画面也就不同：[方法、内存与限制](docs/compare-vpipe.zh-CN.md)。<!-- /gen:compare-vpipe -->

## 开始之前

- **磁盘与内存：** 要下载约 117 GB（`clean-24gb` 再多 0.8 GB），并在本地构建两个权重；在 24 GB 上测量，峰值约 10 GB（[选择 Mac](docs/start.zh-CN.md)）。
- **模型许可：** 权重受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) 约束：它只在“Applicable Territory”（适用地区）内有效，适用地区不包括欧盟、英国、韩国和美国；公开分享的 AI 生成内容必须清楚标明。义务摘要见[许可证](docs/credits.zh-CN.md#许可证)。本仓库不包含任何权重。
- **代码：** Apache-2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)、[相对上游的变更](MODIFICATIONS.md)，英文）。

## 快速上手：快速路径

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

接着同意模型许可、下载权重并构建两个权重（[安装](docs/install.zh-CN.md)），再生成视频。比较快的预设：

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

它有时会在脸上留下小黑点和黑色笔画。视频里有人时用另一个，花的时间更长，要多下载 0.8 GB（[什么时候用哪一个](docs/first-video.zh-CN.md#有人脸的视频)）：

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

`--print-argv` 会打印预设的完整命令；快的那个写在[第一个视频](docs/first-video.zh-CN.md)。从一张图开始的视频要用[另一组参数](docs/quality.zh-CN.md#从一张图开始的视频)。

## 整体架构

本仓库是引擎。另外两个项目会用到它：

- **[ComfyUI 节点](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/README.zh-CN.md)**（GPL-3.0）：六个工作流，经由 skill 执行
- **[Agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)**（h3-colab-skill，MIT）：装引擎与权重，用命令行、本机网页或 AI agent 执行任务

[架构](docs/architecture.zh-CN.md)：从提示词到视频的一张图、每个模块一行说明、预设开了什么。[脚本](scripts/README.md)（英文）。

## 任务

| 我想要 | 页面 |
|---|---|
| 生成第一个视频 | [选择 Mac](docs/start.zh-CN.md) → [安装](docs/install.zh-CN.md) → [第一个视频](docs/first-video.zh-CN.md) · [连做几个](docs/clip-worker.md)（英文） |
| 看数据 | [测速与方法](docs/bench-method.zh-CN.md) · [优化](docs/optimizations.zh-CN.md) · [质量](docs/quality.zh-CN.md) |
| 用关键帧、参考素材 | [关键帧](docs/keyframes.zh-CN.md) · [参考素材与续写](docs/references.zh-CN.md)（已知问题：横向漂移） · [24 GB 视频模式](docs/apple-m6-24gb.md)（英文） |
| 做配音、对口型 | [配音](docs/voice.zh-CN.md) · [对口型](docs/lip-sync.zh-CN.md) · [开关](docs/audio-jobs.md)（英文） |
| 生成或编辑图片 | [图片](docs/image.zh-CN.md) · [图片编辑](docs/image-edit.zh-CN.md) · [开关](docs/p-image.md)（英文） |
| 跑满精度、INT8、转换 | [满精度（BF16）](docs/bf16.zh-CN.md) · [INT8 路线](docs/int8.zh-CN.md) · [转换工具](docs/conversion.zh-CN.md) · [社区模型](docs/community-models.zh-CN.md) |
| 解决问题、看致谢 | [排错](docs/troubleshooting.zh-CN.md) · [致谢与许可](docs/credits.zh-CN.md) |

## 反馈

[提交你的耗时](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml) · [报告错误](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml)

## 关于这个 fork

这是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork，用 AI 编程
代理开发。它修复上游的关键帧模式，让它在 24GB 上能跑，并新增快速路径与上面其他任务。上游的指南：[满精度（BF16）](docs/bf16.zh-CN.md)。旧链接：[已搬移的章节](docs/moved.zh-CN.md)。

**基于以下成果：** MiniMax 的 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) ·
[Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) 的 MLX 权重流式运行时 ·
[PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) 较早的 MLX 移植 ·
[water1234](https://huggingface.co/water1234) 的校准 INT8 DiT 与 MLX Turbo-v4 LoRA ·
[larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) 最初发布的 Turbo LoRA ·
[pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) 的 pDMD 2-NFE LoRA ·
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) 的 Ref2V Turbo v0.1 LoRA ·
[LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 的 768p Turbo、Ref2V Turbo v1.0 768p 与 FL2V Turbo v1.3 768p LoRA ·
Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)。许可与细节见 [NOTICE](NOTICE)。
