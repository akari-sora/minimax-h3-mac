[首页](../README.zh-CN.md) / [入门](../README.zh-CN.md#任务) / 选择 Mac · [English](start.md) · [繁體中文](start.zh-TW.md) · 简体中文 · [日本語](start.ja.md)

# 选择 Mac

安装之前先确认：测过哪些 Mac、内存、磁盘、软件，以及模型许可。

- **测过的 Mac：** 24GB 的 Apple M6 Mac mini 与 256GB 的 Apple M5 Ultra（细节见下方与[测速与方法](bench-method.zh-CN.md)）。
  其他芯片与内存不到 24GB 的 Mac 还没测过。
- **内存：** 在 24GB 的 M6 上，快速路径的峰值约 10 GB；不用它的 6 GB 缓冲缓存（`--dit-cache-mb 6144`）时是 6.1 GB。
  原版 4 步命令的峰值是 7.9-8.5 GB。
- **磁盘：** 快速路径要下载约 117 GB（其中 67 GB 是用来构建 4-bit 版本的 BF16 文本编码器），之后在本地构建两个权重，
  它们另外占空间（[安装](install.zh-CN.md)）。给有人脸的视频用的预设 `clean-24gb` 要再多下载 0.8 GB。
  配音、对口型和图片还需要其他权重（[配音](voice.zh-CN.md)、[图片](image.zh-CN.md)）。
- **软件：** Python 3.12、MLX 0.32.0（[为什么是这个版本](install.zh-CN.md)）和 ffmpeg；在 macOS 27 上测量。
- **模型许可：** 权重受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
  约束。它只在“Applicable Territory”（适用地区）内有效，适用地区不包括欧盟、英国、韩国和美国；公开分享的生成内容
  必须清楚标明是 AI 生成。下载前请先阅读；安装时 `scripts/accept_license.py` 会列出要点并请你同意。

**测试机器：** 24GB 的 Apple M6 Mac mini（快速路径、各模式和新任务）与 256GB 的 Apple M5 Ultra（快速路径、配音、对口型和图片）。
上游的满精度和 INT8 路线是在 24GB 的 M4 Pro MacBook Pro 上测的。快速路径还没在 M1–M4 芯片上测过；
如果你跑了，请[提交你的耗时](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

## 新增：配音、对口型和图片（需手动开启）

原样命令行无法表达的三类任务。每个开关默认关闭，不用这些开关的命令运行的仍是原来的代码（原版视频的 md5 不变）。时间是
引擎进程的墙钟时间，缓存已预热，除注明外为 3 次运行的中位数；任务调度器在此之上还会加上自己的进程启动与检查时间。

![两台 Mac 上的配音、录音驱动的视频与图片](img/perf-jobs.svg)

---

下一步：[安装](install.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
