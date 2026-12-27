[首页](../README.zh-CN.md) / [视频模式](../README.zh-CN.md#任务) / 关键帧 · [English](keyframes.md) · [繁體中文](keyframes.zh-TW.md) · 简体中文

# 关键帧：首帧与尾帧

## 24GB Apple M6 Mac mini 上运行文本、关键帧和参考模式（`mac-m6` 分支）

**本页的视频和关键帧均由 MiniMax H3 以 AI 生成。**

| 文生视频 + 音频 | 首帧 → 视频 + 音频（I2VA） | 首尾帧 → 视频 + 音频（FL2VA） |
|:---:|:---:|:---:|
| ![文生视频](img/m6-24gb-fox-t2va.webp) | ![I2VA](img/m6-24gb-fox-i2va.webp) | ![FL2VA](img/m6-24gb-fox-fl2va.webp) |
| 8 NFE，650 秒，峰值 13.2GB | 4 NFE，392 秒，峰值 12.9GB | 4 NFE，415 秒，峰值 12.9GB |

768×448、24 FPS、5.17 秒立体声，INT8 DiT + 原生 MLX Turbo，设备是 Apple M6、24GB 内存的 Mac mini
（预览为裁切后的无声循环；[带声音的 MP4、提示词与命令](../examples/m6-24gb-fox/)为原尺寸）。
两段关键帧视频用的首帧和尾帧，就是文生视频那段的第一帧和最后一帧：

![关键帧与生成帧](img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>从左到右：作为首帧给入的关键帧、生成的第 0 帧（PSNR 30.0 dB）、生成的第 123 帧（PSNR 31.3 dB）、作为尾帧给入的关键帧。</sub>

上游本来就有关键帧模式（I2VA / FL2VA），也能加载 Ref2VA 权重。这个分支修复关键帧路径，让它能在 24GB 内存里跑
（原本跑不了），并新增 Ref2VA 的参考图、参考声音、参考视频与视频续写的请求路径（见[参考素材与续写](references.zh-CN.md)的 Ref2VA 说明）。在 M6 上，同一个
INT8 配方要 650 秒，M4 Pro 要 1,378 秒（[INT8 路线](int8.zh-CN.md#4-24gb-m4-pro-实测结果)；2.1 倍）：

![M6 上各模式的耗时与峰值内存](img/m6-24gb-modes.svg)

后来有更快的做法，只有首图的 5 秒视频跑三步，更长的和有尾图的跑四步：[从一张图开始的视频](quality.zh-CN.md#从一张图开始的视频)。

实测数据、参数与每项修复：[docs/apple-m6-24gb.md](apple-m6-24gb.md)（英文）。

---

← 上一步：[质量](quality.zh-CN.md) · 下一步：[参考素材与续写](references.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
