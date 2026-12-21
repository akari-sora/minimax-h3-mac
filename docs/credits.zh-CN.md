[首页](../README.zh-CN.md) / [帮助](../README.zh-CN.md#任务) / 致谢与许可 · [English](credits.md) · [繁體中文](credits.zh-TW.md) · 简体中文

# 致谢与许可

> 本仓库是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork。
> 上游项目主要由 [Argus](https://github.com/lbx154/Argus) Agent 完成，通过 MLX 权重流式加载在 Apple Silicon 上运行
> MiniMax-H3。这个 fork（`mac-m6` 分支）在 24GB 的 Apple M6 Mac mini 上运行文本、关键帧和参考模式（参考模式请看[参考素材与续写](references.zh-CN.md)的
> Ref2VA 说明），并加入需手动开启的两步快速路径、配音、对口型和 P-Image-OSS 图片。
> [满精度路径](bf16.zh-CN.md#满精度路径上游指南)是上游指南，并保持更新。

# 模型与项目链接

- Argus Agent：<https://github.com/lbx154/Argus>
- 上游项目：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- MiniMax-H3 官方权重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus 校准 MLX INT8 DiT：<https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus 原生 MLX BF16 Turbo：<https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p，以及 Ref2V Turbo 4-step v1.0 768p LoRA（参考模式视频可选用）：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始发布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路径）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA（参考模式视频和配音的默认）：<https://huggingface.co/Comfy-Org/MiniMax-H3>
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
- **Comfy-Org**：Ref2V Turbo v0.1 LoRA，参考模式视频和配音的默认：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V**：768p Turbo，以及参考模式视频可选用的 Ref2V Turbo 4-step v1.0 768p LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers**（P-Image-OSS 参考管线）与 **mlx-vlm**（MLX 上的 Qwen3-VL 文本编码器）。

Powered by MiniMax H3.

---

# 许可证

- **代码：** Apache-2.0，见 [LICENSE](../LICENSE)。上游代码由 Argus-AiTeam 及其贡献者编写；本 fork 新增、修改或删除的
  每个文件都列在 [MODIFICATIONS.md](../MODIFICATIONS.md)（英文） 中。
- **模型权重：** 本仓库不包含任何权重，所有链接都指向官方来源。MiniMax-H3 受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
  约束；该许可证所定义的“Model Derivatives”（例如 INT8 DiT、Turbo 与 pDMD LoRA、你自己构建的 W8A8 权重目录）同样
  受其约束，并另受各自的许可证约束（例如 pDMD LoRA 标注为 Apache-2.0）。Pruna AI 的 P-Image-OSS 与
  Ref2V Turbo LoRA（Comfy-Org v0.1、LightX2V v1.0 768p）同样采用 MiniMax 许可证；P-Image-OSS 的文本编码器也基于 Qwen3-VL-4B，其中这部分为 Apache-2.0。该许可证只在其“Applicable Territory”（适用地区）内有效，适用地区不包括欧盟、英国、大韩民国和美利坚合众国。
  许可证中包含可接受使用政策（Acceptable Use Policy）。下载前请先阅读。
- **生成内容：** 可接受使用政策要求，在公开场合发布机器生成的内容时，必须清楚、显著地标明。本仓库中的每段视频和每一帧
  都是由 MiniMax H3 AI 生成的，图片则由 P-Image-OSS AI 生成。
- 必需的声明与署名见 [NOTICE](../NOTICE)。

---

← 上一步：[排错](troubleshooting.zh-CN.md) · [排错](troubleshooting.zh-CN.md)
