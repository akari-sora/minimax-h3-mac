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
- LightX2V Turbo v1.0 768p，Ref2V Turbo 4-step v1.0 768p LoRA（参考模式视频可选用），以及 FL2V Turbo 4-step v1.3 768p LoRA（从首帧或尾帧图片生成时可选用）：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始发布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路径）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA（参考模式视频和配音的默认）：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- Pruna AI 的 P-Image-OSS（图片）：<https://huggingface.co/PrunaAI/P-Image-OSS>，LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B（P-Image-OSS 文本编码器的基础）：<https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

## 链接模型的许可证

本项目链接到的每个 Hugging Face 仓库、用途和它声明的许可证。“HF 标签”是 Hugging Face 在 2026-12-22（四个社区模型为 2026-12-27）返回的
`license` 字段，原样照抄（标签是 `other` 时附上 `license_name`）；“无”表示没有标签或没有文件。“MiniMax 原文”是和
MiniMax-H3 完全相同的 LICENSE 文件（sha256 `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`），也就是 `scripts/accept_license.py` 显示的那份。这里不镜像任何文件，
每一行都链接到出处。

| 仓库 | 用途 | 使用的 revision | HF 标签 | 许可证文件 |
|---|---|---|---|---|
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 基础模型：文本编码器、VAE、transformer | `12253298` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, docs/QA-about-License.md |
| [water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8) | 校准 INT8 DiT | `70505b09` | `other` (minimax-h3-community-license) | LICENSE（MiniMax 原文） |
| [water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX) | 原生 MLX BF16 Turbo LoRA | `9771f9c6` | `apache-2.0`; 基础模型 MiniMaxAI/MiniMax-H3 | 无 |
| [pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) | pDMD 2-NFE LoRA（快速路径） | `3bc1bf12` | `apache-2.0`; 基础模型 MiniMaxAI/MiniMax-H3 | 无 |
| [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) | Turbo LoRA 原始发布，在你的 Mac 上转换 | `43a74557` | `apache-2.0`; 基础模型 Comfy-Org/MiniMax-H3 | 无 |
| [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 768p Turbo；Ref2V Turbo 4-step v1.0 768p LoRA；FL2V Turbo 4-step v1.3 768p LoRA | `e6346777`, `ff0edf44` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, NOTICE |
| [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Ref2V Turbo 4-step v0.1 LoRA | `4b53a351` | `other`（minimax-h3-community-license-agreement；链接到 MiniMax-H3 的 LICENSE） | 无 |
| [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) | P-Image-OSS 图片模型 | `e6030847` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, LICENSE-APACHE, NOTICE |
| [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy) | P-Image-OSS LoRA | `177745a6` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, LICENSE-APACHE, NOTICE |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | P-Image-OSS 文本编码器的基础；只有转换社区的图片文本编码器时才下载 | `ebb281ec` | `apache-2.0` | 无 |
| [DataifyResearch/Minimax-h3_Singularity_V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3) | Singularity V3，可以自己选用并转换的视频模型 | `6a071b1c` | 无 | LICENSE（MiniMax 原文）, NOTICE |
| [ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot) | 可以自己选用并转换的视频文本编码器 | `e8967f6a` | `apache-2.0` | 无 |
| [llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) | 上面那个文本编码器的来源模型；只链接，不下载 | – | `apache-2.0` | 无 |
| [DreamFast/Qwen3-VL-4b-Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic) | 可以自己选用并转换的图片文本编码器 | `d8af0c92` | `apache-2.0` | 无 |
| [pipenetwork/MiniMax-H3-MLX-4bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-4bit), [-6bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-6bit), [-8bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-8bit), [-bf16](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-bf16), [-f32](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-f32) | 上游的 MLX DiT 权重（资产目录、上游上传脚本） | 4bit `ca27876d`；其他未固定 | `other` (minimax-h3-community-license) | LICENSE（MiniMax 原文） |

标签是各发布者自己声明的。除了 MiniMax-H3 本身和各个 Qwen3-VL 模型，上表每个仓库的权重都衍生自 MiniMax-H3：我们把它们
视为 Model Derivatives（许可证第 I.11 条），除了它们自己的标签，也按 MiniMax 许可证使用；见下方[许可证](#许可证)。

---

# 致谢

本项目的发展离不开以下项目与团队的工作：

- **Argus**：自主完成本仓库的大部分代码适配、实验、验证与文档工作：<https://github.com/lbx154/Argus>
- **Argus-AiTeam**：本仓库维护与 Apple Silicon 持续优化：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI**：MiniMax-H3 模型、架构及官方基础权重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork**：MiniMax-H3 的早期 MLX 移植与社区基础实现，为本仓库的 Mac 本地化工作提供了重要基础：<https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI**：图片路径运行的图片模型 P-Image-OSS：<https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org**：Ref2V Turbo v0.1 LoRA，参考模式视频和配音的默认：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V**：768p Turbo，参考模式视频可选用的 Ref2V Turbo 4-step v1.0 768p LoRA，以及从图片生成时可选用的 FL2V Turbo 4-step v1.3 768p LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers**（P-Image-OSS 参考管线）与 **mlx-vlm**（MLX 上的 Qwen3-VL 文本编码器）。

Powered by MiniMax H3.

---

# 许可证

- **代码：** Apache-2.0，见 [LICENSE](../LICENSE)。上游代码由 Argus-AiTeam 及其贡献者编写；本 fork 新增、修改或删除的
  每个文件都列在 [MODIFICATIONS.md](../MODIFICATIONS.md)（英文） 中。
- **模型权重：** 本仓库不包含任何权重，所有链接都指向官方来源。MiniMax-H3 受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
  约束；我们把该许可证所定义的“Model Derivatives”（例如 INT8 DiT、Turbo 与 pDMD LoRA、你自己构建的 W8A8 权重目录）也视为
  受其约束，并另受各自的许可证约束（例如 pDMD LoRA 标注为 Apache-2.0）。Pruna AI 的 P-Image-OSS 与
  Ref2V Turbo LoRA（Comfy-Org v0.1、LightX2V v1.0 768p）和 LightX2V 的 FL2V Turbo LoRA 同样采用 MiniMax 许可证；P-Image-OSS 的文本编码器也基于 Qwen3-VL-4B，其中这部分为 Apache-2.0。MiniMax H3 社区许可证只在其“Applicable Territory”（适用地区）内授予权利，适用地区不包括欧盟、英国、韩国和美国；
  在这些地区使用不在许可范围内。许可证中包含可接受使用政策（Acceptable Use Policy）。下载前请先阅读；义务摘要见下方。
- **生成内容：** 可接受使用政策要求，在公开场合发布机器生成的内容时，必须清楚、显著地标明。本仓库中的每段视频和每一帧
  都是由 MiniMax H3 AI 生成的，图片则由 P-Image-OSS AI 生成。`generate.py --ai-label` 和
  `generate_image.py --ai-label` 还会把“AI-generated (MiniMax H3)”标记写进文件的元数据（默认关闭；画面和声音不变）。
  MP4 旁边的 WAV 也会标记；使用 `--drive-audio` 时，那个 WAV 是你自己的录音，所以不标记。
- 必需的声明与署名见 [NOTICE](../NOTICE)。

**MiniMax H3 许可证的义务**（摘要，以[英文全文](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)为准）。这份许可证只在它的 Applicable Territory
（适用地区）内授予权利，也就是全世界除去欧盟、英国、韩国和美国；在这些地区使用不在许可范围内。运行这些权重或分享
产出的人，同意下面几点：

- **地区与产出（第 I.3、V.4 条）：** 不得在适用地区以外使用、复制、修改、分发或展示 MiniMax H3 Works 或它们的产出。
- **商业产品标注“MiniMax H3”（第 IV.2 条）；年营收超过 2,000 万美元（第 IV.1 条）：** 使用 MiniMax H3 或 MiniMax H3 Works（含衍生模型）的商业产品或服务，界面上要显著标注“MiniMax H3”。商业产品和服务的年营收超过 2,000 万美元（或等值的其他货币）时，必须另外事先取得 MiniMax 的书面授权（联系 api@minimax.io）。
- **你让谁使用（第 III.1、V.2 条）：** 把 MiniMax H3 Works 或包含它们的产品、服务给别人用之前，要先用可执行、至少和第 V 条及 Exhibit A 一样严格的条款约束每一位接收者或用户，并告知这些限制适用。凡是收到 MiniMax H3 Works，或使用你的相关产品、服务的第三方，都必须给他们一份这份许可协议。
- **让别人用它生成的产品或服务（第 V.5 条）：** 提供给任何第三方的产品、服务或 Hosted Service，只要能用 MiniMax H3 或任何衍生模型生成产出，在开放之前和整个运营期间，必须实施、维持、测试并定期检查合理且相称的技术与组织防护措施，用来防止和减轻违反第 V 条或 Exhibit A 的访问、使用和产出；不得明知而停用、实质削弱这些措施或容许绕过；必须维持一个合理可及的渠道让人举报疑似违规。收到善意举报或实际得知违规时，必须尽快调查，并在能控制的范围内采取合理步骤制止或减轻。
- **你交给别人的文件（第 III.2、III.4 条）：** 改过的文件必须有显著的声明，说明你改过。分发给第三方时（通过 Hosted Services 的除外），必须附上“NOTICE”文本文件，内容是：“MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.”
- **不得改进其他模型（第 V.3 条）：** 不得用 MiniMax H3 Works 或它们的产出改进其他 AI 模型（MiniMax H3 和它的衍生模型除外）。
- **AI 生成标注（可接受使用政策第 12 条）：** 在任何公开场合分享的内容，必须清楚、显著地标明是机器生成。
- **不得冒充他人（可接受使用政策第 13 条）：** 没有本人同意、授权或合法权利，不得冒充他人。声音参考、配音和对口型
  很容易触犯这一条：只用你有权使用的脸和声音。

---

← 上一步：[排错](troubleshooting.zh-CN.md)
