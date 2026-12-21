[首页](../README.zh-CN.md) / [满精度与 INT8](../README.zh-CN.md#任务) / INT8 路线 · [English](int8.md) · [繁體中文](int8.zh-TW.md) · 简体中文

# 更省空间、更快：Argus 校准 INT8 + 原生 MLX Turbo

本页命令都在仓库根目录运行。

除了[满精度（BF16）](bf16.zh-CN.md)的原始 BF16 路线，本仓库还完整支持并实测了以下组合：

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

- **[点击观看或下载 INT8 + MLX Turbo 生成视频](../examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [查看六帧预览图](../examples/int8-turbo-768x448/contact-sheet.jpg)
- [提示词文件](../examples/int8-turbo-768x448/prompt.txt)
- 视频 SHA256：`9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

输出已经通过 ffmpeg 完整音视频解码检查；AAC 为 32kHz 双声道且有效非静音。该 INT8 是经过激活校准的质量候选，但量化本身不是数学无损。

### 更多 INT8 + MLX Turbo 实测视频

- **[奶龙大战贝利亚：点击观看或下载 480×864 竖屏视频](../examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [六帧预览图](../examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [完整提示词](../examples/nailong-vs-belial-480x864/prompt.txt)
- 配置：完整 BF16 Text Encoder、Argus INT8 DiT、原生 MLX BF16 Turbo、4 NFE、480×864、6.575 秒 H.264 + AAC
- SHA256：`9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

---

← 上一步：[满精度（BF16）](bf16.zh-CN.md) · 下一步：[转换工具](conversion.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
