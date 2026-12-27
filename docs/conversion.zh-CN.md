[首页](../README.zh-CN.md) / [满精度与 INT8](../README.zh-CN.md#任务) / 转换工具 · [English](conversion.md) · [繁體中文](conversion.zh-TW.md) · 简体中文

# 转换工具

本页命令都在仓库根目录运行。

每个构建或转换权重的工具，以及它的命令在哪里：

| 脚本 | 产出 | 命令 |
|---|---|---|
| `scripts/quantize_text_encoder.py` | 4-bit 流式文本编码器 | [安装](install.zh-CN.md)、[INT8 路线](int8.zh-CN.md#2-构建低内存-mlx-4-bit-text-encoder) |
| `scripts/convert_int8_w8a8.py` | 快速路径的 W8A8 DiT 权重（也可从 Ref2VA DiT 构建） | [安装](install.zh-CN.md) |
| `scripts/convert_comfy_lora_to_mlx.py` | 转成引擎格式的 Ref2V Turbo 适配器 | [参考素材与续写](references.zh-CN.md) |
| `scripts/build_stream_quant.py` | 配音用的 4-bit Ref2VA DiT | [配音](voice.zh-CN.md) |
| `scripts/fetch_p_image.py`、`scripts/build_p_image_w8a8.py` | P-Image-OSS 权重与合并的 W8A8 权重 | [图片](image.zh-CN.md) |
| `scripts/convert_community_model.py` | 别人为 ComfyUI 发布的视频模型或文本编码器，例如 Singularity V3 | [社区模型](community-models.zh-CN.md) |
| `scripts/convert_turbo_lora_to_mlx.py` | 从原始版本转出的原生 MLX Turbo-v4 适配器 | 见下方 |

## 5. 可复现的 Turbo 转换工具

通常直接下载 [INT8 路线](int8.zh-CN.md)里的 `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` 即可。如果需要从 Larry 原始发布重新验证和打包：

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

← 上一步：[INT8 路线](int8.zh-CN.md) · 下一步：[社区模型](community-models.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
