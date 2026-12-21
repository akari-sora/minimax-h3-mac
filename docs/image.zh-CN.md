[首页](../README.zh-CN.md) / [图片](../README.zh-CN.md#任务) / 图片 · [English](image.md) · [繁體中文](image.zh-TW.md) · 简体中文

# 图片（P-Image-OSS）

### 用 P-Image-OSS 生成图片

`python -m minimax_h3_mlx.image_cli` 在本引擎上运行 Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)
（基于 MiniMax-H3 的图片模型）：文生图，以及用 1 到 8 张输入图片做编辑。1024x1024 的图片 **在 M6 上需 27.4 秒**，
**在 M5 Ultra 上需 6.1 秒**；2048x2048 分别需 **79.8 秒** 和 **17.4 秒**（合并后的 W8A8 权重目录）。在同一台
M5 Ultra 上，PyTorch（MPS，BF16）上的 diffusers 生成一张 1K 图片需 5.6-5.9 秒（另加 17.7 秒加载），一张 2K 图片
需 22.3 秒。`--batch` 在一个进程里运行多张图片（批中一张 1K 图片：3.7 秒），每个 PNG 都与单独运行的结果逐字节相同。

![P-Image-OSS：文生图与改图](img/p-image-samples.jpg)

<sub>由 P-Image-OSS 在本引擎上 AI 生成：雪地里的狐狸（文生图）、同一只狐狸围上红围巾（改图）、戴上第 4 张的帽子（两张图的改图），以及那顶帽子（文生图）。</sub>

权重（只附官方链接；本仓库不镜像任何权重）：

| 任务 | 权重 | 许可证 |
|---|---|---|
| 图片 | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) 及其 LoRA（[PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy)），版本固定在 `minimax_h3_mlx/p_image_assets.json` 中，用 `scripts/fetch_p_image.py` 下载（约 15 GB）；可选：用 `scripts/build_p_image_w8a8.py` 构建合并后的 W8A8 权重目录 | MiniMax H3 Community License；文本编码器中 Qwen3-VL-4B 的部分为 Apache-2.0 |

开关、做法、质量检查与全部测量：[docs/audio-jobs.md](audio-jobs.md)、[docs/p-image.md](p-image.md)（英文），
以及性能页 [docs/performance.zh-CN.md](performance.zh-CN.md)。

完成[安装](install.zh-CN.md)后，在仓库根目录运行以下命令一次，下载并验证图片权重，再转换 LoRA。

```bash
python scripts/fetch_p_image.py --models models \
  --dit-config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json
```

---

← 上一步：[对口型](lip-sync.zh-CN.md) · 下一步：[图片编辑](image-edit.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
