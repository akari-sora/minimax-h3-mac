[首页](../README.zh-CN.md) / [满精度与 INT8](../README.zh-CN.md#任务) / 社区模型 · [English](community-models.md) · [繁體中文](community-models.zh-TW.md) · 简体中文

# 社区模型

本页命令都在仓库根目录运行。

有人把自己调整过的 H3 视频模型或文本编码器，以 ComfyUI 用的文件公开发布。这一页说明怎么在你的 Mac 上，把这样的文件转成本引擎读取的文件夹。
我们不提供任何权重：你直接从作者那里下载，`scripts/convert_community_model.py` 一边下载、一边检查并转换。

## 脚本认识的模型

| 名称 | 是什么 | 作者 | 作者公布的许可证 |
|---|---|---|---|
| `singularity-v3` | [MiniMax-H3 Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3)，视频模型：MiniMax 的 Ref2VA 模型再训练，其中 25 到 49 块的四个大投影换成 FL2VA 的 | DataifyResearch | 附 MiniMax H3 Community License，与 MiniMax 的原文相同（页面上没有许可证标签） |
| `qwen3-vl-32b-heretic` | [Qwen3-VL-32B Ultra Heretic for H3](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot)，视频用的文本编码器：[llmfan46](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) 用 Heretic 这个工具修改过的 Qwen3-VL-32B-Instruct；改了什么见该页 | ethanfel | Apache-2.0 |
| `qwen3-vl-4b-heretic` | [Qwen3-VL-4B Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic)，用同一个工具修改的小模型；[P-Image-OSS](image.zh-CN.md) 的文本编码器就来自这个小模型的原版 | DreamFast | Apache-2.0 |

`v3` 这一组就是以上三个。每个文件都在脚本里固定了 commit、大小与 sha256，`--list` 会列出来。

Singularity V3 衍生自 MiniMax-H3，所以和官方模型一样适用 MiniMax H3 Community License，包括其中的适用地区与可接受使用政策；作者自己也这样写。
P-Image-OSS 和每一组都会用到的官方部分也是同一份许可证。这个脚本和其他构建工具一样，会先请你接受许可证。见[致谢与许可](credits.zh-CN.md#许可证)。

## 转换

先完成[安装](install.zh-CN.md)；图片用的编码器还需要 [P-Image-OSS](image.zh-CN.md)。先看一次数字，再转换：

```bash
python scripts/convert_community_model.py v3 --dry-run
python scripts/convert_community_model.py v3
```

| 部分 | 下载 | 转换后占用 |
|---|---|---|
| 视频模型（`transformer`、`w8a8`） | 66.3 GB | 47.0 GB |
| 视频的文本编码器（`text_encoder`） | 51.5 GB | 14.2 GB |
| 图片的文本编码器（`p-image`） | 8.9 GB，另外 8.9 GB 的 Qwen3-VL-4B-Instruct 用来比对 | 2.2 GB（试算显示最多 2.5 GB），其余是指向 P-Image-OSS 的链接 |

磁盘上只写入结果，下载的文件不保留（加上 `--keep-original DIR` 才保留，每个来源一个文件夹）。sha256 和公布的不同时，整个运行会停下，什么都不改。
中断过的话，再运行一次就会接着做还没有的部分；做到一半的那个部分会从头下载。网络慢时，可以先用 `hf download` 下载文件，再把路径交给它（只有 Qwen3-VL-4B-Instruct 一定由脚本下载）。
转换用 CPU 运行，按计算大约需要 6 GB 内存。

某一部分想保持官方版本，或想用别的文件：

```bash
python scripts/convert_community_model.py v3 --image-encoder official
python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors
python scripts/convert_community_model.py mine --dit hf:OWNER/NAME@COMMIT/FILE.safetensors
```

文件必须是完整的 H3 视频模型、Qwen3-VL-32B 文本编码器或 Qwen3-VL-4B 文本编码器，精度为 BF16、FP16 或 FP32。
INT8、FP8、GGUF 文件和删减过的模型会被拒绝，并说明原因。不在列表上的文件，请先到它的页面看许可证：脚本无从得知。

结果放在 `models/community/<名称>/`，每个文件夹里有一份 `SOURCE.json`，写明来源文件、commit 与 sha256；`set.json` 则写明这一组有哪些部分。

## 使用

和官方模型相比只换四个选项，其他照旧。纯文本生成视频，搭配[安装](install.zh-CN.md)最后一个命令下载的 Turbo v4 适配器（0.8 GB）：

```bash
python scripts/generate.py 'A red fox trots through fresh snow at dawn, its breath steaming.' \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
  --text-encoder models/community/v3/text_encoder --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX --steps 9 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --resolution 864x480 --duration 5 --output out.mp4
```

- V3 来自 Ref2VA 模型，所以同样两个文件夹也能跑有参考素材的视频：把它们放进[参考素材与续写](references.zh-CN.md)的命令，搭配那里写的 Ref2V 适配器。
- `--transformer` 和 `--w8a8-weights` 一定要用同一个模型的。两者不是同一组，或转换后的模型没有搭配它的权重时，引擎会拒绝运行。
- 图片：`python -m minimax_h3_mlx.image_cli` 加上 `--p-image models/community/v3/p-image`。图片模型本身仍是 P-Image-OSS。
- 适配器都是用官方模型训练的。搭配 V3 实际用过的是 8 次前向的 Turbo v4（`--steps 9`）和 4 次前向的 Ref2V 适配器（`--steps 5`）；从图片开始的视频所用的 3 次前向适配器，在 V3 上比较过四对（见下）。

## 测过什么

M5 Ultra 256 GB，各跑一次，2026-12-23 与 24 日，用 AI agent skill 的命令，加上 `--memory-limit-gb 32 --dit-resident-gb 24 --sdpa-serial-heads 0`：

| 用 V3 生成的视频 | 每步时间 |
|---|---|
| 一张参考图，704x1280，124 帧，4 次前向 | 46.1 秒（不加这三个选项为 51.1 秒），整段 236 秒 |
| 纯文本，480x864，124 帧，8 次前向 | 22.8 秒（不加为 25.0 秒） |

- 从图片开始的视频，专用适配器 3 次前向对 Turbo v4 的 4 次前向，864x480，124 帧，两张图片各两个种子，2026-12-25：和图片中人脸的相似度（SFace 余弦，整段平均）
  .556 .555 .720 .767 对 .538 .556 .699 .736，清晰度 -2% 到 +15%，整段 36 到 41 秒对 43 到 44 秒。
  这几段的第一次前向在 576x320，`--memory-limit-gb 16`，DiT 不留在内存，用的是 v0.4.0 之前的两个开发版本。V3 和官方模型之间，没有比较过从图片开始的视频。
- 转换：用这个脚本从公布的文件算出四个块和两个文本编码器的部分数据行，和生成上述视频所用的权重逐位相同（99 项比对）。
- **还没测：V3 的画面是否比官方模型好，以及 V3 在 24 GB Mac 上的表现。** V3 的作者用六组视频和 Ref2VA 比较，由语言模型评分：平均 3.22 对 3.06（满分 5），
  动作、画面与声音较好，与参考图的一致性（3.00 对 3.42）和稳定度（2.75 对 3.08）较差。这些是作者自己的数字。

---

← 上一步：[转换工具](conversion.zh-CN.md) · 下一步：[排错](troubleshooting.zh-CN.md) →
