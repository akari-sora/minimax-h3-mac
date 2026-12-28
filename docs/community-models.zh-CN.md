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

`v3` 这一组就是以上三个。每个文件都在脚本里固定了 commit、大小与 sha256；`--list` 会列出名称、commit 与大小。

每个模型（包括不在列表上的）都沿用作者的许可证。V3 和 P-Image-OSS、每一组里的官方部分一样，适用 MiniMax H3 Community License：见[致谢与许可](credits.zh-CN.md#许可证)。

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

列表上的文件都会和公布的 sha256 比对，磁盘上只写入结果（加上 `--keep-original DIR` 会连下载的文件一起保留，每个来源一个文件夹）。
中途停掉的话，再运行一次即可：它会先清掉上次留在这一组文件夹里的半成品，再把还没完成的部分各自从头做完。
网络慢时，可以先用 `hf download` 下载文件，再把路径交给它（只有 Qwen3-VL-4B-Instruct 一定由脚本下载）。

转换用 CPU 运行，边下载边转。整组在 M5 Ultra 256 GB 上以 62 MB/s 下载，共 36 分钟，时间主要花在下载。
脚本的内存峰值是 13 GB（很短），大部分时间用 3 到 7 GB（2026-12-27 量了一次，写到内存磁盘）。

某一部分想保持官方版本，或想用别的文件：

```bash
python scripts/convert_community_model.py v3 --image-encoder official
python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors
python scripts/convert_community_model.py mine --dit hf:OWNER/NAME@COMMIT/FILE.safetensors
```

文件必须是完整的 H3 视频模型、Qwen3-VL-32B 文本编码器或 Qwen3-VL-4B 文本编码器，精度为 BF16、FP16 或 FP32。
INT8、FP8、GGUF 文件和删减过的模型不能用，脚本会说明原因。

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

- **参考素材：** V3 来自 Ref2VA 模型，所以把同样两个文件夹放进[参考素材与续写](references.zh-CN.md)的命令就行，搭配那里写的 Ref2V 适配器。
- **从图片开始：** 只有首图时，用 FL2V 适配器跑三次前向，做法和什么时候要走四次见[从一张图开始的视频](quality.zh-CN.md#从一张图开始的视频)。
- **图片：** 也由 V3 来画，加上把 H3 变成图片模型的 LoRA（[图片](image.zh-CN.md)那一页会准备好）：

  ```bash
  python -m minimax_h3_mlx.image_cli --prompt 'A red fox in the snow.' --width 1024 --height 1024 --seed 7 --out fox.png \
    --p-image models/community/v3/p-image --checkpoint models/MiniMax-H3/FL2VA \
    --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
    --lora models/P-Image-OSS-LoRA-PEFT/p-image-oss-lora-peft.safetensors
  ```

  合并了 P-Image-OSS LoRA 的 W8A8 权重目录是用官方视频模型做的，不能和 V3 一起用。这个命令没有加[加速开关](p-image.md#speed-switches)（英文）。[图片编辑](image-edit.zh-CN.md)也换同样的文件夹。
- `--transformer` 和 `--w8a8-weights` 是一对：其中一个是转换来的模型，而另一个不是从同一个文件做的，引擎就会停下来。

## 测过什么

都在 M5 Ultra 256 GB 上，各跑一次：

- **纯文本：** 480x864，124 帧，8 次前向，每步 22.8 秒（不加 `--memory-limit-gb 32 --dit-resident-gb 24 --sdpa-serial-heads 0` 为 25.0 秒），2026-12-23。
- **从图片开始，FL2V 适配器三次前向对 Turbo v4 四次前向：** 864x480 与 480x864，124 帧，两张图片各两个种子，2026-12-25。
  和图片中人脸的相似度（SFace 余弦，整段平均）.556 .555 .720 .767 对 .538 .556 .699 .736；整段 36 到 41 秒对 43 到 44 秒。
  只有三次前向的视频加了 `--sharpen 0.15`；加了之后，清晰度和四次相比是 +15、+6、-2、+7 %（拉普拉斯方差除以亮度的方差）。两边的第一次前向都在长宽各三分之二的画布上，`--memory-limit-gb 16`，DiT 不留在内存，用的是 v0.4.0 之前的两个开发版本。
- **转换：** 用这个脚本从公布的文件做出整组，和我们之前用另一个工具做的、生成上述视频所用的那一组逐位相同（全部 2,051 个张量），2026-12-27。
- **图片，V3 对官方模型：** 每张图的秒数，两个模型各把七张图放在同一批跑，提示词和种子相同，2026-12-28。人像 2K 16.0 对 14.9，海报 5.7 对 5.5，多人合照 4.6 对 4.3，动漫 4.6 对 4.3，
  改一张图 16.3（其中 2.9 秒是只做一次的表）对 13.0，把人放到另一个地方 13.3 对 12.7，两张图合成一张 23.5 对 23.0。
  单独做一张 1344x768 会多约 2 秒。官方模型用的是 `scripts/build_p_image_w8a8.py` 做的那份合并权重目录（选用）。
  我们每张看过一次。两边的脸都画得好，只有两张图合成的那张，脸很小，两个模型都画坏了。
  V3 的毛病：合照该有四个人，只画了三个；繁体海报有一个字写成简体；把人放到图书馆的那张没有书架；只要换雨衣颜色的那张，画面也拉近了约 12%；另外做的一张店招牌（不在这七张里），最后一个字写错。
  这五处官方模型都画对了，但它那张合照的手糊掉了。
- **V3 对 Ref2VA，V3 作者的数字：** 六组视频由语言模型评分，平均 3.22 对 3.06（满分 5）；动作、画面与声音较好，
  与参考图的一致性（3.00 对 3.42）和稳定度（2.75 对 3.08）较低。
- **已知问题，不是只有 V3**：纯文字的视频里，成群的小亮点（例如萤火虫）可能变成规则的点状纹路；V3 和官方模型、两步和四步都出现过（864x480、5 秒，各三个种子），
  2026-12-27。换一个 seed 可能有用。目前排除了什么：见[排错](troubleshooting.zh-CN.md)
- 我们还没测：V3 和官方模型的视频比较，以及 V3 在 24 GB Mac 上的表现，视频和图片都没有。

---

← 上一步：[转换工具](conversion.zh-CN.md) · 下一步：[排错](troubleshooting.zh-CN.md) →
