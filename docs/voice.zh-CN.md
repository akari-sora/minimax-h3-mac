[首页](../README.zh-CN.md) / [配音与对口型](../README.zh-CN.md#任务) / 配音 · [English](voice.md) · [繁體中文](voice.zh-TW.md) · 简体中文

# 配音

### 配音

`--audio-only` 只生成 Ref2VA 视频的声音，画面为 32x32，输出 WAV。单独使用 `--ref-audio` 时，可用最多三段参考录音的
音色。使用 4-bit 的 Ref2VA DiT（由 `scripts/build_stream_quant.py` 逐个分片构建）并让其 block 常驻内存
（`--dit-resident-gb`），一句 5.1 秒的台词在 **24 GB 的 M6 上需 15.45 秒**（原样命令 64.3-64.7 秒；峰值约 12.7 GB），
**在 M5 Ultra 上需 6.1 秒**（原样命令 32.4 秒）。在四种音色上，4-bit DiT 的得分与 BF16 相当（字错误率 0，DNSMOS SIG
均值 3.26 对 3.27），但音色略有变化（与同一种子下 BF16 台词的说话人相似度为 0.91，一句台词）。`scripts/generate_worker.py`
在一个进程里运行多句台词：五句一批在 M5 Ultra 上少用 14 % 的时间，每个 WAV 都与单独运行的结果完全相同。视频也可以这样运行：
[在常驻进程中生成视频](clip-worker.md)（英文）。

权重（只附官方链接；本仓库不镜像任何权重）：

| 任务 | 权重 | 许可证 |
|---|---|---|
| 配音、对口型 | MiniMax-H3 Ref2VA transformer（[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)）与一个用 `scripts/convert_comfy_lora_to_mlx.py` 转换的 Ref2V Turbo 4-step LoRA：默认是 Comfy-Org 的 v0.1（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a)）；视频也可选用 LightX2V 的 v1.0 768p（[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)）；自己用 `scripts/build_stream_quant.py` 构建的 4-bit 权重目录（约 25 GB），或用 `scripts/convert_int8_w8a8.py` 构建的 W8A8 权重目录（约 18 GB） | MiniMax H3 Community License |

完整命令和提示词格式见[配音示例](audio-jobs.md#voice-line-recipe)（英文）。

---

← 上一步：[参考素材与续写](references.zh-CN.md) · 下一步：[对口型](lip-sync.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
