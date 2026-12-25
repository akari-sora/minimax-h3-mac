[首页](../README.zh-CN.md) / [视频模式](../README.zh-CN.md#任务) / 参考素材与续写 · [English](references.md) · [繁體中文](references.zh-TW.md) · 简体中文

# 参考素材与视频续写（Ref2VA）

本页命令都在仓库根目录运行。

参考模式（Ref2VA）运行 MiniMax 自己的 BF16 Ref2VA DiT（MiniMaxAI/MiniMax-H3 的 `Ref2VA/transformer`，66 GB），
逐个 block 流式加载，可以给参考图（`--ref-image`）、参考声音（`--ref-audio`）或参考视频，也可以续写一段视频
（`--context-video`）。它的文本编码器、VAE、tokenizer 和 processor 与 FL2VA 相同，所以 `--checkpoint` 仍指向 FL2VA
文件夹。默认的 turbo 适配器是 Comfy-Org 的 Ref2V Turbo 4-step v0.1。

> **已知问题：用默认的 v0.1 适配器时，Ref2VA 视频的主体可能横向漂移。** 在同一张图片、提示词和种子的 480×864 测试中，
> Comfy-Org v0.1 的水平位移为 −182 px，LightX2V v1.0 768p 为 −0.2 px（各一段视频）。参考素材、视频续写和录音对口型共用
> 这条路径。v0.1 仍是默认。v1.0 可选用，但有它自己的局限：我们的检查中，它有些视频的清晰度不达标；另外在两次各自独立的
> 864×480 开发测试（种子 11 和 12）中，要求安静环境音的视频被 Whisper 检测到疑似人声。想试的话，按
> [v1.0 说明](audio-jobs.md#ref2va-the-v10-768p-adapter)（英文）设置，并检查画面和声音。目前公开的 skill 也用 v0.1；配音只有声音，同样用 v0.1。

## 最小命令

完成[安装](install.zh-CN.md)后，另将 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的 `Ref2VA/transformer` 放在 `models/MiniMax-H3/` 下，将 [Comfy-Org v0.1 LoRA](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) 放在 `loras/`。请自备 `person.jpg` 和 `voice.wav`。LoRA 只需转换一次。

```bash
python scripts/convert_comfy_lora_to_mlx.py \
  --source loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors \
  --config models/MiniMax-H3/Ref2VA/transformer/config.json \
  --output-dir models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --source-repo Comfy-Org/MiniMax-H3
```

先生成视频，再用尾帧和原始参考图续写视频。引擎会参考最后 22 帧和最后一秒的声音，输出的新视频只包含续写的部分。

```bash
python scripts/generate.py 'The person in <Picture 1> waves and says "Hello!" in the voice of <Audio 1>.' \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3/Ref2VA/transformer \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --steps 5 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --ref-image person.jpg --ref-audio voice.wav --resolution 480x864 --duration 5 --output out.mp4

ffmpeg -sseof -1 -i out.mp4 -vf reverse -frames:v 1 out_last_frame.png
python scripts/generate.py 'The person in <Picture 1> smiles and lowers their hand, continuing from <Picture 2>.' \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3/Ref2VA/transformer \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --steps 5 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --ref-image person.jpg --ref-image out_last_frame.png --resolution 480x864 --duration 5 \
  --context-video out.mp4 --context-frames 22 --context-audio-frames 24 --output next.mp4
```

新的一段有自己的色调：第一帧可能偏亮，之后又比前一段暗几级。`--context-match-tone` 让开头 1.5 秒从最后一帧钉住的画面的亮度和颜色慢慢过渡，
接点就不会闪一下或变暗（CPU 0.3 秒，默认关闭；接点明显是换镜头时不处理）。

新的一段也比前一段软。`--sharpen 0.3` 在写 mp4 时补回一部分细节：三个接点之后的细节（拉普拉斯方差）从前一段的 0.52 到 0.57 变成 0.70 到 0.76，1:1 看没有光晕。

在 24GB 的 M6 上，480x864、5 秒、`--steps 5`（4 NFE）：一张参考图需 560 秒，参考图加参考声音 536 秒，续写一段视频
769-771 秒。每次运行、权重、参考视频和每项修复：[docs/apple-m6-24gb.md](apple-m6-24gb.md#ref2va-reference-pictures-videos-and-audio-and-continuing-a-clip)（英文）。录音驱动的视频走同一条路径：
[对口型](lip-sync.zh-CN.md)。

---

← 上一步：[关键帧](keyframes.zh-CN.md) · 下一步：[配音](voice.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
