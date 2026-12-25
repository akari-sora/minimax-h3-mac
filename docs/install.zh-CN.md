[首页](../README.zh-CN.md) / [入门](../README.zh-CN.md#任务) / 安装 · [English](install.md) · [繁體中文](install.zh-TW.md) · 简体中文 · [日本語](install.ja.md)

# 安装

本页命令都在仓库根目录运行。

在 24GB 内存的 Apple Silicon Mac 上生成 README 最上面那段狐狸视频。需要 Python 3.12，以及用来安装 ffmpeg 的
[Homebrew](https://brew.sh)。权重受 [MiniMax-H3 许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)约束，
下载前请先阅读。`hf auth login` 可以省略，登录后就不受匿名下载的速率限制。三个下载合计约 117 GB，其中 67 GB 是用来构建
4-bit 版本的 BF16 文本编码器；你自己构建的两个权重另外占空间。

**安装**

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

**MLX 和 mlx-vlm 版本。** `requirements.txt` 会安装 MLX 0.32.0 和 mlx-vlm 0.6.10，也就是这些页面上 M6 计时所用的版本。在 M6 上，MLX 0.32.5 慢了 12 %，
而且同一个种子会生成不同的画面（与 0.32.0 相比 PSNR 26 dB，见 [apple-m6-24gb.md](apple-m6-24gb.md)（英文））。文本编码器由 mlx-vlm 运行，
更新的版本还没有比较过。软件包本身接受这两者的更新版本（`pyproject.toml`）；如果你升级，时间和画面都会不同。

**许可**：先执行下面这行。它会列出许可的要点（排除的地区、第 V.4 条对产出的限制、AI 生成标识、不得冒充他人、商业产品
标注“MiniMax H3”、转交或让别人使用时的义务（第 III、IV、V 条）），请你输入 `accept` 同意，并把你同意的许可文本的 sha256 记在
`~/.config/minimax-h3-mlx/license-accepted.json`。AI 代理要等用户同意后，才改用 `--accept-license`；服务或 CI 代已同意
的用户执行时设 `MINIMAX_H3_ACCEPT_LICENSE=1`（或 `H3MAC_ACCEPT_LICENSE=1`）。下面构建权重的命令会检查同一份记录，
没有记录时会再问一次；`models/` 下已经有旧版构建的权重目录时，只列一次要点就继续。

```bash
python scripts/accept_license.py
```

**权重**：从官方来源下载固定版本（本仓库不镜像任何权重），再在你的 Mac 上构建一次 4-bit 文本编码器和 W8A8 DiT 权重：

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "FL2VA/*" --exclude "FL2VA/transformer/*" --local-dir models/MiniMax-H3
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora
python scripts/quantize_text_encoder.py --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit --bits 4 --group-size 64 --num-layers 50
python scripts/convert_int8_w8a8.py --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --out models/H3-W8A8-hadamard
```

**只有要用 `--preset clean-24gb` 才需要**（有人脸的视频，见[第一个视频](first-video.zh-CN.md#有人脸的视频)）：替它做声音的四步 LoRA，另外下载，约 0.8 GB。
`--exclude` 跳过同一份权重的另一个副本，引擎不会加载它：

```bash
hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc --exclude "turbo_lora.safetensors" \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

---

← 上一步：[选择 Mac](start.zh-CN.md) · 下一步：[第一个视频](first-video.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
