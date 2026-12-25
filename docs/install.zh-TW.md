[首頁](../README.zh-TW.md) / [入門](../README.zh-TW.md#任務) / 安裝 · [English](install.md) · 繁體中文 · [简体中文](install.zh-CN.md) · [日本語](install.ja.md)

# 安裝

本頁指令都在儲存庫根目錄執行。

在 24GB 記憶體的 Apple Silicon Mac 上做出 README 最上面那段狐狸影片。需要 Python 3.12，以及用來安裝 ffmpeg 的
[Homebrew](https://brew.sh)。權重受 [MiniMax-H3 授權](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)約束，
下載前請先讀過。`hf auth login` 可省略，登入後就不受匿名下載的速率限制。三個下載合計約 117 GB，其中 67 GB 是用來建構
4-bit 版本的 BF16 文字編碼器；你自行建構的兩個權重檔另外佔空間。

**安裝**

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

**MLX 與 mlx-vlm 版本。** `requirements.txt` 會安裝 MLX 0.32.0 和 mlx-vlm 0.6.10，也就是這些頁面上 M6 計時所用的版本。在 M6 上，MLX 0.32.5 慢了 12 %，
而且同一個種子會產生不同的畫面（與 0.32.0 相比 PSNR 26 dB，見 [apple-m6-24gb.md](apple-m6-24gb.md)（英文））。文字編碼器由 mlx-vlm 執行，
更新的版本還沒有比較過。套件本身接受這兩者的更新版本（`pyproject.toml`）；如果你升級，時間和畫面都會不同。

**授權**：先執行下面這行。它會列出授權的重點（排除的地區、第 V.4 條對產出的限制、AI 生成標示、不得冒充他人、商業產品
標示「MiniMax H3」、轉交或讓別人使用時的義務（第 III、IV、V 條）），請你輸入 `accept` 同意，並把你同意的授權文字的 sha256 記在
`~/.config/minimax-h3-mlx/license-accepted.json`。AI 代理要等使用者同意後，才改用 `--accept-license`；服務或 CI 代已同意
的使用者執行時設 `MINIMAX_H3_ACCEPT_LICENSE=1`（或 `H3MAC_ACCEPT_LICENSE=1`）。下面建構權重檔的指令會檢查同一份紀錄，
沒有紀錄時會再問一次；`models/` 底下已經有舊版建好的權重檔時，只列一次重點就繼續。

```bash
python scripts/accept_license.py
```

**權重**：從官方來源下載固定版本（本儲存庫不鏡像任何權重），再在你的 Mac 上建構一次 4-bit 文字編碼器與 W8A8 DiT 權重檔：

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

**只有要用 `--preset clean-24gb` 才需要**（有人臉的影片，見[第一支影片](first-video.zh-TW.md#有人臉的影片)）：替它做聲音的四步 LoRA，另外下載，約 0.8 GB。
`--exclude` 略過同一份權重的另一個副本，引擎不會載入它：

```bash
hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc --exclude "turbo_lora.safetensors" \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

---

← 上一步：[選擇 Mac](start.zh-TW.md) · 下一步：[第一支影片](first-video.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
