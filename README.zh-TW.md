# MiniMax-H3 for Mac

[English](README.md) | 繁體中文 | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

在 Apple Silicon Mac 本機生成影片和立體聲。 [v0.4.0 發行說明](https://github.com/akari-sora/minimax-h3-mac/releases/tag/v0.4.0)

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="秋天森林裡的銀白色狐狸，24 GB Apple M6 以快速路徑生成"></a>
</p>

<p align="center"><sub>由 MiniMax H3 AI 生成 · 無聲預覽 · 864×480 · 5.17 秒<br>
<a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><strong>播放有聲影片</strong></a> · <a href="https://github.com/akari-sora/minimax-h3-mac/raw/refs/heads/mac-m6/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">下載立體聲 MP4</a> · <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">影片檔案頁</a> ·
<a href="examples/m6-24gb-fox-fast/SHA256SUMS">SHA-256</a></sub></p>

## 速度

| Mac | 場次 | 原始 4 步指令 | `fast-24gb`：快 | `clean-24gb`：臉乾淨 |
|---|---|---:|---:|---:|
| M6，24 GB | 2026-12-22，v0.3.0 | 427.8 秒 | **85.2 秒** (5.0×) | – |
| M6，24 GB | 2026-12-25，v0.4.0 | – | 84.5 秒 | **132 秒** |
| M5 Ultra，256 GB | 2026-12-22，v0.3.0 | 118.9 秒 | **18.2 秒** (6.5×) | – |
| M5 Ultra，256 GB | 2026-12-26，v0.4.0 | – | 19.1 秒 | **27.7 秒** |

每列一個場次，時間只能在同一列裡比；倍數是對同一列的原始指令。M5 Ultra 後一場較慢，v0.3.0 也是。時間是暖機一次後輪流跑三次的中位數，不開效能分析；狐狸影片：864×480，5.17 秒立體聲，seed 43。兩個預設組合都是有損的：種子相同，影片也和原始指令的不同。M1–M4 晶片和記憶體未滿 24 GB 的 Mac 尚無同條件實測。[原始時間、指令與雜湊](docs/fox-benchmark.md)（英文）

**與 [vpipe](https://github.com/tgo-app-dev/vpipe) 同機比較**：<!-- gen:compare-vpipe -->在一台 Apple M5 Ultra 上（256 GB；同一個提示詞、同一場次，各跑 3 次取中位數），我們 v0.3.0 的快速路徑（有損）18.19 秒；我們把 vpipe 的 pi-H3 圖改成這支影片的設定，不開 int8 開關（D）29.21 秒，打開（D8，在 M5 上是較接近的比較對象，vpipe 文件列為有損）23.12 秒。兩邊的權重和取樣器不同，畫面也就不同：[方法、記憶體與限制](docs/compare-vpipe.zh-TW.md)。<!-- /gen:compare-vpipe -->

## 開始之前

- **磁碟與記憶體：** 要下載約 117 GB（`clean-24gb` 再多 0.8 GB），並在本機建構兩個權重檔；在 24 GB 上量測，峰值約 10 GB（[選擇 Mac](docs/start.zh-TW.md)）。
- **模型授權：** 權重受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) 約束：它只在「Applicable Territory」（適用地區）內有效，適用地區不包括歐盟、英國、南韓與美國；公開分享的 AI 生成內容必須清楚標示。義務摘要見[授權](docs/credits.zh-TW.md#授權)。本儲存庫不含任何權重。
- **程式碼：** Apache-2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)、[相對上游的變更](MODIFICATIONS.md)，英文）。

## 快速上手：快速路徑

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

接著同意模型授權、下載權重並建構兩個權重檔（[安裝](docs/install.zh-TW.md)），再生成影片。比較快的預設組合：

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

它有時會在臉上留下小黑點和黑色筆畫。片子裡有人時用另一個，花的時間比較久，要多下載 0.8 GB（[什麼時候用哪一個](docs/first-video.zh-TW.md#有人臉的影片)）：

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

`--print-argv` 會印出預設組合的完整指令；快的那個寫在[第一支影片](docs/first-video.zh-TW.md)。從一張圖開始的片子要用[另一組參數](docs/quality.zh-TW.md#從一張圖開始的片子)。

## 整體架構

本儲存庫是引擎。另外兩個專案會用到它：

- **[ComfyUI 節點](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/README.zh-TW.md)**（GPL-3.0）：六個工作流，經由 skill 執行
- **[Agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)**（h3-colab-skill，MIT）：裝引擎與權重，用命令列、本機網頁或 AI agent 執行工作

[架構](docs/architecture.zh-TW.md)：從提示詞到影片的一張圖、每個模組一行說明、預設組合開了什麼。[腳本](scripts/README.md)（英文）。

## 任務

| 我想要 | 頁面 |
|---|---|
| 做出第一支影片 | [選擇 Mac](docs/start.zh-TW.md) → [安裝](docs/install.zh-TW.md) → [第一支影片](docs/first-video.zh-TW.md) · [連做幾支](docs/clip-worker.md)（英文） |
| 看數據 | [測速與方法](docs/bench-method.zh-TW.md) · [最佳化](docs/optimizations.zh-TW.md) · [品質](docs/quality.zh-TW.md) |
| 用關鍵影格、參考素材 | [關鍵影格](docs/keyframes.zh-TW.md) · [參考素材與延伸](docs/references.zh-TW.md)（已知問題：橫向漂移） · [24 GB 影片模式](docs/apple-m6-24gb.md)（英文） |
| 做配音、對嘴 | [配音](docs/voice.zh-TW.md) · [對嘴到錄音](docs/lip-sync.zh-TW.md) · [開關](docs/audio-jobs.md)（英文） |
| 生成或編輯圖片 | [圖片](docs/image.zh-TW.md) · [圖片編輯](docs/image-edit.zh-TW.md) · [開關](docs/p-image.md)（英文） |
| 跑滿精度、INT8、轉換 | [滿精度（BF16）](docs/bf16.zh-TW.md) · [INT8 路線](docs/int8.zh-TW.md) · [轉換工具](docs/conversion.zh-TW.md) · [社群模型](docs/community-models.zh-TW.md) |
| 解決問題、看致謝 | [排錯](docs/troubleshooting.zh-TW.md) · [致謝與授權](docs/credits.zh-TW.md) |

## 回報

[回報你的時間](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml) · [回報錯誤](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml)

## 關於這個 fork

這是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork，用 AI 程式
代理開發。它修正上游的關鍵影格模式，讓它在 24GB 上能跑，並新增快速路徑與上面其他任務。上游的指南：[滿精度（BF16）](docs/bf16.zh-TW.md)。舊連結：[已搬移的章節](docs/moved.zh-TW.md)。

**建立在這些成果之上：** MiniMax 的 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) ·
[Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) 的 MLX 權重串流執行環境 ·
[PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) 較早的 MLX 移植 ·
[water1234](https://huggingface.co/water1234) 的校準 INT8 DiT 與 MLX Turbo-v4 LoRA ·
[larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) 最初發布的 Turbo LoRA ·
[pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) 的 pDMD 2-NFE LoRA ·
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) 的 Ref2V Turbo v0.1 LoRA ·
[LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 的 768p Turbo、Ref2V Turbo v1.0 768p 與 FL2V Turbo v1.3 768p LoRA ·
Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)。授權與細節見 [NOTICE](NOTICE)。
