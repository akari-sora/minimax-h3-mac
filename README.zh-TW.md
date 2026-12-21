# 在 Mac 上執行 MiniMax-H3：24GB MacBook 跑滿精度，24GB Apple M6 跑兩步快速路徑

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文

> 本儲存庫是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork。
> 上游專案主要由 [Argus](https://github.com/lbx154/Argus) agent 打造，透過 MLX 權重串流在 Apple Silicon 上執行
> MiniMax-H3。這個 fork 新增：在 24GB Apple M6 Mac mini 上跑通所有模式，以及一條需主動開啟的兩步快速路徑（`mac-m6`
> 分支）。快速路徑一節以下是上游的指南，並持續更新。

## 新增：在 24GB Apple M6 上快 3.91x（快速路徑，需主動開啟）

![狐狸：原始設定與快速路徑，先後執行](docs/img/m6-fox-stock-vs-fast.webp)

<sub>由 MiniMax H3 以 AI 生成。相同提示詞與 seed。兩次執行是在同一台機器上先後進行的，不是同時執行。每個計時器以
40 倍速重播該次執行實測的總耗時。</sub>

在搭載 Apple M6、24GB 記憶體的 Mac mini 上，一段 864x480、5 秒、帶立體聲音訊的影片：狐狸提示詞
**只要 113.2 s，原本需 443.1 s**；語音提示詞 **只要 113.0 s，原本需
443.9 s**。每個數字是每個提示詞 3 次交錯執行的中位數（快取已暖，且與正式使用的工具一樣開著剖析器；不開剖析的檢查為 3.75x；同一預設組合的第一次執行要建立快取，約 118 秒）。峰值記憶體從 7.9-8.5 GB 降到
6.1 GB。

![總耗時：原始設定、先前的快速路徑與快速路徑](docs/img/perf-walltime.svg)

快在哪裡。每一項都是命令列開關，預設關閉：

- **兩步 pDMD 取樣**，取代 4 步的 Turbo-v4 LoRA。第一次前向在 448x256 的草稿畫布上執行，再上取樣。DiT 使用
  W8A8 權重（int8 權重與 int8 激活，經 Hadamard 旋轉）。
- **額外一步純音訊去噪**（`--audio-extra-steps 1 --audio-extra-context none`，約 5 秒）。它讓兩步取樣的語音達到原始設定的水準
  （seed 44 時持平，seed 43 時更高）：語音 DNSMOS OVRL 在 seed 44 為 2.84，原始設定 2.85；在 seed 43 為 3.10，原始設定
  2.62；不加這一步時是 2.36 / 2.33。SyncNet 量測的唇形同步不變。
- **位元完全相同的加速**，輸出 md5 相同：更快的文字編碼器串流、AdaLN 磁碟快取、五個支援 LoRA 的融合 Metal 核心、
  W8A8 下一個 block 預取，以及只載入解碼器並使用參數快取的 VAE。
- **int8 影片 VAE 解碼器**（`--video-vae-w8a8 all`）：-8.1 s，相對 bf16 的 PSNR 為 41.3 dB。

![音訊品質：DNSMOS SIG 與 OVRL](docs/img/perf-audio.svg)

完整的預設組合指令、權重（只附官方連結）、逐一開關的 A/B、各階段耗時、品質評判方法與限制，請見
**[docs/performance.zh-TW.md](docs/performance.zh-TW.md)**。全部數據都在一台裝置上量測，計時只用一個 seed；
原始路徑不變。

> **不用雲端 GPU，不用 80GB 顯示記憶體。** 這個專案讓一台 **24GB 記憶體的 Apple M4 Pro MacBook Pro**，透過 MLX 串流載入，直接執行 MiniMax-H3 原始 BF16 DiT、原始 BF16 Text Encoder，並生成帶立體聲音訊的 1344×768 影片。

## 在 24GB Apple M6 Mac mini 上跑通所有模式（`mac-m6` 分支）

| 文字生成影片 + 音訊 | 首影格 → 影片 + 音訊（I2VA） | 首尾影格 → 影片 + 音訊（FL2VA） |
|:---:|:---:|:---:|
| ![文字生成影片](docs/img/m6-24gb-fox-t2va.webp) | ![I2VA](docs/img/m6-24gb-fox-i2va.webp) | ![FL2VA](docs/img/m6-24gb-fox-fl2va.webp) |
| 8 NFE，650 秒，峰值 13.2GB | 4 NFE，392 秒，峰值 12.9GB | 4 NFE，415 秒，峰值 12.9GB |

768×448、24 FPS、5.17 秒立體聲，INT8 DiT + 原生 MLX Turbo，裝置是 Apple M6、24GB 記憶體的 Mac mini
（預覽為裁切後的無聲循環；[帶聲音的 MP4、提示詞與指令](examples/m6-24gb-fox/)為原尺寸）。
兩段關鍵影格影片用的首影格和尾影格，就是文字生成影片那段的第一個影格和最後一個影格：

![關鍵影格與生成影格](docs/img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>從左到右：作為首影格輸入的關鍵影格、生成的第 0 個影格（PSNR 30.0 dB）、生成的第 123 個影格（PSNR 31.3 dB）、作為尾影格輸入的關鍵影格。</sub>

這個分支讓關鍵影格（I2VA / FL2VA）能在 24GB 記憶體裡執行（原本跑不動），並新增參考圖、參考聲音、參考影片與影片續寫（Ref2VA），
同一個 INT8 配方比下面的 M4 Pro 快 2.1 倍（650 秒對 1,378 秒）：

![M6 上各模式的耗時與峰值記憶體](docs/img/m6-24gb-modes.svg)

實測資料、參數與每項修正：[docs/apple-m6-24gb.md](docs/apple-m6-24gb.md)（英文）。

**配音與鎖音**（開關選用）：32x32 畫面只出聲音的一句 5.1 秒台詞，可用參考錄音的音色；24 GB 的 M6 要 15.5 秒（原樣指令 64.3 秒），M5 Ultra 6.1 秒。以及聲音就是給定錄音、畫面跟著它生成的影片（SyncNet 位移 0）。開關、做法、時間與品質檢查：[docs/audio-jobs.md](docs/audio-jobs.md)（英文）。

## 已經實際跑通

我們在以下裝置上完成了端到端實測：

- **裝置**：MacBook Pro（Mac16,8）
- **晶片**：Apple M4 Pro，14 核心 CPU
- **統一記憶體**：24GB
- **DiT**：MiniMax-H3 上游原始 BF16，約 62GiB
- **Text Encoder**：上游原始 BF16 全精度權重
- **Turbo**：LightX2V MiniMax-H3-Turbo v1.0 4-step 768p，BF16
- **輸出**：1344×768、124 影格、24 FPS、5.17 秒立體聲音訊
- **總耗時**：**47 分 58.7 秒**
- **實測峰值記憶體 footprint**：約 **15.8GB**

### 實際生成效果

**提示詞：**

```text
A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement
```

- **[點擊觀看或下載 1344×768 生成影片](examples/bf16-turbo-768p/output-bf16-turbo-1344x768-5s.mp4)**
- [提示詞檔案](examples/bf16-turbo-768p/prompt.txt)
- 影片 SHA256：`b52a18e32f58fdfa387798e7cc1425bcb14f795797ec7168323b479e7bd49c85`

MP4 內已經包含 H.264 影片和 AAC 立體聲音訊，不需要另外下載 WAV。

---

## 這裡的「滿血」是什麼意思？

本專案支援兩條執行路線：

### 1. 原始 BF16 全精度路線

這是本 README 重點展示的路線：

- DiT 使用 MiniMax 官方發布的**原始 BF16 權重**；
- Text Encoder 使用上游**原始 BF16 權重**；
- Turbo LoRA 維持 BF16，不合併、不重新量化；
- VAE 使用上游原始權重；
- Attention 使用精確的 dense attention，沒有稀疏近似；
- 不跳過 DiT Block，不做低位元重建，不改變計算順序。

MiniMax-H3 的條件特徵讀取 `hidden_states[50]`，因此 Text Encoder 會嚴格執行模型實際需要的前 50 層，並回傳 final norm 之前的狀態。後 14 層本來就不屬於 H3 的條件計算路徑，繼續執行反而會改變模型輸入的語意。

### 2. 校準 INT8 路線

如果更在意磁碟用量和線性層速度，可以使用 Argus 校準 INT8 DiT：

- Text Encoder 預設仍可使用原始 BF16；
- DiT 切換為校準 INT8；
- Turbo 維持 BF16；
- 同樣支援低記憶體串流執行。

---

## 24GB Mac 為什麼裝得下 62GiB 的 BF16 模型？

關鍵不是把整個模型塞進記憶體，而是**只讓目前正在計算的權重常駐**。

### Text Encoder 串流載入

1. 暫時載入 BF16 Embedding，產生初始 hidden states；
2. 立即釋放 Embedding；
3. 使用一個可重複使用的 Decoder Layer 槽位；
4. 逐層載入並執行 H3 需要的 50 層；
5. 每層先以 `mx.eval()` 完成計算，再釋放權重；
6. 得到文字條件後，釋放整個 Text Encoder，再進入 DiT 階段。

### DiT 串流載入

原始 BF16 DiT 的 50 個主 Block 每個約 1.29GB。預設每次常駐兩個：

```text
1.72GB 靜態 DiT 權重
+ 2 × 1.29GB 目前的 BF16 Block
+ 目前的激活值、Attention workspace 與 Metal 緩衝區
```

Block 仍然嚴格依序執行。目前這一組計算並實體化（materialize）完成後，立即釋放，再載入下一組。模型總大小主要影響磁碟用量和讀取量，不再直接決定峰值統一記憶體。

---

# 完整部署教學：BF16 DiT + BF16 Encoder + 768p Turbo

## 1. 安裝環境

```bash
git clone https://github.com/Argus-AiTeam/minimax-h3-mac.git
cd minimax-h3-mac

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
```

安裝並登入 Hugging Face CLI：

```bash
pip install -U huggingface_hub
hf auth login
```

執行前需要閱讀並接受 [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)。

## 2. 下載官方基礎資產與 BF16 Text Encoder

```bash
mkdir -p models

hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/model_index.json" \
            "FL2VA/tokenizer/**" \
            "FL2VA/processor/**" \
            "FL2VA/text_encoder/**" \
            "FL2VA/video_vae/**" \
            "FL2VA/audio_vae/**" \
  --local-dir models/MiniMax-H3
```

這裡會下載 tokenizer、processor、原始 BF16 Text Encoder、Video VAE 和 Audio VAE。

## 3. 下載官方原始 BF16 DiT

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/transformer/**" \
  --local-dir models/MiniMax-H3
```

BF16 Transformer 大約佔用 62GiB 磁碟空間，但執行時不需要整個常駐記憶體。

## 4. 下載 LightX2V 768p BF16 Turbo

```bash
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --revision e6346777701aa2b64d42ed058cdd71ae00e7cd52 \
  --local-dir models/Minimax-h3-Turbo-v1.0-4step-768p-bf16
```

固定的檔案資訊：

- 大小：`1,383,677,808` bytes
- SHA256：`1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c`
- Rank：128
- Alpha：128（程式會自動從 safetensors metadata 讀取）
- 建議 NFE：4
- Video sigma shift：6
- Audio sigma shift：3

## 5. 先做最小冒煙測試

第一次執行建議先確認模型路徑、記憶體和 MP4 封裝全部正常：

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A red panda waves from a tiny stage" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 64x64 \
  --duration 1 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --output out/bf16-smoke.mp4
```

## 6. 正式生成 1344×768、5 秒影片

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 1344x768 \
  --duration 5 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --forward-profile-json profiles/bf16-turbo-1344x768-5s.json \
  --output out/bf16-turbo-1344x768-5s.mp4
```

### 參數重點

- `--steps 5`：5 個 sigma grid points，對應 **4 次 DiT forward / 4 NFE**；
- `--sigma-shift-video 6 --sigma-shift-audio 3`：LightX2V 768p Turbo 的發布設定；
- `--stream-block-group-size 2`：每次常駐兩個 BF16 DiT Block，約 2.58GB；
- `--no-block-cache`：關閉近似殘差快取，保留完整計算；
- `--memory-limit-gb 24`：針對這次 24GB M4 Pro 實測的設定；
- 不需要手動傳入 `--turbo-lora-alpha 128`，程式會讀取檔案 metadata；明確傳入也等效。

## 7. 背景執行與查看進度

背景執行：

```bash
nohup caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "你的提示詞" \
  ...其餘參數... \
  > generate.log 2>&1 &

echo $! > generate.pid
```

查看日誌：

```bash
tail -f generate.log
```

典型進度：

```text
text encoder: full-precision weights, streaming 50 layers
loaded 34 static tensors (1.72 GB, BF16/full-precision)
main blocks stream lazily in groups of 2
step 1/4 ...
step 2/4 ...
step 3/4 ...
step 4/4 ...
wrote ...mp4
```

驗證生成的檔案：

```bash
ffmpeg -v error -i out/bf16-turbo-1344x768-5s.mp4 -f null -
```

沒有輸出錯誤，即表示影片和音訊可以完整解碼。

---

# 24GB M4 Pro 實測效能

本次實測生成 1344×768、124 影格、24 FPS、5.17 秒立體聲音訊：

| 階段 | 實測耗時 |
|---|---:|
| BF16 Text Encoder | 30.5 秒 |
| DiT Step 1 | 610.7 秒 |
| DiT Step 2 | 599.9 秒 |
| DiT Step 3 | 593.0 秒 |
| DiT Step 4 | 600.9 秒 |
| 四次 DiT 合計 | 2,404.5 秒（40 分 4.5 秒） |
| Video VAE 解碼 | 427.4 秒（7 分 7.4 秒） |
| Audio VAE 解碼 | 1.8 秒 |
| MP4 封裝 | 2.1 秒 |
| **端到端總耗時** | **2,878.7 秒（47 分 58.7 秒）** |

其他資料：

- 平均每次 DiT forward：**601.1 秒**；
- 峰值記憶體 footprint：約 **15.8GB**；
- 最大 RSS：約 **6.9GB**，Metal/IOSurface 使用不同的系統記帳方式；
- Attention：約佔非重疊 profiling 時間的 **50.1%**；
- 線性投影：約佔 **29.6%**；
- 模型載入：僅約佔 **0.6%**；
- 輸出 MP4：1344×768 H.264 + 32kHz stereo AAC，已通過完整解碼驗證。

這表示 768p 下的主要瓶頸是 dense attention 和 BF16 線性計算，而不是磁碟載入。加大 Block group size 只能減少少量切換開銷，不會讓多個 Transformer Block 平行執行。

實際耗時會隨提示詞長度、晶片型號、溫度、SSD 和背景負載而變化。

---

# 更省空間、更快：Argus 校準 INT8 + 原生 MLX Turbo

除了上面的原始 BF16 路線，本儲存庫還完整支援並實測了以下組合：

- **DiT**：[`water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8`](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8)；
- **Turbo**：[`water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX`](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX)；
- **Text Encoder**：截斷到 H3 實際使用的前 50 層，並以 MLX 4-bit 逐層串流載入；
- **VAE、tokenizer 與 processor**：來自 MiniMax-H3 官方 FL2VA 資產。

這裡的 Turbo 是我們已經轉換、校驗並發布的 **BF16 原生 MLX 串流目錄**，不是執行時臨時轉換，也不會合併或重新量化進 INT8 DiT。它保留原始 Larry v4-step600 EMA 適配器的全部 518 個 BF16 tensor 和 259 對 LoRA，記錄 `alpha=rank`，並拆分為 53 個依元件載入的 shard。

## 1. 下載 Argus INT8 DiT 與原生 MLX Turbo

```bash
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8

hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

需要 Hugging Face 中繼站時，在指令前設定：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

INT8 DiT 使用 group-size 32 的 MLX affine INT8，共 254 個量化 Linear，另外 4 個敏感投影保留 BF16。模型有效檔案約 37.8GB（十進位），不含 Text Encoder 和 VAE。

## 2. 建構低記憶體 MLX 4-bit Text Encoder

如果還沒轉換 Text Encoder：

```bash
python scripts/quantize_text_encoder.py \
  --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit \
  --bits 4 \
  --group-size 64 \
  --num-layers 50
```

串流路徑只對目前提示詞實際用到的 embedding 列做反量化，然後逐層載入 50 個 Decoder Layer，不會展開整個量化詞表，也不會讓完整的 Text Encoder 常駐記憶體。

## 3. INT8 + 原生 MLX Turbo 正式生成指令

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

`--steps 9` 對應 8 次 DiT forward。原生 MLX Turbo 已記錄每個元件的 rank/alpha，因此**不要傳入** `--turbo-lora-alpha`；執行時 BF16 LoRA 更新會與 INT8 基座保持分離。

## 4. 24GB M4 Pro 實測結果

上述指令已在同一台 24GB M4 Pro MacBook Pro 上端到端跑通：

| 項目 | 實測結果 |
|---|---:|
| 解析度與影格數 | 768×448，124 影格，24 FPS |
| 影音長度 | 影片 5.1667 秒；立體聲音訊 5.152 秒 |
| Text Encoder | 23.4 秒 |
| AdaLN cache | 3.4 秒 |
| DiT | 8 NFE，平均 154.3 秒/NFE |
| **端到端總耗時** | **1,378.0 秒（約 23 分鐘）** |
| 最大 RSS | **約 12.0GB** |
| 輸出格式 | H.264 + 32kHz stereo AAC |

- **[點擊觀看或下載 INT8 + MLX Turbo 生成影片](examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [查看六格預覽圖](examples/int8-turbo-768x448/contact-sheet.jpg)
- [提示詞檔案](examples/int8-turbo-768x448/prompt.txt)
- 影片 SHA256：`9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

輸出已通過 ffmpeg 完整影音解碼檢查；AAC 為 32kHz 雙聲道，且確實有聲音、非靜音。這個 INT8 是經過激活校準的品質候選，但量化本身並非數學上無損。

### 更多 INT8 + MLX Turbo 實測影片

- **[奶龍大戰貝利亞：點擊觀看或下載 480×864 直式影片](examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [六格預覽圖](examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [完整提示詞](examples/nailong-vs-belial-480x864/prompt.txt)
- 設定：完整 BF16 Text Encoder、Argus INT8 DiT、原生 MLX BF16 Turbo、4 NFE、480×864、6.575 秒 H.264 + AAC
- SHA256：`9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

## 5. 可重現的 Turbo 轉換工具

通常直接下載上面的 `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` 即可。如果需要從 Larry 的原始發布重新驗證和打包：

```bash
python scripts/convert_turbo_lora_to_mlx.py \
  --source /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json \
  --output-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --source-repo larryvrh/MiniMax-H3-Turbo-Lora \
  --source-revision 43a74557ac3f6539db8e0f2a959d03feb7a81480
```

轉換只改變 MLX 的打包和索引配置，不改變 BF16 tensor 的數值。

---

# 模型與專案連結

- Argus Agent：<https://github.com/lbx154/Argus>
- 上游專案：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- MiniMax-H3 官方權重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus 校準 MLX INT8 DiT：<https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus 原生 MLX BF16 Turbo：<https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始發布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路徑）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>

---

# 致謝

本專案的發展離不開以下專案與團隊的成果：

- **Argus**：自主完成本儲存庫大部分的程式碼適配、實驗、驗證與文件工作：<https://github.com/lbx154/Argus>
- **Argus-AiTeam**：本儲存庫的維護與 Apple Silicon 持續最佳化：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI**：MiniMax-H3 模型、架構及官方基礎權重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork**：MiniMax-H3 的早期 MLX 移植與社群基礎實作，為本儲存庫的 Mac 在地化工作提供了重要基礎：<https://github.com/PipeNetwork/minimax-h3-mlx>

Powered by MiniMax H3.

---

## 重要說明

- MiniMax-H3 權重受其原始 License 約束；
- 1344×768、5 秒的生成在 24GB M4 Pro 上實測接近 48 分鐘，不是即時推論；
- 目前的開源路徑使用 dense attention，MiniMax 官方的稀疏 Attention 實作並未隨權重公開；
- 「滿血 BF16」指推論使用上游原始 BF16 DiT/Text Encoder 權重與完整的 H3 計算路徑，不代表改變或繞過上游模型本身的架構定義。

**現在，一台 24GB 的 MacBook Pro，也能在本機完整跑起 MiniMax-H3。**

---

# 授權

- **程式碼：** Apache-2.0，見 [LICENSE](LICENSE)。上游程式碼由 Argus-AiTeam 及其貢獻者撰寫；這個 fork 新增、修改或刪除的
  每個檔案都列在 [MODIFICATIONS.md](MODIFICATIONS.md)。
- **模型權重：** 本儲存庫不包含任何權重；每個連結都指向官方來源。MiniMax-H3 適用
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)；該授權所定義的
  「Model Derivatives」（例如 INT8 DiT、Turbo 與 pDMD LoRA、你自行建構的 W8A8 權重檔）也同樣適用，並另受其自身授權
  約束（例如 pDMD LoRA 標示為 Apache-2.0）。該授權只在其
  「Applicable Territory（適用地區）」內有效，不包含歐盟、英國、大韓民國與美國，並附有可接受使用政策（Acceptable
  Use Policy）。下載前請先閱讀。
- **輸出：** 可接受使用政策要求，在公開環境分享機器生成的內容時，必須清楚且顯著地揭露。本儲存庫中的每段影片與
  每張影格都由 MiniMax H3 以 AI 生成。
- 必要的聲明與出處標示見 [NOTICE](NOTICE)。
