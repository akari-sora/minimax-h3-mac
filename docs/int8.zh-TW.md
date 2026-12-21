[首頁](../README.zh-TW.md) / [滿精度與 INT8](../README.zh-TW.md#任務) / INT8 路線 · [English](int8.md) · 繁體中文 · [简体中文](int8.zh-CN.md)

# 更省空間、更快：Argus 校準 INT8 + 原生 MLX Turbo

本頁指令都在儲存庫根目錄執行。

除了[滿精度（BF16）](bf16.zh-TW.md)的原始 BF16 路線，本儲存庫還完整支援並實測了以下組合：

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

- **[點擊觀看或下載 INT8 + MLX Turbo 生成影片](../examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [查看六格預覽圖](../examples/int8-turbo-768x448/contact-sheet.jpg)
- [提示詞檔案](../examples/int8-turbo-768x448/prompt.txt)
- 影片 SHA256：`9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

輸出已通過 ffmpeg 完整影音解碼檢查；AAC 為 32kHz 雙聲道，且確實有聲音、非靜音。這個 INT8 是經過激活校準的品質候選，但量化本身並非數學上無損。

### 更多 INT8 + MLX Turbo 實測影片

- **[奶龍大戰貝利亞：點擊觀看或下載 480×864 直式影片](../examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [六格預覽圖](../examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [完整提示詞](../examples/nailong-vs-belial-480x864/prompt.txt)
- 設定：完整 BF16 Text Encoder、Argus INT8 DiT、原生 MLX BF16 Turbo、4 NFE、480×864、6.575 秒 H.264 + AAC
- SHA256：`9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

---

← 上一步：[滿精度（BF16）](bf16.zh-TW.md) · 下一步：[轉換工具](conversion.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
