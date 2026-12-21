[首頁](../README.zh-TW.md) / [圖片](../README.zh-TW.md#任務) / 圖片 · [English](image.md) · 繁體中文 · [简体中文](image.zh-CN.md)

# 圖片（P-Image-OSS）

### 用 P-Image-OSS 生成圖片

`python -m minimax_h3_mlx.image_cli` 在這個引擎上執行 Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)
（一個建立在 MiniMax-H3 之上的圖片模型）：文字生成圖片，以及用 1 到 8 張輸入圖片做編輯。一張 1024x1024 的圖片在
**M6 上要 27.4 秒**，在 **M5 Ultra 上要 6.1 秒**；2048x2048 則分別是 **79.8 秒**與 **17.4 秒**（合併的 W8A8 權重檔）。
在同一台 M5 Ultra 上，diffusers 跑 PyTorch（MPS、BF16）每張 1K 圖片要 5.6-5.9 秒（另需 17.7 秒載入），每張 2K
圖片要 22.3 秒。`--batch` 在同一個行程中跑多張圖片（批次中的一張 1K 圖片：3.7 秒），每張 PNG 都與單獨執行時逐位元組
相同。

![P-Image-OSS：文字生成圖片與編輯](img/p-image-samples.jpg)

<sub>由 P-Image-OSS 在這個引擎上以 AI 生成：雪地裡的狐狸（文字生成圖片）、同一隻狐狸圍上紅圍巾（編輯）、戴上第 4 張的帽子（兩張圖的編輯），以及那頂帽子（文字生成圖片）。</sub>

權重（只附官方連結；本儲存庫不鏡像任何權重）：

| 工作 | 權重 | 授權 |
|---|---|---|
| 圖片 | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) 與它在 [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy) 中的 LoRA，固定版本記錄在 `minimax_h3_mlx/p_image_assets.json`，以 `scripts/fetch_p_image.py` 下載（約 15 GB）；可選擇用 `scripts/build_p_image_w8a8.py` 建構合併的 W8A8 權重檔 | MiniMax H3 Community License；文字編碼器中的 Qwen3-VL-4B 部分為 Apache-2.0 |

開關、做法、品質檢查與每一項量測：[docs/audio-jobs.md](audio-jobs.md)、[docs/p-image.md](p-image.md)（英文），
以及效能頁 [docs/performance.zh-TW.md](performance.zh-TW.md)。

完成[安裝](install.zh-TW.md)後，在儲存庫根目錄執行以下指令一次，下載並驗證圖片權重，再轉換 LoRA。

```bash
python scripts/fetch_p_image.py --models models \
  --dit-config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json
```

---

← 上一步：[對嘴到錄音](lip-sync.zh-TW.md) · 下一步：[圖片編輯](image-edit.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
