[首頁](../README.zh-TW.md) / [滿精度與 INT8](../README.zh-TW.md#任務) / 社群模型 · [English](community-models.md) · 繁體中文 · [简体中文](community-models.zh-CN.md)

# 社群模型

本頁指令都在儲存庫根目錄執行。

有人把自己調整過的 H3 影片模型或文字編碼器，以 ComfyUI 用的檔案公開發布。這一頁說明怎麼在你的 Mac 上，把這樣的檔案轉成本引擎讀的資料夾。
我們不提供任何權重：你直接從作者那裡下載，`scripts/convert_community_model.py` 一邊下載、一邊檢查並轉換。

## 腳本認得的模型

| 名稱 | 是什麼 | 作者 | 作者公布的授權 |
|---|---|---|---|
| `singularity-v3` | [MiniMax-H3 Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3)，影片模型：MiniMax 的 Ref2VA 模型再訓練，其中 25 到 49 區塊的四個大投影換成 FL2VA 的 | DataifyResearch | 附 MiniMax H3 Community License，與 MiniMax 的原文相同（頁面上沒有授權標籤） |
| `qwen3-vl-32b-heretic` | [Qwen3-VL-32B Ultra Heretic for H3](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot)，影片用的文字編碼器：[llmfan46](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) 用 Heretic 這個工具修改過的 Qwen3-VL-32B-Instruct；改了什麼見該頁 | ethanfel | Apache-2.0 |
| `qwen3-vl-4b-heretic` | [Qwen3-VL-4B Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic)，用同一個工具修改的小模型；[P-Image-OSS](image.zh-TW.md) 的文字編碼器就是從這個小模型的原版來的 | DreamFast | Apache-2.0 |

`v3` 這一組就是以上三個。每個檔案都在腳本裡固定了 commit、大小與 sha256，`--list` 會列出來。

Singularity V3 衍生自 MiniMax-H3，所以和官方模型一樣適用 MiniMax H3 Community License，包括其中的適用地區與可接受使用政策；作者自己也這樣寫。
P-Image-OSS 和每一組都會用到的官方部分也是同一份授權。這支腳本和其他建構工具一樣，會先請你接受授權。見[致謝與授權](credits.zh-TW.md#授權)。

## 轉換

先完成[安裝](install.zh-TW.md)；圖片用的編碼器還需要 [P-Image-OSS](image.zh-TW.md)。先看一次數字，再轉換：

```bash
python scripts/convert_community_model.py v3 --dry-run
python scripts/convert_community_model.py v3
```

| 部分 | 下載 | 轉換後佔用 |
|---|---|---|
| 影片模型（`transformer`、`w8a8`） | 66.3 GB | 47.0 GB |
| 影片的文字編碼器（`text_encoder`） | 51.5 GB | 14.2 GB |
| 圖片的文字編碼器（`p-image`） | 8.9 GB，另外 8.9 GB 的 Qwen3-VL-4B-Instruct 用來比對 | 2.2 GB（試算顯示最多 2.5 GB），其餘是指向 P-Image-OSS 的連結 |

磁碟上只寫入結果，下載的檔案不保留（加上 `--keep-original DIR` 才保留，每個來源一個資料夾）。sha256 和公布的不同時，整個執行會停下，什麼都不改。
中斷過的話，再執行一次就會接著做還沒有的部分；做到一半的那個部分會從頭下載。網路慢時，可以先用 `hf download` 下載檔案，再把路徑交給它（只有 Qwen3-VL-4B-Instruct 一定由腳本下載）。
轉換用 CPU 執行，依計算大約需要 6 GB 記憶體。

某一部分想維持官方版本，或想用別的檔案：

```bash
python scripts/convert_community_model.py v3 --image-encoder official
python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors
python scripts/convert_community_model.py mine --dit hf:OWNER/NAME@COMMIT/FILE.safetensors
```

檔案必須是完整的 H3 影片模型、Qwen3-VL-32B 文字編碼器或 Qwen3-VL-4B 文字編碼器，精度為 BF16、FP16 或 FP32。
INT8、FP8、GGUF 檔和刪減過的模型會被拒絕，並說明原因。不在清單上的檔案，請先到它的頁面看授權：腳本無從得知。

結果放在 `models/community/<名稱>/`，每個資料夾裡有一份 `SOURCE.json`，寫明來源檔案、commit 與 sha256；`set.json` 則寫明這一組有哪些部分。

## 使用

和官方模型相比只換四個選項，其他照舊。純文字生成影片，搭配[安裝](install.zh-TW.md)最後一個指令下載的 Turbo v4 轉接器（0.8 GB）：

```bash
python scripts/generate.py 'A red fox trots through fresh snow at dawn, its breath steaming.' \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
  --text-encoder models/community/v3/text_encoder --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX --steps 9 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --resolution 864x480 --duration 5 --output out.mp4
```

- V3 來自 Ref2VA 模型，所以同樣兩個資料夾也能跑有參考素材的影片：把它們放進[參考素材與延伸](references.zh-TW.md)的指令，搭配那裡寫的 Ref2V 轉接器。
- `--transformer` 和 `--w8a8-weights` 一定要用同一個模型的。兩者不是同一組，或轉換後的模型沒有搭配它的權重檔時，引擎會拒絕執行。
- 圖片：`python -m minimax_h3_mlx.image_cli` 加上 `--p-image models/community/v3/p-image`。圖片模型本身仍是 P-Image-OSS。
- 轉接器都是用官方模型訓練的。搭配 V3 實際用過的是 8 次前向的 Turbo v4（`--steps 9`）和 4 次前向的 Ref2V 轉接器（`--steps 5`）；從圖片開始的影片所用的 3 次前向轉接器，在 V3 上比較過四對（見下）。

## 測過什麼

M5 Ultra 256 GB，各跑一次，2026-12-23 與 24 日，用 AI agent skill 的指令，加上 `--memory-limit-gb 32 --dit-resident-gb 24 --sdpa-serial-heads 0`：

| 用 V3 生成的影片 | 每步時間 |
|---|---|
| 一張參考圖，704x1280，124 幀，4 次前向 | 46.1 秒（不加這三個選項為 51.1 秒），整段 236 秒 |
| 純文字，480x864，124 幀，8 次前向 | 22.8 秒（不加為 25.0 秒） |

- 從圖片開始的影片，專用轉接器 3 次前向對 Turbo v4 的 4 次前向，864x480，124 幀，兩張圖片各兩個種子，2026-12-25：和圖片中人臉的相似度（SFace 餘弦，整段平均）
  .556 .555 .720 .767 對 .538 .556 .699 .736，清晰度 -2% 到 +15%，整段 36 到 41 秒對 43 到 44 秒。
  這幾支的第一次前向在 576x320，`--memory-limit-gb 16`，DiT 不留在記憶體，用的是 v0.4.0 之前的兩個開發版本。V3 和官方模型之間，沒有比較過從圖片開始的影片。
- 轉換：用這支腳本從公布的檔案算出四個區塊和兩個文字編碼器的部分資料列，和生成上述影片所用的權重逐位元相同（99 項比對）。
- **還沒測：V3 的畫面是否比官方模型好，以及 V3 在 24 GB Mac 上的表現。** V3 的作者用六組影片和 Ref2VA 比較，由語言模型評分：平均 3.22 對 3.06（滿分 5），
  動作、畫面與聲音較好，與參考圖的一致性（3.00 對 3.42）和穩定度（2.75 對 3.08）較差。這些是作者自己的數字。

---

← 上一步：[轉換工具](conversion.zh-TW.md) · 下一步：[排錯](troubleshooting.zh-TW.md) →
