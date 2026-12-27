[首頁](../README.zh-TW.md) / [說明](../README.zh-TW.md#任務) / 致謝與授權 · [English](credits.md) · 繁體中文 · [简体中文](credits.zh-CN.md)

# 致謝與授權

> 本儲存庫是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork。
> 上游專案主要由 [Argus](https://github.com/lbx154/Argus) agent 打造，透過 MLX 權重串流在 Apple Silicon 上執行
> MiniMax-H3。這個 fork（`mac-m6` 分支）在 24GB Apple M6 Mac mini 上跑文字、關鍵影格與參考模式（參考模式請看[參考素材與延伸](references.zh-TW.md)的 Ref2VA
> 說明），並新增一條需主動開啟的兩步快速路徑、配音、對嘴到錄音，以及 P-Image-OSS 圖片。
> [滿精度路徑](bf16.zh-TW.md#滿精度路徑上游指南)是上游的指南，並持續更新。

# 模型與專案連結

- Argus Agent：<https://github.com/lbx154/Argus>
- 上游專案：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- MiniMax-H3 官方權重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus 校準 MLX INT8 DiT：<https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus 原生 MLX BF16 Turbo：<https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p，Ref2V Turbo 4-step v1.0 768p LoRA（參考模式影片可選用），以及 FL2V Turbo 4-step v1.3 768p LoRA（從首格或尾格圖片生成時可選用）：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始發布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路徑）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA（參考模式影片與配音的預設）：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- Pruna AI 的 P-Image-OSS（圖片）：<https://huggingface.co/PrunaAI/P-Image-OSS>，LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B（P-Image-OSS 文字編碼器的基礎）：<https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

## 連結模型的授權

本專案連到的每個 Hugging Face 儲存庫、用途與它宣告的授權。「HF 標籤」是 Hugging Face 在 2026-12-22（四個社群模型為 2026-12-27）回報的
`license` 欄位，原樣照抄（標籤是 `other` 時附上 `license_name`）；「無」表示沒有標籤或沒有檔案。「MiniMax 原文」是和
MiniMax-H3 一模一樣的 LICENSE 檔（sha256 `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`），也就是 `scripts/accept_license.py` 顯示的那份。這裡不鏡像任何檔案，
每一列都連到出處。

| 儲存庫 | 用途 | 使用的 revision | HF 標籤 | 授權檔 |
|---|---|---|---|---|
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 基礎模型：文字編碼器、VAE、transformer | `12253298` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, docs/QA-about-License.md |
| [water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8) | 校準 INT8 DiT | `70505b09` | `other` (minimax-h3-community-license) | LICENSE（MiniMax 原文） |
| [water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX) | 原生 MLX BF16 Turbo LoRA | `9771f9c6` | `apache-2.0`; 基礎模型 MiniMaxAI/MiniMax-H3 | 無 |
| [pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) | pDMD 2-NFE LoRA（快速路徑） | `3bc1bf12` | `apache-2.0`; 基礎模型 MiniMaxAI/MiniMax-H3 | 無 |
| [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) | Turbo LoRA 原始發布，在你的 Mac 上轉換 | `43a74557` | `apache-2.0`; 基礎模型 Comfy-Org/MiniMax-H3 | 無 |
| [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 768p Turbo；Ref2V Turbo 4-step v1.0 768p LoRA；FL2V Turbo 4-step v1.3 768p LoRA | `e6346777`, `ff0edf44` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, NOTICE |
| [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Ref2V Turbo 4-step v0.1 LoRA | `4b53a351` | `other`（minimax-h3-community-license-agreement；連到 MiniMax-H3 的 LICENSE） | 無 |
| [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) | P-Image-OSS 圖片模型 | `e6030847` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, LICENSE-APACHE, NOTICE |
| [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy) | P-Image-OSS LoRA | `177745a6` | `other` (minimax-h3-community-license-agreement) | LICENSE（MiniMax 原文）, LICENSE-APACHE, NOTICE |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | P-Image-OSS 文字編碼器的基礎；只有轉換社群的圖片文字編碼器時才下載 | `ebb281ec` | `apache-2.0` | 無 |
| [DataifyResearch/Minimax-h3_Singularity_V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3) | Singularity V3，可以自己選用並轉換的影片模型 | `6a071b1c` | 無 | LICENSE（MiniMax 原文）, NOTICE |
| [ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot) | 可以自己選用並轉換的影片文字編碼器 | `e8967f6a` | `apache-2.0` | 無 |
| [llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) | 上面那個文字編碼器的來源模型；只連結，不下載 | – | `apache-2.0` | 無 |
| [DreamFast/Qwen3-VL-4b-Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic) | 可以自己選用並轉換的圖片文字編碼器 | `d8af0c92` | `apache-2.0` | 無 |
| [pipenetwork/MiniMax-H3-MLX-4bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-4bit), [-6bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-6bit), [-8bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-8bit), [-bf16](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-bf16), [-f32](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-f32) | 上游的 MLX DiT 權重（資產目錄、上游上傳腳本） | 4bit `ca27876d`；其他未固定 | `other` (minimax-h3-community-license) | LICENSE（MiniMax 原文） |

標籤是各發布者自己宣告的。除了 MiniMax-H3 本身和各個 Qwen3-VL 模型，上表每個儲存庫的權重都衍生自 MiniMax-H3：我們把它們
當成 Model Derivatives（授權第 I.11 條），除了它們自己的標籤，也依 MiniMax 授權使用；見下方[授權](#授權)。

---

# 致謝

本專案的發展離不開以下專案與團隊的成果：

- **Argus**：自主完成本儲存庫大部分的程式碼適配、實驗、驗證與文件工作：<https://github.com/lbx154/Argus>
- **Argus-AiTeam**：本儲存庫的維護與 Apple Silicon 持續最佳化：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI**：MiniMax-H3 模型、架構及官方基礎權重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork**：MiniMax-H3 的早期 MLX 移植與社群基礎實作，為本儲存庫的 Mac 在地化工作提供了重要基礎：<https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI**：P-Image-OSS，圖片路徑執行的圖片模型：<https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org**：Ref2V Turbo v0.1 LoRA，參考模式影片與配音的預設：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V**：768p Turbo，參考模式影片可選用的 Ref2V Turbo 4-step v1.0 768p LoRA，以及從圖片生成時可選用的 FL2V Turbo 4-step v1.3 768p LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers**（P-Image-OSS 的參考 pipeline）與 **mlx-vlm**（MLX 版的 Qwen3-VL 文字編碼器）。

Powered by MiniMax H3.

---

# 授權

- **程式碼：** Apache-2.0，見 [LICENSE](../LICENSE)。上游程式碼由 Argus-AiTeam 及其貢獻者撰寫；這個 fork 新增、修改或刪除的
  每個檔案都列在 [MODIFICATIONS.md](../MODIFICATIONS.md)（英文）。
- **模型權重：** 本儲存庫不包含任何權重；每個連結都指向官方來源。MiniMax-H3 適用
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)；我們把該授權所定義的
  「Model Derivatives」（例如 INT8 DiT、Turbo 與 pDMD LoRA、你自行建構的 W8A8 權重檔）也當成適用這份授權，並另受其自身授權
  約束（例如 pDMD LoRA 標示為 Apache-2.0）。Pruna AI 的 P-Image-OSS 與 Ref2V Turbo LoRA（Comfy-Org v0.1、LightX2V v1.0 768p）和 LightX2V 的 FL2V Turbo LoRA 同樣適用這份
  MiniMax 授權；P-Image-OSS 的文字編碼器也以 Qwen3-VL-4B 為基礎，其中這些部分適用 Apache-2.0。MiniMax H3 社群授權只在其
  「Applicable Territory（適用地區）」內授予權利，不包含歐盟、英國、南韓與美國；在這些地區使用不在授權範圍內。授權附有
  可接受使用政策（Acceptable Use Policy）。下載前請先閱讀；義務摘要見下方。
- **輸出：** 可接受使用政策要求，在公開環境分享機器生成的內容時，必須清楚且顯著地揭露。本儲存庫中的每段影片與
  每張影格都由 MiniMax H3 以 AI 生成，圖片則由 P-Image-OSS 以 AI 生成。`generate.py --ai-label` 與
  `generate_image.py --ai-label` 還會把「AI-generated (MiniMax H3)」標記寫進檔案的中繼資料（預設關閉；畫面與聲音不變）。
  MP4 旁邊的 WAV 也會標記；使用 `--drive-audio` 時，那個 WAV 是你自己的錄音，所以不標記。
- 必要的聲明與出處標示見 [NOTICE](../NOTICE)。

**MiniMax H3 授權的義務**（摘要，以[英文全文](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)為準）。這份授權只在它的 Applicable Territory
（適用地區）內授予權利，也就是全世界扣掉歐盟、英國、南韓和美國；在這些地區使用不在授權範圍內。執行這些權重或分享
產出的人，同意下面幾點：

- **地區與產出（第 I.3、V.4 條）：** 不得在適用地區以外使用、重製、修改、散布或展示 MiniMax H3 Works 或它們的產出。
- **商業產品標示「MiniMax H3」（第 IV.2 條）；年營收超過 2,000 萬美元（第 IV.1 條）：** 使用 MiniMax H3 或 MiniMax H3 Works（含衍生模型）的商業產品或服務，介面上要顯著標示「MiniMax H3」。商業產品和服務的年營收超過 2,000 萬美元（或等值的其他貨幣）時，必須另外事先取得 MiniMax 的書面授權（聯絡 api@minimax.io）。
- **你讓誰使用（第 III.1、V.2 條）：** 把 MiniMax H3 Works 或包含它們的產品、服務給別人用之前，要先用可執行、至少和第 V 條及 Exhibit A 一樣嚴格的條款約束每一位接收者或使用者，並告知這些限制適用。凡是收到 MiniMax H3 Works，或使用你的相關產品、服務的第三方，都必須給他們一份這份授權合約。
- **讓別人用它生成的產品或服務（第 V.5 條）：** 提供給任何第三方的產品、服務或 Hosted Service，只要能用 MiniMax H3 或任何衍生模型生成產出，在開放之前和整個營運期間，必須實施、維持、測試並定期檢討合理且相稱的技術與組織防護措施，用來防止和減輕違反第 V 條或 Exhibit A 的存取、使用和產出；不得明知而停用、實質削弱這些措施或容許繞過；必須維持一個合理可及的管道讓人舉報疑似違規。收到善意舉報或實際得知違規時，必須盡快調查，並在能控制的範圍內採取合理步驟制止或減輕。
- **你交給別人的檔案（第 III.2、III.4 條）：** 改過的檔案必須有顯著的聲明，說明你改過。散布給第三方時（透過 Hosted Services 的除外），必須附上「NOTICE」文字檔，內容是：「MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」
- **不得改進其他模型（第 V.3 條）：** 不得用 MiniMax H3 Works 或它們的產出改進其他 AI 模型（MiniMax H3 和它的衍生模型除外）。
- **AI 生成標示（可接受使用政策第 12 條）：** 在任何公開場合分享的內容，必須清楚、顯著地標明是機器生成。
- **不得冒充他人（可接受使用政策第 13 條）：** 沒有本人同意、授權或合法權利，不得冒充他人。聲音參考、配音和對嘴
  很容易踩到這條：只用你有權使用的臉和聲音。

---

← 上一步：[排錯](troubleshooting.zh-TW.md)
