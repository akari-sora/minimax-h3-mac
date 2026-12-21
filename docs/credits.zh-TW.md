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
- LightX2V Turbo v1.0 768p，以及 Ref2V Turbo 4-step v1.0 768p LoRA（參考模式影片可選用）：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始發布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路徑）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA（參考模式影片與配音的預設）：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- Pruna AI 的 P-Image-OSS（圖片）：<https://huggingface.co/PrunaAI/P-Image-OSS>，LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B（P-Image-OSS 文字編碼器的基礎）：<https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

---

# 致謝

本專案的發展離不開以下專案與團隊的成果：

- **Argus**：自主完成本儲存庫大部分的程式碼適配、實驗、驗證與文件工作：<https://github.com/lbx154/Argus>
- **Argus-AiTeam**：本儲存庫的維護與 Apple Silicon 持續最佳化：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI**：MiniMax-H3 模型、架構及官方基礎權重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork**：MiniMax-H3 的早期 MLX 移植與社群基礎實作，為本儲存庫的 Mac 在地化工作提供了重要基礎：<https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI**：P-Image-OSS，圖片路徑執行的圖片模型：<https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org**：Ref2V Turbo v0.1 LoRA，參考模式影片與配音的預設：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V**：768p Turbo，以及參考模式影片可選用的 Ref2V Turbo 4-step v1.0 768p LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers**（P-Image-OSS 的參考 pipeline）與 **mlx-vlm**（MLX 版的 Qwen3-VL 文字編碼器）。

Powered by MiniMax H3.

---

# 授權

- **程式碼：** Apache-2.0，見 [LICENSE](../LICENSE)。上游程式碼由 Argus-AiTeam 及其貢獻者撰寫；這個 fork 新增、修改或刪除的
  每個檔案都列在 [MODIFICATIONS.md](../MODIFICATIONS.md)（英文）。
- **模型權重：** 本儲存庫不包含任何權重；每個連結都指向官方來源。MiniMax-H3 適用
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)；該授權所定義的
  「Model Derivatives」（例如 INT8 DiT、Turbo 與 pDMD LoRA、你自行建構的 W8A8 權重檔）也同樣適用，並另受其自身授權
  約束（例如 pDMD LoRA 標示為 Apache-2.0）。Pruna AI 的 P-Image-OSS 與 Ref2V Turbo LoRA（Comfy-Org v0.1、LightX2V v1.0 768p）同樣適用這份
  MiniMax 授權；P-Image-OSS 的文字編碼器也以 Qwen3-VL-4B 為基礎，其中這些部分適用 Apache-2.0。該授權只在其
  「Applicable Territory（適用地區）」內有效，不包含歐盟、英國、大韓民國與美國，並附有可接受使用政策（Acceptable
  Use Policy）。下載前請先閱讀。
- **輸出：** 可接受使用政策要求，在公開環境分享機器生成的內容時，必須清楚且顯著地揭露。本儲存庫中的每段影片與
  每張影格都由 MiniMax H3 以 AI 生成，圖片則由 P-Image-OSS 以 AI 生成。
- 必要的聲明與出處標示見 [NOTICE](../NOTICE)。

---

← 上一步：[排錯](troubleshooting.zh-TW.md) · [排錯](troubleshooting.zh-TW.md)
