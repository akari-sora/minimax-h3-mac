[首頁](../README.zh-TW.md) / [滿精度與 INT8](../README.zh-TW.md#任務) / 轉換工具 · [English](conversion.md) · 繁體中文 · [简体中文](conversion.zh-CN.md)

# 轉換工具

本頁指令都在儲存庫根目錄執行。

每個建構或轉換權重的工具，以及它的指令在哪裡：

| 腳本 | 產出 | 指令 |
|---|---|---|
| `scripts/quantize_text_encoder.py` | 4-bit 串流文字編碼器 | [安裝](install.zh-TW.md)、[INT8 路線](int8.zh-TW.md#2-建構低記憶體-mlx-4-bit-text-encoder) |
| `scripts/convert_int8_w8a8.py` | 快速路徑的 W8A8 DiT 權重檔（也可從 Ref2VA DiT 建構） | [安裝](install.zh-TW.md) |
| `scripts/convert_comfy_lora_to_mlx.py` | 轉成引擎格式的 Ref2V Turbo 轉接器 | [參考素材與延伸](references.zh-TW.md) |
| `scripts/build_stream_quant.py` | 配音用的 4-bit Ref2VA DiT | [配音](voice.zh-TW.md) |
| `scripts/fetch_p_image.py`、`scripts/build_p_image_w8a8.py` | P-Image-OSS 權重與合併的 W8A8 權重檔 | [圖片](image.zh-TW.md) |
| `scripts/convert_community_model.py` | 別人為 ComfyUI 發布的影片模型或文字編碼器，例如 Singularity V3 | [社群模型](community-models.zh-TW.md) |
| `scripts/convert_turbo_lora_to_mlx.py` | 從原始版本轉出的原生 MLX Turbo-v4 轉接器 | 見下方 |

## 5. 可重現的 Turbo 轉換工具

通常直接下載 [INT8 路線](int8.zh-TW.md)裡的 `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` 即可。如果需要從 Larry 的原始發布重新驗證和打包：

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

← 上一步：[INT8 路線](int8.zh-TW.md) · 下一步：[社群模型](community-models.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
