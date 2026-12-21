[首頁](../README.zh-TW.md) / [圖片](../README.zh-TW.md#任務) / 圖片編輯 · [English](image-edit.md) · 繁體中文 · [简体中文](image-edit.zh-CN.md)

# 圖片編輯

本頁指令都在儲存庫根目錄執行。

用 P-Image-OSS 編輯圖片：第 1 張是要編輯的圖，其餘最多 7 張是參考圖，提示詞以 `<Picture 2>`、`<Picture 3>` 等稱呼它們。
先準備好圖片權重（[圖片](image.zh-TW.md)）；完整的開關列表在 [docs/p-image.md](p-image.md#command-line)（英文）。

```bash
python -m minimax_h3_mlx.image_cli --prompt "Give the fox in <Picture 1> a red knitted scarf." --image fox.png \
  --width 2048 --height 2048 --seed 7 --out out/fox-scarf.png --json out/fox-scarf.json \
  --p-image <P-Image-OSS> --checkpoint <MiniMax-H3/FL2VA> --transformer <INT8 FL2VA DiT> \
  --lora <P-Image LoRA, PEFT layout> --w8a8-weights <W8A8 store>
```

- 加了 `--image` 時，提示詞會被包成 `Edit <Picture 1>. {prompt}`，除非它本來就以 `Edit <Picture N>` 開頭。每張圖加一次
  `--image`，1 到 8 張。
- 每張編輯用的圖會加上自己的潛空間列（縮到畫布面積），並為它 1 MP 的視覺副本加上約 980 個文字列，所以編輯比文字生成圖片
  慢：2048x2048 編輯一張圖，在 24GB 的 M6 上要 272.2 秒（預取重疊修正之前），在 M5 Ultra 上要 46.0 秒；M6 的峰值記憶體
  為 9.6 GB。
- `--extra-ref-max-pixels 1048576` 讓第 2 到 8 張圖在 VAE 裡最多 1 MP（第 1 張保持畫布面積）：在 M5 Ultra 上，兩張圖的
  2K 編輯從 85.3 秒變 59.3 秒，測試中肉眼看不出差異。
- 合併過的 W8A8 權重檔不需要 `--lora`，給了也會拒絕。

速度、與 diffusers 的一致性與範例編輯：[docs/p-image.md](p-image.md)（英文）。

---

← 上一步：[圖片](image.zh-TW.md) · 下一步：[滿精度（BF16）](bf16.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
