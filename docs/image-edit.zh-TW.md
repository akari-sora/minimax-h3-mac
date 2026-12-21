[首頁](../README.zh-TW.md) / [圖片](../README.zh-TW.md#任務) / 圖片編輯 · [English](image-edit.md) · 繁體中文 · [简体中文](image-edit.zh-CN.md)

# 圖片編輯

本頁指令都在儲存庫根目錄執行。

用 P-Image-OSS 編輯圖片：第 1 張是要編輯的圖，其餘最多 7 張是參考圖，提示詞以 `<Picture 2>`、`<Picture 3>` 等稱呼它們。
先準備好圖片權重（[圖片](image.zh-TW.md)）；完整的開關列表在 [docs/p-image.md](p-image.md#command-line)（英文）。

範例使用隨附的 MiniMax H3 AI 生成狐狸影片的首格，並沿用[安裝](install.zh-TW.md)時建立、尚未合併 LoRA 的 W8A8 權重檔。

```bash
mkdir -p out
ffmpeg -i examples/m6-24gb-fox-fast/fox-864x480-fast.mp4 -frames:v 1 out/fox.png
python -m minimax_h3_mlx.image_cli --prompt "Give the fox in <Picture 1> a red knitted scarf." --image out/fox.png \
  --width 2048 --height 2048 --seed 7 --out out/fox-scarf.png --json out/fox-scarf.json \
  --p-image models/P-Image-OSS --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --lora models/P-Image-OSS-LoRA-PEFT/p-image-oss-lora-peft.safetensors --w8a8-weights models/H3-W8A8-hadamard
```

- 加了 `--image` 時，提示詞會被包成 `Edit <Picture 1>. {prompt}`，除非它本來就以 `Edit <Picture N>` 開頭。每張圖加一次
  `--image`，1 到 8 張。
- 每張編輯用的圖會加上自己的潛空間列（縮到畫布面積），並為它 1 MP 的視覺副本加上約 980 個文字列，所以編輯比文字生成圖片
  慢：2048x2048 編輯一張圖，在 24GB 的 M6 上要 272.2 秒（預取重疊修正之前），在 M5 Ultra 上要 46.0 秒；M6 的峰值記憶體
  為 9.6 GB。
- `--extra-ref-max-pixels 1048576` 讓第 2 到 8 張圖在 VAE 裡最多 1 MP（第 1 張保持畫布面積）：在 M5 Ultra 上，兩張圖的
  2K 編輯從 85.3 秒變 59.3 秒，測試中肉眼看不出差異。
- 若 W8A8 權重檔已合併 P-Image-OSS LoRA，請將 `--w8a8-weights` 指向該目錄，並省略上面的 `--lora` 參數。

速度、與 diffusers 的一致性與範例編輯：[docs/p-image.md](p-image.md)（英文）。

---

← 上一步：[圖片](image.zh-TW.md) · 下一步：[滿精度（BF16）](bf16.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
