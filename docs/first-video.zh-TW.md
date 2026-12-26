[首頁](../README.zh-TW.md) / [入門](../README.zh-TW.md#任務) / 第一支影片 · [English](first-video.md) · 繁體中文 · [简体中文](first-video.zh-CN.md) · [日本語](first-video.ja.md)

# 第一支影片

本頁指令都在儲存庫根目錄執行。

完成[安裝](install.zh-TW.md)後，用下方指令就能生成首頁的狐狸影片。檔案會存到 `out/fox-fast.mp4`，使用 seed 43，
畫面為 864×480，含 5.17 秒立體聲。分享時請標明影片由 MiniMax H3 以 AI 生成。

[公開測速](fox-benchmark.md)（英文）先暖機一次之後的中位數：24 GB M6 是 85.2 秒，256 GB M5 Ultra 是 18.2 秒（v0.3.0）。
第一次執行會比較久，因為要建立兩個快取。

[範例資料夾](../examples/m6-24gb-fox-fast/)（英文）裡有這段影片、同一 seed 的原始設定影片，以及它們的雜湊。

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、立體聲）：

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

`--preset fast-24gb` 執行的正是下面的完整指令。你自己加的參數會取代預設組合裡的，加 `--print-argv` 則只印出完整指令、
不生成。這個預設組合只做這段影片的畫面大小與長度（864x480、5 秒、文字生成影片）；缺少模型資料夾時，它在載入任何東西之前
就停下，並印出補齊的指令。用 `pip install .` 安裝套件後，`minimax-h3-generate` 加上 `--models-dir /path/to/models`
在任何資料夾都能做同一件事。片子裡有人的話，另外有[第二個預設組合](#有人臉的影片)。

<details>
<summary>展開預設的完整指令（狐狸提示詞，seed 43）</summary>

```bash
mkdir -p out
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --seed 43 --output out/fox-fast.mp4 \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --w8a8-weights models/H3-W8A8-hadamard \
  --turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 1.0 --turbo-lora-alpha 128 \
  --profile quality --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6 \
  --draft-resolution 448x256 --draft-upsample bilinear --audio-extra-steps 1 --audio-extra-context none \
  --resolution 864x480 --duration 5 --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache \
  --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off --fc2-split-k 4 \
  --video-vae-dtype bfloat16 --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache \
  --video-vae-decode-overlap 32 --video-vae-tight-tiles --video-vae-w8a8 fused \
  --video-vae-decoder-only --video-vae-param-cache cache/vae-params \
  --text-encoder-fast-stream --adaln-disk-cache cache/adaln --lora-fused-qkv --sdpa-out-concat \
  --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal --w8a8-prefetch \
  --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16 --require-muxed-mp4 \
  --sdpa-serial-heads-min-rows 8000 --video-vae-no-block-eval --w8a8-fused-residual \
  --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --audio-fast-activation --stream-mux
```

</details>

<details>
<summary>測速設定、首次執行、記憶體與 ffmpeg</summary>

- 最後七個參數是不改輸出的開關：融合的 W8A8 收尾運算、影片解碼器不再每個 block 求值一次、短序列的注意力
  一次算完、音訊解碼器的激活函數改用 Metal 核心，以及邊解碼影片邊寫 MP4。
  它們只改變運算排程，MP4 與 WAV 和公開版本相同。在 M5 Ultra 上，預設組合還會加上
  `--sdpa-serial-heads 0`（所有注意力頭一次算完）和影片解碼器的三個開關 `--video-vae-gpu-post
  --video-vae-batch-tiles 4 --video-vae-one-pass-kernels`，輸出相同。在 M6 上則會加上影片解碼器的三個開關
  `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2
  --video-vae-gpu-post`：約快 1%（24GB 的 M6，84.57 -> 83.72 s，n=3），輸出檔案相同。`--print-argv` 會註明加了哪些。
  v0.2.0 的測速沒有這些開關。
  重現那些場次時，在預設組合後加上 `--sdpa-serial-heads-min-rows 0 --no-video-vae-no-block-eval
  --no-w8a8-fused-residual --no-w8a8-fused-swiglu-quant --no-w8a8-fused-adaln-quant --no-audio-fast-activation
  --no-stream-mux`（M5 Ultra 再加 `--sdpa-serial-heads 1 --no-video-vae-gpu-post
  --video-vae-batch-tiles 1 --no-video-vae-one-pass-kernels`，M6 再加 `--no-video-vae-one-pass-kernels
  --video-vae-gemm-tile off --no-video-vae-gpu-post`），或從展開的指令刪掉它們。各自省多少：[開關](optimizations.zh-TW.md#開關)。
- 在其他晶片上（包括 M6 Pro 和 M6 Max），影片解碼器的這些開關預設關閉，預設組合也不會加上。用途見[開關](optimizations.zh-TW.md#開關)。
- 只有我們量測過的晶片才會加上專屬參數，目前只有 M5 Ultra 和 M6 有。在其他 Mac 上，可以自己試
  `--preset fast-24gb --sdpa-serial-heads 0` 並比較耗時，兩種設定的 MP4 與 WAV 都相同。你自己加的參數一律優先於預設
  組合，包括 `--sdpa-serial-heads 1`。
- 要重現 v0.2.0 的測速，請在展開的指令加上 `--forward-profile-json out/fox-fast.profile.json`。M6 當時還少了
  `--w8a8-fc2-split-k 2`，重現該場次時要移除。M5 Ultra 保留這項參數。M6 補測時，兩種設定的 MP4 與 WAV
  完全相同，耗時差在逐次波動範圍內。
- 這條指令就是[預設組合](optimizations.zh-TW.md#預設組合)（那裡依層分組列出參數），再加上 `--dit-cache-mb 6144`、以
  `--video-vae-w8a8 fused` 取代 `all`、`--w8a8-tile 128/64/4/2` 與 `--w8a8-fc2-split-k 2`。每個開關做什麼、省多少：
  [開關](optimizations.zh-TW.md#開關)。
- 第一次執行會在 `cache/` 建立 AdaLN 和 VAE 參數快取。耗時依機器和快取狀態而異。之後使用相同設定時，
  即使換提示詞也能沿用。
- 峰值記憶體約 10 GB，大部分是 `--dit-cache-mb 6144` 的 6 GB 緩衝快取。不加這個參數是 6.1 GB，約慢 4 秒（一次執行）。
- ffmpeg 從 `PATH` 找；要用別的，加 `--ffmpeg /path/to/ffmpeg` 或設定 `MINIMAX_H3_FFMPEG`。
- 時間是在 864x480、5 秒下量的。要做自己的影片，換掉提示詞與 seed。

</details>

## 有人臉的影片

`fast-24gb` 是比較快的預設組合。它有時會在臉上留下像痣一樣的小黑點或黑色筆畫，聲音底下也有低沉的轟聲。片子裡有人時，用 `clean-24gb`：

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

做出來的畫面大小和長度一樣（864x480、5 秒、文字生成影片），花的時間比較久。差別是：兩步都在全尺寸上算，兩步 LoRA 只用 0.7 的強度，
聲音先由四步 LoRA 做好；其他都和 `fast-24gb` 相同。這個四步 LoRA 要另外下載，約 0.8 GB（[安裝](install.zh-TW.md)）。

一支片子在 24 GB M6 上花 132 秒，在 256 GB M5 Ultra 上花 27.7 秒（三次的中位數；輪流跑的 `fast-24gb` 是 84.5 秒和 19.1 秒）。
第一支還要建快取給之後的片子用，花 140 秒和 31.7 秒。記憶體用量的峰值，M6 是 9.6 GB，M5 Ultra 是 9.4 GB。
這次量的那天，M5 Ultra 比量出上面 18.2 秒的那一場慢，原因不明。同一天在同一台上輪流跑 v0.3.0 和 v0.4.0，時間差不多：18.9 到 20.1 秒，和 18.8 到 19.9 秒。
比較過哪些片子、黑點從哪裡來：[品質](quality.zh-TW.md#臉上的黑點和筆畫)。

兩個預設組合都只從文字生成影片。從一張圖開始的片子要用另一組參數，因為兩步 LoRA 會畫成另一個人：
[從一張圖開始的片子](quality.zh-TW.md#從一張圖開始的片子)。

---

← 上一步：[安裝](install.zh-TW.md) · 下一步：[測速與方法](bench-method.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
