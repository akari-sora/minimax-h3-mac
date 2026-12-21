[首頁](../README.zh-TW.md) / [入門](../README.zh-TW.md#任務) / 第一支影片 · [English](first-video.md) · 繁體中文 · [简体中文](first-video.zh-CN.md)

# 第一支影片

本頁指令都在儲存庫根目錄執行。

完成[安裝](install.zh-TW.md)後，一條指令就能做出 README 最上面那段狐狸影片：864x480、5.17 秒、立體聲、seed 43，輸出到
`out/fox-fast.mp4`。在 24GB 的 Apple M6 上要 91.5 秒，在 256GB 的 M5 Ultra 上要 25.10 秒（3 次的中位數，快取已暖；
[測速與方法](bench-method.zh-TW.md)）。這段影片由 MiniMax H3 以 AI 生成，分享時請註明。

[範例資料夾](../examples/m6-24gb-fox-fast/)（英文）裡有這段影片、同一 seed 的原始設定影片，以及它們的雜湊。

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、立體聲）：

<details open>
<summary>完整重現指令（狐狸提示詞，seed 43）</summary>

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
  --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16 --require-muxed-mp4
```

</details>

<details>
<summary>91.5 秒需要哪些參數、第一次執行、記憶體、ffmpeg</summary>

- 上面每個參數都在實測 91.5 秒的那幾次執行裡，只有 `--w8a8-fc2-split-k 2` 是之後才加的（mp4 與 WAV 相同，時間變化在每次
  執行的差異範圍內）。那幾次執行另外加了 `--forward-profile-json FILE`：對照的兩邊都開著剖析器。少一個參數，就不再是實測的那條指令。
- 這條指令就是[預設組合](optimizations.zh-TW.md#預設組合)（那裡依層分組列出參數），再加上 `--dit-cache-mb 6144`、以
  `--video-vae-w8a8 fused` 取代 `all`、`--w8a8-tile 128/64/4/2` 與 `--w8a8-fc2-split-k 2`。每個開關做什麼、省多少：
  [開關](optimizations.zh-TW.md#開關)。
- 第一次執行會在 `cache/` 建立 AdaLN 與 VAE 參數快取，多花約 5 秒。快取的鍵取決於預設組合，不取決於提示詞，所以之後的執行
  都是暖的。
- 峰值記憶體約 10 GB，大部分是 `--dit-cache-mb 6144` 的 6 GB 緩衝快取。不加這個參數是 6.1 GB，約慢 4 秒（一次執行）。
- ffmpeg 從 `PATH` 找；要用別的，加 `--ffmpeg /path/to/ffmpeg` 或設定 `MINIMAX_H3_FFMPEG`。
- 時間是在 864x480、5 秒下量的。要做自己的影片，換掉提示詞與 seed。

</details>

---

← 上一步：[安裝](install.zh-TW.md) · 下一步：[測速與方法](bench-method.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
