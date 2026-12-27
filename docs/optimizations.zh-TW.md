[首頁](../README.zh-TW.md) / [測速](../README.zh-TW.md#任務) / 最佳化 · [English](optimizations.md) · 繁體中文 · [简体中文](optimizations.zh-CN.md)

# 最佳化：速度從哪裡來

本頁指令都在儲存庫根目錄執行。

### 4.82x 從哪裡來

在 v0.1.0 的[對照場次](bench-method.zh-TW.md#同一工作階段的對照2026-12-21)（24GB M6）中，原始指令 441.3 秒，快速路徑用預設 GEMM tile 為 94.3 秒，加上
`--w8a8-tile 128/64/4/2` 為 91.5 秒。[目前的時間](fox-benchmark.md)（英文）。下面每一項都是命令列開關，預設關閉。依它們對輸出的影響，分成三組：

| 組別 | 開關 | 輸出 | 量測 |
|---|---|---|---|
| **位元完全相同的工程改進** | 更快的文字編碼器串流、AdaLN 磁碟快取、五個支援 LoRA 的融合 Metal 核心、W8A8 路徑的排程（下一個 block 預取、所有投影共用一個 int8 GEMM tile；W8A8 權重本身在下一列）、只載入解碼器並使用參數快取的 VAE、DiT 緩衝快取 | 開與不開，mp4 與 WAV 都相同（md5），同一 seed | GEMM tile 在同一工作階段：94.3 → 91.5 秒（各 3 次）；其餘是兩步路徑上各跑一次的 A/B（[開關表](optimizations.zh-TW.md#開關)） |
| **近似，對照同一個模型評判** | W8A8 DiT 權重（int8 權重與 int8 激活，經 Hadamard 旋轉）、int8 影片 VAE 解碼器、較緊的 VAE 解碼 tile | 輸出會變，但在[設定的門檻](quality.zh-TW.md#如何評判品質)內：W8A8 DiT 對反量化 DiT，狐狸的銳利度 1.00x、動態 1.01x；融合 int8 解碼器對 bf16 的原始影格 PSNR 為 51.9 dB；VAE 解碼 tile 沒有單獨的數字 | int8 解碼器是各跑一次的 A/B（[開關表](optimizations.zh-TW.md#開關)）；W8A8 DiT 與 VAE 解碼 tile 沒有單獨計時 |
| **需主動開啟的取樣改變** | 以 pDMD 2-NFE LoRA 取代 4 步 Turbo-v4 LoRA，兩次前向的第一次在 448x256 草稿畫布上，再加一步純音訊去噪（`--audio-extra-steps 1 --audio-extra-context none`） | 同一 seed 下是另一段影片（見上圖），以模型分數（每個 seed 各一次）與肉眼評判：語音 DNSMOS OVRL 在 seed 44 為 2.84（原始設定 2.85），seed 43 為 3.10（原始設定 2.62），不加音訊步時為 2.36 / 2.33；SyncNet 偏移不變（-1 格），唇形同步沒有變差 | 音訊步：+5.0 秒（一次）；兩步取樣沒有和其他組分開計時 |

4.82x 在這三組之間怎麼分（例如原始 4 步指令加上位元相同的開關，對照原始指令）還沒量測，所以這裡不給比例。

![音訊品質：DNSMOS SIG 與 OVRL](img/perf-audio.svg)

以下依序是[各階段耗時](#時間花在哪裡)、[完整的預設組合指令與權重](#預設組合)（只附官方連結）、[逐一開關的 A/B](#開關)。
品質評判方法見[品質檢查](quality.zh-TW.md#如何評判品質)，計時方法與限制見[測速與方法](bench-method.zh-TW.md#方法)。
計時只用一個 seed；原始路徑不變。

## 快速路徑是什麼

快速路徑分三層：

1. **兩步 pDMD 取樣。** 以 pDMD 2-NFE LoRA 取代 Turbo-v4 LoRA，DiT 前向從四次減為兩次。第一次前向在
   448x256 的小畫布上執行，再上取樣到完整尺寸。DiT 使用 W8A8 權重（int8 權重與 int8 激活，經 Hadamard 旋轉）。
2. **額外一步純音訊去噪。** 約 5 秒的代價，讓兩步取樣的語音達到原始設定的水準（seed 44 時持平，seed 43 時更高）。
3. **位元完全相同的加速，以及 int8 VAE 解碼器。** 這些加速的輸出 md5 相同。int8 解碼器相對 bf16 解碼器的
   PSNR 為 41.3 dB。

| 設定 | 狐狸 | 語音 | 峰值記憶體 |
|---|---:|---:|---:|
| 原始設定：Turbo-v4 LoRA、4 NFE、INT8 DiT（較早的工作階段） | 442.5 s | 443.2 s | 8.3 GB |
| 先前的快速路徑：pDMD 2 NFE + W8A8 + 448x256 草稿 + 緊湊 VAE 分塊 | 144.3 s | 144.8 s | 8.2-8.4 GB |
| 快速路徑：上一列 + 全部開關 + 純音訊去噪步（快取已暖） | 113.30, 113.24, 113.22 s | 112.82, 113.02, 113.12 s | 6.1 GB |
| 快速路徑，冷啟動的第一次執行（一次性建立 AdaLN 與 VAE 參數快取） | 約 118.3 s（3.74x） | 約 118.3 s（3.75x） | 6.1 GB |
| 原始設定，不開剖析的檢查，n=1 | 429.17 s | | |
| 快速路徑，不開剖析的檢查，n=1 | 114.36 s（3.75x） | | |
| 與快速路徑交錯執行的原始設定（對照組） | 445.65, 443.10, 442.94 s | 448.13, 443.13, 443.90 s | 7.9-8.5 GB |

加速倍數比較的是快速路徑與在同一工作階段中交錯執行的原始設定：每個提示詞 n = 3，摘要中列出中位數。
逐對比較的倍數為 3.91x 到 3.93x（狐狸）與 3.92x 到 3.97x（語音）；最慢的快速路徑對上最快的對照組，仍有 3.909x 與 3.917x。
其餘各列是同一台機器上先前工作階段的單次執行，引擎參數相同。若對比 [apple-m6-24gb.md](apple-m6-24gb.md)（英文） 中較舊的
480 s 原始 4-NFE 執行（較早的引擎、seed 42），快速路徑是 4.24x；[同一工作階段的對照](bench-method.zh-TW.md#同一工作階段的對照2026-12-21)才是較公平的比較。

## 時間花在哪裡

![各階段耗時：先前的快速路徑與快速路徑](img/perf-breakdown.svg)

兩步路徑的耗時主要來自一次全畫布 DiT 前向（57 s）與影片 VAE 解碼（28 s）。在快速路徑中，位元完全相同的開關
省掉了大部分文字編碼器時間（8.4 降到 2.1 s）與 AdaLN 快取建構（3.0 s，快取已暖時降到 0）。融合核心與預取讓兩次
DiT 前向少了 16 s，int8 解碼器讓 VAE 解碼少了 9 s。純音訊去噪步增加 4.9 s。

## 預設組合

權重一律取自官方來源（本儲存庫不鏡像任何權重）：

| 資產 | 來源 |
|---|---|
| MiniMax-H3 FL2VA checkpoint（VAE、文字編碼器、tokenizer） | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| INT8 DiT | [water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8) |
| 4-bit 串流文字編碼器 | 以 `scripts/quantize_text_encoder.py` 在本機建構（[INT8 路線](int8.zh-TW.md#2-建構低記憶體-mlx-4-bit-text-encoder)） |
| pDMD 2-NFE LoRA | [pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora)，revision `3bc1bf125da7`，`lora_model_0.safetensors`，sha256 `3179e630c3fbd96b9ad7aec3a54fe23fa0ddc63e4afb64607f10cdb3d05c862a` |
| W8A8 DiT 權重檔 | 以 `scripts/convert_int8_w8a8.py` 從 INT8 DiT 在本機建構（見下方） |

```bash
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora

# 每個 block 的四個大型投影轉成 int8 權重，並以 block-Hadamard 矩陣旋轉；
# 一次串流一個 block（峰值約 3 GB），並寫出記錄每個 sha256 的 manifest
python scripts/convert_int8_w8a8.py \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 --out models/H3-W8A8-hadamard
```

完整指令依層分組。參數與實測執行相同，但省略了 `--forward-profile-json` 與 ffmpeg 路徑，也縮短了路徑：

```bash
PROMPT="$(cat examples/int8-turbo-768x448/prompt.txt)"

BASE=(--checkpoint models/MiniMax-H3/FL2VA
      --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8
      --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit
      --profile quality --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache
      --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off
      --video-vae-dtype bfloat16 --require-muxed-mp4
      --resolution 864x480 --duration 5 --seed 43)

# 1. 兩步 pDMD：在 448x256 上打草稿、W8A8 DiT、響度、VAE 解碼設定
PDMD=(--turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 1.0 --turbo-lora-alpha 128
      --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6
      --draft-resolution 448x256 --draft-upsample bilinear
      --w8a8-weights models/H3-W8A8-hadamard --fc2-split-k 4 --audio-loudness-lufs -16
      --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache
      --video-vae-decode-overlap 32 --video-vae-tight-tiles)

# 2. 額外一次純音訊去噪前向，不含影片列
AUDIO=(--audio-extra-steps 1 --audio-extra-context none)

# 3. 位元完全相同的加速，再加上 int8 VAE 解碼器
SAME=(--text-encoder-fast-stream --adaln-disk-cache cache/adaln
      --lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal
      --w8a8-prefetch --video-vae-decoder-only --video-vae-param-cache cache/vae-params)
VAE8=(--video-vae-w8a8 all)

python scripts/generate.py "$PROMPT" "${BASE[@]}" "${PDMD[@]}" "${AUDIO[@]}" "${SAME[@]}" "${VAE8[@]}" \
  --output out/fox-fast.mp4
```

兩個快取資料夾在第一次執行時建立，那次約多花 5.1 秒（總計約 118.3 秒）。快取鍵取決於預設組合而非提示詞，
所以同一預設組合之後的每次執行都是快取已暖的狀態，就像上面的耗時。
`--forward-profile-json FILE` 會寫出圖表所用的階段剖析資料。

`--audio-loudness-lufs -16` 對整條音軌套用一個固定增益，並壓在真實峰值不超過 -1 dBTP 的範圍內。很小聲的音軌需要很大的增益，
底噪也會跟著提高同樣的幅度。`--audio-loudness-max-gain-db 20` 限制這個增益；影片聲音會停在目標以下，記錄那一行會寫明
受到上限限制。不加這個參數就沒有上限。三支未使用這個 LoRA 的小聲影片（解碼後 -44 到 -55 LUFS）原本會提高 28 到 34 dB，
5 kHz 以上的底噪變成 -37 到 -45 dBFS；上限設 20 dB 時，底噪是 -46 到 -58 dBFS，影片響度停在 -24 到 -35 LUFS
（由完成的音軌計算；底噪取每 50 毫秒音量的第 10 百分位）。

**更快的預設組合。** 再加上 `--dit-cache-mb 6144`，並把 `--video-vae-w8a8 all` 換成 `--video-vae-w8a8 fused`，狐狸提示詞約
104 秒（開剖析 104.14 s，約 4.25x；不開剖析 104.84 s 與 106.49 s，約 4.06x），峰值記憶體約 10 GB，而非 6.1 GB。
這是 n = 1，不屬於 n = 3 的加速倍數。

## 開關

![狐狸提示詞上逐一開關的 A/B](img/perf-switches.svg)

前五列各自是單一開關對比先前的快速路徑（144.67 s，狐狸，各執行一次）。五個一起開啟時降到 110.64 s，比各自效果
的總和再多省 5.5 s。只載入解碼器那一列是對比五個一起開啟的結果，兩列音訊則對比它前一次執行，都在第二個工作階段量測。最後兩列對比快速路徑，各執行一次，在第三個工作階段量測。

| 參數 | 作用 | 狐狸總耗時 | 輸出 |
|---|---|---:|---|
| `--text-encoder-fast-stream` | MLX 延遲載入，加上非同步預讀後續的文字編碼器層（相同位元組、相同計算圖） | -5.4 s（文字編碼器含載入約 3 s） | md5 相同 |
| `--adaln-disk-cache DIR` | 將精確的 AdaLN 調變表存到磁碟，以 DiT 權重、LoRA 與 timestep 表為鍵，並重新載入 | 快取已暖 -3.1 s（建立快取的冷啟動那次 +3.4 s） | md5 相同 |
| `--lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal` | 五個支援 LoRA 的融合 Metal 核心：q/k/v LoRA 加法 + q/k RMSNorm + RoPE + SDPA 版面配置一次完成；各 head 輸出直接寫入輸出投影的版面配置；SwiGLU 連同其 LoRA delta；兩個門控殘差連同 LoRA delta；AdaLN gather + affine | -6.8 s | md5 相同 |
| `--w8a8-prefetch` | 在目前 block 計算時，預先載入下一個 block 轉換好的 W8A8 投影 | -5.1 s | md5 相同 |
| `--video-vae-w8a8 all` | 影片 VAE 解碼器的投影改用 W8A8 Hadamard int8 矩陣乘法，由已載入的權重轉換（不需額外下載） | -8.1 s；峰值 8.3 降到 6.5 GB | 相對 bf16 解碼器 PSNR 41.3 dB |
| `--video-vae-decoder-only --video-vae-param-cache DIR` | 載入影片 VAE 時不載入編碼器（解碼用不到），並原樣儲存／重新載入解碼器已載入的參數（已轉型、channels-last；4.8 GB；舊版本的檔案一天沒用到就會刪掉） | -2.8 s | md5 相同 |
| `--audio-extra-steps 1 --audio-extra-context none` | 額外一次純音訊去噪前向，不含影片列 | +5.0 s | 新的音訊（[品質](quality.zh-TW.md#音訊品質為什麼要純音訊去噪步)） |
| `--audio-extra-steps 1 --audio-extra-context draft` | 同一次前向，但以草稿影片列作為上下文 | 約 +15 s | 新的音訊（[品質](quality.zh-TW.md#音訊品質為什麼要純音訊去噪步)） |
| `--sound-lora 路徑`（取代 `--audio-extra-steps`） | 先做聲音：四步 LoRA 在一個 160x96 的影片旁邊跑四次前向；之後兩步 LoRA 只畫畫面 | 比多一步的做法 +7.8 s（96.1 -> 103.9 s，各一次） | 新的音訊（[品質](quality.zh-TW.md#先做聲音低頻轟聲變小10-秒的片子台詞正確)） |
| `--picture-prompt 文字`（搭配 `--sound-lora`） | 畫面的前向用另一份提示詞，和主提示詞在文字編碼器裡一次算完；聲音照主提示詞 | 量不出差別 | 新的畫面：台詞不會燒成字幕（[品質](quality.zh-TW.md#台詞變成字幕)） |
| `--dit-cache-mb 6144`（更快的預設組合） | 在 DiT 前向期間保留最多 6,144 MB 的 MLX 緩衝快取，中間結果重複利用而不重新配置 | -4.1 s；峰值約 9.8 GB | md5 相同 |
| 以 `--video-vae-w8a8 fused` 取代 `all`（更快的預設組合） | 同 `all`，再把 norm、bias、殘差與 Q/K norm + rotary 融合在 int8 矩陣乘法前後 | -3.1 s | 原始影格 PSNR 51.9 dB（相對 bf16）；WAV 相同 |
| `--w8a8-tile 128/64/4/2`（完整快速設定） | DiT 的每個 W8A8 投影都用同一個 int8 GEMM tile | -2.8 s（94.3 -> 91.5 s，同一工作階段，n=3） | md5 相同 |
| `--sdpa-serial-heads-min-rows 8000 --video-vae-no-block-eval --w8a8-fused-residual --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --audio-fast-activation --stream-mux`（預設組合，所有晶片） | 少於 8,000 列時 SDPA 一次呼叫；ViT 影片解碼器每個 tile 求值一次，而不是每個 block 一次；out／fc2 的 W8A8 GEMM 直接寫出門控殘差；LoRA SwiGLU 與 AdaLN 併入下一個投影的 int8 量化；最後兩個見下兩列 | M5 Ultra：前五個 -1.16 s（23.33 -> 22.18 s，同一工作階段，n=3）；七個全開再加 `--sdpa-serial-heads 0` 為 23.28 -> 18.49 s（同一工作階段，n=3）。M6：前五個 -0.61 s（93.34 -> 92.73 s，同一工作階段，n=3，不用快取） | md5 相同 |
| `--audio-fast-activation`（預設組合，所有晶片） | 音訊解碼器的 127 個抗混疊 SnakeBeta 激活（2 倍上取樣、激活、2 倍下取樣）改用 Metal 核心，結果與原本的卷積逐位元相同 | M5 Ultra：音訊解碼 1.27 -> 0.22 s（profiler 開啟的一次執行） | md5 相同 |
| `--stream-mux`（預設組合，所有晶片） | 音訊解碼完就啟動 ffmpeg，每段影片解碼完就送進去，同時解碼下一段；mux 完成後檔案才換成正式檔名 | M5 Ultra：影片解碼 + mux 6.68 -> 5.67 s（profiler 開啟的一次執行）。兩個開關合計：在 arm F 的參數上 -2.16 s（23.95 -> 21.79 s），在其他 exact 開關之上 -1.81 s（20.29 -> 18.49 s），各為同一工作階段，n=3。M6 尚未量測 | md5 相同 |
| `--sdpa-serial-heads 0`（只在 M5 Ultra 的預設組合） | 所有 head 一次 SDPA 呼叫，而不是每個 head 一次 | M5 Ultra：再 -1.91 s（22.18 -> 20.26 s，同一工作階段，n=3）；峰值 10.1 -> 9.4 GB。M6：+5.45 s（92.73 -> 98.18 s），所以 M6 的預設組合不加 | md5 相同 |
| `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels`（M5 Ultra 的預設組合） | 影片解碼器：在 GPU 上把影格轉成 uint8、每次解碼四個畫面分塊、量化 kernel 每列只讀一次 | M5 Ultra，在以上各列的基礎上：GPU 轉換約 -0.04 s（18.54 -> 18.50 s），接近逐次波動；四個分塊 -0.33 s（18.50 -> 18.16 s），同一工作階段，n=3；kernel -0.07 s（18.11 -> 18.04 s，另一工作階段，n=3）；峰值仍是 9.4 GB | md5 相同 |
| `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2 --video-vae-gpu-post`（M6 的預設組合） | 影片解碼器：同樣的 kernel 與 GPU 轉換，再加上逐投影指定的 int8 GEMM tile | M6，在以上所有晶片共用的各列之上：約 1%（84.57 -> 83.72 s，同一工作階段，n=3），大部分來自 GEMM tile（84.48 -> 83.91 s）；kernel 與 GPU 轉換各自都接近逐次波動 | md5 相同 |

「md5 相同」指在相同 seed 下，MP4 與 WAV 檔案的 md5 與不開該開關時相同。

最後六列：profiler 關閉，先熱機一次再輪轉三輪（M5 Ultra [exact 開關](data/m5-ultra-exact-switches.json)、[音訊和 mux](data/m5-ultra-audio-mux.json)與[影片解碼器](data/m5-ultra-video-decoder.json)、M6 [exact 開關](data/m6-exact-switches.json)與[影片解碼器](data/m6-video-decoder.json)）；各階段耗時取自每組一次 profiler 開啟的執行。M6 的 exact 開關場次沒用 VAE 參數與 AdaLN 快取，影片解碼器場次有用，所以只能在同一場次內比較，不能跨場次比，也不能和上面的 91.5 s 比。

**影片解碼器另有幾個不改輸出的開關。** 預設關閉。在 M5 Ultra 上，預設組合會打開前三個（`--video-vae-batch-tiles 4`），
在 M6 上會打開 `--video-vae-batch-tiles` 以外的三個，在其他晶片上（包括 M6 Pro 和 M6 Max）都不加。影格逐位元組相同。
耗時見上表最後兩列。

- `--video-vae-gpu-post`：在 GPU 上把解碼後的影格轉成 uint8，只複製這些位元組回來，是 float32 影格的四分之一。
  也可以搭配 `--stream-mux`。
- `--video-vae-batch-tiles N`：一次解碼最多 N 個畫面分塊，1 就是關閉。在 M5 Ultra 上，8 個比 4 個慢
  （18.52 對 18.04 s，同一工作階段，n=3）。
- `--video-vae-one-pass-kernels`（需要 `--video-vae-w8a8 fused`）：解碼器的量化 kernel 每列只讀一次，而不是兩次；
  Q/K norm + rotary 的 kernel 每次搬 16 位元組。運算與順序都不變。
- `--video-vae-gemm-tile SPEC`（需要 `--video-vae-w8a8 fused`）：只給影片解碼器用的 int8 GEMM tile，在那裡優先於
  `--w8a8-tile`。`SPEC` 可以是單一 tile，例如 `128/64/4/2`；也可以逐投影指定，例如
  `qkv:256/64/8/2,w2:128/64/4/4`；或用 `default` 採用內建表，用 `off` 關閉。不適用於某個投影的 tile 會略過並印出訊息。
  `scripts/vae_exact_probe.py` 會在你的 Mac 上檢查每種 tile，並印出最快的設定。

**參考圖、參考影片與接續片段。** 影片編碼器有三項改動，前兩項的輸出逐位元相同：

- 一律啟用：影片的最後一段只算保留下來的 latent 看得到的影格（參考影片的 `17n + 5` 格、接續片段開頭的 22 格，最後一段都只要算
  17 格中的 5 格）。
- `--video-vae-encode-cache-mb N`（預設關閉）：編碼器最多重複利用 N MB 已釋放的記憶體，DiT 載入前會清空。
- `--video-vae-encode-matmul`（預設關閉，**不是**逐位元相同）：編碼器的卷積改用 float16 矩陣乘法（步幅為 1 的用 Winograd F(4x4, 3x3)）。
  MLX 對跨時間和空間的卷積只有一個通用 kernel，用不到 M5 和 M6 的矩陣硬體。解碼回來的影格和原本的編碼器相差 51–54 dB；編碼器
  自己加在結果上的雜訊，換一個種子就差 40–45 dB。和原片比，兩者相差 0.01 dB 以內（三支片）。24 GB 的 Mac 搭配
  `--video-vae-encode-cache-mb 2200`；其他機器沿用較大的快取。

| 480x864 的編碼，各跑一次 | 之前 | 最後一段的改動 | 再加快取 |
|---|---:|---:|---:|
| 124 格（5 秒），M5 Ultra 256 GB | 99.0 s | 93.4 s | 16,384 時 53.6 s（峰值 5.4 -> 7.0 GB） |
| 22 格，M5 Ultra 256 GB | 25.5 s | 18.5 s | 8,192 時 10.5 s |
| 22 格，M6 24 GB | 84.6 s | 55.2 s | 4,096 時 54.0 s，不用開 |

| 同樣的編碼，加上 `--video-vae-encode-matmul` | 原本 | 矩陣乘法 |
|---|---:|---:|
| 22 格，M6 24 GB，快取 2,200 | 54.6 s（峰值 7.8 GB） | 10.5 s（峰值 5.9 GB） |
| 124 格，M6 24 GB，快取 2,200 | 這一輪沒有量 | 53.1 s（峰值 6.4 GB） |
| 22 格，M5 Ultra 256 GB，快取 16,384 | 9.8 s（峰值 7.8 GB） | 1.8 s（峰值 5.9 GB） |
| 124 格，M5 Ultra 256 GB，快取 16,384 | 這一輪沒有量 | 8.1 s（峰值 6.4 GB） |

**int8 解碼器，不用較緊的分塊。** 只開 `--video-vae-w8a8 fused`、不加 `--video-vae-decode-overlap 32 --video-vae-tight-tiles`，
分塊就和原本的解碼相同：比 preset 的解碼慢，但更接近原本的結果。

| 480x864、39 格、M6 24 GB | 解碼 | 和原本的解碼比 | 和原片比（原本的解碼 = 0） |
|---|---:|---:|---:|
| 原本（bfloat16） | 23.2 s | | 0 |
| `--video-vae-w8a8 fused`，原本的分塊 | 11.6 s | 53–55 dB | 0 到 -0.01 dB |
| preset 的解碼（重疊 32、較緊的分塊） | 5.6 s | 38.6–41 dB | -0.2 到 -0.65 dB |

1280x704 時從 45 s 降到 24.5 s，和原本的解碼相差 55–56 dB。兩張表的 int8 都開了 `--video-vae-fast-qk-norm
--video-vae-rope-cache`，三支片、各跑一次。

兩項一起用，一支 5 秒的接續片段（480x864、兩張圖加上一段的最後 22 格、四次 DiT 前向、M6 24 GB）從 446 s 降到 362 s。

`--lora-fused-qkv` 現在也支援整個 q/k/v 投影共用一個 delta 的 adapter（`attn.qkv_proj`），例如 Turbo v4 和參考生成的 adapter；
之前遇到它們只會印警告，沒有作用。

全部合起來：加一支 5 秒參考影片的片子（480x864、5 秒、兩次 DiT 前向、W8A8 權重、M5 Ultra 256 GB，各跑一次）從 281.9 s 降到
153.4 s，MP4 和 WAV 相同。兩次都開了 `--low-memory --stream-blocks --w8a8-prefetch --adaln-disk-cache DIR --video-vae-no-block-eval --video-vae-gpu-post
--audio-fast-activation --stream-mux`；第二次再加上
`--text-encoder-fast-stream --video-vae-decoder-only --video-vae-param-cache DIR --video-vae-cache-mb 256
--video-vae-encode-cache-mb 8192 --lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual
--adaln-affine-metal --w8a8-fused-residual --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --w8a8-tile 128/64/4/2
--w8a8-fc2-split-k 4 --dit-cache-mb 6144 --dit-resident-gb 24 --memory-limit-gb 32 --sdpa-serial-heads 0`。
峰值從 13.6 GB 升到 35.7 GB，所以只適合記憶體遠大於 36 GB 的 Mac。

**沒有 LoRA 時的融合 DiT 核心。** 預設關閉，也不在 preset 裡。沒有載入 LoRA 時（例如基礎模型跑 20 步），`--lora-fused-*`、
`--w8a8-fused-residual` 和 `--w8a8-fused-swiglu-quant` 都不會作用。`--base-fused-kernels LIST` 開啟同樣的合併、但不含 LoRA 項；輸出位元不變。目前還沒有公布計時。

| `LIST` 裡的名稱 | 合併成一次的運算 |
|---|---|
| `qkv` | q/k RMSNorm、RoPE，以及 q、k、v 的 SDPA 版面配置 |
| `swiglu` | 前饋層的 SwiGLU |
| `residual` | 兩個帶閘殘差 |
| `w8a8-residual` | 同樣的殘差，由 out / fc2 的 int8 GEMM 直接寫出（需要 `--w8a8-weights`） |
| `w8a8-swiglu-quant` | SwiGLU 加上 fc2 的 int8 量化（需要 `w8a8-residual`） |

請用 `all`，它會開啟所有適用於目前權重的核心；單獨的名稱是用來比較各個核心的。只開 `w8a8-residual` 時，記憶體峰值增加得最多。紀錄會寫出每個核心執行了幾次，以及有幾次不符合條件。同時使用 `all` 和 `--w8a8-weights` 時，
`residual` 會顯示 0，`swiglu` 只計入文字 refiner，因為 DiT 區塊裡的工作已由 `w8a8-*` 核心完成。
`scripts/base_fused_probe.py` 會在你的 Mac 上比對位元並替每個核心計時，不需要模型檔。

---

← 上一步：[測速與方法](bench-method.zh-TW.md) · 下一步：[品質](quality.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
