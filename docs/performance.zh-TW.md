# 在 24GB Apple M6 Mac mini 上的兩步快速路徑

[兩台 Mac 的實測與重現指令](fox-benchmark.md) · 256 GB M5 Ultra 狐狸影片的中位數為原始 148.88 秒、快速 25.10 秒（5.93 倍）。

在 24GB 記憶體的 Apple M6 Mac mini 上，skill 實際執行的快速路徑生成一段 864x480、5 秒、帶立體聲音訊的影片：
狐狸提示詞**只要 91.5 s，原本需 441.3 s（4.82x）**，對照組在同一工作階段（見下）。每個開關都是命令列參數，預設關閉，
所以原本的路徑完全不變。

第一次加速宣稱（2026-12-20）只用預設組合：狐狸提示詞**只要 113.2 s，原本需 443.1 s（3.91x）**；語音提示詞
**只要 113.0 s，原本需 443.9 s（3.93x）**。本頁大部分內容記錄的是那次宣稱與它的方法。

## 同一工作階段的對照（2026-12-21）

原始指令與 skill 實際執行的快速路徑在同一工作階段交錯執行，各 3 次：狐狸提示詞、seed 43、864x480、5 秒，以
`/usr/bin/time`（real）計時引擎指令，兩邊都和正式使用的工具一樣開著剖析器。每一組的重複執行，mp4 與 WAV 都相同（md5）。

| 組別 | 各次 | 中位數 | 對比原始指令 |
|---|---|---:|---:|
| 原始指令：Turbo-v4 LoRA、4 NFE（輸出與第一次宣稱的對照組相同） | 441.29, 441.37, 440.22 s | 441.3 s | 1.00x |
| 快速路徑，預設 GEMM tile：下面的預設組合 + `--dit-cache-mb 6144` + `--video-vae-w8a8 fused` | 94.13, 95.06, 94.34 s | 94.3 s | 4.68x |
| skill 實際執行的快速路徑：再加 `--w8a8-tile 128/64/4/2` | 91.38, 91.46, 91.65 s | **91.5 s** | **4.82x** |

加上的參數都在開關表裡：`--dit-cache-mb 6144`（md5 相同，峰值約 9.8 GB，而非 6.1 GB）、融合的 int8 影片解碼器
（相對 bf16 的 PSNR 51.9 dB）與 GEMM tile（md5 相同；兩組快速路徑的 mp4 與 WAV 都相同）。`--w8a8-prefetch` 的預取重疊修正隨圖片路徑一起加入，在這一輪
之前已讓這個指令從 102.2 s 降到 95.8 s（3 次與 4 次的中位數，輸出相同）。這一輪之後 skill 另外加上
`--w8a8-fc2-split-k 2`：mp4 與 WAV 相同（md5），時間的變化在每次執行的差異範圍內，所以不另外宣稱，上面的數字不變。

![總耗時：原始設定、先前的快速路徑與快速路徑](img/perf-walltime.svg)

![狐狸：原始設定與快速路徑，先後執行](img/m6-fox-stock-vs-fast.webp)

<sub>由 MiniMax H3 以 AI 生成。兩次執行是在同一台機器上先後進行的，不是同時執行。每個計時器以 40 倍速重播該次執行實測的總耗時（第一次宣稱的那兩次執行）。只展示狐狸提示詞。</sub>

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
其餘各列是同一台機器上先前工作階段的單次執行，引擎參數相同。若對比 [apple-m6-24gb.md](apple-m6-24gb.md) 中較舊的
480 s 原始 4-NFE 執行（較早的引擎、seed 42），快速路徑是 4.24x；上面同一工作階段的對照組才是較公平的比較。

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
| 4-bit 串流文字編碼器 | 以 `scripts/quantize_text_encoder.py` 在本機建構（[README](../README.zh-TW.md)） |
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
| `--video-vae-decoder-only --video-vae-param-cache DIR` | 載入影片 VAE 時不載入編碼器（解碼用不到），並原樣儲存／重新載入解碼器已載入的參數（已轉型、channels-last） | -2.8 s | md5 相同 |
| `--audio-extra-steps 1 --audio-extra-context none` | 額外一次純音訊去噪前向，不含影片列 | +5.0 s | 新的音訊（見下方） |
| `--audio-extra-steps 1 --audio-extra-context draft` | 同一次前向，但以草稿影片列作為上下文 | 約 +15 s | 新的音訊（見下方） |
| `--dit-cache-mb 6144`（更快的預設組合） | 在 DiT 前向期間保留最多 6,144 MB 的 MLX 緩衝快取，中間結果重複利用而不重新配置 | -4.1 s；峰值約 9.8 GB | md5 相同 |
| 以 `--video-vae-w8a8 fused` 取代 `all`（更快的預設組合） | 同 `all`，再把 norm、bias、殘差與 Q/K norm + rotary 融合在 int8 矩陣乘法前後 | -3.1 s | 原始影格 PSNR 51.9 dB（相對 bf16）；WAV 相同 |
| `--w8a8-tile 128/64/4/2`（skill 實際使用） | DiT 的每個 W8A8 投影都用同一個 int8 GEMM tile | -2.8 s（94.3 -> 91.5 s，同一工作階段，n=3） | md5 相同 |

「md5 相同」指在相同 seed 下，MP4 與 WAV 檔案的 md5 與不開該開關時相同。

## 音訊品質：為什麼要純音訊去噪步

只用兩步時，語音變得不清楚：DNSMOS SIG 在 seed 43 從 3.30（原始設定）降到 2.58，在 seed 44 從 3.38 降到 2.76。第三次完整前向可以補回來，但會讓影片出現
條紋。因此改用 `--audio-extra-steps 1`：在草稿前向與全畫布前向之間，只對音訊列多做一次去噪前向（491 列，而非
15,476 列）。搭配 `--audio-extra-context none` 時不放入任何影片列，所以代價約 5 秒。

![語音提示詞的 DNSMOS SIG 與 OVRL](img/perf-audio.svg)

語音提示詞，每個設定在每個 seed 各執行一次；評分前將音訊正規化到 -23 LUFS（seed 43 的執行沒有記錄 BAK）：

| Seed | 設定 | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | Whisper WER | SyncNet LSE-D（越低越好） | SyncNet LSE-C（越高越好） | SyncNet 偏移 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | 原始設定（4 步） | 3.30 | | 2.62 | | 9.30 | 3.87 | -1 |
| 43 | 先前的快速路徑（2 步，無純音訊去噪步） | 2.58 | | 2.33 | | 9.76 | 3.83 | -1 |
| 43 | 快速路徑，純音訊去噪步不含影片列 | **3.55** | | **3.10** | 0 | 8.97 | 4.64 | -1 |
| 43 | 純音訊去噪步含草稿影片列（約 15 s） | 3.38 | | 2.89 | 0 | 9.30 | 4.46 | -1 |
| 44 | 原始設定（4 步） | 3.38 | 3.49 | 2.85 | | | | |
| 44 | 先前的快速路徑（2 步，無純音訊去噪步） | 2.76 | 3.47 | 2.36 | | | | |
| 44 | 快速路徑，純音訊去噪步不含影片列 | **3.55** | 3.26 | **2.84** | 0 | | | -1 |

額外的純音訊去噪步讓兩步取樣的語音達到原始設定的水準：seed 44 時持平（OVRL 2.84 對 2.85，語音訊號分數較高、
背景分數較低），seed 43 時更高（OVRL 3.10 對 2.62）。有 SyncNet 偏移數據的影片都是 -1 影格。SyncNet 自身的
音訊位移對照會讓偏移移動約 8 影格，所以唇形同步沒有變差。WER 0 表示 Whisper 的轉寫結果與預定台詞一致。

狐狸提示詞沒有要求任何聲音；在這個提示詞上，純音訊去噪步會把環境音變成更有音調、偏低頻的聲音。它也會輕微
影響影音聯合的影片 latent：與同一設定但不加這一步的執行相比，影片 PSNR 為 28.8 dB，肉眼看構圖相同。

## 如何評判品質

兩個問題分開處理：

1. **捷徑造成的損傷**（草稿畫布、W8A8、int8 解碼器、緊湊解碼分塊）以*同一個模型*在全畫布、相同 seed 下的結果為
   基準。門檻為：清晰度 >= 0.80x、光流運動量在 0.5-2x 之間、閃爍 <= 1.5x、1:1 肉眼檢查乾淨，以及 DNSMOS
   SIG/OVRL 下降不超過 0.2。例如：W8A8 DiT 對比反量化 DiT，在狐狸上清晰度 1.00x、運動量 1.01x（語音上為 0.89x
   與 1.04x）。int8 解碼器的 PSNR 為 41.3 dB。位元完全相同的開關以 md5 檢查。
2. **模型的選擇**（pDMD 2-NFE 對比原始的 Turbo-v4 LoRA）以肉眼與模型評分判斷：DNSMOS P.835、Whisper WER 與
   SyncNet LSE-D/LSE-C。不以對原始影片的像素比值來判斷：在兩個 seed 之間，同一個原始模型僅因構圖不同，清晰度就
   變為 0.29x、運動量變為 3.18x；而且 pDMD 取景比 Turbo-v4 更靠近主體。因此，兩個模型之間單一 seed 的清晰度或
   運動量比值說明不了什麼。

DNSMOS 是模型對聽測結果的估計，不是人類的 MOS。它是為語音定義的，所以只報告語音提示詞的分數。

## 方法

- **機器：** Mac mini、Apple M6（12 核心 GPU）、24GB 統一記憶體、MLX 0.32.0。每次執行 `/usr/bin/time` 都回報
  0 次 swap。
- **工作負載：** 864x480、5 秒、124 影格加上 5.17 秒立體聲音訊（15,476 個打包列），seed 43。兩個提示詞：
  `examples/int8-turbo-768x448/prompt.txt` 的狐狸（無語音），以及一個人對著鏡頭說一句短台詞。只公開狐狸的影音。
- **總耗時：** 以 `/usr/bin/time -l` 包住整個 `generate.py` 行程所得的 `real`。包含模型載入、文字編碼器、DiT、
  VAE 解碼、音訊解碼與 MP4 封裝。峰值是 macOS 的 peak memory footprint。
- **剖析：** 每次執行（對照組與候選組都一樣）都開啟 `--forward-profile-json`。它在每個被剖析的呼叫前後同步 GPU，
  所以兩邊的絕對時間都包含這項開銷。階段圖表來自這些剖析資料。
- **對照組：** 正式使用的指令（Turbo-v4 LoRA、4 NFE、INT8 DiT），與快速路徑使用同一個引擎版本，新開關全部關閉。
- **加速倍數量測：** 原始設定與快速路徑在同一工作階段中交錯執行，每個提示詞各 3 次。倍數為
  median(原始設定) / median(快速路徑)。每組重複執行的輸出 md5 都相同，所以各次之間的差異只來自計時。

## 限制

- **一台裝置、計時只用一個 seed、兩個提示詞。** 逐一開關的 A/B 每個開關只執行一次。加速倍數為每個提示詞
  n = 3。品質也在第二個 seed 上檢查過。其他 Mac、解析度與長度的結果會不同。
- **快取已暖。** 快速路徑的耗時中，AdaLN 與 VAE 參數快取都已暖。同一預設組合的第一次執行會一次性建立快取：約多 5.1 秒，總計約 118.3 秒，即 3.74x（狐狸）與 3.75x（語音）。快取鍵與提示詞無關。
- **開啟剖析的計時。** 加速倍數的兩邊都開著剖析器執行，與正式使用的工具一致。不開剖析的檢查（n = 1，狐狸）中，原始設定
  對照組 429.17 s（比開剖析少約 14 s），快速路徑 114.36 s（多約 1 s），即 3.75x。
- **模型評分每個 seed 只有 n = 1。** 音訊評分來自兩個 seed 各一段語音影片。狐狸的音訊會因純音訊去噪步而改變特性。pDMD 是
  與 Turbo-v4 不同的蒸餾模型，所以影片的差異在構圖，而不只是細節。
- **對照組不受引擎版本影響。** 在已發布的引擎（正式程式碼，沒有任何新開關）上重跑，對照組耗時 441.70 s，輸出與加速倍數的對照組 md5 相同。
- **影片品質沒有單一數字。** 以肉眼與量測比較來評判：快速路徑是不同的取樣器，影格本來就與原始設定不同，對它們算保真度分數，量到的是這個差異而不是品質。
- **不是預設值。** 每個開關都需要主動開啟。原始路徑及其輸出不變。

## 配音、錄音驅動的影片與圖片

這三種工作類型是在快速路徑之後加入的。完整說明，包括每個開關、品質檢查與原始表格，見
[docs/audio-jobs.md](audio-jobs.md) 與 [docs/p-image.md](p-image.md)（英文）；本節整理兩台 Mac 上的速度：

- 一台 24 GB 的 Apple M6 Mac mini，DiT block 從 SSD 串流讀取；
- 一台 256 GB 的 Apple M5 Ultra，block 在放得下時常駐記憶體。

時間是引擎行程的總耗時（`/usr/bin/time -l`），頁面快取與各項快取都已暖，除非另外註明 n，皆為 3 次的中位數。包在
引擎外面的工作執行器還會加上自己的行程啟動與檢查時間。每個開關預設關閉；原樣指令在兩台 Mac 上的輸出都不變（md5）。

![兩台 Mac 上的每種工作](img/perf-jobs.svg)

### 配音

![一句 5.1 秒台詞：從原樣指令到最佳做法](img/perf-voice.svg)

一句 5.1 秒的台詞（17 個字），seed 2，4 NFE：

| 路線 | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| 原樣指令（BF16 DiT 串流、解碼畫面、mp4） | 64.3 / 64.7 s (n=2) | 32.4 s |
| 最佳做法：`--audio-only`、4-bit Ref2VA DiT、block 常駐、AdaLN 快取、快速文字串流、融合核心、不開剖析 | **15.45 s** | **6.1 s** |
| 最佳做法改用 BF16 DiT（不建構 4-bit） | 39.6 s | |
| 最佳做法改用 W8A8 Ref2VA DiT | 串流 24.8 s，保留 8 GB block 時 21.1 s (n=3) | 6.04 s (n=3) |
| 15 秒台詞（63 個字）：原樣指令 / 最佳做法 | 78.0 s (n=1) / 31.5 s | 42.5 s (n=1) / 11.9 s |
| 同一個行程跑五句（`scripts/generate_worker.py`）對比五個行程 | 123.0 s 對 128.6 s | 39.4 s 對 45.8 s |

在 24 GB 的 Mac 上，4-bit DiT 是最快的路線，因為只有它能常駐。在 M5 Ultra 上 W8A8 DiT 最快。四種音色、每種兩個 seed
的品質：BF16 與 4-bit 的字元錯誤率都是 0，平均 DNSMOS SIG 分別為 3.27 與 3.26；W8A8 台詞比 4-bit 台詞更接近 BF16 的
音色（說話人相似度 0.990 對 0.935；M5 Ultra 上 seed 3 的四句台詞）。

### 錄音驅動的影片

一段 5.15 秒的英語說話錄音以 `--drive-audio` 鎖定，480x864，4 NFE，純文字提示詞，seed 7，除非另外註明，每項執行
一次：

| 路線 | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| 一般指令 | 511.5 s | 150.3 s（5 次的中位數） |
| 輸出不變的開關（融合核心、緩衝回收、快速文字串流、只載入解碼器的 VAE） | 461.7 s | |
| + BF16 block 常駐 | 放不下 | 80.2 s |
| + int8 融合影片 VAE 解碼 | 397.3 s | 62.8 s (n=3) |
| 以 W8A8 Ref2VA DiT 取代 BF16 | **276.8 s** | **53.7-56.7 s**（四支影片） |

一支圖片 + 音色參考的影片（480x864，串流，各執行一次）：M6 上 BF16 479.0 s、W8A8 388.0 s，M5 Ultra 上 136.2 s 與
124.7 s。7 支可評分的鎖音影片（v0.1 Ref2V Turbo 轉接器）SyncNet 偏移都是 0；mp4 的聲音就是那段錄音（相關係數 0.99998）。

### 圖片（P-Image-OSS）

合併的 W8A8 權重檔，8 次前向：

| 工作 | M6 24 GB（block 串流） | M5 Ultra 256 GB（常駐） |
|---|---:|---:|
| 文字生成圖片，1024x1024 | **27.4 s** | **6.1 s** |
| 文字生成圖片，2048x2048 | **79.8 s** | **17.4 s** |
| 用一張圖片編輯，2048x2048 | 272.2 s（預取修正之前） | 46.0 s |
| 同一台 Mac 上 diffusers 跑 PyTorch（MPS、BF16） | | 每張 1K 圖片 5.6-5.9 s（另需 17.7 s 載入）；每張 2K 圖片 22.3 s |
| `--batch` 中的一張 1K 圖片 | | 3.7 s |

在 M6 上，圖片路徑原本受限於 block 讀取，直到 `--w8a8-prefetch` 真的讓讀取重疊：1K 從 43.6 秒降到 27.4 秒，2K 從
104.2 秒降到 79.8 秒，md5 相同（見 [docs/p-image.md](p-image.md)）。

### 這些數字的限制

- 每種 Mac 只有一台，每種工作一個提示詞（配音品質檢查用了四種音色），n 依各表所列；有幾個數字只執行一次。
- W8A8 與 4-bit DiT 在同一 seed 下會產生不同的影片或台詞。它們的品質以分數（SyncNet、DNSMOS、字元錯誤率、說話人
  相似度、銳利度）與肉眼比較，而不是用相對 BF16 的保真度數字。
- 只是引擎時間。透過工作執行器，同一句台詞會花更久（行程啟動、檢查、剪掉開頭的引導音）。

## 重現圖表

```bash
python scripts/make_perf_figures.py            # 從 docs/data/*.json 產生 docs/img/perf-*.svg
python scripts/make_perf_figures.py --check    # 若有圖表過期則以 1 結束
scripts/make_fox_compare.sh STOCK.mp4 445.65 FAST.mp4 113.30   # docs/img/m6-fox-stock-vs-fast.webp
scripts/make_fox_compare.sh examples/m6-24gb-fox-fast/fox-864x480-stock.mp4 441.29 \
  examples/m6-24gb-fox-fast/fox-864x480-fast.mp4 91.46 docs/img/m6-fox-same-session.webp
```

資料檔包含本頁的每一個數字：`docs/data/m6-fast-path.json`（快速路徑，含每次執行的總耗時與剖析出的各階段時間）與
`docs/data/new-job-types.json`（較新的工作類型）。
