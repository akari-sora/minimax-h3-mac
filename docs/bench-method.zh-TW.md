[首頁](../README.zh-TW.md) / [測速](../README.zh-TW.md#任務) / 測速與方法 · [English](bench-method.md) · 繁體中文 · [简体中文](bench-method.zh-CN.md)

# 測速與方法

本頁日期為台北時間（UTC+8）。

本頁指令都在儲存庫根目錄執行。

**Apple M5 Ultra · 256 GB** 跑同一段狐狸提示詞，快速路徑 **25.10 秒**，原始 Turbo-v4 為 148.88 秒（5.93 倍；v0.2.0，開著效能分析）。
[兩台 Mac 的指令與逐次數據，以及 v0.3.0 不開效能分析的數據](fox-benchmark.md)（英文） · 快取預熱後各跑三次，取中位數。原始與快速路徑生成的影片不同。

## 新增：在 24GB Apple M6 上快 4.8x（快速路徑，需主動開啟）

![狐狸，相同提示詞與 seed：原始 4 步與快速路徑，同一工作階段](img/m6-fox-same-session.webp)

<sub>由 MiniMax H3 以 AI 生成。相同提示詞與 seed（43），取自同一工作階段的對照（2026-12-21）：左邊是原始 4 步指令，右邊是
快速路徑。兩次執行是在同一台機器上先後進行的，不是同時執行；每個計時器以 40 倍速重播該次執行實測的總耗時。含聲音：
[原始設定 mp4](../examples/m6-24gb-fox-fast/fox-864x480-stock.mp4)、[快速路徑 mp4](../examples/m6-24gb-fox-fast/fox-864x480-fast.mp4)。</sub>

在搭載 Apple M6、24GB 記憶體的 Mac mini 上，一段 864x480、5 秒、帶立體聲音訊的影片：狐狸提示詞**只要 91.5 s，
原本需 441.3 s：4.82x**。這是同一工作階段的對照（2026-12-21）：原始指令與快速路徑交錯執行，各 3 次，以
`/usr/bin/time`（real）計時引擎指令，兩邊都和正式使用的工具一樣開著剖析器，每一組的重複執行輸出都相同（md5）。
這裡的快速路徑用的是完整快速設定：[兩步預設組合](optimizations.zh-TW.md#預設組合)，加上 `--dit-cache-mb 6144`、`--video-vae-w8a8 fused` 與
`--w8a8-tile 128/64/4/2`，引擎已含預取重疊的修正（不加 tile 為 94.3 s，4.68x）。[agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)（h3-colab-skill 的 mac-mlx 分支，負責挑選參數並在這個引擎上執行任務）之後另外加上 `--w8a8-fc2-split-k 2`：輸出相同，時間變化在每次執行的
差異範圍內。它的 6 GB 緩衝快取讓峰值記憶體升到約 10 GB（不用它是 6.1 GB；原始指令 7.9-8.5 GB）。

第一次加速宣稱（2026-12-20）尚未加入上述三個參數與預取重疊修正：狐狸提示詞 113.2 s 對 443.1 s（3.91x），語音提示詞 113.0 s 對
443.9 s（3.93x），各 3 次交錯執行；當時冷啟動的第一次執行約 118 秒，不開剖析的檢查為 3.75x。

![總耗時：原始設定、先前的快速路徑與快速路徑](img/perf-walltime.svg)

## 同一工作階段的對照（2026-12-21）

原始指令與完整快速設定的快速路徑在同一工作階段交錯執行，各 3 次：狐狸提示詞、seed 43、864x480、5 秒，以
`/usr/bin/time`（real）計時引擎指令，兩邊都和正式使用的工具一樣開著剖析器。每一組的重複執行，mp4 與 WAV 都相同（md5）。

| 組別 | 各次 | 中位數 | 對比原始指令 |
|---|---|---:|---:|
| 原始指令：Turbo-v4 LoRA、4 NFE（輸出與第一次宣稱的對照組相同） | 441.29, 441.37, 440.22 s | 441.3 s | 1.00x |
| 快速路徑，預設 GEMM tile：[預設組合](optimizations.zh-TW.md#預設組合) + `--dit-cache-mb 6144` + `--video-vae-w8a8 fused` | 94.13, 95.06, 94.34 s | 94.3 s | 4.68x |
| 快速路徑，完整快速設定：再加 `--w8a8-tile 128/64/4/2` | 91.38, 91.46, 91.65 s | **91.5 s** | **4.82x** |

加上的參數都在開關表裡：`--dit-cache-mb 6144`（md5 相同，峰值約 9.8 GB，而非 6.1 GB）、融合的 int8 影片解碼器
（相對 bf16 的 PSNR 51.9 dB）與 GEMM tile（md5 相同；兩組快速路徑的 mp4 與 WAV 都相同）。`--w8a8-prefetch` 的預取重疊修正隨圖片路徑一起加入，在這一輪
之前已讓這個指令從 102.2 s 降到 95.8 s（3 次與 4 次的中位數，輸出相同）。這一輪之後 skill 另外加上
`--w8a8-fc2-split-k 2`：mp4 與 WAV 相同（md5），時間的變化在每次執行的差異範圍內，所以不另外宣稱，上面的數字不變。

![總耗時：原始設定、先前的快速路徑與快速路徑](img/perf-walltime.svg)

![狐狸：原始設定與快速路徑，先後執行](img/m6-fox-stock-vs-fast.webp)

<sub>由 MiniMax H3 以 AI 生成。兩次執行是在同一台機器上先後進行的，不是同時執行。每個計時器以 40 倍速重播該次執行實測的總耗時（第一次宣稱的那兩次執行）。只展示狐狸提示詞。</sub>

### 其他 Mac 移植

另外兩個專案也公開了同樣畫面大小在 Apple Silicon 上的時間，兩者都值得一看：它們提供 ComfyUI 工作流、更大記憶體的
檔位，以及本 fork 沒有的品質模式。每一列都是該專案自己公開的數字，取自其 README（2026-12-21）；我們沒有重跑。

| 專案 | 數字出處 | 晶片與記憶體 | 片段 | 取樣 | 耗時 |
|---|---|---|---|---|---|
| [MacOS-H3-Speedrun](https://github.com/EvolvingLMMs-Lab/MacOS-H3-Speedrun)（EvolvingLMMs-Lab；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 測試機（512 GB）；其 README 註明 24 GB 工作流尚未在實體 24 GB Mac 上驗證 | 864x480，約 5 秒 | Turbo4，4 步 | 239.27 秒（24 GB 工作流）、216.60 秒（32 GB，常駐）、208.98 秒（48/64 GB，BF16-pruned） |
| [ComfyUI-MiniMax-H3-MLX-SolAttn](https://github.com/yshenaw/ComfyUI-MiniMax-H3-MLX-SolAttn)（yshenaw；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 測試機；其 README 註明 24 GB 預設尚未在實體 24 GB Mac 上跑過 | 864x480，124 格 | Turbo4，4 步 | 239.27 秒（24 GB 預設；與上一列同一個數字） |
| 本 fork | 本儲存庫 | Apple M6 Mac mini，24 GB | 864x480，124 格（5.17 秒） | pDMD 2 步（第一步在 448x256 草稿上）＋1 次只算聲音 | 91.5 秒（快速路徑）；同一工作階段的原始 4 步 Turbo 指令 441.3 秒 |

晶片與步數都不同，不能直接當成速度倍數比較。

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
104.2 秒降到 79.8 秒，md5 相同（見 [docs/p-image.md](p-image.md)（英文））。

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

---

← 上一步：[第一支影片](first-video.zh-TW.md) · 下一步：[最佳化](optimizations.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
