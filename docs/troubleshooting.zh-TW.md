[首頁](../README.zh-TW.md) / [說明](../README.zh-TW.md#任務) / 排錯 · [English](troubleshooting.md) · 繁體中文 · [简体中文](troubleshooting.zh-CN.md)

# 排錯與常見問題

## 常見問題

**快只是因為步數少嗎？** 不只。一部分來自需主動開啟的兩步取樣；一部分來自工程改進，輸出位元完全相同（md5 相同），或在量測過的
門檻內改變。見 [4.82x 從哪裡來](optimizations.zh-TW.md#482x-從哪裡來)；4.82x 在它們之間怎麼分還沒量測。兩步取樣的影片用 DNSMOS（語音品質）、
SyncNet（唇形同步）、Whisper 語音辨識（說出的字）檢查，並以肉眼對照同一 seed 的原始設定影片，就像[測速與方法](bench-method.zh-TW.md#同一工作階段的對照2026-12-21)裡的並排比較。

**為什麼用 dense attention，不用 SolAttn？** [其他 Mac 移植表](bench-method.zh-TW.md#其他-mac-移植)裡的兩個 ComfyUI 移植用的是 SolAttn。這個 fork 到目前為止保留精確的 dense
attention，這樣每個工程開關都能用 md5 對照不開它的輸出。這裡的實測均用 dense attention，未計入 int8 或 sparse attention 的實驗結果。

**M1-M4 能跑嗎？** MLX 在所有 Apple Silicon Mac 上都能跑，所以快速路徑在 24GB 以上的 M1-M4 Mac 上應該可以，但我們還沒在那些
機器上測過（上游的滿精度與 INT8 路線是在 24GB 的 M4 Pro 上量測的）。如果你試了，請[回報你的時間](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

**為什麼 `--print-argv` 在一台 Mac 上有 `--sdpa-serial-heads 0`，另一台卻沒有？** 兩個預設組合都只在量測過、確實
變快的晶片上加專屬參數；下面的時間是用 `fast-24gb` 量的。M5 Ultra 上所有注意力頭一次算完比較快（22.18 -> 20.26 s，[數據](data/m5-ultra-exact-switches.json)）；
24GB 的 Apple M6 上反而變慢（92.73 -> 98.18 s，[數據](data/m6-exact-switches.json)），所以維持每個 head 各算一次。
M5 Ultra 還會加上影片解碼器的 `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels`，
分別省約 0.04 s（接近逐次波動）、0.33 s 和 0.07 s（[數據](data/m5-ultra-video-decoder.json)）。
M6 會加上 `--video-vae-one-pass-kernels`、`--video-vae-gemm-tile` 和 `--video-vae-gpu-post`：約快 1%（84.57 -> 83.72 s，n=3，
[數據](data/m6-video-decoder.json)），輸出檔案相同。其他晶片（包括 M6 Pro 和 M6 Max）只加共通參數；
macOS 虛擬機回報的晶片名稱可能和主機不同，這時也只加共通參數。想在自己的機器上試，加上
`--sdpa-serial-heads 0` 並比較耗時，兩種設定的 MP4 與 WAV 都相同。預設組合加的任何參數都能用你自己的參數關掉（開關用
`--no-…`，另有 `--sdpa-serial-heads 1`、`--sdpa-serial-heads-min-rows 0`、`--video-vae-batch-tiles 1`、
`--video-vae-gemm-tile off`），`--print-argv` 會顯示結果。
`--no-w8a8-fused-residual` 會連預設組合的 `--w8a8-fused-swiglu-quant` 一起拿掉，因為後者需要融合殘差。

**這是怎麼開發和驗證的？** 用 AI 程式代理開發，就像上游主要由 Argus agent 打造。檢查方法是固定的：主要的加速倍數都來自同一工作階段的
對照（原始指令與快速路徑交錯執行，各 3 次；[時間](fox-benchmark.md)，英文）；每個稱為位元相同的開關都要過 md5 關卡（開與不開，mp4 與 WAV 相同）；
音訊與唇形同步用 DNSMOS、SyncNet 與 Whisper 評分；每次推送前，由另一個沒有寫這次改動的驗證代理（verifier agent）檢查差異和
其中的說法。只跑一次的數字（例如逐一開關的 A/B）都會註明。

## 常見問題

- **建構權重檔或 `accept_license.py` 以結束碼 65 停下，訊息是 "License Agreement not accepted"：** 什麼都還沒建。
  在終端機執行 `python scripts/accept_license.py` 並輸入 `accept`，或加 `--accept-license`（AI 代理要等使用者同意印出的條款後才加；服務設
  `MINIMAX_H3_ACCEPT_LICENSE=1` 或 `H3MAC_ACCEPT_LICENSE=1`）。沒有網路時旗標和環境變數照樣有效，會印出內建的重點；
  要離線讀全文，先下載授權文字：
  `hf download MiniMaxAI/MiniMax-H3 LICENSE --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir models/MiniMax-H3`。
- **`hf download` 先說 "Ignoring `--include` since filenames have been explicitly set"，再出現 "File not found in
  repository"**：一個 `--include` 後面接了好幾個模式，`hf` 1.x 把多出來的模式當成檔名。改用一個 `--include` 加一個
  `--exclude`，像[安裝](install.zh-TW.md)裡那樣；加 `--dry-run` 可以先看會下載哪些檔案。
- **`w8a8_manifest.json not found; run scripts/convert_int8_w8a8.py first`**：還沒建構 W8A8 權重檔。執行
  [安裝](install.zh-TW.md)裡的 `convert_int8_w8a8.py` 那條指令。
- **找不到 ffmpeg**：用 `brew install ffmpeg` 安裝，或用 `--ffmpeg /path/to/ffmpeg` 或 `MINIMAX_H3_FFMPEG` 指定。
- **第一次執行比較慢**：用某個預設組合的第一次執行會在 `cache/` 建立 AdaLN 與 VAE 快取，在 24GB 的 M6 上多花 5 到 9 秒。
- **比這裡寫的時間慢**：先關掉一直佔用處理器的程式。CPU 和 GPU 共用晶片的電力和記憶體，把那個程式的優先順序調低（`nice`）也沒用。
  在 24GB 的 M6 上，同一支從圖片開始、有人說話的影片（[三步](quality.zh-TW.md#從一張圖開始的片子)、480x864、5 秒），機器安靜時是 168 秒和 179 秒；另一個程式佔用十二個核心裡的八個時，是 188 秒和 207 秒（各跑兩次）。
- **記憶體吃緊**：快速路徑在 24GB 的 M6 上峰值約 10 GB；不加 `--dit-cache-mb 6144` 是 6.1 GB，約慢 4 秒
  （一次執行；[第一支影片](first-video.zh-TW.md)）。
- **快速路徑的影片和原始設定不一樣**：這是正常的。兩步取樣器在同一個 seed 下會產生另一段影片（[最佳化](optimizations.zh-TW.md)）。
- **臉上有小黑點或黑色筆畫**：`--preset fast-24gb` 有時會這樣。改用 `--preset clean-24gb`，聲音底下的低沉轟聲也比較小；它花的時間比較久，
  也要多下載一個 LoRA（[第一支影片](first-video.zh-TW.md#有人臉的影片)）。原因見[品質](quality.zh-TW.md#臉上的黑點和筆畫)。
- **很多小亮點擠在一起時（例如螢火蟲），變成規則的點狀紋路**：已知問題。純文字的 5 秒影片裡看過：官方模型和 Singularity V3、
  兩步和四步、480P 和 720P 都有；不用少步數的 LoRA 時也有，比較淡（720P 和不用 LoRA 只試過官方模型）。
  transformer 交出來的潛在畫面（latent）裡就有了：同一份交給 MiniMax 自己的解碼器，畫出來是同樣的點。關掉我們的激活值量化和融合核心，紋路還在。
  原因還沒找到。多走幾步或改做 720P，都不保證避開。
  換一個 seed 可能有用：會不會出現，主要看那支影片有沒有畫出一大片這種小亮點。做好請先看過再用。
- **用參考圖生成的影片（Ref2VA），把描述念了出來**：描述寫中文時常常這樣：沒有台詞的 25 支裡有 23 支（480p、Ref2V Turbo 4 步）。
  加一句「沒有人說話」沒有用（試了兩支，都念出來）。描述改寫英文，只有台詞用中文，放在 `<d>…</d>` 裡：有台詞的 16 支都只說台詞（兩支各錯一個詞），
  沒有台詞的 50 支都沒發現念出描述（其中同一個揮手場景的 3 支，有一聲短短的招呼）。這是用語音辨識和頻譜檢查的，沒有用人耳聽過，
  音樂很大聲時可能漏掉很短的字。
- **參考模式的主角往旁邊漂**：這是預設 v0.1 轉接器的已知問題（[參考素材與延伸](references.zh-TW.md)）。

## 回報

- [回報錯誤](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml)：在哪一步失敗、你的 Mac、版本、縮短個人路徑後的指令，以及實際發生的狀況。
- [回報你的時間](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)：晶片、記憶體、指令與每次執行的時間。

---

← 上一步：[社群模型](community-models.zh-TW.md) · 下一步：[致謝與授權](credits.zh-TW.md) →
