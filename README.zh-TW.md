# 在 Mac 上執行 MiniMax-H3：24GB MacBook 跑滿精度，24GB Apple M6 跑兩步快速路徑

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文

<p align="center">
  <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="秋天森林裡的銀白色狐狸，24 GB Apple M6 以快速路徑生成"></a>
</p>

<p align="center"><sub>以 MiniMax H3 AI 生成 · 點圖播放含聲音的 mp4 · 864x480、5.17 秒、立體聲 ·
24 GB Apple M6 Mac mini 上 <b>91.5 秒</b> · 同一工作階段的原始 4 步指令為 441.3 秒，<b>4.82x</b></sub></p>

**Apple M5 Ultra · 256 GB** 跑同一段狐狸提示詞，快速路徑 **25.10 秒**，原始 Turbo-v4 為 148.88 秒（5.93 倍）。
[兩台 Mac 的指令與逐次數據](docs/fox-benchmark.md) · 快取預熱後各跑三次，取中位數。原始與快速路徑生成的影片不同。

> 本儲存庫是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）的 fork。
> 上游專案主要由 [Argus](https://github.com/lbx154/Argus) agent 打造，透過 MLX 權重串流在 Apple Silicon 上執行
> MiniMax-H3。這個 fork（`mac-m6` 分支）在 24GB Apple M6 Mac mini 上跑文字、關鍵影格與參考模式（參考模式請看下面的 Ref2VA
> 說明），並新增一條需主動開啟的兩步快速路徑、配音、對嘴到錄音，以及 P-Image-OSS 圖片。下方的
> [滿精度路徑](#滿精度路徑上游指南)是上游的指南，並持續更新。

**建立在這些成果之上：** MiniMax 的 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) ·
[Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) 的 MLX 權重串流執行環境 ·
[PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) 較早的 MLX 移植 ·
[water1234](https://huggingface.co/water1234) 的校準 INT8 DiT 與 MLX Turbo-v4 LoRA ·
[larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) 最初發布的 Turbo LoRA ·
[pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) 的 pDMD 2-NFE LoRA ·
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) 的 Ref2V Turbo v0.1 LoRA ·
[LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 的 768p Turbo 與 Ref2V Turbo v1.0 768p LoRA ·
Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)。授權與細節見 [NOTICE](NOTICE)。

## 快速上手：快速路徑

在 24GB 記憶體的 Apple Silicon Mac 上做出上面那段狐狸影片。需要 Python 3.12，以及用來安裝 ffmpeg 的
[Homebrew](https://brew.sh)。權重受 [MiniMax-H3 授權](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)約束，
下載前請先讀過。`hf auth login` 可省略，登入後就不受匿名下載的速率限制。三個下載合計約 117 GB，其中 67 GB 是用來建構
4-bit 版本的 BF16 文字編碼器；你自行建構的兩個權重檔另外佔空間。

**安裝**

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

**權重**：從官方來源下載固定版本（本儲存庫不鏡像任何權重），再在你的 Mac 上建構一次 4-bit 文字編碼器與 W8A8 DiT 權重檔：

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "FL2VA/*" --exclude "FL2VA/transformer/*" --local-dir models/MiniMax-H3
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora
python scripts/quantize_text_encoder.py --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit --bits 4 --group-size 64 --num-layers 50
python scripts/convert_int8_w8a8.py --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --out models/H3-W8A8-hadamard
```

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、立體聲）：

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

<details>
<summary>91.5 秒需要哪些參數、第一次執行、記憶體、ffmpeg</summary>

- 上面每個參數都在實測 91.5 秒的那幾次執行裡，只有 `--w8a8-fc2-split-k 2` 是之後才加的（mp4 與 WAV 相同，時間變化在每次
  執行的差異範圍內）。那幾次執行另外加了 `--forward-profile-json FILE`：對照的兩邊都開著剖析器。少一個參數，就不再是實測的那條指令。
- 這條指令就是[預設組合](docs/performance.zh-TW.md#預設組合)（那裡依層分組列出參數），再加上 `--dit-cache-mb 6144`、以
  `--video-vae-w8a8 fused` 取代 `all`、`--w8a8-tile 128/64/4/2` 與 `--w8a8-fc2-split-k 2`。每個開關做什麼、省多少：
  [開關](docs/performance.zh-TW.md#開關)。
- 第一次執行會在 `cache/` 建立 AdaLN 與 VAE 參數快取，多花約 5 秒。快取的鍵取決於預設組合，不取決於提示詞，所以之後的執行
  都是暖的。
- 峰值記憶體約 10 GB，大部分是 `--dit-cache-mb 6144` 的 6 GB 緩衝快取。不加這個參數是 6.1 GB，約慢 4 秒（一次執行）。
- ffmpeg 從 `PATH` 找；要用別的，加 `--ffmpeg /path/to/ffmpeg` 或設定 `MINIMAX_H3_FFMPEG`。
- 時間是在 864x480、5 秒下量的。要做自己的影片，換掉提示詞與 seed。

</details>

> **Ref2VA 影片的主角可能橫向漂移。** 在同一張圖、提示詞與 seed 的 480×864 測試中，Comfy-Org v0.1 的水平位移為
> −182 px，LightX2V v1.0 768p 為 −0.2 px（各一支影片）。參考素材、影片延伸與錄音對嘴共用這條路徑。
> 想試 v1.0，可依[轉換說明](docs/audio-jobs.md#ref2va-the-v10-768p-adapter)手動設定 `--turbo-lora`。
> 目前公開的 skill 仍用 v0.1，純配音也沿用 v0.1。

## 新增：在 24GB Apple M6 上快 4.8x（快速路徑，需主動開啟）

![狐狸，相同提示詞與 seed：原始 4 步與快速路徑，同一工作階段](docs/img/m6-fox-same-session.webp)

<sub>由 MiniMax H3 以 AI 生成。相同提示詞與 seed（43），取自同一工作階段的對照（2026-12-21）：左邊是原始 4 步指令，右邊是
快速路徑。兩次執行是在同一台機器上先後進行的，不是同時執行；每個計時器以 40 倍速重播該次執行實測的總耗時。含聲音：
[原始設定 mp4](examples/m6-24gb-fox-fast/fox-864x480-stock.mp4)、[快速路徑 mp4](examples/m6-24gb-fox-fast/fox-864x480-fast.mp4)。</sub>

在搭載 Apple M6、24GB 記憶體的 Mac mini 上，一段 864x480、5 秒、帶立體聲音訊的影片：狐狸提示詞**只要 91.5 s，
原本需 441.3 s：4.82x**。這是同一工作階段的對照（2026-12-21）：原始指令與快速路徑交錯執行，各 3 次，以
`/usr/bin/time`（real）計時引擎指令，兩邊都和正式使用的工具一樣開著剖析器，每一組的重複執行輸出都相同（md5）。
這裡的快速路徑是 skill 實際執行的指令：下面的兩步預設組合，加上 `--dit-cache-mb 6144`、`--video-vae-w8a8 fused` 與
`--w8a8-tile 128/64/4/2`，引擎已含預取重疊的修正（不加 tile 為 94.3 s，4.68x）。skill 之後另外加上 `--w8a8-fc2-split-k 2`：輸出相同，時間變化在每次執行的
差異範圍內。它的 6 GB 緩衝快取讓峰值記憶體升到約 10 GB（不用它是 6.1 GB；原始指令 7.9-8.5 GB）。

第一次加速宣稱（2026-12-20）尚未加入上述三個參數與預取重疊修正：狐狸提示詞 113.2 s 對 443.1 s（3.91x），語音提示詞 113.0 s 對
443.9 s（3.93x），各 3 次交錯執行；當時冷啟動的第一次執行約 118 秒，不開剖析的檢查為 3.75x。

**量測機器：** 24GB 的 Apple M6 Mac mini（快速路徑、各模式與新工作）與 256GB 的 Apple M5 Ultra（快速路徑、配音、對嘴與圖片）。
上游的滿精度與 INT8 路線是在 24GB 的 M4 Pro MacBook Pro 上量測的。快速路徑還沒在 M1–M4 晶片上量測過；
如果你跑了，請[回報你的時間](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

![總耗時：原始設定、先前的快速路徑與快速路徑](docs/img/perf-walltime.svg)

### 4.82x 從哪裡來

在 24GB M6 上同一工作階段的對照中，原始指令 441.3 秒，快速路徑用預設 GEMM tile 為 94.3 秒，加上 `--w8a8-tile 128/64/4/2` 為 91.5 秒
（各 3 次，交錯執行）。下面每一項都是命令列開關，預設關閉。依它們對輸出的影響，分成三組：

| 組別 | 開關 | 輸出 | 量測 |
|---|---|---|---|
| **位元完全相同的工程改進** | 更快的文字編碼器串流、AdaLN 磁碟快取、五個支援 LoRA 的融合 Metal 核心、W8A8 路徑的排程（下一個 block 預取、所有投影共用一個 int8 GEMM tile；W8A8 權重本身在下一列）、只載入解碼器並使用參數快取的 VAE、DiT 緩衝快取 | 開與不開，mp4 與 WAV 都相同（md5），同一 seed | GEMM tile 在同一工作階段：94.3 → 91.5 秒（各 3 次）；其餘是兩步路徑上各跑一次的 A/B（[開關表](docs/performance.zh-TW.md#開關)） |
| **近似，對照同一個模型評判** | W8A8 DiT 權重（int8 權重與 int8 激活，經 Hadamard 旋轉）、int8 影片 VAE 解碼器、較緊的 VAE 解碼 tile | 輸出會變，但在[設定的門檻](docs/performance.zh-TW.md#如何評判品質)內：W8A8 DiT 對反量化 DiT，狐狸的銳利度 1.00x、動態 1.01x；融合 int8 解碼器對 bf16 的原始影格 PSNR 為 51.9 dB；VAE 解碼 tile 沒有單獨的數字 | int8 解碼器是各跑一次的 A/B（[開關表](docs/performance.zh-TW.md#開關)）；W8A8 DiT 與 VAE 解碼 tile 沒有單獨計時 |
| **需主動開啟的取樣改變** | 以 pDMD 2-NFE LoRA 取代 4 步 Turbo-v4 LoRA，兩次前向的第一次在 448x256 草稿畫布上，再加一步純音訊去噪（`--audio-extra-steps 1 --audio-extra-context none`） | 同一 seed 下是另一段影片（見上圖），以模型分數（每個 seed 各一次）與肉眼評判：語音 DNSMOS OVRL 在 seed 44 為 2.84（原始設定 2.85），seed 43 為 3.10（原始設定 2.62），不加音訊步時為 2.36 / 2.33；SyncNet 偏移不變（-1 格），唇形同步沒有變差 | 音訊步：+5.0 秒（一次）；兩步取樣沒有和其他組分開計時 |

4.82x 在這三組之間怎麼分（例如原始 4 步指令加上位元相同的開關，對照原始指令）還沒量測，所以這裡不給比例。

![音訊品質：DNSMOS SIG 與 OVRL](docs/img/perf-audio.svg)

完整的預設組合指令、權重（只附官方連結）、逐一開關的 A/B、各階段耗時、品質評判方法與限制，請見
**[docs/performance.zh-TW.md](docs/performance.zh-TW.md)**。全部數據都在一台裝置上量測，計時只用一個 seed；
原始路徑不變。

### 其他 Mac 移植

另外兩個專案也公開了同樣畫面大小在 Apple Silicon 上的時間，兩者都值得一看：它們提供 ComfyUI 工作流、更大記憶體的
檔位，以及本 fork 沒有的品質模式。每一列都是該專案自己公開的數字，取自其 README（2026-12-21）；我們沒有重跑。

| 專案 | 數字出處 | 晶片與記憶體 | 片段 | 取樣 | 耗時 |
|---|---|---|---|---|---|
| [MacOS-H3-Speedrun](https://github.com/EvolvingLMMs-Lab/MacOS-H3-Speedrun)（EvolvingLMMs-Lab；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 測試機（512 GB）；其 README 註明 24 GB 工作流尚未在實體 24 GB Mac 上驗證 | 864x480，約 5 秒 | Turbo4，4 步 | 239.27 秒（24 GB 工作流）、216.60 秒（32 GB，常駐）、208.98 秒（48/64 GB，BF16-pruned） |
| [ComfyUI-MiniMax-H3-MLX-SolAttn](https://github.com/yshenaw/ComfyUI-MiniMax-H3-MLX-SolAttn)（yshenaw；ComfyUI、MLX、SolAttn） | 其 README | Apple M3 Ultra 測試機；其 README 註明 24 GB 預設尚未在實體 24 GB Mac 上跑過 | 864x480，124 格 | Turbo4，4 步 | 239.27 秒（24 GB 預設；與上一列同一個數字） |
| 本 fork | 本儲存庫 | Apple M6 Mac mini，24 GB | 864x480，124 格（5.17 秒） | pDMD 2 步（第一步在 448x256 草稿上）＋1 次只算聲音 | 91.5 秒（快速路徑）；同一工作階段的原始 4 步 Turbo 指令 441.3 秒 |

晶片與步數都不同，不能直接當成速度倍數比較。

## 新增：配音、對嘴到錄音，以及圖片（需主動開啟）

三種原樣指令列做不到的工作。每個開關預設關閉；不用任何一個開關的指令執行的是同一套程式碼（原樣影片的 md5
不變）。時間是引擎的總耗時，快取已暖，除非另外註明，皆為 3 次的中位數；工作執行器在外面還會加上自己的行程啟動與
檢查時間。

![兩台 Mac 上的配音、錄音驅動的影片與圖片](docs/img/perf-jobs.svg)

### 配音

`--audio-only` 只產生 Ref2VA 影片的聲音，畫布為 32x32，輸出 WAV。單獨使用 `--ref-audio`，可以讓它用最多三段參考錄音的
音色。使用 4-bit Ref2VA DiT（由 `scripts/build_stream_quant.py` 逐個分片建構），並讓它的 block 常駐
（`--dit-resident-gb`），一句 5.1 秒的台詞在 **24 GB 的 M6 上要 15.45 秒**（原樣指令 64.3-64.7 秒；峰值約 12.7 GB），
在 **M5 Ultra 上要 6.1 秒**（原樣 32.4 秒）。4-bit DiT 在四種音色上的分數與 BF16 相當（字元錯誤率 0，平均 DNSMOS SIG
3.26 對 3.27），但音色會略有改變（同一 seed 下與 BF16 台詞的說話人相似度為 0.91，一句台詞）。`scripts/generate_worker.py` 在
同一個行程中跑多句台詞：五句一批在 M5 Ultra 上少花 14 %，每個 WAV 都與單獨執行時的檔案相同。

### 對嘴到錄音

`--drive-audio FILE` 把一段錄音（說話或唱歌）鎖進影片自己的音訊列：它們在每次前向都是乾淨的、從不被去噪，mp4 的
聲音就是那段錄音本身（相關係數 0.99998）。畫面則依錄音生成。以 v0.1 Ref2V Turbo 轉接器量測（見最上面的 Ref2VA 說明）：
7 支可評分的鎖音影片 SyncNet 偏移都是 0；在全部五組純文字
的對照中，它的分數都高於「未鎖音對照組的畫面再配上這段錄音」（信心值 5.81-5.98 對 4.74-5.48）。一支 5 秒 480x864
的影片，用 W8A8 Ref2VA DiT 在 **M6 上要 276.8 秒**（BF16 為 404.9 秒；各一次），在 **M5 Ultra 上要 53.7-56.7 秒**（BF16
常駐為 62.8 秒）。W8A8 DiT 在同一 seed 下會產生另一支影片，分數相近（SyncNet 在 M5 Ultra 的四支影片上為 4.89 對
5.10，在 M6 上為 6.33 對 6.05；銳利度相當）。

### 用 P-Image-OSS 生成圖片

`python -m minimax_h3_mlx.image_cli` 在這個引擎上執行 Pruna AI 的 [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)
（一個建立在 MiniMax-H3 之上的圖片模型）：文字生成圖片，以及用 1 到 8 張輸入圖片做編輯。一張 1024x1024 的圖片在
**M6 上要 27.4 秒**，在 **M5 Ultra 上要 6.1 秒**；2048x2048 則分別是 **79.8 秒**與 **17.4 秒**（合併的 W8A8 權重檔）。
在同一台 M5 Ultra 上，diffusers 跑 PyTorch（MPS、BF16）每張 1K 圖片要 5.6-5.9 秒（另需 17.7 秒載入），每張 2K
圖片要 22.3 秒。`--batch` 在同一個行程中跑多張圖片（批次中的一張 1K 圖片：3.7 秒），每張 PNG 都與單獨執行時逐位元組
相同。

![P-Image-OSS：文字生成圖片與編輯](docs/img/p-image-samples.jpg)

<sub>由 P-Image-OSS 在這個引擎上以 AI 生成：雪地裡的狐狸（文字生成圖片）、同一隻狐狸圍上紅圍巾（編輯）、戴上第 4 張的帽子（兩張圖的編輯），以及那頂帽子（文字生成圖片）。</sub>

權重（只附官方連結；本儲存庫不鏡像任何權重）：

| 工作 | 權重 | 授權 |
|---|---|---|
| 配音、對嘴 | MiniMax-H3 Ref2VA transformer（[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)）與一個以 `scripts/convert_comfy_lora_to_mlx.py` 轉換的 Ref2V Turbo 4-step LoRA：影片用 LightX2V 的 v1.0 768p（[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)），配音用 Comfy-Org 的 v0.1（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)）；你用 `scripts/build_stream_quant.py` 自行建構的 4-bit 權重檔（約 25 GB），或用 `scripts/convert_int8_w8a8.py` 建構的 W8A8 權重檔（約 18 GB） | MiniMax H3 Community License |
| 圖片 | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) 與它在 [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy) 中的 LoRA，固定版本記錄在 `minimax_h3_mlx/p_image_assets.json`，以 `scripts/fetch_p_image.py` 下載（約 15 GB）；可選擇用 `scripts/build_p_image_w8a8.py` 建構合併的 W8A8 權重檔 | MiniMax H3 Community License；文字編碼器中的 Qwen3-VL-4B 部分為 Apache-2.0 |

開關、做法、品質檢查與每一項量測：[docs/audio-jobs.md](docs/audio-jobs.md)、[docs/p-image.md](docs/p-image.md)（英文），
以及效能頁 [docs/performance.zh-TW.md](docs/performance.zh-TW.md)。

## 在 24GB Apple M6 Mac mini 上跑文字、關鍵影格與參考模式（`mac-m6` 分支）

| 文字生成影片 + 音訊 | 首影格 → 影片 + 音訊（I2VA） | 首尾影格 → 影片 + 音訊（FL2VA） |
|:---:|:---:|:---:|
| ![文字生成影片](docs/img/m6-24gb-fox-t2va.webp) | ![I2VA](docs/img/m6-24gb-fox-i2va.webp) | ![FL2VA](docs/img/m6-24gb-fox-fl2va.webp) |
| 8 NFE，650 秒，峰值 13.2GB | 4 NFE，392 秒，峰值 12.9GB | 4 NFE，415 秒，峰值 12.9GB |

768×448、24 FPS、5.17 秒立體聲，INT8 DiT + 原生 MLX Turbo，裝置是 Apple M6、24GB 記憶體的 Mac mini
（預覽為裁切後的無聲循環；[帶聲音的 MP4、提示詞與指令](examples/m6-24gb-fox/)為原尺寸）。
兩段關鍵影格影片用的首影格和尾影格，就是文字生成影片那段的第一個影格和最後一個影格：

![關鍵影格與生成影格](docs/img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>從左到右：作為首影格輸入的關鍵影格、生成的第 0 個影格（PSNR 30.0 dB）、生成的第 123 個影格（PSNR 31.3 dB）、作為尾影格輸入的關鍵影格。</sub>

上游本來就有關鍵影格模式（I2VA / FL2VA），也能載入 Ref2VA 權重。這個分支修正關鍵影格路徑，讓它能在 24GB 記憶體裡執行
（原本跑不動），並新增 Ref2VA 的參考圖、參考聲音、參考影片與影片續寫的請求路徑（見最上面的 Ref2VA 說明）。在 M6 上，同一個 INT8
配方要 650 秒，下面的 M4 Pro 要 1,378 秒（2.1 倍）：

![M6 上各模式的耗時與峰值記憶體](docs/img/m6-24gb-modes.svg)

實測資料、參數與每項修正：[docs/apple-m6-24gb.md](docs/apple-m6-24gb.md)（英文）。

## 常見問題

**快只是因為步數少嗎？** 不只。一部分來自需主動開啟的兩步取樣；一部分來自工程改進，輸出位元完全相同（md5 相同），或在量測過的
門檻內改變。見 [4.82x 從哪裡來](#482x-從哪裡來)；4.82x 在它們之間怎麼分還沒量測。兩步取樣的影片用 DNSMOS（語音品質）、
SyncNet（唇形同步）、Whisper 語音辨識（說出的字）檢查，並以肉眼對照同一 seed 的原始設定影片，就像上面的並排比較。

**為什麼用 dense attention，不用 SolAttn？** 上表的兩個 ComfyUI 移植用的是 SolAttn。這個 fork 到目前為止保留精確的 dense
attention，這樣每個工程開關都能用 md5 對照不開它的輸出。這裡的實測均用 dense attention，未計入 int8 或 sparse attention 的實驗結果。

**M1-M4 能跑嗎？** MLX 在所有 Apple Silicon Mac 上都能跑，所以快速路徑在 24GB 以上的 M1-M4 Mac 上應該可以，但我們還沒在那些
機器上測過（上游的滿精度與 INT8 路線是在 24GB 的 M4 Pro 上量測的）。如果你試了，請[回報你的時間](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

**這是怎麼開發和驗證的？** 用 AI 程式代理開發，就像上游主要由 Argus agent 打造。檢查方法是固定的：4.82x（24GB M6）來自同一工作階段的
對照（原始指令與快速路徑交錯執行，各 3 次）；每個稱為位元相同的開關都要過 md5 關卡（開與不開，mp4 與 WAV 相同）；
音訊與唇形同步用 DNSMOS、SyncNet 與 Whisper 評分；每次推送前，由另一個沒有寫這次改動的驗證代理（verifier agent）檢查差異和
其中的說法。只跑一次的數字（例如逐一開關的 A/B）都會註明。

# 滿精度路徑（上游指南）

這份 README 接下來是上游的指南，並持續更新：在 24GB 的 M4 Pro MacBook Pro 上用原始 BF16 DiT 與文字編碼器（一段 1344x768
的影片約 48 分鐘），然後是校準 INT8 路線。快速路徑請看[快速上手](#快速上手快速路徑)。

> **不用雲端 GPU，不用 80GB 顯示記憶體。** 這個專案讓一台 **24GB 記憶體的 Apple M4 Pro MacBook Pro**，透過 MLX 串流載入，直接執行 MiniMax-H3 原始 BF16 DiT、原始 BF16 Text Encoder，並生成帶立體聲音訊的 1344×768 影片。

## 已經實際跑通

我們在以下裝置上完成了端到端實測：

- **裝置**：MacBook Pro（Mac16,8）
- **晶片**：Apple M4 Pro，14 核心 CPU
- **統一記憶體**：24GB
- **DiT**：MiniMax-H3 上游原始 BF16，約 62GiB
- **Text Encoder**：上游原始 BF16 全精度權重
- **Turbo**：LightX2V MiniMax-H3-Turbo v1.0 4-step 768p，BF16
- **輸出**：1344×768、124 影格、24 FPS、5.17 秒立體聲音訊
- **總耗時**：**47 分 58.7 秒**
- **實測峰值記憶體 footprint**：約 **15.8GB**

### 實際生成效果

**提示詞：**

```text
A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement
```

- **[點擊觀看或下載 1344×768 生成影片](examples/bf16-turbo-768p/output-bf16-turbo-1344x768-5s.mp4)**
- [提示詞檔案](examples/bf16-turbo-768p/prompt.txt)
- 影片 SHA256：`b52a18e32f58fdfa387798e7cc1425bcb14f795797ec7168323b479e7bd49c85`

MP4 內已經包含 H.264 影片和 AAC 立體聲音訊，不需要另外下載 WAV。

---

## 這裡的「滿血」是什麼意思？

本專案支援兩條執行路線：

### 1. 原始 BF16 全精度路線

這是本 README 重點展示的路線：

- DiT 使用 MiniMax 官方發布的**原始 BF16 權重**；
- Text Encoder 使用上游**原始 BF16 權重**；
- Turbo LoRA 維持 BF16，不合併、不重新量化；
- VAE 使用上游原始權重；
- Attention 使用精確的 dense attention，沒有稀疏近似；
- 不跳過 DiT Block，不做低位元重建，不改變計算順序。

MiniMax-H3 的條件特徵讀取 `hidden_states[50]`，因此 Text Encoder 會嚴格執行模型實際需要的前 50 層，並回傳 final norm 之前的狀態。後 14 層本來就不屬於 H3 的條件計算路徑，繼續執行反而會改變模型輸入的語意。

### 2. 校準 INT8 路線

如果更在意磁碟用量和線性層速度，可以使用 Argus 校準 INT8 DiT：

- Text Encoder 預設仍可使用原始 BF16；
- DiT 切換為校準 INT8；
- Turbo 維持 BF16；
- 同樣支援低記憶體串流執行。

---

## 24GB Mac 為什麼裝得下 62GiB 的 BF16 模型？

關鍵不是把整個模型塞進記憶體，而是**只讓目前正在計算的權重常駐**。

### Text Encoder 串流載入

1. 暫時載入 BF16 Embedding，產生初始 hidden states；
2. 立即釋放 Embedding；
3. 使用一個可重複使用的 Decoder Layer 槽位；
4. 逐層載入並執行 H3 需要的 50 層；
5. 每層先以 `mx.eval()` 完成計算，再釋放權重；
6. 得到文字條件後，釋放整個 Text Encoder，再進入 DiT 階段。

### DiT 串流載入

原始 BF16 DiT 的 50 個主 Block 每個約 1.29GB。預設每次常駐兩個：

```text
1.72GB 靜態 DiT 權重
+ 2 × 1.29GB 目前的 BF16 Block
+ 目前的激活值、Attention workspace 與 Metal 緩衝區
```

Block 仍然嚴格依序執行。目前這一組計算並實體化（materialize）完成後，立即釋放，再載入下一組。模型總大小主要影響磁碟用量和讀取量，不再直接決定峰值統一記憶體。

---

# 完整部署教學：BF16 DiT + BF16 Encoder + 768p Turbo

## 1. 安裝環境

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
```

`requirements.txt` 與 `pyproject.toml` 相同：MLX、mlx-vlm、numpy、Pillow、safetensors、huggingface_hub、transformers，
以及 opencc-python-reimplemented 0.1.7（Apache-2.0，把繁體中文台詞轉成簡體）。

安裝並登入 Hugging Face CLI：

```bash
pip install -U huggingface_hub
hf auth login
```

執行前需要閱讀並接受 [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)。

## 2. 下載官方基礎資產與 BF16 Text Encoder

```bash
mkdir -p models

hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/*" \
  --exclude "FL2VA/transformer/*" \
  --local-dir models/MiniMax-H3
```

這裡會下載 tokenizer、processor、原始 BF16 Text Encoder、Video VAE 和 Audio VAE。

## 3. 下載官方原始 BF16 DiT

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/transformer/**" \
  --local-dir models/MiniMax-H3
```

BF16 Transformer 大約佔用 62GiB 磁碟空間，但執行時不需要整個常駐記憶體。

## 4. 下載 LightX2V 768p BF16 Turbo

```bash
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --revision e6346777701aa2b64d42ed058cdd71ae00e7cd52 \
  --local-dir models/Minimax-h3-Turbo-v1.0-4step-768p-bf16
```

固定的檔案資訊：

- 大小：`1,383,677,808` bytes
- SHA256：`1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c`
- Rank：128
- Alpha：128（程式會自動從 safetensors metadata 讀取）
- 建議 NFE：4
- Video sigma shift：6
- Audio sigma shift：3

## 5. 先做最小冒煙測試

第一次執行建議先確認模型路徑、記憶體和 MP4 封裝全部正常：

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A red panda waves from a tiny stage" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 64x64 \
  --duration 1 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --output out/bf16-smoke.mp4
```

## 6. 正式生成 1344×768、5 秒影片

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A cinematic red panda running through a misty bamboo forest, detailed fur, natural lighting, smooth coherent motion, cinematic camera movement" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3/FL2VA/transformer \
  --turbo-lora models/Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --turbo-lora-scale 1.0 \
  --sigma-shift-video 6 \
  --sigma-shift-audio 3 \
  --steps 5 \
  --low-memory \
  --stream-blocks \
  --stream-block-group-size 2 \
  --no-block-cache \
  --resolution 1344x768 \
  --duration 5 \
  --memory-limit-gb 24 \
  --require-muxed-mp4 \
  --forward-profile-json profiles/bf16-turbo-1344x768-5s.json \
  --output out/bf16-turbo-1344x768-5s.mp4
```

### 參數重點

- `--steps 5`：5 個 sigma grid points，對應 **4 次 DiT forward / 4 NFE**；
- `--sigma-shift-video 6 --sigma-shift-audio 3`：LightX2V 768p Turbo 的發布設定；
- `--stream-block-group-size 2`：每次常駐兩個 BF16 DiT Block，約 2.58GB；
- `--no-block-cache`：關閉近似殘差快取，保留完整計算；
- `--memory-limit-gb 24`：針對這次 24GB M4 Pro 實測的設定；
- 不需要手動傳入 `--turbo-lora-alpha 128`，程式會讀取檔案 metadata；明確傳入也等效。

## 7. 背景執行與查看進度

背景執行：

```bash
nohup caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "你的提示詞" \
  ...其餘參數... \
  > generate.log 2>&1 &

echo $! > generate.pid
```

查看日誌：

```bash
tail -f generate.log
```

典型進度：

```text
text encoder: full-precision weights, streaming 50 layers
loaded 34 static tensors (1.72 GB, BF16/full-precision)
main blocks stream lazily in groups of 2
step 1/4 ...
step 2/4 ...
step 3/4 ...
step 4/4 ...
wrote ...mp4
```

驗證生成的檔案：

```bash
ffmpeg -v error -i out/bf16-turbo-1344x768-5s.mp4 -f null -
```

沒有輸出錯誤，即表示影片和音訊可以完整解碼。

---

# 24GB M4 Pro 實測效能

本次實測生成 1344×768、124 影格、24 FPS、5.17 秒立體聲音訊：

| 階段 | 實測耗時 |
|---|---:|
| BF16 Text Encoder | 30.5 秒 |
| DiT Step 1 | 610.7 秒 |
| DiT Step 2 | 599.9 秒 |
| DiT Step 3 | 593.0 秒 |
| DiT Step 4 | 600.9 秒 |
| 四次 DiT 合計 | 2,404.5 秒（40 分 4.5 秒） |
| Video VAE 解碼 | 427.4 秒（7 分 7.4 秒） |
| Audio VAE 解碼 | 1.8 秒 |
| MP4 封裝 | 2.1 秒 |
| **端到端總耗時** | **2,878.7 秒（47 分 58.7 秒）** |

其他資料：

- 平均每次 DiT forward：**601.1 秒**；
- 峰值記憶體 footprint：約 **15.8GB**；
- 最大 RSS：約 **6.9GB**，Metal/IOSurface 使用不同的系統記帳方式；
- Attention：約佔非重疊 profiling 時間的 **50.1%**；
- 線性投影：約佔 **29.6%**；
- 模型載入：僅約佔 **0.6%**；
- 輸出 MP4：1344×768 H.264 + 32kHz stereo AAC，已通過完整解碼驗證。

這表示 768p 下的主要瓶頸是 dense attention 和 BF16 線性計算，而不是磁碟載入。加大 Block group size 只能減少少量切換開銷，不會讓多個 Transformer Block 平行執行。

實際耗時會隨提示詞長度、晶片型號、溫度、SSD 和背景負載而變化。

---

# 更省空間、更快：Argus 校準 INT8 + 原生 MLX Turbo

除了上面的原始 BF16 路線，本儲存庫還完整支援並實測了以下組合：

- **DiT**：[`water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8`](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8)；
- **Turbo**：[`water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX`](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX)；
- **Text Encoder**：截斷到 H3 實際使用的前 50 層，並以 MLX 4-bit 逐層串流載入；
- **VAE、tokenizer 與 processor**：來自 MiniMax-H3 官方 FL2VA 資產。

這裡的 Turbo 是我們已經轉換、校驗並發布的 **BF16 原生 MLX 串流目錄**，不是執行時臨時轉換，也不會合併或重新量化進 INT8 DiT。它保留原始 Larry v4-step600 EMA 適配器的全部 518 個 BF16 tensor 和 259 對 LoRA，記錄 `alpha=rank`，並拆分為 53 個依元件載入的 shard。

## 1. 下載 Argus INT8 DiT 與原生 MLX Turbo

```bash
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8

hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

需要 Hugging Face 中繼站時，在指令前設定：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

INT8 DiT 使用 group-size 32 的 MLX affine INT8，共 254 個量化 Linear，另外 4 個敏感投影保留 BF16。模型有效檔案約 37.8GB（十進位），不含 Text Encoder 和 VAE。

## 2. 建構低記憶體 MLX 4-bit Text Encoder

如果還沒轉換 Text Encoder：

```bash
python scripts/quantize_text_encoder.py \
  --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit \
  --bits 4 \
  --group-size 64 \
  --num-layers 50
```

串流路徑只對目前提示詞實際用到的 embedding 列做反量化，然後逐層載入 50 個 Decoder Layer，不會展開整個量化詞表，也不會讓完整的 Text Encoder 常駐記憶體。

## 3. INT8 + 原生 MLX Turbo 正式生成指令

```bash
mkdir -p out profiles

caffeinate -dimsu .venv/bin/python scripts/generate.py \
  "A luminous silver-white fox runs gracefully through an ancient enchanted autumn forest at blue hour, glowing fireflies spiral between moss-covered trees, golden leaves drift slowly through soft volumetric moonlight, cinematic low-angle tracking shot, shallow depth of field, exquisite detailed fur, magical realism, rich teal and amber color grading, smooth coherent natural motion, atmospheric and elegant, no text, no watermark" \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --turbo-lora-scale 1.0 \
  --profile quality \
  --low-memory \
  --stream-blocks \
  --resolution 768x448 \
  --duration 5 \
  --steps 9 \
  --seed 42 \
  --memory-pressure-guard \
  --no-block-cache \
  --dense-dequant-profile off \
  --require-muxed-mp4 \
  --forward-profile-json profiles/int8-turbo-768x448-5s.json \
  --output out/int8-turbo-768x448-5s.mp4
```

`--steps 9` 對應 8 次 DiT forward。原生 MLX Turbo 已記錄每個元件的 rank/alpha，因此**不要傳入** `--turbo-lora-alpha`；執行時 BF16 LoRA 更新會與 INT8 基座保持分離。

## 4. 24GB M4 Pro 實測結果

上述指令已在同一台 24GB M4 Pro MacBook Pro 上端到端跑通：

| 項目 | 實測結果 |
|---|---:|
| 解析度與影格數 | 768×448，124 影格，24 FPS |
| 影音長度 | 影片 5.1667 秒；立體聲音訊 5.152 秒 |
| Text Encoder | 23.4 秒 |
| AdaLN cache | 3.4 秒 |
| DiT | 8 NFE，平均 154.3 秒/NFE |
| **端到端總耗時** | **1,378.0 秒（約 23 分鐘）** |
| 最大 RSS | **約 12.0GB** |
| 輸出格式 | H.264 + 32kHz stereo AAC |

- **[點擊觀看或下載 INT8 + MLX Turbo 生成影片](examples/int8-turbo-768x448/output-int8-turbo-768x448-5s.mp4)**
- [查看六格預覽圖](examples/int8-turbo-768x448/contact-sheet.jpg)
- [提示詞檔案](examples/int8-turbo-768x448/prompt.txt)
- 影片 SHA256：`9912a4f1ed3e8b909cb63ad216a38dfd96a5230ab73c21273a0579f450043037`

輸出已通過 ffmpeg 完整影音解碼檢查；AAC 為 32kHz 雙聲道，且確實有聲音、非靜音。這個 INT8 是經過激活校準的品質候選，但量化本身並非數學上無損。

### 更多 INT8 + MLX Turbo 實測影片

- **[奶龍大戰貝利亞：點擊觀看或下載 480×864 直式影片](examples/nailong-vs-belial-480x864/nailong-vs-belial-int8-mlx-turbo-480x864-6s.mp4)**
- [六格預覽圖](examples/nailong-vs-belial-480x864/contact-sheet.jpg) · [完整提示詞](examples/nailong-vs-belial-480x864/prompt.txt)
- 設定：完整 BF16 Text Encoder、Argus INT8 DiT、原生 MLX BF16 Turbo、4 NFE、480×864、6.575 秒 H.264 + AAC
- SHA256：`9c17fdb2e85f37a4f7b836f17c950165378245fc01fca8051837d367fed5b4d8`

## 5. 可重現的 Turbo 轉換工具

通常直接下載上面的 `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` 即可。如果需要從 Larry 的原始發布重新驗證和打包：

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

# 模型與專案連結

- Argus Agent：<https://github.com/lbx154/Argus>
- 上游專案：<https://github.com/Argus-AiTeam/minimax-h3-mac>
- MiniMax-H3 官方權重：<https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus 校準 MLX INT8 DiT：<https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus 原生 MLX BF16 Turbo：<https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p，以及 Ref2V Turbo 4-step v1.0 768p LoRA（參考模式影片）：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Larry Turbo LoRA 原始發布：<https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA（快速路徑）：<https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step LoRA（配音、對嘴）：<https://huggingface.co/Comfy-Org/MiniMax-H3>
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
- **Comfy-Org**：配音所用的 Ref2V Turbo v0.1 LoRA：<https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V**：768p Turbo，以及參考模式影片所用的 Ref2V Turbo 4-step v1.0 768p LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers**（P-Image-OSS 的參考 pipeline）與 **mlx-vlm**（MLX 版的 Qwen3-VL 文字編碼器）。

Powered by MiniMax H3.

---

## 重要說明

- MiniMax-H3 權重受其原始 License 約束；
- 1344×768、5 秒的生成在 24GB M4 Pro 上實測接近 48 分鐘，不是即時推論；
- 目前的開源路徑使用 dense attention，MiniMax 官方的稀疏 Attention 實作並未隨權重公開；
- 「滿血 BF16」指推論使用上游原始 BF16 DiT/Text Encoder 權重與完整的 H3 計算路徑，不代表改變或繞過上游模型本身的架構定義。

**現在，一台 24GB 的 MacBook Pro，也能在本機完整跑起 MiniMax-H3。**

---

# 授權

- **程式碼：** Apache-2.0，見 [LICENSE](LICENSE)。上游程式碼由 Argus-AiTeam 及其貢獻者撰寫；這個 fork 新增、修改或刪除的
  每個檔案都列在 [MODIFICATIONS.md](MODIFICATIONS.md)。
- **模型權重：** 本儲存庫不包含任何權重；每個連結都指向官方來源。MiniMax-H3 適用
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)；該授權所定義的
  「Model Derivatives」（例如 INT8 DiT、Turbo 與 pDMD LoRA、你自行建構的 W8A8 權重檔）也同樣適用，並另受其自身授權
  約束（例如 pDMD LoRA 標示為 Apache-2.0）。Pruna AI 的 P-Image-OSS 與 Ref2V Turbo LoRA（Comfy-Org v0.1、LightX2V v1.0 768p）同樣適用這份
  MiniMax 授權；P-Image-OSS 的文字編碼器也以 Qwen3-VL-4B 為基礎，其中這些部分適用 Apache-2.0。該授權只在其
  「Applicable Territory（適用地區）」內有效，不包含歐盟、英國、大韓民國與美國，並附有可接受使用政策（Acceptable
  Use Policy）。下載前請先閱讀。
- **輸出：** 可接受使用政策要求，在公開環境分享機器生成的內容時，必須清楚且顯著地揭露。本儲存庫中的每段影片與
  每張影格都由 MiniMax H3 以 AI 生成，圖片則由 P-Image-OSS 以 AI 生成。
- 必要的聲明與出處標示見 [NOTICE](NOTICE)。
