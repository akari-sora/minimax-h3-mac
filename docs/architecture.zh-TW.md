[首頁](../README.zh-TW.md) / 整體架構 · [English](architecture.md) · 繁體中文 · [简体中文](architecture.zh-CN.md)

# 整體架構

寫給第一次打開這個儲存庫的開發者：哪些專案是一組的、從提示詞到 MP4 中間發生什麼事、哪個檔案做什麼。內容依 v0.4.0 的程式碼寫成。

- [有哪些專案](#有哪些專案)
- [從提示詞到影片](#從提示詞到影片)
- [模組](#模組)
- [預設組合與開關](#預設組合與開關)
- [怎麼證明一項改動](#怎麼證明一項改動)

## 有哪些專案

```mermaid
flowchart TD
  nodes["<b>ComfyUI 節點</b><br/>comfyui-mac 分支<br/>GPL-3.0"]
  skill["<b>Agent skill</b><br/>h3-colab-skill<br/>mac-mlx 分支<br/>MIT"]
  engine["<b>引擎：本儲存庫</b><br/>mac-m6 分支<br/>Apache-2.0"]
  weights[("<b>你磁碟上的權重</b><br/>MiniMax H3 Community License")]
  nodes -->|"寫一份工作單給"| skill
  skill -->|"啟動"| engine
  engine -->|"讀取"| weights
```

- **引擎**，也就是本儲存庫：在 [MLX](https://github.com/ml-explore/mlx) 上跑的 Python 與 Metal 程式，把權重和提示詞變成影片、配音或圖片。不裝另外兩個也能用。它是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) 的 fork。
- **[Agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)：** 安裝引擎和權重、挑選設定、執行工作。可以用命令列、用你 Mac 上的網頁，或讓 AI agent 透過 MCP 呼叫。用哪個引擎版本寫在它的 [`mac/engine.json`](https://github.com/akari-sora/h3-colab-skill/blob/mac-mlx/h3-multimodal-colab/mac/engine.json)；安裝時用上游的 commit 加上一串修補檔組出那個引擎。
- **[ComfyUI 節點](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/README.zh-TW.md)：** 六個很薄的節點：五個各自寫一份工作單給 skill，再把影片、聲音或圖片交回來；第六個檢查安裝。skill 和引擎的 commit 都寫在 [`pin.json`](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/pin.json)。

引擎出新版時，要等這兩個檔案改了，另外兩個專案才會用到。三個專案都不含權重；權重有[自己的授權](credits.zh-TW.md#授權)。

## 從提示詞到影片

`scripts/generate.py` 呼叫 `generate_cli.py`；它讀完開關，就交給 `pipeline.py` 裡的 `MiniMaxH3Pipeline`。下面是這個 pipeline 跑一次的經過，虛線框的步驟只在你要求時才跑。

```mermaid
flowchart TD
  input["<b>提示詞</b>、圖片、錄音<br/>generate_cli.py"]
  text["<b>文字編碼器</b><br/>text_encoder.py"]
  cond["<b>圖片和錄音轉成 latent</b><br/>video_vae.py、audio_vae.py"]
  sound["<b>先做聲音</b><br/>pipeline.py、--sound-lora"]
  steps["<b>DiT 的每一步</b><br/>畫面和聲音一起<br/>dit.py，50 個 block 由 streaming.py 載入"]
  adec["<b>聲音解碼器</b><br/>audio_vae.py"]
  vdec["<b>畫面解碼器</b><br/>video_vae.py"]
  file["<b>MP4 和 WAV</b><br/>stream_mux.py 或 media.py，ffmpeg"]
  label["<b>AI 標示</b><br/>ai_label.py、--ai-label"]
  input --> text --> cond --> sound --> steps --> adec --> vdec --> file --> label
  classDef opt stroke-dasharray: 5 5
  class cond,sound,label opt
```

DiT（diffusion transformer）是負責畫的模型，有 330 億個參數，就算每個只用 8 bit 也放不進 24 GB。所以每個 `--profile` 和兩個預設組合走的都是低記憶體路線：記憶體裡一次只放一個部分，釋放之後才載入下一個。

| 階段 | 記憶體裡有什麼 | 快速路徑在這裡做什麼 |
|---|---|---|
| **文字編碼器** | 50 層裡的一層 | GPU 在算時先讀好後面兩層（`--text-encoder-fast-stream`） |
| **圖片、錄音** | 只有畫面模型的編碼器那一半（0.7 GB），或聲音模型 | 預設組合沒有做什麼；[更快的編碼](optimizations.zh-TW.md#開關)要另外開 |
| **開始之前** | 330 億個參數裡有 130 億個只跟雜訊程度有關，換成一張表（`adaln.py`） | 直接從磁碟讀這張表（`--adaln-disk-cache`） |
| **先做聲音** | 和下一列相同，換成 4 步 LoRA | 只有 `clean-24gb`：旁邊放一段很小、之後丟掉的影片，跑四次很短的前向 |
| **每一步** | 50 個 block 裡的一個；快速路徑再加上下一個 block 的 int8 權重（`--w8a8-prefetch`），以及最多 6 GB 重複使用的緩衝區（`--dit-cache-mb`） | 前向從四次變兩次（`--turbo-lora`、`--steps`）；除了權重，激活值也用 int8（`w8a8.py`）；幾個運算合成一次 Metal 運算（`lora_fused.py`）；`fast-24gb` 的第一次前向用小畫布（`latent_resize.py`） |
| **聲音解碼器** | 聲音模型 | 激活函數改用 Metal 核心（`audio_activation_metal.py`）；響度調到 -16 LUFS（`loudness.py`） |
| **畫面解碼器** | 畫面模型的解碼器那一半 | int8（`vae_w8a8.py`）、圖塊重疊較少、轉好的權重存在磁碟（`--video-vae-param-cache`） |
| **寫檔** | 沒有模型 | 解碼下一段畫面時，ffmpeg 就收下已完成的那一段（`--stream-mux`） |

- **記憶體比較大：** `--dit-resident-gb N` 讓用過的 block 留在記憶體，最多 N GB。`--no-low-memory` 讓文字編碼器和兩個解碼器也一直載著；DiT 還是逐個 block 載入，除非再加 `--no-stream-blocks` 而且不用 LoRA。
- **沒有 `--stream-mux` 時**，先解碼畫面，再解碼聲音，最後由 `media.py` 寫檔。
- **一次做好幾支：** `generate.py` 每次都從頭開始；`scripts/generate_worker.py` 會讓一些部分在兩支影片之間留在記憶體（[連續做好幾支](clip-worker.md)，英文）。
- **換一個模型：** `--transformer` 和它的 `--w8a8-weights`、`--text-encoder`，以及圖片用的 `--p-image`，都可以指到同樣格式的其他資料夾；`scripts/convert_community_model.py` 會把別人發布的模型轉成這種資料夾（[社群模型](community-models.zh-TW.md)）。
- **圖片**（P-Image-OSS）從 `image_pipeline.py` 走同一套 DiT 程式，文字編碼器和解碼器是它自己的。

## 模組

以下是 `minimax_h3_mlx/` 的全部檔案。想讀程式碼，從 `generate_cli.main` 開始，接著是 `MiniMaxH3Pipeline.__call__`，再來是 `dit.py` 和 `streaming.py`。

| 命令列 | |
|---|---|
| `generate_cli.py` | `generate.py` 的所有開關、檢查，以及執行 |
| `cli_presets.py` | `--preset`：包含的參數、量過的尺寸、各晶片的參數、缺檔檢查 |
| `overhead.py` | 記住 DiT 前後各階段的開關 |
| `worker.py`、`worker_server.py` | 一個行程做好幾支影片；同樣的事，走 Unix socket |
| `forward_profile.py` | 各階段的時間，寫成 JSON（`--forward-profile-json`） |

| Pipeline | |
|---|---|
| `pipeline.py` | 各階段的順序、先做聲音、草稿再精修、兩個解碼 |
| `packing.py` | 把文字、圖片、聲音和影片排成一個序列，共用一個時鐘 |
| `scheduler.py` | 雜訊程度和 Euler 步進，影片和聲音分開 |
| `latent_resize.py` | 從第一步的小畫布放大到完整畫布（`--draft-upsample`） |
| `clip_tail.py` | 從前一支影片的 latent 接下去（`--save-tail`、`--hold-tail`） |

| 模型 | |
|---|---|
| `config.py` | 模型的各種尺寸 |
| `dit.py` | diffusion transformer 本體 |
| `text_encoder.py` | Qwen3-VL-32B 的前 50 層；有圖片時加上它的視覺部分 |
| `adaln.py` | 取代 AdaLN 投影的那張表 |
| `turbo_lora.py`、`native_turbo_lora.py` | 逐個 block 讀 LoRA：PEFT 檔，以及引擎自己的格式 |
| `lora_fused.py`、`base_fused.py` | 幾個運算合成一次 Metal 運算：有 LoRA 的，和沒有 LoRA 的 |
| `block_cache.py` | 跳過結果幾乎不變的 block（`--block-cache`；有損，預設組合不用） |

| 權重與量化 | |
|---|---|
| `load.py` | 載入官方發布的權重 |
| `streaming.py` | 逐個 block 載入 DiT，或把 block 留著 |
| `selective_loading.py` | 從 safetensors 檔只讀需要的張量 |
| `quantize.py`、`activation_quant.py` | 2 到 8 bit 的權重；用真實激活值校準的 INT8 |
| `w8a8.py` | 在 GPU 的矩陣單元上做 int8 權重乘 int8 激活值 |

| 解碼器 | |
|---|---|
| `video_vae.py` | 畫面和 latent 互轉，分圖塊處理 |
| `vae_w8a8.py` | int8 的畫面解碼器 |
| `fast_encoder.py` | 用矩陣乘法做的畫面編碼器（`--video-vae-encode-matmul`） |
| `audio_vae.py`、`audio_activation_metal.py` | 聲音和 latent 互轉；它的激活函數做成 Metal 核心 |

| 圖片（P-Image-OSS） | |
|---|---|
| `image_cli.py` | `generate_image.py` 的命令列 |
| `image_pipeline.py` | 用同一個 DiT 做文字生圖和圖片編輯 |
| `image_text_encoder.py`、`image_vae.py` | 它的 Qwen3-VL-4B 文字編碼器和解碼器 |

| 聲音與影片檔 | |
|---|---|
| `media.py`、`stream_mux.py` | 寫 MP4 和 WAV：最後一次寫，或邊解碼邊寫 |
| `media_input.py`、`media_tools.py` | 用 ffmpeg 讀錄音和影片；找出 ffmpeg 在哪 |
| `loudness.py` | 整段聲音用同一個增益（`--audio-loudness-lufs`） |
| `picture_tone.py`、`join_tone.py` | 讓顏色和第一張圖一致，或和前一支影片一致 |
| `ai_label.py` | 把檔案標示為 AI 生成（`--ai-label`） |
| `media_metrics.py` | 比較兩支做好的影片；生成時不用 |

| 授權、下載、檢查 | |
|---|---|
| `license_gate.py` | 下載權重或建構權重檔之前，先問你是否同意模型授權 |
| `asset_manager.py`、`asset_preflight.py` | 下載並驗證權重；檢查本機檔案的標頭 |
| `doctor.py`、`cleanroom_smoke.py` | 檢查安裝；檢查裝好的套件寫得出 MP4 |

| 實驗，生成時不用 | |
|---|---|
| `macsol_reference.py`、`macsol_metal.py` | 一種稀疏注意力，後來沒有做成開關 |
| `block_local_reshard.py` | block 的另一種檔案排法 |

建構權重、量測和檢查用的腳本：[scripts/README.md](../scripts/README.md)（英文）。做好的影片和提示詞：[examples/README.md](../examples/README.md)（英文）。`reference/` 是 diffusers 的 MiniMax H3 原始檔，有些測試拿它來比對；`research/` 是上游專案的舊工作筆記。

## 預設組合與開關

預設組合就是一串普通的開關。你自己加的開關優先，`--print-argv` 會印出最後的指令。兩個預設組合都只跑量過的那一種情況：文字生成影片、864x480、5 秒。差別在這裡：

| | `--preset fast-24gb` | `--preset clean-24gb` |
|---|---|---|
| 適合 | 快點看到影片 | 有人臉的影片 |
| 兩步畫面的第一步 | 448x256 | 完整的 864x480，加 `--draft-carry-noise` |
| 2 步 LoRA 的強度 | 1.0 | 0.7 |
| 聲音 | 多跑一步不含畫面的，`--audio-extra-steps 1` | 先用 4 步 LoRA 做好，`--sound-lora` |
| 一支影片的時間 | 比較快 | 約一倍半 |

兩台 Mac 的時間：[狐狸測速](fox-benchmark.md)（英文）。

跟速度有關的開關分兩種。

**輸出相同：** 開或不開，MP4 和 WAV 都是同一個檔案，每個位元組都一樣。它們只改變計算的方式：

- 讀檔與快取：`--text-encoder-fast-stream`、`--adaln-disk-cache`、`--w8a8-prefetch`、`--dit-cache-mb`、`--dit-resident-gb`、`--video-vae-decoder-only`、`--video-vae-param-cache`
- DiT：`--lora-fused-*`、`--w8a8-fused-*`、`--base-fused-kernels`、`--sdpa-out-concat`、`--adaln-affine-metal`、`--w8a8-tile`、`--w8a8-fc2-split-k`、`--sdpa-serial-heads` 和它的 `-min-rows`
- 解碼與寫檔：`--audio-fast-activation`、`--stream-mux`、`--video-vae-no-block-eval`、`--video-vae-one-pass-kernels`、`--video-vae-gemm-tile`、`--video-vae-gpu-post`，以及搭配 int8 解碼器的 `--video-vae-batch-tiles`

**有損：** 影片會不一樣。原始的 4 步指令（Turbo v4 LoRA，在完整畫布上跑四次前向）本來就用量化過的權重：INT8 的 DiT、4-bit 文字編碼器、bfloat16 畫面解碼器。兩個預設組合再往下走，所以相對它都是有損的：

- 步數較少，換 LoRA 或降低強度：`--steps`、`--turbo-lora`、`--turbo-lora-scale`、`--audio-extra-steps`、`--sound-lora`
- 第一步用較小的畫布，只有 `fast-24gb`：`--draft-resolution`、`--draft-upsample`
- 除了 int8 權重，激活值也用 int8：`--w8a8-weights`、`--video-vae-w8a8`
- 捨入不同：`--fc2-split-k`、`--video-vae-fast-qk-norm`
- 圖塊不同：`--video-vae-decode-overlap`、`--video-vae-tight-tiles`
- 聲音調大或調小：`--audio-loudness-lufs`

預設組合最後面那幾個開關，以及它在 M6 或 M5 Ultra 上多加的，都屬於第一種：跑得更快，檔案不變。

開關的說明在哪裡：`python scripts/generate.py --help` 列出全部；哪些輸出不變，看上面的清單。跟速度有關的開關做什麼、省多少，在[開關](optimizations.zh-TW.md#開關)；有損的開關代價是什麼，在[品質](quality.zh-TW.md)。

## 怎麼證明一項改動

1. **輸出相同要看雜湊。** 開和不開，MP4 和 WAV 的 md5 都要一樣。`tests/` 裡的測試用不需權重的小模型比對各個部分。
2. **時間要輪流量。** 同一台 Mac、同一工作階段，先暖機，新舊指令輪流跑，取中位數。倍數只用同一工作階段的時間算。每次執行的紀錄在 `docs/data/`，方法在[測速與方法](bench-method.zh-TW.md#方法)。
3. **有損的改動要看過。** 和同一個模型、同一個 seed、不走捷徑的結果比：銳利度、動態和閃爍有上下限，語音有評分，影片要有人看過（[如何評判品質](quality.zh-TW.md#如何評判品質)）。新的尺寸要通過這一關，並在 24 GB 的 Mac 上量過，才會進預設組合。
4. **每種晶片都要量。** 對 M5 Ultra 有用的，可能讓 M6 變慢。要在那種晶片上實際跑過、確定變快，預設組合才會給它自己的開關（`cli_presets.py` 裡的 `CHIP_FLAGS`）。目前有 M6 和 M5 Ultra。

### 執行測試

完成[安裝](install.zh-TW.md)後，在同一個環境裡：

```bash
pip install pytest
python -m pytest tests
```

不需要權重，在 24 GB 的 M6 上約三分鐘。沒有裝 torch 和 diffusers 時，和 PyTorch 原版比對的測試會略過。

---

[腳本](../scripts/README.md)（英文）· [最佳化](optimizations.zh-TW.md) · [品質](quality.zh-TW.md) · [排錯](troubleshooting.zh-TW.md)
