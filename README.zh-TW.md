# ComfyUI-MiniMax-H3-Mac

[English](README.md) · 繁體中文 · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

在 ComfyUI 裡用 Apple Silicon Mac 跑 MiniMax-H3。這個節點包提供：文字生成有聲影片、首尾格生成影片、配音、
對錄音對嘴，以及 P-Image-OSS 生圖。全部用 MLX 在 GPU 上跑，引擎不用 PyTorch。

節點本身很薄：每個節點替 [h3-colab-skill](https://github.com/akari-sora/h3-colab-skill) 的 Mac 執行器
（`h3mac.sh`）寫一個工作，再把成品交回成 ComfyUI 的 VIDEO、AUDIO 或 IMAGE。規劃全部由 skill 做：選哪種任務、尺寸、
兩步快速路徑和每一個引擎開關，所以節點的速度和 skill 的命令列一樣。這個節點包透過 skill 鎖定[引擎 v0.4.0](https://github.com/akari-sora/minimax-h3-mac/tree/v0.4.0)。

## 這一版有什麼不同

- **臉和聲音乾淨了**：文字生成影片在 preview profile 改用新的兩步做法。舊做法會在臉上留下像痣的小黑點或深色筆畫；
  最容易出現小黑點的明亮特寫，480P 現在沒有了，後來做的 12 支有人的片子裡有一支有一顆小點。聲音底下的低頻轟聲也沒有了。
  代價是 480P、5 秒的片子比較久：24 GB 的 M6 要 132 秒，之前是 85 秒。舊做法還在：`recipe` 選 quick。
- **台詞不會再變成字幕**：5 秒的 preview，14 支文字生成的影片 0 支有字幕，之前同樣的 14 支有 9 支。
- **只有首格圖片的片子**：5 秒以內走三步（原本四步），比較快，臉像圖片裡的人的程度差不多。更長的、有尾格的走四步。
- **對嘴不再往旁邊滑**：提示詞要求鏡頭不動時，比較過的那支對嘴影片，主體的位移從 411 像素降到 1.8 像素。
- **從舊版升級的人，請再跑一次 setup 指令**：它會更新引擎，並多下載兩個 LoRA（3.9 GB）。在那之前，H3 Mac Check 會把每種工作都標成還不能跑。

## 節點

| 節點 | 輸入 | 輸出 |
|---|---|---|
| **H3 Text to Video (Mac)** | 提示詞、秒數（2–15）、解析度、比例、profile、seed、recipe（clean faces 或 quick） | VIDEO、AUDIO、info |
| **H3 Keyframes to Video (Mac)** | 首格和／或尾格（IMAGE）、提示詞、秒數、解析度、比例（auto 跟著首格）、profile、seed | VIDEO、AUDIO、info |
| **H3 Voice Line (Mac)** | 台詞（`S1: ...`、`S2 (whispering): ...`）或完整提示詞、語言、說話者描述、最多 3 段參考聲音（AUDIO）、秒數（0＝依台詞計算）、開頭墊詞、seed | AUDIO、info |
| **H3 Lip-sync to Audio (Mac)** | 錄音（AUDIO，最長 15 秒）、提示詞、模式（text，或 ref 加最多 3 張圖）、解析度、比例、profile、seed | VIDEO、info |
| **H3 Image (P-Image-OSS, Mac)** | 提示詞、尺寸（1K–2.7K）、比例、最多 8 張圖（提示詞第一個點名的那張就是要改的） | IMAGE、info |
| **H3 Mac Check** | （完整檢查開關） | 報告：skill 與引擎版本、哪些工作類型能跑、setup 指令 |

- **預覽**：每個生成節點都在圖上預覽成品，並存到 `output/h3mac/<種類>-<時間>-<亂數>/out/`，旁邊是這個工作的輸入檔和
  `manifest.json`。
- **info 輸出**：skill 對這個工作的結果（JSON）：seed、花的時間、尺寸、警告；影片另有 `path`（`fast`、`quick`
  或 `standard`）、成品檔案，以及 `picture_prompt`（畫面用了另一段提示詞時才有）。
- **快速路徑**：preview profile 時，5 到 10 秒的文字生成影片走兩步快速路徑，480P 和 720P 都可以；只有首格的片子，5 秒以內走三步，
  更長的、有尾格的走四步。這些都是有損的：成片和原本的 4 步指令不同。要用的權重由 setup 準備，用哪種做法由 skill 自己判斷。
- **quick**：`recipe` 選 quick，文字生成影片就用上一版的兩步做法，先看一眼構圖，時間約少三分之一。只能做 480P、16:9 或 9:16、5 秒、
  preview profile 的片子。臉上可能有小黑點，聲音底下有低頻轟聲，台詞可能變成字幕。
- **影片裡的台詞**：寫成 `<d>[Mandarin] 我們九點開門。</d>`。H3 喜歡把台詞寫進畫面，所以 5 秒的文字生成影片和 5 秒以內只有首格的片子，
  skill 用整段提示詞做聲音，畫面用的提示詞則拿掉說出口的話（只限 preview profile）。招牌這類要看得到的字會留著；提示詞要求字幕時就不拿掉。
  其他片子還是可能出現字幕。
- **尺寸**：影片是 480P 或 720P。Mac 的畫布上限是 768x1344 像素，所以 720P 的 21:9（或這麼寬的首格）在開始前就會被拒絕。
- **配音**：台詞一字不改照念。skill 會在前面加一句短的開頭墊詞再切掉，第一個字才不會被吃掉；也依台詞長度決定秒數。
  秒數請留 0：多給的時間會變成含糊音。
- **對嘴**：成品使用你的錄音。引擎會對齊可用幀數，結尾可能多出一小段靜音。ref 模式要在提示詞裡點名每張圖（`<Picture 1>` 或
  `@圖片1`），沒點名的圖不會用到。
- **提示詞**：照 skill 的提示詞指南寫（`skill/references/prompt-guide.md`，也可看
  [GitHub 上釘住的 commit](https://github.com/akari-sora/h3-colab-skill/blob/e540203429cf3feb5286c7dd2a7d6da5c28d139d/h3-multimodal-colab/references/prompt-guide.md)）。
  圖片寫成 `<Picture 1>` 或 `@圖片1`（同一段提示詞只用一種），錄音寫成 `<Audio 1>`。生圖節點改的是提示詞第一個點名的圖。

範例工作流（在 `example_workflows/`，ComfyUI 的範本瀏覽器裡也會列在這個節點包底下）：

| 檔案 | 做什麼 |
|---|---|
| `h3_mac_check.json` | 跑 H3 Mac Check |
| `h3_text_to_video.json` | 走快速路徑的文字生成影片：上游的狐狸提示詞、seed 43，就是引擎說明計時的那一段 |
| `h3_keyframes_to_video.json` | 先生一張圖，再生一段從這張圖開始的影片 |
| `h3_voice_line.json` | 兩個人的配音 |
| `h3_lip_sync.json` | 先生一段配音，再生一段對這段配音對嘴的影片 |
| `h3_image.json` | 文字生圖，再改這張圖 |

範例的 seed 都是固定的，重新執行工作流不會重跑。

## 需求

- Apple Silicon Mac，記憶體 24 GB 以上。引擎和 skill 的數字是在 24 GB 的 M6 和 M5 Ultra 上量的。
- 引擎加上每種工作約需 290 GB 硬碟空間：下載約 205 GB（影片 120 GB、配音與對嘴用的參考生成 70 GB、生圖 15 GB），其餘是 setup 在這台 Mac 轉換的權重。
- 有 V3 節點 API（`comfy_api.latest`）的 ComfyUI。測試版本：ComfyUI 0.49.0。

## 安裝

若已安裝其他版本的引擎，請在啟動 ComfyUI 的環境中，為 `H3MAC_HOME` 設定獨立的絕對路徑。
setup 會替換版本不符的 `$H3MAC_HOME/minimax-h3-mac` 目錄（預設為 `~/h3/minimax-h3-mac`）。
請保留 `H3_SKILL_DIR` 未設定的狀態，讓節點包驗證鎖定的 skill。

1. 在 ComfyUI 的上一層目錄下載[節點分支](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac)。

   ```sh
   git clone --branch comfyui-mac --single-branch --depth 1 https://github.com/akari-sora/minimax-h3-mac.git ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac
   ```

   也可以解壓縮 `ComfyUI-MiniMax-H3-Mac.zip` 或[分支 ZIP](https://github.com/akari-sora/minimax-h3-mac/archive/refs/heads/comfyui-mac.zip)，把解壓縮後的資料夾移到
   `ComfyUI/custom_nodes/` 下並命名為 `ComfyUI-MiniMax-H3-Mac`。打開該資料夾應該就能看到 `__init__.py`。
2. 重新啟動 ComfyUI，開啟該資料夾裡的 `example_workflows/h3_mac_check.json` 並執行。首次執行會下載約 5 MB
   的 skill，逐檔比對 `skill-manifest.sha256` 後安裝至 `skill/`。也可能下載 uv 和 Python 3.12。
3. 請先閱讀[模型授權與使用政策](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)，
   同意後才繼續（[義務摘要](#模型授權)）；setup 會下載權重。
   在終端機執行 **H3 Mac Check** 顯示的 setup 指令。使用預設位置時，可在 ComfyUI 的上一層目錄執行

   ```
   sh ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac/skill/scripts/h3mac.sh setup
   ```

   - 沒有 `uv` 的話，它會裝一個釘住版本的（檢查 sha256）。
   - 它抓 skill 釘住的那個 commit 的引擎、套上 skill 的補丁，並檢查每個引擎檔案。
   - 它跑 `uv sync --frozen`，再下載釘住版本的模型。
   - 引擎和模型放在 `~/h3`（用 `H3MAC_HOME` 改位置）。節點不會自己開始這個下載。

裝好後再跑一次 H3 Mac Check：每種工作都應該是 OK。

## 節點怎麼跑

```
節點輸入 ──► output/h3mac/<種類>-<時間>-<亂數>/
               inputs/*.png, *.wav      （IMAGE → PNG、AUDIO → 16-bit WAV）
               manifest.json            （一個工作，skill 的 manifest 格式）
          ──► sh skill/scripts/h3mac.sh run manifest.json --confirmed --profile <preview|quality>
               （規劃 → 引擎參數 → MLX 引擎；進度行 → ComfyUI 的進度條）
          ──► out/results.json + out/<id>.mp4 / .wav / .png
          ──► VIDEO（讀檔）、AUDIO、IMAGE、info
```

- **記憶體**：引擎要用掉 Mac 大部分的統一記憶體。ComfyUI 自己卸載模型在 Mac 上省不了多少：只是把模型移到 CPU
  那邊，用的還是同一塊記憶體。所以 ComfyUI 載入了大模型時，跑 H3 前先按 ComfyUI 的 **Free model and node cache**
  （或 `POST /free`）。每個節點開始前仍會卸下 ComfyUI 的模型並清空 GPU 快取；設 `H3MAC_COMFY_KEEP_MODELS=1` 就不做。
- **中斷**：ComfyUI 的中斷會停掉執行器，執行器再乾淨地停掉引擎。
- **一次一個工作**：skill 拿著 GPU 鎖（`H3MAC_HOME/run.lock`）。這台 Mac 上有別的 H3 工作在跑時，節點會等它跑完，每 1–2 秒檢查一次鎖。
- **關掉 ComfyUI** 會像中斷一樣停掉正在跑的工作。
- **錯誤**：skill 拒絕或略過的工作會變成節點錯誤，附上 skill 自己的原因。skill 的訊息（原因、錯誤、主控台的進度行）是中文。
- **冷啟動**：每次跑節點都是一次 `h3mac.sh run`，所以每個工作都要重新載入權重。skill 一批多個工作時的常駐 worker
  （連續配音、一批圖）不會延續到下一次節點執行。

### 環境變數

| 變數 | 預設 | 作用 |
|---|---|---|
| `H3MAC_HOME` | `~/h3` | skill 放引擎、模型、快取和 GPU 鎖的地方 |
| `H3_SKILL_DIR` | `<節點包>/skill` | 直接用你已經有的 skill 資料夾（不檢查釘住版本） |
| `H3MAC_COMFY_KEEP_MODELS` | 不設 | 設 `1`：H3 跑的時候保留 ComfyUI 的模型 |

skill 自己的開關也可以設在啟動 ComfyUI 的環境裡：`H3MAC_FAST_PATH=0` 回到以前的四步，`H3MAC_REF_TURBO=v0.1` 換回舊的對嘴轉接器。

不同引擎版本請使用不同的 `H3MAC_HOME`。設定後，節點顯示的 setup 指令會帶入這個變數。

## 速度

每個工作的引擎時間。前兩列是引擎 v0.4.0、不開 profiler 的實測，從載入模型到 MP4 做好，各暖機一次，再輪流各跑三次取中位數；其他列取自引擎和 skill 的說明，影片的多半只跑一次。跑節點時還要加上 skill 自己的工作。

| 工作 | Apple M6、24 GB | Apple M5 Ultra、256 GB |
|---|---|---|
| 文字生成影片，864x480、5.17 秒，快速路徑 | 131.8 秒（原本的 4 步指令：427.8 秒） | 27.7 秒（原本 118.9 秒） |
| 同一支，quick | 84.5 秒 | 19.1 秒 |
| 文字生成影片，864x480、10 秒，快速路徑 | 346 秒 | 70 秒 |
| 文字生成影片，1280x704、5.17 秒，快速路徑 | 427 秒 | 85 秒 |
| 有首格，864x480、5.17 秒，三步 | 154 秒（有人說話 174 秒） | 35 秒（41 秒） |
| 有首格，864x480、10 秒，四步 | 544 秒 | 107 秒 |
| 配音 5.1 秒（4-bit 參考 DiT，區塊常駐） | 15.45 秒 | 6.1 秒 |
| 對嘴，480x864、5 秒（W8A8 參考 DiT，v0.1 轉接器） | 276.8 秒 | 53.7–56.7 秒 |
| 生圖 1024x1024 | 27.4 秒 | 6.1 秒 |
| 生圖 2048x2048 | 79.8 秒 | 17.4 秒 |

前兩列是狐狸影片：[兩種做法](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/first-video.zh-TW.md#有人臉的影片)，和較早用引擎 v0.3.0 計時的[原本指令](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/fox-benchmark.md)。
對嘴的 v1.0 轉接器步數一樣；M5 Ultra 上一支參考生成的片子，用它要 56.1 秒，用 v0.1 要 56.8 秒。

## 已知限制

- 對嘴：用 v1.0 轉接器時，昏暗場景裡的臉會軟一點。要求運鏡的提示詞和 15 秒的片子沒有比較過。
- 720P、10 秒的文字生成影片，記憶體最多用到 18.9 GB；24 GB 的 Mac 先關掉其他吃記憶體的程式。超過 10 秒的文字生成影片和不到 5 秒的片子不走快速路徑。

## 釘住版本

`pin.json` 釘住 skill：repository、一個 commit，以及每個檔案的 sha256（`skill-manifest.sha256`）。skill 再釘住
引擎（它的 `mac/engine.json`）和模型版本。要換到較新的 skill commit：

```
python tools/pin_skill.py <完整的 commit sha>
```

它會下載 tarball、改寫 `pin.json` 和 `skill-manifest.sha256`、記下 skill 釘住的引擎 commit，並更新 README 裡指向
釘住 commit 的連結。之後先跑測試，並每種工作各實際跑一次，再發布。

## 測試

```
python -m unittest discover -s tests        # 執行器、skill 安裝與釘住檢查、配音提示詞、媒體轉換
H3_NET_TESTS=1 python -m unittest discover -s tests   # 另外下載釘住的 skill 並驗證
```

測試用 skill 的替身（`tests/fake_skill`）：指令、檔案和進度行都一樣，只是沒有引擎。`tests/e2e_comfy.py` 在真的
ComfyUI 裡、透過真的前端用這個替身跑範例工作流：檢查每個工作流、帶著 skill 原因的錯誤和中斷；怎麼為它啟動
ComfyUI 寫在檔案開頭的說明。`tools/make_workflows.py` 在真的前端裡重建 `example_workflows/`。

## 授權

GPL-3.0（見 `LICENSE`）：這個節點包在 ComfyUI 裡跑，用的是 ComfyUI 的 GPL-3.0 節點 API。skill（MIT）、引擎
（Apache-2.0）和模型權重都不在這個節點包裡，是在安裝或 setup 時依各自的授權下載的（見 `NOTICE`）。

### 模型授權

權重適用 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)。以下是摘要，以英文全文為準。
這份授權只在它的 Applicable Territory（適用地區）內授予權利，也就是全世界扣掉歐盟、英國、南韓和美國；在這些地區使用不在授權範圍內。
執行這些權重或分享產出的人，同意下面幾點：

- **地區與產出（第 I.3、V.4 條）：** 不得在適用地區以外使用、重製、修改、散布或展示 MiniMax H3 Works 或它們的產出。
- **商業產品標示「MiniMax H3」（第 IV.2 條）；年營收超過 2,000 萬美元（第 IV.1 條）：** 使用 MiniMax H3 或 MiniMax H3 Works（含衍生模型）的商業產品或服務，介面上要顯著標示「MiniMax H3」。商業產品和服務的年營收超過 2,000 萬美元（或等值的其他貨幣）時，必須另外事先取得 MiniMax 的書面授權（聯絡 api@minimax.io）。
- **你讓誰使用（第 III.1、V.2 條）：** 把 MiniMax H3 Works 或包含它們的產品、服務給別人用之前，要先用可執行、至少和第 V 條及 Exhibit A 一樣嚴格的條款約束每一位接收者或使用者，並告知這些限制適用。凡是收到 MiniMax H3 Works，或使用你的相關產品、服務的第三方，都必須給他們一份這份授權合約。
- **讓別人用它生成的產品或服務（第 V.5 條）：** 提供給任何第三方的產品、服務或 Hosted Service，只要能用 MiniMax H3 或任何衍生模型生成產出，在開放之前和整個營運期間，必須實施、維持、測試並定期檢討合理且相稱的技術與組織防護措施，用來防止和減輕違反第 V 條或 Exhibit A 的存取、使用和產出；不得明知而停用、實質削弱這些措施或容許繞過；必須維持一個合理可及的管道讓人舉報疑似違規。收到善意舉報或實際得知違規時，必須盡快調查，並在能控制的範圍內採取合理步驟制止或減輕。
- **你交給別人的檔案（第 III.2、III.4 條）：** 改過的檔案必須有顯著的聲明，說明你改過。散布給第三方時（透過 Hosted Services 的除外），必須附上「NOTICE」文字檔，內容是：「MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」
- **不得改進其他模型（第 V.3 條）：** 不得用 MiniMax H3 Works 或它們的產出改進其他 AI 模型（MiniMax H3 和它的衍生模型除外）。
- **AI 生成標示（可接受使用政策第 12 條）：** 在任何公開場合分享的內容，必須清楚、顯著地標明是機器生成。
- **不得冒充他人（可接受使用政策第 13 條）：** 沒有本人同意、授權或合法權利，不得冒充他人。聲音參考、配音和對嘴只用你有權使用的臉和聲音。
