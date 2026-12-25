[首頁](../README.zh-TW.md) / [入門](../README.zh-TW.md#任務) / 選擇 Mac · [English](start.md) · 繁體中文 · [简体中文](start.zh-CN.md) · [日本語](start.ja.md)

# 選擇 Mac

安裝之前先確認：量過哪些 Mac、記憶體、磁碟、軟體，以及模型授權。

- **量過的 Mac：** 24GB 的 Apple M6 Mac mini 與 256GB 的 Apple M5 Ultra（細節見下方與[測速與方法](bench-method.zh-TW.md)）。
  其他晶片與記憶體不到 24GB 的 Mac 還沒量過。
- **記憶體：** 在 24GB 的 M6 上，快速路徑的峰值約 10 GB；不用它的 6 GB 緩衝快取（`--dit-cache-mb 6144`）時是 6.1 GB。
  原始 4 步指令的峰值是 7.9-8.5 GB。
- **磁碟：** 快速路徑要下載約 117 GB（其中 67 GB 是用來建構 4-bit 版本的 BF16 文字編碼器），之後在本機建構兩個權重檔，
  它們另外佔空間（[安裝](install.zh-TW.md)）。給有人臉的影片用的預設組合 `clean-24gb` 要再多下載 0.8 GB。
  配音、對嘴與圖片還需要其他權重（[配音](voice.zh-TW.md)、[圖片](image.zh-TW.md)）。
- **軟體：** Python 3.12、MLX 0.32.0（[為什麼是這個版本](install.zh-TW.md)）與 ffmpeg；在 macOS 27 上量測。
- **模型授權：** 權重受 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
  約束。它只在「Applicable Territory」（適用地區）內有效，適用地區不包括歐盟、英國、南韓與美國；公開分享的生成內容
  必須清楚標示是 AI 生成。下載前請先讀過；安裝時 `scripts/accept_license.py` 會列出重點並請你同意。

**量測機器：** 24GB 的 Apple M6 Mac mini（快速路徑、各模式與新工作）與 256GB 的 Apple M5 Ultra（快速路徑、配音、對嘴與圖片）。
上游的滿精度與 INT8 路線是在 24GB 的 M4 Pro MacBook Pro 上量測的。快速路徑還沒在 M1–M4 晶片上量測過；
如果你跑了，請[回報你的時間](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

## 新增：配音、對嘴到錄音，以及圖片（需主動開啟）

三種原樣指令列做不到的工作。每個開關預設關閉；不用任何一個開關的指令執行的是同一套程式碼（原樣影片的 md5
不變）。時間是引擎的總耗時，快取已暖，除非另外註明，皆為 3 次的中位數；工作執行器在外面還會加上自己的行程啟動與
檢查時間。

![兩台 Mac 上的配音、錄音驅動的影片與圖片](img/perf-jobs.svg)

---

下一步：[安裝](install.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
