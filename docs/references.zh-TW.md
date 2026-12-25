[首頁](../README.zh-TW.md) / [影片模式](../README.zh-TW.md#任務) / 參考素材與延伸 · [English](references.md) · 繁體中文 · [简体中文](references.zh-CN.md)

# 參考素材與影片延伸（Ref2VA）

本頁指令都在儲存庫根目錄執行。

參考模式（Ref2VA）執行 MiniMax 自己的 BF16 Ref2VA DiT（MiniMaxAI/MiniMax-H3 的 `Ref2VA/transformer`，66 GB），
逐個 block 串流載入，可以給參考圖（`--ref-image`）、參考聲音（`--ref-audio`）或參考影片，也可以接續一段影片
（`--context-video`）。它的文字編碼器、VAE、tokenizer 與 processor 和 FL2VA 相同，所以 `--checkpoint` 仍指向 FL2VA
資料夾。預設的 turbo 轉接器是 Comfy-Org 的 Ref2V Turbo 4-step v0.1。

> **已知問題：用預設的 v0.1 轉接器時，Ref2VA 影片的主角可能橫向漂移。** 在同一張圖、提示詞與 seed 的 480×864 測試中，
> Comfy-Org v0.1 的水平位移為 −182 px，LightX2V v1.0 768p 為 −0.2 px（各一支影片）。參考素材、影片延伸與錄音對嘴共用
> 這條路徑。v0.1 仍是預設。v1.0 可選用，但有它自己的限制：我們的檢查中，它有些影片的銳利度不達標；另外在兩次各自獨立的
> 864×480 開發測試（seed 11 與 12）中，要求安靜環境音的影片被 Whisper 偵測到疑似人聲。想試的話，照
> [v1.0 說明](audio-jobs.md#ref2va-the-v10-768p-adapter)（英文）設定，並檢查畫面與聲音。目前公開的 skill 也用 v0.1；配音只有聲音，同樣用 v0.1。

## 最小指令

完成[安裝](install.zh-TW.md)後，另將 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的 `Ref2VA/transformer` 放在 `models/MiniMax-H3/` 下，將 [Comfy-Org v0.1 LoRA](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) 放在 `loras/`。請自備 `person.jpg` 和 `voice.wav`。LoRA 只需轉換一次。

```bash
python scripts/convert_comfy_lora_to_mlx.py \
  --source loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors \
  --config models/MiniMax-H3/Ref2VA/transformer/config.json \
  --output-dir models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --source-repo Comfy-Org/MiniMax-H3
```

先生成影片，再用尾格和原始參考圖接續影片。引擎會參考最後 22 格與最後一秒的聲音，輸出的新影片只包含接續的部分。

```bash
python scripts/generate.py 'The person in <Picture 1> waves and says "Hello!" in the voice of <Audio 1>.' \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3/Ref2VA/transformer \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --steps 5 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --ref-image person.jpg --ref-audio voice.wav --resolution 480x864 --duration 5 --output out.mp4

ffmpeg -sseof -1 -i out.mp4 -vf reverse -frames:v 1 out_last_frame.png
python scripts/generate.py 'The person in <Picture 1> smiles and lowers their hand, continuing from <Picture 2>.' \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3/Ref2VA/transformer \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --steps 5 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --ref-image person.jpg --ref-image out_last_frame.png --resolution 480x864 --duration 5 \
  --context-video out.mp4 --context-frames 22 --context-audio-frames 24 --output next.mp4
```

新的一段有自己的色調：第一格可能偏亮，之後又比前一段暗幾級。`--context-match-tone` 讓開頭 1.5 秒從最後一格釘住的畫面的亮度和顏色慢慢過渡，
接點就不會閃一下或變暗（CPU 0.3 秒，預設關閉；接點明顯是換鏡頭時不處理）。

新的一段也比前一段軟。`--sharpen 0.3` 在寫 mp4 時補回一部分細節：三個接點之後的細節（拉普拉斯變異數）從前一段的 0.52 到 0.57 變成 0.70 到 0.76，1:1 看沒有光暈。

在 24GB 的 M6 上，480x864、5 秒、`--steps 5`（4 NFE）：一張參考圖要 560 秒，參考圖加參考聲音 536 秒，接續一段影片
769-771 秒。每次執行、權重、參考影片與每項修正：[docs/apple-m6-24gb.md](apple-m6-24gb.md#ref2va-reference-pictures-videos-and-audio-and-continuing-a-clip)（英文）。錄音驅動的影片走同一條路徑：
[對嘴到錄音](lip-sync.zh-TW.md)。

---

← 上一步：[關鍵影格](keyframes.zh-TW.md) · 下一步：[配音](voice.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
