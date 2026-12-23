[首頁](../README.zh-TW.md) / [配音與對嘴](../README.zh-TW.md#任務) / 配音 · [English](voice.md) · 繁體中文 · [简体中文](voice.zh-CN.md)

# 配音

### 配音

`--audio-only` 只產生 Ref2VA 影片的聲音，畫布為 32x32，輸出 WAV。單獨使用 `--ref-audio`，可以讓它用最多三段參考錄音的
音色。使用 4-bit Ref2VA DiT（由 `scripts/build_stream_quant.py` 逐個分片建構），並讓它的 block 常駐
（`--dit-resident-gb`），一句 5.1 秒的台詞在 **24 GB 的 M6 上要 15.45 秒**（原樣指令 64.3-64.7 秒；峰值約 12.7 GB），
在 **M5 Ultra 上要 6.1 秒**（原樣 32.4 秒）。4-bit DiT 在四種音色上的分數與 BF16 相當（字元錯誤率 0，平均 DNSMOS SIG
3.26 對 3.27），但音色會略有改變（同一 seed 下與 BF16 台詞的說話人相似度為 0.91，一句台詞）。`scripts/generate_worker.py` 在
同一個行程中跑多句台詞：五句一批在 M5 Ultra 上少花 14 %，每個 WAV 都與單獨執行時的檔案相同。影片也能這樣跑：
[在常駐行程中產生影片](clip-worker.md)（英文）。

權重（只附官方連結；本儲存庫不鏡像任何權重）：

| 工作 | 權重 | 授權 |
|---|---|---|
| 配音、對嘴 | MiniMax-H3 Ref2VA transformer（[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)）與一個以 `scripts/convert_comfy_lora_to_mlx.py` 轉換的 Ref2V Turbo 4-step LoRA：預設是 Comfy-Org 的 v0.1（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a)）；影片也可選用 LightX2V 的 v1.0 768p（[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)）；你用 `scripts/build_stream_quant.py` 自行建構的 4-bit 權重檔（約 25 GB），或用 `scripts/convert_int8_w8a8.py` 建構的 W8A8 權重檔（約 18 GB） | MiniMax H3 Community License |

完整指令與提示詞格式見[配音範例](audio-jobs.md#voice-line-recipe)（英文）。

---

← 上一步：[參考素材與延伸](references.zh-TW.md) · 下一步：[對嘴到錄音](lip-sync.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
