[首頁](../README.zh-TW.md) / [滿精度與 INT8](../README.zh-TW.md#任務) / 社群模型 · [English](community-models.md) · 繁體中文 · [简体中文](community-models.zh-CN.md)

# 社群模型

本頁指令都在儲存庫根目錄執行。

有人把自己調整過的 H3 影片模型或文字編碼器，以 ComfyUI 用的檔案公開發布。這一頁說明怎麼在你的 Mac 上，把這樣的檔案轉成本引擎讀的資料夾。
我們不提供任何權重：你直接從作者那裡下載，`scripts/convert_community_model.py` 一邊下載、一邊檢查並轉換。

## 腳本認得的模型

| 名稱 | 是什麼 | 作者 | 作者公布的授權 |
|---|---|---|---|
| `singularity-v3` | [MiniMax-H3 Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3)，影片模型：MiniMax 的 Ref2VA 模型再訓練，其中 25 到 49 區塊的四個大投影換成 FL2VA 的 | DataifyResearch | 附 MiniMax H3 Community License，與 MiniMax 的原文相同（頁面上沒有授權標籤） |
| `qwen3-vl-32b-heretic` | [Qwen3-VL-32B Ultra Heretic for H3](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot)，影片用的文字編碼器：[llmfan46](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) 用 Heretic 這個工具修改過的 Qwen3-VL-32B-Instruct；改了什麼見該頁 | ethanfel | Apache-2.0 |
| `qwen3-vl-4b-heretic` | [Qwen3-VL-4B Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic)，用同一個工具修改的小模型；[P-Image-OSS](image.zh-TW.md) 的文字編碼器就是從這個小模型的原版來的 | DreamFast | Apache-2.0 |

`v3` 這一組就是以上三個。每個檔案都在腳本裡固定了 commit、大小與 sha256；`--list` 會列出名稱、commit 與大小。

每個模型（包括不在清單上的）都沿用作者的授權。V3 和 P-Image-OSS、每一組裡的官方部分一樣，適用 MiniMax H3 Community License：見[致謝與授權](credits.zh-TW.md#授權)。

## 轉換

先完成[安裝](install.zh-TW.md)；圖片用的編碼器還需要 [P-Image-OSS](image.zh-TW.md)。先看一次數字，再轉換：

```bash
python scripts/convert_community_model.py v3 --dry-run
python scripts/convert_community_model.py v3
```

| 部分 | 下載 | 轉換後佔用 |
|---|---|---|
| 影片模型（`transformer`、`w8a8`） | 66.3 GB | 47.0 GB |
| 影片的文字編碼器（`text_encoder`） | 51.5 GB | 14.2 GB |
| 圖片的文字編碼器（`p-image`） | 8.9 GB，另外 8.9 GB 的 Qwen3-VL-4B-Instruct 用來比對 | 2.2 GB（試算顯示最多 2.5 GB），其餘是指向 P-Image-OSS 的連結 |

清單上的檔案都會和公布的 sha256 比對，磁碟上只寫入結果（加上 `--keep-original DIR` 會連下載的檔案一起保留，每個來源一個資料夾）。
中途停掉的話，再執行一次即可：它會先清掉上次留在這一組資料夾裡的半成品，再把還沒完成的部分各自從頭做完。
網路慢時，可以先用 `hf download` 下載檔案，再把路徑交給它（只有 Qwen3-VL-4B-Instruct 一定由腳本下載）。

轉換用 CPU 執行，邊下載邊轉。整組在 M5 Ultra 256 GB 上以 62 MB/s 下載，共 36 分鐘，時間主要花在下載。
腳本的記憶體峰值是 13 GB（很短），大部分時間用 3 到 7 GB（2026-12-27 量了一次，寫到記憶體磁碟）。

某一部分想維持官方版本，或想用別的檔案：

```bash
python scripts/convert_community_model.py v3 --image-encoder official
python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors
python scripts/convert_community_model.py mine --dit hf:OWNER/NAME@COMMIT/FILE.safetensors
```

檔案必須是完整的 H3 影片模型、Qwen3-VL-32B 文字編碼器或 Qwen3-VL-4B 文字編碼器，精度為 BF16、FP16 或 FP32。
INT8、FP8、GGUF 檔和刪減過的模型不能用，腳本會說明原因。

結果放在 `models/community/<名稱>/`，每個資料夾裡有一份 `SOURCE.json`，寫明來源檔案、commit 與 sha256；`set.json` 則寫明這一組有哪些部分。

## 使用

和官方模型相比只換四個選項，其他照舊。純文字生成影片，搭配[安裝](install.zh-TW.md)最後一個指令下載的 Turbo v4 轉接器（0.8 GB）：

```bash
python scripts/generate.py 'A red fox trots through fresh snow at dawn, its breath steaming.' \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
  --text-encoder models/community/v3/text_encoder --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX --steps 9 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --resolution 864x480 --duration 5 --output out.mp4
```

- **參考素材：** V3 來自 Ref2VA 模型，所以把同樣兩個資料夾放進[參考素材與延伸](references.zh-TW.md)的指令就行，搭配那裡寫的 Ref2V 轉接器。
- **從圖片開始：** 只有首圖時，用 FL2V 轉接器跑三次前向，做法和什麼時候要走四次見[從一張圖開始的片子](quality.zh-TW.md#從一張圖開始的片子)。
- **圖片：** 也由 V3 來畫，加上把 H3 變成圖片模型的 LoRA（[圖片](image.zh-TW.md)那一頁會準備好）：

  ```bash
  python -m minimax_h3_mlx.image_cli --prompt 'A red fox in the snow.' --width 1024 --height 1024 --seed 7 --out fox.png \
    --p-image models/community/v3/p-image --checkpoint models/MiniMax-H3/FL2VA \
    --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
    --lora models/P-Image-OSS-LoRA-PEFT/p-image-oss-lora-peft.safetensors
  ```

  合併了 P-Image-OSS LoRA 的 W8A8 權重檔是用官方影片模型做的，不能和 V3 一起用。這個指令沒有加[加速開關](p-image.md#speed-switches)（英文）。[圖片編輯](image-edit.zh-TW.md)也換同樣的資料夾。
- `--transformer` 和 `--w8a8-weights` 是一對：其中一個是轉換來的模型，而另一個不是從同一個檔案做的，引擎就會停下來。

## 測過什麼

都在 M5 Ultra 256 GB 上，各跑一次：

- **純文字：** 480x864，124 幀，8 次前向，每步 22.8 秒（不加 `--memory-limit-gb 32 --dit-resident-gb 24 --sdpa-serial-heads 0` 為 25.0 秒），2026-12-23。
- **從圖片開始，FL2V 轉接器三次前向對 Turbo v4 四次前向：** 864x480 與 480x864，124 幀，兩張圖片各兩個種子，2026-12-25。
  和圖片中人臉的相似度（SFace 餘弦，整段平均）.556 .555 .720 .767 對 .538 .556 .699 .736；整段 36 到 41 秒對 43 到 44 秒。
  只有三次前向的片子加了 `--sharpen 0.15`；加了之後，清晰度和四次相比是 +15、+6、-2、+7 %（拉普拉斯變異數除以亮度的變異數）。兩邊的第一次前向都在長寬各三分之二的畫布上，`--memory-limit-gb 16`，DiT 不留在記憶體，用的是 v0.4.0 之前的兩個開發版本。
- **轉換：** 用這支腳本從公布的檔案做出整組，和我們先前用另一個工具做的、生成上述影片所用的那一組逐位元相同（全部 2,051 個張量），2026-12-27。
- **圖片，V3 對官方模型：** 每張圖的秒數，兩個模型各把七張圖放在同一批跑，提示詞和種子相同，2026-12-28。人像 2K 16.0 對 14.9，海報 5.7 對 5.5，多人合照 4.6 對 4.3，動漫 4.6 對 4.3，
  改一張圖 16.3（其中 2.9 秒是只做一次的表）對 13.0，把人放到另一個地方 13.3 對 12.7，兩張圖合成一張 23.5 對 23.0。
  單獨做一張 1344x768 會多約 2 秒。官方模型用的是 `scripts/build_p_image_w8a8.py` 做的那份合併權重檔（選用）。
  我們每張看過一次。兩邊的臉都畫得好，只有兩張圖合成的那張，臉很小，兩個模型都畫壞了。
  V3 的毛病：合照該有四個人，只畫了三個；繁體海報有一個字寫成簡體；把人放到圖書館的那張沒有書架；只要換雨衣顏色的那張，畫面也拉近了約 12%；另外做的一張店招牌（不在這七張裡），最後一個字寫錯。
  這五處官方模型都畫對了，但它那張合照的手糊掉了。
- **V3 對 Ref2VA，V3 作者的數字：** 六組影片由語言模型評分，平均 3.22 對 3.06（滿分 5）；動作、畫面與聲音較好，
  與參考圖的一致性（3.00 對 3.42）和穩定度（2.75 對 3.08）較低。
- **已知問題，不是只有 V3**：純文字的影片裡，成群的小亮點（例如螢火蟲）可能變成規則的點狀紋路；V3 和官方模型、兩步和四步都出現過（864x480、5 秒，各三個種子），
  2026-12-27。換一個 seed 可能有用。目前排除了什麼：見[排錯](troubleshooting.zh-TW.md)
- 我們還沒測：V3 和官方模型的影片比較，以及 V3 在 24 GB Mac 上的表現，影片和圖片都沒有。

---

← 上一步：[轉換工具](conversion.zh-TW.md) · 下一步：[排錯](troubleshooting.zh-TW.md) →
