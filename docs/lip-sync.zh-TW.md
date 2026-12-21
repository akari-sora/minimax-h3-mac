[首頁](../README.zh-TW.md) / [配音與對嘴](../README.zh-TW.md#任務) / 對嘴到錄音 · [English](lip-sync.md) · 繁體中文 · [简体中文](lip-sync.zh-CN.md)

# 對嘴到錄音

### 對嘴到錄音

`--drive-audio FILE` 把一段錄音（說話或唱歌）鎖進影片自己的音訊列：它們在每次前向都是乾淨的、從不被去噪，mp4 的
聲音就是那段錄音本身（相關係數 0.99998）。畫面則依錄音生成。以 v0.1 Ref2V Turbo 轉接器量測（見[參考素材與延伸](references.zh-TW.md)的 Ref2VA 說明）：
7 支可評分的鎖音影片 SyncNet 偏移都是 0；在全部五組純文字
的對照中，它的分數都高於「未鎖音對照組的畫面再配上這段錄音」（信心值 5.81-5.98 對 4.74-5.48）。一支 5 秒 480x864
的影片，用 W8A8 Ref2VA DiT 在 **M6 上要 276.8 秒**（BF16 為 404.9 秒；各一次），在 **M5 Ultra 上要 53.7-56.7 秒**（BF16
常駐為 62.8 秒）。W8A8 DiT 在同一 seed 下會產生另一支影片，分數相近（SyncNet 在 M5 Ultra 的四支影片上為 4.89 對
5.10，在 M6 上為 6.33 對 6.05；銳利度相當）。

---

← 上一步：[配音](voice.zh-TW.md) · 下一步：[圖片](image.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
