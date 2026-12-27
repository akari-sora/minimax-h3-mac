[首頁](../README.zh-TW.md) / [影片模式](../README.zh-TW.md#任務) / 關鍵影格 · [English](keyframes.md) · 繁體中文 · [简体中文](keyframes.zh-CN.md)

# 關鍵影格：首格與尾格

## 在 24GB Apple M6 Mac mini 上跑文字、關鍵影格與參考模式（`mac-m6` 分支）

**本頁的影片與關鍵影格皆由 MiniMax H3 以 AI 生成。**

| 文字生成影片 + 音訊 | 首影格 → 影片 + 音訊（I2VA） | 首尾影格 → 影片 + 音訊（FL2VA） |
|:---:|:---:|:---:|
| ![文字生成影片](img/m6-24gb-fox-t2va.webp) | ![I2VA](img/m6-24gb-fox-i2va.webp) | ![FL2VA](img/m6-24gb-fox-fl2va.webp) |
| 8 NFE，650 秒，峰值 13.2GB | 4 NFE，392 秒，峰值 12.9GB | 4 NFE，415 秒，峰值 12.9GB |

768×448、24 FPS、5.17 秒立體聲，INT8 DiT + 原生 MLX Turbo，裝置是 Apple M6、24GB 記憶體的 Mac mini
（預覽為裁切後的無聲循環；[帶聲音的 MP4、提示詞與指令](../examples/m6-24gb-fox/)為原尺寸）。
兩段關鍵影格影片用的首影格和尾影格，就是文字生成影片那段的第一個影格和最後一個影格：

![關鍵影格與生成影格](img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>從左到右：作為首影格輸入的關鍵影格、生成的第 0 個影格（PSNR 30.0 dB）、生成的第 123 個影格（PSNR 31.3 dB）、作為尾影格輸入的關鍵影格。</sub>

上游本來就有關鍵影格模式（I2VA / FL2VA），也能載入 Ref2VA 權重。這個分支修正關鍵影格路徑，讓它能在 24GB 記憶體裡執行
（原本跑不動），並新增 Ref2VA 的參考圖、參考聲音、參考影片與影片續寫的請求路徑（見[參考素材與延伸](references.zh-TW.md)的 Ref2VA 說明）。在 M6 上，同一個 INT8
配方要 650 秒，M4 Pro 要 1,378 秒（[INT8 路線](int8.zh-TW.md#4-24gb-m4-pro-實測結果)；2.1 倍）：

![M6 上各模式的耗時與峰值記憶體](img/m6-24gb-modes.svg)

後來有更快的做法，只有首圖的 5 秒片子跑三步，更長的和有尾圖的跑四步：[從一張圖開始的片子](quality.zh-TW.md#從一張圖開始的片子)。

實測資料、參數與每項修正：[docs/apple-m6-24gb.md](apple-m6-24gb.md)（英文）。

---

← 上一步：[品質](quality.zh-TW.md) · 下一步：[參考素材與延伸](references.zh-TW.md) → · [排錯](troubleshooting.zh-TW.md)
