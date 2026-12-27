[Home](../README.md) / [Video modes](../README.md#tasks) / Keyframes · English · [繁體中文](keyframes.zh-TW.md) · [简体中文](keyframes.zh-CN.md)

# Keyframes: first and last frame

## Text, keyframe and reference modes on a 24 GB Apple M6 Mac mini (branch `mac-m6`)

**All clips and keyframes on this page were AI-generated with MiniMax H3.**

| Text → video + audio | First frame → video + audio (I2VA) | First + last frame → video + audio (FL2VA) |
|:---:|:---:|:---:|
| ![Text to video](img/m6-24gb-fox-t2va.webp) | ![I2VA](img/m6-24gb-fox-i2va.webp) | ![FL2VA](img/m6-24gb-fox-fl2va.webp) |
| 8 NFE, 650 s, 13.2 GB peak | 4 NFE, 392 s, 12.9 GB peak | 4 NFE, 415 s, 12.9 GB peak |

768x448, 5.17 s at 24 fps with stereo audio, INT8 DiT + native MLX Turbo, on a Mac mini with an Apple M6 and 24 GB
(previews are cropped, silent loops; the [MP4s with sound, prompts and commands](../examples/m6-24gb-fox/) are full size).
The keyframes of the two keyframe clips are the first and last frame of the text clip:

![Keyframes and generated frames](img/m6-24gb-fox-fl2va-keyframes.jpg)
<sub>Left to right: keyframe given as first frame, generated frame 0 (PSNR 30.0 dB), generated frame 123 (PSNR 31.3 dB), keyframe given as last frame.</sub>

Upstream already had the keyframe modes (I2VA / FL2VA) and could load the Ref2VA weights. This branch fixes the
keyframe path so that it runs in 24 GB and adds the request path for Ref2VA's reference pictures, voice and video and
for continuing a clip (see the Ref2VA note on [References and extend](references.md)). On the M6 the same INT8 recipe takes 650 s, against 1,378 s on
the M4 Pro ([INT8 route](int8.md#4-measured-result-on-the-24-gb-m4-pro); 2.1x):

![Wall clock and peak memory of each mode on the M6](img/m6-24gb-modes.svg)

Quicker since then: a 5 s clip from a first picture only in three steps, longer ones and clips with a last picture in four:
[Clips that start from a picture](quality.md#clips-that-start-from-a-picture).

Measurements, flags and what each fix was: [docs/apple-m6-24gb.md](apple-m6-24gb.md).

---

← Prev: [Quality](quality.md) · Next: [References and extend](references.md) → · [Troubleshooting](troubleshooting.md)
