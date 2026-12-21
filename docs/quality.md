[Home](../README.md) / [Benchmarks](../README.md#tasks) / Quality · English · [繁體中文](quality.zh-TW.md) · [简体中文](quality.zh-CN.md)

# Quality checks

## Audio quality: why the audio-only step

With two steps, speech lost clarity: DNSMOS SIG fell from 3.30 (stock) to 2.58 at seed 43, and from 3.38 to 2.76 at
seed 44. A third full forward restores it but
streaks the video. Instead, `--audio-extra-steps 1` runs one more denoising forward on the audio rows only (491
rows instead of 15,476), between the draft and the full-canvas forward. With `--audio-extra-context none`, no video
rows go in, so it costs about 5 s.

![DNSMOS SIG and OVRL, speech prompt, seeds 43 and 44](img/perf-audio.svg)

Speech prompt, one run per configuration and seed; audio normalised to -23 LUFS for scoring (BAK was not recorded
for the seed-43 runs):

| Seed | Configuration | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | Whisper WER | SyncNet LSE-D (lower is better) | SyncNet LSE-C (higher is better) | SyncNet offset |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | Stock (4 steps) | 3.30 | | 2.62 | | 9.30 | 3.87 | -1 |
| 43 | Earlier fast path (2 steps, no audio step) | 2.58 | | 2.33 | | 9.76 | 3.83 | -1 |
| 43 | Fast path, audio step without video rows | **3.55** | | **3.10** | 0 | 8.97 | 4.64 | -1 |
| 43 | Audio step with draft video rows (about 15 s) | 3.38 | | 2.89 | 0 | 9.30 | 4.46 | -1 |
| 44 | Stock (4 steps) | 3.38 | 3.49 | 2.85 | | | | |
| 44 | Earlier fast path (2 steps, no audio step) | 2.76 | 3.47 | 2.36 | | | | |
| 44 | Fast path, audio step without video rows | **3.55** | 3.26 | **2.84** | 0 | | | -1 |

The extra audio step brings two-step speech up to the stock level: on par at seed 44 (OVRL 2.84 against 2.85, with a
higher speech signal and a lower background score) and above it at seed 43 (OVRL 3.10 against 2.62). Every clip with a
SyncNet offset is at -1 frame. SyncNet's own shifted-audio control moves the offset by about 8 frames, so lip sync is
not worse. WER 0 means Whisper's transcript matches the intended line.

On the fox prompt, which asks for no sound, the audio step changes the ambience to a more tonal, low-frequency
sound. It also nudges the joint video latent: against the same run without the step, the video has a PSNR of
28.8 dB, with the same composition to the eye.

## How quality was judged

Two questions are kept apart:

1. **Damage from a shortcut** (draft canvas, W8A8, int8 decoder, tight decode tiles) is judged against the *same model*
   at full canvas and the same seed. The thresholds are sharpness >= 0.80x, optical-flow motion within 0.5-2x,
   flicker <= 1.5x, a clean eye check at 1:1, and DNSMOS SIG/OVRL no more than 0.2 lower. Examples: the W8A8 DiT
   against the dequantised DiT gives sharpness 1.00x and motion 1.01x on the fox (0.89x and 1.04x on speech). The
   int8 decoder gives a PSNR of 41.3 dB. The bit-identical switches are checked by md5.
2. **The model choice** (pDMD 2-NFE against the stock Turbo-v4 LoRA) is judged by eye and by model scores: DNSMOS
   P.835, Whisper WER and SyncNet LSE-D/LSE-C. It is not judged by pixel ratios against the stock clip. Over two
   seeds, the same stock model changed sharpness by 0.29x and motion by 3.18x from composition alone, and pDMD
   frames the subject closer than Turbo-v4. A single-seed sharpness or motion ratio between two models therefore
   says little.

DNSMOS is a model's estimate of a listening test, not a human MOS. It is defined for speech, so it is reported for
the speech prompt only.

---

← Prev: [Optimizations](optimizations.md) · Next: [Keyframes](keyframes.md) → · [Troubleshooting](troubleshooting.md)
