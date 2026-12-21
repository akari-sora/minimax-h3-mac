[Home](../README.md) / [Voice and lip-sync](../README.md#tasks) / Lip-sync · English · [繁體中文](lip-sync.zh-TW.md) · [简体中文](lip-sync.zh-CN.md)

# Lip-sync to a recording

### Lip-sync to a recording

The engine aligns the video to a supported frame count. It pads a shorter recording with silence or trims a longer recording to the clip.

`--drive-audio FILE` locks a recording (speech or singing) into the clip's own audio rows: they are clean at every
forward and never stepped, and the mp4's sound is the recording itself (correlation 0.99998). The picture is
generated to match it. Measured with the v0.1 Ref2V Turbo adapter (see the Ref2VA note on [References and extend](references.md)): all seven scorable
locked clips had SyncNet offset 0. In all five text-only pairs the locked clip scored higher
than the unlocked control's picture with the recording muxed in (confidence 5.81-5.98 against 4.74-5.48). A 5 s
480x864 clip takes **276.8 s on the M6** with a W8A8 Ref2VA DiT (404.9 s with BF16; one run each) and **53.7-56.7 s on the M5
Ultra** (62.8 s with BF16 resident). The W8A8 DiT gives another clip for the same seed with similar scores (SyncNet
4.89 against 5.10 over four clips on the M5 Ultra, 6.33 against 6.05 on the M6; sharpness alike).

---

← Prev: [Voice lines](voice.md) · Next: [Images](image.md) → · [Troubleshooting](troubleshooting.md)
