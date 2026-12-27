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

## Sound first: less rumble, and the right words in 10 s clips

The extra step has two faults that the scores above do not show. A low rumble lies under the clip: the energy below 150 Hz is
28 to 40 dB, against -2 to 22 dB with the 4-step LoRA (Turbo v4) on the same prompts. And in 10 s clips words were lost or made up: the
character error rate of one spoken line was 0.44, and between 0.17 and 0.67 with other schedules. The cause is the schedule. The
2-step LoRA was trained to finish the sound from noise level 0.857; the extra step moves that last forward to 0.75, and every
further step makes the rumble about 6 dB louder.

`--sound-lora PATH` leaves the sound to the 4-step LoRA instead. It makes the whole sound first, in four forwards next to a
very small video (160x96) that is dropped; the 2-step LoRA then draws the picture to the finished sound, so the lips follow it:

```
--turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-alpha 128 \
--sound-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

It takes the place of `--audio-extra-steps` and its context option, also in a preset; `--preset clean-24gb` has it. Sound alone,
four spoken 10 s scenes with five seeds each:

| Video next to the sound | Character error rate | Clips with a wrong word | DNSMOS OVRL |
|---|---:|---:|---:|
| 32x32 | 0.023 | 2 of 20 | 2.96 |
| **160x96** (used) | **0.008** | **1 of 20** | 3.04 |
| 256x160 | 0.010 | 1 of 20 | 3.00 |
| 320x192 | 0.014 | 2 of 20 | 2.99 |

In whole clips (one seed each) a Mandarin line at 5 and 10 s and an English one at 10 s had every word right; a third 10 s scene
said four characters twice. DNSMOS OVRL rose from 2.75 to 3.13 (5 s) and from 2.23 to 3.02 (10 s), the energy below 150 Hz in
those three clips was -15, -1 and 10 dB, and the SyncNet offset stayed between -1 and 0 frames.

Whole clips, engine time with every load. Both picture steps run on the full canvas, with the 2-step LoRA at 0.7 of its strength
([why](#dots-and-strokes-on-faces)), W8A8 weights and the int8 video decode; the 4-step LoRA has the same switches, only its
1280x704 clip on the M6 ran on the INT8 checkpoint. On the M5 Ultra both have `--memory-limit-gb 64 --dit-cache-mb 32768`:

| Clip | M6 24 GB | 4 steps | Peak | M5 Ultra 256 GB | 4 steps |
|---|---:|---:|---:|---:|---:|
| 864x480, 5 s | 136 s | | 9.6 GB | 30 s | 45 s |
| 864x480, 10 s | 346 s | 644 s | 10.9 GB | 70 s | 115 s |
| 1280x704, 5 s | 427 s | 1,002 s | 11.7 GB | 85 s | 143 s |
| 1280x704, 10 s | | | | 246 s | |

The M6's 5 s are the first clip after an update: 6 s of it build a cache that later clips read.
`--preset clean-24gb` was timed on its own ([times and memory](fox-benchmark.md)). On the M5 Ultra it keeps its 16 GB memory limit;
the recipe in the table had 64 GB.

Making the sound first costs about 8 s more than the extra step in a 5 s clip on the M6. Keep the 4-step LoRA for 15 s: in the
clip we made with two steps, dark dots and strokes came back on the face and the speech fell apart (character error rate 1.27,
4 steps 0.18).

## Spoken words that come up as subtitles

H3 likes to write a spoken line into the picture. The letters are often wrong, and asking for no subtitles in the prompt does not
prevent it. What does: make the sound first, and give the picture a prompt without the words that are said.

```bash
python scripts/generate.py \
  'A woman turns and says, <d>[English] We open at nine.</d> Then she smiles.' \
  --preset clean-24gb \
  --picture-prompt 'A woman turns and speaks. Then she smiles.' \
  --output out/nine.mp4
```

With settings of your own in place of the preset, add `--sound-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX`: the sound has to come first.

The main prompt then only makes the sound, with every word. The picture's steps see that finished sound, so the mouth moves with it, but
never read the words. In 5 s clips in which somebody speaks:

| Recipe | Subtitles before | with `--picture-prompt` |
|---|---:|---:|
| from text, two steps | 9 of 14 | 0 of the same 14 |
| from a picture, three steps | 5 of 14 | 0 of 38, the same 14 among them |

Six of the 14 were made with the community model [Singularity V3](community-models.md), all the other clips with the official one.

Every word was still there. The time is the same where the sound comes first anyway. From a picture, three steps with the sound first are
still quicker than four without it ([times](#clips-that-start-from-a-picture)). Leave text that should be seen, such as a shop sign, in
both prompts.

Keep it to clips of about 5 s. In 10 s with four lines to say, one clip in four from a picture and one of two from text had faint letters
that H3 made up from the sound, worse than the subtitle with the right words. H3 also still draws shop signs of its own.

## Dots and strokes on faces

The recipe for clean faces: both steps on the full canvas, and the 2-step LoRA at 0.7 of its strength. `--preset clean-24gb` is this
recipe with the sound made first, for text to video at 864x480 and 5 s ([First video](first-video.md#clips-with-faces)). For another
size, or for up to 10 s, print its command with `--print-argv` and change that, or add the flags below to your own. A new size goes into
both `--resolution` and `--draft-resolution`: with a smaller draft the dots can come back. A clip that starts from a picture has
[another recipe](#clips-that-start-from-a-picture).

```
--resolution 864x480 --draft-resolution 864x480 --draft-upsample dct --draft-carry-noise \
--turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-alpha 128 --turbo-lora-scale 0.7
```

There are two causes, and each has its own fault.

**1. The LoRA at full strength, and a smaller first canvas: small black dots, like moles.** They show in bright close-ups of a
face. Counted by eye on the same seeds, one close-up of a person in a shop:

| First canvas | LoRA strength | 5 s | 10 s |
|---|---:|---:|---:|
| 576x320 | 1.0 | up to 10 | |
| 864x480 | 1.0 | 0 to 1 | about 8 |
| 864x480 | 0.85 | 0 to 1 | up to 4 |
| **864x480** | **0.7** | **0** | **0** |
| 4-step LoRA | 1.0 | 0 | 0 |

At 0.7 the seven other scenes we made (campfire, television, selfie, a host for 10 s, two clips from a picture, a café at
1280x704) are clean too, and skin and fur look closer to the 4-step LoRA. The shop again at 960x704 had one or two small dots
on the cheek; whether the 4-step LoRA draws them too was not compared. Of twelve `clean-24gb` clips made later (six scenes with people,
two seeds, 5 s), one had a single small dot on a cheek; the stock command had none in the same twelve ([counts](data/m6-clean-preset.json)).
The sound is the same, because it is made first with its own LoRA. More steps with the 2-step LoRA (3) and other picture shifts
(8 and 6 instead of 12) made the faces worse. The full canvas costs about 28 s of a 5 s clip on the M6 24 GB and 7 s on the
M5 Ultra; the strength costs nothing.

**2. New noise after a smaller first canvas: dark strokes.** With a smaller `--draft-resolution`, scenes in dark, flickering
light (a campfire, a candle, a television, a cinema) can come out with dark strokes, specks or scribbles on a face. The same
seed without a draft has none. The cause is the noise, not the draft's size: after the draft the full canvas started from new
noise, so what the model had already settled at low frequencies did not match the noise it was given. A sharper kernel alone
does not help, and a 640x352 draft alone leaves specks.

Two switches go together:

- `--draft-carry-noise`: the full canvas keeps the draft's own noise in its low frequencies and gets new noise only above them.
- `--draft-upsample dct`: every detail of the draft arrives at its full strength; the other kernels damp the finest ones.

With both, a 576x320 draft had no strokes on a face in 30 clips of these scenes; the 448x256 draft with new noise had
them in 11 of 30 (the same prompts and seeds, 5 s at 480P). The 576x320 draft is quicker than the full canvas, but the dots of the
first point stay: take it when no face is close to the camera. `--preset fast-24gb` keeps the 448x256 draft, the new noise and the full
strength: it is quicker than `clean-24gb`, and right for clips without a face close to the camera.

At 1280x704 a smaller draft is worse still. With an 864x480 draft the clip is a quarter faster (308 s on the M6, 66 s on the
M5 Ultra), but small white and black dots lie on pillars, window frames and dark cloth, more of them in longer clips; a 640x352
draft puts them on the face too. With both steps on the full canvas the same seeds of three scenes have none, nor do two scenes
of 10 s.

## Clips that start from a picture

Three steps with lightx2v's LoRA for first and last pictures, the first of them on two thirds of each side, for clips of about 5 s with a
first picture only. Longer clips and clips that end on a picture take [four](#when-to-take-four-steps). The presets do not accept a
picture. Print the full command with `--preset fast-24gb --print-argv`, take out what belongs to its two steps (`--turbo-lora` with
`--turbo-lora-scale` and `--turbo-lora-alpha`, `--steps`, both `--sigma-shift-` flags, both `--draft-` flags, both `--audio-extra-`
flags) and add these:

```
--resolution 864x480 --draft-resolution 576x320 --draft-steps 1 --draft-upsample learned --draft-carry-noise \
--sigmas-video 1,0.973,0.75 --sharpen 0.15 \
--turbo-lora models/MiniMax-H3-FL2V-Turbo-4step-v1.3-768p-MLX --image first.png --anchor first
```

Two models stand behind what follows. The noise levels, the loss of detail and the garbled lines across the mouth were found with the
community model [Singularity V3](community-models.md). The likeness, the detail with `--sharpen`, the clips of 10 s, the clips that end
on a picture and the letters after a second small step are the official model's.

The LoRA is made for four steps. `--sigmas-video` gives the picture's noise level at each step instead, because no shift of the usual grid
fits three. What the levels do, on the same seeds:

| `--sigmas-video` | What it does to the clip |
|---|---|
| 1, 0.923, 0.75 (`--steps 4 --sigma-shift-video 6`) | a first jump that long turns a waving hand orange-red |
| 1, 0.96, 0.857 (`--steps 4 --sigma-shift-video 12`) | right colours, but the softest picture |
| 1, 0.973, 0.65 and lower | sharp, but the fingers of a waving hand stick together |
| **1, 0.973, 0.75** | **the hands and colours of four steps** |

How close the face stays to the picture's shows no clear difference to the four steps of Turbo v4: 0.68 against 0.65 (SFace cosine, mean
over four clips of two people, M5 Ultra 256 GB; one of the two came out closer, the other level). The picture is softer: fine detail was 8
to 23 % lower (four pairs of clips, variance of the Laplacian). `--sharpen 0.15` puts it back: a 3x3 mask on the brightness while the mp4
is written, which leaves the frames themselves as they are. With it the official model's four clips had 3 to 6 % more detail than four
steps, which had no sharpening (variance of the Laplacian divided by that of the brightness), without halos along hair or more noise in
dark places. In the fastest moment of a wave the fingers can merge for a frame or two, as with four steps.

To make the LoRA (a download of 2.0 GB):

```bash
hf download lightx2v/Minimax-h3-Turbo minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors \
  --revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e --local-dir loras
printf '%s  %s\n' 70103fd0d80a947ed4e7fe6f88915863d54ef22c5cab03bd5d2fd649385ffe1e \
  loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors | shasum -a 256 -c - && \
python scripts/convert_comfy_lora_to_mlx.py \
  --source loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors \
  --config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json \
  --output-dir models/MiniMax-H3-FL2V-Turbo-4step-v1.3-768p-MLX --source-repo lightx2v/Minimax-h3-Turbo
```

**When somebody speaks in the clip**, add `--sound-lora` and `--picture-prompt` as [above](#spoken-words-that-come-up-as-subtitles). In
three steps a subtitle can come out badly: one clip in six of a scene had three garbled lines across the mouth, and none in four steps.
A clip without speech does not need it.

### When to take four steps

The four steps of Turbo v4 need no second LoRA. Take them for:

- **Clips that end on a picture**, alone or with a first one. In three steps a raised, waving hand came out orange-red in 7 of 8 clips (480p,
  5 s, M5 Ultra 256 GB); in four steps it did in none of the same clips. They cost about 6 to 9 s more per clip there.
- **Clips longer than about 5 s.** Of four clips of 10 s one had a garbled subtitle and one a half transparent hand that came into the
  picture; the same seeds in four steps had neither.

```
--resolution 864x480 --draft-resolution 576x320 --draft-steps 1 --draft-upsample learned --draft-carry-noise \
--steps 5 --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX --image first.png --anchor first
```

For a last picture add `--image last.png --anchor last`, or put it in place of the first one.

**Why only the first step is small.** With the four steps, `--draft-steps 2` saves another 29 s of a 5 s clip on the M6 but can leave
garbled letters: H3 draws its [subtitles](#spoken-words-that-come-up-as-subtitles) in the second step, and letters do not survive the
enlargement. Seven seeds of a scene with a spoken line gave white strokes across the face once and a second, garbled line under the
subtitle three times. A scene where nobody speaks and the prompt mentions no words had a garbled subtitle in one seed of six. With one
small step the same seeds had neither, and the scene with the spoken line had neither with all four on the full canvas.

**Why not the 2-step LoRA.** In two of the clips looked at, made with [Singularity V3](community-models.md), the face came out longer
and harder than in the picture. `--picture-match-tone` corrects a clip's colours; nothing corrects the face.

**Why the first may be small.** It settles where things are, the others draw them. On two thirds of each side a step
takes 18 s in place of 51 s on the M6 24 GB. What decides the picture is how the estimate comes to the full canvas:

| From the small canvas to the full one | What it does to the clip |
|---|---|
| a kernel (`bicubic`, `dct`) | double outlines along window frames and hair, or dark and bright lines |
| the table of `learned` alone | clean, but softer from second to second |
| **`learned`** | **clean, and as sharp as four full steps** |

| Clip, engine time with every load | M6 24 GB | four steps, all on the full canvas | Peak | M5 Ultra 256 GB | four steps, all on the full canvas |
|---|---:|---:|---:|---:|---:|
| **864x480, 5 s, three steps** | **154 s** | 231 s | 9.9 GB | **35 s** | 53 s |
| 864x480, 5 s, three steps, somebody speaks (the sound first) | 174 s | not measured | 10.3 GB | 41 s | not measured |
| 864x480, 5 s, four steps | 203 s | 231 s | 10.6 GB | 44 s | 53 s |
| 864x480, 10 s, four steps | 544 s | 654 s | 11.2 GB | 107 s | 129 s |
| **1280x704, 5 s, three steps, draft 864x480** | not measured | 788 s | not measured | **101 s** | 157 s |
| 1280x704, 5 s, four steps, draft 864x480 | 690 s | 788 s | 12.4 GB | 131 s | 157 s |
| 864x480, 5 s, four steps, `--draft-steps 2` | 174 s | 231 s | 10.4 GB | 40 s | 53 s |

The M6's times are the official model's; on the M5 Ultra 5 s clips were timed with both models, and the 129 s is Singularity V3's. The M5
Ultra's times come from different rounds. The 53, 129, 157 and 40 s are from an earlier round, in which four steps with the small first
one took 47 s (5 s) and 117 s (10 s) in place of 44 and 107 s. A clip in which somebody speaks was also made both ways in turn, while that
Mac had other work: 43.5 s in three steps with the sound first, 47.3 s in four. The M6's 174 s is the mean of two runs, 168 and 179 s.

A latent is not a picture, so a kernel made for pictures does not fit it. `learned` reads a table
(`minimax_h3_mlx/latent_enlarge.npz.b64`) fitted on footage encoded at both sizes: each cell of the full canvas is a linear function
of the 3x3 cells around it on the small one. There is one for drafts of 2/3 of the sides (576x320 for 864x480) and one for 1/2
(640x352 for 1280x704); other sizes are refused. `scripts/fit_latent_enlarge.py` makes it from your own clips.

The steps after it repair the fine detail, but keep what they find in the coarsest eighth of the frequencies, and that part of
the latents says how sharp the whole picture is. The table is fitted to footage, and what the model draws on the small canvas is
less sharp than footage of that size, so the table's answer is too soft there. What puts it right depends on the clip:

- With a first or last picture, the picture does. It is encoded on both canvases anyway, so the engine compares its enlarged small
  latents with its full ones and corrects every frame by the same rule. A soft picture gives a soft clip, a sharp one a sharp clip,
  as on the full canvas.
- Without one, the coarsest eighth is the middle between the table's answer and the small latents as they are. In 13 clips that is
  where the estimate of the same run on the full canvas was, on average.

Neither takes time worth measuring.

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
