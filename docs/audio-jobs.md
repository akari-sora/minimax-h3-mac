[Home](../README.md) / [Voice and lip-sync](../README.md#tasks) / Switches and measurements · English only

<a id="voice-lines-and-recording-driven-clips"></a>

# Voice lines and lip-sync: switches and measurements

Two kinds of job that the stock command line cannot express, and what makes them fast:

- **A voice line**: only the sound of a Ref2VA clip on a 32x32 canvas, optionally in the voice of up to three
  reference recordings (`<Audio 1>` ...). The picture is never decoded.
- **A recording-driven clip**: a recording (speech, singing) is locked into the clip's own audio and the picture is
  generated to match it. The mp4's sound is the recording itself.

Every switch below is off by default. A command that uses none of them runs the same code as before: the tests
compare the full pipeline call against the base commit, and on the device the stock mp4 and its WAV keep their md5.

## Switches

| switch | what it does | refused with |
|---|---|---|
| `--audio-only` | no video VAE load or decode; the sound is written as 16-bit WAV to `--output`, which must end in `.wav` | `--drive-audio`, `--context-video` |
| `--ref-audio FILE` on its own | an audio-only Ref2VA request: voice references without any picture (before, the CLI and the pipeline asked for `--ref-image`) | `--image` (as before) |
| `--drive-audio FILE` | the recording is cut or padded with silence to the clip's audio latents, encoded once into the target audio rows, labelled clean at every forward and never stepped; the mp4's sound is the file itself at its own sample rate, cut or padded to the clip. Give the same file as `--ref-audio` too to name it `<Audio 1>` in the prompt. `--output` must end in `.mp4` | `--context-video`, `--audio-only`, `--audio-extra-steps`, `--refine-sigma` |
| `--dit-resident-gb G` | streamed DiT blocks: keep each block's loaded weights after its first forward, up to `G` GB, so later forwards reuse them instead of reading the checkpoint again. Same output | |
| `scripts/build_stream_quant.py --src DIT --out DIR --bits 4 --group-size 64 --adaln-bits 8` | a 4-bit DiT built one shard at a time (17.5 s and one shard of memory on a 24 GB Mac); the tensors are those of `quantize_dit` on a bfloat16 source; `config.json`, the index and `quant_config.json` are written last | |

The lock is the mechanism that audio inpainting uses (a denoise mask of 0 over the audio): the rows are the clean
latents, and the timestep table labels them t = 1.0 at every forward. No change to the DiT itself.

## Voice line recipe

```bash
python scripts/generate.py "$(cat line.txt)" \
  --checkpoint FL2VA --transformer Ref2VA-4bit --text-encoder TextEncoder-4bit \
  --turbo-lora Ref2V-Turbo-4step --turbo-lora-scale 1.0 --profile quality --steps 5 \
  --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache --memory-limit-gb 16 \
  --dense-dequant-profile off --memory-pressure-guard \
  --resolution 32x32 --duration 5.1 --seed 2 --audio-only --output line.wav \
  --dit-resident-gb 12 --adaln-disk-cache CACHE/adaln --text-encoder-fast-stream \
  --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal --sdpa-serial-heads 0 \
  [--ref-audio voice.wav ...]
```

The prompt carries a short sacrificial lead-in (`嗯。` and a pause) before the line; the caller cuts it at the silence
that follows. 32x32 is the smallest canvas the pipeline accepts (multiples of 32). A 5.1 s line packs 606 rows, of
which 155 are text and 207 audio.

## Speed

Two Macs: an Apple M6 Mac mini with 24 GB and an Apple M5 Ultra with 256 GB. A 5.1 s line (17 characters), seed 2,
4 NFE. Wall clock from `/usr/bin/time`, warm (not the first run after a cache was built). Each figure is the median
of 3 runs on one Mac in one session unless marked.

| route | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| stock command (BF16 DiT streamed, picture decoded, mp4) | 64.3 / 64.7 s (n=2) | 32.4 s |
| `--audio-only` | 63.2 s (n=1) | 37.5 s (n=1) |
| + AdaLN disk cache, faster text-encoder stream | 50.2 s (n=1 warm) | 22.8 s |
| + BF16 blocks resident (`--dit-resident-gb 40`) | does not fit | 12.1 s |
| 4-bit DiT instead of BF16 | 20.3 s (n=2) | 11.8 s |
| 4-bit DiT, blocks resident (`--dit-resident-gb 12`) | 18.1 s | 9.1 s |
| + no forward profiler | 16.5 s | 6.7 s |
| + fused LoRA/AdaLN kernels, one SDPA call: **the recipe** | **15.45 s** | **6.1 s** |
| the recipe on the BF16 DiT (no 4-bit build) | 39.6 s | |
| 15 s line (63 characters): stock command | 78.0 s (n=1) | 42.5 s (n=1) |
| 15 s line: the recipe | 31.5 s | 11.9 s |

(The timed recipe runs also passed `--lora-fused-qkv --sdpa-out-concat`, which did nothing here: there is one SDPA call, and
the Ref2V LoRA has one delta for q, k and v, which the switch has covered only since 2026-12-24. The output is the same.)

The recipe is 4.2x faster than the stock command on the M6 and 5.3x on the M5 Ultra for the 5 s line (2.5x and 3.6x
for the 15 s line). The stock mp4 itself is the same file (md5) on both Macs.

Within one DiT every route above writes the same WAV (md5), on both Macs: the 4-bit routes one file, the BF16 routes
another, which is also the sound track of the stock mp4. The 4-bit DiT changes the voice slightly (speaker similarity
0.91 to the BF16 line at the same seed); see Quality.

Where the recipe's time goes: on the M6 the DiT takes 9.5 s (2.9 s for the first forward, which reads the blocks,
then 2.2 s per forward), the audio VAE decode 2.4 s and the text encoder about 2 s. On the M5 Ultra the DiT takes
3.2 s (1.1 s, then 0.7 s per forward). The forward profiler (`--forward-profile-json`) synchronises around every
op it times, which at 600 rows costs 1.7 s on the M6 and 2.3 s on the M5 Ultra.

Kept as a process between lines (the same pipeline object, three lines in a row), a line takes 14.2 s on the M6
and 5.45 s on the M5 Ultra after the first (8-11 % less). `scripts/generate_worker.py` keeps it that way: see
[Several lines in one process](#several-lines-in-one-process).

Real-time factor on the M5 Ultra (recipe, no profiler, n=3): a 10.1 s line takes 8.57 s as its own process (0.85);
three 10.1 s lines in one process take 23.8 s (0.79 per second of sound; 7.7 s per line after the first, and the
first line's WAV is the same file as the single run's); the 15 s line takes 11.9 s (0.79). Of the 8.57 s, the DiT is
4.5 s (1,054 rows: 1.5 s, then 1.0 s per forward); the text encoder (re-streamed for every line on this route), the
audio decode and process start make up the rest.

### Several lines in one process

`scripts/generate_worker.py` runs one clip per request line, each the argument list `scripts/generate.py` would get,
with the pipeline loaded once: the streamed DiT with its resident blocks and the audio VAE stay loaded between
clips. A mixed batch of five (a line, a line with a voice, a 15 s line, a three-voice 15 s line, the first line
again) on the M5 Ultra, n=3 batches interleaved with single runs, every clip's WAV md5 equal to its single run in all
six batches (three with the text encoder kept, three streamed):

| line | single run | in the batch | saved |
|---|---:|---:|---:|
| 1, 5.1 s (loads the pipeline) | 6.19 s | 5.86 s | 5 % |
| 2, 5.1 s, one voice | 7.46 s | 6.14 s | 18 % |
| 3, 15 s | 10.90 s | 9.30 s | 15 % |
| 4, 15 s, three voices | 15.04 s | 13.05 s | 13 % |
| 5, 5.1 s | 6.19 s | 4.88 s | 21 % |
| the five | 45.8 s | 39.4 s | 14 % |

Keeping the text encoder's 50 layers loaded as well (`--keep-text-encoder`, 28.5 GB peak instead of 14.8 GB) was not
faster (40.0 s): once the first line has read the 4-bit encoder, the fast stream reads it from the page cache.

## Quality

Four lines (a calm woman, a firm man, a shouting seven-year-old girl, an elderly man), whisper-small ASR on the line
after the lead-in cut, DNSMOS P.835 on the same audio, n = 2 seeds per line and route.

| route | CER | DNSMOS SIG (woman, man, girl, elder) | mean SIG |
|---|---|---|---|
| BF16 DiT, 4 NFE (seeds 2, 3) | 0 | 3.53/3.33, 3.22/3.57, 2.99/2.27, 3.62/3.63 | 3.27 |
| 4-bit DiT, 4 NFE (seeds 3, 4) | 0 | 3.45/3.48, 3.49/3.15, 2.63/2.71, 3.58/3.61 | 3.26 |
| 4-bit DiT, 3 NFE (seeds 3, 4) | 0 | 3.21/3.10, 3.43/3.01, 2.49/2.49, 3.48/3.60 | 3.10 |

- At the same seed (3) the two DiTs score BF16 / 4-bit SIG 3.33 / 3.45, 3.57 / 3.49, 2.27 / 2.63, 3.63 / 3.58 and OVRL
  3.07 / 3.20, 3.35 / 3.27, 1.98 / 2.24, 3.42 / 3.36: no measurable cost from the 4-bit weights. The WAVs differ.
- CER is 0 after single-digit numerals are mapped (`9點` and `九點` are the same reading); before that mapping the
  man's line scores 0.053.
- The lead-in is found in 38 of 38 clips with `min_lead 0.12, max_resume 2.6, min_start 0.10` (10 of 38 with the
  thresholds tuned for another sampler, which miss leads of 0.14-0.35 s and pauses up to 2.45 s). With
  `max_lead 0.5`, three lines generated without a lead-in are not cut (a first sound longer than that is speech).
- A click inside the pause after the lead-in does not end that pause (`max_click 0.03`: a sound of at most 30 ms
  followed by at least 0.25 s of quiet). One 4-bit line at seed 3 has one: `嗯` at 0.50-0.88 s, a 30 ms click at
  1.32 s, the line at 1.98 s. The cut moves from 1.28 s to 1.94 s, so the line no longer starts with the click and
  0.63 s of quiet. Whisper (small) reads the whole line after either cut. Over 63 voice lines (BF16, 4-bit and W8A8
  DiTs) it is the only cut that changes.
- Voice reference, WeSpeaker ResNet34 cosine similarity to the reference recording (same seeds with and without it):
  BF16 0.79 / 0.80 with the voice, 0.60 / 0.44 without; 4-bit 0.76 / 0.78 with, 0.69 / 0.47 without; 4-bit at 3 NFE
  0.75 / 0.73 with. For scale: the same prompt at another seed 0.89, different speakers 0.06-0.35, the 4-bit and BF16
  line at the same seed 0.91.
- The 15 s line (63 characters): CER 0.063 for both the stock BF16 run and the 4-bit run (the same three
  homophones), SIG 3.40 and 3.34.
- 3 NFE saves one forward (0.7-2.2 s) and costs about 0.2 SIG and a little voice similarity, so the recipe keeps 4.

## Recording-driven clips

Measured with a 5.15 s English speech recording, 480x864, 4 NFE (Ref2VA DiT, the v0.1 Ref2V Turbo 4-step LoRA; see
[the v1.0 768p adapter](#ref2va-the-v10-768p-adapter)), the recording
also given as `--ref-audio` (`<Audio 1>`).

**The sound is the recording.** In every locked clip, the mp4's audio against the recording: lag 0, correlation
0.99998, SNR 44.7 dB (the AAC encode). The unlocked control's own sound is a new take of the line (correlation
0.94-0.96, SNR 8.8-10.9 dB; whisper hears an extra phrase in one).

**Lip sync, locked against unlocked.** The control is the same command with the same seed and the recording only as
`<Audio 1>`. SyncNet (offset in frames, confidence) on the locked clip, on the control as generated, and on the
control's picture with the recording muxed in (what you would ship without the lock):

| prompt, Mac, seed | locked | control, own sound | control picture + recording |
|---|---|---|---|
| text only, M5 Ultra, 7 | 0, 5.98 | 0, 6.87 | 0, 5.47 |
| text only, M5 Ultra, 8 | 0, 5.90 | -1, 5.79 | -1, 4.74 |
| text only, M5 Ultra, 9 | 0, 5.81 | 0, 5.67 | 0, 5.48 |
| text only, M6, 7 | 0, 5.84 | 0, 6.65 | 0, 5.35 |
| text only, M6, 8 (same-output switches on both) | 0, 5.86 | -1, 5.87 | -1, 4.94 |
| picture (three-quarter view), M5 Ultra, 7 | 0, 3.87 | 0, 4.30 | 0, 4.41 |
| picture (three-quarter view), M5 Ultra, 8 | 0, 4.29 | 0, 4.18 | 0, 4.29 |

Two readings, both seen. Against what you would ship without the lock (the control's picture with the recording
muxed in), the locked clip scores higher in all 5 text-only rows (5.81-5.98 against 4.74-5.48) and is always at
offset 0, where two controls are at -1. Against the control with its own new take, it is 2 higher, 1 equal and 2
lower (5.98 vs 6.87, 5.84 vs 6.65): the unlocked model syncs well to the sound it made itself, but that sound is not
the recording. The margins are small because the control's own take already follows the recording closely
(correlation 0.94-0.96). With a picture seen in three-quarter view, all three columns are about 4 (one locked loss
3.87 vs 4.41, one tie). SyncNet scores turned faces lower, so this is probably the face angle and not the lock
(inferred: a frontal-picture pair framed the face at the edge and could not be scored). All seven scorable locked clips had
offset 0 in one pass at full size. Eye check of frames 10, 45, 80 and 115 (and 0.5 s apart in the pairs): centred
face, mouth shapes changing through the line and lips closed at the end, where the recording is silent; no warping
or flicker.

**Speed.** Text only, seed 7, one run each unless marked.

| route | M6 24 GB | M5 Ultra 256 GB | output |
|---|---:|---:|---|
| plain command | 511.5 s | 150.3 s (median of 5 plain runs at seeds 7-9, locked and unlocked: 146.9-154.2 s) | |
| + same-output switches (fused LoRA/AdaLN kernels, buffer recycling, faster text-encoder stream, decoder-only video VAE with a parameter cache) | 461.7 s | | md5 equal |
| + BF16 blocks resident (`--dit-resident-gb 40`, `--memory-limit-gb 64`) | does not fit | 80.2 s | md5 equal |
| + the int8 fused video VAE decode of the fast path | 397.3 s | 62.8 s (n=3: 62.8, 63.2, 62.8) | PSNR 44.5 dB, SSIM 0.988 vs exact; SyncNet 0, 6.05 |
| 4-bit DiT instead (fast VAE, M6 streamed, Ultra resident) | 307.2 s | 65.2 s | another clip (PSNR 18.8 dB); SyncNet on the M6 0, 5.65 and 0, 5.70 (seeds 7, 8) |

With a picture the same-output switches go from 473.9 s to 417.2 s on the M6, md5 equal. On the M5 Ultra the
streamed BF16 DiT spends about half of each 26.8 s forward reading 38.5 GB of blocks (114-124 s of system time per
clip); resident, a forward takes 12.6 s. On the M6 the DiT is compute-bound at 15,969 rows (of a 511 s clip: linear
projections 46 %, attention 24 %, video VAE decode 20 %).
The 4-bit DiT gives the fastest M6 clip and keeps lip sync, but it is a different clip of the same prompt and seed
(on the M5 Ultra it is no faster than resident BF16). It was
not compared side by side for picture quality, so it is not a default.

## A W8A8 Ref2VA DiT

`scripts/convert_int8_w8a8.py --transformer <BF16 Ref2VA transformer> --out <dir>` builds the W8A8 projections that
`--w8a8-weights` takes (int8 weights after a block-Hadamard rotation, int8 activations per token at run time; no
calibration step). From the BF16 Ref2VA DiT: 44 s, 8.7 GB peak, 18 GB on disk. With `--dit-resident-gb` the kept
blocks keep their W8A8 projections (fixed with this change: before, the second forward failed). M5 Ultra, against
BF16 at the same prompt and seed, and the 4-bit build for scale:

| | BF16 | W8A8 | 4-bit |
|---|---|---|---|
| recording-driven clip, 4 clips: SyncNet confidence (mean) | 5.10 | 4.89 | 4.66 |
| same: sharpness, variance of the Laplacian | 231 / 201 / 73 / 116 | 223 / 215 / 75 / 114 | 182 / 168 / 86 / 88 |
| same: PSNR / SSIM to the BF16 clip | | 24.3-31.9 dB / 0.74-0.94 | 20.5-21.8 dB / 0.61-0.78 |
| same: wall clock, resident, fast VAE decode | 63.1-65.4 s, 48 GB | 53.7-56.7 s, 29 GB | 63.3-67.4 s, 19 GB |
| picture + voice reference clip, streamed: wall clock / SyncNet | 136.2 s / 7.09 | 124.7 s / 7.07 (PSNR 23.8 dB) | |
| voice lines: CER / DNSMOS SIG (4 lines, seed 3) | 0 / 3.20 | 0 / 3.33 | 0 / 3.29 |
| voice lines: speaker similarity to the BF16 line | 1 | 0.990 | 0.935 |
| a 5.1 s voice line, resident, n=3 | 7.25 s, 41 GB | 6.04 s, 22 GB | 6.1 s, 12 GB |

On the M6 24 GB (blocks streamed, the 18 GB store does not stay resident), same prompt and seed; the M6 build's block
files are identical to the M5 Ultra build:

| | BF16 | W8A8 | 4-bit |
|---|---:|---:|---:|
| recording-driven clip, text only, fast VAE decode | 404.9 s | 276.8 s (SyncNet 6.33 vs 6.05) | 307 s |
| picture + voice reference clip | 479.0 s | 388.0 s (PSNR 23.8 dB, as on the M5 Ultra) | |
| a 5.1 s voice line, n=3 | | 24.8 s streamed, 21.1 s with 8 GB of blocks kept | 15.2 s, all blocks kept (the recipe, seed 2, in this session; 15.45 s in the ladder above) |

So the fastest per Mac: W8A8 for every Ref2VA clip on both, and for voice lines on the M5 Ultra; the 4-bit DiT for
voice lines on the 24 GB Mac, where only it stays resident. Several voice lines in one process save 4 % on the M6
(123.0 s against 128.6 s for the batch of five above; every WAV the same file as on the M5 Ultra).

## Ref2VA: the v1.0 768p adapter

With the v0.1 Ref2V Turbo 4-step adapter (Comfy-Org), Ref2VA video can slide sideways. In one clip on the M5 Ultra
(480x864, 4 NFE) the subject's cumulative sideways shift was -182 px of the 480 px width: it left the frame after about
2 s and a second person appeared. With the same picture, prompt, seed and canvas, the clip stays centred without any
turbo adapter (29 NFE: +0.3 px) and with LightX2V's Ref2V Turbo 4-step v1.0 768p adapter at 4 NFE (-0.2 px, one face
in all 106 frames checked). Drift persisted with v0.1 when we changed to BF16, varied the reference
picture size, tried a 544x960 canvas or mirrored the picture. One clip per arm. Reference pictures, voice and video, extend
and recording-driven clips all run this path; voice lines are sound only and keep v0.1.

v0.1 stays the default. v1.0 is optional and has limits of its own: in our checks it fell short on sharpness in some
clips, and in two separate 864x480 development runs (seeds 11 and 12) that asked for quiet room tone, Whisper
detected possible speech with v1.0. If you try it, check the picture and the soundtrack.

Start with a working Ref2VA setup. The fox quickstart downloads FL2VA only. The first command below supplies
the config needed for conversion. Running a video also requires the Ref2VA weights.

```bash
hf download MiniMaxAI/MiniMax-H3 Ref2VA/transformer/config.json \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir models/MiniMax-H3
hf download lightx2v/Minimax-h3-Turbo minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors \
  --revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e --local-dir loras
printf '%s  %s\n' b4da466e43588004097dfbcde245ccc439c34a26bc997cb76a0b53a1d549ea0d \
  loras/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors | shasum -a 256 -c - && \
python scripts/convert_comfy_lora_to_mlx.py \
  --source loras/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors \
  --config models/MiniMax-H3/Ref2VA/transformer/config.json \
  --output-dir models/MiniMax-H3-Ref2V-Turbo-4step-v1.0-768p-MLX --source-repo lightx2v/Minimax-h3-Turbo
```

The [LightX2V adapter](https://huggingface.co/lightx2v/Minimax-h3-Turbo) uses the MiniMax H3 Community License.
The download pins the revision and the checksum guards conversion. The measured conversion left the optional
`--source-revision` metadata field empty.

Pass `--turbo-lora models/MiniMax-H3-Ref2V-Turbo-4step-v1.0-768p-MLX` instead of the v0.1 folder; the rest of
the command stays the same. The recording-driven scores and the Ref2VA times on this page were measured with v0.1.
The single comparison above does not establish quality across other prompts, seeds or modes.

## Known limitations

- **Ref2VA video made with the default v0.1 Ref2V Turbo adapter can shift the subject sideways.** The v1.0 768p
  adapter is an option with limits of its own: [Ref2VA: the v1.0 768p adapter](#ref2va-the-v10-768p-adapter).
- **A voice line given much more time than its text needs fills the gap with invented speech.** A 47-character,
  three-speaker line at 15 s (the time its text needs is 11.6 s): an extra garbled phrase in 2 of 3 seeds with an
  English third voice, and garbled speech before the line in 3 of 3 with a Mandarin one; at 11.6 s, 0 of 3 (CER 0,
  0.02, 0). Leave the duration to the text, or give at most the time the line needs.
- **The 4-bit DiT costs lip sync and sharpness in recording-driven clips.** Text-only, seeds 7-9 on two Macs: SyncNet
  confidence 4.95-5.70 against 5.86-6.05 for BF16 at the same seeds (always offset 0), and 20-25 % less detail by
  the variance of the Laplacian; with a picture the two are mixed. It is not a default; on the M5 Ultra it is no
  faster than resident BF16 (63.3 s against 63.2 s).
- `mx.compile` of the audio decoder gives the same output but is no gain where line lengths vary: 0.35 s against
  0.36 s once compiled for a shape at 207 latents, 0.72 s against 0.49 s on the first call of a shape (M5 Ultra).

## Not done

- The audio VAE (BigVGAN) decode: 2.1 s on the M6 for 5 s of sound. Folding channels into the batch for the
  anti-alias filters gives 1.94 s with a max difference of 0.008; not wired in.
- 3 NFE for voice lines (one forward less) only with a quality budget: see Quality.
- An earlier measurement of the same-output switches for recording-driven clips, 485 -> 427 s, had an empty prompt;
  with the real prompt it is 511.5 -> 461.7 s (above).
- Recording-driven clips with the Colab two-pass recipe (2/3 size, x1.5 upscale, second pass) were not built: one pass
  at full size already gives offset 0.
- The 4-bit DiT for recording-driven clips needs a picture-quality comparison before it can be a default.
