[Home](../README.md) / [Video modes](../README.md#tasks) / References and extend · English · [繁體中文](references.zh-TW.md) · [简体中文](references.zh-CN.md)

# References and extending a clip (Ref2VA)

Commands on this page run from the repository root.

Reference mode (Ref2VA) runs MiniMax's own BF16 Ref2VA DiT (`Ref2VA/transformer` of MiniMaxAI/MiniMax-H3, 66 GB),
streamed block by block, with reference pictures (`--ref-image`), a reference voice (`--ref-audio`) or a reference
video, and it can continue a clip (`--context-video`). Its text encoder, VAEs, tokenizer and processor are the FL2VA
ones, so `--checkpoint` stays the FL2VA folder. The default turbo adapter is Comfy-Org's Ref2V Turbo 4-step v0.1.

> **Known issue: Ref2VA video can drift sideways with the default v0.1 adapter.** In a 480×864 test with the same
> picture, prompt and seed, horizontal displacement was −182 px with Comfy-Org v0.1 and −0.2 px with LightX2V v1.0
> 768p (one clip per adapter). Reference inputs, extensions and recording-driven video share this path. v0.1 stays
> the default. v1.0 is optional and has limits of its own: in our checks it fell short on sharpness in some clips,
> and in two separate 864×480 development runs (seeds 11 and 12) that asked for quiet room tone, Whisper detected
> possible speech. To try it, follow the [v1.0 instructions](audio-jobs.md#ref2va-the-v10-768p-adapter) and check the picture and the soundtrack.
> The published agent skill uses v0.1 too, and voice lines, which are sound only, use v0.1.

## Minimal commands

After [installation](install.md), also place the [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) `Ref2VA/transformer` folder under `models/MiniMax-H3/` and the [Comfy-Org v0.1 LoRA](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) in `loras/`. Supply your own `person.jpg` and `voice.wav`. Run the conversion once.

```bash
python scripts/convert_comfy_lora_to_mlx.py \
  --source loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors \
  --config models/MiniMax-H3/Ref2VA/transformer/config.json \
  --output-dir models/MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX --source-repo Comfy-Org/MiniMax-H3
```

Make a clip, then use its last frame and the original picture to continue it. The engine uses the final 22 frames and one second of audio as context. The new clip contains only the continuation.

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

The new part draws in its own tone: its first frame can come out too bright, and the picture then settles a few levels
below the earlier clip. `--context-match-tone` eases the first 1.5 s in from the last pinned frame's brightness and
colours, so the join neither flashes nor gets darker (0.3 s of CPU, off by default; a clear cut at the join is left alone).

It is also softer than the earlier clip. `--sharpen 0.3` puts a part of the detail back while the mp4 is written: right after three joins
0.70 to 0.76 of the earlier clip's (variance of the Laplacian) in place of 0.52 to 0.57, without halos at 1:1.

On the 24 GB M6 at 480x864, 5 s, `--steps 5` (4 NFE): one picture took 560 s, a picture plus a reference voice 536 s
and a continuation 769-771 s. Every run, the weights, reference videos and each fix: [docs/apple-m6-24gb.md](apple-m6-24gb.md#ref2va-reference-pictures-videos-and-audio-and-continuing-a-clip).
Recording-driven clips use the same path: [Lip-sync](lip-sync.md).

---

← Prev: [Keyframes](keyframes.md) · Next: [Voice lines](voice.md) → · [Troubleshooting](troubleshooting.md)
