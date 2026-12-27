[Home](../README.md) / [Full precision and INT8](../README.md#tasks) / Community models · English · [繁體中文](community-models.zh-TW.md) · [简体中文](community-models.zh-CN.md)

# Community models

Commands on this page run from the repository root.

Other people publish their own versions of the H3 video model and of its text encoders, as files for ComfyUI. This page
converts such a file on your Mac into the folders this engine reads. We host none of these weights: you download them
from their authors, and `scripts/convert_community_model.py` checks and converts them while they come in.

## The models the script knows

| Name | What it is | By | Licence as published |
|---|---|---|---|
| `singularity-v3` | [MiniMax-H3 Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3), the video model: MiniMax's Ref2VA model trained further, with the four big projections of blocks 25 to 49 taken from FL2VA | DataifyResearch | the MiniMax H3 Community License file, the same text as MiniMax's (no licence tag on the page) |
| `qwen3-vl-32b-heretic` | [Qwen3-VL-32B Ultra Heretic for H3](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot), the text encoder of clips: Qwen3-VL-32B-Instruct edited by [llmfan46](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) with the tool Heretic; the page says what was changed | ethanfel | Apache-2.0 |
| `qwen3-vl-4b-heretic` | [Qwen3-VL-4B Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic), the same kind of edit of the smaller model that the text encoder of [P-Image-OSS](image.md) comes from | DreamFast | Apache-2.0 |

The set `v3` is all three. Each file is pinned by commit, size and sha256 in the script; `--list` prints them.

Singularity V3 is derived from MiniMax-H3, so the MiniMax H3 Community License, with its territories and its Acceptable
Use Policy, applies to it as to the official model; its author says so too. The same licence covers P-Image-OSS and the
official parts every set uses. The script asks for your acceptance like every other builder. See
[Credits and licence](credits.md#license).

## Convert

After [installation](install.md); the picture encoder also needs [P-Image-OSS](image.md). First look, then convert:

```bash
python scripts/convert_community_model.py v3 --dry-run
python scripts/convert_community_model.py v3
```

| Part | Download | On disk afterwards |
|---|---|---|
| video model (`transformer`, `w8a8`) | 66.3 GB | 47.0 GB |
| text encoder of clips (`text_encoder`) | 51.5 GB | 14.2 GB |
| text encoder of pictures (`p-image`) | 8.9 GB, and 8.9 GB of Qwen3-VL-4B-Instruct to compare with | 2.2 GB (the dry run says at most 2.5), the rest are links to P-Image-OSS |

Only the result is written; the downloads are not kept (`--keep-original DIR` keeps them, one folder per repository). A file whose sha256 is not the
published one stops the run and changes nothing. A run that broke off goes on with the parts that are not there yet; a part
that was not finished starts again from its first byte. On a slow line you can fetch a file with `hf download` first and give
its path (only Qwen3-VL-4B-Instruct is always fetched by the script). It runs on the CPU. By calculation it holds
about 6 GB in memory.

Leave a part official, or take another file:

```bash
python scripts/convert_community_model.py v3 --image-encoder official
python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors
python scripts/convert_community_model.py mine --dit hf:OWNER/NAME@COMMIT/FILE.safetensors
```

The file has to be a whole H3 video model, a Qwen3-VL-32B text encoder or a Qwen3-VL-4B one, in BF16, FP16 or FP32.
INT8, FP8 and GGUF files and pruned models are refused with the reason. For a file that is not in the list, read its page
for the licence first: the script cannot know it.

The result is `models/community/<name>/`, with a `SOURCE.json` in every folder that names the file, its commit and its
sha256, and a `set.json` that says which parts the set has.

## Use

Four options change against the official model; everything else stays. A clip from text, with the Turbo v4 adapter of the last
command in [Install](install.md) (0.8 GB):

```bash
python scripts/generate.py 'A red fox trots through fresh snow at dawn, its breath steaming.' \
  --checkpoint models/MiniMax-H3/FL2VA \
  --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
  --text-encoder models/community/v3/text_encoder --vision-encoder models/MiniMax-H3/FL2VA/text_encoder \
  --turbo-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX --steps 9 \
  --low-memory --stream-blocks --memory-pressure-guard --video-vae-dtype bfloat16 \
  --resolution 864x480 --duration 5 --output out.mp4
```

- V3 descends from the Ref2VA model, so the same two folders also run clips with references: put them into the commands of
  [References and extend](references.md), with the Ref2V adapter named there.
- Always give `--transformer` and `--w8a8-weights` of the same model. The engine refuses two that do not belong together,
  and a converted model without its store.
- Pictures: `--p-image models/community/v3/p-image` with `python -m minimax_h3_mlx.image_cli`. The picture model itself stays P-Image-OSS.
- The adapters were trained for the official models. With V3, Turbo v4 at 8 forwards (`--steps 9`) and the Ref2V
  adapter at 4 (`--steps 5`) have been in use; the three-forward adapter for clips from a picture was compared on four pairs (below).

## What was measured

On an M5 Ultra with 256 GB, one run each, 2026-12-23 and 24, the agent skill's commands with
`--memory-limit-gb 32 --dit-resident-gb 24 --sdpa-serial-heads 0`:

| Clip with V3 | Time per step |
|---|---|
| one reference picture, 704x1280, 124 frames, 4 forwards | 46.1 s (51.1 s without these three options), 236 s for the clip |
| from text, 480x864, 124 frames, 8 forwards | 22.8 s (25.0 s without them) |

- Clips from a picture, three forwards with the adapter made for them against four with Turbo v4, 864x480, 124 frames, two
  pictures with two seeds each, 2026-12-25: likeness to the picture (SFace cosine, mean over the clip) .556 .555 .720 .767
  against .538 .556 .699 .736, sharpness -2 to +15 %, 36 to 41 s against 43 to 44 s for the clip. These ran
  with the first forward on 576x320, with `--memory-limit-gb 16` and no resident blocks, on two development builds from before
  v0.4.0. No clip from a picture was compared between V3 and the official model.
- The conversion: rows of four blocks and of both text encoders, computed by this script from the published files, are bit for
  bit those of the weights these clips were made with (99 comparisons).
- **Not measured: whether V3 looks better than the official model, and V3 on a 24 GB Mac.** V3's author compared six pairs of clips
  against Ref2VA with a language model as the judge: 3.22 against 3.06 of 5 on average, better in motion, look and sound, worse
  in staying true to the reference (3.00 against 3.42) and in stability (2.75 against 3.08). Those are the author's numbers.

---

← Prev: [Conversion tools](conversion.md) · Next: [Troubleshooting](troubleshooting.md) →
