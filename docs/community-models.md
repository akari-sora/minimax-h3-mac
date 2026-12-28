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

The set `v3` is all three. Each file is pinned by commit, size and sha256 in the script; `--list` prints the names, commits and sizes.

Each model keeps its author's licence, also one that is not in the list. V3, like P-Image-OSS and the official parts of a set, is under the MiniMax H3 Community
License: [Credits and licence](credits.md#license).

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

The files in the list are checked against their published sha256, and only the result is written (`--keep-original DIR` keeps the downloads too,
one folder per repository). If a run is stopped, start it again: it removes what the stopped run left in the set's folder and goes on
with the parts that are not finished, each from its first byte. On a slow line you can fetch a file with `hf download` first and
give its path (only Qwen3-VL-4B-Instruct is always fetched by the script).

The conversion runs on the CPU while it downloads. The whole set took 36 minutes on an M5 Ultra with 256 GB, at 62 MB/s: there the
download set the pace. The script used 13 GB of memory at its short peaks and mostly 3 to 7 GB (one run, 2026-12-27, written to a RAM disk).

Leave a part official, or take another file:

```bash
python scripts/convert_community_model.py v3 --image-encoder official
python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors
python scripts/convert_community_model.py mine --dit hf:OWNER/NAME@COMMIT/FILE.safetensors
```

The file has to be a whole H3 video model, a Qwen3-VL-32B text encoder or a Qwen3-VL-4B one, in BF16, FP16 or FP32. INT8, FP8 and
GGUF files and pruned models do not work; the script says so.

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

- **References:** V3 descends from the Ref2VA model, so the same two folders go into the commands of
  [References and extend](references.md), with the Ref2V adapter named there.
- **From a picture:** with a first picture only, three forwards with the FL2V adapter, as in
  [Clips that start from a picture](quality.md#clips-that-start-from-a-picture); that page also says when to take four.
- **Pictures:** V3 draws them too, with the LoRA that makes a picture model of H3 ([Images](image.md) prepares it):

  ```bash
  python -m minimax_h3_mlx.image_cli --prompt 'A red fox in the snow.' --width 1024 --height 1024 --seed 7 --out fox.png \
    --p-image models/community/v3/p-image --checkpoint models/MiniMax-H3/FL2VA \
    --transformer models/community/v3/transformer --w8a8-weights models/community/v3/w8a8 \
    --lora models/P-Image-OSS-LoRA-PEFT/p-image-oss-lora-peft.safetensors
  ```

  The merged W8A8 store of P-Image-OSS holds the official video model, so it does not go with V3. The command leaves out the
  [speed switches](p-image.md#speed-switches). [Edits](image-edit.md) take the same folders.
- `--transformer` and `--w8a8-weights` belong together: the engine stops if one of them is a converted model and the other was not made
  from the same file.

## What was measured

All on an M5 Ultra with 256 GB, one run each:

- **From text:** 480x864, 124 frames, 8 forwards, 22.8 s per step (25.0 s without `--memory-limit-gb 32 --dit-resident-gb 24
  --sdpa-serial-heads 0`), 2026-12-23.
- **From a picture, three forwards with the FL2V adapter against four with Turbo v4:** 864x480 and 480x864, 124 frames, two pictures with
  two seeds each, 2026-12-25. Likeness to the face in the picture (SFace cosine, mean over the clip) .556 .555 .720 .767 against
  .538 .556 .699 .736; 36 to 41 s against 43 to 44 s for the clip. Only the three-forward clips had `--sharpen 0.15`; with it their
  sharpness was +15, +6, -2 and +7 % against four (variance of the Laplacian divided by that of the brightness). Both ran with the first
  forward on two thirds of each side, `--memory-limit-gb 16`, no resident blocks, and two development builds from before v0.4.0.
- **The conversion:** the whole set, made by this script from the published files, is bit for bit the one we had made earlier with
  another tool and used for these clips (all 2,051 tensors), 2026-12-27.
- **Pictures, V3 against the official model:** seconds per picture, one batch of seven pictures per model, same prompts and seeds,
  2026-12-28. Portrait at 2K 16.0 against 14.9, poster 5.7 against 5.5, group 4.6 against 4.3, anime 4.6 against 4.3, one edit 16.3 (2.9 of
  it for a table that is made once) against 13.0, a person put in another place 13.3 against 12.7, two pictures into one 23.5 against 23.0.
  A picture made alone takes about 2 s more at 1344x768. The official model ran on the optional merged store that
  `scripts/build_p_image_w8a8.py` makes. We looked at each picture once. The faces are good on both sides, except the small one in the
  picture made from two, which both models drew badly. Faults of V3: three people instead of four in the group picture, a Simplified
  character on the Traditional Chinese poster, no bookshelves in the library that a person was put into, a view about 12 %
  closer in the edit that should only change the colour of a coat, and a wrong last character on a shop sign (an extra picture, not one
  of the seven). The official model got these five right; the hands in its group picture are smeared.
- **V3 against Ref2VA, by V3's author:** six pairs of clips with a language model as the judge, 3.22 against 3.06 of 5 on average;
  better in motion, look and sound, lower in staying true to the reference (3.00 against 3.42) and in stability (2.75 against 3.08).
- **Known issue, not V3's alone:** dense swarms of tiny lights, such as fireflies, can turn into a regular pattern of dots in clips from
  text, with V3 and with the official model, in two and in four steps (864x480, 5 s, three seeds each), 2026-12-27. Another seed can
  help. What we ruled out so far: [Troubleshooting](troubleshooting.md)
- Not measured by us: clips of V3 against the official model's, and V3 on a 24 GB Mac, clips or pictures.

---

← Prev: [Conversion tools](conversion.md) · Next: [Troubleshooting](troubleshooting.md) →
