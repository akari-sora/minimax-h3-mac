[Home](../README.md) / How it fits together · English · [繁體中文](architecture.zh-TW.md) · [简体中文](architecture.zh-CN.md)

# How it fits together

For developers who open this repository for the first time: which projects belong together, what happens between a prompt and
an MP4, and which file does what. Read from the code of v0.4.0.

- [The projects](#the-projects)
- [From prompt to clip](#from-prompt-to-clip)
- [The modules](#the-modules)
- [Presets and switches](#presets-and-switches)
- [How a change is proved](#how-a-change-is-proved)

## The projects

```mermaid
flowchart TD
  nodes["<b>ComfyUI nodes</b><br/>branch comfyui-mac<br/>GPL-3.0"]
  skill["<b>Agent skill</b><br/>h3-colab-skill<br/>branch mac-mlx<br/>MIT"]
  engine["<b>Engine: this repository</b><br/>branch mac-m6<br/>Apache-2.0"]
  weights[("<b>Weights on your disk</b><br/>MiniMax H3 Community License")]
  nodes -->|"write a job for"| skill
  skill -->|"starts"| engine
  engine -->|"reads"| weights
```

- **Engine**, this repository: Python and Metal code on [MLX](https://github.com/ml-explore/mlx) that turns weights and a prompt into a
  clip, a voice line or a picture. It works without the other two. A fork of
  [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac).
- **[Agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx):** installs the engine and the weights, picks the settings
  and runs the jobs, from the command line, on a web page on your Mac, or for an AI agent over MCP. Its
  [`mac/engine.json`](https://github.com/akari-sora/h3-colab-skill/blob/mac-mlx/h3-multimodal-colab/mac/engine.json) names the engine
  commit; the setup builds that engine from the upstream commit and a list of patches.
- **[ComfyUI nodes](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac):** six thin nodes. Five write a job for the skill
  and hand back its video, sound or picture; the sixth checks the installation. Their
  [`pin.json`](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/pin.json) names the skill commit and the engine commit.

A new engine release reaches the other two only when these files change. None of the three contains
weights; those have [their own licence](credits.md#license).

## From prompt to clip

`scripts/generate.py` calls `generate_cli.py`, which reads the switches and hands over to `MiniMaxH3Pipeline` in `pipeline.py`.
Everything below is one call of that pipeline. Dashed steps run only when you ask for them.

```mermaid
flowchart TD
  input["<b>Prompt</b>, pictures, recordings<br/>generate_cli.py"]
  text["<b>Text encoder</b><br/>text_encoder.py"]
  cond["<b>Pictures and recordings to latents</b><br/>video_vae.py, audio_vae.py"]
  sound["<b>Sound first</b><br/>pipeline.py, --sound-lora"]
  steps["<b>Steps of the DiT</b><br/>picture and sound together<br/>dit.py, 50 blocks from streaming.py"]
  adec["<b>Sound decoder</b><br/>audio_vae.py"]
  vdec["<b>Picture decoder</b><br/>video_vae.py"]
  file["<b>MP4 and WAV</b><br/>stream_mux.py or media.py, ffmpeg"]
  label["<b>AI label</b><br/>ai_label.py, --ai-label"]
  input --> text --> cond --> sound --> steps --> adec --> vdec --> file --> label
  classDef opt stroke-dasharray: 5 5
  class cond,sound,label opt
```

The DiT (diffusion transformer) is the model that draws. Its 33 billion parameters do not fit into 24 GB, not even at 8 bits each.
Every `--profile` and both presets therefore take the low-memory route: one part is in memory at a time, and it is released before the
next one loads.

| Stage | In memory | What the fast path does here |
|---|---|---|
| **Text encoder** | one of its 50 layers | reads the next two ahead while the GPU works (`--text-encoder-fast-stream`) |
| **Pictures, recordings** | only the encoder half of the picture model (0.7 GB), or the sound model | nothing in the presets; [faster encoding](optimizations.md#the-switches) is a switch of its own |
| **Before the steps** | a table in place of 13 of the 33 billion parameters: they depend on the noise level alone (`adaln.py`) | reads the table from disk (`--adaln-disk-cache`) |
| **Sound first** | as in the steps, with the 4-step LoRA | `clean-24gb` only: four short forwards next to a very small video, which is thrown away |
| **Steps** | one of its 50 blocks; on the fast path also the next one's int8 weights (`--w8a8-prefetch`) and up to 6 GB of buffers to use again (`--dit-cache-mb`) | two forwards instead of four (`--turbo-lora`, `--steps`), activations in int8 as well as weights (`w8a8.py`), several operations in one Metal pass (`lora_fused.py`); in `fast-24gb` the first forward is on a small canvas (`latent_resize.py`) |
| **Sound decoder** | the sound model | its activations as Metal kernels (`audio_activation_metal.py`); loudness to -16 LUFS (`loudness.py`) |
| **Picture decoder** | the decoder half of the picture model | int8 (`vae_w8a8.py`), smaller overlap between tiles, its converted weights kept on disk (`--video-vae-param-cache`) |
| **File** | nothing of the model | ffmpeg takes each finished piece of video while the next one decodes (`--stream-mux`) |

- **More memory:** `--dit-resident-gb N` keeps up to N GB of blocks loaded after their first use. `--no-low-memory` keeps the text
  encoder and both decoders loaded too; the DiT stays streamed unless you add `--no-stream-blocks` and use no LoRA.
- **Without `--stream-mux`** the picture is decoded first, then the sound, and `media.py` writes the file at the end.
- **Several clips:** each run of `generate.py` starts from nothing. `scripts/generate_worker.py` keeps parts loaded between clips
  ([Several clips in a row](clip-worker.md)).
- **Another model:** `--transformer` with its `--w8a8-weights`, `--text-encoder` and, for pictures, `--p-image` take other folders of the
  same layout. `scripts/convert_community_model.py` makes them from models that others published ([Community models](community-models.md)).
- **Still pictures** (P-Image-OSS) go through the same DiT code from `image_pipeline.py`, with a text encoder and a decoder of
  their own.

## The modules

All of `minimax_h3_mlx/`. To read the code, start with `generate_cli.main`, then `MiniMaxH3Pipeline.__call__`, then `dit.py` and
`streaming.py`.

| Command line | |
|---|---|
| `generate_cli.py` | every switch of `generate.py`, their checks, and the run |
| `cli_presets.py` | `--preset`: its flags, the measured sizes, the flags per chip, the check for missing files |
| `overhead.py` | holds the switches for the stages around the DiT |
| `worker.py`, `worker_server.py` | several clips in one process; the same on a Unix socket |
| `forward_profile.py` | stage times as JSON (`--forward-profile-json`) |

| Pipeline | |
|---|---|
| `pipeline.py` | the order of the stages, sound first, draft and refine, both decodes |
| `packing.py` | puts text, pictures, sound and video into one sequence with one clock |
| `scheduler.py` | the noise levels and the Euler step, separate for video and sound |
| `latent_resize.py` | from the small first canvas to the full one (`--draft-upsample`) |
| `clip_tail.py` | continues a clip from its own latent (`--save-tail`, `--hold-tail`) |

| Model | |
|---|---|
| `config.py` | the sizes of the model |
| `dit.py` | the diffusion transformer |
| `text_encoder.py` | the first 50 layers of Qwen3-VL-32B, and its vision part when there are pictures |
| `adaln.py` | the table that replaces the AdaLN projections |
| `turbo_lora.py`, `native_turbo_lora.py` | read LoRA adapters block by block: PEFT files, and the engine's own layout |
| `lora_fused.py`, `base_fused.py` | several operations in one Metal pass, with a LoRA and without one |
| `block_cache.py` | skips blocks whose result hardly changes (`--block-cache`; lossy, not in the presets) |

| Weights and quantization | |
|---|---|
| `load.py` | loads the released checkpoints |
| `streaming.py` | loads the DiT block by block, or keeps blocks |
| `selective_loading.py` | reads single tensors out of a safetensors file |
| `quantize.py`, `activation_quant.py` | 2- to 8-bit weights; INT8 calibrated on real activations |
| `w8a8.py` | int8 weights times int8 activations on the GPU's matrix units |

| Decoders | |
|---|---|
| `video_vae.py` | pixels to latents and back, in tiles |
| `vae_w8a8.py` | the picture decoder in int8 |
| `fast_encoder.py` | the picture encoder as matrix products (`--video-vae-encode-matmul`) |
| `audio_vae.py`, `audio_activation_metal.py` | sound to latents and back; its activations as Metal kernels |

| Still pictures (P-Image-OSS) | |
|---|---|
| `image_cli.py` | the command line of `generate_image.py` |
| `image_pipeline.py` | text to image and edits on the same DiT |
| `image_text_encoder.py`, `image_vae.py` | its Qwen3-VL-4B text encoder and its decoder |

| Sound and picture files | |
|---|---|
| `media.py`, `stream_mux.py` | write the MP4 and WAV: at the end, or while the video decodes |
| `media_input.py`, `media_tools.py` | read recordings and clips with ffmpeg; find ffmpeg |
| `loudness.py` | one gain for the whole sound (`--audio-loudness-lufs`) |
| `picture_tone.py`, `join_tone.py` | match the colours to the first picture, or to the clip before |
| `ai_label.py` | marks a file as AI-generated (`--ai-label`) |
| `media_metrics.py` | compares two finished clips; not used when generating |

| Licence, downloads, checks | |
|---|---|
| `license_gate.py` | asks for the model licence before weights are fetched or a store is built |
| `asset_manager.py`, `asset_preflight.py` | download and verify the weights; check the headers of local ones |
| `doctor.py`, `cleanroom_smoke.py` | check an installation; check that an installed package can write an MP4 |

| Experiments, not used when generating | |
|---|---|
| `macsol_reference.py`, `macsol_metal.py` | a sparse attention that did not become a switch |
| `block_local_reshard.py` | another file layout for the blocks |

The scripts that build weights, measure and check: [scripts/README.md](../scripts/README.md). Finished clips with their prompts:
[examples/README.md](../examples/README.md). `reference/` has the diffusers files of MiniMax H3 that some tests compare with, and
`research/` old working notes of the upstream project.

## Presets and switches

A preset is a list of ordinary switches. Your own switches win over it, and `--print-argv` prints the command that results.
Both presets run one measured case: text to video, 864x480, 5 s. The differences:

| | `--preset fast-24gb` | `--preset clean-24gb` |
|---|---|---|
| For | a quick clip | a clip with faces |
| First of the two picture steps | on 448x256 | on the full 864x480, `--draft-carry-noise` |
| Strength of the 2-step LoRA | 1.0 | 0.7 |
| Sound | one more step without the picture, `--audio-extra-steps 1` | made first by the 4-step LoRA, `--sound-lora` |
| Time for a clip | the quicker one | about one and a half times as long |

Times on both Macs: [the fox benchmark](fox-benchmark.md).

A switch for speed is one of two kinds.

**Same output:** the MP4 and WAV are the same files, byte for byte, with the switch and without it. These change only how the work is
done:

- reading and caches: `--text-encoder-fast-stream`, `--adaln-disk-cache`, `--w8a8-prefetch`, `--dit-cache-mb`, `--dit-resident-gb`,
  `--video-vae-decoder-only`, `--video-vae-param-cache`
- DiT: `--lora-fused-*`, `--w8a8-fused-*`, `--base-fused-kernels`, `--sdpa-out-concat`, `--adaln-affine-metal`, `--w8a8-tile`,
  `--w8a8-fc2-split-k`, `--sdpa-serial-heads` and its `-min-rows`
- decoders and file: `--audio-fast-activation`, `--stream-mux`, `--video-vae-no-block-eval`, `--video-vae-one-pass-kernels`,
  `--video-vae-gemm-tile`, `--video-vae-gpu-post`, and `--video-vae-batch-tiles` with the int8 decoder

**Lossy:** the clip changes. The stock 4-step command (Turbo v4 LoRA, four forwards on the full canvas) already runs on quantized
weights: an INT8 DiT, a 4-bit text encoder and a bfloat16 picture decoder. Both presets go further, so both are lossy against it:

- fewer steps, with other LoRAs or a weaker one: `--steps`, `--turbo-lora`, `--turbo-lora-scale`, `--audio-extra-steps`, `--sound-lora`
- a smaller first canvas, in `fast-24gb` only: `--draft-resolution`, `--draft-upsample`
- int8 activations next to int8 weights: `--w8a8-weights`, `--video-vae-w8a8`
- another rounding: `--fc2-split-k`, `--video-vae-fast-qk-norm`
- other tiles: `--video-vae-decode-overlap`, `--video-vae-tight-tiles`
- louder or quieter sound: `--audio-loudness-lufs`

The last switches of a preset, and those it adds on an M6 or an M5 Ultra, are of the first kind: they make the preset faster and
leave its files as they were.

Where a switch is explained: `python scripts/generate.py --help` has all of them; the lists above say which keep the
output. What the ones for speed do and save is in [the switches](optimizations.md#the-switches), and what the lossy ones cost in
[Quality](quality.md).

## How a change is proved

1. **Same output is a checksum.** The MP4 and WAV of a run with the switch have the same md5 as those without it. The tests in `tests/`
   compare the parts on small models without weights.
2. **Time is measured in turn.** The old and the new command alternate in one session on one Mac, after a warm-up, and the median counts.
   A ratio is made only from times of the same session. The runs are in `docs/data/`, the method in
   [Benchmarks and method](bench-method.md#method).
3. **A lossy change is looked at.** It is compared with the same model without the shortcut, at the same seed: by limits on sharpness,
   motion and flicker, by speech scores, and by watching the clips ([how quality was judged](quality.md#how-quality-was-judged)).
   A new size joins a preset only when it passed this and was measured on a 24 GB Mac.
4. **Each chip is measured.** What helps the M5 Ultra can slow the M6 down. A preset gives a chip a switch of its own only after a run on
   that chip showed the gain (`CHIP_FLAGS` in `cli_presets.py`). Today these are the M6 and the M5 Ultra.

### Run the tests

After the [installation](install.md), in the same environment:

```bash
pip install pytest
python -m pytest tests
```

They need no weights and take about three minutes on a 24 GB M6. Comparisons with the PyTorch original are skipped unless torch and
diffusers are installed.

---

[Scripts](../scripts/README.md) · [Optimizations](optimizations.md) · [Quality](quality.md) · [Troubleshooting](troubleshooting.md)
