[Home](../README.md) / [Images](../README.md#tasks) / Images · English · [繁體中文](image.zh-TW.md) · [简体中文](image.zh-CN.md)

# Images (P-Image-OSS)

### Images with P-Image-OSS

`python -m minimax_h3_mlx.image_cli` runs Pruna AI's [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS), an
image model built on MiniMax-H3, on this engine: text to image, and editing with 1 to 8 input pictures. A 1024x1024
image takes **27.4 s on the M6** and **6.1 s on the M5 Ultra**; 2048x2048 takes **79.8 s** and **17.4 s** (merged
W8A8 store). On the same M5 Ultra, diffusers on PyTorch (MPS, BF16) takes 5.6-5.9 s per 1K image after a 17.7 s load
and 22.3 s per 2K image. `--batch` runs several pictures in one process (a 1K picture in a batch: 3.7 s), each PNG
byte-identical to its single run.

![P-Image-OSS: text to image and edits](img/p-image-samples.jpg)

<sub>AI-generated with P-Image-OSS on this engine: a fox in snow (text to image), the same fox with a red scarf
(an edit), the fox wearing the hat of picture 4 (a two-picture edit), and the hat (text to image).</sub>

Weights (official links only; this repository mirrors none):

| Job | Weights | Licence |
|---|---|---|
| Images | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) and its LoRA in [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy), pinned in `minimax_h3_mlx/p_image_assets.json` and fetched with `scripts/fetch_p_image.py` (about 15 GB); optionally a merged W8A8 store from `scripts/build_p_image_w8a8.py` | MiniMax H3 Community License; the text encoder's Qwen3-VL-4B parts Apache-2.0 |

Switches, recipes, quality gates and every measurement: [docs/audio-jobs.md](audio-jobs.md),
[docs/p-image.md](p-image.md), and the performance page [docs/performance.en.md](bench-method.md#voice-lines-recording-driven-clips-and-images).

After [installation](install.md), run this once from the repository root to download and verify the image weights and convert the LoRA.

```bash
python scripts/fetch_p_image.py --models models \
  --dit-config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json
```

---

← Prev: [Lip-sync](lip-sync.md) · Next: [Image edits](image-edit.md) → · [Troubleshooting](troubleshooting.md)
