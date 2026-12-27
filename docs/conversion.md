[Home](../README.md) / [Full precision and INT8](../README.md#tasks) / Conversion tools · English · [繁體中文](conversion.zh-TW.md) · [简体中文](conversion.zh-CN.md)

# Conversion tools

Commands on this page run from the repository root.

Every tool that builds or converts weights, and where its command is:

| Script | What it makes | Command |
|---|---|---|
| `scripts/quantize_text_encoder.py` | the 4-bit streamed text encoder | [Install](install.md), [INT8 route](int8.md#2-build-the-low-memory-mlx-4-bit-text-encoder) |
| `scripts/convert_int8_w8a8.py` | the W8A8 DiT store of the fast path (also from the Ref2VA DiT) | [Install](install.md) |
| `scripts/convert_comfy_lora_to_mlx.py` | Ref2V Turbo adapters in the engine's layout | [References and extend](references.md) |
| `scripts/build_stream_quant.py` | the 4-bit Ref2VA DiT for voice lines | [Voice lines](voice.md) |
| `scripts/fetch_p_image.py`, `scripts/build_p_image_w8a8.py` | P-Image-OSS weights and its merged W8A8 store | [Images](image.md) |
| `scripts/convert_community_model.py` | a video model or text encoder that others published for ComfyUI, such as Singularity V3 | [Community models](community-models.md) |
| `scripts/convert_turbo_lora_to_mlx.py` | the native MLX Turbo-v4 adapter, from the original release | below |

## 5. Reproducible Turbo conversion tool

Normally, download `water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX` directly. To revalidate and package the original Larry release yourself:

```bash
python scripts/convert_turbo_lora_to_mlx.py \
  --source /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --config models/MiniMax-H3-MLX-Argus-Calibrated-INT8/config.json \
  --output-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --source-repo larryvrh/MiniMax-H3-Turbo-Lora \
  --source-revision 43a74557ac3f6539db8e0f2a959d03feb7a81480
```

Conversion changes only the MLX packaging and index layout; it does not change the BF16 tensor values.

---

← Prev: [INT8 route](int8.md) · Next: [Community models](community-models.md) → · [Troubleshooting](troubleshooting.md)
