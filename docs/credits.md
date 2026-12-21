[Home](../README.md) / [Help](../README.md#tasks) / Credits and licence · English · [繁體中文](credits.zh-TW.md) · [简体中文](credits.zh-CN.md)

# Credits and licence

> This is a fork of [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) (Apache-2.0).
> The upstream project, built largely by the [Argus](https://github.com/lbx154/Argus) agent, runs MiniMax-H3 on Apple
> Silicon with MLX weight streaming. This fork (branch `mac-m6`) runs text, keyframe and reference modes on a 24 GB
> Apple M6 Mac mini (see the Ref2VA note on [References and extend](references.md)) and adds an opt-in two-step fast path, voice lines, lip-sync to a
> recording and P-Image-OSS images. The [full-precision path](bf16.md#the-full-precision-path-upstream-guide) is
> the upstream guide, kept up to date.

# Project and model links

- Argus Agent: <https://github.com/lbx154/Argus>
- Upstream project: <https://github.com/Argus-AiTeam/minimax-h3-mac>
- Upstream MiniMax-H3: <https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Argus calibrated MLX INT8 DiT: <https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8>
- Argus native MLX BF16 Turbo: <https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX>
- LightX2V Turbo v1.0 768p, and the Ref2V Turbo 4-step v1.0 768p LoRA (optional for reference-mode video): <https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Original Larry Turbo LoRA release: <https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA (fast path): <https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA (the default for reference-mode video and voice lines): <https://huggingface.co/Comfy-Org/MiniMax-H3>
- P-Image-OSS by Pruna AI (images): <https://huggingface.co/PrunaAI/P-Image-OSS>, LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B (P-Image-OSS text encoder base): <https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

---

# Acknowledgements

This project builds on the work of the following projects and teams:

- **Argus:** autonomously completed most of the code adaptation, experiments, validation, and documentation in this repository: <https://github.com/lbx154/Argus>
- **Argus-AiTeam:** repository maintenance and continued Apple Silicon optimization: <https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI:** the MiniMax-H3 model, architecture, and official base weights: <https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork:** the early MiniMax-H3 MLX port and community foundation that provided an important basis for this Mac localization: <https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI:** P-Image-OSS, the image model the image path runs: <https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org:** the Ref2V Turbo v0.1 LoRA, the default for reference-mode video and voice lines: <https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V:** the 768p Turbo and the Ref2V Turbo 4-step v1.0 768p LoRA, optional for reference-mode video: <https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers** (the P-Image-OSS reference pipeline) and **mlx-vlm** (the Qwen3-VL text encoders in MLX).

Powered by MiniMax H3.

---

# License

- **Code:** Apache-2.0, see [LICENSE](../LICENSE). The upstream code is by Argus-AiTeam and its contributors; every file
  this fork added, modified or deleted is listed in [MODIFICATIONS.md](../MODIFICATIONS.md).
- **Model weights:** this repository contains no weights; every link points to the official source. MiniMax-H3 is under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), and so are its
  "Model Derivatives" as that licence defines them (such as the INT8 DiT, the Turbo and pDMD LoRAs and the W8A8 store
  you build), in addition to any licence of their own (the pDMD LoRA, for example, is tagged Apache-2.0). P-Image-OSS by Pruna AI
  and the Ref2V Turbo LoRAs (Comfy-Org v0.1, LightX2V v1.0 768p) are under the same MiniMax licence; P-Image-OSS's text encoder is also based on
  Qwen3-VL-4B, whose parts are under Apache-2.0. That licence
  applies only in its "Applicable Territory", which excludes the European Union, the United Kingdom, the Republic of
  Korea and the United States of America. It includes an Acceptable Use Policy. Read it before downloading.
- **Outputs:** the Acceptable Use Policy requires clearly and prominently disclosing machine-generated content shared
  in public. Every clip and frame in this repository is AI-generated with MiniMax H3, and the pictures are
  AI-generated with P-Image-OSS.
- See [NOTICE](../NOTICE) for the required notice and attribution.

---

← Prev: [Troubleshooting](troubleshooting.md) · [Troubleshooting](troubleshooting.md)
