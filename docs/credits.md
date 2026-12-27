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
- LightX2V Turbo v1.0 768p, the Ref2V Turbo 4-step v1.0 768p LoRA (optional for reference-mode video), and the FL2V Turbo 4-step v1.3 768p LoRA (optional for clips from a first or last picture): <https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- Original Larry Turbo LoRA release: <https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora>
- pDMD 2-NFE LoRA (fast path): <https://huggingface.co/pdmd2026/pdmd_2NFE_lora>
- Comfy-Org Ref2V Turbo 4-step v0.1 LoRA (the default for reference-mode video and voice lines): <https://huggingface.co/Comfy-Org/MiniMax-H3>
- P-Image-OSS by Pruna AI (images): <https://huggingface.co/PrunaAI/P-Image-OSS>, LoRA <https://huggingface.co/PrunaAI/P-Image-OSS-Comfy>
- Qwen3-VL-4B (P-Image-OSS text encoder base): <https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>

## Licences of the linked models

Every Hugging Face repository this project links to, what it is used for and the licence it declares. "HF tag" is
the `license` field Hugging Face reported on 2026-12-22 (the four community models: 2026-12-27), copied as is (with `license_name` when the tag is `other`);
"none" means no tag or no file. "MiniMax text" is a LICENSE file identical to the MiniMax-H3 one (sha256
`59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`), the text `scripts/accept_license.py` shows.
Nothing is mirrored here; every row links to its source.

| Repository | Used for | Revision used | HF tag | Licence files |
|---|---|---|---|---|
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | base model: text encoder, VAEs, transformers | `12253298` | `other` (minimax-h3-community-license-agreement) | LICENSE (MiniMax text), docs/QA-about-License.md |
| [water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8) | calibrated INT8 DiT | `70505b09` | `other` (minimax-h3-community-license) | LICENSE (MiniMax text) |
| [water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX) | native MLX BF16 Turbo LoRA | `9771f9c6` | `apache-2.0`; base model MiniMaxAI/MiniMax-H3 | none |
| [pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) | pDMD 2-NFE LoRA (fast path) | `3bc1bf12` | `apache-2.0`; base model MiniMaxAI/MiniMax-H3 | none |
| [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) | original Turbo LoRA, converted on your Mac | `43a74557` | `apache-2.0`; base model Comfy-Org/MiniMax-H3 | none |
| [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 768p Turbo; Ref2V Turbo 4-step v1.0 768p LoRA; FL2V Turbo 4-step v1.3 768p LoRA | `e6346777`, `ff0edf44` | `other` (minimax-h3-community-license-agreement) | LICENSE (MiniMax text), NOTICE |
| [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Ref2V Turbo 4-step v0.1 LoRA | `4b53a351` | `other` (minimax-h3-community-license-agreement; links the MiniMax-H3 LICENSE) | none |
| [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) | P-Image-OSS image model | `e6030847` | `other` (minimax-h3-community-license-agreement) | LICENSE (MiniMax text), LICENSE-APACHE, NOTICE |
| [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy) | P-Image-OSS LoRA | `177745a6` | `other` (minimax-h3-community-license-agreement) | LICENSE (MiniMax text), LICENSE-APACHE, NOTICE |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | base of the P-Image-OSS text encoder; downloaded only to convert a community text encoder for pictures | `ebb281ec` | `apache-2.0` | none |
| [DataifyResearch/Minimax-h3_Singularity_V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3) | Singularity V3, a video model you can choose and convert | `6a071b1c` | none | LICENSE (MiniMax text), NOTICE |
| [ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot) | text encoder of clips that you can choose and convert | `e8967f6a` | `apache-2.0` | none |
| [llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic](https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic) | the model that text encoder is made from; linked, not downloaded | – | `apache-2.0` | none |
| [DreamFast/Qwen3-VL-4b-Heretic](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic) | text encoder of pictures that you can choose and convert | `d8af0c92` | `apache-2.0` | none |
| [pipenetwork/MiniMax-H3-MLX-4bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-4bit), [-6bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-6bit), [-8bit](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-8bit), [-bf16](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-bf16), [-f32](https://huggingface.co/pipenetwork/MiniMax-H3-MLX-f32) | upstream MLX DiT stores (asset catalogue, upstream upload scripts) | 4bit `ca27876d`; others not pinned | `other` (minimax-h3-community-license) | LICENSE (MiniMax text) |

The tags are what each publisher declares. Apart from MiniMax-H3 itself and the Qwen3-VL models, every repository above
holds weights derived from MiniMax-H3: we treat these as Model Derivatives (section I.11 of the licence) and use them
under the MiniMax licence as well as their own tag; see [License](#license).

---

# Acknowledgements

This project builds on the work of the following projects and teams:

- **Argus:** autonomously completed most of the code adaptation, experiments, validation, and documentation in this repository: <https://github.com/lbx154/Argus>
- **Argus-AiTeam:** repository maintenance and continued Apple Silicon optimization: <https://github.com/Argus-AiTeam/minimax-h3-mac>
- **MiniMaxAI:** the MiniMax-H3 model, architecture, and official base weights: <https://huggingface.co/MiniMaxAI/MiniMax-H3>
- **PipeNetwork:** the early MiniMax-H3 MLX port and community foundation that provided an important basis for this Mac localization: <https://github.com/PipeNetwork/minimax-h3-mlx>
- **Pruna AI:** P-Image-OSS, the image model the image path runs: <https://huggingface.co/PrunaAI/P-Image-OSS>
- **Comfy-Org:** the Ref2V Turbo v0.1 LoRA, the default for reference-mode video and voice lines: <https://huggingface.co/Comfy-Org/MiniMax-H3>
- **LightX2V:** the 768p Turbo, the Ref2V Turbo 4-step v1.0 768p LoRA, optional for reference-mode video, and the FL2V Turbo 4-step v1.3 768p LoRA, optional for clips from a picture: <https://huggingface.co/lightx2v/Minimax-h3-Turbo>
- **Hugging Face diffusers** (the P-Image-OSS reference pipeline) and **mlx-vlm** (the Qwen3-VL text encoders in MLX).

Powered by MiniMax H3.

---

# License

- **Code:** Apache-2.0, see [LICENSE](../LICENSE). The upstream code is by Argus-AiTeam and its contributors; every file
  this fork added, modified or deleted is listed in [MODIFICATIONS.md](../MODIFICATIONS.md).
- **Model weights:** this repository contains no weights; every link points to the official source. MiniMax-H3 is under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE); we treat its
  "Model Derivatives" as that licence defines them (such as the INT8 DiT, the Turbo and pDMD LoRAs and the W8A8 store
  you build) as under it too, in addition to any licence of their own (the pDMD LoRA, for example, is tagged Apache-2.0). P-Image-OSS by Pruna AI,
  the Ref2V Turbo LoRAs (Comfy-Org v0.1, LightX2V v1.0 768p), and LightX2V's FL2V Turbo LoRA are under the same MiniMax licence; P-Image-OSS's text encoder is also based on
  Qwen3-VL-4B, whose parts are under Apache-2.0. The MiniMax H3 Community License
  grants rights only inside its "Applicable Territory", which excludes the European Union, the United Kingdom, the
  Republic of Korea and the United States of America; it does not license use inside those territories. It includes an
  Acceptable Use Policy. Read it before downloading; the obligations are summarised below.
- **Outputs:** the Acceptable Use Policy requires clearly and prominently disclosing machine-generated content shared
  in public. Every clip and frame in this repository is AI-generated with MiniMax H3, and the pictures are
  AI-generated with P-Image-OSS. `generate.py --ai-label` and `generate_image.py --ai-label` also write an
  "AI-generated (MiniMax H3)" mark into the file's metadata (off by default; the pictures and sound stay the same).
  The WAV beside an MP4 is marked too, except with `--drive-audio`, where it is your own recording.
- See [NOTICE](../NOTICE) for the required notice and attribution.

**Obligations under the MiniMax H3 licence** (a summary; the [full text](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) governs). The licence
grants rights only inside its Applicable Territory: worldwide except the European Union, the United Kingdom, the
Republic of Korea and the United States of America. It does not license use inside those territories. Whoever runs
the weights or shares what they make agrees to:

- **Territory and outputs (§I.3, §V.4):** no use, reproduction, modification, distribution or display of the
  MiniMax H3 Works or their Outputs outside the Applicable Territory.
- **"MiniMax H3" on a commercial product (§IV.2); revenue above US$20 million (§IV.1):** a commercial product or
  service that uses MiniMax H3 or the MiniMax H3 Works (Model Derivatives included) shows "MiniMax H3" prominently
  in its user interface. "You shall obtain a separate, prior written authorization from MiniMax by contacting
  api@minimax.io […] if your commercial products and services generate more than 20 million US dollars (or
  equivalent in other currencies) in yearly revenue."
- **People you give access to (§III.1, §V.2):** before giving anyone access to the Works or to a product or
  service that includes them, bind each recipient or user to enforceable terms at least as protective as §V and
  Exhibit A, and tell them those restrictions apply. "You must provide a copy of this Agreement to all such Third
  Parties who receive the MiniMax H3 Works or use your products or services related thereto."
- **A product or service others generate with (§V.5):** "If you provide or make available to any Third Party a
  product, service, or Hosted Service that permits the generation of Outputs using MiniMax H3 or any Model
  Derivative, you must, before making that product or service available and throughout its operation, implement,
  maintain, test, and periodically review reasonable and proportionate technical and organizational safeguards
  designed to prevent and mitigate access, uses, and Outputs that violate this Section V or Exhibit A". "You must
  not knowingly disable, materially weaken, or permit the circumvention of those safeguards. You must maintain a
  reasonably accessible mechanism for reporting suspected violations." After a good-faith report or actual
  knowledge of a violation, "you must promptly investigate and take reasonable steps within your control to stop
  or mitigate the violation".
- **Files you pass on (§III.2, §III.4):** "You must cause any modified files to carry prominent notices stating
  that you have modified such files", and "All distributions to Third Parties (other than through Hosted Services)
  must be accompanied by a 'NOTICE' text file containing the following notice: 'MiniMax H3 is licensed under the
  MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.'"
- **No improving other models (§V.3):** the Works and their Outputs may not be used to improve any other AI model
  (other than MiniMax H3 or its Model Derivatives).
- **AI-generated label (Acceptable Use Policy item 12):** content shared in any public environment is clearly and
  prominently disclosed as machine-generated.
- **No impersonation (Acceptable Use Policy item 13):** do not impersonate another person without that person's
  consent, authorization or lawful right. Voice references, voice lines and lip sync make this easy to get wrong:
  use only faces and voices you have the right to use.

---

← Prev: [Troubleshooting](troubleshooting.md)
