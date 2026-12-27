[首页](../README.zh-CN.md) / 整体架构 · [English](architecture.md) · [繁體中文](architecture.zh-TW.md) · 简体中文

# 整体架构

写给第一次打开这个仓库的开发者：哪些项目是一组的、从提示词到 MP4 中间发生了什么、哪个文件做什么。内容依据 v0.4.0 的代码写成。

- [有哪些项目](#有哪些项目)
- [从提示词到视频](#从提示词到视频)
- [模块](#模块)
- [预设与开关](#预设与开关)
- [怎么证明一项改动](#怎么证明一项改动)

## 有哪些项目

```mermaid
flowchart TD
  nodes["<b>ComfyUI 节点</b><br/>comfyui-mac 分支<br/>GPL-3.0"]
  skill["<b>Agent skill</b><br/>h3-colab-skill<br/>mac-mlx 分支<br/>MIT"]
  engine["<b>引擎：本仓库</b><br/>mac-m6 分支<br/>Apache-2.0"]
  weights[("<b>你磁盘上的权重</b><br/>MiniMax H3 Community License")]
  nodes -->|"写一份任务单给"| skill
  skill -->|"启动"| engine
  engine -->|"读取"| weights
```

- **引擎**，也就是本仓库：在 [MLX](https://github.com/ml-explore/mlx) 上运行的 Python 与 Metal 代码，把权重和提示词变成视频、配音或图片。不装另外两个也能用。它是 [Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) 的 fork。
- **[Agent skill](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)：** 安装引擎和权重、挑选设置、执行任务。可以用命令行、用你 Mac 上的网页，或让 AI agent 通过 MCP 调用。用哪个引擎版本写在它的 [`mac/engine.json`](https://github.com/akari-sora/h3-colab-skill/blob/mac-mlx/h3-multimodal-colab/mac/engine.json)；安装时用上游的 commit 加上一串补丁组出那个引擎。
- **[ComfyUI 节点](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/README.zh-CN.md)：** 六个很薄的节点：五个各自写一份任务单给 skill，再把视频、声音或图片交回来；第六个检查安装。skill 和引擎的 commit 都写在 [`pin.json`](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/pin.json)。

引擎出新版时，要等这两个文件改了，另外两个项目才会用到。三个项目都不含权重；权重有[自己的许可证](credits.zh-CN.md#许可证)。

## 从提示词到视频

`scripts/generate.py` 调用 `generate_cli.py`；它读完开关，就交给 `pipeline.py` 里的 `MiniMaxH3Pipeline`。下面是这个 pipeline 跑一次的经过，虚线框的步骤只在你要求时才跑。

```mermaid
flowchart TD
  input["<b>提示词</b>、图片、录音<br/>generate_cli.py"]
  text["<b>文本编码器</b><br/>text_encoder.py"]
  cond["<b>图片和录音转成 latent</b><br/>video_vae.py、audio_vae.py"]
  sound["<b>先做声音</b><br/>pipeline.py、--sound-lora"]
  steps["<b>DiT 的每一步</b><br/>画面和声音一起<br/>dit.py，50 个 block 由 streaming.py 加载"]
  adec["<b>声音解码器</b><br/>audio_vae.py"]
  vdec["<b>画面解码器</b><br/>video_vae.py"]
  file["<b>MP4 和 WAV</b><br/>stream_mux.py 或 media.py，ffmpeg"]
  label["<b>AI 标识</b><br/>ai_label.py、--ai-label"]
  input --> text --> cond --> sound --> steps --> adec --> vdec --> file --> label
  classDef opt stroke-dasharray: 5 5
  class cond,sound,label opt
```

DiT（diffusion transformer）是负责画的模型，有 330 亿个参数，就算每个只用 8 bit 也放不进 24 GB。所以每个 `--profile` 和两个预设走的都是低内存路线：内存里一次只放一个部分，释放之后才加载下一个。

| 阶段 | 内存里有什么 | 快速路径在这里做什么 |
|---|---|---|
| **文本编码器** | 50 层里的一层 | GPU 在算时先读好后面两层（`--text-encoder-fast-stream`） |
| **图片、录音** | 只有画面模型的编码器那一半（0.7 GB），或声音模型 | 预设没有做什么；[更快的编码](optimizations.zh-CN.md#各个开关)要另外开 |
| **开始之前** | 330 亿个参数里有 130 亿个只跟噪声程度有关，换成一张表（`adaln.py`） | 直接从磁盘读这张表（`--adaln-disk-cache`） |
| **先做声音** | 和下一行相同，换成 4 步 LoRA | 只有 `clean-24gb`：旁边放一段很小、之后丢掉的视频，跑四次很短的前向 |
| **每一步** | 50 个 block 里的一个；快速路径再加上下一个 block 的 int8 权重（`--w8a8-prefetch`），以及最多 6 GB 重复使用的缓冲区（`--dit-cache-mb`） | 前向从四次变两次（`--turbo-lora`、`--steps`）；除了权重，激活值也用 int8（`w8a8.py`）；几个运算合成一次 Metal 运算（`lora_fused.py`）；`fast-24gb` 的第一次前向用小画布（`latent_resize.py`） |
| **声音解码器** | 声音模型 | 激活函数改用 Metal 内核（`audio_activation_metal.py`）；响度调到 -16 LUFS（`loudness.py`） |
| **画面解码器** | 画面模型的解码器那一半 | int8（`vae_w8a8.py`）、分块重叠较少、转好的权重存在磁盘（`--video-vae-param-cache`） |
| **写文件** | 没有模型 | 解码下一段画面时，ffmpeg 就收下已完成的那一段（`--stream-mux`） |

- **内存比较大：** `--dit-resident-gb N` 让用过的 block 留在内存，最多 N GB。`--no-low-memory` 让文本编码器和两个解码器也一直加载着；DiT 还是逐个 block 加载，除非再加 `--no-stream-blocks` 而且不用 LoRA。
- **没有 `--stream-mux` 时**，先解码画面，再解码声音，最后由 `media.py` 写文件。
- **一次做好几个：** `generate.py` 每次都从头开始；`scripts/generate_worker.py` 会让一些部分在两个视频之间留在内存（[连续做好几个](clip-worker.md)，英文）。
- **换一个模型：** `--transformer` 和它的 `--w8a8-weights`、`--text-encoder`，以及图片用的 `--p-image`，都可以指到同样格式的其他文件夹；`scripts/convert_community_model.py` 会把别人发布的模型转成这种文件夹（[社区模型](community-models.zh-CN.md)）。
- **图片**（P-Image-OSS）从 `image_pipeline.py` 走同一套 DiT 代码，文本编码器和解码器是它自己的。

## 模块

以下是 `minimax_h3_mlx/` 的全部文件。想读代码，从 `generate_cli.main` 开始，接着是 `MiniMaxH3Pipeline.__call__`，再来是 `dit.py` 和 `streaming.py`。

| 命令行 | |
|---|---|
| `generate_cli.py` | `generate.py` 的所有开关、检查，以及执行 |
| `cli_presets.py` | `--preset`：包含的参数、测过的尺寸、各芯片的参数、缺文件检查 |
| `overhead.py` | 记住 DiT 前后各阶段的开关 |
| `worker.py`、`worker_server.py` | 一个进程做好几个视频；同样的事，走 Unix socket |
| `forward_profile.py` | 各阶段的时间，写成 JSON（`--forward-profile-json`） |

| Pipeline | |
|---|---|
| `pipeline.py` | 各阶段的顺序、先做声音、草稿再精修、两个解码 |
| `packing.py` | 把文字、图片、声音和视频排成一个序列，共用一个时钟 |
| `scheduler.py` | 噪声程度和 Euler 步进，视频和声音分开 |
| `latent_resize.py` | 从第一步的小画布放大到完整画布（`--draft-upsample`） |
| `clip_tail.py` | 从前一个视频的 latent 接下去（`--save-tail`、`--hold-tail`） |

| 模型 | |
|---|---|
| `config.py` | 模型的各种尺寸 |
| `dit.py` | diffusion transformer 本体 |
| `text_encoder.py` | Qwen3-VL-32B 的前 50 层；有图片时加上它的视觉部分 |
| `adaln.py` | 取代 AdaLN 投影的那张表 |
| `turbo_lora.py`、`native_turbo_lora.py` | 逐个 block 读 LoRA：PEFT 文件，以及引擎自己的格式 |
| `lora_fused.py`、`base_fused.py` | 几个运算合成一次 Metal 运算：有 LoRA 的，和没有 LoRA 的 |
| `block_cache.py` | 跳过结果几乎不变的 block（`--block-cache`；有损，预设不用） |

| 权重与量化 | |
|---|---|
| `load.py` | 加载官方发布的权重 |
| `streaming.py` | 逐个 block 加载 DiT，或把 block 留着 |
| `selective_loading.py` | 从 safetensors 文件只读需要的张量 |
| `quantize.py`、`activation_quant.py` | 2 到 8 bit 的权重；用真实激活值校准的 INT8 |
| `w8a8.py` | 在 GPU 的矩阵单元上做 int8 权重乘 int8 激活值 |

| 解码器 | |
|---|---|
| `video_vae.py` | 画面和 latent 互转，分块处理 |
| `vae_w8a8.py` | int8 的画面解码器 |
| `fast_encoder.py` | 用矩阵乘法做的画面编码器（`--video-vae-encode-matmul`） |
| `audio_vae.py`、`audio_activation_metal.py` | 声音和 latent 互转；它的激活函数做成 Metal 内核 |

| 图片（P-Image-OSS） | |
|---|---|
| `image_cli.py` | `generate_image.py` 的命令行 |
| `image_pipeline.py` | 用同一个 DiT 做文生图和图片编辑 |
| `image_text_encoder.py`、`image_vae.py` | 它的 Qwen3-VL-4B 文本编码器和解码器 |

| 声音与视频文件 | |
|---|---|
| `media.py`、`stream_mux.py` | 写 MP4 和 WAV：最后一次写，或边解码边写 |
| `media_input.py`、`media_tools.py` | 用 ffmpeg 读录音和视频；找出 ffmpeg 在哪 |
| `loudness.py` | 整段声音用同一个增益（`--audio-loudness-lufs`） |
| `picture_tone.py`、`join_tone.py` | 让颜色和第一张图一致，或和前一个视频一致 |
| `ai_label.py` | 把文件标为 AI 生成（`--ai-label`） |
| `media_metrics.py` | 比较两个做好的视频；生成时不用 |

| 许可证、下载、检查 | |
|---|---|
| `license_gate.py` | 下载权重或构建权重之前，先问你是否同意模型许可证 |
| `asset_manager.py`、`asset_preflight.py` | 下载并验证权重；检查本地文件的头部 |
| `doctor.py`、`cleanroom_smoke.py` | 检查安装；检查装好的包写得出 MP4 |

| 实验，生成时不用 | |
|---|---|
| `macsol_reference.py`、`macsol_metal.py` | 一种稀疏注意力，后来没有做成开关 |
| `block_local_reshard.py` | block 的另一种文件排法 |

构建权重、测量和检查用的脚本：[scripts/README.md](../scripts/README.md)（英文）。做好的视频和提示词：[examples/README.md](../examples/README.md)（英文）。`reference/` 是 diffusers 的 MiniMax H3 源文件，有些测试拿它来比对；`research/` 是上游项目的旧工作笔记。

## 预设与开关

预设就是一串普通的开关。你自己加的开关优先，`--print-argv` 会打印最后的命令。两个预设都只跑测过的那一种情况：文字生成视频、864x480、5 秒。差别在这里：

| | `--preset fast-24gb` | `--preset clean-24gb` |
|---|---|---|
| 适合 | 快点看到视频 | 有人脸的视频 |
| 两步画面的第一步 | 448x256 | 完整的 864x480，加 `--draft-carry-noise` |
| 2 步 LoRA 的强度 | 1.0 | 0.7 |
| 声音 | 多跑一步不含画面的，`--audio-extra-steps 1` | 先用 4 步 LoRA 做好，`--sound-lora` |
| 一段视频的时间 | 比较快 | 约一倍半 |

两台 Mac 的时间：[狐狸测速](fox-benchmark.md)（英文）。

跟速度有关的开关分两种。

**输出相同：** 开或不开，MP4 和 WAV 都是同一个文件，每个字节都一样。它们只改变计算的方式：

- 读文件与缓存：`--text-encoder-fast-stream`、`--adaln-disk-cache`、`--w8a8-prefetch`、`--dit-cache-mb`、`--dit-resident-gb`、`--video-vae-decoder-only`、`--video-vae-param-cache`
- DiT：`--lora-fused-*`、`--w8a8-fused-*`、`--base-fused-kernels`、`--sdpa-out-concat`、`--adaln-affine-metal`、`--w8a8-tile`、`--w8a8-fc2-split-k`、`--sdpa-serial-heads` 和它的 `-min-rows`
- 解码与写文件：`--audio-fast-activation`、`--stream-mux`、`--video-vae-no-block-eval`、`--video-vae-one-pass-kernels`、`--video-vae-gemm-tile`、`--video-vae-gpu-post`，以及搭配 int8 解码器的 `--video-vae-batch-tiles`

**有损：** 视频会不一样。原版的 4 步命令（Turbo v4 LoRA，在完整画布上跑四次前向）本来就用量化过的权重：INT8 的 DiT、4-bit 文本编码器、bfloat16 画面解码器。两个预设再往下走，所以相对它都是有损的：

- 步数较少，换 LoRA 或降低强度：`--steps`、`--turbo-lora`、`--turbo-lora-scale`、`--audio-extra-steps`、`--sound-lora`
- 第一步用较小的画布，只有 `fast-24gb`：`--draft-resolution`、`--draft-upsample`
- 除了 int8 权重，激活值也用 int8：`--w8a8-weights`、`--video-vae-w8a8`
- 舍入不同：`--fc2-split-k`、`--video-vae-fast-qk-norm`
- 分块不同：`--video-vae-decode-overlap`、`--video-vae-tight-tiles`
- 声音调大或调小：`--audio-loudness-lufs`

预设最后面那几个开关，以及它在 M6 或 M5 Ultra 上多加的，都属于第一种：跑得更快，文件不变。

开关的说明在哪里：`python scripts/generate.py --help` 列出全部；哪些输出不变，看上面的清单。跟速度有关的开关做什么、省多少，在[各个开关](optimizations.zh-CN.md#各个开关)；有损的开关代价是什么，在[质量](quality.zh-CN.md)。

## 怎么证明一项改动

1. **输出相同要看哈希。** 开和不开，MP4 和 WAV 的 md5 都要一样。`tests/` 里的测试用不需权重的小模型比对各个部分。
2. **时间要轮流测。** 同一台 Mac、同一会话，先预热，新旧命令轮流跑，取中位数。倍数只用同一会话的时间算。每次运行的记录在 `docs/data/`，方法在[测速与方法](bench-method.zh-CN.md#方法)。
3. **有损的改动要看过。** 和同一个模型、同一个种子、不走捷径的结果比：锐度、运动和闪烁有上下限，语音有评分，视频要有人看过（[质量如何评判](quality.zh-CN.md#质量如何评判)）。新的尺寸要通过这一关，并在 24 GB 的 Mac 上测过，才会进预设。
4. **每种芯片都要测。** 对 M5 Ultra 有用的，可能让 M6 变慢。要在那种芯片上实际跑过、确定变快，预设才会给它自己的开关（`cli_presets.py` 里的 `CHIP_FLAGS`）。目前有 M6 和 M5 Ultra。

### 运行测试

完成[安装](install.zh-CN.md)后，在同一个环境里：

```bash
pip install pytest
python -m pytest tests
```

不需要权重，在 24 GB 的 M6 上约三分钟。没有装 torch 和 diffusers 时，和 PyTorch 原版比对的测试会跳过。

---

[脚本](../scripts/README.md)（英文）· [优化](optimizations.zh-CN.md) · [质量](quality.zh-CN.md) · [排错](troubleshooting.zh-CN.md)
