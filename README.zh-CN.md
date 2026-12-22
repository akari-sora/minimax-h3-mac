# ComfyUI-MiniMax-H3-Mac

[English](README.md) · [繁體中文](README.zh-TW.md) · 简体中文 · [日本語](README.ja.md)

在 ComfyUI 里用 Apple Silicon Mac 运行 MiniMax-H3。这个节点包提供：文字生成有声视频、首尾帧生成视频、配音、
对录音对口型，以及 P-Image-OSS 生图。全部用 MLX 在 GPU 上运行，引擎不使用 PyTorch。

节点本身很薄：每个节点为 [h3-colab-skill](https://github.com/akari-sora/h3-colab-skill) 的 Mac 执行器
（`h3mac.sh`）写一个任务，再把成品交回为 ComfyUI 的 VIDEO、AUDIO 或 IMAGE。规划全部由 skill 完成：选哪种任务、尺寸、
两步快速路径和每一个引擎开关，所以节点的速度和 skill 的命令行一样。这个节点包通过 skill 锁定[引擎 v0.2.0](https://github.com/akari-sora/minimax-h3-mac/tree/v0.2.0)。
录音因采样取整而略短时，合并音视频也会保留最后一帧。

## 节点

| 节点 | 输入 | 输出 |
|---|---|---|
| **H3 Text to Video (Mac)** | 提示词、秒数（2–15）、分辨率、比例、profile、seed | VIDEO、AUDIO、info |
| **H3 Keyframes to Video (Mac)** | 首帧和／或尾帧（IMAGE）、提示词、秒数、分辨率、比例（auto 跟随首帧）、profile、seed | VIDEO、AUDIO、info |
| **H3 Voice Line (Mac)** | 台词（`S1: ...`、`S2 (whispering): ...`）或完整提示词、语言、说话人描述、最多 3 段参考声音（AUDIO）、秒数（0＝按台词计算）、开头垫词、seed | AUDIO、info |
| **H3 Lip-sync to Audio (Mac)** | 录音（AUDIO，最长 15 秒）、提示词、模式（text，或 ref 加最多 3 张图）、分辨率、比例、profile、seed | VIDEO、info |
| **H3 Image (P-Image-OSS, Mac)** | 提示词、尺寸（1K–2.7K）、比例、最多 8 张图（提示词第一个点名的那张就是要修改的） | IMAGE、info |
| **H3 Mac Check** | （完整检查开关） | 报告：skill 与引擎版本、哪些任务类型可以运行、setup 命令 |

- **预览**：每个生成节点都在图上预览成品，并保存到 `output/h3mac/<类型>-<时间>-<随机数>/out/`，旁边是这个任务的输入文件和
  `manifest.json`。
- **info 输出**：skill 对这个任务的结果（JSON）：seed、耗时、尺寸、警告；视频另有 `path`（`fast` 或
  `standard`）和成品文件。
- **快速路径**：文字生成视频、480P、16:9 或 9:16、5 秒、preview profile 时走两步快速路径，由 skill 自己判断。
  这是有损的：两步设置的成片和 4 步 preview 不同。需要安装的第 4 步。
- **尺寸**：视频是 480P 或 720P。Mac 的画布上限是 768x1344 像素，所以 720P 的 21:9（或这么宽的首帧）在开始前就会被拒绝。
- **配音**：台词一字不改照读。skill 会在前面加一句短的开头垫词再剪掉，第一个字才不会被吞掉；也按台词长度决定秒数。
  秒数请留 0：多给的时间会变成含糊音。
- **对口型**：成品使用你的录音。引擎会对齐可用帧数，结尾可能多出一小段静音。ref 模式要在提示词里点名每张图（`<Picture 1>` 或
  `@圖片1`），没点名的图不会被使用。
- **提示词**：按 skill 的提示词指南写（`skill/references/prompt-guide.md`，也可看
  [GitHub 上锁定的 commit](https://github.com/akari-sora/h3-colab-skill/blob/be12f6c33799fa702e1b2008ad525e6d05a2fef2/h3-multimodal-colab/references/prompt-guide.md)）。
  图片写成 `<Picture 1>` 或 `@圖片1`（同一段提示词只用一种），录音写成 `<Audio 1>`。生图节点修改的是提示词第一个点名的图。

示例工作流（在 `example_workflows/`，ComfyUI 的模板浏览器里也会列在这个节点包下面）：

| 文件 | 做什么 |
|---|---|
| `h3_mac_check.json` | 运行 H3 Mac Check |
| `h3_text_to_video.json` | 走快速路径的文字生成视频：上游的狐狸提示词、seed 43，就是引擎 README 计时的那一段 |
| `h3_keyframes_to_video.json` | 先生成一张图，再生成一段从这张图开始的视频 |
| `h3_voice_line.json` | 两个人的配音 |
| `h3_lip_sync.json` | 先生成一段配音，再生成一段对这段配音对口型的视频 |
| `h3_image.json` | 文字生图，再修改这张图 |

示例的 seed 都是固定的，重新运行工作流不会重新生成。

## 要求

- Apple Silicon Mac，内存 24 GB 以上。引擎和 skill 的数据是在 24 GB 的 M6 和 M5 Ultra 上测得的。
- 引擎和模型约需 185 GB 磁盘空间：视频约 117 GB，配音与对口型用的参考生成另外约 68 GB。
- 带 V3 节点 API（`comfy_api.latest`）的 ComfyUI。测试版本：ComfyUI 0.49.0。

## 安装

如果已安装其他版本的引擎，请在启动 ComfyUI 的环境中为 `H3MAC_HOME` 设置独立的绝对路径。
setup 会替换版本不符的 `$H3MAC_HOME/minimax-h3-mac` 目录（默认为 `~/h3/minimax-h3-mac`）。
请保持 `H3_SKILL_DIR` 未设置，让节点包验证锁定的 skill。

1. 在 ComfyUI 的上一级目录下载[节点分支](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac)。

   ```sh
   git clone --branch comfyui-mac --single-branch --depth 1 https://github.com/akari-sora/minimax-h3-mac.git ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac
   ```

   也可以解压 `ComfyUI-MiniMax-H3-Mac.zip` 或[分支 ZIP](https://github.com/akari-sora/minimax-h3-mac/archive/refs/heads/comfyui-mac.zip)，把解压后的文件夹移到
   `ComfyUI/custom_nodes/` 下并命名为 `ComfyUI-MiniMax-H3-Mac`。打开该文件夹应该就能看到 `__init__.py`。
2. 重启 ComfyUI，打开该文件夹里的 `example_workflows/h3_mac_check.json` 并运行。首次运行会下载约 2 MB
   的 skill，逐个文件比对 `skill-manifest.sha256` 后安装到 `skill/`。也可能下载 uv 和 Python 3.12。
3. 请先阅读[模型许可与使用政策](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)，
   同意后才继续（[义务摘要](#模型许可证)）；setup 会下载权重。
   在终端运行 **H3 Mac Check** 显示的 setup 命令。使用默认位置时，可在 ComfyUI 的上一级目录运行

   ```
   sh ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac/skill/scripts/h3mac.sh setup
   ```

   - 没有 `uv` 的话，它会安装一个锁定版本的（检查 sha256）。
   - 它获取 skill 锁定的那个 commit 的引擎、打上 skill 的补丁，并检查每个引擎文件。
   - 它运行 `uv sync --frozen`，再下载锁定版本的模型。
   - 引擎和模型放在 `~/h3`（用 `H3MAC_HOME` 修改位置）。节点不会自己开始这个下载。
4. skill 的 setup 还不会准备两份文件：两步 LoRA（约 1.4 GB），以及视频模型的 W8A8 权重（由这台 Mac 用 setup 下载好的权重转换）。
   没有它们，preview 仍然跑 4 步，**H3 Image** 的任务会被拒绝。setup 完成后运行一次：

   ```sh
   H="${H3MAC_HOME:-$HOME/h3}"
   "$H/minimax-h3-mac/.venv/bin/hf" download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
     --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir "$H/models/pdmd/2nfe"
   "$H/minimax-h3-mac/.venv/bin/python" "$H/minimax-h3-mac/scripts/convert_int8_w8a8.py" \
     --transformer "$H/models/MiniMax-H3-MLX-Argus-Calibrated-INT8" --out "$H/models/H3-W8A8-hadamard"
   ```

装好后再运行一次 H3 Mac Check：每种任务都应该是 OK。

## 节点如何运行

```
节点输入 ──► output/h3mac/<类型>-<时间>-<随机数>/
               inputs/*.png, *.wav      （IMAGE → PNG、AUDIO → 16-bit WAV）
               manifest.json            （一个任务，skill 的 manifest 格式）
          ──► sh skill/scripts/h3mac.sh run manifest.json --confirmed --profile <preview|quality>
               （规划 → 引擎参数 → MLX 引擎；进度行 → ComfyUI 的进度条）
          ──► out/results.json + out/<id>.mp4 / .wav / .png
          ──► VIDEO（读文件）、AUDIO、IMAGE、info
```

- **内存**：引擎要占用 Mac 大部分的统一内存。ComfyUI 自己卸载模型在 Mac 上省不了多少：只是把模型移到 CPU
  那边，用的还是同一块内存。所以 ComfyUI 加载了大模型时，运行 H3 前先点 ComfyUI 的 **Free model and node cache**
  （或 `POST /free`）。每个节点开始前仍会卸载 ComfyUI 的模型并清空 GPU 缓存；设置 `H3MAC_COMFY_KEEP_MODELS=1` 就不做。
- **中断**：ComfyUI 的中断会停止执行器，执行器再干净地停止引擎。
- **一次一个任务**：skill 持有 GPU 锁（`H3MAC_HOME/run.lock`）。这台 Mac 上有别的 H3 任务在运行时，节点会等它完成，每 1–2 秒检查一次锁。
- **关闭 ComfyUI** 会像中断一样停止正在运行的任务。
- **错误**：skill 拒绝或跳过的任务会变成节点错误，附上 skill 自己的原因。skill 的消息（原因、错误、控制台的进度行）是中文。
- **冷启动**：每次运行节点都是一次 `h3mac.sh run`，所以每个任务都要重新加载权重。skill 一批多个任务时的常驻 worker
  （连续配音、一批图）不会延续到下一次节点运行。

### 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `H3MAC_HOME` | `~/h3` | skill 存放引擎、模型、缓存和 GPU 锁的位置 |
| `H3_SKILL_DIR` | `<节点包>/skill` | 直接使用你已有的 skill 文件夹（不检查锁定版本） |
| `H3MAC_COMFY_KEEP_MODELS` | 不设置 | 设为 `1`：H3 运行时保留 ComfyUI 的模型 |

不同引擎版本请使用不同的 `H3MAC_HOME`。设置后，节点显示的 setup 命令会带入这个变量。

## 速度

每个任务的引擎时间，取自锁定的引擎 commit 的 README。运行节点时还要加上 skill 自己的工作和冷启动加载权重的时间。

| 任务 | Apple M6、24 GB | Apple M5 Ultra |
|---|---|---|
| 文字生成视频，864x480、5.17 秒，快速路径 | 91.5 秒（原本的 4 步命令：441.3 秒） | 25.10 秒（原始设置 148.88 秒） |
| 首尾帧（I2VA／FL2VA），768x448、5.17 秒、4 NFE | 392 秒／415 秒 | — |
| 首尾帧，864x480、5.17 秒、4 NFE，有第 4 步的权重（各 1 次） | 首帧 244 秒／首尾帧 266 秒 | — |
| 配音 5.1 秒（4-bit 参考 DiT，块常驻） | 15.45 秒 | 6.1 秒 |
| 对口型，480x864、5 秒（W8A8 参考 DiT） | 276.8 秒 | 53.7–56.7 秒 |
| 生图 1024x1024 | 27.4 秒 | 6.1 秒 |
| 生图 2048x2048 | 79.8 秒 | 17.4 秒 |

[狐狸视频的数据](https://github.com/akari-sora/minimax-h3-mac/blob/v0.1.0/docs/fox-benchmark.md)取自暖缓存下每种命令各三次的中位数。两步设置会生成不同视频。破折号表示这里没有那台 Mac 的数字。

## 已知问题

使用默认 Ref2VA v0.1 适配器对口型时，主体可能横向漂移。文字生成视频、首尾帧和生图走其他路径。配音只保留声音。

## 锁定版本

`pin.json` 锁定 skill：仓库、一个 commit，以及每个文件的 sha256（`skill-manifest.sha256`）。skill 再锁定
引擎（它的 `mac/engine.json`）和模型版本。要换到较新的 skill commit：

```
python tools/pin_skill.py <完整的 commit sha>
```

它会下载 tarball、改写 `pin.json` 和 `skill-manifest.sha256`、记下 skill 锁定的引擎 commit，并更新 README 里指向
锁定 commit 的链接。之后先运行测试，并对每种任务各实际运行一次，再发布。

## 测试

```
python -m unittest discover -s tests        # 执行器、skill 安装与锁定检查、配音提示词、媒体转换
H3_NET_TESTS=1 python -m unittest discover -s tests   # 另外下载锁定的 skill 并验证
```

测试使用 skill 的替身（`tests/fake_skill`）：命令、文件和进度行都一样，只是没有引擎。`tests/e2e_comfy.py` 在真实的
ComfyUI 里、通过真实的前端用这个替身运行示例工作流：检查每个工作流、带有 skill 原因的错误和中断；如何为它启动
ComfyUI 写在文件开头的说明里。`tools/make_workflows.py` 在真实的前端里重建 `example_workflows/`。

## 许可证

GPL-3.0（见 `LICENSE`）：这个节点包在 ComfyUI 里运行，使用的是 ComfyUI 的 GPL-3.0 节点 API。skill（MIT）、引擎
（Apache-2.0）和模型权重都不在这个节点包里，是在安装或 setup 时按各自的许可证下载的（见 `NOTICE`）。

### 模型许可证

权重适用 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)。以下是摘要，以英文全文为准。
这份许可证只在它的 Applicable Territory（适用地区）内授予权利，也就是全世界除去欧盟、英国、韩国和美国；在这些地区使用不在许可范围内。
运行这些权重或分享产出的人，同意下面几点：

- **地区与产出（第 I.3、V.4 条）：** 不得在适用地区以外使用、复制、修改、分发或展示 MiniMax H3 Works 或它们的产出。
- **商业产品标注“MiniMax H3”（第 IV.2 条）；年营收超过 2,000 万美元（第 IV.1 条）：** 使用 MiniMax H3 或 MiniMax H3 Works（含衍生模型）的商业产品或服务，界面上要显著标注“MiniMax H3”。商业产品和服务的年营收超过 2,000 万美元（或等值的其他货币）时，必须另外事先取得 MiniMax 的书面授权（联系 api@minimax.io）。
- **你让谁使用（第 III.1、V.2 条）：** 把 MiniMax H3 Works 或包含它们的产品、服务给别人用之前，要先用可执行、至少和第 V 条及 Exhibit A 一样严格的条款约束每一位接收者或用户，并告知这些限制适用。凡是收到 MiniMax H3 Works，或使用你的相关产品、服务的第三方，都必须给他们一份这份许可协议。
- **让别人用它生成的产品或服务（第 V.5 条）：** 提供给任何第三方的产品、服务或 Hosted Service，只要能用 MiniMax H3 或任何衍生模型生成产出，在开放之前和整个运营期间，必须实施、维持、测试并定期检查合理且相称的技术与组织防护措施，用来防止和减轻违反第 V 条或 Exhibit A 的访问、使用和产出；不得明知而停用、实质削弱这些措施或容许绕过；必须维持一个合理可及的渠道让人举报疑似违规。收到善意举报或实际得知违规时，必须尽快调查，并在能控制的范围内采取合理步骤制止或减轻。
- **你交给别人的文件（第 III.2、III.4 条）：** 改过的文件必须有显著的声明，说明你改过。分发给第三方时（通过 Hosted Services 的除外），必须附上“NOTICE”文本文件，内容是：“MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.”
- **不得改进其他模型（第 V.3 条）：** 不得用 MiniMax H3 Works 或它们的产出改进其他 AI 模型（MiniMax H3 和它的衍生模型除外）。
- **AI 生成标注（可接受使用政策第 12 条）：** 在任何公开场合分享的内容，必须清楚、显著地标明是机器生成。
- **不得冒充他人（可接受使用政策第 13 条）：** 没有本人同意、授权或合法权利，不得冒充他人。声音参考、配音和对口型只用你有权使用的脸和声音。
