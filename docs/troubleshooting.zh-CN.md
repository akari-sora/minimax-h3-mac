[首页](../README.zh-CN.md) / [帮助](../README.zh-CN.md#任务) / 排错 · [English](troubleshooting.md) · [繁體中文](troubleshooting.zh-TW.md) · 简体中文

# 排错与常见问题

## 常见问题

**快只是因为步数少吗？** 不只。一部分来自需手动开启的两步采样；一部分来自工程优化，输出逐位一致（md5 相同），或在测过的
阈值内改变。见 [4.82x 从哪里来](optimizations.zh-CN.md#482x-从哪里来)；4.82x 在它们之间怎么分还没测。两步采样的视频用 DNSMOS（语音质量）、
SyncNet（口型同步）、Whisper 语音识别（说出的字）检查，并用肉眼对照同一种子的原版视频，就像[测速与方法](bench-method.zh-CN.md#同一会话的对照2026-12-21)里的并排对比。

**为什么用 dense attention，不用 SolAttn？** [其他 Mac 移植表](bench-method.zh-CN.md#其他-mac-移植)里的两个 ComfyUI 移植用的是 SolAttn。这个 fork 目前为止保留精确的 dense
attention，这样每个工程开关都能用 md5 对照不开它的输出。这里的实测均用 dense attention，未计入 int8 或 sparse attention 的实验结果。

**M1-M4 能跑吗？** MLX 在所有 Apple Silicon Mac 上都能运行，所以快速路径在 24GB 以上的 M1-M4 Mac 上应该可以，但我们还没在
这些机器上测过（上游的满精度和 INT8 路线是在 24GB 的 M4 Pro 上测的）。如果你试了，请[提交你的耗时](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)。

**为什么 `--print-argv` 在一台 Mac 上有 `--sdpa-serial-heads 0`，另一台却没有？** 两个预设都只在测过、确实
变快的芯片上加专属参数；下面的时间是用 `fast-24gb` 测的。M5 Ultra 上所有注意力头一次算完更快（22.18 -> 20.26 s，[数据](data/m5-ultra-exact-switches.json)）；
24GB 的 Apple M6 上反而变慢（92.73 -> 98.18 s，[数据](data/m6-exact-switches.json)），所以保持每个头各算一次。
M5 Ultra 还会加上视频解码器的 `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels`，
分别省约 0.04 s（接近逐次波动）、0.33 s 和 0.07 s（[数据](data/m5-ultra-video-decoder.json)）。
M6 会加上 `--video-vae-one-pass-kernels`、`--video-vae-gemm-tile` 和 `--video-vae-gpu-post`：约快 1%（84.57 -> 83.72 s，n=3，
[数据](data/m6-video-decoder.json)），输出文件相同。其他芯片（包括 M6 Pro 和 M6 Max）只加通用参数；
macOS 虚拟机报告的芯片名称可能和宿主机不同，这时也只加通用参数。想在自己的机器上试，加上
`--sdpa-serial-heads 0` 并比较耗时，两种设置的 MP4 和 WAV 都相同。预设加的任何参数都能用你自己的参数关掉（开关用
`--no-…`，另有 `--sdpa-serial-heads 1`、`--sdpa-serial-heads-min-rows 0`、`--video-vae-batch-tiles 1`、
`--video-vae-gemm-tile off`），`--print-argv` 会显示结果。
`--no-w8a8-fused-residual` 会连同预设的 `--w8a8-fused-swiglu-quant` 一起去掉，因为后者需要融合残差。

**这是怎么开发和验证的？** 用 AI 编程代理开发，就像上游主要由 Argus Agent 完成。检查方法是固定的：主要的加速倍数都来自同一会话的
对照（原版命令与快速路径交替运行，各 3 次；[时间](fox-benchmark.md)，英文）；每个称为逐位一致的开关都要过 md5 关卡（开与不开，mp4 和 WAV 相同）；
音频和口型同步用 DNSMOS、SyncNet 和 Whisper 评分；每次推送前，由另一个没有写这次改动的验证代理（verifier agent）检查差异和
其中的说法。只跑一次的数字（例如逐个开关的 A/B）都会注明。

## 常见问题

- **构建权重或 `accept_license.py` 以退出码 65 停下，提示 "License Agreement not accepted"：** 什么都还没构建。
  在终端执行 `python scripts/accept_license.py` 并输入 `accept`，或加 `--accept-license`（AI 代理要等用户同意打印的条款后才加；服务设
  `MINIMAX_H3_ACCEPT_LICENSE=1` 或 `H3MAC_ACCEPT_LICENSE=1`）。没有网络时这个参数和环境变量照样有效，会打印内置的要点；
  要离线读全文，先下载许可文本：
  `hf download MiniMaxAI/MiniMax-H3 LICENSE --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir models/MiniMax-H3`。
- **`hf download` 先提示 "Ignoring `--include` since filenames have been explicitly set"，再出现 "File not found in
  repository"**：一个 `--include` 后面接了好几个模式，`hf` 1.x 把多出来的模式当成文件名。改用一个 `--include` 加一个
  `--exclude`，像[安装](install.zh-CN.md)里那样；加 `--dry-run` 可以先看会下载哪些文件。
- **`w8a8_manifest.json not found; run scripts/convert_int8_w8a8.py first`**：还没构建 W8A8 权重。运行
  [安装](install.zh-CN.md)里的 `convert_int8_w8a8.py` 那条命令。
- **找不到 ffmpeg**：用 `brew install ffmpeg` 安装，或用 `--ffmpeg /path/to/ffmpeg` 或 `MINIMAX_H3_FFMPEG` 指定。
- **第一次运行比较慢**：用某个预设的第一次运行会在 `cache/` 建立 AdaLN 和 VAE 缓存，在 24GB 的 M6 上多花 5 到 9 秒。
- **比这里写的时间慢**：先关掉一直占用处理器的程序。CPU 和 GPU 共用芯片的电力和内存，把那个程序的优先级调低（`nice`）也没用。
  在 24GB 的 M6 上，同一个从图片开始、有人说话的视频（[三步](quality.zh-CN.md#从一张图开始的视频)、480x864、5 秒），机器空闲时是 168 秒和 179 秒；另一个程序占用十二个核心里的八个时，是 188 秒和 207 秒（各运行两次）。
- **内存紧张**：快速路径在 24GB 的 M6 上峰值约 10 GB；不加 `--dit-cache-mb 6144` 是 6.1 GB，约慢 4 秒
  （一次运行；[第一个视频](first-video.zh-CN.md)）。
- **快速路径的视频和原版不一样**：这是正常的。两步采样器在同一个种子下会生成另一段视频（[优化](optimizations.zh-CN.md)）。
- **脸上有小黑点或黑色笔画**：`--preset fast-24gb` 有时会这样。改用 `--preset clean-24gb`，声音底下的低沉轰鸣也更小；它花的时间更长，
  也要多下载一个 LoRA（[第一个视频](first-video.zh-CN.md#有人脸的视频)）。原因见[质量](quality.zh-CN.md#脸上的黑点和笔画)。
- **很多小亮点挤在一起时（例如萤火虫），变成规则的点状纹路**：已知问题。纯文字的 5 秒视频里看到过：官方模型和 Singularity V3、
  两步和四步、480P 和 720P 都有；不用少步数的 LoRA 时也有，比较淡（720P 和不用 LoRA 只试过官方模型）。
  transformer 交出来的潜在画面（latent）里就有了：同一份交给 MiniMax 自己的解码器，画出来是同样的点。关掉我们的激活值量化和融合核心，纹路还在。
  原因还没找到。多走几步或改做 720P，都不保证避开。
  换一个 seed 可能有用：会不会出现，主要看那段视频有没有画出一大片这种小亮点。做好请先看过再用。
- **用参考图生成的视频（Ref2VA），把描述念了出来**：描述写中文时常常这样：没有台词的 25 段里有 23 段（480p、Ref2V Turbo 4 步）。
  加一句“没有人说话”没有用（试了两段，都念出来）。描述改写英文，只有台词用中文，放在 `<d>…</d>` 里：有台词的 16 段都只说台词（两段各错一个词），
  没有台词的 50 段都没发现念出描述（其中同一个挥手场景的 3 段，有一声短短的招呼）。这是用语音识别和频谱检查的，没有用人耳听过，
  音乐很大声时可能漏掉很短的字。
- **参考模式的主体往一侧漂移**：这是默认 v0.1 适配器的已知问题（[参考素材与续写](references.zh-CN.md)）。

## 反馈

- [报告错误](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml)：在哪一步失败、你的 Mac、版本、缩短个人路径后的命令，以及实际发生的情况。
- [提交你的耗时](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)：芯片、内存、命令和每次运行的时间。

---

← 上一步：[社区模型](community-models.zh-CN.md) · 下一步：[致谢与许可](credits.zh-CN.md) →
