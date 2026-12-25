[Home](../README.md) / [Get started](../README.md#tasks) / Choose a Mac · English · [繁體中文](start.zh-TW.md) · [简体中文](start.zh-CN.md) · [日本語](start.ja.md)

# Choose a Mac

What to check before you install anything: which Macs were measured, memory, disk, software and the model licence.

- **Measured Macs:** an Apple M6 Mac mini with 24 GB and an Apple M5 Ultra with 256 GB (details below and on
  [Benchmarks and method](bench-method.md)). Other chips and Macs with less than 24 GB have not been measured.
- **Memory:** on the 24 GB M6 the fast path peaks at about 10 GB, 6.1 GB without its 6 GB buffer cache
  (`--dit-cache-mb 6144`); the stock 4-step command peaks at 7.9-8.5 GB.
- **Disk:** the fast path downloads about 117 GB (67 GB of it the BF16 text encoder that the 4-bit one is built
  from), then builds two stores locally, which need space of their own ([Install](install.md)). The preset `clean-24gb`, for clips with faces,
  downloads 0.8 GB more. Voice lines, lip-sync and images need further weights ([Voice lines](voice.md), [Images](image.md)).
- **Software:** Python 3.12, MLX 0.32.0 ([why this version](install.md)) and ffmpeg; measured on macOS 27.
- **Model licence:** the weights are under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE). It applies only in
  its Applicable Territory, which excludes the European Union, the United Kingdom, the Republic of Korea and the
  United States of America, and generated media shared in public must be disclosed as AI-generated. Read it before
  downloading; `scripts/accept_license.py` shows its key terms and asks for your acceptance during the install.

**Measured on** an Apple M6 Mac mini with 24 GB (the fast path, the modes and the new jobs) and an Apple M5 Ultra with
256 GB (fast path, voice lines, lip-sync and images). Upstream measured its full-precision and INT8 routes on a 24 GB M4 Pro
MacBook Pro. The fast path has not been measured on M1–M4 chips yet; if you run it, please
[send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml).

## New: voice lines, lip-sync to a recording, and images (opt-in)

Three kinds of job the stock command line cannot express. Every switch is off by default, and a command that uses
none of them runs the same code (the stock clip keeps its md5). Times are the engine's wall clock, warm, median of 3
unless noted; a job runner adds its own process start and checks on top.

![Voice lines, recording-driven clips and images on two Macs](img/perf-jobs.svg)

---

Next: [Install](install.md) → · [Troubleshooting](troubleshooting.md)
