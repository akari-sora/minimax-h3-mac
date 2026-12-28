[Home](../README.md) / [Help](../README.md#tasks) / Troubleshooting · English · [繁體中文](troubleshooting.zh-TW.md) · [简体中文](troubleshooting.zh-CN.md)

# Troubleshooting and FAQ

## FAQ

**Is it faster only because of fewer steps?** Not only. Part of the speed is the opt-in two-step sampling; part is
engineering that keeps the output bit-identical (same md5) or changes it within measured limits. See
[Where the 4.82x comes from](optimizations.md#where-the-482x-comes-from); how the 4.82x divides between them has not been measured
yet. The two-step clips are checked with DNSMOS (speech quality), SyncNet (lip sync), Whisper speech recognition (the
spoken words) and by eye against the stock clip of the same seed, as in the [side-by-side](bench-method.md#same-session-control-2026-12-21).

**Why dense attention, not SolAttn?** SolAttn is what the two ComfyUI ports in the [table of other ports](bench-method.md#other-mac-ports-of-minimax-h3) use. This fork has kept
exact dense attention so far, so that every engineering switch can be checked by md5 against the output without it.
The benchmarks here use dense attention throughout. Experiments with int8 and sparse attention are outside these results.

**Does it run on M1-M4?** MLX runs on any Apple Silicon Mac, so the fast path should work on an M1-M4 Mac with 24 GB
or more, but we have not tested it there (upstream measured its full-precision and INT8 routes on a 24 GB M4 Pro).
If you try it, please [send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml).

**Why does `--print-argv` show `--sdpa-serial-heads 0` on one Mac and not on another?** Both presets add
per-chip flags only on chips where we measured a gain; the times here are from `fast-24gb`.
On the M5 Ultra one attention call over all heads was faster
(22.18 -> 20.26 s, [data](data/m5-ultra-exact-switches.json)); on the 24 GB Apple M6 it was slower (92.73 -> 98.18 s,
[data](data/m6-exact-switches.json)), so one head per call stays. The M5 Ultra also
gets `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels` for the video decoder: they save
about 0.04 s (close to run-to-run noise), 0.33 s and 0.07 s ([data](data/m5-ultra-video-decoder.json)). The M6
gets `--video-vae-one-pass-kernels`, `--video-vae-gemm-tile` and `--video-vae-gpu-post`: about 1% faster
(84.57 -> 83.72 s, n=3, [data](data/m6-video-decoder.json)), same output files. Other chips, M6 Pro and M6 Max included, get the common flags
only. A macOS
virtual machine can report a different chip name than its host, and then it gets the common flags only too. To try
it on yours, add `--sdpa-serial-heads 0` and compare the time; the MP4 and WAV are the same either way. Any flag the preset adds can be
turned off with your own flag (`--no-…` for on/off switches, `--sdpa-serial-heads 1`,
`--sdpa-serial-heads-min-rows 0`, `--video-vae-batch-tiles 1`, `--video-vae-gemm-tile off`), and
`--print-argv` shows the result.
`--no-w8a8-fused-residual` also drops the preset's `--w8a8-fused-swiglu-quant`, which needs the fused residual.

**How is this developed and verified?** With AI coding agents, as upstream was built largely by the Argus agent. The
checks are fixed: each headline multiple comes from one session with stock and fast path interleaved, n=3 each ([times](fox-benchmark.md));
every switch called bit-identical passes an md5 gate (the same mp4 and WAV with and without it); audio and lip sync are
scored with DNSMOS, SyncNet and Whisper; and before each push a separate verifier agent, not the one that wrote the
change, checks the diff and its claims. Single-run figures, such as the per-switch A/B, are labelled as such.

## Common problems

- **A store build or `accept_license.py` stops with exit code 65, "License Agreement not accepted":** nothing was
  built. Run `python scripts/accept_license.py` in a terminal and type `accept`, or pass `--accept-license` (agents,
  only after the user agrees to the printed terms; a service sets `MINIMAX_H3_ACCEPT_LICENSE=1` or
  `H3MAC_ACCEPT_LICENSE=1`). Offline, the flag and the switch still work with the built-in terms; to read the full
  text offline, download it first:
  `hf download MiniMaxAI/MiniMax-H3 LICENSE --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir models/MiniMax-H3`.
- **`hf download` says "Ignoring `--include` since filenames have been explicitly set", then "File not found in
  repository":** several patterns followed one `--include`, and `hf` 1.x read the extra patterns as file names. Use
  one `--include` and one `--exclude`, as on [Install](install.md); `--dry-run` shows what would be downloaded.
- **`w8a8_manifest.json not found; run scripts/convert_int8_w8a8.py first`:** the W8A8 store has not been built yet.
  Run the `convert_int8_w8a8.py` command on [Install](install.md).
- **ffmpeg is not found:** install it with `brew install ffmpeg`, or point the engine at one with
  `--ffmpeg /path/to/ffmpeg` or `MINIMAX_H3_FFMPEG`.
- **The first run is slower:** the first run with a preset builds the AdaLN and VAE caches in `cache/`, 5 to 9 s more on
  the 24 GB M6.
- **Slower than the times here:** close programs that keep the processor busy. The CPU and the GPU share the chip's power
  and memory, so a low priority (`nice`) does not help. On the 24 GB M6 a clip from a picture in which somebody speaks
  ([three steps](quality.md#clips-that-start-from-a-picture), 480x864, 5 s) took 168 and 179 s on a quiet Mac, and 188 and 207 s
  while another program kept eight of the twelve cores busy (two runs each).
- **Memory is tight:** the fast path peaks at about 10 GB on the 24 GB M6; without `--dit-cache-mb 6144` it is
  6.1 GB and about 4 s slower in one run ([First video](first-video.md)).
- **The fast clip differs from the stock clip:** expected. The two-step sampler makes a different clip from the same
  seed ([Optimizations](optimizations.md)).
- **Small black dots or dark strokes on a face:** `--preset fast-24gb` can leave them. Use `--preset clean-24gb`, which also has less
  rumble in the sound; it takes longer and needs one more download ([First video](first-video.md#clips-with-faces)). Where they come
  from: [Quality](quality.md#dots-and-strokes-on-faces).
- **Dense swarms of tiny lights, such as fireflies, turn into a regular pattern of dots:** a known issue. We saw it in 5 s clips from
  text with the official model and with Singularity V3, in two and in four steps, at 480P and at 720P, and more faintly without a
  few-step LoRA (720P and no LoRA: tried with the official model only). It is already in the latent that the transformer hands over:
  MiniMax's own decoder draws the same dots from it. Turning off our quantized activations and fused kernels did not remove it. The
  cause is not found yet. More steps or 720P did not reliably prevent it. Another seed can help: whether it shows depends mostly on
  whether the clip draws such a swarm. Look at such a clip before you use it.
- **A clip made from reference pictures (Ref2VA) reads its own description aloud:** this happens when the description is written in
  Chinese: 23 of 25 clips without lines, at 480p with Ref2V Turbo in 4 steps. Adding that nobody speaks did not help (two clips
  tried, both read it). Write the description in English and only the spoken lines in Chinese, inside `<d>…</d>`. Then 16 of 16
  clips with lines said only their lines (two with one word wrong), and in 50 clips without lines we found no description read
  aloud; three takes of one scene, where somebody waves at the camera, had a short hello. Checked with speech recognition and by
  looking at the spectra, not by ear, so a short word under loud music could be missed.
- **A reference-mode subject drifts sideways:** a known issue of the default v0.1 adapter
  ([References and extend](references.md)).

## Report

- [Report a bug](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml): where it failed, your Mac, the versions, the command with personal paths
  shortened, and what happened.
- [Send your times](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml): chip, memory, the command and every run's time.

---

← Prev: [Community models](community-models.md) · Next: [Credits and licence](credits.md) →
