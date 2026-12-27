[Home](../README.md) / [Benchmarks](../README.md#tasks) / Fox benchmark on two Macs · English only

# The fox benchmark on two Macs

Dates on this page are Taipei time (UTC+8).

How long does one local text-to-video request take, including stereo audio? Both Macs used the same
[fox prompt](../examples/int8-turbo-768x448/prompt.txt), seed 43 and 864×480 canvas. A 5 s request produces
124 frames at 24 fps (5.17 s). The fox clip has ambience and music, with no dialogue.

## v0.4.0, both presets, profiler off

| Machine | `fast-24gb` | `clean-24gb` |
|---|---:|---:|
| Apple M6 Mac mini, 24 GB | **84.47 s** | **131.83 s** |
| Apple M5 Ultra, 256 GB | **19.10 s** | **27.71 s** |

Medians of three runs per preset, taken in turn in one session per Mac (M6 2026-12-25, M5 Ultra 2026-12-26) after one
warm-up each. Fresh process per clip; the clock runs from model loading through MP4 mux. No stock run belongs to these
sessions, so there is no multiple. Both presets are lossy relative to stock.

| Machine | Preset | Warm-up | Runs (s) | Peak footprint (GB) |
|---|---|---|---|---|
| M6 ([data](data/m6-clean-preset.json)) | `fast-24gb` | 88.64 s, 9.32 GB | 84.60, 84.34, 84.47 | 9.32, 9.33, 9.32 |
| M6 | `clean-24gb` | 140.50 s, 9.64 GB | 132.18, 130.78, 131.83 | 9.32, 9.28, 9.34 |
| M5 Ultra ([data](data/m5-ultra-clean-preset.json)) | `fast-24gb` | 20.43 s, 9.33 GB | 19.07, 19.10, 19.17 | 9.33, 9.32, 9.34 |
| M5 Ultra | `clean-24gb` | 31.73 s, 9.42 GB | 27.71, 27.65, 27.74 | 9.33, 9.33, 9.33 |

- **Warm-up:** the first clip also builds caches that later clips read.
- **The M5 Ultra was slower that day** than in the v0.3.0 session below; the cause is not known. `fast-24gb` of v0.3.0 and
  v0.4.0, run in turn a few minutes later, took about the same: 18.88 to 20.09 s and 18.84 to 19.93 s.

## v0.3.0, profiler off

| Machine | Stock Turbo-v4, 4 video evaluations | v0.2.0 preset | v0.3.0 preset | Stock / v0.3.0 |
|---|---:|---:|---:|---:|
| Apple M6 Mac mini, 24 GB | 427.84 s | not measured in this session | 85.20 s | **5.0×** |
| Apple M5 Ultra, 256 GB | 118.86 s | 23.63 s | 18.19 s | **6.5×** |

Medians of three runs per command, interleaved in one session per Mac on 2026-12-22, after one warm-up each. Fresh
process per clip; the clock runs from model loading through MP4 mux. The preset is `--preset fast-24gb`, and v0.3.0's
gives the same MP4 and WAV as v0.2.0's, byte for byte. It is lossy relative to stock: it makes **a different clip**
from the stock command.

| Machine | Command | Runs (s) | Peak footprint (GB) |
|---|---|---|---|
| M6 ([data](data/m6-release.json)) | stock | 431.81, 427.84, 427.80 | 8.40, 8.19, 7.98 |
| M6 | v0.3.0 preset | 85.00, 85.20, 85.31 | 9.32, 9.33, 9.33 |
| M5 Ultra ([data](data/m5-ultra-release.json)) | stock | 119.44, 118.81, 118.86 | 8.66, 8.59, 8.49 |
| M5 Ultra | v0.2.0 preset | 23.62, 23.63, 23.66 | 10.08, 10.09, 10.09 |
| M5 Ultra | v0.3.0 preset | 18.19, 18.23, 18.19 | 9.32, 9.35, 9.32 |

- **M6**, macOS 27.3, MLX 0.32.0. The weights do not fit in 24 GB: every timed stock run read 132.5 GB from disk and
  every timed preset run 81.8 GB. Light work of another project, without the GPU, ran on the same Mac from the first timed stock
  run on; the stock warm-up before it took 428.9 s.
- **M5 Ultra**, macOS 27.2.1, MLX 0.32.0. Every weight file was in memory before each run, so this is not a cold start.
  Two commands of another engine ran in the same rotation, and processes the session did not identify held about
  18 GB of memory in most runs. The ratio depends a little on the session: with the times of two earlier sessions that day (stock
  115.03 s in one, an earlier build of the fast path with the same switches 18.04 s in the other) it is 6.4×.
- **Code:** stock and the v0.2.0 preset ran v0.2.0 (`8cc70bc7a1`); the v0.3.0 preset ran engine code identical to
  commit `251a029d94`, which the v0.3.0 tag changes in one line, the version number.

<!-- gen:m5-ultra-session -->
### More on the M5 Ultra session

- **vpipe in the same rotation:** the two commands of another engine were [vpipe](https://github.com/tgo-app-dev/vpipe)'s D, median 29.21 s, and D8, 23.12 s (lossy per vpipe's docs). It uses other weights and another sampler, so its pictures differ. Method, memory and caveats: session S5 of the [vpipe comparison](compare-vpipe.md).
- **Order after the warm-ups:** stock, v0.2.0 preset, v0.3.0 preset, vpipe D, vpipe D8, v0.3.0 preset, vpipe D8, vpipe D, v0.2.0 preset, stock, vpipe D8, v0.2.0 preset, vpipe D, stock, v0.3.0 preset.
- **Caches:** each preset built its own caches on disk in its warm-up (video VAE parameters, AdaLN); the stock command uses none. Python 3.12.16.
- **Source digests:** stock and the v0.2.0 preset, commit `8cc70bc7a1`: `260ce45be198d50455b9ab6040f7a27fc35ff0cdfc7971911a223c2893988e78`; the v0.3.0 preset, engine code identical to commit `251a029d94`: `8aae1e7d39777a5e47d8e75ad28ef70190352ba1b2742949474f426504f4ac0c`. A digest is a SHA-256 over every Python file in `scripts` and `minimax_h3_mlx`; `python scripts/make_compare_vpipe.py --digest COMMIT` computes it from a clone.
- **Check:** a reviewer who did not run the session recomputed it from the raw records: verified with caveats. The caveats are with session S5 of the [vpipe comparison](compare-vpipe.md#speed).
- **Data:** [our three commands](data/m5-ultra-release.json), with their flags, warm-ups and disk reads; [all five commands](data/vpipe-compare-release.json), with the full checksums.

Every run of each of our commands wrote the same files, warm-ups included:

| Command | MP4 SHA-256 | WAV SHA-256 |
|---|---|---|
| stock | `5bce8d5f5d0bf9da…` | `cf516accdf4af704…` |
| v0.2.0 preset | `d18ea0d14f0af0f0…` | `ebb23a3c1f65fa74…` |
| v0.3.0 preset | `d18ea0d14f0af0f0…` | `ebb23a3c1f65fa74…` |
<!-- /gen:m5-ultra-session -->

## v0.2.0, profiler on

The times published with v0.2.0; the M6 row first appeared with v0.1.0. The profiler was on in both commands, so do not
compare them with the tables above.

| Machine | Stock Turbo-v4, 4 video evaluations | Fast pDMD, 2 video evaluations | Stock time / fast time |
|---|---:|---:|---:|
| Apple M6 Mac mini, 24 GB | 441.29 s | 91.46 s | **4.82×** |
| Apple M5 Ultra, 256 GB | 148.88 s | 25.10 s | **5.93×** |

Each row compares medians from a single session on that machine. We interleaved three runs per configuration,
with caches warm and a fresh process for each clip. Both arms used `--forward-profile-json`. The clock is
`/usr/bin/time -l` real time around the engine process, from loading through MP4 mux. Downloads, weight
conversion and warm-ups are excluded. The two sessions used different hardware, OS versions and dates.

The stock command uses the calibrated INT8 DiT with Turbo-v4. The opt-in fast path combines W8A8, a
448×256 draft followed by a full-resolution pass, an extra audio-only pass, a fused int8 video decoder
and Metal kernel optimizations. **The two commands produce different clips.** Their ratio describes the
whole recipe. It does not isolate the kernels or establish equivalent quality.

[Stock MP4](../examples/m6-24gb-fox-fast/fox-864x480-stock.mp4) ·
[Fast MP4](../examples/m6-24gb-fox-fast/fox-864x480-fast.mp4) ·
[SHA-256](../examples/m6-24gb-fox-fast/SHA256SUMS) · AI-generated with MiniMax H3.

### Individual runs in seconds

| Machine | Stock | Fast |
|---|---|---|
| [M6 data](data/m6-fast-path.json) | 441.29, 441.37, 440.22 | 91.38, 91.46, 91.65 |
| [M5 Ultra data and flags](data/m5-ultra-fox.json) | 147.36, 149.84, 148.88 | 25.11, 25.10, 25.06 |

- **M6**, 2026-12-21, macOS 27.3, MLX 0.32.0. Use the `same_session` rows `stock` and `fast_tile`.
  The MP4 and WAV hashes matched across repeats of each command. See the [M6 controls](bench-method.md#same-session-control-2026-12-21).
- **M5 Ultra**, 2026-12-22, macOS 27.2.1, MLX 0.32.0, Python 3.12.16. Public engine
  [`0eebdad`](https://github.com/akari-sora/minimax-h3-mac/tree/0eebdade747f8c5eb6a2576ecf93d210a689494d) with existing local weights.
  One warm-up per arm, then stock, fast, fast, stock, stock, fast. Within each arm all MP4 and WAV SHA-256
  hashes matched across repeats. Each MP4 also matched its corresponding published M6 example byte for byte.
  The M5 Ultra quickstart includes `--w8a8-fc2-split-k 2`, added after the M6 measurements.
  The M6 follow-up found no timing gain beyond run-to-run variation for that flag on video.

## Reproduce the M5 Ultra commands

This section repeats the v0.2.0 session, with the profiler on.

Review the [model licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) first.
Follow the [fast-path quickstart](install.md) through the one-time store builds.
For the stock arm, also download the native Turbo-v4 adapter. From the repository root run

```bash
hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc --exclude "turbo_lora.safetensors" \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

The following optional benchmark runs eight full generations in sequence. It reads both argument lists
from the published data and creates a new output directory each time. The first two runs warm the caches.
For a single fast clip use the quickstart instead.

```bash
python - <<'PYTHON'
import json, subprocess, sys, tempfile
from pathlib import Path

bench = json.loads(Path('docs/data/m5-ultra-fox.json').read_text())
prompt = Path(bench['prompt']).read_text().strip()
out = Path(tempfile.mkdtemp(prefix='fox-', dir='.'))
print(out, flush=True)
for tag in ['warmF', 'warmS', *bench['order']]:
    flags = bench['arms'][tag[-1]]['flags']
    cmd = [sys.executable, 'scripts/generate.py', prompt, *flags, '--output', str(out / (tag + '.mp4'))]
    if tag != 'warmF':
        cmd.extend(['--forward-profile-json', str(out / (tag + '.profile.json'))])
    subprocess.run(['/usr/bin/time', '-l', '-o', str(out / (tag + '.time')), *cmd], check=True)
    print(tag, (out / (tag + '.time')).read_text().splitlines()[0], flush=True)
PYTHON
```

The checksums above belong to engines up to v0.3.0. Later engines end the sound exactly with the picture, so the MP4 and
the WAV are other files while the picture is the same. The picture alone compares across versions. `clean-24gb` is new in
v0.4.0; its value here is for comparing later versions:

```bash
ffmpeg -v error -i clip.mp4 -map 0:v -c copy -f md5 -
# fast-24gb   b1c8f12c88fe3f97a5d6cf7654df2b99
# clean-24gb  65e4ff5dcfcc3d6d68db92ca60627f86
# stock       7a8ba29dbccf3a7fc7d62929ab4ac89d
```

With an engine up to v0.3.0, compare each timed MP4 with the matching checksum above using `shasum -a 256`. Results on other devices
and software versions may differ. [Report a run](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)
with your hardware, flags, cache state and all individual times.
