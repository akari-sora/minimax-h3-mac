[Home](../README.md) / [Benchmarks](../README.md#tasks) / Fox benchmark on two Macs · English only

# The fox benchmark on two Macs

Dates on this page are Taipei time (UTC+8).

How long does one local text-to-video request take, including stereo audio? Both Macs used the same
[fox prompt](../examples/int8-turbo-768x448/prompt.txt), seed 43 and 864×480 canvas. A 5 s request produces
124 frames at 24 fps (5.17 s). The fox clip has ambience and music, with no dialogue.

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

## Individual runs in seconds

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

Review the [model licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) first.
Follow the [fast-path quickstart](install.md) through the one-time store builds.
For the stock arm, also download the native Turbo-v4 adapter. From the repository root run

```bash
hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc \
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

Compare each timed MP4 with the matching checksum above using `shasum -a 256`. Results on other devices
and software versions may differ. [Report a run](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml)
with your hardware, flags, cache state and all individual times.
