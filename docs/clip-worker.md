[Home](../README.md) / [Architecture](architecture.md) / Several clips in a row · English only

<a id="clips-in-a-kept-worker"></a>

# Several clips in a row: keep the model loaded

`scripts/generate_worker.py` runs `scripts/generate.py`'s clips in one process, so what every clip loads again (the
text encoder, the streamed DiT's statics and block provider, both VAEs, the Metal kernels and the Python imports) is
loaded once. Each request is the argument list `generate.py` would get for that clip, parsed by the same parser and run
by the same `generate_cli.main`: same graph, same weights, so every clip writes the files a single run writes. Off
unless the worker is run; a plain `generate.py` run is unchanged.

## Switches

| switch | what it keeps between clips |
|---|---|
| (always) | the streamed DiT (statics, block provider, resident blocks with `--dit-resident-gb`), the audio VAE |
| `--keep-video-vae` | the video VAE decoder of the final decode |
| `--keep-text-encoder` | the 4-bit text encoder's layers (fast stream; about 13 GB) |

A clip's own arguments are its prompt, seed, duration, canvas (`--resolution` / `--width` / `--height` / `--aspect`,
`--draft-resolution`), output, reference audio, profile file, `--dit-cache-mb` and `--ai-label`; any other argument that differs from the first
clip's is refused (the worker would otherwise run it on a pipeline loaded for different settings).

Two ways to talk to it, one JSON object per line each way:

- **stdin / stdout** (one caller, several clips): `{"argv": [...], "log": "clip.log"}` in,
  `{"n": 1, "rc": 0, "seconds": ..., "peak_bytes": ...}` out. End of input ends the process.
- **`--socket PATH`** (a worker that outlives its callers, for a service that starts a new process per job):
  `{"hello": {"identity": "..."}}`, then clip requests, or `{"exit": true}`. Only processes of the worker's own user may
  connect (peer uid checked; the socket file is 0600 in a 0700 folder). It never takes the GPU lock itself: with
  `--lock FILE` a clip runs only while someone (the caller) holds that lock, and if the lock is released in the
  middle of a clip (its caller was killed) the worker ends at once. While no caller is connected it exits after
  `--idle-exit-s`, when someone else holds the lock for `--lock-grace-s`, or when a caller names another
  `--identity` (a new engine version). `--allow-root DIR` (repeatable) limits the paths a request may name;
  `--fast-path-only` runs only text-only clips with a draft canvas. MLX's free buffer cache is returned after each
  clip, so an idle worker holds only what it keeps.

## Speed and output (M5 Ultra 256 GB)

The fast text-to-video path (3 forwards, 480p, 5 s, W8A8 DiT + 2-NFE LoRA), four clips per batch (two prompts, two
seeds), three rounds of a batch of single runs against a batch in one worker, interleaved; the worker with
`--keep-video-vae --keep-text-encoder` and 32 GB of resident DiT blocks:

| | wall clock per clip | peak |
|---|---|---|
| single run (own process), 12 clips | 25.2 s median (24.5-26.6) | 10.0 GB |
| worker, first clip | 24.6 s median (23.8-25.4) | 42.1 GB |
| worker, clips 2-4 (warm, back-to-back) | **21.6 s** median (21.1-21.9) | 47.4 GB |

Every worker clip's mp4 and wav are the same files (md5) as the same clip's single run, across prompts and seeds
(measured before `--stream-mux` and `--video-vae-gpu-post`; the tests cover both, and several canvases in one worker,
on tiny models). Keeping the video VAE alone (no text encoder, no resident blocks) gives 23.4 s
a clip. The saving is per clip after the first, so it helps only a caller with several clips in a row; a single clip
is not faster (its timing stays the single-run headline). Where the time goes in a warm clip: text-encoder load
0.56 -> 0.0 s, its encode 0.72 -> 0.18 s (layers resident), block reads 0.95 -> 0.36 s, video VAE load and its decode
warm-up 0.14 + 0.6 s, audio VAE load 0.07 s, plus the process start and imports.
