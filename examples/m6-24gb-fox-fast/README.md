# The fox on the fast path, 24 GB Apple M6

Dates on this page are Taipei time (UTC+8).

AI-generated with MiniMax H3. No people, no speech: the prompt asks for a fox in a forest, and the sound track is
ambience and music only.

[`fox-864x480-fast.mp4`](fox-864x480-fast.mp4): 864x480, 124 frames at 24 fps (5.17 s), stereo AAC, the engine's own
output (not re-encoded), md5 `259629a781a296bb05424e4647cd76e6`, sha256 in `SHA256SUMS`.

- Prompt: [`examples/int8-turbo-768x448/prompt.txt`](../int8-turbo-768x448/prompt.txt) (upstream's fox prompt), seed
  43.
- Command: the preset in [docs/optimizations.md](../../docs/optimizations.md#preset) plus `--dit-cache-mb 6144`,
  `--video-vae-w8a8 fused` and `--w8a8-tile 128/64/4/2`: the full fast settings.
- Time: 91.5 s median on a Mac mini with an Apple M6 and 24 GB (91.38, 91.46, 91.65 s). In the same session the
  stock 4-step command took 441.3 s, so 4.82x. Both arms were interleaved, n=3 each, the engine command timed with
  `/usr/bin/time` (real), and every repeat of an arm gave this same file. Details:
  [same-session control](../../docs/bench-method.md#same-session-control-2026-12-21).
- `--w8a8-fc2-split-k 2` gives the same file (same md5).

[`fox-864x480-stock.mp4`](fox-864x480-stock.mp4): the stock 4-step command (Turbo-v4 LoRA, INT8 DiT) with the same
prompt and seed, from the same session: 441.3 s median (441.29, 441.37, 440.22 s), every repeat the same file. Same
format, md5 `bbe70b798306fb2cee767f3922403b8b`, sha256 in `SHA256SUMS`.

The side-by-side on [Benchmarks and method](../../docs/bench-method.md) ([`docs/img/m6-fox-same-session.webp`](../../docs/img/m6-fox-same-session.webp)) is
these two clips, built with `scripts/make_fox_compare.sh` (see
[Reproducing the figures](../../docs/bench-method.md#reproducing-the-figures)).

The teaser at the top of the README ([`docs/img/m6-fox-fast-teaser.webp`](../../docs/img/m6-fox-fast-teaser.webp))
is this clip scaled to 560 px at 10 fps, without sound.

On a 256 GB Apple M5 Ultra both commands reproduced the corresponding M6 MP4 checksums.
[Full comparison and reproduction steps](../../docs/fox-benchmark.md) (148.88 s stock, 25.10 s fast, medians of three).
