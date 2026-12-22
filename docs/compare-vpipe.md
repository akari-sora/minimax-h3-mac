[Home](../README.md) / [Benchmarks](../README.md#tasks) / Same Mac as vpipe · English · [繁體中文](compare-vpipe.zh-TW.md) · [简体中文](compare-vpipe.zh-CN.md)

# MiniMax-H3 for Mac and vpipe on the same Mac

<!-- The blocks between gen markers are written by scripts/make_compare_vpipe.py from docs/data/vpipe-compare.json
and docs/data/vpipe-compare-release.json.
Edit the prose around them, never the numbers inside; the script's --check fails on a number typed into the prose. -->

[vpipe](https://github.com/tgo-app-dev/vpipe) (Apache-2.0) is a native C++ pipeline runner for Apple Silicon that also
runs MiniMax H3. We ran both projects on one Mac with the same prompt and seed and timed them the same way. Every
number on this page was then recomputed from the raw run records by a reviewer who did not run the benchmark. Values that have not passed that check yet are marked *pending*.

The two projects use different few-step recipes, so the same prompt and seed give different clips. The timings
compare two whole recipes on one workload. They are not a quality ranking.

## Summary

<!-- gen:summary -->
- **Scope of the timing and memory numbers:** Apple M5 Ultra, 256 GB; the fox prompt, seed 43, 864×480, 124 frames; 3 timed runs per arm; profiler off; ours runs 2 video evaluations (`--steps 3`; the first on a 448×256 draft canvas) plus 1 audio-only step (`--audio-extra-steps 1`); vpipe's graphs run 2 evaluations at full size. Our fast path is lossy relative to our own stock command; D8, D8L and D8S are lossy modes per vpipe's docs.
- **Headline, session S5, v0.3.0** (every weight file of both sides in the page cache): our fast path took **18.19 s**; our two-step adaptation of vpipe's DWD graph, without int8 GEMM (D), took **29.21 s** and the same graph with its int8 GEMM switch (D8, lossy) **23.12 s**. Ours ÷ vpipe: **0.62** against D, whose three runs spread over 1.16 s, and **0.79** against D8. On an M5, D8 is the closer comparison ([Setup](#setup)). v0.2.0's fast path took 23.63 s in the same session.
- **Session S4, v0.2.0** (every weight file of both sides in the page cache): our fast path took **23.20 s**, D **29.35 s** and D8 **22.59 s**. Ours ÷ vpipe: **0.79** against D, whose three runs spread over 1.63 s, and **1.03** against D8. D8 finished sooner than v0.2.0 in every timed round of S4 and S5, by 0.49–0.67 s (2–3%).
- **vpipe's lossy modes finish sooner than v0.2.0.** With Sol-Attn (D8L) and SageAttention (D8S) added, vpipe took 18.98 s and 18.45 s while v0.2.0's fast path took 23.37 s in the same session (S3): ours ÷ vpipe = **1.23** and **1.27**. Measured against vpipe's own D output, D8L failed our sharpness gate; D8S failed our sharpness and flicker gates; D8 passed all three (one prompt and seed). We have not timed D8L or D8S in one session with v0.3.0 (18.19 s in S5). Times move by a few percent between sessions, so these numbers do not say which of the three finishes first.
- **Peak memory footprint (S5, every timed run):** ours (v0.3.0) 9.32–9.35 GB; vpipe 27.57–27.76 GB on this 256 GB Mac. vpipe grows into spare memory by design, so its peak here is not the least it needs ([Peak memory](#peak-memory)).
- **The same file every run.** All 16 of our runs in S1–S4 wrote the same MP4 (SHA-256 `d18ea0d1…`), the file published as the [24 GB M6 example](../examples/m6-24gb-fox-fast/SHA256SUMS). v0.2.0's and v0.3.0's runs in S5 wrote it too, warm-ups included. vpipe's MP4 files differed from run to run; decoded, its D runs gave 4 distinct results in 6.
- **vpipe covers more ground:** apps and a web UI, smaller Macs, higher resolutions, ControlNet, LoRA loading and training, longer clips, more few-step adapters. See [Where vpipe leads](#where-vpipe-leads).
<!-- /gen:summary -->

![Wall clock by session: MiniMax-H3 for Mac and vpipe](img/compare-vpipe-walltime.svg)

## Setup

<!-- gen:setup -->
- **Mac:** Apple M5 Ultra, 256 GB, macOS 27.2.1. One machine for every run.
- **Ours:** MiniMax-H3 for Mac v0.2.0 (`8cc70bc`), the fast path exactly as `--preset fast-24gb` prints it (pDMD two-step LoRA, W8A8 DiT, a draft pass, one audio-only step, loudness normalisation). Profiler off. That is our arm in S1–S4. S5 times it beside v0.3.0's fast path: the same recipe, with more exact switches in its [preset](optimizations.md#preset). That arm ran engine code identical to commit `251a029` (the same source digest); the v0.3.0 tag has the same engine code, its version number aside, and the same dependency pins.
- **vpipe:** [`2d1b8b16`](https://github.com/tgo-app-dev/vpipe/tree/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1) (Apache-2.0), the `vpipe` command-line target, CMake Release build. Metal kernels are compiled at run time from embedded source because the test Mac has no Metal Toolchain. Graphs: adapted from vpipe's documented pi-H3 text-to-video graph, with the Lakonik pi-H3 1.5 two-step adapters on the pruned int8 DiT ([every change](data/vpipe-graphs/README.md)); only the output path is set on the command line.
- **V and D against the graph vpipe ships:** [that graph](https://github.com/tgo-app-dev/vpipe/blob/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1/docs/pipelines/pi-h3-text-to-video.vpipeline) is 1344×768 with the 4-step pi-H3 1.0 adapter. V and D change its size, prompt and seed to this workload's, and its adapter and `steps` to the two-step pi-H3 1.5 ones that vpipe's guide lists. The shipped graph does not set `i8_gemm`, so V and D do not either. [The guide](https://github.com/tgo-app-dev/vpipe/blob/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1/docs/MINIMAX-H3.md) says that switch is on in every shipped pipeline and that turning it off is slower on an M5. D8 turns it on (lossy per the guide), which makes D8 the closer comparison on an M5.
- **Workload:** the [fox prompt](../examples/int8-turbo-768x448/prompt.txt), seed 43, 864×480, 124 frames at 24 fps with stereo audio (ambience and music; no speech, no people).
- **Method:** 1 warm-up and 3 timed runs per arm, arms interleaved round by round, a fresh process for every run. Wall clock of `/usr/bin/time -l` from launch to exit, including model loading and MP4 mux; every MP4 passed a media check. Tables show the runs and their median.
- **Sessions** (2026-12-22): S1, S2 and S3 left the page cache as they found it; for S4 and S5 both sides' weight files were pre-read and checked to be resident before each run. The rules of each session were frozen before it ran.
- **Checked independently:** every S1–S3 value on this page was recomputed from the raw run records by a reviewer who did not run the benchmark (verdict: verified, with caveats that are on this page). S4: verified with caveats, see **Reading S4** under [Speed](#speed). S5: verified with caveats, see **Reading S5** there.
<!-- /gen:setup -->

## Speed

vpipe's arms are adapted from its documented pi-H3 graph, with its documented speed switches added step by step:

- **V** and **D** are adapted from the pi-H3 text-to-video graph vpipe ships. They take this page's clip size, prompt
  and seed, two steps, and the two-step adapters its MiniMax H3 guide lists: the plain one (V) and the one with a DWD
  pixel head (D). D skips the video VAE and decodes with the pixel head. Like the shipped graph, neither sets `i8_gemm`
  (see [Setup](#setup)).
- **D8** adds vpipe's int8 GEMM in its token tier, which its guide describes for an M5. On an M5, D8 is the closer
  comparison.
- **D8L** adds Sol-Attn on top of D8. **D8S** adds SageAttention (int8 QK and P·V) on top of D8L. D8S has the denoising
  switches of the M5 recipe in the UltraFrame section of [vpipe's guide](https://github.com/tgo-app-dev/vpipe/blob/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1/docs/MINIMAX-H3.md);
  the guide's pi-H3 section names only the int8 GEMM.
- **What D8S leaves out:** that recipe also turns int8 GEMM on in the decoding stage. [The stage's source](https://github.com/tgo-app-dev/vpipe/blob/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1/stages/vae-decode-stage.cc)
  keeps it off by default for a quality reason, and so did we; with the pixel head, decoding takes under a second here
  (see [Where the time goes](#where-the-time-goes)). We also left out MotionCache, which the guide says has little to
  skip in a short schedule, the Neural Engine, which it does not normally advise on an M5, and modes that need other
  weights.

Our arm is the fast path. S5 times the current release's, with the release before it in the same rotation; S1 to S4 time
the release before it. Ratios divide our wall clock by vpipe's within one session, so a
ratio below one means our run finished sooner.

<!-- gen:speed -->
**Headline: session S5** (both sides' weight files pre-read into the page cache, residency checked before each run)

| Arm | Runs (s) | Median | v0.3.0 ÷ this |
|---|---:|---:|---:|
| Ours, v0.3.0 fast path | 18.19, 18.23, 18.19 | 18.19 s | — |
| Ours, v0.2.0 fast path | 23.62, 23.63, 23.66 | 23.63 s | 0.77 |
| vpipe D: adapted shipped graph, DWD pixel head | 29.21, 30.35, 29.19 | 29.21 s | 0.62 |
| vpipe D8: D + int8 GEMM ‡ | 23.12, 23.12, 23.07 | 23.12 s | 0.79 |

**Earlier sessions** (compare within a session only)

| Session | Arm | Runs (s) | Median | Ours ÷ this |
|---|---|---:|---:|---:|
| S4 | Ours, v0.2.0 fast path | 23.22, 23.20, 23.20 | 23.20 s | — |
| S4 | vpipe D: adapted shipped graph, DWD pixel head | 29.35, 28.72, 30.35 | 29.35 s | 0.79 |
| S4 | vpipe D8: D + int8 GEMM ‡ | 22.55, 22.62, 22.59 | 22.59 s | 1.03 |
| S1 | Ours, v0.2.0 fast path | 23.55, 23.52, 23.81 | 23.55 s | — |
| S1 | vpipe V: adapted shipped graph, VAE decode | 44.03, 44.14, 47.43 | 44.14 s | 0.53 |
| S1 | vpipe D: adapted shipped graph, DWD pixel head | 31.05, 29.65, 29.63 | 29.65 s | 0.79 |
| S2 | Ours, v0.2.0 fast path | 23.32, 23.49, 23.33 | 23.33 s | — |
| S2 | vpipe D8: D + int8 GEMM ‡ | 24.86, 25.01, 24.89 | 24.89 s | 0.94 |
| S2 | vpipe D8S: D8L + SageAttention ‡ | 18.41, 18.37, 18.43 | 18.41 s | 1.27 |
| S3 | Ours, v0.2.0 fast path | 23.23, 23.37, 23.47 | 23.37 s | — |
| S3 | vpipe D: adapted shipped graph, DWD pixel head | 31.19, 31.50, 31.35 | 31.35 s | 0.75 |
| S3 | vpipe D8L: D8 + Sol-Attn ‡ | 18.96, 19.06, 18.98 | 18.98 s | 1.23 |
| S3 | vpipe D8S: D8L + SageAttention ‡ | 18.36, 18.45, 18.52 | 18.45 s | 1.27 |

- **Reading S5:** every weight file of both sides was in the page cache before each run, so it is not a cold start. D's three runs spread over 1.16 s (4% of its median), and round by round ours ÷ D is 0.60–0.62. Our stock command took 118.86 s in the same session, so our own stock ÷ fast is 6.53 ([every run](fox-benchmark.md)).
- **S5's times depend on the session.** vpipe's own log puts the memory held by other processes at 17.6–18.6 GB in its S5 runs (8.3 GB in D's third run) and at none in S4; our records do not say which processes. D8 took 23.12 s in S5 and 22.59 s in S4, v0.2.0's fast path 23.63 s and 23.20 s, and our stock command 118.86 s in S5 and 115.03 s in another session that day. The medians of two earlier sessions, one of them with an earlier build of the fast path, would make stock ÷ fast 6.38 instead of 6.53; no session measured that ratio. We do not know the cause: compare within a session.
- **S4:** both sides' weight files pre-read into the page cache, residency checked before each run
- **S1:** vpipe D read about 0 GB from disk per run
- **S2:** every vpipe run read 58.44 GB from disk
- **S3:** every vpipe run read 58.44 GB from disk
- **Within S1:** vpipe V's third run read 5.04 GB from disk and was its slowest, and D's first timed run was slower than its other two for reasons we have not established; neither run is a median. Our own first two timed runs read 3.80 and 4.41 GB from disk and the third almost none (from our runner's process counter, the only record of these reads); the third was our slowest, so we see no clear effect of those reads.
- **Reading S4:** it is the best case for both sides, every weight file in the page cache. D's three runs spread over 1.63 s, so the ratios against D are less certain than against D8. D8 finished sooner than v0.2.0 in every timed round of S4 and S5, by 0.49–0.67 s (2–3%). S4 also started from different memory conditions (about 3.6 GB wired and 184 GB of file cache at launch), so it is not the state of S1, S2 or S3. In one D8 run our harness stopped a leftover process after the timed window had ended. The likely cause, reproduced away from the GPU, is a process-list call from our own measurement sampler that was still running at exit; it was not observed on that run itself, and that run's timings match the other two D8 runs.

‡ vpipe's documentation lists this switch as an opt-in lossy accelerated mode.
<!-- /gen:speed -->

The page cache was not the same in every session, and vpipe's times move with it more than ours do: see
[Fair-comparison notes](#fair-comparison-notes). That is why each session is its own comparison, and why sessions
S4 and S5 put both sides' weight files in the cache before timing.

## Peak memory

<!-- gen:memory -->
Peak memory footprint from `/usr/bin/time -l` (it counts Metal buffers), of the generating process only. Maximum resident set size is a different measure and is not compared here.

| Session | Arm | Runs (GB) | Median (GB) |
|---|---|---:|---:|
| S5 | Ours, v0.3.0 fast path | 9.32, 9.35, 9.32 | 9.32 |
| S5 | Ours, v0.2.0 fast path | 10.08, 10.09, 10.09 | 10.09 |
| S5 | vpipe D: adapted shipped graph, DWD pixel head | 27.57, 27.60, 27.60 | 27.60 |
| S5 | vpipe D8: D + int8 GEMM ‡ | 27.67, 27.76, 27.73 | 27.73 |
| S4 | Ours, v0.2.0 fast path | 10.09, 10.09, 10.09 | 10.09 |
| S4 | vpipe D: adapted shipped graph, DWD pixel head | 27.66, 27.57, 27.57 | 27.57 |
| S4 | vpipe D8: D + int8 GEMM ‡ | 27.72, 27.75, 27.73 | 27.73 |
| S1 | Ours, v0.2.0 fast path | 10.09, 10.09, 10.09 | 10.09 |
| S1 | vpipe V: adapted shipped graph, VAE decode | 25.43, 25.43, 25.44 | 25.43 |
| S1 | vpipe D: adapted shipped graph, DWD pixel head | 27.58, 27.64, 27.57 | 27.58 |
| S2 | Ours, v0.2.0 fast path | 10.09, 10.09, 10.09 | 10.09 |
| S2 | vpipe D8: D + int8 GEMM ‡ | 27.74, 27.75, 27.75 | 27.75 |
| S2 | vpipe D8S: D8L + SageAttention ‡ | 28.09, 28.07, 28.06 | 28.07 |
| S3 | Ours, v0.2.0 fast path | 9.87, 10.09, 10.09 | 10.09 |
| S3 | vpipe D: adapted shipped graph, DWD pixel head | 27.57, 27.57, 27.60 | 27.57 |
| S3 | vpipe D8L: D8 + Sol-Attn ‡ | 27.74, 27.76, 27.77 | 27.76 |
| S3 | vpipe D8S: D8L + SageAttention ‡ | 28.11, 28.10, 28.11 | 28.11 |
<!-- /gen:memory -->

![Peak memory by session: MiniMax-H3 for Mac and vpipe](img/compare-vpipe-memory.svg)

vpipe keeps as much of the model resident as free memory allows, by design. On a large Mac its peak shows what it
chose to keep, not the least memory it needs: vpipe documents runs on Macs with less memory than any we have tested.

## Where the time goes

<!-- gen:stages -->
Median of 3 per arm, from each pipeline's own log, so each side's boundaries are its own. **Before denoising:** launch to the first denoising step (ours) or the first forward pass (vpipe). **Denoising:** our draft, audio-only and refine steps; vpipe's two forward passes. **After denoising:** ours runs VAE decode, loudness normalisation and MP4 mux, which our log does not split; vpipe's log has no matching mark (—), and its decode times follow the table.

| Session | Arm | Before denoising (s) | Denoising (s) | After denoising, to the written MP4 (s) |
|---|---|---:|---:|---:|
| S4 | Ours, v0.2.0 fast path | 1.4 | 14.0 | 7.8 |
| S4 | vpipe D: adapted shipped graph, DWD pixel head | 2.6 | 24.6 | — |
| S4 | vpipe D8: D + int8 GEMM ‡ | 2.7 | 17.9 | — |
| S1 | Ours, v0.2.0 fast path | 1.4 | 14.0 | 8.1 |
| S1 | vpipe V: adapted shipped graph, VAE decode | 3.0 | 24.2 | — |
| S1 | vpipe D: adapted shipped graph, DWD pixel head | 3.4 | 24.2 | — |
| S2 | Ours, v0.2.0 fast path | 1.4 | 13.9 | 7.9 |
| S2 | vpipe D8: D + int8 GEMM ‡ | 4.9 | 17.9 | — |
| S2 | vpipe D8S: D8L + SageAttention ‡ | 4.9 | 11.5 | — |
| S3 | Ours, v0.2.0 fast path | 1.4 | 13.9 | 8.0 |
| S3 | vpipe D: adapted shipped graph, DWD pixel head | 4.9 | 24.3 | — |
| S3 | vpipe D8L: D8 + Sol-Attn ‡ | 4.9 | 12.0 | — |
| S3 | vpipe D8S: D8L + SageAttention ‡ | 4.9 | 11.5 | — |

- **vpipe's decoding:** VAE 16.2–16.7 s (V); DWD pixel head 0.9 s (D). D8S uses the same pixel head and leaves int8 GEMM off in that stage, though vpipe's M5 recipe turns it on: the most it could save there is that decode time.
- **Compare within a session.** vpipe D spent 3.4 s before denoising in S1, 4.9 s in S3 and 2.6 s in S4; its text-encoder stage took 1.27 s in S1, 3.36 s in S3 (where every vpipe run read 58.44 GB from disk) and 1.07 s in S4. The sessions started from different page-cache and memory states.
- **S5 has no rows here:** its data file holds whole runs only. Our rows above are v0.2.0's.
<!-- /gen:stages -->

![Stage split: MiniMax-H3 for Mac and vpipe](img/compare-vpipe-stages.svg)

## Same output every run

<!-- gen:determinism -->
- **Ours:** all 16 warm-up and timed runs in S1–S4 wrote the same MP4, SHA-256 `d18ea0d14f0af0f099f8c979c399f5d11220a3908fe7091e47452096dd196af2`. That is byte for byte the [published 24 GB M6 example](../examples/m6-24gb-fox-fast/SHA256SUMS), made on a different Mac. v0.2.0's and v0.3.0's runs in S5 wrote it too, warm-ups included.
- **vpipe:** with identical settings, every MP4 file of its D, D8, D8L and D8S runs differed from the others, some only in the container. Decoded (video and audio), its timed runs gave D 4 distinct in 6 runs (S1 and S3), D8 3 distinct in 3 runs (S2), D8L 2 distinct in 3 runs (S3), D8S 2 distinct in 6 runs (S2 and S3). So its output lands on a few distinct results rather than one.
<!-- /gen:determinism -->

## Quality screen

This is an engineering screen on one prompt and one seed, run on the CPU from the MP4 files. It is not a quality
verdict. The gates are our own regression gates, built to catch a speed switch that changes the picture of the same
model. So they are applied where that question makes sense: each vpipe speed mode against vpipe's own D output
(the first timed run of S1: same model, same adapter, switches off). Ratios between our clip and vpipe's would mix composition, sampler and
encoder settings, and say nothing about which clip is better.

<!-- gen:quality -->
| vpipe arm, against vpipe D | Adds | Runs screened | Sharpness, gate ≥ 0.8 | Motion (optical flow), gate 0.5–2 | Flicker, gate ≤ 1.5 |
|---|---|---|---:|---:|---:|
| D8 | int8 GEMM | S2, 3 timed runs | 0.993–0.998: passes | 0.99: passes | 0.956–0.963: passes |
| D8L | int8 GEMM, Sol-Attn | S3, 3 timed runs | 0.712–0.715: **fails** | 1.66–1.67: passes | 1.348–1.388: passes |
| D8S | int8 GEMM, Sol-Attn, SageAttention | S2 and S3, 3 timed runs each | 0.721–0.730: **fails** | 1.64–1.65: passes | 1.569–1.580: **fails** |

Audio: our path normalises loudness (peak −9.2 dBFS on this clip); vpipe's graph does not (peaks −0.9 to −0.6 dBFS). Sample peaks of the louder channel, S1 timed runs. The levels differ by design.
<!-- /gen:quality -->

Sol-Attn also changed the camera path and framing of vpipe's clip, so part of the change in sharpness and motion is
a different shot, not only noise. With one seed the screen cannot separate the two.

![Frames from each run: ours, vpipe D, D8 and D8S](img/compare-vpipe-frames.webp)

<sub>AI-generated with MiniMax H3. Fox only; no people, no speech. Each row is one run of the same prompt and seed.
Different recipes make different clips: our fast path frames the animal closer and brighter, and on this prompt its
animal looks more wolf-like than vpipe's (an observation on one prompt, not a verified measurement).</sub>

## Where vpipe leads

vpipe covers far more ground than this project. From its documentation and source at the commit we tested:

- **Apps and interfaces:** a signed macOS app with a launcher and a web UI, a phone UI over the local network, and
  per-step previews while a clip renders. We offer a command line, ComfyUI nodes and an agent skill.
- **Smaller Macs:** vpipe documents runs on a Mac with less memory than any we have tested, and [its
  README](https://github.com/tgo-app-dev/vpipe/blob/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1/README.md) gives MiniMax H3 timings for a base M5 and an M5 Pro, which we have not measured.
- **Higher resolutions:** refinement and upscaling well beyond our largest canvas.
- **Decoding:** vpipe's DWD pixel head decodes the frames in a fraction of the time our whole after-denoising
  stage (VAE decode, loudness, mux) takes; see the stage table.
- **Control and customisation:** ControlNet (edges, depth, pose and more), several LoRA slots that load common
  community formats, and LoRA training for H3.
- **Longer and multi-machine work:** chained long clips, splitting work across two Macs, Apple Neural Engine paths.
- **More recipes:** many few-step adapters (Turbo, HyperFlow, Pika Flex, pi-H3, TaoMate and others), all with its
  speed switches, at any size and for first-frame and first-and-last-frame inputs. Our fast preset covers one size of
  text to video.
- **Packaging and docs:** a native runtime without Python and a much longer MiniMax H3 guide.

Where this page shows us ahead: wall clock against the adapted pi-H3 graphs without int8 GEMM (V and D), a smaller peak memory
footprint on this job and this Mac, and bit-identical output. Against D8, which passed all three gates of the quality
screen, our current release finished sooner in S5, but D8 finished sooner than the release before it in every timed
round of S4 and S5 (see the notes under Speed). vpipe's Sol-Attn and Sage modes finished sooner than the release before
in S2 and S3, and each failed at least one gate; we have not timed them beside our current release.

## Fair-comparison notes

<!-- gen:fairness -->
- **Disk reads.** In S1 vpipe D read about 0 GB from disk per run. In S2 and S3 every vpipe run read 58.44 GB, and D's text-encoder stage took 3.36 s instead of 1.27 s; our runs read 0 GB in S3. vpipe reads weight tensors of 1 MiB or more with uncached reads (`F_NOCACHE`; smaller ones are mapped): these come from the page cache when the bytes are already there but do not put them there, so once its files leave the cache, every launch re-reads the same bytes. In S1, vpipe D's weights were most likely in the page cache because we had just hashed and downloaded them. That is an inference from timing (there is no residency record for S1), and not every file was cached: V's third run read 5.04 GB. We have not identified what evicted the files, and at least 4.37 GB of each later vpipe run's read is read twice for a reason we have not found. From S4 on, the page cache is controlled for both sides.
- **Run-time kernel compile.** Measured in separate diagnostic runs after S1, with the system's Metal compile cache warm as it was for the timed runs, compiling vpipe's kernels from source cost about 0.01 s per process (the source compile only, not pipeline-state creation); the first process after the build paid about 5.7 s. We could not make an ahead-of-time build on the test Mac, so we have not compared the two builds' kernel speed.
<!-- /gen:fairness -->

- **Different recipes.** The samplers, adapters, quantisation and decoders differ, and our path normalises
  loudness while vpipe's graph does not. The clips are different outputs, not the same output made faster.
- **vpipe at the shipped graph's settings, then with its switches.** V and D are adapted from the pi-H3 graph it ships and
  changed only as listed under [Setup](#setup). Like that graph they leave `i8_gemm` unset, although the settings table
  in vpipe's guide lists it as on. D8, D8L and D8S add its documented speed switches. We did not tune vpipe beyond its
  documentation, and we did not tune ours for this test.
- **One machine, one prompt, one seed, three timed runs per arm.** No held-out workloads, no other chips.
- **Our first published figure on this Mac** (on the [fox benchmark page](fox-benchmark.md)) was a separate session on an
  earlier commit with the profiler on; every run on this page had the profiler off.
- **Builds.** Ours is the released code; the current release's arm in S5 ran engine code identical to the commit before
  its tag, and the tag changes only the version number in the engine. vpipe's is a source build of its command-line target at the tested
  commit; the test Mac has no Metal Toolchain, so that build compiles its Metal kernels at run time. vpipe's released
  app binaries may be built differently.

## How to reproduce

<!-- gen:reproduce -->
Our side, from this repository at v0.3.0 with the weights from [Install](install.md). All 16 of our runs in S1–S4 wrote an MP4 with SHA-256 `d18ea0d14f0af0f099f8c979c399f5d11220a3908fe7091e47452096dd196af2`, the same file as the published 24 GB M6 example. v0.2.0's and v0.3.0's runs in S5 wrote it too, warm-ups included. Another ffmpeg or MLX build can write different bytes:

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
shasum -a 256 out/fox-fast.mp4
```

vpipe, at [`2d1b8b16`](https://github.com/tgo-app-dev/vpipe/tree/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1), built as its README describes. The graphs we ran are in [docs/data/vpipe-graphs](data/vpipe-graphs/), adapted from the graph vpipe ships ([every change](data/vpipe-graphs/README.md)):

- `V.plan.json` (V): SHA-256 `c0b5bb2dfb2f5049634ccdda5237ee7e53b1eff082123d9e2830563806370eb3`
- `D.plan.json` (D): SHA-256 `b5bcb9680976a9d75ba6063b9a19465a6136fb849f5a1626e3e38d29244705dd`
- `D8.plan.json` (D8): SHA-256 `26ad05504c28e8f63fee245a0af8eec572ac41d22a2d2c50bf469e152311ea5b`
- `D8L.plan.json` (D8L): SHA-256 `95376bb29189c993c36706b864c98bccf53a3d21d2acb1d8dc8874843652eb2e`
- `D8S.plan.json` (D8S): SHA-256 `f091bc620358249c244fd9e44848e96b0b3077ed8c46aba1cf0fe6852b062013`

```bash
vpipe --launch D.plan.json --stage-cfg save-video::output_url=out.mp4
```
<!-- /gen:reproduce -->

vpipe needs the FL2VA text encoder and VAEs from `MiniMaxAI/MiniMax-H3` registered under the key
`MiniMaxAI/MiniMax-H3-FL2VA`, plus its own downloads of the pruned int8 DiT and the pi-H3 adapters (its
`model-fetch` stage verifies their checksums). Its video graph also reads `transformer/config.json` under that
registered folder; we added that one small file from the same model repository and no weights. Run each graph in a
fresh process, one warm-up first, and time the process with `/usr/bin/time -l`.

## Data and checks

- [docs/data/vpipe-compare.json](data/vpipe-compare.json): every number on this page and in the charts but S5's, each with
  its source, the verification that recomputed it, and its status. Pending values are empty.
- [docs/data/vpipe-compare-release.json](data/vpipe-compare-release.json): every timed run and peak footprint of S5, the
  code each of our arms ran, and the checksums of its output. The script computes S5's medians and ratios from it.
- `python scripts/make_compare_vpipe.py` refreshes the blocks, the README lines and the charts from these files;
  `--check` fails if any of them is stale or a number appears in the prose; `--release` also fails while any shown
  value is pending.
- [docs/data/vpipe-graphs](data/vpipe-graphs/): the graphs we ran, adapted from one that vpipe ships (Apache-2.0), with
  [every change](data/vpipe-graphs/README.md); vpipe's attribution is in our [NOTICE](../NOTICE).
- Our other benchmarks and their method: [Benchmarks and method](bench-method.md).
