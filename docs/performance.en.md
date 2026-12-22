[Home](../README.md) / [Benchmarks](../README.md#tasks) / Performance (entry page) · English · [繁體中文](performance.zh-TW.md) · [简体中文](performance.zh-CN.md)

# Two-step fast path on an Apple M6 Mac mini, 24 GB

Dates on this page are Taipei time (UTC+8).

**Latest, v0.3.0 with the profiler off (lossy relative to stock):** 85.2 s on a 24 GB M6 (stock 427.8 s) and 18.2 s on a 256 GB M5 Ultra (stock 118.9 s): [every run](fox-benchmark.md).
The video times on the rest of this page are from v0.2.0 and earlier, with the profiler on.

On an Apple M6 Mac mini with 24 GB, the fast path with the full fast settings makes an 864x480, 5-second clip with stereo
audio in **91.5 s instead of 441.3 s (4.82x)** for the fox prompt, against a same-session control (below). Every
switch is a command-line flag and is off by default, so the stock path is unchanged.

The first claim (2026-12-20), with the preset alone, was **113.2 s instead of 443.1 s (3.91x)** for the fox prompt and
**113.0 s instead of 443.9 s (3.93x)** for a speech prompt; most of this page documents that claim and its method.

## Same-session control (2026-12-21)

Moved to [Benchmarks and method](bench-method.md#same-session-control-2026-12-21).

## What the fast path is

Moved to [Optimizations](optimizations.md#what-the-fast-path-is).

## Where the time goes

Moved to [Optimizations](optimizations.md#where-the-time-goes).

## Preset

Moved to [Optimizations](optimizations.md#preset).

## The switches

Moved to [Optimizations](optimizations.md#the-switches).

## Audio quality: why the audio-only step

Moved to [Quality](quality.md#audio-quality-why-the-audio-only-step).

## How quality was judged

Moved to [Quality](quality.md#how-quality-was-judged).

## Method

Moved to [Benchmarks and method](bench-method.md#method).

## Limits

Moved to [Benchmarks and method](bench-method.md#limits).

## Voice lines, recording-driven clips and images

Moved to [Benchmarks and method](bench-method.md#voice-lines-recording-driven-clips-and-images).

### Voice lines

Moved to [Benchmarks and method](bench-method.md#voice-lines).

### Recording-driven clips

Moved to [Benchmarks and method](bench-method.md#recording-driven-clips).

### Images (P-Image-OSS)

Moved to [Benchmarks and method](bench-method.md#images-p-image-oss).

### Limits of these numbers

Moved to [Benchmarks and method](bench-method.md#limits-of-these-numbers).

## Reproducing the figures

Moved to [Benchmarks and method](bench-method.md#reproducing-the-figures).
