#!/usr/bin/env python3
"""Draw the fast-path performance charts from docs/data/m6-fast-path.json.

    python scripts/make_perf_figures.py                 # write docs/img/perf-*.svg
    python scripts/make_perf_figures.py --check         # exit 1 if a chart is out of date
    python scripts/make_perf_figures.py --preview DIR   # also render PNG previews (macOS QuickLook)
    python scripts/make_perf_figures.py --fill          # also replace {{...}} placeholders in the docs

Standard library only; output is deterministic. A configuration whose status is not "final" is drawn
with "provisional, run k of 3" on the chart itself.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data" / "m6-fast-path.json"
NEW_JOBS = ROOT / "docs" / "data" / "new-job-types.json"
IMG = ROOT / "docs" / "img"
DOCS = [  # pages --fill scans for {{...}} placeholders: the READMEs, the performance entry pages and the task pages
    "README.md",
    "README.zh-TW.md",
    "README.zh-CN.md",
    "docs/performance.en.md",
    "docs/performance.zh-TW.md",
    "docs/performance.zh-CN.md",
] + [f"docs/{page}{suffix}.md" for page in ("bench-method", "optimizations", "quality") for suffix in ("", ".zh-TW", ".zh-CN")]

# Reference palette, light card on every theme: text inks, hairlines, categorical slots in fixed order.
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
NEUTRAL = "#a3a3a3"
FONT = '-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif'
W = 900


# ---------------------------------------------------------------- data


def load() -> dict:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    data["by_id"] = {c["id"]: c for c in data["configs"]}
    data["new_jobs"] = json.loads(NEW_JOBS.read_text(encoding="utf-8"))
    return data


def med(xs: list) -> float:
    return statistics.median(xs)


def provisional(c: dict, prompt: str = "fox") -> str:
    if c["status"] == "final":
        return ""
    return f"provisional: run {len(c['runs_s'][prompt])} of 3"


def r1(x: float) -> str:
    """One decimal, halves rounded up (445.65 -> 445.7, not the binary-float 445.6)."""
    return f"{x + 1e-9:,.1f}"


def fmt_s(x: float) -> str:
    return f"{r1(x)} s"


# ---------------------------------------------------------------- SVG helpers


def text_w(s: str, size: float) -> float:
    """Rough rendered width of s in the system sans at size px (for fit checks only)."""
    w = 0.0
    for ch in s:
        if ch in "il.,:;|!'·":
            w += 0.28
        elif ch in "fjtr()[] -":
            w += 0.36
        elif ch.isdigit():
            w += 0.58
        elif ch.isupper() or ch in "mw→×":
            w += 0.72
        elif ord(ch) > 0x2E80:
            w += 1.0
        else:
            w += 0.54
    return w * size


class Svg:
    def __init__(self, title: str, desc: str, height: int):
        self.h = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" '
            f'role="img" aria-labelledby="t d">',
            f"<title id=\"t\">{escape(title)}</title>",
            f"<desc id=\"d\">{escape(desc)}</desc>",
            f"<style>text{{font-family:{FONT};fill:{INK}}}.s{{fill:{INK_2};font-size:12px}}.l{{font-size:13px}}"
            f".v{{font-size:12px}}.h{{font-size:13px;font-weight:600}}.in{{font-size:12px;fill:#ffffff}}"
            f".t{{font-size:18px;font-weight:600}}.g{{font-size:12px;font-weight:600;fill:{INK_2}}}</style>",
            f'<rect width="{W}" height="{height}" rx="10" fill="{SURFACE}"/>',
        ]

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, cls="l", anchor=None) -> None:
        a = f' text-anchor="{anchor}"' if anchor else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}"{a}>{escape(s)}</text>')

    def bar(self, x0, y, w, h, fill, round_end=True, leftward=False) -> None:
        """Horizontal bar anchored at x0 (square there) with a 4 px rounded data end."""
        if w <= 0:
            return
        r = min(4.0, w / 2, h / 2) if round_end else 0
        if not r:
            x = x0 - w if leftward else x0
            self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"/>')
        elif not leftward:
            self.add(
                f'<path d="M{x0:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}'
                f'a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z" fill="{fill}"/>'
            )
        else:
            self.add(
                f'<path d="M{x0:.1f},{y:.1f}h-{w - r:.1f}a{r},{r} 0 0 0 -{r},{r}v{h - 2 * r:.1f}'
                f'a{r},{r} 0 0 0 {r},{r}h{w - r:.1f}z" fill="{fill}"/>'
            )

    def vline(self, x, y0, y1, stroke=GRID, width=1) -> None:
        self.add(f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{stroke}" stroke-width="{width}"/>')

    def hline(self, x0, x1, y, stroke=GRID) -> None:
        self.add(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"/>')

    def dot(self, x, y, fill, shape="circle") -> None:
        if shape == "circle":
            self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{fill}" stroke="{SURFACE}" stroke-width="2"/>')
        else:
            self.add(
                f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" rx="2" fill="{fill}" '
                f'stroke="{SURFACE}" stroke-width="2"/>'
            )

    def swatch(self, x, y, fill, label, shape="rect") -> float:
        if shape == "circle":
            self.add(f'<circle cx="{x + 6:.1f}" cy="{y - 4:.1f}" r="6" fill="{fill}"/>')
        else:
            self.add(f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="3" fill="{fill}"/>')
        self.text(x + 18, y, label, "s")
        return x + 18 + text_w(label, 12) + 22

    def axis(self, x0, x1, y0, y1, vmin, vmax, step, unit_fmt) -> None:
        v = vmin
        while v <= vmax + 1e-9:
            x = x0 + (x1 - x0) * (v - vmin) / (vmax - vmin)
            if abs(v - vmin) > 1e-9:
                self.vline(x, y0, y1)
            self.text(x, y1 + 16, unit_fmt(v), "s", "middle")
            v += step
        self.vline(x0, y0, y1, AXIS)

    def done(self) -> str:
        return "\n".join(self.parts + ["</svg>"]) + "\n"


def header(svg: Svg, title: str, subtitles: list) -> float:
    svg.text(24, 34, title, "t")
    y = 56.0
    for s in subtitles:
        svg.text(24, y, s, "s")
        y += 18
    return y


def nice_max(v: float, step: float) -> float:
    return math.ceil(v / step) * step


# ---------------------------------------------------------------- charts


def chart_walltime(data: dict) -> str:
    by = data["by_id"]
    ss = data["same_session"]
    cur = [r for r in ss["rows"] if r.get("include", True)]
    head = [r for r in cur if r.get("headline") or r.get("headline_tile")][-1]
    cur_stock = med(cur[0]["runs_s"])
    order = ["stock", "earlier", "final"]
    groups: list[tuple[str | None, str]] = [(None, f"Fox prompt, same-session control ({ss['date']})")]
    groups += [("fox", "Fox prompt, first claim (2026-12-20)"), ("speech", "Speech prompt, first claim (2026-12-20)")]
    row_h, bar_h = 40, 18
    x0, x1 = 300.0, 690.0
    vmax = 500.0
    top = 112.0
    group_gap = 30
    n_rows = len(cur) + 2 * len(order)
    height = int(top + 3 * group_gap + row_h * n_rows + 18 + 44)
    desc_parts = [f"{ss['date']} {r['short']}: {fmt_s(med(r['runs_s']))}" for r in cur]
    for p in ("fox", "speech"):
        for cid in order:
            c = by[cid]
            runs = by["final"]["controls_s"][p] if cid == "stock" else c["runs_s"][p]
            desc_parts.append(f"2026-12-20 {p} {c['short']}: {fmt_s(med(runs))}")
    svg = Svg("MiniMax H3 wall clock on a 24 GB Apple M6: stock vs fast path", "; ".join(desc_parts), height)
    header(
        svg,
        f"{cur_stock / med(head['runs_s']):.1f}x faster on a 24 GB Apple M6 (fox prompt, same-session control)",
        [
            "864x480, 5 s video + stereo audio, seed 43. End-to-end wall clock, lower is better. Median of the runs listed;",
            "within each group the stock runs were interleaved with the fast-path runs.",
        ],
    )
    svg.text(x0, top - 16, "Seconds", "h")
    svg.text(W - 24, top - 16, "vs stock", "h", "end")
    y = top + 18
    plot_top = top - 8

    def row(label, sub, runs, stock, is_stock):
        nonlocal y
        m = med(runs)
        yc = y + row_h / 2
        svg.text(24, yc - 1, label)
        svg.text(24, yc + 13, sub, "s")
        w = (x1 - x0) * m / vmax
        svg.bar(x0, yc - bar_h / 2, w, bar_h, NEUTRAL if is_stock else SLOT[0])
        note = f"median of {len(runs)}" if len(runs) > 1 else "1 run"
        svg.text(x0 + w + 8, yc + 4, f"{fmt_s(m)}  ({note})", "v")
        svg.text(W - 24, yc + 4, "1.00x" if is_stock else f"{stock / m:.2f}x", "h", "end")
        y += row_h

    for key, glabel in groups:
        if key is None:
            svg.text(24, y + 12 - 18, glabel, "g")
            y += group_gap - 24
            for r in cur:
                row(r["short"], r["sub"], r["runs_s"], cur_stock, r["id"] == "stock")
        else:
            svg.text(24, y + 12, glabel, "g")
            y += group_gap - 6
            stock = med(by["final"]["controls_s"][key])
            for cid in order:
                c = by[cid]
                runs = by["final"]["controls_s"][key] if cid == "stock" else c["runs_s"][key]
                row(c["short"], c["sub"], runs, stock, cid == "stock")
        y += 6
    plot_bottom = y - 4
    grid = Svg("", "", 10)
    grid.parts = []
    grid.axis(x0, x1, plot_top, plot_bottom, 0, vmax, 100, lambda v: f"{v:,.0f}")
    svg.parts[5:5] = grid.parts
    svg.text(
        24,
        height - 14,
        "Full fast settings = the first claim's preset + --dit-cache-mb 6144, --video-vae-w8a8 fused, --w8a8-tile. "
        "Data: docs/data/m6-fast-path.json.",
        "s",
    )
    return svg.done()


STAGES = [
    ("text", "Text encoder", SLOT[0]),
    ("adaln", "AdaLN cache", SLOT[1]),
    ("dit_draft", "DiT draft (448x256)", SLOT[2]),
    ("dit_audio_extra", "Audio-only step", SLOT[3]),
    ("dit_refine", "DiT full canvas", SLOT[4]),
    ("vae", "Video VAE decode", SLOT[5]),
    ("other", "Other", NEUTRAL),
]


def stages_of(c: dict) -> dict:
    st = dict(c["stages_fox_s"])
    wall = st.pop("wall")
    st["other"] = wall - sum(st.values())
    return st


def chart_breakdown(data: dict) -> str:
    by = data["by_id"]
    rows = [by["earlier"], by["final"]]
    row_h, bar_h, gap = 70, 26, 2
    x0, x1 = 250.0, 840.0
    vmax = 150.0
    top = 156.0
    height = int(top + row_h * len(rows) + 56)
    desc = "; ".join(
        c["short"] + ": " + ", ".join(f"{lab} {stages_of(c)[k]:.1f} s" for k, lab, _ in STAGES) for c in rows
    )
    svg = Svg("Where the time goes: earlier fast path vs fast path, fox prompt", desc, height)
    header(
        svg,
        "Where the time goes (fox prompt)",
        [
            "Stage times from --forward-profile-json of one run each. Other = model loading, audio decode, MP4 mux.",
        ],
    )
    x = 24.0
    yl = 98.0
    for k, lab, fill in STAGES:
        if x + text_w(lab, 12) + 40 > W - 24:
            x, yl = 24.0, yl + 22
        x = svg.swatch(x, yl, fill, lab)
    plot_bottom = top + row_h * len(rows) - 14
    svg.axis(x0, x1, top - 8, plot_bottom, 0, vmax, 25, lambda v: f"{v:,.0f}")
    svg.text(x0, top - 16, "Seconds", "h")
    scale = (x1 - x0) / vmax
    for i, c in enumerate(rows):
        yc = top + row_h * i + bar_h / 2 + 4
        svg.text(24, yc - 2, c["short"])
        svg.text(24, yc + 14, c["sub"], "s")
        st = stages_of(c)
        xx = x0
        keys = [k for k, _, _ in STAGES]
        for k, lab, fill in STAGES:
            v = st[k]
            if v <= 0.05:
                continue
            w = v * scale
            last = k == keys[-1]
            seg_w = w if last else max(w - gap, 0.5)
            svg.bar(xx, yc - bar_h / 2, seg_w, bar_h, fill, round_end=last)
            label = f"{v:.0f}"
            if fill != NEUTRAL and text_w(label, 12) + 8 <= seg_w:
                svg.text(xx + seg_w / 2, yc + 4, label, "in" if fill in (SLOT[0], SLOT[5]) else "v", "middle")
            xx += w
        total = c["stages_fox_s"]["wall"]
        pv = provisional(c)
        svg.text(xx + 8, yc + 4, fmt_s(total), "h")
        small = ", ".join(f"{lab.split(' (')[0].lower()} {st[k]:.1f}" for k, lab, _ in STAGES if 0.05 < st[k] < 8)
        svg.text(x0, yc + bar_h / 2 + 16, (f"{pv}; " if pv else "") + "small stages (s): " + small, "s")
    svg.text(24, height - 14, "Data: docs/data/m6-fast-path.json (stages_fox_s).", "s")
    return svg.done()


def chart_switches(data: dict) -> str:
    sw = data["switches"]
    base = sw["base_s"]
    rows = []
    for r in sw["rows"]:
        rows.append((r["label"], r["wall_s"] - base, r["check"], "alone vs base"))
    single_sum = sum(d for _, d, _, _ in rows)
    together = sw["all_together_s"] - base
    rows.append(("Combined, beyond the sum", together - single_sum, "all five on together: " + fmt_s(sw["all_together_s"]), ""))
    prev = sw["all_together_s"]
    for r in sw["later"]:
        rows.append((r["label"], r["wall_s"] - prev, r["check"], ""))
        prev = r["wall_s"]
    row_h, bar_h = 34, 16
    zero = 500.0
    px_per_s = 16.0
    top = 112.0
    height = int(top + row_h * len(rows) + 70)
    desc = "; ".join(f"{lab}: {d:+.1f} s ({chk})" for lab, d, chk, _ in rows)
    svg = Svg("Per-switch A/B on the fox prompt, earlier fast path as base", desc, height)
    header(
        svg,
        f"Switches: {base:.1f} s to {sw['all_together_s']:.1f} s, then {prev:.1f} s with the audio step",
        [
            "Fox prompt, one run per row. Bars: change in wall clock (left = faster). First five: each switch alone vs the base.",
        ],
    )
    lo, hi = -10, 6
    xr = zero + hi * px_per_s
    plot_bottom = top + row_h * len(rows) - 6
    for v in range(lo, hi + 1, 2):
        x = zero + v * px_per_s
        svg.vline(x, top - 6, plot_bottom, AXIS if v == 0 else GRID)
        svg.text(x, plot_bottom + 16, f"{v:+d}" if v else "0", "s", "middle")
    svg.text(zero, plot_bottom + 32, "seconds", "s", "middle")
    svg.text(xr + 44, top - 14, "Output check", "h")
    for i, (lab, d, chk, _) in enumerate(rows):
        yc = top + row_h * i + row_h / 2 - 3
        if i == len(sw["rows"]):
            svg.hline(24, W - 24, yc - row_h / 2)
        svg.text(24, yc + 4, lab)
        fill = SLOT[0] if d < 0 else SLOT[1]
        w = abs(d) * px_per_s
        svg.bar(zero, yc - bar_h / 2, w, bar_h, fill, leftward=d < 0)
        lx = zero - w - 6 if d < 0 else zero + w + 6
        svg.text(lx, yc + 4, f"{d:+.1f} s", "v", "end" if d < 0 else None)
        svg.text(xr + 44, yc + 4, chk[:40], "s")
    svg.text(
        24,
        height - 14,
        "Two sessions: the five switches and their combination in one, the last two rows in another. Data: docs/data/m6-fast-path.json.",
        "s",
    )
    return svg.done()


def chart_audio(data: dict) -> str:
    aq = data["audio_quality"]
    groups: list[tuple[str, str, list[dict]]] = []  # one group per configuration, one row per seed, in first-seen order
    for r in aq["rows"]:
        g = next((g for g in groups if g[0] == r["id"]), None)
        if g is None:
            g = (r["id"], r["label"], [])
            groups.append(g)
        g[2].append(r)
    row_h, group_gap = 28, 14
    x0, x1 = 400.0, 790.0
    vmin, vmax = 1.0, 5.0
    top = 132.0
    n_rows = sum(len(g[2]) for g in groups)
    height = int(top + row_h * n_rows + group_gap * len(groups) + 56)
    desc = "; ".join(f"{r['label']}, seed {r['seed']}: SIG {r['sig']:.2f}, OVRL {r['ovrl']:.2f}" for r in aq["rows"])
    svg = Svg("DNSMOS speech quality: stock vs fast path, speech prompt, two seeds", desc, height)
    header(
        svg,
        "Speech quality: the audio step brings two-step speech up to stock",
        [
            "Speech prompt, seeds 43 and 44, one run each. DNSMOS P.835 at -23 LUFS: a model score on a 1-5 scale, not a human MOS.",
        ],
    )
    xs = svg.swatch(24, 100, SLOT[0], "SIG (speech signal)", "circle")
    svg.swatch(xs, 100, SLOT[1], "OVRL (overall)", "circle")

    def sx(v: float) -> float:
        return x0 + (x1 - x0) * (v - vmin) / (vmax - vmin)

    y = top
    plot_top = top - 8
    rows_out = []
    for gid, glabel, rows in groups:
        y += group_gap / 2
        for j, r in enumerate(rows):
            yc = y + row_h / 2
            if j == 0:
                svg.text(24, yc + 4, glabel)
            svg.text(x0 - 12, yc + 4, f"seed {r['seed']}", "s", "end")
            rows_out.append((yc, r))
            y += row_h
        y += group_gap / 2
    plot_bottom = y
    grid = Svg("", "", 10)
    grid.parts = []
    grid.axis(x0, x1, plot_top, plot_bottom, vmin, vmax, 0.5, lambda v: f"{v:.1f}")
    svg.parts[5:5] = grid.parts
    svg.text(W - 24, top - 16, "SIG / OVRL", "h", "end")
    for yc, r in rows_out:
        a, b = sorted([sx(r["sig"]), sx(r["ovrl"])])
        svg.add(f'<line x1="{a:.1f}" y1="{yc:.1f}" x2="{b:.1f}" y2="{yc:.1f}" stroke="{AXIS}" stroke-width="2"/>')
        svg.dot(sx(r["ovrl"]), yc, SLOT[1])
        svg.dot(sx(r["sig"]), yc, SLOT[0])
        svg.text(W - 24, yc + 4, f"{r['sig']:.2f} / {r['ovrl']:.2f}", "v", "end")
    svg.text(
        24,
        height - 14,
        "BAK, lip sync (SyncNet) and Whisper WER: docs/performance.en.md. Data: docs/data/m6-fast-path.json.",
        "s",
    )
    return svg.done()


MACHINE_FILL = {"m6": SLOT[0], "ultra": SLOT[1]}


def as_given(v: float) -> str:
    """The value with the decimals it was measured to (15.45 stays 15.45, 388.0 shows as 388.0)."""
    t = f"{v:.2f}"
    return t[:-1] if t.endswith("0") else t
MACHINE_LABEL = {"m6": "Apple M6, 24 GB", "ultra": "Apple M5 Ultra, 256 GB"}


def grouped_rows(svg: Svg, rows: list, top: float, x0: float, x1: float, vmax: float, step: float,
                 row_h: float = 50, bar_h: float = 14) -> float:
    """Two horizontal bars per row (M6, M5 Ultra), value labels at the ends; returns the bottom y."""
    plot_bottom = top + row_h * len(rows) - 6
    grid = Svg("", "", 10)
    grid.parts = []
    grid.axis(x0, x1, top - 6, plot_bottom, 0, vmax, step, lambda v: f"{v:,.0f}")
    svg.parts[5:5] = grid.parts
    scale = (x1 - x0) / vmax
    for i, r in enumerate(rows):
        y = top + row_h * i + 6
        label = r["label"]
        svg.text(24, y + bar_h + 1, label)
        if r.get("route"):
            svg.text(24, y + bar_h + 17, r["route"], "s")
        for j, m in enumerate(("m6", "ultra")):
            yb = y + j * (bar_h + 3)
            if m in r:
                v = r[m]
                svg.bar(x0, yb, v * scale, bar_h, MACHINE_FILL[m])
                n = r.get(f"{m}_n")
                note = f" (n={n})" if n else ""
                svg.text(x0 + v * scale + 6, yb + bar_h - 3, f"{as_given(v)} s{note}", "v")
            elif f"{m}_lo" in r:
                lo, hi = r[f"{m}_lo"], r[f"{m}_hi"]
                svg.bar(x0, yb, lo * scale, bar_h, MACHINE_FILL[m], round_end=False)
                svg.add(f'<rect x="{x0 + lo * scale + 2:.1f}" y="{yb:.1f}" width="{max((hi - lo) * scale - 2, 1):.1f}" '
                        f'height="{bar_h}" fill="{MACHINE_FILL[m]}" fill-opacity="0.35"/>')
                svg.text(x0 + hi * scale + 6, yb + bar_h - 3, f"{as_given(lo)}-{as_given(hi)} s ({r.get(m + '_note', '')})", "v")
            else:
                svg.text(x0 + 6, yb + bar_h - 3, "does not fit", "s")
    return plot_bottom


def chart_voice(data: dict) -> str:
    vl = data["new_jobs"]["voice_line"]
    rows = vl["rows"]
    top = 150.0
    height = int(top + 50 * len(rows) + 60)
    desc = "; ".join(f"{r['label']}: M6 {r['m6']} s, M5 Ultra {r['ultra']} s" for r in rows)
    svg = Svg("Voice line on two Macs: stock command to recipe", desc, height)
    first, last = rows[0], rows[-1]
    header(
        svg,
        f"A 5.1 s voice line: {first['m6'] / last['m6']:.1f}x faster on the M6, {first['ultra'] / last['ultra']:.1f}x on the M5 Ultra",
        [
            "Engine wall clock, warm, median of 3 unless n is given. Each row adds one change to the row above, except the 4-bit row,",
            "which replaces the BF16 DiT. Voice lines run on a 32x32 canvas and decode only the sound.",
        ],
    )
    x = 24.0
    for m in ("m6", "ultra"):
        x = svg.swatch(x, 112, MACHINE_FILL[m], MACHINE_LABEL[m])
    svg.text(300, top - 14, "Seconds", "h")
    grouped_rows(svg, [{"label": r["label"], "m6": r["m6"], "ultra": r["ultra"], "m6_n": r.get("m6_n"),
                        "ultra_n": r.get("ultra_n")} for r in rows], top, 300.0, 760.0, 70.0, 10)
    svg.text(24, height - 14, "Data: docs/data/new-job-types.json; method and quality: docs/audio-jobs.md.", "s")
    return svg.done()


def chart_jobs(data: dict) -> str:
    rows = data["new_jobs"]["jobs"]["rows"]
    top = 130.0
    height = int(top + 50 * len(rows) + 60)
    desc = "; ".join(f"{r['label']}: M6 {r.get('m6')} s, M5 Ultra {r.get('ultra', str(r.get('ultra_lo')) + '-' + str(r.get('ultra_hi')))} s" for r in rows)
    svg = Svg("New job types on two Macs", desc, height)
    header(
        svg,
        "Voice lines, recording-driven clips and images on two Macs",
        ["Engine wall clock of the route named under each job, warm, median of 3 unless n is given (lower is better)."],
    )
    x = 24.0
    for m in ("m6", "ultra"):
        x = svg.swatch(x, 92, MACHINE_FILL[m], MACHINE_LABEL[m])
    svg.text(330, top - 14, "Seconds", "h")
    grouped_rows(svg, rows, top, 330.0, 790.0, 400.0, 100)
    svg.text(24, height - 14, "Data: docs/data/new-job-types.json; details: docs/audio-jobs.md and docs/p-image.md.", "s")
    return svg.done()


CHARTS = {
    "perf-walltime.svg": chart_walltime,
    "perf-breakdown.svg": chart_breakdown,
    "perf-switches.svg": chart_switches,
    "perf-audio.svg": chart_audio,
    "perf-voice.svg": chart_voice,
    "perf-jobs.svg": chart_jobs,
}


# ---------------------------------------------------------------- placeholders


def placeholders(data: dict) -> dict:
    by = data["by_id"]
    fin = by["final"]
    out = {}
    for p in ("fox", "speech"):
        runs = fin["runs_s"][p]
        ctrl = fin["controls_s"][p]
        P = p.upper()
        out[f"CLAIM_{P}_MEDIAN"] = r1(med(runs))
        out[f"CLAIM_{P}_MAX"] = r1(max(runs))
        out[f"CLAIM_{P}_RUNS"] = ", ".join(f"{x:.2f}" for x in runs)
        out[f"CLAIM_{P}_N"] = str(len(runs))
        out[f"CTRL_{P}_MEDIAN"] = r1(med(ctrl))
        out[f"CTRL_{P}_RUNS"] = ", ".join(f"{x:.2f}" for x in ctrl)
        out[f"CLAIM_{P}_SPEEDUP"] = f"{med(ctrl) / med(runs):.2f}"
    return out


def fill(data: dict) -> list:
    vals = placeholders(data)
    changed = []
    for rel in DOCS:
        p = ROOT / rel
        if not p.exists():
            continue
        t = p.read_text(encoding="utf-8")
        n = t
        for k, v in vals.items():
            n = n.replace("{{" + k + "}}", v)
        if n != t:
            p.write_text(n, encoding="utf-8")
            changed.append(rel)
    return changed


def preview(svgs: dict, outdir: Path) -> None:
    """Wrap each chart in a square page (QuickLook crops to a square) and rasterise it."""
    outdir.mkdir(parents=True, exist_ok=True)
    if not shutil.which("qlmanage"):
        print("qlmanage not found (macOS only); SVGs written without previews", file=sys.stderr)
        return
    for name, svg in svgs.items():
        h = int(svg.split('height="', 1)[1].split('"', 1)[0])
        side = max(W, h)
        inner = svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
        page = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" viewBox="0 0 {side} {side}">'
            f'<rect width="{side}" height="{side}" fill="#f0f0f0"/><svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">'
            f"{inner}</svg></svg>"
        )
        p = outdir / name
        p.write_text(page, encoding="utf-8")
        subprocess.run(["qlmanage", "-t", "-s", "1400", "-o", str(outdir), str(p)], capture_output=True, check=False)
        print(f"preview {outdir / (name + '.png')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if any chart is out of date")
    ap.add_argument("--preview", type=Path, help="also write square-wrapped PNG previews to this directory")
    ap.add_argument("--fill", action="store_true", help="replace {{...}} placeholders in the docs from the data")
    args = ap.parse_args()

    data = load()
    svgs = {name: fn(data) for name, fn in CHARTS.items()}
    stale = []
    for name, svg in svgs.items():
        p = IMG / name
        if not p.exists() or p.read_text(encoding="utf-8") != svg:
            stale.append(str(p.relative_to(ROOT)))
            if not args.check:
                p.write_text(svg, encoding="utf-8")
    if args.preview:
        preview(svgs, args.preview)
    if args.fill:
        print("filled: " + (", ".join(fill(data)) or "nothing"))
    if args.check:
        if stale:
            print("out of date: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("charts up to date")
        return 0
    print("updated: " + (", ".join(stale) if stale else "nothing (already up to date)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
