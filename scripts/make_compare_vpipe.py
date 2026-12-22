#!/usr/bin/env python3
"""Same-Mac comparison with vpipe: render the page blocks, README lines, charts and frame strip from its data files.

    python scripts/make_compare_vpipe.py                      # refresh the generated blocks and charts
    python scripts/make_compare_vpipe.py --check              # exit 1 if anything is stale or a number is untraced
    python scripts/make_compare_vpipe.py --release            # --check, and also fail while any shown value is pending
    python scripts/make_compare_vpipe.py --frames D.mp4 D8.mp4 D8S.mp4   # rebuild the frame strip (needs ffmpeg)
    python scripts/make_compare_vpipe.py --draft FILE DIR     # next release: preview its text, outside the repository
    python scripts/make_compare_vpipe.py --next-release v0.3.0 FILE      # after that tag exists: take FILE in (Python 3.11+)
    python scripts/make_compare_vpipe.py --preview DIR        # also render PNG previews of the charts (macOS QuickLook)
    python scripts/make_compare_vpipe.py --digest COMMIT      # the source digest of a commit in this clone

Data: docs/data/vpipe-compare.json. Every value there is a measure object (value, unit, source, verify, status).
Only status "verified" values are ever written into a page or chart; a "pending" value is shown as the word
pending (or "awaiting verification" on a chart), so a page refreshed before a verification lands cannot show an
unchecked number. The only arms allowed are the published release (P) and vpipe's; --check fails on any other, so
an unreleased build's numbers cannot get in. The prose outside the generated blocks may contain no digits except the
names in LITERAL_TOKENS; --check enforces that, so every number a reader sees is traceable to the data file.

The next release has a file of its own, docs/data/vpipe-compare-release.json, kept outside the repository until the release.
It holds runs, never a median, range or ratio: those are computed here, within one session, so new runs move every
number shown. The pages and charts show that session as S5, first, with the release's fast path as arm N; the README line
takes its times from it. For each of our arms the file names a public commit and the source digest the timing harness
recorded, and that commit must be in the release's history and have that digest, so a reader can check which code ran.
--next-release refuses the file unless the tag exists, the engine code and dependency pins at that commit are the tagged
ones, the file holds no key this script does not know, and a reviewer has passed exactly this file (checked_sha256: a seal
against later edits, not a signature). All five arms come from one session. Every mode asks this of a file it finds in
docs/data before it writes anything (only the comparison with the tag's code is left to --next-release), so a staged file
copied there by hand never reaches a page. That includes --check: once a release file is in, a clone needs its history and
tags (git fetch --unshallow --tags). A staged file whose session has not run yet can be previewed: its numbers print as
pending. What the reviewer of that session found and a reader must know has its numbers in vpipe-compare.json
(release_caveats), shown only with the release file that names the same review.

Standard library only (ffmpeg for --frames); output is deterministic.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data" / "vpipe-compare.json"
GRAPHS = ROOT / "docs" / "data" / "vpipe-graphs"
IMG = ROOT / "docs" / "img"
STRIP = IMG / "compare-vpipe-frames.webp"
STRIP_MAX_BYTES = 300_000
PAGES = {"en": ROOT / "docs" / "compare-vpipe.md", "zh-TW": ROOT / "docs" / "compare-vpipe.zh-TW.md",
         "zh-CN": ROOT / "docs" / "compare-vpipe.zh-CN.md"}
READMES = {"en": ROOT / "README.md", "zh-TW": ROOT / "README.zh-TW.md", "zh-CN": ROOT / "README.zh-CN.md",
           "ja": ROOT / "README.ja.md"}
RELEASE_DATA = ROOT / "docs" / "data" / "vpipe-compare-release.json"  # absent until the next release
FOX_PAGE = ROOT / "docs" / "fox-benchmark.md"  # English only
LANGS = ("en", "zh-TW", "zh-CN")  # the page's; the README line has one more

# Names that contain digits and may appear in hand-written prose. Anything else with a digit belongs in the data.
LITERAL_TOKENS = {
    "H3", "MiniMax-H3", "pi-H3", "M5", "zh-TW", "zh-CN", "Apache-2.0", "int8", "INT8", "W8A8", "i8_gemm",
    "sage_pv8", "FL2VA", "S1", "S2", "S3", "S4", "S5", "D8", "D8L", "D8S", "MP4", "mp4", "SHA-256", "sha256", "x264",
}

# Reference palette, light card on every theme (same as scripts/make_perf_figures.py).
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
OURS = "#257de0"
VPIPE = "#f47230"
VPIPE_HATCH = "#b84d14"
SEG = ["#8fd9c5", "#00a383", "#006b55"]  # one hue, light to dark: the stages are ordered, and blue/orange mean ours/vpipe
NEUTRAL = "#a3a3a3"
FONT = '-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif'
W = 900

VPIPE_ARMS = ("V", "D", "D8", "D8L", "D8S")
SESSION_ORDER = ("S5", "S4", "S1", "S2", "S3")  # S5 is the release's session, from RELEASE_DATA
OURS_ARMS = ("P",)  # the published release; an unreleased build never appears in this data file


# ---------------------------------------------------------------- data access


class Data:
    def __init__(self, raw: dict):
        self.raw = raw
        self.used: dict[str, str] = {}  # path -> status of every value rendered

    def get(self, path: str):
        node = self.raw
        for part in path.split("."):
            node = node[part]
        return node

    def measure(self, path: str):
        """The value at path if verified, else None; records the use."""
        m = self.get(path)
        if not isinstance(m, dict) or "status" not in m or "value" not in m:
            raise KeyError(f"{path} is not a measure object")
        self.used[path] = m["status"]
        return m["value"] if m["status"] == "verified" else None

    def ok(self, path: str) -> bool:
        return self.get(path)["status"] == "verified"

    @property
    def cur(self):
        """The release of ours in the older sessions, S1 to S4: arm P."""
        return self.raw["release"]["earlier_sessions"]["version"]

    @property
    def ver(self):
        """The release that leads the pages: the one in RELEASE_DATA, else the one of the older sessions."""
        return self.raw["release"].get("new", self.raw["release"]["earlier_sessions"])["version"]

    @property
    def sessions(self) -> list:
        """Newest first; the first one leads the pages."""
        return [s for s in SESSION_ORDER if s in self.raw["sessions"]]

    @property
    def ours(self) -> str:
        """Our arm in the leading session."""
        return "N" if "N" in self.raw["arms"] else "P"


def walk_measures(node, path=""):
    if isinstance(node, dict):
        if "status" in node and "value" in node:
            yield path, node
            return
        for k, v in node.items():
            yield from walk_measures(v, f"{path}.{k}" if path else k)


SESSION_KEYS = {"date", "cache", "status", "verify", "arms", "ratio_ours_over", "d_runs_spread_s",
                "memory_start_wired_gb", "memory_start_file_cache_gb", "also_timed", "hold"}


def check_arms(raw: dict) -> list:
    """Only the published release (P) and vpipe's arms may be in the data, so an unreleased build cannot slip in."""
    allowed, bad = set(OURS_ARMS + VPIPE_ARMS), []
    places = {"arms": raw["arms"], "quality.arms": raw["quality"]["arms"]}
    for sid, sess in raw["sessions"].items():
        places[f"sessions.{sid}.arms"] = sess["arms"]
        places[f"sessions.{sid}.ratio_ours_over"] = sess["ratio_ours_over"]
        bad += [f"sessions.{sid}.{k}: unknown key" for k in sess if k not in SESSION_KEYS]
    places |= {f"memory.sessions.{sid}": x for sid, x in raw["memory"]["sessions"].items()}
    places |= {f"stages.split_s.{sid}": x for sid, x in raw["stages"]["split_s"].items()}
    for where, arms in places.items():
        bad += [f"{where}.{a}: not a published arm (an unreleased build stays out of this file)" for a in arms
                if a not in allowed]
    bad += [f"release.{k}: unknown key" for k in raw["release"] if k != "earlier_sessions"]
    return bad


def check_schema(raw: dict) -> list:
    return check_arms(raw) + check_measures(raw)


def check_measures(raw: dict) -> list:
    bad = []
    srcs = set(raw["sources"])
    for path, m in walk_measures(raw):
        for k in ("unit", "source", "verify", "status"):
            if k not in m:
                bad.append(f"{path}: no {k}")
        if m.get("status") not in ("verified", "pending"):
            bad.append(f"{path}: status {m.get('status')!r}")
        if m.get("status") == "pending" and m.get("value") is not None:
            bad.append(f"{path}: pending but carries a value (pending values must be null)")
        if m.get("status") == "verified" and m.get("value") is None:
            bad.append(f"{path}: verified but null")
        for ref in (m.get("source", ""), m.get("verify", "")):
            for part in ref.split(";"):
                sid = part.strip().split(":")[0].split(" ")[0]
                if sid and sid not in srcs:
                    bad.append(f"{path}: unknown source {sid!r}")
        if m.get("status") == "verified":
            for part in m["verify"].split(";"):
                sid = part.strip().split(":")[0].strip()
                if not raw["sources"].get(sid, {}).get("sha256"):
                    bad.append(f"{path}: verified by {sid!r}, a source without a recorded sha256")
    return bad


# ---------------------------------------------------------------- number formatting


def f2(x: float) -> str:
    return f"{x + (1e-9 if x >= 0 else -1e-9):.2f}"


def fnum(x, nd: int) -> str:
    if isinstance(x, bool):
        raise TypeError("not a number")
    s = f"{x + (1e-9 if x >= 0 else -1e-9):.{nd}f}"
    return "−" + s[1:] if s.startswith("-") else s


def frange(v, nd: int) -> str:
    if isinstance(v, list):
        a, b = fnum(v[0], nd), fnum(v[1], nd)
        return a if a == b else f"{a}–{b}"
    return fnum(v, nd)


# ---------------------------------------------------------------- language strings

T = {
    "en": {
        "pending": "*pending*",
        "verified_word": "verified with caveats, see **Reading S4** under [Speed](#speed)",
        "s": " s",
        "arm": {
            "N": "Ours, {ver} fast path",
            "P": "Ours, {cur} fast path",
            "V": "vpipe V: adapted shipped graph, VAE decode",
            "D": "vpipe D: adapted shipped graph, DWD pixel head",
            "D8": "vpipe D8: D + int8 GEMM ‡",
            "D8L": "vpipe D8L: D8 + Sol-Attn ‡",
            "D8S": "vpipe D8S: D8L + SageAttention ‡",
        },
        "cache": {
            "s1": "vpipe D read about {s1read} GB from disk per run",
            "s2": "every vpipe run read {read} GB from disk",
            "s3": "every vpipe run read {read} GB from disk",
            "s4": "both sides' weight files pre-read into the page cache, residency checked before each run",
        },
        "sess_note": "- **{sid}:** {text}",
        "s1_note": (
            "- **Within S1:** vpipe V's third run read {v3} GB from disk and was its slowest, and D's first timed run "
            "was slower than its other two for reasons we have not established; neither run is a median. Our own first two "
            "timed runs read {p1} and {p2} GB from disk and the third almost none (from our runner's process counter, the "
            "only record of these reads); the third was our slowest, so we see no clear effect of those reads."
        ),
        "s5_note": (
            "- **Reading S5:** every weight file of both sides was in the page cache before each run, so it is not a cold start. "
            "D's three runs spread over {spread} s ({pct}% of its median), and round by round ours ÷ D is {rr}. Our stock command "
            "took {S} s in the same session, so our own stock ÷ fast is {x} ([every run](fox-benchmark.md))."
        ),
        "s5_caveat": (
            "- **S5's times depend on the session.** vpipe's own log puts the memory held by other processes at {oth} GB in "
            "its S5 runs ({oth3} GB in D's third run) and at none in S4; our records do not say which processes. D8 took {d8} s "
            "in S5 and {d8s4} s in S4, {cur}'s fast path {p} s and {ps4} s, and our stock command {S} s in S5 and {S0} s in "
            "another session that day. The medians of two earlier sessions, one of them with an earlier build of the fast path, "
            "would make stock ÷ fast {x0} instead of {x}; no session measured that ratio. We do not know the cause: compare "
            "within a session."
        ),
        "s4_note": (
            "- **Reading S4:** it is the best case for both sides, every weight file in the page cache. D's three runs "
            "spread over {spread} s, so the ratios against D are less certain than against D8.{d8_first} S4 also started from different memory conditions "
            "(about {w} GB wired and {c} GB of file cache at launch), so it is not the state of S1, S2 or S3. In one D8 "
            "run our harness stopped a leftover process after the timed window had ended. The likely cause, reproduced "
            "away from the GPU, is a process-list call from our own measurement sampler that was still running at exit; "
            "it was not observed on that run itself, and that run's timings match the other two D8 runs."
        ),
        "d8_first": " D8 finished sooner than {cur} in every timed round of {sess}, by {sec} s ({pct}%).",
        "tie_note": (
            "- **D8 is a close call:** in S2 every vpipe run read {read} GB from disk, which counts against vpipe, so "
            "ours ÷ D8 = {r} may be a tie. S4 re-times both with the page cache controlled."
        ),
        "q_sep": ": ",
        "lossy_note": "‡ vpipe's documentation lists this switch as an opt-in lossy accelerated mode.",
        "summary_scope": (
            "- **Scope of the timing and memory numbers:** {chip}, {ram}; the fox prompt, seed {seed}, {w}×{h}, {frames} frames; "
            "{n} timed runs per arm; profiler off; {steps}. Our fast path is lossy relative to our own stock command; "
            "{lossy} are lossy modes per vpipe's docs."
        ),
        "steps": (
            "ours runs {oe} video evaluations (`--steps {so}`; the first on a {draft} draft canvas) plus {ax} audio-only step "
            "(`--audio-extra-steps {ax}`); vpipe's graphs run {sv} evaluations at full size"
        ),
        "lossy_join": (", ", " and "),
        "summary_new": (
            "- **Headline, session S5, {ver}** (every weight file of both sides in the page cache): our fast path took "
            "**{N} s**; our two-step adaptation of vpipe's DWD graph, without int8 GEMM (D), took **{D} s** and the same graph with its int8 GEMM "
            "switch (D8, lossy) **{D8} s**. Ours ÷ vpipe: **{rD}** against D, whose three runs spread over {spread} s, and "
            "**{rD8}** against D8. On an M5, D8 is the closer comparison ([Setup](#setup)). {cur}'s fast path took {P} s in "
            "the same session."
        ),
        "summary_head_ok": (
            "- **Session S4, {cur}** (every weight file of both sides in the page cache): our fast path took **{P} s**, D "
            "**{D} s** and D8 **{D8} s**. Ours ÷ vpipe: **{rD}** against D, whose three runs spread over {spread} s, and "
            "**{rD8}** against D8.{d8_first}"
        ),
        "summary_head_pending": (
            "- **Headline, session S4** (both sides' weights held in the page cache): {pending}. In the earlier sessions "
            "on the same Mac, with the page cache left as found, ours ÷ vpipe was **{s1rD}** (S1) and **{s3rD}** (S3) "
            "against our two-step adaptation of vpipe's DWD graph without int8 GEMM (D), and **{s2rD8}** (S2) against the same graph with its int8 "
            "GEMM switch (D8). In S2 and S3 every vpipe run read {read} GB from disk, which counts against vpipe, so the "
            "D8 result may be a tie."
        ),
        "summary_lossy": (
            "- **vpipe's lossy modes finish sooner than {cur}.** With Sol-Attn (D8L) and SageAttention (D8S) added, vpipe "
            "took {D8L} s and {D8S} s while {cur}'s fast path took {P} s in the same session (S3): ours ÷ vpipe = **{rD8L}** "
            "and **{rD8S}**. {gates}"
        ),
        "lossy_new": (
            " We have not timed D8L or D8S in one session with {ver} ({N} s in S5). Times move by a few percent between sessions, "
            "so these numbers do not say which of the three finishes first."
        ),
        "gate_names": {"sharpness": "sharpness", "motion_flow": "motion", "flicker": "flicker"},
        "gate_and": " and ",
        "gate_fail": "{arm} failed our {names} gate{pl}",
        "gate_pass": "{arm} passed all three",
        "gate_pending": "{arm}: {pending}",
        "gate_join": "; ",
        "gates_wrap": "Measured against vpipe's own D output, {list} (one prompt and seed).",
        "summary_mem_pending": "- **Peak memory:** {pending}.",
        "summary_mem_ok": (
            "- **Peak memory footprint ({sess}, every timed run):** ours ({who}) {P} GB; vpipe {V} GB on this {ram} Mac. "
            "vpipe grows into spare memory by design, so its peak here is not the least it needs "
            "([Peak memory](#peak-memory))."
        ),
        "summary_det": (
            "- **The same file every run.** All {n} of our runs in {sess} wrote the same MP4 (SHA-256 `{sha}…`), "
            "the file published as the [24 GB M6 example](../examples/m6-24gb-fox-fast/SHA256SUMS).{new} vpipe's MP4 files "
            "differed from run to run; decoded, its D runs gave {dD} distinct results in {nD}."
        ),
        "same_new": " {cur}'s and {ver}'s runs in S5 wrote it too, warm-ups included.",
        "summary_breadth": (
            "- **vpipe covers more ground:** apps and a web UI, smaller Macs, higher resolutions, ControlNet, LoRA "
            "loading and training, longer clips, more few-step adapters. See [Where vpipe leads](#where-vpipe-leads)."
        ),
        "setup": [
            "- **Mac:** {chip}, {mem}, macOS {macos}. One machine for every run.",
            "- **Ours:** MiniMax-H3 for Mac {cur} (`{cur_commit}`), the fast path exactly as `--preset fast-24gb` "
            "prints it (pDMD two-step LoRA, W8A8 DiT, a draft pass, one audio-only step, loudness normalisation). "
            "Profiler off.{ours_new}",
            "- **vpipe:** [`{vshort}`]({vrepo}/tree/{vcommit}) ({vlicense}), the `vpipe` command-line target, CMake "
            "Release build. Metal kernels are compiled at run time from embedded source because the test Mac has no "
            "Metal Toolchain. Graphs: adapted from vpipe's documented pi-H3 text-to-video graph, with the Lakonik pi-H3 1.5 "
            "two-step adapters on the pruned int8 DiT ([every change](data/vpipe-graphs/README.md)); only the output path is "
            "set on the command line.",
            "- **V and D against the graph vpipe ships:** [that graph]({vrepo}/blob/{vcommit}/{gfile}) is {gw}×{gh} with the "
            "{gs}-step pi-H3 {gr} adapter. V and D change its size, prompt and seed to this workload's, and its adapter and "
            "`steps` to the two-step pi-H3 1.5 ones that vpipe's guide lists. The shipped graph does not set `i8_gemm`, so V and D do "
            "not either. [The guide]({vrepo}/blob/{vcommit}/{guide}) says that switch is on in every shipped pipeline and "
            "that turning it off is slower on an M5. D8 turns it on (lossy per the guide), which makes D8 the closer "
            "comparison on an M5.",
            "- **Workload:** the [fox prompt](../examples/int8-turbo-768x448/prompt.txt), seed {seed}, {w}×{h}, "
            "{frames} frames at {fps} fps with stereo audio (ambience and music; no speech, no people).",
            "- **Method:** {warm} warm-up and {rounds} timed runs per arm, arms interleaved round by round, a fresh "
            "process for every run. Wall clock of `/usr/bin/time -l` from launch to exit, including model loading and "
            "MP4 mux; every MP4 passed a media check. Tables show the runs and their median.",
            "- **Sessions** ({date}): S1, S2 and S3 left the page cache as they found it; for {later} both sides' weight "
            "files were pre-read and checked to be resident before each run. The rules of each session were frozen before "
            "it ran.",
            "- **Checked independently:** every S1–S3 value on this page was recomputed from the raw run records by "
            "a reviewer who did not run the benchmark (verdict: verified, with caveats that are on this page). "
            "S4: {s4}.{check_new}",
        ],
        "ours_new": (
            " That is our arm in S1–S4. S5 times it beside {ver}'s fast path: the same recipe, with more exact switches in its "
            "[preset](optimizations.md#preset). That arm ran engine code identical to commit `{commit}` (the same source digest); "
            "the {ver} tag has the same engine code, its version number aside, and the same dependency pins."
        ),
        "check_new": " S5: {verdict}, see **Reading S5** there.",
        "verdicts": {"verified": "verified", "verified with caveats": "verified with caveats"},
        "speed_head": "**Headline: session {sid}** ({cache})",
        "speed_earlier": "**Earlier sessions** (compare within a session only)",
        "speed_cols": "| Session | Arm | Runs (s) | Median | Ours ÷ this |",
        "speed_cols4": "| Arm | Runs (s) | Median | {ver} ÷ this |",
        "ratio_self": "—",
        "stage_intro": (
            "Median of {n} per arm, from each pipeline's own log, so each side's boundaries are its own. **Before "
            "denoising:** launch to the first denoising step (ours) or the first forward pass (vpipe). **Denoising:** "
            "our draft, audio-only and refine steps; vpipe's two forward passes. **After denoising:** ours runs VAE "
            "decode, loudness normalisation and MP4 mux, which our log does not split; vpipe's log has no matching "
            "mark (—), and its decode times follow the table."
        ),
        "stage_cols": "| Session | Arm | Before denoising (s) | Denoising (s) | After denoising, to the written MP4 (s) |",
        "decode": (
            "- **vpipe's decoding:** VAE {vae} s (V); DWD pixel head {px} s (D). D8S uses the same pixel head and leaves int8 GEMM "
            "off in that stage, though vpipe's M5 recipe turns it on: the most it could save there is that decode time."
        ),
        "te": (
            "- **Compare within a session.** vpipe D spent {b1} s before denoising in S1, {b3} s in S3 and {b4} s in "
            "S4; its "
            "text-encoder stage took {te1} s in S1, {te3} s in S3 (where every vpipe run read {read} GB from disk) "
            "and {te4} s in S4. The sessions started from different page-cache and memory states."
        ),
        "split_pending": "- **S4, both sides:** {pending}.",
        "split_new": "- **S5 has no rows here:** its data file holds whole runs only. Our rows above are {cur}'s.",
        "mem_intro": (
            "Peak memory footprint from `/usr/bin/time -l` (it counts Metal buffers), of the generating process only. "
            "Maximum resident set size is a different measure and is not compared here."
        ),
        "mem_cols": "| Session | Arm | Runs (GB) | Median (GB) |",
        "mem_pending": "- **S4:** {pending}.",
        "det": [
            "- **Ours:** all {n} warm-up and timed runs in {sess} wrote the same MP4, SHA-256 `{sha}`. That "
            "is byte for byte the [published 24 GB M6 example](../examples/m6-24gb-fox-fast/SHA256SUMS), made on a "
            "different Mac.{new}",
            "- **vpipe:** with identical settings, every MP4 file of its D, D8, D8L and D8S runs differed from the "
            "others, some only in the container. Decoded (video and audio), its timed runs gave {counts}. So its "
            "output lands on a few distinct results rather than one.",
        ],
        "q_runs": ["{sess}, {n} timed runs", "{sess}, {n} timed runs each"],
        "q_cols": "| vpipe arm, against vpipe D | Adds | Runs screened | Sharpness, gate ≥ {smin} | Motion (optical flow), gate {mmin}–{mmax} | Flicker, gate ≤ {fmax} |",
        "q_adds": {"D8": "int8 GEMM", "D8L": "int8 GEMM, Sol-Attn", "D8S": "int8 GEMM, Sol-Attn, SageAttention"},
        "count": "{arm} {d} distinct in {n} runs ({sess})",
        "count_join": ", ",
        "and_sess": " and ",
        "pass": "passes", "fail": "**fails**", "to": " to ",
        "audio": (
            "Audio: our path normalises loudness (peak {pk} dBFS on this clip); vpipe's graph does not (peaks {vpk} "
            "dBFS). Sample peaks of the louder channel, S1 timed runs. The levels differ by design."
        ),
        "fair": [
            "- **Disk reads.** In S1 vpipe D read about {s1read} GB from disk per run. In S2 and S3 every vpipe run read "
            "{read} GB, and D's text-encoder stage took {te3} s instead of {te1} s; our runs read {pread} GB in S3. "
            "vpipe reads weight tensors of {thr} MiB or more with uncached reads (`F_NOCACHE`; smaller ones are mapped): "
            "these come from the page cache when the bytes are already there but do not put them there, so once its "
            "files leave the cache, every launch re-reads the same bytes. In S1, vpipe D's weights were most likely in the page cache because "
            "we had just hashed and downloaded them. That is an inference from timing (there is no residency record "
            "for S1), and not every file was cached: V's third run read {v3} GB. We have not identified what evicted "
            "the files, and at least {dup} GB of each later vpipe run's read is read twice for a reason we "
            "have not found. From S4 on, the page cache is controlled for both sides.",
            "- **Run-time kernel compile.** Measured in separate diagnostic runs after S1, with the system's Metal "
            "compile cache warm as it was for the timed runs, compiling vpipe's kernels from source cost about {warm} s "
            "per process (the source compile only, not pipeline-state creation); the first process after the build "
            "paid about {cold} s. We could not make an ahead-of-time build on the test Mac, so we have not compared the "
            "two builds' kernel speed.",
        ],
        "repro_ours": (
            "Our side, from this repository at {ver} with the weights from [Install](install.md). All {n} of our runs in {sess} "
            "wrote an MP4 with SHA-256 `{sha}`, the same file as the published 24 GB M6 example.{new} Another "
            "ffmpeg or MLX build can write different bytes:"
        ),
        "repro_vpipe": (
            "vpipe, at [`{vshort}`]({vrepo}/tree/{vcommit}), built as its README describes. The graphs we ran are in "
            "[docs/data/vpipe-graphs](data/vpipe-graphs/), adapted from the graph vpipe ships "
            "([every change](data/vpipe-graphs/README.md)):"
        ),
        "repro_graph": "- `{file}` ({arm}): SHA-256 `{sha}`",
    },
}

T["zh-TW"] = {
    "pending": "*待驗證*",
    "verified_word": "通過，附帶限制，見[速度](#速度)一節的「怎麼讀 S4」",
    "s": " 秒",
    "arm": {
        "N": "我們，{ver} 快速路徑",
        "P": "我們，{cur} 快速路徑",
        "V": "vpipe V：官方圖改設定，VAE 解碼",
        "D": "vpipe D：官方圖改設定，DWD 像素頭",
        "D8": "vpipe D8：D＋int8 GEMM ‡",
        "D8L": "vpipe D8L：D8＋Sol-Attn ‡",
        "D8S": "vpipe D8S：D8L＋SageAttention ‡",
    },
    "cache": {
        "s1": "vpipe D 每次從磁碟讀約 {s1read} GB",
        "s2": "vpipe 每次都從磁碟讀 {read} GB",
        "s3": "vpipe 每次都從磁碟讀 {read} GB",
        "s4": "兩邊的權重檔先讀進 page cache，每次執行前檢查駐留",
    },
    "sess_note": "- **{sid}**：{text}",
    "s1_note": "- **S1 內**：vpipe V 第三次計時從磁碟讀了 {v3} GB，是它最慢的一次；D 第一次計時比另外兩次慢，原因未查明。這兩次都不是中位數。"
    "我們自己的前兩次計時從磁碟讀了 {p1} 和 {p2} GB，第三次幾乎沒讀（取自量測工具的行程計數器，沒有第二份紀錄）；第三次反而最慢，所以看不出這些讀取有明顯影響。",
    "s5_note": (
        "- **怎麼讀 S5**：每次執行前，兩邊所有權重檔都在 page cache，所以不是冷啟動。D 三次計時相差 {spread} 秒（中位數的 {pct}%），"
        "逐輪看，我們 ÷ D 是 {rr}。同一場次裡，我們的原始指令是 {S} 秒，所以我們自己的原始 ÷ 快速是 {x}（[每次執行](fox-benchmark.md)，英文）。"
    ),
    "s5_caveat": (
        "- **S5 的時間和場次有關**：依 vpipe 自己的日誌，它在 S5 執行時，其他行程占用 {oth} GB 記憶體（D 第三次是 {oth3} GB），S4 時是零；"
        "我們的紀錄沒寫是哪些行程。D8 在 S5 是 {d8} 秒，在 S4 是 {d8s4} 秒；{cur} 的快速路徑是 {p} 秒和 {ps4} 秒；我們的原始指令在 S5 是 {S} 秒，"
        "在同一天的另一個場次是 {S0} 秒。如果拿先前兩個場次的中位數相除（其中一個用的是較早建置的快速路徑），原始 ÷ 快速會是 {x0}，不是 {x}；"
        "沒有任何場次量到過那個比值。原因還不清楚，所以只在同一場次內比較。"
    ),
    "s4_note": (
        "- **怎麼讀 S4**：這是兩邊的最佳情況，所有權重檔都在 page cache。D 三次計時相差 {spread} 秒，所以對 D 的比值不如對 "
        "D8 的穩。{d8_first}S4 開始時的記憶體狀態也不同（啟動時約 {w} GB wired、"
        "{c} GB 檔案快取），所以它不是 S1、S2 或 S3 的狀態。有一次 D8 在計時結束後，我們的量測工具停掉了一個殘留行程。"
        "可能原因是我們自己的取樣器在結束時還有一個列行程的呼叫沒跑完（已在不用 GPU 的情況下重現，但那次執行本身沒有記錄到）；"
        "那次的各項計時與另兩次 D8 一致。"
    ),
    "d8_first": "{sess} 的每一輪計時，D8 都比 {cur} 先跑完，快 {sec} 秒（{pct}%）。",
    "tie_note": (
        "- **D8 差距很小**：S2 時 vpipe 每次都從磁碟讀 {read} GB，這對 vpipe 不利，所以我們 ÷ D8 ＝ {r} 可能是平手。S4 會在"
        "控制 page cache 的情況下重測兩邊。"
    ),
    "q_sep": "，",
    "lossy_note": "‡ vpipe 文件把這個開關列為需主動開啟的有損加速模式。",
    "summary_scope": (
        "- **時間與記憶體數字的範圍**：{chip}，{ram}；狐狸提示詞，種子 {seed}，{w}×{h}，{frames} 幀；每組計時 {n} 次；不開效能分析；"
        "{steps}。我們的快速路徑相對自己的原始指令是有損的；{lossy} 在 vpipe 文件裡是有損模式。"
    ),
    "steps": (
        "我們做 {oe} 次影像評估（`--steps {so}`；第一次在 {draft} 草稿畫布上）和 {ax} 步純音訊（`--audio-extra-steps {ax}`），vpipe 的圖做 {sv} 次全尺寸評估"
    ),
    "lossy_join": ("、", "、"),
    "summary_new": (
        "- **主結果，S5，{ver}**（兩邊所有權重檔都在 page cache）：我們的快速路徑 **{N} 秒**；我們從 vpipe 附的圖改成的兩步 DWD 圖，沒開 int8 GEMM（D）"
        "**{D} 秒**，同一張圖加上它的 int8 GEMM 開關（D8，有損）**{D8} 秒**。我們 ÷ vpipe：對 D 是 **{rD}**（D 三次計時相差 "
        "{spread} 秒），對 D8 是 **{rD8}**。在 M5 上，D8 是較接近的比較對象（見[設定](#設定)）。同一場次裡，{cur} 的快速路徑是 {P} 秒。"
    ),
    "summary_head_ok": (
        "- **S4，{cur}**（兩邊所有權重檔都在 page cache）：我們的快速路徑 **{P} 秒**，D **{D} 秒**，D8 **{D8} 秒**。我們 ÷ vpipe："
        "對 D 是 **{rD}**（D 三次計時相差 {spread} 秒），對 D8 是 **{rD8}**。{d8_first}"
    ),
    "summary_head_pending": (
        "- **主結果，S4**（兩邊權重都留在 page cache）：{pending}。同一台 Mac 先前的幾個場次（page cache 維持原狀）："
        "對我們從 vpipe 附的圖改成、沒開 int8 GEMM 的兩步 DWD 圖（D），我們 ÷ vpipe 是 **{s1rD}**（S1）和 **{s3rD}**（S3）；對加上 int8 GEMM 的同一張圖"
        "（D8）是 **{s2rD8}**（S2）。S2、S3 時 vpipe 每次都從磁碟讀 {read} GB，這對 vpipe 不利，所以對 D8 的結果可能其實是平手。"
    ),
    "summary_lossy": (
        "- **vpipe 的有損模式比 {cur} 快**。加上 Sol-Attn（D8L）和 SageAttention（D8S）後，vpipe 分別是 {D8L} 秒和 {D8S} 秒，"
        "同一場次（S3）{cur} 的快速路徑是 {P} 秒：我們 ÷ vpipe ＝ **{rD8L}** 和 **{rD8S}**。{gates}"
    ),
    "lossy_new": "D8L 和 D8S 還沒有和 {ver}（S5 是 {N} 秒）在同一場次計時過。不同場次的時間會差幾個百分點，所以這些數字分不出三者誰先跑完。",
    "gate_names": {"sharpness": "銳度", "motion_flow": "動作", "flicker": "閃爍"},
    "gate_and": "和",
    "gate_fail": "{arm} 沒過我們的{names}門檻",
    "gate_pass": "{arm} 三項都過",
    "gate_pending": "{arm}：{pending}",
    "gate_join": "；",
    "gates_wrap": "以 vpipe 自己的 D 輸出為基準，{list}（一個提示詞、一個種子）。",
    "summary_mem_pending": "- **峰值記憶體**：{pending}。",
    "summary_mem_ok": (
        "- **峰值記憶體 footprint（{sess}，每次計時）**：我們（{who}）{P} GB；vpipe 在這台 {ram} Mac 上 {V} GB。"
        "vpipe 依設計會用到閒置的記憶體，所以這裡的峰值不是它最少需要的量（見[峰值記憶體](#峰值記憶體)）。"
    ),
    "summary_det": (
        "- **每次都是同一個檔案**。{sess} 我們的 {n} 次執行都寫出同一支 MP4（SHA-256 `{sha}…`），也就是公開的"
        "[24 GB M6 範例](../examples/m6-24gb-fox-fast/SHA256SUMS)。{new}vpipe 每次的 MP4 都不一樣；解碼後，它的 D 在 {nD} 次"
        "裡有 {dD} 種結果。"
    ),
    "same_new": "S5 裡 {cur} 和 {ver} 的每次執行（含暖機）寫出的也是這個檔案。",
    "summary_breadth": (
        "- **vpipe 涵蓋的範圍更廣**：App 和網頁介面、更小的 Mac、更高解析度、ControlNet、LoRA 載入與訓練、更長的影片、"
        "更多少步數轉接器。見 [vpipe 領先的地方](#vpipe-領先的地方)。"
    ),
    "setup": [
        "- **Mac**：{chip}，{mem}，macOS {macos}。所有執行都在同一台。",
        "- **我們**：MiniMax-H3 for Mac {cur}（`{cur_commit}`），快速路徑，與 `--preset fast-24gb` 印出的指令完全相同"
        "（pDMD 兩步 LoRA、W8A8 DiT、草稿 pass、一步純音訊、響度正規化）。不開效能分析。{ours_new}",
        "- **vpipe**：[`{vshort}`]({vrepo}/tree/{vcommit})（{vlicense}），`vpipe` 命令列目標，CMake Release 建置。"
        "測試機沒有 Metal Toolchain，所以 Metal kernel 在執行時從內嵌原始碼編譯。圖：改自 vpipe 文件裡的 pi-H3 文生影片圖，"
        "Lakonik 的 pi-H3 1.5 兩步轉接器接在剪枝 int8 DiT 上（[每一項修改](data/vpipe-graphs/README.md)，英文）；只有輸出路徑由命令列指定。",
        "- **V、D 和 vpipe 附的圖差在哪**：[附的那張圖]({vrepo}/blob/{vcommit}/{gfile})是 {gw}×{gh}，用 {gs} 步的 pi-H3 {gr} "
        "轉接器。V 和 D 把尺寸、提示詞、種子換成這次的工作，轉接器和 `steps` 換成 vpipe 指南列出的 pi-H3 1.5 兩步版。附的圖沒有設 "
        "`i8_gemm`，所以 V 和 D 也沒開。[指南]({vrepo}/blob/{vcommit}/{guide})說這個開關在每個附的 pipeline 都是開的，在 M5 上"
        "關掉會比較慢。D8 有開（指南列為有損），所以在 M5 上，D8 是較接近的比較對象。",
        "- **工作**：[狐狸提示詞](../examples/int8-turbo-768x448/prompt.txt)，種子 {seed}，{w}×{h}，{frames} 幀、"
        "{fps} fps，含立體聲（環境聲與音樂，沒有語音，沒有人）。",
        "- **方法**：每組 {warm} 次暖機、{rounds} 次計時，各組逐輪交錯，每次都是新行程。牆鐘取 `/usr/bin/time -l` 從啟動到"
        "結束，含載入模型與 MP4 封裝；每支 MP4 都通過媒體檢查。表格列出每次的時間與中位數。",
        "- **場次**（{date}）：S1、S2、S3 沒有動 page cache；{later} 先讀兩邊的權重檔，並在每次執行前確認它們在 cache 裡。"
        "每個場次的規則都在執行前凍結。",
        "- **獨立驗證**：本頁 S1–S3 的每個數字，都由沒有跑這個測試的審核者從原始紀錄重算過（判定：通過，附帶的限制"
        "條件都寫在本頁）。S4：{s4}。{check_new}",
    ],
    "ours_new": (
        "S1–S4 我們用的就是它。S5 把它和 {ver} 的快速路徑一起計時：配方相同，[預設組合](optimizations.zh-TW.md#預設組合)多了幾個不改變輸出的開關。"
        "那一組跑的引擎程式碼和 commit `{commit}` 完全相同（原始碼摘要一致）；{ver} 的 tag 除了版本號，引擎程式碼和相依套件版本也都相同。"
    ),
    "check_new": "S5：{verdict}，見同一節的「怎麼讀 S5」。",
    "verdicts": {"verified": "通過", "verified with caveats": "通過，附帶限制"},
    "speed_head": "**主結果：{sid}**（{cache}）",
    "speed_earlier": "**先前各場次**（只在同一場次內比較）",
    "speed_cols": "| 場次 | 組 | 各次（秒） | 中位數 | 我們 ÷ 這組 |",
    "speed_cols4": "| 組 | 各次（秒） | 中位數 | {ver} ÷ 這組 |",
    "ratio_self": "—",
    "stage_intro": (
        "每組取三次的中位數，來自各自管線的日誌，所以兩邊的分界各依自己的定義。**去噪前**：從啟動到第一個去噪步（我們）"
        "或第一次前向（vpipe）。**去噪**：我們的草稿、純音訊、精修三步；vpipe 的兩次前向。**去噪後**：我們做 VAE 解碼、"
        "響度正規化與 MP4 封裝，日誌不分項；vpipe 的日誌沒有對應的標記（—），它的解碼時間列在表後。"
    ),
    "stage_cols": "| 場次 | 組 | 去噪前（秒） | 去噪（秒） | 去噪後到寫出 MP4（秒） |",
    "decode": (
        "- **vpipe 的解碼**：VAE {vae} 秒（V）；DWD 像素頭 {px} 秒（D）。D8S 用同一個像素頭，這個階段沒有開 int8 GEMM，"
        "而 vpipe 的 M5 配方有開；最多也只能省下這段解碼時間。"
    ),
    "te": (
        "- **只在同一場次內比較**。vpipe D 去噪前在 S1 花 {b1} 秒、在 S3 花 {b3} 秒、在 S4 花 {b4} 秒；它的文字編碼器階段在 S1 花 {te1} 秒、"
        "S3 花 {te3} 秒（S2、S3 裡 vpipe 每次都從磁碟讀 {read} GB）、S4 花 {te4} 秒。各場次開始時的 page cache 與記憶體狀態不同。"
    ),
    "split_pending": "- **S4，兩邊**：{pending}。",
    "split_new": "- **S5 沒有列在這裡**：它的資料檔只有整次執行的時間。上表我們的各列都是 {cur}。",
    "mem_intro": (
        "峰值記憶體 footprint 取自 `/usr/bin/time -l`（含 Metal 緩衝區），只算產生影片的那個行程。最大常駐記憶體（max RSS）"
        "是另一種量法，這裡不拿來比。"
    ),
    "mem_cols": "| 場次 | 組 | 各次（GB） | 中位數（GB） |",
    "mem_pending": "- **S4**：{pending}。",
    "det": [
        "- **我們**：{sess} 的 {n} 次暖機與計時都寫出同一支 MP4，SHA-256 `{sha}`。它和另一台 Mac 做出的"
        "[公開 24 GB M6 範例](../examples/m6-24gb-fox-fast/SHA256SUMS)逐位元組相同。{new}",
        "- **vpipe**：設定相同時，D、D8、D8L、D8S 每次的 MP4 檔都和其他次不同，有些只差在封裝。解碼後（影像加音訊），"
        "計時執行的結果是：{counts}。所以它的輸出落在少數幾種結果之間，而不是固定一種。",
    ],
    "q_runs": ["{sess}，{n} 次計時", "{sess}，各 {n} 次計時"],
    "q_cols": "| vpipe 組，對 vpipe D | 加了什麼 | 篩檢的執行 | 銳度，門檻 ≥ {smin} | 動作（光流），門檻 {mmin}–{mmax} | 閃爍，門檻 ≤ {fmax} |",
    "q_adds": {"D8": "int8 GEMM", "D8L": "int8 GEMM、Sol-Attn", "D8S": "int8 GEMM、Sol-Attn、SageAttention"},
    "count": "{arm} {n} 次裡 {d} 種（{sess}）",
    "count_join": "，",
    "and_sess": " 和 ",
    "pass": "通過", "fail": "**未過**", "to": " 至 ",
    "audio": "音訊：我們的路徑做響度正規化（這支片峰值 {pk} dBFS）；vpipe 的圖沒有（峰值 {vpk} dBFS）。這是 S1 計時各次較大聲那一聲道的取樣峰值。音量本來就不同。",
    "fair": [
        "- **讀磁碟**。S1 時 vpipe D 每次從磁碟讀約 {s1read} GB。S2、S3 時 vpipe 每次都讀 {read} GB，D 的文字編碼器階段從 "
        "{te1} 秒變成 {te3} 秒；S3 我們每次讀 {pread} GB。vpipe 讀 {thr} MiB 以上的權重張量時用不經快取的讀取"
        "（`F_NOCACHE`；較小的張量走 mapping）：位元組已在 page cache 時從快取讀，但不會回填快取，所以檔案一旦離開快取，每次啟動都重讀同樣的"
        "位元組。S1 時 vpipe D 的權重很可能在 page cache 裡，因為我們剛雜湊、下載過。這是依時序推論（S1 沒有駐留紀錄），"
        "而且不是每個檔都在快取：V 第三次計時讀了 {v3} GB。是什麼把檔案擠出快取，我們還沒查出；之後 vpipe 每次"
        "讀取裡至少有 {dup} GB 被讀了兩次，原因也還沒找到。從 S4 起，兩邊都控制 page cache。",
        "- **執行時編譯 kernel**。在 S1 之後另跑的診斷裡，系統 Metal 編譯快取已熱（計時時也是），vpipe 每個行程從原始碼編譯"
        " kernel 約 {warm} 秒（只算原始碼編譯，不含建立 pipeline state）；建置後第一個行程約 {cold} 秒。測試機做不出預先"
        "編譯的建置，所以沒有比較兩種建置的 kernel 速度。",
    ],
    "repro_ours": (
        "我們這邊：用本 repo 的 {ver}，權重照[安裝](install.zh-TW.md)下載。{sess} 我們的 {n} 次執行都寫出 SHA-256 `{sha}` 的"
        " MP4，和公開的 24 GB M6 範例是同一個檔案。{new}換一個 ffmpeg 或 MLX 建置，位元組可能不同："
    ),
    "repro_vpipe": (
        "vpipe：[`{vshort}`]({vrepo}/tree/{vcommit})，照它的 README 建置。我們跑的圖放在 "
        "[docs/data/vpipe-graphs](data/vpipe-graphs/)，改自 vpipe 附的圖（[每一項修改](data/vpipe-graphs/README.md)，英文）："
    ),
    "repro_graph": "- `{file}`（{arm}）：SHA-256 `{sha}`",
}

T["zh-CN"] = {
    "pending": "*待验证*",
    "verified_word": "通过，附带限制，见[速度](#速度)一节的“怎么读 S4”",
    "s": " 秒",
    "arm": {
        "N": "我们，{ver} 快速路径",
        "P": "我们，{cur} 快速路径",
        "V": "vpipe V：官方图改设置，VAE 解码",
        "D": "vpipe D：官方图改设置，DWD 像素头",
        "D8": "vpipe D8：D＋int8 GEMM ‡",
        "D8L": "vpipe D8L：D8＋Sol-Attn ‡",
        "D8S": "vpipe D8S：D8L＋SageAttention ‡",
    },
    "cache": {
        "s1": "vpipe D 每次从磁盘读约 {s1read} GB",
        "s2": "vpipe 每次都从磁盘读 {read} GB",
        "s3": "vpipe 每次都从磁盘读 {read} GB",
        "s4": "两边的权重文件先读进 page cache，每次运行前检查驻留",
    },
    "sess_note": "- **{sid}**：{text}",
    "s1_note": "- **S1 内**：vpipe V 第三次计时从磁盘读了 {v3} GB，是它最慢的一次；D 第一次计时比另外两次慢，原因未查明。这两次都不是中位数。"
    "我们自己的前两次计时从磁盘读了 {p1} 和 {p2} GB，第三次几乎没读（取自测量工具的进程计数器，没有第二份记录）；第三次反而最慢，所以看不出这些读取有明显影响。",
    "s5_note": (
        "- **怎么读 S5**：每次运行前，两边所有权重文件都在 page cache，所以不是冷启动。D 三次计时相差 {spread} 秒（中位数的 {pct}%），"
        "逐轮看，我们 ÷ D 是 {rr}。同一场次里，我们的原版命令是 {S} 秒，所以我们自己的原版 ÷ 快速是 {x}（[每次运行](fox-benchmark.md)，英文）。"
    ),
    "s5_caveat": (
        "- **S5 的时间和场次有关**：按 vpipe 自己的日志，它在 S5 运行时，其他进程占用 {oth} GB 内存（D 第三次是 {oth3} GB），S4 时是零；"
        "我们的记录没写是哪些进程。D8 在 S5 是 {d8} 秒，在 S4 是 {d8s4} 秒；{cur} 的快速路径是 {p} 秒和 {ps4} 秒；我们的原版命令在 S5 是 {S} 秒，"
        "在同一天的另一个场次是 {S0} 秒。如果拿之前两个场次的中位数相除（其中一个用的是较早构建的快速路径），原版 ÷ 快速会是 {x0}，不是 {x}；"
        "没有任何场次测到过那个比值。原因还不清楚，所以只在同一场次内比较。"
    ),
    "s4_note": (
        "- **怎么读 S4**：这是两边的最佳情况，所有权重文件都在 page cache。D 三次计时相差 {spread} 秒，所以对 D 的比值不如对 "
        "D8 的稳。{d8_first}S4 开始时的内存状态也不同（启动时约 {w} GB wired、"
        "{c} GB 文件缓存），所以它不是 S1、S2 或 S3 的状态。有一次 D8 在计时结束后，我们的测量工具停掉了一个残留进程。"
        "可能原因是我们自己的采样器在结束时还有一个列进程的调用没跑完（已在不用 GPU 的情况下复现，但那次运行本身没有记录到）；"
        "那次的各项计时与另两次 D8 一致。"
    ),
    "d8_first": "{sess} 的每一轮计时，D8 都比 {cur} 先跑完，快 {sec} 秒（{pct}%）。",
    "tie_note": (
        "- **D8 差距很小**：S2 时 vpipe 每次都从磁盘读 {read} GB，这对 vpipe 不利，所以我们 ÷ D8 ＝ {r} 可能是持平。S4 会在"
        "控制 page cache 的情况下重测两边。"
    ),
    "q_sep": "，",
    "lossy_note": "‡ vpipe 文档把这个开关列为需手动开启的有损加速模式。",
    "summary_scope": (
        "- **时间与内存数字的范围**：{chip}，{ram}；狐狸提示词，种子 {seed}，{w}×{h}，{frames} 帧；每组计时 {n} 次；不开性能分析；"
        "{steps}。我们的快速路径相对自己的原版命令是有损的；{lossy} 在 vpipe 文档里是有损模式。"
    ),
    "steps": (
        "我们做 {oe} 次视频评估（`--steps {so}`；第一次在 {draft} 草稿画布上）和 {ax} 步纯音频（`--audio-extra-steps {ax}`），vpipe 的图做 {sv} 次全尺寸评估"
    ),
    "lossy_join": ("、", "、"),
    "summary_new": (
        "- **主结果，S5，{ver}**（两边所有权重文件都在 page cache）：我们的快速路径 **{N} 秒**；我们从 vpipe 附带的图改成的两步 DWD 图，没开 int8 GEMM（D）"
        "**{D} 秒**，同一张图加上它的 int8 GEMM 开关（D8，有损）**{D8} 秒**。我们 ÷ vpipe：对 D 是 **{rD}**（D 三次计时相差 "
        "{spread} 秒），对 D8 是 **{rD8}**。在 M5 上，D8 是更接近的比较对象（见[设置](#设置)）。同一场次里，{cur} 的快速路径是 {P} 秒。"
    ),
    "summary_head_ok": (
        "- **S4，{cur}**（两边所有权重文件都在 page cache）：我们的快速路径 **{P} 秒**，D **{D} 秒**，D8 **{D8} 秒**。我们 ÷ vpipe："
        "对 D 是 **{rD}**（D 三次计时相差 {spread} 秒），对 D8 是 **{rD8}**。{d8_first}"
    ),
    "summary_head_pending": (
        "- **主结果，S4**（两边权重都留在 page cache）：{pending}。同一台 Mac 之前的几个场次（page cache 保持原状）："
        "对我们从 vpipe 附带的图改成、没开 int8 GEMM 的两步 DWD 图（D），我们 ÷ vpipe 是 **{s1rD}**（S1）和 **{s3rD}**（S3）；对加上 int8 GEMM 的同一张图"
        "（D8）是 **{s2rD8}**（S2）。S2、S3 时 vpipe 每次都从磁盘读 {read} GB，这对 vpipe 不利，所以对 D8 的结果可能其实是持平。"
    ),
    "summary_lossy": (
        "- **vpipe 的有损模式比 {cur} 快**。加上 Sol-Attn（D8L）和 SageAttention（D8S）后，vpipe 分别是 {D8L} 秒和 {D8S} 秒，"
        "同一场次（S3）{cur} 的快速路径是 {P} 秒：我们 ÷ vpipe ＝ **{rD8L}** 和 **{rD8S}**。{gates}"
    ),
    "lossy_new": "D8L 和 D8S 还没有和 {ver}（S5 是 {N} 秒）在同一场次计时过。不同场次的时间会差几个百分点，所以这些数字分不出三者谁先跑完。",
    "gate_names": {"sharpness": "锐度", "motion_flow": "动作", "flicker": "闪烁"},
    "gate_and": "和",
    "gate_fail": "{arm} 没过我们的{names}门槛",
    "gate_pass": "{arm} 三项都过",
    "gate_pending": "{arm}：{pending}",
    "gate_join": "；",
    "gates_wrap": "以 vpipe 自己的 D 输出为基准，{list}（一个提示词、一个种子）。",
    "summary_mem_pending": "- **峰值内存**：{pending}。",
    "summary_mem_ok": (
        "- **峰值内存 footprint（{sess}，每次计时）**：我们（{who}）{P} GB；vpipe 在这台 {ram} Mac 上 {V} GB。"
        "vpipe 按设计会用到空闲内存，所以这里的峰值不是它最少需要的量（见[峰值内存](#峰值内存)）。"
    ),
    "summary_det": (
        "- **每次都是同一个文件**。{sess} 我们的 {n} 次运行都写出同一个 MP4（SHA-256 `{sha}…`），也就是公开的"
        "[24 GB M6 示例](../examples/m6-24gb-fox-fast/SHA256SUMS)。{new}vpipe 每次的 MP4 都不一样；解码后，它的 D 在 {nD} 次"
        "里有 {dD} 种结果。"
    ),
    "same_new": "S5 里 {cur} 和 {ver} 的每次运行（含预热）写出的也是这个文件。",
    "summary_breadth": (
        "- **vpipe 覆盖的范围更广**：App 和网页界面、更小的 Mac、更高分辨率、ControlNet、LoRA 加载与训练、更长的视频、"
        "更多少步数适配器。见 [vpipe 领先的地方](#vpipe-领先的地方)。"
    ),
    "setup": [
        "- **Mac**：{chip}，{mem}，macOS {macos}。所有运行都在同一台。",
        "- **我们**：MiniMax-H3 for Mac {cur}（`{cur_commit}`），快速路径，与 `--preset fast-24gb` 打印的命令完全相同"
        "（pDMD 两步 LoRA、W8A8 DiT、草稿 pass、一步纯音频、响度归一化）。不开性能分析。{ours_new}",
        "- **vpipe**：[`{vshort}`]({vrepo}/tree/{vcommit})（{vlicense}），`vpipe` 命令行目标，CMake Release 构建。"
        "测试机没有 Metal Toolchain，所以 Metal kernel 在运行时从内嵌源码编译。图：改自 vpipe 文档里的 pi-H3 文生视频图，"
        "Lakonik 的 pi-H3 1.5 两步适配器接在剪枝 int8 DiT 上（[每一项修改](data/vpipe-graphs/README.md)，英文）；只有输出路径由命令行指定。",
        "- **V、D 和 vpipe 附带的图差在哪**：[附带的那张图]({vrepo}/blob/{vcommit}/{gfile})是 {gw}×{gh}，用 {gs} 步的 pi-H3 {gr} "
        "适配器。V 和 D 把尺寸、提示词、种子换成这次的任务，适配器和 `steps` 换成 vpipe 指南列出的 pi-H3 1.5 两步版。附带的图没有设 "
        "`i8_gemm`，所以 V 和 D 也没开。[指南]({vrepo}/blob/{vcommit}/{guide})说这个开关在每个附带的 pipeline 都是开的，在 M5 上"
        "关掉会更慢。D8 开了它（指南列为有损），所以在 M5 上，D8 是更接近的比较对象。",
        "- **任务**：[狐狸提示词](../examples/int8-turbo-768x448/prompt.txt)，种子 {seed}，{w}×{h}，{frames} 帧、"
        "{fps} fps，含立体声（环境声与音乐，没有语音，没有人）。",
        "- **方法**：每组 {warm} 次预热、{rounds} 次计时，各组逐轮交替，每次都是新进程。墙钟取 `/usr/bin/time -l` 从启动到"
        "结束，含加载模型与 MP4 封装；每个 MP4 都通过媒体检查。表格列出每次的时间与中位数。",
        "- **场次**（{date}）：S1、S2、S3 没有动 page cache；{later} 先读两边的权重文件，并在每次运行前确认它们在 cache 里。"
        "每个场次的规则都在运行前冻结。",
        "- **独立验证**：本页 S1–S3 的每个数字，都由没有跑这个测试的审核者从原始记录重算过（判定：通过，附带的限制"
        "条件都写在本页）。S4：{s4}。{check_new}",
    ],
    "ours_new": (
        "S1–S4 我们用的就是它。S5 把它和 {ver} 的快速路径一起计时：配方相同，[预设](optimizations.zh-CN.md#预设)多了几个不改变输出的开关。"
        "那一组跑的引擎代码和 commit `{commit}` 完全相同（源码摘要一致）；{ver} 的 tag 除了版本号，引擎代码和依赖版本也都相同。"
    ),
    "check_new": "S5：{verdict}，见同一节的“怎么读 S5”。",
    "verdicts": {"verified": "通过", "verified with caveats": "通过，附带限制"},
    "speed_head": "**主结果：{sid}**（{cache}）",
    "speed_earlier": "**之前各场次**（只在同一场次内比较）",
    "speed_cols": "| 场次 | 组 | 各次（秒） | 中位数 | 我们 ÷ 这组 |",
    "speed_cols4": "| 组 | 各次（秒） | 中位数 | {ver} ÷ 这组 |",
    "ratio_self": "—",
    "stage_intro": (
        "每组取三次的中位数，来自各自管线的日志，所以两边的分界各按自己的定义。**去噪前**：从启动到第一个去噪步（我们）"
        "或第一次前向（vpipe）。**去噪**：我们的草稿、纯音频、精修三步；vpipe 的两次前向。**去噪后**：我们做 VAE 解码、"
        "响度归一化与 MP4 封装，日志不分项；vpipe 的日志没有对应的标记（—），它的解码时间列在表后。"
    ),
    "stage_cols": "| 场次 | 组 | 去噪前（秒） | 去噪（秒） | 去噪后到写出 MP4（秒） |",
    "decode": (
        "- **vpipe 的解码**：VAE {vae} 秒（V）；DWD 像素头 {px} 秒（D）。D8S 用同一个像素头，这个阶段没有开 int8 GEMM，"
        "而 vpipe 的 M5 配方有开；最多也只能省下这段解码时间。"
    ),
    "te": (
        "- **只在同一场次内比较**。vpipe D 去噪前在 S1 花 {b1} 秒、在 S3 花 {b3} 秒、在 S4 花 {b4} 秒；它的文本编码器阶段在 S1 花 {te1} 秒、"
        "S3 花 {te3} 秒（S2、S3 里 vpipe 每次都从磁盘读 {read} GB）、S4 花 {te4} 秒。各场次开始时的 page cache 与内存状态不同。"
    ),
    "split_pending": "- **S4，两边**：{pending}。",
    "split_new": "- **S5 没有列在这里**：它的数据文件只有整次运行的时间。上表我们的各行都是 {cur}。",
    "mem_intro": (
        "峰值内存 footprint 取自 `/usr/bin/time -l`（含 Metal 缓冲区），只算生成视频的那个进程。最大常驻内存（max RSS）"
        "是另一种量法，这里不拿来比。"
    ),
    "mem_cols": "| 场次 | 组 | 各次（GB） | 中位数（GB） |",
    "mem_pending": "- **S4**：{pending}。",
    "det": [
        "- **我们**：{sess} 的 {n} 次预热与计时都写出同一个 MP4，SHA-256 `{sha}`。它和另一台 Mac 做出的"
        "[公开 24 GB M6 示例](../examples/m6-24gb-fox-fast/SHA256SUMS)逐字节相同。{new}",
        "- **vpipe**：设置相同时，D、D8、D8L、D8S 每次的 MP4 文件都和其他次不同，有些只差在封装。解码后（视频加音频），"
        "计时运行的结果是：{counts}。所以它的输出落在少数几种结果之间，而不是固定一种。",
    ],
    "q_runs": ["{sess}，{n} 次计时", "{sess}，各 {n} 次计时"],
    "q_cols": "| vpipe 组，对 vpipe D | 加了什么 | 筛查的运行 | 锐度，门槛 ≥ {smin} | 动作（光流），门槛 {mmin}–{mmax} | 闪烁，门槛 ≤ {fmax} |",
    "q_adds": {"D8": "int8 GEMM", "D8L": "int8 GEMM、Sol-Attn", "D8S": "int8 GEMM、Sol-Attn、SageAttention"},
    "count": "{arm} {n} 次里 {d} 种（{sess}）",
    "count_join": "，",
    "and_sess": " 和 ",
    "pass": "通过", "fail": "**未过**", "to": " 至 ",
    "audio": "音频：我们的路径做响度归一化（这段视频峰值 {pk} dBFS）；vpipe 的图没有（峰值 {vpk} dBFS）。这是 S1 计时各次较响那一声道的采样峰值。音量本来就不同。",
    "fair": [
        "- **读磁盘**。S1 时 vpipe D 每次从磁盘读约 {s1read} GB。S2、S3 时 vpipe 每次都读 {read} GB，D 的文本编码器阶段从 "
        "{te1} 秒变成 {te3} 秒；S3 我们每次读 {pread} GB。vpipe 读 {thr} MiB 以上的权重张量时用不经缓存的读取"
        "（`F_NOCACHE`；较小的张量走 mapping）：字节已在 page cache 时从缓存读，但不会回填缓存，所以文件一旦离开缓存，每次启动都重读同样的"
        "字节。S1 时 vpipe D 的权重很可能在 page cache 里，因为我们刚哈希、下载过。这是按时序推断（S1 没有驻留记录），"
        "而且不是每个文件都在缓存：V 第三次计时读了 {v3} GB。是什么把文件挤出缓存，我们还没查出；之后 vpipe 每次"
        "读取里至少有 {dup} GB 被读了两次，原因也还没找到。从 S4 起，两边都控制 page cache。",
        "- **运行时编译 kernel**。在 S1 之后另跑的诊断里，系统 Metal 编译缓存已热（计时时也是），vpipe 每个进程从源码编译"
        " kernel 约 {warm} 秒（只算源码编译，不含创建 pipeline state）；构建后第一个进程约 {cold} 秒。测试机做不出预先"
        "编译的构建，所以没有比较两种构建的 kernel 速度。",
    ],
    "repro_ours": (
        "我们这边：用本仓库的 {ver}，权重按[安装](install.zh-CN.md)下载。{sess} 我们的 {n} 次运行都写出 SHA-256 `{sha}` 的"
        " MP4，和公开的 24 GB M6 示例是同一个文件。{new}换一个 ffmpeg 或 MLX 构建，字节可能不同："
    ),
    "repro_vpipe": (
        "vpipe：[`{vshort}`]({vrepo}/tree/{vcommit})，按它的 README 构建。我们跑的图放在 "
        "[docs/data/vpipe-graphs](data/vpipe-graphs/)，改自 vpipe 附带的图（[每一项修改](data/vpipe-graphs/README.md)，英文）："
    ),
    "repro_graph": "- `{file}`（{arm}）：SHA-256 `{sha}`",
}

README_LINE = {  # the first page: two short sentences; everything else is on the full page
    "en": (
        "on one {chip} ({ram}; this prompt, one session, median of {n} runs each), our {ver} fast path (lossy) took {ours} s; "
        "our adaptation of vpipe's pi-H3 graph took {D} s without its int8 switch (D) and {D8} s with it (D8, the closer comparison "
        "on an M5; lossy per vpipe's docs). Weights and samplers differ, so the pictures do too: "
        "[method, memory and caveats](docs/compare-vpipe.md)."
    ),
    "zh-TW": (
        "在一台 {chip} 上（{ram}；同一個提示詞、同一場次，各跑 {n} 次取中位數），我們 {ver} 的快速路徑（有損）{ours} 秒；"
        "我們把 vpipe 的 pi-H3 圖改成這支影片的設定，不開 int8 開關（D）{D} 秒，打開（D8，在 M5 上是較接近的比較對象，vpipe 文件列為有損）"
        "{D8} 秒。兩邊的權重和取樣器不同，畫面也就不同："
        "[方法、記憶體與限制](docs/compare-vpipe.zh-TW.md)。"
    ),
    "zh-CN": (
        "在一台 {chip} 上（{ram}；同一个提示词、同一场次，各跑 {n} 次取中位数），我们 {ver} 的快速路径（有损）{ours} 秒；"
        "我们把 vpipe 的 pi-H3 图改成这个视频的设置，不开 int8 开关（D）{D} 秒，打开（D8，在 M5 上是更接近的比较对象，vpipe 文档列为有损）"
        "{D8} 秒。两边的权重和采样器不同，画面也就不同："
        "[方法、内存与限制](docs/compare-vpipe.zh-CN.md)。"
    ),
    "ja": (
        "{chip} 1 台（{ram}、同じプロンプト、同一セッション、各 {n} 回の中央値）で、このリポジトリの {ver} 高速パス（非可逆）は {ours} 秒、"
        "vpipe の pi-H3 グラフを私たちがこの動画に合わせて変更したものは int8 スイッチなし（D）で {D} 秒、ありでは {D8} 秒でした（D8：M5 ではこちらが"
        "より近い比較対象、vpipe の文書では非可逆）。重みとサンプラーが異なるため、映像も異なります："
        "[方法、メモリ、注意点](docs/compare-vpipe.md)（英語）。"
    ),
}
T["ja"] = {"pending": "*検証待ち*", "steps": ""}  # one README line, no page


# ---------------------------------------------------------------- page blocks


def evaluations(raw: dict, ours: dict) -> dict:
    """What each side runs per clip. `--steps` counts the points of our sigma grid, one more than its evaluations."""
    theirs = {raw["arms"][a]["video_evaluations"] for a in VPIPE_ARMS}
    if len(theirs) != 1:
        raise ValueError(f"vpipe arms with different evaluations: {theirs}")
    return dict(so=ours["steps"], oe=ours["video_evaluations"], draft=(ours["draft"] or "").replace("x", "×"),
                ax=ours["audio_only_steps"], sv=theirs.pop())


def scope(raw: dict, lang: str) -> dict:
    """What every number was measured on; the page, the README line and the charts all state it."""
    wl = raw["workload"]
    return dict(chip=raw["machine"]["chip"], ram=raw["machine"]["memory"], seed=wl["seed"], w=wl["width"], h=wl["height"],
                frames=wl["frames"], n=raw["method"]["timed_rounds_per_arm"],
                steps=T[lang]["steps"].format(**evaluations(raw, raw["arms"]["P"])))


class Render:
    def __init__(self, d: Data, lang: str):
        self.d, self.lang, self.t = d, lang, T[lang]

    def v(self, path: str, nd: int = 2) -> str:
        x = self.d.measure(path)
        return self.t["pending"] if x is None else frange(x, nd)

    def arm(self, a: str) -> str:
        return self.t["arm"][a].format(cur=self.d.cur, ver=self.d.ver)

    def new(self, key: str, **f) -> str:
        """A sentence about the release's own session; empty without one."""
        return self.t[key].format(cur=self.d.cur, ver=self.d.ver, **f) if self.d.ours == "N" else ""

    def same_new(self) -> str:
        return self.new("same_new") if self.d.raw["determinism"].get("same_in_s5") else ""

    def ours_sess(self) -> str:
        ss = self.d.raw["determinism"]["ours_sessions"]
        return f"{ss[0]}–{ss[-1]}" if len(ss) > 2 else self.t["and_sess"].join(ss)

    def cache(self, key: str) -> str:
        return self.t["cache"][key].format(read=self.v("reads.vpipe_s2_s3_per_run_gb"),
                                           s1read=self.v("reads.vpipe_s1_d_per_run_gb", 0))

    def head_ok(self) -> bool:
        s = self.d.raw["earlier_headline"]
        return all(self.d.ok(f"sessions.{s}.ratio_ours_over.{a}") for a in ("D", "D8"))

    def d8_first(self) -> str:
        """vpipe D8 against our older release, round by round, in the sessions where every D8 run beat every one of its runs."""
        where, sec, pct = [], [], []
        for sid in ("S4", "S5"):  # the page cache was controlled for both sides
            if sid not in self.d.sessions:
                continue
            ours, d8 = (self.d.measure(f"sessions.{sid}.arms.{a}.runs_s") for a in ("P", "D8"))
            if ours and d8 and max(d8) < min(ours):
                where.append(sid)
                sec += [x - y for x, y in zip(ours, d8)]
                pct += [100 * (x - y) / x for x, y in zip(ours, d8)]
        return self.t["d8_first"].format(cur=self.d.cur, sess=self.t["and_sess"].join(where), sec=frange([min(sec), max(sec)], 2),
                                         pct=frange([min(pct), max(pct)], 0)) if where else ""

    # -- blocks

    def summary(self) -> str:
        t, s = self.t, self.d.raw["earlier_headline"]
        first, last = t["lossy_join"]
        lossy = [a for a in VPIPE_ARMS if self.d.raw["arms"][a]["lossy_mode"]]
        out = [t["summary_scope"].format(lossy=first.join(lossy[:-1]) + last + lossy[-1], **scope(self.d.raw, self.lang))]
        if self.d.ours == "N":
            out.append(self.new("summary_new", **{a: self.v(f"sessions.S5.arms.{a}.median_s") for a in ("N", "P", "D", "D8")},
                                rD=self.v("sessions.S5.ratio_ours_over.D"), rD8=self.v("sessions.S5.ratio_ours_over.D8"),
                                spread=self.v("sessions.S5.d_runs_spread_s")))
        if self.head_ok():
            out.append(t["summary_head_ok"].format(
                cur=self.d.cur, P=self.v(f"sessions.{s}.arms.P.median_s"), D=self.v(f"sessions.{s}.arms.D.median_s"),
                D8=self.v(f"sessions.{s}.arms.D8.median_s"), rD=self.v(f"sessions.{s}.ratio_ours_over.D"),
                spread=self.v(f"sessions.{s}.d_runs_spread_s"), d8_first=self.d8_first(),
                rD8=self.v(f"sessions.{s}.ratio_ours_over.D8")))
        else:
            out.append(t["summary_head_pending"].format(
                pending=t["pending"], s1rD=self.v("sessions.S1.ratio_ours_over.D"),
                s3rD=self.v("sessions.S3.ratio_ours_over.D"), s2rD8=self.v("sessions.S2.ratio_ours_over.D8"),
                read=self.v("reads.vpipe_s2_s3_per_run_gb")))
        lossy_new = self.new("lossy_new", N=self.v("sessions.S5.arms.N.median_s")) if self.d.ours == "N" else ""
        out.append(t["summary_lossy"].format(
            cur=self.d.cur, D8L=self.v("sessions.S3.arms.D8L.median_s"), D8S=self.v("sessions.S3.arms.D8S.median_s"),
            P=self.v("sessions.S3.arms.P.median_s"), rD8L=self.v("sessions.S3.ratio_ours_over.D8L"),
            rD8S=self.v("sessions.S3.ratio_ours_over.D8S"), gates=self.gates_sentence()) + lossy_new)
        mem = self.mem_summary()
        out.append(mem)
        sha = self.d.measure("determinism.ours_mp4_sha256")
        out.append(t["summary_det"].format(n=self.v("determinism.ours_identical_runs", 0), sess=self.ours_sess(),
                                           sha=(sha or "")[:8] or t["pending"], new=self.same_new(),
                                           dD=self.v("determinism.vpipe_decoded.D.distinct_decoded", 0),
                                           nD=self.v("determinism.vpipe_decoded.D.timed_runs", 0)))
        out.append(t["summary_breadth"])
        return "\n".join(out)

    def mem_sessions(self) -> list:
        """The leading session once its memory is verified, else every earlier session whose memory is."""
        mem = self.d.raw["memory"]["sessions"]

        def done(sid):
            return all(m["median_gb"]["status"] == "verified" for m in mem[sid].values())

        s = self.d.sessions[0]
        return [s] if done(s) else [x for x in ("S1", "S2", "S3") if done(x)]

    def mem_summary(self) -> str:
        t = self.t
        sess = self.mem_sessions()
        if not sess:
            self.d.measure(f"memory.sessions.{self.d.sessions[0]}.P.median_gb")
            return t["summary_mem_pending"].format(pending=t["pending"])
        ours, theirs = [], []
        lead = self.d.ours if sess[0] == self.d.sessions[0] else "P"
        for sid in sess:
            for a in self.d.raw["memory"]["sessions"][sid]:
                v = self.d.measure(f"memory.sessions.{sid}.{a}.runs_gb")
                (theirs if a in VPIPE_ARMS else ours if a == lead else []).extend(v)
        label = sess[0] if len(sess) == 1 else f"{sess[0]}–{sess[-1]}"
        return t["summary_mem_ok"].format(sess=label, who=self.d.ver if lead == "N" else self.d.cur, P=frange([min(ours), max(ours)], 2),
                                          V=frange([min(theirs), max(theirs)], 2),
                                          ram=self.d.raw["machine"]["memory"])

    def setup(self) -> str:
        raw, t = self.d.raw, self.t
        wl, me = raw["workload"], raw["method"]
        for blk in (wl, me, raw["vpipe"]["shipped_graph"]):
            if blk["status"] != "verified":
                raise ValueError("workload, method and vpipe.shipped_graph must be verified to render")
        vc, graph = raw["vpipe"]["commit"], raw["vpipe"]["shipped_graph"]
        s4 = t["pending"] if raw["sessions"]["S4"]["status"] != "verified" else t["verified_word"]
        dates = sorted({x["date"] for x in raw["sessions"].values()})
        ours_new = check_new = ""
        if self.d.ours == "N":
            ours_new = self.new("ours_new", commit=raw["release"]["new"]["commit"][:7])
            check_new = self.new("check_new", verdict=t["verdicts"].get(raw["release"]["new"]["verdict"], t["pending"]))
        lines = [x.format(
            chip=raw["machine"]["chip"], mem=raw["machine"]["memory"], macos=raw["machine"]["macos"],
            cur=self.d.cur, cur_commit=raw["release"]["earlier_sessions"]["commit"], vshort=vc[:8], vcommit=vc,
            vrepo=raw["vpipe"]["repo"], vlicense=raw["vpipe"]["license"], seed=wl["seed"], w=wl["width"],
            h=wl["height"], frames=wl["frames"], fps=wl["fps"], warm=me["warmups_per_arm"],
            rounds=me["timed_rounds_per_arm"], date=", ".join(dates), s4=s4, ours_new=ours_new, check_new=check_new,
            later=t["and_sess"].join(sorted(set(self.d.sessions) - {"S1", "S2", "S3"})), gfile=graph["file"], gw=graph["width"],
            gh=graph["height"], gs=graph["steps"], gr=graph["adapter_release"], guide=graph["guide"]) for x in t["setup"]]
        return "\n".join(lines)

    def speed_rows(self, sid: str, with_session: bool) -> list:
        t, out = self.t, []
        sess = self.d.raw["sessions"][sid]
        for a in sess["arms"]:
            runs = self.d.measure(f"sessions.{sid}.arms.{a}.runs_s")
            runs_s = t["pending"] if runs is None else ", ".join(f2(x) for x in runs)
            med = self.v(f"sessions.{sid}.arms.{a}.median_s")
            med = med if med == t["pending"] else med + t["s"]
            ratio = self.v(f"sessions.{sid}.ratio_ours_over.{a}") if a in sess["ratio_ours_over"] else t["ratio_self"]
            cells = ([sid] if with_session else []) + [self.arm(a), runs_s, med, ratio]
            out.append("| " + " | ".join(cells) + " |")
        return out

    def speed(self) -> str:
        t = self.t
        lead, *rest = self.d.sessions
        head = [t["speed_head"].format(sid=lead, cache=self.cache(self.d.raw["sessions"][lead]["cache"])), ""]
        head += [t["speed_cols4"].format(ver=self.d.ver), "|---|---:|---:|---:|"]
        head += self.speed_rows(lead, False)
        earlier = ["", t["speed_earlier"], "", t["speed_cols"], "|---|---|---:|---:|---:|"]
        for sid in rest:
            earlier += self.speed_rows(sid, True)
        notes = [""] + self.s5_notes() + [t["sess_note"].format(sid=sid, text=self.cache(self.d.raw["sessions"][sid]["cache"]))
                                          for sid in rest]
        ours = self.d.measure("reads.ours_s1_first_two_gb")
        p1, p2 = [f2(x) for x in ours] if ours else [t["pending"]] * 2
        notes.append(t["s1_note"].format(v3=self.v("reads.vpipe_s1_v_round3_gb"), p1=p1, p2=p2))
        if self.head_ok():
            s4 = self.d.raw["earlier_headline"]
            notes.append(t["s4_note"].format(
                spread=self.v(f"sessions.{s4}.d_runs_spread_s"), d8_first=self.d8_first(),
                w=self.v(f"sessions.{s4}.memory_start_wired_gb", 1),
                c=self.v(f"sessions.{s4}.memory_start_file_cache_gb", 0)))
        if not self.head_ok():
            notes.append(t["tie_note"].format(read=self.v("reads.vpipe_s2_s3_per_run_gb"),
                                              r=self.v("sessions.S2.ratio_ours_over.D8")))
        return "\n".join(head + earlier + notes + ["", t["lossy_note"]])

    def s5_notes(self) -> list:
        if self.d.ours != "N":
            return []
        s5 = {k: self.v(f"sessions.S5.{p}", nd) for k, p, nd in (
            ("spread", "d_runs_spread_s", 2), ("pct", "d_runs_spread_pct", 0), ("rr", "ratio_by_round_over_d", 2),
            ("S", "stock_median_s", 2), ("x", "stock_over_fast", 2), ("d8", "arms.D8.median_s", 2), ("p", "arms.P.median_s", 2))}
        out = [self.new("s5_note", **s5)]
        if "release_caveats" in self.d.raw:
            out.append(self.new("s5_caveat", oth=self.v("release_caveats.other_processes_gb", 1),
                                oth3=self.v("release_caveats.other_processes_d_round3_gb", 1),
                                S0=self.v("release_caveats.stock_other_session_s"), x0=self.v("release_caveats.stock_over_fast_two_sessions"),
                                d8s4=self.v("sessions.S4.arms.D8.median_s"), ps4=self.v("sessions.S4.arms.P.median_s"), **s5))
        return out

    def memory(self) -> str:
        t = self.t
        mem = self.d.raw["memory"]["sessions"]
        rows = []
        for sid in self.d.sessions:
            for a, mm in mem[sid].items():
                if mm["median_gb"]["status"] != "verified":
                    continue
                runs = self.d.measure(f"memory.sessions.{sid}.{a}.runs_gb")
                rows.append(f"| {sid} | {self.arm(a)} | {', '.join(f2(x) for x in runs)} | "
                            f"{self.v(f'memory.sessions.{sid}.{a}.median_gb')} |")
        out = [t["mem_intro"], ""]
        if rows:
            out += [t["mem_cols"], "|---|---|---:|---:|"] + rows
        s4 = mem["S4"]
        if any(m["median_gb"]["status"] != "verified" for m in s4.values()):
            for a in s4:
                self.d.measure(f"memory.sessions.S4.{a}.median_gb")
            out += ["", t["mem_pending"].format(pending=t["pending"])]
        return "\n".join(out)

    def stage_cells(self, sid: str, a: str) -> list:
        row = self.d.raw["stages"]["split_s"][sid][a]
        cells = []
        for k, nd in (("before", 1), ("denoise", 1), ("after", 1)):
            cells.append(self.v(f"stages.split_s.{sid}.{a}.{k}", nd) if k in row else self.t["ratio_self"])
        return cells

    def stages(self) -> str:
        t = self.t
        split = self.d.raw["stages"]["split_s"]

        def done(sid):
            return all(m["status"] == "verified" for row in split[sid].values() for m in row.values())

        sids = [x for x in self.d.sessions if x in split and done(x)]
        lines = [t["stage_intro"].format(n=self.d.raw["method"]["timed_rounds_per_arm"]), ""]
        if sids:
            lines += [t["stage_cols"], "|---|---|---:|---:|---:|"]
            for sid in sids:
                for a in split[sid]:
                    lines.append("| " + " | ".join([sid, self.arm(a)] + self.stage_cells(sid, a)) + " |")
            lines.append("")
        lines += [
            t["decode"].format(vae=self.v("stages.vpipe_decode_s.V_vae_S1", 1),
                               px=self.v("stages.vpipe_decode_s.D_pixel_head_S1", 1)),
            t["te"].format(b1=self.v("stages.split_s.S1.D.before", 1), b3=self.v("stages.split_s.S3.D.before", 1),
                           b4=self.v("stages.split_s.S4.D.before", 1),
                           te1=self.v("reads.d_text_encoder_s1_s"), te3=self.v("reads.d_text_encoder_s3_s"),
                           te4=self.v("reads.d_text_encoder_s4_s"),
                           read=self.v("reads.vpipe_s2_s3_per_run_gb")),
        ]
        if not done("S4"):
            for a in split["S4"]:
                for k in split["S4"][a]:
                    self.d.measure(f"stages.split_s.S4.{a}.{k}")
            lines.append(t["split_pending"].format(pending=t["pending"]))
        if self.d.ours == "N":
            lines.append(self.new("split_new"))
        return "\n".join(lines)

    def determinism(self) -> str:
        t = self.t
        sha = self.d.measure("determinism.ours_mp4_sha256")
        self.d.measure("determinism.vpipe_mp4_all_differ")
        counts = []
        for a, c in self.d.raw["determinism"]["vpipe_decoded"].items():
            counts.append(t["count"].format(
                arm=a, d=self.v(f"determinism.vpipe_decoded.{a}.distinct_decoded", 0),
                n=self.v(f"determinism.vpipe_decoded.{a}.timed_runs", 0), sess=t["and_sess"].join(c["sessions"])))
        return "\n".join([
            t["det"][0].format(n=self.v("determinism.ours_identical_runs", 0), sha=sha or t["pending"],
                               sess=self.ours_sess(), new=self.same_new()),
            t["det"][1].format(counts=t["count_join"].join(counts)),
        ])

    def failed_gates(self, a: str):
        """Gate keys arm a failed against vpipe D, or None while any of its three values is pending."""
        g = self.d.measure("quality.gates")
        out = []
        for key in ("sharpness", "motion_flow", "flicker"):
            x = self.d.measure(f"quality.arms.{a}.{key}")
            if x is None or g is None:
                return None
            lo, hi = (x[0], x[1]) if isinstance(x, list) else (x, x)
            bad = {"sharpness": lo < g["sharpness_min"], "flicker": hi > g["flicker_max"],
                   "motion_flow": lo < g["motion_min"] or hi > g["motion_max"]}[key]
            if bad:
                out.append(key)
        return out

    def gates_sentence(self) -> str:
        t = self.t
        parts = []
        for a in ("D8L", "D8S", "D8"):
            f = self.failed_gates(a)
            if f is None:
                parts.append(t["gate_pending"].format(arm=a, pending=t["pending"]))
            elif f:
                parts.append(t["gate_fail"].format(arm=a, names=t["gate_and"].join(t["gate_names"][k] for k in f),
                                                   pl="s" if len(f) > 1 else ""))
            else:
                parts.append(t["gate_pass"].format(arm=a))
        return t["gates_wrap"].format(list=t["gate_join"].join(parts))

    def quality(self) -> str:
        t = self.t
        g = self.d.measure("quality.gates")
        if g is None:
            raise ValueError("quality gates must be verified")
        cols = t["q_cols"].format(smin=fnum(g["sharpness_min"], 1), mmin=fnum(g["motion_min"], 1),
                                  mmax=fnum(g["motion_max"], 0), fmax=fnum(g["flicker_max"], 1))
        rows = [cols, "|---|---|---|---:|---:|---:|"]
        n = self.d.raw["method"]["timed_rounds_per_arm"]
        for a in ("D8", "D8L", "D8S"):
            ss = screened_sessions(self.d, a)
            runs = t["q_runs"][len(ss) > 1].format(sess=t["and_sess"].join(ss), n=n)
            cells = [f"{a}", t["q_adds"][a], runs]
            for key, test in (("sharpness", lambda x: x[0] >= g["sharpness_min"] if isinstance(x, list) else x >= g["sharpness_min"]),
                              ("motion_flow", lambda x: all(g["motion_min"] <= y <= g["motion_max"] for y in (x if isinstance(x, list) else [x]))),
                              ("flicker", lambda x: (x[1] if isinstance(x, list) else x) <= g["flicker_max"])):
                path = f"quality.arms.{a}.{key}"
                x = self.d.measure(path)
                if x is None:
                    cells.append(t["pending"])
                else:
                    nd = 2 if key == "motion_flow" else 3
                    cells.append(frange(x, nd) + t["q_sep"] + (t["pass"] if test(x) else t["fail"]))
            rows.append("| " + " | ".join(cells) + " |")
        pk = self.v("quality.audio_peak_dbfs.ours", 1)
        vp = self.d.measure("quality.audio_peak_dbfs.vpipe")
        vpk = t["pending"] if vp is None else t["to"].join(fnum(x, 1) for x in vp)
        return "\n".join(rows + ["", t["audio"].format(pk=pk, vpk=vpk)])

    def fairness(self) -> str:
        t = self.t
        f = dict(s1read=self.v("reads.vpipe_s1_d_per_run_gb", 0), read=self.v("reads.vpipe_s2_s3_per_run_gb"),
                 te1=self.v("reads.d_text_encoder_s1_s"), te3=self.v("reads.d_text_encoder_s3_s"),
                 pread=self.v("reads.ours_s3_per_run_gb", 0), warm=self.v("runtime_compile.warm_per_process_s"),
                 cold=self.v("runtime_compile.cold_first_process_s", 1),
                 thr=self.v("reads.vpipe_uncached_min_tensor_mib", 0), v3=self.v("reads.vpipe_s1_v_round3_gb"),
                 dup=self.v("reads.vpipe_reread_at_least_gb"))
        return "\n".join(x.format(**f) for x in t["fair"])

    def reproduce(self) -> str:
        t, raw = self.t, self.d.raw
        sha = self.d.measure("determinism.ours_mp4_sha256") or t["pending"]
        vc = raw["vpipe"]["commit"]
        lines = [t["repro_ours"].format(ver=self.d.ver, sha=sha, n=self.v("determinism.ours_identical_runs", 0),
                                        sess=self.ours_sess(), new=self.same_new()),
                 "", "```bash",
                 'python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb '
                 "--output out/fox-fast.mp4", "shasum -a 256 out/fox-fast.mp4", "```", "",
                 t["repro_vpipe"].format(vshort=vc[:8], vcommit=vc, vrepo=raw["vpipe"]["repo"]), ""]
        for a in VPIPE_ARMS:
            arm = raw["arms"][a]
            lines.append(t["repro_graph"].format(file=arm["graph"], arm=a, sha=arm["graph_sha256"]))
        lines += ["", "```bash", "vpipe --launch D.plan.json --stage-cfg save-video::output_url=out.mp4", "```"]
        return "\n".join(lines)

    def readme(self) -> str:
        s = self.d.sessions[0]
        return README_LINE[self.lang].format(ver=self.d.ver, ours=self.v(f"sessions.{s}.arms.{self.d.ours}.median_s"),
                                             D=self.v(f"sessions.{s}.arms.D.median_s"), D8=self.v(f"sessions.{s}.arms.D8.median_s"),
                                             **scope(self.d.raw, self.lang))

    def blocks(self) -> dict:
        return {"summary": self.summary(), "setup": self.setup(), "speed": self.speed(), "memory": self.memory(),
                "stages": self.stages(), "determinism": self.determinism(), "quality": self.quality(),
                "fairness": self.fairness(), "reproduce": self.reproduce()}


BLOCK = re.compile(r"(<!-- gen:([\w-]+) -->)(.*?)(<!-- /gen:\2 -->)", re.S)


def fill_text(text: str, blocks: dict, inline: bool = False) -> tuple[str, set]:
    seen = set()

    def sub(mo):
        name = mo.group(2)
        if name not in blocks:
            raise KeyError(f"unknown block {name}")
        seen.add(name)
        body = blocks[name] if inline else "\n" + blocks[name] + "\n"
        return mo.group(1) + body + mo.group(4)

    return BLOCK.sub(sub, text), seen


# ---------------------------------------------------------------- the next release (a file of its own)

# The release's one session: stock, the earlier release's fast path, the new release's fast path, vpipe D and D8.
RELEASE_ARMS = ("S", "P", "N", "D", "D8")
VERSION = re.compile(r"v\d+\.\d+\.\d+")
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
VERDICTS = ("verified", "verified with caveats")  # of the non-author check; its own text stays in the internal file
FAST_COMMAND = "--preset fast-24gb"
UNITS = {"runs_s": "s", "peak_footprint_gb": "GB"}


def keys(*names: str, **nested: dict) -> dict:
    return {**dict.fromkeys(names), **nested}


MEASURE_SHAPE = keys("value", "unit", "source", "verify", "status")
RELEASE_ARM_SHAPE = keys("name", "commit", "source_digest", "command", "steps", "video_evaluations", "draft", "audio_only_steps",
                         "mp4_sha256", "wav_sha256")
RELEASE_SHAPE = keys(  # every key the file may and must have; None is a plain value
    "schema_version", "about", "release", "checked_sha256",
    machine=keys("chip", "memory", "macos", "python", "mlx"),
    workload=keys("prompt_file", "seed", "width", "height", "frames", "fps", "requested_s"),
    method=keys("warmups_per_arm", "timed_rounds_per_arm", "profiler", "clock", "order"),
    sources=keys(records=keys("what", "sha256"), arms=keys("what", "sha256"), verify=keys("what", "verdict", "sha256")),
    arms={a: RELEASE_ARM_SHAPE for a in ("S", "P", "N")},
    session=keys("date", "cache", "vpipe_commit", "order",
                 arms={a: keys(runs_s=MEASURE_SHAPE, peak_footprint_gb=MEASURE_SHAPE) for a in RELEASE_ARMS}))


def check_shape(node, shape: dict, path: str = "") -> list:
    """Unknown and missing keys, at every level: nothing unreviewed rides along under a key no page shows."""
    if not isinstance(node, dict):
        return [f"{path.rstrip('.')}: not an object"]
    bad = [f"{path}{k}: unknown key" for k in node if k not in shape]
    bad += [f"{path}{k}: missing" for k in shape if k not in node]
    for k, sub in shape.items():
        if k in node and sub is not None:
            bad += check_shape(node[k], sub, f"{path}{k}.")
        elif isinstance(node.get(k), dict) or isinstance(node.get(k), list) and any(isinstance(x, (dict, list)) for x in node[k]):
            bad.append(f"{path}{k}: an object where a plain value belongs")
    return bad


def whole(x, least: int) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= least


def check_values(rel: dict) -> list:
    """Types, units and impossible numbers, before anything computes with them."""
    bad = []
    if not whole(rel["method"]["timed_rounds_per_arm"], 1):
        bad.append("method.timed_rounds_per_arm: not a count")
    for a, arm in rel["arms"].items():
        bad += [f"arms.{a}.{k}: not a count" for k, least in (("steps", 1), ("video_evaluations", 1), ("audio_only_steps", 0))
                if not whole(arm[k], least)]
        bad += [f"arms.{a}.{k}: not a SHA-256" for k in ("mp4_sha256", "wav_sha256") if not SHA256.fullmatch(str(arm[k]))]
        bad += [f"arms.{a}.{k}: not a {what}" for k, form, what in (("commit", COMMIT, "full commit"), ("source_digest", SHA256, "SHA-256"))
                if arm[k] is not None and not form.fullmatch(str(arm[k]))]
        if arm["draft"] is not None and not re.fullmatch(r"\d+x\d+", str(arm["draft"])):
            bad.append(f"arms.{a}.draft: not a size")
    order = rel["session"]["order"]
    if not isinstance(order, list) or not all(isinstance(x, str) for x in order):
        bad.append("session.order: not a list of arm names")
    for path, m in walk_measures(rel["session"]):
        v = m["value"]
        if not all(isinstance(m[k], str) for k in ("unit", "source", "verify", "status")):
            bad.append(f"session.{path}: unit, source, verify and status are words")
        elif m["unit"] != UNITS[path.rsplit(".", 1)[-1]]:
            bad.append(f"session.{path}: unit {m['unit']!r}")
        if v is not None and not (isinstance(v, list) and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x < 1e6 for x in v)):
            bad.append(f"session.{path}: {v!r} is not a list of positive numbers")
    return bad


def checked_sha256(rel: dict) -> str:
    """Of the whole file but this hash: the reviewer's check is tied to these runs, footprints, steps and commands."""
    return hashlib.sha256(json.dumps({k: v for k, v in rel.items() if k != "checked_sha256"},
                                     sort_keys=True).encode()).hexdigest()


def release_verified(rel: dict) -> bool:
    """Every run and every footprint of the session, not only the ones a headline uses."""
    return all(m["status"] == "verified" for _, m in walk_measures(rel["session"]))


def check_release(rel: dict, raw: dict, published: bool) -> list:
    """Problems with the next release's file. published: it sits in docs/data, so it must name a release that is out."""
    bad = check_shape(rel, RELEASE_SHAPE) or check_values(rel)
    if bad:
        return bad
    bad = check_measures(rel)
    ver, cur, sess = rel["release"], raw["release"]["earlier_sessions"], rel["session"]
    if published and not (isinstance(ver, str) and VERSION.fullmatch(ver)):
        bad.append(f"release is {ver!r}: this file belongs outside the repository until --next-release takes it in")
    if not published and ver is not None:
        bad.append("release must be null in a staged file; --next-release sets it")
    if ver == cur["version"]:
        bad.append(f"{ver} is already the release the page compares; this file is for the next one")
    n = rel["method"]["timed_rounds_per_arm"]
    if n < 3:
        bad.append(f"{n} timed runs per arm: the pages promise at least three")
    if rel["method"]["profiler"] is not False:
        bad.append("method.profiler must be false: the pages say the profiler was off")
    for path, m in walk_measures(sess):
        if m["value"] is not None and (not isinstance(m["value"], list) or len(m["value"]) != n):
            bad.append(f"session.{path}: {m['value']} is not {n} runs, which is what method says")
    if release_verified(rel):
        if rel["checked_sha256"] != checked_sha256(rel):
            bad.append("checked_sha256: this is not the file the reviewer's check was recorded for")
        if rel["sources"]["verify"]["verdict"] not in VERDICTS:
            bad.append(f"sources.verify.verdict is {rel['sources']['verify']['verdict']!r}, not one of {VERDICTS}")
        names = ("stock", f"{cur['version']} fast", "new fast", "vpipe D", "vpipe D8")
        if set(sess["order"]) != set(names) or any(sess["order"].count(x) != n for x in names):
            bad.append(f"session.order: not every arm {n} times, by its fixed name")
        bad += [f"sources.{k}: verified runs need its sha256" for k, x in rel["sources"].items()
                if not SHA256.fullmatch(str(x["sha256"]))]
        printed = {"session.date": (sess["date"], r"\d{4}-\d\d-\d\d"),
                   **{f"machine.{k}": (rel["machine"][k], r"\d+(\.\d+)+") for k in ("macos", "python", "mlx")}}
        bad += [f"{k}: {v!r} is not what the page prints there" for k, (v, form) in printed.items()
                if not re.fullmatch(form, str(v))]
    elif published:
        bad.append("session: not every run and footprint is verified, so it cannot be published")
    bad += [f"machine.{k} is missing" for k, v in rel["machine"].items() if not v]
    bad += [f"machine.{k} is not the page's Mac" for k in ("chip", "memory") if rel["machine"][k] != raw["machine"][k]]
    for k in ("seed", "width", "height", "frames", "fps"):
        if rel["workload"][k] != raw["workload"][k]:
            bad.append(f"workload.{k} differs from the page's")
    if sess["vpipe_commit"] != raw["vpipe"]["commit"]:
        bad.append("the session ran another vpipe commit than the page describes")
    if sess["cache"] != "s4":
        bad.append("the session must control the page cache as S4 did (cache: s4)")
    for a in ("S", "P"):
        if not str(rel["arms"][a]["commit"]).startswith(cur["commit"]):
            bad.append(f"arm {a} did not run {cur['version']}")
    for a in ("P", "N"):  # the pages print it
        if rel["arms"][a]["command"] != FAST_COMMAND:
            bad.append(f"arms.{a}.command is not {FAST_COMMAND!r}")
        bad += [f"arms.{a}.{k}: {rel['arms'][a][k]!r}, but the page's fast path has {raw['arms']['P'][k]!r}"
                for k in ("steps", "draft", "audio_only_steps") if rel["arms"][a][k] != raw["arms"]["P"][k]]
    for a, arm in rel["arms"].items():  # --steps counts the sigma points, one more than the evaluations between them
        if arm["video_evaluations"] != arm["steps"] - 1:
            bad.append(f"arms.{a}: --steps {arm['steps']} does not give {arm['video_evaluations']} video evaluations")
    if release_verified(rel):
        bad += [f"arms.{a}.{k}: missing, so nobody could check which code ran" for a, arm in rel["arms"].items()
                for k in ("commit", "source_digest") if not arm[k]]
    return bad


def git_out(*args: str) -> str | None:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return r.stdout.decode() if r.returncode == 0 else None


def source_digest(rev: str) -> str | None:
    """SHA-256 over every .py file in scripts and minimax_h3_mlx at a commit, sorted by path: the path, a NUL byte, the
    file's bytes. The timing harness hashes the folder it runs in the same way. None without such a commit or such files."""
    names = git_out("ls-tree", "-r", "-z", "--name-only", rev, "--", "scripts", "minimax_h3_mlx") or ""
    paths = sorted(PurePosixPath(x) for x in names.split("\0") if x.endswith(".py"))
    if not paths:
        return None
    blobs = subprocess.run(["git", "-C", str(ROOT), "cat-file", "--batch"], input="".join(f"{rev}:{p}\n" for p in paths).encode(),
                           capture_output=True, check=True).stdout
    h, at = hashlib.sha256(), 0
    for p in paths:  # "<object> blob <size>", the bytes, a newline
        start = blobs.index(b"\n", at) + 1
        end = start + int(blobs[at:start].split()[2])
        h.update(str(p).encode() + b"\0" + blobs[start:end])
        at = end + 1
    return h.hexdigest()


def tag_exists(ver: str) -> bool:
    return git_out("rev-parse", "--verify", "--quiet", f"refs/tags/{ver}^{{commit}}") is not None


def init_without_version(text: str) -> str:
    return re.sub(r'(?m)^__version__ = "[^"\n]*"$', "", text, count=1)


def toml(text: str) -> dict:
    import tomllib  # Python 3.11; only --next-release needs it, and main() checks the version first
    return tomllib.loads(text)


def project_pins(text: str) -> list:
    p = toml(text)
    return [p["project"].get(k) for k in ("requires-python", "dependencies", "optional-dependencies")] + \
        [p.get("dependency-groups"), p.get("tool", {}).get("uv")]


def requirement_pins(text: str) -> list:
    return [x for x in (re.sub(r"(^|\s)#.*", "", line).strip() for line in text.splitlines()) if x]


def locked_pins(text: str) -> dict:
    lock = toml(text)
    for p in lock["package"]:
        if p["source"] == {"editable": "."}:  # this project's own entry: its version is the release's
            p.pop("version", None)
    return lock


def same_engine(commit: str, ver: str) -> bool:
    """The engine code and the dependency pins at the measured commit are the tagged ones, the version string aside."""
    tag = f"refs/tags/{ver}"
    if git_out("diff", "--quiet", commit, tag, "--", "minimax_h3_mlx", "scripts/generate.py",
               ":(exclude)minimax_h3_mlx/__init__.py") is None:
        return False
    for path, read in (("minimax_h3_mlx/__init__.py", init_without_version), ("pyproject.toml", project_pins),
                       ("requirements.txt", requirement_pins), ("uv.lock", locked_pins)):
        a, b = git_out("show", f"{commit}:{path}"), git_out("show", f"{tag}:{path}")
        if a is None or b is None or read(a) != read(b):
            return False
    return True


def history_problems(rel: dict, cur: str) -> list:
    """Whether a reader can check which code ran: each commit is in its release's history and has the recorded digest."""
    bad = []
    for a, arm in rel["arms"].items():
        ver, commit = rel["release"] if a == "N" else cur, arm["commit"]
        if git_out("merge-base", "--is-ancestor", commit, f"refs/tags/{ver}") is None:
            bad.append(f"arms.{a}.commit {commit[:12]} is not in {ver}'s history, or not in this clone "
                       "(git fetch --unshallow --tags)")
        elif source_digest(commit) != arm["source_digest"]:
            bad.append(f"arms.{a}.source_digest is not the digest of commit {commit[:12]}")
    return bad


def release_problems(rel: dict, raw: dict) -> list:
    """Why the file in docs/data may not reach a page. render_all asks, and every mode renders before it writes."""
    bad = check_release(rel, raw, published=True)
    if not bad and not tag_exists(rel["release"]):
        bad.append(f"tag {rel['release']} does not exist here")
    bad = bad or history_problems(rel, raw["release"]["earlier_sessions"]["version"])
    return [f"{RELEASE_DATA.name}: {x}" for x in bad]


def take_release(ver: str, staged: dict, raw: dict) -> dict:
    """The staged file as it goes into docs/data, or SystemExit with every reason it may not."""
    if not VERSION.fullmatch(ver):
        raise SystemExit(f"{ver!r} is not a version tag like v0.3.0")
    if not tag_exists(ver):
        raise SystemExit(f"tag {ver} does not exist here: its numbers are published only after the release")
    bad = check_release(staged, raw, published=False)
    rel = copy.deepcopy(staged)
    if not bad:
        commit, old = rel["arms"]["N"]["commit"], raw["release"]["earlier_sessions"]["version"]
        rel["release"] = ver
        for a, v in (("P", old), ("N", ver)):
            rel["arms"][a]["name"] = f"{v}'s fast path, lossy relative to stock"
        rel["about"] = (f"{ver}'s fast path (N, 'new fast' in the order), the stock command (S), {old}'s fast path (P) "
                        "and vpipe (D, D8) on one Mac in one session: S5 of docs/compare-vpipe.md. Runs only: medians, ranges and "
                        "ratios are computed by scripts/make_compare_vpipe.py. commit: a public commit whose source digest is the one recorded for that arm.")
        rel["checked_sha256"] = checked_sha256(rel)  # the hash follows these edits
        bad = release_problems(rel, raw)
        if not bad and not same_engine(commit, ver):
            bad.append(f"arm N ran the code of {commit[:12]}, and its engine code or dependency pins are not {ver}'s: "
                       "measure the released build")
    if bad:
        raise SystemExit("not published:\n" + "\n".join(bad))
    return rel


def with_release(raw: dict, rel: dict) -> dict:
    """The data plus the release's session: its runs as S5, its fast path as arm N. Everything but the runs is computed here."""
    out, arms = copy.deepcopy(raw), rel["session"]["arms"]
    t = {a: arm["runs_s"] for a, arm in arms.items()}
    shown = ("N", "P", "D", "D8")

    def m(f, *of):
        ok = all(x["status"] == "verified" for x in of)
        return {"value": f(*(x["value"] for x in of)) if ok else None, "status": "verified" if ok else "pending"}

    def ratio(x, y):
        return statistics.median(x) / statistics.median(y)

    def by_round(x, y):  # both lists are in round order
        r = [a / b for a, b in zip(x, y)]
        return [min(r), max(r)]
    out["sessions"]["S5"] = {
        "date": rel["session"]["date"], "cache": rel["session"]["cache"], "status": "verified" if release_verified(rel) else "pending",
        "arms": {a: {"runs_s": m(list, t[a]), "median_s": m(statistics.median, t[a])} for a in shown},
        "ratio_ours_over": {a: m(ratio, t["N"], t[a]) for a in shown[1:]},
        "ratio_by_round_over_d": m(by_round, t["N"], t["D"]),
        "d_runs_spread_s": m(lambda x: max(x) - min(x), t["D"]),
        "d_runs_spread_pct": m(lambda x: 100 * (max(x) - min(x)) / statistics.median(x), t["D"]),
        "stock_median_s": m(statistics.median, t["S"]), "stock_over_fast": m(ratio, t["S"], t["N"])}
    out["memory"]["sessions"]["S5"] = {a: {"runs_gb": m(list, arms[a]["peak_footprint_gb"]),
                                           "median_gb": m(statistics.median, arms[a]["peak_footprint_gb"])} for a in shown}
    out["arms"]["N"] = raw["arms"]["P"]  # check_release: the same steps, draft and audio-only step
    out["release"]["new"] = {"version": rel["release"] or "vNEXT", "commit": rel["arms"]["N"]["commit"] or "?",
                             "verdict": rel["sources"]["verify"]["verdict"]}
    out["determinism"]["same_in_s5"] = {rel["arms"][a]["mp4_sha256"] for a in "PN"} == {raw["determinism"]["ours_mp4_sha256"]["value"]}
    if raw["sources"].get("verify-s5", {}).get("sha256") != rel["sources"]["verify"]["sha256"]:
        out.pop("release_caveats", None)  # another session's review
    return out


def release_fox(rel, d: Data) -> str:
    """What docs/fox-benchmark.md adds below its own table on this session: vpipe, the order, the hashes, the code."""
    if not rel:
        return ""
    ver, cur, arms, med = rel["release"] or "vNEXT", d.cur, rel["arms"], {}
    for a in ("D", "D8"):
        runs = rel["session"]["arms"][a]["runs_s"]
        med[a] = f2(statistics.median(runs["value"])) if runs["status"] == "verified" else "?"
    name = {"stock": "stock", f"{cur} fast": f"{cur} preset", "new fast": f"{ver} preset"}
    rows = [f"| {who} | `{arms[a]['mp4_sha256'][:16]}…` | `{arms[a]['wav_sha256'][:16]}…` |"
            for a, who in (("S", "stock"), ("P", f"{cur} preset"), ("N", f"{ver} preset"))]
    return "\n".join([
        "### More on the M5 Ultra session", "",
        f"- **vpipe in the same rotation:** the two commands of another engine were [vpipe]({d.raw['vpipe']['repo']})'s D, median "
        f"{med['D']} s, and D8, {med['D8']} s (lossy per vpipe's docs). It uses other weights and another sampler, so its pictures "
        "differ. Method, memory and caveats: session S5 of the [vpipe comparison](compare-vpipe.md).",
        f"- **Order after the warm-ups:** {', '.join(name.get(x, x) for x in rel['session']['order'])}.",
        "- **Caches:** each preset built its own caches on disk in its warm-up (video VAE parameters, AdaLN); the stock command uses "
        f"none. Python {rel['machine']['python']}.",
        f"- **Source digests:** stock and the {cur} preset, commit `{(arms['P']['commit'] or '?')[:10]}`: `{arms['P']['source_digest'] or '?'}`; the {ver} preset, "
        f"engine code identical to commit `{(arms['N']['commit'] or '?')[:10]}`: `{arms['N']['source_digest'] or '?'}`. A digest is a SHA-256 "
        "over every Python file in `scripts` and `minimax_h3_mlx`; `python scripts/make_compare_vpipe.py --digest COMMIT` computes "
        "it from a clone.",
        f"- **Check:** a reviewer who did not run the session recomputed it from the raw records: "
        f"{rel['sources']['verify']['verdict'] or '?'}. The caveats are with session S5 of the [vpipe comparison](compare-vpipe.md#speed).",
        "- **Data:** [our three commands](data/m5-ultra-release.json), with their flags, warm-ups and disk reads; "
        f"[all five commands](data/{RELEASE_DATA.name}), with the full checksums.", "",
        "Every run of each of our commands wrote the same files, warm-ups included:", "",
        "| Command | MP4 SHA-256 | WAV SHA-256 |", "|---|---|---|", *rows])


def draft_text(rel: dict, d: Data) -> str:
    """The text a staged file would add, for review; vNEXT stands for the version."""
    shown = Data(with_release(d.raw, rel))
    out = ["# Preview: not published, not for a README before the release", ""]
    for lang, rd in READMES.items():
        r = Render(shown, lang)
        out += [f"## {rd.name}", "", r.readme(), ""]
        if lang in PAGES:
            out += [f"## {PAGES[lang].name}", "", r.summary(), "", r.speed(), ""]
    return "\n".join(out + ["# docs/fox-benchmark.md", "", release_fox(rel, d), ""])


# ---------------------------------------------------------------- prose audit


PROSE_NUM = re.compile(r"[A-Za-z0-9_.\-×/+]*\d[A-Za-z0-9_.\-×/+]*")


def prose_digits(text: str) -> list:
    """Digit-bearing tokens in hand-written prose: outside gen blocks, fences, inline code, link targets, comments."""
    t = BLOCK.sub("", text)
    t = re.sub(r"```.*?```", "", t, flags=re.S)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"`[^`]*`", "", t)
    t = re.sub(r"\]\([^)]*\)", "]", t)
    t = re.sub(r"(?:href|src)=\"[^\"]*\"", "", t)
    t = re.sub(r"#[\w\-]+", "", t)
    bad = []
    for tok in PROSE_NUM.findall(t):
        tok = tok.strip(".-/+")
        if tok and any(c.isdigit() for c in tok) and tok not in LITERAL_TOKENS:
            bad.append(tok)
    return bad


def bold_breaks(text: str) -> list:
    """`**` runs that CommonMark (and GitHub) cannot use as the intended opener or closer, such as `**說明：**後文`:
    a closer after punctuation needs whitespace or punctuation after it. Bold never spans lines in these pages."""
    def punct(c: str) -> bool:
        return unicodedata.category(c)[0] in "PS"

    bad = []
    for line in re.sub(r"```.*?```", "", text, flags=re.S).splitlines():
        line = re.sub(r"`[^`]*`", "x", line)
        runs = [m.start() for m in re.finditer(r"(?<!\*)\*\*(?!\*)", line)]
        for k, i in enumerate(runs):
            prev = line[i - 1] if i else " "
            nxt = line[i + 2] if i + 2 < len(line) else " "
            if k % 2:  # closer: right-flanking
                ok = not prev.isspace() and (not punct(prev) or nxt.isspace() or punct(nxt))
            else:      # opener: left-flanking
                ok = not nxt.isspace() and (not punct(nxt) or prev.isspace() or punct(prev))
            if not ok:
                bad.append(line[max(0, i - 24):i + 26])
    return bad


# ---------------------------------------------------------------- SVG


def text_w(s: str, size: float) -> float:
    w = 0.0
    for ch in s:
        if ch in "il.,:;|!'·":
            w += 0.28
        elif ch in "fjtr()[] -":
            w += 0.36
        elif ch.isdigit():
            w += 0.58
        elif ch.isupper() or ch in "mw→×÷":
            w += 0.72
        else:
            w += 0.54
    return w * size


class Svg:
    def __init__(self, title: str, desc: str, height: int):
        self.h = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" '
            f'role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title>',
            f'<desc id="d">{escape(desc)}</desc>',
            f"<style>text{{font-family:{FONT};fill:{INK}}}.s{{fill:{INK_2};font-size:12px}}.l{{font-size:13px}}"
            f".v{{font-size:12px}}.h{{font-size:13px;font-weight:600}}.t{{font-size:18px;font-weight:600}}"
            f".g{{font-size:12px;font-weight:600;fill:{INK_2}}}.in{{font-size:12px;fill:#ffffff}}</style>",
            f'<defs><pattern id="lossy" patternUnits="userSpaceOnUse" width="6" height="6" '
            f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{VPIPE}"/>'
            f'<rect width="2" height="6" fill="{VPIPE_HATCH}"/></pattern></defs>',
            f'<rect width="{W}" height="{height}" rx="10" fill="{SURFACE}"/>',
        ]

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, cls="l", anchor=None) -> None:
        a = f' text-anchor="{anchor}"' if anchor else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}"{a}>{escape(s)}</text>')

    def bar(self, x0, y, w, h, fill) -> None:
        if w <= 0:
            return
        r = min(4.0, w / 2, h / 2)
        self.add(f'<path d="M{x0:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}'
                 f'a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z" fill="{fill}"/>')

    def rect(self, x, y, w, h, fill) -> None:
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.5):.1f}" height="{h:.1f}" fill="{fill}"/>')

    def vline(self, x, y0, y1, stroke=GRID) -> None:
        self.add(f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{stroke}" stroke-width="1"/>')

    def swatch(self, x, y, fill, label) -> float:
        self.add(f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="3" fill="{fill}"/>')
        self.text(x + 18, y, label, "s")
        return x + 18 + text_w(label, 12) + 22

    def axis(self, x0, x1, y0, y1, vmax, step, unit) -> None:
        v = 0.0
        while v <= vmax + 1e-9:
            x = x0 + (x1 - x0) * v / vmax
            self.vline(x, y0, y1, AXIS if v == 0 else GRID)
            self.text(x, y1 + 16, f"{v:,.0f}{unit}", "s", "middle")
            v += step

    def done(self) -> str:
        return "\n".join(self.parts + ["</svg>"]) + "\n"


CHART_ARM = {
    "N": "Ours {ver} fast path", "P": "Ours {cur} fast path", "V": "vpipe V, adapted graph, VAE decode",
    "D": "vpipe D, adapted graph, DWD head", "D8": "vpipe D8 = D + int8 GEMM", "D8L": "vpipe D8L = D8 + Sol-Attn",
    "D8S": "vpipe D8S = D8L + SageAttention",
}
CHART_CACHE = {
    "s1": "read from disk: vpipe D about {s1read} GB per run, V {v3} GB in round 3, ours {ours} GB in rounds 1 and 2",
    "s2": "every vpipe run read {read} GB from disk",
    "s3": "every vpipe run read {read} GB from disk",
    "s4": "both sides' weights pre-read into the page cache",
}


def chart_arm(d: Data, a: str) -> str:
    return CHART_ARM[a].format(cur=d.cur, ver=d.ver) + (" (lossy)" if d.raw["arms"][a].get("lossy_mode") else "")


def chart_scope(d: Data) -> tuple[str, str]:
    e = evaluations(d.raw, d.raw["arms"]["P"])
    return ("{chip}, {ram} · fox prompt, seed {seed}, {w}x{h}, {frames} frames · n = {n} per arm · profiler off · our fast path is lossy relative to stock".format(
                **scope(d.raw, "en")),
            "Ours: {oe} video evaluations (--steps {so}; the first on a {draft} draft canvas) + {ax} audio-only step "
            "(--audio-extra-steps {ax}) · vpipe: {sv} at full size".format(**e).replace("×", "x"))


def gate_note(d: Data, a: str, sid: str = "") -> str:
    arm = d.raw["arms"].get(a, {})
    if not arm.get("lossy_mode"):
        return ""
    if a not in d.raw["quality"]["arms"]:
        return ""
    failed = Render(d, "en").failed_gates(a)
    if failed is None:
        return "quality screen awaiting verification"
    names = [T["en"]["gate_names"][k] for k in failed]
    where = screened_sessions(d, a)
    tail = "" if not sid or sid in where else f" ({' and '.join(where)} runs)"
    return ("failed the " + " and ".join(names) + (" gates" if len(names) > 1 else " gate") + " vs vpipe D" + tail) \
        if names else "passed the quality screen vs vpipe D" + tail


def screened_sessions(d: Data, a: str) -> list:
    """The sessions whose runs the quality screen used for arm a, from quality.arms.<a>.runs."""
    return re.findall(r"\bS\d\b", d.raw["quality"]["arms"][a]["runs"])


def cache_note(d: Data, key: str) -> str:
    r = d.raw["reads"]
    ours, v3 = r["ours_s1_first_two_gb"], r["vpipe_s1_v_round3_gb"]
    return CHART_CACHE[key].format(
        v3=frange(v3["value"], 2) if v3["status"] == "verified" else "?",
        ours=" and ".join(f2(x) for x in ours["value"]) if ours["status"] == "verified" else "?",
        read=frange(r["vpipe_s2_s3_per_run_gb"]["value"], 2) if r["vpipe_s2_s3_per_run_gb"]["status"] == "verified" else "?",
        s1read=frange(r["vpipe_s1_d_per_run_gb"]["value"], 0) if r["vpipe_s1_d_per_run_gb"]["status"] == "verified" else "?")


def grouped_chart(d: Data, title: str, subtitle: list, value_of, unit: str, vmax: float, step: float,
                  ratio_of=None, footer: tuple = ()) -> tuple[str, bool]:
    """Horizontal bars grouped by session; pending values are never drawn. Returns (svg, any_pending)."""
    row_h, bar_h, group_h = 38, 16, 30
    x0, x1 = 310.0, 730.0
    top = 126.0
    groups = []
    any_pending = False
    for sid in d.sessions:
        sess = d.raw["sessions"][sid]
        rows = []
        for a in sess["arms"]:
            val = value_of(sid, a)
            any_pending |= val is None
            rows.append((a, val, ratio_of(sid, a) if ratio_of else None))
        groups.append((sid, sess, rows))
    n_rows = sum(len(g[2]) for g in groups)
    height = int(top + group_h * len(groups) + row_h * n_rows + 76 + 18 * len(footer))
    desc = []
    for sid, sess, rows in groups:
        for a, val, ratio in rows:
            desc.append(f"{sid} {chart_arm(d, a)}: " + (f"{fnum(val, 2)}{unit}" if val is not None else "awaiting verification"))
    svg = Svg(title, "; ".join(desc), height)
    svg.text(24, 34, title, "t")
    y = 56.0
    for s in subtitle:
        svg.text(24, y, s, "s")
        y += 18
    x = 24.0
    x = svg.swatch(x, y + 10, OURS, "MiniMax-H3 for Mac")
    x = svg.swatch(x, y + 10, VPIPE, "vpipe")
    svg.swatch(x, y + 10, "url(#lossy)", "vpipe, lossy mode (per its docs)")
    plot_top = top - 8
    y = top
    body = []
    for sid, sess, rows in groups:
        label = f"{sid} · " + cache_note(d, sess["cache"])
        if sess["status"] != "verified":
            label += " · awaiting verification"
        body.append(("g", y + 14, label))
        y += group_h
        for a, val, ratio in rows:
            body.append(("r", y, (sid, a, val, ratio)))
            y += row_h
    plot_bottom = y - 6
    svg.axis(x0, x1, plot_top, plot_bottom, vmax, step, unit)
    if ratio_of:
        svg.text(W - 24, top - 14, "ours ÷ this", "h", "end")
    for kind, yy, item in body:
        if kind == "g":
            svg.add(f'<rect x="20" y="{yy - 14:.1f}" width="{text_w(item, 12) + 12:.1f}" height="19" fill="{SURFACE}"/>')
            svg.text(24, yy, item, "g")
            continue
        row_sid, a, val, ratio = item
        yc = yy + row_h / 2 - 4
        svg.text(24, yc + 1, chart_arm(d, a))
        note = gate_note(d, a, row_sid)
        if note:
            svg.text(24, yc + 15, note, "s")
        side = d.raw["arms"][a]["side"]
        fill = OURS if side == "ours" else ("url(#lossy)" if d.raw["arms"][a].get("lossy_mode") else VPIPE)
        if val is None:
            svg.text(x0 + 8, yc + 5, "awaiting verification", "s")
        else:
            w = (x1 - x0) * val / vmax
            svg.bar(x0, yc - bar_h / 2, w, bar_h, fill)
            svg.text(x0 + w + 8, yc + 5, f"{fnum(val, 2)}{unit}", "v")
        if ratio_of and side == "vpipe":
            svg.text(W - 24, yc + 5, "awaiting" if ratio is None else fnum(ratio, 2), "h", "end")
    for i, line in enumerate(footer):
        svg.text(24, height - 68 - 18 * (len(footer) - 1 - i), line, "s")
    for y_up, line in zip((50, 32), chart_scope(d)):
        svg.text(24, height - y_up, line, "s")
    svg.text(24, height - 14, "Data: docs/data/vpipe-compare.json" + (f" (S5: {RELEASE_DATA.name})" if d.ours == "N" else "")
             + " · method and caveats: docs/compare-vpipe.md", "s")
    return svg.done(), any_pending


def chart_walltime(d: Data) -> tuple[str, bool]:
    wl, me = d.raw["workload"], d.raw["method"]

    def val(sid, a):
        return d.measure(f"sessions.{sid}.arms.{a}.median_s")

    def ratio(sid, a):
        r = d.raw["sessions"][sid]["ratio_ours_over"]
        return d.measure(f"sessions.{sid}.ratio_ours_over.{a}") if a in r else None

    footer = ["Ratios: ours" + (f" (in S5 {d.ver})" if d.ours == "N" else "") + " ÷ vpipe wall clock in the same session (below 1: our run finished sooner)."]
    for sid in d.sessions:  # a session's own caveats travel with its ratios
        sess = d.raw["sessions"][sid]
        if sid == "S5" and sess["status"] == "verified":
            held = d.measure("release_caveats.other_processes_gb") if "release_caveats" in d.raw else None
            footer.append(f"S5: every weight file in the page cache; vpipe D's three runs spread over {fnum(d.measure('sessions.S5.d_runs_spread_s'), 2)} s"
                          + (f"; other processes held {frange(held, 1)} GB of memory in most runs." if held else "."))
        if sid == d.raw["earlier_headline"] and sess["status"] == "verified":
            footer.append(f"{sid} is the best case for both sides (every weight file in the page cache) and started from "
                          "different memory conditions than the other sessions.")
            footer.append(f"{sid}: vpipe D's three runs spread over {fnum(d.measure(f'sessions.{sid}.d_runs_spread_s'), 2)} s."
                          + Render(d, "en").d8_first())
            footer.append("On an M5, D8 is the closer comparison: vpipe's guide says it is slower there without int8 GEMM, which D does not use.")
    return grouped_chart(
        d, f"Wall clock on one {d.raw['machine']['chip']}: MiniMax-H3 for Mac and vpipe",
        ["Fox prompt, seed {seed}, {w}x{h}, {f} frames with stereo audio. Median of {n} interleaved runs per arm, one "
         "fresh".format(seed=wl["seed"], w=wl["width"], h=wl["height"], f=wl["frames"], n=me["timed_rounds_per_arm"]),
         "process each, model loading through MP4 mux. Shorter bars finished sooner. Compare within a session: the page cache differed."],
        val, " s", 50.0, 10.0, ratio, tuple(footer))


def chart_memory(d: Data) -> tuple[str, bool]:
    mc, n = d.raw["machine"], d.raw["method"]["timed_rounds_per_arm"]

    def val(sid, a):
        mem = d.raw["memory"]["sessions"][sid]
        return d.measure(f"memory.sessions.{sid}.{a}.median_gb") if a in mem else None

    return grouped_chart(
        d, f"Peak memory on one {mc['chip']} ({mc['memory']}): MiniMax-H3 for Mac and vpipe",
        [f"Peak memory footprint per run from /usr/bin/time -l, median of {n}. vpipe keeps more of the model resident "
         "when", f"free memory allows, so on a {mc['memory']} Mac its peak says little about the least memory it needs."],
        val, " GB", 30.0, 5.0)


def chart_stages(d: Data) -> tuple[str, bool]:
    """Stacked bars for one session: the headline session once its stage times are verified, else S1 (the session
    where vpipe D read the least from disk). The two log-based segments carry their verified medians; the grey rest
    runs on to the verified wall-clock median, is labelled as the remainder it is, and carries no number of its own
    (vpipe's log has no mark for the end of its work after denoising)."""
    split = d.raw["stages"]["split_s"]

    def done(sid):
        return all(m["status"] == "verified" for row in split[sid].values() for m in row.values())

    head = d.raw["earlier_headline"]
    sid = head if done(head) else "S1"
    rows, any_pending = [], not done(head)
    for a in split[sid]:
        b, n = d.measure(f"stages.split_s.{sid}.{a}.before"), d.measure(f"stages.split_s.{sid}.{a}.denoise")
        wall = d.measure(f"sessions.{sid}.arms.{a}.median_s")
        any_pending |= None in (b, n, wall)
        rows.append((a, b, n, wall))
    keys = ("Before denoising (loading, text encoder)", "Denoising", "Rest of the wall clock (not split)")
    fills = (SEG[0], SEG[1], NEUTRAL)
    row_h, bar_h = 44, 22
    vmax = 50.0 if max((w or 0) for *_, w in rows) > 35 else 35.0
    x0, x1 = 300.0, 820.0
    top = 154.0
    height = int(top + row_h * len(rows) + 82)
    desc = "; ".join(f"{chart_arm(d, a)}: " + (f"{keys[0]} {fnum(b, 1)} s, {keys[1]} {fnum(n, 1)} s, wall clock "
                                               f"{fnum(w, 1)} s" if None not in (b, n, w) else "awaiting verification")
                     for a, b, n, w in rows)
    title = f"Where the time goes, session {sid}"
    svg = Svg(title, desc, height)
    svg.text(24, 34, title, "t")
    svg.text(24, 56, f"Median of {d.raw['method']['timed_rounds_per_arm']} per arm. The first two segments come from "
                     "each pipeline's own log, so their boundaries", "s")
    svg.text(24, 74, "are each side's own; the last one runs on to the wall-clock median (the total on the right).", "s")
    svg.text(24, 92, f"{sid} · " + cache_note(d, d.raw["sessions"][sid]["cache"]), "s")
    x = 24.0
    for lab, fill in zip(keys, fills):
        x = svg.swatch(x, 118, fill, lab)
    svg.axis(x0, x1, top - 8, top + row_h * len(rows) - 8, vmax, 10.0 if vmax > 35 else 5.0, " s")
    scale = (x1 - x0) / vmax
    for i, (a, b, n, w) in enumerate(rows):
        yc = top + row_h * i + row_h / 2 - 6
        svg.text(24, yc + 5, chart_arm(d, a))
        if None in (b, n, w):
            svg.text(x0 + 8, yc + 5, "awaiting verification", "s")
            continue
        segs = [(b, True), (n, True), (max(w - b - n, 0.0), False)]
        xx = x0
        for j, ((v, labelled), fill) in enumerate(zip(segs, fills)):
            seg_w = v * scale if j == 2 else max(v * scale - 2, 0.5)
            if j == 2:
                svg.bar(xx, yc - bar_h / 2, seg_w, bar_h, fill)
            else:
                svg.rect(xx, yc - bar_h / 2, seg_w, bar_h, fill)
            if labelled and text_w(fnum(v, 1), 12) + 8 <= seg_w:
                svg.text(xx + seg_w / 2, yc + 4, fnum(v, 1), "v" if j == 0 else "in", "middle")
            xx += v * scale
        svg.text(xx + 8, yc + 5, f"{fnum(w, 1)} s", "h")
    for y_up, line in zip((50, 32), chart_scope(d)):
        svg.text(24, height - y_up, line, "s")
    svg.text(24, height - 14, "Data: docs/data/vpipe-compare.json · method and caveats: docs/compare-vpipe.md", "s")
    return svg.done(), any_pending


CHARTS = {
    "compare-vpipe-walltime.svg": chart_walltime,
    "compare-vpipe-memory.svg": chart_memory,
    "compare-vpipe-stages.svg": chart_stages,
}


# ---------------------------------------------------------------- frame strip (ffmpeg)


STRIP_ROWS = (("P", "MiniMax-H3 for Mac {cur}, fast path"), ("D", "vpipe D: adapted shipped graph, DWD pixel head"),
              ("D8", "vpipe D8: D + int8 GEMM (lossy mode per vpipe's docs)"),
              ("D8S", "vpipe D8S: D8 + Sol-Attn + SageAttention (lossy; failed a quality gate vs D)"))
FONTFILE = "/System/Library/Fonts/Helvetica.ttc"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dt(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\u2019").replace(":", "\\:").replace(",", "\\,").replace("%", "\\%")


def build_strip(d: Data, mp4s: dict) -> dict:
    ff = shutil.which("ffmpeg")
    if not ff:
        sys.exit("ffmpeg not found")
    fr = d.raw["frames"]
    idx = fr["indices"]
    fps = d.raw["workload"]["fps"]
    for a, p in mp4s.items():
        want = fr["inputs"][a]["sha256"]
        if sha256(p) != want:
            sys.exit(f"{p}: sha256 does not match frames.inputs.{a} ({want[:12]}…)")
    tw, th, gap, lx = 207, 115, 6, 24
    label_h, head_h, foot_h = 26, 58, 34
    row_h = label_h + th + 10
    width = W
    height = head_h + row_h * len(STRIP_ROWS) + foot_h
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for a, _ in STRIP_ROWS:
            out = Path(tmp) / f"{a}.png"
            subprocess.run([ff, "-v", "error", "-y", "-i", str(mp4s[a]), "-vf",
                            f"select='{sel}',scale={tw}:{th}:flags=lanczos,tile={len(idx)}x1:padding={gap}:color=white",
                            "-frames:v", "1", "-fps_mode", "passthrough", str(out)], check=True)
            rows.append(out)
        times = ", ".join(f"{i / fps:.1f}" for i in idx)
        ft = f"fontfile={FONTFILE}"
        chain = []
        cur = "[0:v]"
        for k, (a, label) in enumerate(STRIP_ROWS):
            y = head_h + row_h * k
            chain.append(f"{cur}[{k + 1}:v]overlay={lx}:{y + label_h}[o{k}]")
            cur = f"[o{k}]"
        texts = [
            (lx, 18, 17, "#191919", "AI-generated with MiniMax H3. Same prompt, seed 43, 864x480; frames at " + times + " s"),
            (lx, 40, 12, "#666666", "Different recipes make different clips from the same prompt and seed: this shows what each run made, not a ranking."),
        ]
        for k, (a, label) in enumerate(STRIP_ROWS):
            texts.append((lx, head_h + row_h * k + 7, 13, "#191919", label.format(cur=d.cur)))
        texts.append((lx, height - 24, 12, "#666666",
                      "Runs: ours S1 round 1 (every run of ours gives this file); vpipe D S1 round 1, D8 and D8S S2 round 1. Data: docs/data/vpipe-compare.json"))
        draw = ",".join(f"drawtext={ft}:x={x}:y={y}:fontsize={s}:fontcolor={c}:text='{dt(txt)}'"
                        for x, y, s, c, txt in texts)
        fc = ";".join(chain) + f";{cur}{draw}[out]"
        inputs = ["-f", "lavfi", "-i", f"color=c=white:s={width}x{height}:d=1"]
        for r in rows:
            inputs += ["-i", str(r)]
        STRIP.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ff, "-v", "error", "-y", *inputs, "-filter_complex", fc, "-map", "[out]", "-frames:v", "1",
                        "-map_metadata", "-1", "-c:v", "libwebp", "-lossless", "0", "-quality", "82",
                        "-compression_level", "6", str(STRIP)], check=True)
    ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    size = STRIP.stat().st_size
    if size > STRIP_MAX_BYTES:
        sys.exit(f"{STRIP.name}: {size} bytes, over {STRIP_MAX_BYTES}")
    return {"file": STRIP.relative_to(ROOT).as_posix(), "sha256": sha256(STRIP), "bytes": size,
            "ffmpeg": ver.split(" Copyright")[0]}


# ---------------------------------------------------------------- main


def load_release():
    return json.loads(RELEASE_DATA.read_text(encoding="utf-8")) if RELEASE_DATA.exists() else None


def render_all(d: Data, rel=None) -> tuple[dict, dict, bool]:
    """{path: new text} for pages and READMEs, {name: svg}, any chart pending."""
    out = {}
    bad = release_problems(rel, d.raw) if rel else []
    if bad:
        raise SystemExit("nothing written:\n" + "\n".join(bad))
    fox = release_fox(rel, d)
    if rel:
        used, d = d.used, Data(with_release(d.raw, rel))
        d.used = used  # the caller counts them
    for lang in LANGS:
        r = Render(d, lang)
        page = PAGES[lang]
        if page.exists():
            blocks = r.blocks()
            text, seen = fill_text(page.read_text(encoding="utf-8"), blocks)
            missing = set(blocks) - seen
            if missing:
                raise SystemExit(f"{page.relative_to(ROOT)}: no gen block for {', '.join(sorted(missing))}")
            out[page] = text
    for lang, rd in READMES.items():
        # The marker follows other text: a line that starts with a comment is raw HTML to GitHub, Markdown and all.
        text, seen = fill_text(rd.read_text(encoding="utf-8"), {"compare-vpipe": Render(d, lang).readme()}, inline=True)
        if not seen:
            raise SystemExit(f"{rd.name}: no gen:compare-vpipe block")
        out[rd] = text
    text, seen = fill_text(FOX_PAGE.read_text(encoding="utf-8"), {"m5-ultra-session": fox})
    if not seen:
        raise SystemExit(f"{FOX_PAGE.name}: no gen:m5-ultra-session block")
    out[FOX_PAGE] = text
    svgs, pend = {}, False
    for name, fn in CHARTS.items():
        svg, p = fn(d)
        svgs[name] = svg
        pend |= p
    return out, svgs, pend


def audit(d: Data, texts: dict) -> list:
    bad = check_schema(d.raw)
    for p, text in texts.items():
        for frag in bold_breaks(text):
            bad.append(f"{p.relative_to(ROOT)}: bold markers GitHub will print as asterisks: {frag!r}")
        if p not in PAGES.values():
            continue  # a README's other numbers belong to the other benchmark pages; only its gen line is ours
        for tok in prose_digits(text):
            bad.append(f"{p.relative_to(ROOT)}: number outside the generated blocks: {tok!r}")
    for a, arm in d.raw["arms"].items():
        if "graph" in arm:
            g = GRAPHS / arm["graph"]
            if not g.exists() or sha256(g) != arm["graph_sha256"]:
                bad.append(f"{g.relative_to(ROOT)}: missing or sha256 differs from arms.{a}")
    fo = d.raw["frames"].get("output")
    if not fo:
        bad.append("frames.output: the frame strip has not been built (--frames)")
    else:
        p = ROOT / fo["file"]
        if not p.exists() or sha256(p) != fo["sha256"]:
            bad.append(f"{fo['file']}: missing or sha256 differs from frames.output")
        elif p.stat().st_size > STRIP_MAX_BYTES:
            bad.append(f"{fo['file']}: {p.stat().st_size} bytes, over {STRIP_MAX_BYTES}")
    ours = ROOT / d.raw["frames"]["inputs"]["P"]["path_in_repo"]
    if ours.exists() and sha256(ours) != d.raw["frames"]["inputs"]["P"]["sha256"]:
        bad.append(f"{ours.relative_to(ROOT)}: sha256 differs from frames.inputs.P")
    return bad


def holds(raw: dict) -> list:
    """A session with a recorded hold stays out of a release until the hold is lifted in the data."""
    return [f"sessions.{sid} is on hold: {sess['hold']}" for sid, sess in raw["sessions"].items() if sess.get("hold")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if a block or chart is stale or a number is untraced")
    ap.add_argument("--release", action="store_true", help="--check, and fail while any shown value is pending")
    ap.add_argument("--frames", nargs=3, type=Path, metavar=("D_MP4", "D8_MP4", "D8S_MP4"),
                    help="rebuild the frame strip from these vpipe MP4s (checked against frames.inputs)")
    ap.add_argument("--next-release", nargs=2, metavar=("VERSION", "FILE"),
                    help="publish the next release's staged numbers from FILE; the tag VERSION must exist")
    ap.add_argument("--draft", nargs=2, type=Path, metavar=("FILE", "DIR"),
                    help="write the text FILE would add to DIR/lines.md, both outside the repository; changes nothing here")
    ap.add_argument("--digest", metavar="COMMIT", help="print the source digest of a commit in this clone")
    ap.add_argument("--preview", type=Path, help="also write PNG previews of the charts to this directory")
    args = ap.parse_args()

    if args.digest is not None:  # an empty string is a mistake, not the default mode
        digest = source_digest(args.digest)
        print(digest or f"{args.digest!r}: no such commit in this clone, or no Python files in its scripts and minimax_h3_mlx", file=sys.stdout if digest else sys.stderr)
        return 0 if digest else 1

    raw = json.loads(DATA.read_text(encoding="utf-8"))
    d = Data(raw)

    if args.draft:
        src, dst = (x.resolve() for x in args.draft)
        if ROOT in src.parents or ROOT == dst or ROOT in dst.parents:
            sys.exit("--draft: keep the staged file and its preview outside the repository")
        rel = json.loads(src.read_text(encoding="utf-8"))
        bad = check_release(rel, raw, published=False)
        if bad:
            sys.exit("\n".join(bad))
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "lines.md").write_text(draft_text(rel, d), encoding="utf-8")
        print(f"wrote {dst / 'lines.md'}; nothing in the repository changed")
        return 0

    if args.next_release:
        if args.check or args.release:
            sys.exit("--next-release writes files; run it without --check")
        if sys.version_info < (3, 11):  # tomllib
            sys.exit(f"--next-release needs Python 3.11 or newer, and this is {sys.version.split()[0]}: nothing written")
        ver, src = args.next_release
        rel = take_release(ver, json.loads(Path(src).read_text(encoding="utf-8")), raw)
    else:
        rel = load_release()

    texts, svgs, chart_pending = render_all(d, rel)  # before any write: a file that may not be here stops every mode

    if args.frames:
        if args.check or args.release:
            sys.exit("--frames writes files; run it without --check")
        ours = ROOT / raw["frames"]["inputs"]["P"]["path_in_repo"]
        raw["frames"]["output"] = build_strip(d, {"P": ours, "D": args.frames[0], "D8": args.frames[1],
                                                  "D8S": args.frames[2]})
        DATA.write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"frame strip: {raw['frames']['output']['bytes']} bytes")

    stale = [p.relative_to(ROOT).as_posix() for p, t in texts.items() if p.read_text(encoding="utf-8") != t]
    stale += [f"docs/img/{n}" for n, s in svgs.items()
              if not (IMG / n).exists() or (IMG / n).read_text(encoding="utf-8") != s]

    if args.check or args.release:
        bad = audit(d, texts)
        if stale:
            bad.append("out of date (run scripts/make_compare_vpipe.py): " + ", ".join(stale))
        pending = sorted(p for p, s in d.used.items() if s != "verified")
        if args.release:
            if pending:
                bad.append("pending values shown (need a non-author verification first): " + ", ".join(pending))
            if chart_pending:
                bad.append("a chart still says 'awaiting verification'")
            bad += holds(d.raw)
        if bad:
            print("\n".join(bad), file=sys.stderr)
            return 1
        print(f"compare-vpipe: up to date; {len(d.used)} values shown, {len(pending)} pending")
        return 0

    if args.next_release:
        RELEASE_DATA.write_text(json.dumps(rel, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for p, t in texts.items():
        if p.read_text(encoding="utf-8") != t:
            p.write_text(t, encoding="utf-8")
    for n, s in svgs.items():
        (IMG / n).write_text(s, encoding="utf-8")
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        if shutil.which("qlmanage"):
            for n, svg in svgs.items():  # QuickLook crops to a square: wrap each chart in a square page first
                h = int(svg.split('height="', 1)[1].split('"', 1)[0])
                side = max(W, h)
                inner = svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
                page = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" viewBox="0 0 {side} '
                        f'{side}"><rect width="{side}" height="{side}" fill="#f0f0f0"/><svg width="{W}" height="{h}" '
                        f'viewBox="0 0 {W} {h}">{inner}</svg></svg>')
                (args.preview / n).write_text(page, encoding="utf-8")
                subprocess.run(["qlmanage", "-t", "-s", "1400", "-o", str(args.preview), str(args.preview / n)],
                               capture_output=True, check=False)
    pending = sorted(p for p, s in d.used.items() if s != "verified")
    print("updated: " + (", ".join(stale) or "nothing") + f"; {len(pending)} pending values shown as pending")
    return 0


if __name__ == "__main__":
    sys.exit(main())
