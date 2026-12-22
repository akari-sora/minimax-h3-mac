"""Markdown model shared by the docs tests and the split tool: headings and their GitHub ids, explicit anchors,
relative links, outside fenced code. Pure standard library."""
import re
import unicodedata
from pathlib import Path

LANGS = ("en", "zh-TW", "zh-CN")  # every page
# Languages with only the entry pages: the README and the first-run pages. Their other links go to the English page.
PARTIAL_LANGS = {"ja": ("start", "install", "first-video")}
FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
MD_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_ATTR = re.compile(r"\b(?:href|src)=\"([^\"]+)\"")
EXPLICIT_ID = re.compile(r"<a\s+(?:id|name)=\"([^\"]+)\"", re.I)
# github-slugger: keep letters, marks, decimal digits, connector punctuation, '-' and ' '; lower-case; ' ' -> '-'


def slug_base(text: str) -> str:
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)            # images vanish
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)           # links keep their text
    t = re.sub(r"<[^>]+>", "", t)                            # html tags
    t = t.replace("`", "").replace("*", "")
    t = t.lower()
    out = []
    for ch in t:
        cat = unicodedata.category(ch)
        if ch in " -" or cat[0] in "LM" or cat in ("Nd", "Pc"):
            out.append(ch)
    return "".join(out).replace(" ", "-")


def lines_outside_fences(text: str):
    fence = False
    for i, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            fence = not fence
            continue
        if not fence:
            yield i, line


def headings(text: str):
    """[(line, level, text, id)] with GitHub's -1, -2 suffixes for repeats."""
    seen: dict[str, int] = {}
    out = []
    for i, line in lines_outside_fences(text):
        m = HEADING.match(line)
        if not m:
            continue
        base = slug_base(m.group(2))
        n = seen.get(base, 0)
        seen[base] = n + 1
        out.append((i, len(m.group(1)), m.group(2), base if n == 0 else f"{base}-{n}"))
    return out


def anchors(text: str) -> set:
    ids = {h[3] for h in headings(text)}
    for _, line in lines_outside_fences(text):
        ids.update(EXPLICIT_ID.findall(line))
    return ids


def links(text: str):
    """[(line, target)] for every markdown or html link/image outside fences (inline code stripped)."""
    out = []
    for i, line in lines_outside_fences(text):
        bare = re.sub(r"`[^`]*`", "", line)
        for m in MD_LINK.finditer(bare):
            out.append((i, m.group(1)))
        for m in HTML_ATTR.finditer(bare):
            out.append((i, m.group(1)))
    return out


def is_external(target: str) -> bool:
    return bool(re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I))


def lang_of(path: Path) -> str:
    name = path.name
    if name.endswith(".zh-TW.md"):
        return "zh-TW"
    if name.endswith(".zh-CN.md"):
        return "zh-CN"
    if name.endswith(".ja.md"):
        return "ja"
    return "en"


def sibling(path: Path, lang: str) -> Path:
    """The same page in another language: x.md / x.en.md <-> x.zh-TW.md <-> x.zh-CN.md <-> x.ja.md"""
    name = path.name
    for suf in (".zh-TW.md", ".zh-CN.md", ".ja.md", ".en.md", ".md"):
        if name.endswith(suf):
            stem = name[: -len(suf)]
            break
    if lang == "en":
        cands = [path.with_name(stem + ".md"), path.with_name(stem + ".en.md")]
    else:
        cands = [path.with_name(f"{stem}.{lang}.md")]
    for c in cands:
        if c.exists():
            return c
    return cands[0]
