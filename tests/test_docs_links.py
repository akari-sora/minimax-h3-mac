"""Docs integrity: relative links and anchors, old heading ids, reachability, language hops and page navigation.

Pure standard library; no network, no git. The heading ids of the last public layout (v0.1.0 plus one wording
commit) are frozen in tests/data/docs_anchors_v010.json: each must still resolve in its file or be listed in the
same language's docs/moved page.
"""
import json
import re
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import docs_model as M  # noqa: E402

SKIP_DIRS = ("tests/", "reference/", "research/", ".github/")  # and every hidden folder (below)
README = {"en": ROOT / "README.md", "zh-TW": ROOT / "README.zh-TW.md", "zh-CN": ROOT / "README.zh-CN.md",
          "ja": ROOT / "README.ja.md"}
MOVED = {"en": ROOT / "docs/moved.md", "zh-TW": ROOT / "docs/moved.zh-TW.md", "zh-CN": ROOT / "docs/moved.zh-CN.md"}
SOURCE_LANG_MARK = {"zh-TW": ("英文",), "zh-CN": ("英文",), "ja": ("英語",)}
# The task pages in reading order; each has the header (Home / group / page + languages) and the footer
# (Prev / Next / Troubleshooting; the Troubleshooting page itself needs no self link) in every language.
TASK_ORDER = ["start", "install", "first-video", "bench-method", "optimizations", "quality", "keyframes", "references",
              "voice", "lip-sync", "image", "image-edit", "bf16", "int8", "conversion", "community-models", "troubleshooting", "credits"]
MAX_DEPTH = 2


def md_files():
    out = []
    for p in sorted(ROOT.rglob("*.md")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(SKIP_DIRS) or "/." in "/" + rel:
            continue
        out.append(p)
    return out


def page(name, lang):
    return ROOT / "docs" / (f"{name}.md" if lang == "en" else f"{name}.{lang}.md")


def page_or_en(name, lang):
    """The page a partial language links to: its own if it has one, else the English page."""
    own = page(name, lang)
    return own if lang in M.LANGS or name in M.PARTIAL_LANGS[lang] else page(name, "en")


def resolve(src: Path, target: str):
    path, _, frag = target.partition("#")
    dest = (src.parent / path).resolve() if path else src
    return dest, frag


def lang_of(p: Path):
    if p.name.startswith("README") and p.parent == ROOT:
        return {v.name: k for k, v in README.items()}[p.name]
    return M.lang_of(p)


_ANCHOR_CACHE = {}


def anchors_of(p: Path):
    if p not in _ANCHOR_CACHE:
        _ANCHOR_CACHE[p] = M.anchors(p.read_text(encoding="utf-8"))
    return _ANCHOR_CACHE[p]


def test_relative_links_and_anchors_resolve():
    bad = []
    for src in md_files():
        for line, target in M.links(src.read_text(encoding="utf-8")):
            if M.is_external(target):
                continue
            dest, frag = resolve(src, target)
            rel = src.relative_to(ROOT)
            if not dest.exists():
                bad.append(f"{rel}:{line}: missing {target}")
            elif frag and dest.suffix == ".md" and frag not in anchors_of(dest):
                bad.append(f"{rel}:{line}: no anchor #{frag} in {dest.relative_to(ROOT)}")
    assert not bad, "\n".join(bad)


def test_no_duplicate_ids():
    bad = []
    for p in md_files():
        text = p.read_text(encoding="utf-8")
        heads = [h[3] for h in M.headings(text)]
        explicit = [i for _, line in M.lines_outside_fences(text) for i in M.EXPLICIT_ID.findall(line)]
        for i in set(explicit):
            if explicit.count(i) > 1 or i in heads:
                bad.append(f"{p.relative_to(ROOT)}: id {i} defined twice")
    assert not bad, "\n".join(bad)


def test_old_heading_ids_resolve_or_are_listed_as_moved():
    snap = json.loads((ROOT / "tests/data/docs_anchors_v010.json").read_text(encoding="utf-8"))
    bad = []
    for rel, ids in snap["files"].items():
        p = ROOT / rel
        if not p.exists():
            bad.append(f"{rel}: file removed (old paths must stay)")
            continue
        moved = MOVED[lang_of(p)]
        moved_text = moved.read_text(encoding="utf-8") if moved.exists() else ""
        have = anchors_of(p)
        for i in ids:
            if i not in have and not re.search(re.escape(f"{rel}#{i}") + r"(?![\w-])", moved_text):
                bad.append(f"{rel}#{i}: neither in the file nor in {moved.relative_to(ROOT)}")
    assert not bad, "\n".join(bad)


def test_language_hops():
    """A translated page links its own language's page where one exists; an English-only target is marked (英文, or
    英語 on a Japanese page) on the link's line or the next (wrapped) line."""
    bad = []
    for src in md_files():
        lang = lang_of(src)
        text = src.read_text(encoding="utf-8")
        lines = text.splitlines()
        for line, target in M.links(text):
            if M.is_external(target):
                continue
            dest, _ = resolve(src, target)
            if dest.suffix != ".md" or not dest.exists():
                continue
            dlang = lang_of(dest)
            if dlang == lang:
                continue
            same_page = M.sibling(src, dlang).resolve() == dest or (
                src.name.startswith("README") and dest.name.startswith("README"))
            if same_page:
                continue  # the language switch
            rel = src.relative_to(ROOT)
            if lang == "en":
                bad.append(f"{rel}:{line}: English page links a {dlang} page {target}")
                continue
            own = README[lang] if dest.name.startswith("README") and dest.parent == ROOT else M.sibling(dest, lang)
            if own.exists() and own.resolve() != dest:
                bad.append(f"{rel}:{line}: links {target}, but {own.relative_to(ROOT)} exists")
            elif not any(mark in " ".join(lines[line - 1:line + 1]) for mark in SOURCE_LANG_MARK[lang]):
                bad.append(f"{rel}:{line}: links English-only {target} without marking it "
                           f"({SOURCE_LANG_MARK[lang][0]})")
    assert not bad, "\n".join(bad)


def _graph():
    g = {}
    for src in md_files():
        outs = set()
        for _, target in M.links(src.read_text(encoding="utf-8")):
            if M.is_external(target):
                continue
            dest, _ = resolve(src, target)
            if dest.is_dir() and (dest / "README.md").exists():
                dest = (dest / "README.md").resolve()  # GitHub shows a folder's README
            if dest.suffix == ".md" and dest.exists():
                outs.add(dest)
        g[src.resolve()] = outs
    return g


def _depths(g, start):
    d, q = {start.resolve(): 0}, deque([start.resolve()])
    while q:
        u = q.popleft()
        for v in g.get(u, ()):
            if v not in d:
                d[v] = d[u] + 1
                q.append(v)
    return d


def test_no_orphans_and_every_page_close_to_its_readme():
    g = _graph()
    reach = {lang: _depths(g, p) for lang, p in README.items()}
    bad = []
    for p in md_files():
        rp = p.resolve()
        rel = p.relative_to(ROOT).as_posix()
        if rel in ("MODIFICATIONS.md",) and rp in reach["en"]:
            continue
        if not any(rp in r for r in reach.values()):
            bad.append(f"{rel}: orphan (no README reaches it)")
            continue
        if rel.startswith("docs/"):
            lang = lang_of(p)
            depth = reach[lang].get(rp)
            if depth is None and lang == "en":
                depth = min(r.get(rp, 99) for r in reach.values())
            if depth is None or depth > MAX_DEPTH:
                bad.append(f"{rel}: {depth} clicks from {README[lang].name} (max {MAX_DEPTH})")
    assert not bad, "\n".join(bad)


def test_task_pages_have_header_and_footer_in_every_language():
    """Full languages have every task page; a partial language has its own pages, linked from every header of
    those pages, and its footers fall back to the English page where it has none."""
    bad = []
    for lang in M.LANGS + tuple(M.PARTIAL_LANGS):
        for k, name in enumerate(TASK_ORDER):
            if lang not in M.LANGS and name not in M.PARTIAL_LANGS[lang]:
                continue
            p = page(name, lang)
            rel = p.relative_to(ROOT)
            if not p.exists():
                bad.append(f"{rel}: missing")
                continue
            text = p.read_text(encoding="utf-8")
            first = next((ln for ln in text.splitlines() if ln.strip()), "")
            targets = [t for _, t in M.links(first)]
            home = "../" + README[lang].name
            if home not in targets:
                bad.append(f"{rel}: header does not link {home}")
            langs = M.LANGS + tuple(o for o, pages in M.PARTIAL_LANGS.items() if name in pages)
            for other in langs:
                if other != lang and page(name, other).name not in targets:
                    bad.append(f"{rel}: header lacks the {other} link")
            tail = "\n".join(text.rstrip().splitlines()[-3:])
            tail_targets = [t.partition("#")[0] for _, t in M.links(tail)]
            want = [] if name == "troubleshooting" else [page_or_en("troubleshooting", lang).name]
            if k > 0:
                want.append(page_or_en(TASK_ORDER[k - 1], lang).name)
            if k + 1 < len(TASK_ORDER):
                want.append(page_or_en(TASK_ORDER[k + 1], lang).name)
            for w in want:
                if w not in tail_targets:
                    bad.append(f"{rel}: footer lacks {w}")
    assert not bad, "\n".join(bad)


def test_readmes_are_entry_pages():
    bad = []
    for lang, p in README.items():
        n = len(p.read_text(encoding="utf-8").splitlines())
        if not 60 <= n <= 100:
            bad.append(f"{p.name}: {n} lines (want 60-100)")
    assert not bad, "\n".join(bad)


def test_fox_download_and_single_command():
    clip = "examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"
    download = "https://github.com/akari-sora/minimax-h3-mac/raw/refs/heads/mac-m6/" + clip
    player = "https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/" + clip
    for lang, home in README.items():
        hero = home.read_text(encoding="utf-8").split("## ", 1)[0]
        assert f'href="{player}"><img' in hero, home
        assert hero.count(f'href="{player}"') == 2, home
        pack = "https://github.com/akari-sora/minimax-h3-mac/"
        guide = "tree/comfyui-mac" if lang == "en" else f"blob/comfyui-mac/README.{lang}.md"
        assert pack + guide in home.read_text(encoding="utf-8"), home
        assert f'href="{download}"' in hero, home
        assert f'href="{clip}"' in hero and "SHA256SUMS" in hero, home
        for path in (home, page("first-video", lang)):
            blocks = re.findall(r"```bash\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
            commands = [b.strip().splitlines() for b in blocks if "--preset fast-24gb" in b]
            assert len(commands) == 1 and len(commands[0]) == 1, path
            assert commands[0][0].startswith("python scripts/generate.py "), path


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                fails += 1
                lines = str(e).splitlines()
                print(f"FAIL {name} ({len(lines)})\n  " + "\n  ".join(lines[:12]))
    sys.exit(1 if fails else 0)
