"""Credits: every Hugging Face repository the project links to or downloads from has a row in the licence table of
docs/credits.md, in every language, and the table links only to Hugging Face (nothing is mirrored here).

Pure standard library; no network. A new model link or download anywhere in the docs, scripts or package fails
this test until the table (and its translations) gets a row for it.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minimax_h3_mlx import license_gate  # noqa: E402
PAGES = {"en": "docs/credits.md", "zh-TW": "docs/credits.zh-TW.md", "zh-CN": "docs/credits.zh-CN.md"}
HEADS = {"en": "## Licences of the linked models", "zh-TW": "## 連結模型的授權", "zh-CN": "## 链接模型的许可证"}
ID = r"[A-Za-z0-9][\w-]*/[A-Za-z0-9][\w.-]*[A-Za-z0-9]"
HF_LINK = re.compile(
    r"huggingface\.co/(?!api/|datasets/|spaces/|docs/|blog/|settings/|collections/|models[/?])(" + ID + ")")
HF_CMD = re.compile(r"\bhf download\s+(" + ID + ")")
QUOTED = re.compile(r"[\"'](" + ID + r")[\"']")
SKIP_DIRS = {"tests", "models", "outputs", "out", "node_modules", "__pycache__"}
SUFFIXES = {".md", ".py", ".json", ".sh", ".toml"}


def sources():
    """Text files of the project, without the tests and the credits pages themselves."""
    credits = {ROOT / p for p in PAGES.values()}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if (p.suffix in SUFFIXES or name == "NOTICE") and p not in credits:
                yield p


def needed_repos():
    """HF links and `hf download` ids, plus quoted ids in code whose publisher also appears as a link."""
    linked, quoted = {}, {}
    for p in sources():
        text = p.read_text(encoding="utf-8", errors="replace")
        rel = str(p.relative_to(ROOT))
        for pat in (HF_LINK, HF_CMD):
            for m in pat.finditer(text):
                linked.setdefault(m.group(1), rel)
        # The vpipe graphs name entries of vpipe's own model registry; this project neither links nor downloads them.
        if p.suffix in (".py", ".json") and p.parent.name != "vpipe-graphs":
            for m in QUOTED.finditer(text):
                quoted.setdefault(m.group(1), rel)
    publishers = {repo.split("/")[0] for repo in linked} | {repo.split("/")[0] for repo in table_repos("en")}
    linked.update({repo: rel for repo, rel in quoted.items() if repo.split("/")[0] in publishers})
    return linked


def section(lang):
    text = (ROOT / PAGES[lang]).read_text(encoding="utf-8")
    head = HEADS[lang]
    assert text.count(head) == 1, f"{PAGES[lang]}: no '{head}' section"
    body = text.split(head, 1)[1]
    return body.split("\n#", 1)[0]


def table_rows(lang):
    return [line for line in section(lang).splitlines() if line.startswith("| ") and "---" not in line][1:]


def table_repos(lang):
    return {m.group(1) for row in table_rows(lang) for m in HF_LINK.finditer(row.split(" | ")[0])}


def test_every_linked_or_downloaded_repo_has_a_row():
    needed = needed_repos()
    assert "MiniMaxAI/MiniMax-H3" in needed and "PrunaAI/P-Image-OSS" in needed  # the collector works
    for lang in PAGES:
        missing = sorted(f"{repo} (from {where})" for repo, where in needed.items() if repo not in table_repos(lang))
        assert not missing, f"{PAGES[lang]}: no licence row for " + ", ".join(missing)


def test_every_language_lists_the_same_repos_with_every_column_filled():
    en = table_repos("en")
    for lang in PAGES:
        assert table_repos(lang) == en, lang
        for row in table_rows(lang):
            cells = [c.strip() for c in row.strip().strip("|").split(" | ")]
            assert len(cells) == 5 and all(cells), f"{PAGES[lang]}: {row}"


def test_table_links_only_to_the_sources_and_names_the_licence_text():
    for lang in PAGES:
        for row in table_rows(lang):
            for url in re.findall(r"\]\((\S+?)\)", row):
                assert url.startswith("https://huggingface.co/"), f"{PAGES[lang]}: {url}"
        assert license_gate.LICENSE_SHA256 in section(lang), lang
        assert license_gate.LICENSE_REVISION[:8] in section(lang), lang


OBLIGATIONS = {  # page: what its obligations block must name (sections and Acceptable Use Policy items)
    "docs/credits.md": ("§I.3, §V.4", "§IV.2", "§IV.1", "§III.1, §V.2", "§V.5", "§III.2, §III.4", "§V.3", "item 12",
                        "item 13", "does not license", "Copyright © 2026 MiniMax", "20 million US dollars"),
    "docs/credits.zh-TW.md": ("第 I.3、V.4 條", "第 IV.2 條", "第 IV.1 條", "第 III.1、V.2 條", "第 V.5 條", "第 III.2、III.4 條",
                              "第 V.3 條", "第 12 條", "第 13 條", "不在授權範圍內", "接收者或使用者", "Copyright © 2026 MiniMax"),
    "docs/credits.zh-CN.md": ("第 I.3、V.4 条", "第 IV.2 条", "第 IV.1 条", "第 III.1、V.2 条", "第 V.5 条", "第 III.2、III.4 条",
                              "第 V.3 条", "第 12 条", "第 13 条", "不在许可范围内", "接收者或用户", "Copyright © 2026 MiniMax"),
    "docs/start.ja.md": ("第 I.3 条、第 V.4 条", "第 IV.2 条", "第 IV.1 条", "第 III.1 条、第 V.2 条", "第 V.5 条",
                         "第 III.2 条、第 III.4 条", "第 V.3 条", "第 12 項", "第 13 項", "ライセンスされていません",
                         "受領者または利用者", "Copyright © 2026 MiniMax"),
    "NOTICE": ("sections I.3, V.4", "section IV.2", "section IV.1", "sections III.1, V.2", "section V.5",
               "sections III.2, III.4", "section V.3", "item 12", "item 13", "does not license",
               "Copyright © 2026 MiniMax"),
}


def test_every_language_states_the_licence_obligations_with_a_pinned_link():
    for page, marks in OBLIGATIONS.items():
        text = (ROOT / page).read_text(encoding="utf-8")
        for mark in marks:
            assert mark in text, (page, mark)
        assert license_gate.LICENSE_PAGE in text, page
    for page in [*ROOT.glob("README*.md"), *(ROOT / "docs").glob("*.md"), ROOT / "NOTICE",
                 ROOT / "minimax_h3_mlx" / "release_assets.json"]:
        assert "MiniMax-H3/blob/main/LICENSE" not in page.read_text(encoding="utf-8"), page.name
