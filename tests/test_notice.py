"""NOTICE: every Hugging Face repository the pack links to has a licence entry, and every entry links to the source
and says what it is used for, its Hugging Face licence tag and its licence files (no network)."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = r"[A-Za-z0-9][\w-]*/[A-Za-z0-9][\w.-]*[A-Za-z0-9]"
HF_LINK = re.compile(r"huggingface\.co/(?!api/|datasets/|spaces/|docs/|blog/|collections/|models[/?])(" + ID + ")")
SHA256 = "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"  # MiniMax-H3 LICENSE, rev 12253298


def entries():
    lines = (ROOT / "NOTICE").read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("  https://huggingface.co/")]
    out = {}
    for a in starts:
        block = lines[a:a + 4]
        out[HF_LINK.search(block[0]).group(1)] = "\n".join(block)
    return out


class Notice(unittest.TestCase):
    def test_every_linked_repo_has_an_entry(self):
        have = entries()
        files = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".md", ".py", ".json")
                 and "tests" not in p.relative_to(ROOT).parts and not p.relative_to(ROOT).parts[0].startswith(".")
                 and p.relative_to(ROOT).parts[0] != "skill"]
        linked = {m.group(1): str(p.relative_to(ROOT)) for p in files
                  for m in HF_LINK.finditer(p.read_text(encoding="utf-8", errors="replace"))}
        self.assertIn("MiniMaxAI/MiniMax-H3", linked)
        missing = sorted(f"{r} (from {where})" for r, where in linked.items() if r not in have)
        self.assertFalse(missing, "NOTICE has no entry for " + ", ".join(missing))

    def test_entries_are_complete(self):
        have = entries()
        self.assertGreaterEqual(len(have), 6)
        for repo, block in have.items():
            for field in ("used for: ", "HF tag: ", "licence files: "):
                self.assertIn(field, block, repo)
        self.assertIn(SHA256, (ROOT / "NOTICE").read_text(encoding="utf-8"))

    OBLIGATIONS = {  # page: what it must name (licence sections and Acceptable Use Policy items)
        "NOTICE": ("does not license use inside", "sections I.3, V.4", "section IV.2", "section IV.1", "MiniMax H3 Works",
                   "sections III.1, V.2", "section V.5", "sections III.2, III.4", "section V.3", "item 12", "item 13"),
        "README.md": ("§I.3, §V.4", "§IV.2", "§IV.1", "MiniMax H3 Works", "§III.1, §V.2", "§V.5", "§III.2, §III.4", "§V.3",
                      "item 12", "item 13", "](#model-license)"),
        "README.zh-TW.md": ("第 I.3、V.4 條", "第 IV.2 條", "第 IV.1 條", "第 III.1、V.2 條", "第 V.5 條",
                            "第 III.2、III.4 條", "接收者或使用者", "第 V.3 條", "第 12 條",
                            "第 13 條", "不在授權範圍內", "](#模型授權)"),
        "README.zh-CN.md": ("第 I.3、V.4 条", "第 IV.2 条", "第 IV.1 条", "第 III.1、V.2 条", "第 V.5 条",
                            "第 III.2、III.4 条", "接收者或用户", "第 V.3 条", "第 12 条",
                            "第 13 条", "不在许可范围内", "](#模型许可证)"),
        "README.ja.md": ("第 I.3 条、第 V.4 条", "第 IV.2 条", "第 IV.1 条", "第 III.1 条、第 V.2 条", "第 V.5 条",
                         "第 III.2 条、第 III.4 条", "受領者または利用者", "第 V.3 条", "第 12 項",
                         "第 13 項", "ライセンスされていません", "](#モデルのライセンス)"),
    }

    def test_every_page_states_the_obligations_and_links_the_pinned_text(self):
        page = re.search(r'LICENSE_PAGE = \("([^"]+)"\s+"([^"]+)"\)',
                         (ROOT / "h3mac_nodes" / "skill.py").read_text(encoding="utf-8"))
        page = page.group(1) + page.group(2)
        for name, marks in self.OBLIGATIONS.items():
            text = (ROOT / name).read_text(encoding="utf-8")
            for mark in marks + (page,):
                self.assertIn(mark, text, name)
            self.assertNotIn("MiniMax-H3/blob/main/" + "LICENSE", text, name)


if __name__ == "__main__":
    unittest.main()
