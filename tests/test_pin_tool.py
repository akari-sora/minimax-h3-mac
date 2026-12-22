"""tools/pin_skill.py on a copy of the pack and a local git repository that stands in for the skill (no network)."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = "a" * 40


@unittest.skipUnless(shutil.which("git"), "needs git")
class PinTool(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="pin-tool-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.pack, self.src = self.dir / "pack", self.dir / "src"
        shutil.copytree(ROOT, self.pack, ignore=shutil.ignore_patterns(".git", "skill", "__pycache__"))
        folder = self.src / "h3-multimodal-colab"
        (folder / "mac").mkdir(parents=True)
        (folder / "SKILL.md").write_text("skill\n", encoding="utf-8")
        (folder / "mac" / "engine.json").write_text(json.dumps(
            {"repo": "o/e", "base": "b", "fork_branch": "m", "fork_commit": ENGINE}), encoding="utf-8")
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "s")
        self.commit = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.src), *args], check=True, capture_output=True, text=True).stdout

    def pin(self, *args):
        return subprocess.run([sys.executable, str(self.pack / "tools" / "pin_skill.py"), self.commit, "--git",
                               str(self.src), *args], capture_output=True, text=True)

    def test_moves_the_pin_the_links_and_the_engine_release(self):
        old = json.loads((self.pack / "pin.json").read_text(encoding="utf-8"))["skill"]["commit"]
        r = self.pin("--engine", ENGINE, "--engine-tag", "v9.8.7")
        self.assertEqual(r.returncode, 0, r.stderr)
        pin = json.loads((self.pack / "pin.json").read_text(encoding="utf-8"))
        self.assertEqual((pin["skill"]["commit"], pin["engine"]["fork"]["commit"]), (self.commit, ENGINE))
        self.assertEqual(len((self.pack / "skill-manifest.sha256").read_text(encoding="utf-8").splitlines()), 2)
        readmes = sorted(self.pack.glob("README*.md"))
        self.assertGreaterEqual(len(readmes), 4)
        for f in readmes:
            text = f.read_text(encoding="utf-8")
            self.assertNotIn(old, text, f.name)
            self.assertIn(self.commit, text, f.name)
            self.assertIn("v9.8.7](https://github.com/akari-sora/minimax-h3-mac/tree/v9.8.7)", text, f.name)

    def test_another_engine_commit_changes_nothing(self):
        before = {f.name: f.read_bytes() for f in self.pack.iterdir() if f.is_file()}
        r = self.pin("--engine", "b" * 40)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the skill pins engine", r.stderr)
        self.assertEqual(before, {f.name: f.read_bytes() for f in self.pack.iterdir() if f.is_file()})


if __name__ == "__main__":
    unittest.main()
