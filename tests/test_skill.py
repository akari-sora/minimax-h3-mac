"""skill.py: unpacking, pin verification and install, on a synthetic tarball (no network)."""
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from h3mac_nodes import skill  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
FILES = {"scripts/h3mac.sh": b"#!/bin/sh\necho h3mac\n", "scripts/h3mac.py": b"print('x')\n",
         "mac/engine.json": b'{"repo": "o/e", "base": "b", "fork_commit": "f", "fork_branch": "m"}'}


def tarball(files, top=f"h3-colab-skill-{COMMIT}", subdir="h3-multimodal-colab", extra=()):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for rel, data in files.items():
            info = tarfile.TarInfo(f"{top}/{subdir}/{rel}")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        info = tarfile.TarInfo(f"{top}/README.md")   # outside the subdir: ignored
        info.size = 2
        t.addfile(info, io.BytesIO(b"hi"))
        for member in extra:
            t.addfile(member)
    return buf.getvalue()


class SkillTest(unittest.TestCase):
    def setUp(self):
        self.pack = Path(tempfile.mkdtemp())
        (self.pack / "skill-manifest.sha256").write_text(skill.manifest_text(FILES))
        (self.pack / "pin.json").write_text(json.dumps({"skill": {
            "repo": "o/s", "commit": COMMIT, "subdir": "h3-multimodal-colab", "files": "skill-manifest.sha256"}}))
        self.saved = skill.PACK, skill.PIN_FILE, os.environ.pop("H3_SKILL_DIR", None)
        skill.PACK, skill.PIN_FILE = self.pack, self.pack / "pin.json"

    def tearDown(self):
        skill.PACK, skill.PIN_FILE, env = self.saved
        os.environ.pop("H3_SKILL_DIR", None)
        if env is not None:
            os.environ["H3_SKILL_DIR"] = env
        shutil.rmtree(self.pack, ignore_errors=True)

    def test_install_writes_verified_copy(self):
        root = skill.install(log=lambda m: None, data=tarball(FILES))
        self.assertEqual(root, self.pack / "skill")
        self.assertEqual((root / "VERSION").read_text().strip(), COMMIT)
        self.assertEqual(skill.read_manifest(root / "MANIFEST.sha256"), skill.read_manifest(self.pack / "skill-manifest.sha256"))
        self.assertTrue(os.access(root / "scripts" / "h3mac.sh", os.X_OK))
        self.assertFalse((root / "README.md").exists())
        ok, text = skill.status()
        self.assertTrue(ok, text)

    def test_second_install_is_a_no_op(self):
        skill.install(log=lambda m: None, data=tarball(FILES))
        calls = []
        skill.install(log=calls.append, data=b"not a tarball")   # intact copy: nothing fetched or unpacked
        self.assertEqual(calls, [])

    def test_changed_file_is_refused_and_old_copy_kept(self):
        skill.install(log=lambda m: None, data=tarball(FILES))
        (self.pack / "skill" / "scripts" / "h3mac.py").write_text("tampered")
        ok, text = skill.status()
        self.assertFalse(ok)
        self.assertIn("scripts/h3mac.py", text)
        bad = dict(FILES, **{"scripts/h3mac.py": b"evil\n"})
        with self.assertRaisesRegex(skill.SkillError, "1 different"):
            skill.install(log=lambda m: None, data=tarball(bad))
        self.assertEqual((self.pack / "skill" / "scripts" / "h3mac.py").read_text(), "tampered")
        skill.install(log=lambda m: None, data=tarball(FILES))   # a good tarball repairs it
        self.assertTrue(skill.status()[0])

    def test_extra_and_missing_files_are_refused(self):
        with self.assertRaisesRegex(skill.SkillError, "1 extra"):
            skill.install(log=lambda m: None, data=tarball(dict(FILES, **{"x.py": b"1"})))
        less = dict(FILES)
        less.pop("mac/engine.json")
        with self.assertRaisesRegex(skill.SkillError, "1 missing"):
            skill.install(log=lambda m: None, data=tarball(less))

    def test_links_and_escapes_are_refused(self):
        link = tarfile.TarInfo(f"h3-colab-skill-{COMMIT}/h3-multimodal-colab/scripts/link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        with self.assertRaisesRegex(skill.SkillError, "non-file"):
            skill.unpack(tarball(FILES, extra=[link]), "h3-multimodal-colab")
        esc = tarfile.TarInfo(f"h3-colab-skill-{COMMIT}/h3-multimodal-colab/../../evil")
        with self.assertRaisesRegex(skill.SkillError, "unsafe path"):
            skill.unpack(tarball(FILES, extra=[esc]), "h3-multimodal-colab")

    def test_wrong_version_is_not_ok(self):
        skill.install(log=lambda m: None, data=tarball(FILES))
        (self.pack / "skill" / "VERSION").write_text("f" * 40 + "\n")
        ok, text = skill.status()
        self.assertFalse(ok)
        self.assertIn("pins 0123456789ab", text)

    def test_external_skill_dir_is_used_as_is(self):
        ext = Path(tempfile.mkdtemp())
        (ext / "scripts").mkdir()
        (ext / "scripts" / "h3mac.sh").write_text("#!/bin/sh\n")
        os.environ["H3_SKILL_DIR"] = str(ext)
        self.assertEqual(skill.install(log=lambda m: None, data=b"unused"), ext.resolve())
        ok, text = skill.status()
        self.assertTrue(ok)
        self.assertIn("H3_SKILL_DIR", text)
        shutil.rmtree(ext)

    def test_setup_command_names_the_home(self):
        old = os.environ.pop("H3MAC_HOME", None)
        try:
            self.assertEqual(skill.setup_command(Path("/a b/skill")), "sh '/a b/skill/scripts/h3mac.sh' setup")
            os.environ["H3MAC_HOME"] = "/x y/h3"
            self.assertEqual(skill.setup_command(Path("/s")), "H3MAC_HOME='/x y/h3' sh /s/scripts/h3mac.sh setup")
        finally:
            os.environ.pop("H3MAC_HOME", None)
            if old is not None:
                os.environ["H3MAC_HOME"] = old

    def test_a_non_tarball_download_is_a_skill_error(self):
        for junk in (b"<html>captive portal</html>", b"\x1f\x8b\x08garbage", b""):
            with self.assertRaises(skill.SkillError):
                skill.install(log=lambda m: None, data=junk)
        self.assertFalse((self.pack / "skill").exists())

    def test_unwritable_target_is_a_skill_error(self):
        self.pack.chmod(0o500)
        try:
            with self.assertRaisesRegex(skill.SkillError, "could not install"):
                skill.install(log=lambda m: None, data=tarball(FILES))
        finally:
            self.pack.chmod(0o700)

    def test_relative_skill_dir_is_resolved(self):
        ext = Path(tempfile.mkdtemp())
        (ext / "scripts").mkdir()
        (ext / "scripts" / "h3mac.sh").write_text("#!/bin/sh\n")
        cwd = os.getcwd()
        os.chdir(ext.parent)
        try:
            os.environ["H3_SKILL_DIR"] = ext.name
            self.assertEqual(skill.skill_dir(), ext.resolve())
            self.assertTrue(skill.runner().is_absolute())
        finally:
            os.chdir(cwd)
            shutil.rmtree(ext)

    def test_url(self):
        self.assertEqual(skill.tarball_url(), f"https://codeload.github.com/o/s/tar.gz/{COMMIT}")


class ShippedPinTest(unittest.TestCase):
    """The pin that ships with the pack is consistent; H3_NET_TESTS=1 also downloads and verifies it."""

    def test_manifest_matches_pin(self):
        p = skill.pin()
        self.assertRegex(p["commit"], r"^[0-9a-f]{40}$")
        m = skill.pinned_manifest()
        self.assertIn("scripts/h3mac.sh", m)
        self.assertIn("mac/engine.json", m)
        self.assertTrue(all(len(d) == 64 for d in m.values()))

    @unittest.skipUnless(os.environ.get("H3_NET_TESTS") == "1", "network test (H3_NET_TESTS=1)")
    def test_download_matches_pin(self):
        p = skill.pin()
        files = skill.unpack(skill.fetch(skill.tarball_url(p)), p["subdir"])
        skill.verify(files, skill.pinned_manifest())
        engine = json.loads(files["mac/engine.json"])
        pin = json.loads(skill.PIN_FILE.read_text())
        self.assertEqual(engine["fork_commit"], pin["engine"]["fork"]["commit"])
        self.assertEqual(engine["base"], pin["engine"]["upstream"]["base"])
        fields = [re.search(r"^FIELDS = (\(.*?\))$", text, re.S | re.M)[1] for text in (
            files["scripts/h3run.py"].decode("utf-8"),
            (HERE / "fake_skill" / "scripts" / "fake_h3mac.py").read_text(encoding="utf-8"))]
        self.assertEqual(*(set(re.findall(r'"(\w+)"', f)) for f in fields))   # the stand-in refuses what the skill refuses


if __name__ == "__main__":
    unittest.main()
