"""Move the pack's skill pin: download the tarball of a public h3-colab-skill commit and rewrite pin.json and
skill-manifest.sha256 from it (the same download and unpack code install.py uses).

    python tools/pin_skill.py <full commit sha> [--repo owner/name] [--subdir h3-multimodal-colab]
        [--engine <full commit sha>] [--engine-tag v0.3.0] [--git <local checkout>]

--engine stops when the skill pins another engine commit. --engine-tag moves the engine release the READMEs name.
--git reads the skill commit from a local checkout, for a release prepared before the skill is published; install.py
always downloads, and checks the same sha256 list.

The engine pin is the skill's business (its mac/engine.json: upstream tarball at `base` plus the skill's patches,
which make the fork's `fork_commit`); it is copied into pin.json for reference only.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from h3mac_nodes import skill  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("commit")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--subdir", default=None)
    ap.add_argument("--engine-fork", default="akari-sora/minimax-h3-mac",
                    help="the public repository that has the engine's fork_commit (engine.json names only upstream)")
    ap.add_argument("--engine", default=None, help="the engine commit the skill must pin")
    ap.add_argument("--engine-tag", default=None, help="the engine release for the READMEs, e.g. v0.3.0")
    ap.add_argument("--git", default=None, help="read the skill commit from this local checkout, no download")
    a = ap.parse_args()
    for sha in (a.commit, a.engine):
        if sha is not None and not re.fullmatch(r"[0-9a-f]{40}", sha):
            sys.exit("give the full 40-character commit sha")
    if a.engine_tag and not re.fullmatch(r"v\d+\.\d+\.\d+", a.engine_tag):
        sys.exit("--engine-tag looks like v0.3.0")
    old = json.loads(skill.PIN_FILE.read_text(encoding="utf-8"))
    p = dict(old["skill"], commit=a.commit)
    if a.repo:
        p["repo"] = a.repo
    if a.subdir:
        p["subdir"] = a.subdir
    if a.git:
        data = subprocess.run(["git", "-C", a.git, "archive", "--format=tar.gz", f"--prefix=skill-{a.commit}/", a.commit],
                              check=True, capture_output=True).stdout
    else:
        data = skill.fetch(skill.tarball_url(p))
    files = skill.unpack(data, p["subdir"])
    clash = [f for f in ("VERSION", "MANIFEST.sha256") if f in files]
    if clash:   # install writes these two itself; a copy in the tarball would never verify
        sys.exit(f"the skill folder already has {', '.join(clash)}: install.py would overwrite it; refusing")
    engine = json.loads(files["mac/engine.json"])
    if a.engine and engine["fork_commit"] != a.engine:
        sys.exit(f"the skill pins engine {engine['fork_commit']}, not {a.engine}")
    (skill.PACK / p["files"]).write_text(skill.manifest_text(files), encoding="utf-8")
    new = dict(old, skill=p, engine={
        "upstream": {"repo": engine["repo"], "base": engine["base"]},
        "fork": {"repo": a.engine_fork, "branch": engine.get("fork_branch"), "commit": engine["fork_commit"]}})
    skill.PIN_FILE.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
    for readme in sorted(skill.PACK.glob("README*.md")):   # links to the pinned commit move with the pin
        text = readme.read_text(encoding="utf-8")
        new_text = text.replace(old["skill"]["commit"], a.commit)
        if a.engine_tag:   # [engine v0.2.0](https://github.com/<fork>/tree/v0.2.0)
            new_text = re.sub(r"v\d+\.\d+\.\d+(\]\(https://github\.com/" + re.escape(a.engine_fork) + r"/tree/)v\d+\.\d+\.\d+",
                              lambda m: a.engine_tag + m[1] + a.engine_tag, new_text)
        if new_text != text:
            readme.write_text(new_text, encoding="utf-8")
    print(f"skill {p['repo']}@{a.commit[:12]}: {len(files)} files; engine {engine['fork_commit'][:12]}")


if __name__ == "__main__":
    main()
