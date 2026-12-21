"""Move the pack's skill pin: download the tarball of a public h3-colab-skill commit and rewrite pin.json and
skill-manifest.sha256 from it (the same download and unpack code install.py uses).

    python tools/pin_skill.py <full commit sha> [--repo owner/name] [--subdir h3-multimodal-colab]

The engine pin is the skill's business (its mac/engine.json: upstream tarball at `base` plus the skill's patches,
which make the fork's `fork_commit`); it is copied into pin.json for reference only.
"""
import argparse
import json
import re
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
    a = ap.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        sys.exit("give the full 40-character commit sha")
    old = json.loads(skill.PIN_FILE.read_text(encoding="utf-8"))
    p = dict(old["skill"], commit=a.commit)
    if a.repo:
        p["repo"] = a.repo
    if a.subdir:
        p["subdir"] = a.subdir
    files = skill.unpack(skill.fetch(skill.tarball_url(p)), p["subdir"])
    clash = [f for f in ("VERSION", "MANIFEST.sha256") if f in files]
    if clash:   # install writes these two itself; a copy in the tarball would never verify
        sys.exit(f"the skill folder already has {', '.join(clash)}: install.py would overwrite it; refusing")
    engine = json.loads(files["mac/engine.json"])
    (skill.PACK / p["files"]).write_text(skill.manifest_text(files), encoding="utf-8")
    new = dict(old, skill=p, engine={
        "upstream": {"repo": engine["repo"], "base": engine["base"]},
        "fork": {"repo": a.engine_fork, "branch": engine.get("fork_branch"), "commit": engine["fork_commit"]}})
    skill.PIN_FILE.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
    for readme in sorted(skill.PACK.glob("README*.md")):   # links to the pinned commit move with the pin
        text = readme.read_text(encoding="utf-8")
        if old["skill"]["commit"] in text:
            readme.write_text(text.replace(old["skill"]["commit"], a.commit), encoding="utf-8")
    print(f"skill {p['repo']}@{a.commit[:12]}: {len(files)} files; engine {engine['fork_commit'][:12]}")


if __name__ == "__main__":
    main()
