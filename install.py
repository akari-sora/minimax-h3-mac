"""ComfyUI-Manager runs this after cloning the pack: fetch the pinned H3 skill (about 2 MB) and check every file.
The engine and the models (about 200 GB of downloads) are not installed here: run the command the H3 Mac Check node prints.

    python install.py [--force]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h3mac_nodes import skill  # noqa: E402


def main():
    if sys.platform != "darwin":
        print("[H3 Mac] this pack runs on Apple Silicon Macs only; nothing installed")
        return
    try:
        root = skill.install(force="--force" in sys.argv)
    except skill.SkillError as e:
        print(f"[H3 Mac] skill install failed: {e}")
        print("[H3 Mac] the nodes retry on first use")
        return
    print(f"[H3 Mac] {skill.status(root)[1]}")
    print(f"[H3 Mac] engine and models: {skill.setup_command(root)}   (about 200 GB of downloads the first time)")


if __name__ == "__main__":
    main()
