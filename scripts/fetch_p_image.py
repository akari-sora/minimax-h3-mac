#!/usr/bin/env python3
"""Download, verify and derive the P-Image-OSS inputs listed in minimax_h3_mlx/p_image_assets.json.

    python scripts/fetch_p_image.py --models ~/h3/models --dit-config <FL2VA INT8 DiT>/config.json [--check]

Every file comes from its pinned revision and must match the recorded size and sha256; the PEFT LoRA is then
built with scripts/convert_p_image_lora.py and must match its recorded sha256 too. ``--check`` verifies what is
on disk without downloading. Re-running resumes and skips files that already verify.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx import license_gate  # noqa: E402  (standard library only)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "minimax_h3_mlx" / "p_image_assets.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, size: int, digest: str) -> str | None:
    if not path.is_file():
        return "missing"
    if path.stat().st_size != size:
        return f"size {path.stat().st_size} != {size}"
    if sha256(path) != digest:
        return "sha256 differs"
    return None


def store_digest(store_manifest: dict) -> tuple[str, list[tuple[str, str, int]]]:
    rows = sorted((e["file"], e["sha256"], int(e["bytes"])) for sec in ("blocks", "refiner")
                  for e in store_manifest.get(sec, {}).values())
    return hashlib.sha256("".join(f"{f} {s} {b}\n" for f, s, b in rows).encode()).hexdigest(), rows


def verify_store(root: Path, row: dict) -> str | None:
    digest, rows = store_digest(json.loads((root / "w8a8_manifest.json").read_text()))
    if digest != row["digest"]:
        return f"store digest {digest[:12]} != {row['digest'][:12]} (a different build)"
    for name, digest_file, size in rows:
        problem = verify(root / name, size, digest_file)
        if problem:
            return f"{name}: {problem}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", required=True, help="models directory (files land under <models>/<target>/<path>)")
    ap.add_argument("--dit-config", required=True, help="the FL2VA DiT config.json the LoRA conversion reads")
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    license_gate.add_argument(ap)
    args = ap.parse_args()
    if not args.check:
        license_gate.gate(args, "downloading P-Image-OSS", args.models)
    models = Path(args.models).expanduser()
    manifest = json.loads(MANIFEST.read_text())
    bad = []
    for row in manifest["files"]:
        dest_dir = models / manifest["targets"][row["repo"]]
        path = dest_dir / row["path"]
        problem = verify(path, row["size_bytes"], row["sha256"])
        if problem and not args.check:
            from huggingface_hub import hf_hub_download

            print(f"fetch {row['repo']}@{row['revision'][:7]} {row['path']} ({row['size_bytes'] / 1e9:.2f} GB)", flush=True)
            hf_hub_download(row["repo"], row["path"], revision=row["revision"], local_dir=str(dest_dir))
            problem = verify(path, row["size_bytes"], row["sha256"])
        print(f"{'ok  ' if not problem else 'BAD '} {path}" + (f": {problem}" if problem else ""), flush=True)
        if problem:
            bad.append(str(path))
    for row in manifest["derived"]:
        path = models / row["path"]
        problem = verify(path, row["size_bytes"], row["sha256"])
        if problem and not args.check and not bad:
            src = models / row["from"][0]
            subprocess.run([sys.executable, str(ROOT / "scripts" / "convert_p_image_lora.py"), "--source", str(src),
                            "--config", args.dit_config, "--output", str(path),
                            "--source-revision", next(r["revision"] for r in manifest["files"] if r["path"] in row["from"][0])],
                           check=True)
            problem = verify(path, row["size_bytes"], row["sha256"])
        print(f"{'ok  ' if not problem else 'BAD '} {path}" + (f": {problem}" if problem else ""), flush=True)
        if problem:
            bad.append(str(path))
    for row in manifest.get("stores", []):
        root = models / row["path"]
        if not (root / "w8a8_manifest.json").is_file():
            print(f"skip {root} (optional; build it with {row['tool'].split(' ')[0]})", flush=True)
            continue
        problem = verify_store(root, row)
        print(f"{'ok  ' if not problem else 'BAD '} {root}" + (f": {problem}" if problem else ""), flush=True)
        if problem:
            bad.append(str(root))
    if bad:
        print(f"{len(bad)} file(s) do not verify", file=sys.stderr)
        return 1
    print("all P-Image-OSS inputs verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
