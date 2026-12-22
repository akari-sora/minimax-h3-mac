"""The pinned H3 skill: where it lives, whether it is intact, and installing it.

Standard library only: ComfyUI-Manager runs install.py (which calls install()) before ComfyUI imports the nodes.

The skill is the Mac runner of h3-colab-skill (scripts/h3mac.sh). It owns everything heavy: the engine pin
(mac/engine.json: upstream tarball sha256, patches, a per-file engine manifest), `uv sync --frozen`, the models, the
job planner and every engine switch. This pack only pins the skill: one commit plus the sha256 of every file
(skill-manifest.sha256). The installed folder gets VERSION (the commit) and MANIFEST.sha256, the same two files the
skill's own release tarball carries, so `h3mac.sh check` verifies it the same way.
"""
import fcntl
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zlib
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
PIN_FILE = PACK / "pin.json"
MAX_TARBALL = 64 * 1024 * 1024   # the skill is about 2 MB; anything this large is not it


class SkillError(RuntimeError):
    pass


def pin():
    return json.loads(PIN_FILE.read_text(encoding="utf-8"))["skill"]


def pinned_manifest():
    return read_manifest(PACK / pin()["files"])


def read_manifest(path):
    """`<sha256>  <relative path>` lines (shasum -a 256 format) -> {path: sha256}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            out[rel] = digest
    return out


def manifest_text(files):
    """{relative path: bytes} -> shasum -a 256 lines sorted by path (the skill's MANIFEST.sha256 format)."""
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {rel}\n" for rel, data in sorted(files.items()))


def skill_dir():
    """H3_SKILL_DIR (an existing skill folder, used as it is) or the copy this pack installs next to itself."""
    env = os.environ.get("H3_SKILL_DIR")
    return Path(env).expanduser().resolve() if env else PACK / "skill"


def external():
    return bool(os.environ.get("H3_SKILL_DIR"))


def runner(root=None):
    return Path(root or skill_dir()) / "scripts" / "h3mac.sh"


# the model licence at the revision NOTICE lists (sha256 59b99642...); H3 Mac Check names it before the setup command
LICENSE_PAGE = ("https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/"
                "LICENSE")


def setup_command(root=None):
    """The one terminal command that installs the engine and models for this skill, with H3MAC_HOME when set."""
    cmd = f"sh {shlex.quote(str(runner(root)))} setup"
    home = os.environ.get("H3MAC_HOME")
    return f"H3MAC_HOME={shlex.quote(home)} {cmd}" if home else cmd


def mismatches(root, manifest):
    """Files under root that are missing or whose sha256 differs."""
    bad = []
    for rel, digest in manifest.items():
        f = Path(root) / rel
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def status(root=None):
    """(ok, text). The bundled copy must be the pinned commit with every file intact; an H3_SKILL_DIR only needs
    its runner (it is the user's own install, at whatever version they keep)."""
    root = Path(root or skill_dir())
    if not runner(root).is_file():
        return False, f"no H3 skill at {root}"
    version = (root / "VERSION").read_text(encoding="utf-8").strip() if (root / "VERSION").is_file() else None
    if external() and root == skill_dir():
        return True, f"H3_SKILL_DIR {root} (skill {(version or 'unknown')[:12]})"
    p = pin()
    if version != p["commit"]:
        return False, f"skill at {root} is {(version or 'unknown')[:12]}, this pack pins {p['commit'][:12]}"
    bad = mismatches(root, pinned_manifest())
    if bad:
        return False, f"{len(bad)} skill files differ from the pin: {', '.join(bad[:3])}"
    return True, f"skill {p['repo']}@{p['commit'][:12]} ({len(pinned_manifest())} files verified)"


def tarball_url(p=None):
    p = p or pin()
    return f"https://codeload.github.com/{p['repo']}/tar.gz/{p['commit']}"


def fetch(url):
    """curl first (it uses the system trust store; a python.org Python may have no CA bundle), urllib if not."""
    curl = shutil.which("curl")
    if curl:
        r = subprocess.run([curl, "-q", "-fsSL", "--max-time", "300", "--max-filesize", str(MAX_TARBALL), url],
                           capture_output=True)   # -q first: ignore the user's ~/.curlrc
        if r.returncode == 0:
            return r.stdout
        err = r.stderr.decode("utf-8", "replace").strip()
    else:
        err = "no curl"
    try:
        with urllib.request.urlopen(url, timeout=300) as resp:
            data = resp.read(MAX_TARBALL + 1)
    except OSError as e:
        raise SkillError(f"download failed: {url}: {err}; {e}") from e
    if len(data) > MAX_TARBALL:
        raise SkillError(f"download too large: {url}")
    return data


def unpack(data, subdir):
    """{relative path: bytes} of the regular files under <top>/<subdir>/ in a GitHub tarball. Links, devices and
    paths that leave the folder are refused, not skipped: the pin covers every file."""
    try:
        return _unpack(data, subdir)
    except (tarfile.TarError, zlib.error, EOFError, OSError) as e:   # e.g. an HTML error page instead of a tarball
        raise SkillError(f"the downloaded skill is not a readable tarball ({type(e).__name__}: {e})") from None


def _unpack(data, subdir):
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        for m in t.getmembers():
            parts = m.name.split("/")
            if len(parts) < 3 or parts[1] != subdir:
                continue
            rel = "/".join(parts[2:])
            if not rel or m.isdir():
                continue
            if not m.isfile():
                raise SkillError(f"unexpected non-file in the skill tarball: {m.name}")
            if rel.startswith("/") or ".." in rel.split("/"):
                raise SkillError(f"unsafe path in the skill tarball: {m.name}")
            files[rel] = t.extractfile(m).read()
    if not files:
        raise SkillError(f"no {subdir}/ folder in the skill tarball")
    return files


def verify(files, manifest):
    """The tarball's files must be exactly the pinned list, byte for byte."""
    got = {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}
    missing = sorted(set(manifest) - set(got))
    extra = sorted(set(got) - set(manifest))
    wrong = sorted(rel for rel in set(got) & set(manifest) if got[rel] != manifest[rel])
    if missing or extra or wrong:
        raise SkillError("the downloaded skill does not match the pin: "
                         f"{len(missing)} missing, {len(extra)} extra, {len(wrong)} different "
                         f"({', '.join((missing + extra + wrong)[:3])})")


def install(force=False, log=print, data=None):
    """Download the pinned skill, check every file, and put it at skill_dir(). Nothing to do when the copy there is
    already intact. Returns the folder. A lock file serialises installers (ComfyUI-Manager's install.py and a node
    run); the new copy replaces the old one with two renames, so a failure leaves the old copy or none, never a
    mixed one, and the next run installs again."""
    if external():
        root = skill_dir()
        if not runner(root).is_file():
            raise SkillError(f"H3_SKILL_DIR={root} has no scripts/h3mac.sh")
        return root
    root = skill_dir()
    try:
        root.parent.mkdir(parents=True, exist_ok=True)
        with open(root.parent / ".skill-install.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _install_locked(root, force, log, data)
    except OSError as e:
        raise SkillError(f"could not install the skill at {root}: {e}") from None


def _install_locked(root, force, log, data):
    ok, _ = status(root)
    if ok and not force:
        return root
    p = pin()
    log(f"[H3 Mac] fetching skill {p['repo']}@{p['commit'][:12]}")
    files = unpack(data if data is not None else fetch(tarball_url(p)), p["subdir"])
    verify(files, pinned_manifest())
    tmp = Path(tempfile.mkdtemp(prefix=".skill-", dir=root.parent))
    try:
        for rel, blob in files.items():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(blob)
            if rel.endswith(".sh"):
                dst.chmod(0o755)
        (tmp / "VERSION").write_text(p["commit"] + "\n", encoding="utf-8")
        (tmp / "MANIFEST.sha256").write_text(manifest_text(files), encoding="utf-8")
        old = root.with_name(root.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        if root.exists():
            root.rename(old)
        tmp.rename(root)
        if old.exists():
            shutil.rmtree(old)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    log(f"[H3 Mac] skill installed at {root} ({len(files)} files verified)")
    return root
