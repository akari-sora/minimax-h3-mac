"""Accept the MiniMax H3 Community License before weights are fetched or a store is built.

The gate shows the licence's key terms, points at the full text, and records the sha256 of the licence file
the user accepted. A later run with a matching record does not ask again but still prints one line, so a build
never runs without the licence being named. Generation itself is not gated.

    python scripts/accept_license.py                     show the key terms and ask (type "accept")
    python scripts/accept_license.py --accept-license    accept without a prompt (agents); the terms are printed
    python scripts/accept_license.py --status            what is recorded, change nothing

Ways to accept, in order: a record for this text that says how and when; ``--accept-license`` (an agent passes it only
after the user agreed); ``MINIMAX_H3_ACCEPT_LICENSE=1`` or ``H3MAC_ACCEPT_LICENSE=1`` for a service or CI job that
runs for a user who agreed; an existing install, for the store builders: a W8A8 store, a 4-bit text encoder or a
streamed DiT that this repository's own scripts built earlier under a ``models`` folder, told by what they write in
their manifest. Downloads do not count, not even the calibrated INT8 DiT or the MLX LoRA, which come with a
``quant_config.json`` or ``conversion_manifest.json`` of the same name. The terms are printed once and the record
says ``"via": "existing-install"``. Last, typing ``accept`` at the prompt when stdin is a terminal.
Anything else refuses with exit code 65 before any work starts. Offline, the flag, a switch, an existing install and a
typed ``accept`` still work: the built-in key terms and the licence URL are printed and the record has
``"file": null``. Where the record cannot be written (a read-only ``~/.config``), the flag, a switch and an existing
install go on with a warning; a person at a terminal is stopped with exit code 65 before reading the terms. Both name
``MINIMAX_H3_LICENSE_RECORD``, which can point somewhere writable.

An ``existing-install`` record means that nobody was asked. It is enough to go on, and it never replaces a yes. A yes
replaces it: the flag or a switch in any script, or ``accept`` typed in ``accept_license.py``, the only script that
asks a person who has such a record. When a builder or fetcher cannot replace it (a text with another sha256, a folder
it cannot write), it goes on with one warning line, without the terms, and does not try again in the same process.
``accept_license.py`` is there to record a yes: it exits with 65 whenever the yes was not saved.

The licence text is the file ``LICENSE`` of MiniMaxAI/MiniMax-H3 at the revision the docs pin. It is read from
``MINIMAX_H3_LICENSE_FILE``, a ``LICENSE`` next to (or up to three folders above) the weights a script was given,
``models/MiniMax-H3/LICENSE``, or the copy kept beside the record; failing those it is downloaded (17.6 KB), which
is said first.
Any copy must have the pinned sha256. The record (``MINIMAX_H3_LICENSE_RECORD``, default
``$XDG_CONFIG_HOME`` or ``~/.config``, then ``minimax-h3-mlx/license-accepted.json``) is plain JSON that
h3-colab-skill writes in the same shape; ``via`` says how it was accepted.
Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Mapping, TextIO

LICENSE_NAME = "MiniMax H3 Community License Agreement"
LICENSE_REPO = "MiniMaxAI/MiniMax-H3"
LICENSE_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
LICENSE_SHA256 = "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"
LICENSE_SIZE = 17604
LICENSE_URL = f"https://huggingface.co/{LICENSE_REPO}/resolve/{LICENSE_REVISION}/LICENSE"
LICENSE_PAGE = f"https://huggingface.co/{LICENSE_REPO}/blob/{LICENSE_REVISION}/LICENSE"

ACCEPT_ENV_VAR = "MINIMAX_H3_ACCEPT_LICENSE"  # the asset manager's existing switch
ACCEPT_ENV_VARS = (ACCEPT_ENV_VAR, "H3MAC_ACCEPT_LICENSE")  # the second one is the Mac skill's, for services and CI
RECORD_ENV_VAR = "MINIMAX_H3_LICENSE_RECORD"
FILE_ENV_VAR = "MINIMAX_H3_LICENSE_FILE"
LICENSE_FAILURE = 65
_TRUE_VALUES = {"1", "true", "yes", "y", "on", "accepted"}
_ACCEPT_WORDS = {"accept"}  # what the prompt asks for, nothing looser
UNASKED = "existing-install"  # the ``via`` of a record made without asking anybody
_not_replaced: dict[Path, str] = {}  # such records a yes could not replace in this process, and why
STORE_MANIFESTS = ("w8a8_manifest.json", "quant_config.json")
_TEXT_ENCODER_KEYS = {"num_layers", "quantized_tensors", "source_bytes", "output_bytes"}  # quantize_text_encoder.py

KEY_TERMS = """\
{name}, key terms (a summary; the full text governs):
  1. Territory. The licence applies only in its Applicable Territory: worldwide except the European Union,
     the United Kingdom, the Republic of Korea and the United States of America (sections I.3, I.5, II).
  2. Outputs (section V.4). You may not use, reproduce, modify, distribute or display the MiniMax H3 Works
     or any of their Outputs or results outside the Applicable Territory.
  3. AI-generated label (Acceptable Use Policy, Exhibit A item 12). Content you share in any public
     environment must clearly and prominently disclose that it is machine-generated. The licence also
     encourages an AI-generation identifier in the files (section III.3.b): pass --ai-label when generating.
  4. No impersonation (Acceptable Use Policy item 13). Do not impersonate another person without that
     person's consent, authorization or lawful right. This covers voice references and lip sync: use only
     faces and voices you have the right to use.
  5. "MiniMax H3" on a commercial product (section IV.2); revenue above US$20 million (section IV.1): a
     commercial product or service that uses MiniMax H3 or the MiniMax H3 Works (Model Derivatives included)
     shows "MiniMax H3" prominently in its user interface. "You shall obtain a separate, prior written
     authorization from MiniMax by contacting api@minimax.io […] if your commercial products and services
     generate more than 20 million US dollars (or equivalent in other currencies) in yearly revenue."
  6. People you give access to (sections III.1, V.2): before giving anyone access to the Works or to a product
     or service that includes them, bind each recipient or user to enforceable terms at least as protective as
     section V and Exhibit A, and tell them those restrictions apply. "You must provide a copy of this Agreement
     to all such Third Parties who receive the MiniMax H3 Works or use your products or services related
     thereto."
  7. A product or service others generate with (section V.5): "If you provide or make available to any Third
     Party a product, service, or Hosted Service that permits the generation of Outputs using MiniMax H3 or any
     Model Derivative, you must, before making that product or service available and throughout its operation,
     implement, maintain, test, and periodically review reasonable and proportionate technical and
     organizational safeguards designed to prevent and mitigate access, uses, and Outputs that violate this
     Section V or Exhibit A". "You must not knowingly disable, materially weaken, or permit the circumvention of
     those safeguards. You must maintain a reasonably accessible mechanism for reporting suspected violations."
     After a good-faith report or actual knowledge of a violation, "you must promptly investigate and take
     reasonable steps within your control to stop or mitigate the violation".
  8. Files you pass on (sections III.2, III.4): "You must cause any modified files to carry prominent notices
     stating that you have modified such files", and "All distributions to Third Parties (other than through
     Hosted Services) must be accompanied by a 'NOTICE' text file containing the following notice: 'MiniMax H3
     is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights
     Reserved.'"
  9. No improving other models (section V.3): the Works and their Outputs may not be used to improve any other
     AI model (other than MiniMax H3 or its Model Derivatives).
  10. The rest of the Acceptable Use Policy (Exhibit A) applies too, for example: no unlawful or infringing
     use, no harm to minors, no false information to influence elections, no fake reviews or engagement, no
     harassment, no high-risk automated decisions, no military use.
  Full text: {path}
  sha256 {sha}, from {page}"""


class LicenseNotAccepted(SystemExit):
    """Raised (exit code 65) when the licence is not accepted; nothing has been fetched or built yet."""

    def __init__(self, message: str):
        super().__init__(LICENSE_FAILURE)
        self.message = message


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    """Call it where a value is read and keep ``env`` as it was passed: a traceback prints the arguments of a
    function, and the environment can hold secrets."""

    return os.environ if env is None else env


def default_record_path(env: Mapping[str, str] | None = None) -> Path:
    record = _env(env).get(RECORD_ENV_VAR)
    if record:
        return Path(record).expanduser()
    config = Path(_env(env).get("XDG_CONFIG_HOME") or Path.home() / ".config").expanduser()
    return config / "minimax-h3-mlx" / "license-accepted.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_record(path: str | Path) -> dict | None:
    """The record at ``path`` if it accepts the pinned licence text and says how and when, else None: the sha256
    alone is public and shows nothing."""

    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("sha256") != LICENSE_SHA256:
        return None
    return record if record.get("via") and record.get("accepted_at") else None


@contextlib.contextmanager
def _written_beside(path: Path, data: bytes):
    """``data`` in a file next to ``path``, to be renamed over it: mode 600, a name of its own (many processes may
    write at once), never left behind."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        yield tmp
    finally:
        with contextlib.suppress(OSError):  # gone once it was renamed
            os.unlink(tmp)


@contextlib.contextmanager
def _locked(folder: Path):
    """One writer at a time. The lock is on the folder itself, so it leaves no file; where a file system has no
    locks, the write goes on without."""

    fd = os.open(folder, os.O_RDONLY)
    try:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write_record(path: Path, record: dict) -> dict:
    """Returns the record that counts now: one made without asking does not replace a record that was saved in the
    meantime."""

    data = (json.dumps(record, indent=1, ensure_ascii=False) + "\n").encode()
    with _written_beside(path, data) as tmp, _locked(path.parent):
        saved = read_record(path) if record["via"] == UNASKED else None
        if saved is None:
            os.replace(tmp, path)
    return saved or record


def _writable(path: Path) -> bool:
    """Whether a record could be written at ``path``: asked before a person reads the terms and types accept."""

    try:
        if path.is_dir():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        return False


def _candidates(paths: Iterable[str | Path], record_path: Path) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        if not raw:
            continue
        p = Path(raw).expanduser()
        start = p if p.is_dir() else p.parent
        for folder in [start, *list(start.parents)[:3]]:
            out.append(folder / "LICENSE")
    out.append(Path("models") / "MiniMax-H3" / "LICENSE")
    out.append(record_path.parent / f"MiniMax-H3-LICENSE-{LICENSE_SHA256[:12]}.txt")
    return out


def find_license_file(paths: Iterable[str | Path] = (), env: Mapping[str, str] | None = None,
                      record_path: Path | None = None) -> Path | None:
    """A local copy with the pinned sha256. An explicit ``MINIMAX_H3_LICENSE_FILE`` that differs is refused."""

    record_path = record_path or default_record_path(env)
    explicit = _env(env).get(FILE_ENV_VAR)
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise LicenseNotAccepted(f"{FILE_ENV_VAR}={explicit}: no such file")
        if sha256_file(p) != LICENSE_SHA256:
            raise LicenseNotAccepted(
                f"{FILE_ENV_VAR}={explicit} is not the licence text this release pins (sha256 {LICENSE_SHA256[:12]}…, "
                f"{LICENSE_PAGE}); read and accept that one")
        return p
    for p in _candidates(paths, record_path):
        try:
            if p.is_file() and p.stat().st_size == LICENSE_SIZE and sha256_file(p) == LICENSE_SHA256:
                return p
        except OSError:
            continue
    return None


def fetch_license(opener: Callable | None = None, timeout: float = 30.0) -> bytes:
    """Download the pinned licence text; refuse a different sha256."""

    with (opener or urllib.request.urlopen)(LICENSE_URL, timeout=timeout) as response:
        data = response.read(LICENSE_SIZE + 1)
    if hashlib.sha256(data).hexdigest() != LICENSE_SHA256:
        raise LicenseNotAccepted(f"the licence downloaded from {LICENSE_URL} does not have the pinned sha256 "
                                 f"{LICENSE_SHA256[:12]}…; stopping")
    return data


def _keep_text(dest: Path, data: bytes) -> Path:
    with _written_beside(dest, data) as tmp:
        os.replace(tmp, dest)
    return dest


def _default_models_dirs() -> list[Path]:
    return [Path(__file__).resolve().parents[1] / "models", Path.cwd() / "models"]


def _models_roots(paths: Iterable[str | Path]) -> list[Path]:
    roots = []
    for p in paths:
        p = Path(p).expanduser().resolve()
        roots += [a for a in (p, *p.parents) if a.name == "models"][:1]
    roots += _default_models_dirs()
    seen = []
    for r in roots:
        if r not in seen and r.is_dir():
            seen.append(r)
    return seen


def _built_here(manifest: Path) -> bool:
    """True for the manifest of a store only this repository's scripts write. The published weights carry files of
    the same name (the INT8 DiT, the 4-bit DiT, the MLX LoRA), so the name alone says nothing."""

    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if manifest.name == "w8a8_manifest.json":  # convert_int8_w8a8.py, build_p_image_w8a8.py; never published
        return bool(data.get("blocks") or data.get("refiner"))
    if (manifest.parent / ".cache" / "huggingface").is_dir():  # what `hf download --local-dir` leaves
        return False
    algorithm = data.get("algorithm")
    tool = algorithm.get("tool") if isinstance(algorithm, dict) else None
    return tool == "scripts/build_stream_quant.py" or _TEXT_ENCODER_KEYS <= set(data)


def find_built_store(paths: Iterable[str | Path] = ()) -> Path | None:
    """A store this repository's scripts built before the licence step, under the ``models`` folder that holds
    ``paths`` or the usual ones: its own manifest beside non-empty safetensors. Downloaded weights are not one."""

    for root in _models_roots(paths):
        for depth in ("*/", "*/*/", "*/*/*/"):
            for name in STORE_MANIFESTS:
                for manifest in sorted(root.glob(depth + name)):
                    if not _built_here(manifest):
                        continue
                    store = manifest.parent
                    weights = [*store.glob("*.safetensors"), *store.glob("shards/*.safetensors")]
                    if any(w.is_file() and w.stat().st_size > 0 for w in weights):
                        return store
    return None


def key_terms(path: str | Path) -> str:
    return KEY_TERMS.format(name=LICENSE_NAME, path=path, sha=LICENSE_SHA256, page=LICENSE_PAGE)


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def require(
    purpose: str,
    *,
    accept: bool = False,
    paths: Iterable[str | Path] = (),
    env: Mapping[str, str] | None = None,
    stdin: TextIO | None = None,
    stream: TextIO | None = None,
    opener: Callable | None = None,
    by: str = "",
    existing: str | Path | None = None,
    ask: bool = False,
) -> dict:
    """Make sure the licence is accepted before ``purpose`` runs; returns the record.

    ``existing``: an output store from an earlier install (see :func:`find_built_store`); it goes on without a
    prompt and the record says ``existing-install``. ``ask`` (the accept script): with such a record a person at a
    terminal is still asked, and a yes that cannot replace it is not passed over. Raises :class:`LicenseNotAccepted`
    (exit code 65) when the licence is not accepted, before any work starts.
    """

    stdin = sys.stdin if stdin is None else stdin
    stream = sys.stderr if stream is None else stream
    record_path = default_record_path(env)
    record = read_record(record_path)
    switch = next((v for v in ACCEPT_ENV_VARS if _env(env).get(v, "").strip().lower() in _TRUE_VALUES), None)
    unasked = record is not None and record["via"] == UNASKED  # a yes replaces it
    if record is not None and not (unasked and (accept or switch or (ask and _is_tty(stdin)))):
        print(f"{LICENSE_NAME}: on record since {record['accepted_at']} ({record['via']}), "
              f"sha256 {LICENSE_SHA256[:12]}…, record {record_path}; {purpose}", file=stream, flush=True)
        return record

    replacing = unasked and not ask  # by the flag or a switch; the record that is there is enough to go on

    def go_on(why: str) -> dict:
        _not_replaced[record_path] = why
        print(f"warning: the licence record {record_path} still says {UNASKED}, the yes was not recorded: {why}; "
              f"{purpose}", file=stream, flush=True)
        return record

    if replacing and record_path in _not_replaced:
        return go_on(_not_replaced[record_path])
    if replacing and not _writable(record_path):
        return go_on(f"it cannot be written (set {RECORD_ENV_VAR} to a file you can write)")
    unwritable = (f"the acceptance cannot be recorded in {record_path}; nothing was fetched or built. Set "
                  f"{RECORD_ENV_VAR} to a file you can write, then run again")
    if not (accept or switch or existing is not None) and _is_tty(stdin) and not _writable(record_path):
        raise LicenseNotAccepted(unwritable)
    try:
        text = find_license_file(paths, env, record_path)
    except (LicenseNotAccepted, OSError):
        if replacing:
            return go_on(f"{FILE_ENV_VAR} does not name the pinned licence text")
        raise
    if text is None:
        keep = record_path.parent / f"MiniMax-H3-LICENSE-{LICENSE_SHA256[:12]}.txt"
        print(f"{LICENSE_NAME}: no copy on this machine, reading it from {LICENSE_URL}", file=stream, flush=True)
        data = None
        try:
            data = fetch_license(opener=opener)
        except LicenseNotAccepted:  # a different text: only an existing install goes on, with the built-in terms
            if replacing:
                return go_on("the download is not the pinned licence text")
            if existing is None:
                raise
        except Exception as exc:  # offline, proxy, HTTP error
            if not (accept or switch or existing is not None or _is_tty(stdin)):
                raise LicenseNotAccepted(
                    f"cannot read the {LICENSE_NAME} ({type(exc).__name__}: {exc}); nothing was fetched or built. "
                    f"Download it first: hf download {LICENSE_REPO} LICENSE --revision {LICENSE_REVISION} "
                    f"--local-dir models/MiniMax-H3 (or set {FILE_ENV_VAR} to a copy), then run again") from None
            print(f"cannot read the licence text ({type(exc).__name__}); the built-in key terms follow, the full text "
                  f"is at {LICENSE_PAGE}", file=stream, flush=True)
        if data is not None:
            try:
                text = _keep_text(keep, data)
            except OSError as exc:
                print(f"cannot keep the licence text in {keep.parent} ({type(exc).__name__}); set {RECORD_ENV_VAR} to a "
                      f"file in a folder you can write", file=stream, flush=True)

    print(key_terms(text or f"{LICENSE_PAGE} (no copy on this machine)"), file=stream, flush=True)
    if accept:
        method = "flag"
    elif switch:
        method = "env"
        print(f"accepted through {switch}=1 (for services and CI, on behalf of a user who agreed to these terms)",
              file=stream, flush=True)
    elif existing is not None:
        method = UNASKED
        print(f"an install from before the licence step ({existing}): going on, recorded as {UNASKED}",
              file=stream, flush=True)
    elif _is_tty(stdin):
        print(f"Type 'accept' to accept the {LICENSE_NAME} and continue ({purpose}); anything else stops: ",
              end="", file=stream, flush=True)
        answer = stdin.readline().strip().lower()
        if answer not in _ACCEPT_WORDS:
            raise LicenseNotAccepted(f"{LICENSE_NAME} not accepted; nothing was fetched or built")
        method = "tty"
    else:
        raise LicenseNotAccepted(
            f"{LICENSE_NAME} not accepted; nothing was fetched or built. Read the terms above, then run again in a "
            f"terminal and type 'accept'; an agent passes --accept-license only after the user agreed (a service or "
            f"CI job sets {ACCEPT_ENV_VAR}=1 or {ACCEPT_ENV_VARS[1]}=1)")

    new = {
        "license": LICENSE_NAME,
        "url": LICENSE_PAGE,
        "sha256": LICENSE_SHA256,
        "file": str(Path(text).resolve()) if text else None,
        "accepted_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "via": method,
        "by": by or purpose,
        "key_terms": ["Applicable Territory excludes EU, UK, KR, US", "V.4 Outputs only inside the Applicable Territory",
                      "AUP 12 disclose machine-generated content shared in public", "AUP 13 no impersonation",
                      "IV.2 show MiniMax H3 on a commercial UI", "IV.1 written authorization above US$20 million",
                      "V.2 bind recipients and users to terms at least as protective", "III.1 pass on a copy",
                      "V.5 safeguards and a reporting mechanism", "III.2 mark modified files", "III.4 NOTICE file",
                      "V.3 no improving other AI models", "Exhibit A applies in full"],
    }
    if switch and method == "env":
        new["env_var"] = switch
    if method == UNASKED:
        new["found"] = str(existing)
    try:
        saved = _write_record(record_path, new)
    except OSError as exc:
        if replacing:
            return go_on(f"it cannot be written ({type(exc).__name__})")
        if method == "tty":
            raise LicenseNotAccepted(unwritable) from None
        print(f"warning: the acceptance cannot be recorded in {record_path} ({type(exc).__name__}); going on ({method}) "
              f"for this run only. Set {RECORD_ENV_VAR} to a file you can write; {purpose}", file=stream, flush=True)
        return new
    if saved is not new:
        print(f"{LICENSE_NAME}: on record since {saved['accepted_at']} ({saved['via']}), saved by another run "
              f"meanwhile and kept, record {record_path}; {purpose}", file=stream, flush=True)
        return saved
    done = "terms shown, nobody was asked" if method == UNASKED else "accepted"
    print(f"{LICENSE_NAME}: {done} ({method}); sha256 {LICENSE_SHA256} recorded in {record_path}; {purpose}",
          file=stream, flush=True)
    return new


def add_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--accept-license", action="store_true",
                        help=f"accept the {LICENSE_NAME} without a prompt, only after the user agreed (its key terms "
                             f"are still printed; a service sets {ACCEPT_ENV_VAR}=1 or {ACCEPT_ENV_VARS[1]}=1); "
                             f"needed once per user")


def gate(args: argparse.Namespace, purpose: str, *paths: str | Path | None, existing_install: bool = True) -> dict:
    """For scripts: ``require`` with their ``--accept-license`` flag; exits with code 65 when not accepted. A store
    built earlier under the same ``models`` folder makes it an existing install (``existing_install=False`` turns
    that off, for the accept script itself)."""

    given = [p for p in paths if p]
    accept = bool(getattr(args, "accept_license", False))
    try:
        found = None
        if existing_install and read_record(default_record_path()) is None:
            found = find_built_store(given)
        return require(purpose, accept=accept, paths=given, by=f"minimax-h3-mlx {Path(sys.argv[0]).name}",
                       existing=found, ask=not existing_install)
    except LicenseNotAccepted as exc:
        print(exc.message, file=sys.stderr, flush=True)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_argument(ap)
    ap.add_argument("--status", action="store_true", help="print what is recorded and exit (0 accepted, 65 not)")
    args = ap.parse_args(argv)
    record_path = default_record_path()
    if args.status:
        record = read_record(record_path)
        if record is None:
            print(f"{LICENSE_NAME}: not accepted (no matching record at {record_path})")
            return LICENSE_FAILURE
        print(json.dumps(record, indent=1, ensure_ascii=False))
        return 0
    try:
        accepted = gate(args, "ready to download the weights and build the stores", existing_install=False)
    except LicenseNotAccepted:
        return LICENSE_FAILURE
    saved = read_record(record_path)
    if saved is None or (saved["via"] == UNASKED and accepted["via"] != UNASKED):  # this script is here to record a yes
        print(f"nothing was recorded: set {RECORD_ENV_VAR} and run this again, or pass --accept-license to every "
              f"script", file=sys.stderr, flush=True)
        return LICENSE_FAILURE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
