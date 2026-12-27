"""The licence gate: nothing is fetched or built before the MiniMax H3 Community License is accepted.

- Without a record, a flag, the environment switch or a typed "accept", it refuses (exit code 65) and writes nothing.
- Every way of accepting prints the key terms (territory, section V.4 on outputs, the AI-generated label) and records
  the sha256 of the licence text that was shown; a later run with that record prints one line and goes on.
- A yes replaces a record made without asking (existing-install) and is never replaced by one. Where that cannot be
  saved, builders and fetchers go on with one line and accept_license.py fails.
- The store builders and fetchers check it right after parsing their arguments; dry runs and checks do not.

Standard library only, no network (downloads go through a stand-in), no MLX. Run: python -m pytest tests/test_license_gate.py
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import asset_manager, license_gate as lg  # noqa: E402

TEXT = b"STAND-IN LICENCE TEXT for the tests\n" * 10
GATED = {  # script: the purpose it names and the one flag that may skip the check (it writes and fetches nothing)
    "quantize_text_encoder.py": ("building the 4-bit text encoder", None),
    "convert_int8_w8a8.py": ("building the W8A8 store", "dry_run"),
    "build_stream_quant.py": ("building the quantized streaming DiT", None),
    "build_p_image_w8a8.py": ("building the merged P-Image-OSS W8A8 store", None),  # its --check still builds
    "convert_comfy_lora_to_mlx.py": ("converting the LoRA", None),
    "convert_turbo_lora_to_mlx.py": ("converting the Turbo LoRA", None),
    "convert_p_image_lora.py": ("converting the P-Image-OSS LoRA", None),
    "convert_community_model.py": ("converting a community model", "dry_run"),
    "build_quant.py": ("building the quantized DiT", None),
    "build_calibrated_int8.py": ("building the calibrated INT8 DiT", None),
    "build_unquantized.py": ("building the unquantized DiT", None),
    "fetch_p_image.py": ("downloading P-Image-OSS", "check"),  # --check only verifies
    "probe_p_image_weights.py": ("fetching FL2VA and P-Image-OSS tensors", None),
}


class Tty(io.StringIO):
    def isatty(self):
        return True


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """Pin the gate to TEXT instead of the real licence, and keep the record in tmp_path."""
    monkeypatch.setattr(lg, "LICENSE_SHA256", hashlib.sha256(TEXT).hexdigest())
    monkeypatch.setattr(lg, "LICENSE_SIZE", len(TEXT))
    monkeypatch.setattr(lg, "_default_models_dirs", lambda: [tmp_path / "models"])  # never this checkout's models
    monkeypatch.chdir(tmp_path)
    calls = []

    def opener(url, timeout):
        calls.append(url)
        return Response(TEXT)

    env = {lg.RECORD_ENV_VAR: str(tmp_path / "cfg" / "license-accepted.json")}
    return env, opener, calls, tmp_path


def run(env, opener, *, accept=False, stdin=None, paths=()):
    err = io.StringIO()
    record = lg.require("building a store", accept=accept, env=env, stdin=stdin or io.StringIO(""), stream=err,
                        opener=opener, paths=paths)
    return record, err.getvalue()


def assert_key_terms(text: str) -> None:
    for needle in ("Applicable Territory", "European Union", "United Kingdom", "Republic of Korea",
                   "United States of America", "section V.4", "Outputs", "machine-generated", "--ai-label",
                   "sections III.1, V.2", "section IV.1", "section V.5", "sections III.2, III.4", "Full text:"):
        assert needle in text, needle


def test_pinned_text_matches_the_release_manifest():
    manifest = json.loads((ROOT / "minimax_h3_mlx" / "release_assets.json").read_text())
    pins = {(f["sha256"], f["size_bytes"]) for a in manifest["assets"] for f in a["files"] if f["path"] == "LICENSE"}
    assert pins == {(lg.LICENSE_SHA256, lg.LICENSE_SIZE)}
    assert lg.LICENSE_REVISION in lg.LICENSE_URL and lg.LICENSE_REVISION in (ROOT / "docs" / "install.md").read_text()


def test_refuses_without_acceptance_and_writes_nothing(stand_in):
    env, opener, _, tmp = stand_in
    err = io.StringIO()
    with pytest.raises(lg.LicenseNotAccepted) as info:
        lg.require("building a store", env=env, stdin=io.StringIO(""), stream=err, opener=opener)
    assert info.value.code == 65 and "--accept-license" in info.value.message
    assert_key_terms(err.getvalue())  # the terms are shown even when the run stops
    assert not (tmp / "cfg" / "license-accepted.json").exists()


def test_flag_prints_the_terms_and_records_the_sha256(stand_in):
    env, opener, calls, tmp = stand_in
    record, err = run(env, opener, accept=True)
    assert_key_terms(err)
    assert calls == [lg.LICENSE_URL]
    saved = json.loads((tmp / "cfg" / "license-accepted.json").read_text())
    assert saved == record and saved["sha256"] == hashlib.sha256(TEXT).hexdigest() and saved["via"] == "flag"
    assert Path(saved["file"]).read_bytes() == TEXT and saved["url"] == lg.LICENSE_PAGE
    assert saved["accepted_at"].endswith("+00:00")
    assert stat.S_IMODE((tmp / "cfg" / "license-accepted.json").stat().st_mode) == 0o600


def test_environment_switch_accepts(stand_in):
    env, opener, _, tmp = stand_in
    for var in lg.ACCEPT_ENV_VARS:  # the engine's own switch and the Mac skill's
        (tmp / "cfg" / "license-accepted.json").unlink(missing_ok=True)
        record, err = run({**env, var: "1"}, opener)
        assert (record["via"], record["env_var"]) == ("env", var) and f"{var}=1" in err
    assert_key_terms(err)


@pytest.mark.parametrize("answer, ok", [("accept\n", True), ("Accept\n", True), ("同意\n", False), ("yes\n", False),
                                        ("y\n", False), ("no\n", False), ("\n", False)])
def test_prompt_on_a_terminal(stand_in, answer, ok):  # only what the prompt asks for
    env, opener, _, tmp = stand_in
    if ok:
        record, err = run(env, opener, stdin=Tty(answer))
        assert record["via"] == "tty" and "Type 'accept'" in err
    else:
        with pytest.raises(lg.LicenseNotAccepted):
            run(env, opener, stdin=Tty(answer))
        assert not (tmp / "cfg" / "license-accepted.json").exists()


def test_a_matching_record_is_reused_with_one_line(stand_in):
    env, opener, calls, _ = stand_in
    run(env, opener, accept=True)
    record, err = run(env, opener)  # no flag, no terminal: the record is enough
    assert record["via"] == "flag" and len(calls) == 1
    assert err.count("\n") == 1 and "accepted" in err and "building a store" in err


def test_a_record_for_other_text_does_not_count(stand_in):
    env, opener, _, tmp = stand_in
    path = tmp / "cfg" / "license-accepted.json"
    path.parent.mkdir(parents=True)
    full = {"sha256": lg.LICENSE_SHA256, "via": "tty", "accepted_at": "then"}
    for record in ({**full, "sha256": "0" * 64}, {**full, "via": ""}, {**full, "accepted_at": None},
                   {"sha256": lg.LICENSE_SHA256}):  # the sha256 alone is public: how and when have to be there
        path.write_text(json.dumps(record))
        with pytest.raises(lg.LicenseNotAccepted):
            run(env, opener)
    path.write_text(json.dumps(full))
    assert run(env, opener)[0] == full


def test_the_text_is_named_before_it_is_fetched(stand_in):
    env, _, _, _ = stand_in
    err = io.StringIO()
    seen = []

    def opener(url, timeout):
        seen.append(err.getvalue())
        return Response(TEXT)

    with pytest.raises(lg.LicenseNotAccepted):
        lg.require("building a store", env=env, stdin=io.StringIO(""), stream=err, opener=opener)
    assert len(seen) == 1 and seen[0].count("\n") == 1 and lg.LICENSE_URL in seen[0]


def test_an_unwritable_record_warns_and_goes_on_unless_a_person_typed_it(stand_in):
    env, opener, _, tmp = stand_in
    (tmp / "cfg").write_text("a file where the folder should be, like a read-only ~/.config")
    for kw, extra, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env"),
                           (dict(existing=tmp / "models" / "store"), {}, "existing-install")):
        err = io.StringIO()
        record = lg.require("building a store", env={**env, **extra}, stdin=io.StringIO(""), stream=err,
                            opener=opener, **kw)
        assert (record["via"], record["file"]) == (via, None)
        assert_key_terms(err.getvalue())
        last = err.getvalue().splitlines()[-1]
        assert last.startswith("warning: ") and lg.RECORD_ENV_VAR in last
    for stdin in (Tty("accept\n"), io.StringIO("")):
        err = io.StringIO()
        with pytest.raises(lg.LicenseNotAccepted) as info:
            lg.require("building a store", env=env, stdin=stdin, stream=err, opener=opener)
        assert info.value.code == 65 and lg.RECORD_ENV_VAR in err.getvalue() + info.value.message
        assert "Type 'accept'" not in err.getvalue()  # said before a person reads the terms and types


def test_a_record_that_cannot_be_written_leaves_no_temporary_file(stand_in):
    env, opener, _, _ = stand_in
    path = Path(env[lg.RECORD_ENV_VAR])
    path.mkdir(parents=True)  # the temporary file can be made, but not renamed over a folder
    record, err = run(env, opener, accept=True)
    assert record["via"] == "flag" and "cannot be recorded" in err
    assert path.is_dir() and not list(path.parent.glob(path.name + ".*"))


def test_a_yes_replaces_an_existing_install_record(stand_in):
    env, opener, _, tmp = stand_in
    for kw, extra, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env")):
        Path(env[lg.RECORD_ENV_VAR]).unlink(missing_ok=True)
        lg.require("building a store", env=env, stdin=io.StringIO(""), stream=io.StringIO(), opener=opener,
                   existing=tmp / "models" / "store")
        assert run(env, opener)[0]["via"] == "existing-install"  # on its own it still counts
        assert run({**env, **extra}, opener, **kw)[0]["via"] == via
        assert lg.read_record(env[lg.RECORD_ENV_VAR])["via"] == via
        assert run(env, opener, accept=True)[0]["via"] == via  # and stays: somebody agreed


def tampered(url, timeout):
    return Response(TEXT + b"x")


def offline(url, timeout):
    raise urllib.error.URLError("no network")


@pytest.fixture
def unasked(stand_in):
    """An install whose record says existing-install, and no copy of the licence text."""
    env, opener, calls, tmp = stand_in
    lg.require("building a store", env=env, stdin=io.StringIO(""), stream=io.StringIO(), opener=opener,
               existing=tmp / "models" / "store")
    record = Path(env[lg.RECORD_ENV_VAR])
    [text] = [p for p in record.parent.iterdir() if p != record]
    text.unlink()
    calls.clear()
    yield env, opener, calls, record
    record.parent.chmod(0o700)


def not_replaceable(problem, env, record, calls):
    """The environment and the download for one reason why a yes cannot replace the record."""
    if problem == "read-only folder":
        record.parent.chmod(0o500)
    if problem == "another text named":
        env = {**env, lg.FILE_ENV_VAR: str(put(record.parent.parent / "other" / "LICENSE", b"another licence"))}

    def download(url, timeout):
        calls.append(url)
        return {"wrong download": tampered, "offline": offline}.get(problem, lambda *a: Response(TEXT))(url, timeout)

    return env, download


@pytest.mark.parametrize("by_switch", [False, True], ids=["flag", "switch"])
@pytest.mark.parametrize("problem, downloads", [("wrong download", 1), ("another text named", 0), ("read-only folder", 0)])
def test_a_builder_goes_on_when_a_yes_cannot_replace_an_existing_install_record(unasked, problem, downloads, by_switch):
    env, _, calls, record = unasked
    before = record.read_bytes()
    env, download = not_replaceable(problem, env, record, calls)
    if by_switch:
        env = {**env, lg.ACCEPT_ENV_VAR: "1"}
    for _ in range(3):  # a process may ask for several stores or files
        got, err = run(env, download, accept=not by_switch)
        assert got["via"] == "existing-install" and record.read_bytes() == before
        lines = [line for line in err.splitlines() if "reading it from" not in line]  # that one comes before a download
        assert len(lines) == 1 and lines[0].startswith("warning: ") and "was not recorded" in lines[0], err
        assert "Full text:" not in err and (problem != "read-only folder" or lg.RECORD_ENV_VAR in err)
    assert len(calls) == downloads  # not once more in the same process


@pytest.mark.parametrize("by_switch", [False, True], ids=["flag", "switch"])
def test_offline_a_yes_replaces_an_existing_install_record_with_the_built_in_terms(unasked, by_switch):
    env, _, _, record = unasked
    if by_switch:
        env = {**env, lg.ACCEPT_ENV_VAR: "1"}
    got, err = run(env, offline, accept=not by_switch)
    assert_key_terms(err)
    assert got == lg.read_record(record) and got["via"] == ("env" if by_switch else "flag") and got["file"] is None


@pytest.mark.parametrize("problem, code", [("wrong download", 65), ("another text named", 65), ("read-only folder", 65),
                                           ("offline", 0), (None, 0)])
def test_the_accept_script_fails_unless_the_yes_replaced_an_existing_install_record(unasked, monkeypatch, capsys,
                                                                                    problem, code):
    env, _, calls, record = unasked
    before = record.read_bytes()
    env, download = not_replaceable(problem, env, record, calls)
    for var in lg.ACCEPT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(lg.urllib.request, "urlopen", download)
    assert lg.main(["--accept-license"]) == code, capsys.readouterr().err
    if code:
        assert record.read_bytes() == before
    else:  # offline too: the built-in terms were shown and the yes is saved
        assert lg.read_record(record)["via"] == "flag"


def test_several_downloads_in_one_process_try_to_replace_the_record_once(unasked, monkeypatch, tmp_path):
    env, _, calls, record = unasked
    env, download = not_replaceable("wrong download", env, record, calls)
    monkeypatch.setattr(lg.urllib.request, "urlopen", download)
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    for name in "ab":
        assert asset_manager.fetch_asset(h3_asset(tmp_path), tmp_path / name, accept_license=True, env=env).ok
    assert len(calls) == 1 and "Full text:" not in sys.stderr.getvalue()


def test_a_run_nobody_was_asked_in_keeps_a_yes_saved_meanwhile(stand_in):
    env, opener, _, tmp = stand_in

    def slow(url, timeout):  # while the text is on its way, somebody accepts in another process
        run(env, opener, accept=True)
        return opener(url, timeout)

    err = io.StringIO()
    got = lg.require("building a store", env=env, stdin=io.StringIO(""), stream=err, opener=slow,
                     existing=tmp / "models" / "store")
    assert got["via"] == lg.read_record(env[lg.RECORD_ENV_VAR])["via"] == "flag"
    assert "saved by another run meanwhile and kept" in err.getvalue().splitlines()[-1]


def test_a_yes_that_arrives_between_the_last_look_and_the_rename_is_kept(stand_in, monkeypatch):
    env, opener, _, tmp = stand_in
    record, rename, others = Path(env[lg.RECORD_ENV_VAR]), os.replace, []

    def late(src, dst):
        if Path(dst) == record and not others:
            others.append(threading.Thread(target=run, args=(env, opener), kwargs={"accept": True}))
            others[0].start()
            others[0].join(0.5)  # it waits for the lock; without one it would be done now
        rename(src, dst)

    monkeypatch.setattr(lg.os, "replace", late)
    lg.require("building a store", env=env, stdin=io.StringIO(""), stream=io.StringIO(), opener=opener,
               existing=tmp / "models" / "store")
    others[0].join(10)
    assert lg.read_record(record)["via"] == "flag"


ONE_OF_MANY = """
import hashlib, io, sys, time
from pathlib import Path
from minimax_h3_mlx import license_gate as lg

text, record, accept, start = sys.argv[1].encode(), sys.argv[2], sys.argv[3] == "yes", float(sys.argv[4])
lg.LICENSE_SHA256, lg.LICENSE_SIZE = hashlib.sha256(text).hexdigest(), len(text)
time.sleep(max(0.0, start - time.time()))
lg.require("building a store", accept=accept, env={lg.RECORD_ENV_VAR: record}, stdin=io.StringIO(""),
           opener=lambda url, timeout: io.BytesIO(text), existing=None if accept else "store")
"""


@pytest.mark.parametrize("old_record", [False, True], ids=["no record", "a record for another text"])
def test_many_processes_at_once_keep_the_yes_and_leave_no_files(stand_in, old_record):
    env, _, _, tmp = stand_in
    record = Path(env[lg.RECORD_ENV_VAR])
    if old_record:
        put(record, json.dumps({"sha256": "0" * 64, "via": "flag", "accepted_at": "then"}).encode())
    start = str(time.time() + 1.5)
    many = [subprocess.Popen([sys.executable, "-c", ONE_OF_MANY, TEXT.decode(), str(record), "yes" if i % 4 == 0 else "no",
                              start], env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=tmp, stdin=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True) for i in range(24)]
    said = [p.communicate(timeout=60)[1] for p in many]
    assert [p.returncode for p in many] == [0] * len(many), said
    assert not [s for s in said if "cannot" in s or "Traceback" in s]
    assert lg.read_record(record)["via"] == "flag"
    assert sorted(p.name for p in record.parent.iterdir()) == sorted(
        [record.name, f"MiniMax-H3-LICENSE-{lg.LICENSE_SHA256[:12]}.txt"])


def test_a_record_folder_nobody_can_enter_is_refused_before_the_terms(stand_in):
    env, opener, calls, _ = stand_in
    folder = Path(env[lg.RECORD_ENV_VAR]).parent
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0)
    err = io.StringIO()
    try:
        with pytest.raises(lg.LicenseNotAccepted) as refused:
            lg.require("building a store", env=env, stdin=Tty("accept\n"), stream=err, opener=opener)
    finally:
        folder.chmod(0o700)
    assert refused.value.code == 65 and lg.RECORD_ENV_VAR in refused.value.message
    assert err.getvalue() == "" and calls == []


def test_a_record_path_that_is_a_folder_is_refused_before_the_terms(stand_in):
    env, opener, calls, _ = stand_in
    Path(env[lg.RECORD_ENV_VAR]).mkdir(parents=True)
    err = io.StringIO()
    with pytest.raises(lg.LicenseNotAccepted) as info:
        lg.require("building a store", env=env, stdin=Tty("accept\n"), stream=err, opener=opener)
    assert info.value.code == 65 and lg.RECORD_ENV_VAR in info.value.message
    assert err.getvalue() == "" and calls == []


def test_a_local_copy_next_to_the_weights_is_used_without_downloading(stand_in):
    env, opener, calls, tmp = stand_in
    weights = tmp / "models" / "MiniMax-H3" / "FL2VA" / "text_encoder"
    weights.mkdir(parents=True)
    (tmp / "models" / "MiniMax-H3" / "LICENSE").write_bytes(TEXT)
    (weights / "LICENSE").write_bytes(b"some other licence")  # a different text next to it is passed over
    record, _ = run(env, opener, accept=True, paths=[weights])
    assert calls == [] and record["file"] == str((tmp / "models" / "MiniMax-H3" / "LICENSE").resolve())


def test_wrong_download_or_no_network_refuses(stand_in):
    env, _, _, _ = stand_in
    with pytest.raises(lg.LicenseNotAccepted) as info:
        run(env, tampered, accept=True)
    assert "sha256" in info.value.message
    with pytest.raises(lg.LicenseNotAccepted) as info:  # offline, fresh, no flag, no switch, no terminal
        run(env, offline)
    assert "hf download MiniMaxAI/MiniMax-H3 LICENSE --revision" in info.value.message
    assert not (Path(env[lg.RECORD_ENV_VAR])).exists()


def test_offline_the_flag_the_switch_or_an_existing_install_go_on_with_the_built_in_terms(stand_in):
    env, _, _, tmp = stand_in
    record_file = Path(env[lg.RECORD_ENV_VAR])
    for kw, extra, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env")):
        record_file.unlink(missing_ok=True)
        record, err = run({**env, **extra}, offline, **kw)
        assert (record["via"], record["file"]) == (via, None)
        assert_key_terms(err)
        assert lg.LICENSE_PAGE in err and "no copy on this machine" in err
    record_file.unlink()
    err = io.StringIO()
    record = lg.require("building a store", env=env, stdin=io.StringIO(""), stream=err, opener=offline,
                        existing=tmp / "models" / "store")
    assert (record["via"], record["file"]) == ("existing-install", None)


def put(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# what quantize_text_encoder.py, build_stream_quant.py and the W8A8 converters write
TE4 = json.dumps({"bits": 4, "group_size": 64, "num_layers": 50, "output_bytes": 1, "quantized_tensors": 351,
                  "source_bytes": 2}).encode()
STREAM = json.dumps({"schema_version": 3, "bits": 4, "algorithm": {"tool": "scripts/build_stream_quant.py"}}).encode()
W8A8 = json.dumps({"format": "x", "blocks": {"0": {}}}).encode()
# what the published weights carry under the same file names
INT8_DIT = json.dumps({"schema_version": 3, "profile": "m4-pro-calibrated-int8", "bits": 8, "group_size": 32,
                       "algorithm": {"family": "activation-aware affine INT8"}, "quantized_layers": {"8": 254}}).encode()
DIT_4BIT = json.dumps({"bits": 4, "group_size": 64, "quantized_layers": {"4": 208, "8": 50}, "gb_on_disk": 25.28}).encode()
TURBO = json.dumps({"schema_version": 1, "format": "minimax-h3-mlx-native-turbo-lora-v1", "source": {}}).encode()


def downloads(models):
    """The install page's downloads (and two more), before anything is built."""
    put(models / "MiniMax-H3" / "LICENSE", TEXT)
    source = put(models / "MiniMax-H3" / "FL2VA" / "text_encoder" / "model-00001-of-00004.safetensors").parent
    put(models / "MiniMax-H3-MLX-Argus-Calibrated-INT8" / "quant_config.json", INT8_DIT)
    put(models / "MiniMax-H3-MLX-Argus-Calibrated-INT8" / "model-00001-of-00008.safetensors")
    put(models / "MiniMax-H3-MLX-4bit" / "quant_config.json", DIT_4BIT)
    put(models / "MiniMax-H3-MLX-4bit" / "model-00001-of-00005.safetensors")
    put(models / "MiniMax-H3-Turbo-v4-step600-EMA-MLX" / "conversion_manifest.json", TURBO)
    put(models / "MiniMax-H3-Turbo-v4-step600-EMA-MLX" / "shards" / "adapter-00001.safetensors")
    return source


def test_downloaded_weights_are_not_a_built_store(tmp_path, monkeypatch):
    monkeypatch.setattr(lg, "_default_models_dirs", lambda: [tmp_path / "models"])
    source = downloads(tmp_path / "models")
    assert lg.find_built_store([source]) is None
    te4 = tmp_path / "models" / "somebody-elses-TextEncoder-4bit"  # built elsewhere, fetched with hf download
    put(te4 / "quant_config.json", TE4)
    put(te4 / "model.safetensors")
    (te4 / ".cache" / "huggingface").mkdir(parents=True)
    assert lg.find_built_store([source]) is None


def test_source_weights_configs_and_the_licence_text_are_not_a_built_store(tmp_path, monkeypatch):
    monkeypatch.setattr(lg, "_default_models_dirs", lambda: [tmp_path / "models"])
    models = tmp_path / "models"
    put(models / "MiniMax-H3" / "LICENSE", TEXT)
    put(models / "MiniMax-H3" / "FL2VA" / "text_encoder" / "model-00001-of-00004.safetensors")
    put(models / "MiniMax-H3" / "FL2VA" / "text_encoder" / "config.json", b"{}")
    put(models / "MiniMax-H3-MLX-TextEncoder-4bit" / "quant_config.json", TE4)  # a manifest without weights
    put(models / "half" / "w8a8_manifest.json", W8A8)
    put(models / "half" / "block_000.safetensors", b"")
    put(models / "started" / "w8a8_manifest.json", b'{"blocks": {}}')
    put(models / "started" / "block_000.safetensors")
    assert lg.find_built_store([models / "MiniMax-H3" / "FL2VA" / "text_encoder"]) is None


@pytest.mark.parametrize("manifest, data, weights", [
    ("MiniMax-H3-MLX-TextEncoder-4bit/quant_config.json", TE4, "model-00001-of-00014.safetensors"),
    ("MiniMax-H3/FL2VA/text_encoder-mlx-4bit/quant_config.json", TE4, "model-00001-of-00014.safetensors"),
    ("Ref2VA-4bit/quant_config.json", STREAM, "model-00001-of-00013.safetensors"),
    ("W8A8/w8a8_manifest.json", W8A8, "block_000.safetensors"),
])
def test_a_store_built_earlier_is_found_beside_the_downloads(tmp_path, monkeypatch, manifest, data, weights):
    monkeypatch.setattr(lg, "_default_models_dirs", lambda: [])
    models = tmp_path / "data" / "models"
    source = downloads(models)
    store = put(models / manifest, data).parent
    put(store / weights)
    assert lg.find_built_store([source]) == store.resolve()


def test_a_built_store_no_terminal_no_flag_goes_on_and_records_existing_install(stand_in, monkeypatch):
    env, opener, _, tmp = stand_in
    models = tmp / "models"
    source = put(models / "MiniMax-H3" / "FL2VA" / "text_encoder" / "model.safetensors").parent
    put(models / "MiniMax-H3-MLX-TextEncoder-4bit" / "quant_config.json", TE4)
    put(models / "MiniMax-H3-MLX-TextEncoder-4bit" / "model.safetensors")
    for var in lg.ACCEPT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(lg.RECORD_ENV_VAR, env[lg.RECORD_ENV_VAR])
    monkeypatch.setattr(lg.urllib.request, "urlopen", opener)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    record = lg.gate(argparse.Namespace(accept_license=False), "building the 4-bit text encoder", source)
    assert record["via"] == "existing-install"
    assert record["found"] == str((models / "MiniMax-H3-MLX-TextEncoder-4bit").resolve())
    saved = lg.read_record(Path(env[lg.RECORD_ENV_VAR]))
    assert saved["via"] == "existing-install" and stat.S_IMODE(Path(env[lg.RECORD_ENV_VAR]).stat().st_mode) == 0o600
    assert_key_terms(err.getvalue())
    err.truncate(0)
    err.seek(0)
    lg.gate(argparse.Namespace(accept_license=False), "building the 4-bit text encoder", source)
    assert err.getvalue().count("\n") == 1  # the terms once; the record counts from now on


def test_a_fresh_install_with_every_download_still_refuses_without_a_terminal(stand_in, monkeypatch):
    env, opener, _, tmp = stand_in
    source = downloads(tmp / "models")
    for var in lg.ACCEPT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(lg.RECORD_ENV_VAR, env[lg.RECORD_ENV_VAR])
    monkeypatch.setattr(lg.urllib.request, "urlopen", opener)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    with pytest.raises(lg.LicenseNotAccepted):
        lg.gate(argparse.Namespace(accept_license=False), "building the 4-bit text encoder", source)
    assert not Path(env[lg.RECORD_ENV_VAR]).exists()


def test_an_explicit_file_must_be_the_pinned_text(stand_in):
    env, opener, _, tmp = stand_in
    other = tmp / "OTHER"
    other.write_bytes(b"not it")
    with pytest.raises(lg.LicenseNotAccepted):
        run({**env, lg.FILE_ENV_VAR: str(other)}, opener, accept=True)
    good = tmp / "GOOD"
    good.write_bytes(TEXT)
    record, _ = run({**env, lg.FILE_ENV_VAR: str(good)}, opener, accept=True)
    assert record["file"] == str(good.resolve())


@pytest.fixture(scope="module")
def record_in_a_module_fixture():
    return lg.read_record(lg.default_record_path())


def test_module_fixtures_have_the_test_record_too(record_in_a_module_fixture):
    assert record_in_a_module_fixture["via"] == "test fixture"


LEAKY = '''
import argparse, os
from minimax_h3_mlx import license_gate as lg

def refuse(*args, **kwargs):
    raise OSError("offline")

def test_the_gate_refuses(monkeypatch):
    monkeypatch.setattr(lg, "_default_models_dirs", lambda: [])
    monkeypatch.setattr(lg.urllib.request, "urlopen", refuse)
    lg.gate(argparse.Namespace(accept_license=False), "building a store")

def takes(env):
    raise ValueError("no")

def test_a_function_that_was_given_the_environment():
    takes(os.environ)
'''


@pytest.mark.parametrize("test, options", [
    ("test_the_gate_refuses", ["--tb=long"]),  # the gate itself, however pytest is called
    ("test_a_function_that_was_given_the_environment", ["-c", str(ROOT / "pyproject.toml")]),  # and this repository's default
])
def test_a_failing_test_does_not_print_the_environment(test, options, tmp_path):
    path = tmp_path / "test_leaky.py"
    path.write_text(LEAKY)
    env = {k: v for k, v in os.environ.items() if k not in (*lg.ACCEPT_ENV_VARS, lg.FILE_ENV_VAR, "PYTEST_ADDOPTS")}
    env |= {"AAA_FAKE_SECRET": "not-a-real-secret", "PYTHONPATH": str(ROOT),
            lg.RECORD_ENV_VAR: str(tmp_path / "none" / "record.json")}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *options, f"{path}::{test}"],
                          env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    shown = done.stdout + done.stderr
    assert done.returncode == 1 and "1 failed" in shown and ("LicenseNotAccepted" in shown or "ValueError" in shown)
    assert "AAA_FAKE_SECRET" not in shown and "not-a-real-secret" not in shown


def test_every_store_builder_checks_right_after_parsing():
    gated = {p.name for p in (ROOT / "scripts").glob("*.py") if "license_gate.gate(" in p.read_text()}
    assert gated == set(GATED)
    for name, (purpose, may_skip) in GATED.items():
        text = (ROOT / "scripts" / name).read_text()
        lines = text.splitlines()
        parsed = [i for i, line in enumerate(lines) if re.match(r"\s+args = \w+\.parse_args\(", line)]
        assert len(parsed) == 1, name
        i = parsed[0]
        assert "license_gate.add_argument(" in lines[i - 1], name
        following = lines[i + 1] if "license_gate.gate(" in lines[i + 1] else lines[i + 2]
        assert f'license_gate.gate(args, "{purpose}"' in following, name
        if following is lines[i + 2]:  # only the one flag that writes and fetches nothing may skip it
            assert may_skip and lines[i + 1].strip() == f"if not args.{may_skip}:", name


def test_accept_script_refuses_in_a_pipe_and_reports_status(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MINIMAX_H3_", "H3MAC_"))}
    env.update({lg.RECORD_ENV_VAR: str(tmp_path / "record.json"), lg.FILE_ENV_VAR: str(tmp_path / "missing")})
    script = [sys.executable, str(ROOT / "scripts" / "accept_license.py")]
    proc = subprocess.run(script + ["--accept-license"], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert proc.returncode == 65 and "no such file" in proc.stderr
    proc = subprocess.run(script + ["--status"], env=env, capture_output=True, text=True)
    assert proc.returncode == 65 and "not accepted" in proc.stdout
    (tmp_path / "record.json").write_text(
        json.dumps({"sha256": lg.LICENSE_SHA256, "via": "flag", "accepted_at": "then"}))
    proc = subprocess.run(script + ["--status"], env=env, capture_output=True, text=True)
    assert proc.returncode == 0 and lg.LICENSE_SHA256 in proc.stdout


def test_accept_script_fails_when_nothing_could_be_recorded(stand_in, monkeypatch, capsys):
    env, opener, _, tmp = stand_in
    (tmp / "cfg").write_text("a file where the folder should be")
    monkeypatch.setenv(lg.RECORD_ENV_VAR, env[lg.RECORD_ENV_VAR])
    monkeypatch.setattr(lg.urllib.request, "urlopen", opener)
    assert lg.main(["--accept-license"]) == 65
    assert f"nothing was recorded: set {lg.RECORD_ENV_VAR}" in capsys.readouterr().err
    monkeypatch.setenv(lg.RECORD_ENV_VAR, str(tmp / "elsewhere" / "record.json"))
    assert lg.main(["--accept-license"]) == 0 and lg.main(["--status"]) == 0


def test_the_accept_script_asks_a_person_whose_record_says_existing_install(stand_in, monkeypatch, capsys):
    env, opener, _, tmp = stand_in
    record = Path(env[lg.RECORD_ENV_VAR])
    lg.require("building a store", env=env, stdin=io.StringIO(""), stream=io.StringIO(), opener=opener,
               existing=tmp / "models" / "store")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for var in lg.ACCEPT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert lg.main([]) == 0 and lg.read_record(record)["via"] == "existing-install"  # no terminal: nothing changes
    assert run(env, opener, stdin=Tty("no\n"))[0]["via"] == "existing-install"  # any other script does not ask
    monkeypatch.setattr(sys, "stdin", Tty("no\n"))
    assert lg.main([]) == 65 and lg.read_record(record)["via"] == "existing-install"
    monkeypatch.setattr(sys, "stdin", Tty("accept\n"))
    assert lg.main([]) == 0 and lg.read_record(record)["via"] == "tty"


def h3_asset(tmp_path: Path) -> dict:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"weights")
    return {"id": "h3-asset", "repo_id": "local/fake", "revision": "0" * 40, "local_subdir": "h3", "fetch_enabled": True,
            "license": {"name": "minimax-h3-community-license"},
            "files": [{"path": "payload.bin", "size_bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest(),
                       "source_path": str(payload), "required": True}]}


def test_asset_manager_routes_h3_weights_through_the_gate(stand_in, monkeypatch):
    env, opener, _, tmp = stand_in
    monkeypatch.setattr(lg.urllib.request, "urlopen", opener)
    asset = h3_asset(tmp)
    refused = asset_manager.fetch_asset(asset, tmp / "cache", env=env)
    assert refused.exit_code == asset_manager.LICENSE_FAILURE and not (tmp / "cache" / "h3" / "payload.bin").exists()
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    fetched = asset_manager.fetch_asset(asset, tmp / "cache", accept_license=True, env=env)
    assert fetched.ok and (tmp / "cache" / "h3" / "payload.bin").read_bytes() == b"weights"
    assert_key_terms(err.getvalue())
    assert lg.read_record(Path(env[lg.RECORD_ENV_VAR])) is not None
    (tmp / "cache" / "h3" / "payload.bin").unlink()
    again = asset_manager.fetch_asset(asset, tmp / "cache", env=env)  # the record alone is acceptance now
    assert again.ok


@pytest.mark.parametrize("var", lg.ACCEPT_ENV_VARS)
def test_asset_manager_takes_either_service_switch(stand_in, monkeypatch, var):
    env, opener, _, tmp = stand_in
    monkeypatch.setattr(lg.urllib.request, "urlopen", opener)
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    fetched = asset_manager.fetch_asset(h3_asset(tmp), tmp / "cache", env={**env, var: "1"})
    assert fetched.ok and (tmp / "cache" / "h3" / "payload.bin").read_bytes() == b"weights"
    saved = lg.read_record(Path(env[lg.RECORD_ENV_VAR]))
    assert saved["via"] == "env" and saved["env_var"] == var


def test_nightly_runner_passes_the_flag_only_when_given():
    import types
    from scripts import run_nightly_deployment as nightly  # standard library only
    for argv, expected in (([], False), (["--accept-license"], True)):
        args = nightly.build_parser().parse_args(argv)
        cmd = nightly.DeploymentRunner.quantize_command(types.SimpleNamespace(args=args, python="python", root=ROOT))
        assert ("--accept-license" in cmd) is expected and "scripts/quantize_text_encoder.py" in cmd


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
