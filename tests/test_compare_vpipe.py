"""The vpipe comparison page: generated blocks and charts are current, every shown number is traced to the data file,
and pending values never carry a number. Standard library only; no ffmpeg, no network."""
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOX_DATA = ROOT / "docs" / "data" / "m5-ultra-fox.json"
SCRIPT = ROOT / "scripts" / "make_compare_vpipe.py"

spec = importlib.util.spec_from_file_location("make_compare_vpipe", SCRIPT)
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def test_check_passes():
    tag = json.loads(mc.RELEASE_DATA.read_text(encoding="utf-8"))["release"]
    if not mc.tag_exists(tag):
        pytest.skip(f"needs the tag {tag}, which a ZIP download or a shallow clone does not have (git fetch --unshallow --tags)")
    r = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_schema_and_pending_values_are_null():
    raw = json.loads(mc.DATA.read_text(encoding="utf-8"))
    assert mc.check_schema(raw) == []
    for path, m in mc.walk_measures(raw):
        if m["status"] == "pending":
            assert m["value"] is None, path


def test_an_unreleased_arm_is_refused_everywhere():
    clean = json.loads(mc.DATA.read_text(encoding="utf-8"))
    assert mc.check_arms(clean) == []
    m = {"value": 7.77, "unit": "s", "source": "results", "verify": "verify-s4", "status": "verified"}
    for put, where in (
            (lambda r: r["arms"].update(X9={"side": "ours"}), "arms.X9"),
            (lambda r: r["sessions"]["S4"]["arms"].update(X9={"runs_s": m, "median_s": m}), "sessions.S4.arms.X9"),
            (lambda r: r["sessions"]["S4"].update(ratio_next_over={"D": m}), "sessions.S4.ratio_next_over"),
            (lambda r: r["memory"]["sessions"]["S4"].update(X9={"runs_gb": m, "median_gb": m}), "memory.sessions.S4.X9"),
            (lambda r: r["stages"]["split_s"]["S4"].update(X9={"denoise": m}), "stages.split_s.S4.X9"),
            (lambda r: r["release"].update(next=None), "release.next")):
        raw = copy.deepcopy(clean)
        put(raw)
        bad = mc.check_schema(raw)
        assert len(bad) == 1 and bad[0].startswith(where + ":"), (where, bad)


def test_both_sides_evaluations_are_stated_wherever_the_steps_are():
    d = mc.Data(json.loads(mc.DATA.read_text(encoding="utf-8")))
    for lang, count in (("en", "2 video evaluations (`--steps 3`; the first on a 448×256 draft canvas) plus 1 audio-only step (`--audio-extra-steps 1`)"),
                        ("zh-TW", "2 次影像評估（`--steps 3`；第一次在 448×256 草稿畫布上）和 1 步純音訊（`--audio-extra-steps 1`）"),
                        ("zh-CN", "2 次视频评估（`--steps 3`；第一次在 448×256 草稿画布上）和 1 步纯音频（`--audio-extra-steps 1`）")):
        r = mc.Render(d, lang)
        assert count in r.summary()
    for fn in mc.CHARTS.values():
        assert "2 video evaluations (--steps 3; the first on a 448x256 draft canvas) + 1 audio-only step (--audio-extra-steps 1)" in fn(d)[0]
    d.raw["arms"]["D8"]["video_evaluations"] = 4
    with pytest.raises(ValueError, match="different evaluations"):
        mc.scope(d.raw, "en")


def test_chart_lines_fit_the_card():
    raw = json.loads(mc.DATA.read_text(encoding="utf-8"))
    rel = staged()
    rel["sources"]["verify"]["sha256"] = raw["sources"]["verify-s5"]["sha256"]  # with the caveats of the real session
    for d in (mc.Data(raw), mc.Data(mc.with_release(raw, rel))):
        for name, fn in mc.CHARTS.items():
            for size, text in re.findall(r'class="([gst])">([^<]*)</text>', fn(d)[0]):
                assert mc.text_w(text, 18 if size == "t" else 12) <= mc.W - 48, (name, text)
        for a in d.raw["arms"]:
            assert mc.text_w(mc.chart_arm(d, a), 13) <= 310 - 24, a  # left of the bars


def test_the_s1_chart_heading_gives_both_sides_disk_reads():
    d = mc.Data(json.loads(mc.DATA.read_text(encoding="utf-8")))
    a, b = d.raw["reads"]["ours_s1_first_two_gb"]["value"]
    v = d.raw["reads"]["vpipe_s1_v_round3_gb"]["value"]
    assert f"V {v:.2f} GB in round 3, ours {a:.2f} and {b:.2f} GB in rounds 1 and 2" in mc.chart_walltime(d)[0]


def test_prose_number_is_caught():
    page = mc.PAGES["en"].read_text(encoding="utf-8")
    assert mc.prose_digits(page) == []
    assert mc.prose_digits(page + "\nvpipe took 18.4 s here.\n") == ["18.4"]
    assert mc.prose_digits(page.replace("<!-- /gen:summary -->", "<!-- /gen:summary -->\n12 GB")) == ["12"]


def test_pending_value_renders_as_the_word_pending():
    raw = json.loads(mc.DATA.read_text(encoding="utf-8"))
    raw["sessions"]["S3"]["ratio_ours_over"]["D8L"] = {
        "value": None, "unit": "ours/vpipe", "source": "results", "verify": "verify-s3", "status": "pending"}
    d = mc.Data(raw)
    text = mc.Render(d, "en").summary()
    assert "*pending*" in text and "1.23" not in text
    assert d.used["sessions.S3.ratio_ours_over.D8L"] == "pending"


def test_release_refuses_a_session_on_hold():
    raw = json.loads(mc.DATA.read_text(encoding="utf-8"))
    assert mc.holds(raw) == []  # the committed data has no hold left
    raw["sessions"]["S4"]["hold"] = "a run is being checked"
    assert mc.holds(raw) == ["sessions.S4 is on hold: a run is being checked"]


def test_bold_that_github_would_break_is_caught():
    assert mc.bold_breaks("- **說明：**後文") == ["- **說明：**後文"]
    assert mc.bold_breaks("- **說明**：後文 and **Note:** text, **x** (y)") == []
    for p in list(mc.PAGES.values()) + list(mc.READMES.values()):
        assert mc.bold_breaks(p.read_text(encoding="utf-8")) == [], p.name


def test_gates_and_stage_rows_follow_the_data():
    raw = json.loads(mc.DATA.read_text(encoding="utf-8"))
    r = mc.Render(mc.Data(raw), "en")
    assert r.failed_gates("D8") == []
    assert r.failed_gates("D8S") == ["sharpness", "flicker"]
    assert r.failed_gates("D8L") == ["sharpness"]
    raw["quality"]["arms"]["D8"]["flicker"] = {
        "value": None, "unit": "ratio", "source": "quality", "verify": "verify-pub", "status": "pending"}
    r = mc.Render(mc.Data(raw), "en")
    assert r.failed_gates("D8") is None and "D8: *pending*" in r.gates_sentence()
    assert r.stage_cells("S1", "D")[2] == "—" and r.stage_cells("S1", "P")[2] != "—"


def test_chart_gate_note_names_the_screened_session_elsewhere():
    d = mc.Data(json.loads(mc.DATA.read_text(encoding="utf-8")))
    where = mc.screened_sessions(d, "D8")
    other = next(s for s in d.sessions if s not in where and "D8" in d.raw["sessions"][s]["arms"])
    assert mc.gate_note(d, "D8", where[0]).endswith("vs vpipe D")
    assert mc.gate_note(d, "D8", other).endswith(f"({' and '.join(where)} runs)")


# ---- the next release: a staged file outside the repository, taken in only after the tag


def staged(ran=True):
    """Made-up numbers, one session: stock 200 s, current 50 s, release 40 s, vpipe D 80 s and D8 50 s."""
    def m(*v, unit="s"):
        return {"value": list(v) if ran else None, "unit": unit, "source": "records", "verify": "verify",
                "status": "verified" if ran else "pending"}
    fox = json.loads(FOX_DATA.read_text(encoding="utf-8"))["arms"]
    raw = json.loads(mc.DATA.read_text(encoding="utf-8"))

    def arm(commit, key, steps, evals, draft=None, audio=0):
        return {"name": key, "commit": commit, "source_digest": commit[0] * 64, "steps": steps, "video_evaluations": evals, "command": "--preset fast-24gb",
                "draft": draft, "audio_only_steps": audio,
                "mp4_sha256": fox[key]["mp4_sha256"], "wav_sha256": fox[key]["wav_sha256"]}
    gb = {"peak_footprint_gb": m(1.0, 1.25, 1.5, unit="GB")}
    order = ["stock", raw["release"]["earlier_sessions"]["version"] + " fast", "new fast", "vpipe D", "vpipe D8"] * 3
    return checked({
        "schema_version": 2, "about": "made up", "release": None, "checked_sha256": None,
        "machine": {"chip": "Apple M5 Ultra", "memory": "256 GB", "macos": "1.2", "python": "3.4", "mlx": "5.6"},
        "workload": {"prompt_file": "p.txt", "requested_s": 5,
                     **{k: raw["workload"][k] for k in ("seed", "width", "height", "frames", "fps")}},
        "method": {"warmups_per_arm": 1, "timed_rounds_per_arm": 3, "profiler": False, "clock": "", "order": ""},
        "sources": {"records": {"what": "", "sha256": "a" * 64 if ran else None}, "arms": {"what": "", "sha256": "a" * 64 if ran else None},
                    "verify": {"what": "", "verdict": "verified with caveats" if ran else None, "sha256": "a" * 64 if ran else None}},
        "arms": {"S": arm("8cc70bc" + "e" * 33, "S", 5, 4), "P": arm("8cc70bc" + "e" * 33, "F", 3, 2, "448x256", 1),
                 "N": arm("f" * 40, "F", 3, 2, "448x256", 1)},
        "session": {"date": "2000-01-01", "cache": "s4", "vpipe_commit": raw["vpipe"]["commit"], "order": order,
                    "arms": {"S": {"runs_s": m(200.0, 210.0, 190.0), **gb}, "P": {"runs_s": m(50.0, 52.0, 49.0), **gb},
                             "N": {"runs_s": m(40.0, 41.0, 39.0), **gb}, "D": {"runs_s": m(80.0, 81.0, 79.0), **gb},
                             "D8": {"runs_s": m(50.0, 51.0, 48.0), **gb}}}})


def checked(rel):
    rel["checked_sha256"] = mc.checked_sha256(rel)
    return rel


def refusal(ver, rel):
    with pytest.raises(SystemExit) as e:
        mc.take_release(ver, rel, json.loads(mc.DATA.read_text(encoding="utf-8")))
    return str(e.value)


@pytest.fixture
def released(monkeypatch):
    monkeypatch.setattr(mc, "tag_exists", lambda ver: True)
    monkeypatch.setattr(mc, "same_engine", lambda commit, ver: True)
    monkeypatch.setattr(mc, "history_problems", lambda rel, cur: [])
    return json.loads(mc.DATA.read_text(encoding="utf-8"))


def blocks_of(text):
    return "\n".join(m.group(3) for m in mc.BLOCK.finditer(text)).strip()


def test_without_a_release_file_the_older_sessions_lead():
    d = mc.Data(json.loads(mc.DATA.read_text(encoding="utf-8")))
    texts, _, _ = mc.render_all(d, None)
    assert blocks_of(texts[mc.FOX_PAGE]) == ""
    for p in mc.PAGES.values():
        assert "S5" not in blocks_of(texts[p]) and d.cur + " ÷" in texts[p], p.name
    for p in mc.READMES.values():
        assert d.cur in blocks_of(texts[p]) and "23.20" in blocks_of(texts[p]), p.name


def test_a_release_is_refused_without_its_tag_and_nothing_is_written(tmp_path):
    f = tmp_path / "staged.json"
    f.write_text(json.dumps(staged()), encoding="utf-8")
    before = {p: p.read_bytes() for p in (mc.DATA, *mc.READMES.values(), *mc.PAGES.values(), mc.FOX_PAGE)}
    had = mc.RELEASE_DATA.exists()
    r = subprocess.run([sys.executable, str(SCRIPT), "--next-release", "v99.0.0", str(f)], capture_output=True, text=True)
    assert r.returncode != 0 and "does not exist" in r.stderr
    assert mc.RELEASE_DATA.exists() == had and all(p.read_bytes() == b for p, b in before.items())


def runs(rel, arm, key="runs_s"):
    return rel["session"]["arms"][arm][key]


@pytest.mark.parametrize("edit, why", [
    (lambda r: r["arms"].update(X9=dict(r["arms"]["N"])), "arms.X9: unknown key"),
    (lambda r: r["session"]["arms"].update(X9=r["session"]["arms"]["N"]), "session.arms.X9: unknown key"),
    (lambda r: r.update(X9={"runs_s": [7.77]}), "X9: unknown key"),
    (lambda r: r["session"].update(ratio_x9=7.77), "session.ratio_x9: unknown key"),
    (lambda r: r["arms"]["N"].update(note="7.77 s"), "arms.N.note: unknown key"),
    (lambda r: runs(r, "N").update(raw=[7.77]), "session.arms.N.runs_s.raw: unknown key"),
    (lambda r: r["session"].update(date={"X9": 7.77}), "session.date: an object"),
    (lambda r: r["session"].update(order=[{"X9": 7.77}]), "session.order: an object"),
    (lambda r: r["session"]["arms"].pop("D8"), "session.arms.D8: missing"),
    (lambda r: r["session"]["arms"]["S"].pop("peak_footprint_gb"), "session.arms.S.peak_footprint_gb: missing"),
    (lambda r: runs(r, "D").update(value=None, status="pending"), "not every run and footprint is verified"),
    (lambda r: runs(r, "D8", "peak_footprint_gb").update(value=None, status="pending"), "not every run and footprint"),
    (lambda r: runs(r, "N")["value"].append(1.0), "is not 3 runs"),
    (lambda r: r["method"].update(timed_rounds_per_arm=2), "at least three"),
    (lambda r: r["method"].update(profiler=True), "profiler"),
    (lambda r: r["session"].update(cache="s1"), "as S4 did"),
    (lambda r: r["session"].update(vpipe_commit="0" * 40), "another vpipe commit"),
    (lambda r: r["arms"]["S"].update(commit="0" * 40), "arm S did not run"),
    (lambda r: r["arms"]["P"].update(commit="0" * 40), "arm P did not run"),
    (lambda r: r["arms"]["N"].update(commit="main"), "arms.N.commit: not a full commit"),
    (lambda r: r["arms"]["N"].update(commit=None), "arms.N.commit: missing"),
    (lambda r: r["arms"]["S"].update(source_digest="8aae1e7d"), "arms.S.source_digest: not a SHA-256"),
    (lambda r: r["arms"]["N"].update(source_digest=None), "arms.N.source_digest: missing"),
    (lambda r: r["arms"]["N"].update(engine="f" * 40), "arms.N.engine: unknown key"),
    (lambda r: r["sources"]["verify"].update(verdict="FAIL"), "not one of"),
    (lambda r: r["sources"]["verify"].update(verdict="verified (build X9 took 7.77 s)"), "not one of"),
    (lambda r: r["sources"]["verify"].update(verdict=None), "not one of"),
    (lambda r: r["arms"]["N"].update(command="--preset fast-24gb --x9"), "arms.N.command is not"),
    (lambda r: r["session"]["order"].__setitem__(0, "X9"), "session.order: not every arm 3 times"),
    (lambda r: r["session"]["order"].pop(), "session.order: not every arm 3 times"),
    (lambda r: r["session"].update(order="stock"), "session.order: not a list"),
    (lambda r: r["session"].update(date="X9, 7.77 s"), "session.date: 'X9, 7.77 s'"),
    (lambda r: r["machine"].update(mlx="X9"), "machine.mlx: 'X9'"),
    (lambda r: r["machine"].update(chip="Apple M6"), "machine.chip is not the page's Mac"),
    (lambda r: runs(r, "N").update(unit="ms"), "session.arms.N.runs_s: unit 'ms'"),
    (lambda r: runs(r, "N")["value"].__setitem__(0, float("nan")), "not a list of positive numbers"),
    (lambda r: runs(r, "N")["value"].__setitem__(0, -40.0), "not a list of positive numbers"),
    (lambda r: runs(r, "D")["value"].__setitem__(0, 0), "not a list of positive numbers"),
    (lambda r: runs(r, "S")["value"].__setitem__(0, "200"), "not a list of positive numbers"),
    (lambda r: runs(r, "S", "peak_footprint_gb")["value"].__setitem__(0, True), "not a list of positive numbers"),
    (lambda r: r["arms"]["N"].update(steps=None), "arms.N.steps: not a count"),
    (lambda r: r["arms"]["N"].update(video_evaluations=3), "--steps 3 does not give 3 video evaluations"),
    (lambda r: r["arms"]["N"].update(draft=None), "arms.N.draft: None, but"),
    (lambda r: r["arms"]["P"].update(audio_only_steps=0), "arms.P.audio_only_steps: 0, but"),
    (lambda r: r["arms"]["N"].update(mp4_sha256=None), "arms.N.mp4_sha256: not a SHA-256"),
    (lambda r: r["method"].update(timed_rounds_per_arm="3"), "timed_rounds_per_arm: not a count"),
    (lambda r: r["sources"]["records"].update(sha256=None), "sources.records"),
])
def test_a_release_is_refused_for_every_wrong_file(released, edit, why):
    rel = staged()
    edit(rel)
    assert why in refusal("v99.0.0", checked(rel))  # the hash is right, so it is the rule itself that refuses


@pytest.mark.parametrize("edit", [
    lambda r: runs(r, "N")["value"].__setitem__(0, 30.0),
    lambda r: runs(r, "N", "peak_footprint_gb")["value"].__setitem__(0, 0.5),
    lambda r: r["arms"]["N"].update(steps=2),
    lambda r: r["arms"]["N"].update(video_evaluations=1),
    lambda r: r["arms"]["N"].update(command="--preset other"),
    lambda r: r["arms"]["N"].update(commit="a" * 40),
    lambda r: r["session"].update(date="2000-01-02"),
    lambda r: r["machine"].update(macos="9.9"),
])
def test_a_hand_edit_after_the_review_is_refused(released, edit):
    rel = staged()
    edit(rel)
    assert "not the file the reviewer's check was recorded for" in refusal("v99.0.0", rel)


def test_a_release_is_refused_for_a_wrong_version_or_other_engine_code(released, monkeypatch):
    assert "already the release" in refusal(released["release"]["earlier_sessions"]["version"], staged())
    assert "not a version tag" in refusal("next", staged())
    monkeypatch.setattr(mc, "same_engine", lambda commit, ver: False)
    assert "measure the released build" in refusal("v99.0.0", staged())
    monkeypatch.setattr(mc, "history_problems", lambda rel, cur: [f"{rel['release']} after {cur}"])
    assert f"v99.0.0 after {released['release']['earlier_sessions']['version']}" in refusal("v99.0.0", staged())


def run_main(monkeypatch, root, *args, release=None):
    """main() on a copy of the pages, charts and data under root; the real ones are never written."""
    def there(p):
        return root / p.relative_to(ROOT)
    for p in (mc.DATA, mc.FOX_PAGE, *mc.PAGES.values(), *mc.READMES.values(), *(mc.IMG / n for n in mc.CHARTS)):
        there(p).parent.mkdir(parents=True, exist_ok=True)
        there(p).write_bytes(p.read_bytes())
    if release is not None:
        there(mc.RELEASE_DATA).write_text(json.dumps(release), encoding="utf-8")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with monkeypatch.context() as m:
        for name in ("DATA", "RELEASE_DATA", "FOX_PAGE", "IMG", "STRIP"):
            m.setattr(mc, name, there(getattr(mc, name)))
        for name in ("PAGES", "READMES"):
            m.setattr(mc, name, {k: there(p) for k, p in getattr(mc, name).items()})
        m.setattr(mc, "ROOT", root)
        m.setattr(sys, "argv", ["make_compare_vpipe.py", *map(str, args)])
        try:
            code = mc.main()
        except SystemExit as e:
            code = str(e.code)
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    return code, {p.name for p in after if after[p] != before.get(p)}


@pytest.mark.parametrize("mode", [(), ("--check",), ("--release",), ("--frames", "a", "b", "c")])
@pytest.mark.parametrize("by_hand, why", [
    (lambda r: r, "outside the repository"),
    (lambda r: r.update(release="v99.0.0"), "not the file the reviewer's check was recorded for"),
    (lambda r: (r.update(release="v99.0.0"), checked(r)), "tag v99.0.0 does not exist"),
])
def test_a_staged_file_copied_into_the_repository_stops_every_mode(monkeypatch, tmp_path, mode, by_hand, why):
    rel = staged()
    by_hand(rel)
    code, written = run_main(monkeypatch, tmp_path, *mode, release=rel)
    assert why in str(code) and written == set()


def test_a_release_is_written_only_after_it_renders(released, monkeypatch, tmp_path):
    src = tmp_path / "staged.json"
    src.write_text(json.dumps(staged()), encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(mc, "release_fox", lambda rel, d: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            run_main(m, tmp_path / "a", "--next-release", "v99.0.0", src)
    assert not list((tmp_path / "a").rglob(mc.RELEASE_DATA.name))
    code, written = run_main(monkeypatch, tmp_path / "b", "--next-release", "v99.0.0", src)
    assert code == 0 and {mc.RELEASE_DATA.name, "fox-benchmark.md", *(p.name for p in mc.READMES.values())} <= written
    out = json.loads(next((tmp_path / "b").rglob(mc.RELEASE_DATA.name)).read_text(encoding="utf-8"))
    assert out["release"] == "v99.0.0" and out["about"].startswith("v99.0.0's fast path") and mc.release_problems(out, released) == []  # later runs accept it
    fox = next((tmp_path / "b").rglob("fox-benchmark.md")).read_text(encoding="utf-8")
    assert f"commit `{'f' * 10}`: `{'f' * 64}`" in fox and f"commit `8cc70bc{'e' * 3}`: `{'8' * 64}`" in fox
    out["session"]["arms"]["S"]["peak_footprint_gb"]["value"][0] = 0.1
    assert mc.release_problems(out, released) != []


ENGINE = {
    "minimax_h3_mlx/__init__.py": '"""Package."""\n\n__version__ = "0.2.0"\n',
    "minimax_h3_mlx/core.py": "x = 1\n",
    "scripts/generate.py": "y = 1\n",
    "pyproject.toml": '[project]\nname = "e"\nversion = "0.2.0"\ndescription = "d"\ndependencies = ["mlx>=0.32.0"]\n',
    "requirements.txt": "mlx>=0.32.0\n# a note\n",
    "uv.lock": 'version = 1\n[[package]]\nname = "e"\nversion = "0.2.0"\nsource = { editable = "." }\n'
               '[[package]]\nname = "mlx"\nversion = "0.32.0"\nsource = { registry = "r" }\n',
}


@pytest.mark.parametrize("path, old, new, same", [
    (None, None, None, True),  # a release: the version changes in three files and nothing else does
    ("pyproject.toml", '"d"', '"another description"', True),
    ("requirements.txt", "# a note", "# another note", True),
    ("minimax_h3_mlx/core.py", "x = 1", "x = 2", False),
    ("scripts/generate.py", "y = 1", "y = 2", False),
    ("minimax_h3_mlx/__init__.py", '"""Package."""', '"""Package."""\nimport os', False),
    ("pyproject.toml", "mlx>=0.32.0", "mlx>=0.32.4", False),
    ("requirements.txt", "mlx>=0.32.0", "mlx>=0.32.4", False),
    ("uv.lock", 'name = "mlx"\nversion = "0.32.0"', 'name = "mlx"\nversion = "0.32.4"', False),
    ("uv.lock", None, None, False),  # gone
])
def test_the_measured_engine_must_be_the_tagged_one(monkeypatch, tmp_path, path, old, new, same):
    pytest.importorskip("tomllib")

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                               "-C", str(tmp_path), *args], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    for name, text in ENGINE.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "measured")
    measured = git("rev-parse", "HEAD")
    for name in ("minimax_h3_mlx/__init__.py", "pyproject.toml", "uv.lock"):
        f = tmp_path / name
        f.write_text(f.read_text(encoding="utf-8").replace('"0.2.0"', '"99.0.0"'), encoding="utf-8")
    if path and old:
        f = tmp_path / path
        assert old in f.read_text(encoding="utf-8")
        f.write_text(f.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    elif path:
        (tmp_path / path).unlink()
    git("add", "-A")
    git("commit", "-qm", "released")
    git("tag", "v99.0.0")
    monkeypatch.setattr(mc, "ROOT", tmp_path)
    assert mc.tag_exists("v99.0.0") and not mc.tag_exists("v98.0.0")
    assert mc.same_engine(measured, "v99.0.0") is same
    assert mc.same_engine("0" * 40, "v99.0.0") is False


def test_a_reader_can_check_the_code_of_every_arm(monkeypatch, tmp_path):
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                               "-C", str(tmp_path), *args], check=True, capture_output=True, text=True).stdout.strip()

    def commit(files, tag=None):
        for name, data in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_bytes(data)
        git("add", "-A")
        git("commit", "-qm", "c")
        if tag:
            git("tag", tag)
        return git("rev-parse", "HEAD")

    def of_folder():
        """The harness's own formula, over files on disk."""
        h = hashlib.sha256()
        for p in sorted(p.relative_to(tmp_path) for part in ("scripts", "minimax_h3_mlx") for p in (tmp_path / part).rglob("*.py")):
            h.update(str(p).encode() + b"\0" + (tmp_path / p).read_bytes())
        return h.hexdigest()
    git("init", "-q")
    empty = commit({"README.md": b"", "scripts/run.sh": b""})
    old = commit({"scripts/a/b.py": b"1\n", "scripts/a-b.py": b"2", "scripts/a.py": b"", "scripts/run.sh": b"x", "README.md": b"r",
                  "minimax_h3_mlx/core.py": b"\n\xe5\xad\x97 = 1\r\n"}, "v1.0.0")  # path order is not string order here
    d_old = of_folder()
    new = commit({"minimax_h3_mlx/core.py": b"x = 2\n"})
    d_new = of_folder()
    git("checkout", "-qb", "private", new)
    private = commit({"README.md": b"same code, never released"})
    git("checkout", "-q", "-")
    commit({"minimax_h3_mlx/__init__.py": b"version", "scripts/page.py": b"page"}, "v99.0.0")
    monkeypatch.setattr(mc, "ROOT", tmp_path)
    assert d_old != d_new and (mc.source_digest(old), mc.source_digest(new), mc.source_digest(private)) == (d_old, d_new, d_new)
    assert mc.source_digest("0" * 40) is None and mc.source_digest(empty) is None  # never the hash of nothing

    def problems(n=new, digest=d_new, s=old):
        rel = {"release": "v99.0.0", "arms": {"S": {"commit": s, "source_digest": d_old}, "N": {"commit": n, "source_digest": digest}}}
        return mc.history_problems(rel, "v1.0.0")
    assert problems() == []
    assert "arms.N.source_digest is not the digest" in problems(digest=d_old)[0]
    assert "is not in v99.0.0's history" in problems(n=private)[0]  # the right code, but nobody else has the commit
    assert "is not in v99.0.0's history" in problems(n="0" * 40)[0]
    assert "is not in v1.0.0's history" in problems(s=new)[0]


def test_the_digest_command_gives_what_the_harness_recorded_for_the_current_release():
    ver = json.loads(mc.DATA.read_text(encoding="utf-8"))["release"]["earlier_sessions"]["version"]
    if not mc.tag_exists(ver):
        pytest.skip(f"this clone has no tag {ver}")
    r = subprocess.run([sys.executable, str(SCRIPT), "--digest", ver], capture_output=True, text=True)
    assert (r.returncode, r.stdout) == (0, "260ce45be198d50455b9ab6040f7a27fc35ff0cdfc7971911a223c2893988e78\n")


def test_the_digest_command_refuses_an_unknown_commit_and_an_empty_one(monkeypatch, tmp_path, capsys):
    for i, rev in enumerate(("0" * 40, "")):  # an unset shell variable must not start the default mode, which writes pages
        assert run_main(monkeypatch, tmp_path / str(i), "--digest", rev) == (1, set())
        out = capsys.readouterr()
        assert out.out == "" and f"{rev!r}: no such commit" in out.err


def test_the_readme_line_is_two_sentences_with_their_scope(released):
    d = mc.Data(mc.with_release(released, mc.take_release("v99.0.0", staged(), released)))
    for lang, stop, lossy, page in (("en", ". ", "lossy", "docs/compare-vpipe.md"), ("zh-TW", "。", "有損", "docs/compare-vpipe.zh-TW.md"),
                                    ("zh-CN", "。", "有损", "docs/compare-vpipe.zh-CN.md"), ("ja", "。", "非可逆", "docs/compare-vpipe.md")):
        line = mc.Render(d, lang).readme()
        for part in ("v99.0.0", "40.00", "80.00", "50.00", "Apple M5 Ultra", "256 GB", f"]({page})"):
            assert part in line, (lang, part)
        assert line.count(lossy) == 2, lang  # our fast path and D8
        assert len([x for x in line.split(stop) if x]) == 2 and len(line) < 400, lang


def test_d8_is_said_to_beat_the_older_release_only_where_every_run_did(released):
    text = blocks_of(mc.PAGES["en"].read_text(encoding="utf-8"))
    if mc.RELEASE_DATA.exists():
        assert text.count("D8 finished sooner than v0.2.0 in every timed round of S4 and S5, by 0.49–0.67 s (2–3%).") == 2
    d = mc.Data(mc.with_release(released, mc.take_release("v99.0.0", staged(), released)))
    assert "round of S4, by" in mc.Render(d, "en").d8_first()  # the made-up S5 has both at 50 s
    released["sessions"]["S4"]["arms"]["D8"]["runs_s"]["value"][0] = 99.0
    assert mc.Render(mc.Data(released), "en").d8_first() == ""


def test_the_change_list_of_the_vpipe_graphs_matches_the_files():
    """Apache-2.0 4(b): the graphs are vpipe's, changed. Their README has one row per changed setting, one column per graph."""
    rows = [[c.strip().strip("`") for c in x.strip("|").split("|")]
            for x in (mc.GRAPHS / "README.md").read_text(encoding="utf-8").splitlines() if x.startswith("|")]
    names, table = rows[0][2:], rows[2:]
    assert tuple(names) == mc.VPIPE_ARMS and len(table) == 13
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    prompt = (ROOT / "examples/int8-turbo-768x448/prompt.txt").read_text(encoding="utf-8").strip()
    for i, name in enumerate(names):
        graph = {s["id"]: s["config"] for s in json.loads((mc.GRAPHS / f"{name}.plan.json").read_text(encoding="utf-8"))["stages"]}
        assert graph["text-prompt"]["text"] == prompt
        for setting, *cells in table[1:]:
            stage, key = setting.split(".")
            value = graph[stage].get(key)
            shown = "—" if value is None else value if isinstance(value, str) else json.dumps(value)
            assert cells[1 + i] == shown, (name, setting)
            assert value is None or key in notice or shown in notice, (name, setting)


def test_the_page_leads_with_the_release_and_keeps_every_older_session(released):
    texts, svgs, _ = mc.render_all(mc.Data(released), mc.take_release("v99.0.0", staged(), released))
    old, _, _ = mc.render_all(mc.Data(released), None)
    for lang, p in mc.PAGES.items():
        text = blocks_of(texts[p])
        s4, s5 = text.index("| S4 |"), text.index("40.00, 41.00, 39.00")
        assert s5 < s4 and "0.50" in text and "0.80" in text, lang  # 40/80 and 40/50
        assert "200.00" in text and "5.00" in text and "0.49–0.51" in text, lang  # stock, stock / fast, round by round
        rows = [x for x in blocks_of(old[p]).splitlines() if re.match(r"\| S[123] \|", x)]
        assert rows and all(x in text for x in rows), lang
    assert svgs["compare-vpipe-walltime.svg"].index("S5 Ours v99.0.0") < svgs["compare-vpipe-walltime.svg"].index("S4 Ours")


def test_the_reviewers_caveats_are_shown_with_their_own_session_only(released):
    rel = staged()
    for ours in (False, True):
        if ours:
            rel["sources"]["verify"]["sha256"] = released["sources"]["verify-s5"]["sha256"]
        texts, _, _ = mc.render_all(mc.Data(released), mc.take_release("v99.0.0", checked(rel), released))
        for p in mc.PAGES.values():
            assert all((x in texts[p]) is ours for x in ("17.6–18.6 GB", "8.3 GB", "115.03", "6.38")), p.name


def test_the_two_files_on_the_release_session_agree():
    """docs/data/m5-ultra-release.json (flags, warm-ups, disk reads) and RELEASE_DATA are two records of one session."""
    if not mc.RELEASE_DATA.exists():
        pytest.skip("no release file")
    a = json.loads((ROOT / "docs/data/m5-ultra-release.json").read_text(encoding="utf-8"))
    b = json.loads(mc.RELEASE_DATA.read_text(encoding="utf-8"))
    for x, y in (("stock", "S"), ("fast_v020", "P"), ("fast_v030", "N")):
        one, code, two = a["arms"][x], b["arms"][y], b["session"]["arms"][y]
        assert one["runs_s"] == pytest.approx(two["runs_s"]["value"], abs=0.00051), x
        assert [v / 1e9 for v in one["peak_footprint_bytes"]] == pytest.approx(two["peak_footprint_gb"]["value"], abs=0.0051), x
        assert (one["engine"], one["source_digest"], one["mp4_sha256"], one["wav_sha256"]) == \
            (code["commit"], code["source_digest"], code["mp4_sha256"], code["wav_sha256"]), x


def tables(text):
    """Cell counts of every Markdown table: header, delimiter and body rows. GitHub drops the table if the first two differ."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if i and re.fullmatch(r"\|(?:\s*:?-+:?\s*\|)+", line):
            rows = [lines[i - 1], line]
            for body in lines[i + 1:]:
                if not body.startswith("|"):
                    break
                rows.append(body)
            yield lines[i - 1], [len(re.split(r"(?<!\\)\|", r.strip())) for r in rows]


def test_every_table_has_one_cell_per_column(released):
    texts, _, _ = mc.render_all(mc.Data(released), mc.take_release("v99.0.0", staged(), released))
    found = [(p.name, head, counts) for p, text in texts.items() for head, counts in tables(text)]
    assert [x for x in found if len(set(x[2])) != 1] == []
    heads = [head for _, head, _ in found]
    assert any("WAV SHA-256" in h for h in heads) and sum("v99.0.0 ÷" in h for h in heads) == 3


def test_taking_a_release_in_names_the_python_it_needs(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "version_info", (3, 9, 6))
    code, written = run_main(monkeypatch, tmp_path, "--next-release", "v99.0.0", "missing.json")
    assert "needs Python 3.11" in str(code) and written == set()


def test_new_runs_move_every_number(released):
    src = staged()
    src["session"]["arms"]["N"]["runs_s"]["value"] = [25.0, 26.0, 24.0]
    checked(src)
    d = mc.Data(released)
    texts, _, _ = mc.render_all(d, mc.take_release("v99.0.0", src, released))
    for lang, p in mc.READMES.items():
        assert "25.00" in texts[p], lang
        assert len(texts[p].splitlines()) <= 100, lang  # tests/test_docs_links.py holds a README to that
        assert not [x for x in texts[p].splitlines() if x.startswith("<!-- gen:")], lang  # raw HTML to GitHub
    assert f"commit `{'f' * 10}`" in texts[mc.FOX_PAGE]
    assert "recomputed it from the raw records: verified with caveats." in texts[mc.FOX_PAGE]
    for p in mc.PAGES.values():
        assert "25.00, 26.00, 24.00 | 25.00" in texts[p]
        assert "0.31" in texts[p] and "0.50" in texts[p] and "8.00" in texts[p]  # 25/80, 25/50 and 200/25
        assert "v99.0.0 ÷" in texts[p] and mc.prose_digits(texts[p]) == [] and mc.bold_breaks(texts[p]) == []


@pytest.mark.parametrize("arm", ["P", "N"])
def test_same_output_is_claimed_only_when_the_hashes_match(released, arm):
    src = staged()
    src["arms"][arm]["mp4_sha256"] = "0" * 64
    for lang, p in mc.PAGES.items():
        same = mc.T[lang]["same_new"].format(ver="v99.0.0", cur=released["release"]["earlier_sessions"]["version"])
        for rel, n in ((staged(), 3), (checked(src), 0)):  # the summary, the output section, how to reproduce
            texts, _, _ = mc.render_all(mc.Data(released), mc.take_release("v99.0.0", rel, released))
            assert texts[p].count(same.strip()) == n, lang


def test_unverified_runs_never_reach_a_page(released):
    rel, d = staged(), mc.Data(released)
    rel["release"] = "v99.0.0"
    rel["session"]["arms"]["N"]["runs_s"].update(value=[33.0, 34.0, 35.0], status="pending")
    with pytest.raises(SystemExit, match="not every run and footprint is verified"):
        mc.render_all(d, rel)
    assert "34.00" not in mc.draft_text(rel, d)


def test_a_session_that_has_not_run_can_be_previewed_but_not_published(released):
    rel, d = staged(ran=False), mc.Data(released)
    assert mc.check_release(rel, released, published=False) == []
    text = mc.draft_text(rel, d)
    assert "*pending*" in text and "vNEXT" in text
    assert "not every run and footprint is verified" in refusal("v99.0.0", rel)
