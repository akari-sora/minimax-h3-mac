"""Tests for `minimax-h3-generate --preset` and `--print-argv`. Parser and file checks only: nothing loads MLX
weights or generates.

- Without --preset the CLI gives exactly what it gave before presets existed (tests/data/generate_cli_golden.json,
  dumped from the parser at 8338da8 by tests/data/golden_dump.py).
- `--preset fast-24gb` expands to the published fast command, arm F of docs/data/m5-ultra-fox.json, plus the exact
  switches (same mp4 and WAV) and, on an M5 Ultra, one SDPA call over all heads.
- Your own flags and the model-path environment variables win over the preset.
- Settings outside what the preset was measured with are refused with a fix.
- Missing model files are named with the command that fetches or builds them.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shlex
import stat
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import cli_presets  # noqa: E402
from minimax_h3_mlx import generate_cli as g  # noqa: E402

GOLDEN = json.loads((ROOT / "tests" / "data" / "generate_cli_golden.json").read_text())
FOX = json.loads((ROOT / "docs" / "data" / "m5-ultra-fox.json").read_text())
F_FLAGS: list[str] = FOX["arms"]["F"]["flags"]
# the exact switches the preset adds to arm F on every chip, and the M5 Ultra's own
EXACT = ["--sdpa-serial-heads-min-rows", "8000", "--video-vae-no-block-eval", "--w8a8-fused-residual",
         "--w8a8-fused-swiglu-quant", "--w8a8-fused-adaln-quant", "--audio-fast-activation", "--stream-mux"]
ULTRA = ["--sdpa-serial-heads", "0"]
P = "A fox runs through a forest."
PROJECT_VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
NEW_KEYS = {"preset": None, "models_dir": None, "print_argv": False, "print_argv_json": False,
            # the exact fast-path switches (default off)
            "sdpa_serial_heads_min_rows": 0, "video_vae_no_block_eval": False, "w8a8_fused_residual": False,
            "w8a8_fused_swiglu_quant": False, "w8a8_fused_adaln_quant": False,
            "audio_fast_activation": False, "stream_mux": False, "warm_video_vae": None,
            # the exact video VAE switches (default off)
            "video_vae_gemm_tile": None, "video_vae_gpu_post": False,
            "video_vae_one_pass_kernels": False}


@pytest.fixture(autouse=True)
def _chip(monkeypatch):
    """The preset's per-chip flags depend on the host; these tests run as on the Apple M6 unless they say so."""
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M6")


def jsonable(value):
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def namespace(args) -> dict:
    return {key: jsonable(value) for key, value in sorted(vars(args).items())}


def parse_error(argv: list[str], env: dict | None = None) -> str:
    """The parser's error message for argv (after 'error: '); fails if argv parses."""

    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        try:
            g.parse_args(argv, env={} if env is None else env)
        except SystemExit as exc:
            assert exc.code == 2, (argv, exc.code)
            return buf.getvalue().strip().splitlines()[-1].split("error: ", 1)[-1]
    raise AssertionError(f"expected a parse error for {argv!r}")


def resolve(argv: list[str], env: dict | None = None):
    return g.resolve_args(argv, env={} if env is None else env)


def run_main(argv: list[str], cwd: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    previous = Path.cwd()
    os.chdir(cwd)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = g.main(argv)
    finally:
        os.chdir(previous)
    return code, out.getvalue(), err.getvalue()


# --- without --preset: unchanged --------------------------------------------------------------------------------


def test_without_preset_namespaces_match_golden():
    for name, case in GOLDEN["cases"].items():
        args, resolved = resolve(case["argv"], case["env"])
        got = namespace(args)
        new = {key: got.pop(key) for key in NEW_KEYS}
        assert got == case["ns"], name
        assert new == NEW_KEYS, name
        assert resolved is None, name


def test_without_preset_errors_match_golden():
    for name, case in GOLDEN["errors"].items():
        assert parse_error(case["argv"], case["env"]) == case["message"], name


def _resolve_option(token: str, table: dict) -> str | None:
    """argparse's rule for a long token: the option it names exactly, else the unique option it is a prefix of."""

    if token in table:
        return token
    matches = [option for option in table if option.startswith("--") and option.startswith(token)]
    return matches[0] if len(matches) == 1 else None


def _sets(action: argparse.Action, option: str):
    """What ``option`` sets when given: an on/off flag's value, or "value" for an option that takes one."""

    if isinstance(action, argparse.BooleanOptionalAction):
        return not option.startswith("--no-")
    return action.const if action.nargs == 0 else "value"


def test_every_old_option_and_abbreviation_still_resolves_the_same():
    """Same destination and same on/off value for every old option and every prefix argparse accepted."""

    old, old_values = GOLDEN["options"], GOLDEN["option_values"]
    actions = {option: action for action in g.build_parser()._actions for option in action.option_strings}
    for option, dest in old.items():
        assert actions[option].dest == dest and _sets(actions[option], option) == old_values[option], option
    checked = 0
    for option in old:
        if not option.startswith("--"):
            continue
        for end in range(3, len(option) + 1):
            prefix = option[:end]
            before = _resolve_option(prefix, old)
            if before is not None:
                now = _resolve_option(prefix, actions)
                assert now is not None, prefix
                assert (actions[now].dest, _sets(actions[now], now)) == (old[before], old_values[before]), prefix
                checked += 1
    assert checked > 500, checked


# --- --preset fast-24gb ------------------------------------------------------------------------------------------


def test_preset_expands_to_the_published_fast_command():
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.argv == F_FLAGS + EXACT + [P]
    assert resolved.replaced == [] and resolved.from_env == {}
    assert (resolved.chip, resolved.chip_flags) == ("Apple M6", [])
    direct = namespace(g.parse_args([P] + F_FLAGS + EXACT, env={}))
    got = namespace(args)
    assert (got.pop("preset"), got.pop("models_dir")) == ("fast-24gb", "models")
    direct.pop("preset"), direct.pop("models_dir")
    assert got == direct
    assert args.seed == 43 and (args.width, args.height) == (864, 480) and args.steps == 3
    assert args.w8a8_fc2_split_k == 2
    assert args.sdpa_serial_heads == 1 and args.sdpa_serial_heads_min_rows == 8000 and args.video_vae_no_block_eval
    assert args.w8a8_fused_residual and args.w8a8_fused_swiglu_quant and args.w8a8_fused_adaln_quant


@pytest.mark.parametrize("chip", [None, "Apple M6", "Apple M5 Max", "Apple M4 Pro"])
def test_one_sdpa_call_only_on_the_chip_it_was_measured_on(monkeypatch, chip):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: chip)
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.argv == F_FLAGS + EXACT + [P] and resolved.chip_flags == [] and args.sdpa_serial_heads == 1


def test_m5_ultra_adds_one_sdpa_call_and_your_flag_wins(monkeypatch):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M5 Ultra")
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.argv == F_FLAGS + EXACT + ULTRA + [P]
    assert (resolved.chip, resolved.chip_flags) == ("Apple M5 Ultra", [("--sdpa-serial-heads", "0")])
    assert args.sdpa_serial_heads == 0
    args, resolved = resolve([P, "--preset", "fast-24gb", "--sdpa-serial-heads", "1"])
    assert args.sdpa_serial_heads == 1 and resolved.argv.count("--sdpa-serial-heads") == 1
    assert resolved.replaced == ["--sdpa-serial-heads"] and resolved.chip_flags == []
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = run_main([P, "--preset", "fast-24gb", "--print-argv"], Path(tmp))
        assert code == 0 and "Apple M5 Ultra: the preset adds --sdpa-serial-heads 0 (same output)" in err
        code, out, _ = run_main([P, "--preset", "fast-24gb", "--print-argv-json"], Path(tmp))
        assert code == 0 and json.loads(out)["chip_flags"] == [["--sdpa-serial-heads", "0"]]


@pytest.mark.parametrize("chip,extra", [("Apple M6", []), ("Apple M5 Ultra", ["--sdpa-serial-heads", "1"])])
def test_the_off_forms_give_arm_f_back(monkeypatch, chip, extra):
    """Every switch the preset adds to arm F has an off form, so arm F needs no hand-edited command."""

    monkeypatch.setattr(cli_presets, "host_chip", lambda: chip)
    args, resolved = resolve([P, "--preset", "fast-24gb", *shlex.split(cli_presets.ARM_F_OFF), *extra])
    arm_f = namespace(g.parse_args([P] + F_FLAGS, env={}))
    got = namespace(args)
    for key in ("preset", "models_dir"):
        got.pop(key), arm_f.pop(key)
    assert got == arm_f
    assert resolved.chip_flags == [] and len(resolved.replaced) == 7 + (1 if extra else 0)
    for text in ("--sdpa-serial-heads-min-rows 0", "--no- form", "--sdpa-serial-heads 1"):
        assert text in cli_presets.PRESET_HELP, text


@pytest.mark.parametrize("flag", ["--video-vae-no-block-eval", "--w8a8-fused-residual", "--w8a8-fused-swiglu-quant",
                                  "--w8a8-fused-adaln-quant", "--audio-fast-activation", "--stream-mux"])
def test_every_new_on_off_switch_has_an_off_form_that_print_argv_shows(flag):
    dest = flag[2:].replace("-", "_")
    needs = ["--w8a8-fused-residual"] if flag == "--w8a8-fused-swiglu-quant" else []
    on = g.parse_args([P, "-c", "ck", *needs, flag], env={})
    off = g.parse_args([P, "-c", "ck", *needs, flag, "--no-" + flag[2:]], env={})
    assert getattr(on, dest) is True and getattr(off, dest) is False
    args, resolved = resolve([P, "--preset", "fast-24gb", "--no-" + flag[2:]])
    assert getattr(args, dest) is False and "--no-" + flag[2:] in resolved.argv
    assert flag not in resolved.argv


@pytest.mark.parametrize("token,full", [
    ("--no-a", "--no-audio-fast-activation"), ("--no-audio", "--no-audio-fast-activation"),
    ("--no-v", "--no-video-vae-no-block-eval"), ("--no-video", "--no-video-vae-no-block-eval"),
])
@pytest.mark.parametrize("preset", [[], ["--preset", "fast-24gb"]])
def test_no_audio_and_no_video_stay_unrecognized(token, full, preset):
    """They were errors before the --no- forms existed; they must not quietly turn a switch off now."""

    message = parse_error([P, "-c", "ck", *preset, token])
    assert message.startswith(f"unrecognized arguments: {token}") and full in message, message


def test_turning_the_residual_off_drops_the_swiglu_quant_that_needs_it():
    args, resolved = resolve([P, "--preset", "fast-24gb", "--no-w8a8-fused-residual"])
    assert not args.w8a8_fused_residual and not args.w8a8_fused_swiglu_quant and args.w8a8_fused_adaln_quant
    assert resolved.replaced == ["--w8a8-fused-residual", "--w8a8-fused-swiglu-quant"]
    assert "--w8a8-fused-swiglu-quant" not in resolved.argv
    with tempfile.TemporaryDirectory() as tmp:
        code, out, err = run_main([P, "--preset", "fast-24gb", "--no-w8a8-fused-residual", "--print-argv"], Path(tmp))
        assert code == 0 and "--w8a8-fused-swiglu-quant" not in out
        assert "replace the preset's --w8a8-fused-residual --w8a8-fused-swiglu-quant" in err
    for argv in ([P, "--preset", "fast-24gb", "--no-w8a8-fused-residual", "--w8a8-fused-swiglu-quant"],
                 [P, "-c", "ck", "--w8a8-fused-swiglu-quant"]):
        assert parse_error(argv) == "--w8a8-fused-swiglu-quant needs --w8a8-fused-residual", argv


def test_split_k_zero_gives_the_m6_session_flags():
    """The Apple M6 91.5 s runs had every published flag except --w8a8-fc2-split-k 2 (and also wrote a profile with
    --forward-profile-json, which the published command leaves out); the preset adds the exact switches to them."""

    args, _ = resolve([P, "--preset", "fast-24gb", "--w8a8-fc2-split-k", "0"])
    without = list(F_FLAGS)
    at = without.index("--w8a8-fc2-split-k")
    del without[at:at + 2]
    m6 = namespace(g.parse_args([P] + without + EXACT, env={}))
    got = namespace(args)
    for key in ("preset", "models_dir"):
        got.pop(key), m6.pop(key)
    assert got == m6
    for text in ("--w8a8-fc2-split-k 2", "--w8a8-fc2-split-k 0", "--forward-profile-json"):
        assert text in cli_presets.PRESET_HELP, text


def test_your_flags_win_in_every_spelling():
    argv = [P, "--preset", "fast-24gb", "--seed", "7", "-s4", "--draft-res=512x288", "--no-stream-blocks",
            "-o", "out/x.mp4", "--turbo-lora", "/x/lora.safetensors", "--pres", "fast-24gb"]
    args, resolved = resolve(argv)
    assert (args.seed, args.steps, args.draft_resolution) == (7, 4, (512, 288))
    assert args.stream_blocks is False and args.output == "out/x.mp4" and args.turbo_lora == "/x/lora.safetensors"
    assert resolved.replaced == ["--seed", "--turbo-lora", "--steps", "--draft-resolution", "--stream-blocks"]
    for flag in ("--steps", "--draft-resolution", "--stream-blocks", "--preset", "--pres"):
        assert flag not in resolved.argv, flag
    assert resolved.argv.count("--seed") == 1 and resolved.argv.count("--turbo-lora") == 1
    tail = [P, "--seed", "7", "-s4", "--draft-res=512x288", "--no-stream-blocks", "-o", "out/x.mp4",
            "--turbo-lora", "/x/lora.safetensors"]
    assert resolved.argv[-len(tail):] == tail
    assert args.low_memory is True and args.w8a8_weights == "models/H3-W8A8-hadamard"


def test_canvas_given_as_width_and_height_replaces_resolution():
    args, resolved = resolve([P, "--preset", "fast-24gb", "--width", "864", "--height", "480"])
    assert "--resolution" in resolved.replaced and "--resolution" not in resolved.argv
    assert (args.width, args.height) == (864, 480)


def test_environment_paths_beat_the_preset_and_flags_beat_the_environment():
    env = {"MINIMAX_H3_CHECKPOINT": "/e/ck", "MINIMAX_H3_TURBO_LORA": "/e/lora.safetensors"}
    args, resolved = resolve([P, "--preset", "fast-24gb", "--turbo-lora", "/f/lora.safetensors"], env)
    assert args.checkpoint == "/e/ck" and args.turbo_lora == "/f/lora.safetensors"
    assert resolved.from_env == {"--checkpoint": "MINIMAX_H3_CHECKPOINT"}
    assert resolved.argv[resolved.argv.index("--checkpoint") + 1] == "/e/ck"
    for name in env | {"MINIMAX_H3_TRANSFORMER": "", "MINIMAX_H3_TEXT_ENCODER": ""}:
        assert name in cli_presets.PRESET_HELP, name


def test_models_dir():
    args, resolved = resolve([P, "--preset", "fast-24gb", "--models-dir", "/data/h3/"])
    assert args.checkpoint == "/data/h3/MiniMax-H3/FL2VA"
    assert args.turbo_lora == "/data/h3/pdmd_2NFE_lora/lora_model_0.safetensors"
    assert args.video_vae_param_cache == "cache/vae-params"
    args, _ = resolve([P, "--preset=fast-24gb", "--models-dir=~/h3"])
    assert args.text_encoder == str(Path.home() / "h3" / "MiniMax-H3-MLX-TextEncoder-4bit")
    assert "--models-dir only applies with --preset" in parse_error([P, "--models-dir", "/m", "-c", "x"])


def test_double_dash_prompt():
    args, resolved = resolve(["--preset", "fast-24gb", "--seed", "5", "--", "-a fox, from below"])
    assert args.prompt == "-a fox, from below" and args.seed == 5
    assert resolved.argv[-2:] == ["--", "-a fox, from below"]
    again = g.parse_args(shlex.split(resolved.command)[1:], env={})
    assert again.prompt == args.prompt


def test_settings_outside_the_preset_are_refused_with_a_fix():
    base = [P, "--preset", "fast-24gb"]
    cases = {
        ("--resolution", "1344x768"): "measured at 864x480 only",
        ("--width", "480", "--height", "864"): "measured at 864x480 only",
        ("--duration", "10"): "measured for 5 s clips (124 frames)",
        ("--image", "a.png", "--anchor", "first"): "text to video only (--image given)",
        ("--ref-audio", "v.wav"): "text to video only (--ref-audio given)",
        ("--context-video", "c.mp4"): "text to video only (--context-video given)",
        ("--drive-audio", "v.wav"): "drop --drive-audio",
        ("--audio-only", "-o", "x.wav"): "drop --audio-only",
        ("--block-cache",): "Drop --block-cache",
    }
    for extra, expected in cases.items():
        message = parse_error(base + list(extra))
        assert expected in message, (extra, message)
        assert "drop" in message.lower(), (extra, message)
    for extra in (["--duration", "5.1"], ["--width", "864", "--height", "480"], ["--steps", "4"]):
        resolve(base + extra)  # inside what was measured, or an explicit choice: accepted


def test_print_argv_prints_the_command_and_round_trips():
    with tempfile.TemporaryDirectory() as tmp:
        code, out, err = run_main([P, "--preset", "fast-24gb", "--seed", "7", "--print-argv"], Path(tmp))
        assert code == 0
        lines = out.splitlines()
        assert len(lines) == 1 and lines[0].startswith("minimax-h3-generate --checkpoint ")
        argv = shlex.split(lines[0])[1:]
        assert argv[-3:] == [P, "--seed", "7"]
        assert err.startswith(f"minimax-h3-generate {PROJECT_VERSION}") and "seed 7" in err and "disk (estimate)" in err
        assert "missing --checkpoint models/MiniMax-H3/FL2VA" in err and "hf download MiniMaxAI/MiniMax-H3" in err
        rerun = namespace(g.parse_args(argv, env={}))
        first = namespace(g.parse_args([P, "--preset", "fast-24gb", "--seed", "7"], env={}))
        for key in ("preset", "models_dir"):
            rerun.pop(key), first.pop(key)
        assert rerun == first

        code, out, err = run_main([P, "--preset", "fast-24gb", "--print-argv-json"], Path(tmp))
        report = json.loads(out)
        assert code == 0 and err == ""
        assert report["argv"] == F_FLAGS + EXACT + [P] and report["preset"] == "fast-24gb" and report["seed"] == 43
        assert (report["chip"], report["chip_flags"]) == ("Apple M6", [])
        assert report["version"] == PROJECT_VERSION and report["canvas"] == "864x480" and report["frames"] == 124
        assert report["disk"]["estimate"] is True and report["disk"]["to_download_or_build_bytes"] > 100e9
        assert {item["flag"] for item in report["missing"]} >= {"--checkpoint", "--transformer", "--turbo-lora"}

        code, out, _ = run_main([P, "-c", "ck", "--print-argv", "--seed", "3"], Path(tmp))
        assert code == 0 and out.strip() == "minimax-h3-generate 'A fox runs through a forest.' -c ck --seed 3"
    assert "use one of --print-argv and --print-argv-json" in parse_error(
        [P, "-c", "x", "--print-argv", "--print-argv-json"])


# --- missing-file diagnosis --------------------------------------------------------------------------------------


def _write(path: Path, data: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)


def _fake_install(models: Path) -> Path:
    """A complete fast-24gb layout of tiny files, and an ffmpeg stand-in; returns the ffmpeg path."""

    for name in cli_presets._CHECKPOINT_FILES:
        _write(models / "MiniMax-H3" / "FL2VA" / name)
    for folder, shards in (("MiniMax-H3-MLX-Argus-Calibrated-INT8", 2), ("MiniMax-H3-MLX-TextEncoder-4bit", 3)):
        names = [f"model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
        _write(models / folder / "config.json", "{}")
        _write(models / folder / "model.safetensors.index.json",
               json.dumps({"weight_map": {f"w{i}": name for i, name in enumerate(names)}}))
        for name in names:
            _write(models / folder / name)
    blocks = {str(i): {"file": f"block_{i:03d}.safetensors", "bytes": 1} for i in range(50)}
    _write(models / "H3-W8A8-hadamard" / "w8a8_manifest.json", json.dumps(
        {"format": "minimax-h3-w8a8-hadamard-v1", "source": {"num_layers": 50}, "blocks": blocks}))
    for entry in blocks.values():
        _write(models / "H3-W8A8-hadamard" / str(entry["file"]))
    _write(models / "pdmd_2NFE_lora" / "lora_model_0.safetensors")
    ffmpeg = models.parent / "bin" / "ffmpeg"
    _write(ffmpeg, "#!/bin/sh\nexit 0\n")
    ffmpeg.chmod(ffmpeg.stat().st_mode | stat.S_IEXEC)
    return ffmpeg


def test_missing_file_diagnosis_names_each_gap_with_its_fix():
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "m"
        ffmpeg = _fake_install(models)
        argv = [P, "--preset", "fast-24gb", "--models-dir", str(models), "--ffmpeg", str(ffmpeg)]
        args, _ = resolve(argv)
        assert cli_presets.check_assets(args, {}) == []

        (models / "MiniMax-H3-MLX-Argus-Calibrated-INT8" / "model-00002-of-00002.safetensors").unlink()
        (models / "H3-W8A8-hadamard" / "block_049.safetensors").unlink()
        (models / "pdmd_2NFE_lora" / "lora_model_0.safetensors").unlink()
        (models / "MiniMax-H3" / "FL2VA" / "audio_vae" / "model.safetensors").unlink()
        found = {item.flag: item for item in cli_presets.check_assets(args, {})}
        assert set(found) == {"--checkpoint", "--transformer", "--w8a8-weights", "--turbo-lora"}
        assert found["--checkpoint"].problem == "audio_vae/model.safetensors"
        assert found["--checkpoint"].fix[0].endswith(f"--local-dir {models / 'MiniMax-H3'}")
        assert found["--transformer"].problem == "model-00002-of-00002.safetensors"
        assert "hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 --revision 70505b09" in \
            found["--transformer"].fix[0]
        assert found["--w8a8-weights"].problem == "block_049.safetensors"
        assert found["--w8a8-weights"].fix[0].startswith("python scripts/convert_int8_w8a8.py --transformer ")
        assert f"--local-dir {models / 'pdmd_2NFE_lora'}" in found["--turbo-lora"].fix[0]

        manifest = models / "H3-W8A8-hadamard" / "w8a8_manifest.json"
        raw = json.loads(manifest.read_text())
        del raw["blocks"]["49"]
        manifest.write_text(json.dumps(raw))
        found = {item.flag: item for item in cli_presets.check_assets(args, {})}
        assert found["--w8a8-weights"].problem == "1 of 50 blocks not converted"

        code, out, err = run_main(argv, Path(tmp))
        assert code == 2 and out == ""
        assert "missing --transformer" in err and "nothing was generated" in err

        args, _ = resolve(argv[:-2] + ["--ffmpeg", str(Path(tmp) / "no-ffmpeg")])
        assert "--ffmpeg" in {item.flag for item in cli_presets.check_assets(args, {})}


def test_damaged_model_metadata_has_an_actionable_error():
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "m"
        ffmpeg = _fake_install(models)
        argv = [P, "--preset", "fast-24gb", "--models-dir", str(models), "--ffmpeg", str(ffmpeg)]
        args, _ = resolve(argv)
        index = Path(args.transformer) / "model.safetensors.index.json"
        manifest = Path(args.w8a8_weights) / "w8a8_manifest.json"
        raw = json.loads(manifest.read_text())
        for weight_map, blocks in (
            ({}, []),
            ({"w": None}, {"0": None}),
            ({"w": ""}, {"0": {"file": "block_000.safetensors", "bytes": "oops"}}),
        ):
            index.write_text(json.dumps({"weight_map": weight_map}))
            manifest.write_text(json.dumps({**raw, "blocks": blocks}))
            code, out, err = run_main(argv, Path(tmp))
            assert code == 2 and out == ""
            assert f"{index.name} (unreadable)" in err and "hf download" in err
            assert f"{manifest.name} (unreadable)" in err and "convert_int8_w8a8.py" in err
            assert "nothing was generated" in err


def test_a_preset_run_creates_the_output_folder_and_printing_does_not():
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "m"
        ffmpeg = _fake_install(models)
        target = Path(tmp) / "out" / "fox" / "fox-fast.mp4"
        argv = [P, "--preset", "fast-24gb", "--models-dir", str(models), "--ffmpeg", str(ffmpeg), "-o", str(target)]
        code, out, _ = run_main(argv + ["--print-argv"], Path(tmp))
        assert code == 0 and not target.parent.exists()
        args, resolved = resolve(argv)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert g.report_resolved(args, resolved, env={}) is None  # None: go on and generate
        assert target.parent.is_dir() and "created the output folder" in err.getvalue()

        blocked = Path(tmp) / "file"
        blocked.write_text("x")
        args, resolved = resolve(argv[:-1] + [str(blocked / "x.mp4")])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            assert g.report_resolved(args, resolved, env={}) == 2
        assert "cannot create the output folder" in err.getvalue()


def test_pinned_revisions_match_install_guides():
    for guide in ("install.md", "install.zh-TW.md", "install.zh-CN.md"):
        instructions = (ROOT / "docs" / guide).read_text()
        for repo, revision in (cli_presets.CHECKPOINT_REPO, cli_presets.TRANSFORMER_REPO, cli_presets.LORA_REPO):
            assert repo in instructions and revision in instructions, (guide, repo)


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
