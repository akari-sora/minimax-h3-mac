"""Tests for `minimax-h3-generate --preset` and `--print-argv`. Parser and file checks only: nothing loads MLX
weights or generates.

- Without --preset the CLI gives exactly what it gave before presets existed (tests/data/generate_cli_golden.json,
  dumped from the parser at 8338da8 by tests/data/golden_dump.py).
- `--preset fast-24gb` expands to the published fast command, arm F of docs/data/m5-ultra-fox.json, plus the exact
  switches (same mp4 and WAV) and the chip's own from CHIP_FLAGS.
- `--preset clean-24gb` expands to the recipe of docs/quality.md for clips with faces, on the same switches.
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
import re
import shlex
import stat
import statistics
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import cli_presets  # noqa: E402
from minimax_h3_mlx import generate_cli as g  # noqa: E402
from minimax_h3_mlx import license_gate  # noqa: E402

GOLDEN = json.loads((ROOT / "tests" / "data" / "generate_cli_golden.json").read_text())
FOX = json.loads((ROOT / "docs" / "data" / "m5-ultra-fox.json").read_text())
F_FLAGS: list[str] = FOX["arms"]["F"]["flags"]
# the exact switches the preset adds to arm F on every chip, and the ones of the M5 Ultra and the base M6
EXACT = ["--sdpa-serial-heads-min-rows", "8000", "--video-vae-no-block-eval", "--w8a8-fused-residual",
         "--w8a8-fused-swiglu-quant", "--w8a8-fused-adaln-quant", "--audio-fast-activation", "--stream-mux"]
ULTRA = ["--sdpa-serial-heads", "0", "--video-vae-gpu-post", "--video-vae-batch-tiles", "4",
         "--video-vae-one-pass-kernels"]
BASE_M6 = ["--video-vae-one-pass-kernels", "--video-vae-gemm-tile",
           "qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2", "--video-vae-gpu-post"]
PLAIN_CHIP = "Apple M4 Pro"  # a chip without flags of its own
CHIP_ARGV = {PLAIN_CHIP: [], "Apple M6": BASE_M6, "Apple M5 Ultra": ULTRA}
# clean-24gb's own flags, without the exact switches
CLEAN = shlex.split("""
--seed 43 --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8
--text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --w8a8-weights models/H3-W8A8-hadamard
--turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 0.7 --turbo-lora-alpha 128
--profile quality --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6
--draft-resolution 864x480 --draft-upsample dct --audio-extra-context none --resolution 864x480 --duration 5
--low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache --memory-limit-gb 16 --memory-pressure-guard
--dense-dequant-profile off --fc2-split-k 4
--video-vae-dtype bfloat16 --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache
--video-vae-decode-overlap 32 --video-vae-tight-tiles --video-vae-w8a8 fused --video-vae-decoder-only
--video-vae-param-cache cache/vae-params --text-encoder-fast-stream --adaln-disk-cache cache/adaln
--lora-fused-qkv --sdpa-out-concat --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal
--w8a8-prefetch --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16
--require-muxed-mp4 --draft-carry-noise --sound-lora models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
""")
P = "A fox runs through a forest."
PROJECT_VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
NEW_KEYS = {"preset": None, "models_dir": None, "print_argv": False, "print_argv_json": False,
            "hold_tail": None, "save_tail": None, "context_match_tone": False, "picture_match_tone": False,
            "sound_lora": None, "sound_steps": 5,
            # the exact fast-path switches (default off)
            "sdpa_serial_heads_min_rows": 0, "video_vae_no_block_eval": False, "w8a8_fused_residual": False,
            "w8a8_fused_swiglu_quant": False, "w8a8_fused_adaln_quant": False,
            "audio_fast_activation": False, "stream_mux": False, "warm_video_vae": None,
            # the exact video VAE switches (default off)
            "video_vae_gemm_tile": None, "video_vae_gpu_post": False,
            "video_vae_one_pass_kernels": False,
            # the fused DiT kernels for a run without a LoRA (default off)
            "base_fused_kernels": "off",
            # the limit on the loudness gain (default: none)
            "audio_loudness_max_gain_db": None,
            # the buffer cache of the keyframe and reference encodes (default off)
            "video_vae_encode_cache_mb": 0.0,
            # the video encoder as matrix products: not the same bits (default off)
            "video_vae_encode_matmul": False,
            # the draft's noise goes on on the full canvas (default off)
            "draft_carry_noise": False, "sigmas_video": None, "sharpen": None,
            # another prompt for the picture (default: the same)
            "picture_prompt": None}


@pytest.fixture(autouse=True)
def _chip(monkeypatch):
    """The preset's per-chip flags depend on the host; these tests run as on a chip without any unless they say so."""
    monkeypatch.setattr(cli_presets, "host_chip", lambda: PLAIN_CHIP)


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


# Refusals of the golden parser that were lifted on purpose since, each with the change that lifted it.
LIFTED_SINCE_GOLDEN = {
    "draft_with_image": "draft-then-refine takes --image keyframes (encoded on both canvases), and references since",
}


def test_without_preset_errors_match_golden():
    for name, case in GOLDEN["errors"].items():
        if name in LIFTED_SINCE_GOLDEN:
            resolve(case["argv"], case["env"])  # parses now
            continue
        assert parse_error(case["argv"], case["env"]) == case["message"], name
    assert set(LIFTED_SINCE_GOLDEN) <= set(GOLDEN["errors"])
    image = GOLDEN["errors"]["draft_with_image"]["argv"]
    refs = [token if token != "--image" else "--ref-image" for token in image[:-2]]
    resolve(refs, {})
    assert parse_error([token if token != "--image" else "--context-video" for token in image[:-2]]) == \
        "--draft-resolution does not continue a clip (no --context-video)"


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
    assert (resolved.chip, resolved.chip_flags) == (PLAIN_CHIP, [])
    direct = namespace(g.parse_args([P] + F_FLAGS + EXACT, env={}))
    got = namespace(args)
    assert (got.pop("preset"), got.pop("models_dir")) == ("fast-24gb", "models")
    direct.pop("preset"), direct.pop("models_dir")
    assert got == direct
    assert args.seed == 43 and (args.width, args.height) == (864, 480) and args.steps == 3
    assert args.w8a8_fc2_split_k == 2
    assert args.sdpa_serial_heads == 1 and args.sdpa_serial_heads_min_rows == 8000 and args.video_vae_no_block_eval
    assert args.w8a8_fused_residual and args.w8a8_fused_swiglu_quant and args.w8a8_fused_adaln_quant


@pytest.mark.parametrize("chip", [None, "Apple M6 Pro", "Apple M6 Max", "Apple M6 (Virtual)", "Apple M5",
                                  "Apple M5 Max", PLAIN_CHIP, "Apple M5 Ultra (Virtual)"])
def test_other_chips_get_no_flags_of_their_own(monkeypatch, chip):
    """The chip name has to match exactly: an M6 Pro, an M6 Max or a virtual machine was not measured."""

    monkeypatch.setattr(cli_presets, "host_chip", lambda: chip)
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.argv == F_FLAGS + EXACT + [P] and resolved.chip_flags == [] and args.sdpa_serial_heads == 1


def test_m5_ultra_adds_its_own_flags_and_yours_win(monkeypatch):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M5 Ultra")
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.argv == F_FLAGS + EXACT + ULTRA + [P]
    chip_flags = [("--sdpa-serial-heads", "0"), ("--video-vae-gpu-post", None), ("--video-vae-batch-tiles", "4"),
                  ("--video-vae-one-pass-kernels", None)]
    assert (resolved.chip, resolved.chip_flags) == ("Apple M5 Ultra", chip_flags)
    assert args.sdpa_serial_heads == 0 and args.video_vae_batch_tiles == 4
    assert args.video_vae_gpu_post and args.video_vae_one_pass_kernels
    args, resolved = resolve([P, "--preset", "fast-24gb", "--sdpa-serial-heads", "1"])
    assert args.sdpa_serial_heads == 1 and resolved.argv.count("--sdpa-serial-heads") == 1
    assert resolved.replaced == ["--sdpa-serial-heads"] and resolved.chip_flags == chip_flags[1:]
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = run_main([P, "--preset", "fast-24gb", "--print-argv"], Path(tmp))
        assert code == 0 and "Apple M5 Ultra: the preset adds " + " ".join(ULTRA) + " (same output)" in err
        code, out, _ = run_main([P, "--preset", "fast-24gb", "--print-argv-json"], Path(tmp))
        assert code == 0 and json.loads(out)["chip_flags"] == [list(flag) for flag in chip_flags]


def test_the_base_m6_adds_its_own_flags_and_yours_win(monkeypatch):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M6")
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.argv == F_FLAGS + EXACT + BASE_M6 + [P]
    assert (resolved.chip, resolved.chip_flags) == (
        "Apple M6", [(BASE_M6[0], None), (BASE_M6[1], BASE_M6[2]), (BASE_M6[3], None)])
    assert args.video_vae_one_pass_kernels and args.video_vae_gpu_post and args.video_vae_gemm_tile == BASE_M6[2]
    assert args.video_vae_batch_tiles == 1 and args.sdpa_serial_heads == 1  # not the M5 Ultra's
    for yours, dest, value in (
        (["--video-vae-gemm-tile", "off"], "video_vae_gemm_tile", None),
        (["--video-vae-gemm-tile", "128/64/4/2"], "video_vae_gemm_tile", "128/64/4/2"),
        (["--no-video-vae-one-pass-kernels"], "video_vae_one_pass_kernels", False),
        (["--no-video-vae-gpu-post"], "video_vae_gpu_post", False),
    ):
        got, changed = resolve([P, "--preset", "fast-24gb", *yours])
        assert getattr(got, dest) == value
        others = {**namespace(args), dest: value}
        assert namespace(got) == others  # nothing else moves
        assert changed.replaced == [next(f for f in BASE_M6 if f[2:].replace("-", "_") == dest)]
        assert len(changed.chip_flags) == 2
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = run_main([P, "--preset", "fast-24gb", "--print-argv"], Path(tmp))
    assert code == 0 and "Apple M6: the preset adds " + " ".join(BASE_M6) + " (same output)" in err


@pytest.mark.parametrize("yours", [["--video-vae-w8a8", "off"], ["--video-vae-decode-overlap", "64"],
                                   ["--video-vae-decoder", "pruned.safetensors"]])
def test_another_decoder_setting_on_the_m6_keeps_only_the_gpu_conversion(monkeypatch, yours):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M6")
    args, resolved = resolve([P, "--preset", "fast-24gb", *yours])
    assert args.video_vae_gemm_tile is None and not args.video_vae_one_pass_kernels and args.video_vae_gpu_post
    assert resolved.chip_flags == [("--video-vae-gpu-post", None)]


def test_the_m6_flags_are_the_measured_arm():
    """The record behind the row: the flags of its fastest arm, the published files in every arm, and its medians."""

    record = json.loads((ROOT / "docs" / "data" / "m6-video-decoder.json").read_text())
    arms = record["sessions"]["video_decoder"]["arms"]
    assert arms["Cotg"]["flags"] == ["--preset", "fast-24gb", *BASE_M6]
    assert {(arm["mp4_sha256"], arm["wav_sha256"]) for arm in arms.values()} == {
        (FOX["arms"]["F"]["mp4_sha256"], FOX["arms"]["F"]["wav_sha256"])}
    assert min(arms, key=lambda name: arms[name]["median_s"]) == "Cotg"
    assert [f"{arms[name]['median_s']:.2f}" for name in ("C", "Cotg")] == ["84.57", "83.72"]


@pytest.mark.parametrize("flag,other,same", [("--video-vae-w8a8", "off", "fused"), ("--video-vae-w8a8", "all", "fused"),
                                             ("--video-vae-dtype", "float32", "bfloat16"),
                                             ("--video-vae-decode-overlap", "64", "32")])
def test_another_decoder_setting_drops_the_switches_checked_with_the_presets(monkeypatch, flag, other, same):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M5 Ultra")
    args, resolved = resolve([P, "--preset", "fast-24gb", flag, other])
    assert not args.video_vae_one_pass_kernels and args.video_vae_gpu_post and args.video_vae_batch_tiles == 1
    assert resolved.replaced == [flag, "--video-vae-batch-tiles", "--video-vae-one-pass-kernels"]
    args, resolved = resolve([P, "--preset", "fast-24gb", flag, same])  # the preset's own value changes nothing
    assert args.video_vae_one_pass_kernels and args.video_vae_batch_tiles == 4 and resolved.replaced == [flag]


def test_your_own_decoder_file_drops_the_switches_checked_with_the_released_one(monkeypatch):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M5 Ultra")
    args, resolved = resolve([P, "--preset", "fast-24gb", "--video-vae-decoder", "pruned.safetensors"])
    assert args.video_vae_decoder == "pruned.safetensors" and args.video_vae_gpu_post
    assert not args.video_vae_one_pass_kernels and args.video_vae_batch_tiles == 1
    assert resolved.replaced == ["--video-vae-batch-tiles", "--video-vae-one-pass-kernels"]


def test_your_own_decoder_switch_wins_over_the_drop(monkeypatch):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M5 Ultra")
    args, _ = resolve([P, "--preset", "fast-24gb", "--video-vae-decode-overlap", "64", "--video-vae-one-pass-kernels"])
    assert args.video_vae_one_pass_kernels and args.video_vae_batch_tiles == 1
    args, _ = resolve([P, "--preset", "fast-24gb", "--video-vae-w8a8", "off", "--video-vae-batch-tiles", "2"])
    assert args.video_vae_batch_tiles == 2
    message = parse_error([P, "--preset", "fast-24gb", "--video-vae-w8a8", "off", "--video-vae-one-pass-kernels"])
    assert message == "--video-vae-one-pass-kernels applies to --video-vae-w8a8 fused"


@pytest.mark.parametrize("chip", [PLAIN_CHIP, *cli_presets.CHIP_FLAGS])
def test_the_off_forms_give_arm_f_back(monkeypatch, chip):
    """Every switch the preset adds to arm F has an off form, so arm F needs no hand-edited command."""

    monkeypatch.setattr(cli_presets, "host_chip", lambda: chip)
    args, resolved = resolve([P, "--preset", "fast-24gb", *shlex.split(cli_presets.arm_f_off(chip))])
    arm_f = namespace(g.parse_args([P] + F_FLAGS, env={}))
    got = namespace(args)
    for key in ("preset", "models_dir"):
        got.pop(key), arm_f.pop(key)
    assert got == arm_f
    assert resolved.chip_flags == [] and len(resolved.replaced) == 7 + len(cli_presets.CHIP_FLAGS.get(chip, ()))
    for text in ("--sdpa-serial-heads-min-rows 0", "--no- form", cli_presets.chip_off(chip)):
        assert text in cli_presets.PRESET_HELP, text


@pytest.mark.parametrize("lang", ["", ".zh-CN", ".zh-TW", ".ja"])
@pytest.mark.parametrize("chip", list(cli_presets.CHIP_FLAGS))
def test_the_first_video_pages_name_every_chip_flag_and_its_off_form(chip, lang):
    page = " ".join((ROOT / "docs" / f"first-video{lang}.md").read_text().split())
    for flag, value in cli_presets.CHIP_FLAGS[chip]:
        assert (flag if value is None else f"{flag} {value}") in page, flag
    assert cli_presets.chip_off(chip) in page


@pytest.mark.parametrize("flag", ["--video-vae-no-block-eval", "--w8a8-fused-residual", "--w8a8-fused-swiglu-quant",
                                  "--w8a8-fused-adaln-quant", "--audio-fast-activation", "--stream-mux",
                                  "--video-vae-gpu-post", "--video-vae-one-pass-kernels"])
def test_every_new_on_off_switch_has_an_off_form_that_print_argv_shows(flag):
    dest = flag[2:].replace("-", "_")
    needs = {"--w8a8-fused-swiglu-quant": ["--w8a8-fused-residual"],
             "--video-vae-one-pass-kernels": ["--video-vae-w8a8", "fused"]}.get(flag, [])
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
    unmeasured = {
        ("--resolution", "1344x768"): "canvas=1344x768",
        ("--width", "480", "--height", "864"): "canvas=480x864",
        ("--duration", "10"): "frames=243",
        ("--image", "a.png", "--anchor", "first"): "mode=i2v",
    }
    for extra, axis in unmeasured.items():
        assert parse_error(base + list(extra)) == refusal(axis), extra
    cases = {
        ("--ref-audio", "v.wav"): "takes no references or context clip (--ref-audio given)",
        ("--context-video", "c.mp4"): "takes no references or context clip (--context-video given)",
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


# --- --preset clean-24gb -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("chip", list(CHIP_ARGV))
def test_the_fast_preset_is_what_it_was_before_there_were_two(monkeypatch, chip):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: chip)
    assert resolve([P, "--preset", "fast-24gb"])[1].argv == F_FLAGS + EXACT + CHIP_ARGV[chip] + [P]


@pytest.mark.parametrize("chip", list(CHIP_ARGV))
def test_the_clean_preset_expands_to_the_recipe_for_faces(monkeypatch, chip):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: chip)
    args, resolved = resolve([P, "--preset", "clean-24gb"])
    assert resolved.argv == CLEAN + EXACT + CHIP_ARGV[chip] + [P] and resolved.replaced == []
    assert (args.turbo_lora_scale, args.draft_resolution, args.draft_upsample) == (0.7, (864, 480), "dct")
    assert args.draft_carry_noise and args.sound_lora == "models/MiniMax-H3-Turbo-v4-step600-EMA-MLX"
    assert args.sound_steps == 5 and args.audio_extra_steps == 0
    # the switches off again: its own flags alone
    args, resolved = resolve([P, "--preset", "clean-24gb", *shlex.split(cli_presets.arm_f_off(chip))])
    got, own = namespace(args), namespace(g.parse_args([P] + CLEAN, env={}))
    for key in ("preset", "models_dir"):
        got.pop(key), own.pop(key)
    assert got == own and resolved.chip_flags == []


def test_your_flags_win_over_the_clean_preset():
    yours = ["--turbo-lora-scale", "1.0", "--draft-resolution", "576x320", "--no-draft-carry-noise", "--sound-lora", "/x/sound",
             "--seed", "7"]
    args, resolved = resolve([P, "--preset", "clean-24gb", *yours, "--models-dir", "/m"])
    assert (args.turbo_lora_scale, args.draft_resolution, args.draft_carry_noise) == (1.0, (576, 320), False)
    assert (args.sound_lora, args.seed) == ("/x/sound", 7)
    assert resolved.replaced == ["--seed", "--turbo-lora-scale", "--draft-resolution", "--audio-extra-context",
                                 "--draft-carry-noise", "--sound-lora"]
    assert resolved.argv[-len(yours) - 1:] == [P, *yours] and resolved.cell_evidence is None
    assert args.draft_upsample == "dct" and args.turbo_lora == "/m/pdmd_2NFE_lora/lora_model_0.safetensors"
    args, _ = resolve([P, "--preset", "clean-24gb"], {"MINIMAX_H3_TURBO_LORA": "/e/lora.safetensors"})
    assert args.turbo_lora == "/e/lora.safetensors" and args.sound_lora.startswith("models/")


def test_the_extra_audio_step_and_the_sound_lora_take_each_others_place():
    args, resolved = resolve([P, "--preset", "fast-24gb", "--sound-lora", "/x/sound"])
    assert (args.sound_lora, args.audio_extra_steps) == ("/x/sound", 0)
    assert resolved.replaced == ["--audio-extra-steps", "--audio-extra-context"]
    args, resolved = resolve([P, "--preset", "clean-24gb", "--audio-extra-steps", "1"])
    assert (args.sound_lora, args.audio_extra_steps) == (None, 1) and resolved.replaced == ["--sound-lora"]
    assert args.audio_extra_context == "none"  # no video next to the extra step, as in fast-24gb
    for name in ("fast-24gb", "clean-24gb"):
        both = [P, "--preset", name, "--audio-extra-steps", "1", "--sound-lora", "/x/sound"]
        assert parse_error(both) == "--sound-lora cannot be combined with --audio-extra-steps"


def test_the_way_out_for_another_size_keeps_the_first_step_on_the_full_canvas():
    message = parse_error([P, "--preset", "clean-24gb", "--resolution", "480x864"])
    assert "set --resolution and --draft-resolution both to it" in message
    argv = ["480x864" if token == "864x480" else token for token in resolve([P, "--preset", "clean-24gb"])[1].argv]
    args = g.parse_args(argv, env={})
    assert args.draft_resolution == (args.width, args.height) == (480, 864)
    assert "--draft-resolution" not in parse_error([P, "--preset", "fast-24gb", "--resolution", "480x864"])


def test_what_the_clean_preset_refuses():
    base = [P, "--preset", "clean-24gb"]
    for extra, axis in ((["--resolution", "1280x704"], "canvas=1280x704"), (["--duration", "10"], "frames=243"),
                        (KEYFRAMES["i2v"], "mode=i2v")):
        assert parse_error(base + extra) == refusal(axis, "clean-24gb"), extra
    for extra, expected in ((["--drive-audio", "v.wav"], "drop --drive-audio"), (["--block-cache"], "Drop --block-cache"),
                            (["--audio-only", "-o", "x.wav"], "drop --audio-only"),
                            (["--refine-sigma", "0.8"], "--sound-lora cannot be combined with --refine-sigma"),
                            (["--no-low-memory", "--no-stream-blocks"], "--sound-lora needs --turbo-lora"),
                            (["--aspect", "16", "9"], "--preset clean-24gb takes its canvas from --resolution")):
        assert expected in parse_error(base + extra), extra


@pytest.mark.parametrize("name", list(cli_presets.PRESETS))
@pytest.mark.parametrize("extra", [["--ref-audio", "v.wav"], ["--context-video", "c.mp4"]])
def test_the_way_out_for_references_names_every_flag_in_the_way(name, extra):
    message = parse_error([P, "--preset", name, *extra])
    assert f"--preset {name} takes no references or context clip ({extra[0]} given)" in message
    remove = message.split("and remove ")[1].split(", ")
    argv, parser = resolve([P, "--preset", name])[1].argv, g.build_parser()
    assert set(remove) <= set(argv)
    dests = frozenset(action.dest for action in parser._actions if set(action.option_strings) & set(remove))
    g.parse_args(g._drop_options(parser, argv, dests) + extra, env={})  # and then it parses


def test_the_clean_preset_prints_its_command_and_names_a_missing_sound_lora(tmp_path):
    models = tmp_path / "m"
    ffmpeg = _fake_install(models)
    argv = [P, "--preset", "clean-24gb", "--models-dir", str(models), "--ffmpeg", str(ffmpeg)]
    code, out, err = run_main(argv + ["--print-argv"], tmp_path)
    program, *printed = shlex.split(out)
    assert code == 0 and program == "minimax-h3-generate" and "missing" not in err
    again, first = namespace(g.parse_args(printed, env={})), namespace(resolve(argv)[0])
    for key in ("preset", "models_dir"):
        again.pop(key), first.pop(key)
    assert again == first

    sound = models / "MiniMax-H3-Turbo-v4-step600-EMA-MLX"
    fix = ("hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX --revision 9771f9c606a50671bb94ee57191461602f02d1fc "
           f'--exclude "turbo_lora.safetensors" --local-dir {sound}')

    def refused(problem):
        found = cli_presets.check_assets(resolve(argv)[0], {})
        assert [(item.flag, item.path, item.problem, item.fix) for item in found] == \
            [("--sound-lora", str(sound), problem, (fix,))]
        code, out, err = run_main(argv, tmp_path)
        assert code == 2 and out == "" and f"missing --sound-lora {sound}: {problem}\n  {fix}\n" in err
        assert "nothing was generated" in err

    (sound / "shards" / "adapter-block-001.safetensors").unlink()
    refused("shards/adapter-block-001.safetensors")
    sound.rename(tmp_path / "elsewhere")
    refused("folder not found")
    assert cli_presets.check_assets(resolve([*argv[:2], "fast-24gb", *argv[3:]])[0], {}) == []  # it does not need it
    # the path of one adapter file: the download is a folder, so it does not go there
    file = str(tmp_path / "x" / "adapter.safetensors")
    (item,) = cli_presets.check_assets(resolve([*argv, "--sound-lora", file])[0], {})
    assert (item.path, item.problem) == (file, "file not found")
    assert item.fix == (fix.replace(str(sound), "DIR"), "then pass DIR as --sound-lora")


def test_the_disk_estimate_counts_the_sound_lora_only_where_it_is_used(tmp_path):
    def disk(name):
        code, out, _ = run_main([P, "--preset", name, "--print-argv-json"], tmp_path)
        assert code == 0
        return json.loads(out)["disk"]

    fast, clean = disk("fast-24gb"), disk("clean-24gb")
    size = cli_presets.ASSET_BYTES["--sound-lora"]
    for key in ("complete_install_bytes", "to_download_or_build_bytes"):
        assert clean[key] - fast[key] == size > 0, key
    assert fast["complete_install_bytes"] == 155_613_670_662  # as before there were two presets


@pytest.mark.parametrize("lang", ["", ".zh-CN", ".zh-TW"])
def test_the_quality_pages_show_the_recipe_the_clean_preset_runs(lang):
    text = (ROOT / "docs" / f"quality{lang}.md").read_text()
    blocks = [shlex.split(b.replace("\\\n", " ")) for kind, b in re.findall(r"^```(\w*)\n(.*?)^```$", text, flags=re.S | re.M) if not kind]
    recipe = [b for b in blocks if "--sound-lora" in b] + [b for b in blocks if "dct" in b]
    assert len(recipe) == 2
    preset = namespace(resolve([P, "--preset", "clean-24gb"])[0])
    for block in recipe:
        shown = namespace(g.build_parser().parse_args([P, *block]))
        for dest in g._explicit_dests(g.build_parser(), [P, *block]):
            assert shown[dest] == preset[dest], dest


@pytest.mark.parametrize("page", [f"{name}{lang}.md" for name in ("README", "docs/first-video", "docs/install", "docs/quality",
                                                                  "docs/troubleshooting")
                                  for lang in ("", ".zh-TW", ".zh-CN", ".ja") if (ROOT / f"{name}{lang}.md").exists()])
def test_the_pages_that_help_you_choose_name_the_clean_preset(page):
    assert "--preset clean-24gb" in (ROOT / page).read_text()


def test_the_fox_benchmark_page_gives_the_presets_measured_times_and_memory():
    """Whole rows, so that a wrong number, Mac or column fails."""
    text = (ROOT / "docs/fox-benchmark.md").read_text().split("## v0.4.0", 1)[1].split("\n## ", 1)[0]
    lines, flat = text.splitlines(), " ".join(text.split())
    names, rows, dates = ("fast-24gb", "clean-24gb"), [], []
    for mac, short, path in (("Apple M6 Mac mini, 24 GB", "M6", "data/m6-clean-preset.json"),
                             ("Apple M5 Ultra, 256 GB", "M5 Ultra", "data/m5-ultra-clean-preset.json")):
        record = json.loads((ROOT / "docs" / path).read_text())
        assert not nulls(record), path
        arms = [record["arms"][name] for name in names]
        assert all(arm["median_s"] == statistics.median(arm["runs_s"]) for arm in arms), path
        dates.append(f"{short} {record['date']}")
        rows.append(f"| {mac} | " + " | ".join(f"**{arm['median_s']:.2f} s**" for arm in arms) + " |")
        for name, arm, label in zip(names, arms, (f"{short} ([data]({path}))", short)):
            rows.append(f"| {label} | `{name}` | {arm['warmup_s']:.2f} s, {arm['warmup_peak_footprint_bytes'] / 1e9:.2f} GB "
                        f"| {', '.join(f'{s:.2f}' for s in arm['runs_s'])} "
                        f"| {', '.join(f'{b / 1e9:.2f}' for b in arm['peak_footprint_bytes'])} |")
    assert sorted(line for line in lines if re.match(r"\| (Apple )?M\d", line)) == sorted(rows)
    assert "| Machine | `fast-24gb` | `clean-24gb` |" in lines
    assert "| Machine | Preset | Warm-up | Runs (s) | Peak footprint (GB) |" in lines
    assert f"({', '.join(dates)})" in flat
    assert "`fast-24gb` of v0.3.0 and v0.4.0, run in turn" in flat
    old, new = (record["v030_in_turn"]["runs_s"][version] for version in ("v0.3.0", "v0.4.0"))
    assert f"{min(old):.2f} to {max(old):.2f} s and {min(new):.2f} to {max(new):.2f} s" in flat


@pytest.mark.parametrize("lang", ["", ".zh-TW", ".zh-CN", ".ja"])
def test_the_first_video_pages_link_the_times_and_give_the_clean_presets_memory(lang):
    text = (ROOT / "docs" / f"first-video{lang}.md").read_text().split("--preset clean-24gb", 1)[1]
    arms = [json.loads((ROOT / path).read_text())["arms"]["clean-24gb"]
            for path in (*CLEAN_480P_5S.evidence, "docs/data/m5-ultra-clean-preset.json")]
    peak = max(max(arm["warmup_peak_footprint_bytes"], *arm["peak_footprint_bytes"]) for arm in arms)
    assert "(fox-benchmark.md)" in text and f"{peak / 1e9:.1f} GB" in text


# --- cells: only measured combinations expand ----------------------------------------------------------------------

T2V_480P_5S = cli_presets.FastCell("t2v", (864, 480), (124, 124), (448, 256), evidence=("docs/data/m6-fast-path.json",))
CLEAN_480P_5S = cli_presets.FastCell("t2v", (864, 480), (124, 124), (864, 480), evidence=("docs/data/m6-clean-preset.json",))
KEYFRAMES = {"t2v": [], "i2v": ["--image", "a.png", "--anchor", "first"], "l2v": ["--image", "a.png", "--anchor", "last"],
             "fl2v": ["--image", "a.png", "--anchor", "first", "--image", "b.png", "--anchor", "last"]}


def refusal(axis: str, name: str = "fast-24gb") -> str:
    if axis.startswith("mode="):
        return (f"{name} has no 24 GB measurement for {axis}; its 2-step LoRA does not keep the person in a picture. For a clip "
                "from a picture run without --preset, with the flags in docs/quality.md, "
                '"Clips that start from a picture"')
    return (f"{name} has no 24 GB measurement for {axis}; take the command from --preset {name} "
            "--print-argv without your size, length or images, then edit it"
            + ("; for another size set --resolution and --draft-resolution both to it, since a smaller draft can leave dots on faces"
               if name == "clean-24gb" else ""))


def request(mode: str, canvas: tuple[int, int], frames: int) -> list[str]:
    seconds = int(frames / 24)
    assert cli_presets.frames_for(seconds) == frames, frames  # a whole-second length
    return [P, "--preset", "fast-24gb", "--resolution", "{}x{}".format(*canvas), "--duration", str(seconds)] + \
        KEYFRAMES[mode]


def test_the_enabled_cells_are_exactly_the_measured_ones():
    """Turning a cell on is a reviewed change to this list, with its evidence (next test)."""

    assert cli_presets.PRESET_CELLS == {"fast-24gb": (T2V_480P_5S,), "clean-24gb": (CLEAN_480P_5S,)}
    assert (cli_presets.FAST_24GB_CANVAS, cli_presets.FAST_24GB_FRAMES) == ((864, 480), 124)
    assert cli_presets.preset_default("fast-24gb", "--resolution") == "864x480"
    assert cli_presets.preset_default("fast-24gb", "--draft-resolution") == "448x256"
    assert not hasattr(cli_presets, "PLANNED_CELLS")  # unmeasured cells live in the round's notes, not here


def nulls(value, name: str = "") -> list[str]:
    """The names of the values in a record that are still null: ``runs_s[0]``, ``gate.verdict``."""

    if isinstance(value, dict):
        return [hit for key, item in value.items() for hit in nulls(item, f"{name}.{key}" if name else key)]
    if isinstance(value, list):
        return [hit for i, item in enumerate(value) for hit in nulls(item, f"{name}[{i}]")]
    return [name] if value is None else []


def evidence_problems(cell: cli_presets.FastCell, root: Path = ROOT) -> list[str]:
    """What the cell's records fail to show: every value measured (no null), a 24 GB machine, workloads at the cell's canvas and mode covering both
    ends of its frame range and, for any cell but the text-to-video 864x480 5 s one (measured before the gate existed),
    a passed gate against stock 4-step (Turbo-v4) at the cell's canvas and mode."""

    problems, frames, gates = [], set(), []
    if not cell.evidence:
        return ["no evidence"]
    canvas = "{}x{}".format(*cell.canvas)
    for path in cell.evidence:
        record = json.loads((root / path).read_text())
        if missing := nulls(record):
            problems.append(f"{path}: not measured yet (null): {', '.join(missing)}")
        if "24 GB" not in record["machine"]:
            problems.append(f"{path}: not a 24 GB machine")
        for workload in record.get("workloads") or [record["workload"]]:
            if workload["canvas"] == canvas and workload.get("mode", "t2v") == cell.mode:
                frames.add(int(workload["frames"]))
        gates += record.get("gates") or ([record["gate"]] if "gate" in record else [])
    if not {cell.frames[0], cell.frames[1]} <= frames:
        problems.append(f"frames {sorted(frames)} miss {cell.frames}")
    if cell != T2V_480P_5S and not any(
        gate.get("verdict") == "pass" and gate.get("against") == "stock-4step-turbo-v4"
        and gate.get("canvas") == canvas and gate.get("mode") == cell.mode
        for gate in gates
    ):
        problems.append(f"no passed stock-4step gate at {canvas} {cell.mode}")
    return problems


@pytest.mark.parametrize("name", list(cli_presets.PRESET_CELLS))
def test_every_enabled_cell_cites_a_24gb_record_that_covers_it(name):
    """A preset does not ship before this passes: it names every value its record still lacks."""

    assert cli_presets.PRESET_CELLS[name]
    problems = [problem for cell in cli_presets.PRESET_CELLS[name] for problem in evidence_problems(cell)]
    assert not problems, "\n".join(problems)


def test_the_evidence_check_matches_gates_to_the_cells_canvas_and_mode(tmp_path):
    workloads = [{"canvas": "480x864", "mode": "i2v", "frames": n} for n in (56, 243)]
    gate = {"verdict": "pass", "against": "stock-4step-turbo-v4", "canvas": "480x864", "mode": "i2v"}
    cell = cli_presets.FastCell("i2v", (480, 864), (56, 243), (256, 448), evidence=("r.json",))

    def problems(**record):
        (tmp_path / "r.json").write_text(json.dumps({"machine": "Apple M6, 24 GB", "workloads": workloads, **record}))
        return evidence_problems(cell, tmp_path)

    assert problems(gate=gate) == [] and problems(gates=[gate]) == []
    assert problems(gate=gate, runs_s=[1.5, None], notes={"mlx": None}) == ["r.json: not measured yet (null): runs_s[1], notes.mlx"]
    for wrong in ({"canvas": "864x480"}, {"mode": "fl2v"}, {"verdict": "fail"}, {"against": "pdmd-no-draft"}):
        assert problems(gate={**gate, **wrong}) == ["no passed stock-4step gate at 480x864 i2v"], wrong
    assert problems() == ["no passed stock-4step gate at 480x864 i2v"]
    # the exemption is the measured text-to-video cell itself, not the first place in the table
    assert evidence_problems(T2V_480P_5S) == []
    t2v_elsewhere = cli_presets.FastCell("t2v", (480, 864), (56, 243), (256, 448), evidence=("r.json",))
    workloads[:] = [{"canvas": "480x864", "frames": n} for n in (56, 243)]
    (tmp_path / "r.json").write_text(json.dumps({"machine": "Apple M6, 24 GB", "workloads": workloads}))
    assert evidence_problems(t2v_elsewhere, tmp_path) == ["no passed stock-4step gate at 480x864 t2v"]


def test_unmeasured_combinations_are_refused_by_the_first_axis_that_misses():
    """Mode, then canvas, then length: the message names the request's value on the first axis no measured cell
    has, and nothing else (no plans, no ranges)."""

    for argv, axis in (
        (request("i2v", (864, 480), 124), "mode=i2v"),
        (request("fl2v", (1344, 768), 243), "mode=fl2v"),
        (request("l2v", (864, 480), 124), "mode=l2v"),
        ([P, "--preset", "fast-24gb", "--image", "a.png", "--anchor", "last", "--image", "b.png", "--anchor", "first"],
         "mode=last,first"),
        (request("t2v", (1344, 768), 124), "canvas=1344x768"),
        (request("t2v", (768, 1344), 56), "canvas=768x1344"),
        ([P, "--preset", "fast-24gb", "--width", "864"], "canvas=864x?"),
        (request("t2v", (864, 480), 56), "frames=56"),
        (request("t2v", (864, 480), 243), "frames=243"),
        ([P, "--preset", "fast-24gb", "--duration", "11"], f"frames={cli_presets.frames_for(11)}"),
    ):
        message = parse_error(argv)
        assert message == refusal(axis), (argv, message)
        assert "plan" not in message and "wait" not in message


def test_bad_values_get_the_clis_own_error_before_any_cell_check():
    base = [P, "--preset", "fast-24gb"]
    for extra, message in (
        (["--duration", "0"], "--duration must be positive"),
        (["--duration", "-1"], "--duration must be positive"),
        (["--duration", "nan"], "--duration must be positive"),
        (["--duration", "inf"], "--duration is too large"),
        (["--duration", "1e308"], "--duration is too large"),
        (["--aspect", "0", "9"], "--aspect values must be positive"),
        (["--aspect", "9", "16"], "--preset fast-24gb takes its canvas from --resolution; drop --aspect and give "
                                  "--resolution WxH"),
        (["--aspect", "16", "9"], "--preset fast-24gb takes its canvas from --resolution; drop --aspect and give "
                                  "--resolution WxH"),
        (["--anchor", "first"], "--anchor needs --image"),
        (["--image", "a.png"], "--anchor must be given once per --image (1 images, 0 anchors)"),
        (["--image", "a.png", "--anchor", "first", "--anchor", "last"],
         "--anchor must be given once per --image (1 images, 2 anchors)"),
    ):
        assert parse_error(base + extra) == message, extra
    for value, message in (("nan", "--duration must be positive"), ("inf", "--duration is too large"),
                           ("1e308", "--duration is too large")):
        assert parse_error([P, "--checkpoint", "c", "--duration", value]) == message, value


def test_an_anchor_needs_an_image_with_or_without_a_preset(monkeypatch):
    assert cli_presets.mode_for(["first"], False) is None and cli_presets.mode_for([], True) is None
    assert cli_presets.mode_for([], False) == "t2v" and cli_presets.mode_for(["first"], True) == "i2v"
    assert parse_error([P, "--checkpoint", "c", "--anchor", "first"]) == "--anchor needs --image"
    assert parse_error([P, "--checkpoint", "c", "--anchor", "first", "--draft-resolution", "448x256"]) == \
        "--anchor needs --image"
    _enable(monkeypatch, cli_presets.FastCell("i2v", (864, 480), (124, 124), (448, 256), evidence=("x.json",)))
    assert parse_error([P, "--preset", "fast-24gb", "--anchor", "first"]) == "--anchor needs --image"
    assert resolve([P, "--preset", "fast-24gb"] + KEYFRAMES["i2v"])[1].cell.mode == "i2v"


def test_the_refusals_way_out_works(tmp_path):
    """Do what the refusal says: print the preset's command without your size, length or images, then edit it."""

    code, out, _ = run_main([P, "--preset", "fast-24gb", "--print-argv"], tmp_path)
    program, *argv = shlex.split(out)
    assert code == 0 and program == "minimax-h3-generate"
    edits = {"864x480": "480x864", "448x256": "256x448"}
    argv = [edits.get(token, token) for token in argv]
    argv[argv.index("--duration") + 1] = "7"
    args, resolved = resolve(argv + KEYFRAMES["i2v"])
    assert resolved is None and (args.width, args.height, args.duration) == (480, 864, 7)
    assert args.draft_resolution == (256, 448) and args.anchor == ["first"] and args.stream_mux


def test_a_cell_without_evidence_never_runs(monkeypatch):
    _enable(monkeypatch, cli_presets.FastCell("t2v", (480, 864), (124, 124), (256, 448)),
            cli_presets.FastCell("i2v", (864, 480), (124, 124), (448, 256)))
    assert cli_presets.measured_cells("fast-24gb") == (T2V_480P_5S,)
    assert cli_presets.find_cell("fast-24gb", "t2v", (480, 864), 124) is None
    assert parse_error(request("t2v", (480, 864), 124)) == refusal("canvas=480x864")
    assert parse_error(request("i2v", (864, 480), 124)) == refusal("mode=i2v")


def test_cell_evidence_is_reported_only_for_the_measured_command():
    def evidence(argv, env=None):
        return resolve(argv, env)[1].cell_evidence

    base = [P, "--preset", "fast-24gb"]
    record = list(T2V_480P_5S.evidence)
    assert evidence(base) == record
    # the cell's own canvas and length (either spelling), the output, the models folder and the print flags
    for extra in (["--resolution", "864x480", "--duration", "5", "-o", "x.mp4"], ["--width", "864", "--height", "480"],
                  ["--output", "y.mp4", "--models-dir", "/m"], ["--print-argv"], ["--print-argv-json"]):
        assert evidence(base + extra) == record, extra
    # anything else, a preset flag or one the preset does not pass, drops the records
    for extra in (["--seed", "5"], ["--draft-resolution", "320x192"], ["--steps", "4"], ["--w8a8-fc2-split-k", "0"],
                  shlex.split(cli_presets.ARM_F_OFF), ["--checkpoint", "/elsewhere"], ["--draft-steps", "2"],
                  ["--forward-profile-json", "p.json"], ["--vision-encoder", "/v"], ["--audio-true-peak-db", "-1"]):
        assert evidence(base + extra) is None, extra
    assert evidence(base, {"MINIMAX_H3_CHECKPOINT": "/elsewhere"}) is None
    with tempfile.TemporaryDirectory() as tmp:
        code, out, _ = run_main(base + ["--seed", "5", "--print-argv-json"], Path(tmp))
        assert code == 0 and json.loads(out)["cell_evidence"] is None


def _enable(monkeypatch, *cells):
    monkeypatch.setitem(cli_presets.PRESET_CELLS, "fast-24gb", (T2V_480P_5S,) + cells)


def test_a_measured_cell_expands_with_its_own_canvas_draft_and_flags(monkeypatch):
    extra = ("--seed", "5")
    portrait = cli_presets.FastCell("t2v", (480, 864), (56, 243), (256, 448), evidence=("x.json",), flags=(extra,))
    _enable(monkeypatch, portrait)
    args, resolved = resolve(request("t2v", (480, 864), 56) + ["--models-dir", "/m"])
    assert resolved.cell == portrait and (args.width, args.height) == (480, 864) and args.draft_resolution == (256, 448)
    assert args.seed == 5 and resolved.argv.count("--seed") == 2  # a cell flag follows the preset's: it wins
    assert resolved.replaced == ["--resolution", "--duration"]
    assert resolved.argv[resolved.argv.index("--draft-resolution") + 1] == "256x448"
    for frames in (124, 243):
        assert resolve(request("t2v", (480, 864), frames))[1].cell == portrait
    assert parse_error([P, "--preset", "fast-24gb", "--resolution", "480x864", "--duration", "11"]) == \
        refusal(f"frames={cli_presets.frames_for(11)}")
    assert parse_error(request("t2v", (1344, 768), 124)) == refusal("canvas=1344x768")
    # your own draft canvas still wins; the 864x480 cell and its flags are unchanged
    args, resolved = resolve(request("t2v", (480, 864), 124) + ["--draft-resolution", "320x576"])
    assert args.draft_resolution == (320, 576) and "--draft-resolution" in resolved.replaced
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert resolved.cell == T2V_480P_5S and resolved.argv == F_FLAGS + EXACT + [P]
    # a mode with no measured cell is still refused
    assert parse_error(request("i2v", (480, 864), 124)) == refusal("mode=i2v")
    with tempfile.TemporaryDirectory() as tmp:
        code, out, _ = run_main(request("t2v", (480, 864), 124) + ["--print-argv-json"], Path(tmp))
        report = json.loads(out)
        assert code == 0 and report["mode"] == "t2v" and report["cell_evidence"] == ["x.json"]
        assert report["canvas"] == "480x864" and report["frames"] == 124


def test_a_measured_keyframe_cell_expands_with_the_vision_tower(monkeypatch):
    vision = ("--vision-encoder", "{models}/MiniMax-H3/FL2VA/text_encoder")
    portrait = cli_presets.FastCell("i2v", (480, 864), (56, 243), (256, 448), evidence=("x.json",), flags=(vision,))
    _enable(monkeypatch, portrait)
    args, resolved = resolve(request("i2v", (480, 864), 56) + ["--models-dir", "/m"])
    assert resolved.cell == portrait and (args.width, args.height) == (480, 864) and args.draft_resolution == (256, 448)
    assert args.vision_encoder == "/m/MiniMax-H3/FL2VA/text_encoder" and args.image == ["a.png"]
    assert args.anchor == ["first"] and resolved.replaced == ["--resolution", "--duration"]
    # first + last frame, and text to video at that size, stay refused
    assert parse_error(request("fl2v", (480, 864), 124)) == refusal("mode=fl2v")
    assert parse_error(request("t2v", (480, 864), 124)) == refusal("canvas=480x864")
    with tempfile.TemporaryDirectory() as tmp:
        code, out, _ = run_main(request("i2v", (480, 864), 124) + ["--print-argv-json"], Path(tmp))
        report = json.loads(out)
        assert code == 0 and report["mode"] == "i2v" and report["cell_evidence"] == ["x.json"]


def test_a_cell_carries_every_exact_switch_and_your_residual_off_drops_the_dependent_one(monkeypatch):
    """A cell changes the canvas, the draft and its own flags only: the exact switches, the chip's flag and the rule
    that --no-w8a8-fused-residual drops the preset's swiglu quant are the same as for the published command."""

    monkeypatch.setattr(cli_presets, "host_chip", lambda: "Apple M5 Ultra")
    vision = ("--vision-encoder", "{models}/MiniMax-H3/FL2VA/text_encoder")
    cell = cli_presets.FastCell("i2v", (480, 864), (124, 124), (256, 448), evidence=("x.json",), flags=(vision,))
    _enable(monkeypatch, cell)
    args, resolved = resolve(request("i2v", (480, 864), 124))
    expected = [{"864x480": "480x864", "448x256": "256x448"}.get(token, token) for token in F_FLAGS]
    for flag in ("--resolution", "--duration"):  # yours, so the preset's are left out
        at = expected.index(flag)
        del expected[at:at + 2]
    yours = ["--resolution", "480x864", "--duration", "5"] + KEYFRAMES["i2v"]
    vision_argv = ["--vision-encoder", "models/MiniMax-H3/FL2VA/text_encoder"]
    assert resolved.argv == expected + EXACT + vision_argv + ULTRA + [P] + yours
    assert resolved.chip_flags == list(cli_presets.CHIP_FLAGS["Apple M5 Ultra"])
    assert resolved.cell_evidence == ["x.json"]
    assert args.audio_fast_activation and args.stream_mux and args.w8a8_fused_swiglu_quant
    args, resolved = resolve(request("i2v", (480, 864), 124) + ["--no-w8a8-fused-residual"])
    assert resolved.cell == cell and args.draft_resolution == (256, 448) and args.sdpa_serial_heads == 0
    assert not args.w8a8_fused_residual and not args.w8a8_fused_swiglu_quant and args.stream_mux
    assert resolved.replaced == ["--resolution", "--duration", "--w8a8-fused-residual", "--w8a8-fused-swiglu-quant"]
    assert resolved.cell_evidence is None


DECODER_SWITCHES = ["--video-vae-gpu-post", "--video-vae-gemm-tile", "256/64/8/2", "--video-vae-one-pass-kernels"]


def test_on_a_chip_without_flags_the_exact_decoder_switches_are_off_and_can_be_added():
    args, resolved = resolve([P, "--preset", "fast-24gb"])
    assert (args.video_vae_gpu_post, args.video_vae_gemm_tile, args.video_vae_one_pass_kernels) == (False, None, False)
    assert not set(DECODER_SWITCHES) & set(resolved.argv)
    args, resolved = resolve([P, "--preset", "fast-24gb", *DECODER_SWITCHES])
    assert (args.video_vae_gpu_post, args.video_vae_gemm_tile, args.video_vae_one_pass_kernels) == \
        (True, "256/64/8/2", True)
    assert args.audio_fast_activation and args.stream_mux
    assert resolved.argv == F_FLAGS + EXACT + [P] + DECODER_SWITCHES and resolved.replaced == []
    # the checks of both kinds of switch run in one command line
    base = [P, "-c", "ck"]
    assert parse_error(base + ["--video-vae-one-pass-kernels"]) == \
        "--video-vae-one-pass-kernels applies to --video-vae-w8a8 fused"
    assert parse_error(base + ["--video-vae-gemm-tile", "256/64/8/2"]) == \
        "--video-vae-gemm-tile applies to --video-vae-w8a8 fused"
    assert parse_error(base + ["--video-vae-w8a8", "fused", *DECODER_SWITCHES, "--w8a8-fused-swiglu-quant"]) == \
        "--w8a8-fused-swiglu-quant needs --w8a8-fused-residual"


@pytest.mark.parametrize("page", ["first-video.md", "first-video.zh-TW.md", "first-video.zh-CN.md", "first-video.ja.md"])
def test_first_video_lists_the_off_forms_and_the_decoder_switches(page):
    text = " ".join(re.sub(r"```.*?```", " ", (ROOT / "docs" / page).read_text(), flags=re.S).split())
    assert cli_presets.ARM_F_OFF in text
    # each switch by its own name inside inline code, alone or in a list of flags; its --no- form does not count
    code = {word for span in re.findall(r"`([^`]+)`", text) for word in span.split()}
    for flag in ("--video-vae-gpu-post", "--video-vae-batch-tiles", "--video-vae-gemm-tile",
                 "--video-vae-one-pass-kernels"):
        assert flag in code, flag


def test_keyframe_cells_check_the_vision_tower(monkeypatch):
    _enable(monkeypatch, cli_presets.FastCell("i2v", (864, 480), (124, 124), (448, 256), evidence=("x.json",)))
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "m"
        ffmpeg = _fake_install(models)
        argv = [P, "--preset", "fast-24gb", "--models-dir", str(models), "--ffmpeg", str(ffmpeg)]
        assert cli_presets.check_assets(resolve(argv)[0], {}) == []
        args, _ = resolve(argv + KEYFRAMES["i2v"])
        found = {item.flag: item for item in cli_presets.check_assets(args, {})}
        assert set(found) == {"--vision-encoder"} and found["--vision-encoder"].problem == "folder not found"
        assert found["--vision-encoder"].path == str(models / "MiniMax-H3" / "FL2VA" / "text_encoder")
        assert '--include "FL2VA/text_encoder/*"' in found["--vision-encoder"].fix[0]
        text_encoder = models / "MiniMax-H3" / "FL2VA" / "text_encoder"
        _write(text_encoder / "config.json", "{}")
        _write(text_encoder / "model.safetensors.index.json", json.dumps({"weight_map": {"w": "model-1.safetensors"}}))
        _write(text_encoder / "model-1.safetensors")
        assert cli_presets.check_assets(args, {}) == []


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
        assert err.index("scripts/accept_license.py") < err.index("hf download")  # the licence comes first
        rerun = namespace(g.parse_args(argv, env={}))
        first = namespace(g.parse_args([P, "--preset", "fast-24gb", "--seed", "7"], env={}))
        for key in ("preset", "models_dir"):
            rerun.pop(key), first.pop(key)
        assert rerun == first

        code, out, err = run_main([P, "--preset", "fast-24gb", "--print-argv-json"], Path(tmp))
        report = json.loads(out)
        assert code == 0 and err == ""
        assert report["argv"] == F_FLAGS + EXACT + [P] and report["preset"] == "fast-24gb" and report["seed"] == 43
        assert (report["chip"], report["chip_flags"]) == (PLAIN_CHIP, [])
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
    """A complete layout of tiny files for both presets, and an ffmpeg stand-in; returns the ffmpeg path."""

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
    sound = models / "MiniMax-H3-Turbo-v4-step600-EMA-MLX"
    names = [f"shards/adapter-block-{i:03d}.safetensors" for i in range(2)]
    _write(sound / "conversion_manifest.json", "{}")
    _write(sound / "adapter.safetensors.index.json", json.dumps({"weight_map": {f"w{i}": n for i, n in enumerate(names)}}))
    for name in names:
        _write(sound / name)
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


@pytest.mark.parametrize("lang", ["", ".zh-CN", ".zh-TW", ".ja"])
def test_the_first_video_pages_show_the_command_the_preset_runs(lang):
    page = (ROOT / "docs" / f"first-video{lang}.md").read_text()
    block = next(b for b in re.findall(r"```bash\n(.*?)```", page, flags=re.S) if "--checkpoint" in b)
    shown = shlex.split(block.split("python scripts/generate.py", 1)[1].replace("\\\n", " "))
    published = resolve([P, "--preset", "fast-24gb", "--seed", "43", "--output", "out/fox-fast.mp4"])[1].argv
    assert namespace(g.parse_args([P, *shown[1:]], env={})) == namespace(g.parse_args(published, env={}))


# In its own process: main() sets process-wide kernel switches before it loads the first weight.
_GENERATE_WITHOUT_A_RECORD = """
import socket, sys
import mlx.core as mx
mx.set_default_device(mx.cpu)
from minimax_h3_mlx import cli_presets, generate_cli, license_gate, pipeline

def refuse(*args, **kwargs):
    raise AssertionError("a generation asked for the licence or the network")

def load(*args, **kwargs):
    print("LOADING")
    raise SystemExit(0)

for name in ("require", "gate", "fetch_license"):
    setattr(license_gate, name, refuse)
socket.socket.connect = refuse
cli_presets.host_chip = lambda: sys.argv[1]
pipeline.MiniMaxH3Pipeline.from_pretrained = load
raise SystemExit(generate_cli.main(sys.argv[2:]))
"""


@pytest.mark.parametrize("name,chip", [*(("fast-24gb", chip) for chip in CHIP_ARGV), ("clean-24gb", "Apple M6")])
def test_an_existing_install_generates_without_a_record_a_terminal_or_a_network(name, chip, tmp_path):
    """Only downloads and store builders check the licence; generating and printing never ask, fetch or record."""

    record = tmp_path / "config" / "license-accepted.json"
    env = {k: v for k, v in os.environ.items() if k not in license_gate.ACCEPT_ENV_VARS}
    env |= {license_gate.RECORD_ENV_VAR: str(record), "PYTHONPATH": str(ROOT)}
    models = tmp_path / "m"
    ffmpeg = _fake_install(models)
    argv = [P, "--preset", name, "--models-dir", str(models), "--ffmpeg", str(ffmpeg),
            "-o", str(tmp_path / "fox.mp4")]
    # "LOADING": past every check, at the first weight
    for extra, shown in (([], "LOADING"), (["--print-argv"], "--checkpoint"), (["--print-argv-json"], "--checkpoint")):
        done = subprocess.run([sys.executable, "-c", _GENERATE_WITHOUT_A_RECORD, chip, *argv, *extra], env=env,
                              cwd=tmp_path, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and shown in done.stdout, done.stderr
        assert ("LOADING" in done.stdout) == (not extra)
        assert "accept" not in (done.stdout + done.stderr).lower()
    assert not record.parent.exists()


def test_only_the_download_code_knows_the_licence_gate():
    """The test above stops at the first weight; this one covers the loading and everything after it."""

    files = [*(ROOT / "minimax_h3_mlx").rglob("*.py"), *(ROOT / "scripts" / name for name in ("generate.py", "generate_image.py"))]

    def users(module: str, pattern: str) -> set[str]:
        return {path.name for path in files if path.stem != module and re.search(pattern, path.read_text())}

    assert users("license_gate", "license_gate") == {"asset_manager.py"}  # not even the name anywhere else
    assert users("asset_manager", "asset_manager") == {"doctor.py"}
    assert users("doctor", r"import[^\n]*\bdoctor\b|\.doctor import") == set()


def test_pinned_revisions_match_install_guides():
    for guide in ("install.md", "install.zh-TW.md", "install.zh-CN.md", "install.ja.md"):
        instructions = (ROOT / "docs" / guide).read_text()
        for repo, revision in (cli_presets.CHECKPOINT_REPO, cli_presets.TRANSFORMER_REPO, cli_presets.LORA_REPO,
                               cli_presets.SOUND_LORA_REPO):
            assert repo in instructions and revision in instructions, (guide, repo)


def test_every_download_of_the_4_step_adapter_leaves_out_the_copy_nothing_loads():
    """The engine loads the shards; turbo_lora.safetensors holds the same weights again, half of the repository."""

    command = f"hf download {cli_presets.SOUND_LORA_REPO[0]} "
    pages = {page.name: page.read_text().split(command)[1:] for page in (ROOT / "docs").glob("*.md") if command in page.read_text()}
    assert {"install.md", "install.zh-TW.md", "install.zh-CN.md", "install.ja.md"} <= set(pages)
    for page, rest in pages.items():
        for text in rest:
            assert '--exclude "turbo_lora.safetensors"' in text.split("```")[0], page


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
