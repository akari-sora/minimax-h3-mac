"""Dump vars(parse_args(argv, env)) for a matrix of argvs (and error exits) from the CLI in <repo>. -> JSON on stdout."""
import contextlib
import io
import json
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from minimax_h3_mlx import generate_cli as g  # noqa: E402

fox = json.loads((repo / "docs/data/m5-ultra-fox.json").read_text())
P = "A fox runs through a forest."
CK = ["--checkpoint", "models/MiniMax-H3/FL2VA"]
cases = {
    "minimal": ([P] + CK, {}),
    "env_paths": ([P], {"MINIMAX_H3_CHECKPOINT": "/e/ck", "MINIMAX_H3_TRANSFORMER": "/e/tr", "MINIMAX_H3_TEXT_ENCODER": "/e/te", "MINIMAX_H3_TURBO_LORA": "/e/lora"}),
    "env_and_flag": ([P, "--checkpoint", "/f/ck", "--turbo-lora", "/f/lora"], {"MINIMAX_H3_CHECKPOINT": "/e/ck", "MINIMAX_H3_TURBO_LORA": "/e/lora"}),
    "fox_stock_S": ([P, "--output", "out/s.mp4"] + fox["arms"]["S"]["flags"], {}),
    "fox_fast_F": ([P, "--output", "out/f.mp4"] + fox["arms"]["F"]["flags"], {}),
    "fox_fast_F_profiled": ([P, "--output", "out/f.mp4", "--forward-profile-json", "p.json"] + fox["arms"]["F"]["flags"], {}),
    "profile_speed": ([P] + CK + ["--profile", "speed"], {}),
    "profile_quality_steps": ([P] + CK + ["--profile", "quality", "--steps", "9"], {}),
    "legacy_wh": ([P] + CK + ["--width", "480", "--height", "864", "-d", "10", "-s", "3", "--seed", "7", "-o", "x.mp4"], {}),
    "no_flags_overrides": ([P] + CK + ["--no-low-memory", "--no-stream-blocks", "--block-cache"], {}),
    "keyframes": ([P] + CK + ["--image", "a.png", "--anchor", "first", "--image", "b.png", "--anchor", "last"], {}),
    "refs": ([P] + CK + ["--ref-image", "a.png", "--ref-audio", "v.wav", "--ref-video", "c.mp4"], {}),
    "audio_only": ([P] + CK + ["--audio-only", "--output", "line.wav", "--ref-audio", "v.wav"], {}),
    "drive": ([P] + CK + ["--drive-audio", "v.wav", "--output", "d.mp4"], {}),
    "abbrev": ([P] + CK + ["--res", "864x480", "--draft-res=448x256", "--no-block-c"], {}),
    "abbrev_profile_p": ([P] + CK + ["--p", "quality"], {}),
    "abbrev_profile_pr": ([P] + CK + ["--pr=speed"], {}),
    "double_dash": (CK + ["--seed", "5", "--", "-a fox, seen from below"], {}),
    "short_glued": ([P, "-cmodels/MiniMax-H3/FL2VA", "-s3", "-d5", "-ox.mp4"], {}),
}
errors: dict[str, tuple[list[str], dict[str, str]]] = {
    "missing_checkpoint": ([P], {}),
    "bad_resolution": ([P] + CK + ["--resolution", "865x480"], {}),
    "res_and_width": ([P] + CK + ["--resolution", "864x480", "--width", "480"], {}),
    "draft_with_image": ([P] + CK + ["--draft-resolution", "448x256", "--image", "a.png", "--anchor", "first"], {}),
    "draft_with_block_cache": ([P] + CK + ["--draft-resolution", "448x256", "--block-cache"], {}),
    "audio_extra_no_draft": ([P] + CK + ["--audio-extra-steps", "1"], {}),
    "audio_only_mp4": ([P] + CK + ["--audio-only"], {}),
    "steps_1": ([P] + CK + ["--steps", "1"], {}),
}

def jsonable(v):
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v

out: dict = {"about": "vars(parse_args(argv, env)), parse-error messages and the option table of "
       "minimax_h3_mlx/generate_cli.py at 8338da8, before --preset existed; tests/test_generate_cli_preset.py "
       "checks the CLI without --preset still gives exactly these."
       " Regenerate: python tests/data/golden_dump.py <checkout of 8338da8> > tests/data/generate_cli_golden.json.", "cases": {}, "errors": {}, "options": {opt: a.dest for a in g.build_parser()._actions for opt in a.option_strings},
       # what each option sets when given: an on/off flag's value, or "value" for an option that takes one
       "option_values": {opt: (a.const if a.nargs == 0 else "value") for a in g.build_parser()._actions for opt in a.option_strings}}
for name, (argv, env) in cases.items():
    ns = g.parse_args(argv, env=env)
    out["cases"][name] = {"argv": argv, "env": env, "ns": {k: jsonable(v) for k, v in sorted(vars(ns).items())}}
for name, (argv, env) in errors.items():
    buf = io.StringIO()
    code = None
    with contextlib.redirect_stderr(buf):
        try:
            g.parse_args(argv, env=env)
        except SystemExit as e:
            code = e.code
    msg = buf.getvalue().strip().splitlines()[-1] if buf.getvalue().strip() else ""
    msg = msg.split("error: ", 1)[-1]
    out["errors"][name] = {"argv": argv, "env": env, "exit": code, "message": msg}
print(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
