"""The picture's noise levels one by one (``--sigmas-video``). No weights: the tiny DiT of test_draft_refine."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_draft_refine import AUDIO_T, DRAFT, DRAFT_ROWS, FULL_ROWS, TURBO, build, forwards

from minimax_h3_mlx import cli_presets, generate_cli
from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler, explicit_sigmas

MLX_DEFAULT_DEVICE = "cpu"

LEVELS = [1.0, 0.973, 0.75]
LEVELS_T = [0.0, 0.027, 0.25]
SOUND_T = [0.0, 0.142857, 0.4]  # the sound's own shift-3 grid of three forwards: sigmas 1, 0.857, 0.6
THREE = {**TURBO, "num_inference_steps": 4}


def test_the_picture_takes_the_levels_and_the_sound_keeps_its_grid():
    pipe, spy = build()
    pipe("p", **THREE, sigmas_video=LEVELS)
    assert forwards(spy) == [(FULL_ROWS, [t], [a]) for t, a in zip(LEVELS_T, SOUND_T)]


def test_with_a_small_first_canvas():
    pipe, spy = build()
    pipe("p", **THREE, **DRAFT, draft_steps=1, sigmas_video=LEVELS)
    assert forwards(spy) == [(rows, [t], [a]) for rows, t, a in zip([DRAFT_ROWS, FULL_ROWS, FULL_ROWS], LEVELS_T, SOUND_T)]


@pytest.mark.parametrize("canvas", [{}, {**DRAFT, "draft_steps": 1}], ids=["one canvas", "small first canvas"])
def test_the_grids_own_levels_give_the_grids_own_clip(canvas):
    pipe, spy = build()
    grid = pipe("p", **TURBO, **canvas)
    sched = MiniMaxH3Scheduler(shift=pipe.config.sigma_shift_video)
    sched.set_timesteps(TURBO["num_inference_steps"])
    again, spy2 = build()
    given = again("p", **TURBO, **canvas, sigmas_video=sched.sigmas.tolist()[:-1])
    assert forwards(spy) == forwards(spy2) and [c[2] for c in forwards(spy2)] == [[a] for a in AUDIO_T]
    assert np.array_equal(grid.video, given.video) and np.array_equal(grid.audio, given.audio)


@pytest.mark.parametrize("levels", [[], [0.9, 0.5], [1.0, 1.0], [1.0, 0.5, 0.6], [1.0, 0.5, 0.0], [1.0, float("nan")]])
def test_levels_that_are_no_schedule(levels):
    with pytest.raises(ValueError, match="start at 1, fall and stay above 0"):
        explicit_sigmas(levels, len(levels) + 1)


def test_as_many_levels_as_forwards_and_no_refine_sigma():
    pipe, spy = build()
    with pytest.raises(ValueError, match="3 forwards, 4 sigma points; got 5"):
        pipe("p", **TURBO, sigmas_video=LEVELS)
    with pytest.raises(ValueError, match="no refine_sigma"):
        pipe("p", **THREE, **DRAFT, refine_sigma=0.5, sigmas_video=LEVELS)
    assert not spy.calls


def parse(*argv):
    return generate_cli.parse_args(["a fox", "-c", "models/x", *argv])


def test_the_command_line(capsys):
    args = parse("--sigmas-video", "1,0.973,0.75")
    assert (args.sigmas_video, args.steps) == (LEVELS, 4)
    assert parse("--sigmas-video", "1, .973, .75", "--steps", "4").sigmas_video == LEVELS
    assert parse("--steps", "5").sigmas_video is None
    for argv, said in ((["--steps", "5"], "--steps must be 4, or left out"),
                       (["--sigma-shift-video", "6"], "no --sigma-shift-video and no --refine-sigma"),
                       (["--draft-resolution", "576x320", "--refine-sigma", "0.5"], "no --sigma-shift-video and no --refine-sigma")):
        with pytest.raises(SystemExit):
            parse("--sigmas-video", "1,0.973,0.75", *argv)
        assert said in capsys.readouterr().err
    for text in ("", "1;0.5", "0.9,0.5", "1,0.5,0", "1,nan", "1,0.5,0.6"):
        with pytest.raises(SystemExit):
            parse("--sigmas-video", text)
        assert "argument --sigmas-video:" in capsys.readouterr().err


def test_it_takes_the_place_of_a_presets_steps_and_shift(monkeypatch):
    monkeypatch.setattr(cli_presets, "host_chip", lambda: None)
    argv = generate_cli.resolve_args(["a fox", "--preset", "fast-24gb", "--sigmas-video", "1,0.973,0.75"])[1].argv
    assert "--sigma-shift-video" not in argv and "--steps" not in argv and "--sigma-shift-audio" in argv


# main() with a stand-in for the pipeline and for what writes the files: one line of JSON for what each of them was given
_MAIN = """
import json, sys
from types import SimpleNamespace
import numpy as np
from minimax_h3_mlx import clip_tail, generate_cli, media, media_input, pipeline, stream_mux

way, given = sys.argv[1], {}

class Pipe:
    _audio_config = SimpleNamespace(sampling_rate=32000)
    def __call__(self, prompt, video_sink=None, **kwargs):
        given["sigmas_video"], given["steps"] = kwargs.get("sigmas_video"), kwargs["num_inference_steps"]
        if kwargs.get("picture_prompt"):
            given["picture_prompt"] = kwargs["picture_prompt"]
        tail = clip_tail.ClipTail(np.zeros((1, 4, 7, 2, 2), np.float32), np.zeros((2, 4, 37), np.float32), 22 / 24)
        return SimpleNamespace(video=np.zeros((5, 8, 8, 3), np.uint8), audio=np.zeros((2, 6667), np.float32), fps=24,
                               tail=tail if kwargs.get("save_tail") else None, sample_rate=32000, seconds_per_step=0.0, total_seconds=0.0, block_cache_stats=None)

class Sink:
    started = True
    def __init__(self, output, ffmpeg, fps, sharpen=None):
        given["stream"] = sharpen
    def finish(self):
        if way == "broken":
            raise RuntimeError("stand-in failure")

pipeline.MiniMaxH3Pipeline.from_pretrained = lambda *args, **kwargs: Pipe()
stream_mux.StreamMux = Sink
media.resolve_ffmpeg = lambda path=None: "ffmpeg"
media.save_mp4 = lambda *args, sharpen=None, **kwargs: given.update(whole=sharpen)
media_input.decode_audio = lambda *args: np.zeros((2, 6667), np.float32)
media_input.recording_for_clip = lambda *args: (np.zeros((2, 6667), np.float32), 32000)
code = generate_cli.main(["A fox.", "-c", "none", "-o", "clip.mp4", *sys.argv[2:]])
print("GIVEN " + json.dumps(given))
raise SystemExit(code)
"""


@pytest.mark.parametrize("way, flags, written", [
    ("whole", [], {"whole": 0.15}),
    ("stream", ["--stream-mux"], {"stream": 0.15}),
    ("broken", ["--stream-mux"], {"stream": 0.15, "whole": 0.15}),
    ("recording", ["--drive-audio", "voice.wav"], {"whole": 0.15}),
])
def test_main_hands_both_options_over(tmp_path, way, flags, written):
    (tmp_path / "voice.wav").touch()
    given = given_by_main(tmp_path, way, "--sigmas-video", "1,0.973,0.75", "--sharpen", "0.15", *flags)
    assert given == {"sigmas_video": LEVELS, "steps": 4, **written}


def test_main_hands_the_pictures_prompt_over(tmp_path):
    (tmp_path / "sound").mkdir()
    for name in ("conversion_manifest.json", "adapter.safetensors.index.json"):
        (tmp_path / "sound" / name).write_text('{"weight_map": {}}')
    given = given_by_main(tmp_path, "whole", "--low-memory", "--turbo-lora", "sound", "--sound-lora", "sound", "--picture-prompt", "A fox, quietly.")
    assert given["picture_prompt"] == "A fox, quietly."


def given_by_main(folder, way, *flags):
    done = subprocess.run([sys.executable, "-c", _MAIN, way, *flags], cwd=folder, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert done.returncode == 0, done.stderr
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("GIVEN "))[6:])


def test_a_clip_that_goes_on_from_a_saved_end_is_sharpened_like_the_clip_before(tmp_path):
    first, second = ["--save-tail", "a.safetensors"], ["--hold-tail", "a.safetensors", "--save-tail", "b.safetensors"]
    assert given_by_main(tmp_path, "whole", "--sharpen", "0.15", *first)["whole"] == 0.15
    assert given_by_main(tmp_path, "whole", *second)["whole"] == 0.15
    assert given_by_main(tmp_path, "whole", "--hold-tail", "b.safetensors")["whole"] == 0.15  # and the one after it
    assert given_by_main(tmp_path, "whole", *second, "--sharpen", "0.3")["whole"] == 0.3
    assert given_by_main(tmp_path, "whole", "--hold-tail", "a.safetensors", "--sharpen", "0")["whole"] == 0
    assert given_by_main(tmp_path, "whole", *first)["whole"] == 0
    assert given_by_main(tmp_path, "whole", *second)["whole"] == 0
