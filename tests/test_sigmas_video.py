"""The picture's noise levels one by one (``--sigmas-video``). No weights: the tiny DiT of test_draft_refine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_draft_refine import AUDIO_T, DRAFT, DRAFT_ROWS, FULL_ROWS, TURBO, build, forwards

from minimax_h3_mlx import generate_cli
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
        assert "--sigmas-video" in capsys.readouterr().err
