"""The tone of a continued clip at the join (``--context-match-tone``). No weights: numpy, and the tiny random pipeline.

``python -I tests/test_join_tone.py`` or pytest.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np

from minimax_h3_mlx.join_tone import FADE, GRID_LIMIT, KEEP, LIMIT, SAME_SHOT, SETTLE, SURE, match_tone

MLX_DEFAULT_DEVICE = "cpu"

HEIGHT, WIDTH = 96, 160


def shot(count: int, seed: int = 0, speed: float = 1.0) -> np.ndarray:
    """A picture of soft blobs that a camera passes slowly: float (F, H, W, 3), levels 30 to 210."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH + 200].astype(np.float32)
    scene = np.zeros((HEIGHT, WIDTH + 200, 3), np.float32)
    for _ in range(60):
        cy, cx, r = rng.uniform(0, HEIGHT), rng.uniform(0, WIDTH + 200), rng.uniform(8, 30)
        scene += np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * r * r))[..., None] * rng.uniform(-1, 1, 3)
    scene = 30 + 180 * (scene - scene.min()) / (scene.max() - scene.min())
    return np.stack([scene[:, int(k * speed):int(k * speed) + WIDTH] for k in range(count)])


def bytes_of(frames: np.ndarray) -> np.ndarray:
    return np.clip(frames + 0.5, 0, 255).astype(np.uint8)


def level(frames: np.ndarray) -> np.ndarray:
    return frames.astype(np.float32).mean((1, 2, 3))


def ease(last: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, int]:
    """The whole clip as the pipeline puts it together, and how many frames were changed."""
    eased = match_tone(last, new)
    return np.concatenate([eased, new[len(eased):]]), len(eased)


def continued(clean: np.ndarray, flash: float, step: float) -> np.ndarray:
    """What the model returns: the first frame ``flash`` too bright, stronger on one side, then the tone ``step`` lower."""
    new = clean * (1 + step / 110)
    new[0] = clean[0] + flash * np.linspace(0.6, 1.4, clean.shape[2])[None, :, None]
    new[1] = clean[1] * (1 + step / 220)
    return new


def test_a_flash_and_a_step_become_a_slow_fade():
    clean = shot(1 + 102)
    for flash, step in ((10, -4), (2.5, -5), (-6, 4), (0, -2)):
        last, new = bytes_of(clean[0]), bytes_of(continued(clean[1:], flash, step))
        kept = new.copy()
        out, count = ease(last, new)
        assert count == FADE and out.dtype == np.uint8 and out.shape == new.shape
        assert np.array_equal(new, kept)  # the input is not written to
        assert np.array_equal(out[FADE:], new[FADE:])
        true = level(bytes_of(clean))
        before, after = level(np.concatenate([last[None], new])) - true, level(np.concatenate([last[None], out])) - true
        change = np.abs(np.diff(after))
        assert change[:SETTLE].max() < 0.2 and change.max() < 0.5, (flash, step, change.max())  # the join, the whole fade
        assert np.abs(np.diff(before)).max() > 0.4 * max(abs(flash), abs(step))
        # not only the mean: the first new frame is the clean one again, on both sides
        assert np.abs(out[0].astype(np.float32) - clean[1]).mean() < 1.2, (flash, step)


def test_a_clip_that_already_fits_stays_as_it_is():
    clean = bytes_of(shot(1 + 80))  # a slow pan; real clips cut in two changed by 0.2 to 0.8 levels on average, 7 at most
    out, _ = ease(clean[0], clean[1:])
    assert np.abs(out.astype(int) - clean[1:]).mean() < 0.5
    assert (np.abs(out.astype(int) - clean[1:]) > 7).mean() < 0.0005


def test_a_cut_is_left_alone_and_a_later_cut_ends_the_fade():
    a, b = shot(1 + 80), shot(80, seed=5)
    last = bytes_of(a[0])
    new = bytes_of(b * 0.9)
    out, count = ease(last, new)
    assert count == 0
    for cut in (1, SETTLE):  # the tone has not settled: nothing to measure it on
        new = bytes_of(np.concatenate([a[1:1 + cut] * 0.96, b[: 80 - cut]]))
        out, count = ease(last, new)
        assert count == 0, cut
    new = bytes_of(np.concatenate([a[1:13] * 0.96, b[:68]]))
    out, count = ease(last, new)
    assert count == 12 and np.array_equal(out[12:], new[12:])
    assert abs(level(out[:1])[0] - level(last[None])[0]) < 1 < abs(level(new[:1])[0] - level(last[None])[0])


def test_a_picture_of_like_composition_is_changed_only_a_little():
    a, b = shot(1), shot(60, seed=5)
    part = b * 0.8 + a[0] * 0.2  # may be a fast pan, may be another picture: the frames cannot tell
    c = np.corrcoef(a[0][::8, ::8].mean(-1).ravel(), part[0][::8, ::8].mean(-1).ravel())[0, 1]
    assert SAME_SHOT < c < SURE, c
    new = bytes_of(part * 0.8 + 45)
    out, count = ease(bytes_of(a[0]), new)
    assert count == FADE
    assert np.abs(out[0].astype(int) - new[0]).max() <= LIMIT[1] + GRID_LIMIT[1] + 1


def test_the_frames_the_next_clip_starts_from_are_never_touched():
    clean = shot(1 + 60)
    for count in (KEEP + SETTLE, KEEP + SETTLE + 1, 34, 51, 60):
        new = bytes_of(clean[1:1 + count] * 0.95)
        out, changed = ease(bytes_of(clean[0]), new)
        assert changed == (min(FADE, count - KEEP) if count > KEEP + SETTLE else 0)
        assert np.array_equal(out[-KEEP:], new[-KEEP:])
        assert len(out) == count


def test_a_fast_pan_does_not_end_the_fade():
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    for at in (3, 12):  # still, then the camera whips to the side once
        clean = np.stack([120 + 70 * np.sin((x + (26 if k >= at else 0)) / 25)[..., None] * np.ones(3) for k in range(80)])
        a, b = clean[at - 1][::8, ::8, 0].ravel(), clean[at][::8, ::8, 0].ravel()
        assert SAME_SHOT < np.corrcoef(a, b)[0, 1] < 0.5  # as in the fastest pans of real clips
        out, count = ease(bytes_of(clean[0]), bytes_of(clean[1:] - 6))
        assert count == FADE
        change = np.abs(np.diff(level(out) - level(bytes_of(clean[1:]))))
        assert change.max() < 1.5, change.max()  # 6 without the change; one shift for every pixel moves by whole levels


def test_a_real_change_of_light_stays():
    clean = shot(1 + 60)
    for first in (0, 2):  # the light goes out at the join, or two frames later
        new = clean[1:].copy()
        new[first:] *= 0.4
        new = bytes_of(new)
        out, count = ease(bytes_of(clean[0]), new)
        assert count == FADE
        change = np.abs(out.astype(int) - new)
        assert change[0].max() <= LIMIT[0] + GRID_LIMIT[0] + 1
        assert change[1:SETTLE].max() <= LIMIT[1] + GRID_LIMIT[1] + 1 and change[SETTLE:].max() <= LIMIT[1] + 1
        assert level(out)[first + 1] < 0.6 * level(bytes_of(clean[:1]))[0]  # the room is dark at once


def test_a_scene_after_a_black_ending_is_a_cut():
    black, scene = np.zeros((HEIGHT, WIDTH, 3), np.uint8), bytes_of(shot(60))
    assert ease(black, scene)[1] == 0 and ease(scene[0], np.zeros_like(scene))[1] == 0
    assert ease(black, np.full_like(scene, 6))[1] == FADE  # black that comes back a little too bright is the same picture


def test_plain_pictures_and_odd_sizes_do_not_fail():
    for size in ((64, 32), (33, 47), (720, 1280)):
        last, new = np.full((*size, 3), 200, np.uint8), np.full((40, *size, 3), 190, np.uint8)
        out, count = ease(last, new)
        assert count == 18 and abs(int(out[0].mean()) - 200) <= 1 and out[-1].mean() == 190
    black = np.zeros((40, 64, 32, 3), np.uint8)
    assert np.array_equal(ease(black[0], black)[0], black)


def test_the_pipeline_eases_the_continuation_only_when_asked():
    import mlx.core as mx
    from test_clip_tail import CLIP, PATCH, pipeline

    from minimax_h3_mlx.packing import patchify_video_latents

    pinned = bytes_of(shot(22)[:, :64, :96])
    drawn = bytes_of(continued(shot(22 + 34)[22:, :64, :96], 8, -5))

    def run(**context):
        pipe, _ = pipeline()
        pipe._decode_video = lambda rows, *size: np.concatenate([pinned, drawn])
        latents = mx.zeros((1, pipe._video_config.latent_channels, 7, 4, 6))  # the tiny pipeline has no video encoder
        pipe._encode_visual = lambda frames: (patchify_video_latents(latents, PATCH), (7, 4, 6))
        return pipe("p", duration_seconds=2, seed=3, motion_context={"frames": pinned, "waveform": None, **context}, **CLIP)

    plain, eased = run(), run(match_tone=True)
    assert np.array_equal(plain.video, drawn) and eased.video.shape == drawn.shape
    assert np.array_equal(eased.video, ease(pinned[-1], drawn)[0]) and not np.array_equal(eased.video, drawn)
    assert np.array_equal(plain.audio, eased.audio)


def test_the_command_line_wants_a_clip_to_match():
    import contextlib
    import io

    from minimax_h3_mlx.generate_cli import parse_args

    base = ["prompt", "--checkpoint", "unused"]
    assert parse_args(base + ["--context-video", "a.mp4"], env={}).context_match_tone is False
    assert parse_args(base + ["--context-video", "a.mp4", "--context-match-tone"], env={}).context_match_tone is True
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            parse_args(base + ["--context-match-tone"], env={})
        except SystemExit:
            pass
        else:
            raise AssertionError("accepted without --context-video")
    assert "--context-match-tone needs --context-video" in err.getvalue()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
