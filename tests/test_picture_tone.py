"""The colours of a clip that starts from a picture (``--picture-match-tone``). No weights: numpy, and tiny random models.

``python -I tests/test_picture_tone.py`` or pytest.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
from test_join_tone import bytes_of, shot

from minimax_h3_mlx.picture_tone import LIMIT, tone_change

MLX_DEFAULT_DEVICE = "cpu"

LOOK = np.array([[0.01, 0.01, 0.0, 0.015], [0.0, 0.0, 0.01, -0.02], [-0.01, 0.0, 0.02, -0.03]])  # a few levels


def toned(frames: np.ndarray, change: np.ndarray) -> np.ndarray:
    c = frames.astype(np.float64) / 255
    return bytes_of(255 * np.clip(c + c @ change[:, :3].T + change[:, 3], 0, 1))


def far(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float64) - b).mean())


def test_one_change_brings_every_frame_back():
    clean = bytes_of(shot(30))
    clip = toned(clean, LOOK)
    change = tone_change(clip[0], clean[0])
    assert change.shape == (3, 4) and change.dtype == np.float32
    for k in (0, 15, 29):
        assert far(clip[k], clean[k]) > 3 and far(toned(clip[k], change), clean[k]) < 1, k


def test_what_moved_or_appeared_is_not_tone():
    clean = bytes_of(shot(1))[0]
    clip = toned(clean, LOOK)
    clip[48:64, 120:136] = 250  # a lamp that is not in the picture
    change = tone_change(clip, clean)
    rest = np.ones(clean.shape[:2], bool)
    rest[48:64, 120:136] = False
    assert far(toned(clip, change)[rest], clean[rest]) < 1.2


def test_grain_and_sharpness_say_nothing():
    clean = bytes_of(shot(1))[0]
    grain = np.random.default_rng(1).normal(0, 12, (*clean.shape[:2], 1))
    change = tone_change(bytes_of(clean + grain), clean)
    assert change is None or np.abs(change @ np.ones(4)).max() < 0.006


def test_another_picture_changes_nothing():
    a, b = bytes_of(shot(1, seed=1))[0], bytes_of(shot(1, seed=2))[0]
    assert tone_change(a, b) is None
    assert tone_change(np.zeros_like(a), a) is None and tone_change(a, np.zeros_like(a)) is None


def test_the_change_is_a_small_one():
    clean = bytes_of(40 + 0.6 * shot(1))[0]
    change = tone_change(bytes_of(clean.astype(np.float64) - 28), clean)
    corners = np.array([[r, g, b, 1] for r in (0, 1) for g in (0, 1) for b in (0, 1)])
    assert 0.5 * LIMIT < np.abs(corners @ change.T).max() <= LIMIT + 1e-6


def test_sizes_must_agree():
    try:
        tone_change(np.zeros((64, 64, 3), np.uint8), np.zeros((64, 96, 3), np.uint8))
    except ValueError:
        return
    raise AssertionError("two sizes compared")


def test_the_same_change_on_every_route_out_of_the_decoder():
    import mlx.core as mx
    from test_stream_mux import _pipeline_with_tiny_vae

    from minimax_h3_mlx import picture_tone

    class Sink:
        def __init__(self):
            self.chunks = []

        def push(self, chunk):
            self.chunks.append(chunk)

        def wait_video(self):
            return np.concatenate(self.chunks)

    pipe, size = _pipeline_with_tiny_vae(), (11, 7, 9)
    rows = mx.random.normal((1, 11 * 7 * 9, 4), key=mx.random.key(7))
    plain, seen, original = pipe._decode_video(rows, *size), [], picture_tone.tone_change
    picture = np.full(plain.shape[1:], 128, np.uint8)

    def change(frame, given):
        seen.append(np.array_equal(frame, plain[0]) and given is picture)
        return LOOK.astype(np.float32)

    picture_tone.tone_change = change
    try:
        for decode in (lambda: pipe._decode_video(rows, *size), lambda: pipe._decode_video_streamed(rows, *size, Sink())):
            pipe._tone_picture, pipe._tone = picture, None
            out = decode()
            assert out.dtype == np.uint8 and np.abs(out.astype(int) - toned(plain, LOOK)).max() <= 1  # one rounding less
            assert pipe._tone_picture is None and pipe._tone is not None
    finally:
        picture_tone.tone_change = original
    assert seen == [True, True]
    pipe._tone = None
    assert np.array_equal(pipe._decode_video(rows, *size), plain)


def test_a_tail_carries_the_change_to_the_next_clip():
    import tempfile

    from test_clip_tail import CLIP, pipeline

    from minimax_h3_mlx.clip_tail import load_tail, save_tail

    pipe, _ = pipeline()
    first = pipe("p", duration_seconds=2, seed=3, save_tail=True, **CLIP)
    assert first.tail.tone is None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.safetensors"
        save_tail(path, first.tail)
        assert load_tail(path).tone is None
        first.tail.tone = LOOK.astype(np.float32)
        save_tail(path, first.tail)
        tail = load_tail(path)
        assert np.array_equal(tail.tone, first.tail.tone)
        first.tail.tone = np.full((3, 4), np.nan, np.float32)
        save_tail(path, first.tail)
        try:
            load_tail(path)
        except ValueError:
            pass
        else:
            raise AssertionError("a damaged change was read")
    pipe, _ = pipeline()
    second = pipe("p", duration_seconds=2, seed=4, hold_tail=tail, save_tail=True, drop_adaln=False, **CLIP)
    assert np.array_equal(pipe._tone, tail.tone) and np.array_equal(second.tail.tone, tail.tone)
    third = pipe("p", duration_seconds=2, seed=3, save_tail=True, **CLIP)  # the same worker, a new clip
    assert pipe._tone is None and third.tail.tone is None


def test_the_command_line_wants_a_first_picture():
    import contextlib
    import io

    from minimax_h3_mlx.generate_cli import parse_args

    base = ["prompt", "--checkpoint", "unused"]
    first = ["--image", "a.png", "--anchor", "first"]
    assert parse_args(base + first, env={}).picture_match_tone is False
    assert parse_args(base + first + ["--picture-match-tone"], env={}).picture_match_tone is True
    for given in ([], ["--image", "a.png", "--anchor", "last"]):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                parse_args(base + given + ["--picture-match-tone"], env={})
            except SystemExit:
                pass
            else:
                raise AssertionError(f"accepted with {given}")
        assert "--picture-match-tone needs --image" in err.getvalue()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
