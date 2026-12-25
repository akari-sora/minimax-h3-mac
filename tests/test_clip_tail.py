"""Continuing a clip from its own latent (``--save-tail`` / ``--hold-tail``), on the tiny random-weight pipeline.

No weights are needed: see test_draft_refine. ``python -I tests/test_clip_tail.py`` or pytest.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import mlx.core as mx
import numpy as np
from test_draft_refine import FakeText, build

from minimax_h3_mlx.clip_tail import ClipTail, carry_gain, continue_media, held_rows, load_tail, save_tail, take_tail
from minimax_h3_mlx.packing import (
    KEYFRAME_NOISE_AUG,
    audio_latent_num_frames,
    pack_audio_latents,
    patchify_video_latents,
    unpack_audio_tokens,
    video_latent_num_frames,
)
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

MLX_DEFAULT_DEVICE = "cpu"

RATE, HOP = 32000, 800
CLIP = dict(num_inference_steps=5, height=64, width=96, verbose=False)
PATCH = (1, 2, 2)


def raises(what, call, *args, **kw):
    try:
        call(*args, **kw)
    except ValueError as e:
        assert what in str(e), e
    else:
        raise AssertionError(f"no ValueError with {what!r}")


def pipeline():
    """The tiny pipeline; a pixel frame is its latent frame, a sound sample its latent step (channel 0)."""
    pipe, spy = build()
    spans = (1, 4, 4, 4, 4)

    def decode_video(rows, frames, height, width):
        latents = np.array(rows.astype(mx.float32)).reshape(frames, height // 2, width // 2, -1)
        return np.repeat(latents, [spans[i % 5] for i in range(frames)], axis=0)

    pipe._decode_video = decode_video
    pipe._decode_audio = lambda rows, n: np.repeat(np.array(unpack_audio_tokens(rows, n))[:, 0], HOP, axis=1)
    return pipe, spy


def test_audio_rows_pack_and_unpack():
    latents = mx.random.normal((2, 8, 37))
    rows = pack_audio_latents(latents)
    assert rows.shape == (74, 8) and np.array_equal(np.array(unpack_audio_tokens(rows, 37)), np.array(latents))


def test_where_the_tail_starts_and_ends():
    for frames, first in ((124, 170), (243, 368), (345, 538)):
        sound = audio_latent_num_frames(frames)
        audio = np.broadcast_to(np.arange(sound, dtype=np.float32), (2, 3, sound))
        video = np.broadcast_to(np.arange(video_latent_num_frames(frames), dtype=np.float32)[:, None, None],
                                (1, 4, video_latent_num_frames(frames), 2, 2))
        tail = take_tail(video, audio, frames, 0.5)
        assert tail.audio[0, 0, 0] == first and tail.audio[0, 0, -1] == sound - 1, tail.audio[0, 0]
        assert tail.video[0, 0, :, 0, 0].tolist() == list(range(video.shape[2] - 7, video.shape[2]))
        assert abs(first / 40 + tail.cut_seconds - frames / 24) < 1e-9 and tail.gain == 0.5
    raises("do not match", take_tail, video, audio, 124)


def test_the_offset_of_the_sound_does_not_grow_over_a_chain():
    shift = 0.0
    for frames in (124, 243, 175, 345, 226, 124) * 5:
        sound = audio_latent_num_frames(frames)
        tail = take_tail(np.zeros((1, 4, video_latent_num_frames(frames), 2, 2)), np.zeros((2, 3, sound)), frames, 1.0, shift)
        shift = tail.sound_shift
        assert abs(shift) <= 0.0125 + 1e-9 and tail.audio.shape[2] in (36, 37, 38), (frames, shift, tail.audio.shape)


def test_the_waveform_runs_on_across_the_join():
    def wave(seconds):
        return np.sin(2 * np.pi * 3.0 * seconds)

    for frames in (124, 243, 175):
        sound = audio_latent_num_frames(frames)
        tail = take_tail(np.zeros((1, 4, video_latent_num_frames(frames), 2, 2)), np.zeros((2, 3, sound)), frames)
        begin = frames / 24 - tail.cut_seconds  # the time of the next clip's first sample on the clock of the earlier one
        t = begin + np.arange(audio_latent_num_frames(124) * HOP) / RATE
        video, audio = continue_media(tail, np.zeros((124, 1, 1, 3)), np.stack([wave(t), wave(t)]), RATE)
        assert video.shape[0] == 102 and audio.shape[1] == 136000
        want = wave(frames / 24 + np.arange(audio.shape[1]) / RATE)
        good = audio.shape[1] - 800  # the last few milliseconds can be padding
        assert np.abs(audio[0, :good] - want[:good]).max() < 1e-3, frames


def test_held_rows_are_the_first_steps_whatever_the_row_order():
    rng = np.random.default_rng(0)
    tail = ClipTail(rng.standard_normal((1, 4, 7, 4, 6)).astype(np.float32),
                    rng.standard_normal((2, 8, 37)).astype(np.float32), 22 / 24)
    video, audio, held_v, held_a = held_rows(tail, 22, 4, 6, 122, PATCH)
    assert held_v.tolist() == [True] * 42 + [False] * 90
    assert held_a.tolist() == ([True] * 37 + [False] * 85) * 2
    assert np.array_equal(np.array(video)[held_v], np.array(patchify_video_latents(mx.array(tail.video), PATCH)))
    assert np.array_equal(np.array(unpack_audio_tokens(audio, 122))[:, :, :37], tail.audio)
    raises("cannot be resized", held_rows, tail, 22, 6, 4, 122, PATCH)
    raises("too short", held_rows, tail, 12, 4, 6, 122, PATCH)


def test_a_continued_clip_starts_on_the_earlier_latent_and_never_changes_it():
    pipe, _ = pipeline()
    first = pipe("p", duration_seconds=2, seed=3, save_tail=True, **CLIP)
    tail = first.tail
    frames = first.video.shape[0]
    assert frames == 56 and tail.video.shape == (1, 4, 7, 4, 6)
    pipe, spy = pipeline()
    plain = pipe("p", duration_seconds=2, seed=9, **CLIP)
    noise = spy.calls[0]
    pipe, spy = pipeline()
    second = pipe("p", duration_seconds=2, seed=9, hold_tail=tail, save_tail=True, **CLIP)
    held_video, held_audio, held_v, held_a = held_rows(tail, 17, 4, 6, 93, PATCH)
    want = KEYFRAME_NOISE_AUG * np.array(held_video) + (1 - KEYFRAME_NOISE_AUG) * noise["video"]
    for call, reference in zip(spy.calls, (0.0, 0.052632, 0.142857, 0.333333)):
        assert np.abs(call["video"][held_v] - want[held_v]).max() < 0.02  # the model reads bfloat16
        assert np.abs(call["audio"][held_a] - np.array(held_audio)[held_a]).max() < 0.02
        assert call["video_t"] == [reference, 0.999] and call["audio_t"][-1] == 1.0 and len(call["audio_t"]) == 2
    # the rows it generates start from the noise that the seed gives without the tail
    assert np.array_equal(spy.calls[0]["video"][~held_v], noise["video"][~held_v])
    assert np.array_equal(spy.calls[0]["audio"][~held_a], noise["audio"][~held_a])
    # what comes out starts after the held frames, and is not what the seed gives on its own
    assert second.video.shape[0] == frames - 22 and second.audio.shape[1] == round((frames - 22) / 24 * RATE)
    assert not np.allclose(second.video, plain.video[22:], atol=1e-3)
    assert plain.tail is None and abs(second.tail.sound_shift) <= 0.0125 + 1e-9
    # the held part must be less than half of the new clip
    pipe, _ = pipeline()
    raises("too short", pipe, "p", duration_seconds=1.2, seed=9, hold_tail=tail, **CLIP)


def test_saving_the_tail_changes_nothing_and_the_decoder_sees_the_exact_latent():
    pipe, _ = pipeline()
    plain = pipe("p", duration_seconds=2, seed=3, **CLIP)
    pipe, _ = pipeline()
    saved = pipe("p", duration_seconds=2, seed=3, save_tail=True, **CLIP)
    assert np.array_equal(plain.video, saved.video) and np.array_equal(plain.audio, saved.audio)
    pipe, _ = pipeline()
    seen = {}
    decode = pipe._decode_video
    pipe._decode_video = lambda rows, *size: seen.setdefault("rows", np.array(rows)) is None or decode(rows, *size)
    pipe("p", duration_seconds=2, seed=4, hold_tail=saved.tail, **CLIP)
    assert np.array_equal(seen["rows"][:42], np.array(patchify_video_latents(mx.array(saved.tail.video), PATCH)))


def test_the_gain_of_the_first_clip_goes_with_the_tail():
    audio_vae = SimpleNamespace(decode=lambda x, clamp=True: mx.broadcast_to(x[:, :1, :], (2, 1, x.shape[2])),
                                config=SimpleNamespace(latents_mean=[0.0] * 8, latents_std=[1.0] * 8, sampling_rate=RATE))
    pipe = MiniMaxH3Pipeline(None, FakeText(), SimpleNamespace(config=None), audio_vae)
    rows = pack_audio_latents(mx.full((2, 8, 5), 0.25))
    assert np.allclose(pipe._decode_audio(rows, 5), 0.25)
    pipe._audio_join, pipe._audio_gain = 0.0, 3.0
    assert np.allclose(pipe._decode_audio(rows, 5), 0.75) and pipe._audio_gain == 3.0
    pipe, _ = pipeline()
    tail = pipe("p", duration_seconds=2, seed=3, save_tail=True, **CLIP).tail
    tail.gain = 2.5
    pipe, _ = pipeline()
    assert pipe("p", duration_seconds=2, seed=4, hold_tail=tail, save_tail=True, **CLIP).tail.gain == 2.5


def test_loud_sound_after_a_quiet_clip_does_not_clip():
    t = np.arange(4 * RATE) / RATE
    raw = np.where(t < 1.0, 0.002, 0.2) * np.sin(2 * np.pi * 200 * t)
    raw = np.stack([raw, raw]).astype(np.float32)
    out, end = carry_gain(raw, 90.0, 1.0, RATE)
    assert np.allclose(out[:, :RATE], raw[:, :RATE] * 90.0, atol=1e-5)  # the level is the same up to the join
    assert abs(np.abs(out[:, int(1.5 * RATE):]).max() - 10 ** (-1 / 20)) < 1e-3 and abs(end * 0.2 - 0.891) < 1e-2
    out, end = carry_gain(raw, 3.0, 1.0, RATE)  # it fits: one gain, sample for sample
    assert end == 3.0 and np.array_equal(out, np.clip(raw * np.float32(3.0), -1, 1))
    assert carry_gain(np.zeros((2, 100), np.float32), 5.0, 0.0, RATE)[1] == 5.0
    for loud_from in (1.0, 1.2):  # loud right at the join, or before a half-second ramp would end
        raw = np.where(t < loud_from, 0.002, 0.2) * np.sin(2 * np.pi * 200 * t)
        out, _ = carry_gain(np.stack([raw, raw]).astype(np.float32), 90.0, 1.0, RATE)
        assert (np.abs(out) >= 1.0).sum() / RATE < 0.03, loud_from
    raw = np.where(t < 3.0, 0.002, 0.2) * np.sin(2 * np.pi * 200 * t)
    raw[int(1.01 * RATE)] = 0.0105  # one crackle a little over the limit: the room does not drop because of it
    out, _ = carry_gain(np.stack([raw, raw]).astype(np.float32), 90.0, 1.0, RATE)
    assert np.abs(out[:, int(1.045 * RATE):int(1.055 * RATE)]).max() > 0.002 * 90 / 2
    assert (np.abs(out) >= 1.0).sum() == 0
    peak = np.full((2, 100), 0.46626442670822144, np.float32)  # one rounding step over: no sample counts as too loud
    assert np.isfinite(carry_gain(peak, 1.9114710174779683, 0.0, RATE)[1])


def test_sound_that_ends_early_is_mirrored_not_silent():
    tail = ClipTail(np.zeros((1, 4, 7, 2, 2), np.float32), np.zeros((2, 3, 37), np.float32), 22 / 24)
    sound = np.arange(1, 22 * RATE // 24 + 136000 - 400 + 1, dtype=np.float32)
    video, audio = continue_media(tail, np.zeros((124, 1, 1, 3)), np.stack([sound, sound]), RATE)
    assert audio.shape[1] == 136000 and np.array_equal(audio[0, -400:], audio[0, -800:-400][::-1])


def test_the_mp4_keeps_every_frame_when_the_sound_is_shorter():
    from minimax_h3_mlx.media import save_mp4
    from minimax_h3_mlx.media_tools import resolve_media_tool

    tool = resolve_media_tool("ffmpeg", None, env_var="MINIMAX_H3_FFMPEG", cwd=Path.cwd())
    if not tool.ok:
        print("  no ffmpeg: skipped")
        return
    with tempfile.TemporaryDirectory() as d:
        for frames, samples in ((56, 73600), (56, 74667), (124, 165600)):  # 2 s: 34 ms short; exact; 5 s: longer
            path = Path(d) / f"{frames}-{samples}.mp4"
            save_mp4(path, np.zeros((frames, 32, 32, 3), np.uint8), 24, np.zeros((2, samples), np.float32), RATE)
            out = subprocess.run([str(tool.command), "-hide_banner", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f",
                                  "null", "-"], capture_output=True, text=True).stderr
            assert int(re.findall(r"frame=\s*(\d+)", out)[-1]) == frames, (frames, samples, out[-300:])


def test_the_mp4_has_sound_up_to_its_last_frame():
    from minimax_h3_mlx.media import save_mp4
    from minimax_h3_mlx.media_tools import resolve_media_tool
    from minimax_h3_mlx.packing import audio_latent_num_frames

    tool = resolve_media_tool("ffmpeg", None, env_var="MINIMAX_H3_FFMPEG", cwd=Path.cwd())
    if not tool.ok:
        print("  no ffmpeg: skipped")
        return
    noise = np.random.default_rng(3).standard_normal(32000 * 16).astype(np.float32) * 0.2
    with tempfile.TemporaryDirectory() as d:
        for frames, short in ((56, 0), (73, 0), (124, 0), (175, 0), (192, 0), (124, 3200)):  # short: a tenth of a second is missing
            samples = audio_latent_num_frames(frames) * 800 - short
            path = Path(d) / f"{frames}.mp4"
            save_mp4(path, np.zeros((frames, 32, 32, 3), np.uint8), 24, np.stack([noise[:samples]] * 2), RATE)
            raw = subprocess.run([str(tool.command), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(RATE),
                                  "-"], capture_output=True, check=True).stdout
            out = np.frombuffer(raw, np.float32)
            end = round(frames / 24 * RATE)
            level = [float(np.abs(out[end - ms * 32:end - ms * 32 + 32]).mean()) for ms in range(2, 60)]
            quiet = sum(x < 0.05 for x in level)
            assert (quiet > 50) if short else (quiet == 0), (frames, short, quiet, level[:12])


def test_a_worker_takes_clips_that_save_or_hold_a_tail():
    from minimax_h3_mlx.worker import PER_CLIP

    assert {"save_tail", "hold_tail", "sharpen"} <= PER_CLIP


def test_the_file_and_what_cannot_be_combined():
    pipe, _ = pipeline()
    tail = pipe("p", duration_seconds=2, seed=3, save_tail=True, **CLIP).tail
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "new/clip.safetensors"
        save_tail(path, tail)
        again = load_tail(path)
        assert np.array_equal(again.video, tail.video) and np.array_equal(again.audio, tail.audio)
        assert (again.cut_seconds, again.gain, again.sharpen) == (tail.cut_seconds, tail.gain, 0)
        tail.sharpen = 0.15
        save_tail(path, tail)
        assert load_tail(path).sharpen == 0.15
        arrays, meta = mx.load(str(path), format="safetensors", return_metadata=True)
        mx.save_safetensors(str(path), dict(arrays), {k: v for k, v in meta.items() if k != "sharpen"})
        assert load_tail(path).sharpen == 0  # a file from before the option
        for value in ("1.5", "nan"):
            mx.save_safetensors(str(path), dict(arrays), {**meta, "sharpen": value})
            raises("damaged", load_tail, path)
        tail.audio[0, 0, 0] = np.nan
        save_tail(path, tail)
        raises("damaged", load_tail, path)
        mx.save_safetensors(str(path), {"video": mx.zeros((1,)), "audio": mx.zeros((1,))}, {"format": "other"})
        raises("not a clip tail", load_tail, path)
    for kw in (dict(motion_context={}), dict(images=[1]), dict(draft_height=32, draft_width=64),
               dict(drive_audio=np.zeros((2, 5))), dict(decode_video=False)):
        raises("", pipeline()[0], "p", duration_seconds=2, seed=3, hold_tail=again, **{**CLIP, **kw})
    pipe, _ = pipeline()
    pipe._audio_loudness_lufs = -16.0
    raises("gain", pipe, "p", duration_seconds=2, seed=3, hold_tail=again, **CLIP)


def test_the_command_line_wants_a_name_the_next_clip_can_open():
    import contextlib
    import io

    from minimax_h3_mlx.generate_cli import parse_args

    base = ["prompt", "--checkpoint", "unused", "--save-tail"]
    assert parse_args(base + ["a/clip.safetensors"], env={}).save_tail == "a/clip.safetensors"
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            parse_args(base + ["clip.tail"], env={})
        except SystemExit:
            pass
    assert "must end in .safetensors" in err.getvalue()


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
