"""Another prompt for the picture's forwards (``--picture-prompt``): the sound is made from the main one. No weights."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_sound_first import PICTURE, SOUND, same, tiny  # noqa: F401  (tiny is a fixture)
from test_streamed_vision_encoder import IMAGE_PAD, TEXT, VISION

from minimax_h3_mlx import pipeline as P
from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

MLX_DEFAULT_DEVICE = "cpu"
SAID, UNSAID = "she says a line", "she says"


@pytest.fixture
def both(tiny, monkeypatch):  # noqa: F811
    """The tiny pipeline with a text encoder that takes a second prompt, and what every forward was given."""
    import minimax_h3_mlx.text_encoder as text

    one, asked = text.MiniMaxH3TextEncoder.encode, []

    def encode(self, prompt, images=None, references=None, also=None):
        asked.append((prompt, also))
        return one(self, prompt) if also is None else (*one(self, prompt), *one(self, also))

    monkeypatch.setattr(text.MiniMaxH3TextEncoder, "encode", encode)
    return *tiny, asked


def test_the_sound_comes_from_the_main_prompt_and_the_picture_from_the_other(both, monkeypatch):
    from minimax_h3_mlx.dit import MiniMaxH3DiT

    pipe, run, _ = both
    real, given = MiniMaxH3DiT.__call__, []

    def forward(self, video, audio, embeds, *args, **kw):
        given.append((None if embeds is None else embeds.shape[1], np.array(audio.astype(mx.float32))))
        return real(self, video, audio, embeds, *args, **kw)

    monkeypatch.setattr(MiniMaxH3DiT, "__call__", forward)
    said = run(pipe(), prompt=SAID)
    first, given[:] = list(given), []
    video, audio = run(pipe(), prompt=SAID, picture_prompt=UNSAID)
    long, short = 9 + len(SAID), 9 + len(UNSAID)
    assert [rows for rows, _ in first] == [long] * 6  # four forwards of the sound, two of the picture
    assert [rows for rows, _ in given] == [long] * 4 + [short] * 2
    for (_, a), (_, b) in zip(first, given):
        np.testing.assert_array_equal(a, b)  # the picture sees the same finished sound
    np.testing.assert_array_equal(audio, said[1])
    assert video.shape == said[0].shape and not np.array_equal(video, said[0])


@pytest.mark.parametrize("cached", (False, True))
def test_without_it_or_with_the_same_text_nothing_changes(both, cached):
    pipe, run, asked = both
    want = run(pipe(), prompt=SAID, cache_text_conditioning=cached)
    assert same(run(pipe(), prompt=SAID, picture_prompt=SAID, cache_text_conditioning=cached), want)
    assert asked == [(SAID, None)] * 2  # and the encoder has nothing more to do


def test_cached_text_gives_the_same_clip(both):
    pipe, run, _ = both
    assert same(run(pipe(), prompt=SAID, picture_prompt=UNSAID, cache_text_conditioning=True),
                run(pipe(), prompt=SAID, picture_prompt=UNSAID, cache_text_conditioning=False))


def test_the_encoder_gets_the_clips_picture_with_both_prompts(both, monkeypatch):
    import minimax_h3_mlx.text_encoder as text

    class Seen(Exception):
        pass

    def encode(self, prompt, images=None, references=None, also=None):
        raise Seen(prompt, also, [image.size for image in images])

    monkeypatch.setattr(text.MiniMaxH3TextEncoder, "encode", encode)
    pipe, run, _ = both
    with pytest.raises(Seen) as seen:
        run(pipe(), prompt=SAID, picture_prompt=UNSAID, images=[Image.new("RGB", (96, 64))], keyframe_anchors=("first",))
    assert seen.value.args == (SAID, UNSAID, [(96, 64)])


def test_a_kept_worker_mixes_clips_with_and_without_it(both):
    from minimax_h3_mlx.worker import PER_CLIP

    assert "picture_prompt" in PER_CLIP
    pipe, run, _ = both
    clips = [dict(prompt=SAID), dict(prompt=SAID, picture_prompt=UNSAID), dict(prompt=SAID), dict(prompt=UNSAID)]
    kept = pipe(keep=True)
    fresh = [run(pipe(), **kw) for kw in clips]
    for want, kw in zip(fresh, clips):
        assert same(run(kept, **kw), want), kw


def test_it_needs_the_sound_first(capsys):
    from minimax_h3_mlx.generate_cli import parse_args

    pipe = object.__new__(P.MiniMaxH3Pipeline)
    pipe._low_memory, pipe._checkpoint_root, pipe._block_provider, pipe._turbo_lora_path = True, None, None, PICTURE
    with pytest.raises(ValueError, match="picture_prompt needs sound_lora"):
        pipe(SAID, picture_prompt=UNSAID)

    def parse(*more):
        return parse_args([SAID, "--checkpoint", "/no/ckpt", "--resolution", "864x480", "--steps", "3", "--no-block-cache",
                           "--turbo-lora", "/adapters/two-step.safetensors", "--picture-prompt", *more], env={})

    assert parse(UNSAID, "--sound-lora", SOUND).picture_prompt == UNSAID
    for more, why in (((UNSAID,), "--picture-prompt needs --sound-lora"), ((" ", "--sound-lora", SOUND), "--picture-prompt is empty")):
        with pytest.raises(SystemExit):
            parse(*more)
        assert why in capsys.readouterr().err


# -- the encoder: both prompts in one pass over the layers ------------------------------------------------------------------------------


@pytest.fixture
def encoder(tmp_path):
    from mlx_vlm.models.qwen3_vl.config import TextConfig
    from mlx_vlm.models.qwen3_vl.language import Qwen3VLModel

    mx.random.seed(3)
    model = Qwen3VLModel(TextConfig.from_dict(dict(TEXT)))
    weights = {f"model.language_model.{k}": v for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in weights}}))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen3_vl", "text_config": TEXT, "vision_config": VISION,
        "image_token_id": IMAGE_PAD, "vision_start_token_id": 291, "vision_end_token_id": 292}))
    rows, levels = mx.random.normal((4, 64)), [mx.random.normal((4, 64)) for _ in range(2)]

    def make(fast):
        made = MiniMaxH3TextEncoder(tmp_path, num_layers=2, dtype=mx.float32, load_vision=False, stream_layers=True, fast_stream=fast)
        made._stream_vision, made.towers = True, 0

        def vision(pixels, grid):
            made.towers += 1
            return rows, levels

        def request(prompt, images=None):
            head = [5, 6, 291] + [IMAGE_PAD] * 4 + [292] if images else []
            ids = head + [ord(c) for c in prompt]
            tags = [TAG_TEXT] * 2 + [TAG_VIDEO] * 6 if images else []
            grid = (np.zeros((16, 1)), np.array([[1, 4, 4]])) if images else None
            return mx.array([ids], dtype=mx.int32), np.array(tags + [TAG_TEXT] * len(prompt)), grid

        made.build_request, made._stream_vision_features = request, vision
        return made
    return make


@pytest.mark.parametrize("images", (None, ["a picture"]))
@pytest.mark.parametrize("fast", (True, False))
def test_two_prompts_together_are_the_two_alone(encoder, fast, images):
    enc = encoder(fast)
    alone = [enc.encode(prompt, images) for prompt in (SAID, UNSAID)]
    enc.towers, reads, real = 0, [], enc._fast_layer_updates
    enc._fast_layer_updates = lambda layer: reads.append(layer) or real(layer)
    said, tags, unsaid, other_tags = enc.encode(SAID, images, also=UNSAID)
    for (want, want_tags), (got, got_tags) in zip(alone, ((said, tags), (unsaid, other_tags))):
        np.testing.assert_array_equal(np.array(got), np.array(want))
        np.testing.assert_array_equal(got_tags, want_tags)
    assert unsaid.shape[1] == said.shape[1] - (len(SAID) - len(UNSAID))
    if fast:
        assert reads == [0, 1]  # every layer is read once
        assert enc.towers == bool(images)


def test_a_second_prompt_is_not_for_references(encoder):
    with pytest.raises(ValueError, match="second prompt"):
        encoder(True).encode(SAID, references=[], also=UNSAID)
