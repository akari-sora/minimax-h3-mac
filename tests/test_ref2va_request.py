"""Ref2VA requests without weights: the presentation H3 reads, and the references reaching the encoder.

    ./.venv/bin/python tests/test_ref2va_request.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO  # noqa: E402
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline  # noqa: E402
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder  # noqa: E402

SPECIAL = {"<|vision_start|>": 1, "<|image_pad|>": 2, "<|vision_end|>": 3}


class Tokenizer:
    """One id per character, so labels can be read back."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1000 + ord(c) for c in text]}

    def convert_tokens_to_ids(self, token):
        return SPECIAL[token]


class ImageProcessor:
    merge_size, patch_size, temporal_patch_size = 2, 16, 2
    size = {"shortest_edge": 32 * 32, "longest_edge": 1 << 24}
    rescale_factor, image_mean, image_std = 1 / 255, [0.5] * 3, [0.5] * 3

    def __call__(self, images, return_tensors="np"):
        grids = [[1, im.size[1] // 16, im.size[0] // 16] for im in images]
        rows = sum(t * h * w for t, h, w in grids)
        return {"pixel_values": np.zeros((rows, 3 * 2 * 16 * 16), np.float32), "image_grid_thw": np.array(grids)}


def decode(ids):
    out = []
    for i in ids:
        out.append(chr(i - 1000) if i >= 1000 else {1: "[", 2: "#", 3: "]"}[i])
    return "".join(out)


def test_presentation() -> None:
    enc = MiniMaxH3TextEncoder.__new__(MiniMaxH3TextEncoder)
    enc._tokenizer, enc._image_processor = Tokenizer(), ImageProcessor()
    a, b = Image.new("RGB", (64, 32)), Image.new("RGB", (32, 32))
    ids, tags, vision = enc.build_reference_request(
        "go", [("image", a, False), ("audio", None, True), ("image", b, False)])
    text = decode(np.array(ids)[0].tolist())
    # 64x32 -> grid 1x2x4 -> 2 merged tokens; 32x32 -> 1
    assert text == "<Picture 1>: [##]<Audio 1>: <Picture 2>: [#]go", text
    vision_rows = [i for i, c in enumerate(text) if c in "[#]"]
    assert all(tags[i] == TAG_VIDEO for i in vision_rows)
    assert all(tags[i] == TAG_TEXT for i in range(len(text)) if i not in vision_rows)
    assert vision[1].tolist() == [[1, 2, 4], [1, 2, 2]]
    print("Ref2VA presentation:", text)

    # a video with sound: <Audio j> first, then <Video k> and one timestamped block per pair of 2 fps frames
    frames = np.random.default_rng(0).integers(0, 255, (5, 32, 64, 3), dtype=np.uint8)
    ids, tags, vision = enc.build_reference_request("go", [("image", a, False), ("video", frames, True)])
    text = decode(np.array(ids)[0].tolist())
    want = "<Picture 1>: [##]<Audio 1>: <Video 1>: <0.2 seconds>[##]<1.2 seconds>[##]<2.0 seconds>[##]go"
    assert text == want, text
    assert vision[1].tolist() == [[1, 2, 4]] * 4
    pair = vision[0][8:16]  # the first video block's rows: frames 0 and 1 fill the temporal patch
    first = ((frames[0, :16, :16].astype(np.float64) / 255 - 0.5) / 0.5).astype(np.float32)
    assert np.allclose(pair[0].reshape(3, 2, 16, 16)[:, 0], first.transpose(2, 0, 1)), "patch order"
    second = ((frames[1, :16, :16].astype(np.float64) / 255 - 0.5) / 0.5).astype(np.float32)
    assert np.allclose(pair[0].reshape(3, 2, 16, 16)[:, 1], second.transpose(2, 0, 1)), "temporal patch"
    print("Ref2VA video presentation:", text)


class Stop(Exception):
    pass


class RecordingEncoder:
    def encode(self, prompt, images=None, references=None):
        self.references = references
        raise Stop


def test_references_reach_the_encoder_at_their_own_size() -> None:
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    pipe.text_encoder = RecordingEncoder()

    class Audio:
        sampling_rate, hop_length = 32000, 800

    pipe._audio_config = Audio()
    phone = Image.new("RGB", (4284, 5712))   # an upright portrait phone photo
    small = Image.new("RGB", (300, 200))
    wave = np.zeros((1, 32000 * 9), np.float32)  # mono, longer than the clip
    try:
        pipe("p", references=[{"kind": "image", "image": phone}, {"kind": "image", "image": small},
                              {"kind": "audio", "waveform": wave, "sample_rate": 32000}],
             height=864, width=480, duration_seconds=5)
    except Stop:
        pass
    refs = pipe.text_encoder.references
    assert [r[0] for r in refs] == ["image", "image", "audio"]
    assert refs[0][1].size == (544, 736), refs[0][1].size   # scaled down to the canvas area ("match")
    assert refs[1][1].size == (288, 192), refs[1][1].size   # never scaled up, only snapped to 32
    assert refs[2][2] is True
    print("references reach the encoder: 4284x5712 -> 544x736, 300x200 -> 288x192, audio labelled")
    clip = np.zeros((130, 200, 300, 3), np.uint8)  # 130 frames at 24 fps, smaller than its 768 canvas
    pipe.text_encoder = RecordingEncoder()
    try:
        pipe("p", references=[{"kind": "video", "frames": clip, "waveform": wave, "sample_rate": 32000}],
             height=864, width=480, duration_seconds=5)
    except Stop:
        pass
    kind, sampled, has_audio = pipe.text_encoder.references[0]
    assert kind == "video" and has_audio and sampled.shape == (11, 192, 288, 3), sampled.shape  # 124 frames, every 12th
    print("a reference video: 130 frames 300x200 -> 124 frames 288x192, 11 frames for the conditioner")
    phone = np.zeros((5, 1920, 1080, 3), np.uint8)  # a portrait phone clip: ComfyUI's canvas, or the clip's area
    for size, want in (("canvas", (1344, 768)), ("match", (864, 480))):
        pipe.text_encoder = RecordingEncoder()
        try:
            pipe("p", references=[{"kind": "video", "frames": phone}], ref_video_size=size,
                 height=864, width=480, duration_seconds=5)
        except Stop:
            pass
        got = pipe.text_encoder.references[0][1].shape[1:3]
        assert got == want, (size, got)
    print("a 1080x1920 reference video: canvas -> 768x1344, match (480x864 clip) -> 480x864")
    # audio alone is a request (a voice reference for a sound-only clip): it reaches the encoder
    pipe.text_encoder = RecordingEncoder()
    try:
        pipe("p", references=[{"kind": "audio", "waveform": wave, "sample_rate": 32000}], height=864, width=480)
    except Stop:
        pass
    assert [r[0] for r in pipe.text_encoder.references] == ["audio"]
    for bad, why in (([{"kind": "video", "frames": np.zeros((3, 32, 32, 3), np.uint8)}], "too short"),):
        try:
            pipe("p", references=bad, height=864, width=480)
        except Stop:
            raise AssertionError(f"{why}: accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    test_presentation()
    test_references_reach_the_encoder_at_their_own_size()
    print("ok")
