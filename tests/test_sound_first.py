"""The sound made first by another adapter (``--sound-lora``). No weights: a recording mock DiT and a mock provider."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_audio_extra import AUDIO_LATENTS, CHANNELS, DRAFT_HW, FRAMES, FULL_HW, PATCH, TEXT_TAGS, MockDiT, bare_pipe

from minimax_h3_mlx import pipeline as P
from minimax_h3_mlx.packing import build_packed_sequence
from minimax_h3_mlx.streaming import dit_buffer_cache_mb

MLX_DEFAULT_DEVICE = "cpu"

SOUND = "/adapters/four-step"
PICTURE = Path("/adapters/two-step.safetensors")


class Provider:
    """Remembers which adapter is in, as the streamed DiT's provider does."""

    def __init__(self):
        self.now, self.log = None, []

    def set_turbo_lora(self, path, *, alpha=None, scale=1.0):
        self.now = (str(path), alpha, scale)
        self.log.append(self.now)

    @contextmanager
    def other_turbo_lora(self, path):
        before = self.now
        try:
            self.set_turbo_lora(path)
            yield
        finally:
            self.now = before


def sound_pipe(dit):
    # the picture's shifts are the two-step adapter's; the sound must not use them
    pipe = bare_pipe(P, 12.0, 6.0, dit=dit)
    pipe._video_config.spatial_compression_ratio = 16
    pipe._block_provider = Provider()
    pipe._block_provider.set_turbo_lora(PICTURE, alpha=128, scale=1.0)
    pipe._turbo_lora_path, pipe._turbo_lora_alpha, pipe._turbo_lora_scale = PICTURE, 128, 1.0
    pipe._cache, pipe._cache_timesteps = "the picture's", (0.0,)
    seen = []
    pipe._ensure_cache = lambda table, drop, verbose: seen.append((pipe._cache, pipe._block_provider.now, table.tolist()))
    pipe.seen = seen
    return pipe


def make_sound(pipe, sigmas=5, cached=False):
    noise = mx.random.normal((AUDIO_LATENTS * 2, 32), key=mx.random.key(3))
    rows = pipe._denoise_sound(SOUND, sigmas, noise, mx.zeros((1, 5, 8)), TEXT_TAGS, FRAMES, AUDIO_LATENTS,
                               P.sound_canvas(480, 864), 7, drop_adaln=True, cache_text_conditioning=cached, verbose=False)
    return noise, rows


def test_four_forwards_next_to_a_small_video_on_the_released_schedule():
    dit = MockDiT()
    pipe = sound_pipe(dit)
    noise, rows = make_sound(pipe)
    lay = build_packed_sequence(TEXT_TAGS, FRAMES, 96 // 16, 160 // 16, AUDIO_LATENTS, PATCH)
    assert len(dit.calls) == 4
    for call in dit.calls:
        assert call["video"].shape == (1, FRAMES * 3 * 5, CHANNELS * 4) and call["seq"] == lay.sequence_length
        np.testing.assert_array_equal(call["pos"], np.array(lay.position_ids))
    np.testing.assert_allclose([1 - c["at"][0] for c in dit.calls], [1.0, 0.9, 0.75, 0.5], atol=1e-6)  # shift 3, not 6
    np.testing.assert_allclose([1 - c["vt"][0] for c in dit.calls], [1.0, 36 / 37, 12 / 13, 0.8], atol=1e-6)
    np.testing.assert_allclose(dit.calls[0]["audio"][0], np.array(noise.astype(mx.bfloat16).astype(mx.float32)))
    assert not np.array_equal(dit.calls[0]["video"], dit.calls[1]["video"])  # the small video is denoised too
    assert rows.shape == noise.shape and rows.dtype == mx.float32 and not np.array_equal(np.array(rows), np.array(noise))


def test_the_sound_draws_nothing_from_the_pictures_random_numbers():
    mx.random.seed(11)
    want = np.array(mx.random.normal((4,)))
    mx.random.seed(11)
    make_sound(sound_pipe(MockDiT()))
    np.testing.assert_array_equal(np.array(mx.random.normal((4,))), want)


def test_the_small_canvas_has_the_clips_shape():
    for (height, width), want in (((480, 864), (96, 160)), ((864, 480), (160, 96)), ((704, 1280), (96, 160)), ((640, 640), (96, 96)),
                                  ((480, 1120), (96, 224))):
        assert P.sound_canvas(height, width) == want


def test_the_other_adapter_is_in_only_while_the_sound_is_made():
    pipe = sound_pipe(None)
    during = []

    class Dit(MockDiT):
        def __call__(self, *args, **kw):
            during.append(pipe._block_provider.now)
            return super().__call__(*args, **kw)

    pipe.dit = Dit()
    make_sound(pipe)
    assert during == [(SOUND, None, 1.0)] * 4
    cache, adapter, _ = pipe.seen[0]
    assert cache is None and adapter == (SOUND, None, 1.0)  # built for this adapter, not taken from the picture's
    assert pipe._block_provider.now == (str(PICTURE), 128, 1.0)
    assert (pipe._turbo_lora_path, pipe._turbo_lora_alpha, pipe._turbo_lora_scale) == (PICTURE, 128, 1.0)
    assert pipe._cache is None and pipe._cache_timesteps is None


def test_every_forward_keeps_freed_buffers_although_the_guard_takes_the_cache_away():
    limits = []

    class Dit(MockDiT):
        def __call__(self, *args, **kw):
            now = mx.set_cache_limit(0)
            mx.set_cache_limit(now)
            limits.append((now, dit_buffer_cache_mb()))  # the second one: at 0 every block load empties the cache
            return super().__call__(*args, **kw)

    pipe = sound_pipe(Dit())
    pipe._memory_pressure_guard = True
    pipe._memory_guard_boundary = lambda: mx.set_cache_limit(0)
    before = mx.set_cache_limit(0)  # as in a --low-memory run
    try:
        make_sound(pipe)
        assert limits == [(P.SOUND_CACHE_MB * 2**20, P.SOUND_CACHE_MB)] * 4
        assert mx.set_cache_limit(0) == 0 and dit_buffer_cache_mb() == 0
    finally:
        mx.set_cache_limit(before)


def test_a_failure_leaves_the_pictures_adapter_in():
    def broken(*args, **kw):
        raise RuntimeError("no memory")

    pipe = sound_pipe(broken)
    with pytest.raises(RuntimeError, match="no memory"):
        make_sound(pipe)
    assert pipe._block_provider.now == (str(PICTURE), 128, 1.0) and pipe._turbo_lora_path == PICTURE


def test_cached_text_is_refined_with_the_sounds_adapter():
    dit = MockDiT()
    pipe = sound_pipe(dit)
    adapters = []

    def refine(embeds, block_provider):
        adapters.append(block_provider.now[0])
        return mx.ones((1, 5, 8))

    dit.precompute_text_conditioning = refine
    make_sound(pipe, cached=True)
    assert adapters == [SOUND]


def test_the_picture_sees_the_finished_sound_and_never_changes_it():
    dit = MockDiT()
    pipe = bare_pipe(P, 12.0, 6.0, dit=dit)
    schedule = pipe._draft_refine_schedule(3, None, None, None, "renoise", 0)
    schedule = (*schedule[:3], *([(t, 1.0) for t, _ in ts] for ts in schedule[3:5]), [])
    full, draft = (build_packed_sequence(TEXT_TAGS, FRAMES, *hw, AUDIO_LATENTS, PATCH) for hw in (FULL_HW, DRAFT_HW))
    table, plan = pipe._row_timestep_plan_steps([(draft, *schedule[3][0]), (full, *schedule[4][0])])
    mx.random.seed(0)
    noise = {n: mx.random.normal((lay.video_indices.shape[0], CHANNELS * 4)) for n, lay in (("full", full), ("draft", draft))}
    sound = mx.random.normal((AUDIO_LATENTS * 2, 32))
    video, audio = pipe._denoise_draft_refine(
        schedule=schedule, timestep_table=table, plan=plan, draft_layout=draft, layout=full, draft_noise=noise["draft"],
        full_noise=noise["full"], audio_rows=sound, audio_renoise=None, num_latent_frames=FRAMES, draft_latent_size=DRAFT_HW,
        latent_size=FULL_HW, upsample="dct", carry_noise=True, audio_locked=True, embeds_for_dit=mx.zeros((1, 5, 8)),
        refined_text=None, step_times=[], verbose=False)
    assert len(dit.calls) == 2
    for call in dit.calls:
        assert (call["at"] == 1.0).all()
        np.testing.assert_array_equal(call["audio"][0], np.array(sound.astype(mx.bfloat16).astype(mx.float32)))
    np.testing.assert_array_equal(np.array(audio), np.array(sound))
    assert video.shape == noise["full"].shape


def test_what_it_cannot_be_combined_with():
    pipe = object.__new__(P.MiniMaxH3Pipeline)
    pipe._low_memory, pipe._checkpoint_root, pipe._block_provider, pipe._turbo_lora_path = True, None, None, PICTURE
    draft = dict(draft_height=320, draft_width=576)
    for match, kw in (("no references", dict(references=[{}])), ("no references", dict(drive_audio=np.zeros((2, 10), np.float32))),
                      ("no audio_extra_steps", dict(draft, audio_extra_steps=1)), ("no refine_sigma", dict(draft, refine_sigma=0.8)),
                      ("at least 2", dict(sound_steps=1))):
        with pytest.raises(ValueError, match=match):
            pipe("p", sound_lora=SOUND, **kw)
    pipe._turbo_lora_path = None
    with pytest.raises(ValueError, match="Turbo adapter for the picture"):
        pipe("p", sound_lora=SOUND)


def test_the_command_line(capsys):
    from minimax_h3_mlx.generate_cli import parse_args

    def parse(*more):
        return parse_args(["a fox", "--checkpoint", "/no/ckpt", "--resolution", "864x480", "--steps", "3", "--no-block-cache",
                           "--turbo-lora", "/adapters/two-step.safetensors", "--sound-lora", SOUND, *more], env={})

    args = parse("--draft-resolution", "576x320")
    assert (args.sound_lora, args.sound_steps) == (SOUND, 5)
    for flag, *more in (("--audio-extra-steps", "--draft-resolution", "576x320", "--audio-extra-steps", "1"),
                        ("--refine-sigma", "--draft-resolution", "576x320", "--draft-steps", "2", "--refine-sigma", "0.8"),
                        ("--drive-audio", "--drive-audio", "a.wav"), ("--ref-image", "--ref-image", "a.png"),
                        ("--audio-only", "--audio-only", "--output", "a.wav"), ("--sound-steps", "--sound-steps", "1"),
                        ("needs --turbo-lora", "--turbo-lora", ""), ("streamed transformer", "--no-low-memory", "--no-stream-blocks")):
        with pytest.raises(SystemExit):
            parse(*more)
        assert flag in capsys.readouterr().err


# -- the whole run, on a tiny streamed DiT with two real adapter files; only the text encoder and the decoders are stand-ins ----------


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    import json

    import minimax_h3_mlx.load as load
    import minimax_h3_mlx.text_encoder as text
    from minimax_h3_mlx.config import TAG_TEXT, PipelineConfig
    from minimax_h3_mlx.dit import MiniMaxH3DiT
    from minimax_h3_mlx.quantize import QuantConfig, quantize_dit
    from test_streaming_block import write_checkpoint
    from test_turbo_lora import config, write_lora

    mx.random.seed(0)
    cfg = config()
    model = MiniMaxH3DiT(cfg)
    quantize_dit(model, QuantConfig(bits=8, group_size=32, quantize_adaln=True, adaln_bits=8))
    (tmp_path / "dit").mkdir()
    write_checkpoint(tmp_path / "dit", model, cfg)
    (tmp_path / "dit/quant_config.json").write_text(json.dumps({"bits": 8, "group_size": 32, "quantize_adaln": True, "adaln_bits": 8}))
    for name in ("picture", "sound"):
        write_lora(tmp_path / f"{name}.safetensors", cfg)

    class Text:
        def __init__(self, *args, **kw):
            pass

        def encode(self, prompt, images=None, references=None):
            rows = np.random.default_rng(len(prompt)).standard_normal((1, 9 + len(prompt), cfg.text_dim)).astype(np.float32)
            return mx.array(rows).astype(mx.bfloat16), np.full(rows.shape[1], TAG_TEXT, dtype=np.int64)

    monkeypatch.setattr(text, "MiniMaxH3TextEncoder", Text)
    monkeypatch.setattr(load, "load_audio_vae", lambda *args, **kw: None)
    monkeypatch.setattr(P, "_load_decode_video_vae", lambda *args, **kw: None)

    def pipe(keep=False):
        p = P.MiniMaxH3Pipeline(None, None, None, None, PipelineConfig(sigma_shift_video=12.0, sigma_shift_audio=6.0))
        p._dit_config = cfg
        p._video_config = SimpleNamespace(latent_channels=4, spatial_compression_ratio=16, latents_mean=[0.0] * 4, latents_std=[1.0] * 4)
        p._audio_config = SimpleNamespace(latent_channels=8, sampling_rate=32000, hop_length=800, latents_mean=[0.0] * 8, latents_std=[1.0] * 8)
        p._low_memory, p._checkpoint_root, p._dit_path, p._text_encoder_path = True, tmp_path, tmp_path / "dit", tmp_path
        p._turbo_lora_path, p._turbo_lora_alpha, p._turbo_lora_scale = tmp_path / "picture.safetensors", 128.0, 1.0
        p._stream_block_group_size, p._memory_pressure_guard = 1, False
        p._decode_video = lambda rows, *shape: np.array(rows.astype(mx.float32))
        p._decode_audio = lambda rows, count: np.array(rows.astype(mx.float32))
        if keep:
            p.set_keep_loaded(dit=True, audio_vae=True, video_vae=True, text_encoder=True)
        return p

    def run(p, prompt="abc", seconds=0.25, sound=True, **kw):
        size = dict(height=64, width=96, draft_height=32, draft_width=64, draft_upsample="dct", draft_carry_noise=True)
        if sound:
            size.update(sound_lora=tmp_path / "sound.safetensors")
        result = p(prompt, duration_seconds=seconds, seed=3, num_inference_steps=3, verbose=False, **{**size, **kw})
        return result.video, result.audio
    return pipe, run


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_wrong_adapter_path_stops_before_anything_loads(capsys):
    from minimax_h3_mlx.generate_cli import main

    code = main(["a fox", "--checkpoint", "/no/ckpt", "--steps", "3", "--no-block-cache", "--output", "o.mp4", "--resolution", "864x480", "--low-memory",
                 "--turbo-lora", "/adapters/two-step.safetensors", "--sound-lora", "/no/such/adapter"])
    assert code == 2 and "--sound-lora /no/such/adapter" in capsys.readouterr().err


def test_half_an_adapter_folder_stops_before_anything_loads(tmp_path, capsys):
    from minimax_h3_mlx.generate_cli import main

    def refusal():
        code = main(["a fox", "--checkpoint", "/no/ckpt", "--steps", "3", "--no-block-cache", "--output", "o.mp4", "--resolution", "864x480",
                     "--low-memory", "--turbo-lora", "/adapters/two-step.safetensors", "--sound-lora", str(tmp_path)])
        assert code == 2
        return capsys.readouterr().err

    assert "without conversion_manifest.json and 1 more" in refusal()
    (tmp_path / "conversion_manifest.json").write_text("{}")
    assert "without adapter.safetensors.index.json" in refusal()
    index = tmp_path / "adapter.safetensors.index.json"
    index.write_text("[]")
    assert "without a readable adapter.safetensors.index.json" in refusal()
    index.write_text('{"weight_map": {"a": "shards/1.safetensors", "b": "shards/2.safetensors", "c": "shards/1.safetensors"}}')
    assert "without shards/1.safetensors and 1 more" in refusal()
    from minimax_h3_mlx.native_turbo_lora import missing_files
    (tmp_path / "shards").mkdir()
    for n in (1, 2):
        (tmp_path / f"shards/{n}.safetensors").write_bytes(b"")
    assert missing_files(tmp_path) == []


def test_a_kept_worker_gives_the_clips_of_fresh_runs(tiny):
    pipe, run = tiny
    clips = [dict(), dict(prompt="abcdefghij", seconds=1.0, draft_height=64, draft_width=96), dict(sound=False),
             dict(draft_height=None, draft_width=None, draft_upsample="bilinear", draft_carry_noise=False), dict()]
    fresh = [run(pipe(), **kw) for kw in clips]
    assert same(fresh[0], fresh[4]) and not same(fresh[0], fresh[2])  # the option does something
    kept = pipe(keep=True)
    for want, kw in zip(fresh, clips):
        assert same(run(kept, **kw), want), kw


def test_a_kept_worker_is_right_again_after_a_failure(tiny):
    pipe, run = tiny
    with_sound, without = run(pipe()), run(pipe(), sound=False)
    kept = pipe(keep=True)
    run(kept)
    provider = kept._kept["dit"][1]
    for name, at in (("load_block", 7), ("load_block", 1), ("set_turbo_lora", 1)):
        real, calls = getattr(provider, name), []

        def broken(*args, **kw):
            calls.append(args)
            if len(calls) == at:
                raise OSError("too many open files")
            return real(*args, **kw)
        setattr(provider, name, broken)
        with pytest.raises(OSError, match="too many"):
            run(kept)
        setattr(provider, name, real)
        assert kept._turbo_lora_path.name == "picture.safetensors"
        assert same(run(kept, sound=False), without) and same(run(kept), with_sound), name
