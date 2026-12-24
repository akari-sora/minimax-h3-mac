"""Draft-then-refine on a tiny random-weight pipeline: schedule, canvases, re-noise and audio.

No weights are needed: the DiT is the tiny smoke config with seeded random parameters, the VAEs
are config stubs, and decoding returns the latent rows untouched so they can be compared.
Runs on the CPU device. ``python -I tests/test_draft_refine.py`` or pytest.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

from minimax_h3_mlx.config import TAG_TEXT, DiTConfig, PipelineConfig
from minimax_h3_mlx.dit import MiniMaxH3DiT
from minimax_h3_mlx.latent_resize import resize_video_latents, resize_video_rows, resize_weights
from minimax_h3_mlx.packing import patchify_video_latents, unpatchify_video_tokens
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

# Full canvas 96x64 -> 6x4 latents (3x2 patches); draft 64x32 -> 4x2 latents (2x1 patches).
# 0.25 s -> 22 frames -> 7 latent frames; 37 audio latents -> 74 rows; 9 text rows.
FULL_ROWS = 9 + 74 + 7 * 6
DRAFT_ROWS = 9 + 74 + 7 * 2
TURBO = dict(duration_seconds=0.25, num_inference_steps=5, seed=3, height=64, width=96, verbose=False)
DRAFT = dict(draft_height=32, draft_width=64)


def tiny_config() -> DiTConfig:
    hidden = 64
    return DiTConfig(
        hidden_size=hidden, num_layers=2, token_refiner_num_layers=2, num_attention_heads=4,
        attention_head_dim=16, ffn_hidden_size=32, latents_dim=4, audio_latents_dim=8, patch_size=(1, 2, 2),
        text_dim=32, timestep_input_dim=16, time_embed_hidden_size=hidden, time_embed_dim=32,
        adaln_out_features=6 * 3 * hidden, final_adaln_out_features=2 * hidden, rope_inv_freq_len=2,
    )


class FakeText:
    def encode(self, prompt, images=None, references=None):
        rng = np.random.default_rng(7)
        embeds = mx.array(rng.standard_normal((1, 9, 32)).astype(np.float32)).astype(mx.bfloat16)
        return embeds, np.full(9, TAG_TEXT, dtype=np.int64)


class Spy:
    """Wraps the DiT (or replaces it with zero velocity) and records every forward."""

    def __init__(self, dit, zero_velocity=False):
        self.dit, self.zero, self.calls = dit, zero_velocity, []

    def __getattr__(self, name):
        return getattr(self.dit, name)

    def __call__(self, video, audio, text, table, indices, tags, positions, *rest, **kw):
        row_t = np.array(table)[np.array(indices)]
        tags_np = np.array(tags)
        self.calls.append({
            "seq": int(positions.shape[0]), "table": int(table.shape[0]),
            "row_t": row_t, "video_indices": np.array(rest[0]) if rest else None,
            "video": np.array(video[0].astype(mx.float32)),
            "audio": np.array(audio[0].astype(mx.float32)),
            "video_t": sorted({round(float(v), 6) for v in row_t[tags_np == 0]}),
            "audio_t": sorted({round(float(v), 6) for v in row_t[tags_np == 2]}),
        })
        if self.zero:
            return mx.zeros(video.shape), mx.zeros(audio.shape)
        return self.dit(video, audio, text, table, indices, tags, positions, *rest, **kw)


def build(zero_velocity=False) -> tuple[MiniMaxH3Pipeline, Spy]:
    dit = MiniMaxH3DiT(tiny_config())
    rng = np.random.default_rng(99)
    flat = nn.utils.tree_flatten(dit.parameters())
    dit.update(nn.utils.tree_unflatten(
        [(k, mx.array((rng.standard_normal(v.shape) * 0.2).astype(np.float32)).astype(v.dtype)) for k, v in flat]
    ))
    video_cfg = SimpleNamespace(latent_channels=4, spatial_compression_ratio=16,
                                latents_mean=[0.1, -0.2, 0.3, 0.0], latents_std=[1.0, 2.0, 0.5, 1.5])
    audio_cfg = SimpleNamespace(latent_channels=8, sampling_rate=32000, hop_length=800,
                                latents_mean=[0.0] * 8, latents_std=[1.0] * 8)
    pipe = MiniMaxH3Pipeline(dit, FakeText(), SimpleNamespace(config=video_cfg), SimpleNamespace(config=audio_cfg),
                             PipelineConfig(sigma_shift_video=6.0, sigma_shift_audio=3.0))
    pipe._decode_video = lambda rows, f, h, w: np.array(rows.astype(mx.float32)).reshape(f, h // 2, w // 2, -1)
    pipe._decode_audio = lambda rows, n: np.array(rows.astype(mx.float32))
    spy = Spy(dit, zero_velocity)
    pipe.dit = spy
    return pipe, spy


# Shift-6 video / shift-3 audio Turbo grid at --steps 5: video t 0, .0526, .1429, .3333 and audio t
# 0, .1, .25, .5 (sigmas 1, .947, .857, .667 and 1, .9, .75, .5).
VIDEO_T = [0.0, 0.052632, 0.142857, 0.333333]
AUDIO_T = [0.0, 0.1, 0.25, 0.5]


def forwards(spy):
    return [(c["seq"], c["video_t"], c["audio_t"]) for c in spy.calls]


def test_split_schedule_runs_draft_then_full_canvas_on_grid_timesteps():
    for k in (1, 2, 3):
        pipe, spy = build()
        result = pipe("p", **TURBO, **DRAFT, draft_steps=k)
        expected = [(DRAFT_ROWS if i < k else FULL_ROWS, [VIDEO_T[i]], [AUDIO_T[i]]) for i in range(4)]
        assert forwards(spy) == expected, (k, forwards(spy))
        assert result.video.shape == (7, 2, 3, 16), result.video.shape  # decoded on the full canvas
        assert result.audio.shape == (74, 8)
    pipe, spy = build()
    pipe("p", **TURBO, **DRAFT)  # default: all but the last forward on the draft canvas
    assert [c["seq"] for c in spy.calls] == [DRAFT_ROWS] * 3 + [FULL_ROWS]


def test_refine_sigma_finishes_the_draft_then_refines_with_matched_or_held_audio():
    pipe, spy = build()
    pipe("p", **TURBO, **DRAFT, refine_sigma=0.5)
    # sigma 0.5 on the shift-6 grid is u = 1/7, which shift 3 maps to audio sigma 1/3 (t = 2/3)
    assert forwards(spy) == [(DRAFT_ROWS, [VIDEO_T[i]], [AUDIO_T[i]]) for i in range(4)] + [
        (FULL_ROWS, [0.5], [0.666667])
    ], forwards(spy)
    # On the device's shift-12 / shift-3 grid, `0.8` is the grid's own last sigma once snapped to
    # float32: the refine forward reuses the grid timesteps and the AdaLN table stays at 7 entries.
    pipe, spy = build()
    pipe.config = PipelineConfig(sigma_shift_video=12.0, sigma_shift_audio=3.0)
    pipe("p", **TURBO, **DRAFT, refine_sigma=0.8)
    assert spy.calls[-1]["table"] == 7 and forwards(spy)[-1] == (FULL_ROWS, [0.2], [0.5]), forwards(spy)
    pipe, spy = build()
    pipe("p", **TURBO, **DRAFT, refine_sigma=0.6, refine_steps=2, refine_audio="hold")
    assert forwards(spy)[4:] == [(FULL_ROWS, [0.4], [1.0]), (FULL_ROWS, [0.7], [1.0])], forwards(spy)


def test_audio_after_a_finished_draft_is_the_drafts_and_rides_along_renoised():
    outputs = {}
    for mode in ("renoise", "hold"):
        pipe, spy = build()
        outputs[mode] = pipe("p", **TURBO, **DRAFT, refine_sigma=0.5, refine_audio=mode).audio
        refine_audio_in = spy.calls[-1]["audio"]
        if mode == "hold":
            # clean: exactly the (bf16-cast) final draft audio
            assert np.array_equal(refine_audio_in, np.array(mx.array(outputs[mode]).astype(mx.bfloat16).astype(mx.float32)))
        else:
            assert not np.allclose(refine_audio_in, outputs[mode], atol=0.05)
    assert np.array_equal(outputs["renoise"], outputs["hold"])


def test_renoise_is_flow_interpolation_of_the_upsampled_draft_x0_with_a_normal_runs_noise():
    pipe, spy = build(zero_velocity=True)
    pipe("p", **TURBO)
    normal_noise = spy.calls[0]["video"]  # a normal run's first input is its full-canvas noise
    pipe, spy = build(zero_velocity=True)
    pipe("p", **TURBO, **DRAFT, draft_steps=3)
    # zero velocity: x0 = x_t, and every draft step keeps the draft noise, so x0 is the draft noise
    draft_x0 = mx.array(spy.calls[2]["video"])
    up = np.array(resize_video_rows(draft_x0, 7, 2, 4, 4, 6, 4, (1, 2, 2), "bilinear"))
    sigma = 0.6666667  # the schedule's fourth sigma, where the full canvas takes over
    expected = (1.0 - sigma) * up + sigma * normal_noise
    got = spy.calls[3]["video"]
    assert np.abs(got - expected).max() < 0.03, np.abs(got - expected).max()  # bf16 inputs
    wrong_sigma = 0.1428571 * up + 0.8571429 * normal_noise
    assert np.abs(got - wrong_sigma).max() > 0.1
    # the audio noise is a normal run's too: identical first audio input
    pipe2, spy2 = build(zero_velocity=True)
    pipe2("p", **TURBO)
    assert np.array_equal(spy.calls[0]["audio"], spy2.calls[0]["audio"])


def test_carried_noise_is_white_and_has_the_drafts_low_cosines():
    from minimax_h3_mlx.latent_resize import carry_noise, cosines
    from minimax_h3_mlx.packing import patchify_video_latents, unpatchify_video_tokens

    patch, size, small = (1, 2, 2), (30, 54), (20, 36)
    mx.random.seed(3)
    full, draft = (mx.random.normal((1, 8, 7, *s)) for s in (size, small))
    rows = carry_noise(*(patchify_video_latents(x, patch) for x in (full, draft)), 7, size, small, 8, patch)
    assert rows.dtype == full.dtype and rows.shape == patchify_video_latents(full, patch).shape
    got, full, draft = (np.array(x) for x in (unpatchify_video_tokens(rows, 7, *size, 8, patch), full, draft))

    def spectrum(x):
        h, w = x.shape[-2:]
        return cosines(h) @ x @ cosines(w).T
    a, b, c = spectrum(got), spectrum(full), spectrum(draft)
    assert np.abs(a[..., :20, :36] - c).max() < 1e-4                                    # the draft's
    b[..., :20, :36] = a[..., :20, :36]
    assert np.abs(a - b).max() < 1e-4                                                   # and nothing else changed
    assert abs(got.std() - 1) < 0.01 and abs(got.mean()) < 0.01
    assert all(abs(np.corrcoef(got.ravel(), np.roll(got, 1, axis).ravel())[0, 1]) < 0.01 for axis in (-1, -2))


def test_a_run_that_carries_the_noise_only_changes_the_refine():
    runs = []
    for more in ({}, dict(draft_carry_noise=False), dict(draft_carry_noise=True)):
        pipe, spy = build(zero_velocity=True)
        pipe("p", **TURBO, **DRAFT, draft_steps=3, **more)
        runs.append(spy.calls)
    plain, off, on = runs
    for i in range(3):
        assert np.array_equal(plain[i]["video"], on[i]["video"]) and np.array_equal(plain[i]["audio"], on[i]["audio"])
    assert np.array_equal(plain[3]["video"], off[3]["video"])
    assert not np.array_equal(plain[3]["video"], on[3]["video"]) and np.array_equal(plain[3]["audio"], on[3]["audio"])
    # zero velocity: the draft's x0 is its noise n, so with exact resampling the refine starts from (1 - sigma) up(n) + sigma n':
    # n' has n's low cosines, which leaves only one scale of n in them
    from minimax_h3_mlx.latent_resize import cosines
    from minimax_h3_mlx.packing import unpatchify_video_tokens

    pipe, spy = build(zero_velocity=True)
    pipe("p", **TURBO, **DRAFT, draft_steps=3, draft_carry_noise=True, draft_upsample="dct")
    low = lambda rows, h, w: (cosines(h, 2) @ np.array(unpatchify_video_tokens(mx.array(rows), 7, h, w, 4, (1, 2, 2))) @ cosines(w, 4).T)  # noqa: E731
    sigma, gain = 0.6666667, (4 * 6 / (2 * 4)) ** 0.5
    want = ((1 - sigma) * gain + sigma) * low(spy.calls[0]["video"], 2, 4)
    assert np.abs(low(spy.calls[3]["video"], 4, 6) - want).max() < 0.05  # bf16 inputs


def test_switches_off_matches_an_explicit_normal_run_and_validation():
    pipe, _ = build()
    a = pipe("p", **TURBO)
    pipe, _ = build()
    b = pipe("p", **TURBO, draft_height=None, draft_width=None)
    assert np.array_equal(a.video, b.video) and np.array_equal(a.audio, b.audio)
    pipe, _ = build()
    bad = [
        dict(draft_steps=2),  # no draft canvas
        dict(refine_sigma=0.5),
        dict(draft_carry_noise=True),
        dict(**DRAFT, draft_steps=4),  # leaves nothing for the full canvas
        dict(**DRAFT, draft_steps=0),
        dict(**DRAFT, refine_sigma=0.5, draft_steps=3),
        dict(**DRAFT, refine_sigma=1.0),
        dict(**DRAFT, draft_steps=2, refine_steps=1),
        dict(draft_height=48, draft_width=64),
        dict(**DRAFT, draft_upsample="area"),
        dict(**DRAFT, refine_audio="drop"),
        dict(**DRAFT, references=[{"kind": "audio", "waveform": np.zeros((2, 800), np.float32), "sample_rate": 32000}],
             audio_extra_steps=1),
        dict(**DRAFT, references=[{"kind": "audio", "waveform": np.zeros((2, 800), np.float32), "sample_rate": 32000}],
             refine_sigma=0.5),
        dict(**DRAFT, drive_audio=np.zeros((2, 800), np.float32), audio_extra_steps=1),
        dict(**DRAFT, motion_context={"frames": np.zeros((5, 64, 96, 3), np.uint8)}),
    ]
    for kwargs in bad:
        try:
            pipe("p", **TURBO, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    # A bad draft split is refused before the text encoder (and in low-memory mode the DiT) loads.
    pipe.text_encoder = None
    try:
        pipe("p", **TURBO, **DRAFT, draft_steps=4)
    except ValueError:
        pass
    else:
        raise AssertionError("draft_steps=4 on a 4-forward schedule must be refused")


def test_streamed_blocks_take_both_canvases_in_one_run():
    import tempfile

    from minimax_h3_mlx.streaming import load_streaming_dit
    from test_streaming_block import write_checkpoint

    pipe, spy = build()
    with tempfile.TemporaryDirectory() as directory:
        write_checkpoint(Path(directory), spy.dit, tiny_config(), quantized=False)  # before adaln is dropped
        resident = pipe("p", **TURBO, **DRAFT)
        streamed_pipe, streamed_spy = build()
        streamed_spy.dit, streamed_pipe._block_provider = load_streaming_dit(Path(directory), verbose=False)
        streamed = streamed_pipe("p", **TURBO, **DRAFT)
    assert [c["seq"] for c in streamed_spy.calls] == [DRAFT_ROWS] * 3 + [FULL_ROWS]
    assert np.array_equal(streamed.video, resident.video) and np.array_equal(streamed.audio, resident.audio)


class EagerLoRA:
    """Resident DiT plus a Turbo adapter, served the way the streamed provider serves it."""

    def __init__(self, model, adapter):
        self.model, self.adapter = model, adapter
        self.block_count = len(model.blocks)
        self.current_lora = None
        self.refiner_loras = adapter.load_refiners()
        self.final_lora = adapter.load_final() if hasattr(adapter, "load_final") else None

    def load_block(self, index, **kwargs):
        self.current_lora = self.adapter.load_block(index)
        return self.model.blocks[index]


def write_native_lora(root: Path, model) -> None:
    """A native MLX Turbo adapter directory for the tiny DiT: one shard per block / refiner / final."""
    import json

    shapes = dict(nn.utils.tree_flatten(model.parameters()))
    rng = np.random.default_rng(5)
    groups = {"block": [], "refiner": [], "final": []}
    targets = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
    for i in range(len(model.blocks)):
        groups["block"].append([f"blocks.{i}.{t}" for t in targets] + [f"blocks.{i}.adaln_proj.linear"])
    for i in range(len(model.token_refiner.blocks)):
        groups["refiner"].append([f"token_refiner.blocks.{i}.{t}" for t in targets])
    groups["final"].append(["final_layer.adaln_proj.linear"])
    (root / "shards").mkdir()
    weight_map, mapping = {}, []
    for family, entries in groups.items():
        for index, prefixes in enumerate(entries):
            arrays = {}
            for prefix in prefixes:
                out_dims, in_dims = shapes[f"{prefix}.weight"].shape
                rank = 2 if "adaln" in prefix else 4
                arrays[f"{prefix}.lora_A.weight"] = mx.array(rng.standard_normal((rank, in_dims)) * 0.05).astype(mx.bfloat16)
                arrays[f"{prefix}.lora_B.weight"] = mx.array(rng.standard_normal((out_dims, rank)) * 0.05).astype(mx.bfloat16)
            relative = f"shards/adapter-{family}-{index:03d}.safetensors"
            mx.save_safetensors(str(root / relative), arrays)
            for key, value in arrays.items():
                weight_map[key] = relative
                side_a = ".lora_A." in key
                mapping.append({"mlx_key": key, "shape": list(value.shape), "dtype": "BF16",
                                "rank": int(value.shape[0] if side_a else value.shape[-1])})
    (root / "adapter.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (root / "conversion_manifest.json").write_text(json.dumps({
        "format": "minimax-h3-mlx-native-turbo-lora-v1",
        "contract": {"alpha_policy": "alpha=rank", "runtime_multiplier": 1.0,
                     "all_source_tensors_consumed": True, "post_write_tensor_values_exact": True},
        "mapping": mapping,
    }))


def test_turbo_lora_file_and_native_dir_apply_on_both_canvases():
    """A PEFT-file and a native-directory Turbo adapter, streamed, match the resident reference at
    both canvases of one draft-then-refine run, and change its result."""
    import tempfile

    from minimax_h3_mlx.native_turbo_lora import NativeTurboLoRAProvider
    from minimax_h3_mlx.streaming import load_streaming_dit
    from minimax_h3_mlx.turbo_lora import TurboLoRAProvider
    from test_streaming_block import write_checkpoint
    from test_turbo_lora import write_lora

    cfg = tiny_config()
    pipe, spy = build()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "base").mkdir()
        write_checkpoint(root / "base", spy.dit, cfg, quantized=False)
        plain = pipe("p", **TURBO, **DRAFT).video  # resident, no adapter (drops adaln afterwards)
        mx.random.seed(11)
        write_lora(root / "turbo.safetensors", cfg)
        (root / "native").mkdir()
        write_native_lora(root / "native", build()[1].dit)
        cases = {
            "peft-file": (root / "turbo.safetensors", 8.0, lambda: TurboLoRAProvider(
                root / "turbo.safetensors", num_blocks=cfg.num_layers, num_refiner_blocks=cfg.token_refiner_num_layers,
                hidden_size=cfg.hidden_size, inner_dim=cfg.inner_dim, ffn_hidden_size=cfg.ffn_hidden_size, alpha=8.0)),
            "native-dir": (root / "native", None, lambda: NativeTurboLoRAProvider(
                root / "native", num_blocks=cfg.num_layers, num_refiner_blocks=cfg.token_refiner_num_layers)),
        }
        for name, (path, alpha, adapter) in cases.items():
            eager_pipe, eager_spy = build()
            eager_pipe._block_provider = EagerLoRA(eager_spy.dit, adapter())
            expected = eager_pipe("p", **TURBO, **DRAFT)
            streamed_pipe, streamed_spy = build()
            streamed_spy.dit, streamed_pipe._block_provider = load_streaming_dit(
                root / "base", turbo_lora_path=path, turbo_lora_alpha=alpha, verbose=False
            )
            got = streamed_pipe("p", **TURBO, **DRAFT)
            assert [c["seq"] for c in streamed_spy.calls] == [DRAFT_ROWS] * 3 + [FULL_ROWS], name
            assert np.array_equal(got.video, expected.video) and np.array_equal(got.audio, expected.audio), name
            assert not np.allclose(got.video, plain, atol=1e-3), name


# --- keyframes (I2V / FL2V) on both canvases -------------------------------------------------------------------

VISION = 3  # vision rows per keyframe that the fake text encoder adds (tagged video, as Qwen3-VL's are)
FULL_COND, DRAFT_COND = 6, 2  # keyframe rows per keyframe: one latent frame of each canvas


class FakeVisionText(FakeText):
    def encode(self, prompt, images=None, references=None):
        embeds, tags = super().encode(prompt)
        if not images:
            return embeds, tags
        n = VISION * len(images)
        vision = mx.array(np.random.default_rng(8).standard_normal((1, n, 32)).astype(np.float32)).astype(mx.bfloat16)
        return mx.concatenate([embeds, vision], axis=1), np.concatenate([tags, np.zeros(n, dtype=np.int64)])


def keyframe_build(zero_velocity=False):
    """The tiny pipeline with vision rows in the text and a VAE stand-in that records what it encodes."""

    pipe, spy = build(zero_velocity)
    pipe.text_encoder = FakeVisionText()
    encoded = []

    def encode(images, height, width):
        encoded.append((height, width, [image.size for image in images]))
        per_frame = (height // 32) * (width // 32)
        ramp = np.arange(per_frame * 16, dtype=np.float32).reshape(per_frame, 16) * 0.01
        rows = np.concatenate([
            ramp + np.asarray(image, dtype=np.float32).mean() / 255.0 + index for index, image in enumerate(images)
        ])
        encode.log.append((list(images), rows))  # the pictures handed to the VAE and the rows it returned
        return mx.array(rows)

    encode.log = []
    pipe._encode_keyframes = encode
    return pipe, spy, encoded


def keyframes():
    from PIL import Image

    return [Image.new("RGB", (120, 90), (200, 40, 40)), Image.new("RGB", (90, 120), (40, 40, 200))]


def gradient(width, height):
    """A keyframe whose pixels all differ, so a stretch and a cover-crop of it give different pictures."""
    from PIL import Image

    x = np.broadcast_to(np.linspace(0, 255, width, dtype=np.float32)[None, :], (height, width))
    y = np.broadcast_to(np.linspace(0, 255, height, dtype=np.float32)[:, None], (height, width))
    return Image.fromarray(np.stack([x, y, (x + y) / 2], axis=-1).astype(np.uint8))


def bf16(rows) -> np.ndarray:
    """``rows`` as the DiT receives them (bfloat16), back in float32 for comparison."""

    return np.array(mx.array(rows).astype(mx.bfloat16).astype(mx.float32))


def test_keyframes_ride_on_both_canvases_held_and_never_stepped():
    pipe, spy, encoded = keyframe_build()
    result = pipe("p", **TURBO, **DRAFT, draft_steps=2, images=keyframes(), keyframe_anchors=("first", "last"))
    # the full canvas takes the first keyframe stretched and the last cover-cropped; the draft canvas takes both
    # stretched from the full canvas's, as its clean estimate is stretched back
    assert encoded == [(64, 96, [(96, 64), (96, 64)]), (32, 64, [(64, 32), (64, 32)])]
    vision, full_cond, draft_cond = 2 * VISION, 2 * FULL_COND, 2 * DRAFT_COND
    assert [c["seq"] for c in spy.calls] == [DRAFT_ROWS + vision + draft_cond] * 2 + [FULL_ROWS + vision + full_cond] * 2
    for call, t in zip(spy.calls, VIDEO_T):  # keyframe rows at 0.999, generated (and vision) rows at the step's t
        assert call["video_t"] == sorted({round(t, 6), 0.999}), call["video_t"]
    draft_in = [c["video"][:draft_cond] for c in spy.calls[:2]]
    full_in = [c["video"][:full_cond] for c in spy.calls[2:]]
    assert np.array_equal(draft_in[0], draft_in[1]) and np.array_equal(full_in[0], full_in[1])  # held
    assert not np.array_equal(spy.calls[0]["video"][draft_cond:], spy.calls[1]["video"][draft_cond:])  # stepped
    # the full canvas's keyframe rows are a normal keyframe run's, the seed's first draw
    normal, normal_spy, _ = keyframe_build()
    expected = normal("p", **TURBO, images=keyframes(), keyframe_anchors=("first", "last"))
    assert np.array_equal(normal_spy.calls[0]["video"][:full_cond], full_in[0])
    assert result.video.shape == expected.video.shape == (7, 2, 3, 16) and result.audio.shape == (74, 8)
    assert not np.allclose(result.video, expected.video, atol=1e-3)


def test_draft_keyframes_are_the_full_canvas_keyframes_stretched():
    from PIL import Image

    from minimax_h3_mlx.packing import prepare_keyframe_image

    pipe, _, _ = keyframe_build()
    pipe("p", **TURBO, **DRAFT, draft_steps=2, images=[gradient(120, 90), gradient(90, 120)],
         keyframe_anchors=("first", "last"))
    (full, _), (draft, _) = pipe._encode_keyframes.log
    for index, (big, small) in enumerate(zip(full, draft)):
        assert big.size == (96, 64) and small.size == (64, 32), index
        stretched = np.asarray(big.resize((64, 32), Image.Resampling.LANCZOS))
        assert np.array_equal(np.asarray(small), stretched), index
        # the full canvas is 3:2 and the draft 2:1, so a cover-crop would give another picture
        assert not np.array_equal(stretched, np.asarray(prepare_keyframe_image(big, 32, 64, stretch=False))), index


def test_draft_keyframes_sit_at_0999_and_take_the_draw_after_the_draft_video_noise():
    from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

    pipe, spy, _ = keyframe_build()
    pipe("p", **TURBO, **DRAFT, draft_steps=2, images=keyframes(), keyframe_anchors=("first", "last"))
    (_, full_rows), (_, draft_rows) = pipe._encode_keyframes.log
    full_cond, draft_cond = 2 * FULL_COND, 2 * DRAFT_COND
    for call, n_cond, t in zip(spy.calls, [draft_cond] * 2 + [full_cond] * 2, VIDEO_T):
        rows = call["video_indices"]  # packed position of each video row, keyframe rows first
        assert np.all(call["row_t"][rows[:n_cond]] == np.float32(0.999)), call["seq"]
        assert np.allclose(call["row_t"][rows[n_cond:]], t, atol=1e-6), call["seq"]
    # the request's draws, in order: full-canvas keyframe noise, video, audio, draft video, draft keyframe noise
    mx.random.seed(TURBO["seed"])
    full_noise = mx.random.normal(full_rows.shape)
    for shape in ((1, 4, 7, 4, 6), (74, 8), (1, 4, 7, 2, 4)):
        mx.random.normal(shape)
    draft_noise = mx.random.normal(draft_rows.shape)
    scale_noise = MiniMaxH3Scheduler(shift=6.0).scale_noise
    want = bf16(scale_noise(mx.array(draft_rows), 0.999, draft_noise))
    assert np.array_equal(spy.calls[0]["video"][:draft_cond], want)
    assert not np.array_equal(want, bf16(draft_rows))  # the 0.999 noise survives the bfloat16 cast
    assert np.array_equal(spy.calls[2]["video"][:full_cond], bf16(scale_noise(mx.array(full_rows), 0.999, full_noise)))


def test_low_memory_keyframes_load_the_vae_encoder_alone_and_match_the_resident_run():
    import contextlib
    from unittest import mock

    import minimax_h3_mlx.load as load
    import minimax_h3_mlx.pipeline as pipeline_module
    import minimax_h3_mlx.streaming as streaming
    import minimax_h3_mlx.text_encoder as text_encoder

    request = dict(**TURBO, **DRAFT, draft_steps=2, images=keyframes(), keyframe_anchors=("first", "last"))
    resident, resident_spy, _ = keyframe_build()
    expected = resident("p", **request)
    pipe, spy, encoded = keyframe_build()
    pipe._low_memory, pipe._checkpoint_root, pipe.text_encoder = True, Path("/nonexistent-checkpoint"), None
    vae_loads = []
    with contextlib.ExitStack() as stack:
        for module, name, stand_in in (
            (load, "load_video_vae", lambda path, **kw: vae_loads.append(kw) or object()),
            (load, "load_audio_vae", lambda *a, **kw: object()),
            (pipeline_module, "_load_decode_video_vae", lambda *a, **kw: object()),
            (text_encoder, "MiniMaxH3TextEncoder", lambda *a, **kw: FakeVisionText()),
            (streaming, "load_streaming_dit", lambda *a, **kw: (spy, None)),
        ):
            stack.enter_context(mock.patch.object(module, name, stand_in))
        got = pipe("p", **request)
    assert vae_loads == [{"encoder_only": True}]  # one load, the encoder alone, for both canvases' keyframes
    assert [size for _, _, size in encoded] == [[(96, 64)] * 2, [(64, 32)] * 2]
    assert [c["seq"] for c in spy.calls] == [c["seq"] for c in resident_spy.calls]
    for ours, theirs in zip(spy.calls, resident_spy.calls):
        assert np.array_equal(ours["video"], theirs["video"]) and np.array_equal(ours["audio"], theirs["audio"])
    assert np.array_equal(got.video, expected.video) and np.array_equal(got.audio, expected.audio)


def test_keyframe_anchors_and_images_must_pair_up():
    for images, anchors in ((keyframes()[:1], ()), (None, ("first",)), (keyframes(), ("first",))):
        pipe, spy, _ = keyframe_build()
        try:
            pipe("p", **TURBO, images=images, keyframe_anchors=anchors)
        except ValueError as exc:
            assert "one keyframe anchor per image" in str(exc), exc
            assert not spy.calls
            continue
        raise AssertionError(f"expected a ValueError for {len(images or ())} images, anchors {anchors}")


def test_keyframe_refine_renoises_only_the_generated_rows_with_a_normal_keyframe_runs_noise():
    pipe, spy, _ = keyframe_build(zero_velocity=True)
    pipe("p", **TURBO, **DRAFT, draft_steps=3, images=keyframes()[:1], keyframe_anchors=("first",))
    normal, normal_spy, _ = keyframe_build(zero_velocity=True)
    normal("p", **TURBO, images=keyframes()[:1], keyframe_anchors=("first",))
    noise = normal_spy.calls[0]["video"][FULL_COND:]  # the generated rows of a normal keyframe run's first input
    draft_x0 = mx.array(spy.calls[2]["video"][DRAFT_COND:])  # zero velocity: x0 is the draft noise
    up = np.array(resize_video_rows(draft_x0, 7, 2, 4, 4, 6, 4, (1, 2, 2), "bilinear"))
    sigma = 0.6666667
    got = spy.calls[3]["video"]
    assert np.abs(got[FULL_COND:] - ((1.0 - sigma) * up + sigma * noise)).max() < 0.03  # bf16 inputs
    assert np.array_equal(got[:FULL_COND], normal_spy.calls[0]["video"][:FULL_COND])


def test_learned_enlargement_is_corrected_by_the_keyframes():
    """On the lowest cosines, by the ridge regression from the enlarged pictures to what they miss of the full-canvas ones."""
    from minimax_h3_mlx import latent_resize as resize

    rng = np.random.default_rng(5)

    def low(x):  # the picture made of the lowest cosines alone
        c = [resize.cosines(n) for n in x.shape[-2:]]
        kept = c[0] @ x @ c[1].T
        kept[..., int(x.shape[-2] / 8 + 0.5):, :] = 0
        kept[..., int(x.shape[-1] / 8 + 0.5):] = 0
        return c[0].T @ kept @ c[1]

    def expected(latents, pictures, enlarged):
        def rows(x):
            return np.concatenate([low(x).reshape(len(x), -1), np.ones((1, x[0].size))]).T

        a = rows(enlarged)
        ridge = np.diag([0.2 * pictures[0].size] * len(pictures) + [1.0])
        fit = np.linalg.solve(a.T @ a + ridge, a.T @ low(pictures - enlarged).reshape(len(pictures), -1).T)
        return latents + (rows(latents) @ fit).T.reshape(latents.shape)

    latents, made = rng.standard_normal((4, 5, 30, 54)), rng.standard_normal((4, 2, 30, 54)) + 0.5
    true = made + 0.3 * np.roll(made, 1, axis=0) + 0.2 + 0.1 * rng.standard_normal(made.shape)
    got = np.array(resize.correct_lowest(*(mx.array(x.astype(np.float32))[None] for x in (latents, true, made))))[0]
    assert np.abs(got - expected(latents, true, made)).max() < 1e-4
    same = np.array(resize.correct_lowest(*(mx.array(x.astype(np.float32))[None] for x in (latents, made, made))))[0]
    assert np.array_equal(same, latents.astype(np.float32))  # nothing missed, nothing added

    shipped, table = resize.learned_tables, rng.standard_normal((3, 3, 9 * 4 + 1, 4)).astype(np.float32) * 0.2
    try:
        resize.learned_tables = lambda: {"2:3": table}
        canvas = dict(TURBO, height=96, width=192)
        for images, anchors in ((keyframes(), ("first", "last")), (keyframes()[:1], ("first",)), (None, ())):
            pipe, spy, _ = keyframe_build(zero_velocity=True)
            pipe("p", **canvas, draft_height=64, draft_width=128, draft_steps=3, draft_upsample="learned", images=images,
                 keyframe_anchors=anchors)
            normal, normal_spy, _ = keyframe_build(zero_velocity=True)
            normal("p", **canvas, images=images, keyframe_anchors=anchors)
            n = len(anchors)
            up = [np.array(unpatchify_video_tokens(resize_video_rows(mx.array(rows), count, 4, 8, 6, 12, 4, (1, 2, 2), "learned"),
                                                   count, 6, 12, 4, (1, 2, 2)))[0].astype(np.float64)
                  for rows, count in ((spy.calls[2]["video"][8 * n:], 7), (spy.calls[2]["video"][:8 * n], n)) if count]
            if n:
                pictures = np.array(unpatchify_video_tokens(mx.array(spy.calls[3]["video"][:18 * n]), n, 6, 12, 4, (1, 2, 2)))[0]
                corrected = expected(up[0], pictures.astype(np.float64), up[1])
                assert np.abs(corrected - up[0]).max() > 0.05
                up[0] = corrected
            up = np.array(patchify_video_latents(mx.array(up[0].astype(np.float32))[None], (1, 2, 2)))
            sigma = 0.6666667
            assert np.abs(spy.calls[3]["video"][18 * n:] - ((1 - sigma) * up + sigma * normal_spy.calls[0]["video"][18 * n:])).max() < 0.03
        pipe, spy, _ = keyframe_build()
        wide = {k: v for k, v in TURBO.items() if k not in ("height", "width")}  # 1344x768, from the aspect alone
        for draft in ((256, 448), (512, 512)):
            try:
                pipe("p", **wide, aspect=(16, 9), draft_height=draft[0], draft_width=draft[1], draft_upsample="learned")
            except ValueError as e:
                assert "2/3" in str(e) and not spy.calls
            else:
                raise AssertionError(f"no table fits a draft of {draft}")
    finally:
        resize.learned_tables = shipped


def test_keyframe_audio_extra_forwards_with_and_without_video():
    for context, extra_seq in (("none", 9 + VISION + 74), ("draft", DRAFT_ROWS + VISION + DRAFT_COND)):
        pipe, spy, _ = keyframe_build()
        pipe("p", **TURBO, **DRAFT, draft_steps=1, audio_extra_steps=1, audio_extra_context=context,
             images=keyframes()[:1], keyframe_anchors=("first",))
        seqs = [c["seq"] for c in spy.calls]
        assert seqs == [DRAFT_ROWS + VISION + DRAFT_COND, extra_seq] + [FULL_ROWS + VISION + FULL_COND] * 3, seqs
        extra = spy.calls[1]
        if context == "none":  # text (with its vision rows) + audio: no keyframe rows, no video rows
            assert extra["video"].shape[0] == 0 and extra["video_t"] == [round(VIDEO_T[1], 6)]
        else:
            assert np.array_equal(extra["video"][:DRAFT_COND], spy.calls[0]["video"][:DRAFT_COND])


# --- references (Ref2VA) next to both canvases -----------------------------------------------------------------

REF_VIDEO, REF_AUDIO = 4, 6  # rows of one 64x64 picture and of three audio latents


def reference_build():
    """The tiny pipeline with one encoded picture and one encoded sound as its references, and a recording's rows."""
    from minimax_h3_mlx.packing import ReferenceBlock

    pipe, spy = build()
    rng = np.random.default_rng(5)
    picture, sound, recording = (mx.array(rng.standard_normal(shape).astype(np.float32)) for shape in
                                 ((REF_VIDEO, 16), (REF_AUDIO, 8), (74, 8)))
    pipe._encode_conditions = lambda *_: (picture, sound, [
        ReferenceBlock("image", latent_height=4, latent_width=4), ReferenceBlock("audio", num_audio_latents=3)])
    pipe._encode_drive_audio = lambda *_: recording
    return pipe, spy, np.array(sound), np.array(recording)


def references():
    from PIL import Image

    return [{"kind": "image", "image": Image.new("RGB", (64, 64), (200, 40, 40))},
            {"kind": "audio", "waveform": np.zeros((2, 2400), np.float32), "sample_rate": 32000}]


def test_references_ride_next_to_both_canvases_held_and_never_stepped():
    pipe, spy, sound, _ = reference_build()
    result = pipe("p", **TURBO, **DRAFT, draft_steps=2, references=references())
    more = REF_VIDEO + REF_AUDIO
    assert [c["seq"] for c in spy.calls] == [DRAFT_ROWS + more] * 2 + [FULL_ROWS + more] * 2
    for call, t, at in zip(spy.calls, VIDEO_T, AUDIO_T):
        assert call["video_t"] == sorted({round(t, 6), 0.999}) and call["audio_t"] == sorted({round(at, 6), 1.0})
        assert np.array_equal(call["video"][:REF_VIDEO], spy.calls[0]["video"][:REF_VIDEO])  # the same rows on both canvases
        assert np.array_equal(call["audio"][:REF_AUDIO], bf16(sound))
    for before, after in zip(spy.calls, spy.calls[1:]):
        assert not np.array_equal(before["audio"][REF_AUDIO:], after["audio"][REF_AUDIO:])
    assert result.video.shape == (7, 2, 3, 16) and result.audio.shape == (74, 8)


def test_a_draft_of_the_clips_own_size_is_the_normal_run():
    """One forward from pure noise, taken back to the next level with that noise, is the ordinary step: with the same noise
    for both canvases the whole run is the same, with references, with a recording as the sound, and with neither."""
    draw = mx.random.normal
    mx.random.normal = lambda shape=(), *_, **__: mx.array(
        np.random.default_rng([int(n) for n in shape]).standard_normal(shape).astype(np.float32))
    try:
        for kw in ({}, dict(references=references()), dict(drive_audio=np.zeros((2, 2400), np.float32)),
                   dict(references=references(), drive_audio=np.zeros((2, 2400), np.float32))):
            runs = []
            for draft in ({}, dict(draft_height=64, draft_width=96, draft_steps=1)):
                pipe, spy, _, recording = reference_build()
                runs.append(pipe("p", **TURBO, **draft, **kw))
                assert len(spy.calls) == 4 and {c["seq"] for c in spy.calls} == {
                    FULL_ROWS + (REF_VIDEO + REF_AUDIO if "references" in kw else 0)}
            assert np.abs(runs[0].video - runs[1].video).max() < 1e-4, kw.keys()
            assert np.abs(runs[0].audio - runs[1].audio).max() < 1e-4, kw.keys()
            if "drive_audio" in kw:
                assert np.array_equal(runs[1].audio, recording), "the recording is never stepped"
    finally:
        mx.random.normal = draw


def test_resize_matches_pil_and_keeps_invariants():
    from PIL import Image

    rng = np.random.default_rng(0)
    img = rng.standard_normal((22, 38)).astype(np.float32)
    for kernel, pil in (("bilinear", Image.BILINEAR), ("bicubic", Image.BICUBIC), ("lanczos3", Image.LANCZOS)):
        for out_h, out_w in ((30, 54), (20, 36), (11, 19)):
            ref = np.asarray(Image.fromarray(img, mode="F").resize((out_w, out_h), pil))
            mine = resize_weights(22, out_h, kernel) @ img @ resize_weights(38, out_w, kernel).T
            assert np.abs(ref - mine).max() < 1e-5, (kernel, out_h, out_w)
    latents = mx.array(rng.standard_normal((1, 3, 2, 22, 38)).astype(np.float32))
    assert resize_video_latents(latents, 30, 54).shape == (1, 3, 2, 30, 54)
    assert mx.array_equal(resize_video_latents(latents, 22, 38), latents)
    for kernel in ("bilinear", "dct"):
        assert float(mx.abs(resize_video_latents(mx.full((1, 2, 2, 22, 38), 2.5), 30, 54, kernel) - 2.5).max()) < 1e-5
    # dct: a cosine keeps its height at every size, and going up and back changes nothing
    wave = lambda n: np.cos(np.pi * 3 * (np.arange(n) + 0.5) / n)  # noqa: E731
    assert np.abs(resize_weights(22, 30, "dct") @ wave(22) - wave(30)).max() < 1e-6
    assert np.abs(resize_weights(30, 22, "dct") @ wave(30) - wave(22)).max() < 1e-6
    assert np.abs(resize_weights(30, 22, "dct") @ resize_weights(22, 30, "dct") - np.eye(22)).max() < 1e-6


def test_places_are_where_the_centres_fall():
    from fractions import Fraction

    from minimax_h3_mlx.latent_resize import places

    for ratio, sizes in (("2:3", ((36, 54), (20, 30), (54, 80), (30, 44), (26, 40))), ("1:2", ((22, 44), (26, 54))), ("3:4", ((40, 54), (22, 30)))):
        small, large = map(int, ratio.split(":"))
        first = min(Fraction((2 * i + 1) * small, 2 * large) % 1 for i in range(large))
        for n, m in sizes:
            (cell, place, share), (after, next_place, next_share) = places(ratio, n, m)
            assert np.allclose(share + next_share, 1) and (share >= 0).all() and (next_share >= 0).all()
            where = [(c + float(first) + p / large) * s + (d + float(first) + q / large) * t
                     for c, p, s, d, q, t in zip(cell, place, share, after, next_place, next_share)]
            assert np.allclose(where, (2 * np.arange(m) + 1) * n / (2 * m), atol=1e-5), (ratio, n, m)
            if Fraction(n, m) == Fraction(small, large):
                assert not next_share.any() and set(place) == set(range(large))


def test_learned_enlarger_reads_what_the_fit_wrote():
    from importlib.util import module_from_spec, spec_from_file_location

    from minimax_h3_mlx import latent_resize as resize

    spec = spec_from_file_location("fit_latent_enlarge", ROOT / "scripts/fit_latent_enlarge.py")
    fit = module_from_spec(spec)
    spec.loader.exec_module(fit)
    rng = np.random.default_rng(1)
    channels, cells, shipped = 3, 3, resize.learned_tables
    try:
        for name, (h, w), (high, wide) in (("2:3", (4, 6), (6, 9)), ("2:3", (30, 20), (46, 30)), ("1:2", (4, 6), (8, 12)),
                                           ("1:2", (22, 28), (44, 58)), ("2:3", (30, 54), (44, 80))):
            small, n = rng.standard_normal((channels, 2, h, w)).astype(np.float32), int(name.split(":")[1])
            table = rng.standard_normal((n, n, cells * cells * channels + 1, channels)).astype(np.float32)
            resize.learned_tables = lambda: {name: table}  # noqa: B023
            expected = np.full((channels, 2, high, wide), np.nan)
            for lines, columns, parts in fit.groups(name, (high, wide), small, cells):
                y = sum(share * (x @ table[a]) for a, share, x in parts)
                expected[np.ix_(range(channels), range(2), lines, columns)] = y.T.reshape(channels, 2, len(lines), len(columns))
            got = np.array(resize.enlarge_learned(mx.array(small)[None], high, wide))[0]
            assert got.shape == expected.shape and np.abs(got - expected).max() < 1e-4, (name, h, w, high, wide)
            # its lowest cosines are in the middle between the table's and those of the small latents, the others the table's
            both = np.array(resize_video_latents(mx.array(small)[None], high, wide, "learned"))[0]
            plain = np.array(resize_video_latents(mx.array(small)[None], high, wide, "dct"))[0]
            made, table_made, plain = (resize.cosines(high) @ x @ resize.cosines(wide).T for x in (both, got, plain))
            lowest = np.zeros((high, wide), bool)
            lowest[: int(high / 8 + 0.5), : int(wide / 8 + 0.5)] = True
            assert np.abs(made - np.where(lowest, (table_made + plain) / 2, table_made)).max() < 1e-3, (name, h, w, high, wide)
    finally:
        resize.learned_tables = shipped


def test_the_fit_finds_the_table_the_clips_were_made_with():
    """Clips whose large latents are a known table's enlargement of their small ones; a held-out clip follows another table."""
    import base64
    import io
    import tempfile
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from types import SimpleNamespace

    from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD

    spec = spec_from_file_location("fit_latent_enlarge", ROOT / "scripts/fit_latent_enlarge.py")
    fit = module_from_spec(spec)
    spec.loader.exec_module(fit)
    rng, channels = np.random.default_rng(2), 2
    truth, other = (rng.standard_normal((3, 3, channels + 1, channels)).astype(np.float32) for _ in range(2))
    drafts = {(480, 288): (320, 192), (704, 480): (480, 320), (480, 704): (320, 480), (288, 480): (192, 320)}  # 2/3, and near it

    def encode(x):  # the clip's number is the brightness of its frames
        height, width = x.shape[-2:]
        number = round(float((x[0, 0, 0, 0, 0] * PIXEL_STD[0] + PIXEL_MEAN[0]) * 255))
        full = (width, height) in drafts
        w, h = drafts[width, height] if full else (width, height)
        small = np.random.default_rng([number, h, w]).standard_normal((channels, 2, h // 16, w // 16)).astype(np.float32)
        if not full:
            return mx.array(small)[None]
        out = np.empty((channels, 2, height // 16, width // 16), np.float32)
        for lines, columns, parts in fit.groups("2:3", out.shape[2:], small, 1):
            y = sum(share * (v @ (other if number == 99 else truth)[a]) for a, share, v in parts)
            out[np.ix_(range(channels), range(2), lines, columns)] = y.T.reshape(channels, 2, len(lines), len(columns))
        return mx.array(out)[None]

    def run(command, **_):  # ffmpeg: a head, or frames of one colour
        name = Path(command[command.index("-i") + 1]).stem
        if "-vf" not in command:
            size = "960x1408" if int(name[1:]) % 2 else "1408x960"
            size = "640x416" if name == "c97" else size  # too small for either canvas: never read
            return SimpleNamespace(stderr=f"Duration: 00:00:05.00, start\nVideo: h264, yuv420p, {size}, 24 fps")
        assert name != "c97"
        w, h = map(int, command[command.index("-vf") + 1].removeprefix("crop=").split(":"))
        assert min(w, h) > 700  # a clip much larger than the canvases, shrunk to both
        return SimpleNamespace(returncode=0, stdout=bytes([int(name[1:])]) * (5 * w * h * 3))

    fit.load_video_vae = lambda *_, **__: SimpleNamespace(encode=encode, config=SimpleNamespace(
        latent_channels=channels, latents_mean=[0.0] * channels, latents_std=[1.0] * channels))
    fit.subprocess = SimpleNamespace(run=run)
    with tempfile.TemporaryDirectory() as folder:
        clips = [f"{folder}/c{n}.mp4" for n in (1, 2, 3, 4, 5, 6, 97, 99)]
        for clip in clips:
            Path(clip).write_bytes(b"clip")
        out = Path(folder) / "table.npz.b64"
        command = ["vae", str(out), "--table", "2:3=480x288:320x192,704x480:480x320", "--hold-out", "^c9", "--cells", "1",
                   "--frames", "5", "--ridge", "1e-6", "--cache", f"{folder}/kept", "--", *clips]
        for _ in range(2):  # the second time from the kept latents
            assert fit.main(command) == 0
            table = np.load(io.BytesIO(base64.b64decode(out.read_bytes())))["2:3"]
            assert np.abs(table - truth).max() < 3e-3
            fit.load_video_vae = lambda *_, **__: SimpleNamespace(encode=None, config=SimpleNamespace(
                latent_channels=channels, latents_mean=[0.0] * channels, latents_std=[1.0] * channels))
    for wrong in (["--cells", "2"], ["--table", "2:3=864x480:448x256"]):
        try:
            fit.main(["vae", "out", *wrong, "--", "c.mp4"])
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError(f"expected a parser error for {wrong}")


def test_learned_enlarger_covers_the_usual_canvases():
    from minimax_h3_mlx.latent_resize import learned_ratio, learned_tables

    even = np.array([  # the latents in the middle of an even area of two clips, a dark one and a bright one
        [1.8, 0.2, -2.5, 1.0, -0.2, -0.6, -0.8, 1.1, 0.7, -2.2, 0, -0.7, 0.4, 0.2, -0.6, 0.4, -0.5, 0.7, 0.4, 0.9, -0.6, -0.4, 0.1, -1.8],
        [0, 1.7, 0.7, -1.3, 1.4, 0.2, -1.6, -1.9, 1, 0.8, -1.9, 0.6, 0.4, 0.1, 0, 0.3, -0.4, 1.2, 0.8, -0.8, 0.7, 1.7, -1.0, -1.4],
    ], np.float32)
    for name, table in learned_tables().items():
        n, tried = int(name.split(":")[1]), 0
        assert table.shape[:2] == (n, n) and table.shape[2] % 24 == 1 and table.shape[3] == 24 and np.isfinite(table).all()
        assert (np.abs(table).max(axis=(2, 3)) > 0.1).all()  # a matrix no clip was fitted to would be zero
        for full in ((864, 480), (480, 480), (640, 480), (1152, 480), (1280, 704), (704, 704), (960, 704), (864, 704)):
            small, large = map(int, name.split(":"))
            draft = tuple(int(v / 32 * small / large + 0.5) * 32 for v in full)
            if any(abs(d / f * large / small - 1) > 0.05 for d, f in zip(draft, full)):
                continue
            assert learned_ratio(draft, full) == learned_ratio(draft[::-1], full[::-1]) == name
            h, w, high, wide = draft[1] // 16, draft[0] // 16, full[1] // 16, full[0] // 16
            areas = mx.broadcast_to(mx.array(even.T)[None, :, :, None, None], (1, 24, 2, h, w))
            up = np.array(resize_video_latents(areas, high, wide, "learned"))[0]
            assert (up - up.mean((2, 3), keepdims=True)).std((0, 2, 3)).max() < 0.15, (name, full)  # an even area stays even
            assert np.sqrt(((up.mean((2, 3)) - even.T) ** 2).mean(0)).max() < 0.6, (name, full)  # and roughly its colour
            tried += 1
        assert tried >= 4
    latents = mx.zeros((1, 24, 1, 20, 36))
    assert mx.array_equal(resize_video_latents(latents, 20, 36, "learned"), latents)
    for draft, full in (((28, 16), (54, 30)), ((36, 20), (54, 40)), ((54, 30), (36, 20))):
        try:
            learned_ratio(draft, full)
        except ValueError as e:
            assert "2/3" in str(e)
        else:
            raise AssertionError(f"no table fits {draft} -> {full}")


def test_cli_flags_default_off_and_reach_the_pipeline_arguments():
    from minimax_h3_mlx.generate_cli import _picture_draft_note, parse_args

    base = ["p", "--checkpoint", "ckpt", "--steps", "5"]
    off = parse_args(base, env={})
    assert off.draft_resolution is None and off.draft_steps is None and off.refine_sigma is None
    on = parse_args(base + ["--draft-resolution", "608x352", "--draft-steps", "3", "--draft-upsample", "bilinear"], env={})
    assert on.draft_resolution == (608, 352) and on.draft_steps == 3 and on.draft_upsample == "bilinear"
    keyframes = parse_args(base + ["--draft-resolution", "608x352", "--image", "x.png", "--anchor", "first"], env={})
    assert keyframes.draft_resolution == (608, 352) and keyframes.image == ["x.png"]
    picture = ["--resolution", "864x480", "--image", "x.png", "--anchor", "first", "--draft-resolution"]
    for more, noted in ((["576x320"], True), (["576x320", "--draft-upsample", "learned"], False), (["864x480"], False)):
        assert bool(_picture_draft_note(parse_args(base + picture + more, env={}))) is noted
    assert _picture_draft_note(on) is None
    assert off.draft_carry_noise is False
    carried = parse_args(base + ["--draft-resolution", "608x352", "--draft-upsample", "dct", "--draft-carry-noise"], env={})
    assert carried.draft_carry_noise is True and carried.draft_upsample == "dct"
    referred = parse_args(base + ["--draft-resolution", "608x352", "--ref-image", "x.png", "--drive-audio", "x.wav", "-o", "x.mp4"],
                          env={})
    assert referred.draft_resolution == (608, 352) and referred.drive_audio == "x.wav"
    for canvas, draft in ((["--resolution", "864x480"], "576x320"), ([], "896x512"), (["--aspect", "9", "16"], "512x896")):
        learned = parse_args(base + [*canvas, "--draft-resolution", draft, "--draft-upsample", "learned"], env={})
        assert learned.draft_upsample == "learned"
    for extra in (["--draft-steps", "3"], ["--draft-carry-noise"], ["--draft-resolution", "600x352"],
                  ["--draft-resolution", "608x352", "--block-cache"],
                  ["--draft-resolution", "608x352", "--ref-image", "x.png", "--audio-extra-steps", "1"],
                  ["--draft-resolution", "608x352", "--ref-image", "x.png", "--refine-sigma", "0.8"],
                  ["--draft-resolution", "608x352", "--drive-audio", "x.wav", "-o", "x.mp4", "--audio-extra-steps", "1"],
                  ["--draft-resolution", "608x352", "--context-video", "x.mp4"],
                  ["--resolution", "864x480", "--draft-resolution", "448x256", "--draft-upsample", "learned"],
                  ["--draft-resolution", "576x320", "--draft-upsample", "learned"],
                  ["--draft-resolution", "608x352", "--refine-sigma", "1.5"]):
        try:
            parse_args(base + extra, env={})
        except SystemExit:
            continue
        raise AssertionError(f"expected a parser error for {extra}")


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
