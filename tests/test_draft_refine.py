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
        dict(**DRAFT, references=[{"kind": "audio", "waveform": np.zeros((2, 800), np.float32), "sample_rate": 32000}]),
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


def test_cli_flags_default_off_and_reach_the_pipeline_arguments():
    from minimax_h3_mlx.generate_cli import parse_args

    base = ["p", "--checkpoint", "ckpt", "--steps", "5"]
    off = parse_args(base, env={})
    assert off.draft_resolution is None and off.draft_steps is None and off.refine_sigma is None
    on = parse_args(base + ["--draft-resolution", "608x352", "--draft-steps", "3", "--draft-upsample", "bilinear"], env={})
    assert on.draft_resolution == (608, 352) and on.draft_steps == 3 and on.draft_upsample == "bilinear"
    keyframes = parse_args(base + ["--draft-resolution", "608x352", "--image", "x.png", "--anchor", "first"], env={})
    assert keyframes.draft_resolution == (608, 352) and keyframes.image == ["x.png"]
    assert off.draft_carry_noise is False
    carried = parse_args(base + ["--draft-resolution", "608x352", "--draft-upsample", "dct", "--draft-carry-noise"], env={})
    assert carried.draft_carry_noise is True and carried.draft_upsample == "dct"
    for extra in (["--draft-steps", "3"], ["--draft-carry-noise"], ["--draft-resolution", "600x352"],
                  ["--draft-resolution", "608x352", "--block-cache"],
                  ["--draft-resolution", "608x352", "--ref-image", "x.png"],
                  ["--draft-resolution", "608x352", "--context-video", "x.mp4"],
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
