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
        dict(**DRAFT, draft_steps=4),  # leaves nothing for the full canvas
        dict(**DRAFT, draft_steps=0),
        dict(**DRAFT, refine_sigma=0.5, draft_steps=3),
        dict(**DRAFT, refine_sigma=1.0),
        dict(**DRAFT, draft_steps=2, refine_steps=1),
        dict(draft_height=48, draft_width=64),
        dict(**DRAFT, draft_upsample="area"),
        dict(**DRAFT, refine_audio="drop"),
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
    assert float(mx.abs(resize_video_latents(mx.full((1, 2, 2, 22, 38), 2.5), 30, 54) - 2.5).max()) < 1e-5


def test_cli_flags_default_off_and_reach_the_pipeline_arguments():
    from minimax_h3_mlx.generate_cli import parse_args

    base = ["p", "--checkpoint", "ckpt", "--steps", "5"]
    off = parse_args(base, env={})
    assert off.draft_resolution is None and off.draft_steps is None and off.refine_sigma is None
    on = parse_args(base + ["--draft-resolution", "608x352", "--draft-steps", "3", "--draft-upsample", "bilinear"], env={})
    assert on.draft_resolution == (608, 352) and on.draft_steps == 3 and on.draft_upsample == "bilinear"
    for extra in (["--draft-steps", "3"], ["--draft-resolution", "600x352"],
                  ["--draft-resolution", "608x352", "--block-cache"],
                  ["--draft-resolution", "608x352", "--image", "x.png", "--anchor", "first"],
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
