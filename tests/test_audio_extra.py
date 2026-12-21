"""CPU tests for ``--audio-extra-steps``: schedules, canvas per forward, K=0 identity, tiny DiT.

No weights needed. The baseline engine (the commit just before ``--audio-extra-steps`` was added) is
exported next to the tests as the package ``minimax_h3_mlx_base_<commit>``, so K=0 is compared against the engine
without the feature. Those tests skip when that commit is not in the checkout (a shallow clone or a
source export).
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import tarfile
import io
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

# "DiT with a Turbo LoRA: fused LoRA-aware kernels, W8A8 prefetch, bounded buffer cache (all off)", the parent
# of the commit that added --audio-extra-steps.
BASE_COMMIT = "e4ec1c43cdc2f847c540ebb63d6c87ede944f8e8"


@pytest.fixture(scope="session")
def base(tmp_path_factory):
    out = tmp_path_factory.mktemp("base")
    try:
        blob = subprocess.run(
            ["git", "-C", str(ROOT), "archive", BASE_COMMIT, "minimax_h3_mlx"], check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"baseline commit {BASE_COMMIT[:7]} is not in this checkout (shallow clone or source export)")
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(out, filter="data")
    # a package name per baseline commit: test_audio_jobs exports another baseline, and one shared name would make
    # whichever module runs second import the first one's code from sys.modules
    name = f"minimax_h3_mlx_base_{BASE_COMMIT[:7]}"
    (out / "minimax_h3_mlx").rename(out / name)
    sys.path.insert(0, str(out))
    base_pipeline = importlib.import_module(f"{name}.pipeline")
    base_dit = importlib.import_module(f"{name}.dit")
    base_packing = importlib.import_module(f"{name}.packing")

    return SimpleNamespace(pipeline=base_pipeline, dit=base_dit, packing=base_packing)


from minimax_h3_mlx import pipeline as new_pipeline  # noqa: E402
from minimax_h3_mlx.config import DiTConfig, PipelineConfig  # noqa: E402
from minimax_h3_mlx.packing import build_packed_sequence  # noqa: E402
from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler  # noqa: E402

PATCH = (1, 2, 2)
CHANNELS = 24  # video latent channels -> 96 features per row


def bare_pipe(module, sv, sa, dit=None):
    pipe = object.__new__(module.MiniMaxH3Pipeline)
    pipe.config = PipelineConfig(sigma_shift_video=sv, sigma_shift_audio=sa)
    pipe._video_config = SimpleNamespace(latent_channels=CHANNELS)
    pipe._dit_config = SimpleNamespace(patch_size=PATCH)
    pipe._cache = None
    pipe._block_provider = None
    pipe._memory_pressure_guard = False
    pipe.dit = dit
    return pipe


def shifted(n, s):
    """Independent float64 reference of the shifted grid's sigmas (without the terminal 0)."""
    u = np.linspace(1.0, 0.0, n)[:-1]
    return s * u / (1.0 + (s - 1.0) * u)


# ------------------------------------------------------------------------------------------------
# 1. Schedules


SHIFTS = [6.0, 12.0, 16.0]


@pytest.mark.parametrize("steps", [3, 4])
@pytest.mark.parametrize("sv", SHIFTS)
@pytest.mark.parametrize("sa", SHIFTS)
def test_k0_schedule_identical_to_base(base, steps, sv, sa):
    old = bare_pipe(base.pipeline, sv, sa)._draft_refine_schedule(steps, None, None, None, "renoise")
    new = bare_pipe(new_pipeline, sv, sa)._draft_refine_schedule(steps, None, None, None, "renoise", 0)
    assert len(old) == 5 and len(new) == 6 and new[5] == []
    assert old[3] == new[3] and old[4] == new[4] and new[2] is None
    assert old[0].sigmas.tolist() == new[0].sigmas.tolist()
    assert old[1].sigmas.tolist() == new[1].sigmas.tolist()
    assert old[1].timesteps.tolist() == new[1].timesteps.tolist()


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("steps", [3, 4])
@pytest.mark.parametrize("sv", SHIFTS)
@pytest.mark.parametrize("sa", SHIFTS)
def test_extra_schedule_per_forward(k, steps, sv, sa):
    pipe = bare_pipe(new_pipeline, sv, sa)
    video_sched, audio_sched, refine_sched, draft_ts, refine_ts, extra_ts = pipe._draft_refine_schedule(
        steps, None, None, None, "renoise", k
    )
    n = steps - 1
    assert refine_sched is None
    assert (len(draft_ts), len(extra_ts), len(refine_ts)) == (n - 1, k, 1)
    # video: exactly the K=0 timesteps; the extra forwards hold the first refine timestep
    video_plain = MiniMaxH3Scheduler(sv)
    video_plain.set_timesteps(steps)
    vts = video_plain.timesteps.tolist()
    assert [t for t, _ in draft_ts] + [t for t, _ in refine_ts] == vts
    assert all(t == refine_ts[0][0] for t, _ in extra_ts)
    assert video_sched.sigmas.tolist() == video_plain.sigmas.tolist()
    # audio: one (steps + k)-sigma grid walked in order across draft -> extra -> refine
    audio_plain = MiniMaxH3Scheduler(sa)
    audio_plain.set_timesteps(steps + k)
    ats = [a for _, a in draft_ts] + [a for _, a in extra_ts] + [a for _, a in refine_ts]
    assert ats == audio_plain.timesteps.tolist()
    assert audio_sched.sigmas.tolist() == audio_plain.sigmas.tolist()
    np.testing.assert_allclose(1.0 - np.array(ats), shifted(steps + k, sa), atol=2e-7)
    np.testing.assert_allclose(1.0 - np.array(vts), shifted(steps, sv), atol=2e-7)


def test_extra_rejects_refine_sigma_and_negative():
    pipe = bare_pipe(new_pipeline, 12.0, 6.0)
    with pytest.raises(ValueError, match="refine_sigma"):
        pipe._draft_refine_schedule(3, 3, 0.8, None, "renoise", 1)
    with pytest.raises(ValueError, match=">= 0"):
        pipe._draft_refine_schedule(3, None, None, None, "renoise", -1)
    # refine_sigma mode with K=0 still returns the (now 6-long) tuple
    out = pipe._draft_refine_schedule(3, 2, 0.8, None, "renoise", 0)
    assert len(out) == 6 and out[5] == []


def v1_table(k):
    """Per-forward (canvas, video sigma, audio sigma) for the V1 shape: --steps 3, shifts 12 / 6."""
    pipe = bare_pipe(new_pipeline, 12.0, 6.0)
    _, _, _, draft_ts, refine_ts, extra_ts = pipe._draft_refine_schedule(3, None, None, None, "renoise", k)
    rows = [("draft", t, a) for t, a in draft_ts] + [("extra", t, a) for t, a in extra_ts]
    rows += [("full", t, a) for t, a in refine_ts]
    return [(c, float(np.float32(1) - np.float32(t)), float(np.float32(1) - np.float32(a))) for c, t, a in rows]


def test_v1_tables():
    np.testing.assert_allclose([r[1:] for r in v1_table(0)], [(1.0, 1.0), (12 / 13, 6 / 7)], atol=1e-6)
    np.testing.assert_allclose(
        [r[1:] for r in v1_table(1)], [(1.0, 1.0), (12 / 13, 12 / 13), (12 / 13, 0.75)], atol=1e-6
    )
    assert [r[0] for r in v1_table(1)] == ["draft", "extra", "full"]


# ------------------------------------------------------------------------------------------------
# 2. Data flow through _denoise_draft_refine with a recording mock DiT

TEXT_TAGS = [1] * 5
FRAMES, FULL_HW, DRAFT_HW, AUDIO_LATENTS = 2, (8, 12), (4, 6), 3


class MockDiT:
    """Deterministic stand-in: video prediction depends only on the video rows and their timestep."""

    def __init__(self):
        self.calls = []

    def __call__(self, video, audio, embeds, table, plan, tags, pos, vidx, aidx, tidx, **kw):
        per_row = table[plan]
        vt = per_row[vidx] if vidx.shape[0] else mx.zeros((0,))
        at = per_row[aidx]
        self.calls.append(
            dict(
                video=np.array(video.astype(mx.float32)),
                audio=np.array(audio.astype(mx.float32)),
                seq=int(pos.shape[0]),
                pos=np.array(pos),
                tags=np.array(tags),
                vt=np.array(vt),
                at=np.array(at),
                tt=np.array(per_row[tidx]),
            )
        )
        v = video.astype(mx.float32)
        a = audio.astype(mx.float32)
        vmean = v.mean() if v.shape[1] else mx.array(0.0)
        video_pred = 0.5 * v + 0.25 * vt[None, :, None] - 0.1
        audio_pred = 0.3 * a + 0.2 * at[None, :, None] + 0.01 * vmean + 0.001 * pos.shape[0]
        return video_pred, audio_pred


def run_denoise(module, k, context, mock, seed=0, plan_builder=None):
    pipe = bare_pipe(module, 12.0, 6.0, dit=mock)
    args = (3, None, None, None, "renoise") + ((k,) if module is new_pipeline else ())
    schedule = pipe._draft_refine_schedule(*args)
    draft_ts, refine_ts = schedule[3], schedule[4]
    extra_ts = schedule[5] if len(schedule) > 5 else []
    full_layout = build_packed_sequence(TEXT_TAGS, FRAMES, *FULL_HW, AUDIO_LATENTS, PATCH)
    draft_layout = build_packed_sequence(TEXT_TAGS, FRAMES, *DRAFT_HW, AUDIO_LATENTS, PATCH)
    extra_layout = None
    if extra_ts and context == "none":
        extra_layout = build_packed_sequence(TEXT_TAGS, 0, *FULL_HW, AUDIO_LATENTS, PATCH)
    extra_plan_layout = draft_layout if extra_layout is None else extra_layout
    # same construction as the call site in MiniMaxH3Pipeline.__call__
    table, plan = pipe._row_timestep_plan_steps(
        [(draft_layout, t, a) for t, a in draft_ts]
        + [(extra_plan_layout, t, a) for t, a in extra_ts]
        + [(full_layout, t, a) for t, a in refine_ts]
    )
    mx.random.seed(seed)
    feat = CHANNELS * 4
    full_noise = mx.random.normal(((full_layout.video_indices.shape[0]), feat))
    audio = mx.random.normal((AUDIO_LATENTS * 2, 32))
    draft_noise = mx.random.normal((draft_layout.video_indices.shape[0], feat))
    kwargs = dict(
        schedule=schedule,
        timestep_table=table,
        plan=plan,
        draft_layout=draft_layout,
        layout=full_layout,
        draft_noise=draft_noise,
        full_noise=full_noise,
        audio_rows=audio,
        audio_renoise=None,
        num_latent_frames=FRAMES,
        draft_latent_size=DRAFT_HW,
        latent_size=FULL_HW,
        upsample="bilinear",
        embeds_for_dit=mx.zeros((1, 5, 8)),
        refined_text=None,
        step_times=[],
        verbose=False,
    )
    if module is new_pipeline:
        kwargs["extra_layout"] = extra_layout
    video, audio_out = pipe._denoise_draft_refine(**kwargs)
    return dict(
        video=np.array(video), audio=np.array(audio_out), calls=mock.calls, table=np.array(table),
        draft_noise=draft_noise, layouts=(draft_layout, full_layout, extra_layout), schedule=schedule,
    )


def test_k0_denoise_matches_base_call_by_call(base):
    old = run_denoise(base.pipeline, 0, "draft", MockDiT())
    new = run_denoise(new_pipeline, 0, "draft", MockDiT())
    assert len(old["calls"]) == len(new["calls"]) == 2
    np.testing.assert_array_equal(old["table"], new["table"])
    for a, b in zip(old["calls"], new["calls"]):
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    np.testing.assert_array_equal(old["video"], new["video"])
    np.testing.assert_array_equal(old["audio"], new["audio"])


@pytest.mark.parametrize("context", ["draft", "none"])
def test_k1_data_flow(context):
    k0 = run_denoise(new_pipeline, 0, "draft", MockDiT())
    k1 = run_denoise(new_pipeline, 1, context, MockDiT())
    draft_layout, full_layout, extra_layout = k1["layouts"]
    calls = k1["calls"]
    assert len(calls) == 3
    # canvas per forward
    assert calls[0]["seq"] == draft_layout.sequence_length
    assert calls[2]["seq"] == full_layout.sequence_length
    n_text, n_audio = len(TEXT_TAGS), AUDIO_LATENTS * 2
    if context == "draft":
        assert calls[1]["seq"] == draft_layout.sequence_length
        assert calls[1]["video"].shape == calls[0]["video"].shape
        # the extra forward's video == last x0 re-noised to the refine sigma with draft_noise
        t_ref = k1["schedule"][4][0][0]
        c0 = calls[0]
        x0 = c0["video"][0] + 1.0 * (0.5 * c0["video"][0] + 0.25 * c0["vt"][:, None] - 0.1)
        dn = np.array(k1["draft_noise"])
        np.testing.assert_allclose(calls[1]["video"][0], t_ref * x0 + (1 - t_ref) * dn, atol=1e-2)
        # bf16 input to the DiT: compare the exact float32 state too, via the scheduler
    else:
        assert calls[1]["seq"] == n_text + n_audio
        assert calls[1]["video"].shape == (1, 0, CHANNELS * 4)
        # text and audio rows carry the full canvas's rotary coordinates, unchanged
        full_pos = np.array(full_layout.position_ids)
        np.testing.assert_array_equal(calls[1]["pos"][:n_text], full_pos[:n_text])
        np.testing.assert_array_equal(calls[1]["pos"][n_text:], full_pos[np.array(full_layout.audio_indices)])
        assert (calls[1]["tags"][n_text:] == 2).all()
    # video sees the same timesteps as K=0 at the draft and refine forwards
    np.testing.assert_array_equal(calls[0]["vt"], k0["calls"][0]["vt"])
    np.testing.assert_array_equal(calls[2]["vt"], k0["calls"][1]["vt"])
    # text rows ride the video timestep (refine t) during the extra forward in both modes
    t_ref = np.float32(k1["schedule"][4][0][0])
    assert np.all(calls[1]["tt"] == t_ref)
    if context == "draft":
        assert np.all(calls[1]["vt"] == t_ref)
    # audio walks 1, 12/13, 3/4 (shift 6 over a 4-sigma grid)
    audio_sigmas = [float(1 - c["at"][0]) for c in calls]
    np.testing.assert_allclose(audio_sigmas, [1.0, 12 / 13, 0.75], atol=1e-6)
    # V1 video treatment is untouched: same draft input, same full-canvas input, same output
    np.testing.assert_array_equal(calls[0]["video"], k0["calls"][0]["video"])
    np.testing.assert_array_equal(calls[2]["video"], k0["calls"][1]["video"])
    np.testing.assert_array_equal(k1["video"], k0["video"])
    # audio did take the extra step
    assert not np.array_equal(k1["audio"], k0["audio"])


def test_extra_draft_state_equals_renoise_with_draft_noise():
    """One Euler step from pure noise == x0 re-noised to the next sigma with that same noise."""
    sched = MiniMaxH3Scheduler(12.0)
    sched.set_timesteps(3)
    mx.random.seed(1)
    noise = mx.random.normal((64, 96))
    pred = mx.random.normal((64, 96))
    t0, t1 = sched.timesteps.tolist()
    x0 = noise + float(np.float32(1) - np.float32(t0)) * pred
    stepped = sched.step(pred, float(t0), noise)
    renoised = sched.scale_noise(x0, t1, noise)
    np.testing.assert_allclose(np.array(stepped), np.array(renoised), atol=1e-6)


# ------------------------------------------------------------------------------------------------
# 3. Audio-only layout and a real tiny DiT


def tiny_config() -> DiTConfig:
    hidden = 64
    return DiTConfig(
        hidden_size=hidden, num_layers=2, token_refiner_num_layers=2, num_attention_heads=4,
        attention_head_dim=16, ffn_hidden_size=32, latents_dim=4, audio_latents_dim=8, patch_size=PATCH,
        text_dim=32, timestep_input_dim=16, time_embed_hidden_size=hidden, time_embed_dim=32,
        adaln_out_features=6 * 3 * hidden, final_adaln_out_features=2 * hidden, rope_inv_freq_len=2,
    )


def test_audio_only_layout():
    full = build_packed_sequence(TEXT_TAGS, FRAMES, *FULL_HW, AUDIO_LATENTS, PATCH)
    lay = build_packed_sequence(TEXT_TAGS, 0, *FULL_HW, AUDIO_LATENTS, PATCH)
    assert lay.sequence_length == len(TEXT_TAGS) + 2 * AUDIO_LATENTS
    assert lay.video_indices.shape == (0,)
    assert lay.num_condition_video_rows == 0
    np.testing.assert_array_equal(np.array(lay.audio_indices), np.arange(5, 11))
    np.testing.assert_array_equal(
        np.array(lay.position_ids)[5:], np.array(full.position_ids)[np.array(full.audio_indices)]
    )


def _tiny_inputs(cfg, layout, t_video, t_audio):
    from minimax_h3_mlx.packing import build_row_timesteps

    table, inverse = build_row_timesteps(layout, t_video, t_audio, max(t_video, 0.999), 1.0)
    nv = layout.video_indices.shape[0]
    na = layout.audio_indices.shape[0]
    mx.random.seed(3)
    video = mx.random.normal((1, nv, cfg.video_patch_dim))
    audio = mx.random.normal((1, na, cfg.audio_latents_dim))
    text = mx.random.normal((1, len(TEXT_TAGS), cfg.text_dim))
    return (video, audio, text, table, inverse, layout.token_tags, layout.position_ids,
            layout.video_indices, layout.audio_indices, layout.text_indices)


def test_tiny_dit_audio_only_forward():
    from minimax_h3_mlx.dit import MiniMaxH3DiT

    cfg = tiny_config()
    mx.random.seed(0)
    dit = MiniMaxH3DiT(cfg)
    mx.eval(dit.parameters())
    lay = build_packed_sequence(TEXT_TAGS, 0, *FULL_HW, AUDIO_LATENTS, PATCH)
    v, a = dit(*_tiny_inputs(cfg, lay, 0.0769, 0.0769))
    mx.eval(v, a)
    assert v.shape == (1, 0, cfg.video_patch_dim)
    assert a.shape == (1, 2 * AUDIO_LATENTS, cfg.audio_latents_dim)
    assert np.isfinite(np.array(a)).all()


def test_tiny_dit_with_video_bit_identical_to_base(base):
    from minimax_h3_mlx.dit import MiniMaxH3DiT

    cfg = tiny_config()
    mx.random.seed(0)
    new = MiniMaxH3DiT(cfg)
    old = base.dit.MiniMaxH3DiT(base.dit.DiTConfig(**cfg.__dict__) if hasattr(base.dit, "DiTConfig") else cfg)
    old.update(new.parameters())
    mx.eval(new.parameters(), old.parameters())
    lay = build_packed_sequence(TEXT_TAGS, FRAMES, *DRAFT_HW, AUDIO_LATENTS, PATCH)
    inputs = _tiny_inputs(cfg, lay, 0.0, 0.0)
    v1, a1 = new(*inputs)
    v0, a0 = old(*inputs)
    mx.eval(v1, a1, v0, a0)
    np.testing.assert_array_equal(np.array(v1), np.array(v0))
    np.testing.assert_array_equal(np.array(a1), np.array(a0))


# ------------------------------------------------------------------------------------------------
# 4. CLI


def _cli(*extra):
    from minimax_h3_mlx.generate_cli import parse_args

    base_argv = ["a fox", "--checkpoint", "/nonexistent/ckpt", "--resolution", "864x480", "--steps", "3", "--no-block-cache",
                 "--sigma-shift-video", "12", "--sigma-shift-audio", "6"]
    return parse_args(base_argv + list(extra), env={})


def test_cli_flags():
    args = _cli("--draft-resolution", "448x256")
    assert args.audio_extra_steps == 0 and args.audio_extra_context == "draft"
    args = _cli("--draft-resolution", "448x256", "--audio-extra-steps", "1", "--audio-extra-context", "none")
    assert args.audio_extra_steps == 1 and args.audio_extra_context == "none"
    for bad in (
        ("--audio-extra-steps", "1"),
        ("--draft-resolution", "448x256", "--audio-extra-steps", "-1"),
        ("--draft-resolution", "448x256", "--draft-steps", "2", "--refine-sigma", "0.8", "--audio-extra-steps", "1"),
    ):
        with pytest.raises(SystemExit):
            _cli(*bad)
