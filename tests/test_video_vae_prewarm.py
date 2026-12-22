"""``--warm-video-vae``: page-cache read of the video VAE timed by the last DiT forward's block loads.

Pure file I/O, so these tests check timing and bookkeeping only: the hook fires once at the right
block of the last forward, never on earlier forwards, the pipeline joins the reader before the VAE
load, and a real block provider calls the hook without changing what it loads.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import minimax_h3_mlx.pipeline as pipeline_module
from minimax_h3_mlx.overhead import set_overhead_options
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

MLX_DEFAULT_DEVICE = "cpu"


class FakeProvider:
    block_count = 50

    def __init__(self):
        self.load_hook = None

    def run_forward(self):
        for index in range(self.block_count):
            if self.load_hook is not None:
                self.load_hook(index)


class FakeThread:
    def __init__(self, files):
        self.files = files
        self.joined = False

    def join(self):
        self.joined = True


@pytest.fixture
def started(monkeypatch):
    calls = []

    def fake_start(files, chunk_mb=64):
        thread = FakeThread(files)
        calls.append(thread)
        return thread

    monkeypatch.setattr(pipeline_module, "_start_page_cache_warm", fake_start)
    monkeypatch.setattr(pipeline_module, "_video_vae_decode_files", lambda root, decoder, dtype: ["vae.safetensors"])
    yield calls
    set_overhead_options(video_vae_prewarm=None)


def _pipe(provider):
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    pipe._low_memory = True
    pipe._checkpoint_root = Path("/nonexistent")
    pipe._block_provider = provider
    pipe._prewarm_pending = True
    return pipe


def test_fires_once_at_the_fraction_of_the_last_forward(started):
    set_overhead_options(video_vae_prewarm=0.8)
    provider = FakeProvider()
    pipe = _pipe(provider)
    fired_at = []
    for forward in range(3):
        pipe._maybe_arm_video_vae_prewarm(forward, 3)
        for index in range(provider.block_count):
            before = len(started)
            if provider.load_hook is not None:
                provider.load_hook(index)
            if len(started) > before:
                fired_at.append((forward, index))
    assert fired_at == [(2, 40)]
    assert provider.load_hook is None
    assert started[0].files == ["vae.safetensors"]
    pipe._finish_video_vae_prewarm()
    assert started[0].joined and pipe._prewarm_thread is None


@pytest.mark.parametrize("fraction,expected", [(0.0, 0), (0.5, 25), (1.0, 49)])
def test_threshold_is_clamped_to_a_real_block(started, fraction, expected):
    set_overhead_options(video_vae_prewarm=fraction)
    provider = FakeProvider()
    pipe = _pipe(provider)
    pipe._maybe_arm_video_vae_prewarm(0, 1)
    for index in range(provider.block_count):
        if provider.load_hook is not None:
            provider.load_hook(index)
            if started:
                assert index == expected
    assert len(started) == 1


def test_resident_dit_starts_with_the_last_forward(started):
    set_overhead_options(video_vae_prewarm=0.8)
    pipe = _pipe(None)
    pipe._maybe_arm_video_vae_prewarm(0, 2)
    assert not started
    pipe._maybe_arm_video_vae_prewarm(1, 2)
    assert len(started) == 1


def test_off_by_default_and_without_video(started):
    set_overhead_options(video_vae_prewarm=None)
    provider = FakeProvider()
    pipe = _pipe(provider)
    pipe._maybe_arm_video_vae_prewarm(0, 1)
    provider.run_forward()
    assert not started and provider.load_hook is None
    set_overhead_options(video_vae_prewarm=0.8)
    pipe = _pipe(provider)
    pipe._prewarm_pending = False  # e.g. decode_video=False
    pipe._maybe_arm_video_vae_prewarm(0, 1)
    provider.run_forward()
    assert not started
    pipe._finish_video_vae_prewarm()  # nothing to join


def test_real_provider_runs_the_hook_and_loads_the_same_block():
    from test_selective_loading import write_streaming_checkpoint
    from minimax_h3_mlx.streaming import QuantizedBlockProvider
    from mlx.utils import tree_flatten
    import numpy as np

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_streaming_checkpoint(root)
        plain = QuantizedBlockProvider(root)
        assert plain.load_hook is None
        reference = {k: np.array(v) for k, v in tree_flatten(plain.load_block(1).parameters())}
        hooked = QuantizedBlockProvider(root)
        seen = []
        hooked.load_hook = seen.append
        loaded = {k: np.array(v) for k, v in tree_flatten(hooked.load_block(1).parameters())}
        assert seen == [1]
        assert reference.keys() == loaded.keys()
        assert all(np.array_equal(reference[k], loaded[k]) for k in reference)


def test_cli_flag_parses_and_validates():
    from minimax_h3_mlx.generate_cli import parse_args

    base = ["prompt", "--checkpoint", "unused"]
    assert parse_args(base, env={}).warm_video_vae is None
    assert parse_args(base + ["--warm-video-vae"], env={}).warm_video_vae == 0.8
    assert parse_args(base + ["--warm-video-vae", "0.6"], env={}).warm_video_vae == 0.6
