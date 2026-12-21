"""CPU tests for several clips in one process (minimax_h3_mlx/worker.py, set_keep_loaded, resident text-encoder layers).

No weights: fake pipelines and a fake encoder layer. The on-device gate (each clip's md5 equal to its single run)
is in docs/audio-jobs.md.

    PYTHONPATH=<pytest> ./.venv/bin/python -m pytest -q tests/test_worker.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

from minimax_h3_mlx import pipeline as pipeline_module  # noqa: E402
from minimax_h3_mlx import worker as worker_module  # noqa: E402
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder  # noqa: E402


# ------------------------------------------------------------------------------------------------ kept components

def test_obtain_keeps_only_what_it_is_asked_to():
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    calls = []
    load = lambda: calls.append(1) or object()  # noqa: E731
    a, b = pipe._obtain("dit", load), pipe._obtain("dit", load)
    assert a is not b and len(calls) == 2                 # default: a fresh component every call (stock)
    pipe.set_keep_loaded(dit=True)
    a, b = pipe._obtain("dit", load), pipe._obtain("dit", load)
    assert a is b and len(calls) == 3
    c = pipe._obtain("audio_vae", load)
    assert c is not pipe._obtain("audio_vae", load)       # not asked for: not kept
    pipe.set_keep_loaded(audio_vae=True)                  # dropping "dit" drops what was kept for it
    assert "dit" not in pipe._kept


# ------------------------------------------------------------------------------------------------ resident layers

class FakeLayer:
    """A stand-in decoder layer: h -> h * (1 + w), so the output depends on the weights it was updated with."""

    def __init__(self):
        self.w = None
        self.self_attn = SimpleNamespace(rotary_emb=SimpleNamespace(fused_apply=True))

    def update(self, tree):
        self.w = tree["w"]

    def __call__(self, h, mask, cache, position_ids, position_embeddings):
        return h * (1.0 + self.w)


def fake_encoder(resident: bool, reads: list):
    enc = object.__new__(MiniMaxH3TextEncoder)
    enc.num_layers, enc.prefetch_layers, enc.resident_layers = 4, 2, resident
    enc._stream_layer = FakeLayer()
    enc._fast_layer_updates = lambda i: reads.append(i) or [("w", mx.array([0.5 + i], mx.float32))]
    enc._fast_embedding_rows = lambda ids: mx.ones((1, 3, 1), mx.float32)
    return enc


def test_resident_layers_run_the_same_loop_without_reading_again():
    for resident in (False, True):
        reads = []
        enc = fake_encoder(resident, reads)
        first = np.array(enc._hidden_states_fast(mx.array([[1, 2, 3]]), None, None, None, None))
        second = np.array(enc._hidden_states_fast(mx.array([[1, 2, 3]]), None, None, None, None))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, np.full((1, 3, 1), 1.5 * 2.5 * 3.5 * 4.5, np.float32))
        assert reads == ([0, 1, 2, 3] if resident else [0, 1, 2, 3] * 2)


# ------------------------------------------------------------------------------------------------ worker

class FakePipe:
    built = 0

    def __init__(self):
        self._audio_config = SimpleNamespace(sampling_rate=32000)
        self.keep = None
        self.calls = []

    @classmethod
    def from_pretrained(cls, *a, **kw):
        cls.built += 1
        return cls()

    def set_keep_loaded(self, **kw):
        self.keep = kw

    def __call__(self, prompt, **kw):
        self.calls.append((prompt, kw["seed"]))
        print(f"step 1/1 for {prompt}")
        audio = np.full((2, 3200), kw["seed"] / 100, np.float32)
        return pipeline_module.GenerationResult(video=None, audio=audio, sample_rate=32000)


_PLAIN_FROM_PRETRAINED = FakePipe.__dict__["from_pretrained"]


@pytest.fixture
def fake(monkeypatch):
    import minimax_h3_mlx.media as media

    FakePipe.built = 0
    # Worker replaces from_pretrained on the pipeline class with a wrapper that caches its pipe. Start each test from
    # the plain method and put it back afterwards (monkeypatch), or the next test's Worker wraps this test's wrapper
    # and gets its cached pipe (in reversed order FakePipe.built stayed 0)
    monkeypatch.setattr(FakePipe, "from_pretrained", _PLAIN_FROM_PRETRAINED)
    monkeypatch.setattr(pipeline_module, "MiniMaxH3Pipeline", FakePipe)
    saved = {}
    monkeypatch.setattr(media, "save_wav", lambda path, audio, rate: saved.__setitem__(str(path), float(audio[0, 0])))
    return saved


def argv(out, seed, *extra):
    return ["a line", "--checkpoint", "/nonexistent", "--resolution", "32x32", "--audio-only", "--seed", str(seed),
            "-o", str(out), *extra]


def test_worker_loads_once_and_refuses_other_process_arguments(fake, tmp_path):
    w = worker_module.Worker(keep_text_encoder=True)
    assert w.run(argv(tmp_path / "a.wav", 3)) == (0, None)
    assert w.run(argv(tmp_path / "b.wav", 4, "--duration", "7")) == (0, None)   # per-clip: seed, duration, output
    assert FakePipe.built == 1 and w.pipe.keep == {"dit": True, "audio_vae": True, "text_encoder": True}
    assert [s for _, s in w.pipe.calls] == [3, 4]
    rc, refused = w.run(argv(tmp_path / "c.wav", 5, "--steps", "9"))
    assert rc == 2 and "steps" in refused and len(w.pipe.calls) == 2
    assert fake == pytest.approx({str(tmp_path / "a.wav"): 0.03, str(tmp_path / "b.wav"): 0.04})


def test_serve_protocol_logs_each_clip_apart(fake, tmp_path):
    reqs = [{"argv": argv(tmp_path / f"{n}.wav", n), "log": str(tmp_path / f"{n}.log")} for n in (1, 2)]
    reqs.append({"argv": argv(tmp_path / "3.wav", 3, "--steps", "9"), "log": str(tmp_path / "3.log")})
    reply = io.StringIO()
    worker_module.serve(io.StringIO("".join(json.dumps(r) + "\n" for r in reqs)), reply)
    out = [json.loads(line) for line in reply.getvalue().splitlines()]
    assert [(o["n"], o["rc"]) for o in out] == [(1, 0), (2, 0), (3, 2)] and "refused" in out[2]
    for n in (1, 2):
        text = (tmp_path / f"{n}.log").read_text()
        assert "step 1/1 for a line" in text and "peak memory footprint" in text
        assert f"{n}.wav" in text and f"{3 - n}.wav" not in text   # nothing of the other clip
    assert "refused" in (tmp_path / "3.log").read_text()


def test_a_read_only_cache_dir_is_a_warning_not_an_error(tmp_path, capsys):
    """--video-vae-param-cache / --adaln-disk-cache on a directory the job cannot write: the run goes on."""
    import os
    import inspect
    from minimax_h3_mlx.load import save_param_cache

    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(ro, 0o555)
    try:
        assert save_param_cache(ro / "video-vae-x.safetensors", {"w": mx.zeros((2,))}, "k") is False
        assert "not saved" in capsys.readouterr().out and list(ro.iterdir()) == []
    finally:
        os.chmod(ro, 0o755)
    assert save_param_cache(ro / "video-vae-x.safetensors", {"w": mx.zeros((2,))}, "k") is True
    _, meta = mx.load(str(ro / "video-vae-x.safetensors"), return_metadata=True)
    assert meta["key"] == "k"
    # the AdaLN save sits in the same guard (a full _ensure_cache needs a DiT and its weights)
    src = inspect.getsource(pipeline_module.MiniMaxH3Pipeline._ensure_cache)
    assert "except (OSError, RuntimeError)" in src and "not saved" in src
