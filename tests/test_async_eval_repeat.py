"""Every ``mx.async_eval`` in the engine, run 20 times each with its output hashed.

``mx.async_eval`` returns while the GPU (or a file read) is still running, and Python goes on making arrays. That is
only safe if every buffer the queued work reads stays alive. MLX before 0.32.4 broke this for 3D convolutions whose
channels are not a multiple of 16: they padded with a scalar that was freed before the GPU read it, so the next small
array could take its memory. A decoder switch that queued tiles this way gave wrong tiles now and then and was removed.

The three uses left have no 3D convolution in flight:

* ``--block-async-eval``: DiT blocks queued one after the other;
* ``--w8a8-prefetch``: the next block's int8 weights read on the CPU stream while the GPU runs the current block;
* ``--text-encoder-fast-stream``: the next layers' weights read the same way.

To make a freed buffer show up, small arrays are created right after every ``mx.async_eval``, with no buffer cache, so
freed memory is reused at once; and the queued DiT blocks wait for heavy work in an earlier command buffer, so those
arrays exist before the GPU starts. ``test_stress_catches_the_mlx_bug`` checks that this really catches one. GPU only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from minimax_h3_mlx import dit, streaming, w8a8  # noqa: E402
from minimax_h3_mlx.adaln import ModulationCache  # noqa: E402
from minimax_h3_mlx.config import TAG_AUDIO, TAG_TEXT, TAG_VIDEO  # noqa: E402
from minimax_h3_mlx.quantize import QuantConfig, quantize_dit  # noqa: E402
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder  # noqa: E402
from test_streaming_block import config, write_checkpoint  # noqa: E402

MLX_DEFAULT_DEVICE = "gpu"
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")
RUNS = 20


JUNK = np.uint32(0x40E040E0)  # 7.0 to a bfloat16 reader of either half, 7.008 to a float32 one
_async_eval = mx.async_eval


def _late_zero():
    """A 0.0 that is ready only after some 10 ms of GPU work, in a command buffer of its own."""
    busy = mx.random.normal((1200, 1200), key=mx.random.key(1))
    for _ in range(6):
        busy = busy @ busy * 1e-3
    zero = busy[0, 0] * 0
    _async_eval(zero)
    return zero


@pytest.fixture
def stressed(monkeypatch):
    """``mx.async_eval`` followed at once by 200 small arrays; returns the list of calls."""
    calls = []

    def async_eval(*arrays):
        _async_eval(*arrays)
        junk = [mx.array(JUNK) for _ in range(200)]
        calls.append(len(junk))

    monkeypatch.setattr(mx, "async_eval", async_eval)
    previous = mx.set_cache_limit(0)
    yield calls
    mx.set_cache_limit(previous)


def _sha(*arrays) -> str:
    return hashlib.sha256(b"".join(np.array(a.astype(mx.float32)).tobytes() for a in arrays)).hexdigest()


def test_stress_catches_the_mlx_bug(stressed):
    """The 1x1x1 convolution of the released decoder (24 channels): wrong under this stress on MLX before 0.32.4."""
    x = mx.random.normal((1, 7, 16, 15, 24), key=mx.random.key(2)).astype(mx.bfloat16)
    w = (mx.random.normal((24, 1, 1, 1, 24), key=mx.random.key(3)) * 0.2).astype(mx.bfloat16)
    reference = mx.conv3d(x, w)
    mx.eval(x, w, reference)
    wrong = 0
    for _ in range(RUNS):
        y = mx.conv3d(x + _late_zero().astype(mx.bfloat16), w)
        mx.async_eval(y)
        wrong += not mx.array_equal(y, reference).item()
    fixed = tuple(int(v) for v in mx.__version__.split(".")[:3]) >= (0, 32, 4)
    assert (wrong == 0) if fixed else (wrong > 0), (mx.__version__, wrong)


CFG = replace(config(), num_layers=6, ffn_hidden_size=512)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A toy int8 DiT and its converted W8A8 weights."""
    root, store = tmp_path_factory.mktemp("dit"), tmp_path_factory.mktemp("w8a8")
    mx.random.seed(0)
    model = dit.MiniMaxH3DiT(CFG)
    quantize_dit(model, QuantConfig(bits=8, group_size=32, quantize_adaln=True, adaln_bits=8))
    write_checkpoint(root, model, CFG)
    (root / "quant_config.json").write_text(json.dumps({"bits": 8, "group_size": 32, "quantize_adaln": True,
                                                        "adaln_bits": 8}))
    spec = importlib.util.spec_from_file_location("conv", ROOT / "scripts" / "convert_int8_w8a8.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    assert conv.main(["--transformer", str(root), "--out", str(store)]) == 0
    return root, store


def _inputs(n_video=512, n_text=48, n_audio=16):
    seq = n_text + n_video + n_audio
    tags = mx.array([TAG_TEXT] * n_text + [TAG_VIDEO] * n_video + [TAG_AUDIO] * n_audio, mx.int32)
    steps = mx.array([0] * n_text + [1] * n_video + [0] * n_audio, mx.int32)
    positions = mx.stack([mx.arange(seq) % 3, mx.arange(seq) % 37, mx.arange(seq) % 41], axis=-1).astype(mx.int32)
    keys = [mx.random.key(i) for i in range(3)]
    return (mx.random.normal((1, n_video, CFG.video_patch_dim), key=keys[0]),
            mx.random.normal((1, n_audio, CFG.audio_latents_dim), key=keys[1]),
            mx.random.normal((1, n_text, CFG.text_dim), key=keys[2]), mx.array([0.0, 0.7]), steps, tags, positions,
            mx.arange(n_text, n_text + n_video), mx.arange(n_text + n_video, seq), mx.arange(n_text))


def _forwards(root, runs, group, late=False):
    model, provider = streaming.load_streaming_dit(root, stream_block_group_size=group)
    args = _inputs()
    cache = ModulationCache.build_streaming(model, provider, args[3], dtype=mx.float32)
    hashes = []
    for _ in range(runs):
        video_in = args[0] + _late_zero() if late else args[0]
        video, audio = model(video_in, *args[1:], modulation_cache=cache, block_provider=provider)
        mx.eval(video, audio)
        hashes.append(_sha(video, audio))
    return hashes, provider


@pytest.mark.parametrize("path,weights", [("block_async_eval", "int8"), ("block_async_eval", "w8a8"),
                                          ("w8a8_prefetch", "w8a8")])
def test_streamed_dit_repeats(checkpoint, stressed, path, weights):
    root, store = checkpoint
    group = CFG.num_layers if path == "block_async_eval" else 1
    previous = w8a8.active_w8a8_dir()
    try:
        w8a8.set_w8a8_weights(store if weights == "w8a8" else None)
        reference = _forwards(root, 2, group)[0]
        assert len(set(reference)) == 1 and not stressed
        dit.set_block_async_eval(path == "block_async_eval")
        w8a8.set_w8a8_prefetch(path == "w8a8_prefetch")
        hashes, provider = _forwards(root, RUNS, group, late=True)
    finally:
        w8a8.set_w8a8_weights(previous)
        w8a8.set_w8a8_prefetch(False)
        dit.set_block_async_eval(False)
    if path == "block_async_eval":
        assert provider.all_blocks_loaded() and len(stressed) == RUNS * CFG.num_layers
    else:
        assert provider.w8a8_prefetch_hits >= RUNS * (CFG.num_layers - 1) and stressed
    assert [h for h in hashes if h != reference[0]] == []


class _Layer(nn.Module):
    """A small quantized decoder layer with the call signature of the text encoder's."""

    def __init__(self, dim=256):
        super().__init__()
        self.qkv = nn.QuantizedLinear(dim, 3 * dim, group_size=64, bits=4)
        self.out = nn.QuantizedLinear(dim, dim, group_size=64, bits=4)
        self.up = nn.QuantizedLinear(dim, 4 * dim, group_size=64, bits=4)
        self.down = nn.QuantizedLinear(4 * dim, dim, group_size=64, bits=4)
        self.norm = nn.RMSNorm(dim)
        self._attn = SimpleNamespace(rotary_emb=SimpleNamespace(fused_apply=True))

    @property
    def self_attn(self):
        return self._attn

    def __call__(self, h, mask, cache, position_ids, position_embeddings):
        b, n, d = h.shape
        q, k, v = (t.reshape(b, n, 4, d // 4).transpose(0, 2, 1, 3)
                   for t in mx.split(self.qkv(self.norm(h)), 3, axis=-1))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // 4) ** -0.5, mask="causal")
        h = h + self.out(o.transpose(0, 2, 1, 3).reshape(b, n, d))
        return h + self.down(nn.silu(self.up(self.norm(h))))


def test_text_encoder_read_ahead_repeats(tmp_path, stressed):
    layers, prefix = 8, "model.language_model.layers."
    mx.random.seed(1)
    state = {}
    for i in range(layers):
        for key, value in tree_flatten(_Layer().parameters()):
            state[f"{prefix}{i}.{key}"] = value if value.dtype == mx.uint32 else value.astype(mx.bfloat16)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), state)
    start = mx.random.normal((1, 160, 256)).astype(mx.bfloat16)
    mx.eval(start, state)

    layer, h = _Layer(), start  # the reference: every weight already loaded, one eval per layer
    for i in range(layers):
        own = f"{prefix}{i}."
        layer.update(tree_unflatten([(k[len(own):], v) for k, v in state.items() if k.startswith(own)]))
        h = layer(h, None, None, None, None)
        mx.eval(h)
    reference = _sha(h)

    encoder = object.__new__(MiniMaxH3TextEncoder)
    encoder.__dict__.update(num_layers=layers, prefetch_layers=2, resident_layers=False, quantized=True,
                            dtype=mx.bfloat16, _model_dir=tmp_path, _weight_map=dict.fromkeys(state, "model.safetensors"),
                            _stream_layer=_Layer(), _fast_embedding_rows=lambda ids: start + 0)
    ids = mx.zeros((1, 160), mx.int32)
    hashes = [_sha(encoder._hidden_states_fast([(ids, None, None)], None, None)[0]) for _ in range(RUNS)]
    assert len(stressed) == RUNS * layers
    assert [h for h in hashes if h != reference] == []
