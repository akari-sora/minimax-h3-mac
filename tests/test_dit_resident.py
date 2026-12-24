"""--dit-resident-gb: a block kept after its first forward gives the same output as a fresh load, without
reading the checkpoint again; off (0) changes nothing.

    PYTHONPATH=<pytest> ./.venv/bin/python -m pytest -q tests/test_dit_resident.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

from minimax_h3_mlx import streaming  # noqa: E402
from minimax_h3_mlx.adaln import ModulationCache  # noqa: E402
from minimax_h3_mlx.dit import MiniMaxH3DiT  # noqa: E402
from minimax_h3_mlx.quantize import QuantConfig, quantize_dit  # noqa: E402
from test_streaming_block import config, inputs, write_checkpoint  # noqa: E402


def forwards(root, gb, n=3, group=1):
    streaming.set_dit_resident_gb(gb)
    try:
        model, provider = streaming.load_streaming_dit(root, stream_block_group_size=group)
    finally:
        streaming.set_dit_resident_gb(0.0)
    mx.random.seed(5)
    args = inputs(config())
    cache = ModulationCache.build_streaming(model, provider, args[3], dtype=mx.float32)
    outs, loads = [], []
    for _ in range(n):
        v, a = model(*args, modulation_cache=cache, block_provider=provider)
        mx.eval(v, a)
        outs.append((v, a))
        loads.append(provider.shard_load_count)
    return outs, loads, provider


def test_resident_blocks_reuse_and_match(tmp_path):
    mx.random.seed(0)
    cfg = config()
    model = MiniMaxH3DiT(cfg)
    quantize_dit(model, QuantConfig(bits=4, group_size=64, quantize_adaln=True, adaln_bits=8))
    write_checkpoint(tmp_path, model, cfg)
    off, off_loads, off_p = forwards(tmp_path, 0.0)
    on, on_loads, on_p = forwards(tmp_path, 1.0)
    for (v0, a0), (v1, a1) in zip(off, on):
        assert mx.array_equal(v0, v1).item() and mx.array_equal(a0, a1).item()
    assert off_p.resident_hits == 0 and off_loads[2] - off_loads[1] == cfg.num_layers   # every forward reads
    assert on_loads[1] == on_loads[0] == on_loads[2]                                     # only the first reads
    assert on_p.resident_hits == 2 * cfg.num_layers
    # a budget too small for a block keeps nothing and reads every time
    tiny, tiny_loads, tiny_p = forwards(tmp_path, 1e-9)
    assert tiny_p.resident_hits == 0 and tiny_loads[2] > tiny_loads[1]
    # grouped loads too
    grouped, g_loads, g_p = forwards(tmp_path, 1.0, group=2)
    assert all(mx.array_equal(a[1], b[1]).item() for a, b in zip(off, grouped))
    assert g_loads[0] == g_loads[2]


def test_resident_blocks_with_w8a8_projections(tmp_path):
    """--dit-resident-gb with --w8a8-weights: kept blocks reuse their W8A8 projections, the same output as without."""
    import importlib.util
    import json

    from minimax_h3_mlx import w8a8

    spec = importlib.util.spec_from_file_location("conv", ROOT / "scripts" / "convert_int8_w8a8.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    mx.random.seed(0)
    cfg = config()
    model = MiniMaxH3DiT(cfg)
    quantize_dit(model, QuantConfig(bits=8, group_size=32, quantize_adaln=True, adaln_bits=8))
    root = tmp_path / "dit"
    root.mkdir()
    write_checkpoint(root, model, cfg)
    (root / "quant_config.json").write_text(json.dumps({"bits": 8, "group_size": 32, "quantize_adaln": True,
                                                        "adaln_bits": 8}))
    store = tmp_path / "w8a8"
    assert conv.main(["--transformer", str(root), "--out", str(store)]) == 0
    previous = w8a8.active_w8a8_dir()
    try:
        w8a8.set_w8a8_weights(store)
        off, off_loads, off_p = forwards(root, 0.0)
        on, on_loads, on_p = forwards(root, 1.0)
    finally:
        w8a8.set_w8a8_weights(previous)
    for (v0, a0), (v1, a1) in zip(off, on):
        assert mx.array_equal(v0, v1).item() and mx.array_equal(a0, a1).item()
    assert on_p.resident_hits == 2 * cfg.num_layers and on_loads[0] == on_loads[2]
    assert on_p.w8a8_blocks_loaded == off_p.w8a8_blocks_loaded == 3 * cfg.num_layers


def test_blocks_kept_for_a_while(tmp_path):
    """keep_blocks: reused inside, read again after it, the same output throughout; a run's own --dit-resident-gb stays."""
    mx.random.seed(0)
    cfg = config()
    model = MiniMaxH3DiT(cfg)
    quantize_dit(model, QuantConfig(bits=4, group_size=64, quantize_adaln=True, adaln_bits=8))
    write_checkpoint(tmp_path, model, cfg)
    for whole_run in (0.0, 1.0):
        streaming.set_dit_resident_gb(whole_run)
        try:
            model, provider = streaming.load_streaming_dit(tmp_path)
        finally:
            streaming.set_dit_resident_gb(0.0)
        mx.random.seed(5)
        args = inputs(config())
        cache = ModulationCache.build_streaming(model, provider, args[3], dtype=mx.float32)

        def forward():
            v, a = model(*args, modulation_cache=cache, block_provider=provider)
            mx.eval(v, a)
            return v, a, provider.shard_load_count
        first = forward()
        with provider.keep_blocks(1.0):
            inside = [forward() for _ in range(2)]
        after = forward()
        for v, a, _ in (*inside, after):
            assert mx.array_equal(v, first[0]).item() and mx.array_equal(a, first[1]).item()
        assert inside[1][2] == inside[0][2]                                   # the second one reads nothing
        assert (after[2] == inside[1][2]) == bool(whole_run)                  # let go of, unless kept for the whole run
        assert bool(provider._resident) == bool(whole_run) and (provider._resident_bytes > 0) == bool(whole_run)
