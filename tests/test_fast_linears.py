"""Opt-in fast linear paths: fc2 split-K (--fc2-split-k) and W8A8 matrix-unit projections (--w8a8-weights).

Run: python tests/test_fast_linears.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from minimax_h3_mlx import dit as dit_module
from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.dit import MiniMaxH3DiT


def small_config() -> DiTConfig:
    hidden = 256
    return DiTConfig(
        hidden_size=hidden,
        num_layers=2,
        token_refiner_num_layers=2,
        num_attention_heads=4,
        attention_head_dim=64,
        ffn_hidden_size=512,
        latents_dim=4,
        audio_latents_dim=8,
        patch_size=(1, 2, 2),
        text_dim=32,
        timestep_input_dim=16,
        time_embed_hidden_size=hidden,
        time_embed_dim=32,
        adaln_out_features=6 * 3 * hidden,
        final_adaln_out_features=2 * hidden,
        rope_inv_freq_len=2,
    )


def _quantized_block(seed: int = 7):
    cfg = small_config()
    mx.random.seed(seed)
    dit = MiniMaxH3DiT(cfg)
    mx.eval(dit.parameters())
    block = dit.blocks[0]
    for module in (block.attn, block.mlp):
        nn.quantize(
            module,
            group_size=32,
            bits=8,
            class_predicate=lambda path, m: isinstance(m, nn.Linear)
            and path.split(".")[-1] in ("qkv_proj", "out_proj", "fc1", "fc2"),
        )
    for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
        layer.scales = layer.scales.astype(mx.bfloat16)
        layer.biases = layer.biases.astype(mx.bfloat16)
    mx.eval(block.parameters())
    return cfg, block


def _rel(a: mx.array, b: mx.array) -> float:
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return float((mx.linalg.norm((a - b).reshape(-1)) / mx.linalg.norm(b.reshape(-1))).item())


class _FakeLoRA:
    """Minimal LoRA stand-in for the MLP: apply() adds a fixed small delta of the target's width."""

    def __init__(self, cfg: DiTConfig) -> None:
        self.widths = {"mlp.fc1": 2 * cfg.ffn_hidden_size, "mlp.fc2": cfg.hidden_size,
                       "attn.qkv_proj": 3 * cfg.inner_dim, "attn.out_proj": cfg.hidden_size}

    def has(self, name: str) -> bool:
        return name in self.widths

    def apply(self, name: str, x: mx.array) -> mx.array:
        return mx.zeros((*x.shape[:-1], self.widths[name]), dtype=x.dtype) + 0.25


def test_fc2_split_k_off_is_identical_and_on_is_close_with_and_without_lora():
    # The 1e-2 bound is for the GPU kernels the switch runs on (split vs one call: about 0.6 % here). Other test
    # modules set the CPU as the default device when pytest imports them, and on the CPU MLX's own bf16
    # quantized matmul is already about 2.5 % from a float32 reference without any split, so pin the GPU.
    if not mx.is_available(mx.gpu):
        import pytest
        pytest.skip("fc2 split-K is a GPU path; no GPU device available")
    with mx.stream(mx.gpu):
        _fc2_split_k_case()


def _fc2_split_k_case():
    cfg, block = _quantized_block()
    x = mx.random.normal((1, 37, cfg.hidden_size)).astype(mx.bfloat16)
    previous = dit_module._fc2_split_k
    try:
        dit_module.set_fc2_split_k(0)
        base = block.mlp(x)
        base_lora = block.mlp(x, lora=_FakeLoRA(cfg))
        mx.eval(base, base_lora)
        dit_module.set_fc2_split_k(0)
        again = block.mlp(x)
        mx.eval(again)
        assert mx.array_equal(again, base).item(), "switch off must be bit-identical"
        for chunks in (2, 4):
            dit_module.set_fc2_split_k(chunks)
            hidden = block.mlp._swiglu_hidden(block.mlp._fc1_project(x), x=x)
            split = block.mlp._fc2_project(hidden)
            split_lora = block.mlp._fc2_project(hidden, lora=_FakeLoRA(cfg))
            out = block.mlp(x)
            out_lora = block.mlp(x, lora=_FakeLoRA(cfg))
            mx.eval(split, split_lora, out, out_lora)
            # the base projection takes the split path whether or not a LoRA is present
            assert mx.array_equal(split, split_lora).item()
            assert _rel(out, base) < 1e-2, _rel(out, base)
            assert _rel(out_lora, base_lora) < 1e-2, _rel(out_lora, base_lora)
            assert not mx.array_equal(out, base).item(), "split path did not engage"
    finally:
        dit_module.set_fc2_split_k(previous)


def test_w8a8_projection_int_gemm_exact_and_close_to_affine_reference():
    from minimax_h3_mlx import w8a8

    mx.random.seed(3)
    for k, n in ((256, 768), (512, 256)):
        lin = nn.Linear(k, n, bias=False)
        lin.weight = (mx.random.normal((n, k)) / k ** 0.5).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=32, bits=8)
        codes, scale, hb = w8a8.convert_weight(ql.weight, ql.scales, ql.biases, group_size=32, bits=8)
        proj = w8a8.W8A8Projection(codes, scale, hb)
        ch = mx.exp(mx.random.normal((k,)) * 0.5)
        rows = 300  # > one 256-row tile: covers the full-tile and the ragged-edge branches
        x = (mx.random.normal((1, rows, k)) * ch).astype(mx.bfloat16)
        # int GEMM plumbing: unit scales, float32 output is exact here (|sum| < 2^24)
        q, sx = w8a8.quant_rows_int8_hadamard(x.reshape(-1, k), hb)
        y_int = w8a8.int8_gemm(q, codes, mx.ones((rows,), mx.float32), mx.ones((n,), mx.float32),
                               out_dtype=mx.float32, **proj.tile)
        mx.eval(y_int, q, sx)
        want = np.array(q).astype(np.int64) @ np.array(codes).astype(np.int64).T
        assert (np.array(y_int).astype(np.int64) == want).all(), "int8 GEMM is not exact"
        # epilogue: per-token x per-channel scales
        y = proj(x)
        ref_scaled = want * np.array(sx)[:, None] * np.array(scale)[None, :]
        got = np.array(y.astype(mx.float32)).reshape(-1, n)
        assert np.linalg.norm(got - ref_scaled) / np.linalg.norm(ref_scaled) < 5e-3
        # accuracy against a bf16-dequant reference of the SAME affine weights
        w_ref = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=32, bits=8)
        ref = x.astype(mx.float32) @ w_ref.astype(mx.float32).T
        assert y.shape == ref.shape and y.dtype == x.dtype
        err = _rel(y, ref)
        assert err < 0.03, err
        try:
            proj(x[..., : k // 2])
        except ValueError:
            pass
        else:
            raise AssertionError("shape mismatch must raise")


def test_w8a8_base_projection_ignores_lora_and_lora_delta_still_applies():
    from minimax_h3_mlx import w8a8

    cfg, block = _quantized_block()
    projections = {}
    for path, layer in (("attn.qkv_proj", block.attn.qkv_proj), ("attn.out_proj", block.attn.out_proj),
                        ("mlp.fc1", block.mlp.fc1), ("mlp.fc2", block.mlp.fc2)):
        codes, scale, hb = w8a8.convert_weight(layer.weight, layer.scales, layer.biases, group_size=32, bits=8)
        projections[path] = w8a8.W8A8Projection(codes, scale, hb)
    x = mx.random.normal((1, 29, cfg.hidden_size)).astype(mx.bfloat16)
    base = block.mlp(x)
    base_lora = block.mlp(x, lora=_FakeLoRA(cfg))
    w8a8.attach_block(block, projections)
    hidden = block.mlp._swiglu_hidden(block.mlp._fc1_project(x), x=x)
    a = block.mlp._fc2_project(hidden)
    b = block.mlp._fc2_project(hidden, lora=_FakeLoRA(cfg))
    on = block.mlp(x)
    on_lora = block.mlp(x, lora=_FakeLoRA(cfg))
    w8a8.attach_block(block, None)
    off = block.mlp(x)
    mx.eval(base, base_lora, a, b, on, on_lora, off)
    assert mx.array_equal(a, b).item()
    assert mx.array_equal(off, base).item(), "detached block must be bit-identical"
    assert not mx.array_equal(on, base).item()
    assert _rel(on, base) < 0.05, _rel(on, base)
    assert _rel(on_lora, base_lora) < 0.05, _rel(on_lora, base_lora)
    assert _rel(on_lora - on, base_lora - base) < 0.05  # the bf16 LoRA delta is unchanged


def test_w8a8_streaming_switch_off_exact_on_close_and_converter_manifest():
    import importlib.util
    import json
    import tempfile
    from pathlib import Path

    from minimax_h3_mlx import w8a8
    from minimax_h3_mlx.quantize import QuantConfig, quantize_dit
    from minimax_h3_mlx.streaming import load_streaming_dit

    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("sb", here / "test_streaming_block.py")
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)
    spec = importlib.util.spec_from_file_location("conv", here.parent / "scripts" / "convert_int8_w8a8.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)

    mx.random.seed(0)
    cfg = sb.config()
    eager = MiniMaxH3DiT(cfg)
    quantize_dit(eager, QuantConfig(bits=8, group_size=32, quantize_adaln=True, adaln_bits=8))
    args = sb.inputs(cfg)
    want_v, want_a = eager(*args)
    mx.eval(want_v, want_a)
    from minimax_h3_mlx.adaln import ModulationCache

    def run(root, group=1):
        streamed, provider = load_streaming_dit(root, stream_block_group_size=group)
        cache = ModulationCache.build_streaming(streamed, provider, args[3], dtype=mx.float32)
        v, a = streamed(*args, modulation_cache=cache, block_provider=provider)
        mx.eval(v, a)
        return v, a, provider

    previous = w8a8.active_w8a8_dir()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "dit"
        root.mkdir()
        sb.write_checkpoint(root, eager, cfg)
        (root / "quant_config.json").write_text(json.dumps(
            {"bits": 8, "group_size": 32, "quantize_adaln": True, "adaln_bits": 8}))
        out = Path(directory) / "w8a8"
        assert conv.main(["--transformer", str(root), "--out", str(out), "--blocks", "1"]) == 0
        manifest = json.loads((out / w8a8.MANIFEST_NAME).read_text())
        assert sorted(manifest["blocks"]) == ["1"] and manifest["source_shards"]
        entry = manifest["blocks"]["1"]
        assert entry["sha256"] == conv.sha256_file(out / entry["file"])
        try:
            w8a8.set_w8a8_weights(None)
            off_v, off_a, off_provider = run(root)
            assert mx.array_equal(off_v, want_v).item() and mx.array_equal(off_a, want_a).item()
            w8a8.set_w8a8_weights(out)
            on_v, on_a, provider = run(root)
            assert provider.w8a8_blocks_loaded > 0
            # the converted block's checkpoint copy of the four projections is not read
            assert provider.logical_bytes_loaded < off_provider.logical_bytes_loaded
            grouped_v, grouped_a, _ = run(root, group=2)
            assert mx.array_equal(grouped_v, on_v).item() and mx.array_equal(grouped_a, on_a).item()
            assert not mx.array_equal(on_v, want_v).item()
            assert _rel(on_v, want_v) < 0.05, _rel(on_v, want_v)
            assert _rel(on_a, want_a) < 0.05, _rel(on_a, want_a)
            # capture mode: records rows + metrics for the selected block and leaves the output unchanged
            w8a8.set_w8a8_weights(None)
            cap_dir = Path(directory) / "acts"
            w8a8.set_linear_capture(w8a8.LinearCapture(cap_dir, blocks=[1], calls=[0], rows=8))
            cap_v, cap_a, _ = run(root)
            assert mx.array_equal(cap_v, want_v).item() and mx.array_equal(cap_a, want_a).item()
            records = [json.loads(line) for line in (cap_dir / "metrics.jsonl").read_text().splitlines()]
            assert sorted(r["layer"] for r in records) == ["attn.out_proj", "attn.qkv_proj", "mlp.fc1", "mlp.fc2"]
            for r in records:
                assert (cap_dir / r["file"]).is_file() and r["rows_saved"] == 8
                assert r["rel_err_current_q8g32"] < 0.02 and r["rel_err_w8a8_hadamard"] < 0.1, r
        finally:
            w8a8.set_w8a8_weights(previous)
            w8a8.set_linear_capture(None)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"all {len(tests)} fast-linear tests passed")
