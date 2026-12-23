"""The --w8a8-fused-* switches and the SDPA call grouping inside one DiT block: a bf16 block with W8A8
projections (head_dim 128 and a 96-wide RoPE, as in the model), a Turbo-LoRA stand-in in both namings and the fast
path's --lora-fused-* kernels, run with each switch off and on. The output bits must not change, and the kernel calls
are counted so that a switch whose eligibility check quietly sends it down the unfused path fails the test.

Run: pytest tests/test_fast_exact_block.py"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import dit, w8a8  # noqa: E402
from minimax_h3_mlx.config import DiTConfig  # noqa: E402


LORA_TARGETS = {
    # target -> output width; "diffusers" is the pDMD adapter's naming, "native" that of Turbo v4 and the reference adapters
    "diffusers": {"attn.to_q": "inner", "attn.to_k": "inner", "attn.to_v": "inner", "attn.to_out.0": "hidden",
                  "ff.net.0.proj": "ffn2", "ff.net.2": "hidden"},
    "native": {"attn.qkv_proj": "inner3", "attn.out_proj": "hidden", "mlp.fc1": "ffn2", "mlp.fc2": "hidden"},
}


class _LoRA:
    """Turbo-LoRA stand-in: (x @ A) @ B in bf16 with fixed random A, B per target."""

    def __init__(self, cfg: DiTConfig, naming: str, rank: int = 8) -> None:
        widths = {"inner": cfg.inner_dim, "inner3": 3 * cfg.inner_dim, "hidden": cfg.hidden_size,
                  "ffn2": 2 * cfg.ffn_hidden_size}
        inputs = {"attn.to_out.0": cfg.inner_dim, "attn.out_proj": cfg.inner_dim, "ff.net.2": cfg.ffn_hidden_size,
                  "mlp.fc2": cfg.ffn_hidden_size}
        self.ab = {}
        for name, width in LORA_TARGETS[naming].items():
            k = inputs.get(name, cfg.hidden_size)
            self.ab[name] = ((mx.random.normal((k, rank)) * 0.05).astype(mx.bfloat16),
                             (mx.random.normal((rank, widths[width])) * 0.05).astype(mx.bfloat16))
        mx.eval(self.ab)

    def has(self, name: str) -> bool:
        return name in self.ab

    def apply(self, name: str, x: mx.array) -> mx.array:
        a, b = self.ab[name]
        return (x @ a) @ b


def _block_case(naming: str, split_k: int, batch: int = 1, seq: int = 333, seed: int = 3):
    """A bf16 DiT block with W8A8 projections (head_dim 128 and a 96-wide RoPE, as in the model), its inputs and a
    LoRA stand-in."""
    from minimax_h3_mlx.dit import TransformerBlock

    cfg = DiTConfig(hidden_size=256, num_layers=1, token_refiner_num_layers=1, num_attention_heads=2,
                    attention_head_dim=128, ffn_hidden_size=512, time_embed_hidden_size=256,
                    adaln_out_features=6 * 3 * 256, final_adaln_out_features=2 * 256)
    mx.random.seed(seed)
    block = TransformerBlock(cfg)
    block.set_dtype(mx.bfloat16)
    mx.eval(block.parameters())
    projections = {}
    for path, layer in (("attn.qkv_proj", block.attn.qkv_proj), ("attn.out_proj", block.attn.out_proj),
                        ("mlp.fc1", block.mlp.fc1), ("mlp.fc2", block.mlp.fc2)):
        projections[path] = w8a8.W8A8Projection(*w8a8.convert_weight(layer.weight))
    w8a8.set_w8a8_fc2_split_k(split_k)
    w8a8.attach_block(block, projections)
    rows = 6
    modulation = tuple((mx.random.normal((rows, cfg.hidden_size)) * 0.3).astype(mx.bfloat16) for _ in range(6))
    angles = mx.random.uniform(0, 6.28, (seq, cfg.rotary_dim))
    rotary = (mx.cos(angles), mx.sin(angles))
    inputs = dict(x=mx.random.normal((batch, seq, cfg.hidden_size)).astype(mx.bfloat16), modulation=modulation,
                  adaln_indices=mx.random.randint(0, rows, (seq,)).astype(mx.int32), rotary=rotary)
    lora = _LoRA(cfg, naming)
    mx.eval(inputs)
    return block, inputs, lora


def _run(block, inputs, lora) -> mx.array:
    out = block(inputs["x"], inputs["modulation"], inputs["adaln_indices"], inputs["rotary"], None, lora)
    mx.eval(out)
    return out


@pytest.fixture
def fast_path():
    """The published fast path's block switches; every switch this file touches is put back afterwards."""
    dit.set_lora_fused_kernels(swiglu=True, residual=True, adaln=True, qkv=True, sdpa_out_concat=True)
    try:
        yield
    finally:
        dit.set_lora_fused_kernels()
        dit.set_sdpa_serial_heads(dit.SDPA_SERIAL_HEADS_DEFAULT)
        dit.set_sdpa_serial_min_rows(0)
        w8a8.set_w8a8_fused_residual(False)
        w8a8.set_w8a8_fused_swiglu_quant(False)
        w8a8.set_w8a8_fused_adaln_quant(False)
        w8a8.set_w8a8_fc2_split_k(0)
        w8a8.set_w8a8_tile(None)


def _count(monkeypatch, name: str) -> list[int]:
    calls = [0]
    real = getattr(w8a8, name)

    def counted(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(w8a8, name, counted)
    return calls


@pytest.mark.parametrize("naming,split_k,tile,batch", [
    ("diffusers", 0, None, 1),
    ("diffusers", 2, "128/64/4/2", 1),  # the published fast path: --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2
    ("diffusers", 4, None, 1),
    ("native", 2, None, 1),
    ("native", 0, None, 2),
])
def test_w8a8_fused_switches_give_the_same_block_bits(fast_path, monkeypatch, naming, split_k, tile, batch):
    w8a8.set_w8a8_tile(tile)
    block, inputs, lora = _block_case(naming, split_k, batch=batch)
    plain_quant = _count(monkeypatch, "quant_rows_int8_hadamard")
    ref = _run(block, inputs, lora)
    assert plain_quant[0] == 4  # qkv, out, fc1, fc2 each quantize their own input

    fused_gemm = _count(monkeypatch, "int8_gemm_gated_residual")
    adaln_quant = _count(monkeypatch, "quant_adaln_rows_int8_hadamard")
    swiglu_quant = _count(monkeypatch, "quant_lora_swiglu_rows_int8_hadamard")
    for residual, swiglu, adaln in ((True, False, False), (False, False, True), (True, True, False),
                                    (True, True, True)):
        w8a8.set_w8a8_fused_residual(residual)
        w8a8.set_w8a8_fused_swiglu_quant(swiglu)
        w8a8.set_w8a8_fused_adaln_quant(adaln)
        before = (plain_quant[0], fused_gemm[0], adaln_quant[0], swiglu_quant[0])
        out = _run(block, inputs, lora)
        assert out.dtype == ref.dtype and mx.array_equal(out, ref).item(), (residual, swiglu, adaln)
        ran = [now - was for now, was in zip((plain_quant[0], fused_gemm[0], adaln_quant[0], swiglu_quant[0]),
                                             before)]
        # each switch took its fused path (the eligibility checks fall back silently otherwise)
        assert ran[1] == (2 if residual else 0), ran  # out and fc2 GEMMs carry the gated residual
        assert ran[2] == (2 if adaln else 0), ran  # qkv and fc1 get their codes from the AdaLN kernel
        assert ran[3] == (1 if swiglu else 0), ran  # fc2 gets its codes from the SwiGLU kernel
        assert ran[0] == 4 - ran[2] - ran[3], ran
        assert block.attn.w8a8_qkv.prequant is None and block.mlp.w8a8_fc1.prequant is None


def test_w8a8_fused_switches_need_the_lora_fused_kernels(fast_path, monkeypatch):
    """Without --lora-fused-residual / --lora-fused-swiglu / --adaln-affine-metal the switches change nothing."""
    dit.set_lora_fused_kernels()
    block, inputs, lora = _block_case("diffusers", 2)
    ref = _run(block, inputs, lora)
    fused_gemm = _count(monkeypatch, "int8_gemm_gated_residual")
    adaln_quant = _count(monkeypatch, "quant_adaln_rows_int8_hadamard")
    swiglu_quant = _count(monkeypatch, "quant_lora_swiglu_rows_int8_hadamard")
    w8a8.set_w8a8_fused_residual(True)
    w8a8.set_w8a8_fused_swiglu_quant(True)
    w8a8.set_w8a8_fused_adaln_quant(True)
    assert mx.array_equal(_run(block, inputs, lora), ref).item()
    assert (fused_gemm[0], adaln_quant[0], swiglu_quant[0]) == (0, 0, 0)


def test_sdpa_min_rows_one_call_below_the_threshold_same_block_bits(fast_path, monkeypatch):
    block, inputs, lora = _block_case("diffusers", 2)
    seq = int(inputs["x"].shape[1])
    calls = [0]
    real = dit.sdpa_serial_head_groups

    def counted(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(dit, "sdpa_serial_head_groups", counted)
    ref = _run(block, inputs, lora)
    assert calls[0] == 1  # default: one head per call
    for rows, serial in ((seq + 1, False), (seq, True), (8000, False)):
        dit.set_sdpa_serial_min_rows(rows)
        before = calls[0]
        assert mx.array_equal(_run(block, inputs, lora), ref).item(), rows
        assert (calls[0] - before == 1) is serial, rows


@pytest.mark.parametrize("naming", ["diffusers", "native"])
def test_one_sdpa_call_over_all_heads_same_block_bits(fast_path, monkeypatch, naming):
    """--sdpa-serial-heads 0 (the M5 Ultra preset): one SDPA call over all heads instead of one per head, with and
    without the --w8a8-fused-* switches and the min-rows threshold."""
    block, inputs, lora = _block_case(naming, 2)
    calls = [0]
    real = dit.sdpa_serial_head_groups

    def counted(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(dit, "sdpa_serial_head_groups", counted)
    ref = _run(block, inputs, lora)
    assert calls[0] == 1
    for fused in (False, True):
        w8a8.set_w8a8_fused_residual(fused)
        w8a8.set_w8a8_fused_swiglu_quant(fused)
        w8a8.set_w8a8_fused_adaln_quant(fused)
        for min_rows in (0, 8000):
            dit.set_sdpa_serial_min_rows(min_rows)
            dit.set_sdpa_serial_heads(0)
            before = calls[0]
            assert mx.array_equal(_run(block, inputs, lora), ref).item(), (fused, min_rows)
            assert calls[0] == before  # the one-call path ran
            dit.set_sdpa_serial_heads(dit.SDPA_SERIAL_HEADS_DEFAULT)


@pytest.mark.parametrize("naming,kernel", [("diffusers", "lora_qkv_glue"), ("native", "lora_qkv_glue_joint")])
@pytest.mark.parametrize("weights", ["w8a8", "bf16"])
def test_lora_fused_qkv_same_block_bits_in_both_namings(fast_path, monkeypatch, naming, kernel, weights):
    """--lora-fused-qkv also fuses an adapter with one delta for the whole q/k/v projection (Turbo v4, the reference
    adapters), with converted and with plain projections; a batch of two still takes the MLX ops."""
    block, inputs, lora = _block_case(naming, 2)
    if weights == "bf16":
        w8a8.attach_block(block, None)
    calls = [0]
    real = getattr(dit, kernel)

    def counted(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(dit, kernel, counted)
    out = {}
    for on in (False, True):
        dit.set_lora_fused_kernels(swiglu=True, residual=True, adaln=True, qkv=on, sdpa_out_concat=True)
        out[on] = _run(block, inputs, lora)
        assert calls[0] == int(on)
    assert float(mx.max(mx.abs(out[True])).item()) > 0.0
    assert mx.array_equal(out[False], out[True]).item()
    block, inputs, lora = _block_case(naming, 2, batch=2)
    _run(block, inputs, lora)
    assert calls[0] == 1


def test_lora_fused_qkv_leaves_other_adapters_and_projections_to_the_mlx_ops(fast_path, monkeypatch):
    """An adapter with both kinds of targets, and a quantized projection whose scales are float16 (MLX then returns float32):
    no fused kernel, no error, the bits of the switch off."""
    from mlx import nn

    calls = [0]
    for kernel in ("lora_qkv_glue", "lora_qkv_glue_joint"):
        monkeypatch.setattr(dit, kernel, lambda *a, **k: calls.__setitem__(0, calls[0] + 1))
    for case in ("both", "float16 scales, native", "float16 scales, diffusers"):
        block, inputs, lora = _block_case("diffusers" if "diffusers" in case else "native", 2)
        if case == "both":
            lora.ab.update({k: v for k, v in _block_case("diffusers", 2)[2].ab.items() if k.startswith("attn.to_")
                            and k != "attn.to_out.0"})
        else:
            w8a8.attach_block(block, None)
            quantized = nn.QuantizedLinear.from_linear(block.attn.qkv_proj, group_size=64, bits=8)
            quantized.scales = quantized.scales.astype(mx.float16)
            block.attn.qkv_proj = quantized
            assert quantized(mx.zeros((1, 2, 256), mx.bfloat16)).dtype == mx.float32
        out = {}
        for on in (False, True):
            dit.set_lora_fused_kernels(swiglu=True, residual=True, adaln=True, qkv=on, sdpa_out_concat=True)
            out[on] = _run(block, inputs, lora)
        assert mx.array_equal(out[False], out[True]).item() and calls[0] == 0, case


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_lora_fused_qkv_joint_gives_the_bits_of_the_mlx_ops(dtype):
    from minimax_h3_mlx.dit import apply_rotary
    from minimax_h3_mlx.lora_fused import lora_qkv_glue_joint

    seq, heads = 37, 3
    qkv = mx.random.normal((1, seq, heads, 3, 128)).astype(dtype)
    delta = (mx.random.normal((1, seq, heads * 3 * 128)) * 0.1).astype(dtype)
    wq, wk = (mx.random.uniform(0.5, 1.5, (128,)).astype(dtype) for _ in range(2))
    turn = mx.random.uniform(0, 6.28, (seq, 48)).astype(mx.float32)
    cos, sin = (mx.concatenate([f(turn)] * 2, axis=-1).astype(dtype) for f in (mx.cos, mx.sin))
    q, k, v = (t.squeeze(3) for t in mx.split(qkv + delta.reshape(qkv.shape), 3, axis=3))
    q, k = mx.fast.rms_norm(q, wq, 1e-6), mx.fast.rms_norm(k, wk, 1e-6)
    q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    expected = (apply_rotary(q, cos, sin), apply_rotary(k, cos, sin), v)
    for got, want in zip(lora_qkv_glue_joint(qkv, delta, wq, wk, cos, sin, 1e-6), expected):
        assert mx.array_equal(got, want).item()


def test_lora_fused_qkv_joint_checks_its_shapes():
    from minimax_h3_mlx.lora_fused import lora_qkv_glue_joint

    qkv, weight = mx.zeros((1, 4, 2, 3, 128), mx.bfloat16), mx.ones((128,), mx.bfloat16)
    table = mx.ones((4, 96), mx.bfloat16)
    for delta, turn in ((mx.zeros((1, 4, 256), mx.bfloat16), table), (mx.zeros((1, 4, 768)), table),
                        (mx.zeros((1, 4, 768), mx.bfloat16), mx.ones((4, 64), mx.bfloat16)),
                        (mx.zeros((1, 4, 768), mx.bfloat16), mx.ones((3, 96), mx.bfloat16))):
        with pytest.raises(ValueError):
            lora_qkv_glue_joint(qkv, delta, weight, weight, turn, turn, 1e-6)
