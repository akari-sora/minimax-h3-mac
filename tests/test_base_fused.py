"""--base-fused-kernels: the fused kernels for a DiT block without a LoRA give the bits of the MLX ops they replace.

Three layers of proof: each kernel against those ops at the released model's widths (hidden 5376, 56 heads of 128,
FFN 14336) on ordinary and on extreme values; a whole block at those widths, each kernel off and on; and that the
fused kernel is what ran, by counting the calls of both the new kernels and the ones they replace and by breaking a
kernel on purpose and seeing the block's output change.

The kernels are Metal kernels: the tests need the GPU and skip without it. scripts/base_fused_probe.py repeats the
comparison at full row counts and times both sides.

Run: pytest tests/test_base_fused.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import base_fused, dit, fast_encoder, lora_fused, w8a8  # noqa: E402
from minimax_h3_mlx.config import DiTConfig  # noqa: E402

needs_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels need the GPU")

HIDDEN, HEADS, HEAD_DIM, FFN, ROTARY = 5376, 56, 128, 14336, 96
BF16 = mx.bfloat16
ALL = base_fused.KERNELS


def same_bits(a: mx.array, b: mx.array) -> bool:
    """Equal bit patterns, any NaN counting as any other (array_equal calls -0.0 and 0.0 equal)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == mx.int8:
        return bool(mx.array_equal(a, b).item())
    kind = {BF16: mx.uint16, mx.float32: mx.uint32}[a.dtype]
    return bool(mx.all((mx.view(a, kind) == mx.view(b, kind)) | (mx.isnan(a) & mx.isnan(b))).item())


def rows(shape, scale: float = 1.0, *, extreme: bool | str = False, seed: int = 0) -> mx.array:
    """bf16 test values; ``extreme`` adds zeros of both signs, all-zero rows, outliers, tiny and subnormal values, and
    ``extreme="nonfinite"`` also NaN, both infinities and the largest finite values, about one each per 4,000 values."""
    mx.random.seed(seed)
    x = (mx.random.normal(shape) * scale).astype(BF16)
    if extreme:
        pick = mx.random.randint(0, 40, shape)
        for value, where in ((0.0, 0), (-0.0, 1), (300.0, 2), (-300.0, 3), (1e-12, 4), (-1e-39, 5), (20.0, 6),
                             (-20.0, 7), (-90.0, 8), (90.0, 9)):
            x = mx.where(pick == where, mx.array(value, dtype=BF16), x)
        if extreme == "nonfinite":
            pick = mx.random.randint(0, 4000, shape)
            for where, value in enumerate((float("nan"), float("inf"), float("-inf"), 3.3e38, -3.3e38)):
                x = mx.where(pick == where, mx.array(value, dtype=BF16), x)
        zero_row = (mx.arange(shape[1] if len(shape) > 2 else shape[0]) % 17) == 3
        x = mx.where(zero_row.reshape((1, -1) + (1,) * (len(shape) - 2) if len(shape) > 2 else (-1, 1)),
                     mx.zeros((1,), dtype=BF16), x)
    mx.eval(x)
    return x


def rotary(seq: int) -> tuple[mx.array, mx.array]:
    angles = mx.random.uniform(0, 6.28, (seq, ROTARY))
    out = (mx.cos(angles), mx.sin(angles))
    mx.eval(out)
    return out


@pytest.fixture(autouse=True)
def switches_off():
    """Every process-wide switch this file touches goes back to its default."""
    yield
    base_fused.set_base_fused_kernels(())
    dit.set_lora_fused_kernels()
    dit.set_sdpa_serial_heads(dit.SDPA_SERIAL_HEADS_DEFAULT)
    dit.set_sdpa_serial_min_rows(0)
    w8a8.set_w8a8_fused_residual(False)
    w8a8.set_w8a8_fused_swiglu_quant(False)
    w8a8.set_w8a8_fused_adaln_quant(False)
    w8a8.set_w8a8_fc2_split_k(0)
    w8a8.set_w8a8_tile(None)


# --- one kernel at a time, at the model's widths ---------------------------------------------------------------------

@needs_gpu
@pytest.mark.parametrize("seq", [1, 7, 519])
@pytest.mark.parametrize("extreme", [False, True, "nonfinite"])
def test_qkv_glue_is_norm_rope_and_layout(seq, extreme):
    qkv = rows((1, seq, HEADS, 3, HEAD_DIM), 2.0, extreme=extreme, seed=1)
    q_norm, k_norm = nn.RMSNorm(HEAD_DIM, eps=1e-5), nn.RMSNorm(HEAD_DIM, eps=1e-5)
    q_norm.weight = rows((HEAD_DIM,), 0.3, seed=2) + mx.array(1.0, dtype=BF16)
    k_norm.weight = rows((HEAD_DIM,), 0.3, seed=3) + mx.array(1.0, dtype=BF16)
    cos, sin = rotary(seq)
    q = dit.apply_rotary(q_norm(qkv[:, :, :, 0]).transpose(0, 2, 1, 3), cos, sin)
    k = dit.apply_rotary(k_norm(qkv[:, :, :, 1]).transpose(0, 2, 1, 3), cos, sin)
    v = qkv[:, :, :, 2].transpose(0, 2, 1, 3)
    out = base_fused.qkv_glue(qkv, q_norm.weight, k_norm.weight, cos, sin, 1e-5)
    for name, got, want in zip("qkv", out, (q, k, v)):
        assert same_bits(got, mx.contiguous(want)), name


@needs_gpu
@pytest.mark.parametrize("extreme", [False, True, "nonfinite"])
def test_swiglu_is_silu_times_value(extreme):
    fused = rows((1, 519, 2 * FFN), 3.0, extreme=extreme, seed=4)
    want = nn.silu(fused[..., :FFN]) * fused[..., FFN:]
    assert same_bits(base_fused.swiglu(fused, FFN), want)


@needs_gpu
@pytest.mark.parametrize("batch,seq", [(1, 519), (2, 77)])
@pytest.mark.parametrize("extreme", [False, True, "nonfinite"])
def test_gated_residual_is_the_mlx_expression(batch, seq, extreme):
    base, proj = rows((batch, seq, HIDDEN), extreme=extreme, seed=5), rows((batch, seq, HIDDEN), extreme=extreme, seed=6)
    gate, idx = rows((9, HIDDEN), 0.4, seed=7), mx.random.randint(0, 9, (seq,)).astype(mx.int32)
    assert same_bits(base_fused.gated_residual(base, gate, idx, proj), base + gate[idx] * proj)


@needs_gpu
@pytest.mark.parametrize("extreme", [False, True, "nonfinite"])
def test_swiglu_quant_is_swiglu_then_quantization(extreme):
    fused = rows((519, 2 * FFN), 3.0, extreme=extreme, seed=8)
    hb = w8a8.hadamard_block(FFN)
    q_want, s_want = w8a8.quant_rows_int8_hadamard(nn.silu(fused[:, :FFN]) * fused[:, FFN:], hb)
    q, s = base_fused.quant_swiglu_rows(fused, hb)
    assert same_bits(q, q_want) and same_bits(s, s_want)


@needs_gpu
def test_the_widest_staged_row_loads_and_the_next_is_refused():
    """The kernels that stage a row in threadgroup memory: the limit is the width Metal really accepts."""
    limit = w8a8.STAGED_ROW_MAX
    assert limit == w8a8.LORA_SWIGLU_MAX_F == w8a8.ADALN_QUANT_MAX_K and limit % 64 == 0

    def calls(f: int, hb: int):
        fused, normed = mx.ones((3, 2 * f), dtype=BF16), mx.ones((1, 3, f), dtype=BF16)
        table, idx = mx.zeros((2, f), dtype=BF16), mx.zeros((3,), dtype=mx.int32)
        return (lambda: base_fused.quant_swiglu_rows(fused, hb),
                lambda: w8a8.quant_lora_swiglu_rows_int8_hadamard(fused, fused, hb, diffusers_order=True),
                lambda: w8a8.quant_adaln_rows_int8_hadamard(normed, table, table, idx, hb))

    for call in calls(limit, 64):
        mx.eval(call())
    for call in calls(limit + 32, 32):
        with pytest.raises(ValueError, match=str(limit)):
            call()


def projection(n: int, k: int, seed: int) -> w8a8.W8A8Projection:
    """Random int8 codes at a real projection's shape (converting a real-size bf16 weight needs several GB)."""
    codes = mx.random.randint(-127, 128, (n, k), key=mx.random.key(seed)).astype(mx.int8)
    scale = mx.random.uniform(1e-4, 3e-4, (n,), key=mx.random.key(seed + 1))
    mx.eval(codes, scale)
    return w8a8.W8A8Projection(codes, scale, w8a8.hadamard_block(k))


@needs_gpu
@pytest.mark.parametrize("extreme", [True, "nonfinite"])
@pytest.mark.parametrize("k,split_k,tile", [
    (HEADS * HEAD_DIM, 0, "128/64/4/2"),  # attention out_proj
    (HEADS * HEAD_DIM, 0, None),
    (FFN, 2, "128/64/4/2"),  # fc2 as the fast settings run it
    (FFN, 0, None),
    (FFN, 4, None),
])
def test_gemm_residual_is_projection_then_residual(k, split_k, tile, extreme):
    w8a8.set_w8a8_tile(tile)
    proj = projection(HIDDEN, k, seed=9)
    proj.split_k = split_k
    x, base = rows((1, 519, k), 0.5, extreme=extreme, seed=10), rows((1, 519, HIDDEN), extreme=extreme, seed=11)
    gate, idx = rows((9, HIDDEN), 0.4, seed=12), mx.random.randint(0, 9, (519,)).astype(mx.int32)
    want = base + gate[idx] * proj(x)
    assert same_bits(proj.gated_residual(x, base, gate, idx, None), want)


# --- a whole block ---------------------------------------------------------------------------------------------------

def make_block(*, w8: bool, split_k: int = 2, real: bool = True, seq: int = 519, batch: int = 1, seed: int = 20):
    """A bf16 DiT block and its inputs. ``real``: the released widths with random W8A8 codes (the float weights stay
    empty); otherwise a small block with float weights that the W8A8 codes are converted from."""
    mx.random.seed(seed)
    if real:
        cfg = DiTConfig(hidden_size=HIDDEN, num_layers=1, token_refiner_num_layers=1, num_attention_heads=HEADS,
                        attention_head_dim=HEAD_DIM, ffn_hidden_size=FFN, time_embed_hidden_size=64, time_embed_dim=64,
                        adaln_out_features=6 * 3 * HIDDEN, final_adaln_out_features=2 * HIDDEN)
    else:
        cfg = DiTConfig(hidden_size=256, num_layers=1, token_refiner_num_layers=1, num_attention_heads=2,
                        attention_head_dim=128, ffn_hidden_size=512, time_embed_hidden_size=256,
                        adaln_out_features=6 * 3 * 256, final_adaln_out_features=2 * 256)
    block = dit.TransformerBlock(cfg)
    block.set_dtype(BF16)
    if real:
        for owner, name in ((block.attn, "qkv_proj"), (block.attn, "out_proj"), (block.mlp, "fc1"), (block.mlp, "fc2")):
            getattr(owner, name).weight = mx.zeros((1, 1), dtype=BF16)
    mx.eval(block.parameters())
    if w8:
        w8a8.set_w8a8_fc2_split_k(split_k)
        if real:
            made = {"attn.qkv_proj": projection(3 * HEADS * HEAD_DIM, HIDDEN, 21),
                    "attn.out_proj": projection(HIDDEN, HEADS * HEAD_DIM, 23),
                    "mlp.fc1": projection(2 * FFN, HIDDEN, 25), "mlp.fc2": projection(HIDDEN, FFN, 27)}
        else:
            made = {path: w8a8.W8A8Projection(*w8a8.convert_weight(layer.weight)) for path, layer in (
                ("attn.qkv_proj", block.attn.qkv_proj), ("attn.out_proj", block.attn.out_proj),
                ("mlp.fc1", block.mlp.fc1), ("mlp.fc2", block.mlp.fc2))}
        w8a8.attach_block(block, made)
    hidden = cfg.hidden_size
    inputs = (rows((batch, seq, hidden), seed=seed + 1), tuple(rows((6, hidden), 0.3, seed=seed + 2 + i) for i in range(6)),
              mx.random.randint(0, 6, (seq,)).astype(mx.int32), rotary(seq))
    mx.eval(inputs)
    return block, inputs


def run(block, inputs, lora=None) -> mx.array:
    out = block(*inputs, None, lora)
    mx.eval(out)
    return out


def count(monkeypatch, module, name: str) -> list[int]:
    calls, real = [0], getattr(module, name)

    def counted(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


# kernels chosen -> what one W8A8 block must run: the new kernels' own counters
W8_CASES = [
    (("qkv",), {"qkv": 1}),
    (("swiglu",), {"swiglu": 1}),
    (("residual",), {"residual": 2}),
    (("w8a8-residual",), {"w8a8-residual": 2}),
    (("w8a8-residual", "w8a8-swiglu-quant"), {"w8a8-residual": 2, "w8a8-swiglu-quant": 1}),
    (ALL, {"qkv": 1, "w8a8-residual": 2, "w8a8-swiglu-quant": 1}),
]


@needs_gpu
@pytest.mark.parametrize("serial_heads", [0, 1])
def test_block_at_real_widths_same_bits_each_kernel_and_all(monkeypatch, serial_heads):
    """The 20-step settings: W8A8, tile 128/64/4/2, fc2 split in 2, AdaLN fused into the quantization."""
    w8a8.set_w8a8_tile("128/64/4/2")
    dit.set_lora_fused_kernels(adaln=True, sdpa_out_concat=True)
    dit.set_sdpa_serial_heads(serial_heads)
    w8a8.set_w8a8_fused_adaln_quant(True)
    block, inputs = make_block(w8=True)
    ref = run(block, inputs)
    assert float(mx.abs(ref - inputs[0]).max().item()) > 0  # the block did something
    rope, plain_quant = count(monkeypatch, dit, "apply_rotary"), count(monkeypatch, w8a8, "quant_rows_int8_hadamard")
    gemm, splitk = count(monkeypatch, w8a8, "int8_gemm"), count(monkeypatch, w8a8, "int8_gemm_splitk")
    for names, expected in W8_CASES:
        base_fused.set_base_fused_kernels(names)
        before = (rope[0], plain_quant[0], gemm[0], splitk[0])
        assert same_bits(run(block, inputs), ref), names
        assert dict(base_fused.CALLS) == expected and not base_fused.FALLBACKS, names
        ran = [now - was for now, was in zip((rope[0], plain_quant[0], gemm[0], splitk[0]), before)]
        # the replaced ops did not run: RoPE on q and k; out's and fc2's own quantization; out's and fc2's own GEMM
        assert ran[0] == (0 if "qkv" in names else 2), names
        assert ran[1] == (1 if "w8a8-swiglu-quant" in names else 2), names
        assert ran[2:] == ([2, 0] if "w8a8-residual" in names else [3, 1]), names


@needs_gpu
@pytest.mark.parametrize("w8,split_k,batch,adaln", [(False, 0, 1, False), (True, 0, 1, False), (True, 4, 1, True),
                                                    (True, 2, 2, True)])
def test_small_block_same_bits_other_settings(w8, split_k, batch, adaln):
    """Float projections, one-pass fc2, a batch of 2 (the q/k/v kernel takes one clip: it must fall back)."""
    dit.set_lora_fused_kernels(adaln=adaln)
    w8a8.set_w8a8_fused_adaln_quant(adaln)
    block, inputs = make_block(w8=w8, split_k=split_k, real=False, batch=batch, seq=333)
    ref = run(block, inputs)
    names = base_fused.base_fused_choice("all", w8a8=w8)
    base_fused.set_base_fused_kernels(names)
    assert same_bits(run(block, inputs), ref)
    expected = {"w8a8-residual": 2, "w8a8-swiglu-quant": 1} if w8 else {"residual": 2, "swiglu": 1}
    if batch == 1:
        expected["qkv"] = 1
    assert dict(base_fused.CALLS) == expected
    assert dict(base_fused.FALLBACKS) == ({} if batch == 1 else {"qkv": 1})
    if batch == 2:
        assert "qkv 0 (1 not eligible)" in base_fused.summary()


@needs_gpu
@pytest.mark.parametrize("name", ALL)
def test_breaking_a_kernel_changes_the_block(monkeypatch, name):
    """The block's output really comes from the fused kernel: a kernel that computes something else shows."""
    block, inputs = make_block(w8=name.startswith("w8a8-"), real=False, seq=65)
    base_fused.set_base_fused_kernels(("w8a8-residual", name) if name == "w8a8-swiglu-quant" else (name,))
    ref = run(block, inputs)
    if name == "qkv":
        real = base_fused.qkv_glue
        monkeypatch.setattr(base_fused, "qkv_glue", lambda *a, **k: (lambda q, kk, v: (q, kk, -v))(*real(*a, **k)))
    elif name == "w8a8-residual":
        real = w8a8.int8_gemm_gated_residual
        monkeypatch.setattr(w8a8, "int8_gemm_gated_residual", lambda *a, **k: -real(*a, **k))
    elif name == "w8a8-swiglu-quant":
        real = base_fused.quant_swiglu_rows
        monkeypatch.setattr(base_fused, "quant_swiglu_rows", lambda *a, **k: (lambda q, s: (-q, s))(*real(*a, **k)))
    else:
        attr = {"swiglu": "swiglu", "residual": "gated_residual"}[name]
        real = getattr(base_fused, attr)
        monkeypatch.setattr(base_fused, attr, lambda *a, **k: -real(*a, **k))
    assert not same_bits(run(block, inputs), ref)


class _LoRA:
    """Turbo-LoRA stand-in in the diffusers naming: (x @ A) @ B in bf16."""

    def __init__(self, block) -> None:
        h, inner, f = block.attn._hidden, block.attn._inner, block.mlp._ffn
        self.ab = {n: (rows((k, 4), 0.05, seed=40 + i), rows((4, w), 0.05, seed=60 + i)) for i, (n, k, w) in enumerate((
            ("attn.to_q", h, inner), ("attn.to_k", h, inner), ("attn.to_v", h, inner), ("attn.to_out.0", inner, h),
            ("ff.net.0.proj", h, 2 * f), ("ff.net.2", f, h)))}

    def has(self, name: str) -> bool:
        return name in self.ab

    def apply(self, name: str, x: mx.array) -> mx.array:
        a, b = self.ab[name]
        return (x @ a) @ b


@needs_gpu
def test_a_lora_block_never_takes_the_base_kernels():
    """The LoRA path, fused and not, is untouched: same bits, no base kernel called, none reported as a fallback."""
    block, inputs = make_block(w8=True, real=False, seq=333)
    lora = _LoRA(block)
    for fused in (False, True):
        dit.set_lora_fused_kernels(swiglu=fused, residual=fused, adaln=fused, qkv=fused)
        w8a8.set_w8a8_fused_residual(fused)
        w8a8.set_w8a8_fused_swiglu_quant(fused)
        w8a8.set_w8a8_fused_adaln_quant(fused)
        base_fused.set_base_fused_kernels(())
        ref = run(block, inputs, lora)
        base_fused.set_base_fused_kernels(ALL)
        assert same_bits(run(block, inputs, lora), ref), fused
        assert not base_fused.CALLS and not base_fused.FALLBACKS, fused
        assert not same_bits(run(block, inputs), ref)  # and without the LoRA the block is another computation


@needs_gpu
def test_off_by_default_and_the_lora_switches_alone_do_nothing_without_a_lora(monkeypatch):
    block, inputs = make_block(w8=True, real=False, seq=65)
    residual = count(monkeypatch, w8a8, "int8_gemm_gated_residual")
    ref = run(block, inputs)
    dit.set_lora_fused_kernels(swiglu=True, residual=True, qkv=True)
    w8a8.set_w8a8_fused_residual(True)
    w8a8.set_w8a8_fused_swiglu_quant(True)
    assert same_bits(run(block, inputs), ref)
    assert not base_fused.CALLS and residual[0] == 0


@needs_gpu
def test_mismatched_dtypes_fall_back_to_the_same_bits():
    """A float32 residual stream: no fused residual, the pending projection runs on its own."""
    block, (x, modulation, idx, rope) = make_block(w8=True, real=False, seq=65)
    gates = tuple(m.astype(mx.float32) if i in (2, 5) else m for i, m in enumerate(modulation))
    ref = run(block, (x, gates, idx, rope))
    base_fused.set_base_fused_kernels(ALL)
    assert same_bits(run(block, (x, gates, idx, rope)), ref)
    assert base_fused.FALLBACKS["w8a8-residual"] >= 1


@needs_gpu
@pytest.mark.parametrize("w8", [False, True])
def test_no_matching_silu_runs_the_mlx_ops_and_is_counted(monkeypatch, w8):
    """An MLX whose SiLU no form of the kernels matches: the SwiGLU stays with nn.silu, the other kernels still run."""
    block, inputs = make_block(w8=w8, real=False, seq=65)
    ref = run(block, inputs)
    monkeypatch.setattr(lora_fused, "silu_exp", lambda: None)
    base_fused.set_base_fused_kernels(base_fused.base_fused_choice("all", w8a8=w8))
    assert same_bits(run(block, inputs), ref)
    assert dict(base_fused.CALLS) == ({"qkv": 1, "w8a8-residual": 2} if w8 else {"qkv": 1, "residual": 2})
    assert dict(base_fused.FALLBACKS) == ({"w8a8-swiglu-quant": 1, "swiglu": 1} if w8 else {"swiglu": 1})


@needs_gpu
def test_capture_keeps_the_unfused_projections():
    """--w8a8-capture records the projections' inputs, so those blocks keep calling them one by one."""
    block, inputs = make_block(w8=True, real=False, seq=65)
    ref = run(block, inputs)
    seen: list[str] = []
    w8a8.attach_capture(block, lambda path, layer, x: seen.append(path))
    base_fused.set_base_fused_kernels(ALL)
    assert same_bits(run(block, inputs), ref)
    assert seen == ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
    assert base_fused.CALLS["w8a8-residual"] == 0 and base_fused.FALLBACKS["w8a8-residual"] == 2


@needs_gpu
def test_profiled_block_same_bits_and_the_fused_events():
    """--forward-profile-json evaluates every stage on its own: same bits, and the events name the fused passes."""
    from minimax_h3_mlx.forward_profile import ForwardPassProfiler, active_profiler

    block, inputs = make_block(w8=True, real=False, seq=65)
    ref = run(block, inputs)
    base_fused.set_base_fused_kernels(ALL)
    profiler = ForwardPassProfiler()
    with active_profiler(profiler):
        assert same_bits(run(block, inputs), ref)
    labels = [event["label"] for event in profiler.to_dict()["events"]]
    assert labels.count("attention.base_qkv_glue") == 1
    for gone in ("attention.qk_norm_v_layout", "attention.rotary_qk", "block.msa_gated_residual",
                 "block.mlp_gated_residual"):
        assert gone not in labels, gone


@needs_gpu
def test_token_refiner_block_same_bits():
    """The text refiner has no rotary table, no AdaLN and float projections: only the SwiGLU kernel applies there."""
    cfg = DiTConfig(hidden_size=256, num_layers=1, token_refiner_num_layers=1, num_attention_heads=2,
                    attention_head_dim=128, ffn_hidden_size=512, time_embed_hidden_size=256,
                    adaln_out_features=6 * 3 * 256, final_adaln_out_features=2 * 256)
    mx.random.seed(30)
    block = dit.TokenRefinerBlock(cfg)
    block.set_dtype(BF16)
    x = rows((1, 65, 256), seed=31)
    ref = block(x)
    base_fused.set_base_fused_kernels(ALL)
    assert same_bits(block(x), ref)
    assert dict(base_fused.CALLS) == {"swiglu": 1} and not base_fused.FALLBACKS


# --- choosing the kernels (no GPU) -----------------------------------------------------------------------------------

class _Loading(Exception):
    """Raised in place of loading a model."""


def _stop_at_loading(monkeypatch, pipeline) -> None:
    def from_pretrained(*args, **kwargs):
        raise _Loading

    monkeypatch.setattr(pipeline, "from_pretrained", from_pretrained)


def test_main_switches_the_kernels_on_every_run(monkeypatch, tmp_path, capsys):
    """``generate_cli.main()`` several times in one process: the list, ``all`` and off each reach the kernels, and
    nothing stays from the run before."""
    from minimax_h3_mlx import generate_cli
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

    monkeypatch.delenv(generate_cli.TURBO_LORA_ENV_VAR, raising=False)
    _stop_at_loading(monkeypatch, MiniMaxH3Pipeline)
    (tmp_path / w8a8.MANIFEST_NAME).write_text(json.dumps({"format": w8a8.FORMAT}))
    monkeypatch.setattr(w8a8, "set_w8a8_weights", lambda path: None)  # only read here; it would outlive this test
    common = ["x", "--checkpoint", str(tmp_path), "--resolution", "32x32", "-o", str(tmp_path / "x.mp4")]
    w8 = ["--w8a8-weights", str(tmp_path), "--stream-blocks"]
    note = "note: --base-fused-kernels does nothing where a LoRA applies"
    for flags, want, noted in (
        ([*w8, "--base-fused-kernels", "all"], ALL, False),
        ([], (), False),
        (["--base-fused-kernels", "all"], ("qkv", "swiglu", "residual"), False),
        ([*w8, "--base-fused-kernels", "w8a8-residual,qkv"], ("qkv", "w8a8-residual"), False),
        (["--base-fused-kernels", "qkv", "--turbo-lora", str(tmp_path)], ("qkv",), True),
        (["--turbo-lora", str(tmp_path)], (), False),
    ):
        base_fused.CALLS["qkv"] = 7  # a run starts counting at zero
        with pytest.raises(_Loading):
            generate_cli.main([*common, *flags])
        assert base_fused.active_kernels() == want and not base_fused.CALLS, flags
        assert (note in capsys.readouterr().err) == noted, flags


def test_the_image_cli_switches_them_off(monkeypatch, tmp_path):
    """The image model runs the same DiT blocks and its CLI has no such option: a video run's kernels must not stay."""
    from minimax_h3_mlx import image_cli
    from minimax_h3_mlx.image_pipeline import PImagePipeline

    _stop_at_loading(monkeypatch, PImagePipeline)
    monkeypatch.setattr(fast_encoder, "_ENABLED", True)
    lora = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(lora), {"x": mx.zeros((1,))}, metadata={"source": "p-image"})
    base_fused.set_base_fused_kernels(ALL)
    with pytest.raises(_Loading):
        image_cli.main(["--prompt", "x", "--out", str(tmp_path / "x.png"), "--p-image", str(tmp_path), "--checkpoint",
                        str(tmp_path), "--transformer", str(tmp_path), "--lora", str(lora)])
    assert base_fused.active_kernels() == () and not fast_encoder._ENABLED


def test_the_choice_of_kernels():
    choice = base_fused.base_fused_choice
    for spec in ("all,", " all ", ",all"):
        assert choice(spec, w8a8=True) == ALL and choice(spec, w8a8=False) == ("qkv", "swiglu", "residual")
    assert choice("off,", w8a8=False) == () and choice("qkv,", w8a8=False) == ("qkv",)
    assert choice("all", w8a8=True) == ALL and choice("off", w8a8=True) == () and choice(None, w8a8=False) == ()
    assert choice("all", w8a8=False) == ("qkv", "swiglu", "residual")
    assert choice("residual, qkv", w8a8=False) == ("qkv", "residual")
    for spec, w8 in (("w8a8-residual", False), ("w8a8-swiglu-quant", True), ("qvk", True), ("all,qkv", True)):
        with pytest.raises(ValueError):
            choice(spec, w8a8=w8)
    with pytest.raises(ValueError):
        base_fused.set_base_fused_kernels(("nope",))


def test_the_cli_checks_the_list(capsys):
    from minimax_h3_mlx.generate_cli import parse_args

    common = ["--checkpoint", "MODELS", "a fox"]
    assert parse_args(common).base_fused_kernels == "off"
    assert parse_args([*common, "--base-fused-kernels", "all"]).base_fused_kernels == "all"
    for bad in ("nope", "w8a8-residual"):
        with pytest.raises(SystemExit):
            parse_args([*common, "--base-fused-kernels", bad])
    assert "needs --w8a8-weights" in capsys.readouterr().err


def test_no_kernel_source_reads_a_delta():
    for src in (base_fused._QKV_BASE_SRC, base_fused._SWIGLU_BASE_SRC, base_fused._RESIDUAL_BASE_SRC,
                base_fused._QROT_SWIGLU_BASE_SRC, w8a8._no_delta(w8a8._GEMM_RES_SRC),
                w8a8._no_delta(w8a8._SPLITK_RES_REDUCE_SRC)):
        assert "delta" not in src and "ORDER" not in src
    assert np.array_equal(np.array(base_fused.KERNELS), np.array(ALL))
