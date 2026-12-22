"""Fused kernels for a DiT block that runs without a LoRA (opt-in, ``--base-fused-kernels``).

The fused kernels of lora_fused.py and the ``--w8a8-fused-*`` epilogues take a LoRA delta as an input, so a block
without a LoRA (the base model at 20 steps, for example) ran the separate MLX ops instead. The five kernels here are
the same passes without the delta. Each repeats the MLX ops it replaces in the same order with a bf16 rounding after
every op, so the output bits are the same:

* ``qkv``: q/k RMSNorm, RoPE and the ``[B, H, S, D]`` layout of q, k and v in one pass
* ``swiglu``: ``silu(gate) * value``
* ``residual``: ``x + gate[idx] * proj``
* ``w8a8-residual``: the gated residual inside the out / fc2 int8 GEMM epilogue (the projection is never written)
* ``w8a8-swiglu-quant``: ``silu(gate) * value`` inside fc2's rotate-and-quantize. Without a LoRA nothing else reads the
  SwiGLU output, so it is not written at all.

The two ``w8a8-*`` kernels need ``--w8a8-weights`` and take over from ``residual`` / ``swiglu`` in a block that has the
converted projections. ``CALLS`` counts what ran and ``FALLBACKS`` what was asked for but not eligible, because a
fallback gives the same output and would otherwise go unnoticed.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import mlx.core as mx
import numpy as np

from .lora_fused import _QKV_SRC, _RESIDUAL_SRC, _SWIGLU_SRC, SAFE_MATH, _check_rows, _ept, sigmoid_header
from .w8a8 import _QROT_LORA_SWIGLU_SRC, LORA_SWIGLU_MAX_F

KERNELS = ("qkv", "swiglu", "residual", "w8a8-residual", "w8a8-swiglu-quant")
W8A8_KERNELS = tuple(name for name in KERNELS if name.startswith("w8a8-"))

_enabled: frozenset[str] = frozenset()
CALLS: Counter[str] = Counter()
FALLBACKS: Counter[str] = Counter()


def _names(spec: str | None) -> list[str]:
    return [part.strip() for part in (spec or "").split(",") if part.strip()]


def parse_kernels(spec: str | None) -> tuple[str, ...]:
    """``"all"`` or a comma-separated list of :data:`KERNELS`, in KERNELS order; empty for None, "" and "off"."""
    names = _names(spec)
    if names in ([], ["off"]):
        return ()
    if names == ["all"]:
        return KERNELS
    unknown = sorted(set(names) - set(KERNELS))
    if unknown:
        raise ValueError(f"unknown base fused kernel {', '.join(unknown)}; use all, off or a list of {', '.join(KERNELS)}")
    return tuple(name for name in KERNELS if name in names)


def base_fused_choice(spec: str | None, *, w8a8: bool) -> tuple[str, ...]:
    """The kernels ``--base-fused-kernels SPEC`` turns on; ``w8a8``: whether --w8a8-weights is set. ``all`` leaves the
    ``w8a8-*`` ones out without the weights; naming one without them, or without what it builds on, is an error."""
    names = parse_kernels(spec)
    if not w8a8:
        if _names(spec) == ["all"]:
            return tuple(name for name in names if name not in W8A8_KERNELS)
        needs = [name for name in names if name in W8A8_KERNELS]
        if needs:
            raise ValueError(f"base fused kernel {', '.join(needs)} needs --w8a8-weights")
    if "w8a8-swiglu-quant" in names and "w8a8-residual" not in names:
        raise ValueError("base fused kernel w8a8-swiglu-quant needs w8a8-residual")
    return names


def set_base_fused_kernels(names) -> None:
    """Choose the kernels (an iterable of :data:`KERNELS`; empty = off) and start the counters at zero."""
    global _enabled
    chosen = frozenset(names)
    if chosen - set(KERNELS):
        raise ValueError(f"unknown base fused kernel {', '.join(sorted(chosen - set(KERNELS)))}")
    _enabled = chosen
    CALLS.clear()
    FALLBACKS.clear()


def enabled(name: str) -> bool:
    return name in _enabled


def active_kernels() -> tuple[str, ...]:
    return tuple(name for name in KERNELS if name in _enabled)


def summary() -> str:
    """One log line: how often each chosen kernel was called, and how often it was not eligible."""
    parts = []
    for name in active_kernels():
        missed = f" ({FALLBACKS[name]} not eligible)" if FALLBACKS[name] else ""
        parts.append(f"{name} {CALLS[name]}{missed}")
    return "base fused kernels: " + ", ".join(parts)


def _without(src: str, *edits: tuple[str, str]) -> str:
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"kernel source changed: {old!r} found {src.count(old)} times")
        src = src.replace(old, new)
    if "delta" in src or "dlt" in src:
        raise RuntimeError("kernel source still reads a LoRA delta")
    return src


_QKV_BASE_SRC = _without(
    _QKV_SRC,
    ("  const size_t dl_base = ((size_t)s * H + h) * D;\n", ""),
    ("    const device T* dlt = (which == 0 ? dq : dk) + dl_base + d0;\n", ""),
    ("x[i] = src[i] + dlt[i];", "x[i] = src[i];"),
    ("  const device T* vd = dv + dl_base + d0;\n", ""),
    ("vo[i] = vs[i] + vd[i];", "vo[i] = vs[i];"),
)
_SWIGLU_BASE_SRC = _without(
    _SWIGLU_SRC,
    ("  const uint gd = ORDER == 0 ? c : F + c;\n", ""),
    ("  const uint vd = ORDER == 0 ? F + c : c;\n", ""),
    ("T g = fused[base + c] + delta[base + gd];", "T g = fused[base + c];"),
    ("T v = fused[base + F + c] + delta[base + vd];", "T v = fused[base + F + c];"),
)
_RESIDUAL_BASE_SRC = _without(
    _RESIDUAL_SRC,
    ("  T branch = proj[elem] + delta[elem];\n", ""),
    ("* branch;", "* proj[elem];"),
)
_QROT_SWIGLU_BASE_SRC = _without(
    _QROT_LORA_SWIGLU_SRC,
    ("\n  const device T* dr = delta + (size_t)row * 2 * K;", ""),
    ("          const int gd = ORDER == 0 ? c : K + c;\n", ""),
    ("          const int vd = ORDER == 0 ? K + c : c;\n", ""),
    ("T g = fr[c] + dr[gd];", "T g = fr[c];"),
    ("T up = fr[K + c] + dr[vd];", "T up = fr[K + c];"),
    ("          h[(size_t)row * K + c] = o;\n", ""),
)


@lru_cache(maxsize=None)
def _kernel(name: str, header: str = ""):
    """``header``: the SiLU form of this MLX (lora_fused.sigmoid_header) for the two kernels with a SwiGLU."""
    if name == "qkv":
        return mx.fast.metal_kernel(
            name="h3_base_qkv_glue", input_names=["qkv", "q_weight", "k_weight", "cosv", "sinv"],
            output_names=["q_out", "k_out", "v_out"], source=_QKV_BASE_SRC, compile_options=SAFE_MATH)
    if name == "swiglu":
        return mx.fast.metal_kernel(name="h3_base_swiglu", input_names=["fused"], output_names=["out"],
                                    source=_SWIGLU_BASE_SRC, header=header, compile_options=SAFE_MATH)
    if name == "residual":
        return mx.fast.metal_kernel(name="h3_base_gated_residual", input_names=["base", "gate", "indices", "proj"],
                                    output_names=["out"], source=_RESIDUAL_BASE_SRC, compile_options=SAFE_MATH)
    if name == "w8a8-swiglu-quant":
        return mx.fast.metal_kernel(name="w8a8_qrot_base_swiglu", input_names=["fused"], output_names=["q", "sx"],
                                    source=_QROT_SWIGLU_BASE_SRC, header=header, ensure_row_contiguous=True,
                                    compile_options=SAFE_MATH)
    raise KeyError(name)


def qkv_glue(qkv: mx.array, q_weight: mx.array, k_weight: mx.array, cos: mx.array, sin: mx.array, eps: float,
             sgs: int = 8) -> tuple[mx.array, mx.array, mx.array]:
    """q/k/v ``[1, H, S, D]`` from the interleaved projection ``[1, S, H, 3, D]``: the bits of ``q_norm`` / ``k_norm``
    -> transpose -> ``apply_rotary`` (v: transpose only)."""
    if len(qkv.shape) != 5 or int(qkv.shape[0]) != 1 or int(qkv.shape[3]) != 3:
        raise ValueError(f"expected qkv [1, S, H, 3, D], got {qkv.shape}")
    _, seq, heads, _, head_dim = (int(v) for v in qkv.shape)
    rot = int(cos.shape[-1])
    if head_dim != 128 or rot != 96 or tuple(cos.shape) != (seq, rot) or cos.shape != sin.shape:
        raise ValueError(f"qkv_glue is laid out for head_dim 128 and [S, 96] rotary tables, got {head_dim}, "
                         f"{cos.shape}, {sin.shape}")
    eps_bits = int(np.array(float(eps), dtype=np.float32).view(np.uint32))
    out_shape = (1, heads, seq, head_dim)
    groups = (seq * heads + sgs - 1) // sgs
    return tuple(_kernel("qkv")(
        inputs=[qkv, q_weight.astype(qkv.dtype), k_weight.astype(qkv.dtype), cos.astype(qkv.dtype),
                sin.astype(qkv.dtype)],
        template=[("T", qkv.dtype), ("S", seq), ("H", heads), ("D", head_dim), ("R", rot), ("SGS", int(sgs)),
                  ("EPS_BITS", eps_bits)],
        grid=(groups * sgs * 32, 1, 1), threadgroup=(sgs * 32, 1, 1),
        output_shapes=[out_shape] * 3, output_dtypes=[qkv.dtype] * 3))


def swiglu(fused: mx.array, ffn: int) -> mx.array:
    """``nn.silu(gate) * value`` from the fused fc1 output ``[..., 2F]`` = [gate; value]."""
    ffn = int(ffn)
    if int(fused.shape[-1]) != 2 * ffn:
        raise ValueError(f"expected [..., {2 * ffn}], got {fused.shape}")
    rows = fused.size // (2 * ffn)
    return _kernel("swiglu", sigmoid_header())(
        inputs=[fused], template=[("T", fused.dtype), ("F", ffn), ("EPT", _ept(ffn))],
        grid=(rows * ffn // _ept(ffn), 1, 1), threadgroup=(256, 1, 1), output_shapes=[(*fused.shape[:-1], ffn)],
        output_dtypes=[fused.dtype])[0]


def gated_residual(base: mx.array, gate: mx.array, adaln_indices: mx.array, proj: mx.array) -> mx.array:
    """``base + gate[adaln_indices] * proj``; ``gate`` is the ``[rows, H]`` AdaLN table."""
    idx = _check_rows(base, gate, adaln_indices, proj)
    _, seq, hidden = base.shape
    return _kernel("residual")(
        inputs=[base, gate, idx, proj],
        template=[("T", base.dtype), ("S", int(seq)), ("H", int(hidden)), ("EPT", _ept(hidden))],
        grid=(int(base.size) // _ept(hidden), 1, 1), threadgroup=(256, 1, 1), output_shapes=[base.shape],
        output_dtypes=[base.dtype])[0]


def quant_swiglu_rows(fused: mx.array, hb: int, nsgq: int = 8) -> tuple[mx.array, mx.array]:
    """``quant_rows_int8_hadamard(swiglu(fused))`` in one kernel: (codes [M, F], scale [M]) from ``fused`` [M, 2F].

    w8a8.quant_swiglu_rows_int8_hadamard is a different kernel: it keeps float32 through the SwiGLU (the video
    decoder's FFN), so its codes are not the DiT's."""
    m, k2 = (int(v) for v in fused.shape)
    f = k2 // 2
    if k2 % 2 or f % hb or hb % 32 or f > LORA_SWIGLU_MAX_F:
        raise ValueError(f"SwiGLU quantization needs F % {hb} == 0 and F <= {LORA_SWIGLU_MAX_F}, got width {k2}")
    q, s = _kernel("w8a8-swiglu-quant", sigmoid_header())(
        inputs=[fused], template=[("T", fused.dtype), ("EPL", hb // 32), ("NSGQ", nsgq), ("F", f)],
        grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
        output_shapes=[(m, f), (m,)], output_dtypes=[mx.int8, mx.float32])
    return q, s


class PendingProjection:
    """``w8a8-residual``: an out / fc2 projection handed to the block unrun, so that its GEMM can write the gated
    residual. ``inp`` is None when ``quantized`` (codes, scales) was made straight from the fc1 output."""

    __slots__ = ("proj", "inp", "quantized", "dtype")

    def __init__(self, proj, inp: mx.array | None, dtype, quantized: tuple[mx.array, mx.array] | None = None) -> None:
        self.proj, self.inp, self.dtype, self.quantized = proj, inp, dtype, quantized

    def project(self, like: mx.array) -> mx.array:
        """The plain projection, shaped like ``like`` (when the block's dtypes rule the fused residual out)."""
        if self.quantized is None:
            return self.proj(self.inp)
        return self.proj._gemm(*self.quantized, self.dtype).reshape(like.shape)

    def gated_residual(self, base: mx.array, gate: mx.array, indices: mx.array) -> mx.array:
        return self.proj.gated_residual(self.inp, base, gate, indices, None, quantized=self.quantized)


def projection_ready(module, attr: str) -> bool:
    """Whether ``module``'s W8A8 projection ``attr`` can carry the residual: attached, no bias, inputs not captured."""
    proj = getattr(module, attr, None)
    return proj is not None and proj.bias is None and getattr(module, "linear_capture", None) is None
