"""Fused elementwise kernels for the Turbo-LoRA block path (opt-in, bit-exact with the MLX ops they replace).

With a Turbo LoRA active every projection's bf16 delta is added by a separate MLX op, and the
SwiGLU, the two gated residuals and the two AdaLN affines each run as 3-6 elementwise kernels over
15k x 5k-28k bf16 tensors. Each helper below does one pass and repeats the reference op order with a
bf16 rounding after every op, so the output is bit-identical (checked by research/attn2/check_lora_fused.py):

* ``lora_swiglu``: ``silu(gate + gate_delta) * (value + value_delta)`` (``--lora-fused-swiglu``)
* ``lora_gated_residual``: ``x + gate[idx] * (proj + delta)`` (``--lora-fused-residual``)
* ``adaln_affine``: ``normed * (1 + scale[idx]) + shift[idx]`` (``--adaln-affine-metal``)

``silu`` repeats ``mlx.nn.silu`` (``x * sigmoid(x)``) with MLX's own ``Sigmoid`` formula. That formula depends on the MLX
version, so :func:`silu_exp` checks which form this MLX has before a kernel with a SiLU is used.
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_SIGMOID_HEADER = r"""
struct H3Sigmoid {
  template <typename U>
  U operator()(U x) {
    auto y = 1 / (1 + H3_EXP(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
"""
# The exp inside MLX's Sigmoid: metal::exp in 0.32.0, metal::precise::exp in 0.32.4 and later.
_SILU_EXPS = ("metal::exp", "metal::precise::exp")
_SILU_SRC = "uint e = thread_position_in_grid.x; T g = x[e]; T sg = H3Sigmoid()(g); y[e] = g * sg;"
SAFE_MATH = {"math_mode": "safe"}  # what MLX uses when nothing is passed; the bits of these kernels depend on it


def sigmoid_header(exp: str | None = None) -> str:
    """``H3Sigmoid`` for the kernels, with ``exp`` or the form :func:`silu_exp` found."""
    exp = exp or silu_exp()
    if exp is None:
        raise RuntimeError("no form of the fused SiLU gives this MLX version's bits")
    return _SIGMOID_HEADER.replace("H3_EXP", exp)


@lru_cache(maxsize=1)
def silu_exp() -> str | None:
    """The exp that gives the fused kernels the bits of this MLX's ``nn.silu``; None when neither form does, and then
    the callers keep the MLX ops. Compares all 65,536 bf16 values (NaN counts as equal to NaN), once per process, on
    the GPU whatever the default device is: the kernels run there, and the CPU's SiLU has other bits."""
    with mx.stream(mx.gpu):
        x = mx.view(mx.arange(65536).astype(mx.uint16), mx.bfloat16)
        want = nn.silu(x)
        for number, exp in enumerate(_SILU_EXPS):
            got = mx.fast.metal_kernel(
                name=f"h3_silu_check_{number}", input_names=["x"], output_names=["y"], source=_SILU_SRC,
                header=sigmoid_header(exp), compile_options=SAFE_MATH,
            )(inputs=[x], template=[("T", x.dtype)], grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
            same = (mx.view(got, mx.uint16) == mx.view(want, mx.uint16)) | (mx.isnan(got) & mx.isnan(want))
            if mx.all(same).item():
                return exp
    return None

# ORDER 0: native H3 delta [gate; value]; ORDER 1: diffusers ``ff.net.0.proj`` delta [value; gate].
_SWIGLU_SRC = r"""
  for (uint e = 0; e < EPT; ++e) {
  const uint elem = thread_position_in_grid.x * EPT + e;
  const uint row = elem / F;
  const uint c = elem - row * F;
  const size_t base = (size_t)row * (2 * F);
  const uint gd = ORDER == 0 ? c : F + c;
  const uint vd = ORDER == 0 ? F + c : c;
  T g = fused[base + c] + delta[base + gd];
  T v = fused[base + F + c] + delta[base + vd];
  T sg = H3Sigmoid()(g);
  T act = g * sg;
  out[elem] = act * v;
  }
"""

_RESIDUAL_SRC = r"""
  for (uint e = 0; e < EPT; ++e) {
  const uint elem = thread_position_in_grid.x * EPT + e;
  const uint hidden = elem % H;
  const uint seq = (elem / H) % S;
  const uint grow = static_cast<uint>(indices[seq]);
  T branch = proj[elem] + delta[elem];
  T gated = gate[grow * H + hidden] * branch;
  out[elem] = base[elem] + gated;
  }
"""

_ADALN_SRC = r"""
  for (uint e = 0; e < EPT; ++e) {
  const uint elem = thread_position_in_grid.x * EPT + e;
  const uint hidden = elem % H;
  const uint seq = (elem / H) % S;
  const uint mrow = static_cast<uint>(indices[seq]);
  T one_plus = static_cast<T>(1.0f) + scale[mrow * H + hidden];
  T scaled = normed[elem] * one_plus;
  out[elem] = scaled + shift[mrow * H + hidden];
  }
"""


# Elements per thread (consecutive). The row width (F or H) must be a multiple of it; 1 otherwise.
_EPT = 4


def set_elements_per_thread(ept: int) -> None:
    global _EPT
    _EPT = max(1, int(ept))


def _ept(width: int) -> int:
    return _EPT if int(width) % _EPT == 0 else 1


@lru_cache(maxsize=None)
def _swiglu_kernel(header: str):
    return mx.fast.metal_kernel(name="h3_lora_swiglu", input_names=["fused", "delta"], output_names=["out"],
                                source=_SWIGLU_SRC, header=header, compile_options=SAFE_MATH)


@lru_cache(maxsize=None)
def _kernel(name: str):
    if name == "residual":
        return mx.fast.metal_kernel(name="h3_lora_gated_residual",
                                    input_names=["base", "gate", "indices", "proj", "delta"], output_names=["out"],
                                    source=_RESIDUAL_SRC, compile_options=SAFE_MATH)
    if name == "adaln":
        return mx.fast.metal_kernel(name="h3_adaln_affine", input_names=["normed", "scale", "shift", "indices"],
                                    output_names=["out"], source=_ADALN_SRC, compile_options=SAFE_MATH)
    raise KeyError(name)


def lora_swiglu(fused: mx.array, delta: mx.array, ffn: int, *, diffusers_order: bool) -> mx.array:
    """``silu(g + dg) * (v + dv)`` from the fused fc1 output ``[..., 2F]`` = [gate; value] and its LoRA delta."""
    ffn = int(ffn)
    if fused.shape != delta.shape or int(fused.shape[-1]) != 2 * ffn:
        raise ValueError(f"expected matching [..., {2 * ffn}] fused/delta, got {fused.shape} and {delta.shape}")
    if fused.dtype != delta.dtype:
        raise ValueError(f"fused/delta dtype mismatch: {fused.dtype} vs {delta.dtype}")
    out_shape = (*fused.shape[:-1], ffn)
    rows = fused.size // (2 * ffn)
    return _swiglu_kernel(sigmoid_header())(
        inputs=[fused, delta], template=[("T", fused.dtype), ("F", ffn), ("ORDER", 1 if diffusers_order else 0), ("EPT", _ept(ffn))],
        grid=(rows * ffn // _ept(ffn), 1, 1), threadgroup=(256, 1, 1), output_shapes=[out_shape], output_dtypes=[fused.dtype])[0]


def _check_rows(base, table, adaln_indices, *others):
    if len(base.shape) != 3:
        raise ValueError(f"expected rank-3 [B,S,H], got {base.shape}")
    for other in others:
        if other.shape != base.shape or other.dtype != base.dtype:
            raise ValueError(f"shape/dtype mismatch: {other.shape}/{other.dtype} vs {base.shape}/{base.dtype}")
    if len(table.shape) != 2 or int(table.shape[-1]) != int(base.shape[-1]) or table.dtype != base.dtype:
        raise ValueError(f"expected [rows,{base.shape[-1]}] {base.dtype} table, got {table.shape} {table.dtype}")
    if tuple(adaln_indices.shape) != (int(base.shape[1]),):
        raise ValueError(f"adaln_indices must have shape ({int(base.shape[1])},), got {adaln_indices.shape}")
    return adaln_indices if adaln_indices.dtype in (mx.int32, mx.uint32) else adaln_indices.astype(mx.int32)


def lora_gated_residual(base: mx.array, gate: mx.array, adaln_indices: mx.array, proj: mx.array,
                        delta: mx.array) -> mx.array:
    """``base + gate[adaln_indices] * (proj + delta)``; ``gate`` is the ``[rows, H]`` AdaLN table."""
    idx = _check_rows(base, gate, adaln_indices, proj, delta)
    _, seq, hidden = base.shape
    return _kernel("residual")(
        inputs=[base, gate, idx, proj, delta],
        template=[("T", base.dtype), ("S", int(seq)), ("H", int(hidden)), ("EPT", _ept(hidden))],
        grid=(int(base.size) // _ept(hidden), 1, 1), threadgroup=(256, 1, 1), output_shapes=[base.shape],
        output_dtypes=[base.dtype])[0]


def adaln_affine(normed: mx.array, scale: mx.array, shift: mx.array, adaln_indices: mx.array) -> mx.array:
    """``normed * (1 + scale[adaln_indices]) + shift[adaln_indices]`` with ``[rows, H]`` tables."""
    idx = _check_rows(normed, scale, adaln_indices)
    if shift.shape != scale.shape or shift.dtype != scale.dtype:
        raise ValueError(f"scale/shift mismatch: {scale.shape}/{scale.dtype} vs {shift.shape}/{shift.dtype}")
    _, seq, hidden = normed.shape
    return _kernel("adaln")(
        inputs=[normed, scale, shift, idx],
        template=[("T", normed.dtype), ("S", int(seq)), ("H", int(hidden)), ("EPT", _ept(hidden))],
        grid=(int(normed.size) // _ept(hidden), 1, 1), threadgroup=(256, 1, 1), output_shapes=[normed.shape],
        output_dtypes=[normed.dtype])[0]


# --lora-fused-qkv: one simdgroup per (token, head); lane l owns channels 4l..4l+3 of q, k and v.
# Repeats, per element and in order: the bf16 LoRA delta add, mx.fast.rms_norm (per-lane sum of 4
# squares, simd_sum, precise rsqrt, T(x * inv) then weight * that), apply_rotary's rotate-half with
# bf16 cos/sin (T(x*c) +/- T(partner*s)), and writes q/k/v as contiguous [H, S, D] for the SDPA.
_QKV_SRC = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint g = threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup;
  if (g >= S * H) return;
  const uint s = g / H;
  const uint h = g - s * H;
  const uint d0 = lane * 4;
  const size_t qkv_base = ((size_t)s * H + h) * (3 * D);
  const size_t dl_base = ((size_t)s * H + h) * D;
  const size_t out_base = ((size_t)h * S + s) * D;
  const float eps = as_type<float>(uint(EPS_BITS));
  // lanes 0..11 own channels 0..47 (partner +48 = lane+12), lanes 12..23 own 48..95 (partner lane-12)
  const ushort partner = lane < 12 ? ushort(lane + 12) : (lane < 24 ? ushort(lane - 12) : ushort(lane));
  for (uint which = 0; which < 2; ++which) {
    const device T* src = qkv + qkv_base + which * D + d0;
    const device T* dlt = (which == 0 ? dq : dk) + dl_base + d0;
    const device T* w = (which == 0 ? q_weight : k_weight) + d0;
    T x[4];
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
      x[i] = src[i] + dlt[i];
      float xi = x[i];
      acc += xi * xi;
    }
    acc = simd_sum(acc);
    const float inv = metal::precise::rsqrt(acc / static_cast<float>(D) + eps);
    T n[4];
    float pn[4];
    for (int i = 0; i < 4; ++i) {
      n[i] = w[i] * static_cast<T>(x[i] * inv);
    }
    for (int i = 0; i < 4; ++i) pn[i] = simd_shuffle(static_cast<float>(n[i]), partner);
    device T* dst = (which == 0 ? q_out : k_out) + out_base + d0;
    if (d0 < R) {
      const device T* cs = cosv + (size_t)s * R + d0;
      const device T* sn = sinv + (size_t)s * R + d0;
      for (int i = 0; i < 4; ++i) {
        T main = n[i] * cs[i];
        T rot = static_cast<T>(pn[i]) * sn[i];
        dst[i] = (d0 < R / 2) ? static_cast<T>(main - rot) : static_cast<T>(main + rot);
      }
    } else {
      for (int i = 0; i < 4; ++i) dst[i] = n[i];
    }
  }
  const device T* vs = qkv + qkv_base + 2 * D + d0;
  const device T* vd = dv + dl_base + d0;
  device T* vo = v_out + out_base + d0;
  for (int i = 0; i < 4; ++i) vo[i] = vs[i] + vd[i];
"""


@lru_cache(maxsize=None)
def _qkv_kernel():
    return mx.fast.metal_kernel(
        name="h3_lora_qkv_glue",
        input_names=["qkv", "dq", "dk", "dv", "q_weight", "k_weight", "cosv", "sinv"],
        output_names=["q_out", "k_out", "v_out"], source=_QKV_SRC, compile_options=SAFE_MATH)


# The same pass for an adapter with one delta for the whole interleaved projection ("attn.qkv_proj", the released naming).
def _edited(src: str, *edits: tuple[str, str]) -> str:
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"kernel source changed: {old!r} found {src.count(old)} times")
        src = src.replace(old, new)
    return src


_QKV_JOINT_SRC = _edited(
    _QKV_SRC,
    ("  const size_t dl_base = ((size_t)s * H + h) * D;\n", ""),
    ("(which == 0 ? dq : dk) + dl_base + d0", "delta + qkv_base + which * D + d0"),
    ("dv + dl_base + d0", "delta + qkv_base + 2 * D + d0"),
)


@lru_cache(maxsize=None)
def _qkv_joint_kernel():
    return mx.fast.metal_kernel(
        name="h3_lora_qkv_glue_joint",
        input_names=["qkv", "delta", "q_weight", "k_weight", "cosv", "sinv"],
        output_names=["q_out", "k_out", "v_out"], source=_QKV_JOINT_SRC, compile_options=SAFE_MATH)


def lora_qkv_glue(qkv: mx.array, dq: mx.array, dk: mx.array, dv: mx.array, q_weight: mx.array,
                  k_weight: mx.array, cos: mx.array, sin: mx.array, eps: float, sgs: int = 8):
    """q/k/v ``[B=1, H, S, D]`` from the raw interleaved projection ``[1, S, H, 3, D]`` and the three
    ``[1, S, H*D]`` LoRA deltas: delta add, per-head RMSNorm, RoPE on the first ``R`` channels.

    Bit-identical to ``q + dq -> q_norm -> transpose -> apply_rotary`` (and ``v + dv -> transpose``)."""
    if len(qkv.shape) != 5 or int(qkv.shape[0]) != 1 or int(qkv.shape[3]) != 3:
        raise ValueError(f"expected qkv [1, S, H, 3, D], got {qkv.shape}")
    _, seq, heads, _, head_dim = (int(v) for v in qkv.shape)
    rot = int(cos.shape[-1])
    if head_dim != 128 or rot != 96 or tuple(cos.shape) != (seq, rot) or cos.shape != sin.shape:
        raise ValueError(f"lora_qkv_glue is laid out for head_dim 128 and [S, 96] rotary tables, got {head_dim}, "
                         f"{cos.shape}, {sin.shape}")
    for d in (dq, dk, dv):
        if int(d.size) != seq * heads * head_dim or d.dtype != qkv.dtype:
            raise ValueError(f"delta {d.shape}/{d.dtype} does not match qkv {qkv.shape}/{qkv.dtype}")
    eps_bits = int(np.array(float(eps), dtype=np.float32).view(np.uint32))
    out_shape = (1, heads, seq, head_dim)
    groups = (seq * heads + sgs - 1) // sgs
    return tuple(_qkv_kernel()(
        inputs=[qkv, dq, dk, dv, q_weight.astype(qkv.dtype), k_weight.astype(qkv.dtype),
                cos.astype(qkv.dtype), sin.astype(qkv.dtype)],
        template=[("T", qkv.dtype), ("S", seq), ("H", heads), ("D", head_dim), ("R", rot), ("SGS", int(sgs)),
                  ("EPS_BITS", eps_bits)],
        grid=(groups * sgs * 32, 1, 1), threadgroup=(sgs * 32, 1, 1),
        output_shapes=[out_shape] * 3, output_dtypes=[qkv.dtype] * 3))


def lora_qkv_glue_joint(qkv: mx.array, delta: mx.array, q_weight: mx.array, k_weight: mx.array, cos: mx.array,
                        sin: mx.array, eps: float, sgs: int = 8):
    """:func:`lora_qkv_glue` with one ``[1, S, H*3*D]`` delta laid out as the projection itself.

    Bit-identical to ``qkv + delta -> split -> q_norm / k_norm -> transpose -> apply_rotary``."""
    if len(qkv.shape) != 5 or int(qkv.shape[0]) != 1 or int(qkv.shape[3]) != 3:
        raise ValueError(f"expected qkv [1, S, H, 3, D], got {qkv.shape}")
    _, seq, heads, _, head_dim = (int(v) for v in qkv.shape)
    rot = int(cos.shape[-1])
    if head_dim != 128 or rot != 96 or tuple(cos.shape) != (seq, rot) or cos.shape != sin.shape:
        raise ValueError(f"lora_qkv_glue_joint is laid out for head_dim 128 and [S, 96] rotary tables, got {head_dim}, "
                         f"{cos.shape}, {sin.shape}")
    if int(delta.size) != int(qkv.size) or delta.dtype != qkv.dtype:
        raise ValueError(f"delta {delta.shape}/{delta.dtype} does not match qkv {qkv.shape}/{qkv.dtype}")
    eps_bits = int(np.array(float(eps), dtype=np.float32).view(np.uint32))
    out_shape = (1, heads, seq, head_dim)
    groups = (seq * heads + sgs - 1) // sgs
    return tuple(_qkv_joint_kernel()(
        inputs=[qkv, delta, q_weight.astype(qkv.dtype), k_weight.astype(qkv.dtype), cos.astype(qkv.dtype),
                sin.astype(qkv.dtype)],
        template=[("T", qkv.dtype), ("S", seq), ("H", heads), ("D", head_dim), ("R", rot), ("SGS", int(sgs)),
                  ("EPS_BITS", eps_bits)],
        grid=(groups * sgs * 32, 1, 1), threadgroup=(sgs * 32, 1, 1),
        output_shapes=[out_shape] * 3, output_dtypes=[qkv.dtype] * 3))
