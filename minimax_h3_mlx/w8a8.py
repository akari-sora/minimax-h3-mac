"""W8A8 linear projections on the Apple GPU matrix units (opt-in, ``--w8a8-weights``).

y = x @ W.T computed as int8 x int8 -> int32 on the matrix units (MetalPerformancePrimitives
``matmul2d``, Metal 4), which run int8 at twice the bf16 rate on Apple M6 (38 vs 20 TOPS measured).

* Weights are converted offline (``scripts/convert_int8_w8a8.py``): the affine g32 int8 checkpoint
  is dequantized, rotated by an orthonormal block-diagonal Hadamard matrix H along K (blocks of
  ``hb``, 256 for the H3 shapes), and quantized symmetric int8 per output channel.
* At run time one fused kernel rotates each token's activations by the same H (fast Walsh-Hadamard
  transform inside a simdgroup) and quantizes them symmetric int8 per token. Because H is
  orthonormal, (x H)(W H)^T = x W^T; the rotation spreads outlier activation channels so per-token
  int8 keeps ~1.4% relative error instead of 7-9%.
* The GEMM epilogue applies the per-token and per-channel scales and writes bf16.

LoRA deltas are not part of this: the engine adds them in bf16 on the unrotated input, outside the
base projection. Apple M6, 15,476 rows, off-device bench (research/m6-matmul/results/14): qkv 117 ms,
out 38 ms, fc1 155 ms, fc2 101 ms vs 241 / 76 / 327 / 253 ms for MLX q8g32.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

FORMAT = "minimax-h3-w8a8-hadamard-v1"
MANIFEST_NAME = "w8a8_manifest.json"
# block-relative module path -> (owner attribute on TransformerBlock, attribute set on the owner)
LAYERS = {
    "attn.qkv_proj": ("attn", "w8a8_qkv"),
    "attn.out_proj": ("attn", "w8a8_out"),
    "mlp.fc1": ("mlp", "w8a8_fc1"),
    "mlp.fc2": ("mlp", "w8a8_fc2"),
}

_HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n"
_GEMM_SRC = r"""
  const int M = a_shape[0];
  const int K = a_shape[1];
  const int N = b_shape[0];
  const int tiles_n = (N + TN - 1) / TN;
  const int tiles_m = (M + TM - 1) / TM;
  // linear tile id -> (tm, tn) with column-major walk inside groups of SWZ tile-rows
  int tid = threadgroup_position_in_grid.x;
  int group = tid / (SWZ * tiles_n);
  int in_group = tid - group * SWZ * tiles_n;
  int rows_here = min(SWZ, tiles_m - group * SWZ);
  int tm = group * SWZ + in_group % rows_here;
  int tn = in_group / rows_here;
  if (tm >= tiles_m || tn >= tiles_n) return;

  auto tA = metal::tensor<device AT, metal::dextents<int32_t, 2>, metal::tensor_inline>(
      (device AT*)a, metal::dextents<int32_t, 2>(K, M));
  auto tB = metal::tensor<device BT, metal::dextents<int32_t, 2>, metal::tensor_inline>(
      (device BT*)b, metal::dextents<int32_t, 2>(K, N));
  const int m0 = tm * TM, n0 = tn * TN;


  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(metal::dynamic_extent), false, true, RELAX);
  matmul2d<desc, metal::execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), CT>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = CT(0);
  if (m0 + TM <= M) {
    auto mA = tA.template slice<metal::dynamic_extent, TM>(0, m0);
    auto mB = tB.template slice<metal::dynamic_extent, TN>(0, n0);
    op.run(mA, mB, cT);
  } else {
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    op.run(mA, mB, cT);
  }
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      int n = n0 + idx[0];
      int m = m0 + idx[1];
      if (m < M && n < N) {
        y[(size_t)m * N + n] = static_cast<OT>(float(cT[i]) * float(sa[m]) * float(sb[n]));
      }
    }
  }
"""
# split-K: threadgroup (tile, split) computes the int32 partial product over K-slice `split` and stores it; the
# reduction adds the slices (int32, exact, so the result is bit-identical to one pass) and applies the same epilogue.
_GEMM_SPLITK_SRC = r"""
  const int M = a_shape[0];
  const int K = a_shape[1];
  const int N = b_shape[0];
  const int KC = K / KS;
  const int tiles_n = (N + TN - 1) / TN;
  const int tiles_m = (M + TM - 1) / TM;
  const int tiles = tiles_n * tiles_m;
  int tid = threadgroup_position_in_grid.x;
  const int split = tid / tiles;
  tid -= split * tiles;
  int group = tid / (SWZ * tiles_n);
  int in_group = tid - group * SWZ * tiles_n;
  int rows_here = min(SWZ, tiles_m - group * SWZ);
  int tm = group * SWZ + in_group % rows_here;
  int tn = in_group / rows_here;
  if (tm >= tiles_m || tn >= tiles_n) return;

  const int k0 = split * KC;
  auto tA = metal::tensor<device AT, metal::dextents<int32_t, 2>, metal::tensor_inline>(
      (device AT*)a + k0, metal::dextents<int32_t, 2>(KC, M), metal::array<int32_t, 2>({1, K}));
  auto tB = metal::tensor<device BT, metal::dextents<int32_t, 2>, metal::tensor_inline>(
      (device BT*)b + k0, metal::dextents<int32_t, 2>(KC, N), metal::array<int32_t, 2>({1, K}));
  const int m0 = tm * TM, n0 = tn * TN;

  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(metal::dynamic_extent), false, true, RELAX);
  matmul2d<desc, metal::execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), CT>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = CT(0);
  if (m0 + TM <= M) {
    auto mA = tA.template slice<metal::dynamic_extent, TM>(0, m0);
    auto mB = tB.template slice<metal::dynamic_extent, TN>(0, n0);
    op.run(mA, mB, cT);
  } else {
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    op.run(mA, mB, cT);
  }
  device int* out = part + (size_t)split * M * N;
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      int n = n0 + idx[0];
      int m = m0 + idx[1];
      if (m < M && n < N) out[(size_t)m * N + n] = int(cT[i]);
    }
  }
"""
_SPLITK_REDUCE_SRC = r"""
  const uint e = thread_position_in_grid.x;
  const uint N = sb_shape[0];
  const uint MN = part_shape[0] / KS;
  if (e >= MN) return;
  int acc = part[e];
  for (int s = 1; s < KS; ++s) acc += part[(size_t)s * MN + e];
  const uint m = e / N, n = e - m * N;
  y[e] = static_cast<OT>(float(acc) * float(sa[m]) * float(sb[n]));
"""
_QROT_SRC = r"""
  // one threadgroup per row; each simdgroup rotates HB = 32*EPL contiguous values at a time
  const int K = x_shape[1];
  const int row = threadgroup_position_in_grid.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int nb = K / (32 * EPL);
  const device T* xr = x + (size_t)row * K;
  const float norm = rsqrt(float(32 * EPL));
  float mxv = 0.0f;
  for (int pass = 0; pass < 2; ++pass) {
    float inv = 0.0f;
    if (pass == 1) {
      threadgroup float red[32];
      mxv = simd_max(mxv);
      if (lane == 0) red[sg] = mxv;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float v = lane < NSGQ ? red[lane] : 0.0f;
      float s = max(simd_max(v), 1e-8f) / 127.0f;
      if (sg == 0 && lane == 0) sx[row] = s;
      inv = 1.0f / s;
    }
    for (int blk = sg; blk < nb; blk += NSGQ) {
      const int base = blk * 32 * EPL + lane * EPL;
      float v[EPL];
      for (int j = 0; j < EPL; ++j) v[j] = float(xr[base + j]);
      // in-lane butterflies (strides 1 .. EPL/2)
      for (int s = 1; s < EPL; s <<= 1) {
        for (int j = 0; j < EPL; ++j) {
          if ((j & s) == 0) { float a = v[j], b = v[j + s]; v[j] = a + b; v[j + s] = a - b; }
        }
      }
      // cross-lane butterflies (strides EPL .. 16*EPL)
      for (ushort ls = 1; ls < 32; ls <<= 1) {
        const bool upper = (lane & ls) != 0;
        for (int j = 0; j < EPL; ++j) {
          float o = simd_shuffle_xor(v[j], ls);
          v[j] = upper ? (o - v[j]) : (v[j] + o);
        }
      }
      if (pass == 0) {
        for (int j = 0; j < EPL; ++j) mxv = max(mxv, abs(v[j] * norm));
      } else {
        device char* qr = (device char*)(q + (size_t)row * K + base);
        for (int j = 0; j < EPL; ++j) qr[j] = char(clamp(rint(v[j] * norm * inv), -127.0f, 127.0f));
      }
    }
  }
"""

# Same rotate-and-quantize, but the input row is a fused [gate; up] projection (width 2K) and the
# value rotated is SiLU(gate) * up, computed in float32 (used by the video VAE decoder's FFN).
_QROT_SWIGLU_SRC = (
    _QROT_SRC.replace("const int K = x_shape[1];", "const int K = x_shape[1] / 2;")
    .replace("const device T* xr = x + (size_t)row * K;", "const device T* xr = x + (size_t)row * 2 * K;")
    .replace("for (int j = 0; j < EPL; ++j) v[j] = float(xr[base + j]);",
             "for (int j = 0; j < EPL; ++j) { float g = float(xr[base + j]); float u = float(xr[K + base + j]);"
             " v[j] = g / (1.0f + metal::exp(-g)) * u; }")
)
assert _QROT_SWIGLU_SRC.count("x_shape[1] / 2") == 1 and "metal::exp(-g)" in _QROT_SWIGLU_SRC

# --w8a8-fused-swiglu-quant: the Turbo-LoRA SwiGLU (lora_fused.lora_swiglu: silu(g + dg) * (v + dv), bf16 after
# every op, MLX's sigmoid) computed inside fc2's rotate-and-quantize, staged in threadgroup memory between the two
# passes, so the SwiGLU output is written once (the fc2 LoRA still needs it) and never read back for the
# quantization. Same rotation and rounding as _QROT_SRC: the same codes and scales as quantizing lora_swiglu's output.
_QROT_LORA_SWIGLU_SRC = (
    _QROT_SRC.replace("const int K = x_shape[1];", "const int K = F;\n  threadgroup T hs[F];")
    .replace("const device T* xr = x + (size_t)row * K;",
             "const device T* fr = fused + (size_t)row * 2 * K;\n  const device T* dr = delta + (size_t)row * 2 * K;")
    .replace("for (int j = 0; j < EPL; ++j) v[j] = float(xr[base + j]);",
             "if (pass == 0) {\n"
             "        for (int j = 0; j < EPL; ++j) {\n"
             "          const int c = base + j;\n"
             "          const int gd = ORDER == 0 ? c : K + c;\n"
             "          const int vd = ORDER == 0 ? K + c : c;\n"
             "          T g = fr[c] + dr[gd];\n"
             "          T up = fr[K + c] + dr[vd];\n"
             "          T sg = H3Sigmoid()(g);\n"
             "          T act = g * sg;\n"
             "          T o = act * up;\n"
             "          hs[c] = o;\n"
             "          h[(size_t)row * K + c] = o;\n"
             "          v[j] = float(o);\n"
             "        }\n"
             "      } else {\n"
             "        for (int j = 0; j < EPL; ++j) v[j] = float(hs[base + j]);\n"
             "      }")
)
assert _QROT_LORA_SWIGLU_SRC.count("threadgroup T hs[F];") == 1 and "H3Sigmoid()(g)" in _QROT_LORA_SWIGLU_SRC
# --w8a8-fused-adaln-quant: the block's AdaLN affine (lora_fused.adaln_affine: normed * (1 + scale[idx]) + shift[idx],
# bf16 after every op) computed inside the next projection's rotate-and-quantize (qkv after norm1, fc1 after norm2).
# The modulated tensor is still written once (the LoRA down-projections read it) but not read back to quantize.
_QROT_ADALN_SRC = (
    _QROT_SRC.replace("const int K = x_shape[1];", "const int K = KK;\n  threadgroup T hs[KK];")
    .replace("const device T* xr = x + (size_t)row * K;",
             "const device T* nr = normed + (size_t)row * K;\n"
             "  const uint mrow = static_cast<uint>(indices[row % SEQ]);")
    .replace("for (int j = 0; j < EPL; ++j) v[j] = float(xr[base + j]);",
             "if (pass == 0) {\n"
             "        for (int j = 0; j < EPL; ++j) {\n"
             "          const int c = base + j;\n"
             "          T one_plus = static_cast<T>(1.0f) + scale[mrow * K + c];\n"
             "          T scaled = nr[c] * one_plus;\n"
             "          T o = scaled + shift[mrow * K + c];\n"
             "          hs[c] = o;\n"
             "          h[(size_t)row * K + c] = o;\n"
             "          v[j] = float(o);\n"
             "        }\n"
             "      } else {\n"
             "        for (int j = 0; j < EPL; ++j) v[j] = float(hs[base + j]);\n"
             "      }")
)
assert _QROT_ADALN_SRC.count("threadgroup T hs[KK];") == 1
# These kernels stage one bf16 row in threadgroup memory, next to _QROT_SRC's 32 floats; Metal allows 32 KB in all.
STAGED_ROW_MAX = (32768 - 32 * 4) // 2
_qrot_adaln_kernel = None
ADALN_QUANT_MAX_K = STAGED_ROW_MAX


def quant_adaln_rows_int8_hadamard(normed: mx.array, scale: mx.array, shift: mx.array, indices: mx.array, hb: int,
                                   nsgq: int = 8) -> tuple[mx.array, mx.array, mx.array]:
    """adaln_affine(normed, scale, shift, indices) rotated by H and quantized per row: (codes [M, K], scale [M],
    the bf16 modulated rows [B, S, K]). ``normed``: [B, S, K]; ``scale``/``shift``: [rows, K]; ``indices``: [S]."""
    global _qrot_adaln_kernel
    if _qrot_adaln_kernel is None:
        _qrot_adaln_kernel = mx.fast.metal_kernel(
            name="w8a8_qrot_adaln", input_names=["normed", "scale", "shift", "indices"], output_names=["q", "sx", "h"],
            source=_QROT_ADALN_SRC, ensure_row_contiguous=True, compile_options={"math_mode": "safe"})
    b, seq, k = normed.shape
    if k % hb or hb % 32 or k > ADALN_QUANT_MAX_K:
        raise ValueError(f"AdaLN quantization needs K % {hb} == 0 and K <= {ADALN_QUANT_MAX_K}, got K={k}")
    idx = indices if indices.dtype in (mx.int32, mx.uint32) else indices.astype(mx.int32)
    m = b * seq
    q, s, h = _qrot_adaln_kernel(
        inputs=[normed, scale, shift, idx],
        template=[("T", normed.dtype), ("EPL", hb // 32), ("NSGQ", nsgq), ("KK", k), ("SEQ", int(seq))],
        grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
        output_shapes=[(m, k), (m,), (b, seq, k)], output_dtypes=[mx.int8, mx.float32, normed.dtype])
    return q, s, h


_FUSED_ADALN_QUANT = False


def set_w8a8_fused_adaln_quant(enabled: bool) -> None:
    global _FUSED_ADALN_QUANT
    _FUSED_ADALN_QUANT = bool(enabled)


def w8a8_fused_adaln_quant_enabled() -> bool:
    return _FUSED_ADALN_QUANT


LORA_SWIGLU_MAX_F = STAGED_ROW_MAX


@lru_cache(maxsize=None)
def _qrot_lora_swiglu_kernel(header: str):
    return mx.fast.metal_kernel(
        name="w8a8_qrot_lora_swiglu", input_names=["fused", "delta"], output_names=["q", "sx", "h"],
        source=_QROT_LORA_SWIGLU_SRC, header=header, ensure_row_contiguous=True, compile_options={"math_mode": "safe"})


def quant_lora_swiglu_rows_int8_hadamard(fused: mx.array, delta: mx.array, hb: int, *, diffusers_order: bool,
                                         nsgq: int = 8) -> tuple[mx.array, mx.array, mx.array]:
    """lora_swiglu(fused, delta) rotated by H (block hb) and quantized per row: (codes [M, F], scale [M], the bf16
    SwiGLU output [M, F]). ``fused``/``delta``: [M, 2F] (delta in diffusers [value; gate] order when
    ``diffusers_order``)."""
    from .lora_fused import sigmoid_header

    m, k2 = fused.shape
    f = k2 // 2
    if f % hb or hb % 32 or f > LORA_SWIGLU_MAX_F:
        raise ValueError(f"LoRA SwiGLU quantization needs F % {hb} == 0 and F <= {LORA_SWIGLU_MAX_F}, got F={f}")
    q, s, h = _qrot_lora_swiglu_kernel(sigmoid_header())(
        inputs=[fused, delta],
        template=[("T", fused.dtype), ("EPL", hb // 32), ("NSGQ", nsgq), ("F", f), ("ORDER", 1 if diffusers_order else 0)],
        grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
        output_shapes=[(m, f), (m,), (m, f)], output_dtypes=[mx.int8, mx.float32, fused.dtype])
    return q, s, h


_FUSED_SWIGLU_QUANT = False


def set_w8a8_fused_swiglu_quant(enabled: bool) -> None:
    global _FUSED_SWIGLU_QUANT
    _FUSED_SWIGLU_QUANT = bool(enabled)


def w8a8_fused_swiglu_quant_enabled() -> bool:
    return _FUSED_SWIGLU_QUANT


_gemm_kernel = None
_gemm_splitk_kernel = None
_splitk_reduce_kernel = None
_qrot_kernel = None
_qrot_swiglu_kernel = None


def hadamard_block(k: int, max_block: int = 256) -> int:
    """Largest power-of-two block <= max_block that divides K (at least 32, the simdgroup width)."""
    hb = max_block
    while hb >= 32:
        if k % hb == 0:
            return hb
        hb //= 2
    raise ValueError(f"K={k} is not a multiple of 32; W8A8 rotation needs K % 32 == 0")


def hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    if h.shape[0] != n:
        raise ValueError(f"Hadamard block must be a power of two, got {n}")
    return h / np.sqrt(n)


def rotate_weight(w: mx.array, hb: int) -> mx.array:
    """W [N, K] -> W H with H block-diagonal (blocks of hb along K); float32."""
    n, k = w.shape
    h = mx.array(hadamard(hb).astype(np.float32))
    return (w.astype(mx.float32).reshape(n, k // hb, hb) @ h).reshape(n, k)


def quant_weight_int8(w: mx.array) -> tuple[mx.array, mx.array]:
    """Symmetric int8 per output channel: returns (codes int8 [N, K], scale float32 [N])."""
    wf = w.astype(mx.float32)
    s = mx.maximum(mx.max(mx.abs(wf), axis=1), 1e-8) / 127.0
    q = mx.clip(mx.round(wf / s[:, None]), -127, 127).astype(mx.int8)
    return q, s


def convert_weight(weight, scales=None, biases=None, *, group_size=32, bits=8, mode="affine", hb=None,
                   max_hb=256):
    """Checkpoint linear weight (affine-quantized or dense) -> (codes, scale, hb) for W8A8."""
    if scales is not None:
        w = mx.dequantize(weight, scales, biases, group_size=group_size, bits=bits, mode=mode)
    else:
        w = weight
    w = w.astype(mx.float32)
    hb = int(hb or hadamard_block(int(w.shape[1]), max_hb))
    q, s = quant_weight_int8(rotate_weight(w, hb))
    return q, s, hb


_TILE_OVERRIDE: dict | None = None


def set_w8a8_tile(spec: str | None) -> None:
    """Use one GEMM tile ``"tm/tn/nsg/swz"`` for every projection (None = the per-shape default below).

    The tile changes only the speed: int8 products accumulate exactly in int32, so every tile gives the
    same output bits (scripts/ab_w8a8_tile.py checks this).
    """
    global _TILE_OVERRIDE
    if not spec:
        _TILE_OVERRIDE = None
        return
    try:
        tm, tn, nsg, swz = (int(v) for v in spec.split("/"))
    except ValueError:
        raise ValueError(f"W8A8 tile must look like 128/64/4/2 (tm/tn/nsg/swz), got {spec!r}") from None
    if tm not in (128, 256) or tn not in (32, 64, 128) or nsg not in (4, 8) or swz not in (1, 2, 4):
        raise ValueError(f"unsupported W8A8 tile {spec!r}: tm 128|256, tn 32|64|128, nsg 4|8, swz 1|2|4")
    _TILE_OVERRIDE = dict(tm=tm, tn=tn, nsg=nsg, swz=swz)


def default_tile(k: int, n: int) -> dict:
    """Per-shape tile from the Apple M6 sweep (research/m6-matmul/results/05, 06, 14), ignoring ``set_w8a8_tile``."""
    if k >= 2 * n:
        return dict(tm=256, tn=32, nsg=4, swz=1)
    return dict(tm=256, tn=64, nsg=8, swz=2)


def pick_tile(k: int, n: int) -> dict:
    """``set_w8a8_tile``'s tile when it fits ``n``, else :func:`default_tile`."""
    if _TILE_OVERRIDE is not None and n % _TILE_OVERRIDE["tn"] == 0:
        return dict(_TILE_OVERRIDE)
    return default_tile(k, n)


def int8_gemm(a, b, sa, sb, *, tm=256, tn=64, nsg=8, swz=2, out_dtype=mx.bfloat16):
    """y[M, N] = (a[M, K] int8 . b[N, K]^T int8) * sa[M] * sb[N] on the matrix units.

    Requirements: K % 32 == 0 and N % tn == 0 (all H3 projection shapes); M is arbitrary.
    """
    global _gemm_kernel
    if _gemm_kernel is None:
        _gemm_kernel = mx.fast.metal_kernel(
            name="w8a8_gemm", input_names=["a", "b", "sa", "sb"], output_names=["y"],
            source=_GEMM_SRC, header=_HEADER, ensure_row_contiguous=True)
    m, k = a.shape
    n = b.shape[0]
    if n % tn or k % 32:
        raise ValueError(f"W8A8 GEMM needs N % {tn} == 0 and K % 32 == 0, got N={n} K={k}")
    tiles = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
    return _gemm_kernel(
        inputs=[a, b, sa, sb],
        template=[("AT", mx.int8), ("BT", mx.int8), ("CT", mx.int32), ("OT", out_dtype), ("TM", tm), ("TN", tn),
                  ("NSG", nsg), ("SWZ", swz), ("RELAX", False)],
        grid=(tiles * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(m, n)], output_dtypes=[out_dtype])[0]


def int8_gemm_splitk(a, b, sa, sb, *, splits, tm=128, tn=64, nsg=4, swz=1, out_dtype=mx.bfloat16):
    """``int8_gemm`` with K cut into ``splits`` slices run as separate threadgroups (more, smaller tiles for a long K),
    then one pass that adds the int32 slices and applies the scales: the same bits as ``int8_gemm``.

    Requirements: K % (32 * splits) == 0 and N % tn == 0.
    """
    global _gemm_splitk_kernel, _splitk_reduce_kernel
    if _gemm_splitk_kernel is None:
        _gemm_splitk_kernel = mx.fast.metal_kernel(
            name="w8a8_gemm_splitk", input_names=["a", "b"], output_names=["part"],
            source=_GEMM_SPLITK_SRC, header=_HEADER, ensure_row_contiguous=True)
        _splitk_reduce_kernel = mx.fast.metal_kernel(
            name="w8a8_splitk_reduce", input_names=["part", "sa", "sb"], output_names=["y"],
            source=_SPLITK_REDUCE_SRC, ensure_row_contiguous=True)
    m, k = a.shape
    n = b.shape[0]
    if n % tn or k % (32 * splits):
        raise ValueError(f"split-K GEMM needs N % {tn} == 0 and K % {32 * splits} == 0, got N={n} K={k}")
    tiles = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
    part = _gemm_splitk_kernel(
        inputs=[a, b],
        template=[("AT", mx.int8), ("BT", mx.int8), ("CT", mx.int32), ("TM", tm), ("TN", tn), ("NSG", nsg),
                  ("SWZ", swz), ("KS", splits), ("RELAX", False)],
        grid=(tiles * splits * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(splits * m * n,)], output_dtypes=[mx.int32])[0]
    return _splitk_reduce_kernel(
        inputs=[part, sa, sb], template=[("OT", out_dtype), ("KS", splits)],
        grid=(m * n, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m, n)], output_dtypes=[out_dtype])[0]


# --w8a8-fused-residual: the gated residual of the Turbo-LoRA block (lora_fused.lora_gated_residual,
# ``base + gate[idx] * (proj + delta)``, each op rounded to bf16) done in the GEMM epilogue, so the projection output is
# never written and read back. The epilogue first rounds ``proj`` exactly as int8_gemm writes it, then repeats the
# residual kernel's ops in the same order and type: the same bits.
_RES_EPILOGUE = (
    "OT proj_v = static_cast<OT>(float(cT[i]) * float(sa[m]) * float(sb[n]));\n"
    "        const size_t e = (size_t)m * N + n;\n"
    "        const uint grow = static_cast<uint>(indices[m % SEQ]);\n"
    "        OT branch = proj_v + delta[e];\n"
    "        OT gated = gate[grow * N + n] * branch;\n"
    "        y[e] = base[e] + gated;"
)
_GEMM_RES_SRC = _GEMM_SRC.replace(
    "y[(size_t)m * N + n] = static_cast<OT>(float(cT[i]) * float(sa[m]) * float(sb[n]));", _RES_EPILOGUE)
_SPLITK_RES_REDUCE_SRC = r"""
  const uint e = thread_position_in_grid.x;
  const uint N = sb_shape[0];
  const uint MN = part_shape[0] / KS;
  if (e >= MN) return;
  int acc = part[e];
  for (int s = 1; s < KS; ++s) acc += part[(size_t)s * MN + e];
  const uint m = e / N, n = e - m * N;
  OT proj_v = static_cast<OT>(float(acc) * float(sa[m]) * float(sb[n]));
  const uint grow = static_cast<uint>(indices[m % SEQ]);
  OT branch = proj_v + delta[e];
  OT gated = gate[grow * N + n] * branch;
  y[e] = base[e] + gated;
"""


def _no_delta(src: str) -> str:
    """The residual epilogue for a block without a LoRA: ``base + gate[idx] * proj`` (``--base-fused-kernels``)."""
    out = re.sub(r"\n *OT branch = proj_v \+ delta\[e\];", "", src).replace("* branch;", "* proj_v;")
    if "delta" in out or "branch" in out or out.count("* proj_v;") != 1:
        raise RuntimeError("the residual epilogue changed: cannot take the LoRA delta out")
    return out


_gemm_res_kernel = None
_splitk_res_reduce_kernel = None
_gemm_base_res_kernel = None
_splitk_base_res_reduce_kernel = None


def int8_gemm_gated_residual(a, b, sa, sb, base, gate, indices, delta, *, seq, splits=0, tile=None):
    """``base + gate[indices[row % seq]] * (int8_gemm(a, b, sa, sb) + delta)`` with ``int8_gemm``'s and the residual
    kernel's rounding (bf16 after every op). ``base``/``delta``: [M, N]; ``gate``: [rows, N]; ``indices``: [seq] int32.
    ``delta`` None leaves the addition out (a block without a LoRA). ``splits`` > 1 runs the split-K kernel (same
    bits)."""
    global _gemm_res_kernel, _splitk_res_reduce_kernel, _gemm_base_res_kernel, _splitk_base_res_reduce_kernel
    residual_inputs = [base, gate, indices] if delta is None else [base, gate, indices, delta]
    m, k = a.shape
    n = b.shape[0]
    out_dtype = base.dtype
    if splits > 1:
        global _gemm_splitk_kernel
        if _gemm_splitk_kernel is None:
            int8_gemm_splitk(a[:1], b, sa[:1], sb, splits=splits, **_SPLIT_K_TILE)  # builds the slice kernel
        if delta is None and _splitk_base_res_reduce_kernel is None:
            _splitk_base_res_reduce_kernel = mx.fast.metal_kernel(
                name="w8a8_splitk_base_res_reduce", input_names=["part", "sa", "sb", "base", "gate", "indices"],
                output_names=["y"], source=_no_delta(_SPLITK_RES_REDUCE_SRC), ensure_row_contiguous=True,
                compile_options={"math_mode": "safe"})
        if delta is not None and _splitk_res_reduce_kernel is None:
            _splitk_res_reduce_kernel = mx.fast.metal_kernel(
                name="w8a8_splitk_res_reduce", input_names=["part", "sa", "sb", "base", "gate", "indices", "delta"],
                output_names=["y"], source=_SPLITK_RES_REDUCE_SRC, ensure_row_contiguous=True,
                compile_options={"math_mode": "safe"})
        t = _SPLIT_K_TILE
        tiles = ((m + t["tm"] - 1) // t["tm"]) * ((n + t["tn"] - 1) // t["tn"])
        part = _gemm_splitk_kernel(
            inputs=[a, b],
            template=[("AT", mx.int8), ("BT", mx.int8), ("CT", mx.int32), ("TM", t["tm"]), ("TN", t["tn"]),
                      ("NSG", t["nsg"]), ("SWZ", t["swz"]), ("KS", splits), ("RELAX", False)],
            grid=(tiles * splits * t["nsg"] * 32, 1, 1), threadgroup=(t["nsg"] * 32, 1, 1),
            output_shapes=[(splits * m * n,)], output_dtypes=[mx.int32])[0]
        reduce_kernel = _splitk_base_res_reduce_kernel if delta is None else _splitk_res_reduce_kernel
        return reduce_kernel(
            inputs=[part, sa, sb, *residual_inputs],
            template=[("OT", out_dtype), ("KS", splits), ("SEQ", int(seq))],
            grid=(m * n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, n)], output_dtypes=[out_dtype])[0]
    if delta is None and _gemm_base_res_kernel is None:
        _gemm_base_res_kernel = mx.fast.metal_kernel(
            name="w8a8_gemm_base_res", input_names=["a", "b", "sa", "sb", "base", "gate", "indices"],
            output_names=["y"], source=_no_delta(_GEMM_RES_SRC), header=_HEADER, ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"})
    if delta is not None and _gemm_res_kernel is None:
        _gemm_res_kernel = mx.fast.metal_kernel(
            name="w8a8_gemm_res", input_names=["a", "b", "sa", "sb", "base", "gate", "indices", "delta"],
            output_names=["y"], source=_GEMM_RES_SRC, header=_HEADER, ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"})
    t = tile or pick_tile(k, n)
    tm, tn, nsg, swz = t["tm"], t["tn"], t["nsg"], t["swz"]
    if n % tn or k % 32:
        raise ValueError(f"W8A8 GEMM needs N % {tn} == 0 and K % 32 == 0, got N={n} K={k}")
    tiles = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
    gemm_kernel = _gemm_base_res_kernel if delta is None else _gemm_res_kernel
    return gemm_kernel(
        inputs=[a, b, sa, sb, *residual_inputs],
        template=[("AT", mx.int8), ("BT", mx.int8), ("CT", mx.int32), ("OT", out_dtype), ("TM", tm), ("TN", tn),
                  ("NSG", nsg), ("SWZ", swz), ("RELAX", False), ("SEQ", int(seq))],
        grid=(tiles * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(m, n)], output_dtypes=[out_dtype])[0]


_FUSED_RESIDUAL = False


def set_w8a8_fused_residual(enabled: bool) -> None:
    global _FUSED_RESIDUAL
    _FUSED_RESIDUAL = bool(enabled)


def w8a8_fused_residual_enabled() -> bool:
    return _FUSED_RESIDUAL


def quant_rows_int8_hadamard(x: mx.array, hb: int, nsgq: int = 8) -> tuple[mx.array, mx.array]:
    """Rotate each row by H (block hb) and quantize symmetric int8 per row: (codes [M, K], scale [M])."""
    global _qrot_kernel
    if _qrot_kernel is None:
        _qrot_kernel = mx.fast.metal_kernel(
            name="w8a8_qrot", input_names=["x"], output_names=["q", "sx"],
            source=_QROT_SRC, ensure_row_contiguous=True)
    m, k = x.shape
    if k % hb or hb % 32:
        raise ValueError(f"rotation block {hb} must be a multiple of 32 dividing K={k}")
    q, s = _qrot_kernel(
        inputs=[x], template=[("T", x.dtype), ("EPL", hb // 32), ("NSGQ", nsgq)],
        grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
        output_shapes=[(m, k), (m,)], output_dtypes=[mx.int8, mx.float32])
    return q, s


def quant_swiglu_rows_int8_hadamard(fused: mx.array, hb: int, nsgq: int = 8) -> tuple[mx.array, mx.array]:
    """``fused`` [M, 2K] = [gate | up] -> int8 codes of rot(SiLU(gate) * up) [M, K] and per-row scale [M]."""
    global _qrot_swiglu_kernel
    if _qrot_swiglu_kernel is None:
        _qrot_swiglu_kernel = mx.fast.metal_kernel(
            name="w8a8_qrot_swiglu", input_names=["x"], output_names=["q", "sx"],
            source=_QROT_SWIGLU_SRC, ensure_row_contiguous=True)
    m, k2 = fused.shape
    k = k2 // 2
    if k2 % 2 or k % hb or hb % 32:
        raise ValueError(f"rotation block {hb} must be a multiple of 32 dividing K={k} (fused width {k2})")
    q, s = _qrot_swiglu_kernel(
        inputs=[fused], template=[("T", fused.dtype), ("EPL", hb // 32), ("NSGQ", nsgq)],
        grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
        output_shapes=[(m, k), (m,)], output_dtypes=[mx.int8, mx.float32])
    return q, s


class W8A8Projection:
    """One converted projection. A plain object (not an nn.Module), so attaching it to a module does
    not add parameters to the checkpoint tree."""

    def __init__(self, codes: mx.array, scale: mx.array, hb: int, bias: mx.array | None = None) -> None:
        self.codes = codes
        self.scale = scale.astype(mx.float32)
        self.hb = int(hb)
        self.bias = bias
        n, k = codes.shape
        self.tile = pick_tile(int(k), int(n))
        self.split_k = 0  # set on fc2 by attach_block when --w8a8-fc2-split-k is on
        # --w8a8-fused-adaln-quant: (the modulated input array, its codes, its scales), made by the AdaLN kernel and
        # used by the next call whose input is that very array
        self.prequant: tuple[mx.array, mx.array, mx.array] | None = None

    def _gemm(self, q: mx.array, sx: mx.array, out_dtype) -> mx.array:
        m, n = int(q.shape[0]), int(self.codes.shape[0])
        s = self.split_k
        if s > 1 and int(self.codes.shape[1]) % (32 * s) == 0 and s * m * n * 4 <= _SPLIT_K_MAX_BYTES:
            return int8_gemm_splitk(q, self.codes, sx, self.scale, splits=s, out_dtype=out_dtype, **_SPLIT_K_TILE)
        return int8_gemm(q, self.codes, sx, self.scale, out_dtype=out_dtype, **self.tile)

    def __call__(self, x: mx.array) -> mx.array:
        if int(x.shape[-1]) != int(self.codes.shape[1]):
            raise ValueError(f"W8A8 projection expects {int(self.codes.shape[1])} input features, got {x.shape[-1]}")
        lead = x.shape[:-1]
        pre, self.prequant = self.prequant, None
        if pre is not None and pre[0] is x:
            q, sx = pre[1], pre[2]
        else:
            q, sx = quant_rows_int8_hadamard(x.reshape(-1, x.shape[-1]), self.hb)
        y = self._gemm(q, sx, x.dtype)
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y.reshape(*lead, y.shape[-1])

    def gated_residual(self, x: mx.array | None, base: mx.array, gate: mx.array, indices: mx.array,
                       delta: mx.array | None, quantized: tuple[mx.array, mx.array] | None = None) -> mx.array:
        """``base + gate[indices] * (self(x) + delta)`` in one GEMM (``--w8a8-fused-residual``; same bits as the
        projection followed by lora_fused.lora_gated_residual). ``x``/``base``/``delta``: [B, S, *]; ``delta`` None: no
        LoRA; ``quantized``: x's codes and scales already made (``--w8a8-fused-swiglu-quant``)."""
        k, n = int(self.codes.shape[1]), int(self.codes.shape[0])
        q, sx = quantized if quantized is not None else quant_rows_int8_hadamard(x.reshape(-1, k), self.hb)
        m = int(q.shape[0])
        idx = indices if indices.dtype in (mx.int32, mx.uint32) else indices.astype(mx.int32)
        s = self.split_k
        splits = s if s > 1 and k % (32 * s) == 0 and s * m * n * 4 <= _SPLIT_K_MAX_BYTES else 0
        y = int8_gemm_gated_residual(q, self.codes, sx, self.scale, base.reshape(-1, n), gate, idx,
                                     None if delta is None else delta.reshape(-1, n), seq=int(base.shape[-2]),
                                     splits=splits, tile=self.tile)
        return y.reshape(base.shape)

    def swiglu(self, fused: mx.array) -> mx.array:
        """This projection applied to SiLU(gate) * up, where ``fused`` = [gate | up] (width 2K)."""
        k = int(self.codes.shape[1])
        if int(fused.shape[-1]) != 2 * k:
            raise ValueError(f"W8A8 SwiGLU projection expects {2 * k} fused features, got {fused.shape[-1]}")
        lead = fused.shape[:-1]
        q, sx = quant_swiglu_rows_int8_hadamard(fused.reshape(-1, 2 * k), self.hb)
        y = self._gemm(q, sx, fused.dtype)
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y.reshape(*lead, y.shape[-1])


# --w8a8-fc2-split-k: fc2 (K = 14,336, the one projection far below the int8 peak) runs as split-K slices plus one exact
# reduction (same bits). Apple M6, fc2 GEMM alone at 15,476 rows: 129.6 ms one pass (110.1 ms at tile 128/64/4/2) ->
# 80.7 ms with 2 slices at 128/64/4/2 (scripts/probe_fc2_splitk.py). The int32 slices need splits x M x N x 4 bytes;
# above _SPLIT_K_MAX_BYTES (the largest pictures) fc2 keeps the one-pass kernel.
_FC2_SPLIT_K = 0
_SPLIT_K_TILE = dict(tm=128, tn=64, nsg=4, swz=2)
_SPLIT_K_MAX_BYTES = 1 << 30


def set_w8a8_fc2_split_k(splits: int) -> None:
    global _FC2_SPLIT_K
    if splits not in (0, 1, 2, 4):
        raise ValueError(f"--w8a8-fc2-split-k must be 0, 2 or 4, got {splits}")
    _FC2_SPLIT_K = int(splits)


def attach_block(block, projections: dict | None) -> None:
    """Route a TransformerBlock's four projections through W8A8 (``None`` restores the default path)."""
    for path, (owner, attr) in LAYERS.items():
        proj = None if projections is None else projections.get(path)
        if proj is not None and path == "mlp.fc2":
            proj.split_k = _FC2_SPLIT_K
        setattr(getattr(block, owner), attr, proj)


class W8A8Store:
    """Converted projections in a directory written by scripts/convert_int8_w8a8.py."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        manifest_path = self.root / MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{manifest_path} not found; run scripts/convert_int8_w8a8.py first")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported W8A8 format {self.manifest.get('format')!r}, expected {FORMAT!r}")
        self.blocks = {int(i): entry for i, entry in self.manifest.get("blocks", {}).items()}

    def has(self, index: int) -> bool:
        return int(index) in self.blocks

    def load(self, index: int, biases: dict | None = None, stream=None) -> dict | None:
        entry = self.blocks.get(int(index))
        if entry is None:
            return None
        arrays = mx.load(str(self.root / entry["file"])) if stream is None else mx.load(
            str(self.root / entry["file"]), stream=stream)
        out = {}
        for path, layer in entry["layers"].items():
            out[path] = W8A8Projection(arrays[f"{path}.codes"], arrays[f"{path}.scale"], int(layer["hb"]),
                                       None if biases is None else biases.get(path))
        return out


def refuse_mixed_models(transformer: str | Path, store: str | Path | None) -> str | None:
    """Why this video model cannot run with this store (None: without one), or None when it can.

    A store takes the place of the model's four big projections without a word, so one made from another model gives a
    mix of the two. Folders made by scripts/convert_community_model.py name the file they are from, in ``SOURCE.json``
    and in the store's manifest; the official ones name none. That script also leaves the four projections out of the
    model's folder, which then cannot run without its store."""
    def read(path: Path) -> dict:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = None
        return data if isinstance(data, dict) else {}

    transformer = Path(transformer)
    note = read(transformer / "SOURCE.json")
    if store is None:
        keys = read(transformer / "model.safetensors.index.json").get("weight_map", {})
        if not note.get("sha256") or any(k.startswith("blocks.0.attn.qkv_proj.") for k in keys):
            return None
        return f"{transformer} keeps its four big projections in a W8A8 store: add --w8a8-weights {transformer.parent / 'w8a8'}"
    manifest = read(Path(store) / MANIFEST_NAME)
    made = manifest.get("source")
    made = made if isinstance(made, dict) else {}
    if not manifest or note.get("sha256") == made.get("sha256"):
        return None
    name = lambda d: d.get("title") or d.get("file") or "the official model"  # noqa: E731
    return (f"--transformer and --w8a8-weights are from different models: {transformer} is {name(note)}, {store} is made "
            f"from {name(made)}. Use the two folders of one model")


_W8A8_DIR: str | None = None


def set_w8a8_weights(path: str | Path | None) -> None:
    """Process-wide converted-weights directory used by streamed blocks (``--w8a8-weights``)."""
    global _W8A8_DIR
    _W8A8_DIR = None if path is None else str(path)


def active_w8a8_dir() -> str | None:
    return _W8A8_DIR


# --w8a8-prefetch: while block i runs on the GPU, the streamed-block provider already loads block
# i+1's converted projections on a CPU stream (mx.load(stream=mx.cpu) + async_eval), so the ~385 MB file read no longer
# sits inside the first linear calls of every block. Same arrays, same math; one extra block resident.
_W8A8_PREFETCH = False


def set_w8a8_prefetch(enabled: bool) -> None:
    global _W8A8_PREFETCH
    _W8A8_PREFETCH = bool(enabled)


def w8a8_prefetch_enabled() -> bool:
    return _W8A8_PREFETCH


class LinearCapture:
    """Record real inputs of the four projections for a few streamed blocks (``--w8a8-capture``).

    For each selected (block, projection) and each selected call (the n-th time that block runs, i.e.
    the n-th forward pass), keeps ``rows`` evenly spaced token rows as float32 ``.npy`` files and
    appends one JSON line to ``metrics.jsonl`` with the relative error of the current q8g32 path and
    of the W8A8 path, both against a float32 reference of the same checkpoint weights. Conversion
    for the metric runs on the fly, so it also works without converted weights. Bounded size:
    rows x K x 4 bytes per record (2048 rows: 44-117 MB; 3 blocks x 2 calls ~1.6 GB).
    """

    def __init__(self, out_dir: str | Path, blocks, calls, rows: int = 2048) -> None:
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.blocks = {int(b) for b in blocks}
        self.calls = {int(c) for c in calls}
        self.rows = int(rows)
        self.counts: dict[tuple[int, str], int] = {}

    def wants(self, block_index: int) -> bool:
        return int(block_index) in self.blocks

    def probe(self, block_index: int):
        return _CaptureProbe(self, int(block_index))

    def record(self, block_index: int, path: str, layer, x: mx.array) -> None:
        key = (block_index, path)
        call = self.counts.get(key, 0)
        self.counts[key] = call + 1
        if call not in self.calls:
            return
        flat = x.reshape(-1, x.shape[-1])
        m, k = int(flat.shape[0]), int(flat.shape[1])
        idx = mx.array(np.unique(np.linspace(0, m - 1, min(self.rows, m)).astype(np.int32)))
        xs = flat[idx]
        if getattr(layer, "scales", None) is not None:
            w = mx.dequantize(layer.weight, layer.scales, getattr(layer, "biases", None),
                              group_size=layer.group_size, bits=layer.bits, mode=getattr(layer, "mode", "affine"))
        else:
            w = layer.weight
        ref = xs.astype(mx.float32) @ w.astype(mx.float32).T
        y_cur = layer(xs)
        codes, scale, hb = convert_weight(layer.weight, getattr(layer, "scales", None), getattr(layer, "biases", None),
                                          group_size=getattr(layer, "group_size", 32), bits=getattr(layer, "bits", 8),
                                          mode=getattr(layer, "mode", "affine"))
        y_w8 = W8A8Projection(codes, scale, hb)(xs)
        q_plain, s_plain = _quant_rows_plain(xs)
        mx.eval(ref, y_cur, y_w8, xs, q_plain, s_plain)
        host = np.asarray(xs.astype(mx.float32))
        name = f"b{block_index:02d}_{path.replace('.', '_')}_call{call}.npy"
        np.save(self.out / name, host)
        refn = np.asarray(ref, dtype=np.float64)
        rel = lambda y: float(np.linalg.norm(np.asarray(y.astype(mx.float32), dtype=np.float64) - refn)  # noqa: E731
                              / max(np.linalg.norm(refn), 1e-30))
        # error of plain per-token int8 activations (no rotation) on the activation alone, for context
        xq = np.asarray(q_plain.astype(mx.float32)) * np.asarray(s_plain)[:, None]
        act_rel_plain = float(np.linalg.norm(xq - host) / max(np.linalg.norm(host), 1e-30))
        ch_absmax = np.abs(host).max(axis=0)
        record = {
            "block": block_index, "layer": path, "call": call, "rows_total": m, "rows_saved": int(host.shape[0]),
            "K": k, "N": int(refn.shape[1]), "file": name, "hb": hb,
            "rel_err_current_q8g32": rel(y_cur), "rel_err_w8a8_hadamard": rel(y_w8),
            "act_rel_err_plain_per_token_int8": act_rel_plain,
            "act_absmax": float(ch_absmax.max()), "act_rms": float(np.sqrt(np.mean(host ** 2))),
            "channel_absmax_p50": float(np.median(ch_absmax)), "channel_absmax_p99": float(np.quantile(ch_absmax, 0.99)),
            "channels_over_10x_median": int((ch_absmax > 10 * np.median(ch_absmax)).sum()),
        }
        with (self.out / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")


def _quant_rows_plain(x: mx.array):
    xf = x.astype(mx.float32)
    s = mx.maximum(mx.max(mx.abs(xf), axis=1), 1e-8) / 127.0
    return mx.clip(mx.round(xf / s[:, None]), -127, 127), s


class _CaptureProbe:
    def __init__(self, capture: LinearCapture, block_index: int) -> None:
        self.capture = capture
        self.block_index = block_index

    def __call__(self, path: str, layer, x: mx.array) -> None:
        self.capture.record(self.block_index, path, layer, x)


_CAPTURE: LinearCapture | None = None


def set_linear_capture(capture: LinearCapture | None) -> None:
    global _CAPTURE
    _CAPTURE = capture


def active_linear_capture() -> LinearCapture | None:
    return _CAPTURE


def attach_capture(block, probe) -> None:
    block.attn.linear_capture = probe
    block.mlp.linear_capture = probe
