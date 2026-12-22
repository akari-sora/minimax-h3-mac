"""Fused W8A8 ViT-decoder block for the video VAE (opt-in, ``--video-vae-w8a8 fused``).

Builds on ``w8a8.py`` (Hadamard-rotated int8 x int8 GEMMs on the M6 matrix units) and removes the
pointwise passes around them:

* **RMSNorm folded into the quantizer.** The pre-norm weight multiplies input channels, so it is
  folded into the projection weight's columns before rotation. The 1/rms factor is a per-row scalar:
  symmetric per-row quantization is invariant to it, so the int8 codes of ``rot(x)`` and
  ``rot(x / rms)`` are identical and only the row scale changes. The rotate-and-quantize kernel
  therefore reads the raw residual stream and also accumulates sum(x^2) (the Hadamard transform is
  orthonormal, so the rotated sum of squares equals the original one); the row scale becomes
  ``max|rot x| / 127 * rsqrt(mean(x^2) + eps)``.
* **Bias, layer scale and residual in the GEMM epilogue.** ``x + (W o + b) * g`` is
  ``x + o (W diag(g))^T + b g``: ``g`` is folded into the per-channel weight scale and the bias,
  and the epilogue adds the bias and the residual in float32 before the single bf16 rounding.
* **Q/K RMSNorm + rotary + head-major layout in one kernel**, writing q, k, v as (B, H, N, D) for SDPA.

Everything is computed in float32 inside the kernels and rounded once, so results differ from the
bf16 reference path by rounding only (on top of the int8 quantization itself).
"""
from __future__ import annotations

import mlx.core as mx

from . import w8a8 as w8

_GEMM_EP_SRC = w8._GEMM_SRC.replace(
    "y[(size_t)m * N + n] = static_cast<OT>(float(cT[i]) * float(sa[m]) * float(sb[n]));",
    "float val = float(cT[i]) * float(sa[m]) * float(sb[n]) + float(bias[n]);\n"
    "        if (HAS_RES) val += float(res[(size_t)m * N + n]);\n"
    "        y[(size_t)m * N + n] = static_cast<OT>(val);",
)
assert "HAS_RES" in _GEMM_EP_SRC

_QROT_NORM_SRC = r"""
  const int K = x_shape[1];
  const int row = threadgroup_position_in_grid.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int nb = K / (32 * EPL);
  const device T* xr = x + (size_t)row * K;
  const float norm = rsqrt(float(32 * EPL));
  float mxv = 0.0f;
  float ssv = 0.0f;
  for (int pass = 0; pass < 2; ++pass) {
    float inv = 0.0f;
    if (pass == 1) {
      threadgroup float red[32];
      threadgroup float red2[32];
      mxv = simd_max(mxv);
      ssv = simd_sum(ssv);
      if (lane == 0) { red[sg] = mxv; red2[sg] = ssv; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float v = lane < NSGQ ? red[lane] : 0.0f;
      float v2 = lane < NSGQ ? red2[lane] : 0.0f;
      float s = max(simd_max(v), 1e-8f) / 127.0f;
      float tot = simd_sum(v2);
      if (sg == 0 && lane == 0) sx[row] = s * (NORM ? rsqrt(tot / float(K) + EPS_VALUE) : 1.0f);
      inv = 1.0f / s;
    }
    for (int blk = sg; blk < nb; blk += NSGQ) {
      const int base = blk * 32 * EPL + lane * EPL;
      float v[EPL];
      for (int j = 0; j < EPL; ++j) v[j] = float(xr[base + j]);
      for (int s = 1; s < EPL; s <<= 1) {
        for (int j = 0; j < EPL; ++j) {
          if ((j & s) == 0) { float a = v[j], b = v[j + s]; v[j] = a + b; v[j + s] = a - b; }
        }
      }
      for (ushort ls = 1; ls < 32; ls <<= 1) {
        const bool upper = (lane & ls) != 0;
        for (int j = 0; j < EPL; ++j) {
          float o = simd_shuffle_xor(v[j], ls);
          v[j] = upper ? (o - v[j]) : (v[j] + o);
        }
      }
      if (pass == 0) {
        for (int j = 0; j < EPL; ++j) { float t = v[j] * norm; mxv = max(mxv, abs(t)); ssv += t * t; }
      } else {
        device char* qr = (device char*)(q + (size_t)row * K + base);
        for (int j = 0; j < EPL; ++j) qr[j] = char(clamp(rint(v[j] * norm * inv), -127.0f, 127.0f));
      }
    }
  }
"""

# One thread per (token, head, which in {q, k, v}); qkv rows are per-head interleaved (H, 3, D).
_QK_ROPE_SRC = r"""
  const uint gid = thread_position_in_grid.x;
  const int BN = qkv_shape[0];
  const int NT = cosv_shape[1];
  if (gid >= (uint)(BN * H * 3)) return;
  const int which = gid % 3;
  const int t = gid / 3;
  const int h = t % H;
  const int bn = t / H;
  const int b = bn / NT;
  const int n = bn - b * NT;
  const device T* src = qkv + (size_t)bn * (3 * H * D) + (h * 3 + which) * D;
  float v[D];
  for (int i = 0; i < D; ++i) v[i] = float(src[i]);
  if (which < 2) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += v[i] * v[i];
    const float r = rsqrt(ss / float(D) + EPS_VALUE);
    for (int i = 0; i < D; ++i) v[i] *= r;
    const device float* c = cosv + (size_t)bn * R;
    const device float* s = sinv + (size_t)bn * R;
    float o[R];
    for (int i = 0; i < R / 2; ++i) o[i] = v[i] * c[i] - v[i + R / 2] * s[i];
    for (int i = R / 2; i < R; ++i) o[i] = v[i] * c[i] + v[i - R / 2] * s[i];
    for (int i = 0; i < R; ++i) v[i] = o[i];
  }
  const size_t off = (((size_t)b * H + h) * NT + n) * D;
  if (which == 0) { for (int i = 0; i < D; ++i) qo[off + i] = static_cast<T>(v[i]); }
  else if (which == 1) { for (int i = 0; i < D; ++i) ko[off + i] = static_cast<T>(v[i]); }
  else { for (int i = 0; i < D; ++i) vo[off + i] = static_cast<T>(v[i]); }
"""

# --video-vae-one-pass-kernels: the same arithmetic as _QK_ROPE_SRC with each head row read and written 16 bytes
# at a time (bf16, head dim a multiple of 8). bf16 -> float32 is a bit shift, so the values are identical.
_QK_ROPE_V2_SRC = _QK_ROPE_SRC.replace(
    "  const device T* src = qkv + (size_t)bn * (3 * H * D) + (h * 3 + which) * D;\n"
    "  float v[D];\n"
    "  for (int i = 0; i < D; ++i) v[i] = float(src[i]);\n",
    r"""  const device uint4* src = (const device uint4*)(qkv + (size_t)bn * (3 * H * D) + (h * 3 + which) * D);
  float v[D];
  for (int i = 0; i < D / 8; ++i) {
    const uint4 w = src[i];
    v[8 * i + 0] = as_type<float>(w.x << 16); v[8 * i + 1] = as_type<float>(w.x & 0xffff0000u);
    v[8 * i + 2] = as_type<float>(w.y << 16); v[8 * i + 3] = as_type<float>(w.y & 0xffff0000u);
    v[8 * i + 4] = as_type<float>(w.z << 16); v[8 * i + 5] = as_type<float>(w.z & 0xffff0000u);
    v[8 * i + 6] = as_type<float>(w.w << 16); v[8 * i + 7] = as_type<float>(w.w & 0xffff0000u);
  }
""").replace(
    "  if (which == 0) { for (int i = 0; i < D; ++i) qo[off + i] = static_cast<T>(v[i]); }\n"
    "  else if (which == 1) { for (int i = 0; i < D; ++i) ko[off + i] = static_cast<T>(v[i]); }\n"
    "  else { for (int i = 0; i < D; ++i) vo[off + i] = static_cast<T>(v[i]); }\n",
    r"""  device T* dst = which == 0 ? qo : (which == 1 ? ko : vo);
  device uint4* d4 = (device uint4*)(dst + off);
  for (int i = 0; i < D / 8; ++i) {
    uint p[8];
    for (int j = 0; j < 8; ++j) p[j] = uint(as_type<ushort>(static_cast<T>(v[8 * i + j])));
    d4[i] = uint4(p[0] | (p[1] << 16), p[2] | (p[3] << 16), p[4] | (p[5] << 16), p[6] | (p[7] << 16));
  }
""")
assert "uint4" in _QK_ROPE_V2_SRC and "qo[off + i]" not in _QK_ROPE_V2_SRC

# --video-vae-one-pass-kernels: rotate-and-quantize in one read. The two-pass kernels (_QROT_NORM_SRC above,
# w8a8._QROT_SRC and w8a8._QROT_SWIGLU_SRC) read the row, apply SiLU * up and the Hadamard transform once for the
# row maximum and again for the codes. Here each simdgroup keeps its BPS rotated blocks in registers between the
# reduction and the quantization: the same operations in the same order, so the codes and scales are identical.
_QROT_ONCE_SRC = r"""
  const int K = KDIM;
  const int row = threadgroup_position_in_grid.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int nb = K / (32 * EPL);
  const float norm = rsqrt(float(32 * EPL));
  float mxv = 0.0f;
  float ssv = 0.0f;
  float vv[BPS][EPL];
  for (int ib = 0; ib < BPS; ++ib) {
    const int blk = (int)sg + ib * NSGQ;
    if (blk < nb) {
      const int base = blk * 32 * EPL + lane * EPL;
      float v[EPL];
      LOAD_ROW
      for (int s = 1; s < EPL; s <<= 1) {
        for (int j = 0; j < EPL; ++j) {
          if ((j & s) == 0) { float a = v[j], b = v[j + s]; v[j] = a + b; v[j + s] = a - b; }
        }
      }
      for (ushort ls = 1; ls < 32; ls <<= 1) {
        const bool upper = (lane & ls) != 0;
        for (int j = 0; j < EPL; ++j) {
          float o = simd_shuffle_xor(v[j], ls);
          v[j] = upper ? (o - v[j]) : (v[j] + o);
        }
      }
      ACCUMULATE
      for (int j = 0; j < EPL; ++j) vv[ib][j] = v[j];
    }
  }
  float inv;
  {
    threadgroup float red[32];
    threadgroup float red2[32];
    mxv = simd_max(mxv);
    ssv = simd_sum(ssv);
    if (lane == 0) { red[sg] = mxv; red2[sg] = ssv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = lane < NSGQ ? red[lane] : 0.0f;
    float v2 = lane < NSGQ ? red2[lane] : 0.0f;
    float s = max(simd_max(v), 1e-8f) / 127.0f;
    float tot = simd_sum(v2);
    if (sg == 0 && lane == 0) sx[row] = s * (NORM ? rsqrt(tot / float(K) + EPS_VALUE) : 1.0f);
    inv = 1.0f / s;
  }
  for (int ib = 0; ib < BPS; ++ib) {
    const int blk = (int)sg + ib * NSGQ;
    if (blk < nb) {
      const int base = blk * 32 * EPL + lane * EPL;
      device char* qr = (device char*)(q + (size_t)row * K + base);
      for (int j = 0; j < EPL; ++j) qr[j] = char(clamp(rint(vv[ib][j] * norm * inv), -127.0f, 127.0f));
    }
  }
"""
_QROT_ONCE_ACC = {
    "norm": "for (int j = 0; j < EPL; ++j) { float t = v[j] * norm; mxv = max(mxv, abs(t)); ssv += t * t; }",
    "plain": "for (int j = 0; j < EPL; ++j) mxv = max(mxv, abs(v[j] * norm));",
}
_QROT_ONCE_LOAD = {
    "plain": "const device T* xr = x + (size_t)row * K;\n"
             "      for (int j = 0; j < EPL; ++j) v[j] = float(xr[base + j]);",
    "swiglu": "const device T* xr = x + (size_t)row * 2 * K;\n"
              "      for (int j = 0; j < EPL; ++j) { float g = float(xr[base + j]); float u = float(xr[K + base + j]);"
              " v[j] = g / (1.0f + metal::exp(-g)) * u; }",
}

_ONE_PASS = False


def set_one_pass_kernels(enabled: bool) -> None:
    """``--video-vae-one-pass-kernels``: one-read rotate-and-quantize and 16-byte Q/K norm + rotary rows in the
    fused decoder block. Same values, bit for bit; default off."""
    global _ONE_PASS
    _ONE_PASS = bool(enabled)


def one_pass_kernels_enabled() -> bool:
    return _ONE_PASS


_kernels: dict = {}


def _kernel(name, inputs, outputs, source, header=""):
    key = (name, source)
    if key not in _kernels:
        _kernels[key] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source,
                                             header=header, ensure_row_contiguous=True)
    return _kernels[key]


def _eps_src(src: str, eps: float) -> str:
    return src.replace("EPS_VALUE", f"{float(eps):.9e}f")


def gemm_ep(a, codes, sa, sb, bias, res=None, *, tile, out_dtype=mx.bfloat16):
    """y = (a . codes^T) * sa * sb + bias (+ res), float32 epilogue, one rounding to ``out_dtype``."""
    k = _kernel("vae_w8a8_gemm_ep", ["a", "b", "sa", "sb", "bias", "res"], ["y"], _GEMM_EP_SRC, w8._HEADER)
    m, kk = a.shape
    n = codes.shape[0]
    tm, tn, nsg, swz = tile["tm"], tile["tn"], tile["nsg"], tile["swz"]
    if n % tn or kk % 32:
        raise ValueError(f"W8A8 GEMM needs N % {tn} == 0 and K % 32 == 0, got N={n} K={kk}")
    tiles = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
    has_res = res is not None
    return k(
        inputs=[a, codes, sa, sb, bias, res if has_res else bias],
        template=[("AT", mx.int8), ("BT", mx.int8), ("CT", mx.int32), ("OT", out_dtype), ("TM", tm), ("TN", tn),
                  ("NSG", nsg), ("SWZ", swz), ("RELAX", False), ("HAS_RES", has_res)],
        grid=(tiles * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(m, n)], output_dtypes=[out_dtype])[0]


def qrot_norm(x, hb, eps, *, nsgq=8):
    """Rotate-and-quantize rows of the raw residual stream; row scale includes the RMSNorm 1/rms."""
    k = _kernel("vae_w8a8_qrot_norm", ["x"], ["q", "sx"], _eps_src(_QROT_NORM_SRC, eps))
    m, kk = x.shape
    q, s = k(inputs=[x], template=[("T", x.dtype), ("EPL", hb // 32), ("NSGQ", nsgq), ("NORM", True)],
             grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
             output_shapes=[(m, kk), (m,)], output_dtypes=[mx.int8, mx.float32])
    return q, s


def qk_norm_rope(qkv, cos, sin, heads, dim_head, eps, batch, tokens):
    """Per-head interleaved qkv [B*N, H*3*D] -> q, k (RMS-normed, rotary on the first R dims), v as (B, H, N, D).

    ``--video-vae-one-pass-kernels`` reads and writes each bf16 head row as ``uint4``, which needs a 16-byte aligned
    address. Row offsets are multiples of 16 bytes (D % 8 == 0), so ``qkv`` itself must start on 16 bytes: true for
    the fused block's ``qkv``, a fresh :func:`gemm_ep` output; do not pass a slice that starts elsewhere.
    ``packed_uint4`` would lift this; its speed has not been measured."""
    rdim = int(cos.shape[-1])
    if _ONE_PASS and qkv.dtype == mx.bfloat16 and dim_head % 8 == 0:
        k = _kernel("vae_qk_norm_rope_v2", ["qkv", "cosv", "sinv"], ["qo", "ko", "vo"], _eps_src(_QK_ROPE_V2_SRC, eps))
    else:
        k = _kernel("vae_qk_norm_rope", ["qkv", "cosv", "sinv"], ["qo", "ko", "vo"], _eps_src(_QK_ROPE_SRC, eps))
    cos = cos.reshape(cos.shape[0], cos.shape[1], rdim).astype(mx.float32)
    sin = sin.reshape(sin.shape[0], sin.shape[1], rdim).astype(mx.float32)
    if cos.shape[0] != batch:
        cos = mx.broadcast_to(cos, (batch, tokens, rdim))
        sin = mx.broadcast_to(sin, (batch, tokens, rdim))
    total = qkv.shape[0] * heads * 3
    shape = (batch, heads, tokens, dim_head)
    q, kk, v = k(inputs=[qkv, cos, sin], template=[("T", qkv.dtype), ("H", heads), ("D", dim_head), ("R", rdim)],
                 grid=(total, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[shape, shape, shape], output_dtypes=[qkv.dtype] * 3)
    return q, kk, v


def qrot_once(x, hb, *, mode, eps=0.0, nsgq=8):
    """One-read rotate-and-quantize. ``mode``: ``norm`` (as :func:`qrot_norm`), ``plain``
    (as ``w8a8.quant_rows_int8_hadamard``) or ``swiglu`` (as ``w8a8.quant_swiglu_rows_int8_hadamard``)."""
    m, width = x.shape
    k = width // 2 if mode == "swiglu" else width
    if (mode == "swiglu" and width % 2) or k % hb or hb % 32:
        raise ValueError(f"rotation block {hb} must be a multiple of 32 dividing K={k}")
    nb = k // hb
    bps = (nb + nsgq - 1) // nsgq
    src = (_QROT_ONCE_SRC.replace("LOAD_ROW", _QROT_ONCE_LOAD["swiglu" if mode == "swiglu" else "plain"])
           .replace("ACCUMULATE", _QROT_ONCE_ACC["norm" if mode == "norm" else "plain"]))
    kern = _kernel(f"vae_w8a8_qrot_once_{mode}", ["x"], ["q", "sx"], _eps_src(src, eps))
    return kern(inputs=[x], template=[("T", x.dtype), ("EPL", hb // 32), ("NSGQ", nsgq), ("BPS", bps), ("KDIM", k),
                                      ("NORM", mode == "norm")],
                grid=(m * nsgq * 32, 1, 1), threadgroup=(nsgq * 32, 1, 1),
                output_shapes=[(m, k), (m,)], output_dtypes=[mx.int8, mx.float32])


_hadamards: dict = {}


@mx.compile
def _convert(w, col, row, h):
    """Same math as ``w8a8.convert_weight`` (float32 rotation, symmetric per-channel int8), with the
    input-channel scale ``col`` applied before rotation and ``row`` folded into the output scale;
    compiled so the pointwise passes fuse (36 blocks: ~1.7 s -> ~0.8 s on M6)."""
    n, k = w.shape
    hb = h.shape[0]
    wf = ((w.astype(mx.float32) * col[None, :]).reshape(n, k // hb, hb) @ h).reshape(n, k)
    s = mx.maximum(mx.max(mx.abs(wf), axis=1), 1e-8) / 127.0
    q = mx.clip(mx.round(wf / s[:, None]), -127, 127).astype(mx.int8)
    return q, s * row


class FusedProjection:
    """int8 codes + per-channel float32 scale and bias (layer scale already folded in). Lazy: the
    caller evaluates (one ``mx.eval`` per block)."""

    def __init__(self, weight: mx.array, bias: mx.array | None, *, col_scale=None, row_scale=None):
        import numpy as np

        n, k = weight.shape
        hb = w8.hadamard_block(int(k))
        if hb not in _hadamards:
            _hadamards[hb] = mx.array(w8.hadamard(hb).astype(np.float32))
        col = mx.ones((k,), mx.float32) if col_scale is None else col_scale.astype(mx.float32)
        row = mx.ones((n,), mx.float32) if row_scale is None else row_scale.astype(mx.float32)
        codes, scale = _convert(weight, col, row, _hadamards[hb])
        b = mx.zeros((n,), mx.float32) if bias is None else bias.astype(mx.float32)
        self.codes, self.scale, self.bias, self.hb = codes, scale, b * row, int(hb)
        self.tile = w8.pick_tile(int(k), int(n))

    def arrays(self):
        return [self.codes, self.scale, self.bias]

    @classmethod
    def from_arrays(cls, codes: mx.array, scale: mx.array, bias: mx.array) -> "FusedProjection":
        """Rebuild from arrays an earlier conversion produced (an on-disk cache): same codes, no conversion."""
        self = cls.__new__(cls)
        n, k = codes.shape
        self.codes, self.scale, self.bias = codes, scale, bias
        self.hb = int(w8.hadamard_block(int(k)))
        self.tile = w8.pick_tile(int(k), int(n))
        return self


class FusedBlock:
    """The four projections of one ViTBlock, prepared for :func:`fused_block_forward`."""

    def __init__(self, block):
        attn, ff = block.attn, block.ff
        self.qkv = FusedProjection(attn.to_qkv.weight, attn.to_qkv.bias if "bias" in attn.to_qkv else None,
                                   col_scale=block.norm1.weight)
        self.out = FusedProjection(attn.to_out.weight, attn.to_out.bias if "bias" in attn.to_out else None,
                                   row_scale=block.scale1)
        self.w1 = FusedProjection(ff.w1.weight, ff.w1.bias if "bias" in ff.w1 else None, col_scale=block.norm2.weight)
        self.w2 = FusedProjection(ff.w2.weight, ff.w2.bias if "bias" in ff.w2 else None, row_scale=block.scale2)
        self.norm1_eps = float(block.norm1.eps)
        self.norm2_eps = float(block.norm2.eps)
        self.attn_eps = float(attn.eps)
        self.heads, self.dim_head, self.scale = attn.heads, attn.dim_head, attn.scale
        mx.eval([a for p in (self.qkv, self.out, self.w1, self.w2) for a in p.arrays()])

    PROJECTIONS = ("qkv", "out", "w1", "w2")

    @classmethod
    def from_projections(cls, block, projections: dict) -> "FusedBlock":
        """``block`` supplies the epsilons and head layout; ``projections`` the four FusedProjections."""
        self = cls.__new__(cls)
        attn = block.attn
        for name in cls.PROJECTIONS:
            setattr(self, name, projections[name])
        self.norm1_eps = float(block.norm1.eps)
        self.norm2_eps = float(block.norm2.eps)
        self.attn_eps = float(attn.eps)
        self.heads, self.dim_head, self.scale = attn.heads, attn.dim_head, attn.scale
        return self


# --video-vae-gemm-tile: int8 GEMM tiles for the fused decoder only (None = each projection's tile from conversion,
# which follows a global --w8a8-tile).
_DECODE_TILE: dict | None = None


def parse_gemm_tile(spec: str | None) -> dict | None:
    """``default`` (the per-shape table in ``w8a8.pick_tile``, ignoring a global ``--w8a8-tile``), ``TM/TN/NSG/SWZ``
    for all four projections, or ``qkv:T,out:T,w1:T,w2:T`` (any subset). Speed only: int8 products accumulate
    exactly in int32, and the float32 epilogue is the same per element, so every tile gives the same output bits."""
    if not spec:
        return None

    def one(t: str):
        if t == "default":
            return "default"
        try:
            tm, tn, nsg, swz = (int(v) for v in t.split("/"))
        except ValueError:
            raise ValueError(f"VAE GEMM tile must look like 128/64/4/2 or default, got {t!r}") from None
        if tm not in (128, 256) or tn not in (32, 64, 128) or nsg not in (4, 8) or swz not in (1, 2, 4):
            raise ValueError(f"unsupported VAE GEMM tile {t!r}: tm 128|256, tn 32|64|128, nsg 4|8, swz 1|2|4")
        return dict(tm=tm, tn=tn, nsg=nsg, swz=swz)

    if ":" not in spec:
        return {"*": one(spec)}
    out = {}
    for part in spec.split(","):
        name, _, t = part.partition(":")
        if name not in FusedBlock.PROJECTIONS:
            names = ", ".join(FusedBlock.PROJECTIONS)
            raise ValueError(f"VAE GEMM tile projection must be one of {names}, got {name!r}")
        if name in out:
            raise ValueError(f"VAE GEMM tile names projection {name!r} twice in {spec!r}")
        out[name] = one(t)
    return out


_tile_fallbacks: set[str] = set()  # projections whose fallback has been printed for the current spec


def set_decode_gemm_tile(spec: str | None) -> None:
    global _DECODE_TILE
    _DECODE_TILE = parse_gemm_tile(spec)
    _tile_fallbacks.clear()


def _tile(p: FusedProjection, name: str) -> dict:
    """The GEMM tile for projection ``name``: the switch's, or the conversion-time tile when the switch is off, does
    not name this projection, or asks for a ``tn`` that does not divide its N (printed once per projection)."""
    if _DECODE_TILE is None:
        return p.tile
    t = _DECODE_TILE.get(name, _DECODE_TILE.get("*"))
    n, k = p.codes.shape
    if t == "default":
        return w8.default_tile(int(k), int(n))
    if t is None:
        return p.tile
    if int(n) % t["tn"]:
        if name not in _tile_fallbacks:
            _tile_fallbacks.add(name)
            asked, kept = ("/".join(str(d[key]) for key in ("tm", "tn", "nsg", "swz")) for d in (t, p.tile))
            print(f"  --video-vae-gemm-tile: {name} keeps {kept}, because tn {t['tn']} of {asked} does not divide "
                  f"its {int(n)} outputs", flush=True)
        return p.tile
    return t


def fused_block_forward(f: FusedBlock, x: mx.array, rotary) -> mx.array:
    b, n, dim = x.shape
    x2 = x.reshape(b * n, dim)
    once = _ONE_PASS
    qa, sa = qrot_once(x2, f.qkv.hb, mode="norm", eps=f.norm1_eps) if once else qrot_norm(x2, f.qkv.hb, f.norm1_eps)
    qkv = gemm_ep(qa, f.qkv.codes, sa, f.qkv.scale, f.qkv.bias, tile=_tile(f.qkv, "qkv"), out_dtype=x.dtype)
    q, k, v = qk_norm_rope(qkv, rotary[0], rotary[1], f.heads, f.dim_head, f.attn_eps, b, n)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=f.scale)
    o = o.transpose(0, 2, 1, 3).reshape(b * n, f.heads * f.dim_head)
    qo, so = qrot_once(o, f.out.hb, mode="plain") if once else w8.quant_rows_int8_hadamard(o, f.out.hb)
    x2 = gemm_ep(qo, f.out.codes, so, f.out.scale, f.out.bias, x2, tile=_tile(f.out, "out"), out_dtype=x.dtype)
    qf, sf = qrot_once(x2, f.w1.hb, mode="norm", eps=f.norm2_eps) if once else qrot_norm(x2, f.w1.hb, f.norm2_eps)
    fused = gemm_ep(qf, f.w1.codes, sf, f.w1.scale, f.w1.bias, tile=_tile(f.w1, "w1"), out_dtype=x.dtype)
    qs, ss = (qrot_once(fused, f.w2.hb, mode="swiglu") if once
              else w8.quant_swiglu_rows_int8_hadamard(fused, f.w2.hb))
    x2 = gemm_ep(qs, f.w2.codes, ss, f.w2.scale, f.w2.bias, x2, tile=_tile(f.w2, "w2"), out_dtype=x.dtype)
    return x2.reshape(b, n, dim)
