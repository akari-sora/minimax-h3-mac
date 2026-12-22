"""Bit-identical Metal kernels for the audio decoder's alias-free SnakeBeta activations.

BigVGAN wraps every activation in ``upsample 2x -> SnakeBeta -> downsample 2x`` (127 of them in the
MiniMax-H3 decoder). The resamplers are depthwise 12-tap Kaiser-sinc convolutions, and MLX runs a
depthwise (``groups == channels``) strided or transposed convolution through its generic grouped
path: an im2col unfold plus one steel GEMM per channel with ``N = 1`` output column, or an implicit
GEMM of the same shape. On a 24 GB Apple M6 those two convolutions took ~1.8 s of the ~3.4 s decode.

The kernels here compute the same sums directly, one thread per output sample:

* ``aa_up_snake``: edge pad -> transposed depthwise conv (stride 2) -> ``* 2`` -> crop -> SnakeBeta.
* ``aa_down``: edge pad -> depthwise conv (stride 2).

**Why the output is bit-identical.** The steel GEMM accumulates the 12 taps (zero-filled where the
unfold marks a position invalid, then zero-padded to the K tile) with simdgroup multiply-accumulate,
which measured on Apple GPUs as a sequential ``fma`` chain from ``+0`` in ascending K order. These
kernels run that exact chain, including the zero taps, so each accumulator rounds identically.
SnakeBeta is evaluated with the same IEEE single-precision operations MLX's separate element-wise
kernels perform (``precise::sin``, plain multiplies and adds, one rounding each); its two per-channel
vectors (``exp(alpha)`` and ``1 / (exp(beta) + 1e-9)``) are still computed by MLX itself.

Because the claim rests on how a given GPU executes simdgroup MMA, :func:`self_check` compares the
kernels with the stock MLX path, bit for bit, on small inputs the first time the switch is used in
a process; any difference turns the switch off for that process (``set_enabled`` reports why) and
the stock path runs. Off by default (``--audio-fast-activation``).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

_ENABLED = False
_CHECKED: bool | None = None  # None: not yet checked in this process
_CHECK_DETAIL = ""

_HEADER = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
"""

# One thread per output sample of the cropped upsampled signal, (B, Lout, C) row-major.
_UP_SNAKE_SOURCE = r"""
  const uint gid = thread_position_in_grid.x;
  const int L = x_shape[1];
  const int C = x_shape[2];
  const int B = x_shape[0];
  const int LOUT = params[0];
  const int PAD = params[1];
  const int PAD_LEFT = params[2];
  const int LP = L + 2 * PAD;
  if ((int64_t)gid >= (int64_t)B * LOUT * C) return;
  const int c = gid % C;
  const int j = (gid / C) % LOUT;
  const int b = gid / (C * LOUT);
  const int o = j + PAD_LEFT;
  const size_t base = (size_t)b * L * C + c;
  float acc = 0.0f;
  for (int ws = 0; ws < TAPS; ++ws) {
    const int p = o - ws;
    float a = 0.0f;
    if (p >= 0 && (p % RATIO) == 0 && (p / RATIO) < LP) {
      const int src = metal::clamp(p / RATIO - PAD, 0, L - 1);
      a = x[base + (size_t)src * C];
    }
    acc = metal::fma(a, w[ws], acc);
  }
  const float v = float(RATIO) * acc;
  if (SNAKE) {
    const float t = alpha[c] * v;
    const float s = metal::precise::sin(t);
    const float q = s * s;
    const float m = rinv[c] * q;
    out[gid] = v + m;
  } else {
    out[gid] = v;
  }
"""

_DOWN_SOURCE = r"""
  const uint gid = thread_position_in_grid.x;
  const int L = u_shape[1];
  const int C = u_shape[2];
  const int B = u_shape[0];
  const int LOUT = params[0];
  const int PAD_LEFT = params[1];
  if ((int64_t)gid >= (int64_t)B * LOUT * C) return;
  const int c = gid % C;
  const int n = (gid / C) % LOUT;
  const int b = gid / (C * LOUT);
  const size_t base = (size_t)b * L * C + c;
  float acc = 0.0f;
  for (int k = 0; k < TAPS; ++k) {
    const int src = metal::clamp(STRIDE * n + k - PAD_LEFT, 0, L - 1);
    acc = metal::fma(u[base + (size_t)src * C], w[k], acc);
  }
  out[gid] = acc;
"""


@lru_cache(maxsize=None)
def _kernels():
    metal_kernel = getattr(getattr(mx, "fast", None), "metal_kernel", None)
    if metal_kernel is None:
        return None
    up = metal_kernel(
        name="h3_audio_aa_up_snake",
        input_names=["x", "w", "alpha", "rinv", "params"],
        output_names=["out"],
        source=_UP_SNAKE_SOURCE,
        header=_HEADER,
    )
    down = metal_kernel(
        name="h3_audio_aa_down",
        input_names=["u", "w", "params"],
        output_names=["out"],
        source=_DOWN_SOURCE,
        header=_HEADER,
    )
    return up, down


def available() -> bool:
    try:
        return mx.metal.is_available() and _kernels() is not None
    except Exception:  # pragma: no cover - non-Metal builds
        return False


def upsample_geometry(length: int, ratio: int, kernel_size: int) -> tuple[int, int, int]:
    """``(output length, edge pad, crop left)`` of ``UpSample1d`` for an input of ``length``."""
    pad = kernel_size // ratio - 1
    pad_left = pad * ratio + (kernel_size - ratio) // 2
    pad_right = pad * ratio + (kernel_size - ratio + 1) // 2
    full = (length + 2 * pad - 1) * ratio + kernel_size
    return full - pad_left - pad_right, pad, pad_left


def downsample_geometry(length: int, stride: int, kernel_size: int) -> tuple[int, int]:
    """``(output length, edge pad left)`` of ``LowPassFilter1d`` for an input of ``length``."""
    even = kernel_size % 2 == 0
    pad_left = kernel_size // 2 - int(even)
    pad_right = kernel_size // 2
    return (length + pad_left + pad_right - kernel_size) // stride + 1, pad_left


def up_snake(x: mx.array, filt: mx.array, ratio: int, alpha: mx.array | None, rinv: mx.array | None) -> mx.array:
    """``UpSample1d`` followed (when ``alpha`` is given) by SnakeBeta, for float32 ``(B, L, C)``.

    ``alpha`` is ``exp(alpha_param)`` and ``rinv`` is ``reciprocal(exp(beta_param) + 1e-9)``, both
    ``(C,)`` float32 computed by MLX exactly as ``SnakeBeta.__call__`` does.
    """
    up, _ = _kernels()
    b, length, channels = x.shape
    taps = int(filt.size)
    lout, pad, pad_left = upsample_geometry(length, ratio, taps)
    snake = alpha is not None
    if not snake:
        alpha = rinv = mx.zeros((1,), dtype=mx.float32)
    total = b * lout * channels
    return up(
        inputs=[x, filt.reshape(-1).astype(mx.float32), alpha, rinv, mx.array([lout, pad, pad_left], dtype=mx.int32)],
        template=[("TAPS", taps), ("RATIO", ratio), ("SNAKE", int(snake))],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, lout, channels)],
        output_dtypes=[mx.float32],
    )[0]


def down(u: mx.array, filt: mx.array, stride: int) -> mx.array:
    """``LowPassFilter1d`` (edge pad + strided depthwise conv) for float32 ``(B, L, C)``."""
    _, kernel = _kernels()
    b, length, channels = u.shape
    taps = int(filt.size)
    lout, pad_left = downsample_geometry(length, stride, taps)
    total = b * lout * channels
    return kernel(
        inputs=[u, filt.reshape(-1).astype(mx.float32), mx.array([lout, pad_left], dtype=mx.int32)],
        template=[("TAPS", taps), ("STRIDE", stride)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, lout, channels)],
        output_dtypes=[mx.float32],
    )[0]


def _bits_equal(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(mx.all(a.view(mx.uint32) == b.view(mx.uint32)).item())


def compare_activation(act, x: mx.array) -> tuple[bool, str]:
    """Run one ``Activation1d(SnakeBeta)`` both ways on ``x``; ``(bit-identical, detail)``."""
    stock = act.stock(x)
    fast = act.fast(x)
    mx.eval(stock, fast)
    if _bits_equal(stock, fast):
        return True, ""
    diff = mx.abs(stock - fast)
    n_bad = int(mx.sum(stock.view(mx.uint32) != fast.view(mx.uint32)).item())
    return False, f"{n_bad}/{stock.size} samples differ, max |diff| {float(mx.max(diff).item()):.3e} at {tuple(x.shape)}"


def self_check() -> tuple[bool, str]:
    """Bit-compare the kernels with the stock MLX path on small random activations (once per process).

    Covers odd and tiny lengths (below the edge pad), batch 1 and 2, channel counts that do and do
    not fill a SIMD group, a shape past MLX's large-GEMM tile switch, and exact zeros, negative zeros
    and subnormals in the input.
    """
    global _CHECKED, _CHECK_DETAIL
    if _CHECKED is not None:
        return _CHECKED, _CHECK_DETAIL
    if not available():
        _CHECKED, _CHECK_DETAIL = False, "mx.fast.metal_kernel or Metal unavailable"
        return _CHECKED, _CHECK_DETAIL
    from .audio_vae import Activation1d, SnakeBeta

    key = mx.random.key(20261222)
    ok, detail = True, ""
    # the last case passes 2**20 GEMM outputs (groups x rows), where MLX picks other GEMM tiles on
    # large GPUs ("large matmul" in GEMM_TPARAM_MACRO)
    for i, (batch, length, channels) in enumerate(
        ((2, 67, 16), (1, 3, 8), (2, 130, 24), (1, 1, 32), (1, 9, 2), (1, 8192, 128))
    ):
        k1, k2, k3, key = mx.random.split(key, 4)
        act = Activation1d(SnakeBeta(channels))
        act.act.alpha = mx.random.uniform(-1.0, 1.0, (channels,), key=k1)
        act.act.beta = mx.random.uniform(-1.0, 1.0, (channels,), key=k2)
        x = mx.random.normal((batch, length, channels), key=k3) * 0.5
        if i == 0:
            flat = x.reshape(-1)
            specials = mx.array([0.0, -0.0, 1e-40, -1e-40, 1e-45, -2.5e-39], dtype=mx.float32)
            flat = mx.concatenate([specials, flat[specials.size:]])
            x = flat.reshape(x.shape)
        same, why = compare_activation(act, x)
        if not same:
            ok, detail = False, why
            break
    _CHECKED, _CHECK_DETAIL = ok, detail
    return ok, detail


def set_enabled(enabled: bool) -> tuple[bool, str]:
    """Turn the fast activation on or off; ``(now on, reason if it could not be turned on)``.

    Turning it on runs :func:`self_check` once per process; a failed check leaves it off.
    """
    global _ENABLED
    if not enabled:
        _ENABLED = False
        return False, ""
    ok, detail = self_check()
    _ENABLED = ok
    return ok, detail


def enabled() -> bool:
    return _ENABLED


def applies(x: mx.array) -> bool:
    """Whether the kernels reproduce the stock path for ``x`` (float32 ``(B, L, C)``, ``C >= 2``).

    One channel is excluded: with ``groups == 1`` MLX leaves the grouped-convolution path for its
    regular GEMM, which on Neural-Accelerator GPUs runs float32 as TF32 (measured: 7e-4 relative
    difference), so there is nothing bit-exact to reproduce. The decoder's activations have 8+.
    """
    return x.dtype == mx.float32 and x.ndim == 3 and x.shape[-1] >= 2


def reset_for_tests() -> None:
    global _ENABLED, _CHECKED, _CHECK_DETAIL
    _ENABLED, _CHECKED, _CHECK_DETAIL = False, None, ""
