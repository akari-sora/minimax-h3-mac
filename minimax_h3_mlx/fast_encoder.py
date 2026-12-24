"""The video encoder's convolutions as matrix products, which newer GPUs run on their matrix units (``--video-vae-encode-matmul``).

The 3x3x3 convolutions with stride 1 are F(4x4, 3x3) Winograd: a 4x4 block of output pixels takes 36 multiplications per channel
pair and temporal tap instead of 144. The others (the first one, the downsampling ones) multiply the unfolded neighbourhoods.
Both write the frames of a pixel next to each other, so that a frame and the two before it are one row of the matrix product and
the next row starts one frame later in the same memory. The group norm and activation before a convolution, its padding and the
addition of the residual happen while its kernels read and write.

The transforms run in float32, the products in float16. Both Winograd transforms are scaled so that neither the pixels nor the
weights leave the range float16 is good at (the textbook form multiplies the pixels by up to 100 and the weights by down to
1/576). Not bit-identical to ``mx.conv3d``: about 1e-3 of the output per convolution. The latent it leads to is drawn from a
posterior whose own noise is at least six times larger (docs/optimizations.md has the measurement).
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

BLOCK = 4  # output pixels per side of one Winograd block
PLANES = (BLOCK + 2) ** 2
MIN_CHANNELS = 64  # below it the transforms cost more than the products save
STRIP_BYTES = 768 << 20  # the most one strip of pixel rows may take as the input of the products

_ENABLED = False


def set_fast_encoder(enabled: bool) -> None:
    global _ENABLED
    _ENABLED = bool(enabled)


# Mean and variance of every group of channels in every row of pixels, about the row's first value: a large mean costs no digits.
_ROWS = """
  const uint g = thread_position_in_grid.x, y = thread_position_in_grid.y, f = thread_position_in_grid.z;
  const device float4* src = (const device float4*)x + ((size_t)f * H + y) * W * C4 + g * N;
  const float origin = src[0].x;
  float sum = 0, squares = 0;
  for (int i = 0; i < W; i++, src += C4)
    for (int k = 0; k < N; k++) { const float4 d = src[k] - origin; sum += dot(d, 1); squares += dot(d, d); }
  const float mean = sum / (W * N * 4);
  device float* dst = out + (((size_t)f * H + y) * G + g) * 2;
  dst[0] = origin + mean; dst[1] = squares / (W * N * 4) - mean * mean;
"""
# Shared by the two kernels that read x (F, H, W, C). A thread takes 4 channels of one block or pixel (tx, ty) and frame f of the
# P padded ones, the first two of which are empty.
_PLACE = """
  const uint c4 = thread_position_in_grid.x, tx = thread_position_in_grid.y;
  const uint ty = thread_position_in_grid.z / P, f = thread_position_in_grid.z % P;
  const bool empty = f < 2 || f >= F + 2;
  const device float4* src = (const device float4*)x + (empty ? 0 : (size_t)(f - 2) * H * W * C4) + c4;
"""
# B d / (4, 6, 6, 6, 6, 1) for six pixels d of a line
_LINE = """
inline int h3_reflect(int i, int n) { i = abs(i); return i < n ? i : 2 * n - 2 - i; }
inline void h3_wino_line(thread const float4* d, thread float4* t) {
  float4 p = d[4] - 4 * d[2], q = d[3] - 4 * d[1], u = d[4] - d[2], v = 2 * (d[3] - d[1]);
  const float s = 1.0f / 6;
  t[0] = d[0] - 1.25f * d[2] + 0.25f * d[4];
  t[1] = (p + q) * s; t[2] = (p - q) * s; t[3] = (u + v) * s; t[4] = (u - v) * s;
  t[5] = 4 * d[1] - 5 * d[3] + d[5];
}
"""
# With NORM the group norm (a factor and an offset per frame and channel) and SiLU are applied on the way in.
_FORWARD = _PLACE + """
  float4 t[6][6], line[6], got[6];
  if (!empty) {
    float4 a = 1, b = 0;
    if (NORM) { a = ((const device float4*)factor)[(f - 2) * C4 + c4]; b = ((const device float4*)offset)[(f - 2) * C4 + c4]; }
    for (int j = 0; j < 6; j++) {
      const int xx = h3_reflect(int(tx) * 4 + j - 1, W);
      for (int i = 0; i < 6; i++) {
        float4 v = src[((size_t)h3_reflect(int(ty + first) * 4 + i - 1, H) * W + xx) * C4];
        if (NORM) { v = v * a + b; v = v / (1 + exp(-v)); }
        line[i] = v;
      }
      h3_wino_line(line, got);
      for (int i = 0; i < 6; i++) t[i][j] = got[i];
    }
  } else {
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) t[i][j] = 0;
  }
  device half4* dst = (device half4*)out + (((size_t)ty * NX + tx) * P + f) * C4 + c4;
  const size_t plane = (size_t)NY * NX * P * C4;
  for (int i = 0; i < 6; i++) {
    h3_wino_line(t[i], got);
    for (int j = 0; j < 6; j++) dst[(i * 6 + j) * plane] = half4(got[j]);
  }
"""
_INVERSE = """
  const uint c4 = thread_position_in_grid.x, tx = thread_position_in_grid.y;
  const uint ty = thread_position_in_grid.z / F, f = thread_position_in_grid.z % F;
  const device half4* src = (const device half4*)x + (((size_t)ty * NX + tx) * P + f) * C4 + c4;
  const size_t plane = (size_t)ROWS * C4, line = (size_t)NX * 4 * C4;
  float4 t[4][6];
  for (int j = 0; j < 6; j++) {
    float4 m[6];
    for (int i = 0; i < 6; i++) m[i] = float4(src[(i * 6 + j) * plane]);
    float4 a = m[1] + m[2], b = m[1] - m[2], c = m[3] + m[4], d = m[3] - m[4];
    t[0][j] = m[0] + a + c; t[1][j] = b + 2 * d; t[2][j] = a + 4 * c; t[3][j] = b + 8 * d + m[5];
  }
  device float4* dst = (device float4*)out + ((size_t)f * NY + ty) * 4 * line + tx * 4 * C4 + c4;
  const device float4* skip = (const device float4*)residual;
  if (SKIP) skip += ((size_t)f * H + (ty + first) * 4) * line + tx * 4 * C4 + c4;
  const float4 bias4 = ((const device float4*)bias)[c4];
  for (int i = 0; i < 4; i++) {
    thread float4* m = t[i];
    const float4 a = m[1] + m[2], b = m[1] - m[2], c = m[3] + m[4], d = m[3] - m[4];
    const float4 y[4] = {m[0] + a + c, b + 2 * d, a + 4 * c, b + 8 * d + m[5]};
    for (int k = 0; k < 4; k++) dst[i * line + k * C4] = y[k] + bias4 + (SKIP ? skip[i * line + k * C4] : 0);
  }
"""
# The 3x3 pixels around (or, with BEFORE = 0, right of and below) every S-th one, side by side.
_UNFOLD = _PLACE + """
  device half4* dst = (device half4*)out + ((((size_t)ty * NX + tx) * P + f) * 9) * C4 + c4;
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    const int yy = h3_reflect(int(ty + first) * S + i - BEFORE, H), xx = h3_reflect(int(tx) * S + j - BEFORE, W);
    dst[(i * 3 + j) * C4] = empty ? half4(0) : half4(src[((size_t)yy * W + xx) * C4]);
  }
"""
# The products, pixel by pixel, back to frame by frame.
_FOLD = """
  const uint c4 = thread_position_in_grid.x, tx = thread_position_in_grid.y;
  const uint ty = thread_position_in_grid.z / F, f = thread_position_in_grid.z % F;
  const device half4* src = (const device half4*)x + (((size_t)ty * NX + tx) * P + f) * C4 + c4;
  ((device float4*)out)[(((size_t)f * NY + ty) * NX + tx) * C4 + c4] = float4(*src) + ((const device float4*)bias)[c4];
"""


@lru_cache(maxsize=1)
def _kernels():
    def kernel(name, inputs, source, header=""):
        return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["out"], header=header, source=source)

    return (kernel("h3_group_rows", ["x"], _ROWS), kernel("h3_wino_forward", ["x", "first", "factor", "offset"], _FORWARD, _LINE),
            kernel("h3_wino_inverse", ["x", "bias", "first", "residual"], _INVERSE),
            kernel("h3_unfold", ["x", "first"], _UNFOLD, _LINE), kernel("h3_fold", ["x", "bias"], _FOLD))


def _taps(w: mx.array, axis: int) -> list[mx.array]:
    """The three taps of one spatial axis as the six of its transform: (4, 6, 6, 6, 6, 1) G w."""
    a, b, c = (mx.take(w, i, axis=axis) for i in range(3))
    return [a, -(a + b + c), b - a - c, a / 4 + b / 2 + c, a / 4 - b / 2 + c, c]


def winograd_weights(weight: mx.array) -> mx.array:
    """``(O, 3, 3, 3, C)`` -> the ``(36, 3 C, O)`` float16 weights of the products, the temporal taps behind each other."""
    planes = mx.stack([p for row in _taps(weight.astype(mx.float32), 2) for p in _taps(row, 2)])  # (36, O, 3, C)
    return planes.flatten(2).swapaxes(1, 2).astype(mx.float16)


def unfolded_weights(weight: mx.array) -> mx.array:
    """``(O, 3, 3, 3, C)`` -> ``(27 C, O)`` in float16, with C rounded up to whole vectors of 4."""
    return mx.pad(weight, [(0, 0)] * 4 + [(0, -weight.shape[-1] % 4)]).flatten(1).T.astype(mx.float16)


def _kept(module, make) -> mx.array:
    """The weights a convolution multiplies with, kept beside its parameters and gone with the module."""
    source, weights = getattr(module, "_fast_encoder", (None, None))
    if source is not module.weight:  # none yet, or other weights were loaded into this module since
        weights = make(module.weight)
        mx.eval(weights)
        object.__setattr__(module, "_fast_encoder", (module.weight, weights))
    return weights


def _ready(module, x: mx.array) -> bool:
    return (_ENABLED and x.dtype == mx.float32 and x.shape[0] == 1 and mx.default_device() == mx.gpu and "bias" in module
            and tuple(module.weight.shape[1:4]) == (3, 3, 3) and module.temporal_padding == 2 and module.weight.shape[0] % 4 == 0)


def _winograd_fits(module, x: mx.array, channels: int) -> bool:
    out_channels = module.weight.shape[0]
    return (_ready(module, x) and tuple(module.stride) == (1, 1, 1) and module.spatial_padding == 1
            and min(channels, out_channels) >= MIN_CHANNELS and not (channels % 4 or x.shape[2] % BLOCK or x.shape[3] % BLOCK))


def block_fits(block, x: mx.array) -> bool:
    """Whether a residual block of the encoder runs through :func:`residual_block`: enabled, a single float32 clip on the GPU, a
    size in whole Winograd blocks and groups of whole vectors of 4 channels."""
    width, out_channels = x.shape[-1], block.conv1.weight.shape[0]
    return (_winograd_fits(block.conv1, x, width) and _winograd_fits(block.conv2, x, out_channels)
            and not (width % (4 * block.norm1.num_groups) or out_channels % (4 * block.norm2.num_groups)))


def unfold_fits(module, x: mx.array) -> bool:
    """Whether this convolution of the encoder runs through :func:`unfolded`."""
    return _ready(module, x) and min(x.shape[2:4]) >= 4


def _threads(c4: int) -> tuple[int, int, int]:
    """A thread group of 128 for a kernel that takes 4 of ``4 * c4`` channels per thread: neighbours in memory together."""
    return min(c4, 16), 128 // min(c4, 16), 1


def _affine(norm, x: mx.array) -> tuple[mx.array, mx.array]:
    """A group norm that keeps the frames apart, as ``x * factor + offset`` with one row of channels per frame."""
    _, frames, height, width, channels = x.shape
    groups, size = norm.num_groups, channels // norm.num_groups
    rows = _kernels()[0](inputs=[x], grid=(groups, height, frames), threadgroup=(groups, 8, 1),
                         template=[("C4", channels // 4), ("N", size // 4), ("G", groups), ("H", height), ("W", width)],
                         output_shapes=[(frames, height, groups, 2)], output_dtypes=[mx.float32])[0]
    means, spreads = rows[..., 0], rows[..., 1]
    mean = means.mean(axis=1, keepdims=True)
    variance = spreads.mean(axis=1) + mx.square(means - mean).mean(axis=1)
    factor = mx.repeat(mx.rsqrt(variance + norm.eps), size, axis=1) * norm.weight
    return factor, norm.bias - mx.repeat(mean[:, 0], size, axis=1) * factor


def _strips(rows: int, row_bytes: int, strip) -> mx.array:
    """``strip(first, n)`` over all pixel or block rows, at most ``STRIP_BYTES`` at a time."""
    step = max(1, STRIP_BYTES // row_bytes)
    parts = []
    for first in range(0, rows, step):
        parts.append(strip(mx.array(first, mx.uint32), min(step, rows - first)))
        mx.eval(parts[-1])  # or the buffers of many convolutions would be alive at once
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)


def winograd(module, x: mx.array, norm=None, residual: mx.array | None = None) -> mx.array:
    """The padded convolution of a :class:`~minimax_h3_mlx.video_vae.CausalConv3d` with stride 1: of ``x``, or of
    ``silu(norm(x))``, plus ``residual`` if there is one."""
    weights = _kept(module, winograd_weights)
    _, forward, inverse, *_ = _kernels()
    none = mx.zeros((16,), mx.float32)  # fewer than 8 numbers would arrive in another address space
    factor, offset = (none, none) if norm is None else _affine(norm, x)
    _, frames, height, width, channels = x.shape
    out_channels, columns, padded = weights.shape[2], width // BLOCK, frames + 2

    def strip(first, n):
        lines = n * columns * padded
        planes = forward(inputs=[x, first, factor, offset], grid=(channels // 4, columns, n * padded),
                         threadgroup=_threads(channels // 4),
                         template=[("NORM", norm is not None), ("C4", channels // 4), ("NY", n), ("NX", columns), ("H", height),
                                   ("W", width), ("F", frames), ("P", padded)],
                         output_shapes=[(PLANES, lines, channels)], output_dtypes=[mx.float16])[0]
        # a row is a frame and the two behind it; the two rows of a block that run into the next one are never read
        product = mx.as_strided(planes, (PLANES, lines - 2, 3 * channels), (lines * channels, channels, 1)) @ weights
        return inverse(inputs=[product, module.bias.astype(mx.float32), first, none if residual is None else residual],
                       template=[("SKIP", residual is not None), ("C4", out_channels // 4), ("NY", n), ("NX", columns),
                                 ("H", height), ("F", frames), ("P", padded), ("ROWS", lines - 2)],
                       grid=(out_channels // 4, columns, n * frames), threadgroup=_threads(out_channels // 4),
                       output_shapes=[(1, frames, n * BLOCK, width, out_channels)], output_dtypes=[mx.float32])[0]

    return _strips(height // BLOCK, PLANES * columns * padded * max(channels, out_channels) * 2, strip)


def unfolded(module, x: mx.array, before: int = 1) -> mx.array:
    """A causal 3x3x3 convolution of ``x``, reflected in space by ``before`` pixels at the top and left and by one at the bottom
    and right."""
    weights = _kept(module, unfolded_weights)
    if x.shape[-1] % 4:
        x = mx.pad(x, [(0, 0)] * 4 + [(0, -x.shape[-1] % 4)])
    _, frames, height, width, channels = x.shape
    time, stride, _ = module.stride
    out_channels = weights.shape[1]
    lines, columns = (height + before - 2) // stride + 1, (width + before - 2) // stride + 1
    padded = frames + 2 + -(frames + 2) % time  # whole steps, so that the rows of all pixels are equally far apart
    steps, out_frames = padded // time, (frames - 1) // time + 1

    def strip(first, n):
        around = _kernels()[3](inputs=[x, first], grid=(channels // 4, columns, n * padded), threadgroup=_threads(channels // 4),
                               template=[("C4", channels // 4), ("NX", columns), ("H", height), ("W", width), ("F", frames),
                                         ("P", padded), ("S", stride), ("BEFORE", before)],
                               output_shapes=[(n * columns * padded, 9 * channels)], output_dtypes=[mx.float16])[0]
        product = mx.as_strided(around, ((n * columns * padded - 3) // time + 1, 27 * channels), (time * 9 * channels, 1)) @ weights
        return _kernels()[4](inputs=[product, module.bias.astype(mx.float32)], threadgroup=_threads(out_channels // 4),
                             grid=(out_channels // 4, columns, n * out_frames),
                             template=[("C4", out_channels // 4), ("NY", n), ("NX", columns), ("F", out_frames), ("P", steps)],
                             output_shapes=[(1, out_frames, n, columns, out_channels)], output_dtypes=[mx.float32])[0]

    return _strips(lines, columns * padded * 9 * channels * 2, strip)


def residual_block(block, x: mx.array) -> mx.array:
    """A :class:`~minimax_h3_mlx.video_vae.ResnetBlock3d` that :func:`block_fits`."""
    h = winograd(block.conv1, x, block.norm1)
    if "nin_shortcut" in block:  # a 1x1x1 convolution
        shortcut = block.nin_shortcut
        x = mx.addmm(shortcut.bias, x, shortcut.weight.reshape(shortcut.weight.shape[0], -1).T)
    return winograd(block.conv2, h, block.norm2, x)
