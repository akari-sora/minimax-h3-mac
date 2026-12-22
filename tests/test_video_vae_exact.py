"""Exact video VAE switches: each changes speed only, never a decoded value or frame byte.

* ``--video-vae-gemm-tile``: the fused W8A8 decoder's int8 GEMM tiles (int32 accumulation is exact).
* ``--video-vae-one-pass-kernels``: one-read rotate-and-quantize and 16-byte Q/K norm + rotary rows in the fused
  W8A8 decoder block (the same operations in the same order).
* ``--video-vae-gpu-post``: the pipeline's uint8 post-processing on the GPU, the same float32 operations, on the
  one-shot route and on the ``--stream-mux`` route (uint8 chunks to the sink).

The ``gpu`` tests need Metal (the W8A8 kernels are Metal kernels); the CLI, parser, tile-choice and
post-processing-route checks run on any device.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from minimax_h3_mlx import vae_w8a8, video_vae, w8a8  # noqa: E402
from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD  # noqa: E402
from minimax_h3_mlx.video_vae import (  # noqa: E402
    VideoVAE,
    decode_buffer_cache,
    decoder_rope_cache,
    frames_to_uint8,
    frames_to_uint8_host,
    gpu_post_enabled,
    set_decoder_block_eval,
    set_gpu_post,
)
from test_video_vae_decode_cache import config  # noqa: E402

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _reset():
    yield
    set_gpu_post(False)
    set_decoder_block_eval(True)
    vae_w8a8.set_decode_gemm_tile(None)
    vae_w8a8.set_one_pass_kernels(False)
    w8a8.set_w8a8_tile(None)


def _fused_model() -> VideoVAE:
    """``config()`` with widths the W8A8 rotation takes (head_dim 96: K % 32, N % 64, rotary dims % 6), bf16, fused."""
    mx.random.seed(0)
    vae = VideoVAE(replace(config(), decoder_attention_head_dim=96))
    for block in vae.decoder.transformer_blocks:
        block.scale1 = mx.random.normal(block.scale1.shape)
        block.scale2 = mx.random.normal(block.scale2.shape)
    vae.decoder.register_tokens = mx.random.normal(vae.decoder.register_tokens.shape)
    mx.eval(vae.parameters())
    vae.tile_sample_min_height = vae.tile_sample_min_width = 8
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    vae.set_dtype(mx.bfloat16)
    vae.set_fast_qk_norm(True)
    vae.set_decoder_w8a8("fused")
    return vae


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32)).view(np.uint32)


def _decode(vae, z, **options):
    with decode_buffer_cache(64), decoder_rope_cache(True):
        out = vae.decode(z, **options)
        mx.eval(out)
    return _bits(out)


def test_gemm_tile_parser():
    assert vae_w8a8.parse_gemm_tile(None) is None
    assert vae_w8a8.parse_gemm_tile("default") == {"*": "default"}
    assert vae_w8a8.parse_gemm_tile("256/64/8/2") == {"*": dict(tm=256, tn=64, nsg=8, swz=2)}
    assert vae_w8a8.parse_gemm_tile("qkv:256/64/8/2,w2:128/64/4/4") == {
        "qkv": dict(tm=256, tn=64, nsg=8, swz=2), "w2": dict(tm=128, tn=64, nsg=4, swz=4)}
    for bad in ("64/64/4/2", "128/64/4", "fc1:128/64/4/2", "qkv:a/b/c/d"):
        with pytest.raises(ValueError):
            vae_w8a8.parse_gemm_tile(bad)
    with pytest.raises(ValueError, match="twice"):
        vae_w8a8.parse_gemm_tile("w2:128/64/4/4,qkv:256/64/8/2,w2:128/64/4/2")


# (K, N) of the released decoder's four projections (dim 2048, FFN 8192), and one decode tile's rows
REAL_SHAPES = {"qkv": (2048, 6144), "out": (2048, 2048), "w1": (2048, 16384), "w2": (8192, 2048)}
REAL_ROWS = 1685
ALL_TILES = [dict(tm=tm, tn=tn, nsg=nsg, swz=swz)
             for tm in (128, 256) for tn in (32, 64, 128) for nsg in (4, 8) for swz in (1, 2, 4)]


def _projection(k, n):
    """A FusedProjection of the given shape without a conversion (the tile choice only looks at the shape)."""
    return vae_w8a8.FusedProjection.from_arrays(mx.zeros((n, k), mx.int8), mx.zeros((n,)), mx.zeros((n,)))


def test_tile_choice(capsys):
    """``_tile``: which tile each projection runs with. Shapes only, no kernel."""
    spec = "128/64/4/2"
    w8a8.set_w8a8_tile(spec)
    preset = dict(tm=128, tn=64, nsg=4, swz=2)
    projections = {name: _projection(*shape) for name, shape in REAL_SHAPES.items()}

    def chosen():
        return {name: vae_w8a8._tile(p, name) for name, p in projections.items()}

    assert chosen() == dict.fromkeys(REAL_SHAPES, preset)  # switch off: the conversion-time tile
    # per projection: the named ones get their own tile, the others keep the conversion-time tile
    vae_w8a8.set_decode_gemm_tile("qkv:256/64/8/2,w2:128/32/8/4")
    assert chosen() == {"qkv": dict(tm=256, tn=64, nsg=8, swz=2), "out": preset, "w1": preset,
                        "w2": dict(tm=128, tn=32, nsg=8, swz=4)}
    # default: the per-shape table, not the global --w8a8-tile; as a whole and for one projection
    table = {name: w8a8.default_tile(*shape) for name, shape in REAL_SHAPES.items()}
    assert table["w2"] == dict(tm=256, tn=32, nsg=4, swz=1) and table["qkv"] == dict(tm=256, tn=64, nsg=8, swz=2)
    vae_w8a8.set_decode_gemm_tile("default")
    assert chosen() == table
    vae_w8a8.set_decode_gemm_tile("w2:default")
    assert chosen() == {"qkv": preset, "out": preset, "w1": preset, "w2": table["w2"]}
    # one tile for all
    vae_w8a8.set_decode_gemm_tile("256/128/8/1")
    assert chosen() == dict.fromkeys(REAL_SHAPES, dict(tm=256, tn=128, nsg=8, swz=1))
    assert capsys.readouterr().out == ""
    # tn 128 does not divide 192: that projection keeps its tile, and says so once per spec
    projections["out"] = _projection(192, 192)
    for _ in range(3):
        assert chosen()["out"] == preset and chosen()["qkv"]["tn"] == 128
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "out keeps 128/64/4/2" in out and "256/128/8/1" in out, out
    vae_w8a8.set_decode_gemm_tile("256/128/8/1")
    chosen()
    assert capsys.readouterr().out.count("\n") == 1
    vae_w8a8.set_decode_gemm_tile(None)
    assert chosen()["qkv"] == preset


@gpu
@pytest.mark.parametrize("name", list(REAL_SHAPES))
def test_gemm_every_tile_exact_at_real_shapes(name):
    """Every tile at the decoder's shapes, with sums far beyond 2**24, where a float32 accumulator would round.

    With unit scales, no bias and float32 output the kernel returns float32(sum), checked against an exact
    float64 product; then the production epilogue (scales, bias, residual, bf16), checked against the preset's tile.
    Row counts 1685 and its multiples 2 and 4 (batched decode tiles): full and partial row tiles, every swizzle.
    """
    k, n = REAL_SHAPES[name]
    rng = np.random.default_rng(k + n)
    signs = rng.choice(np.array([-1, 1], np.int8), k)  # aligned signs: every sum is large
    a = rng.integers(100, 128, (REAL_ROWS, k), np.int8) * signs * rng.choice(np.array([-1, 1], np.int8), (REAL_ROWS, 1))
    b = rng.integers(100, 128, (n, k), np.int8) * signs * rng.choice(np.array([-1, 1], np.int8), (n, 1))
    exact = a.astype(np.float64) @ b.astype(np.float64).T
    assert np.abs(exact).min() > 2**24 and np.abs(exact).max() < 2**31
    want = exact.astype(np.float32)
    assert (want != exact).any()  # odd sums: float32 has to round them once, so a float32 running sum would drift
    codes, want = mx.array(b), mx.array(want)
    ones, zeros = mx.ones((n,)), mx.zeros((n,))
    perm = rng.permutation(4 * REAL_ROWS)
    for mult in (1, 2, 4):
        order = mx.array(perm[perm < mult * REAL_ROWS] % REAL_ROWS)
        rows, ref = mx.array(a)[order], want[order]
        mx.eval(rows, ref)
        for tile in ALL_TILES:
            got = vae_w8a8.gemm_ep(rows, codes, mx.ones((rows.shape[0],)), ones, zeros, tile=tile,
                                   out_dtype=mx.float32)
            assert mx.array_equal(got, ref).item(), (mult, tile)
    sa = mx.array(rng.uniform(1e-4, 1e-2, REAL_ROWS).astype(np.float32))
    sb = mx.array(rng.uniform(1e-5, 1e-3, n).astype(np.float32))
    bias = mx.array(rng.standard_normal(n).astype(np.float32))
    res = mx.array(rng.standard_normal((REAL_ROWS, n)).astype(np.float32)).astype(mx.bfloat16)
    for r in (None, res):
        ref = vae_w8a8.gemm_ep(mx.array(a), codes, sa, sb, bias, r, tile=dict(tm=128, tn=64, nsg=4, swz=2))
        mx.eval(ref)
        for tile in ALL_TILES:
            got = vae_w8a8.gemm_ep(mx.array(a), codes, sa, sb, bias, r, tile=tile)
            assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(), (r is not None, tile)


@gpu
@pytest.mark.parametrize("spec", ["default", "256/64/8/4", "128/128/8/1",
                                  "qkv:256/64/8/2,out:128/64/8/2,w1:256/64/8/2,w2:128/64/4/4"])
def test_gemm_tile_same_bits(spec):
    vae = _fused_model()
    z = (mx.random.normal((1, 4, 8, 7, 7), key=mx.random.key(3)) * 0.8).astype(mx.bfloat16)
    w8a8.set_w8a8_tile("128/64/4/2")  # as the preset sets it before conversion; the projections keep this tile
    ref = _decode(vae, z, decode_overlap=2, tight_tiles=True)
    vae_w8a8.set_decode_gemm_tile(spec)
    blk = vae.decoder.transformer_blocks[0].w8a8_fused
    tiles = {name: vae_w8a8._tile(getattr(blk, name), name) for name in vae_w8a8.FusedBlock.PROJECTIONS}
    if spec != "default" and ":" not in spec:
        n = blk.qkv.codes.shape[0]
        expected = vae_w8a8.parse_gemm_tile(spec)["*"]
        assert tiles["qkv"] == (expected if n % expected["tn"] == 0 else blk.qkv.tile)
    got = _decode(vae, z, decode_overlap=2, tight_tiles=True)
    assert np.array_equal(got, ref), spec
    vae_w8a8.set_decode_gemm_tile(None)
    assert all(vae_w8a8._tile(getattr(blk, n), n) == getattr(blk, n).tile for n in vae_w8a8.FusedBlock.PROJECTIONS)


TIES = 4  # the row of _rows() whose codes are all decided by a rounding tie


def _hadamard(hb):
    h = np.ones((1, 1))
    while len(h) < hb:
        h = np.block([[h, h], [h, -h]])
    return h


def _rows(m, k, hb, dtype, seed):
    """Random rows with the awkward cases first: zero, huge, tiny, whole numbers, ties, NaN, infinities, sums that
    overflow, and rows below the scale floor."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k)).astype(np.float32) * 3.0
    x[0] = 0.0
    x[1] *= 1e4
    x[2] *= 1e-4
    x[3] = np.round(x[3])
    # ties: the first block rotates to 127 everywhere, so the scale is 1; the others to +-63 +-32 .. +-1 +-0.5, always
    # halfway between two codes. Exact when sqrt(hb) is a power of two (hb 64, 256), within an ulp or so otherwise.
    unit = {32: 4, 64: 8, 128: 16, 256: 16}[hb]
    blocks = np.zeros((k // hb, hb), np.float32)
    blocks[0, 0] = 127 * unit
    powers = [1 << b for b in range(8) if 1 << b < hb]
    blocks[1:, (powers + [3, 5, 6])[:8]] = np.array([63, 32, 16, 8, 4, 2, 1, 0.5], np.float32) * unit
    x[TIES] = blocks.reshape(k)
    i, j = rng.integers(0, k - 1, 2)
    x[5, i] = np.nan
    x[6] = np.nan
    x[7, i] = np.inf
    x[8, j] = -np.inf
    x[9, i], x[9, i + 1] = np.inf, -np.inf
    x[10] = np.where(x[10] < 0, -2e38, 2e38)
    x[11] *= 1e-12
    x[12] *= 1e-39  # denormal in bf16 and float32
    return mx.array(x).astype(dtype)


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("k,hb,nsgq", [(2048, 256, 8), (8192, 256, 8), (3072, 256, 8), (768, 64, 8), (512, 32, 4),
                                       (2048, 128, 4)])
def test_one_pass_quantizers_same_bits(dtype, k, hb, nsgq):
    """Every mode against its two-pass kernel, including block counts that do not fill the simdgroups evenly."""
    x = _rows(37, k, hb, dtype, k + hb)
    gate, up = _rows(37, k, hb, dtype, k + hb + 1), _rows(37, k, hb, dtype, k + hb + 2)
    gate[TIES], up[TIES] = 64.0, up[TIES] / 64.0  # SiLU(64) is exactly 64, so the product is the tie row again
    fused = mx.concatenate([gate, up], axis=1)
    pairs = {
        "norm": (vae_w8a8.qrot_once(x, hb, mode="norm", eps=1e-6, nsgq=nsgq),
                 vae_w8a8.qrot_norm(x, hb, 1e-6, nsgq=nsgq)),
        "plain": (vae_w8a8.qrot_once(x, hb, mode="plain", nsgq=nsgq),
                  w8a8.quant_rows_int8_hadamard(x, hb, nsgq=nsgq)),
        "swiglu": (vae_w8a8.qrot_once(fused, hb, mode="swiglu", nsgq=nsgq),
                   w8a8.quant_swiglu_rows_int8_hadamard(fused, hb, nsgq=nsgq)),
    }
    for mode, ((q1, s1), (q0, s0)) in pairs.items():
        mx.eval(q1, s1, q0, s0)
        assert np.array_equal(np.array(q1), np.array(q0)), mode
        assert np.array_equal(np.array(s1).view(np.uint32), np.array(s0).view(np.uint32)), mode
        if hb in (64, 256):  # the row really lands on the ties, and they round half to even
            rotated = np.array(x[TIES].astype(mx.float32), np.float64).reshape(-1, hb) @ _hadamard(hb) / np.sqrt(hb)
            assert (rotated[0] == 127).all() and (np.abs(rotated[1:]) % 1 == 0.5).all()
            assert np.array_equal(np.array(q1[TIES]), np.rint(rotated).reshape(k)), mode
    with pytest.raises(ValueError):
        vae_w8a8.qrot_once(x[:, :100], 32, mode="plain")


@gpu
@pytest.mark.parametrize("dim_head,rdim,batch,cos_batch", [(64, 64, 1, 1), (96, 48, 2, 1), (64, 32, 2, 2)])
def test_one_pass_qk_rope_same_bits(dim_head, rdim, batch, cos_batch):
    """Raw bf16 bits. One head has rows of denormals, NaNs with payloads, and infinities and zeros of both signs: V is
    only copied, so its values keep their bits (a NaN may change its payload, the same way in both kernels). A GPU may
    also flush denormals to a zero of the same sign, all of them and in both kernels: the M5 Ultra does, the M6 does not."""
    heads, tokens = 3, 29
    rng = np.random.default_rng(dim_head + rdim + batch)
    qkv = mx.array(rng.standard_normal((batch * tokens, heads * 3 * dim_head)).astype(np.float32) * 4).astype(
        mx.bfloat16)
    raw = np.array(qkv.view(mx.uint16)).reshape(batch * tokens, heads, 3, dim_head)
    sign = rng.integers(0, 2, raw[:, 1].shape, np.uint16) << 15
    raw[0::5, 1] = (rng.integers(0x0001, 0x0080, raw[:, 1].shape, np.uint16) | sign)[0::5]  # denormal
    raw[1::5, 1] = (rng.integers(0x7F81, 0x7FC0, raw[:, 1].shape, np.uint16) | sign)[1::5]  # signalling NaN
    raw[2::5, 1] = (rng.integers(0x7FC0, 0x8000, raw[:, 1].shape, np.uint16) | sign)[2::5]  # quiet NaN
    raw[3::5, 1] = (rng.choice(np.array([0x7F80, 0], np.uint16), raw[:, 1].shape) | sign)[3::5]  # +-inf, +-0
    v_in = raw[:, :, 2].reshape(batch, tokens, heads, dim_head).transpose(0, 2, 1, 3)
    qkv = mx.array(raw.reshape(batch * tokens, -1)).view(mx.bfloat16)
    ang = rng.uniform(-3.2, 3.2, (cos_batch, tokens, rdim)).astype(np.float32)
    cos, sin = mx.array(np.cos(ang)), mx.array(np.sin(ang))
    ref = vae_w8a8.qk_norm_rope(qkv, cos, sin, heads, dim_head, 1e-6, batch, tokens)
    mx.eval(ref)
    vae_w8a8.set_one_pass_kernels(True)
    got = vae_w8a8.qk_norm_rope(qkv, cos, sin, heads, dim_head, 1e-6, batch, tokens)
    mx.eval(got)
    got, ref = ([np.array(a.view(mx.uint16)) for a in out] for out in (got, ref))
    for name, a, b in zip("qkv", got, ref):
        assert np.array_equal(a, b), name
    is_nan = (v_in & 0x7FFF) > 0x7F80
    denormal = ((v_in & 0x7F80) == 0) & ((v_in & 0x7FFF) != 0)
    flushed = np.where(denormal, v_in & 0x8000, v_in)
    assert is_nan.any() and denormal.any()
    assert any(np.array_equal(got[2][~is_nan], want[~is_nan]) for want in (v_in, flushed))
    assert ((got[2][is_nan] & 0x7FFF) > 0x7F80).all()


def test_qk_rope_kernel_choice(monkeypatch):
    """The 16-byte kernel is requested for bf16 with the switch on, and for nothing else. No kernel runs."""
    requested = []

    def fake_kernel(name, inputs, outputs, source, header=""):
        requested.append((name, "uint4" in source))
        return lambda **kw: [mx.zeros(s, d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(vae_w8a8, "_kernel", fake_kernel)
    v1, v2 = ("vae_qk_norm_rope", False), ("vae_qk_norm_rope_v2", True)
    for switch, dtype, dim_head, want in [(True, mx.bfloat16, 64, v2), (True, mx.float32, 64, v1),
                                          (True, mx.bfloat16, 12, v1), (False, mx.bfloat16, 64, v1),
                                          (False, mx.float32, 64, v1)]:
        vae_w8a8.set_one_pass_kernels(switch)
        requested.clear()
        rope = mx.zeros((1, 5, 12))
        vae_w8a8.qk_norm_rope(mx.zeros((5, 2 * 3 * dim_head), dtype), rope, rope, 2, dim_head, 1e-6, 1, 5)
        assert requested == [want], (switch, dtype, dim_head)


@gpu
@pytest.mark.parametrize("batch_tiles", [1, 3])
def test_one_pass_kernels_same_bits(batch_tiles, monkeypatch):
    vae = _fused_model()
    vae.set_decode_batch_tiles(batch_tiles)
    z = (mx.random.normal((1, 4, 8, 7, 7), key=mx.random.key(7)) * 0.8).astype(mx.bfloat16)
    ref = _decode(vae, z, decode_overlap=2, tight_tiles=True)
    requested = set()
    real = vae_w8a8._kernel

    def spy(name, *args, **kwargs):
        requested.add(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(vae_w8a8, "_kernel", spy)
    one_pass = {"vae_qk_norm_rope_v2", *(f"vae_w8a8_qrot_once_{mode}" for mode in ("norm", "plain", "swiglu"))}
    vae_w8a8.set_one_pass_kernels(True)
    assert np.array_equal(_decode(vae, z, decode_overlap=2, tight_tiles=True), ref)
    assert one_pass <= requested and not requested & {"vae_qk_norm_rope", "vae_w8a8_qrot_norm"}
    vae_w8a8.set_one_pass_kernels(False)
    requested.clear()
    assert np.array_equal(_decode(vae, z, decode_overlap=2, tight_tiles=True), ref)
    assert {"vae_qk_norm_rope", "vae_w8a8_qrot_norm"} <= requested and not requested & one_pass


def _numpy_post(decoded: mx.array) -> np.ndarray:
    """``MiniMaxH3Pipeline._decode_video``'s post-processing, verbatim."""
    frames = np.array(decoded.astype(mx.float32))
    pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    frames = frames * pixel_std + pixel_mean
    frames = np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0)
    return (frames * 255.0 + 0.5).astype(np.uint8)


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_gpu_post_same_bytes(dtype):
    mx.random.seed(7)
    decoded = (mx.random.normal((1, 3, 9, 40, 56)) * 1.5).astype(dtype)
    # every pixel value a channel can land on, its rounding boundaries, and values clipped on both sides
    mean = np.array(PIXEL_MEAN, np.float32).reshape(3, 1)
    std = np.array(PIXEL_STD, np.float32).reshape(3, 1)
    targets = np.concatenate([np.arange(256) / 255.0, (np.arange(256) + 0.5) / 255.0, [-1.0, -1e-7, 1 + 1e-7, 2.0]])
    edge = ((targets[None, :].astype(np.float32) - mean) / std).astype(np.float32)  # (3, 516)
    edge = mx.array(edge).astype(dtype).reshape(1, 3, 1, 1, -1)
    # values a broken decode could produce: numpy maps NaN to 0 and clips the infinities
    special = np.array([np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 3e38, -3e38, 1e-40, -1e-40], np.float32)
    special = mx.array(np.broadcast_to(special, (1, 3, 1, 2, special.size))).astype(dtype)
    for arr in (decoded, edge, special):
        mx.eval(arr)
        with np.errstate(invalid="ignore"):
            want = _numpy_post(arr)
        assert np.array_equal(np.array(frames_to_uint8(arr, PIXEL_MEAN, PIXEL_STD)), want)
    assert want[0, 0].tolist()[:4] == [[0] * 3, [0] * 3, [255] * 3, [0] * 3]
    # a few frames at a time (9 frames in steps of 4: a short last step), and channels-last chunks as streamed
    assert np.array_equal(frames_to_uint8_host(decoded, PIXEL_MEAN, PIXEL_STD, frames_per_step=4), _numpy_post(decoded))
    cl = np.array(frames_to_uint8(decoded.transpose(0, 2, 3, 4, 1), PIXEL_MEAN, PIXEL_STD, channels_last=True))
    assert np.array_equal(cl, _numpy_post(decoded))


def test_pipeline_gpu_post(monkeypatch):
    """Both pipeline routes really convert with ``frames_to_uint8`` when the switch is on, never when it is off, and
    return the same frames; the streamed route hands the sink uint8 chunks instead of float32 ones."""
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

    converted = []
    real = video_vae.frames_to_uint8

    def spy(decoded, *args, **kwargs):
        converted.append(decoded.shape)
        return real(decoded, *args, **kwargs)

    monkeypatch.setattr(video_vae, "frames_to_uint8", spy)

    class StubVAE:
        config = None

        def set_fast_qk_norm(self, enabled):
            pass

        def decode(self, latents):
            b, _, f, h, w = latents.shape
            return (mx.random.normal((b, 3, f * 2, h * 2, w * 2), key=mx.random.key(11)) * 1.4).astype(mx.bfloat16)

        def decode_chunks(self, latents):
            whole = self.decode(latents).transpose(0, 2, 3, 4, 1)
            yield whole[:, :3]
            yield whole[:, 3:]

    class Sink:
        def __init__(self):
            self.chunks = []

        def push(self, chunk):
            self.chunks.append(chunk)

        def wait_video(self):
            return np.concatenate([c if c.dtype == np.uint8 else _numpy_post(mx.array(c).transpose(0, 4, 1, 2, 3))
                                   for c in self.chunks])

    cfg = config()
    cfg.latents_mean = (0.0,) * cfg.latent_channels
    cfg.latents_std = (1.0,) * cfg.latent_channels
    pipe = MiniMaxH3Pipeline(None, None, None, None)
    pipe._video_config = cfg
    pipe._dit_config = SimpleNamespace(patch_size=(1, 1, 1))
    pipe.video_vae = StubVAE()
    rows = mx.random.normal((1, 2 * 4 * 4, cfg.latent_channels))
    assert not gpu_post_enabled()
    numpy_frames = pipe._decode_video(rows, 2, 4, 4)
    off_sink, on_sink = Sink(), Sink()
    streamed = pipe._decode_video_streamed(rows, 2, 4, 4, off_sink)
    assert not converted and [c.dtype for c in off_sink.chunks] == [np.float32] * 2
    set_gpu_post(True)
    gpu_frames = pipe._decode_video(rows, 2, 4, 4)
    assert converted == [(1, 3, 4, 8, 8)]
    assert gpu_frames.dtype == np.uint8 and gpu_frames.shape == numpy_frames.shape == (4, 8, 8, 3)
    assert np.array_equal(gpu_frames, numpy_frames)
    converted.clear()
    gpu_streamed = pipe._decode_video_streamed(rows, 2, 4, 4, on_sink)
    assert converted == [(1, 3, 8, 8, 3), (1, 1, 8, 8, 3)]
    assert [(c.dtype, c.shape) for c in on_sink.chunks] == [(np.uint8, (3, 8, 8, 3)), (np.uint8, (1, 8, 8, 3))]
    assert np.array_equal(streamed, numpy_frames) and np.array_equal(gpu_streamed, numpy_frames)


@gpu
def test_stream_route_gpu_post_same_frames_and_mp4(tmp_path):
    """One-shot and streamed decode, each with and without --video-vae-gpu-post: same frames, same MP4 bytes."""
    import hashlib

    from minimax_h3_mlx.media import resolve_ffmpeg, save_mp4
    from minimax_h3_mlx.stream_mux import StreamMux
    from test_stream_mux import _pipeline_with_tiny_vae

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        pytest.skip("needs ffmpeg")
    pipe = _pipeline_with_tiny_vae()
    latents, lh, lw = 11, 7, 9
    rows = mx.random.normal((1, latents * lh * lw, 4), key=mx.random.key(7))
    reference = pipe._decode_video(rows, latents, lh, lw)
    frames = reference.shape[0]
    rate = 32000
    audio = (np.random.default_rng(2).standard_normal((2, round(frames / 24 * rate) + 100)) * 0.1).astype(np.float32)
    one_shot = tmp_path / "ref.mp4"
    save_mp4(one_shot, reference, 24, audio, rate, ffmpeg=ffmpeg)
    sha = hashlib.sha256(one_shot.read_bytes()).hexdigest()
    for gpu_post in (False, True):
        set_gpu_post(gpu_post)
        assert np.array_equal(pipe._decode_video(rows, latents, lh, lw), reference), gpu_post
        out = tmp_path / f"stream-{gpu_post}.mp4"
        mux = StreamMux(out, ffmpeg, fps=24)
        mux.begin(audio, rate, frames, lh * 2, lw * 2, PIXEL_MEAN, PIXEL_STD)
        video = pipe._decode_video_streamed(rows, latents, lh, lw, mux)
        mux.finish()
        assert np.array_equal(video, reference), gpu_post
        assert hashlib.sha256(out.read_bytes()).hexdigest() == sha, gpu_post


def test_cli_parses_the_switches():
    from minimax_h3_mlx import generate_cli

    ENV = {generate_cli.CHECKPOINT_ENV_VAR: "models/MiniMax-H3/FL2VA"}
    args = generate_cli.parse_args(["x", "--video-vae-w8a8", "fused", "--video-vae-gemm-tile", "w2:128/64/4/4",
                                    "--video-vae-gpu-post"], env=ENV)
    assert args.video_vae_gemm_tile == "w2:128/64/4/4"
    assert args.video_vae_gpu_post
    defaults = generate_cli.parse_args(["x"], env=ENV)
    assert defaults.video_vae_gemm_tile is None
    assert not defaults.video_vae_gpu_post
    with pytest.raises(SystemExit):
        generate_cli.parse_args(["x", "--video-vae-gemm-tile", "128/64/4/2"], env=ENV)  # needs --video-vae-w8a8 fused
    sp = generate_cli.parse_args(["x", "--video-vae-w8a8", "fused", "--video-vae-one-pass-kernels"], env=ENV)
    assert sp.video_vae_one_pass_kernels and not defaults.video_vae_one_pass_kernels
    with pytest.raises(SystemExit):
        generate_cli.parse_args(["x", "--video-vae-one-pass-kernels"], env=ENV)  # needs --video-vae-w8a8 fused
    with pytest.raises(SystemExit):
        generate_cli.parse_args(["x", "--video-vae-w8a8", "fused", "--video-vae-gemm-tile", "64/64/4/2"], env=ENV)
    with pytest.raises(SystemExit):
        generate_cli.parse_args(["x", "--video-vae-w8a8", "fused", "--video-vae-gemm-tile",
                                 "w2:128/64/4/4,w2:128/64/4/2"], env=ENV)


class _Loading(Exception):
    """Raised in place of loading a model."""


def _switches():
    return dict(block_eval=video_vae._DECODER_BLOCK_EVAL, gpu_post=gpu_post_enabled(),
                gemm_tile=vae_w8a8._DECODE_TILE, one_pass=vae_w8a8.one_pass_kernels_enabled())


def test_main_sets_the_switches_on_every_run(monkeypatch, tmp_path):
    """``main()`` several times in one process: each run gets its own switches, on or off, none from the run before.
    The runs differ in every switch, so a setter that got another switch's value would show."""
    from minimax_h3_mlx import generate_cli
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

    def from_pretrained(*args, **kwargs):
        raise _Loading

    monkeypatch.setattr(MiniMaxH3Pipeline, "from_pretrained", from_pretrained)
    common = ["x", "--checkpoint", str(tmp_path), "--resolution", "32x32", "-o", str(tmp_path / "x.mp4"),
              "--video-vae-w8a8", "fused"]
    a = (["--video-vae-gpu-post", "--video-vae-gemm-tile", "w2:128/64/4/4"],
         dict(block_eval=True, gpu_post=True, gemm_tile={"w2": dict(tm=128, tn=64, nsg=4, swz=4)}, one_pass=False))
    b = (["--video-vae-no-block-eval", "--video-vae-one-pass-kernels"],
         dict(block_eval=False, gpu_post=False, gemm_tile=None, one_pass=True))
    for flags, want in (a, b, a):
        with pytest.raises(_Loading):
            generate_cli.main([*common, *flags])
        assert _switches() == want, flags


def test_image_cli_turns_the_fused_block_switches_off(monkeypatch, tmp_path):
    """The image decoder runs the same fused blocks and has no such options: a video run's switches must not stay."""
    from minimax_h3_mlx import image_cli
    from minimax_h3_mlx.image_pipeline import PImagePipeline

    def from_pretrained(*args, **kwargs):
        raise _Loading

    monkeypatch.setattr(PImagePipeline, "from_pretrained", from_pretrained)
    lora = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(lora), {"x": mx.zeros((1,))}, metadata={"source": "p-image"})
    vae_w8a8.set_one_pass_kernels(True)
    vae_w8a8.set_decode_gemm_tile("w2:128/64/4/4")
    with pytest.raises(_Loading):
        image_cli.main(["--prompt", "x", "--out", str(tmp_path / "x.png"), "--p-image", str(tmp_path), "--checkpoint",
                        str(tmp_path), "--transformer", str(tmp_path), "--lora", str(lora)])
    assert not vae_w8a8.one_pass_kernels_enabled() and vae_w8a8._DECODE_TILE is None


def test_a_no_video_vae_prefix_never_picks_a_switch():
    """Several switches start with ``--no-video-vae-``: a prefix they share is an error, the start of one name still
    works."""
    from minimax_h3_mlx import generate_cli

    ENV = {generate_cli.CHECKPOINT_ENV_VAR: "models/MiniMax-H3/FL2VA"}
    for token in ("--no-v", "--no-video", "--no-video-", "--no-video-vae"):
        with pytest.raises(SystemExit):
            generate_cli.parse_args(["x", token], env=ENV)
    args = generate_cli.parse_args(["x", "--video-vae-no-block-eval", "--video-vae-gpu-post", "--no-video-vae-no"], env=ENV)
    assert args.video_vae_no_block_eval is False and args.video_vae_gpu_post is True


def test_gemm_tile_off_is_the_default():
    from minimax_h3_mlx import generate_cli

    ENV = {generate_cli.CHECKPOINT_ENV_VAR: "models/MiniMax-H3/FL2VA"}
    assert generate_cli.parse_args(["x", "--video-vae-gemm-tile", "off"], env=ENV).video_vae_gemm_tile is None
