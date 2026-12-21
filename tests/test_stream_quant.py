"""scripts/build_stream_quant.py: a shard-by-shard quantization loads in the streaming DiT exactly like the
whole-model one (``quantize_dit``), and a quantized source is re-quantized.

    PYTHONPATH=<pytest> ./.venv/bin/python -m pytest -q tests/test_stream_quant.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

from minimax_h3_mlx.adaln import ModulationCache  # noqa: E402
from minimax_h3_mlx.dit import MiniMaxH3DiT  # noqa: E402
from minimax_h3_mlx.quantize import QuantConfig, quantize_dit  # noqa: E402
from minimax_h3_mlx.streaming import load_streaming_dit  # noqa: E402
from test_streaming_block import config, inputs, write_checkpoint  # noqa: E402

spec = importlib.util.spec_from_file_location("build_stream_quant", ROOT / "scripts" / "build_stream_quant.py")
bsq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bsq)


def bf16_model(seed):
    mx.random.seed(seed)
    model = MiniMaxH3DiT(config())
    model.update(tree_map(lambda x: x.astype(mx.bfloat16), model.parameters()))
    mx.eval(model.parameters())
    return model


def split_checkpoint(root: Path, model, cfg, quantized: bool) -> None:
    """write_checkpoint, then split into two shards (static params / blocks) like a sharded release."""
    write_checkpoint(root, model, cfg, quantized=quantized)
    state = mx.load(str(root / "model.safetensors"))
    (root / "model.safetensors").unlink()
    parts = {"model-00001-of-00002.safetensors": {k: v for k, v in state.items() if not k.startswith("blocks.")},
             "model-00002-of-00002.safetensors": {k: v for k, v in state.items() if k.startswith("blocks.")}}
    for name, part in parts.items():
        mx.save_safetensors(str(root / name), part)
    (root / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k: name for name, part in parts.items() for k in part}}))


def streamed_forward(root: Path, args):
    model, provider = load_streaming_dit(root)
    cache = ModulationCache.build_streaming(model, provider, args[3], dtype=mx.float32)
    v, a = model(*args, modulation_cache=cache, block_provider=provider)
    mx.eval(v, a)
    return v, a, provider


def written(root: Path) -> dict:
    out = {}
    for shard in sorted(set(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"].values())):
        out.update(mx.load(str(root / shard)))
    return out


def test_bf16_source_matches_whole_model_quantization(tmp_path):
    cfg = config()
    (tmp_path / "src").mkdir()
    split_checkpoint(tmp_path / "src", bf16_model(0), cfg, quantized=False)
    assert bsq.main(["--src", str(tmp_path / "src"), "--out", str(tmp_path / "q4"), "--bits", "4"]) == 0
    qc = json.loads((tmp_path / "q4" / "quant_config.json").read_text())
    assert qc["bits"] == 4 and qc["adaln_bits"] == 8 and qc["quantize_adaln"]
    eager = bf16_model(0)
    quantize_dit(eager, QuantConfig(bits=4, group_size=64, quantize_adaln=True, adaln_bits=8))
    want = dict(tree_flatten(eager.parameters()))
    got = written(tmp_path / "q4")
    assert set(got) == set(want)
    for key in want:  # tensor for tensor what quantize_dit makes of the whole model
        assert got[key].dtype == want[key].dtype and mx.array_equal(got[key], want[key]).item(), key
    v, a, provider = streamed_forward(tmp_path / "q4", inputs(cfg))  # and the streaming loader takes it
    assert provider.quantization.bits == 4 and v.shape[-1] == cfg.video_patch_dim


def test_quantized_source_is_requantized_and_stays_close(tmp_path):
    cfg = config()
    src = bf16_model(1)
    quantize_dit(src, QuantConfig(bits=8, group_size=64, quantize_adaln=True, adaln_bits=8))
    (tmp_path / "src8").mkdir()
    split_checkpoint(tmp_path / "src8", src, cfg, quantized=True)
    raw = json.loads((tmp_path / "src8" / "quant_config.json").read_text())
    raw["bits"] = 8
    (tmp_path / "src8" / "quant_config.json").write_text(json.dumps(raw))
    # 8 -> 8 at the same group keeps the source's codes untouched
    assert bsq.main(["--src", str(tmp_path / "src8"), "--out", str(tmp_path / "q8"), "--bits", "8"]) == 0
    a, b = written(tmp_path / "src8"), written(tmp_path / "q8")
    assert set(a) == set(b) and all(mx.array_equal(a[k], b[k]).item() for k in a)
    # 8 -> 4: dequantized, re-quantized, loads and stays close to the source
    assert bsq.main(["--src", str(tmp_path / "src8"), "--out", str(tmp_path / "q4"), "--bits", "4"]) == 0
    args = inputs(cfg)
    ref_v, ref_a, _ = streamed_forward(tmp_path / "src8", args)
    got_v, got_a, _ = streamed_forward(tmp_path / "q4", args)
    rel = float(mx.linalg.norm((got_a - ref_a).astype(mx.float32)).item()
                / mx.linalg.norm(ref_a.astype(mx.float32)).item())
    assert 0.0 < rel < 0.5, rel
