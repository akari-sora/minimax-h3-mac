"""A ComfyUI-layout LoRA converts to the native streaming layout with the same weight update.

    ./.venv/bin/python tests/test_comfy_lora_convert.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.license_gate import LICENSE_SHA256, RECORD_ENV_VAR  # noqa: E402
from minimax_h3_mlx.native_turbo_lora import NativeTurboLoRAProvider  # noqa: E402

HEADS, HEAD_DIM, HIDDEN, FFN = 2, 4, 8, 16
INNER = HEADS * HEAD_DIM


def main() -> None:
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="comfy-lora-"))
    config = {"hidden_size": HIDDEN, "num_attention_heads": HEADS, "attention_head_dim": HEAD_DIM,
              "ffn_hidden_size": FFN, "num_layers": 1, "token_refiner_num_layers": 1}
    (tmp / "config.json").write_text(json.dumps(config))
    shapes = {"attn.qkv_proj": (3 * INNER, HIDDEN, 6, 3.0), "attn.out_proj": (HIDDEN, INNER, 2, 1.0),
              "mlp.fc1": (2 * FFN, HIDDEN, 2, 1.0), "mlp.fc2": (HIDDEN, FFN, 2, 1.0)}
    source, deltas = {}, {}
    for prefix in ("diffusion_model.blocks.0", "diffusion_model.token_refiner.blocks.0"):
        for target, (out_f, in_f, rank, alpha) in shapes.items():
            a = rng.standard_normal((rank, in_f)).astype(np.float32)
            b = rng.standard_normal((out_f, rank)).astype(np.float32)
            a16, b16 = mx.array(a).astype(mx.bfloat16), mx.array(b).astype(mx.bfloat16)
            source[f"{prefix}.{target}.lora_A.weight"] = a16
            source[f"{prefix}.{target}.lora_B.weight"] = b16
            source[f"{prefix}.{target}.alpha"] = mx.array(alpha, dtype=mx.float32)
            deltas[(prefix, target)] = (alpha / rank) * (np.array(b16.astype(mx.float32)) @ np.array(a16.astype(mx.float32)))
    mx.save_safetensors(str(tmp / "comfy.safetensors"), source)
    out = tmp / "native"
    record = tmp / "license-accepted.json"  # the converter checks the licence record first (no prompt, no network)
    record.write_text(json.dumps({"sha256": LICENSE_SHA256, "via": "test", "accepted_at": "now"}))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "convert_comfy_lora_to_mlx.py"), "--source",
                    str(tmp / "comfy.safetensors"), "--config", str(tmp / "config.json"), "--output-dir", str(out),
                    "--source-repo", "test/repo"], check=True, env=dict(os.environ, **{RECORD_ENV_VAR: str(record)}))
    provider = NativeTurboLoRAProvider(out, num_blocks=1, num_refiner_blocks=1)
    for prefix, weights in (("diffusion_model.blocks.0", provider.load_block(0)),
                            ("diffusion_model.token_refiner.blocks.0", provider.load_refiners()[0])):
        for target in shapes:
            a, b = weights.tensors[target]
            got = np.array(b.astype(mx.float32)) @ np.array(a.astype(mx.float32))
            want = deltas[(prefix, target)]
            if target == "attn.qkv_proj":  # ComfyUI [q_all; k_all; v_all] -> raw per-head (heads, 3, head_dim)
                want = want.reshape(3, HEADS, HEAD_DIM, HIDDEN).transpose(1, 0, 2, 3).reshape(3 * INNER, HIDDEN)
            assert np.allclose(got, want, rtol=0, atol=1e-5), (prefix, target, np.abs(got - want).max())
    assert not provider.load_final().tensors and not provider.load_block(0).has("adaln_proj.linear")
    print("ComfyUI LoRA -> native: same update for qkv (reordered per head), out, fc1, fc2; no AdaLN/final targets")


if __name__ == "__main__":
    main()
