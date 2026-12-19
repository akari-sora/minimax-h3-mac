"""A Turbo LoRA exported without PEFT's ``default`` slot name loads like the PEFT form."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.turbo_lora import TARGETS, TurboLoRAProvider


def _config() -> DiTConfig:
    return DiTConfig(
        hidden_size=32,
        num_layers=2,
        token_refiner_num_layers=1,
        num_attention_heads=4,
        attention_head_dim=8,
        ffn_hidden_size=48,
    )


def _write(path: Path, cfg: DiTConfig, *, peft: bool, rank: int = 4) -> None:
    shapes = {
        "attn.to_q": (cfg.inner_dim, cfg.hidden_size),
        "attn.to_k": (cfg.inner_dim, cfg.hidden_size),
        "attn.to_v": (cfg.inner_dim, cfg.hidden_size),
        "attn.to_out.0": (cfg.hidden_size, cfg.inner_dim),
        "ff.net.0.proj": (2 * cfg.ffn_hidden_size, cfg.hidden_size),
        "ff.net.2": (cfg.hidden_size, cfg.ffn_hidden_size),
    }
    slot = ".default" if peft else ""
    root = "base_model.model" if peft else "transformer"
    mx.random.seed(3)
    state = {}
    for family, count in (("transformer_blocks", cfg.num_layers), ("token_refiner.refiner_blocks", cfg.token_refiner_num_layers)):
        for index in range(count):
            for target in TARGETS:
                out_dims, in_dims = shapes[target]
                prefix = f"{root}.{family}.{index}.{target}"
                state[f"{prefix}.lora_A{slot}.weight"] = mx.random.normal((rank, in_dims)).astype(mx.bfloat16)
                state[f"{prefix}.lora_B{slot}.weight"] = mx.random.normal((out_dims, rank)).astype(mx.bfloat16)
    mx.save_safetensors(str(path), state, metadata={"lora_alpha": str(rank)})


def test_plain_keys_load_like_peft_keys():
    cfg = _config()
    with tempfile.TemporaryDirectory() as tmp:
        loaded = {}
        for peft in (True, False):
            path = Path(tmp) / f"lora_{peft}.safetensors"
            _write(path, cfg, peft=peft)
            provider = TurboLoRAProvider(
                path,
                num_blocks=cfg.num_layers,
                num_refiner_blocks=cfg.token_refiner_num_layers,
                hidden_size=cfg.hidden_size,
                inner_dim=cfg.inner_dim,
                ffn_hidden_size=cfg.ffn_hidden_size,
            )
            assert provider.rank == 4 and provider.multiplier == 1.0
            loaded[peft] = provider.load_block(1)
        for target in TARGETS:
            for a, b in zip(loaded[True].tensors[target], loaded[False].tensors[target]):
                assert mx.array_equal(a, b).item()


if __name__ == "__main__":
    test_plain_keys_load_like_peft_keys()
    print("ok")
