#!/usr/bin/env python3
"""Convert the P-Image-OSS LoRA (ComfyUI layout) to the PEFT layout the engine's Turbo LoRA path reads,
optionally merged with more LoRAs of the same layout (for example the pDMD few-step LoRA).

    python scripts/convert_p_image_lora.py --source p-image-oss_lora_bf16.safetensors \
        --config <FL2VA DiT>/config.json --output p-image-oss-lora-peft.safetensors \
        [--merge pdmd/2nfe/lora_model_0.safetensors ...]

The ComfyUI file targets ``blocks.N`` / ``token_refiner.blocks.N`` ``attn.qkv_proj``, ``attn.out_proj``,
``mlp.fc1`` and ``mlp.fc2`` with ``alpha`` per projection. Its fused-QKV adapter (rank 3r) is block
diagonal: ``lora_B``'s q / k / v row thirds each read only their own third of the rank. That is
checked and the adapter split into exact ``attn.to_q`` / ``to_k`` / ``to_v`` adapters of rank r, which
lets the engine run its fused q/k/v LoRA kernel and does a third of the ``lora_B`` work. ``mlp.fc1``
(``[gate; value]`` rows) becomes ``ff.net.0.proj`` in diffusers' ``[value; gate]`` order, ``out_proj``
becomes ``attn.to_out.0`` and ``fc2`` ``ff.net.2``. ``alpha / rank`` is folded into ``lora_B``
(refused unless it is a power of two, so the fold is exact).

``--merge`` appends other PEFT adapters along the rank axis (``[A1; A2]``, ``[B1 B2]``), so one file
applies ``B1 A1 + B2 A2``; each adapter's own ``alpha / rank`` is folded into its ``lora_B`` first.
The output records ``lora_alpha = lora_rank`` (runtime multiplier 1) and a manifest beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimax_h3_mlx import license_gate  # noqa: E402  (standard library only)

COMFY_RE = re.compile(r"^(?:diffusion_model\.)?(blocks|token_refiner\.blocks)\.(\d+)\."
                      r"(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)\.(lora_A\.weight|lora_B\.weight|alpha)$")
PEFT_RE = re.compile(r"^(?:.*\.)?(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\."
                     r"(attn\.(?:to_q|to_k|to_v|to_out\.0)|ff\.net\.(?:0\.proj|2))\.lora_([AB])(?:\.default)?\.weight$")
TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
FAMILY = {"blocks": "transformer_blocks", "token_refiner.blocks": "token_refiner.refiner_blocks"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def power_of_two(scale: float, what) -> None:
    e = math.log2(scale)
    if e != round(e):
        raise ValueError(f"scale {scale} of {what} is not a power of two; folding it into bf16 is not exact")


def from_comfy(path: Path, heads: int, head_dim: int, ffn: int) -> dict[tuple[str, int, str], tuple[mx.array, mx.array]]:
    """ComfyUI P-Image LoRA -> {(family, index, target): (A, B)} in PEFT layout, scale folded, exact."""
    arrays = mx.load(str(path))
    groups: dict[tuple[str, int, str], dict[str, mx.array]] = {}
    for key, value in arrays.items():
        m = COMFY_RE.fullmatch(key)
        if not m:
            raise ValueError(f"unsupported tensor in {path.name}: {key}")
        fam, idx, target, part = m.groups()
        groups.setdefault((FAMILY[fam], int(idx), target), {})[part] = value
    inner = heads * head_dim
    out: dict[tuple[str, int, str], tuple[mx.array, mx.array]] = {}
    for (fam, idx, target), parts in sorted(groups.items()):
        a, b = parts["lora_A.weight"], parts["lora_B.weight"]
        rank = int(a.shape[0])
        alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
        scale = alpha / rank
        power_of_two(scale, (fam, idx, target))
        b32 = np.array(b.astype(mx.float32)) * scale
        a_np = np.array(a.astype(mx.float32))
        if target == "attn.qkv_proj":
            if rank % 3 or b32.shape[0] != 3 * inner:
                raise ValueError(f"{(fam, idx, target)}: rank {rank} / rows {b32.shape[0]} are not three q/k/v parts")
            r = rank // 3
            for j in range(3):
                for k in range(3):
                    if j != k and np.any(b32[j * inner:(j + 1) * inner, k * r:(k + 1) * r]):
                        raise ValueError(f"{(fam, idx, target)}: lora_B is not block diagonal over q/k/v; "
                                         "it cannot be split exactly")
            for j, name in enumerate(("attn.to_q", "attn.to_k", "attn.to_v")):
                out[(fam, idx, name)] = (a_np[j * r:(j + 1) * r], b32[j * inner:(j + 1) * inner, j * r:(j + 1) * r])
        elif target == "mlp.fc1":
            if b32.shape[0] != 2 * ffn:
                raise ValueError(f"{(fam, idx, target)}: fc1 rows {b32.shape[0]} != 2 x {ffn}")
            gate, value = b32[:ffn], b32[ffn:]
            out[(fam, idx, "ff.net.0.proj")] = (a_np, np.concatenate([value, gate], axis=0))
        else:
            out[(fam, idx, {"attn.out_proj": "attn.to_out.0", "mlp.fc2": "ff.net.2"}[target])] = (a_np, b32)
    return out


def from_peft(path: Path, alpha: float | None) -> dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]]:
    arrays, meta = mx.load(str(path), return_metadata=True)
    pairs: dict[tuple[str, int, str], dict[str, mx.array]] = {}
    for key, value in arrays.items():
        m = PEFT_RE.fullmatch(key)
        if not m:
            raise ValueError(f"unsupported tensor in {path.name}: {key}")
        fam, idx, target, side = m.groups()
        pairs.setdefault((fam, int(idx), target), {})[side] = value
    out = {}
    for ident, parts in sorted(pairs.items()):
        a, b = parts["A"], parts["B"]
        rank = int(a.shape[0])
        a_alpha = alpha if alpha is not None else float(meta.get("lora_alpha", rank))
        scale = a_alpha / rank * float(meta.get("lora_scale", 1.0))
        power_of_two(scale, (path.name,) + ident)
        out[ident] = (np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32)) * scale)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="ComfyUI P-Image-OSS LoRA")
    ap.add_argument("--config", required=True, help="the DiT config.json (heads, head dim, FFN width)")
    ap.add_argument("--output", required=True, help="output .safetensors (PEFT layout)")
    ap.add_argument("--merge", action="append", default=[], help="PEFT LoRA appended along the rank (repeatable)")
    ap.add_argument("--merge-alpha", type=float, action="append", default=None,
                    help="alpha of each --merge (default: its metadata lora_alpha, else its rank)")
    ap.add_argument("--source-repo", default="PrunaAI/P-Image-OSS-Comfy")
    ap.add_argument("--source-revision", default="")
    license_gate.add_argument(ap)
    args = ap.parse_args()
    license_gate.gate(args, "converting the P-Image-OSS LoRA", args.source, args.config)

    cfg = json.loads(Path(args.config).read_text())
    heads, head_dim, ffn = int(cfg["num_attention_heads"]), int(cfg["attention_head_dim"]), int(cfg["ffn_hidden_size"])
    source = Path(args.source)
    adapters = [from_comfy(source, heads, head_dim, ffn)]
    alphas = args.merge_alpha or [None] * len(args.merge)
    if len(alphas) != len(args.merge):
        raise SystemExit("give --merge-alpha once per --merge, or not at all")
    for path, alpha in zip(args.merge, alphas):
        adapters.append(from_peft(Path(path), alpha))
    keys = set(adapters[0])
    for i, other in enumerate(adapters[1:], 1):
        if set(other) != keys:
            raise SystemExit(f"--merge {args.merge[i - 1]} covers different projections "
                             f"({len(set(other) ^ keys)} differ)")
    ranks = {int(ad[next(iter(keys))][0].shape[0]) for ad in adapters}
    tensors: dict[str, mx.array] = {}
    rank_total = None
    for fam, idx, target in sorted(keys):
        a = np.concatenate([ad[(fam, idx, target)][0] for ad in adapters], axis=0)
        b = np.concatenate([ad[(fam, idx, target)][1] for ad in adapters], axis=1)
        if rank_total is None:
            rank_total = int(a.shape[0])
        if int(a.shape[0]) != rank_total:
            raise SystemExit(f"{(fam, idx, target)} has rank {a.shape[0]}, others {rank_total}: one rank is required")
        a_bf, b_bf = mx.array(a).astype(mx.bfloat16), mx.array(b).astype(mx.bfloat16)
        # every value came from bf16 times a power of two: the cast back must be exact
        if not (np.array_equal(np.array(a_bf.astype(mx.float32)), a) and np.array_equal(np.array(b_bf.astype(mx.float32)), b)):
            raise RuntimeError(f"{(fam, idx, target)}: the bf16 cast is not exact")
        stem = f"transformer.{fam}.{idx}.{target}"
        tensors[f"{stem}.lora_A.weight"] = a_bf
        tensors[f"{stem}.lora_B.weight"] = b_bf
    missing = [(f, i, t) for f, n in (("transformer_blocks", int(cfg["num_layers"])),
                                      ("token_refiner.refiner_blocks", int(cfg.get("token_refiner_num_layers", 2))))
               for i in range(n) for t in TARGETS if (f, i, t) not in keys]
    if missing:
        raise SystemExit(f"the LoRA misses {len(missing)} projections, e.g. {missing[:3]}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"lora_alpha": str(rank_total), "lora_rank": str(rank_total), "lora_scale": "1.0", "format": "pt",
                "fuse": "W_base += lora_B @ lora_A", "source": source.name,
                "merged": ",".join(Path(p).name for p in args.merge)}
    mx.save_safetensors(str(out), tensors, metadata=metadata)
    back = mx.load(str(out))
    if any(not bool(mx.array_equal(back[k], v).item()) for k, v in tensors.items()):
        raise RuntimeError(f"{out} does not read back exactly")
    manifest = {
        "format": "minimax-h3-peft-lora-v1", "output": out.name, "output_sha256": sha256(out),
        "output_bytes": out.stat().st_size, "rank": rank_total, "lora_alpha": rank_total, "runtime_multiplier": 1.0,
        "tensor_count": len(tensors), "component_ranks": sorted(ranks),
        "sources": [{"file": source.name, "sha256": sha256(source), "repo": args.source_repo,
                     "revision": args.source_revision, "layout": "comfyui"}]
                   + [{"file": Path(p).name, "sha256": sha256(Path(p)), "layout": "peft"} for p in args.merge],
        "transform": "ComfyUI -> PEFT: alpha/rank folded into lora_B (powers of two, exact); block-diagonal fused "
                     "qkv split into to_q/to_k/to_v (exact); fc1 lora_B rows [gate; value] -> [value; gate]; "
                     "merged adapters concatenated along the rank",
    }
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("output", "output_sha256", "rank", "tensor_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
