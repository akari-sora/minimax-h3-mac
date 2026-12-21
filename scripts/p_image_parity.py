#!/usr/bin/env python3
"""MLX side of the P-Image-OSS parity checks against scripts/p_image_reference.py dumps.

    python scripts/p_image_parity.py --model <P-Image-OSS dir> --ref <reference out dir> --cases cases.json \
        [--mlx-out <dir with image_cli outputs: <name>.png, <name>.latents.npy>]

Per case:
* text encoder: token ids equal, then every hidden state the connector reads and the connector output,
  as relative L2 error and cosine against the torch dump (bf16 forward on both sides);
* VAE decoder: the reference's own final latents decoded by the MLX decoder, PSNR against the reference
  PNG (isolates the decoder);
* with ``--mlx-out``: the MLX run that replayed the reference's noise (``image_cli --noise-npz``), its final
  latents against the reference latents and its image against the reference image (PSNR).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float64) - b) / max(np.linalg.norm(b.astype(np.float64)), 1e-30))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--mlx-out", default=None)
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()

    import mlx.core as mx
    from PIL import Image

    from minimax_h3_mlx.image_pipeline import prepare_pictures
    from minimax_h3_mlx.image_text_encoder import PImageTextEncoder, edit_prompt
    from minimax_h3_mlx.image_vae import latents_to_image, load_image_vae

    model, ref = Path(args.model), Path(args.ref)
    cases = json.loads(Path(args.cases).read_text())
    report = {}
    encoder = None if args.skip_text else PImageTextEncoder(
        model / "text_encoder", model / "text_connector", tokenizer_dir=model / "tokenizer",
        processor_dir=model / "processor", load_vision=True)
    vae = None if args.skip_vae else load_image_vae(model / "vae")
    for case in cases:
        name = case["name"]
        dump = np.load(ref / f"{name}.npz")
        out = {}
        images = [Image.open(p).convert("RGB") for p in case.get("images", [])]
        if encoder is not None:
            pics = prepare_pictures(images, case["width"], case["height"], sizing="diffusers") if images else None
            text = edit_prompt(case["prompt"]) if images else case["prompt"]
            states, tags, ids = encoder.encode_states(text, pics.vision if pics else None)
            out["token_ids_equal"] = bool(np.array_equal(ids, dump["token_ids"]))
            out["token_tags_equal"] = bool(np.array_equal(np.asarray(tags), dump["token_tags"]))
            for i, s in zip(encoder.connector.hidden_state_indices, states):
                got = np.array(s.astype(mx.float32))
                out[f"state_{i}"] = {"rel": round(rel(got, dump[f"state_{i}"]), 5), "cos": round(cos(got, dump[f"state_{i}"]), 6)}
            emb = np.array(encoder.connector(states).astype(mx.bfloat16).astype(mx.float32))
            out["prompt_embeds"] = {"rel": round(rel(emb, dump["prompt_embeds"]), 5),
                                    "cos": round(cos(emb, dump["prompt_embeds"]), 6)}
        ref_png = np.asarray(Image.open(ref / f"{name}.png").convert("RGB"))
        if vae is not None:
            img = latents_to_image(vae, mx.array(dump["latents"]))
            out["vae_decode_psnr_db"] = round(psnr(img, ref_png), 2)
            Image.fromarray(img).save(ref / f"{name}.mlxdecode.png")
        if args.mlx_out:
            mo = Path(args.mlx_out)
            if (mo / f"{name}.latents.npy").is_file():
                lat = np.load(mo / f"{name}.latents.npy")
                out["latents"] = {"rel": round(rel(lat, dump["latents"]), 4), "cos": round(cos(lat, dump["latents"]), 5)}
            if (mo / f"{name}.v0.npy").is_file() and "velocity0" in dump:
                v = np.load(mo / f"{name}.v0.npy")
                ref_v = dump["velocity0"][-v.shape[0]:]  # generated rows come after the conditioning rows
                out["velocity0"] = {"rel": round(rel(v, ref_v), 5), "cos": round(cos(v, ref_v), 6)}
            if (mo / f"{name}.png").is_file():
                out["image_psnr_db"] = round(psnr(np.asarray(Image.open(mo / f"{name}.png").convert("RGB")), ref_png), 2)
        report[name] = out
        print(name, json.dumps(out), flush=True)
    (ref / "parity.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
