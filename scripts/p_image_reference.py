#!/usr/bin/env python3
"""Torch/diffusers reference for P-Image-OSS parity checks (run in a separate venv with torch + diffusers main).

    refvenv/bin/python scripts/p_image_reference.py --model <P-Image-OSS dir> --cases cases.json --out <dir>
        [--device mps|cpu]

``cases.json`` is a list of ``{"name", "prompt", "width", "height", "seed", "images": [paths]}``. The
prompt upsampler is removed (as the Colab graph does). For every case the script writes into ``<out>``:

* ``<name>.png`` - the reference image;
* ``<name>.npz`` - ``token_ids``, ``token_tags``, ``state_<i>`` (the text encoder hidden states the
  connector reads), ``prompt_embeds`` (connector output), the draws the run made (``video``,
  ``audio``, ``condition_<i>``, ``posterior_<i>``) and the final ``latents`` (DiT space), all float32,
  so the MLX side can replay the same noise (``image_cli --noise-npz``) and compare each stage.
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--time-forwards", action="store_true", help="synchronize around each transformer call and "
                    "print the seconds per forward (timing runs; adds one device sync per step)")
    args = ap.parse_args()

    from diffusers import ModularPipeline
    from diffusers.modular_pipelines.p_image_oss import before_denoise, encoders
    from diffusers.models.autoencoders import vae as vae_module
    from PIL import Image

    cases = json.loads(Path(args.cases).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # record every draw the pipeline makes, in order
    record: dict[str, list] = {"before_denoise": [], "posterior": []}

    def recorder(module, bucket):
        original = module.randn_tensor

        def wrapped(*a, **k):
            t = original(*a, **k)
            record[bucket].append(t.detach().float().cpu().numpy())
            return t
        module.randn_tensor = wrapped

    recorder(before_denoise, "before_denoise")
    recorder(vae_module, "posterior")

    captured: dict[str, np.ndarray] = {}

    t0 = time.time()
    blocks = ModularPipeline.from_pretrained(args.model).blocks
    blocks.sub_blocks.pop("prompt_upsampler", None)
    pipe = blocks.init_pipeline(args.model)
    pipe.load_components(dtype=torch.bfloat16)
    pipe.to(args.device)
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    connector = pipe.text_connector
    original_forward = connector.forward

    def connector_forward(hidden_states):
        for i in connector.config.hidden_state_indices:
            captured[f"state_{i}"] = hidden_states[i].detach().float().cpu().numpy()
        result = original_forward(hidden_states)
        captured["prompt_embeds"] = result.detach().float().cpu().numpy()
        return result
    connector.forward = connector_forward

    # the transformer's first output of each case (packed video rows, conditioning rows first)
    transformer = pipe.transformer
    original_transformer_forward = transformer.forward
    forward_times: list[float] = []

    @functools.wraps(original_transformer_forward)  # keeps the signature diffusers filters layout kwargs by
    def transformer_forward(*a, **k):
        if args.time_forwards:
            sync = getattr(getattr(torch, args.device, None), "synchronize", None)
            if sync:
                sync()
            t_fwd = time.time()
        result = original_transformer_forward(*a, **k)
        if args.time_forwards:
            if sync:
                sync()
            forward_times.append(time.time() - t_fwd)
        if "velocity0" not in captured:
            captured["velocity0"] = result[0][0].detach().float().cpu().numpy()
        return result
    transformer.forward = transformer_forward

    original_embeds = encoders.get_p_image_oss_prompt_embeds

    def embeds(text_encoder, text_connector, processor, token_ids, vision_inputs=None, device=None, dtype=None):
        captured["token_ids"] = np.array(token_ids, dtype=np.int64)
        return original_embeds(text_encoder, text_connector, processor, token_ids, vision_inputs, device, dtype)
    encoders.get_p_image_oss_prompt_embeds = embeds

    for case in cases:
        record["before_denoise"].clear()
        record["posterior"].clear()
        captured.clear()
        images = [Image.open(p).convert("RGB") for p in case.get("images", [])]
        kwargs = {"prompt": case["prompt"], "height": case["height"], "width": case["width"],
                  "generator": torch.Generator().manual_seed(int(case["seed"]))}
        if images:
            kwargs["image"] = images if len(images) > 1 else images[0]
        t0 = time.time()
        result = pipe(**kwargs, output=["images", "latents", "text_token_tags"])
        if isinstance(result, dict):
            image, latents, tags = result["images"][0], result["latents"], result["text_token_tags"]
        else:
            image, latents, tags = result
            image = image[0]
        dt = time.time() - t0
        image.save(out / f"{case['name']}.png")
        draws = list(record["before_denoise"])
        dump = dict(captured)
        dump["token_tags"] = np.asarray(tags.cpu() if hasattr(tags, "cpu") else tags, dtype=np.int64)
        dump["latents"] = latents.detach().float().cpu().numpy()
        n_cond = len(images)
        for i in range(n_cond):
            dump[f"condition_{i}"] = draws[i]
        dump["video"], dump["audio"] = draws[n_cond], draws[n_cond + 1]
        for i, p in enumerate(record["posterior"]):
            dump[f"posterior_{i}"] = p
        np.savez(out / f"{case['name']}.npz", **dump)
        print(f"{case['name']}: {dt:.1f}s, {len(dump['token_ids'])} tokens, latents {dump['latents'].shape}, "
              f"draws {[d.shape for d in draws]}"
              + (f", forwards {[round(t, 3) for t in forward_times]}" if forward_times else ""), flush=True)
        forward_times.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
