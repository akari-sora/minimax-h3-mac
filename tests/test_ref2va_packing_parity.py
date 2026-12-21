"""Ref2VA layout parity against the vendored diffusers reference, plus the timeline placement.

The reference module imports diffusers helpers it does not use for the layout; they are stubbed so
the test needs only torch and numpy next to MLX:

    uv run --no-project --with torch --with numpy --with mlx==0.32.0 --with pillow --with requests \
        python tests/test_ref2va_packing_parity.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="parity against the PyTorch reference needs torch, a validation-only dependency (see requirements.txt)")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import packing as mine  # noqa: E402

MODULAR = ROOT / "reference" / "diffusers" / "modular"
PKG = "diffusers.modular_pipelines.minimax_h3"
for name in ("diffusers", "diffusers.modular_pipelines", PKG):
    sys.modules.setdefault(name, types.ModuleType(name)).__path__ = []
utils = types.ModuleType("diffusers.utils")
utils.is_av_available = lambda: False
utils.load_image = lambda path: None
utils.__path__ = []
constants = types.ModuleType("diffusers.utils.constants")
constants.DIFFUSERS_REQUEST_TIMEOUT = 60
torch_utils = types.ModuleType("diffusers.utils.torch_utils")
torch_utils.randn_tensor = None
sys.modules["diffusers.utils"] = utils
sys.modules["diffusers.utils.constants"] = constants
sys.modules["diffusers.utils.torch_utils"] = torch_utils


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", MODULAR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{PKG}.{name}"] = module
    spec.loader.exec_module(module)
    return module


ref_packing = load("packing")
ref = load("packing_ref2va")
FAILURES: list[str] = []
PATCH = (1, 2, 2)


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'}  {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def compare(name, blocks, text_tags, target):
    """blocks: (kind, latent_frames, lh, lw, audio_latents) in packed order."""
    ref_blocks = []
    for kind, lf, lh, lw, na in blocks:
        r = ref.MiniMaxH3PreparedReference(kind=kind, has_audio=na > 0)
        r.num_latent_frames, r.latent_height, r.latent_width, r.num_audio_latents = lf, lh, lw, na
        ref_blocks.append(r)
    want = ref.build_ref2va_packed_sequence(torch.tensor(text_tags), ref_blocks, *target, PATCH)
    got = mine.build_ref2va_packed_sequence(
        np.array(text_tags), [mine.ReferenceBlock(k, lf, lh, lw, na) for k, lf, lh, lw, na in blocks], *target, PATCH)
    pos_want = want.position_ids.numpy().astype(np.float32)
    pos_got = np.array(got.position_ids)
    check(f"{name}: sequence length", got.sequence_length == want.sequence_length,
          f"{got.sequence_length} vs {want.sequence_length}")
    check(f"{name}: rotary grid (float32, bit-exact)", np.array_equal(pos_got, pos_want),
          f"max |d| {np.abs(pos_got - pos_want).max() if pos_got.shape == pos_want.shape else 'shape'}")
    check(f"{name}: tags", np.array_equal(np.array(got.token_tags), want.token_tags.numpy()))
    check(f"{name}: video rows", np.array_equal(np.array(got.video_indices), want.video_indices.numpy()))
    check(f"{name}: audio rows", np.array_equal(np.array(got.audio_indices), want.audio_indices.numpy()))
    check(f"{name}: condition counts",
          (got.num_condition_video_rows, got.num_condition_audio_rows)
          == (want.num_condition_video_rows, want.num_condition_audio_rows))


def main() -> None:
    text = [1] * 7 + [0] * 30 + [1] * 50   # label, vision block, prompt
    target = (37, 30, 54, 207)            # 864x480, 124 frames
    compare("one picture", [("image", 1, 46, 34, 0)], text, target)
    compare("two pictures + audio", [("image", 1, 46, 34, 0), ("image", 1, 30, 54, 0), ("audio", 1, 0, 0, 207)],
            text, target)
    compare("audio between pictures", [("image", 1, 46, 34, 0), ("audio", 1, 0, 0, 90), ("image", 1, 24, 40, 0)],
            text, target)
    compare("video with soundtrack", [("image", 1, 46, 34, 0), ("video", 22, 30, 54, 160)], text, target)
    compare("video, long soundtrack", [("video", 7, 30, 54, 300)], text, target)

    for (w, h), (cw, ch), mode, want in [((3024, 4032), (864, 480), "match", (736, 544)),
                                          ((4032, 3024), (864, 480), "match", (544, 736)),
                                          ((500, 400), (864, 480), "match", (384, 512)),
                                          ((3024, 4032), (864, 480), "max", (2720, 2048)),
                                          ((1000, 800), (864, 480), "max", (800, 992))]:
        got = mine.reference_image_size(w, h, cw, ch, mode)
        check(f"reference size {w}x{h} {mode}", got == want, f"{got} vs {want}")

    # timeline: a 22-frame pinned head sits on the target's own first latent frames; its audio
    # window of 40 latents ends where frame 22 begins (5/3 * 22 = 36.67 -> 37)
    head = mine.motion_context_conditions(22, 40)
    check("motion context: 7 latent frames at offset 0", head[0].start == 0.0 and head[0].num_latent_frames == 7)
    check("motion context: audio window [-3, 37)", head[1].start == -3.0 and head[1].num_audio_latents == 40)
    blocks = [mine.ReferenceBlock("image", 1, 46, 34)]
    seq = mine.build_ref2va_packed_sequence(np.array(text), blocks, *target, PATCH, head)
    pos = np.array(seq.position_ids).astype(np.float64)
    vid = np.array(seq.video_indices)
    aud = np.array(seq.audio_indices)
    rows_per_frame = 15 * 27
    origin = len(text) + 1.0
    pinned = pos[vid[: 7 * rows_per_frame]]
    target_rows = pos[vid[-37 * rows_per_frame:]]
    check("motion context: pinned rows share the target's first 7 latent frames",
          np.array_equal(pinned, target_rows[: 7 * rows_per_frame]))
    check("motion context: pinned head starts at the target origin", pinned[0, 0] == origin)
    ctx_audio = pos[aud[:80]]
    check("motion context: audio window times", np.array_equal(ctx_audio[:40, 0], origin - 3 + np.arange(40))
          and np.array_equal(ctx_audio[40:, 0], origin - 3 + np.arange(40)))
    check("motion context: condition counts",
          (seq.num_condition_video_rows, seq.num_condition_audio_rows) == (7 * rows_per_frame + 17 * 23, 80))
    tgt_audio = pos[aud[-414:]]
    check("motion context: target audio from the origin", tgt_audio[0, 0] == origin and tgt_audio[206, 0] == origin + 206)

    if FAILURES:
        sys.exit(f"{len(FAILURES)} failed: {FAILURES}")
    print("all Ref2VA layout checks passed")


if __name__ == "__main__":
    main()
