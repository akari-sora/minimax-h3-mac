[Home](../README.md) / [Images](../README.md#tasks) / Image edits · English · [繁體中文](image-edit.zh-TW.md) · [简体中文](image-edit.zh-CN.md)

# Image edits

Commands on this page run from the repository root.

Edit a picture with P-Image-OSS: picture 1 is the one edited, and up to seven more pictures are references the
prompt names as `<Picture 2>`, `<Picture 3>`, and so on. Set up the image weights first ([Images](image.md)); the
full switch list is in [docs/p-image.md](p-image.md#command-line).

```bash
python -m minimax_h3_mlx.image_cli --prompt "Give the fox in <Picture 1> a red knitted scarf." --image fox.png \
  --width 2048 --height 2048 --seed 7 --out out/fox-scarf.png --json out/fox-scarf.json \
  --p-image <P-Image-OSS> --checkpoint <MiniMax-H3/FL2VA> --transformer <INT8 FL2VA DiT> \
  --lora <P-Image LoRA, PEFT layout> --w8a8-weights <W8A8 store>
```

- With `--image`, the prompt is wrapped as `Edit <Picture 1>. {prompt}` unless it already starts with
  `Edit <Picture N>`. Add `--image` once per picture, 1 to 8 pictures.
- Each edit picture adds its own latent rows (scaled down to the canvas area) and about 980 text rows for its 1 MP
  vision copy, so edits take longer than text to image: one picture at 2048x2048 took 272.2 s on the 24 GB M6
  (before the prefetch-overlap fix) and 46.0 s on the M5 Ultra; peak memory on the M6 was 9.6 GB.
- `--extra-ref-max-pixels 1048576` caps pictures 2 to 8 at 1 MP in the VAE (picture 1 keeps the canvas area):
  59.3 s instead of 85.3 s for a two-picture 2K edit on the M5 Ultra, identical to the eye in the test.
- A merged W8A8 store needs no `--lora`, and refuses one.

Speed, parity with diffusers and the sample edits: [docs/p-image.md](p-image.md).

---

← Prev: [Images](image.md) · Next: [Full precision (BF16)](bf16.md) → · [Troubleshooting](troubleshooting.md)
