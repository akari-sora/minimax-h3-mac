[首页](../README.zh-CN.md) / [图片](../README.zh-CN.md#任务) / 图片编辑 · [English](image-edit.md) · [繁體中文](image-edit.zh-TW.md) · 简体中文

# 图片编辑

本页命令都在仓库根目录运行。

用 P-Image-OSS 编辑图片：第 1 张是要编辑的图，其余最多 7 张是参考图，提示词用 `<Picture 2>`、`<Picture 3>` 等称呼它们。
先准备好图片权重（[图片](image.zh-CN.md)）；完整的开关列表在 [docs/p-image.md](p-image.md#command-line)（英文）。

```bash
python -m minimax_h3_mlx.image_cli --prompt "Give the fox in <Picture 1> a red knitted scarf." --image fox.png \
  --width 2048 --height 2048 --seed 7 --out out/fox-scarf.png --json out/fox-scarf.json \
  --p-image <P-Image-OSS> --checkpoint <MiniMax-H3/FL2VA> --transformer <INT8 FL2VA DiT> \
  --lora <P-Image LoRA, PEFT layout> --w8a8-weights <W8A8 store>
```

- 加了 `--image` 时，提示词会被包成 `Edit <Picture 1>. {prompt}`，除非它本来就以 `Edit <Picture N>` 开头。每张图加一次
  `--image`，1 到 8 张。
- 每张编辑用的图会加上自己的潜空间行（缩到画布面积），并为它 1 MP 的视觉副本加上约 980 个文本行，所以编辑比文生图慢：
  2048x2048 编辑一张图，在 24GB 的 M6 上需 272.2 秒（预取重叠修复之前），在 M5 Ultra 上需 46.0 秒；M6 的峰值内存为 9.6 GB。
- `--extra-ref-max-pixels 1048576` 让第 2 到 8 张图在 VAE 里最多 1 MP（第 1 张保持画布面积）：在 M5 Ultra 上，两张图的
  2K 编辑从 85.3 秒变为 59.3 秒，测试中肉眼看不出差异。
- 合并过的 W8A8 权重不需要 `--lora`，给了也会拒绝。

速度、与 diffusers 的一致性和示例编辑：[docs/p-image.md](p-image.md)（英文）。

---

← 上一步：[图片](image.zh-CN.md) · 下一步：[满精度（BF16）](bf16.zh-CN.md) → · [排错](troubleshooting.zh-CN.md)
