[ホーム](../README.ja.md) / [はじめに](../README.ja.md#やりたいこと) / 最初の動画 · [English](first-video.md) · [繁體中文](first-video.zh-TW.md) · [简体中文](first-video.zh-CN.md) · 日本語

# 最初の動画

このページのコマンドは、リポジトリのルートで実行します。

[インストール](install.ja.md)のあと、下のコマンドで MiniMax H3 による AI 生成のキツネの動画を作ります。
864×480 の映像と 5.17 秒のステレオ音声を `out/fox-fast.mp4` に書き出します（seed 43）。共有するときは AI 生成の表示を残してください。

[公開したベンチマーク](fox-benchmark.md)（英語）の中央値（ウォームアップ後）は、24 GB の M6 で 85.2 秒、256 GB の M5 Ultra で
18.2 秒です（v0.3.0）。最初の実行では 2 つのキャッシュを作るため、もう少し時間がかかります。

[サンプルフォルダー](../examples/m6-24gb-fox-fast/)には、この動画と、同じ seed の標準の動画、それぞれのチェックサムがあります。

**生成** `out/fox-fast.mp4`（864x480、5.17 秒、ステレオ音声）：

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

`--preset fast-24gb` は、下の完全なコマンドをそのまま実行します。自分で付けたフラグはプリセットの値を置き換え、
`--print-argv` は生成せずに完全なコマンドを表示します。プリセットが作るのはこの動画のキャンバスと長さ（864x480、5 秒、
テキストから動画）だけです。モデルのフォルダーが足りないときは、何も読み込む前に止まり、それを直すコマンドを表示します。
`pip install .` のあとは、`minimax-h3-generate` に `--models-dir /path/to/models` を付ければどのフォルダーからでも同じことができます。
人が映る動画には、[もう 1 つのプリセット](#顔が映る動画)があります。

<details>
<summary>プリセットの完全なコマンド（キツネのプロンプト、seed 43）</summary>

```bash
mkdir -p out
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --seed 43 --output out/fox-fast.mp4 \
  --checkpoint models/MiniMax-H3/FL2VA --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --text-encoder models/MiniMax-H3-MLX-TextEncoder-4bit --w8a8-weights models/H3-W8A8-hadamard \
  --turbo-lora models/pdmd_2NFE_lora/lora_model_0.safetensors --turbo-lora-scale 1.0 --turbo-lora-alpha 128 \
  --profile quality --steps 3 --sigma-shift-video 12 --sigma-shift-audio 6 \
  --draft-resolution 448x256 --draft-upsample bilinear --audio-extra-steps 1 --audio-extra-context none \
  --resolution 864x480 --duration 5 --low-memory --stream-blocks --stream-block-group-size 1 --no-block-cache \
  --memory-limit-gb 16 --memory-pressure-guard --dense-dequant-profile off --fc2-split-k 4 \
  --video-vae-dtype bfloat16 --video-vae-cache-mb 256 --video-vae-fast-qk-norm --video-vae-rope-cache \
  --video-vae-decode-overlap 32 --video-vae-tight-tiles --video-vae-w8a8 fused \
  --video-vae-decoder-only --video-vae-param-cache cache/vae-params \
  --text-encoder-fast-stream --adaln-disk-cache cache/adaln --lora-fused-qkv --sdpa-out-concat \
  --lora-fused-swiglu --lora-fused-residual --adaln-affine-metal --w8a8-prefetch \
  --dit-cache-mb 6144 --w8a8-tile 128/64/4/2 --w8a8-fc2-split-k 2 --audio-loudness-lufs -16 --require-muxed-mp4 \
  --sdpa-serial-heads-min-rows 8000 --video-vae-no-block-eval --w8a8-fused-residual \
  --w8a8-fused-swiglu-quant --w8a8-fused-adaln-quant --audio-fast-activation --stream-mux
```

</details>

<details>
<summary>公開した時間の計測方法、キャッシュ、メモリ、ffmpeg</summary>

- 最後の 7 つのフラグは、出力を変えないスイッチです。W8A8 の後処理をまとめたカーネル、ブロックごとの評価をしない映像デコーダー、
  短い系列での 1 回の attention 呼び出し、音声デコーダーの活性化関数の Metal カーネル、映像のデコード中に進める MP4 の書き出しです。
  変わるのは計算の進め方だけで、MP4 と WAV は公開したものと同じです。M5 Ultra では、プリセットはさらに
  `--sdpa-serial-heads 0`（全ヘッドを 1 回の attention 呼び出しで処理）と、映像デコーダーの 3 つのスイッチ
  `--video-vae-gpu-post --video-vae-batch-tiles 4 --video-vae-one-pass-kernels` を付けます。出力は同じです。
  M6 では、プリセットはさらに、映像デコーダーの 3 つのスイッチ
  `--video-vae-one-pass-kernels --video-vae-gemm-tile qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2
  --video-vae-gpu-post` を付けます。時間は約 1 % 短くなり（24 GB の M6 で 84.57 秒から 83.72 秒、n=3）、
  出力ファイルは同じです。
  付いたフラグは `--print-argv` で確認できます。v0.2.0 の時間は、これらのスイッチなしで計測しました。そのときの設定に合わせるには、プリセットに
  `--sdpa-serial-heads-min-rows 0 --no-video-vae-no-block-eval --no-w8a8-fused-residual --no-w8a8-fused-swiglu-quant
  --no-w8a8-fused-adaln-quant --no-audio-fast-activation --no-stream-mux` を加えます（M5 Ultra ではさらに
  `--sdpa-serial-heads 1 --no-video-vae-gpu-post --video-vae-batch-tiles 1 --no-video-vae-one-pass-kernels`、M6 ではさらに
  `--no-video-vae-one-pass-kernels --video-vae-gemm-tile off --no-video-vae-gpu-post`）。
  または、展開したコマンドからこれらを外します。それぞれの時間：[スイッチ](optimizations.md#the-switches)（英語）。
- ほかのチップ（M6 Pro と M6 Max を含む）では、映像デコーダーのこれらのスイッチはプリセットでもオフです。
  働きの説明：[スイッチ](optimizations.md#the-switches)（英語）。
- チップ専用のフラグは、そのチップで計測したものだけを付けます。今あるのは M5 Ultra 用と M6 用だけです。ほかの Mac では、
  `--preset fast-24gb --sdpa-serial-heads 0` を試して時間を比べてください。どちらでも MP4 と WAV は同じです。
  自分で付けたフラグは、`--sdpa-serial-heads 1` も含めて、常にプリセットより優先されます。
- v0.2.0 の計測設定に合わせるには、展開したコマンドに `--forward-profile-json out/fox-fast.profile.json` を加えます。
  最初の M6 のセッションだけは、`--w8a8-fc2-split-k 2` も外します。M5 Ultra のセッションには含まれていました。
  その後の M6 での確認では、このフラグがあっても MP4 と WAV は同一で、実行ごとのばらつきを超える改善はありませんでした。
- このコマンドは[プリセット](optimizations.md#preset)（英語、フラグを層ごとにまとめています）に、
  `--dit-cache-mb 6144`、`all` の代わりの `--video-vae-w8a8 fused`、`--w8a8-tile 128/64/4/2`、
  `--w8a8-fc2-split-k 2` を加えたものです。各スイッチの働きと効果：[スイッチ](optimizations.md#the-switches)（英語）。
- 最初の実行で `cache/` に AdaLN と VAE のパラメーターキャッシュを作ります。同じ設定なら、プロンプトが変わっても
  次回以降に再利用できます。準備にかかる時間はマシンとキャッシュの状態によります。
- ピークメモリは約 10 GB で、その大半は `--dit-cache-mb 6144` の 6 GB のバッファキャッシュです。このフラグなしでは
  6.1 GB で、約 4 秒遅くなります（1 回の計測）。
- ffmpeg は `PATH` から使います。`--ffmpeg /path/to/ffmpeg` か `MINIMAX_H3_FFMPEG` で別のものを指定できます。
- 時間は 864x480、5 秒のものです。自分の動画を作るときは、プロンプトと seed を変えてください。

</details>

## 顔が映る動画

`fast-24gb` は速い方のプリセットです。顔に、ほくろのような小さな黒い点や暗い線が残ることがあり、音の底には低いうなりがあります。
人が映る動画には `clean-24gb` を使います：

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

サイズと長さは同じ（864x480、5 秒、テキストから動画）で、時間は長くかかります。違いは、2 つのステップを両方ともフルサイズで計算すること、
2 ステップ LoRA の強さを 0.7 にすること、4 ステップ LoRA で先に音を作ることです。ほかは `fast-24gb` と同じです。この 4 ステップ LoRA は
追加のダウンロードで、約 0.8 GB です（[インストール](install.ja.md)）。

1 本の時間は 24 GB の M6 で 132 秒、256 GB の M5 Ultra で 27.7 秒です（3 回の中央値。交互に計測した `fast-24gb` は 84.5 秒と 19.1 秒）。
最初の 1 本は、次回以降に使うキャッシュも作るので 140 秒と 31.7 秒です。メモリ使用量のピークは M6 で 9.6 GB、M5 Ultra で 9.4 GB です。
この計測の日、M5 Ultra は上の 18.2 秒を計測したときより遅くなっていました。原因はわかっていません。同じ日に同じ Mac で v0.3.0 と v0.4.0 を
交互に実行すると、時間はほぼ同じでした（18.9〜20.1 秒と 18.8〜19.9 秒）。
比べた動画と、黒い点の原因：[Quality](quality.md#dots-and-strokes-on-faces)（英語）。

どちらのプリセットも、作るのはテキストからの動画だけです。画像から始める動画には別の設定を使ってください。2 ステップ LoRA では
別人になってしまいます：[Clips that start from a picture](quality.md#clips-that-start-from-a-picture)（英語）。

---

← 前へ：[インストール](install.ja.md) · 次へ：[ベンチマークと方法](bench-method.md)（英語）→ · [トラブルシューティング](troubleshooting.md)（英語）
