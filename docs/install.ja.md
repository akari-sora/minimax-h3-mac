[ホーム](../README.ja.md) / [はじめに](../README.ja.md#やりたいこと) / インストール · [English](install.md) · [繁體中文](install.zh-TW.md) · [简体中文](install.zh-CN.md) · 日本語

# インストール

このページのコマンドは、リポジトリのルートで実行します。

README の冒頭にあるキツネの動画を、24 GB のメモリを持つ Apple Silicon の Mac で作ります。Python 3.12 と、ffmpeg 用の
[Homebrew](https://brew.sh) が必要です。重みは [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
に従います。ダウンロードの前に読んでください。`hf auth login` は任意です。ログインすると、匿名より高いレート制限でダウンロードできます。3 つの
ダウンロードで約 117 GB（うち 67 GB は、4 ビット版の元になる BF16 テキストエンコーダー）。構築する 2 つのストアの分が
さらに加わります。

**インストール**

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

**MLX と mlx-vlm のバージョン。** `requirements.txt` は MLX 0.32.0 と mlx-vlm 0.6.10 をインストールします。このドキュメントにある M6 の時間は、
このバージョンで計測しました。M6 では、MLX 0.32.5 は 12 % 遅く、同じ seed でも違う映像になりました
（0.32.0 との比較で PSNR 26 dB、[apple-m6-24gb.md](apple-m6-24gb.md)（英語））。mlx-vlm はテキストエンコーダーの実行に使います。
mlx-vlm の新しいバージョンとは、まだ比較していません。パッケージ自体は、どちらも新しいバージョンを受け付けます（`pyproject.toml`）。
アップグレードすると、時間も映像も変わると考えてください。

最初に**ライセンス**。次のコマンドはライセンスの要点（対象外の地域、出力に関する第 V.4 条、AI 生成の表示、なりすまし
禁止、商用製品での「MiniMax H3」表示、他者に渡す・使わせるときの義務（第 III・IV・V 条））を表示し、`accept` の入力を求めます。同意したテキストの
sha256 を `~/.config/minimax-h3-mlx/license-accepted.json` に記録します。エージェントは、ユーザーに要点を見せて同意を
得たあとで、代わりに `--accept-license` を付けます。同意済みのユーザーのために動くサービスや CI は
`MINIMAX_H3_ACCEPT_LICENSE=1`（または `H3MAC_ACCEPT_LICENSE=1`）を設定します。下のストア構築スクリプトも同じ記録を
確認し、なければ同意を求めます。以前のバージョンで構築したストアが `models/` にすでにある場合は、要点を一度表示して
そのまま続けます。

```bash
python scripts/accept_license.py
```

**重み**を、固定したリビジョンで公式の配布元からダウンロードします（このリポジトリはミラーしません）。続いて 4 ビットの
テキストエンコーダーと W8A8 の DiT ストアを、お使いの Mac で一度だけ構築します：

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "FL2VA/*" --exclude "FL2VA/transformer/*" --local-dir models/MiniMax-H3
hf download water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --revision 70505b09c80e298e684d798d8e0f946937dcfad4 \
  --local-dir models/MiniMax-H3-MLX-Argus-Calibrated-INT8
hf download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir models/pdmd_2NFE_lora
python scripts/quantize_text_encoder.py --source models/MiniMax-H3/FL2VA/text_encoder \
  --output models/MiniMax-H3-MLX-TextEncoder-4bit --bits 4 --group-size 64 --num-layers 50
python scripts/convert_int8_w8a8.py --transformer models/MiniMax-H3-MLX-Argus-Calibrated-INT8 \
  --out models/H3-W8A8-hadamard
```

**`--preset clean-24gb` を使う場合だけ**（顔が映る動画、[最初の動画](first-video.ja.md#顔が映る動画)）：音を作る 4 ステップ LoRA を追加でダウンロードします。約 0.8 GB です。
`--exclude` は、エンジンが読み込まない、同じ重みのもう 1 つのコピーを除きます：

```bash
hf download water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX \
  --revision 9771f9c606a50671bb94ee57191461602f02d1fc --exclude "turbo_lora.safetensors" \
  --local-dir models/MiniMax-H3-Turbo-v4-step600-EMA-MLX
```

---

← 前へ：[Mac を選ぶ](start.ja.md) · 次へ：[最初の動画](first-video.ja.md) → · [トラブルシューティング](troubleshooting.md)（英語）
