# MiniMax-H3 for Mac

[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | 日本語

Apple Silicon の Mac で、ステレオ音声付きの動画をローカル生成します。 [v0.3.0 リリース](https://github.com/akari-sora/minimax-h3-mac/releases/tag/v0.3.0)

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><img src="docs/img/m6-fox-fast-teaser.webp" width="100%" alt="秋の森にいる銀白色のキツネ。24 GB の Apple M6 で高速パスを使って生成"></a>
</p>

<p align="center"><sub>MiniMax H3 による AI 生成 · 無音プレビュー · 864×480 · 5.17 秒<br>
<a href="https://cdn.jsdelivr.net/gh/akari-sora/minimax-h3-mac@v0.1.0/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4"><strong>音声付きで再生</strong></a> · <a href="https://github.com/akari-sora/minimax-h3-mac/raw/refs/heads/mac-m6/examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">ステレオ MP4 をダウンロード</a> · <a href="examples/m6-24gb-fox-fast/fox-864x480-fast.mp4">ファイルページ</a> ·
<a href="examples/m6-24gb-fox-fast/SHA256SUMS">SHA-256</a></sub></p>

## 速度

| Mac | 標準の 4 ステップコマンド | 高速パス（オプトイン）、v0.3.0 | 標準／高速 |
|---|---:|---:|---:|
| Apple M6 Mac mini、24 GB | 427.8 秒 | **85.2 秒** | 5.0× |
| Apple M5 Ultra、256 GB | 118.9 秒 | **18.2 秒** | 6.5× |

キツネの動画は 864×480、5.17 秒のステレオ音声付きです（seed 43）。各行は、その Mac で設定ごとに交互に 3 回ずつ
実行した中央値です（2026-12-22）。計測前に各設定を 1 回ずつウォームアップし、プロファイリングは無効です。M6 は毎回ディスクから重みを読みます。2 ステップの pDMD 設定は INT8 と
W8A8 の重みを使い、標準コマンドに対して非可逆（lossy）です。seed が同じでも、生成される動画は異なります。M1–M4 チップや 24 GB 未満の Mac では、同じ条件の計測がまだありません。
[各実行の生データ、コマンドとチェックサム](docs/fox-benchmark.md)（英語）· [速さの理由](docs/optimizations.md)（英語）· [品質チェック](docs/quality.md)（英語）

**[vpipe](https://github.com/tgo-app-dev/vpipe) と同じ Mac での比較：** <!-- gen:compare-vpipe -->Apple M5 Ultra 1 台（256 GB、同じプロンプト、同一セッション、各 3 回の中央値）で、このリポジトリの v0.3.0 高速パス（非可逆）は 18.19 秒、vpipe の pi-H3 グラフを私たちがこの動画に合わせて変更したものは int8 スイッチなし（D）で 29.21 秒、ありでは 23.12 秒でした（D8：M5 ではこちらがより近い比較対象、vpipe の文書では非可逆）。重みとサンプラーが異なるため、映像も異なります：[方法、メモリ、注意点](docs/compare-vpipe.md)（英語）。<!-- /gen:compare-vpipe -->

## はじめる前に

- **ディスク：** 高速パスのダウンロードは約 117 GB。プリセット `clean-24gb` にはあと 0.8 GB 必要です。さらに 2 つのストアをローカルで構築します（[Mac を選ぶ](docs/start.ja.md)）。
- **メモリ：** 24 GB で計測。高速パスのピークは約 10 GB です（6 GB のバッファキャッシュなしなら 6.1 GB）。
- **モデルのライセンス：** 重みは [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) に従います。権利が与えられるのは適用地域（Applicable Territory）の中だけで、EU、英国、韓国、米国は含まれません。公開する AI 生成メディアには、AI 生成であることの表示が必要です。このリポジトリに重みは含まれていません。義務の要約は[こちら](docs/start.ja.md#ライセンスの義務)。
- **コード：** Apache-2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)、[上流からの変更](MODIFICATIONS.md)、英語）。

## クイックスタート：高速パス

```bash
git clone -b mac-m6 https://github.com/akari-sora/minimax-h3-mac.git
cd minimax-h3-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub
brew install ffmpeg
```

次にライセンスに同意し、重みをダウンロードして 2 つのストアを構築します（[インストール](docs/install.ja.md)）。そして動画を作ります。速い方のプリセット：

```bash
python scripts/generate.py "$(cat examples/int8-turbo-768x448/prompt.txt)" --preset fast-24gb --output out/fox-fast.mp4
```

顔に小さな黒い点や暗い線が残ることがあります。人が映る動画にはもう 1 つのプリセットを使ってください。時間は長くかかり、ダウンロードが 0.8 GB 増えます（[使い分け](docs/first-video.ja.md#顔が映る動画)）：

```bash
python scripts/generate.py "A woman behind the counter of a small shop looks into the camera and smiles, close-up, daylight" \
  --preset clean-24gb --output out/shop.mp4
```

`--print-argv` はプリセットの完全なコマンドを表示します。速い方のコマンドは [最初の動画](docs/first-video.ja.md) にあります。画像から始める動画には[別の設定](docs/quality.md#clips-that-start-from-a-picture)（英語）が必要です。

## やりたいこと

| やりたいこと | ページ |
|---|---|
| ComfyUI で使う | [6 つのワークフロー](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/README.ja.md) · GPL-3.0 · [エンジンの固定版](https://github.com/akari-sora/minimax-h3-mac/blob/comfyui-mac/pin.json) |
| 最初の動画を作る | [Mac を選ぶ](docs/start.ja.md) → [インストール](docs/install.ja.md) → [最初の動画](docs/first-video.ja.md) |
| 数値を見る（英語） | [ベンチマークと方法](docs/bench-method.md) · [最適化](docs/optimizations.md) · [品質](docs/quality.md) |
| キーフレーム、参照素材（英語） | [キーフレーム](docs/keyframes.md) · [参照と延長](docs/references.md) |
| セリフ音声、リップシンク（英語） | [セリフ音声](docs/voice.md) · [リップシンク](docs/lip-sync.md) |
| 画像の生成と編集（英語） | [画像](docs/image.md) · [画像編集](docs/image-edit.md) |
| フル精度、INT8、変換（英語） | [フル精度（BF16）](docs/bf16.md) · [INT8 ルート](docs/int8.md) · [変換ツール](docs/conversion.md) |
| 問題の解決、クレジット（英語） | [トラブルシューティング](docs/troubleshooting.md) · [クレジットとライセンス](docs/credits.md) |

AI エージェントに任せることもできます：[h3-colab-skill の mac-mlx ブランチ](https://github.com/akari-sora/h3-colab-skill/tree/mac-mlx)
がエンジンと重みをインストールし、動画、セリフ音声、リップシンク、画像のジョブを実行します。

**既知の問題：** 参照モードの動画（Ref2VA）は、既定の v0.1 Ref2V Turbo アダプターだと被写体が横に流れることがあります。
v1.0 768p アダプターは任意で、独自の制約があります。[参照と延長](docs/references.md)（英語）を参照してください。

## 報告

[実行時間を送る](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=timing-report.yml) ·
[バグを報告](https://github.com/akari-sora/minimax-h3-mac/issues/new?template=bug-report.yml) ·
[トラブルシューティング](docs/troubleshooting.md)（英語）

## このフォークについて

[Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac)（Apache-2.0）のフォークで、AI コーディングエージェントと一緒に開発しています。上流のキーフレームモードを 24 GB で動くように直し、オプトインの 2 ステップ高速パス、参照入力（Ref2VA）、セリフ音声、録音へのリップシンク、P-Image-OSS の画像を追加しました。上流のフル精度ガイドは [フル精度（BF16）](docs/bf16.md)（英語）に残っています。旧単一ページ README へのリンク： [移動したセクション](docs/moved.md)（英語）。

**土台にしているもの：** MiniMax の [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) ·
[Argus-AiTeam/minimax-h3-mac](https://github.com/Argus-AiTeam/minimax-h3-mac) の MLX 重みストリーミング実行環境 ·
[PipeNetwork](https://github.com/PipeNetwork/minimax-h3-mlx) による初期の MLX 移植 ·
[water1234](https://huggingface.co/water1234) のキャリブレーション済み INT8 DiT と MLX Turbo-v4 LoRA ·
[larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) が最初に公開した Turbo LoRA ·
[pdmd2026](https://huggingface.co/pdmd2026/pdmd_2NFE_lora) の pDMD 2-NFE LoRA ·
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) の Ref2V Turbo v0.1 LoRA ·
[LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) の 768p Turbo、Ref2V Turbo v1.0 768p、FL2V Turbo v1.3 768p LoRA ·
Pruna AI の [P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS)。ライセンスと詳細は [NOTICE](NOTICE)。
