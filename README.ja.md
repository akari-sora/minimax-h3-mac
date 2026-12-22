# ComfyUI-MiniMax-H3-Mac

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · 日本語

Apple Silicon の Mac で、ComfyUI から MiniMax-H3 を使います。このパックは、音声付きのテキストから動画、キーフレームから動画、
セリフ音声、録音へのリップシンク、P-Image-OSS の画像のノードを追加します。MLX で GPU を使って動き、エンジンは PyTorch を
使いません。

ノードは薄い層です。各ノードは [h3-colab-skill](https://github.com/akari-sora/h3-colab-skill) の Mac ランナー
（`h3mac.sh`）にジョブを書き、その出力を ComfyUI の VIDEO、AUDIO、IMAGE として返します。計画はすべてスキルが行います。
タスクの選択、サイズ、2 ステップの高速パス、エンジンのすべてのスイッチを含むので、ノードはスキルのコマンドラインと同じ速さに
なります。このパックはスキルを通じて [エンジン v0.2.0](https://github.com/akari-sora/minimax-h3-mac/tree/v0.2.0) を固定しています。
録音がサンプルの端数ぶん早く終わるときの、最後の映像フレームの修正を含みます。

## ノード

| ノード | 入力 | 出力 |
|---|---|---|
| **H3 Text to Video (Mac)** | プロンプト、秒数（2-15）、解像度、アスペクト比、プロファイル、seed | VIDEO、AUDIO、info |
| **H3 Keyframes to Video (Mac)** | 最初のフレームと最後のフレームのどちらかまたは両方（IMAGE）、プロンプト、秒数、解像度、アスペクト比（auto は最初のフレームに合わせる）、プロファイル、seed | VIDEO、AUDIO、info |
| **H3 Voice Line (Mac)** | セリフ（`S1: ...`、`S2 (whispering): ...`）または完全なプロンプト、言語、話者の説明、最大 3 つの声の参照（AUDIO）、秒数（0 = セリフから決める）、リードイン、seed | AUDIO、info |
| **H3 Lip-sync to Audio (Mac)** | 録音（AUDIO、最長 15 秒）、プロンプト、モード（text、または最大 3 枚の画像を使う ref）、解像度、アスペクト比、プロファイル、seed | VIDEO、info |
| **H3 Image (P-Image-OSS, Mac)** | プロンプト、サイズ（1K-2.7K）、アスペクト比、最大 8 枚の画像（プロンプトが最初に名指しした画像を編集） | IMAGE、info |
| **H3 Mac Check** | （完全チェックの切り替え） | レポート：スキルとエンジンのバージョン、実行できるジョブの種類、setup コマンド |

- **プレビュー。** 生成ノードはどれも結果をグラフ上にプレビューし、ジョブの入力と `manifest.json` と一緒に
  `output/h3mac/<kind>-<time>-<random>/out/` に保存します。
- **info 出力。** そのジョブに対するスキルの結果を JSON で返します：seed、時間、サイズ、警告、動画なら
  `path`（`fast` または `standard`）と出力ファイル。
- **高速パス。** テキストから動画、480P、16:9 または 9:16、5 秒、preview プロファイルのとき、2 ステップの高速パスを使います。
  これは非可逆です：2 ステップの設定は、4 ステップの preview とは別の動画を作ります。インストールの手順 4 が必要です。
  スキルが自動で選びます。
- **サイズ。** 動画は 480P か 720P です。Mac のキャンバスの上限は 768x1344 ピクセルなので、21:9 の 720P（または同じくらい
  横長のキーフレーム）は、何も実行する前に断ります。
- **セリフ音声。** セリフはそのまま読み上げます。スキルは短いリードインを足してから切り取るので、最初の語が飲み込まれません。
  音声クリップの長さもテキストから決めます。秒数は 0 のままにしてください。余った時間は、はっきりしないつぶやき声になります。
- **リップシンク。** 動画はあなたの録音を使います。フレームの区切りによって動画が少し長くなり、最後に無音が入ることがあります。ref モードでは、
  プロンプトで各画像を名指ししてください（`<Picture 1>` または `@圖片1`）。プロンプトが名指ししない画像は使いません。
- **プロンプト。** スキルのプロンプトガイド（`skill/references/prompt-guide.md`、
  [固定したコミットの GitHub 上](https://github.com/akari-sora/h3-colab-skill/blob/be12f6c33799fa702e1b2008ad525e6d05a2fef2/h3-multimodal-colab/references/prompt-guide.md)にもあります）
  のとおりに書いてください。画像は `<Picture 1>` または `@圖片1`（1 つのプロンプトではどちらか一方の書き方）、録音は
  `<Audio 1>` と呼びます。画像ノードは、プロンプトが最初に名指しした画像を編集します。

ワークフローの例（`example_workflows/` にあり、ComfyUI のテンプレートブラウザーでもこのパックの下に表示されます）：

| ファイル | 内容 |
|---|---|
| `h3_mac_check.json` | H3 Mac Check を実行 |
| `h3_text_to_video.json` | 高速パスでテキストから動画：上流のキツネのプロンプトと seed 43、エンジンの README が計測している動画 |
| `h3_keyframes_to_video.json` | 画像を作り、それで始まる動画を作る |
| `h3_voice_line.json` | 2 人の話者のセリフ音声 |
| `h3_lip_sync.json` | セリフ音声を作り、それにリップシンクした動画を作る |
| `h3_image.json` | テキストから画像を作り、その画像を編集する |

例の seed は固定なので、同じワークフローをもう一度キューに入れても何も再実行されません。

## 必要なもの

- 24 GB 以上のメモリを持つ Apple Silicon の Mac。エンジンとスキルは 24 GB の M6 と M5 Ultra で計測しています。
- エンジンとモデル用に約 185 GB の空きディスク：動画に約 117 GB、セリフ音声とリップシンクが使う参照パスにさらに約 68 GB。
- V3 ノード API（`comfy_api.latest`）を持つ新しめの ComfyUI。ComfyUI 0.49.0 でテストしています。

## インストール

別のエンジンバージョンをすでに使っている場合は、ComfyUI を起動する前に、その起動環境で別の絶対パスの `H3MAC_HOME` を
設定してください。setup はバージョンの合わない `$H3MAC_HOME/minimax-h3-mac` ディレクトリ（既定は `~/h3/minimax-h3-mac`）
を置き換えます。固定したスキルを検証するため、`H3_SKILL_DIR` は設定しないでください。

1. ComfyUI の 1 つ上のディレクトリで、[ノードのブランチ](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac)をクローンします。

   ```sh
   git clone --branch comfyui-mac --single-branch --depth 1 https://github.com/akari-sora/minimax-h3-mac.git ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac
   ```

   または `ComfyUI-MiniMax-H3-Mac.zip` か[ブランチの ZIP](https://github.com/akari-sora/minimax-h3-mac/archive/refs/heads/comfyui-mac.zip) を展開し、
   展開したフォルダーを `ComfyUI/custom_nodes/` に移して `ComfyUI-MiniMax-H3-Mac` という名前にします。その直下に `__init__.py` があれば正しい配置です。
2. ComfyUI を再起動し、そのフォルダーの `example_workflows/h3_mac_check.json` を開いてキューに入れます。最初の実行で
   スキル（約 2 MB）を取得し、すべてのファイルを `skill-manifest.sha256` と照合して `skill/` にインストールします。
   uv と Python 3.12 も取得することがあります。
3. [モデルのライセンスと利用規定](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
   を読み、同意できる場合だけ先へ進んでください（[義務の要約](#モデルのライセンス)）。setup は重みをダウンロードします。**H3 Mac Check** が表示する setup コマンドをターミナルで実行します。
   既定の場所なら、ComfyUI の 1 つ上のディレクトリで次を実行します

   ```
   sh ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac/skill/scripts/h3mac.sh setup
   ```

   - `uv` がなければ、固定した `uv`（sha256 を確認）を用意します。
   - スキルが固定したコミットのエンジンを取得し、スキルのパッチを当て、エンジンのすべてのファイルを確認します。
   - `uv sync --frozen` を実行し、固定したリビジョンでモデルをダウンロードします。
   - エンジンとモデルは `~/h3` に置きます（変えるには `H3MAC_HOME` を設定）。ノードがこのダウンロードを自分で始めることはありません。
4. スキルの setup がまだ用意しないファイルが 2 つあります：2 ステップの LoRA（約 1.4 GB）と、動画モデルの W8A8 の重み（setup が
   ダウンロードした重みから、この Mac で変換します）。これがないと、preview は 4 ステップのままで、**H3 Image** のジョブは断られます。
   setup のあとに 1 回実行します：

   ```sh
   H="${H3MAC_HOME:-$HOME/h3}"
   "$H/minimax-h3-mac/.venv/bin/hf" download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
     --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir "$H/models/pdmd/2nfe"
   "$H/minimax-h3-mac/.venv/bin/python" "$H/minimax-h3-mac/scripts/convert_int8_w8a8.py" \
     --transformer "$H/models/MiniMax-H3-MLX-Argus-Calibrated-INT8" --out "$H/models/H3-W8A8-hadamard"
   ```

そのあと H3 Mac Check をもう一度キューに入れてください。すべてのジョブの種類が OK になるはずです。

## ノードの動き

```
node inputs ──► output/h3mac/<kind>-<time>-<random>/
                  inputs/*.png, *.wav      (IMAGE → PNG, AUDIO → 16-bit WAV)
                  manifest.json            (one job, the skill's manifest format)
             ──► sh skill/scripts/h3mac.sh run manifest.json --confirmed --profile <preview|quality>
                  (planner → engine argv → MLX engine; progress lines → ComfyUI's progress bar)
             ──► out/results.json + out/<id>.mp4 / .wav / .png
             ──► VIDEO (from the file), AUDIO, IMAGE, info
```

- **メモリ。** エンジンは Mac のユニファイドメモリの大半を使います。ComfyUI 自身のアンロードは Mac ではほとんど解放しません。
  モデルを CPU 側に移すだけで、それは同じメモリだからです。大きな ComfyUI のモデルを読み込んでいるときは、H3 のジョブの前に
  ComfyUI の **Free model and node cache**（または `POST /free`）を実行してください。各ノードも最初に ComfyUI のモデルを
  アンロードして GPU キャッシュを空にします。`H3MAC_COMFY_KEEP_MODELS=1` でこれを省きます。
- **中断。** ComfyUI の中断はランナーを止め、ランナーはエンジンをきれいに止めます。
- **一度に 1 ジョブ。** スキルは GPU ロック（`H3MAC_HOME/run.lock`）を持ちます。Mac で別の H3 ジョブが動いているときは、
  ノードはロックを 1-2 秒ごとに確認しながら待ちます。
- **ComfyUI の終了**は、中断と同じように実行中のジョブを止めます。
- **エラー。** スキルが断ったりスキップしたりしたジョブは、スキル自身の理由付きでノードのエラーになります。スキルのメッセージ
  （理由、エラー、コンソールの進捗行）は中国語です。
- **コールドスタート。** ノードの実行 1 回が `h3mac.sh run` 1 回なので、エンジンはジョブごとに重みを読み込みます。スキルの
  複数ジョブ用ワーカー（続けてのセリフ音声、画像のバッチ）は、ノードの実行をまたいで引き継がれません。

### 環境変数

| 変数 | 既定値 | 効果 |
|---|---|---|
| `H3MAC_HOME` | `~/h3` | スキルがエンジン、モデル、キャッシュ、GPU ロックを置く場所 |
| `H3_SKILL_DIR` | `<pack>/skill` | 手元にあるスキルのフォルダーをそのまま使う（固定の確認なし） |
| `H3MAC_COMFY_KEEP_MODELS` | 未設定 | `1` で、H3 の実行中も ComfyUI のモデルを読み込んだままにする |

エンジンのバージョンごとに別の `H3MAC_HOME` を使ってください。設定してあれば、ノードが表示する setup コマンドにこの変数が
入ります。

## 速度

固定したエンジンのコミットの README に書かれた、ジョブごとのエンジンの時間です。ノードの実行では、スキル自身の処理と、
コールドスタートでの重みの読み込みが加わります。

| ジョブ | Apple M6、24 GB | Apple M5 Ultra |
|---|---|---|
| テキストから動画、864x480、5.17 秒、高速パス | 91.5 秒（標準の 4 ステップコマンド：441.3 秒） | 25.10 秒（標準 148.88 秒） |
| キーフレーム（I2VA / FL2VA）、768x448、5.17 秒、4 NFE | 392 秒 / 415 秒 | — |
| キーフレーム、864x480、5.17 秒、4 NFE、手順 4 の重みあり（各 1 回） | 最初のフレーム 244 秒 / 最初と最後 266 秒 | — |
| セリフ音声、5.1 秒（4 ビットの参照 DiT、ブロック常駐） | 15.45 秒 | 6.1 秒 |
| リップシンク、480x864、5 秒（W8A8 の参照 DiT） | 276.8 秒 | 53.7-56.7 秒 |
| 画像、1024x1024 | 27.4 秒 | 6.1 秒 |
| 画像、2048x2048 | 79.8 秒 | 17.4 秒 |

[キツネの計測](https://github.com/akari-sora/minimax-h3-mac/blob/v0.1.0/docs/fox-benchmark.md)（英語）は、コマンドごとに 3 回、ウォームキャッシュで実行した中央値です。2 ステップの設定は別の動画を生成します。ダッシュは、その Mac の数値がここにないことを示します。

## 既知の問題

既定の Ref2VA v0.1 アダプターは、リップシンクの動画で被写体を横に動かすことがあります。テキストから動画、キーフレーム、画像は別のパスを使います。セリフ音声は音声だけを残します。

## 固定（ピン）

`pin.json` はスキルを固定します：リポジトリ、1 つのコミット、すべてのファイルの sha256（`skill-manifest.sha256`）。
スキルはさらにエンジン（`mac/engine.json`）とモデルのリビジョンを固定します。新しいスキルのコミットに移るには：

```
python tools/pin_skill.py <full commit sha>
```

これは tarball をダウンロードし、`pin.json` と `skill-manifest.sha256` を書き換え、スキルが固定するエンジンのコミットを記録し、
README 内の固定コミットへのリンクを移します。そのあと、リリースの前にテストと、各種類の実際のジョブを 1 つずつ実行してください。

## テスト

```
python -m unittest discover -s tests        # runner, skill install and pin checks, voice-line prompts, media
H3_NET_TESTS=1 python -m unittest discover -s tests   # also downloads the pinned skill and verifies it
```

テストはスキルの代役（`tests/fake_skill`）を使います。同じコマンド、ファイル、進捗行を持ちますが、エンジンはありません。
`tests/e2e_comfy.py` は、その代役を使って実際の ComfyUI で、実際のフロントエンドからワークフローの例を実行します。すべての
ワークフロー、スキルの理由付きのエラー、中断を確認します。そのための ComfyUI の起動方法はファイルの docstring を見てください。
`tools/make_workflows.py` は実際のフロントエンドで `example_workflows/` を作り直します。

## ライセンス

GPL-3.0（`LICENSE` を参照）。このパックは ComfyUI の中で動き、GPL-3.0 のノード API を使います。スキル（MIT）、エンジン
（Apache-2.0）、モデルの重みはこのパックに含まれず、インストールまたは setup の時にそれぞれのライセンスのもとで取得します
（`NOTICE` を参照）。

### モデルのライセンス

重みは [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) に従います。以下は要約で、英語の全文が優先します。
このライセンスが権利を与えるのは Applicable Territory（適用地域）の中だけで、全世界から EU、英国、韓国、米国を除いた地域です。
これらの地域での使用はライセンスされていません。重みを実行する人や生成物を共有する人は、次の点に同意します。

- **地域と出力（第 I.3 条、第 V.4 条）：** 適用地域の外で MiniMax H3 Works やその出力を使用、複製、改変、配布、表示してはいけません。
- **商用製品での「MiniMax H3」表示（第 IV.2 条）、年間売上 2,000 万米ドル超（第 IV.1 条）：** MiniMax H3 または MiniMax H3 Works（派生モデルを含む）を使う商用の製品やサービスは、画面に「MiniMax H3」を目立つように表示します。商用の製品とサービスの年間売上が 2,000 万米ドル（または他の通貨での相当額）を超える場合は、別途、事前に MiniMax の書面による許可を得る必要があります（連絡先 api@minimax.io）。
- **使わせる相手（第 III.1 条、第 V.2 条）：** MiniMax H3 Works またはそれを含む製品やサービスを他者に使わせる前に、第 V 条と Exhibit A と少なくとも同等に保護的で強制力のある条件で、受領者または利用者のそれぞれを拘束し、その制限が適用されることを知らせます。MiniMax H3 Works を受け取る第三者と、関連する製品やサービスを使う第三者の全員に、このライセンス契約の写しを渡す必要があります。
- **他者が生成に使う製品やサービス（第 V.5 条）：** MiniMax H3 または派生モデルで出力を生成できる製品、サービス、Hosted Service を第三者に提供する場合は、提供を始める前と運用中を通じて、第 V 条または Exhibit A に違反するアクセス、使用、出力を防ぎ軽減するための、合理的で相応な技術的・組織的な安全対策を実施、維持、テストし、定期的に見直す必要があります。その対策を故意に無効にする、大きく弱める、回避を許すことはできません。違反の疑いを報告するための、合理的に利用しやすい窓口を維持する必要があります。善意の報告を受けたとき、または違反を実際に知ったときは、速やかに調査し、管理が及ぶ範囲で違反を止める、または軽減する合理的な措置を取る必要があります。
- **他者に渡すファイル（第 III.2 条、第 III.4 条）：** 変更したファイルには、変更したことを示す目立つ表示が必要です。第三者への配布（Hosted Services によるものを除く）には、次の文を入れた「NOTICE」テキストファイルを添える必要があります：「MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」
- **ほかのモデルの改良禁止（第 V.3 条）：** MiniMax H3 Works やその出力を、ほかの AI モデル（MiniMax H3 とその派生モデルを除く）の改良に使ってはいけません。
- **AI 生成の表示（利用規定 第 12 項）：** 公開の場で共有するコンテンツは、機械生成であることを明確かつ目立つように示します。
- **なりすまし禁止（利用規定 第 13 項）：** 本人の同意、許可、正当な権利なしに他人になりすましてはいけません。声の参照、セリフ音声、リップシンクでは、使う権利のある顔と声だけを使ってください。
