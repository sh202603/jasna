# kukkiri の LTX 重みを使う（`+modi`）

[kukkiri](https://github.com/treehog2/kukkiri) は、モザイク復元用に fine-tune した LTX-2.5 の
重み `kiyo-ltx-v1`、`kiyo-ltx-v1.1`、`kiyo-ltx-v1.2` を平文の safetensors で公開しています。
このフォークは公式リリースの LTX 重み（暗号化済み）を読めませんが、jasna の LTX 推論経路は
公開コードなので、この重みを jasna の形式に変換すれば `--restoration-model-name ltx` で動きます。
本書はその手順です。

重みそのものは jasna に含まれません。
LTX-2.x Community License の派生物なので、配布元から各自で取得してください
（[ライセンスと配布](#ライセンスと配布)）。

本書の内容は Linux x86-64（RTX 5080、16 GB）と Windows（RTX 5060 Ti、16 GB）で実行したものです。
`kiyo-ltx-v1.2` は Linux と Windows で実行しています。Windows の出力も利用者の目視で問題なく、Linux と同等でした（[状態](#状態)）。

## 3 つのモデル

| | `kiyo-ltx-v1.2`、`kiyo-ltx-v1.1` | `kiyo-ltx-v1` |
| --- | --- | --- |
| 配布の形 | 復元 LoRA だけ（`ltx-v1.2/`、`ltx-v1.1/`）。kukkiri は読み込み時に、無改変の LTX-2.5 distilled の INT8 transformer（`shared/ltx-2.5-22b-distilled/`）へ結合する | 復元 LoRA を結合済みの INT8 transformer（`ltx-v1/`） |
| VAE とプロンプト埋め込み | `ltx-v1/` のファイルを使う | `ltx-v1/` |
| 変換のオプション | `--kiyo v1.2`、`--kiyo v1.1` | なし（既定） |

`kiyo-ltx-v1.1` は 2026-12-14 に kukkiri v0.17.0 とともに、`kiyo-ltx-v1.2` は 2026-12-17 に v0.19.0 とともに公開されました。
kukkiri の説明では、v1.1 はあいまいなモザイクで作り出すアーティファクト（手など）が v1 より減り、v1.2 は復元がより安定して、手や指を作り出すことがずっと少なくなっています。kukkiri が勧めているのは v1.2 です。
このフォークで 2 本の素材（480p と 1080p、各 30 秒）の出力を目視で比べた範囲では、v1.1 と v1 の大きな違いは見られませんでした。
v1.2 と v1.1 は 9 本の素材で比べ、大半は同等、一部の素材で違いが見えました（[状態](#状態)）。
見え方は素材や seed、好みで変わるので、本書ではモデルの優劣は付けません。手元の素材で比べて選んでください。
共有の transformer は、kukkiri が v1.1 以降の版で共通に使う土台です。
サンプラーの設定（2 step）、VAE、プロンプトは 3 つのモデルで同じで、jasna での速度と VRAM も同じでした（[状態](#状態)）。

以下、取得と変換のコマンドは v1.2 のものを書きます。
`kiyo-ltx-v1.1` では、コマンドの `v1.2` を `v1.1` に読み替えます（LoRA のフォルダーとファイルの名前、`--kiyo` の値）。
`kiyo-ltx-v1` を変換するときは、コマンドから `--kiyo v1.2` を外します。

## 必要なもの

| | |
| --- | --- |
| GPU | INT8 の LTX 経路が動く NVIDIA GPU。16 GB で確認。高速モード（4 章）は RTX 50 シリーズ。 |
| ディスク | 取得する重みは v1.2 と v1.1 がそれぞれ 16.1 GB、v1 が 14.8 GB。v1.2 と v1.1 は LoRA（1.3 GB）以外のファイルが共通なので、片方があれば、もう片方は 1.3 GB の追加で済みます（3 つ全部で 30.8 GB）。変換後の transformer はモデルごとに 13.4 GB。VAE はハードリンクなので増えません。高速モードのファイルはさらに 7.7 GB、bf16 の base から変換する場合（5 章）は取得する重みがさらに 43.3 GB。 |
| jasna | このフォークの開発インストール（[Linux](building_linux.md)、[Windows](building_windows.md)）。ビルド済みの配布物（frozen build）では使えません（[既知の制限](#既知の制限)）。 |

## 1. 重みを取得する

配布元は <https://huggingface.co/treehog/kukkiri> で、認証は要りません。
v1.2 は、3 つのフォルダーにある 4 ファイルを 1 つのフォルダーに取ります。

```bash
mkdir -p ~/kukkiri-ltx && cd ~/kukkiri-ltx
B=https://huggingface.co/treehog/kukkiri/resolve/main
curl -L -O $B/shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors
curl -L -O $B/ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors
curl -L -O $B/ltx-v1/kiyo-ltx-v1-vae.safetensors
curl -L -O $B/ltx-v1/kiyo-ltx-v1-prompt.safetensors
sha256sum *.safetensors
```

Windows（PowerShell）では次のとおりです。
以下、Windows の例は重みを `D:\kukkiri-ltx` に置いたものとして書きます。

```powershell
New-Item -ItemType Directory -Force D:\kukkiri-ltx; cd D:\kukkiri-ltx
$B = "https://huggingface.co/treehog/kukkiri/resolve/main"
curl.exe -L -O "$B/shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors"
curl.exe -L -O "$B/ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors"
curl.exe -L -O "$B/ltx-v1/kiyo-ltx-v1-vae.safetensors"
curl.exe -L -O "$B/ltx-v1/kiyo-ltx-v1-prompt.safetensors"
Get-FileHash *.safetensors -Algorithm SHA256
```

`curl` ではなく `curl.exe` と書きます（Windows PowerShell 5.1 の `curl` は別のコマンドの別名です）。
`Get-FileHash` は SHA-256 を大文字で表示します。

| ファイル | 使うモデル | サイズ（バイト） | SHA-256 |
| --- | --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-int8.safetensors` | v1.2、v1.1 | 13,364,075,432 | `43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09` |
| `kiyo-ltx-v1.2-lora.safetensors` | v1.2 | 1,308,756,368 | `78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4` |
| `kiyo-ltx-v1.1-lora.safetensors` | v1.1 | 1,308,756,368 | `607b75857810ce3fdcdf74947bb039f0ddcccbd72f9bfee5770e04e979795d57` |
| `kiyo-ltx-v1-vae.safetensors` | すべて | 1,452,269,922 | `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d` |
| `kiyo-ltx-v1-prompt.safetensors` | すべて | 8,388,704 | `46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511` |
| `kiyo-ltx-v1-transformer.safetensors` | v1 | 13,364,075,432 | `9712079e1b0ee20a9a47efbd0278cc4fb0eb7b88f9571e9d4d9fdfec70ccc94e` |

`kiyo-ltx-v1` を使うときは、`ltx-v1/` の `kiyo-ltx-v1-transformer.safetensors` を VAE、プロンプトと同じフォルダーに取ります（共有の transformer と、v1.1 や v1.2 の LoRA は要りません）。
モデルごとのファイルは名前が重ならないので、1 つのフォルダーに一緒に置けます。
本書の以前の版は、このフォルダーを `~/kukkiri-ltx-v1`（`D:\kukkiri-ltx-v1`）と書いていました。v1 を取得済みなら、そのフォルダーに共有の transformer と v1.2 の LoRA を足して、そのまま使えます。v1.1 を取得済みなら、足すのは v1.2 の LoRA だけです。

`ltx-v1/` にある `kiyo-ltx-v1-lora.safetensors` は、v1 を [bf16 の base から変換する](#5-bf16-の-base-から変換する)ときと、v1 で [LoRA の強さを変える](#lora-の強さを変える--lora-strength)ときだけ使います。

## 2. 変換する

jasna の checkout で、jasna の venv から実行します。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri
```

以下の例は、変換先を `model_weights/ltx-kukkiri` として書きます。
2 つ以上のモデルを変換するときは、変換先をモデルごとに分けます（例: `model_weights/ltx-kukkiri-v1.2`）。
transformer のファイル名が同じなので、同じフォルダーに変換すると上書きされます。

出力フォルダーには、jasna の 2-step モデル（`--restoration-model-name ltx`）のファイル名で次の 3 つができます。

| ファイル | 内容 |
| --- | --- |
| `ltx-restore-alpha2-distill2-int8.safetensors` | 変換した transformer。kukkiri のプロンプト埋め込みを `prompt_context` として持ち、サンプラーの設定をメタデータに持つ |
| `vae.safetensors` | kukkiri の VAE。ハードリンク、できなければコピー（Windows では、元の重みと出力先が別のドライブだとコピーになり、1.5 GB 増えます） |
| `vae-decoder-full.safetensors` | テンソルのない空のファイル。この VAE は調整済み decoder を使わないが、モデルフォルダーがこの名前を要求する |

v1.1 と v1.2 では、スクリプトは共有の transformer を逆量子化し、LoRA の 480 モジュールを `W + B·A` で足してから量子化します（表示は `fused LoRA modules: 480, scale 1`）。
kukkiri が読み込み時にしている結合と同じ式です。
この式で共有の transformer に v1 の LoRA を足すと、公開されている v1 の transformer と INT8 の丸めの範囲で一致しました（層ごとの相対差は最大 0.043、平均 0.017。LoRA が足す量は平均 0.09）。
LoRA の掛からないテンソルは、2 つの transformer でビット単位で同じでした。

スクリプトは最後に、変換が各層の出力に加える相対誤差の最大値を表示します。
0.014 前後なら正常です（v1.2 は Linux で 0.0143、Windows で 0.0144。v1.1 は Linux で 0.0143、Windows で 0.0144。v1 は Linux で 0.0142、Windows で 0.0144）。
RTX 5080 では 15 秒から 19 秒、RTX 5060 Ti では 40 秒（v1）で終わります。

### LoRA の強さを変える（`--lora-strength`）

`--lora-strength` は、復元 LoRA を足す強さです（既定 1.0）。
kukkiri の `--ltx-strength` に当たり、kukkiri は 0.7 から 1.2 を勧めています。
kukkiri の説明では、下げると作り出すディテールが減り、復元は弱くなります。

jasna は LoRA を変換時に結合するので、強さごとに変換し、変換先を分けます。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri-s08 --lora-strength 0.8
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri-s08 --lora-strength 0.8
```

v1 は transformer が LoRA を結合済みなので、`kiyo-ltx-v1-lora.safetensors` も要ります。スクリプトは 1 との差の分（0.8 なら -0.2）だけを足します。
1 以外の強さで変換したファイルは、出力の設定タグの `weights_source` に `LoRA strength 0.8` が入ります。
1 以外の強さでの画質は、jasna では確認していません。

### `0.12.4+modi` で変換したフォルダーを使う

upstream は v0.13.0 で、2-step モデルの transformer のファイル名を `alpha1` から `alpha2` に変えました。
`0.12.4+modi` 以前で変換したフォルダーには `ltx-restore-alpha1-distill2-*.safetensors` があり、`0.13.0+modi` 以降はそのままでは見つけられません。
中身は同じなので、変換し直す必要はありません。次のどちらかで使えます。

- **ファイル名を変える。** フォルダーの中で実行します。

  ```bash
  cd model_weights/ltx-kukkiri
  for f in ltx-restore-alpha1-distill2-*.safetensors; do mv "$f" "${f/alpha1/alpha2}"; done
  ```

  Windows（PowerShell）:

  ```powershell
  cd model_weights\ltx-kukkiri
  Get-ChildItem ltx-restore-alpha1-distill2-*.safetensors | Rename-Item -NewName { $_.Name -replace 'alpha1','alpha2' }
  ```

- **名前を変えずにモデル名 `ltx-v1` で読む。** `--restoration-model-name ltx-v1`（4-step は `ltx-4step-v1`）は、モデルを `alpha1` のファイル名で探します（GUI では**エキスパート**表示のモデル一覧の「標準画質 v1」）。`0.12.4+modi` のチェックアウトと同じフォルダーを使い分ける場合は、こちらが向いています。`0.13.0+modi` にあった `--ltx-previous-models` は、upstream が v0.13.1 でこのモデル名に置き換えました。

どちらもしないと、CLI は `the LTX model in <フォルダー> uses the file names of Jasna 0.12 ...` というエラーで止まり、この 2 つの方法を案内します。

## 3. 実行する

```bash
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri
```

Windows:

```powershell
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri
```

LTX の他のオプション（`--ltx-large-canvas`、`--ltx-overlap`、`--ltx-seed`、
`--secondary-restoration rtx-super-res` など）はそのまま使えます。
二次復元には `swiftvr-inline`、`swiftvr-distill`、`relayvsr` も選べます
（`--ltx-auto-split` は、指定が無ければ自動で無効になります。[changes_vs_upstream.md §3.4](changes_vs_upstream.md#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)。実測もそこにあります）。
`--ltx-fast` には NVFP4 のファイルが要ります（[高速モード（NVFP4）](#4-高速モードnvfp4)）。

**速度を出すには native block が要ります。**
transformer のブロックは、C++/CUDA の native block か、遅い torch.compile の経路のどちらかで走ります。
ログに `LTX native blocks off` の行が出ていれば、torch.compile の経路です。
Windows では、通常のシェルからは native block がビルドされないので、
[building_windows.md の 6.5 節](building_windows.md#65-オプション-ltx-の-native-block-を先にビルドする)で先にビルドしておきます（1〜2 分、1 回だけ）。
Linux では、`nvcc`、C++ コンパイラ、ninja があれば初回の実行時にビルドされます。
RTX 5060 Ti、高速モード、同梱のテストクリップでは、LTX の時間は native block で 41.4 秒、torch.compile の経路で 68.0 秒でした。

### GUI で使う

GUI にはモデルフォルダーを選ぶ欄がなく、LTX のモデルは `model_weights/ltx-restore/` から読みます。
変換の出力先をそこにするか、できた 3 ファイルをそこへ置いてください。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-restore
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-restore
```

Windows で、すでに `model_weights\ltx-kukkiri` へ変換してある場合は、変換し直さずに junction を張れます。
junction は管理者権限なしで作れます。

```powershell
cmd /c mklink /J model_weights\ltx-restore model_weights\ltx-kukkiri
```

外すときは `cmd /c rmdir model_weights\ltx-restore` です。junction だけが消え、変換したファイルは残ります。
`model_weights\ltx-restore` に別のモデルがすでにある場合は、消さずに改名して退避してから張ります。

GUI は、jasna の checkout で起動します（`.venv\Scripts\python -m jasna`、Linux は `.venv/bin/python -m jasna`）。
`model_weights` は起動したフォルダーのものが先に使われるので、別のフォルダーから起動すると、そこに `model_weights` があればそちらを読みます。

復元モデルで「LTX（標準画質）」（2-step）を選びます。
ほかの LTX の画質は、対応するファイルが無いので選んでも開始できません。
「高速モード」（NVFP4）は、NVFP4 のファイルをフォルダーに置けば開始できます（[高速モード（NVFP4）](#4-高速モードnvfp4)）。
VAE の encoder と decoder は「自動」のままにします。

開始する前に、「お試しモード（速度テスト）」がオフになっていることを確かめます。
`model_weights/ltx-restore/` にモデルのファイルが無いと、GUI はお試しモードをオンに固定します。
その実行は重みなしの速度テストで、出力は復元されません。
このとき、進捗の表示の末尾に `(trial)` が付きます。
kukkiri の重みで走っているときは `(trial)` が付かず、ログの `settings:` の行に `"weights_source":"kukkiri ..."` が出ます。

## 4. 高速モード（NVFP4）

`--ltx-fast` は transformer を NVFP4（重みも活性も 4 bit）で実行します。RTX 50 シリーズの GPU が要ります。
`--quant nvfp4` を付けると、そのためのファイル `ltx-restore-alpha2-distill2-nvfp4.safetensors`（7.7 GB）を INT8 のファイルの隣に書きます。
VAE のファイルは共通なので、1 つのフォルダーで両方を使えます。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri --quant nvfp4
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri --ltx-fast
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri --quant nvfp4
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri --ltx-fast
```

スクリプトが表示する誤差は 0.10 前後になります（実測は v1 で 0.1022、v1.1 で 0.0999、v1.2 で 0.0998）。4 bit の丸めは 8 bit よりずっと粗いためです。
NVFP4 になるのはブロックあたり 10 個の Linear（attention の射影と feed-forward）で、gate の射影は bf16 で保存します。upstream の NVFP4 ファイルと同じ構成です。
量子化は、ランタイムが活性に使うものと同じです（行の入力 16 個ごとに 1 つのスケール、最近接丸め）。データを使った較正はしていません。

ある GPU で NVFP4 を初めて実行すると、jasna はその GPU とモデルの速度テストを先に走らせます（RTX 5060 Ti で 42 秒）。2 回目からは走りません。

## 5. bf16 の base から変換する

kukkiri が配布している transformer は、どちらのモデルのものも INT8 に丸めてあります。
v1 のものは、LTX-2.5 の distilled の transformer に復元 LoRA を結合してから丸めたもの、v1.1 と v1.2 の共有の transformer は、同じ distilled の transformer をそのまま丸めたものです。
bf16 の transformer と LoRA から変換すれば、重みの丸めは 2 回ではなく 1 回で済みます。

| ファイル | サイズ | 入手先 |
| --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 42,018,190,584 バイト | <https://huggingface.co/Lightricks/LTX-2.5> の `diffusion_models/`。ライセンスに同意した Hugging Face のログインが要ります。`dev` ではなく `distilled` を取ります（サイズは同じです）。SHA-256 `31eb3cad89b9e54e99dd3baf286f70825ac4f6c660a70d9184d895be76d7bff4` |
| `kiyo-ltx-v1.2-lora.safetensors` | 1,308,756,368 バイト | v1.2 の LoRA（v1.1 では `kiyo-ltx-v1.1-lora.safetensors`）。[1 章](#1-重みを取得する)で取得したファイルです |
| `kiyo-ltx-v1-lora.safetensors` | 1,308,756,832 バイト | v1 の LoRA。kukkiri の `ltx-v1/` にあります。SHA-256 `806ea78fcfdd09db0623f5f8f009606be472cb383c51359aa7d732308c3b10ce` |

変換するモデルの LoRA を kukkiri のほかのファイルと同じフォルダーに置き、base を `--base` で渡します。
VAE とプロンプトのファイルは、これまでどおりそのフォルダーから読みます。kukkiri の transformer は無くてもかまいません。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri \
    --base ~/ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri `
    --base D:\ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

`--quant` ごとに 1 回ずつ実行します。
スクリプトは base の映像側だけを読み（音声側と connector は読み飛ばします）、LoRA の 480 モジュールを結合します。
強さは、v1 の LoRA ではメタデータにある 1.0、メタデータを持たない v1.1 と v1.2 の LoRA では 1 で、`--lora-strength` を付けるとその倍になります。
フォルダーに kukkiri の transformer もあれば、結合した重みをそれと比べます（v1.1 と v1.2 では、共有の transformer に LoRA を足したものと比べます）。次は v1 での表示です。

```text
  fused LoRA modules: 480, scale 1
  against kukkiri kiyo-ltx-v1-transformer.safetensors: linears differ by at most 0.0332 (its INT8 rounding), 786 of 786 other tensors identical
```

この大きさの差は、kukkiri の INT8 の丸めです。base を取り違える（`dev` のファイル）と、差が大きくなり、一致しないテンソルが出ます。

**v1.1 と v1.2 は、この経路を実物の base では実行していません**（確認は小さなテンソルでのテストだけです）。以下の数値は v1 のものです。

得られるものは小さいです。
INT8 では、層ごとの誤差はどちらの経路でも 0.0145 です（スクリプトは、量子化する元の重みに対する誤差を測ります）。2 つの INT8 ファイルの出力の差は、20 秒のクリップで PSNR 40.6 dB でした。
NVFP4 では、4 bit の丸め（0.10）が、避けられる INT8 の丸め（0.01 から 0.03）よりずっと大きいです。
どちらの経路でも、出力の設定タグに出所が入ります。例:
`"weights_source":"LTX-2.5 ltx-2.5-22b-distilled-transformer-bf16.safetensors + kukkiri kiyo-ltx-v1-lora.safetensors (bf16 + LoRA -> NVFP4)"`。

## 6. フレーム全体を復元する（`--ltx-full-frame`）

通常の LTX の処理は、検出器が見つけたモザイクだけを復元します。
`--ltx-full-frame` を付けると、検出を行わず、場面ごとにフレーム全体を元の解像度のまま LTX に渡し、すべての画素を LTX の出力で置き換えます。
ぼかしのように、検出器が拾わない加工が画面に掛かった動画のためのオプションです。CLI だけにあります。
考え方は kukkiri の `--full-frame` と同じですが、window の長さ、window のつなぎ方、seed は jasna のものなので、出力は kukkiri と画素単位では一致しません。

```bash
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri --ltx-full-frame
```

Windows:

```powershell
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri --ltx-full-frame
```

- **すべての画素が生成した画素に置き換わります。** 加工の無い部分（顔や背景）も描き直されます。出力は生成物で、元の内容を取り戻したものではありません。
- **フレームの大きさ**: フレームは縮小せず、下と右を補って LTX の canvas に載せます。1280x720 は 1280x736、960x720 は 1024x736、640x480 は 768x480 になります。補った部分は出力で切り落とすので、出力の解像度は入力と同じです。
- **720p を超える動画**: 1280x736 の canvas までは、16 GB の GPU で window を 1 回で encode、decode できます。それより大きい動画は、警告を出して処理を続けます。VRAM に window が 1 回で収まらない GPU では、encode と decode を 16 フレームずつに分けて計算し、VRAM に常駐させる transformer block も減らします。1920x1080 は 16 GB の GPU で最後まで処理でき、1 フレームあたりの時間は 1280x720 の約 3 倍でした（下の表）。1920x1080 を超える動画は実行していません。
- **VRAM の空きに合わせた分割**: window の encode と decode は、始める前に GPU の空きを見て、1 回で計算するか、時間方向に 16 フレームずつ分けて計算するかを選びます。1280x720 のフレーム全体は、window 1 つの decode に 8.6 GiB を使い、16 GB のカードでは余裕がわずかです。compose の間にほかのプログラム（ブラウザーなど）が VRAM を使って空きが減ると、その window から分けた計算に切り替えて処理を続けます（「既知の制限」の節）。分けても足りずに止まった場合は、同じコマンドをもう一度実行すると、保存済みの window を使って compose だけをやり直します。
- **場面の切り替わり**: 場面ごとに 1 本のトラックにします。window は場面をまたがないので、前の場面のフレームは混ざりません。
- **30 fps を超える動画**: 通常の LTX の処理と同じく、既定では 59.94 fps の動画を 29.97 fps に間引いて処理します（出力も 29.97 fps です）。
- **併用できないもの**: LTX 以外の復元モデル、`--secondary-restoration`、`--ltx-large-canvas`、`--segments auto`、`--upscale-order before`、VR の動画（左右 2 画面）。どれもエラーで止まります。`--segments` の範囲指定は使えます。
- **`--ltx-auto-split`**: 指定が無ければ `0` になります。`0` より大きい値を明示するとエラーです。
- **検出器は使いません。** LTX だけのジョブでは検出器を読み込まず、`--min-detection-duration` などの検出の設定は効きません。
- **速度テスト**: 長い動画（2090 フレーム以上）を初めて処理するとき、jasna は LTX の速度テストを先に走らせます。フレーム全体の復元は canvas の大きさごとに別の記録を持つので、通常の実行の記録があっても、その大きさで最初の 1 回は走ります（960x720 で 26 秒）。通常の実行の記録は書き換えません。
- **`--upscale`（復元の後の拡大）、`--frame-generation`、diffusion VAE、`--ltx-trial`** との組み合わせは、止めていませんが実行していません。`--ltx-fast`（NVFP4）との組み合わせは、Windows（RTX 5080、2026-12-31）で 1280x720 の 663 フレームが 87 から 88 秒で完走しました（denoise 3.53 秒 / window-step、48 ブロックすべてが常駐）。Linux では実行していません。

**時間と VRAM**（Linux、RTX 5080 16 GB、`kiyo-ltx-v1.2` の INT8、2026-12-20。30,509 フレームと 1920x1080 の行は 2026-12-30）:

| 入力 | canvas | フレーム数（window） | 全体の時間 | encode（秒 / window） | denoise（秒 / window-step） | decode（秒 / window） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1280x720、30 fps | 1280x736 | 663（7） | 95 から 99 秒 | 1.78 | 4.33 | 2.66 |
| 1280x720、30 fps | 1280x736 | 1296（13） | 175 秒 | 1.78 | 4.35 | 2.63 |
| 1280x720、59.94 fps（1529 フレームを 765 に間引き） | 1280x736 | 765（8） | 106 秒 | 1.77 | 4.31 | 2.62 |
| 960x720、30 fps、場面の切り替わり 10 | 1024x736 | 2869（34） | 315 秒（速度テストの 26 秒を含む） | 1.41 | 3.13 | 2.09 |
| 640x480、24 fps | 768x480 | 359（4） | 24 秒 | 0.69 | 1.20 | 1.04 |
| 1280x720、30 fps、17 分 | 1280x736 | 30,509（295） | 3,904 秒 | 1.77 | 4.36 | 2.64 |
| 1920x1080、30 fps | 1920x1088 | 602（6） | 250 秒 | 5.47 | 14.68 | 7.12 |
| 1920x1080、30 fps、17 分 | 1920x1088 | 31,446（303） | 13,066 秒（速度テストの 100 秒を含む） | 5.51 | 15.00 | 7.14 |

512 px の canvas の denoise は 0.82 秒 / window-step なので、1280x720 のフレーム全体は 1 window あたり約 5 倍の時間が掛かります。
カード全体の VRAM の最大（jasna のログの値）は 13.8 から 15.5 GB で、カードの総量（15.5 GB）にほぼ達します。
48 ブロック中 38 から 41 ブロックが常駐しました。
メモリ不足のエラーと確保のやり直しは出ていません。

1920x1080 の 2 行では、全 window の encode と decode が 16 フレームずつの分割になり、48 ブロック中 32 ブロックが常駐しました。
プロセスの VRAM の最大は 14.2 GiB、カード全体の最大は 15.9 GiB です。
31,446 フレームの実行では、window の encode の確保が 1 回断られ、16 フレームずつのやり直しで続きました。
1 フレームあたりの時間は 0.42 秒で、1280x720 の 17 分の動画（0.13 秒）の約 3.2 倍です。

**Windows**（RTX 5080 16 GB、ドライバ 621.47、`kiyo-ltx-v1.2` の INT8、2026-12-31）でも、1280x720 の 663 フレームと 1920x1080 の 602 フレームを実行しました。

| 入力 | canvas | フレーム数（window） | 全体の時間 | encode（秒 / window） | denoise（秒 / window-step） | decode（秒 / window） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1280x720 | 1280x736 | 663（7） | 98 秒 | 1.71 | 4.28 | 2.68 |
| 1920x1080、30 fps | 1920x1088 | 602（6） | 267 から 271 秒 | 5.30 | 16.1 | 7.15 |

1280x720 は window を 1 回で encode、decode し、48 ブロック中 41 から 43 ブロックが常駐しました。
1920x1080 は全 window の encode と decode が 16 フレームずつの分割になり、35 ブロックが常駐しました。
window あたりの時間は、1920x1080 の denoise を除いて、Linux の値との差が 4% 以内でした。
1920x1080 の denoise は Linux より約 1 割長く（16.1 秒対 14.7 秒）、原因は確かめていません。
共有 GPU メモリへの退避で起きるような大きな速度の低下は、どの実行にも見えませんでした。
カード全体の VRAM の最大（jasna のログの値）は 15.5 から 15.9 GiB で、カードの総量（15.9 GiB）に達した実行があります。
メモリ不足のエラーと確保のやり直しは出ていません。

## 変換の中身

kukkiri の transformer は、テンソルの構成が jasna の LTX モデルファイルと同じです（48 ブロックと top の層）。
違いは次の 5 点で、変換スクリプトと、ランタイムの 2 つの変更がそれを埋めます。

| 項目 | kukkiri | jasna（upstream のモデル） | 対応 |
| --- | --- | --- | --- |
| キー名 | `model.diffusion_model.transformer_blocks.N.*` | `blocks.N.*` | 変換時に改名 |
| INT8 の形式 | 行ごとの scale を持つ素の INT8 | ConvRot W8A8（入力方向に Hadamard 回転した重みの INT8） | 変換時に逆量子化、回転、再量子化 |
| プロンプト埋め込み | 別ファイルの `video_encoding` | transformer ファイル内の `prompt_context` | 変換時に埋め込む |
| 時間位置のフレームレート | 30 | 24 | メタデータ `position_fps` に書き、ランタイムが読む |
| VAE | LTX-2.5 の conv VAE（`CausalVideoAutoencoder`） | diffusion VAE（`CausalDiffusionVAE`） | ランタイムに conv decoder を追加 |

サンプラーの設定は kukkiri の `ltx.py` のものです（sigmas 1.0 / 0.725 / 0.0 の 2 step、CFG なし、STG なし）。
jasna はこれをモデルファイルのメタデータから読むので、変換時に書き込むだけで済みます。

v1.1 と v1.2 では、これに LoRA の結合が加わります。
LoRA のファイルは、48 ブロックそれぞれの 10 個の Linear（attention の射影と feed-forward）に `lora_A` と `lora_B`（rank 128、bf16）を持ち、メタデータはありません。
スクリプトは、共有の transformer の重みを逆量子化し、`B·A` を足してから、上の表のとおりに量子化します。
gate の射影には LoRA が掛からず、共有の transformer のままです。

ランタイムの変更は次の 3 つで、upstream のモデルファイルを読むときの動作は変えません。

- **`position_fps`**（`jasna/ltx/sampler.py`、`jasna/ltx/transformer.py`）: モデルファイルのメタデータに `position_fps` があれば、時間位置をそのフレームレートで計算します。無ければ upstream と同じ 24 です。このキーはこのフォーク独自のものです。
- **設定タグ**（`jasna/settings_tag.py`、`jasna/ltx/model_files.py`）: 変換後のファイルは upstream の 2-step モデルのファイル名で置くので、出力に書く設定タグの `weights` だけでは upstream の重みと区別できません。変換器はメタデータ `converted_from` に出所を書き、ランタイムはそれがあればタグの `weights_release`（upstream のリリース名）の代わりに `weights_source` として書きます。例: v1 は `"weights_source":"kukkiri kiyo-ltx-v1-transformer.safetensors (plain int8 -> ConvRot int8)"`、v1.1 は `"weights_source":"kukkiri ltx-2.5-22b-distilled-transformer-int8.safetensors + kiyo-ltx-v1.1-lora.safetensors (plain int8 + LoRA -> ConvRot int8)"`（v1.2 では LoRA のファイル名が `kiyo-ltx-v1.2-lora.safetensors` になります）。
- **conv VAE**（`jasna/models/ltx_vae/conv_video_decoder.py`、`loader.py`）: VAE の config が `CausalVideoAutoencoder` のとき、encoder は既存のものを使い、decoder は ltx-core から移植した畳み込み decoder を使います。GPU の空きが足りるときは window 全体を 1 回で decode し、足りないときは時間方向に分けて decode します（「既知の制限」の節）。bf16 で動く GPU（SM 8.0 以降）では、encoder と同じく形を固定して `torch.compile` でコンパイルします。最初の decode にはコンパイルの時間が十数秒かかります（RTX 5080）。結果は torch のコンパイルのキャッシュに残るので、次の実行からは最初の decode が 2〜3 秒で済みます。fp32 で動く GPU（SM 8.0 より前）ではコンパイルしません。分けた decode はコンパイルしません。

## 状態

- **フレーム全体の復元（`--ltx-full-frame`）**（Linux、RTX 5080、2026-12-20、v0.13.2 ベース、`kiyo-ltx-v1.2`）: 480p と 720p の 6 本（24 から 59.94 fps、359 から 2869 フレーム）が完走し、フレーム数は期待どおりでした。時間と VRAM は [6 節](#6-フレーム全体を復元する--ltx-full-frame)の表にあります。`--segments` の範囲指定（1 範囲と 2 範囲）も完走しました。利用者は、製品コードにする前の試作の出力 9 本を、kukkiri 本体（Windows、`kiyo-ltx-v1.1`、`--full-frame`）の出力と目視で比べ、同等の水準でした。製品コードは試作と同じ計画を作り、1 本を続けて実行した組では出力の全フレームがビット単位で一致しました（ほかの組の差は輝度の PSNR で平均 43.8 から 49.9 dB で、同じコードを繰り返し実行したときの差と同じ水準です）。`kiyo-ltx-v1.1` の試作の出力では、2 本の素材で kukkiri 本体の出力との違いが目視で見えており、理由は調べている途中です。オプションを付けない実行は、LTX を使わない 3 構成の出力が変更の前とビット単位で一致しました。
- **フレーム全体の復元（`--ltx-full-frame`）の Windows**（RTX 5080、ドライバ 621.47、2026-12-31、v0.13.2 ベース、`kiyo-ltx-v1.2`）: 1280x720 の 2 本（360 と 663 フレーム）と 1920x1080 の 1 本（602 フレーム）が完走し、フレーム数と音声のパケット数は入力と一致しました。時間は [6 節](#6-フレーム全体を復元する--ltx-full-frame)にあります。1920x1080 は全 window が 16 フレームずつの encode と decode になりました。`--segments` の範囲指定と `--ltx-fast` も完走しました。通常の LTX のジョブ（512 px と 768 px の canvas）は、分割の変更の前のコードと encode、denoise、decode の時間が 2% 以内で一致し、出力の差は輝度の PSNR で 46.7 と 49.9 dB でした。出力は利用者の目視で問題なく、Linux と同等でした。RTX 5060 Ti では実行していません。
- **Linux**（RTX 5080、2026-12-17、v0.13.1 ベース、`kiyo-ltx-v1.2`）: 変換は INT8 が誤差 0.0143 で 19 秒、NVFP4 が 0.0998 で 12 秒でした。次の項目の v1.1 と同じ 2 本の素材と 7 構成が完走し、フレーム数は入力と一致しました。denoise（512 px で 0.82 秒 / window-step、768 px で 2.27 秒、`--ltx-fast` で 0.59 秒）と decode（0.74 秒 / window と 1.67 秒）の時間は v1.1 と同じです。カード全体の VRAM の最大（jasna のログの値）は、INT8 で 13.7 から 14.2 GB、`--ltx-fast` で 10.7 GB でした。v1.1 の出力との差は、輝度の PSNR で 42.5 から 45.8 dB でした（v1.1 を 2 回実行したときの差は 46.7 と 50.2 dB）。出力の設定タグには v1.2 の `weights_source` が入りました。
- **v1.2 と v1.1 の比較**（Linux、RTX 5080、2026-12-17）: 480p から 4K の 9 本（20 から 34 秒、512 px、`--ltx-auto-split 0`）を両方で処理し、復元された領域を数値で比べました。違いの大きさを見る指標で、画質の優劣を示すものではありません。v1.1 を 100 とすると、v1.2 は質感が 98 から 106、輪郭の強さが 98 から 112、ちらつきが 99 から 106 でした。v1.1 の seed を変えたときは、順に 100 から 102、100 から 103、100 から 102 です。利用者が 9 本の出力を、どちらのモデルかを伏せて左右に並べて見比べたところ（59.94 fps の 2 本は既定どおり 29.97 fps に間引いたもの）、7 本は同等で、2 本では細部の描画や質感の時間変化に違いが見えました。seed は 1 つだけなので、モデルの差か seed による揺れかは分けていません。
- **Windows**（RTX 5060 Ti、2026-12-17、v0.13.1 ベース、`kiyo-ltx-v1.2`）: 変換は INT8 が誤差 0.0144 で 48 秒、NVFP4 が 0.1021 で 35 秒でした。v1.1 の Windows の項目と同じ 2 本の素材と 6 構成（480p で 512 px、`--secondary-restoration relayvsr`、`--ltx-fast`、1080p で 512 px、768 px（`--ltx-large-canvas`）、`--secondary-restoration rtx-super-res`）が完走し、フレーム数は入力と一致しました。denoise（512 px で 1.87 から 1.89 秒 / window-step、768 px で 5.30 秒、`--ltx-fast` で 1.48 秒）と decode（1.80 から 1.86 秒 / window、768 px で 3.98 秒）の時間は v1.1 と同じです。カード全体の VRAM の最大は 10.6 から 14.4 GB でした。v1.1 の出力との差は、輝度の PSNR で 42.4 から 45.7 dB でした。出力の設定タグには v1.2 の `weights_source` が入りました。出力は利用者の目視で問題なく、Linux と同等でした（v1.1 との優劣は比べていません）。
- **Linux**（RTX 5080、2026-12-14、v0.13.1 ベース、`kiyo-ltx-v1.1`）: 変換は INT8 が誤差 0.0143 で 19 秒、NVFP4 が 0.0999 で 15 秒でした。480p の 30 秒素材（890 フレーム）は 512 px、`--ltx-auto-split 0`、`--secondary-restoration relayvsr`、`--ltx-fast` の 4 通り、1080p の 30 秒素材（899 フレーム）は 512 px、768 px（`--ltx-large-canvas`）、`--secondary-restoration rtx-super-res` の 3 通りで完走し、フレーム数は入力と一致しました（どれも 9 window）。512 px で denoise は 0.81 秒 / window-step、decode は 0.74 秒 / window（768 px は 2.26 秒と 1.65 秒、`--ltx-fast` の denoise は 0.59 秒）で、同じ日の v1 の実行と同じです。カード全体の VRAM の最大も同じ水準でした（INT8 は 13.7 から 14.4 GB、`--ltx-fast` は 10.5 GB）。同じ素材と設定での v1 の出力との差は、輝度の PSNR で 42.7 から 45.7 dB でした（v1 を 2 回実行したときの差は 46 から 50 dB）。`--lora-strength 0.8` で変換したモデルも 480p の素材で完走し、強さ 1 の出力との差は 輝度の PSNR で 46.1 dB でした。v1.1 の出力は、利用者が同じ素材の v1 の出力と目視で比べ、この 2 本の素材では大きな違いはありませんでした。
- **Windows**（RTX 5060 Ti、2026-12-14、v0.13.1 ベース、`kiyo-ltx-v1.1`）: 変換は INT8 が誤差 0.0144 で 36 秒、NVFP4 が 0.1023 で 26 秒でした。480p の 30 秒素材（890 フレーム）は 512 px、`--secondary-restoration relayvsr`、`--ltx-fast` の 3 通り、1080p の 30 秒素材（899 フレーム）は 512 px、768 px（`--ltx-large-canvas`）、`--secondary-restoration rtx-super-res` の 3 通りで完走し、フレーム数は入力と一致しました。実行時間は 81 秒から 171 秒、カード全体の VRAM の最大は 11.9 から 14.5 GB です。出力の設定タグには v1.1 の `weights_source` が入りました。利用者が同じ素材の v1 の出力と目視で比べ、この素材では同等の水準でした。
- **Linux**（RTX 5080、2026-11-27、v0.12.4 ベース）: 同梱のテストクリップ（1080p、30 fps、10 秒）と、crop が 512 px を超える 1080p の 30 秒素材（899 フレーム、9 window）が完走し、フレーム数は入力と一致しました。30 秒素材の LTX 部分は、既定の 512 px canvas で 40 秒（denoise 0.85 秒 / window-step、decode 0.99 秒 / window）、`--ltx-large-canvas` の 768 px で 102 秒（同 2.37 秒、2.35 秒）でした。VRAM の最大はどちらも 13.3 GB です。LTX は空いている VRAM をブロックの常駐に使うので（48 ブロック中 37）、この値は必要量ではありません。
- **upstream 形式のモデルへの影響なし**: 自前学習のモデル（diffusion VAE）を、この変更の前後のコードで同じ条件で実行した出力は、ビット単位で一致しました。
- **Windows**（RTX 5060 Ti、2026-11-27、v0.12.3 ベース）: 480p から 1080p、24 から 59.94 fps の 8 本（10 秒から 355 秒）が完走し、フレーム数と長さは入力と一致しました。denoise は 1 step 約 2.05 秒でした。利用者の目視では、自前の IC-LoRA モデルよりよく復元できていました。
- **Windows**（RTX 5060 Ti、2026-11-27、v0.12.4 ベース）: 変換は誤差 0.0144、40 秒。同梱のテストクリップが 512 px、768 px（`--ltx-large-canvas`）、`--secondary-restoration rtx-super-res` 併用の 3 通りで完走しました（300 フレーム）。denoise は 512 px で 2.04 秒 / window-step、768 px で 5.65 秒、decode は 2.43 秒 / window と 5.72 秒です。カード全体の VRAM の最大は 512 px で 13.3 GB、768 px で 15.5 GB でした（ほかのアプリの約 2.5 GB を含みます）。GUI では、画面を操作して 1080p の 6242 フレーム（56 window）を RTX Super Res 併用で処理し、LTX 部分は 541 秒でした。出力の設定タグに `weights_source` が入り、利用者の目視で合格しました。
- **Windows**（RTX 5060 Ti、2026-11-28）: `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr` を併用した実行も 512 px で完走しました（30 秒素材 2 本）。`swiftvr-distill` は 768 px でも完走しました。実測は [changes_vs_upstream.md の 3.4](changes_vs_upstream.md#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr) にあります。
- **Windows**（RTX 5060 Ti、2026-12-02、NVFP4 と bf16 の base）: `--ltx-fast` が、同梱のテストクリップと 720p の 20 秒素材（602 フレーム、21 window）で完走しました。kukkiri の INT8 の transformer から変換したファイルと、bf16 の base と LoRA から変換したファイルの両方です。denoise は 1.67 から 1.72 秒 / window-step で、INT8 は 2.05 から 2.11 秒でした。48 ブロックがすべて常駐し（INT8 は 34 から 36）、VRAM の最大は 10.4 GB です（INT8 は 12.5 から 12.9 GB）。20 秒素材の LTX 部分は 165 秒で、INT8 は 187 から 191 秒でした。復元された領域で、NVFP4 の出力と INT8 の出力の PSNR は平均 33.8 dB（最も低いフレームで 29.1 dB）です。利用者は目視で NVFP4 の出力を許容できると判断し、INT8 から変換したファイルと bf16 の base から変換したファイルの出力に違いを見分けられませんでした。Linux では 2026-12-03 の計測（次の項）で実行しました。
- **Linux**（RTX 5080、2026-12-03、conv decoder のコンパイル）: 1080p、59.94 fps の 6242 フレーム（56 window、512 px）を `--ltx-fast` で、変更の前後に同じ条件で処理しました。コンパイルのキャッシュがある状態で、decode は 0.99 秒 / window から 0.74 秒 / window に、compose 段は 66.4 秒から 53.4 秒に、LTX 部分は 177.6 秒から 163.0 秒に縮みました。キャッシュの無い最初の実行は、コンパイルの約 13.5 秒が compose 段に加わり、LTX 部分は 176.2 秒でした。VRAM の最大は 10.4 GB で変わらず（denoise 段で出るため）、compose 段の最大は 0.9 GB 減りました。出力は前後とも実行ごとにビット単位で一致し、前後の差は Y の PSNR でフレーム全体 53.7 dB（最も低いフレームで 50.2 dB）です。利用者の目視で違いは問題になりませんでした。
- **diffusion VAE との互換**: kukkiri の transformer の出力は、LTX-2.5 の diffusion VAE でも decode できました。同じクリップで conv decoder の出力との PSNR は 45 dB、所要時間は同じでした（conv decoder をコンパイルする前の比較です）。モデルフォルダーの `vae.safetensors` と `vae-decoder-full.safetensors` を diffusion VAE のものに置き換えると、この経路になります。画質の優劣は比べていません。
- テスト: `tests/test_ltx_position_fps_modi.py`, `test_ltx_conv_vae_modi.py`, `test_convert_kukkiri_ltx_modi.py`, `test_settings_tag_modi.py`。

## 既知の制限

- **frozen build では使えません。** 平文のモデルファイルを読むのは開発インストールだけです。
- **NVFP4 のファイルは、較正なしの最近接丸めで作ります。** upstream が NVFP4 のファイルをどう作っているかは公開されていないので、ここでの `--ltx-fast` の画質から upstream のものは推し量れません。
- **conv decoder にタイル分割はありません。** 空間方向には分けず、時間方向にだけ分けます。decode の前に GPU の空きを見て、window 全体の decode が収まる見積もり（出力の 1 フレームの 1 画素あたり 85 B）なら 1 回で decode し、収まらなければ層ごとに 16 フレームずつ計算します。16 フレームずつでも収まらない見積もりのときは 8、4、2 フレームへ減らします。GPU が確保を断ったときも、同じ順に減らしてやり直します。2 フレームでも足りなければ、メモリ不足のエラーで止まります。
  - 画素は 1 回の decode と丸めの範囲で一致します。1280x736 の window（bf16）では、コンパイルなしの 1 回の decode との差が 58 から 59 dB、最大 2 階調でした。コンパイルした decode とコンパイルなしの decode の差は 54.8 dB、最大 3 階調です。
  - 121 フレームの window の decode が使うメモリの最大（重みの 0.8 GiB を除く）と時間は、次のとおりです（RTX 5080）。

    | canvas | 1 回 | 16 フレームずつ | 8 フレームずつ | 2 フレームずつ |
    | --- | ---: | ---: | ---: | ---: |
    | 1280x736 | 8.6 GiB、2.5 秒 | 3.0 GiB、3.1 秒 | 2.5 GiB、3.3 秒 | 2.0 GiB、4.4 秒 |
    | 1920x1088 | 16 GB の GPU には収まらない | 6.7 GiB、7.0 秒 | 5.5 GiB、7.4 秒 | 4.5 GiB、10.2 秒 |

  - 一度断られると、空きがそのときより増えるまで、同じ大きさの window は初めから分けて decode します。
  - 確認は Linux（RTX 5080）で行いました。16 GB の GPU では 768 px の canvas と 1280x736 の canvas が 1 回の decode で足り、1920x1088 の canvas は全 window が 16 フレームずつの decode になりました。1280x736 の canvas で、compose の開始時に別のプロセスが VRAM を 2.9 GiB 取った場合は、最初の window の 1 回の decode が断られ、その window から 16 フレームずつの decode に切り替わって完走しました（13 window、1 window 3.2 秒）。16 GB より小さい GPU では確認していません。
  - Windows（RTX 5080、2026-12-31）でも、768 px の canvas と 1280x736 の canvas は 1 回の encode と decode で足り、1920x1088 の canvas は全 window が 16 フレームずつの encode と decode になりました。1280x736 の canvas で、compose の開始時に別のプロセスが VRAM を 2.9 GiB 取った場合は、1 回の decode は断られず、時間も変わりませんでした（7 window、1 window 2.8 秒）。decode の前に jasna が読んだカード全体の空きは 13.1 から 13.6 GiB で、別のプロセスが無い実行と同じでした（そのプロセスだけを動かすと、カード全体の使用量は 2.9 GiB 増えます）。
- **window の encode も、VRAM の空きに合わせて分けます**（`jasna/models/ltx_vae/window_encode_modi.py`）。encode の前に GPU の空きを見て、window 全体の encode が収まる見積もり（640 MiB と、入力の 1 フレームの 1 画素あたり 63 B）なら 1 回で encode し、収まらなければ 16 フレームずつ encode します（encoder は前のフレームだけを参照するので、前の塊の最後の 2 フレームを各層で引き継ぎます）。GPU が確保を断ったときは、16、8 フレームへ減らしてやり直します。LTX の処理全体に効きますが、512 px と 768 px の canvas の window は見積もりが 2.5 GiB と 4.8 GiB なので、空きがそれより少ないときだけ分かれます。
  - 121 フレームの window の encode が使うメモリの最大（重みを除く）と時間は、1280x736 で 1 回が 6.4 GiB、1.8 秒、16 フレームずつが 2.3 GiB、2.5 秒、1920x1088 で 16 フレームずつが 5.1 GiB、5.5 秒です（RTX 5080）。
  - 1280x736 の window で、16 フレームずつの encode とコンパイルした 1 回の encode の latent の差は、平均 0.005 でした（latent の二乗平均平方根は 0.97）。この差はコンパイルの有無によるものです。コンパイルしない 1 回の encode と比べると、コンパイルした 1 回の encode の差は平均 0.005、16 フレームずつの encode の差は平均 0.0003 でした。
  - fp32 で動く GPU の encoder と、CUDA 以外のデバイスは、これまでどおりです。
- **学習時と window の長さが違います。** kukkiri は 97 フレームのクリップで学習していますが、jasna は 121 フレームの window で処理します。静止画では破綻が見えませんでしたが、時間方向への影響は調べていません。
- **再量子化の誤差が乗ります。** 配布されている重みがすでに INT8 なので、変換後の重みは 2 回分の丸めを含みます。[bf16 の base から変換する](#5-bf16-の-base-から変換する)と、これを避けられます。

## ライセンスと配布

- `kiyo-ltx-v1`、`kiyo-ltx-v1.1`、`kiyo-ltx-v1.2` と、共有の transformer は LTX-2.x の派生物で、LTX-2.x Community License に従います（配布元の告知: [ltx-v1](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1/NOTICE.md)、[ltx-v1.1](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1.1/NOTICE.md)、[ltx-v1.2](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1.2/NOTICE.md)、[shared/ltx-2.5-22b-distilled](https://huggingface.co/treehog/kukkiri/blob/main/shared/ltx-2.5-22b-distilled/NOTICE.md)）。変換後のファイルも同じです。
- 重みも変換後のファイルも、jasna のリポジトリや配布物には含めません。
- 変換スクリプトは、出力のメタデータに元のファイル名とライセンス名を書き込みます。
