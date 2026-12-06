# kukkiri の LTX 重みを使う（`+modi`）

[kukkiri](https://github.com/treehog2/kukkiri) は、モザイク復元用に fine-tune した LTX-2.5 の
重み `kiyo-ltx-v1` を平文の safetensors で公開しています。
このフォークは公式リリースの LTX 重み（暗号化済み）を読めませんが、jasna の LTX 推論経路は
公開コードなので、この重みを jasna の形式に変換すれば `--restoration-model-name ltx` で動きます。
本書はその手順です。

重みそのものは jasna に含まれません。
LTX-2.x Community License の派生物なので、配布元から各自で取得してください
（[ライセンスと配布](#ライセンスと配布)）。

本書の内容は Linux x86-64（RTX 5080、16 GB）と Windows（RTX 5060 Ti、16 GB）で実行したものです。

## 必要なもの

| | |
| --- | --- |
| GPU | INT8 の LTX 経路が動く NVIDIA GPU。16 GB で確認。高速モード（4 章）は RTX 50 シリーズ。 |
| ディスク | 取得する重み 14.8 GB と、変換後の transformer 13.4 GB。VAE はハードリンクなので増えません。高速モードのファイルはさらに 7.7 GB、bf16 の base から変換する場合（5 章）は取得する重みがさらに 43.3 GB。 |
| jasna | このフォークの開発インストール（[Linux](building_linux.md)、[Windows](building_windows.md)）。ビルド済みの配布物（frozen build）では使えません（[既知の制限](#既知の制限)）。 |

## 1. 重みを取得する

配布元は <https://huggingface.co/treehog/kukkiri> の `ltx-v1/` で、認証は要りません。

```bash
mkdir -p ~/kukkiri-ltx-v1 && cd ~/kukkiri-ltx-v1
for n in transformer vae prompt; do
  curl -L -O https://huggingface.co/treehog/kukkiri/resolve/main/ltx-v1/kiyo-ltx-v1-$n.safetensors
done
sha256sum kiyo-ltx-v1-*.safetensors
```

Windows（PowerShell）では次のとおりです。
以下、Windows の例は重みを `D:\kukkiri-ltx-v1` に置いたものとして書きます。

```powershell
New-Item -ItemType Directory -Force D:\kukkiri-ltx-v1; cd D:\kukkiri-ltx-v1
foreach ($n in "transformer", "vae", "prompt") {
    curl.exe -L -O "https://huggingface.co/treehog/kukkiri/resolve/main/ltx-v1/kiyo-ltx-v1-$n.safetensors"
}
Get-FileHash kiyo-ltx-v1-*.safetensors -Algorithm SHA256
```

`curl` ではなく `curl.exe` と書きます（Windows PowerShell 5.1 の `curl` は別のコマンドの別名です）。
`Get-FileHash` は SHA-256 を大文字で表示します。

| ファイル | サイズ（バイト） | SHA-256 |
| --- | --- | --- |
| `kiyo-ltx-v1-transformer.safetensors` | 13,364,075,432 | `9712079e1b0ee20a9a47efbd0278cc4fb0eb7b88f9571e9d4d9fdfec70ccc94e` |
| `kiyo-ltx-v1-vae.safetensors` | 1,452,269,922 | `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d` |
| `kiyo-ltx-v1-prompt.safetensors` | 8,388,704 | `46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511` |

同じ場所にある `kiyo-ltx-v1-lora.safetensors` は、[bf16 の base から変換する](#5-bf16-の-base-から変換する)ときだけ使います。

## 2. 変換する

jasna の checkout で、jasna の venv から実行します。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-kukkiri
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-kukkiri
```

出力フォルダーには、jasna の 2-step モデル（`--restoration-model-name ltx`）のファイル名で次の 3 つができます。

| ファイル | 内容 |
| --- | --- |
| `ltx-restore-alpha2-distill2-int8.safetensors` | 変換した transformer。kukkiri のプロンプト埋め込みを `prompt_context` として持ち、サンプラーの設定をメタデータに持つ |
| `vae.safetensors` | kukkiri の VAE。ハードリンク、できなければコピー（Windows では、元の重みと出力先が別のドライブだとコピーになり、1.5 GB 増えます） |
| `vae-decoder-full.safetensors` | テンソルのない空のファイル。この VAE は調整済み decoder を使わないが、モデルフォルダーがこの名前を要求する |

スクリプトは最後に、変換が各層の出力に加える相対誤差の最大値を表示します。
0.014 前後なら正常です（Linux で 0.0142、Windows で 0.0144）。
RTX 5080 では 15 秒、RTX 5060 Ti では 40 秒で終わります。

### `0.12.4+modi` で変換したフォルダーを使う

upstream は v0.13.0 で、2-step モデルの transformer のファイル名を `alpha1` から `alpha2` に変えました。
`0.12.4+modi` 以前で変換したフォルダーには `ltx-restore-alpha1-distill2-*.safetensors` があり、`0.13.0+modi` はそのままでは見つけられません。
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

- **名前を変えずに `--ltx-previous-models` を付ける。** このオプションは 2-step と 4-step のモデルを `alpha1` のファイル名で探します（GUI では LTX の設定の同名のスイッチ）。`0.12.4+modi` のチェックアウトと同じフォルダーを使い分ける場合は、こちらが向いています。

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
（`--ltx-auto-split` とは併用できません。[changes_vs_upstream.md §3.4](changes_vs_upstream.md#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)。実測もそこにあります）。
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
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-restore
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-restore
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
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-kukkiri --quant nvfp4
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri --ltx-fast
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-kukkiri --quant nvfp4
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri --ltx-fast
```

スクリプトが表示する誤差は 0.10 前後になります（実測 0.1022）。4 bit の丸めは 8 bit よりずっと粗いためです。
NVFP4 になるのはブロックあたり 10 個の Linear（attention の射影と feed-forward）で、gate の射影は bf16 で保存します。upstream の NVFP4 ファイルと同じ構成です。
量子化は、ランタイムが活性に使うものと同じです（行の入力 16 個ごとに 1 つのスケール、最近接丸め）。データを使った較正はしていません。

ある GPU で NVFP4 を初めて実行すると、jasna はその GPU とモデルの速度テストを先に走らせます（RTX 5060 Ti で 42 秒）。2 回目からは走りません。

## 5. bf16 の base から変換する

kukkiri の transformer は、LTX-2.5 の distilled の transformer に kukkiri の復元 LoRA を結合し、INT8 に丸めたものです。
この 2 つのファイルから変換すれば、重みの丸めは 2 回ではなく 1 回で済みます。

| ファイル | サイズ | 入手先 |
| --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 42,018,190,584 バイト | <https://huggingface.co/Lightricks/LTX-2.5> の `diffusion_models/`。ライセンスに同意した Hugging Face のログインが要ります。`dev` ではなく `distilled` を取ります（サイズは同じです）。SHA-256 `31eb3cad89b9e54e99dd3baf286f70825ac4f6c660a70d9184d895be76d7bff4` |
| `kiyo-ltx-v1-lora.safetensors` | 1,308,756,832 バイト | kukkiri の `ltx-v1/`。ほかのファイルと同じ場所です。SHA-256 `806ea78fcfdd09db0623f5f8f009606be472cb383c51359aa7d732308c3b10ce` |

LoRA を kukkiri のほかのファイルと同じフォルダーに置き、base を `--base` で渡します。
VAE とプロンプトのファイルは、これまでどおりそのフォルダーから読みます。kukkiri の transformer は無くてもかまいません。

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-kukkiri \
    --base ~/ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-kukkiri `
    --base D:\ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

`--quant` ごとに 1 回ずつ実行します。
スクリプトは base の映像側だけを読み（音声側と connector は読み飛ばします）、LoRA の 480 モジュールを、メタデータにある強さ（1.0）で結合します。
フォルダーに kukkiri の transformer もあれば、結合した重みをそれと比べます。

```text
  fused LoRA modules: 480, scale 1
  against kukkiri's published transformer: linears differ by at most 0.0332 (its INT8 rounding), 786 of 786 other tensors identical
```

この大きさの差は、kukkiri の INT8 の丸めです。base を取り違える（`dev` のファイル）と、差が大きくなり、一致しないテンソルが出ます。

得られるものは小さいです。
INT8 では、層ごとの誤差はどちらの経路でも 0.0145 です（スクリプトは、量子化する元の重みに対する誤差を測ります）。2 つの INT8 ファイルの出力の差は、20 秒のクリップで PSNR 40.6 dB でした。
NVFP4 では、4 bit の丸め（0.10）が、避けられる INT8 の丸め（0.01 から 0.03）よりずっと大きいです。
どちらの経路でも、出力の設定タグに出所が入ります。例:
`"weights_source":"LTX-2.5 ltx-2.5-22b-distilled-transformer-bf16.safetensors + kukkiri kiyo-ltx-v1-lora.safetensors (bf16 + LoRA -> NVFP4)"`。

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

ランタイムの変更は次の 3 つで、upstream のモデルファイルを読むときの動作は変えません。

- **`position_fps`**（`jasna/ltx/sampler.py`、`jasna/ltx/transformer.py`）: モデルファイルのメタデータに `position_fps` があれば、時間位置をそのフレームレートで計算します。無ければ upstream と同じ 24 です。このキーはこのフォーク独自のものです。
- **設定タグ**（`jasna/settings_tag.py`、`jasna/ltx/model_files.py`）: 変換後のファイルは upstream の 2-step モデルのファイル名で置くので、出力に書く設定タグの `weights` だけでは upstream の重みと区別できません。変換器はメタデータ `converted_from` に出所を書き、ランタイムはそれがあればタグの `weights_release`（upstream のリリース名）の代わりに `weights_source` として書きます。例: `"weights_source":"kukkiri kiyo-ltx-v1-transformer.safetensors (plain int8 -> ConvRot int8)"`。
- **conv VAE**（`jasna/models/ltx_vae/conv_video_decoder.py`、`loader.py`）: VAE の config が `CausalVideoAutoencoder` のとき、encoder は既存のものを使い、decoder は ltx-core から移植した畳み込み decoder を使います。window 全体を 1 回で decode します。bf16 で動く GPU（SM 8.0 以降）では、encoder と同じく形を固定して `torch.compile` でコンパイルします。最初の decode にはコンパイルの時間が十数秒かかります（RTX 5080）。結果は torch のコンパイルのキャッシュに残るので、次の実行からは最初の decode が 2〜3 秒で済みます。fp32 で動く GPU（SM 8.0 より前）ではコンパイルしません。

## 状態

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
- **conv decoder は window を分割しません。** diffusion decoder にあるタイル分割と、メモリ不足時の再試行の対象外です。16 GB の GPU では 768 px の canvas でも足りましたが、それより小さい GPU では確認していません。
- **学習時と window の長さが違います。** kukkiri は 97 フレームのクリップで学習していますが、jasna は 121 フレームの window で処理します。静止画では破綻が見えませんでしたが、時間方向への影響は調べていません。
- **再量子化の誤差が乗ります。** 配布されている重みがすでに INT8 なので、変換後の重みは 2 回分の丸めを含みます。[bf16 の base から変換する](#5-bf16-の-base-から変換する)と、これを避けられます。

## ライセンスと配布

- `kiyo-ltx-v1` は LTX-2.x の派生物で、[LTX-2.x Community License](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1/NOTICE.md) に従います。変換後のファイルも同じです。
- 重みも変換後のファイルも、jasna のリポジトリや配布物には含めません。
- 変換スクリプトは、出力のメタデータに元のファイル名とライセンス名を書き込みます。
