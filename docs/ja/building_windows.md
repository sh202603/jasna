# Building Jasna for Windows

Windows で Jasna のセットアップを行い、**ソースから実行**する手順です。

> **ブランチとベース。** 本ガイドは `0.13.2+modi`（upstream `187a28a1` = v0.13.2 タグ）の手順です。GPU スタックのピンは upstream のものです（版は [5.3 節](#53-jasna-本体のインストール)）。upstream に加えている変更とその理由は [changes_vs_upstream.md](changes_vs_upstream.md) にあります。
>
> **検証。** `0.13.2+modi` は Windows 11（RTX 5060 Ti、ドライバ 621.40、2026-12-20。`0.13.1+modi` からの更新）と Linux（2026-12-20）で検証済みです。新しい作業フォルダーでの手順（S2〜S8）と 5.4 節を Windows で実行したのは `0.13.0+modi`（2026-12-06、RTX 5080）までです。検証の内容と過去ベースの記録は[付録 B](#付録-b-本セットアップの履歴)にあります。
>
> **`0.13.1+modi` から更新する場合**は [9 節](#9-0131modi-からの更新)だけを読めば足ります。
>
> **VALI は必須。** Kruk2 氏の VALI フォーク（`python_vali` 4.8.8）を自前でビルドして入れます（5.2 節）。4.8.8 は PyPI に無く、jasna の VALI デコーダはフォークにしかない API を使います。そのため VS Build Tools と CUDA Toolkit が前提になります。
>
> **パッケージング。** このフォークはソースから実行します。実験的な Nuitka スクリプト（`scripts\build_nuitka.py`）で、本ガイドの venv からスタンドアロン配布物を作れます（[frozen_build.md](frozen_build.md)、8 節）。リリース版の LTX 重み（暗号化されている）と支援者モデル（UNet 4x、SD 1.5）は upstream の公式リリースでしか動きません。平文の safetensors の LTX 重み（[kukkiri の重み](ltx_kukkiri.md)、[自前で学習したモデル](ltx_lora_training.md)）は、このフォークをソースから実行すれば動きます（frozen ビルドでは動きません）。

---

## 0. このガイドの使い方

人が上から順に読んでも、AI エージェントに手順ごとの実行と確認を任せても進められるように、次の規約で書いています。

- **手順は S1〜S8 の 8 つ**で、下の表の順に実行します。各手順は「コマンド」と「合格の確認」の組です。確認のコマンドが期待どおりの出力にならないうちは、次の手順へ進みません。失敗したら[トラブルシューティング](#トラブルシューティング)の該当する項目（T1〜T16）を見ます。
- **コードブロックは 1 つずつ単独で実行できます**（PowerShell 7 以降）。各ブロックは先頭で `$Workspace` を定義し直し（環境変数 `WORKSPACE` が無ければ `C:\jasna-dev`）、`Set-Location` してから始まります。venv は activate せず、`.venv\Scripts\python.exe` と `uv pip --python` を明示します。前のブロックのセッションの状態には頼りません。
- **変数は 2 つだけ**です。環境変数 `WORKSPACE`（作業ルート。既定 `C:\jasna-dev`。短い ASCII のパスにする）と `CUDA_PATH`（CUDA Toolkit の場所。インストーラーが設定する）。
- **手順は繰り返し実行できます**（すでに済んでいれば何も変えない）。例外は表の備考に書きます。
- **最後に `scripts\check_setup.py` が全体を検査します**（S7）。依存のピン、VALI フォークの API、GPU とドライバ、ffprobe、モデルの配置を 1 回で確かめ、失敗した項目ごとに直す節を示します。失敗があれば終了コードは 1 です。環境を直すたびに、これを実行し直せば足ります。

| 手順 | 内容 | 種別 | 目安 | 合格の確認 |
|---|---|---|---|---|
| S1 | 前提ソフトウェア（[1 節](#1-前提ソフトウェア)） | **人手**（インストーラー、管理者権限） | 20〜40 分 | `ffprobe -version` が 8 系、`nvcc --version` が 13 系 |
| S2 | リポジトリのクローン（[2 節](#2-リポジトリのクローン)） | 自動 | 1 分 | `git branch --show-current` が `modi` |
| S3 | Python 3.13 の venv（[3 節](#3-python-仮想環境の作成)） | 自動 | 1 分 | `.venv\Scripts\python.exe --version` が 3.13 系 |
| S4 | VALI フォーク wheel のビルド（[5.1](#51-ビルド用パッケージの導入)、[5.2](#52-vali-フォーク-wheel-のビルド)） | 自動（ネットワーク要） | 5〜15 分 | `vali\dist\python_vali-4.8.8-*.whl` がある |
| S5 | jasna 本体のインストール（[5.3](#53-jasna-本体のインストール)） | 自動（約 6 GB をダウンロード） | 5〜15 分 | `.venv\Scripts\python.exe -m jasna --version` が `0.13.2+modi` |
| S6 | モデルウェイトの配置（[6 節](#6-モデルウェイトとアセットの配置)） | **人手**（upstream のリリースから取り出す） | 5 分 | `model_weights\` に必須の 2 ファイルがある |
| S7 | 全体の検査（[7.1](#71-全体の検査)） | 自動 | 10 秒 | `check_setup.py` の終了コードが 0 |
| S8 | 動作確認の実行（[7.2](#72-動作確認の実行)） | 自動（GPU を使う） | 初回 15〜60 分、2 回目から 1 分以内 | 出力が 300 フレーム |

表にあるのは必須の手順です。LTX を使う場合（[6.4 節](#64-オプション-kukkiri-の-ltx-重み)）は、S8 が合格した後に [6.5 節](#65-オプション-ltx-の-native-block-を先にビルドする)（native block の事前ビルド、自動、1〜2 分）も行います。行わないと、LTX は遅い torch.compile の経路で走ります。

AI エージェントに任せるときの注意:

- **S1 と S6 は人手です。** S1 はインストーラーと管理者権限の操作（VS Build Tools、CUDA Toolkit、NVIDIA ドライバ、ffmpeg の展開と junction）を含みます。S6 のモデルは upstream のリリースパッケージに入っており、このガイドのコマンドでは取得できません。
- **S8 の初回は TensorRT エンジンのコンパイルで 15〜60 分かかります。** ログが数分止まって見えても異常ではありません。タイムアウトは 90 分以上にします。
- **GPU を使う手順（S7 の一部と S8）は同時に 2 つ走らせません。**
- **出力の動画が正しく復元されているかの目視は人が行います。** このガイドの確認はフレーム数と終了コードまでです。
- コンソールのコードページが cp932 の環境では、サブプロセスの出力を読む処理のために `$env:PYTHONUTF8 = "1"` を設定しておくと安全です。
- オプションの機能（6.1〜6.5 節）は S1〜S8 が合格してから足します。
- このガイドをエージェントに実行させるためのスキルの見本が `scripts\agent_skills\` にあります（[README](../../scripts/agent_skills/README.md)）。ガイドのブロックをエージェントのシェルから実行する方法、人に確認を取る箇所、報告の書式を定めたものです。

---

## 1. 前提ソフトウェア

| 種別 | 要件 | winget ID / 入手元 | 備考 |
|---|---|---|---|
| OS | Windows 10/11 x64 | n/a | PowerShell 7 以降 |
| Git | Git for Windows | `Git.Git` | リポジトリの取得 |
| uv | 最新版 | `astral-sh.uv` | Python の自動管理を含む |
| Python | 3.13 | n/a（uv が自動管理） | `requires-python` は `>=3.12` だが、本ガイドの検証は 3.13 のみ（3.14 は cu130 GPU スタックとの組み合わせが未検証） |
| NVIDIA Driver | **610+** | NVIDIA 公式 or NVIDIA App | 起動チェックが Windows では 610 以上を要求。GPU は compute capability 7.5+ |
| ffmpeg / ffprobe | **v8** shared ビルド | [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases) の `ffmpeg-n8.1-latest-win64-gpl-shared-*.zip` | 実行時の CLI（起動チェックが `ffprobe` のメジャーバージョン 8 を要求）と、VALI ビルドの `include\` / `lib\` / `bin\` |
| VS Build Tools | 2022（Desktop development with C++） | `Microsoft.VisualStudio.2022.BuildTools` | VALI フォーク wheel のビルド（5.2 節）用。Nuitka バンドル（[frozen_build.md](frozen_build.md)）でも使う |
| CUDA Toolkit | 13.x（13.2 で検証） | NVIDIA 公式インストーラー | VALI ビルドの `nvcc` 用。実行時には使わない |

コンパイルするのは VALI フォーク wheel（5.2 節）だけです。torch / tensorrt の wheel が CUDA ランタイムを同梱し、PyAV も wheel で入ります。

### 1.1 インストール

**S1（人手）。** 次の 4 つを行います。

1. winget で Git、uv、VS Build Tools を入れます。

   ```powershell
   winget install --id Git.Git       -e --source winget
   winget install --id astral-sh.uv  -e --source winget
   winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --silent `
     --override "--wait --quiet --add ProductLang En-us --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```

2. NVIDIA ドライバ（610 以上）と CUDA Toolkit 13.x を NVIDIA 公式のインストーラーで入れます（CUDA の既定の導入先は `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v<版数>`。インストーラーが環境変数 `CUDA_PATH` を設定します）。
3. [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases) から `ffmpeg-n8.1-latest-win64-gpl-shared-*.zip` を取得し、`<作業ルート>\ffmpeg-n8.1-shared` に展開します（直下に `bin\`、`include\`、`lib\` が来る形）。リリースページには `n9.1` や `master` のビルドも並んでいますが、取るのは名前に **`n8.1`** が入ったものです。`bin\` をユーザー環境変数の `Path` に追加します。
4. 管理者権限の PowerShell で、展開物へ junction を張ります。vali の CMake は `FFMPEG_ROOT` を `C:\Program Files\ffmpeg8` にハードコードしているためです（`src\CMakeLists.txt`）。

   ```powershell
   $Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
   if (-not (Test-Path "C:\Program Files\ffmpeg8")) {
     New-Item -ItemType Junction -Path "C:\Program Files\ffmpeg8" -Target "$Workspace\ffmpeg-n8.1-shared"
   }
   ```

**合格の確認**（新しい PowerShell を開いて実行します。環境変数の変更は新しいセッションから有効です）:

```powershell
git --version
uv --version
ffprobe -version | Select-Object -First 1                 # -> ffprobe version n8.1...
& "$env:CUDA_PATH\bin\nvcc.exe" --version | Select-String release    # -> release 13.x
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader     # -> ドライバ 610 以上
Test-Path "C:\Program Files\ffmpeg8\include\libavcodec\avcodec.h"    # -> True
Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"   # -> True
```

> CLI（`ffmpeg.exe` / `ffprobe.exe`）だけなら gyan.dev の release-full ビルドでも足ります（起動チェックのエラーメッセージが案内するのもこれ）。BtbN の shared ビルドを使うのは、同じ展開物で実行時の CLI と VALI のビルド（`include\`、`lib\`、wheel に同梱する `bin\` の DLL）の両方を賄えるためです。

---

## 2. リポジトリのクローン

**S2。** ここでクローンするのは `jasna` です。VALI フォークは 5.2 節でクローンします。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
New-Item -ItemType Directory -Force $Workspace | Out-Null; Set-Location $Workspace
if (-not (Test-Path jasna\.git)) { git clone -b modi https://github.com/sh202603/jasna.git }
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
git -C "$Workspace\jasna" branch --show-current                             # -> modi
Select-String -Path "$Workspace\jasna\jasna\__init__.py" -Pattern "^__version__"   # -> "0.13.2+modi"
```

> ワークスペースのパスは短い ASCII にします。深いフォルダ（vali の checkout が 150 文字程度）でビルドすると、MSBuild が `error FTK1011` を出して失敗します（T8）。インストールパスに非 ASCII があると jasna は起動を拒否します。

---

## 3. Python 仮想環境の作成

**S3。** `jasna` リポジトリ配下に `.venv` を作ります。uv の managed Python で問題ありません（未インストールなら uv が取得します）。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
if (-not (Test-Path .venv\Scripts\python.exe)) { uv venv --python 3.13 .venv }
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
& "$Workspace\jasna\.venv\Scripts\python.exe" --version       # -> Python 3.13.x
```

> `uv run` は使いません（venv を作り直してしまうことがあります）。

---

## 4. PyAV

ビルドするものはありません。`pyproject.toml` は `av==18.1.1` に固定しており、5.3 節のインストールで PyPI から入ります。この wheel は十分新しい nv-codec-headers でビルドした FFmpeg 8 を同梱しており、PATH の BtbN ビルドとは関係しません。`av` が未公開だった時期の自前ビルドの手順は[付録 B.1](#b1-暫定の-pyav-wheel-自前ビルド2026-072026-08)に残しています。

---

## 5. jasna 本体のインストール

`[nvidia]` extra は `python_vali==4.8.8` を固定していますが、4.8.8 は PyPI にありません。そこで先に Kruk2 氏のフォーク（[codeberg.org/Kruk2/vali](https://codeberg.org/Kruk2/vali)）から wheel をビルドし、jasna のインストール時に `--find-links` で渡します。順序は 5.1 → 5.2 → 5.3 → 5.4 です。

### 5.1 ビルド用パッケージの導入

**S4 の前半。**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe cmake ninja scikit-build "setuptools<81"
```

`uv venv` で作った venv には setuptools が入っていません。vali の `setup.py` は `pkg_resources` を import するので、それを持つ `setuptools<81` に固定します（80.10.2 で確認）。

### 5.2 VALI フォーク wheel のビルド

**S4 の後半。** native デコードは、まず VALI NVDEC デコーダを試し、使えなければ PyAV へエスカレーションします（環境変数 `JASNA_DECODE_BACKEND` = `auto` / `vali` / `pyav-hw` / `pyav-sw`、既定 `auto`）。jasna の VALI デコーダはフォークにしかない API `DecodeSingleSurfaceAsyncDetailed` を使います。

ビルドは、MSVC と CUDA の環境変数を通した cmd セッションで `setup.py bdist_wheel` を実行します。下のブロックはそのための bat を書き出して実行します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location $Workspace
if (-not (Test-Path vali\.git)) { git clone https://codeberg.org/Kruk2/vali.git }
Set-Location vali
git fetch --quiet origin; git checkout fc39271      # = 4.8.8 ピン
git submodule update --init --recursive
if (-not (Get-ChildItem dist\python_vali-4.8.8-cp313-*.whl -ErrorAction SilentlyContinue)) {
  if (Test-Path _skbuild) { Remove-Item -Recurse -Force _skbuild }
  $CudaPath = $env:CUDA_PATH     # 例: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2
  @"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CL=/utf-8"
set "CUDA_PATH=$CudaPath"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cd /d "$Workspace\vali"
"$Workspace\jasna\.venv\Scripts\python.exe" setup.py bdist_wheel
"@ | Set-Content -Encoding ascii "$Workspace\build_vali.bat"
  cmd /c "$Workspace\build_vali.bat"
}
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Get-ChildItem "$Workspace\vali\dist\python_vali-4.8.8-cp313-*.whl"     # -> wheel が 1 つ
```

- `CUDA_PATH` が空なら、`$CudaPath` の行に CUDA Toolkit の場所を直接書きます（`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\` の下にあるフォルダー）。
- ログの前半に `Trying 'Ninja (Visual Studio 18 2026 x64 v145)' generator - failure`、`error MSB8020`、`Configuring incomplete, errors occurred!` が何度か出ます。scikit-build が使えるジェネレーターを順に試しているだけで、最後に `dist\` に wheel ができれば問題ありません。
- ビルド中に CMake が pybind11 をダウンロードするため、ネットワーク接続が要ります。
- Linux と違い、Windows の wheel は FFmpeg の DLL 群を `python_vali\` 内に同梱します。delvewheel は不要です。
- すでに wheel があれば再ビルドしません。作り直すときは `dist\` の wheel を消してから実行します。

### 5.3 jasna 本体のインストール

**S5。** `nvidia` extra が入れる GPU スタックは `torch==2.12.1+cu130` / `torchvision==0.27.1+cu130` / `tensorrt==10.16.1.11` / `torch-tensorrt==2.12.0` / `nvidia-vfx==0.2.0.0` / `comfy-kitchen==0.2.38` / `triton-windows==3.7.1.post27` / `python_vali==4.8.8` です。一部は既定の PyPI に無いので、5.2 節の wheel の置き場所と PyTorch cu130 インデックスを指定します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe -e ".[dev,nvidia]" `
    --find-links "$Workspace\vali\dist" `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe -m jasna --version                 # -> 0.13.2+modi
.\.venv\Scripts\python.exe -c "import python_vali as v; print(hasattr(v.PyDecoder, 'DecodeSingleSurfaceAsyncDetailed'))"   # -> True
```

各フラグの理由:

- `--find-links "$Workspace\vali\dist"`: 5.2 節でビルドした `python_vali-4.8.8` の入手元。付け忘れると `python_vali==4.8.8` が解決できず失敗する（T6）。
- `--extra-index-url https://download.pytorch.org/whl/cu130`: `torch+cu130` / `torch-tensorrt+cu130` wheel の入手元（T9）。
- `--index-strategy unsafe-best-match`: `torch-tensorrt==2.12.0` をインデックスの local-version リリース `2.12.0+cu130` で満たせるようにする（T10）。
- `--prerelease=allow`: 推移依存（`nvidia-cuda-runtime-cu13`）がプレリリース。
- `[nvidia]` を忘れると torch が入らず起動しません。`[dev]` は `nuitka`、`pytest`、`pytest-cov`、`scikit-build`、`cmake`、`ninja` を入れます。

VALI の確認が `False` なら、フォークでない wheel が入っています。5.2 節の wheel で入れ直します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe --force-reinstall --no-deps (Get-Item "$Workspace\vali\dist\python_vali-4.8.8-*.whl")
```

`nvidia-vfx` 0.2.0.0 の PyPI 上のエントリは殻で、インストール中に `pypi.nvidia.com` から実 wheel（Windows x64 は 436 MB）を取ってくるため、追加のインデックス指定は要りません。

### 5.4 オプション: トレーナーが保存した BasicVSR++ の checkpoint を読む（mmengine）

**通常は何もしません。** upstream は v0.13.1 で mmengine を依存から外し、同梱していた mmengine パッチも削除しました。upstream が配布する BasicVSR++ の重み（6 節）はテンソルだけのファイルで、mmengine なしで読めます。

mmengine が要るのは、Lada のトレーナーが保存した checkpoint（Lada の当初のリリース、自分で学習したモデル）をそのまま使うときだけです。`--restoration-model-path` に渡す場合と、`model_weights/` に置いた既定のファイルが 287 MB の full 版である場合の 2 つがあります。そのファイルは学習ログのオブジェクトを含み、読み込みに mmengine のクラスを使います。mmengine が無いと、jasna は導入コマンドを示すエラーで止まります。既定のファイルがどちらの形式かは、7.1 節の `check_setup.py` が `restoration model` の行で示します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe mmengine==0.10.7
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe -c "import mmengine.logging; print(mmengine.__version__)"   # -> 0.10.7
```

> パッチは要りません。`0.13.0+modi` 以前の venv に入っている mmengine（パッチ済み）はそのまま使えます。入れたくない場合は、checkpoint をテンソルだけのファイルに変換します（[models.md の付録 A](models.md)）。

### 5.5 YOLO 検出モデルに追加パッケージは不要

YOLO 系検出モデル（`lada-yolo-*`、`zelefans-vr-yolo-v2`）は、TensorRT エンジンをビルドする前に ultralytics（通常依存）が ONNX へエクスポートします。追加のパッケージは要りません。RF-DETR モデルは事前ビルド済みの `.onnx` を TensorRT が直接パースします。

---

## 6. モデルウェイトとアセットの配置

**S6（人手）。** `<作業ルート>\jasna\model_weights\` に以下のファイルを置きます（upstream のリリースパッケージから取り出します）。

| ファイル | 必須 | 用途 |
|---|---|---|
| `lada_mosaic_restoration_model_generic_v1.2.pth` | **必須** | BasicVSR++ 復元モデル（78 MB の通常版。同じ名前の 287 MB の full 版はトレーナーが保存した形式で、読むには mmengine が要ります（5.4 節）。違いは [models.md の付録 A](models.md#付録-a-weights_onlytrue-で読めない復元モデルを変換する)） |
| `rfdetr-v6.onnx` | **必須** | 既定の検出モデル |
| `rfdetr-v6-large.onnx`、`rfdetr-vr-v1.onnx` | 任意 | 4K 向け、VR180 向けの検出モデル |
| `lada_mosaic_detection_model_v4_fast.pt` | 任意 | YOLO 検出モデル |
| `lada_vr_mosaic_detection_model_v2_accurate.pt` | 任意 | VR180 向け YOLO 検出モデル（`zelefans-vr-yolo-v2`） |

検出モデルは `model_weights\` にあるファイルから自動発見されるため、任意のファイルが無くても他の機能は動作します。ソースから実行すると Jasna は `model_weights\` を自動解決します（付録 A.1）。別の場所に置くなら、環境変数 `JASNA_MODEL_WEIGHTS_DIR` をそのフォルダに向けます。テストクリップ 2 本はリポジトリに同梱されています（`assets\test_clip1_1080p.mp4`、`test_clip1_2160p.mp4`）。

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
Get-Item model_weights\lada_mosaic_restoration_model_generic_v1.2.pth, model_weights\rfdetr-v6.onnx, assets\test_clip1_1080p.mp4
```

以下の 6.1〜6.5 節は任意の機能です。S1〜S8 が合格してから足します。

### 6.1 オプション: RIFE フレーム補間モデル（`--frame-generation` 用）

フレーム生成（`--frame-generation {2x,4x}`）を `rife` バックエンド（`--frame-generation-backend rife`）で使う場合だけ必要です。既定の `rtx` は RTX 40 シリーズ以降で動き、重みは要りません。RIFE の重みは同梱されない（非商用条項のため）ので、`scripts\make_rife_torchscript.py` で TorchScript チェックポイントを作ります。

1. Practical-RIFE をクローンし、4.x のモデルパッケージ（v4.25 で動作確認）を README に従ってダウンロードして、`<repo>\train_log\` に `RIFE_HDv3.py`、`IFNet_HDv3.py`、`flownet.pkl` が揃う状態にします（`git clone https://github.com/hzwer/Practical-RIFE`）。
2. jasna の venv で TorchScript に変換します。

   ```powershell
   $Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
   Set-Location "$Workspace\jasna"
   .\.venv\Scripts\python.exe scripts\make_rife_torchscript.py `
       --rife-repo C:\path\to\Practical-RIFE `
       --output model_weights\rife.pth --validate
   ```

**合格の確認:** `Get-Item model_weights\rife.pth`。詳細は [frame_generation.md](frame_generation.md)。

### 6.2 オプション: SwiftVR 二次復元と SwiftVR distill（実験的）

SwiftVR（`--secondary-restoration swiftvr-inline`、`--upscale swiftvr`）は fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR)（`modi` ブランチ）のチェックアウトと `uv sync` の専用 venv、約 20 GB のチェックポイントを必要とします。jasna の venv には何も入りません。小さな蒸留モデル（`--secondary-restoration swiftvr-distill`）は [okatti/swiftvr-distill](https://huggingface.co/okatti/swiftvr-distill) の `swiftvr-distill.pt` を `model_weights\` に置くだけで使えます。セットアップ手順と Windows での注意は [swiftvr.md](swiftvr.md#必要なもの)。

### 6.3 オプション: RelayVSR（全画面アップスケールと LTX window の描き直し）

RelayVSR は 2 か所で使えます。`--upscale relayvsr`（全画面アップスケール）と、LTX モデルでの `--secondary-restoration relayvsr`（window の描き直し）で、どちらも CLI のみです。fork [`sh202603/RelayVSR`](https://github.com/sh202603/RelayVSR)（`windows-support` ブランチ）のチェックアウトと `uv sync --locked --extra cu128` の専用 venv、倍率ごとの重みを必要とし、チェックアウトの場所を `--relayvsr-repo` で渡します。jasna の venv には何も入りません。セットアップ手順は [worker_upscale.md の「RelayVSR に必要なもの」](worker_upscale.md#relayvsr-に必要なもの)、LTX window での使い方は [changes_vs_upstream.md の 3.4](changes_vs_upstream.md#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)。すでにチェックアウトがある場合は `git pull` で更新します。VRAM を減らす重みの先読み（`--relayvsr-wan-offload`、VRAM が 20 GB 未満の GPU では既定で有効）は 2026-12-06 の `d21ecae` 以降に、INT8 で速く動かす設定（`--relayvsr-fast`、checkout が対応していれば既定で有効）は 2026-12-26 の `a2e5896` 以降に入っています。どちらも依存の変更は無いので `uv sync` のやり直しは要りません。

### 6.4 オプション: kukkiri の LTX 重み

[kukkiri](https://github.com/treehog2/kukkiri) が平文の safetensors で公開しているモザイク復元用の LTX-2.5 重み（`kiyo-ltx-v1.2`、`kiyo-ltx-v1.1`、`kiyo-ltx-v1`）は、同梱のスクリプト `scripts\ltx_lora_training\convert_kukkiri_ltx.py` で変換すると、jasna の LTX 経路で使えます（CLI は `--restoration-model-name ltx --restoration-model-path <変換先のフォルダー>`、GUI は変換先を `model_weights\ltx-restore\` にする）。重みは jasna に含まれず、配布元から各自で取得します（v1.2 と v1.1 は各 16.1 GB、v1 は 14.8 GB。変換後の transformer が別に 13.4 GB）。16 GB の GPU で確認しており、frozen ビルドでは使えません。手順は [ltx_kukkiri.md](ltx_kukkiri.md)。

### 6.5 オプション: LTX の native block を先にビルドする

LTX（6.4 節の kukkiri の重みなど）をソースから動かすと、transformer のブロックは 2 つの経路のどちらかで走ります。C++/CUDA の native block と、torch.compile の経路です。native block は初回の使用時にビルドされますが、Windows では `cl` が PATH にあるシェル（Visual Studio の開発者シェル）からしかビルドできません。通常のシェルでは、ログに `LTX native blocks off (no C++ compiler (cl) found to build it)` が出て、torch.compile の経路になります。この経路は遅く（RTX 5060 Ti、kukkiri の 2-step NVFP4、同梱のテストクリップの 2 回目で LTX 61.6 s に対し native block は 39.1 s）、window の長さごとの初回コンパイルにも数分かかります。

次のスクリプトは、native block をこの PC の GPU 向けにビルドして `jasna\ltx\native\prebuilt\` に置きます。以後はどのシェルから起動しても、コンパイラなしで読み込まれます。必要なのは 1 節の VS Build Tools と CUDA Toolkit、5.3 節の `[dev]`（ninja）で、追加のインストールはありません。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe scripts\build_ltx_native.py; "exit=$LASTEXITCODE"
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe scripts\build_ltx_native.py --status   # -> current: jasna_ltx_native.pyd matches the sources, ...
```

- ビルドは 1〜2 分です（RTX 5060 Ti の PC で 68 秒）。nvcc の警告が大量に流れますが、最後の行が `exit=0` なら成功です。
- スクリプトは `vswhere` で `vcvars64.bat` を探し、その環境を自分のプロセスに読み込みます。開発者シェルから起動する必要はありません。見つからないときは `--vcvars <vcvars64.bat のパス>` で渡します。
- スクリプトは、開発者シェルから素のままビルドすると失敗する 2 点も回避します。日本語版の `cl` の出力を torch が cp932 として読んで `UnicodeDecodeError` になる点と、CUDA 13.2 のヘッダーが MSVC の従来のプリプロセッサを拒否する点（`glue.cu` の `#error`。`/Zc:preprocessor` を渡す）です。
- **コードか torch を更新したとき、GPU を替えたときは、もう一度実行します。** `prebuilt\` の block は、ビルドした時点のソース、torch、GPU のアーキテクチャに合わせてあり、古くなっても読み込まれ続けます。`scripts\check_setup.py`（7.1 節）は、記録（`jasna_ltx_native.build.json`）と現状が合わないと `[WARN] ltx native block` を出します。
- やめるには `jasna\ltx\native\prebuilt\` を消します（git の管理外）。
- native block が無い場合も LTX は動きます。torch.compile の再コンパイル上限は upstream が v0.13.1 で 512 に上げたので（`0.13.0+modi` は独自に 256 にしていた）、短い window が混ざる素材でも `FailOnRecompileLimitHit` で落ちません（[T16](#ランタイム)）。
- このスクリプトは upstream が v0.13.1 で取り込みました（`0.13.0+modi` では fork 独自）。使い方は変わっていません。

---

## 7. ソースから実行 / 動作確認

### 7.1 全体の検査

**S7。** セットアップ全体を 1 回で検査します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe scripts\check_setup.py; "exit=$LASTEXITCODE"
```

**合格の確認:** 最後の行が `exit=0`（`[FAIL]` が 1 行も無い）。`[FAIL]` の行には、直す節が `->` の後に出ます。`[WARN]` は動作しますが、任意の機能が欠けているか、古い設定が残っています。`[INFO]` は参考です。機械で読むなら `--json` を付けます。出力の例は [Linux ガイドの 7.1 節](building_linux.md#71-全体の検査)にあります。

### 7.2 動作確認の実行

**S8（GPU を使う）。** 同梱のテストクリップ（1080p、300 フレーム）を処理します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
New-Item -ItemType Directory -Force "$Workspace\out" | Out-Null
.\.venv\Scripts\python.exe -m jasna --input assets\test_clip1_1080p.mp4 --output "$Workspace\out\smoke.mp4" --log-level info
"exit=$LASTEXITCODE"
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$Workspace\out\smoke.mp4"   # -> 300
```

ログに `Using VALI NVDEC decoder for ...` が出ていれば、デコードはフォークの VALI を通っています。

> **最初の処理実行は遅い。** 初回使用時に GPU 向け TensorRT エンジンがコンパイルされます（15〜60 分）。`model_weights\` 内のウェイト隣（`<モデル名>_sub_engines\` 等）にキャッシュされ、以降は再利用されます。エンジンのファイル名には GPU のアーキテクチャが入ります（RTX 50 系なら `.sm120.win.engine`）。

### 7.3 次回からの起動

手順ではなく、使い方の例です（3 行目は GUI のウィンドウを開きます）。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe -m jasna --help
.\.venv\Scripts\python.exe -m jasna --input in.mp4 --output out.mp4     # CLI
.\.venv\Scripts\python.exe -m jasna                                     # GUI（引数なし）
```

> **GUI の起動は `python -m jasna`（引数なし）です。** console script の `jasna` は `jasna.main:main` に直結しており、引数なしでも GUI ディスパッチ（`jasna\__main__.py`）を通りません。CLI も `python -m jasna` で起動するのを勧めます。console script は `__main__.py` が先に行う設定（`CUDA_MODULE_LOADING=LAZY`、`OMP_WAIT_POLICY=passive`、マルチプロセスの子プロセスを止めるガード）を通りません。
>
> `jasna --update` と GUI の更新案内は upstream のリリース用で、このフォークには適用されません。更新は git で行います（次のリベース時は、そのときのガイドの更新の節に従います）。

`ffmpeg` / `ffprobe`（v8）は `PATH` から使われます。NVIDIA ドライバは 610 以上、インストールパスは ASCII のみです（どちらも起動時に確認されます）。

---

## 8. パッケージング / frozen ビルド

このフォークは実験的な Nuitka ビルドスクリプト（`scripts\build_nuitka.py`）を同梱しており、本ガイドの venv からスタンドアロン配布物を生成できます。手順、バンドルの構成、制限は [frozen_build.md](frozen_build.md) にあります。**`0.13.0+modi` 以降ではビルドと動作を確認していません。** ベースを上げるごとに Windows で再ビルドと動作確認が必要です。

upstream 自身のパッケージングツール（同じく Nuitka ベース）はプライベートな submodule（`jasna/protection`）にあり、このフォークには含まれません。この submodule に依存する機能（`unet-4x`、SD1.5 inpaint、ライセンス認証）は、このフォークの凍結ビルドでは動きません。

---

## 9. `0.13.1+modi` からの更新

`0.13.1+modi`（upstream v0.13.1 ベース）のセットアップを `0.13.2+modi` に更新する手順です。新規のセットアップには要りません。`0.13.0+modi` から更新する場合は [9.6 節](#96-0130modi-から更新する)、`0.12.4+modi` 以前から更新する場合は [9.7 節](#97-0124modi-以前から更新する)を先に読みます。

**更新の前に確かめること:**

- **中断している LTX ジョブは、先に終わらせます。** `0.13.1+modi` が保存した進行状況（`.<出力名>.jasna-resume`）は `0.13.2+modi` では使えず、更新後は最初からのやり直しになります（9.3 節）。
- **作り直すものはありません。** venv は 9.2 節のコマンドでそのまま更新します。VALI の wheel、TensorRT エンジン、モデルウェイト、kukkiri の変換済みフォルダー、RelayVSR と SwiftVR の checkout はそのまま使えます。6.5 節でビルドした LTX の native block もそのまま動きます（`check_setup.py` の警告を消すにはビルドし直します。9.2 節）。
- **外した機能も、無くなったオプションもありません。** 同じコマンドで結果が変わる点は 9.3 節にまとめてあります。更新の前に目を通してください。
- **`modi` に自分のコミットを積んでいる場合**は、9.1 節の `git pull --ff-only` が何も変えずに止まります。そのときは `git merge origin/modi` で取り込みます。
- **エージェントのスキルを入れてある場合**は、9.1 節のあとでスキルも入れ直します。`0.13.1+modi` のときのスキルは、コードの更新が `git reset --hard` になる前提で書かれています（[README の「Updating an installed copy」](../../scripts/agent_skills/README.md#updating-an-installed-copy)）。

AI エージェントに任せる場合は、[0 節の注意](#0-このガイドの使い方)と、`scripts\agent_skills\` にあるスキルの見本（[README](../../scripts/agent_skills/README.md)）を先に見てください。スキルは、この節の順序と、先に人の了承を取る操作（9.6 節の `git reset --hard`、`.venv` の削除、モデルファイルの改名）を扱います。

### 9.1 コードを更新する

`0.13.2+modi` は、`0.13.1+modi` の上に upstream v0.13.2 を merge したものです。履歴を作り直していないので、fast-forward の `git pull` で更新できます。`origin` は 1.1 節で clone したフォーク（`sh202603/jasna`）を指す前提です。`git remote -v` で `origin` が別の場所（upstream など）を指していれば、フォークを指す remote の名前に読み替えます。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
git status --short --untracked-files=no      # 自分の変更があれば、ここに出る
git fetch origin --tags
git checkout modi
git pull --ff-only origin modi
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Select-String -Path "$Workspace\jasna\jasna\__init__.py" -Pattern "^__version__"   # -> "0.13.2+modi"
```

> `git pull --ff-only` が `Not possible to fast-forward` で止まるのは、`modi` に自分のコミットがあるときです。何も変わっていないので、`git merge origin/modi` で取り込むか、自分のコミットを別のブランチに移してからやり直します。未コミットの変更が更新されるファイルに掛かっているときも、git は何も変えずに止まります。`0.13.1+modi` の最後の状態は、タグ `modi-v0131-final` からいつでも取り出せます。

### 9.2 venv を更新する

5.3 節のインストールコマンドをそのまま実行し直します。GPU スタックのピンも、ほかの依存も変わっていません。入れ替わるのは jasna 自身（版数の表示）だけです。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe -e ".[dev,nvidia]" `
    --find-links "$Workspace\vali\dist" `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

- **VALI の再ビルドは不要**です（フォークのピンは `fc39271` のまま）。
- **6.5 節で native block をビルドしてあった場合**は、`check_setup.py` が `[WARN] ltx native block` を出します。ソースの各ファイルにライセンスの表記が加わり、ビルドしたときの記録と合わなくなるためです。処理の内容は変わっていないので、block はそのまま読み込まれて動きます。6.5 節をもう一度実行すると警告は消えます。
- TensorRT エンジンは作り直しになりません（エンジン名は変わっていません）。
- mmengine は、入っていればそのまま残ります。

### 9.3 コマンドと設定を合わせる

同じコマンドで結果や挙動が変わる点です。全体は [changes_vs_upstream.md の付録 E](changes_vs_upstream.md#付録-e-0131modi-からの変化)にあります。

- **保存済みの LTX の進行状況**（`.<出力名>.jasna-resume`）は引き継がれません。進行状況には保存した版が記録されていて、版が違うと使われないためです。前の版で中断したジョブを同じコマンドで流すと、`Saved progress no longer matches the input, settings or app version` と出ます。端末で実行していれば、保存分を捨てて最初からやり直すかを尋ねられます（GUI も同じ確認を出します）。スクリプトやリダイレクトでの実行はエラーで止まるので、そのフォルダーを消してからやり直します。
- **LTX の出力は、前の版の出力と画素単位では一致しません。** upstream が、モザイクのトラックが分かれる箇所と合流する箇所を 12 フレームのフェードでつなぐようにし、window のデコードに使う VRAM の上限をメモリ計画から取るようにしました。LTX の出力は、同じ版でも実行ごとにわずかに変わります。kukkiri の重みの 8 構成で、`0.13.1+modi` の出力との差は輝度の PSNR で平均 46.6〜62.3 dB でした。同じ版を 2 回実行したときの差（46〜50 dB）を下回る構成はありません（Linux、RTX 5080）。
- **BasicVSR++ の出力**は、1 つのモザイクが途中で 2 つに分かれる場面で変わります（upstream の修正で、分かれた後も crop を 1 つに保ちます）。そういう場面の無い素材では変わりません。同梱のテストクリップなどで、LTX を使わない 13 構成の出力は、`0.13.1+modi` の出力と全フレームがビット単位で一致しました（Linux、RTX 5080）。
- **`--upscale-order before`**: LTX の window のデコードに使える VRAM の上限（メモリ計画の `decode budget`）を、拡大した後のフレームの大きさで計算するようになりました。拡大は LTX が GPU に載る前に終わるので、upscaler は数えません。720×480 を 1620×1080 に拡大するジョブでは、計画が数える video decoder と受け渡し中のフレームが 34 MiB から 173 MiB になり、その分だけ上限が下がります（RTX 5080 16 GB のログの `plan=` は 11,964〜12,256 MiB）。コマンドと処理の順序は変わりません。
- **新しいオプション**（upstream）: `--scan-interval`（`--scan-output` と組み合わせて、検出を掛ける間隔を秒で指定します）。GUI には、範囲を指定した scan、プリセットごとの出力ファイル名のパターン、LTX のモデル一覧の v1 / v2 の表記が加わりました。`0.13.1+modi` で保存したプリセットはそのまま読み込めます（ファイル名のパターンは空で、これまでどおりキューの設定が使われます）。
- **kukkiri の重み、RelayVSR と SwiftVR の checkout** は、そのまま使えます。変換のやり直しも checkout の更新も要りません。

### 9.4 確認する

7.1 節（`check_setup.py`）と 7.2 節（テストクリップ）を実行します。更新が済んでいれば、次のようになります。

- **`check_setup.py` の終了コードは 0** で、`jasna` の行が `0.13.2+modi` になります。6.5 節をやり直していなければ `[WARN] ltx native block` が出ます（警告は終了コードを変えません）。
- **7.2 節は TensorRT エンジンのコンパイルなしで始まり、1 分以内に終わります**（Windows の RTX 5060 Ti で、更新直後の 1 回目が 24 秒。Linux の RTX 5080 で 5 秒）。コンパイルが始まった場合は、止めずに終わるまで待ちます。
- **LTX を使っている場合**: 更新後の最初の LTX ジョブは、余計にかかります。同梱のテストクリップの trial は、Windows の RTX 5060 Ti で 80 秒、2 回目からは 41〜46 秒でした（Linux の RTX 5080 では 47 秒と 20 秒）。
- **LTX の速度の記録も、版ごとに作り直しになります**: jasna は LTX の処理速度を `model_weights\ltx-speed-profile.json` に記録し、残り時間の表示と encode の段取りに使います。記録は 2,090 フレーム以上の動画を 1 本処理したときに作られ、その 1 本には速度の試験が加わります（RTX 5060 Ti で 39 秒、1 回だけ）。それまでは、短い動画の LTX が 1〜3 秒長くかかります（約 900 フレームの素材で計測）。

### 9.5 元に戻す

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
git checkout modi-v0131-final
uv pip install --python .venv\Scripts\python.exe -e ".[dev,nvidia]" `
    --find-links "$Workspace\vali\dist" `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

依存は同じなので、venv はこのコマンドだけで戻ります。6.5 節をやり直していた場合は、戻した側で `[WARN] ltx native block` が出ます（動作は変わりません）。両方の版を使い分けるなら、venv を行き来させず、`git worktree add ..\jasna-0131 modi-v0131-final` で別のディレクトリに取り出して専用の venv を作るほうが安全です。

### 9.6 `0.13.0+modi` から更新する

`0.13.1+modi` で `modi` の履歴を v0.13.1 の上に積み直したので、`0.13.0+modi` の checkout は fast-forward では更新できません。9.1 節の代わりに次のブロックで `origin/modi` に合わせ直し、そのあと 9.2 節と 9.4 節を実行します。

**`modi` に自分で加えた変更は、先に退避します。** このブロックは、自分で積んだコミットと未コミットの変更を作業ツリーから消します。

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
git status --short --untracked-files=no      # 何も出ないこと。出たら自分の変更を退避する
git fetch origin --tags
git branch -f modi-before-v0131 modi         # 念のため、いまの状態に名前を付けておく
git checkout modi
git reset --hard origin/modi
```

**合格の確認:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Select-String -Path "$Workspace\jasna\jasna\__init__.py" -Pattern "^__version__"   # -> "0.13.2+modi"
```

> `git reset --hard` は、`modi` に自分で積んだコミットと未コミットの変更を作業ツリーから消します。必要なものは上の `modi-before-v0131` か別のブランチに残してから実行します。`0.13.0+modi` の最後の状態は、タグ `modi-v0130-final` からいつでも取り出せます。

9.3 節の点に加えて、次が変わっています。全体は [changes_vs_upstream.md の付録 D](changes_vs_upstream.md#付録-d-0130modi-からの変化)にあります。

- **venv**: 9.2 節のコマンドで、jasna 自身に加えて `dev` extra の `ruff` が入ります。
- **mmengine は依存から外れました。** 既存の venv に入っている mmengine は消されず、そのまま残ります。残しておけば、トレーナーが保存した BasicVSR++ の checkpoint を引き続き読めます（5.4 節）。使わないなら `uv pip uninstall --python .venv\Scripts\python.exe mmengine` で消せます。ただし `model_weights/` の既定の復元モデルが 287 MB の full 版なら、消すと既定の実行が止まります。消す前に `check_setup.py` の `restoration model` の行を確認してください（行が出なければ 78 MB の通常版で、消して構いません）。
- **6.5 節で native block をビルドしてあった場合は、6.5 節をもう一度実行します。** native block のソースが変わったので、古い block は合わなくなっています（`check_setup.py` が `[WARN] ltx native block` を出します）。
- **`--ltx-auto-split` が既定で有効になりました**（upstream の変更。高さがフレームの 9% 未満のモザイクは BasicVSR++ が復元します）。LTX だけで復元していたコマンドは、`--ltx-auto-split 0` を付けると以前と同じ経路になります。GUI では「大きなモザイクだけ LTX」の設定で、新しい既定は有効です。`0.13.0+modi` で保存したプリセットは、保存したときの値のまま読み込まれます。
- **LTX window の描き直し**（LTX モデル + `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`）は auto split と併用できません。`--ltx-auto-split` を書かなければ自動で切られ、その旨が 1 行出ます。0 以外を明示するとエラーです。以前のコマンドはそのまま動きます。
- **`--ltx-previous-models` は無くなりました。** 代わりにモデル名 `--restoration-model-name ltx-v1`（2-step）か `ltx-4step-v1`（4-step）を使います。`alpha1` の名前のままの kukkiri のフォルダーは、改名するか `ltx-v1` で読みます（[ltx_kukkiri.md](ltx_kukkiri.md#0124modi-で変換したフォルダーを使う)）。
- **スクリプトから実行している場合**は、次の 2 点も変わります。`--restoration-model-name none` だけの実行は、エラーで終わらず動画を再エンコードします。LTX のジョブに既定以外の `--temporal-overlap` を付けると、効果が無いという警告が出ます（実行は続きます）。
- **kukkiri の重み**: 変換済みのフォルダー（`alpha2` の名前のもの）は、変換し直さずに使えます。kukkiri が勧めている新しい `kiyo-ltx-v1.2` を使う場合だけ、足りないファイルを追加で取得して（v1 だけがあれば 2 ファイルで計 14.7 GB、v1.1 の元の重みがあれば LoRA の 1.3 GB だけ）、`--kiyo v1.2` で別のフォルダーへ変換します（[ltx_kukkiri.md](ltx_kukkiri.md)）。変換済みのほかのフォルダーは残しておけます。
- **RelayVSR を使う場合**: RelayVSR の checkout が `d21ecae`（2026-12-06）以降なら、更新は要りません。`a2e5896`（2026-12-26）以降に更新すると、既定で INT8 の設定で動きます（速くなり、出力がわずかに変わります。`--relayvsr-fast off` で前と同じ動作になります）。`d21ecae` より古い checkout は `git pull` で更新します（[worker_upscale.md](worker_upscale.md)）。
- **`check_setup.py`**: `[INFO] trainer checkpoints` の行は、mmengine が残っているかどうかを示します。

`0.13.0+modi` に戻すときは、9.5 節のコマンドのタグを `modi-v0130-final` に替えます。mmengine を消していた場合は、このコマンドで入り直します。`0.13.0+modi` は mmengine にパッチを当てて使うので、タグ `modi-v0130-final` の本ガイドの 5.4 節を実行します。native block をビルドしてあった場合は 6.5 節も実行し直します。両方の版を使い分けるなら、venv を行き来させず、`git worktree add ..\jasna-0130 modi-v0130-final` で別のディレクトリに取り出して専用の venv を作るほうが安全です。

### 9.7 `0.12.4+modi` 以前から更新する

`0.13.0+modi` で fork の機能を統廃合したので（SeedVR2、FlashVSR、SwiftVR のオフライン 3 段、`--ltx-crop-vsr`、torchcodec バックエンド、`--fp8-recon`、TensorRT-RTX フレーバー、A/B モデル比較、`jasna-postprocess` を外した）、先に [changes_vs_upstream.md の付録 C](changes_vs_upstream.md#付録-c-0124modi-からの統廃合)で、使っている機能が残っているかを確かめます。外した機能が必要なら更新せず、タグ `modi-v0124-final` にとどまります（[C.4](changes_vs_upstream.md#c4-0124modi-にとどまる)）。

更新するなら、9.6 節の手順（そこから 9.2 節と 9.4 節へ進みます）に加えて次を行います。

- **`nvidia-rtx` extra で作った venv（TensorRT-RTX フレーバー）は使えません。** 3 節から作り直します（`.venv` を消す）。それ以外の venv は 9.2 節のコマンドで `av`（18.1.0 → 18.1.1）と `opencv-python`（4.13 → 5.1 系）が入れ替わります。`torchcodec` や `nvidia-cudnn-frontend` が残っていても害はありません。
- `.venv\Scripts\jasna-postprocess.exe` が残っていたら消します（動きません）。
- **kukkiri の変換済みフォルダー**: 2-step の transformer のファイル名が `alpha1` から `alpha2` に変わりました。改名するか、`--restoration-model-name ltx-v1` で読みます。

  ```powershell
  $Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
  Set-Location "$Workspace\jasna\model_weights"
  Get-ChildItem ltx-kukkiri, ltx-restore -Filter "ltx-restore-alpha1-distill2-*.safetensors" -ErrorAction SilentlyContinue |
    Where-Object { -not (Test-Path ($_.FullName -replace "alpha1", "alpha2")) } |
    Rename-Item -NewName { $_.Name -replace "alpha1", "alpha2" }
  ```

- **TensorRT-RTX のエンジン**: `model_weights\` の `.rtx` 付きのファイル（`.jitcache` を含む）は使われません。消してかまいません。
- **コマンドの置き換え**: [付録 C.2 の対応表](changes_vs_upstream.md#c2-旧コマンドとの対応)と [C.3](changes_vs_upstream.md#c3-既定の動作の変化)を見ます。
- **GUI のプリセット**はそのまま読み込めます。外した項目の値は読み込み時に捨てられます。

`check_setup.py` は、改名していない kukkiri のフォルダー、残っている `.rtx` のエンジン、古い console script も報告します。

---

## トラブルシューティング

各項目は「症状 → 原因 → 対処」です。番号は手順の表から参照します。

### PyAV / FFmpeg

- **T1: エンコード開始直後に `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']`**
  av wheel が古い nv-codec-headers の FFmpeg にリンクされている（古い自前ビルド wheel の残存）。5.3 節のインストールを実行し直す。
- **T2: `import av` が `ImportError: DLL load failed while importing _core` で失敗する、またはエンコーダ/デコーダ初期化時に `current_ctx` 関連の `TypeError` で失敗する**
  自前ビルドの av wheel か av 18.0.0 が残っている。5.3 節のインストールを実行し直す。
- **T3: Jasna が起動拒否: ffprobe のバージョン違い**
  起動チェックは `ffprobe` のメジャーバージョン 8 を要求する。v8 ビルドの `bin\` を `PATH` に追加する（1.1 節）。`n9.1` や `master` のビルドは使えない。

### 環境

- **T4: 環境変数を設定したのにコマンドが見つからない**
  `Path` や `CUDA_PATH` の変更は新しい PowerShell から有効になる。開き直す。
- **T5: 日本語環境でサブプロセスの出力の読み取りに失敗する（cp932）**
  `$env:PYTHONUTF8 = "1"` を設定してから実行する。

### jasna インストール

- **T6: `uv pip install -e .[dev,nvidia]` が `python_vali==4.8.8` を解決できずに失敗する**
  4.8.8 は PyPI に無い。5.2 節で wheel をビルドし、`--find-links "$Workspace\vali\dist"` を付けて再実行する。
- **T7: VALI のビルドが `ModuleNotFoundError: No module named 'pkg_resources'` で失敗する**
  setuptools 81 以降が入っている。5.1 節を実行し直す。
- **T8: VALI のビルドが `error FTK1011` で失敗する**
  パスが長すぎる。ワークスペースを短いパスに移すか、`subst` で短いドライブに割り当てる。
- **T9: `no version of torch==2.12.1+cu130` で失敗する**
  `--extra-index-url https://download.pytorch.org/whl/cu130` が抜けている。
- **T10: `torch-tensorrt==2.12.0+cu130 ... unsatisfiable` で失敗する**
  `--index-strategy unsafe-best-match --prerelease=allow` が抜けている。
- **T11: BasicVSR++ の重みが `holds objects of the 'mmengine' module, which is not installed` で止まる**
  読もうとしたのがトレーナーの保存した checkpoint である（`--restoration-model-path` に渡したファイル、または既定のファイルとして置いた 287 MB の full 版）。mmengine は v0.13.1 ベースから依存に入っていないので、5.4 節のコマンドで入れるか、テンソルだけのファイルに変換する（[models.md の付録 A](models.md)）。

### ランタイム

- **T12: Jasna が `.pth` / `.onnx` / `.pt` で `FileNotFoundError`**
  `model_weights\` のファイル欠落、またはリゾルバが別の場所を見ている。6 節のウェイトを `model_weights\` に置くか、`JASNA_MODEL_WEIGHTS_DIR` をそれらが入ったフォルダに設定する。
- **T13: LTX のモデルファイルが見つからない（`0.12.4+modi` で変換した kukkiri のフォルダー）**
  2-step の transformer のファイル名が `alpha2` に変わった。9.6 節のとおり改名するか、`--restoration-model-name ltx-v1` で読む。
- **T14: 起動時に NVIDIA ドライバのバージョンで拒否される**
  Windows の最低要件は 610。NVIDIA 公式からドライバを更新する。
- **T15: `--frame-generation-backend rtx` が使えない**
  effect には RTX 40 シリーズ以降の GPU が必要。それ以外の GPU は `--frame-generation-backend rife`（6.1 節）を使う。
- **T16: LTX が `torch._dynamo.exc.FailOnRecompileLimitHit` で落ちる**
  native block が無い経路（ログに `LTX native blocks off`）で、torch.compile の再コンパイル上限を超えた。upstream v0.13.0 の上限 64 は、短い window の長さが 5 種類そろう素材（カットの多いアニメなど）で超える。v0.13.1 ベースは上限が 512 なので（`jasna/tensor_utils.py`。`0.13.0+modi` は 256）、まずコードを更新する。それでも出るなら 6.5 節で native block をビルドする。

BasicVSR++ の読み込みで `holds more than tensors ... loading it without the weights-only check` の警告が出るのは、287 MB の full 版など学習器が保存したチェックポイントを読んだときのフォークのフォールバックで、正常です（mmengine が要ります。5.4 節）。

---

## 付録 A: 本セットアップが依存するブランチ側の変更

以下はブランチのソースに適用済みの変更です。venv に当てるパッチはありません（upstream が v0.13.1 で mmengine パッチを削除しました）。ブランチの変更の全体は [changes_vs_upstream.md](changes_vs_upstream.md) にあります。

### A.1 `model_weights\` ディレクトリの自動解決

`jasna/model_weights_resolver.py` が `model_weights\` を次の順で探します: 環境変数 `JASNA_MODEL_WEIGHTS_DIR`、実行ファイルの隣（frozen ビルドのみ）、カレントディレクトリ、`jasna` パッケージの隣（ソースツリー）。最初に見つかったものを使い、どこを採用したかは `--log-level info` で起動時にログに出ます。CLI、検出モデルレジストリ、エンジンパス、GUI はこれを経由するので、CLI は任意のディレクトリから実行でき、6 節はファイルを置くだけで済みます。

---

## 付録 B: 本セットアップの履歴

ベースごとのソース実行手順の変化と、本ガイドを Windows で検証した時点（新しい順）。不要になった手順は要約だけを残し、全文は本ファイルの git 履歴にあります。古い項目には、`0.13.0+modi` で外した機能（torchcodec、FP8、FlashVSR、SeedVR2、`--ltx-crop-vsr`、TensorRT-RTX、`jasna-postprocess`、`jasna-framegen`）の名前と、当時の付録 A.2（torchcodec 向けの DLL 検索パス。今は無い）への参照が出てきます。

- **v0.13.2 ベース（2026-12-20 検証: Linux、および Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.40、Python 3.13.9）**: ピンの変更なし、VALI の再ビルドなし（`fc39271`）、エンジンの再コンパイルなし。セットアップの手順に変更はない。9 節を `0.13.1+modi` からの更新手順に書き換えた。このベースでは履歴を作り直していないので、コードの更新は `git pull --ff-only` になる。`0.13.0+modi` からの更新は 9.6 節、それより前からの更新は 9.7 節に移した。LTX の native block のソースにライセンスのヘッダーが加わったので、6.5 節で事前にビルドしていた環境では、更新後に `scripts\check_setup.py` が `[WARN] ltx native block` を出す（block はそのまま動き、6.5 節をやり直すと警告は消える）。Linux での確認の内容は [building_linux.md の付録 B](building_linux.md#付録-b-本セットアップの履歴)。**Windows の更新（9 節）**: `0.13.1+modi` の環境で 9.1〜9.4 節を実行した。この機械の `origin` は upstream を指しているので remote の名前だけを読み替え、ほかは書いてあるとおりに通った。`git pull --ff-only` は fast-forward で進み、`uv pip install` が入れ替えたのは jasna 自身だけだった。`check_setup.py` は更新直後に exit 0 で、警告は `[WARN] ltx native block` の 1 件。その状態で LTX の trial が完走した。6.5 節は 63 秒で exit 0、やり直した後は 0 failed、0 warning になった。7.2 節は 24 秒、300 フレーム、VALI 経路で、エンジンの再コンパイルはなかった。**テスト**（GUI テスト込み、`PYTHONUTF8=1`）: modi は 7 failed / 7210 passed / 199 skipped、素の v0.13.2（同じ venv）は 10 failed / 6612 passed / 199 skipped / 57 errors。modi だけの失敗は、GUI の表示の既知の 1 件。素の v0.13.2 だけの失敗は、v0.13.1 ベースと同じ `test_ltx_native_gpu.py` の 57 件と、full 版の復元モデルを読めない 4 件。CLI、LTX、kukkiri、GUI の確認と `0.13.1+modi` との速度の比較は [changes_vs_upstream.md の付録 B](changes_vs_upstream.md#v0132-ベース2026-12-20-取り込み)。新しい作業フォルダーでの S2〜S8 と 5.4 節は、Windows ではこのベースで実行していない。
- **v0.13.1 ベース（2026-12-14 検証: Linux、および Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.40、Python 3.13.9、CUDA 13.2、VS 2022 Build Tools）**: ピンの変更なし、VALI の再ビルドなし（`fc39271`）、エンジンの再コンパイルなし（Linux での確認）。upstream が mmengine を依存から外して同梱パッチを削除したので、5.4 節（mmengine のパッチ）をオプションの手順（学習器が保存した checkpoint を読む人だけ、素の `mmengine==0.10.7`）に変え、S1 の表から GNU patch を外した。`dev` extra に ruff が加わった。9 節は `0.13.0+modi` からの更新手順に書き換えた。`scripts\check_setup.py` は mmengine のパッチを検査しなくなり、既定の復元モデルが学習器の保存した形式（287 MB の full 版）で mmengine が無い場合だけ FAIL にする。6 節の表の「full 版も読めます」は、mmengine が要るという記述に直した。`scripts\build_ltx_native.py` は upstream に取り込まれ、Visual Studio 2026 を避ける処理が加わった（6.5 節）。Linux での確認の内容は [building_linux.md の付録 B](building_linux.md#付録-b-本セットアップの履歴)。**Windows の更新（9 節）**: `0.13.0+modi`（`9f895f0b`）の環境で 9.1〜9.4 節を実行。9.1 節はこの機械の `origin` が upstream を指していたので、フォークを指す remote の名前に読み替えた（この読み替えの注記を 9.1 節に足した）。ほかのブロックは書いてあるとおりに通った。`uv pip install` が入れ替えたのは jasna 自身と ruff 0.17.7 だけで、VALI のビルドは走らず、mmengine 0.10.7 は残った。`check_setup.py` は更新直後に `[WARN] ltx native block` を出し、6.5 節をやり直すと 0 failed、0 warning になった。`build_ltx_native.py` は通常のシェルから 67 秒で exit 0、VS 2022 Build Tools の `vcvars64.bat` を選んだ。既定の復元モデルは 287 MB の full 版で、mmengine が残っているので `[INFO] restoration model ... loads because mmengine is installed` が出る。7.2 節は 36 秒、300 フレーム、VALI 経路で、エンジンの再コンパイルはなかった。更新後の最初の LTX ジョブだけ torch.compile のキャッシュを作り直して長くなる（9.4 節に注記を足した）。**テスト**（GUI テスト込み、`PYTHONUTF8=1`）: modi は 10 failed / 6939 passed / 186 skipped、素の v0.13.1（同じ venv）は 12 failed / 6386 passed / 57 errors。modi だけの失敗は 2 件で、1 件は GUI の表示の既知の差。もう 1 件は v0.13.1 の新しいテスト（`test_gui_update_check.py` の、アプリ内更新が入らなかったことを次の起動で知らせるテスト）で、フォークの版数 `0.13.1+modi` が更新の記録の版数の形式に合わないために落ちた。フォークはアプリ内更新に到達しないので、テストの中だけ版数をリリースの形式にした。v0.13.0 ベースで既知の差に加えた `test_ltx_vae.py` の 1 件は、今回は通った。素の v0.13.1 だけの失敗は `test_ltx_native_gpu.py` の 57 件（その checkout には 6.5 節の block が無く、PATH に `cl` も無い）と、full 版の復元モデルを weights-only で読めない 4 件。CLI、LTX、kukkiri、GUI の確認は [changes_vs_upstream.md の付録 B](changes_vs_upstream.md#v0131-ベース2026-12-14-取り込み)。新しい作業フォルダーでの S2〜S8 と 5.4 節は、Windows ではこのベースで実行していない。
- **v0.13.0 ベース（2026-12-06 検証: Windows 11、RTX 5080 16 GB、ドライバ 621.40、Python 3.13.9 と 3.13.12、CUDA 13.2）**: ピンの変更は `av` 18.1.0 → 18.1.1（18.1.0 は PyPI で取り下げ）と `opencv-python` 4.13 → 5.1 系の 2 つ。ネイティブコードの変更なし、VALI の再ビルドなし（`fc39271`）。同梱の mmengine パッチは upstream のものと同じになった（既存の venv は当て直し不要）。このベースで fork の機能を統廃合し（[changes_vs_upstream.md の付録 C](changes_vs_upstream.md#付録-c-0124modi-からの統廃合)）、本ガイドから FlashVSR と SeedVR2 の節、torchcodec、FP8、TensorRT-RTX フレーバーの記述、付録 A.2 を外した。ガイドの構成も変えた: 手順を S1〜S8 に番号付けして各手順に「合格の確認」を置き、コードブロックを単独で実行できる形にそろえ、全体の検査 `scripts\check_setup.py`（7.1 節）と `0.12.4+modi` からの更新手順（9 節）を足した。オプションの節は 6.1〜6.4 に振り直した。書き直した箇所（venv を activate せず `uv pip --python .venv\Scripts\python.exe` と `.venv\Scripts\python.exe` を明示する形、5.2 節の bat を PowerShell から書き出して `cmd /c` で実行する形、各手順の存在確認による再実行の抑止、9.4 節の改名コマンド）は、Windows でコードブロックを 1 文字も変えずに実行して通った。**更新（9 節）**: `0.12.4+modi` の環境（`810d8f4b`）で 9.2〜9.4 節を実行。`uv pip install` が入れ替えたのは `av`、`opencv-python`、jasna 自身の 3 つだけで、VALI のビルドは走らず、mmengine パッチは当たったまま、TensorRT エンジンの再コンパイルもなかった。`check_setup.py` は改名前の kukkiri のフォルダーを WARN で報告し、終了コードは 0。**新規のセットアップ（S2〜S8）**: 新しい作業フォルダーで、ガイドのブロックを取り出したファイルを PowerShell 7 で 1 つずつ実行（`scripts\agent_skills\` のスキルの見本に従った）。uv の managed Python は 3.13.12、VALI wheel のビルドは約 100 秒、素の mmengine 0.10.7 に 5.4 節の条件付きの適用が効き（`Hunk #2 succeeded at 34`）、`check_setup.py` は 12 項目で exit 0、7.2 節は 300 フレームを VALI 経路で出力した。エンジンの初回コンパイルは約 4 分だった（RTX 5080。検出 1 個と BasicVSR++ のサブエンジン 6 個）。5.3 節は uv のキャッシュが効いたので、約 6 GB のダウンロードは確かめていない。この機械の PATH の FFmpeg は gyan.dev の full build で、1.1 節の確認の表示は `ffprobe version 8.1-full_build-www.gyan.dev` になる。**テスト**（GUI テスト込み、`--timeout 1800`）: modi は 35 failed / 4889 passed / 47 errors、素の v0.13.0 は 34 failed / 4458 passed / 47 errors。失敗集合は upstream 80 件、modi 81 件で、modi だけの失敗は 2 件。1 件は GUI の表示の既知の差（`test_gui_settings_sections.py::test_the_gpus_detection_batch_size_does_not_mark_the_preset_modified`）。もう 1 件は `test_ltx_vae.py::test_releasing_the_cache_between_stages_lowers_the_reserved_peak` で、予約済み VRAM のピークを比べるテストが Windows の modi の全体実行でだけ同じ値になって失敗する（2 回中 2 回。単独、ファイル単位、upstream の全体実行では通る。原因は未特定。実行順に依存するテスト側の差として、既知の差に加えた）。両側に共通の失敗のうち 46 件は `test_ltx_native_gpu.py` で、PATH に `cl` が無いためである（6.5 節の block があれば通る。次の項目）。upstream だけの失敗が 1 件あり（Lada の復元モデルを weights-only で読めない）、modi では通る。CLI の確認、GUI、出力の目視の結果は [changes_vs_upstream.md の付録 B](changes_vs_upstream.md#v0130-ベース2026-12-06-取り込み)。Linux の検証は [building_linux.md](building_linux.md) の付録 B。
- **v0.13.0 ベースへの追加: 6.5 節と T16（2026-12-06 検証: Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.40、torch 2.12.1+cu130、CUDA 13.2、VS 2022 Build Tools）**: 上の項目とは別の機械での確認である。`cl` が PATH に無い通常のシェルから `scripts\build_ltx_native.py` を実行し、68 秒で exit 0。`--status` はビルド前が `absent`（exit 1）、ビルド後が `current`（exit 0）。`check_setup.py` は 14 項目で 0 failed、`[PASS] ltx native block`。以後、通常のシェルからの LTX の実行（kukkiri の 2-step NVFP4、`--ltx-fast`）のログに `LTX native blocks off` は出ない。**変更前の失敗**: `cl` が無い torch.compile の経路で、カットの多い 1080p25 の 60 秒（14 カット、58 トラック）が `FailOnRecompileLimitHit` で止まった（2 回中 2 回）。**変更後**: 同じ素材が、prebuilt の native block でも、`JASNA_LTX_NATIVE=0`（上限 256）でも 2 回中 2 回完走した。LTX の時間（各 2 回目）は、同梱のテストクリップで native 41.4 s、torch.compile 68.0 s、60 秒の素材で native 176.3 s、torch.compile 221.3 s。出力の目視と画質の比較はしていない。**テスト**（GUI テスト込み、`--timeout 1800 --continue-on-collection-errors`、block をビルドした後）: 34 failed / 4959 passed / 収集エラー 1 件。`test_ltx_native_gpu.py` は 46 件とも通った。収集エラーは `test_ltx_storage_cleanup.py`（`jasna.protection` が無い）。残る 34 件は今回の変更が触れていないテストファイルにあり（`test_deinterlace.py` 20 件、GUI 6 件ほか）、件数は上の項目の失敗集合 81 件から 46 件を引いた数と合う。テスト名ごとの突き合わせはしていない。上の項目の `test_ltx_vae.py` の 1 件は、この機械では通った。768 px のキャンバスと STG を使うモデルでは、上限 256 を実測していない。
- **v0.12.4 ベース（2026-11-27 検証: Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.14、Python 3.13.9）**: ピン変更なし、ネイティブコード変更なし、VALI の再ビルドなし（`fc39271`）。既存の venv はそのまま使える（版数表示を更新するなら `uv pip install --no-deps -e .`）。upstream がエンジンのファイル名に GPU のアーキテクチャを入れたので（RTX 50 系は `.sm120.win.engine`、TensorRT-RTX フレーバーは `.sm120.rtx.win.engine`）、既存のエンジンは最初に使うときに改名される。再コンパイルは起きず、ログに `Renamed TensorRT engine <旧名> to <新名>` が出る。使っていないモデルのエンジンは、使うまで旧名のまま残る。TensorRT-RTX の `.jitcache` は改名されず、新しい名前で作り直される（旧名のファイルは消してよい）。upstream が BasicVSR++ の重みを `weights_only=True` で読むようになったので、学習器が保存したチェックポイント（元の Lada のリリースなど）では `holds more than tensors ... loading it without the weights-only check` の警告が出る。これは本フォークのフォールバックで、正常である。Windows の検証: 全テストは GUI のテストも含めて固まらずに完走し、modi は 41 failed / 4855 passed / 47 errors、素の upstream `d59f7e96` は 13 / 4016 / 47。modi だけの失敗 31 件の内訳と修正は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B（修正後に残るのは、表示だけの既知の差 1 件）。本機は cp932 なので `PYTHONUTF8=1` を付けて流した（無いと、サブプロセスの出力を読む GPU テスト 3 件が落ちる）。CLI 37 ケースが期待どおり: v0.12.3 ベースの行列で、`jasna-framegen` の代わりに `jasna-postprocess` のフレーム生成（RTX、RIFE）と拡大（`rtx-super-res`、`swiftvr`）。LTX の中断と再開も完走。LTX trial（1080p、10 秒、13 window）の LTX 部分は 110 秒。[kukkiri の LTX 重み](ltx_kukkiri.md)の変換と実行（CLI 3 通りと GUI）も完走。GUI は起動、Upscale タブの 2 区分、フレーム生成の行と 2x（RTX）の処理（600 フレーム）、Model タブの Expert 表示の FP8 の行、区間エディターの A/B 比較、kukkiri の重みでの LTX をユーザーの実操作込みで確認。TensorRT-RTX フレーバーの venv でも base が完走。自前学習の LTX モデル、`span` / `realplksr` / `dlss5`、frozen build はこのベースでは未検証。Linux の検証の内容は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B。
- **v0.12.3 ベース（2026-11-15〜16 検証: Windows 11、RTX 5080、ドライバ 621.24、Python 3.13.9）**: ピン変更なし、ネイティブコード変更なし、エンジンの再コンパイルなし、VALI の再ビルドなし（`fc39271`）。既存の venv はそのまま使える（版数表示を更新するなら `uv pip install --no-deps -e .`）。この機械では v0.12.1 ベースの venv から直接上げ、`uv pip install -e .[dev,nvidia]` で `pystray` 0.19.5 が入った。upstream の動画全体アップスケール（`--upscale`）のうち `span` と `realplksr` は重み（`span-nomosuni-2x.safetensors`、`realplksr-nomoswebphoto-4x.safetensors`。出所は `assets/THIRD_PARTY_MODELS.md`）を `model_weights/` に置く必要がある。`rtx-super-res` は重み不要。Windows の検証: 既存の `.win` エンジンは再コンパイルなしで使われた。全テストは GUI のテストも含めて固まらずに完走し、modi は 8 failed / 4545 passed / 46 errors、素の upstream `f652800a` は 8 / 3831 / 46 で、失敗集合 54 件は完全一致（`pytest-timeout` は `.[dev,nvidia]` に含まれないので、`--timeout` を使うなら別途入れる）。CLI 32 ケースが期待どおり: v0.12.2 ベースの行列（base / FP8 / torchcodec / rtx-super-res / SwiftVR distill と offline / SeedVR2 / RTX のフレーム生成 2x と 4x / RIFE / torchcodec エンコードの 2x / LUT 付き `--segments` / GOP 途中カットの VALI と PyAV（各 122 フレーム）/ `--ltx-crop-vsr` の両バックエンド（音声 1391 パケットが全部残る）/ `--ltx-trial` 各種 / `jasna-framegen`）に加えて、`--upscale rtx-super-res --upscale-height 1440`（1080p を 2560x1440 へ）の単体、二次復元 `rtx-super-res` 併用、RTX と RIFE のフレーム生成併用（600 フレーム）、torchcodec、LTX、および併用拒否 4 件（offline `swiftvr` / `seedvr2` / `swiftvr-inline` / `--ltx-crop-vsr`。出力を作らずに止まる）。RIFE は fp16 の推論に失敗して fp32 に落ちる警告を出すが、出力は正しい。LTX の中断（Ctrl-C）と再開、平文 safetensors の自前 LTX モデルの素の実行、`rtx-super-res` 付き、全体アップスケール付き（2560x1440）も完走。GUI は起動、Upscale タブの 2 区分、全体アップスケール（RTX Super Res、2160p。出力 3840x2160、300 フレーム）、それにフレーム生成 2x（RTX）を足した処理（3840x2160、600 フレーム、60 fps）、キューの復元、Simple / Advanced / Expert の modi の行、A/B 比較をユーザーの実操作込みで確認。`span` / `realplksr` / `dlss5` と frozen build はこのベースでは未検証。Linux の検証の内容は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B。
- **v0.12.2 ベース（2026-11-07 Linux 検証。Windows は未検証で、その項目は v0.12.3 ベースの Windows 検証に含まれる）**: 実行時依存が 2 つ増えた（Linux は `jeepney`、Windows は `pystray`。トレイアイコン用）。既存 venv には `uv pip install -e .[dev,nvidia]` で入る。他のピン変更なし、ネイティブコード変更なし、エンジンの再コンパイルなし、VALI の再ビルドなし（`fc39271`）。任意の torchcodec extra は 0.17.0+cu130 を試した（`uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 torchcodec==0.17.0`。0.14 以降は torch 2.11 以上で動く）。modi の torchcodec フラグは `--video-decode-backend` / `--video-encode-backend` に、フレーム生成は `--frame-generation` と `--frame-generation-backend` になった（[frame_generation.md](frame_generation.md)）。
- **v0.12.1 ベース（2026-11-03 検証: Windows 11、RTX 5080、ドライバ 617.42、Python 3.13.9、CUDA 13.2）**: venv の変更は `safetensors>=0.6`（既存の venv は 0.8.0rc0 で満たしていた）と VALI フォーク wheel の `fc39271` への入れ替え（`--reinstall --no-deps`）だけで、この機械では v0.11.2 ベースの venv から直接上げた。既存の `.win` エンジンは再コンパイルなしで使われた。全テストの失敗集合は素の upstream `1242b947` と完全一致（63 件。protection、Linux 前提のテスト、表示に依存する Tk のテスト、`cl` が PATH に無いための native LTX block のビルド）。CLI 12 ケース（base / rtx-super-res / swiftvr-distill / RTX のフレーム生成 / LUT 付き `--segments`（コピー区間にも LUT が乗る）/ GOP 途中カットの VALI と PyAV（各 122 フレーム）/ `--ltx-crop-vsr rtx-super-res` / `--ltx-trial` / `rtx-super-res` 付きの `--ltx-trial`（`deblur=low`、`512x512 -> 1024x1024`、profile 鍵 `decode free VRAM+rtx`）/ `--rtx-scale 4` の拒否 / `jasna-framegen`）が期待どおり。LTX の中断（denoise 中の Ctrl-C）と再開、平文 safetensors の自前 LTX モデル（8-step スロット）の素の実行と `rtx-super-res` 付きの実行も完走し、LTX 本体の所要は Linux と同等。GUI は起動、LTX ジョブの二次復元 RTX Super Res（deblur none が low に写る）、modi の設定ウィジェット、A/B 比較とプレイヤーのモデル選択をユーザーの実操作込みで確認。GUI は INFO のログをログパネルにだけ出す。
- **v0.11.3 ベース（2026-10-22 検証: Windows 11、RTX 5060 Ti 16 GB、ドライバ 617.42、Python 3.13.9、CUDA 13.2）**: ピンの変更も native コードの変更も無く、v0.11.2 ベースの venv（本機では v0.11.1 検証時に作ったもの）と既存の `.win` エンジンを再コンパイルなしでそのまま使えた。全テストの失敗集合は素の upstream `cf8a968c` と完全一致（125 件。Linux と同数）。v0.11.3 の新テスト（PyAV ログフック撤去後のマルチスレッド SW デコーダの早期停止、VC-1 の VALI 回避、非 UTF-8 タグ、rtx backend の辺別 chain、GUI の処理中クローズ確認）はすべて合格。CLI 15 ケース（base / `--fp8-recon` / torchcodec / `--fmp4` / rtx-super-res / swiftvr-distill / frame-gen の rife と rtx / `--segments` / `--ltx-crop-vsr` の swiftvr-distill と rtx-super-res / `--ltx-trial` / 拒否 2 件）が期待どおりの枚数と window 数で完走し、非 UTF-8 タグの素材も完走。GUI は起動、キュー処理、停止前の確認ダイアログ、処理中の閉じる確認（最小化で処理継続。Windows は日本語のスクリプトフォント）をユーザーの実操作込みで確認。Linux の検証は Linux ガイドの付録 B を参照。
- **v0.11.2 ベース（2026-10-18 検証: Windows 11、RTX 5080、ドライバ 617.42、Python 3.13.9、CUDA 13.2）**: ピンの変更は `comfy-kitchen` 0.2.36 → 0.2.38 だけ（Windows でも PyPI の abi3 wheel で入り、CUDA バックエンドが有効）。upstream は LTX の less-overlap モードと HDD インストール警告を追加。警告の Windows 側は `IOCTL_STORAGE_QUERY_PROPERTY` でボリュームの seek penalty を問い合わせる。v0.10.0 期の venv を 5 節の手順で一度に更新し（VALI フォーク `0e5c01e` の wheel をこの機械で再ビルド、mmengine を素に戻して同梱 diff を当て直し）、既存の `.win` エンジンはそのまま使われた。全テストの失敗集合は素の upstream `b623466f` と完全一致。CLI 実走 15 本（二次復元、SeedVR2、フレーム生成、`--segments`、torchcodec、`--fmp4`、`--ltx-trial` の hop 104 と 88、LTX と frame-gen の併用拒否）と `--ltx-crop-vsr` 2 本（hop 104 で 9 window、hop 88 で 11 window、枚数と時刻はソースと一致）、GUI（起動、プリセットの移行、less-overlap 設定の保存、キュー処理）が合格。HDD 警告は SSD 上で出ず、seek penalty を返す HDD 上のインストールでは出る。ただし問い合わせ自体に失敗する HDD（この機械では SATA の WD20EFRX が `ERROR_GEN_FAILURE` を返し、Windows も MediaType を Unspecified と表示）では、判定不能として警告は出ない。本ベースの Linux 検証は [building_linux.md](building_linux.md) を参照。
- **v0.11.1 ベース（2026-10-16 検証: Windows 11、RTX 5060 Ti、ドライバ 617.42、Python 3.13.9、CUDA 13.2）**: upstream が torch 2.12.1 / torchvision 0.27.1 を固定し、`comfy-kitchen==0.2.36` と `ultralytics>=8.4.96`（YOLO export に onnxruntime も onnxslim も要らなくなり、5.5 節は注記だけになった）を追加、`av==18.1.0` を厳密固定、デコードバックエンドの選択を `JASNA_DECODE_BACKEND` だけにした（in-code の `DECODE_BACKEND` トグルは廃止）。Linux ではこのベースを検証済み（[building_linux.md](building_linux.md)）で、VALI フォーク wheel も Kruk2 氏の `0e5c01e`（4.8.8 + ASF/VC-1 タイムスタンプ修正 + decoder-open の GIL 解放）で再ビルド済み。Windows では、v0.10.0 期の venv を 5 節のコマンド（`[dev,nvidia,torchcodec]` と `--find-links`）で更新し、`0e5c01e` の wheel を `--force-reinstall --no-deps` で入れ直した。変わったのは torch / torchvision、`comfy-kitchen` と `nvidia-ml-py` の追加、`nvidia-vfx` 0.2.0.0、ultralytics 8.4.178 で、TensorRT の版は変わらず既存の `.win` エンジンがそのまま使われた。全テストの失敗集合は素の upstream と同じ（modi だけの失敗はテスト側の不備 2 件で、修正済み）。modi 機能の CLI 実走 15 系統（二次復元、SeedVR2、フレーム生成、`--segments`、`--ltx-trial`、LTX と frame-gen の併用拒否）と `--ltx-crop-vsr` 4 本、GUI（起動、v0.10.0 期プリセットの移行、キュー処理、プレーヤーほかの目視）が合格。`--ltx-trial` の native block は `cl` が PATH に無いとビルドされず torch.compile で走る（Developer PowerShell など vcvars64 を通したセッションから起動すると native を試みる）。同日、Windows では VALI フォークを必須と位置づけ、5 節を「ビルド用パッケージ（setuptools<81 を含む）→ VALI wheel のビルド → `--find-links` 付きの jasna インストール → mmengine パッチ」の順に組み替えた。mmengine パッチは、upstream が `7c64105` で `weights_only=True` に変えた版だとソース実行で full 版の `v1.2.pth` が読めないことを確認し、フォーク側で `False` のまま同梱することにした。4 ファイル分の説明を足し、適用ツールを Python 製 `patch`（`model/__init__.py` の hunk を黙って飛ばす）から Git for Windows の GNU patch に替えた。
- **nvidia-vfx 0.2.0.0 固定（2026-10-03。Windows 検証済み: RTX 5080、ドライバ 616.92）**: `--frame-generation-backend rtx` の `VideoFrameGeneration` effect のため、ブランチが `nvidia-vfx==0.2.0.0` を固定（upstream は無 pin）。0.2.0.0 は TensorRT を同梱せず（Linux で問題だった `libnvinfer` の衝突が消滅）、自前の `cudart64_12.dll` を持つ。それ以前の venv には 0.1.0.1 が入っている: `uv pip install nvidia-vfx==0.2.0.0`。
- **PyAV を PyPI から（2026-08-24。Windows は 2026-10-16 に検証）**: av 18.1.0 が current_ctx API とエンコーダが使う CUDA stream 明示指定を含んで PyPI に公開され、B.1 の暫定自前ビルド wheel が不要になった。暫定 wheel は `18.0.0` を報告するため 5 節のインストールで置き換わる（すぐ替えるなら `uv pip install "av>=18.1"`）。`python -c "import av; print(av.__version__)"` が `18.0.0` なら暫定 wheel が残っている。PyPI の Windows wheel（タグ `cp311-abi3-win_amd64`）も delvewheel で修復済みで `av.libs` を持つので、`av.libs` の有無では見分けられない。公式 wheel は Linux と Windows で検証済み。Windows で最後に検証した環境（v0.10.0、2026-08-13）はコミット `f6f0a5e` から作った暫定 wheel を使っており、このコミットは 18.1.0 に含まれる。
- **v0.10.0 ベース（2026-08-13 検証: Windows 11、RTX 5060 Ti、ドライバ 610.88、Python 3.13.9、CUDA 13.2、ffmpeg 8.1）**: full pytest の失敗集合は素の v0.10.0 ベースラインと完全一致。CLI 実走 15 系統（`--cq`、章/字幕保存、`JASNA_DECODE_BACKEND`、post-export、近接ロック retarget、streaming 再起動を含む）と GUI スモーク（復元動画プレイヤーの VLC 経路と SoftwareClock 経路、キュー右クリック、A/B 比較、区間エディター）が合格。VALI フォーク wheel 4.8.8（`f4a67f8`）のビルドと検証（現 5.2 節）。このベースの新規: 環境変数 `JASNA_DECODE_BACKEND`、`python_vali==4.8.8` のピン（Windows では自前ビルドのフォーク wheel が `[nvidia]` 解決の前提になった。5 節）。
- **v0.9.1 ベース（2026-07-30 検証、RTX 5080）**: VALI NVDEC デコードバックエンドが任意の自前ビルド wheel として復活（フォークコミット `3ad0d54` = 4.8.7。両デコードパスが VALI を通り、出力は PyAV 実行とビットストリーム md5 一致、av wheel と torchcodec との共存も確認）。エンコーダが `CudaContext(cuda_stream=...)` で CUDA stream を渡すようになり、av 18.1.0 までは暫定 PyAV wheel が必須だった。TensorRT エンジンは一度全再コンパイル。
- **v0.8.1 ベース（2026-07-19 検証）**: GPU スタックが `nvidia` / `amd` extras へ（`.[dev,nvidia]` の由来）、`requires-python` は `>=3.12` に緩和。
- **v0.8.0 ベース（2026-07-18 検証、Windows 11、RTX 5080）**: upstream がメディア層を PyAV（NVDEC/NVENC）へ移し、`python_vali` / `PyNvVideoCodec` をランタイムから撤去。それらの C++ ビルドとともに、旧ガイドの前提だった CUDA Toolkit 13.2 と `CUDA_PATH` の固定、VS Build Tools 2022、`C:\Program Files\ffmpeg8\` への ffmpeg dev ビルド配置と junction 回避策（`FFMPEG_ROOT` のハードコードは vali のもの）、ビルド環境変数一式（`DISTUTILS_USE_SDK`、`CMAKE_GENERATOR`、`CL=/utf-8`、`FFMPEG_DIR`）と `setup-build-env.ps1`、`setuptools<80` の固定、MKVToolNix が不要になった。このうち VS Build Tools、CUDA Toolkit、`C:\Program Files\ffmpeg8` は、v0.10.0 ベースで VALI フォークのビルドが `[nvidia]` 解決の前提になって以降、再び必要になっている（5.2 節）。これらが環境に残っていても害はない（`CUDA_PATH` は付録 A.2 が参照する）。NVIDIA ドライバの最低要件は 610 に上がった。FP8 バックエンドの Windows 初検証もこのとき。

### B.1 暫定の PyAV wheel 自前ビルド（2026-07〜2026-08）

av 18.1.0 が未公開の間に必要だった手順で、ソースビルドが再び要る場合に備えて残す。リンク先は nv-codec-headers 12.2 以降でビルドした FFmpeg 8 でなければならない（BtbN の shared ビルドは条件を満たす。古いものでは全エンコードが開始直後に `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']` で失敗する）。Developer PowerShell for VS 2022 で実行する。Windows 固有の要点は 3 つ: PyAV の setup.py は Windows では pkg-config を呼ばないので FFmpeg のヘッダとライブラリは MSVC の `INCLUDE` / `LIB` からしか伝わらない（無いと `fatal error C1083: libavcodec/avcodec.h`）。Python 3.8 以降は拡張モジュールの依存 DLL を `PATH` から探さないので FFmpeg DLL は delvewheel で wheel に同梱する（しないと `ImportError: DLL load failed while importing _core`）。できた wheel は `18.0.0` を報告するので、`av==18.1.0` のピンにより次の 5 節のインストールで置き換わる（使い続けるなら後で入れ直す）。

```powershell
cd $Workspace
git clone https://github.com/PyAV-Org/PyAV.git
cd PyAV
git checkout f6f0a5e                 # Linux/Windows 両実機で検証済み。v18.1.0 に包含
$env:INCLUDE = "$env:INCLUDE;$Workspace\ffmpeg-n8.1-shared\include"
$env:LIB     = "$env:LIB;$Workspace\ffmpeg-n8.1-shared\lib"
uv build --wheel                     # -> dist\av-18.0.0-cp311-abi3-win_amd64.whl
uv pip install delvewheel
delvewheel repair dist\av-18.0.0-cp311-abi3-win_amd64.whl `
    --add-path $Workspace\ffmpeg-n8.1-shared\bin -w dist\repaired
uv pip install --reinstall (Get-Item dist\repaired\av-*.whl)
python -c "import av; from av.video.frame import CudaContext; print(av.ffmpeg_version_info); print(hasattr(CudaContext, 'current_ctx'))"
```

delvewheel は DLL をハッシュ付き名で `av.libs\` に同梱するため、torchcodec がロードする FFmpeg DLL とはプロセス内で別コピーになるが、Windows は DLL ごとにシンボル空間が独立しており問題ない。
