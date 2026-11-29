# Building Jasna for Windows

Windows で Jasna のセットアップを行い、**ソースから実行**する手順。

> **ブランチとベース。** 本ガイドは `0.12.4+modi`（upstream `d59f7e96` = v0.12.4 タグ）の手順です。GPU スタックのピンは upstream に追従しています（版は [5.3 節](#53-jasna-本体のインストール)）。ブランチが足している依存と、upstream に加えている変更とその理由は [changes_vs_upstream.md](changes_vs_upstream.md) にあります（依存は [8 節](changes_vs_upstream.md#8-ビルド依存パッケージング)）。
>
> **検証。** 現ベース `0.12.4+modi` は 2026-11-27 に Windows で検証しました（Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.14、Python 3.13.9）。全テスト、CLI 実走、LTX、GUI を確認しています。検証の内容と過去のベースの記録は[付録 B](#付録-b-本セットアップの履歴)に、Linux での検証は [building_linux.md](building_linux.md) にあります。
>
> **VALI は必須。** Windows では Kruk2 氏の VALI フォーク（`python_vali` 4.8.8）を自前でビルドして入れます（5.2 節）。`[nvidia]` extra は `python_vali==4.8.8` を固定していますが、4.8.8 は PyPI に公開されていません（PyPI の最新は 4.8.7 で、wheel は Linux 用だけ。2026-10-16 時点）。また jasna の VALI デコーダはフォークにしかない API を使います。そのため VS Build Tools と CUDA Toolkit が前提になります。
>
> **パッケージング。** このフォークはソースから実行します。実験的な Nuitka スクリプト（`scripts\build_nuitka.py`）で、本ガイドの venv から `jasna.exe` + `jasna-postprocess.exe` のスタンドアロン配布物を作れます（[frozen_build.md](frozen_build.md)、8 節）。リリース版の LTX 重み（暗号化されている）と支援者モデル（UNet 4x、SD 1.5）は upstream の公式リリースでしか動きません。平文の safetensors の LTX 重み（[kukkiri の重み](ltx_kukkiri.md)、[自前で学習したモデル](ltx_lora_training.md)）は、このフォークをソースから実行すれば動きます（frozen ビルドでは動きません）。

---

## 1. 前提ソフトウェア

| 種別 | 要件 | winget ID / 入手元 | 備考 |
|---|---|---|---|
| OS | Windows 10/11 x64 | n/a | PowerShell 7+ 推奨 |
| Git | Git for Windows | `Git.Git` | リポジトリ取得用 |
| uv | 最新版 | `astral-sh.uv` | Python の自動管理を含む |
| Python | 3.13 | n/a (uv が自動管理) | `uv venv --python 3.13` 実行時に未インストールなら自動取得。`requires-python` は `>=3.12` だが、本ガイドの検証は 3.13 のみ（3.14 は cu130 GPU スタックとの組み合わせが未検証） |
| NVIDIA Driver | **610+** | NVIDIA 公式 or NVIDIA App | 起動チェックが Windows では 610 以上を要求。GPU は compute capability 7.5+ |
| ffmpeg / ffprobe | **v8** shared ビルド | [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases) の `ffmpeg-n8.1-latest-win64-gpl-shared-*.zip` 推奨（下記） | 実行時の CLI（起動チェックが `ffprobe` のメジャーバージョン 8 を要求）と、VALI ビルドの `include\` / `lib\` / `bin\` |
| VS Build Tools | 2022 (Desktop development with C++) | `Microsoft.VisualStudio.2022.BuildTools` | **必須**。VALI フォーク wheel のビルド（5.2 節）用。Nuitka バンドル（[frozen_build.md](frozen_build.md)）でも使う |
| CUDA Toolkit | 13.x（13.2 で検証） | NVIDIA 公式インストーラー | **必須**。VALI ビルドの `nvcc` 用。実行時には使わない |

コンパイルするのは VALI フォーク wheel（5.2 節）だけです。torch / tensorrt の wheel が CUDA ランタイムを同梱し、PyAV も wheel で入るため、CUDA Toolkit はビルド時の `nvcc` のためだけに要ります。

### 1.1 ffmpeg の選択と PATH への追加

CLI（`ffmpeg.exe` / `ffprobe.exe`）だけなら gyan.dev の [release-full ビルド](https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-full.7z)でも足ります（起動チェックのエラーメッセージが案内するのもこれ）。しかし VALI のビルドには shared ビルドの `include\` / `lib\` / `bin\` が要ります。BtbN の **shared ビルド**を推奨するのは、同じ展開物で次の 3 つを賄えるためです:

- 実行時の CLI（`ffmpeg.exe` / `ffprobe.exe`）
- VALI フォークのビルド（5.2 節）がリンクする `include\` と `lib\`、wheel に同梱する `bin\` の DLL
- torchcodec バックエンド（オプション）が実行時に必要とする FFmpeg の DLL 群（`bin\` の `avcodec-62.dll` 等）

BtbN のリリースページには `n9.1` や `master` のビルドも並んでいます（2026-11-29 時点）。取るのは名前に **`n8.1`** が入ったものです。メジャーバージョンが 8 でない `ffprobe` は起動チェックが拒否します。

展開して `bin\` を PATH に追加します:

```powershell
$Workspace = "C:\jasna-dev"          # ← 任意のディレクトリ
# https://github.com/BtbN/FFmpeg-Builds/releases から
# ffmpeg-n8.1-latest-win64-gpl-shared-*.zip を取得し $Workspace\ffmpeg-n8.1-shared に展開
# （n9.1 や master のビルドは使えない）

$env:PATH = "$Workspace\ffmpeg-n8.1-shared\bin;$env:PATH"
ffmpeg -version                      # ffmpeg version n8.1 (メジャー 8) が表示されること
ffprobe -version
```

恒久化したい場合はユーザー環境変数の `Path` に `bin\` を追加する（新セッションから有効）。

### 1.2 winget で一括インストール

```powershell
winget install --id Git.Git       -e --source winget
winget install --id astral-sh.uv  -e --source winget

# VALI フォーク wheel のビルド（5.2 節）用:
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --silent `
  --override "--wait --quiet --add ProductLang En-us --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

NVIDIA ドライバ（610+）は NVIDIA 公式または NVIDIA App から導入する。CUDA Toolkit 13.x は NVIDIA 公式のインストーラーで入れる（既定の導入先は `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v<版数>`。13.2 なら `v13.2`）。

---

## 2. リポジトリのクローン

ここでクローンするのは `jasna` です。VALI フォークは 5.2 節でクローンします。

```powershell
$Workspace = "C:\jasna-dev"          # ← 任意のディレクトリ
mkdir $Workspace -Force | Out-Null
cd $Workspace

git clone -b modi https://github.com/sh202603/jasna.git   # modi ブランチ（本フォークの既定）
```

> 新しい PowerShell セッションでは再度 `$Workspace = "..."` を設定すること。

---

## 3. Python 仮想環境の作成

`jasna` リポジトリ配下に `.venv` を作る。以降の `uv pip` はすべてこの venv をアクティブにした状態で実行する。

```powershell
cd $Workspace\jasna
uv venv --python 3.13
.\.venv\Scripts\Activate.ps1
python --version                     # -> Python 3.13.x
```

uv の managed Python で問題ありません。

---

## 4. PyAV

ビルドするものはありません。GPU パスは PyAV の current_ctx API（torch が初期化した CUDA コンテキストを NVDEC/NVENC と共有する）と av 18.1 の CUDA stream 明示指定を使い、`pyproject.toml` は `av==18.1.0`（upstream の VALI wheel がリンクしているのと同じリリース）に固定しています。5 節のインストールで PyPI から解決されます。この wheel は十分新しい nv-codec-headers でビルドした FFmpeg 8 を同梱しており（`hevc_nvenc` は `lookahead_level` を受理）、BtbN ビルドも delvewheel 修復も関係しません。PATH に置く BtbN の `bin\` は CLI ツールと任意の torchcodec バックエンドのためだけのものです。

公式 wheel は Linux と Windows（2026-10-16）で検証済みです。v0.10.0 期の Windows 環境は暫定の自前ビルド wheel を使っており、そのコミットは 18.1.0 に含まれています。その経緯と、venv に暫定 wheel が残っているかの見分け方は[付録 B](#付録-b-本セットアップの履歴)にあります。

---

## 5. jasna 本体のインストール

Windows では次の順で入れる。`[nvidia]` extra は `python_vali==4.8.8` を固定しているが、4.8.8 は PyPI に無い。そこで先に Kruk2 氏のフォーク（[codeberg.org/Kruk2/vali](https://codeberg.org/Kruk2/vali)）から wheel をビルドし、jasna のインストール時に `--find-links` で渡す。

1. VALI のビルドに要るパッケージを venv に入れる（5.1 節）
2. VALI フォーク wheel をビルドする（5.2 節）
3. jasna 本体を入れる（5.3 節）
4. mmengine パッチを当てる（5.4 節）

### 5.1 ビルド用パッケージの導入

```powershell
cd $Workspace\jasna
uv pip install cmake ninja scikit-build "setuptools<81"
```

`uv venv` で作った venv には setuptools が入っていない。vali の `setup.py` は `pkg_resources` を import する。setuptools 80.x はその import に「`pkg_resources` は削除予定なので `Setuptools<81` に固定せよ」と警告するため、`<81` に固定する（80.10.2 で確認）。cmake、ninja、scikit-build は 5.3 節の `[dev]` でも入るが、ビルドの方が先なのでここで入れる。

### 5.2 VALI フォーク wheel のビルド

native デコードは、まず VALI NVDEC デコーダを試し、使えなければ PyAV へエスカレーションする（`JASNA_DECODE_BACKEND` 環境変数〔`auto` / `vali` / `pyav-hw` / `pyav-sw`〕でこの連鎖を明示指定できる。modi の `--video-backend` はその上位層で、`native` を選んだときにこの連鎖が働く）。jasna の VALI デコーダはフォークにしかない API `DecodeSingleSurfaceAsyncDetailed` を使う。この API を持たない wheel では、リーダーは警告を出して毎回 PyAV にフォールバックする。

前提（1 節で導入済みのもの）:

- **VS Build Tools 2022**（ビルドは vcvars64 を通した cmd セッションで行う）
- **CUDA Toolkit 13.x**（`nvcc`。vali の CMake は `CUDA_PATH` から toolkit を解決する）
- **FFmpeg 8 の shared ビルド**: vali の CMake は `FFMPEG_ROOT` を **`C:\Program Files\ffmpeg8` にハードコード**している（`src\CMakeLists.txt`）。`include\` / `lib\` / `bin\` を持つ shared ビルドをそこに置くか、1.1 節の展開物へ junction を張る（管理者権限の PowerShell で `New-Item -ItemType Junction -Path "C:\Program Files\ffmpeg8" -Target $Workspace\ffmpeg-n8.1-shared`）。
- ワークスペースのパスは短くする。深いフォルダ（vali の checkout が 150 文字程度）でビルドすると、CMake のコンパイラ検査で MSBuild が `error FTK1011`（追跡ログを作れない）を出して失敗した。同じ checkout を `subst` で短いドライブに割り当てるとビルドが通った。

```powershell
cd $Workspace
git clone https://codeberg.org/Kruk2/vali.git       # 既存 checkout があれば省略
cd vali
git checkout fc39271      # = 4.8.8 ピン: DecodeSingleSurfaceAsyncDetailed、ASF/VC-1 タイムスタンプ修正、decoder-open の GIL 解放、負の preroll seek（Windows ビルドは 2026-11-03 に確認）
git submodule update --init --recursive
```

既存の checkout で別のコミットに切り替えて再ビルドする場合は、前回の CMake キャッシュ `_skbuild\` を消してから行う。ビルド中に CMake が pybind11 をダウンロードするため、ネットワーク接続が要る。

ビルドは MSVC + CUDA の環境変数を通した **cmd セッション**で `setup.py bdist_wheel` を実行する（vcvars64 が PowerShell を汚さないよう bat 化が楽）:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CL=/utf-8"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cd /d <ワークスペース>\vali
<ワークスペース>\jasna\.venv\Scripts\python.exe setup.py bdist_wheel
REM -> dist\python_vali-4.8.8-cp313-cp313-win_amd64.whl
```

`CUDA_PATH` の `v13.2` は、入れた CUDA Toolkit の版に合わせる。`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\` の下にあるフォルダーの名前がそれである。`<ワークスペース>` は 2 節の `$Workspace` のパス（例: `C:\jasna-dev`）に置き換える。

Linux と違い、Windows の wheel は FFmpeg の DLL 群を `python_vali\` 内に同梱するため（CMake の `PYPI_BUILD=0` 既定）、delvewheel は不要。wheel は 5.3 節で `--find-links` から入れる。

ログの前半に `Trying 'Ninja (Visual Studio 18 2026 x64 v145)' generator - failure`、`error MSB8020`、`Configuring incomplete, errors occurred!` が何度か出る。これは scikit-build が使えるジェネレーターを順に試しているだけで、最後に `dist\` に wheel ができれば問題ない（5.1 節の最小構成の venv で、2026-10-16 にビルドと `DecodeSingleSurfaceAsyncDetailed` の存在を確認）。

> フォークコミット `fc39271`（= 4.8.8 ピン）は Linux と Windows で検証済み（Windows は 2026-11-03、RTX 5080 + CUDA 13.2 で上の bat のままビルドが通り、`DecodeSingleSurfaceAsyncDetailed` があり、GOP の途中で切った MP4 を `JASNA_DECODE_BACKEND=vali` と `pyav-hw` が同じ 122 フレームに復号）。その前の `0e5c01e`（4.8.8 ピン）は Linux と Windows で検証済み（2026-10-16。Windows は RTX 5060 Ti + CUDA 13.2 で上の bat のままビルドが通り、`JASNA_DECODE_BACKEND=vali` と `pyav-hw` の出力は映像ストリームの md5 が一致）。その前の `f4a67f8`（4.8.8 ピン）は 2026-08-13 に同じ機械で検証。前回検証はフォークコミット `3ad0d54`（= 4.8.7 ピン、2026-07-30、RTX 5080 + CUDA 13.2 + gyan.dev 8.1 shared）: パイプラインの 2 つのデコードパスが両方 VALI を通り、同梱テストクリップの出力は PyAV デコード時と**ビットストリーム md5 完全一致**、av wheel および torchcodec バックエンドとの共存も確認（av は delvewheel 同梱、vali は自前同梱、torchcodec は PATH 解決で、それぞれ別コピーの FFmpeg DLL を持つが、Windows は DLL ごとにシンボル空間が独立しており衝突しない）。

### 5.3 jasna 本体のインストール

GPU スタックは extras に分かれている（`nvidia` = NVIDIA スタック、`amd` = ROCm 用）。NVIDIA ビルドでは `nvidia` extra が `torch==2.12.1+cu130` / `torchvision==0.27.1+cu130` / `tensorrt==10.16.1.11` / `torch-tensorrt==2.12.0` / `nvidia-vfx==0.2.0.0` / `comfy-kitchen==0.2.38` / `triton-windows==3.7.1.post27` / `python_vali==4.8.8` を入れる。一部は標準の PyPI には存在しないため、**PyTorch の wheel インデックスと 5.2 節の wheel の置き場所を指定し、さらに 2 つのフラグが必要**:

```powershell
cd $Workspace\jasna
uv pip install -e .[dev,nvidia] `
    --find-links $Workspace\vali\dist `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

各フラグの役割:

- `--find-links $Workspace\vali\dist`: 5.2 節でビルドした `python_vali-4.8.8` の取得先。付け忘れると `python_vali==4.8.8` が解決できず失敗する
- `--extra-index-url https://download.pytorch.org/whl/cu130`: `torch+cu130` / `torchvision+cu130` / `torch-tensorrt+cu130` ホイールの取得先
- `--index-strategy unsafe-best-match`: `pyproject.toml` の `torch-tensorrt==2.12.0` を PyTorch インデックス上の `torch-tensorrt==2.12.0+cu130`（ローカルバージョン付き）で満たすために必要。デフォルトの first-index 戦略では拒否される
- `--prerelease=allow`: `torch-tensorrt` の推移依存 `nvidia-cuda-runtime-cu13==0.0.0a0` がプレリリース版のため必要

`[dev]` で `nuitka>=2.4`, `pytest`, `pytest-cov`, `scikit-build`, `cmake`, `ninja` が入る。`[nvidia]` で GPU スタック（torch cu130 / TensorRT / torch-tensorrt / nvidia-vfx / VALI）が入る — **指定を忘れると torch が入らず起動しない**。

入ったのがフォーク版の VALI であることを確認する:

```powershell
python -c "import python_vali as v; print(hasattr(v.PyDecoder, 'DecodeSingleSurfaceAsyncDetailed'))"   # -> True
# jasna を --log-level info で実行すると "Using VALI NVDEC decoder for <file>" が出る
```

`False` なら、フォークでない wheel が入っている。5.2 節の wheel で入れ直す:

```powershell
uv pip install --force-reinstall --no-deps (Get-Item $Workspace\vali\dist\python_vali-4.8.8-*.whl)
```

**注: `nvidia-vfx` は 0.2.0.0（VFX SDK 1.3.0）に固定している。** PyPI 上のエントリは殻で、上記インストール中に `pypi.nvidia.com` から実 wheel（Windows x64 は 436 MB）を取ってくる。0.2.0.0 は `--frame-generation-backend rtx`（[frame_generation.md](frame_generation.md)）の `VideoFrameGeneration` effect を提供し、TensorRT を同梱せず、torch の CUDA 13 ランタイムと並んで自前の `cudart64_12.dll` を持つ。wheel の取得、DLL ロード、cudart 12/13 の共存、`--fp8-recon` との cuDNN 併用は Windows（RTX 5080）で確認済み。0.1.0.1 が入った古い venv は `uv pip install nvidia-vfx==0.2.0.0` でその場で更新できる（[付録 B](#付録-b-本セットアップの履歴)）。

**オプション: torchcodec バックエンド。** 実験的な torchcodec のデコード/エンコード経路（`--video-backend torchcodec`/`auto`）を使う場合は、`torchcodec` extra を追加し、同じフラグで `.[dev,nvidia,torchcodec]` を入れる（PyPI の torchcodec は GPU 非対応版のため、PyTorch インデックスの `+cu130` 版を取らせるには `--extra-index-url` が要る）:

```powershell
uv pip install -e .[dev,nvidia,torchcodec] `
    --find-links $Workspace\vali\dist `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

これで `torchcodec>=0.15.0` が入る。torchcodec は実行時に FFmpeg の DLL 群を必要とするため、BtbN shared ビルドの `bin\` を PATH に置く（1.1節）。通常のセットアップには不要で、既定の `native` バックエンド（PyAV）は torchcodec なしで動作する。詳細は [torchcodec_backend.md](torchcodec_backend.md)。

**補足: FP8 復元バックエンドに追加のインストール手順は不要。** 依存 `nvidia-cudnn-frontend` と（Windows では）`triton-windows` は `pyproject.toml` の通常依存で、上記コマンドで一緒に入る。cuDNN ランタイム（9.17 以上）は torch cu130 wheel に同梱済み。機能は実行時 opt-in（`--fp8-recon`、FP8 対応 GPU sm89 以上が必要）で、使えない環境では TensorRT エンジンにフォールバックする。Windows 11 + RTX 5080 で実機検証済み。`--log-level info` で走らせると `CudnnFP8Upsample: enabled` が出る（既定の `--log-level error` ではこの行は出ない）。詳細は [fp8_recon.md](fp8_recon.md)。

**任意: TensorRT-RTX フレーバー。** `nvidia` の代わりに `nvidia-rtx` extra を入れると、TensorRT スタックが TensorRT-RTX（JIT コンパイル）に切り替わり、エンジンビルドが分単位から秒単位になる。両 extra は 1 つの venv に共存できないため、専用 venv を使う。エンジンは `.rtx` タグ付きの名前（`.rtx.win`）でキャッシュされるため、両フレーバーで 1 つの `model_weights` ディレクトリを共有できる。`nvidia-rtx` extra は torch 2.12.0 / torchvision 0.27.0 を固定しており、`nvidia` extra（2.12.1 / 0.27.1）と版が違う（torch-tensorrt-rtx は 2.12.1）。この venv にも 5.1 節のビルド用パッケージ（VALI wheel を venv ごとにビルドする場合）、5.3 節と同じ `--find-links`（`python_vali==4.8.8` も固定されている）、5.4 節の mmengine パッチが必要。詳細と実測値（Windows 11 / RTX 5060 Ti 検証済み）は [tensorrt_rtx.md](tensorrt_rtx.md)。


### 5.4 mmengine パッチの適用

`patches/fix_loading_mmengine_weights_on_torch26_and_higher.diff` を venv の mmengine 0.10.7 に当てる。diff は 4 ファイルを変更する:

- `mmengine/runner/checkpoint.py`: `torch.load` に `weights_only=False` を足す。torch 2.6 以降は既定が `weights_only=True` で、学習チェックポイント形式の BasicVSR++ の重み（287 MB の full 版の `lada_mosaic_restoration_model_generic_v1.2.pth` など）に入っている mmengine の `HistoryBuffer` を読めずに `Weights only load failed` で止まるため。6 節で置く通常版（78 MB）はこの変更がなくても読める
- `mmengine/model/__init__.py` と `mmengine/model/wrappers/__init__.py`: FSDP ラッパーの import を `torch.distributed.is_available()` のときだけにする（分散機能を持たない torch でも import できるようにする）
- `mmengine/dist/dist.py`: `from __future__ import annotations` を足す

> upstream は `7c64105` でこの diff の 1 行を `weights_only=True` に変えた。その版でも 6 節の通常版の `v1.2.pth` は読めるが、同じ名前の full 版（287 MB の学習チェックポイント）は読めない。このフォークは full 版などの学習チェックポイントも読めるよう `False` のまま同梱している（[changes_vs_upstream.md](changes_vs_upstream.md) 8 節）。full 版を `weights_only=True` でも読める形に変換する手順は [models.md の付録 A](models.md#付録-a-weights_onlytrue-で読めない復元モデルを変換する)。

Git for Windows に同梱の GNU patch で当てる（venv をアクティブにした状態で、`$Workspace\jasna` で実行する）。Python 製の `patch` パッケージ（1.16）は使わない。`model/__init__.py` の hunk（1 行ずれ）をエラーも出さずに飛ばすため。

```powershell
cd $Workspace\jasna

& "C:\Program Files\Git\usr\bin\patch.exe" -p1 --no-backup-if-mismatch -d .venv\Lib\site-packages `
    -i "$PWD\patches\fix_loading_mmengine_weights_on_torch26_and_higher.diff"
```

`-d` で先にディレクトリを移るため、`-i` は絶対パスで渡す。`model/__init__.py` で `Hunk #2 succeeded at 34 (offset 1 line).` と出るのは正常。

確認:

```powershell
Select-String -Path .venv\Lib\site-packages\mmengine\runner\checkpoint.py -Pattern "weights_only=False"
Select-String -Path .venv\Lib\site-packages\mmengine\model\__init__.py -Pattern "is_available"
# → どちらも 1 行ヒットすれば適用済み
```

> パッチは mmengine を入れ直すと消える（`uv pip install` が mmengine を入れ直すのは、版が変わったときと `--reinstall` を付けたとき）。消えたら再度当てる。当て済みの venv に当て直すと `Hunk #1 FAILED` などで失敗する。旧版や upstream 版の diff が当たっている venv も同じで、その場合は mmengine を素の状態に戻してから当てる: `uv pip install --reinstall --no-deps mmengine==0.10.7`。

### 5.5 YOLO 検出モデルに追加パッケージは不要

YOLO 系検出モデル（`lada-yolo-*`、`zelefans-vr-yolo-v2`）は、TensorRT エンジンをビルドする前に ultralytics（通常依存。8.4.96 以上）が ONNX へエクスポートする。`onnx` は通常依存として入っており、エクスポートは `simplify=False` で走るため `onnxslim` も `onnxruntime` も要らない。RF-DETR モデルは事前ビルド済みの `.onnx` を TensorRT が直接パースする。


---

## 6. モデルウェイトとアセットの配置

`$Workspace\jasna\model_weights\` に以下のファイルを置く（upstream のリリースパッケージから取り出す）:

- `lada_mosaic_restoration_model_generic_v1.2.pth`（78 MB の通常版。同じ名前で 287 MB の full 版も出回っている。違いは [models.md の付録 A](models.md#付録-a-weights_onlytrue-で読めない復元モデルを変換する)）
- `rfdetr-v6.onnx`（v0.9.0 以降の既定検出器。4K 向け `rfdetr-v6-large.onnx` と VR180 向け `rfdetr-vr-v1.onnx` は任意、旧 `rfdetr-v5.onnx` も引き続き使える）
- `lada_mosaic_detection_model_v4_fast.pt`
- `lada_vr_mosaic_detection_model_v2_accurate.pt`（VR180 向け YOLO 検出モデル `zelefans-vr-yolo-v2` の実体）

ソースから実行すると Jasna は `model_weights\` を自動解決する（付録 A.1）ため、ここに置くだけでよい。

検出モデルは `model_weights\` にあるファイルから自動発見されるため、4 つ目が無くても他機能は動作する。その場合は `zelefans-vr-yolo-v2` がモデル一覧に現れず、VR180 の検出に使えないだけである。

テストクリップ 2 本は通常リポジトリに同梱され `$Workspace\jasna\assets\`（`test_clip1_1080p.mp4`, `test_clip1_2160p.mp4`）にある。無い場合は upstream リリースから抽出する。

### 6.1 オプション: RIFE フレーム補間モデル (`--frame-generation` 用)

フレーム生成 (`--frame-generation {2x,4x}`) を `rife` バックエンド（`--frame-generation-backend rife`）で使う場合のみ必要。RTX 40 シリーズ以降なら `--frame-generation-backend rtx`（5 節で入る `nvidia-vfx` wheel の NVIDIA RTX Video Frame Generation）は重みを一切必要としない（[frame_generation.md](frame_generation.md)）。RIFE 重みは**同梱されない**（非商用条項のため）ので、`scripts/make_rife_torchscript.py` で TorchScript チェックポイントを自分で作成する。

1. Practical-RIFE をクローンし、4.x のモデルパッケージ（**v4.25 で動作確認**）をダウンロードして `<repo>\train_log\` に `RIFE_HDv3.py`, `IFNet_HDv3.py`, `flownet.pkl` が揃う状態にする:
   ```powershell
   git clone https://github.com/hzwer/Practical-RIFE
   # README に従いモデルパッケージを Practical-RIFE\train_log\ にダウンロード・展開
   ```
2. プロジェクトの venv で TorchScript に変換する（`$Workspace\jasna` で実行）:
   ```powershell
   .\.venv\Scripts\python.exe scripts\make_rife_torchscript.py `
       --rife-repo C:\path\to\Practical-RIFE `
       --output model_weights\rife.pth --validate
   ```

**ソースから実行**する場合は `model_weights\rife.pth` を自動で参照する（他のウェイトと同じリゾルバ経由。または `JASNA_MODEL_WEIGHTS_DIR` をそれを含むフォルダに向ける）。詳細手順: [frame_generation.md](frame_generation.md)。

### 6.2 オプション: FlashVSR 二次復元（実験的）

FlashVSR（`--secondary-restoration flashvsr` / `flashvsr-inline`）は別リポジトリのチェックアウトと専用 venv を必要とする。チェックアウトには fork [`sh202603/FlashVSR_plus`](https://github.com/sh202603/FlashVSR_plus) を使う（inline に要る tiny-long の修正と `--flashvsr-accel` の高速化を含み、`uv sync` で依存が揃う）。Windows 対応済み。16 GB カードの 1080p では `--flashvsr-tiles 2` を使う（inline は `--max-clip-size`（既定 90）にそのまま従い、かつての 32 フレーム上限は無い）。セットアップ手順は [flashvsr.md](flashvsr.md) を参照。

---

### 6.3 オプション: SeedVR2 一次復元（実験的）

SeedVR2（`--restoration-model-name seedvr2`）は別リポジトリ `ComfyUI-SeedVR2_VideoUpscaler` のチェックアウトと専用 venv、`model_weights/` への LoRA（約 90 MB）配置を必要とする。パッチは不要で、jasna の venv には何も入らない。セットアップ手順は [seedvr2.md](seedvr2.md) を参照。

---

### 6.4 オプション: SwiftVR 二次復元と SwiftVR distill（実験的）

SwiftVR（`--secondary-restoration swiftvr` / `swiftvr-inline`。`--ltx-crop-vsr` の `swiftvr` バックエンドも同じ）は fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR)（`modi` ブランチ）のチェックアウトと `uv sync` の専用 venv、約 20 GB のチェックポイントを必要とする。小さな蒸留モデル（`--secondary-restoration swiftvr-distill`。`--ltx-crop-vsr` の `swiftvr-distill` バックエンドも同じ）は [okatti/swiftvr-distill](https://huggingface.co/okatti/swiftvr-distill) の `swiftvr-distill.pt` を `model_weights\` に置くだけでよい。セットアップ手順と Windows での注意事項は [swiftvr.md](swiftvr.md) を参照。

---

### 6.5 オプション: RelayVSR（全画面アップスケールと LTX window の描き直し）

RelayVSR は 3 か所で使える。`jasna-postprocess --upscale relayvsr`（復元済みの動画の全画面アップスケール）、本体の `--upscale relayvsr`（復元と同じ実行で拡大）、LTX モデルでの `--secondary-restoration relayvsr`（window の描き直し）で、いずれも CLI のみである。fork [`sh202603/RelayVSR`](https://github.com/sh202603/RelayVSR)（`windows-support` ブランチ）のチェックアウトと `uv sync --locked --extra cu128` の専用 venv、倍率ごとの重み（2 倍用と 4 倍用は別の組）を必要とし、チェックアウトの場所を `--relayvsr-repo` で渡す。jasna の venv には何も入らない。セットアップ手順は [postprocess.md の「RelayVSR に必要なもの」](postprocess.md#relayvsr-に必要なもの)、LTX window での使い方は [changes_vs_upstream.md の 3.10](changes_vs_upstream.md#310-ltx-実行中の-window-を-swiftvr-で描き直す--secondary-restoration-swiftvr-inline--swiftvr-distill) を参照。

---

### 6.6 オプション: kukkiri の LTX 重み

[kukkiri](https://github.com/treehog2/kukkiri) が平文の safetensors で公開しているモザイク復元用の LTX-2.5 重み（`kiyo-ltx-v1`）は、同梱のスクリプト `scripts\ltx_lora_training\convert_kukkiri_ltx.py` で変換すると、jasna の LTX 経路で使える（CLI は `--restoration-model-name ltx --restoration-model-path <変換先のフォルダー>`、GUI は変換先を `model_weights\ltx-restore\` にする）。重みは jasna に含まれず、配布元から各自で取得する（14.8 GB。変換後の transformer が別に 13.4 GB）。変換に追加のパッケージは要らない。16 GB の GPU で確認しており、frozen ビルドでは使えない。二次復元には `rtx-super-res` のほか、6.4 節の SwiftVR と 6.5 節の RelayVSR も選べる。手順は [ltx_kukkiri.md](ltx_kukkiri.md) を参照。

---

## 7. ソースから実行 / 動作確認

1〜6節が完了したら、venv 内でソースチェックアウトから直接 Jasna を実行する:

```powershell
cd $Workspace\jasna
python -m jasna --version    # -> 0.12.4+modi
python -m jasna --help
python -m jasna --input assets\test_clip1_1080p.mp4 --output $env:TEMP\out.mp4   # 短いクリップを処理
python -m jasna              # GUI を起動（引数なし）
```

> **GUI の起動は `python -m jasna`（引数なし）です。** console script の `jasna` は `jasna.main:main` に直結しており、引数なしでも GUI ディスパッチ（`jasna\__main__.py`）を通りません。frozen ビルド（`jasna.exe`）の引数なし起動だけが GUI に入ります。CLI も `python -m jasna` で起動するのを勧めます。console script の `jasna` は `__main__.py` が先に行う設定（`CUDA_MODULE_LOADING=LAZY`、`OMP_WAIT_POLICY=passive`、マルチプロセスの子プロセスを止めるガード）を通りません。

確認事項:

- `ffmpeg` / `ffprobe`（v8）が `PATH` 上にあること（1.1節）。
- NVIDIA ドライバが **610 以上**であること（起動チェックが拒否します）。
- インストールパスが ASCII のみであること（起動時に強制。ユーザー名に非 ASCII を含む環境では展開先に注意）。

> **最初の処理実行は遅い。** 初回使用時に GPU 向け TensorRT エンジンがコンパイルされる（15〜60 分）。`model_weights\` 内のウェイト隣（`<モデル名>_sub_engines\` 等）にキャッシュされ、以降は再利用される。v0.9.1 ベース以降のエンジンキャッシュはそのまま有効である（TensorRT は 10.16.1.11 のまま）。v0.12.4 ベースからエンジンのファイル名に GPU のアーキテクチャが入った（RTX 50 系なら `.sm120.win.engine`）。それより前の名前のエンジンは最初に使うときに改名され、GPU が 1 枚の PC では再コンパイルは起きない（GPU が複数ある PC では改名されず、コンパイルし直しになる。[付録 B](#付録-b-本セットアップの履歴)）。`--max-clip-size` の変更で再コンパイルされることもない。

### 7.1 次回からの起動

1〜6 節は一度だけ行えばよい。次回からは、新しい PowerShell を開いて次の 3 行を実行する:

```powershell
cd C:\jasna-dev\jasna                # 2 節でクローンした場所
.\.venv\Scripts\Activate.ps1         # venv を有効にする（プロンプトの先頭に (jasna) が付く）
python -m jasna                      # GUI。CLI なら引数を付ける
```

1.1 節で ffmpeg の `bin\` をユーザー環境変数の `Path` に入れていない場合は、起動の前に同節の `$env:PATH = ...` の行も毎回実行する（`$env:PATH` への代入は、その PowerShell を閉じると消える）。

---

## 8. パッケージング / frozen ビルド

このフォークは独自の実験的 Nuitka ビルドスクリプト（`scripts\build_nuitka.py`）を同梱しており、本ガイドの venv から `jasna.exe` と `jasna-postprocess.exe` から成るスタンドアロン配布物を生成できます。手順、バンドルの構成、制限は [frozen_build.md](frozen_build.md) にあります。スクリプトはブランチに追従しています（PyAV メディア層、rfdetr-v6 検出器、CUDA カーネル一式、外部復元器の worker スクリプト）が、ベースを上げるごとに Windows で再ビルドと動作確認が必要です。

upstream 自身のパッケージングツール（同じく Nuitka ベース）は**プライベートな submodule（`jasna/protection`）**にあり、このフォークには含まれません。この submodule に依存する機能（`unet-4x`、SD1.5 inpaint、ライセンス認証）は、このフォークの凍結ビルドでは動きません。

---

## トラブルシューティング

### PyAV / FFmpeg

- **エンコード開始直後に `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']`**
  PyAV が古い nv-codec-headers の FFmpeg にリンクされている。公式 PyPI wheel（18.1 以降は対応 FFmpeg を同梱）では起きないため、`uv pip install --reinstall "av>=18.1"` で入れ直す。あえて自前ビルドする場合は付録 B.1 のとおり `INCLUDE` / `LIB` を BtbN ビルドに向ける。

- **`import av` が `ImportError: DLL load failed while importing _core` で失敗する**
  自前ビルドの wheel を delvewheel なしでインストールしている。Python 3.8+ は拡張モジュールの依存 DLL を PATH から探さないため、BtbN の `bin\` を PATH に置くだけでは解決しない。付録 B.1 の delvewheel repair を適用した wheel を入れ直すか、`uv pip install --reinstall "av>=18.1"` で公式 wheel に切り替える。

- **PyAV のビルドが `fatal error C1083: libavcodec/avcodec.h` で失敗する**
  FFmpeg の場所がコンパイラに伝わっていない。`PKG_CONFIG_PATH` は Windows では無視される（setup.py が pkg-config を呼ばない）。付録 B.1 のとおり `INCLUDE` / `LIB` に BtbN 展開物の `include` / `lib` を追記する。

- **エンコーダ/デコーダ初期化時に `current_ctx` 関連の `TypeError` 等で失敗する**
  av が 18.0.0 のまま（PyPI の旧リリース、またはバージョン表記が同じ `18.0.0` の暫定自前ビルド wheel）。`uv pip install "av>=18.1"` で入れ直す（4節）。

- **Jasna が起動拒否: ffprobe のバージョン違い**
  起動チェックは `ffprobe` の**メジャーバージョン 8** を要求する。v8 ビルドの `bin\` を `PATH` に追加する（1.1節）。

- **torchcodec バックエンドで FFmpeg DLL（`avcodec-62.dll` 等）が見つからない**
  torchcodec は実行時に FFmpeg の shared DLL を必要とする。BtbN shared ビルドの `bin\` を `PATH` に置く（1.1節）。

### jasna インストール

- **`uv pip install -e .[dev,nvidia]` が `python_vali==4.8.8` を解決できずに失敗する**
  4.8.8 は PyPI に無い。5.2 節で VALI フォーク wheel をビルドし、`--find-links $Workspace\vali\dist` を付けて再実行する（5.3 節）。

- **VALI のビルドが `ModuleNotFoundError: No module named 'pkg_resources'` で失敗する**
  setuptools 81 以降が入っている。`uv pip install "setuptools<81"` で戻す（5.1 節）。

- **VALI のビルドが `error FTK1011` で失敗する**
  パスが長すぎる。ワークスペースを短いパスに移すか、`subst` で短いドライブに割り当てる（5.2 節）。

- **`uv pip install -e .[dev,nvidia]` が `No solution found ... no version of torch==2.12.1+cu130` で失敗する**
  PyTorch インデックスが未指定。`--extra-index-url https://download.pytorch.org/whl/cu130` を追加する。

- **`uv pip install -e .[dev,nvidia]` が `torch-tensorrt==2.12.0+cu130 ... unsatisfiable` で失敗する**
  uv のデフォルト index 戦略は first-index 限定で、`torch-tensorrt==2.12.0` を PyTorch インデックスの `2.12.0+cu130`（ローカルバージョン付き）で満たすことを拒否する。さらに推移依存 `nvidia-cuda-runtime-cu13==0.0.0a0` はプレリリース。`--index-strategy unsafe-best-match --prerelease=allow` を追加する（5節）。

### ランタイム

- **Jasna が `.pth`/`.onnx`/`.pt` で `FileNotFoundError`**
  `model_weights\` のファイル欠落、またはリゾルバが別の場所を見ている。6 節のウェイトを `$Workspace\jasna\model_weights\` に置くか、`JASNA_MODEL_WEIGHTS_DIR` をそれらが入ったフォルダに設定する。

- **起動時に NVIDIA ドライバのバージョンで拒否される**
  Windows の最低要件は **610** です。NVIDIA 公式からドライバを更新する。

- **BasicVSR++ の読み込みが `Weights only load failed ... HistoryBuffer` で失敗する**
  置いてある `v1.2.pth` が 287 MB の full 版（学習チェックポイント）で、mmengine パッチが当たっていないか、upstream 版（`weights_only=True`）が当たっている。5.4 節のとおり mmengine を素に戻して同梱の diff を当てるか、6 節の通常版に差し替えるか、[models.md の付録 A](models.md#付録-a-weights_onlytrue-で読めない復元モデルを変換する) の手順で full 版を変換する。

- **初回起動が極端に遅い**
  異常ではない。TensorRT エンジン初回コンパイルに 15〜60 分かかる。`model_weights\` 内のウェイト隣にキャッシュされ 2 回目以降は高速化される。

---

## 付録 A: 本セットアップが依存するブランチ側の変更

以下はブランチのソースに適用済みの変更です。独立した `.patch` ファイルは同梱しません（同梱する 2 つのパッチ、mmengine 用と FlashVSR_plus 用は別パッケージに当てるものです。5.4 節と [flashvsr.md](flashvsr.md)）。ブランチの変更の全体は [changes_vs_upstream.md](changes_vs_upstream.md) にあります。

### A.1 `model_weights\` ディレクトリの自動解決

`jasna/model_weights_resolver.py` が `model_weights\` を次の順で探します: 環境変数 `JASNA_MODEL_WEIGHTS_DIR`、実行ファイルの隣（frozen ビルドのみ）、カレントディレクトリ、`jasna` パッケージの隣（ソースツリー）。最初に見つかったものを使い、どこを採用したかは `--log-level info` で起動時にログに出ます。CLI、検出モデルレジストリ、エンジンパス、GUI はハードコードの `Path("model_weights")` ではなくこれを経由するので、CLI は任意のディレクトリから実行でき、6 節はファイルを置くだけで済みます。

### A.2 torchcodec バックエンド向けの DLL 検索パス

Windows は拡張モジュールの依存 DLL を `PATH` から探さないため、torchcodec バックエンドのモジュール（`jasna/media/torchcodec_decoder.py`、`torchcodec_encoder.py`）は torchcodec パッケージのディレクトリと `CUDA_PATH\bin`（設定時）を `os.add_dll_directory()` で登録し、ブランチは upstream の `jasna/packaging/windows_dll_paths.py` に `torchcodec`、`tensorrt_rtx_libs`、同梱 `tools\`（frozen ビルドの FFmpeg 8 DLL）のディレクトリを足しています。`windows_dll_paths.py` は frozen ビルドでだけ働き、ソース実行では何もしません（`is_frozen()` でなければ即 return）。native の PyAV 経路にはどれも不要です。torchcodec が素の名前（`avcodec-62.dll` など）でリンクする FFmpeg DLL は、`PATH` 上の shared ビルド（1.1 節）か frozen ビルドの `tools\` から供給する必要があります。

---

## 付録 B: 本セットアップの履歴

ベースごとのソース実行手順の変化と、本ガイドを Windows で検証した時点（新しい順）。不要になった手順は要約だけを残し、全文は本ファイルの git 履歴にあります。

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
