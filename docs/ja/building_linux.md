# Building Jasna for Linux

Linux で Jasna のセットアップを行い、**ソースから実行**する手順です。

> **ブランチとベース。** 本ガイドは `0.13.2+modi`（upstream `187a28a1` = v0.13.2 タグ）の手順です。GPU スタックのピンは upstream のものです（版は [5.3 節](#53-jasna-本体のインストール)）。upstream に加えている変更とその理由は [changes_vs_upstream.md](changes_vs_upstream.md) にあります。
>
> **検証済み**: Ubuntu 26.04 LTS + RTX 5080、2026-12-20（`0.13.2+modi`）。実施内容と過去ベースは[付録 B](#付録-b-本セットアップの履歴)。他のディストリでも動作しますが、パッケージ名や ffmpeg の導入手順は異なります。
>
> **`0.13.1+modi` から更新する場合**は [9 節](#9-0131modi-からの更新)だけを読めば足ります。
>
> **VALI は必須。** Kruk2 氏の VALI フォーク（`python_vali` 4.8.8）を自前でビルドして入れます（5.2 節）。4.8.8 は PyPI に無く、jasna の VALI デコーダはフォークにしかない API を使います。そのため CUDA Toolkit と FFmpeg の dev パッケージが前提になります。
>
> **ソースから実行します。** このフォークに Linux 向け frozen バイナリはありません。リリース版の LTX 重み（暗号化されている）と支援者モデル（UNet 4x、SD 1.5）は upstream の公式リリースでしか動きません。平文の safetensors の LTX 重み（[kukkiri の重み](ltx_kukkiri.md)、[自前で学習したモデル](ltx_lora_training.md)）はこのフォークで動きます。

---

## 0. このガイドの使い方

人が上から順に読んでも、AI エージェントに手順ごとの実行と確認を任せても進められるように、次の規約で書いています。

- **手順は S1〜S8 の 8 つ**で、下の表の順に実行します。各手順は「コマンド」と「合格の確認」の組です。確認のコマンドが期待どおりの出力にならないうちは、次の手順へ進みません。失敗したら[トラブルシューティング](#トラブルシューティング)の該当する項目（T1〜T14）を見ます。
- **コードブロックは 1 つずつ単独で実行できます。** 各ブロックは先頭で `WORKSPACE` を定義し直し（未設定なら `$HOME/jasna-dev`）、`cd` してから始まります。venv は activate せず、`.venv/bin/python` と `uv pip`（`VIRTUAL_ENV` 指定）を明示します。前のブロックのシェルの状態（カレントディレクトリ、環境変数）には頼りません。
- **変数は 2 つだけ**です。`WORKSPACE`（作業ルート。既定 `$HOME/jasna-dev`）と `CUDA_HOME`（CUDA Toolkit の場所。既定 `/usr/local/cuda-13.3`）。別の場所を使うなら、実行前に `export` しておきます。
- **手順は繰り返し実行できます**（すでに済んでいれば何も変えない）。例外は表の備考に書きます。
- **最後に `scripts/check_setup.py` が全体を検査します**（S7）。依存のピン、VALI フォークの API、GPU とドライバ、ffprobe、モデルの配置を 1 回で確かめ、失敗した項目ごとに直す節を示します。失敗があれば終了コードは 1 です。環境を直すたびに、これを実行し直せば足ります。

| 手順 | 内容 | 種別 | 目安 | 合格の確認 |
|---|---|---|---|---|
| S1 | システムパッケージ、uv（[1 節](#1-前提ソフトウェア)） | **sudo が要る** | 2〜5 分 | `ffprobe -version` が 8 系、`nvcc --version` が 13 系 |
| S2 | リポジトリのクローン（[2 節](#2-リポジトリのクローン)） | 自動 | 1 分 | `git -C "$WORKSPACE/jasna" branch --show-current` が `modi` |
| S3 | Python 3.13 の venv（[3 節](#3-python-仮想環境の作成)） | 自動 | 数秒 | `.venv/bin/python --version` が 3.13 系 |
| S4 | VALI フォーク wheel のビルド（[5.1](#51-ビルド用パッケージの導入)、[5.2](#52-vali-フォーク-wheel-のビルド)） | 自動（ネットワーク要） | 3〜10 分 | `vali/dist/python_vali-4.8.8-*.whl` がある |
| S5 | jasna 本体のインストール（[5.3](#53-jasna-本体のインストール)） | 自動（約 6 GB をダウンロード） | 5〜15 分 | `.venv/bin/python -m jasna --version` が `0.13.2+modi` |
| S6 | モデルウェイトの配置（[6 節](#6-モデルウェイトとアセットの配置)） | **人手**（upstream のリリースから取り出す） | 5 分 | `model_weights/` に必須の 2 ファイルがある |
| S7 | 全体の検査（[7.1](#71-全体の検査)） | 自動 | 10 秒 | `check_setup.py` の終了コードが 0 |
| S8 | 動作確認の実行（[7.2](#72-動作確認の実行)） | 自動（GPU を使う） | 初回 15〜60 分、2 回目から 1 分以内 | 出力が 300 フレーム |

AI エージェントに任せるときの注意:

- **S1 は sudo、S6 は人手です。** エージェントにはコマンドを提示させ、実行は人が行うか、権限を与えたうえで行わせます。S6 のモデルは upstream のリリースパッケージに入っており、このガイドのコマンドでは取得できません。
- **S8 の初回は TensorRT エンジンのコンパイルで 15〜60 分かかります。** ログが数分止まって見えても異常ではありません。タイムアウトは 90 分以上にします。
- **GPU を使う手順（S7 の一部と S8）は同時に 2 つ走らせません。**
- **出力の動画が正しく復元されているかの目視は人が行います。** このガイドの確認はフレーム数と終了コードまでです。
- オプションの機能（6.1〜6.4 節）は S1〜S8 が合格してから足します。

---

## 1. 前提ソフトウェア

| カテゴリ | 要件 | 入手元 | 備考 |
|---|---|---|---|
| OS | Ubuntu 26.04 x64（または同等） | n/a | 26.04 で検証。`apt` に ffmpeg 8 がある |
| ビルドツール | `build-essential`, `pkg-config` | apt | VALI フォーク wheel のビルド（5.2 節）用 |
| Python | **3.13 + 3.13-dev + 3.13-tk** | apt | `requires-python` は `>=3.12` だが、本ガイドの検証は 3.13 のみ（Ubuntu 26.04 の既定 `python3` = 3.14 は cu130 GPU スタックとの組み合わせが未検証）。`python3.13-dev` は VALI wheel のビルドに、`python3.13-tk` は GUI の実行に必要 |
| uv | 最新 | [astral.sh/uv](https://docs.astral.sh/uv/) | venv を管理 |
| NVIDIA ドライバ | **580+** | ディストリ / NVIDIA | 起動チェックが Linux では 580 以上を要求。GPU は compute capability 7.5+ |
| ffmpeg / ffprobe | **v8**（実行時 CLI） | apt | 起動チェックが `ffprobe` のメジャーバージョン 8 を要求 |
| FFmpeg 8 dev | `libavcodec-dev` ほか | apt | VALI のビルドがリンクする（実行時も distro の FFmpeg ライブラリを使う） |
| CUDA Toolkit | 13.x（`/usr/local/cuda-13.3` で検証） | NVIDIA | VALI ビルドの `nvcc` 用。実行時には使わない |

コンパイルするのは VALI フォーク wheel（5.2 節）だけです。PyAV を含むほかの GPU 系パッケージはすべて wheel で入ります。

### 1.1 システムパッケージのインストール

**S1（sudo が要る）。** CUDA Toolkit と NVIDIA ドライバは、NVIDIA の手順で別に入れておきます。

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential pkg-config \
  python3.13 python3.13-dev python3.13-tk \
  ffmpeg \
  libavcodec-dev libavformat-dev libavutil-dev libswresample-dev libswscale-dev
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
```

**合格の確認:**

```bash
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.3}"
/usr/bin/python3.13 --version                       # -> Python 3.13.x
ffprobe -version | head -1                          # -> ffprobe version 8.x
"$CUDA_HOME/bin/nvcc" --version | grep release      # -> release 13.x
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader   # -> ドライバ 580 以上
uv --version
```

> `uv` を入れた直後は、新しいシェルを開くか `export PATH="$HOME/.local/bin:$PATH"` を実行します。apt の ffmpeg は CLI としてだけ使います（PyPI の av wheel は自前の FFmpeg を同梱します）。`libav*-dev` は VALI のビルドが distro の FFmpeg にリンクするために入れます。

---

## 2. リポジトリのクローン

**S2。** ここでクローンするのは `jasna` です。VALI フォークは 5.2 節でクローンします。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; mkdir -p "$WORKSPACE"; cd "$WORKSPACE"
[ -d jasna/.git ] || git clone -b modi https://github.com/sh202603/jasna.git
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
git -C "$WORKSPACE/jasna" branch --show-current     # -> modi
grep -n '^__version__' "$WORKSPACE/jasna/jasna/__init__.py"   # -> "0.13.2+modi"
```

---

## 3. Python 仮想環境の作成

**S3。** `jasna` リポジトリ配下に `.venv` を、システムの `python3.13` から作成します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
[ -x .venv/bin/python ] || uv venv --python /usr/bin/python3.13 .venv
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
"$WORKSPACE/jasna/.venv/bin/python" --version       # -> Python 3.13.x
```

> **`--python` はパス（`/usr/bin/python3.13`）で渡します。** バージョン要求形式（`--python 3.13`）や省略にすると、uv が managed CPython を取得したり、Ubuntu 26.04 の既定 `python3`（3.14）を拾うことがあります。3.14 になっていたら `rm -rf .venv` してから作り直します（T5）。`uv run` は使いません（venv を作り直してしまうことがあります）。

---

## 4. PyAV

ビルドするものはありません。`pyproject.toml` は `av==18.1.1` に固定しており、5.3 節のインストールで PyPI から入ります。この wheel は十分新しい nv-codec-headers でビルドした FFmpeg 8 を同梱しており、distro の FFmpeg にリンクすることはありません。

---

## 5. jasna 本体のインストール

`[nvidia]` extra は `python_vali==4.8.8` を固定していますが、4.8.8 は PyPI にありません。そこで先に Kruk2 氏のフォーク（[codeberg.org/Kruk2/vali](https://codeberg.org/Kruk2/vali)）から wheel をビルドし、jasna のインストール時に `--find-links` で渡します。順序は 5.1 → 5.2 → 5.3 → 5.4 です。

### 5.1 ビルド用パッケージの導入

**S4 の前半。**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install cmake ninja scikit-build "setuptools<81"
```

`uv venv` で作った venv には setuptools が入っていません。vali の `setup.py` は `pkg_resources` を import するので、それを持つ `setuptools<81` に固定します。

### 5.2 VALI フォーク wheel のビルド

**S4 の後半。** native デコードは、まず VALI NVDEC デコーダを試し、使えなければ PyAV へエスカレーションします（環境変数 `JASNA_DECODE_BACKEND` = `auto` / `vali` / `pyav-hw` / `pyav-sw`、既定 `auto`）。jasna の VALI デコーダはフォークにしかない API `DecodeSingleSurfaceAsyncDetailed` を使います。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.3}"; cd "$WORKSPACE"
[ -d vali/.git ] || git clone https://codeberg.org/Kruk2/vali.git
cd vali
git fetch --quiet origin && git checkout fc39271      # = 4.8.8 ピン
git submodule update --init --recursive
if ! ls dist/python_vali-4.8.8-cp313-*.whl >/dev/null 2>&1; then
  rm -rf _skbuild
  CUDACXX="$CUDA_HOME/bin/nvcc" \
  CUDAToolkit_ROOT="$CUDA_HOME" \
  CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc" \
  VIRTUAL_ENV="$WORKSPACE/jasna/.venv" \
    uv build --wheel --no-build-isolation
fi
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
ls "$WORKSPACE"/vali/dist/python_vali-4.8.8-cp313-*.whl     # -> wheel が 1 つ
```

- distro の `/usr/bin/nvcc` 単体では CMake の `FindCUDAToolkit` を満たせないため、toolkit のパスを明示しています。
- `--no-build-isolation` は、5.1 節で venv に入れた setuptools を使わせるためです。
- ビルド中に CMake が pybind11 をダウンロードするため、ネットワーク接続が要ります。
- wheel は distro の FFmpeg にリンクし、何も同梱しません。
- すでに wheel があれば再ビルドしません。作り直すときは `dist/` の wheel を消してから実行します。

### 5.3 jasna 本体のインストール

**S5。** `nvidia` extra が入れる GPU スタックは `torch==2.12.1+cu130` / `torchvision==0.27.1+cu130` / `tensorrt==10.16.1.11` / `torch-tensorrt==2.12.0` / `nvidia-vfx==0.2.0.0` / `comfy-kitchen==0.2.38` / `python_vali==4.8.8` です。一部は既定の PyPI に無いので、5.2 節の wheel の置き場所と PyTorch cu130 インデックスを指定します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install -e '.[dev,nvidia]' \
    --find-links "$WORKSPACE/vali/dist" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    --prerelease=allow
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python -m jasna --version                 # -> 0.13.2+modi
.venv/bin/python -c "import python_vali as v; print(hasattr(v.PyDecoder, 'DecodeSingleSurfaceAsyncDetailed'))"   # -> True
```

各フラグの理由:

- `--find-links "$WORKSPACE/vali/dist"`：5.2 節でビルドした `python_vali-4.8.8` の入手元。付け忘れると `python_vali==4.8.8` が解決できず失敗する（T6）。
- `--extra-index-url https://download.pytorch.org/whl/cu130`：`torch+cu130` / `torch-tensorrt+cu130` wheel の入手元（T8）。
- `--index-strategy unsafe-best-match`：`torch-tensorrt==2.12.0` をインデックスの local-version リリース `2.12.0+cu130` で満たせるようにする（T9）。
- `--prerelease=allow`：推移依存（`nvidia-cuda-runtime-cu13`）がプレリリース。
- `[nvidia]` を忘れると torch が入らず起動しません。`[dev]` は `nuitka`、`pytest`、`pytest-cov`、`scikit-build`、`cmake`、`ninja` を入れます。

VALI の確認が `False` なら、フォークでない wheel が入っています。5.2 節の wheel で入れ直します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install --force-reinstall --no-deps "$WORKSPACE"/vali/dist/python_vali-4.8.8-*.whl
```

`nvidia-vfx` 0.2.0.0 の PyPI 上のエントリは 4 KB の殻で、インストール中に `pypi.nvidia.com` から実 wheel（443 MB）を取ってくるため、追加のインデックス指定は要りません。

### 5.4 オプション: トレーナーが保存した BasicVSR++ の checkpoint を読む（mmengine）

**通常は何もしません。** upstream は v0.13.1 で mmengine を依存から外し、同梱していた mmengine パッチも削除しました。upstream が配布する BasicVSR++ の重み（6 節）はテンソルだけのファイルで、mmengine なしで読めます。

mmengine が要るのは、Lada のトレーナーが保存した checkpoint（Lada の当初のリリース、自分で学習したモデル）をそのまま使うときだけです。`--restoration-model-path` に渡す場合と、`model_weights/` に置いた既定のファイルが 287 MB の full 版である場合の 2 つがあります。そのファイルは学習ログのオブジェクトを含み、読み込みに mmengine のクラスを使います。mmengine が無いと、jasna は導入コマンドを示すエラーで止まります。既定のファイルがどちらの形式かは、7.1 節の `check_setup.py` が `restoration model` の行で示します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install mmengine==0.10.7
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python -c "import mmengine.logging; print(mmengine.__version__)"   # -> 0.10.7
```

> パッチは要りません。`0.13.0+modi` 以前の venv に入っている mmengine（パッチ済み）はそのまま使えます。入れたくない場合は、checkpoint をテンソルだけのファイルに変換します（[models.md の付録 A](models.md)）。

### 5.5 YOLO 検出モデルに追加パッケージは不要

YOLO 系検出モデル（`lada-yolo-*`、`zelefans-vr-yolo-v2`）は、TensorRT エンジンをビルドする前に ultralytics（通常依存）が ONNX へエクスポートします。追加のパッケージは要りません。RF-DETR モデルは事前ビルド済みの `.onnx` を TensorRT が直接パースします。

---

## 6. モデルウェイトとアセットの配置

**S6（人手）。** `$WORKSPACE/jasna/model_weights/` に以下のファイルを置きます（upstream のリリースパッケージから取り出します）。

| ファイル | 必須 | 用途 |
|---|---|---|
| `lada_mosaic_restoration_model_generic_v1.2.pth` | **必須** | BasicVSR++ 復元モデル（78 MB の通常版。同じ名前の 287 MB の full 版はトレーナーが保存した形式で、読むには mmengine が要ります（5.4 節）。違いは [models.md の付録 A](models.md#付録-a-weights_onlytrue-で読めない復元モデルを変換する)） |
| `rfdetr-v6.onnx` | **必須** | 既定の検出モデル |
| `rfdetr-v6-large.onnx`、`rfdetr-vr-v1.onnx` | 任意 | 4K 向け、VR180 向けの検出モデル |
| `lada_mosaic_detection_model_v4_fast.pt` | 任意 | YOLO 検出モデル |
| `lada_vr_mosaic_detection_model_v2_accurate.pt` | 任意 | VR180 向け YOLO 検出モデル（`zelefans-vr-yolo-v2`） |

検出モデルは `model_weights/` にあるファイルから自動発見されるため、任意のファイルが無くても他の機能は動作します。ソースから実行すると Jasna は `model_weights/` を自動解決します（付録 A.1）。別の場所に置くなら、環境変数 `JASNA_MODEL_WEIGHTS_DIR` をそのフォルダに向けます。テストクリップ 2 本はリポジトリに同梱されています（`assets/test_clip1_1080p.mp4`、`test_clip1_2160p.mp4`）。

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
ls -l model_weights/lada_mosaic_restoration_model_generic_v1.2.pth model_weights/rfdetr-v6.onnx assets/test_clip1_1080p.mp4
```

以下の 6.1〜6.4 節は任意の機能です。S1〜S8 が合格してから足します。

### 6.1 オプション: RIFE フレーム補間モデル（`--frame-generation` 用）

フレーム生成（`--frame-generation {2x,4x}`）を `rife` バックエンド（`--frame-generation-backend rife`）で使う場合だけ必要です。既定の `rtx` は RTX 40 シリーズ以降で動き、重みは要りません。RIFE の重みは同梱されない（非商用条項のため）ので、`scripts/make_rife_torchscript.py` で TorchScript チェックポイントを作ります。

1. Practical-RIFE をクローンし、4.x のモデルパッケージ（v4.25 で動作確認）を README に従ってダウンロードして、`<repo>/train_log/` に `RIFE_HDv3.py`、`IFNet_HDv3.py`、`flownet.pkl` が揃う状態にします（`git clone https://github.com/hzwer/Practical-RIFE`）。
2. jasna の venv で TorchScript に変換します。

   ```bash
   WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
   .venv/bin/python scripts/make_rife_torchscript.py \
       --rife-repo /path/to/Practical-RIFE \
       --output model_weights/rife.pth --validate
   ```

**合格の確認:** `ls -l model_weights/rife.pth`。詳細は [frame_generation.md](frame_generation.md)。

### 6.2 オプション: SwiftVR 二次復元と SwiftVR distill（実験的）

SwiftVR（`--secondary-restoration swiftvr-inline`、`--upscale swiftvr`）は fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR)（`modi` ブランチ）のチェックアウトと `uv sync` の専用 venv、約 20 GB のチェックポイントを必要とします。jasna の venv には何も入りません。小さな蒸留モデル（`--secondary-restoration swiftvr-distill`）は [okatti/swiftvr-distill](https://huggingface.co/okatti/swiftvr-distill) の `swiftvr-distill.pt` を `model_weights/` に置くだけで使えます。セットアップ手順は [swiftvr.md](swiftvr.md#必要なもの)。

### 6.3 オプション: RelayVSR（全画面アップスケールと LTX window の描き直し）

RelayVSR は 2 か所で使えます。`--upscale relayvsr`（全画面アップスケール）と、LTX モデルでの `--secondary-restoration relayvsr`（window の描き直し）で、どちらも CLI のみです。fork [`sh202603/RelayVSR`](https://github.com/sh202603/RelayVSR)（`windows-support` ブランチ）のチェックアウトと `uv sync --locked --extra cu128` の専用 venv、倍率ごとの重みを必要とし、チェックアウトの場所を `--relayvsr-repo` で渡します。jasna の venv には何も入りません。セットアップ手順は [worker_upscale.md の「RelayVSR に必要なもの」](worker_upscale.md#relayvsr-に必要なもの)、LTX window での使い方は [changes_vs_upstream.md の 3.4](changes_vs_upstream.md#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)。すでにチェックアウトがある場合は `git pull` で更新します。VRAM を減らす重みの先読み（`--relayvsr-wan-offload`、VRAM が 20 GB 未満の GPU では既定で有効）は 2026-12-06 の `d21ecae` 以降に、INT8 で速く動かす設定（`--relayvsr-fast`、checkout が対応していれば既定で有効）は 2026-12-26 の `a2e5896` 以降に入っています。どちらも依存の変更は無いので `uv sync` のやり直しは要りません。

### 6.4 オプション: kukkiri の LTX 重み

[kukkiri](https://github.com/treehog2/kukkiri) が平文の safetensors で公開しているモザイク復元用の LTX-2.5 重み（`kiyo-ltx-v1.2`、`kiyo-ltx-v1.1`、`kiyo-ltx-v1`）は、同梱のスクリプト `scripts/ltx_lora_training/convert_kukkiri_ltx.py` で変換すると、jasna の LTX 経路で使えます（CLI は `--restoration-model-name ltx --restoration-model-path <変換先のフォルダー>`、GUI は変換先を `model_weights/ltx-restore/` にする）。重みは jasna に含まれず、配布元から各自で取得します（v1.2 と v1.1 は各 16.1 GB、v1 は 14.8 GB。変換後の transformer が別に 13.4 GB）。16 GB の GPU で確認しています。手順は [ltx_kukkiri.md](ltx_kukkiri.md)。

---

## 7. ソースから実行 / 動作確認

### 7.1 全体の検査

**S7。** セットアップ全体を 1 回で検査します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python scripts/check_setup.py; echo "exit=$?"
```

**合格の確認:** 最後の行が `exit=0`（`[FAIL]` が 1 行も無い）。`[FAIL]` の行には、直す節が `->` の後に出ます。`[WARN]` は動作しますが、任意の機能が欠けているか、古い設定が残っています。`[INFO]` は参考です。機械で読むなら `--json` を付けます。

```
[PASS] python                 3.13.18
[PASS] jasna                  0.13.2+modi
[PASS] dependencies           every pin of the [nvidia] extra is installed (torch 2.12.1+cu130)
[PASS] python_vali            4.8.8 with the fork API
[INFO] trainer checkpoints    mmengine is not installed: BasicVSR++ checkpoints saved by the trainer cannot be loaded (the published weights need no mmengine)
       -> only for such checkpoints: uv pip install mmengine==0.10.7 (docs/en/building_linux.md section 5.4)
[PASS] gpu                    NVIDIA GeForce RTX 5080, compute capability 12.0, 15 GiB
[PASS] nvidia driver          620.70.10
[PASS] ffprobe                ffprobe version 8.1.2 Copyright (c) 2007-2026 the FFmpeg developers
[PASS] tkinter                available (GUI)
[PASS] model_weights          model_weights
[INFO] rife.pth               absent (optional, for --frame-generation-backend rife)
[INFO] swiftvr-distill.pt     absent (optional, for --secondary-restoration swiftvr-distill)
[INFO] ltx native block       not prebuilt; LTX builds it on first use with the compiler on PATH
Result: 0 failed, 0 warning(s), 13 checks
```

### 7.2 動作確認の実行

**S8（GPU を使う）。** 同梱のテストクリップ（1080p、300 フレーム）を処理します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
mkdir -p "$WORKSPACE/out"
.venv/bin/python -m jasna --input assets/test_clip1_1080p.mp4 --output "$WORKSPACE/out/smoke.mp4" --log-level info
echo "exit=$?"
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$WORKSPACE/out/smoke.mp4"   # -> 300
```

ログに `Using VALI NVDEC decoder for ...` が出ていれば、デコードはフォークの VALI を通っています。

> **最初の処理実行は遅い。** 初回使用時に GPU 向け TensorRT エンジンがコンパイルされます（15〜60 分）。`model_weights/` 内のウェイト隣（`<モデル名>_sub_engines/` 等）にキャッシュされ、以降は再利用されます。エンジンのファイル名には GPU のアーキテクチャが入ります（RTX 50 系なら `.sm120.linux.engine`）。

### 7.3 次回からの起動

手順ではなく、使い方の例です（3 行目は GUI のウィンドウを開きます）。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python -m jasna --help
.venv/bin/python -m jasna --input in.mp4 --output out.mp4     # CLI
.venv/bin/python -m jasna                                     # GUI（引数なし）
```

> **GUI の起動は `python -m jasna`（引数なし）です。** console script の `jasna` は `jasna.main:main` に直結しており、引数なしでも GUI ディスパッチ（`jasna/__main__.py`）を通りません。CLI も `python -m jasna` で起動するのを勧めます。console script は `__main__.py` が先に行う設定（`CUDA_MODULE_LOADING=LAZY`、マルチプロセスの子プロセスを止めるガード）を通りません。
>
> `jasna --update` と GUI の更新案内は upstream のリリース用で、このフォークには適用されません。更新は git で行います（次のリベース時は、そのときのガイドの更新の節に従います）。

`ffmpeg` / `ffprobe`（v8）はシステムの `PATH` から使われます。インストールパスは ASCII のみ（起動時に強制）。

---

## 8. パッケージング / frozen ビルド

現時点で、このフォークから **Linux 向けのパッケージ化された frozen バイナリを生成する公開手段はありません。** upstream のパッケージングツールはプライベートな submodule（`jasna/protection`）にあり、この公開フォークには含まれません。フォーク独自の実験的 Nuitka スクリプト（`scripts/build_nuitka.py`、[frozen_build.md](frozen_build.md)）は Windows 専用です。パッケージ済みバイナリが必要なら upstream Kruk2/jasna の公式リリースを使ってください。

---

## 9. `0.13.1+modi` からの更新

`0.13.1+modi`（upstream v0.13.1 ベース）のセットアップを `0.13.2+modi` に更新する手順です。新規のセットアップには要りません。`0.13.0+modi` から更新する場合は [9.6 節](#96-0130modi-から更新する)、`0.12.4+modi` 以前から更新する場合は [9.7 節](#97-0124modi-以前から更新する)を先に読みます。

**更新の前に確かめること:**

- **中断している LTX ジョブは、先に終わらせます。** `0.13.1+modi` が保存した進行状況（`.<出力名>.jasna-resume`）は `0.13.2+modi` では使えず、更新後は最初からのやり直しになります（9.3 節）。
- **作り直すものはありません。** venv は 9.2 節のコマンドでそのまま更新します。VALI の wheel、TensorRT エンジン、モデルウェイト、kukkiri の変換済みフォルダー、RelayVSR と SwiftVR の checkout はそのまま使えます。
- **外した機能も、無くなったオプションもありません。** 同じコマンドで結果が変わる点は 9.3 節にまとめてあります。更新の前に目を通してください。
- **`modi` に自分のコミットを積んでいる場合**は、9.1 節の `git pull --ff-only` が何も変えずに止まります。そのときは `git merge origin/modi` で取り込みます。

### 9.1 コードを更新する

`0.13.2+modi` は、`0.13.1+modi` の上に upstream v0.13.2 を merge したものです。履歴を作り直していないので、fast-forward の `git pull` で更新できます。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
git status --short --untracked-files=no      # 自分の変更があれば、ここに出る
git fetch origin --tags
git checkout modi
git pull --ff-only origin modi
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
grep -n '^__version__' "$WORKSPACE/jasna/jasna/__init__.py"   # -> "0.13.2+modi"
```

> `git pull --ff-only` が `Not possible to fast-forward` で止まるのは、`modi` に自分のコミットがあるときです。何も変わっていないので、`git merge origin/modi` で取り込むか、自分のコミットを別のブランチに移してからやり直します。未コミットの変更が更新されるファイルに掛かっているときも、git は何も変えずに止まります。`0.13.1+modi` の最後の状態は、タグ `modi-v0131-final` からいつでも取り出せます。

### 9.2 venv を更新する

5.3 節のインストールコマンドをそのまま実行し直します。GPU スタックのピンも、ほかの依存も変わっていません。入れ替わるのは jasna 自身（版数の表示）だけです。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install -e '.[dev,nvidia]' \
    --find-links "$WORKSPACE/vali/dist" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    --prerelease=allow
```

- **VALI の再ビルドは不要**です（フォークのピンは `fc39271` のまま）。
- **LTX の native block は、次の LTX の実行で自動的にビルドし直されます。** ソースの各ファイルにライセンスの表記が加わったためで、処理の内容は変わっていません。初回と同じく、コンパイラが PATH に要ります。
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

- **`check_setup.py` の終了コードは 0** で、`jasna` の行が `0.13.2+modi` になります。
- **7.2 節は TensorRT エンジンのコンパイルなしで始まり、1 分以内に終わります**（Linux で確認。RTX 5080 で 5 秒）。コンパイルが始まった場合は、止めずに終わるまで待ちます。
- **LTX を使っている場合**: 更新後の最初の LTX ジョブは、native block と kernel をビルドし直すので余計にかかります（RTX 5080 で、同梱のテストクリップの trial が 47 秒、2 回目からは 20 秒）。

### 9.5 元に戻す

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
git checkout modi-v0131-final
VIRTUAL_ENV="$PWD/.venv" uv pip install -e '.[dev,nvidia]' \
    --find-links "$WORKSPACE/vali/dist" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    --prerelease=allow
```

依存は同じなので、venv はこのコマンドだけで戻ります。両方の版を使い分けるなら、venv を行き来させず、`git worktree add ../jasna-0131 modi-v0131-final` で別のディレクトリに取り出して専用の venv を作るほうが安全です。

### 9.6 `0.13.0+modi` から更新する

`0.13.1+modi` で `modi` の履歴を v0.13.1 の上に積み直したので、`0.13.0+modi` の checkout は fast-forward では更新できません。9.1 節の代わりに次のブロックで `origin/modi` に合わせ直し、そのあと 9.2 節と 9.4 節を実行します。

**`modi` に自分で加えた変更は、先に退避します。** このブロックは、自分で積んだコミットと未コミットの変更を作業ツリーから消します。

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
git status --short --untracked-files=no      # 何も出ないこと。出たら自分の変更を退避する
git fetch origin --tags
git branch -f modi-before-v0131 modi         # 念のため、いまの状態に名前を付けておく
git checkout modi
git reset --hard origin/modi
```

**合格の確認:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
grep -n '^__version__' "$WORKSPACE/jasna/jasna/__init__.py"   # -> "0.13.2+modi"
```

> `git reset --hard` は、`modi` に自分で積んだコミットと未コミットの変更を作業ツリーから消します。必要なものは上の `modi-before-v0131` か別のブランチに残してから実行します。`0.13.0+modi` の最後の状態は、タグ `modi-v0130-final` からいつでも取り出せます。

9.3 節の点に加えて、次が変わっています。全体は [changes_vs_upstream.md の付録 D](changes_vs_upstream.md#付録-d-0130modi-からの変化)にあります。

- **venv**: 9.2 節のコマンドで、jasna 自身に加えて `dev` extra の `ruff` が入ります。
- **mmengine は依存から外れました。** 既存の venv に入っている mmengine は消されず、そのまま残ります。残しておけば、トレーナーが保存した BasicVSR++ の checkpoint を引き続き読めます（5.4 節）。使わないなら `VIRTUAL_ENV="$PWD/.venv" uv pip uninstall mmengine` で消せます。ただし `model_weights/` の既定の復元モデルが 287 MB の full 版なら、消すと既定の実行が止まります。消す前に `check_setup.py` の `restoration model` の行を確認してください（行が出なければ 78 MB の通常版で、消して構いません）。
- **LTX の native block は、次の LTX の実行で自動的にビルドし直されます**（ソースが変わったためです。初回と同じく、コンパイラが PATH に要ります）。
- **`--ltx-auto-split` が既定で有効になりました**（upstream の変更。高さがフレームの 9% 未満のモザイクは BasicVSR++ が復元します）。LTX だけで復元していたコマンドは、`--ltx-auto-split 0` を付けると以前と同じ経路になります。GUI では「大きなモザイクだけ LTX」の設定で、新しい既定は有効です。`0.13.0+modi` で保存したプリセットは、保存したときの値のまま読み込まれます。
- **LTX window の描き直し**（LTX モデル + `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`）は auto split と併用できません。`--ltx-auto-split` を書かなければ自動で切られ、その旨が 1 行出ます。0 以外を明示するとエラーです。以前のコマンドはそのまま動きます。
- **`--ltx-previous-models` は無くなりました。** 代わりにモデル名 `--restoration-model-name ltx-v1`（2-step）か `ltx-4step-v1`（4-step）を使います。`alpha1` の名前のままの kukkiri のフォルダーは、改名するか `ltx-v1` で読みます（[ltx_kukkiri.md](ltx_kukkiri.md#0124modi-で変換したフォルダーを使う)）。
- **スクリプトから実行している場合**は、次の 2 点も変わります。`--restoration-model-name none` だけの実行は、エラーで終わらず動画を再エンコードします。LTX のジョブに既定以外の `--temporal-overlap` を付けると、効果が無いという警告が出ます（実行は続きます）。
- **kukkiri の重み**: 変換済みのフォルダー（`alpha2` の名前のもの）は、変換し直さずに使えます。kukkiri が勧めている新しい `kiyo-ltx-v1.2` を使う場合だけ、足りないファイルを追加で取得して（v1 だけがあれば 2 ファイルで計 14.7 GB、v1.1 の元の重みがあれば LoRA の 1.3 GB だけ）、`--kiyo v1.2` で別のフォルダーへ変換します（[ltx_kukkiri.md](ltx_kukkiri.md)）。変換済みのほかのフォルダーは残しておけます。
- **RelayVSR を使う場合**: RelayVSR の checkout が `d21ecae`（2026-12-06）以降なら、更新は要りません。`a2e5896`（2026-12-26）以降に更新すると、既定で INT8 の設定で動きます（速くなり、出力がわずかに変わります。`--relayvsr-fast off` で前と同じ動作になります）。`d21ecae` より古い checkout は `git pull` で更新します（[worker_upscale.md](worker_upscale.md)）。
- **`check_setup.py`**: `[INFO] trainer checkpoints` の行は、mmengine が残っているかどうかを示します。

`0.13.0+modi` に戻すときは、9.5 節のコマンドのタグを `modi-v0130-final` に替えます。mmengine を消していた場合は、このコマンドで入り直します。`0.13.0+modi` は mmengine にパッチを当てて使うので、タグ `modi-v0130-final` の本ガイドの 5.4 節を実行します。両方の版を使い分けるなら、venv を行き来させず、`git worktree add ../jasna-0130 modi-v0130-final` で別のディレクトリに取り出して専用の venv を作るほうが安全です。

### 9.7 `0.12.4+modi` 以前から更新する

`0.13.0+modi` で fork の機能を統廃合したので（SeedVR2、FlashVSR、SwiftVR のオフライン 3 段、`--ltx-crop-vsr`、torchcodec バックエンド、`--fp8-recon`、TensorRT-RTX フレーバー、A/B モデル比較、`jasna-postprocess` を外した）、先に [changes_vs_upstream.md の付録 C](changes_vs_upstream.md#付録-c-0124modi-からの統廃合)で、使っている機能が残っているかを確かめます。外した機能が必要なら更新せず、タグ `modi-v0124-final` にとどまります（[C.4](changes_vs_upstream.md#c4-0124modi-にとどまる)）。

更新するなら、9.6 節の手順（そこから 9.2 節と 9.4 節へ進みます）に加えて次を行います。

- **`nvidia-rtx` extra で作った venv（TensorRT-RTX フレーバー）は使えません。** 3 節から作り直します（`rm -rf .venv`）。それ以外の venv は 9.2 節のコマンドで `av`（18.1.0 → 18.1.1）と `opencv-python`（4.13 → 5.1 系）が入れ替わります。`torchcodec` や `nvidia-cudnn-frontend` が残っていても害はありません。
- **kukkiri の変換済みフォルダー**: 2-step の transformer のファイル名が `alpha1` から `alpha2` に変わりました。改名するか、`--restoration-model-name ltx-v1` で読みます。

  ```bash
  WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna/model_weights"
  for d in ltx-kukkiri ltx-restore; do
    for f in "$d"/ltx-restore-alpha1-distill2-*.safetensors; do [ -e "$f" ] && mv -n "$f" "${f/alpha1/alpha2}"; done
  done
  ```

- **TensorRT-RTX のエンジン**: `model_weights/` の `.rtx` 付きのファイルは使われません。消してかまいません。
- **コマンドの置き換え**: [付録 C.2 の対応表](changes_vs_upstream.md#c2-旧コマンドとの対応)と [C.3](changes_vs_upstream.md#c3-既定の動作の変化)を見ます。
- **GUI のプリセット**はそのまま読み込めます。外した項目の値は読み込み時に捨てられます。

`check_setup.py` は、改名していない kukkiri のフォルダー、残っている `.rtx` のエンジン、古い console script も報告します。

---

## トラブルシューティング

各項目は「症状 → 原因 → 対処」です。番号は手順の表と `check_setup.py` の案内から参照します。

### PyAV / FFmpeg

- **T1: エンコード開始直後に `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']`**
  av wheel が古い nv-codec-headers の FFmpeg にリンクされている（古い自前ビルド wheel の残存）。5.3 節のインストールを実行し直す。
- **T2: エンコーダ/デコーダ初期化時に `current_ctx` 関連の `TypeError` 等で失敗する**
  av が 18.0.0 のまま。5.3 節のインストールを実行し直す。
- **T3: Jasna が起動拒否: ffprobe のバージョン違い**
  起動チェックは `ffprobe` のメジャーバージョン 8 を要求する。`apt` の ffmpeg 8 を導入する（1.1 節）。

### 環境 / Python

- **T4: GUI 起動時に `ModuleNotFoundError: No module named 'tkinter'`**
  `sudo apt-get install -y python3.13-tk`（`python3-tk` は別のインタプリタ向け）。CLI は無くても動作する。
- **T5: venv の Python が 3.14**
  `rm -rf .venv` してから 3 節をやり直す（`--python /usr/bin/python3.13` とパスで渡す）。

### jasna インストール

- **T6: `uv pip install -e .[dev,nvidia]` が `python_vali==4.8.8` を解決できずに失敗**
  4.8.8 は PyPI に無い。5.2 節で wheel をビルドし、`--find-links "$WORKSPACE/vali/dist"` を付けて再実行する。
- **T7: VALI のビルドが `ModuleNotFoundError: No module named 'pkg_resources'` で失敗**
  setuptools 81 以降が入っている。5.1 節を実行し直す。
- **T8: `no version of torch==2.12.1+cu130` で失敗**
  `--extra-index-url https://download.pytorch.org/whl/cu130` が抜けている。
- **T9: `torch-tensorrt==2.12.0+cu130 ... unsatisfiable`**
  `--index-strategy unsafe-best-match --prerelease=allow` が抜けている。
- **T10: BasicVSR++ の重みが `holds objects of the 'mmengine' module, which is not installed` で止まる**
  読もうとしたのがトレーナーの保存した checkpoint である（`--restoration-model-path` に渡したファイル、または既定のファイルとして置いた 287 MB の full 版）。mmengine は v0.13.1 ベースから依存に入っていないので、5.4 節のコマンドで入れるか、テンソルだけのファイルに変換する（[models.md の付録 A](models.md)）。

### ランタイム

- **T11: Jasna が `.pth` / `.onnx` / `.pt` で `FileNotFoundError`**
  `model_weights/` のファイル欠落、またはリゾルバが別の場所を見ている。6 節のウェイトを `$WORKSPACE/jasna/model_weights/` に置くか、`JASNA_MODEL_WEIGHTS_DIR` をそれらが入ったフォルダに設定する。
- **T12: LTX のモデルファイルが見つからない（`0.12.4+modi` で変換した kukkiri のフォルダー）**
  2-step の transformer のファイル名が `alpha2` に変わった。9.6 節のとおり改名するか、`--restoration-model-name ltx-v1` で読む。
- **T13: `--frame-generation-backend rtx` が使えない**
  effect には RTX 40 シリーズ以降の GPU とドライバ 570.190 以降 / 580.82 以降 / 590.44 以降が必要。それ以外の GPU は `--frame-generation-backend rife`（6.1 節）を使う。
- **T14: 致命的 CUDA エラーの後、再実行が CUDA 初期化エラー（MPS 環境では `Error 807`）で失敗する**
  クラッシュ後にメインプロセスが残留して CUDA コンテキストを握り続けることがある。残留した jasna プロセスを kill してから再実行する。

---

## 付録 A: 本セットアップが依存するブランチ側の変更

以下はブランチのソースに適用済みの変更です。venv に当てるパッチはありません（upstream が v0.13.1 で mmengine パッチを削除しました）。ブランチの変更の全体は [changes_vs_upstream.md](changes_vs_upstream.md) にあります。

### A.1 `model_weights/` ディレクトリの自動解決

`jasna/model_weights_resolver.py` が `model_weights/` を次の順で探します: 環境変数 `JASNA_MODEL_WEIGHTS_DIR`、実行ファイルの隣（frozen ビルドのみ）、カレントディレクトリ、`jasna` パッケージの隣（ソースツリー）。CLI、検出モデルレジストリ、エンジンパス、GUI はこれを経由するので、CLI は任意のディレクトリから実行でき、6 節はファイルを置くだけで済みます。

### A.2 Linux/X11 の初回ウィザード

初回ウィザードは、upstream の `grab_modal()` を 250 ms 遅らせて呼びます（`jasna/gui/wizard.py`）。ウィジェットの描画より先にモーダルグラブを掛けると、一部の X11 ウィンドウマネージャでリサイズ不可の `CTkToplevel` が空のまま残るためです。

---

## 付録 B: 本セットアップの履歴

ベースごとのソース実行手順の変化と、本ガイドを検証した時点（新しい順）。不要になった手順は要約だけを残し、全文は本ファイルの git 履歴にあります。古い項目には、`0.13.0+modi` で外した機能（torchcodec、FP8、FlashVSR、SeedVR2、`--ltx-crop-vsr`、`jasna-postprocess`）の名前と、当時の付録 A.3（RTX Super Res の TensorRT ランタイム先読み。今は upstream の実装のままで、差分は無い）への参照が出てきます。

- **v0.13.2 ベース（2026-12-20 Linux 検証、RTX 5080、Ubuntu 26.04、ドライバ 620.70.10）**: ピンの変更なし、VALI の再ビルドなし（`fc39271`）、エンジンの再コンパイルなし。セットアップの手順（2〜7 節）に変更はない。9 節を `0.13.1+modi` からの更新手順に書き換えた。このベースでは履歴を作り直していないので、コードの更新は `git pull --ff-only` になる。`0.13.0+modi` からの更新は 9.6 節、それより前からの更新は 9.7 節に移した。検証: `0.13.1+modi` の clone で 9.1 節のコマンドを実行し、fast-forward で進むこと、自分のコミットがあると `Not possible to fast-forward` で止まること、更新されるファイルに未コミットの変更があると何も変えずに止まることを確かめた。既存の venv（`0.13.1+modi`）に 9.2 節のコマンドを流すと、入れ替わるのは jasna 自身だけだった。更新後、7.1 節の `check_setup.py` は exit 0（`[PASS] jasna 0.13.2+modi`）、7.2 節は 5 秒で 300 フレームを出力した。LTX の native block は、ソースにライセンスのヘッダーが加わったので、更新後の最初の LTX ジョブでビルドし直す（trial で 47 秒、2 回目からは 20 秒）。`0.13.1+modi` で中断した LTX ジョブの進行状況は使えない（9.3 節）。新しい作業フォルダーでのセットアップ（2〜7.2 節）と 1.1 節は、このベースでは実行していない。全テストと CLI の検証の内容は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B。
- **v0.13.1 ベース（2026-12-14 Linux 検証、RTX 5080、Ubuntu 26.04、ドライバ 620.70.10）**: ピンの変更なし、VALI の再ビルドなし（`fc39271`）、エンジンの再コンパイルなし。upstream が mmengine を依存から外して同梱パッチを削除したので、5.4 節（mmengine のパッチ）をオプションの手順（学習器が保存した checkpoint を読む人だけ、素の `mmengine==0.10.7`）に変えた。`dev` extra に ruff が加わった。9 節は `0.13.0+modi` からの更新手順に書き換えた。`scripts/check_setup.py` は mmengine のパッチを検査しなくなり、既定の復元モデルが学習器の保存した形式（287 MB の full 版）で mmengine が無い場合だけ FAIL にする。6 節の表の「full 版も読めます」は、mmengine が要るという記述に直した。検証: 新しい作業フォルダーで 2 節から 5.3 節のコードブロックを順にそのまま実行し、全部の「合格の確認」が通った（VALI wheel のビルド、インストール。できた venv に mmengine は入らない）。この機械の `model_weights/` の既定の復元モデルは full 版なので、そのままでは 7.1 節の `check_setup.py` が `[FAIL] restoration model` で 5.4 節を案内し、7.2 節は mmengine の入れ方を示すエラーで止まる。5.4 節を実行した後は `check_setup.py` が exit 0、7.2 節が 300 フレームを VALI 経路で出力した（パッチなしの mmengine 0.10.7 と torch 2.12.1 で full 版が読める）。78 MB の通常版の形式のファイルを置いたフォルダーでは、mmengine なしで `check_setup.py` が exit 0 になる（7.1 節の出力例）。既存の venv（`0.13.0+modi`）に 9.2 節のコマンドを流すと、入れ替わるのは jasna 自身だけだった（`--dry-run` で確認。ruff は先に入れてあった）。1.1 節（apt、sudo）は実行していない。`0.13.0+modi` で中断した LTX ジョブの進行状況は使えない（9.3 節）。全テストと CLI の検証の内容は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B。
- **v0.13.0 ベース（2026-12-06 Linux 検証、RTX 5080、Ubuntu 26.04）**: ピンの変更は `av` 18.1.0 → 18.1.1（18.1.0 は PyPI で取り下げ）と `opencv-python` 4.13 → 5.1 系の 2 つ。ネイティブコードの変更なし、VALI の再ビルドなし（`fc39271`）、エンジンの再コンパイルなし。同梱の mmengine パッチは upstream のものと同じになった（既存の venv は当て直し不要）。このベースで fork の機能を統廃合し（[changes_vs_upstream.md の付録 C](changes_vs_upstream.md#付録-c-0124modi-からの統廃合)）、本ガイドから FlashVSR と SeedVR2 の節、`nvidia-rtx` extra と torchcodec の記述を外した。ガイドの構成も変えた: 手順を S1〜S8 に番号付けして各手順に「合格の確認」を置き、コードブロックを単独で実行できる形にそろえ、全体の検査 `scripts/check_setup.py`（7.1 節）と `0.12.4+modi` からの更新手順（9 節）を足した。オプションの節は 6.1〜6.4 に振り直した。検証: 新しい作業フォルダーで 2 節から 7.2 節のコードブロックを順にそのまま実行し、全部の「合格の確認」が通った（VALI wheel のビルド、インストール、mmengine パッチ、`check_setup.py` の終了コード 0、テストクリップ 300 フレーム、ログに `Using VALI NVDEC decoder`。モデルウェイトは既存のフォルダーを使ったので、エンジンのコンパイルは走っていない）。同じブロックをもう一度実行すると、何も変えずに 6 秒で終わる。1.1 節（apt、sudo）と 9 節（更新）は実行していない。全テストと CLI の検証の内容は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B。
- **v0.12.4 ベース（2026-11-27 Linux 検証、RTX 5080）**: ピン変更なし、ネイティブコード変更なし、VALI の再ビルドなし（`fc39271`）。既存の venv はバージョン表示のために `uv pip install --no-deps -e .` だけ必要です。TensorRT のエンジン名に GPU アーキテクチャが入りました（`.sm120.linux`）。既存のエンジンは読み込めれば初回に改名されるので、GPU が 1 枚の PC では再コンパイルは起きません。
- **v0.12.3 ベース（2026-11-15 Linux 検証、RTX 5080、Ubuntu 26.04）**: ピン変更なし、ネイティブコード変更なし、エンジンの再コンパイルなし、VALI の再ビルドなし（`fc39271`）。既存の venv はそのまま使える（版数表示を更新するなら `uv pip install --no-deps -e .`）。upstream の動画全体アップスケール（`--upscale`）のうち `span` と `realplksr` は重み（`span-nomosuni-2x.safetensors`、`realplksr-nomoswebphoto-4x.safetensors`。出所は `assets/THIRD_PARTY_MODELS.md`）を `model_weights/` に置く必要がある。`rtx-super-res` は重み不要。検証の内容は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B。
- **v0.12.2 ベース（2026-11-07 Linux 検証、RTX 5080、Ubuntu 26.04）**: 実行時依存が 2 つ増えた（Linux は `jeepney`、Windows は `pystray`。トレイアイコン用）。既存 venv には `uv pip install -e .[dev,nvidia]` で入る。他のピン変更なし、ネイティブコード変更なし、エンジンの再コンパイルなし、VALI の再ビルドなし（`fc39271`）。任意の torchcodec extra は 0.17.0+cu130 を試した（`uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 torchcodec==0.17.0`。0.14 以降は torch 2.11 以上で動く）。modi の torchcodec フラグは `--video-decode-backend` / `--video-encode-backend` に、フレーム生成は `--frame-generation` と `--frame-generation-backend` になった（[frame_generation.md](frame_generation.md)）。
- **v0.12.1 ベース（2026-11-02 検証、RTX 5080、Ubuntu 26.04）**: 依存の下限が 1 つ増えた（`safetensors>=0.6`。古い版の既存 venv は `uv pip install 'safetensors>=0.6'`。本機の venv は 0.8.0rc0 で済み）。他のピンは変わらず、エンジンの再コンパイルは不要。VALI フォークは `fc39271` へ（5.2 節）。版数が 4.8.8 のままなので wheel を作り直して `--reinstall` で入れ替える。upstream の差分は大きい（437 コミット。詳細は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B）。2026-11-02 検証: 全テストの失敗は素の upstream と同じ（どちら側にも出る表示依存の Tk レイアウトテストを除く）、modi 機能の CLI e2e 行列（GOP 途中で切った MP4 の VALI と PyAV を含む 23 ケース）が全て完走、LTX の GPU テスト合格。
- **v0.11.3 ベース（2026-10-22 検証、RTX 5080、Ubuntu 26.04）**: ピンの変更なし（`pyproject.toml` の差は版数だけ）、native コードの変更なし、エンジンの再コンパイルも VALI の再ビルドも不要で、`0.11.2+modi` の venv がそのまま使える。upstream の差分は LTX の 2-step / 4-step モデルと VAE の高速化、scene cut 検出の重複フレーム対応、PyAV の FFmpeg ログフック撤去と寛容なメタデータ復号（詳細は [changes_vs_upstream.md](changes_vs_upstream.md) 付録 B）。2026-10-22 検証: 全テストの失敗は素の upstream と同じ 125 件（modi だけの失敗なし）、modi 機能の CLI e2e 行列が全て完走、`--ltx-crop-vsr` の GPU テスト合格。
- **v0.11.2 ベース（2026-10-18 検証、RTX 5080、Ubuntu 26.04）**: ピンの変更は `comfy-kitchen` 0.2.36 → 0.2.38 だけ（カーネルの変更は SM 8.9 未満のみ。既存 venv なら `uv pip install comfy-kitchen==0.2.38` で足りる）。upstream は LTX の less-overlap モードと HDD インストール警告を追加。VALI の再ビルド（`0e5c01e` のまま）もエンジンの再コンパイルも不要。検証（Linux、RTX 5080、2026-10-18）: モデル重みのある checkout での全テストを、同じ deselect と timeout で素の upstream `b623466f` と比較し、失敗は upstream と同じ箇所だけ（protection、gcc-15 での native LTX ビルド、表示環境、ultralytics）。10 秒のテストクリップで modi 機能の CLI 実走（BasicVSR++ の FP8 あり/なし、torchcodec、fMP4、RTX Super Res、SwiftVR distill、SwiftVR offline、SeedVR2、RIFE と RTX のフレーム生成、`--segments`、30 秒プローブ素材での `--ltx-crop-vsr swiftvr-distill`、両方の hop での `--ltx-trial`、LTX + frame-gen の拒否）。HDD 判定は本機（NVMe）で False。`comfy-kitchen` 0.2.38 を既存 venv に入れ、kitchen 関連テスト合格。既知の罠: `model_weights/` の**無い** checkout で全テストを流すと `tests/test_fp8_upsample.py::test_fp8_forward_parity_small` で pytest プロセスごと abort する（`cudnn.create_handle()` が abort、exit 134）。v0.11.1 ベースでも同じで新規ではなく、単体では再現しない。
- **v0.11.1 ベース（2026-10-16 検証、RTX 5080、Ubuntu 26.04）**: upstream が torch 2.12.1 / torchvision 0.27.1 を固定し、`comfy-kitchen==0.2.36` と `ultralytics>=8.4.96`（YOLO export に onnxruntime も onnxslim も要らなくなり、5.5 節は注記だけになった）を追加、`av==18.1.0` を厳密固定、デコードバックエンドの選択を `JASNA_DECODE_BACKEND` だけにした（in-code の `DECODE_BACKEND` トグルは廃止）。VALI フォーク wheel は Kruk2 氏の `0e5c01e`（4.8.8 + ASF/VC-1 タイムスタンプ修正 + decoder-open の GIL 解放）で再ビルド。検証: 同じ deselect と timeout で素の upstream と比較した full pytest（残る失敗はすべて upstream でも失敗）、modi 機能の e2e CLI 実走（native / torchcodec バックエンド、FP8、フレーム生成、SeedVR2、FlashVSR inline、SwiftVR inline / オフライン / distill、`--ltx-crop-vsr`、segments、streaming）、両デコードパスで VALI フォーク wheel が実効。同日、`python_vali==4.8.8` が PyPI に無い（素の venv では `[nvidia]` が解決できない）ことを受けて VALI を必須と位置づけ、5 節を「ビルド用パッケージ（setuptools<81 を含む）→ VALI wheel のビルド → `--find-links` 付きの jasna インストール → mmengine パッチ」の順に組み替えた。mmengine パッチは、upstream が `7c64105` で `weights_only=True` に変えた版だとソース実行で full 版の `v1.2.pth` が読めないことを確認し、フォーク側で `False` のまま同梱することにした（4 ファイル分の説明を追加）。新しい 5 節は、空の venv と新規 clone の vali から通しで確認した（`[nvidia]` が `--find-links` で解決、`DecodeSingleSurfaceAsyncDetailed` が `True`、mmengine パッチ後に `load_model()` が `v1.2.pth` を読める）。
- **nvidia-vfx 0.2.0.0 固定（2026-10-03）**: `--frame-generation-backend rtx` の `VideoFrameGeneration` effect のため、ブランチが `nvidia-vfx==0.2.0.0` を固定（upstream は無 pin）。0.2.0.0 は TensorRT を同梱しなくなり、付録 A.3 の `libnvinfer.so.10` 衝突は構造的に消滅、Linux wheel は約 1.1 GB から 443 MB に縮小。それ以前の venv には 0.1.0.1 が入っている: `uv pip install nvidia-vfx==0.2.0.0`。
- **PyAV を PyPI から（2026-08-24）**: av 18.1.0 が current_ctx API とエンコーダが使う CUDA stream 明示指定を含んで PyPI に公開され、PyAV main（コミット `f6f0a5e`）を BtbN FFmpeg 8.1 shared ビルドにリンクして auditwheel で同梱する暫定手順が終了。暫定 wheel は `18.0.0` を報告するため、5 節のインストールで置き換わる（すぐ替えるなら `uv pip install "av>=18.1"`）。公式 wheel で Linux 実機検証: メディア層テストと、NVDEC デコード・NVENC エンコードを含むフルパイプラインの e2e。
- **v0.10.0 ベース（2026-08-13）**: 環境変数 `JASNA_DECODE_BACKEND`（`auto` / `vali` / `pyav-hw` / `pyav-sw`）。`python_vali` のピンは 4.8.8（フォークコミット `f4a67f8`）。
- **v0.9.1 ベース（2026-07-30 検証）**: VALI NVDEC デコードバックエンドが任意の自前ビルド wheel として復活（現 5.2 節。当時はフォークコミット `3ad0d54` = 4.8.7）。エンコーダが `CudaContext(cuda_stream=...)` で CUDA stream を渡すようになり、av 18.1.0 までは上記の PyAV main wheel が必須だった。TensorRT エンジンは一度全再コンパイル。
- **d7a99bd ベース（2026-07-23 検証）**: upstream の per-language docs、ロケール分割、composition root。セットアップ手順の変化なし。
- **v0.8.1 ベース（2026-07-19 検証）**: GPU スタックが `nvidia` / `amd` extras へ（`.[dev,nvidia]` の由来）、`requires-python` は `>=3.12` に緩和、Linux ドライバ最小 580。
- **v0.8.0 ベース（2026-07-18 検証）**: upstream がメディア層を PyAV（NVDEC/NVENC）へ移し、`python_vali` / `PyNvVideoCodec` をランタイムから撤去。それらのネイティブビルドとともに、旧ガイドの前提だった CUDA Toolkit、cmake / ninja、`libav*-dev`、`FFMPEG_DIR` prefix、`setuptools<80` 固定、`mkvmerge` が不要になった（CUDA Toolkit、cmake / ninja、`libav*-dev` は、VALI フォークのビルドが前提になった現在は再び必要。5.2 節）。付録 A.2 の Linux GUI 修正はこの時期のもの（`wait_visibility()` の扱いは upstream、250 ms の遅延はブランチ側）。
