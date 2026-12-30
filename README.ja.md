> **支援者向けモデルの正規ライセンスコードを入手できるのは、[Ko-fi](https://ko-fi.com/kruk2)、[Unifans](https://app.unifans.io/c/kruk2)、中国では[中国語版 README](README.zh.md#在闲鱼购买) の販売者だけです。**

[English](README.md) | [**日本語**](README.ja.md) | [中文](README.zh.md)

# <img width="32" src="https://github.com/Kruk2/jasna/blob/main/assets/jasna-logo.png?raw=true" /> Jasna

Jasna は GPU を使って動画や画像のモザイクを復元します。BasicVSR++ による動画の復元は無料です。
LTX と静止画の復元は支援者向けです。

> ### ⚙️ これは Jasna の `+modi` フォークです
>
> ## ⚠️ パブリックソースのみで構築。LTX による復元は自前モデルでのみ可能です。
>
> **このフォークは Jasna のソースのうち公開されている部分だけで作られています。** 非公開のサブモジュール `jasna/protection`（ライセンス有効化と、暗号化された支援者モデルの復号）は**含まれていない**ため、**UNet 4x・SD 1.5 はこのビルドでは動かず、LTX は自前モデルか変換した公開重みでのみ動きます**。LTX の重みは暗号化（`.enc`）されて配布され、復号できるのは公式リリースだけです。リリース版の重みでは `--restoration-model-name ltx` と GUI の LTX モードはここでは失敗し、`--ltx-trial` は何も復元せず速度を測るだけです。リリース版の LTX 重みや支援者モデルが必要な場合は公式の [**Kruk2/jasna**](https://github.com/Kruk2/jasna) リリースを使ってください。一方、jasna の LTX 推論経路そのものは公開コードで、平文の safetensors を読み込めます。[docs/ja/ltx_lora_training.md](docs/ja/ltx_lora_training.md) は、公開の LTX-2.3 チェックポイントと、モザイク/原画ペアで学習した IC-LoRA から、その経路向けのモデルを作る手順です。それ以外（検出、BasicVSR++ 復元、RTX/TVAI の二次復元、区間エディター、VR180、ストリーミング、エクスポート後アクション）は通常どおり動作します。
>
> 上流 [Kruk2/jasna](https://github.com/Kruk2/jasna) **v0.13.2** をベースにした改変ビルドで、次を追加しています。
>
> - **BasicVSR++ 向けの二次復元**: **SwiftVR**（`--secondary-restoration swiftvr-inline`）と **SwiftVR distill**（`swiftvr-distill`）。どちらも CLI のみ。**RTX Super Res** の追加ノブ 2 つ（`--rtx-strength`、`--rtx-highbitrate`）。[docs/ja/swiftvr.md](docs/ja/swiftvr.md) を参照。
> - **LTX の window の鮮明化**（LTX モデル + `--secondary-restoration rtx-super-res`）: LTX の compose 段で、LTX 自身のブレンドの前に、すべての window の canvas に RTX Super Res の deblur を掛けます。上流にも同じオプションがありますが、対象は拡大される window だけで、deblur は既定で掛かりません。このフォークは全 window を対象にし、deblur の既定を `low` にしています。このビルドが読める LTX 重み（平文の safetensors。暗号化されたリリースの重みは不可）でのみ使えます。[docs/ja/changes_vs_upstream.md §3.3](docs/ja/changes_vs_upstream.md#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res) を参照。
> - **LTX の window を SwiftVR / RelayVSR で描き直す**（LTX モデル + `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`、CLI のみ）: LTX の compose 段で各 window を 2 倍で描き直します。LTX の transformer が GPU から降りた後に走るので、SwiftVR 本体も RelayVSR も 16 GB のカードで 512 px の canvas に収まります。これらのジョブでは、`--ltx-auto-split` は指定が無ければ自動で無効になります。[docs/ja/changes_vs_upstream.md §3.4](docs/ja/changes_vs_upstream.md#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr) を参照。
> - **自前 LTX モデルの学習**（`scripts/ltx_lora_training/`）: 公開の LTX-2.3 チェックポイント（例: Sulphur-2-base）を jasna の LTX ファイル構成に変換し、Musubi Tuner の LTX-2 fork でモザイク/正解の window 対から IC-LoRA を学習します。これで LTX 経路がこのビルドの読めるモデルで動きます。モザイクは復元されますが、リリースのモデルより甘い仕上がりです。[docs/ja/ltx_lora_training.md](docs/ja/ltx_lora_training.md) を参照。
> - **kukkiri の LTX 重み**（`scripts/ltx_lora_training/convert_kukkiri_ltx.py`）: [kukkiri](https://github.com/treehog2/kukkiri) が平文で公開しているモザイク復元用の LTX-2.5 重みを、LTX 経路が読めるモデルフォルダーに変換します（`--restoration-model-name ltx --restoration-model-path <フォルダー>`）。重みは jasna に含まれません。`--ltx-full-frame`（CLI のみ）を付けると、モザイクを検出せず、フレーム全体を元の解像度のまま復元します（確認は 16 GB の GPU で 1080p まで）。[docs/ja/ltx_kukkiri.md](docs/ja/ltx_kukkiri.md) を参照。
> - **フレーム生成**: 上流の 2x に加えて `--frame-generation` 4x、RTX Video Frame Generation と並ぶ RIFE バックエンド、RTX の品質モード。[docs/ja/frame_generation.md](docs/ja/frame_generation.md) を参照。
> - **SwiftVR / RelayVSR の全画面アップスケール**（`--upscale swiftvr` / `relayvsr`、CLI のみ）: 上流の upscaler と並べて使えます。上流の `--restoration-model-name none` と組み合わせれば、復元済みの動画にも掛けられます。LTX モデルと RelayVSR の組み合わせでは、`--upscale-order before` で拡大を復元の前に行えます。RelayVSR は、checkout が対応していれば INT8 の設定で動きます（`--relayvsr-fast`、既定 `auto`。速くなり、出力がわずかに変わります）。[docs/ja/worker_upscale.md](docs/ja/worker_upscale.md) を参照。
> - **Windows on ARM でのソース実行**（利用者の pull request から。このフォークは実機で確認していません）: 検出と LTX の kernel を切り替える環境変数（オプトイン）と、Windows on ARM でだけ働く kernel の設定。x64 の既定の動作は、LTX のモデルファイルの読み方を除いて変わりません。Windows では（x64 でも ARM でも）モデルファイルをメモリマップせずに読み、読み込み中に RAM が跳ね上がるのを避けます。[docs/ja/changes_vs_upstream.md §9](docs/ja/changes_vs_upstream.md#9-windows-on-arm) を参照。
>
> **`0.13.1+modi` から更新する方へ。** フォークの機能もオプションも外していません。`git pull` の fast-forward で更新できます。同じコマンドでも変わる点は、LTX の出力（トラックが分かれる箇所と合流する箇所にフェードが入る）と、`0.13.1+modi` が保存した LTX の進行状況を再開できないことです（[変更点サマリの付録 E](docs/ja/changes_vs_upstream.md#付録-e-0131modi-からの変化)）。更新の手順はビルドガイドの 9 節です（[Linux](docs/ja/building_linux.md#9-0131modi-からの更新)、[Windows](docs/ja/building_windows.md#9-0131modi-からの更新)）。`0.13.0+modi` から更新する場合は 9.6 節と[付録 D](docs/ja/changes_vs_upstream.md#付録-d-0130modi-からの変化)も読んでください。`0.12.4+modi` 以前から更新する場合は、先に[付録 C](docs/ja/changes_vs_upstream.md#付録-c-0124modi-からの統廃合)を読んでください（`0.13.0+modi` で外した機能と、旧版（タグ `modi-v0124-final`）にとどまる方法）。
>
> - **上流との変更点一覧:** [docs/ja/changes_vs_upstream.md](docs/ja/changes_vs_upstream.md)。層別に、各機能の状態付き。機能別のガイドは下の[`+modi` のガイド](#上級者向け)にあります。
> - **ソースから実行します。** セットアップはビルドガイド（[Linux](docs/ja/building_linux.md)、[Windows](docs/ja/building_windows.md)）に従ってください。Windows 向けには `scripts/build_nuitka.py` で実験的なバンドルを作れます（[docs/ja/frozen_build.md](docs/ja/frozen_build.md)）。
> - **ソース（このフォーク/ブランチ）:** [sh202603/jasna @ `modi`](https://github.com/sh202603/jasna/tree/modi)

## 必要なもの

- **NVIDIA** の GTX 16 シリーズ / RTX 20 シリーズ以降と、新しいドライバー
  （Windows で 610 以上、Linux で 580 以上）。GTX 10 シリーズ以前では動きません。
- **NVIDIA DGX Spark**（GB10、Ubuntu 24.04）では `linux-arm64-nvidia` をダウンロードしてください。
  Spark では RTX 超解像とフレーム生成は使えません。
- **AMD** Radeon RX 6000 以降（実験的）。検証済みは RX 7000/9000 で、
  RX 6000 は未検証です。
- ローカルディスク上のフォルダー。パスに日本語、中国語、アクセント付きの文字
  など、英語以外の文字を含まないこと。

<details>
<summary>詳細</summary>

- NVIDIA: NVIDIA の [GPU 一覧](https://developer.nvidia.com/cuda/gpus)で
  コンピュート能力が 7.5 以上である必要があります。A100、H100、B200 などの
  データセンター向け GPU では動きません。
- AMD: 下の表をご覧ください。UNet 4x の二次復元に対応しています。
- CPU: AES 命令（AES-NI）が必要です。ここ 10 年ほどの CPU ならほぼ対応しています。
  仮想マシンでは CPU の種類を `host` にしてください。
- ディスク形式: Windows では NTFS、Linux では ext4、Btrfs、XFS、ZFS。ネットワーク
  ディスクは非対応です。SSD を使ってください。ハードディスク（HDD）では起動と
  モデルの読み込みが遅くなります。
- LTX は NVIDIA GTX 16 シリーズ（とても遅い）、RTX、DGX Spark、AMD Radeon RX 7000/9000 で動作します。
  AMD 内蔵 GPU は未検証です。VRAM 6 GB 以上、RAM 16 GB 以上、Linux ではカーネル 5.8 以降が必要です。
  NVIDIA GPU を使った WSL2 での LTX の動作は実験段階です。
  [LTX に必要なもの](docs/ja/models.md#ltx-に必要なもの)をご覧ください。

| AMD GPU | Jasna | LTX |
| --- | --- | --- |
| Radeon RX 9060/9070、Radeon AI PRO R9700 | 対応 | 対応（Windows はベータ版） |
| Radeon RX 7600–7900、Radeon PRO W7000 | 対応 | 対応（Windows はベータ版） |
| Radeon 740M/760M/780M/880M/890M、Ryzen AI Max（8050S/8060S） | 対応（未検証） | 対応（未検証） |
| Radeon RX 6000、Radeon PRO W6000 | 対応（未検証） | 非対応 |
| Radeon 610M/660M/680M/820M/840M/860M | 対応（未検証） | 非対応 |
| Radeon RX 5000、Radeon PRO W5000、RX Vega、RX 500 以前 | 非対応 | 非対応 |

</details>

## クイックスタート

1. OS とグラフィックカードに合う [Jasna をダウンロード](https://github.com/Kruk2/jasna/releases/latest)し、**すべての分割ファイル**を同じフォルダーに保存します。
2. Windows では `.7z.001` を 7-Zip で開き、`C:\Jasna` などの新しい空のフォルダーに展開します。
   [AMD または Linux](docs/ja/gui.md#amd-と-linux-のセットアップ) の場合は、先に追加の手順を確認してください。
3. Windows では `jasna.exe` をダブルクリックします。動画を追加し、**BasicVSR++** のまま **▶** を押します。
4. `Sample 1.mp4` と同じフォルダーに `Sample 1_restored.mp4` が保存されます。

**最初の処理は時間がかかります。** NVIDIA ではモデルの準備に 15～60 分かかります。その間は GPU を使う他のアプリを閉じてください。AMD では UNet 4x の初回だけ準備が必要です。

すでに Jasna をお使いの方は[更新方法](docs/ja/gui.md#更新)をご覧ください。

## モデルの選び方

- **BasicVSR++** は無料で高速です。まずはこちらをお試しください。
- **LTX** は時間がかかりますが、細部まで復元できます。支援者はすべてのモザイクにも、大きなものだけにも使えます。
  まずは [**v2 標準画質**](docs/ja/models.md#ltx-のオプション) がおすすめです。
- **お試しモード** では無料で LTX の速度を測れます。動画は復元されません。

[モデルと所要時間の比較](docs/ja/models.md#所要時間) · [LTX に必要なもの](docs/ja/models.md#ltx-に必要なもの)

## Jasna でできること

- [復元する区間を自分で選ぶ](docs/ja/segments.md)、[選択した区間だけをスキャンする](docs/ja/segments.md#モザイクスキャン)、[モザイクのあるシーンを自動で探す](docs/ja/segments.md#モザイクのあるシーンだけ)。
  モザイクのない部分が長く続く場合は、元の画質のままコピーできます。
- `--scan-output` で[モザイクの時刻と位置を JSON に書き出す](docs/ja/cli.md#復元せずにモザイクを探す)。`--scan-interval` で調べる間隔を指定できます。
- [キュー](docs/ja/gui.md#キュー)に動画を追加し、動画ごとにプリセットを選ぶ。プリセットごとに[ファイル名のテンプレート](docs/ja/gui.md#出力設定)を保存できます。
- 長い LTX ジョブを[一時停止して再開する](docs/ja/models.md#一時停止と再開)。動画全体を処理する場合、ステップ4で一時停止すると、再開時にステップ4を最初からやり直します。
- モザイクを復元せずに[動画の拡大、シャープ化、色調整](docs/ja/advanced_processing.md)だけを行う。
- RTX 40・50 シリーズで[フレームレートを 2 倍にする](docs/ja/gui.md#フレーム生成)。
- [VR180 動画](docs/ja/vr180.md)や[静止画](docs/ja/models.md#静止画復元sd-15)を復元する。
- 復元しながら[アプリ](docs/ja/gui.md)や[ブラウザー](docs/ja/streaming.md)で見る。

## ヘルプとコミュニティ

- [アプリガイド](docs/ja/gui.md): キュー、プリセット、出力名、動画プレーヤー、
  有効化。
- 問題がある場合: アプリ下部の**ログ**を押し、**エクスポート**でログファイルを
  保存します。質問するときに添付してください。

## プロジェクトを支援する

Jasna は無料です。支援は新しいモデルの訓練に使われます。主に GPU レンタル代
です。支援者には支援者向けモデルのライセンスコードが届きます:

| 支援額 | モデル |
| --- | --- |
| **合計 15 USD**（Ko-fi は **14 EUR**）以上 | **UNet 4x**: 復元した部分をよりシャープにします。<br>**SD 1.5**: 静止画用の実験的なモデル。 |
| **25 USD**（Ko-fi は **23 EUR**） | **UNet 4x** と **SD 1.5**、さらに<br>**LTX**: BasicVSR++ よりずっと遅いですが、より細かく復元します。この LTX モデルの今後のアップデートも含みます。 |

**2026 年 10 月 14 日までに 15 USD 以上**支援した方は、LTX を無料で使えます。

**LTX を選ぶ前に:**

- PC で LTX を**お試しモード（速度テスト）**で動かしてください。無料で、お使いの GPU で
  LTX が動くか、どれくらい時間がかかるかが分かります。動画は復元されません。
  [LTX に必要なもの](docs/ja/models.md#ltx-に必要なもの)をご覧ください。

### 支援できる場所

ライセンスコードは次の場所で**のみ**入手できます:

- [Ko-fi](https://ko-fi.com/kruk2)
- [Unifans](https://app.unifans.io/c/kruk2)
- 中国の方: [中国語版 README](README.zh.md#在闲鱼购买) をご覧ください

それ以外で Jasna、コード、改変ファイルを販売している人は詐欺です。そのキーは
使えず、そのファイルは PC 上で隠れたコードを実行する可能性があります。Jasna は
GitHub からのみダウンロードしてください。

### 有効化の手順

1. 上のどれかで支援します。**ライセンスコード**が届きます。
2. Jasna で **Jasna を有効化**を開き、ライセンスコードを入力し、
   **自分のPC**か**レンタル・共用のPC**を選んで**有効化**を押します。

1 つのライセンスコードは**同時に 3 台**まで使えます。TPM 2.0 セキュリティチップの
ある自分の PC（多くの Windows 11 PC）では、その後オフラインで動きます。それ以外では、
支援者向けモデルを使う間インターネットが必要です。詳しい説明とトラブル対応:
[支援者向けモデルの有効化](docs/ja/gui.md#支援者向けモデルの有効化)。レンタル GPU:
[クラウド GPU](docs/ja/cloud.md) をご覧ください。

ライセンスコードを使うと、[支援者ライセンス規約](SUPPORTER_TERMS.md)（英語）に同意したことになります。

## 上級者向け

- [アプリガイド](docs/ja/gui.md) · [モデルと速度](docs/ja/models.md) · [VRAM と GPU 使用量の調整](docs/ja/tuning.md)
- [区間エディター](docs/ja/segments.md) · [VR180](docs/ja/vr180.md) · [動画と出力の設定](docs/ja/advanced_processing.md)
- [コマンドライン](docs/ja/cli.md) · [クラウド GPU](docs/ja/cloud.md) · [ストリーミング](docs/ja/streaming.md) · [ベンチマーク](benchmarks/)
- [ソースから実行](docs/en/development.md)（英語）すると無料の BasicVSR++ を使えます。支援者向けモデルには公式リリースが必要です。

**`+modi` のガイド**（このフォークの機能。英語と日本語のみ）:

- [上流との変更点](docs/ja/changes_vs_upstream.md): modi の全機能を層別に、
  状態、組み合わせの可否、リベース履歴、`0.13.0+modi` からの変化、`0.12.4+modi` から外した機能とともに。
- [SwiftVR / SwiftVR distill](docs/ja/swiftvr.md) 二次復元: 外部の拡散モデル（CLI のみ）。
- [自前 LTX モデルの学習](docs/ja/ltx_lora_training.md): 公開の LTX-2.3
  チェックポイントを変換し、jasna の LTX 経路向けに IC-LoRA を学習する（Linux で検証）。
- [kukkiri の LTX 重みを使う](docs/ja/ltx_kukkiri.md): 公開されているモザイク復元用の
  LTX-2.5 重みを変換し、jasna の LTX 経路で動かす。
- [フレーム生成](docs/ja/frame_generation.md): `--frame-generation` 2x/4x、RIFE と RTX の
  バックエンド。
- [SwiftVR / RelayVSR の全画面アップスケール](docs/ja/worker_upscale.md):
  `--upscale swiftvr` / `relayvsr`。復元済みの動画にも掛けられる。
- [Linux でのビルド](docs/ja/building_linux.md)、
  [Windows でのビルド](docs/ja/building_windows.md)、
  [Windows 向け凍結バンドル](docs/ja/frozen_build.md): ソースからのセットアップと
  パッケージング。
- [Windows ビルドガイド用のエージェントスキル](scripts/agent_skills/README.md):
  Windows のビルドガイドを AI エージェントに手順ごとに実行させるスキルの見本
  （英語版と日本語版）。新規のセットアップにも更新にも使える。`0.13.0+modi` 向けの版は、新規の
  セットアップと更新のどちらも Windows で実行して確認した（2026-12-06）。`0.13.1+modi` では
  ガイドの更新を Windows で実行し（2026-12-14）、`preflight.ps1` を PowerShell 5.1 と 7 で流したが、
  スキルを通しての実行はしていない。`0.13.2+modi` でも、ガイドの更新を Windows で実行したが
  （2026-12-20）、スキルを通しての実行はしていない。

## ライセンス

Jasna の公開アプリケーションソースは AGPL-3.0 です。モデルと同梱依存関係には、
それぞれのライセンスが適用されます。[ライセンスとソース公開範囲](LICENSING.md)、
[モデルの通知](assets/THIRD_PARTY_MODELS.md)、
[リリースソース対応表](RELEASE_SOURCES.md)をご覧ください。

## 謝辞

- **Lada**: Jasna は Lada に
  着想を得ており、一部は Lada をベースにしています。Jasna で使っている
  `mosaic_restoration_1.2` モデルは、Lada 作者の ladaapp によって訓練されました。
- **ZeLeFans**: VR 検出モデルと、モザイクの形状および VR 投影に関する詳細な
  分析に感謝します。
