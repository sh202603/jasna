# 変更点サマリ: `modi`（`0.13.2+modi`）vs upstream

このブランチが upstream [Kruk2/jasna](https://github.com/Kruk2/jasna) に対して加えている変更を、「いつ追加したか」ではなく「**今、何が違うか**」で整理したものです。

- ブランチ: `modi`（fork `https://github.com/sh202603/jasna.git`）
- バージョン: `0.13.2+modi`。upstream `187a28a1`（`v0.13.2` タグ）がベース
- リベース方針: **重複する機能は upstream 優先。** upstream が自前で実装した項目はブランチから外し、本文ではなく[付録 A](#付録-a-upstream-に吸収されたまたは-drop-した変更)に記載します。

> **`0.13.1+modi` から更新する方へ。** フォークの機能もオプションも外していません。履歴を作り直していないので、`git pull` の fast-forward で更新できます。同じコマンドでも変わる点は、LTX の出力（トラックが分かれる箇所と合流する箇所にフェードが入る）と、`0.13.1+modi` が保存した LTX の進行状況を再開できないことです。
> 一覧は[付録 E](#付録-e-0131modi-からの変化)、更新の手順はビルドガイドの「`0.13.1+modi` からの更新」（[Linux](building_linux.md#9-0131modi-からの更新)、[Windows](building_windows.md#9-0131modi-からの更新)）にあります。
> `0.13.0+modi` から更新する場合は[付録 D](#付録-d-0130modi-からの変化)も読んでください。`0.12.4+modi` 以前から更新する場合は、先に[付録 C](#付録-c-0124modi-からの統廃合)を読んでください（`0.13.0+modi` で外した機能の一覧と、旧版にとどまる方法）。

本書の読み方:

| 節 | 内容 |
| --- | --- |
| [1. この公開ビルドの範囲](#1-この公開ビルドの範囲) | 公開ソースではできないこと（支援者モデル、リリース版の LTX 重み） |
| [2. 機能一覧](#2-機能一覧) | modi の全機能・切り替え方・状態・詳細ドキュメントを 1 表に |
| [3. 復元モデル](#3-復元モデル) | SwiftVR / SwiftVR distill 二次復元、LTX の window の鮮明化と描き直し、RTX Super Res の追加オプション、kukkiri の LTX 重み、自前 LTX モデルの学習、LTX のフレーム全体の復元 |
| [4. 動画全体の処理](#4-動画全体の処理) | フレーム生成の 4x と `rife` / `rtx` バックエンド、SwiftVR / RelayVSR の全画面アップスケール |
| [5. GUI](#5-gui) | modi 機能の設定項目 |
| [6. このブランチで保持しているバグ修正](#6-このブランチで保持しているバグ修正) | upstream に無い修正 |
| [7. ビルド・依存・パッケージング](#7-ビルド依存パッケージング) | upstream との差分、重みの解決、Nuitka バンドル、ビルドガイド、upstream の更新機能との関係 |
| [8. 機能の組み合わせ](#8-機能の組み合わせ) | 互換マトリクス |
| [9. Windows on ARM](#9-windows-on-arm) | 利用者の PR で入った、Windows on ARM でソースから動かすための変更 |
| [付録 A](#付録-a-upstream-に吸収されたまたは-drop-した変更) | upstream に吸収された、または drop した旧 modi 変更 |
| [付録 B](#付録-b-リベース履歴) | 各リベースで取り込んだ upstream の変更と fork 側の適合（新しい順） |
| [付録 C](#付録-c-0124modi-からの統廃合) | `0.13.0+modi` で外した機能、旧コマンドとの対応、既定の動作の変化、旧版にとどまる方法 |
| [付録 D](#付録-d-0130modi-からの変化) | `0.13.0+modi` から `0.13.1+modi` で変わった点 |
| [付録 E](#付録-e-0131modi-からの変化) | `0.13.1+modi` から `0.13.2+modi` に更新すると変わる点 |

各機能には設計・計測・検証記録を載せた専用ドキュメントがあります。本書は「何か・どう有効にするか・何を拒否するか・現状」を述べ、数値は要点だけに絞っています。

---

## 1. この公開ビルドの範囲

- **支援者モデルは不活性（inert）。** `unet-4x`、SD 1.5 画像復元、有効化フローは非公開の `jasna/protection` サブモジュールを要し、この公開フォークには含まれません。upstream のコードは同梱されますが動作しません。これらのモデルは upstream の公式リリースを使ってください。
- **LTX による復元は、自前モデルか、変換した公開重みでのみ可能です。** リリース版の LTX 重みは暗号化（`.enc`）されて配布され、復号できるのは公式リリースだけなので、その重みでは `--restoration-model-name ltx` などの LTX モデルと GUI の LTX モードは動かず、`--ltx-trial` はランダム重みで速度を測るだけです。推論経路そのものは公開コードで平文の safetensors を読み込みます。[ltx_kukkiri.md](ltx_kukkiri.md) は、kukkiri が平文で公開しているモザイク復元用の LTX-2.5 重みを変換して使う手順です（[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）。[ltx_lora_training.md](ltx_lora_training.md) は、公開の LTX-2.3 チェックポイントとモザイク/原画ペアで学習した IC-LoRA からその経路向けのモデルを作る手順です（[3.7](#37-自前-ltx-モデルの学習scriptsltx_lora_training)）。
- **それ以外は動作します**: 検出、BasicVSR++ 復元、RTX Super Res と TVAI の二次復元、区間エディター、VR180、ストリーミング、エクスポート後アクション、そして以下の modi 機能。
- **ソースから実行します。** セットアップはビルドガイド（[Linux](building_linux.md)、[Windows](building_windows.md)）に従います。Windows 向けには `scripts/build_nuitka.py` で実験的なバンドルを作れます（[frozen_build.md](frozen_build.md)）。upstream が v0.13.0 で入れたアプリ内更新（`--update`、GUI の更新案内）はこのフォークのビルドには適用されません（[7](#7-ビルド依存パッケージング)）。

## 2. 機能一覧

「検証済み」は、その OS の実機で e2e（入力から出力まで）走らせたことを指します（Linux: RTX 5080 16 GB、Windows 11: RTX 5060 Ti 16 GB または RTX 5080 16 GB）。
状態の列は、最後に検証したベースを書いています。`v0.13.2` ベースでの検証（Linux と Windows、2026-12-20）は[付録 B](#付録-b-リベース履歴)の先頭に、`v0.13.1` ベースでの検証（Linux と Windows、2026-12-14）はその次にあります。

| 領域 | 機能 | 切り替え | 状態 | 詳細 |
| --- | --- | --- | --- | --- |
| 二次復元 | SwiftVR（inline） | `--secondary-restoration swiftvr-inline` | 実験的。v0.13.0 ベースは Linux で scale 2 と 4 の完走を確認（2026-12-06、RTX 5080。出力の目視は未実施）。それ以前の検証は swiftvr.md | [swiftvr.md](swiftvr.md)、[3.1](#31-swiftvr-二次復元) |
| 二次復元 | SwiftVR distill（プロセス内の小型 student） | `--secondary-restoration swiftvr-distill` | 実験的。v0.13.0 ベースは Linux で完走を確認（2026-12-06。フレーム生成との併用と LTX の window も。出力の目視は未実施） | [swiftvr.md](swiftvr.md#swiftvr-distill--secondary-restoration-swiftvr-distill)、[3.2](#32-swiftvr-distill-二次復元) |
| LTX | window の鮮明化: compose 段で各 LTX window に RTX Super Res の deblur（upstream の LTX super resolution の上に modi の方針） | LTX モデル + `--secondary-restoration rtx-super-res`（CLI と GUI） | v0.13.0 ベースは Linux で確認（2026-12-06）: 全 window の 2 倍 + deblur `low`（ログ）、kukkiri の重みでの完走、`--ltx-auto-split` との併用、`--rtx-scale 4` の拒否。Windows でも同じ項目を確認し（2026-12-06）、出力は利用者の目視で問題なし | [3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res) |
| LTX | window の描き直し: compose 段で各 LTX window を SwiftVR、distill、RelayVSR のどれかで 2 倍に描き直す | LTX モデル + `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`（CLI 専用。`--ltx-auto-split` は指定が無ければ自動で無効になる） | 実験的。v0.13.0 ベースは Linux で 3 種とも完走を確認（2026-12-06、kukkiri の重み。45 フレームの短い素材も）。Windows でも 3 種とも完走を確認し（2026-12-06、890 フレームの素材）、`swiftvr-inline` と `relayvsr` の出力は利用者の目視で問題なし | [3.4](#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr) |
| 二次復元 | RTX Super Res の追加オプション | `--rtx-strength`、`--rtx-highbitrate` | オプトイン。目視確認済み | [3.5](#35-rtx-super-res-の追加オプション) |
| LTX | kukkiri の LTX 重み: 公開されているモザイク復元用の LTX-2.5 重み（`kiyo-ltx-v1`、`kiyo-ltx-v1.1`、`kiyo-ltx-v1.2`）を変換して LTX 経路で使う | `scripts/ltx_lora_training/convert_kukkiri_ltx.py`、`--restoration-model-name ltx --restoration-model-path <フォルダー>` | v0.13.0 ベースは Linux で確認（2026-12-06、RTX 5080 16 GB）: 512 px と 768 px の canvas、`--ltx-fast`、`--ltx-auto-split`、二次復元 4 種、フレーム生成、全画面アップスケールが完走。Windows でも確認（2026-12-06、RTX 5080）: `--ltx-fast` を除く同じ構成が完走し、出力は利用者の目視で問題なし、Linux と同等。`kiyo-ltx-v1.1` は v0.13.1 ベースの Linux で確認（2026-12-14）: 変換と 7 構成の実行が完走、利用者の目視では v1 の出力と大きな違いなし（2 素材）。Windows でも確認（2026-12-14、RTX 5060 Ti）: 変換と 6 構成の実行が完走、利用者の目視で v1 と同等。`kiyo-ltx-v1.2` は Linux で確認（2026-12-17）: 変換と 7 構成の実行が完走、利用者の目視では 9 本中 7 本が v1.1 と同等、2 本で違いあり。Windows でも確認（2026-12-17、RTX 5060 Ti）: 変換と 6 構成の実行が完走、時間は v1.1 と同じ、出力は利用者の目視で問題なし、Linux と同等（v1.1 との優劣は比べていない） | [ltx_kukkiri.md](ltx_kukkiri.md)、[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd) |
| LTX | 自前モデルの学習: 公開の LTX-2.3 チェックポイントの変換と、jasna の LTX 経路向け IC-LoRA の学習 | `scripts/ltx_lora_training/` | Linux で変換・学習・推論まで検証済み（v0.11.3 ベース）、Windows と ARM64 は未検証 | [ltx_lora_training.md](ltx_lora_training.md)、[3.7](#37-自前-ltx-モデルの学習scriptsltx_lora_training) |
| LTX | フレーム全体の復元: モザイクを検出せず、場面ごとにフレーム全体を元の解像度のまま LTX で復元する | LTX モデル + `--ltx-full-frame`（CLI のみ。`--ltx-auto-split` は指定が無ければ 0 になる） | Linux で確認（2026-12-20、RTX 5080、`kiyo-ltx-v1.2`）: 480p と 720p の 6 本と `--segments` の範囲指定が完走。利用者の目視は試作の出力で実施。2026-12-30 に 720p の 17 分の動画と 1920x1080 が 16 GB の GPU で完走。Windows でも確認（2026-12-31、RTX 5080）: 720p と 1920x1080 が完走し、時間は Linux と同じ水準、出力は利用者の目視で問題なし、Linux と同等。1920x1080 を超える動画は未実行 | [ltx_kukkiri.md](ltx_kukkiri.md#6-フレーム全体を復元する--ltx-full-frame)、[3.8](#38-ltx-のフレーム全体の復元--ltx-full-frame) |
| 動画全体 | フレーム生成: upstream の 2x RTX フレーム生成の上に 4x、RIFE バックエンド、RTX 品質モード | `--frame-generation 2x\|4x`、`--frame-generation-backend rtx\|rife`、`--frame-generation-rtx-mode` | v0.13.0 ベースは Linux で確認（2026-12-06）: RTX の 2x と 4x、RIFE（GPU と CPU エンコーダ）、`--restoration-model-name none` での 2 パス、LTX との併用。フレーム数は期待どおり、出力の目視は未実施 | [frame_generation.md](frame_generation.md)、[4.1](#41-フレーム生成) |
| 動画全体 | SwiftVR / RelayVSR の全画面アップスケール | `--upscale swiftvr\|relayvsr`（二次復元・フレーム生成とは排他、CLI のみ）、`--upscale-order before`（LTX + `relayvsr`） | v0.13.0 ベースは Linux で確認（2026-12-06）: 復元と同じ実行、`--restoration-model-name none` での 2 パス、LTX（kukkiri）+ `relayvsr` が完走、フレーム生成との併用は拒否。出力の目視は未実施。`--upscale-order before` は Linux で確認（2026-12-19）: 4 本が完走、中断からの再開、利用者の目視は試作の出力で実施。v0.13.2 ベースは Linux と Windows で確認（2026-12-20）: 完走、中断からの再開、利用者の目視 | [worker_upscale.md](worker_upscale.md)、[4.2](#42-swiftvr--relayvsr-の全画面アップスケール--upscale-swiftvr--relayvsr) |
| パッケージング | Windows 向け Nuitka バンドル | `scripts/build_nuitka.py` | 実験的、Windows のみ。`v0.13.0` ベースでは未検証 | [frozen_build.md](frozen_build.md)、[7](#7-ビルド依存パッケージング) |
| ビルド | ソースからのセットアップガイド | なし | Linux は v0.13.1 ベースで、新しい作業フォルダーでガイドの手順をそのまま実行して確認（2026-12-14）。Windows は v0.13.2 ベースで、更新（9 節）を既存の環境で実行して確認（2026-12-20、RTX 5060 Ti）。新しい作業フォルダーでの S2〜S8 は v0.13.0 ベースで確認（2026-12-06）。v0.13.1 ベースで書き換えた 5.4 節は、Windows では未実行 | [building_linux.md](building_linux.md)、[building_windows.md](building_windows.md) |
| 対応環境 | Windows on ARM でソースから動かすための変更（利用者の PR #8） | 環境変数 `JASNA_RFDETR_BACKEND`、`JASNA_LTX_KERNELS`。ほかに自動で働く項目が 2 つ（GB10 の launch 設定は Windows on ARM だけ、LTX のモデルファイルの素の読み込みは Windows 全体） | x64 で既定で働くのは、Windows での LTX のモデルファイルの読み込みだけ（2026-12-17 から。[6](#6-このブランチで保持しているバグ修正)）。Linux x64 で 2 つのスイッチの完走と、経路を強制したテストを確認（2026-12-14）。Windows x64 でも経路を強制したテスト（`tests/test_windows_arm64_modi.py`、14 件）が通り、既定の実行は TensorRT の検出と Triton の LTX kernel のままだった（2026-12-14）。Windows on ARM の実機はこのフォークでは未確認 | [9](#9-windows-on-arm) |

外部モデル系の機能（SwiftVR、SwiftVR distill、RelayVSR）は GUI には出ず、CLI 専用です。GUI に出るのはフレーム生成の追加項目と RTX Super Res の追加オプションです（[5](#5-gui)）。

---

## 3. 復元モデル

### 3.1 SwiftVR 二次復元

`--secondary-restoration swiftvr-inline` は、BasicVSR++ が復元した 256px のクロップを [SwiftVR](https://github.com/H-oliday/SwiftVR)（one-step streaming diffusion VSR、Wan2.2-TI2V-5B バックボーン、Apache-2.0）で描き直します。fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR) の `modi` ブランチが必須です（フレーム数を保つメモリ上の clip API `SwiftVRPipeline.restore_clip()` を追加）。クロップは 1024px（4x）または 512px（`--swiftvr-scale 2`）へ。checkout、約 20 GB のチェックポイント、`uv sync` の venv は利用者が用意します（`--swiftvr-repo`）。

- **プロセスモデル**: 同期の `SecondaryRestorer` が、SwiftVR venv の常駐 worker（`jasna/restorer/swiftvr_inline_worker.py`）と stdin/stdout で 1 クリップずつ往復します。SwiftVR は固定チャンク（先頭 28、以降 24 フレーム）で処理するので VRAM は clip 長に依存せず、clip 上限はありません。短い clip は `restore_clip()` の中で埋めます。
- **高速化は既定 on（`--swiftvr-accel`、`--no-swiftvr-accel` で無効）**: fork の FP8 DiT と torch.compile。worker はモデルを読む前に GPU 世代（sm89 以上）と Triton のカーネルビルドを確かめ、使えない部品を外して理由をハンドシェイクで返します。FP8 が外れると DiT は bf16（約 12 GiB）で動き 16 GB では一次と同居できないため、jasna は警告して続行し、VRAM 不足なら OOM で失敗します。
- **色補正は常時適用**（wavelet、一次出力の bicubic 拡大を参照）、GPU 上でフレームごとに適用。`JASNA_SWIFTVR_COLOR_FIX` は検証専用の上書き。
- **切り出し view の平滑化（`--swiftvr-view-window`、既定 15、`0` で無効）**: scale 2 の揺れの主因は、SwiftVR に渡す切り出しの枠がフレームごとに動くこと（クロップは検出枠に追従し、SwiftVR はサブピクセルのずれに反応してディテールを描き直す）でした。一次段の末尾で各フレームの 256 格子を前後 N フレームの移動平均の配置（view）へ再サンプルして渡し、blend は view から元フレームへ直接リサンプルします。crop 単位の flow-warping error 比は scale 2 で 4.99 → 2.57（scale 4 は 2.16）。一次復元、mask、worker、ワイヤは不変で、無効時と他の二次復元は bit 不変。`jasna/tracking/crop_view.py`、`restoration_pipeline.py`、`blend_buffer.py`、`pipeline_items.py`。原因の特定と対策は [mioh-labs](https://github.com/mioh-labs/mioh) の報告によります。
- **フラグ**: `--swiftvr-repo`（必須）、`--swiftvr-python`、`--swiftvr-model-dir`、`--swiftvr-scale {2,4}`、`--swiftvr-view-window`、`--swiftvr-accel`。
- **制約**: `--frame-generation` と `--upscale` は拒否します（常駐 worker と VRAM を分け合うため。必要なら `--restoration-model-name none` で 2 回に分けます）。`--stream` と VR モードは拒否しませんが、v0.13.0 ベースでは未検証です。GUI には出ません。
- **VRAM の余裕が減りました**: `0.12.4+modi` までは `swiftvr-inline` が BasicVSR++ の FP8 upsample（`--fp8-recon`）を自動で有効にし、jasna 側のピークを 0.9〜1.7 GB 下げていました。FP8 は外したので（[付録 C](#付録-c-0124modi-からの統廃合)）、BasicVSR++ は常に TensorRT 経路で動きます。[swiftvr.md](swiftvr.md) の VRAM の実測は FP8 ありの値です。
- **状態**: `tests/test_swiftvr_inline.py`、`test_crop_view.py`、`test_worker_env.py`。`0.12.4+modi` までに Linux・Windows で両 scale・480p と 1080p の e2e を検証済み。GPU 全体ピーク（Linux、FP8 あり）: scale 4 で 12.6 GB、scale 2 で 10.3 GB。全計測、Windows の注意事項、「時間安定性を決める要因」の調査は [swiftvr.md](swiftvr.md)。

### 3.2 SwiftVR distill 二次復元

`--secondary-restoration swiftvr-distill` は、SwiftVR の出力から蒸留した小さな畳み込みの student（`TinyROIEnhancer`、24 チャンネル、残差ブロック 12 個、約 13 万パラメータ、チェックポイント `roi-distill-pilot-v1`）を SwiftVR の代わりに動かします。256px の一次クロップを 5 フレームずつ入れ、中央フレームを 512px（2x）で受け取り、`--swiftvr-scale 2` と同じく再 blend します。jasna のプロセス内で PyTorch FP32 で動き、checkout、venv、worker は不要です。重みは [mioh](https://github.com/mioh-labs/mioh) の作者が学習して [`okatti/swiftvr-distill`](https://huggingface.co/okatti/swiftvr-distill) に公開したもの（AGPL-3.0）。同梱せず、`model_weights/` に `swiftvr-distill.pt` を置きます（別の場所なら `--swiftvr-distill-model`）。

- **復元器**: `jasna/restorer/swiftvr_distill_secondary_restorer.py`（中央フレーム 4 枚ずつのバッチ、5 フレーム窓は clip の端を繰り返す）。`swiftvr_distill_model.py` のモデル定義は公開 README どおり（3x3 conv 15→24 と ReLU、`x + 0.1 * conv(relu(conv(x)))` のブロック 12 個、3x3 conv 24→12 と PixelShuffle(2)、出力 = 中央フレームの双線形 2 倍 + その細部）。ローダーは検査済みの dict だけを `weights_only=True` で受け付けます。
- **フラグ**: `--swiftvr-distill-model`、`--swiftvr-distill-view-window`（既定 15。3.1 の view 平滑化を再利用）、`--swiftvr-distill-strength`（既定 0.75、0〜2。双線形拡大に足す分の比率）、`--swiftvr-distill-stabilize`（既定 0、実験的。テストクリップでは強さを下げたのと同じ引き換えにしかならなかった）。
- **連動なし**: `--frame-generation` も `--upscale` も拒否せず、色補正もありません。GUI には出ません。`--stream` と `--segments` は未検証。
- **状態**: `tests/test_swiftvr_distill.py`。Windows（2026-10-05）と Linux（2026-10-08）で検証済み: 1080p 素材で既定値の揺れの増加は +8.6%、質感 122%（二次復元なし基準）、scale 2 の `swiftvr-inline` は +10.9% / 130%。二次段の時間は SwiftVR の約 1/7（1080p 4203 フレーム: 5.8 秒対 38.9 秒）、VRAM の上乗せは約 5.5 GB に対して最大 0.4 GB。8K SBS の VR 素材も完走。利用者の目視では揺れの違和感は少なく質感も悪くない。詳細は [swiftvr.md](swiftvr.md#swiftvr-distill--secondary-restoration-swiftvr-distill)。

### 3.3 LTX の window の鮮明化（`--secondary-restoration rtx-super-res`）

upstream は 0.12.1 で LTX window 向けの RTX Super Res を入れました（`b508fdab`。このフォークの issue #612 の提案の後）。LTX モデルで `--secondary-restoration rtx-super-res` を選ぶと、crop がモデルの canvas より大きい window を、compose が拡大して戻す前に 2 倍にし、deblur は `--rtx-deblur` のとおり（既定 `none`）です。このフォークは upstream のコード（`jasna/ltx/super_res.py`、`LtxRender.super_res`）の上に自分の方針を保ちます。

- **deblur パスが走るときは全 window を 2 倍にします。** 多くの window で canvas は crop へ縮小して戻されるので 2 倍自体はほとんど何も足さず、鮮明化を担うのは deblur パスで、縮小される window にも効きます。`--rtx-deblur none` を明示したときは upstream の選択（拡大される window だけ）に戻ります。
- **deblur の既定は `low`**（LTX ジョブの `rtx-super-res`。`LTX_SHARPEN_RTX_DEBLUR`）。明示の `--rtx-deblur` が優先します。GUI の deblur 設定は常に明示扱いなので、LTX ジョブではその `none` を `low` に写します。このため GUI では LTX ジョブで deblur なしの super resolution を選べません（CLI では `--rtx-deblur none` で選べます）。
- **対象は LTX が復元する window だけです。** `--ltx-auto-split`（v0.13.1 から既定で有効。動画の高さの 9 % 未満のモザイク）で BasicVSR++ へ回った小さなモザイクには、upstream の規則どおり二次復元が掛かりません。全部のモザイクを鮮明化の対象にするには `--ltx-auto-split 0` を付けます。
- **upscaler は最初の window をデコードする前に読み込み**（`LtxSuperRes.prepare`、その pass が 2 倍にする canvas 辺ごとに 1 つ）、compose 段の後に解放します（`release`）。decode budget はデコード時点の空き VRAM なので、初回使用時に読み込むと最初の window だけ tile 配置が変わるためです。
- **speed profile**: super resolution を使う実行は budget 名に `+rtx` を付けます（compose が遅くなるため）。
- **検査**: LTX ジョブで明示の `--rtx-scale 4` は拒否します（LTX window は常に 2 倍。`0.12.4+modi` までは `--ltx-auto-split` と併用なら通していましたが、v0.13.0 からの auto split では BasicVSR++ 側に二次復元が掛からないので、倍率 4 を使う場所がありません。upstream は v0.13.1 で、LTX ジョブの `--rtx-scale` と `--temporal-overlap` を「効果が無い」という警告にしました。このフォークは 2 以外の `--rtx-scale` をエラーのままにしています）。nvvfx の有無は何も読み込む前に検査。`--rtx-strength` と `--rtx-highbitrate`（[3.5](#35-rtx-super-res-の追加オプション)）は LTX window にも効きます。
- **コード**: `LtxSuperRes.sharpens` / `windows_to_upscale` / `prepare` / `release` と引数 `strength` / `highbitrate`（`jasna/ltx/super_res.py`）、`_SegmentComposer`（`jasna/ltx/compose_pass.py`）と `compose_spans` / `_profile_key`（`jasna/ltx/restore.py`）、`cli_modi.rtx_deblur()` / `ltx_sharpens()` / `check_ltx_rtx_scale()`、`build_restoration_session` の nvvfx 検査、`gui/video_session._rtx_deblur()`。2 倍の呼び出しと stream の順序づけは upstream のものです。
- **状態**（Linux、RTX 5080、2026-10-24、v0.11.3 ベース、30 秒プローブ素材 2 本を自前学習の LTX モデルで）: 全変種が鮮明化なしの実行と同じ plan（2 track、9 window）と枚数で完走。壁時計 +0〜6%（compose 段で 2〜4.5 秒）、VRAM は計測差なし。鮮明化なしを基準に、deblur `low` は両素材で texture +18%、揺れ +2〜3%。`medium` は +40% でユーザー目視でもシャープ過ぎたため、既定を `low` にしました。1080p では段階差なし（+17〜19%）。v0.12.1 ベースでは自前学習のモデルで Linux と Windows を検証しユーザー目視合格、v0.12.4 ベースでは kukkiri の重みで両 OS を検証しました（[3.4](#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr) の表）。テスト: `tests/test_ltx_sharpen_cli.py`、`tests/test_ltx_sharpen_gpu.py`（trial 重み、約 3 分）、`tests/test_ltx_super_res_modi.py`。

### 3.4 LTX の window を描き直す二次復元（`swiftvr-inline` / `swiftvr-distill` / `relayvsr`）

LTX モデルでは、`--secondary-restoration` に `swiftvr-inline`（本家 SwiftVR、worker）、`swiftvr-distill`（プロセス内の distill モデル）、`relayvsr`（RelayVSR、worker）も選べます。`relayvsr` はこの使い方専用で、BasicVSR++ のジョブでは拒否します。[3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res) の RTX Super Res と同じ compose 段の差し込み口を使い、decode した LTX の canvas を 2 倍に描き直してから合成します。CLI 専用です。

```bash
jasna --input in.mp4 --output out.mkv \
      --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri \
      --secondary-restoration swiftvr-inline --swiftvr-repo ~/SwiftVR --swiftvr-model-dir ~/SwiftVR/checkpoints

# RelayVSR（fork sh202603/RelayVSR の checkout と 2 倍の重み。worker_upscale.md の「RelayVSR に必要なもの」と同じ）
jasna --input in.mp4 --output out.mkv \
      --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri \
      --secondary-restoration relayvsr --relayvsr-repo ~/RelayVSR
```

- **`--ltx-auto-split` は自動で無効になります。** upstream の auto split は、同じ LTX ジョブの中で小さなモザイクを BasicVSR++ へ回します。回されたモザイクには二次復元が掛からず、BasicVSR++ が worker と同じ GPU に同居することになるので、この 3 種の二次復元とは組み合わせません。upstream は v0.13.1 で auto split を既定で有効にしました（動画の高さの 9 % 未満）。そのため、この 3 種を選んだ LTX ジョブでは、`--ltx-auto-split` の指定が無ければ 0（無効）にして、その旨を 1 行表示します（`cli_modi.default_ltx_auto_split`）。0 より大きい値を明示した場合は起動時エラーです。`0.13.0+modi` は auto split が既定で無効だったので、同じコマンドの動作は変わりません。`0.12.4+modi` までは、auto split の BasicVSR++ 区間にだけこれらの二次復元を掛ける形で併用できました。
- **window を丸ごと 1 回で復元します**（`jasna/ltx/window_restorer.py` の `LtxWindowRestorer`）。SwiftVR 系は前後のフレームを見るモデルなので、RTX Super Res のようにフレーム 1 枚ずつではなく、decode した window の canvas（512 px か 768 px、最大 121 フレーム）をまとめて 2 倍の復元器へ渡します（scale 2、view-window なし）。v0.13.0 は短い track に短い window を割り当てるので、復元器には 121 フレームより短い window も届きます。
- **RelayVSR は window 1 個を動画 1 本として流します**（`jasna/restorer/relayvsr_window_restorer.py`）。worker は `--upscale relayvsr` と同じもので、2 倍の重みの組を使います。RelayVSR は本来 K/V キャッシュを動画全体で持ち続けますが、ここでは window ごとに空から始まり、window 同士が共有するフレームは両方で復元して compose の crossfade で混ぜます。`--relayvsr-window-size`、`--relayvsr-wan-weights`、`--relayvsr-kv-cache`、`--relayvsr-kv-cache-dtype`、`--relayvsr-fast` は [worker_upscale.md](worker_upscale.md#relayvsr-に必要なもの) と同じ意味です。
- **出力に出ないフレームは渡しません。** 後ろの window の先頭 9 フレームは compose の重みが 0 で、decoder が色を崩すフレームでもあるので（`UNFUSED_LEAD_FRAMES`）、復元器の時間方向の文脈にも入れません。
- **復元器は compose 段の間だけ存在します。** compose の開始時に読み込み（SwiftVR と RelayVSR は worker を起動）、終了時に閉じます。denoiser はその前に GPU から降りているので、LTX の transformer と worker は同居しません。
- **window の decode と復元は交互に走ります。** 次の window の先行 decode が復元と重なると両方のピークが同時に載るため、復元の前に decode のキャッシュを解放し、復元の間は次の decode を待たせます。これが無いと 16 GB カードで SwiftVR が VRAM 不足になりました。
- **検査**: 明示の `--swiftvr-scale 4` は拒否（LTX window は常に 2 倍）。`swiftvr-distill` で `--ltx-large-canvas` と `--swiftvr-distill-stabilize` の併用は拒否。`swiftvr-inline` / `relayvsr` と `--ltx-large-canvas` の併用は 20 GB 未満の GPU で拒否します（16 GB では 768 px window の decode と worker が同時に収まらず、どちらも VRAM 不足で落ちました）。`relayvsr` は、重みの先読み（`--relayvsr-wan-offload`、20 GB 未満では既定で有効）が効いていれば通します（worker が持つ VRAM が 4.9 GiB から 1.2 GiB になり、16 GB で完走しました。[worker_upscale.md の「重みの先読み」](worker_upscale.md#重みの先読み--relayvsr-wan-offload)）。`swiftvr-inline` と `relayvsr` は `--frame-generation` と `--upscale` を拒否します。SwiftVR / RelayVSR の checkout や重みの有無は、何も読み込む前に検査します。
- **speed profile**: budget 名に `+swiftvr-inline` / `+swiftvr-distill` / `+relayvsr` を付けます。初回は speed test の compose でも復元器が 1 回起動します。

実測（Linux、RTX 5080 16 GB、2026-11-27、v0.12.4 ベース、kukkiri の重み、30 秒素材 2 本、各 9 window、`--cq 14`）。compose は LTX の compose 段の時間、VRAM はカード全体の最大（デスクトップ常駐約 2.1 GB を含む）、texture と揺れは二次復元なしの出力に対する比（LTX が元動画を変えた領域で測定）です。

| 素材、canvas | 二次復元 | compose | 壁時計 | VRAM 最大 | texture | 揺れ |
| --- | --- | --- | --- | --- | --- | --- |
| 720x480、512 px | なし | 9.9 秒 | 36 秒 | 13.3 GB | 100% | 0% |
| | `rtx-super-res`（deblur `low`） | 11.8 秒 | 38 秒 | 13.2 GB | 124.0% | +4.2% |
| | `swiftvr-distill` | 20.5 秒 | 47 秒 | 13.5 GB | 113.6% | +3.8% |
| | `swiftvr-inline` | 38.7 秒 | 67 秒 | 14.1〜14.8 GB | 114.4% | +3.5% |
| | `relayvsr` | 38.2 秒 | 66 秒 | 13.6〜14.8 GB | 127.7% | +5.7% |
| 1080p、512 px | なし | 11.3 秒 | 38 秒 | 13.5 GB | 100% | 0% |
| | `rtx-super-res`（deblur `low`） | 12.2 秒 | 39 秒 | 13.5 GB | 124.9% | +3.3% |
| | `swiftvr-distill` | 21.9 秒 | 49 秒 | 13.5 GB | 109.9% | +1.0% |
| | `swiftvr-inline` | 39.8 秒 | 68 秒 | 14.7 GB | 111.9% | +1.3% |
| | `relayvsr` | 39.2 秒 | 67 秒 | 14.1 GB | 120.8% | +3.7% |
| | `relayvsr`、`--relayvsr-window-size 32` | 35.5 秒 | 63 秒 | 14.1 GB | 117.8% | +3.2% |
| 1080p、768 px | なし | 23.5 秒 | 81〜88 秒 | 15.3 GB | 100% | 0% |
| | `swiftvr-distill` | 48.0 秒 | 106 秒 | 15.7 GB | 105.6% | +0.4% |

- 全実行でフレーム数は入力と一致しました。`swiftvr-inline` は 2 回ずつ、`relayvsr` は 720x480 で 2 回実行し、指標は 2 回とも同じ値でした。
- 二次復元なしの VRAM 最大は denoise 段の値です（LTX は空きをブロックの常駐に使います）。`swiftvr-inline` と `relayvsr` の最大は compose 段で、worker 単体は SwiftVR が約 9.0 GB、RelayVSR が約 10.2 GB でした（K/V キャッシュは全 window で GPU 上）。
- 壁時計には worker の起動を含みます（SwiftVR 約 25 秒、RelayVSR 約 10 秒）。
- **ユーザー目視**（2026-11-27、上の 2 素材の 512 px の出力）: RelayVSR が最も好ましく、window の継ぎ目に違和感はなく、揺れやちらつきも気になりませんでした。数値では RelayVSR と RTX Super Res が texture を多く足し、SwiftVR 系は揺れの増加が小さい側です。
- **Windows**（RTX 5060 Ti 16 GB、2026-11-28、同じ重みと素材）: 全実行が完走し、フレーム数は入力と一致しました。VRAM 不足、SwiftVR の再試行、RelayVSR の K/V キャッシュのホスト退避はどれも起きていません。VRAM はカード全体の最大で、ほかのアプリの 1.7〜3.0 GB を含みます。`swiftvr-inline` は 16 GB カードの上限まで約 0.5 GB でした。texture と揺れは Linux と同じ順位で、値の差は 1.2 ポイント以内でした。ユーザー目視でも Linux の出力と同等でした。

| 素材、canvas | 二次復元 | compose | 壁時計 | VRAM 最大 | texture | 揺れ |
| --- | --- | --- | --- | --- | --- | --- |
| 720x480、512 px | なし | 29.6 秒 | 111 秒 | 12.7 GB | 100% | 0% |
| | `rtx-super-res`（deblur `low`） | 30.3 秒 | 102 秒 | 12.9 GB | 124.3% | +4.2% |
| | `swiftvr-distill` | 48.1 秒 | 171 秒（speed test を含む） | 13.0 GB | 113.6% | +3.9% |
| | `swiftvr-inline` | 95.6 秒 | 176 秒 | 14.5〜15.0 GB | 114.3% | +3.5% |
| | `relayvsr` | 104.0 秒 | 180 秒 | 13.3〜13.6 GB | 128.9% | +6.1% |
| 1080p、512 px | なし | 25.2 秒 | 100 秒 | 13.1 GB | 100% | 0% |
| | `rtx-super-res`（deblur `low`） | 33.5 秒 | 107 秒 | 13.1 GB | 125.2% | +3.4% |
| | `swiftvr-distill` | 51.9 秒 | 123 秒 | 13.1 GB | 110.0% | +1.0% |
| | `swiftvr-inline` | 107.5 秒 | 180 秒 | 15.5 GB | 111.5% | +1.3% |
| | `relayvsr` | 112.4 秒 | 187 秒 | 12.8 GB | 120.5% | +3.5% |
| | `relayvsr`、`--relayvsr-window-size 32` | 86.7 秒 | 159 秒 | 13.0 GB | 117.6% | +3.2% |
| 1080p、768 px | なし | 54.8 秒 | 202 秒 | 14.4 GB | 100% | 0% |
| | `swiftvr-distill` | 114.0 秒 | 261 秒 | 14.7 GB | 105.6% | +0.5% |

- 未検証: diffusion VAE のモデル（自前学習モデル）、長尺、フォルダ入力。
- テスト: `tests/test_ltx_window_restorer_modi.py`、`tests/test_relayvsr_window_restorer_modi.py`。

### 3.5 RTX Super Res の追加オプション

`rtx-super-res` 二次復元のオプトインの調整 2 点（`nvidia-vfx` 0.2.0.0 以降）。既定値（strength 1.0、標準モデル）は upstream の挙動です。

- **`--rtx-strength <0.0〜1.0>`**: SDK の `strength` を RTX の全パス（拡大、ノイズ除去、ブレ除去）に適用。低いほど未処理の画に近づきます。
- **`--rtx-highbitrate`**: 選んだ `--rtx-quality` の水準で `LOW..ULTRA` の代わりに `HIGHBITRATE_{LOW..ULTRA}` の拡大モデル族を使います。圧縮アーティファクト抑制を省くモデルで、BasicVSR++ の出力には圧縮ノイズがないため、ディテールが残るという仮説です。ノイズ除去とブレ除去には影響しません。
- 配線: `SessionConfig.rtx_strength` / `rtx_highbitrate`、upstream の `SuperResChain`（`jasna/upscale/nvvfx_effects.py`）への引数、GUI の RTX Super Res パネルのスライダーとスイッチ、`tests/test_rtx_superres_restorer_modi.py`。既定値では動画全体の `--upscale rtx-super-res` を upstream のままにします。
- **状態**: 1080p テストクリップで両方とも出力が測定可能に変わり（既定との PSNR: `--rtx-highbitrate` 47.8 dB、`--rtx-strength 0.5` 48.7 dB）、目視（2026-10-03）でアーティファクトなし。「よりよく見えるか」は素材依存のため、両方ともオプトインのままです。

### 3.6 kukkiri の LTX 重み（[ltx_kukkiri.md](ltx_kukkiri.md)）

[kukkiri](https://github.com/treehog2/kukkiri) は、モザイク復元用に fine-tune した LTX-2.5 の重み `kiyo-ltx-v1`、`kiyo-ltx-v1.1`、`kiyo-ltx-v1.2` を平文の safetensors で公開しています。テンソルの構成は jasna の LTX モデルファイルと同じなので、変換すれば `--restoration-model-name ltx` で動きます。重みは jasna に含めません（LTX-2.x Community License の派生物）。

- **変換** `scripts/ltx_lora_training/convert_kukkiri_ltx.py`: テンソルの改名、素の INT8 から ConvRot W8A8 への再量子化（[3.7](#37-自前-ltx-モデルの学習scriptsltx_lora_training) の変換器と同じ `quantize_convrot`）、プロンプト埋め込みの同梱、サンプラー設定（2 step、STG なし）と `position_fps` のメタデータ。出力は 2-step スロットのファイル名のモデルフォルダー。
- **`kiyo-ltx-v1.1`**（`--kiyo v1.1`）: v1.1 は復元 LoRA だけで配布され、kukkiri は読み込み時に、無改変の LTX-2.5 distilled の INT8 transformer（今後の版と共有する土台）へ `W + B·A` で結合します。変換器は同じ式で、逆量子化した共有の transformer に LoRA の 480 モジュールを足してから量子化します。VAE、プロンプト、サンプラーの設定は v1 と同じなので、ランタイムの変更はありません。`--lora-strength` は LoRA を足す強さです（既定 1.0、kukkiri の `--ltx-strength` に当たる）。v1 は結合済みなので、1 との差の分だけを v1 の LoRA から足します。この式で共有の transformer に v1 の LoRA を足すと、公開されている v1 の transformer と INT8 の丸めの範囲で一致しました（相対差は最大 0.043、平均 0.017。LoRA が足す量は平均 0.09）。
- **`kiyo-ltx-v1.2`**（`--kiyo v1.2`、2026-12-17）: v1.1 と同じ形の別の LoRA で、共有の transformer、VAE、プロンプト、サンプラーの設定も v1.1 と同じです。変換スクリプトの版の表に 1 行足しただけで、ランタイムの変更はありません。
- **`0.12.4+modi` で変換したフォルダーはファイル名の変更が要ります。** upstream は v0.13.0 で 2-step と 4-step の transformer のファイル名を `alpha1` から `alpha2` に変えました。変換済みフォルダーの `ltx-restore-alpha1-distill2-*.safetensors` を `alpha2` に改名するか、変換し直してください（[ltx_kukkiri.md](ltx_kukkiri.md)）。改名しないとモデルが見つからず、CLI は改名か `--restoration-model-name ltx-v1` を案内するエラーで止まります（`cli_modi.ltx_previous_names_hint`。upstream のままだと、公式リリースが要るというダウンロードの案内に進みます）。upstream は v0.13.1 で `--ltx-previous-models` をやめ、旧名のファイルを読むモデル名 `ltx-v1`（2-step）と `ltx-4step-v1`（4-step）にしました。GUI では、Expert 表示のモデルの一覧にある「v1」付きのモデルが旧名で探します。
- **ランタイム**: `position_fps`（モデルファイルのメタデータ。無ければ upstream の 24。`jasna/ltx/sampler.py`、`transformer.py`）と、LTX-2.5 の conv VAE（`CausalVideoAutoencoder`）の decoder（`jasna/models/ltx_vae/conv_video_decoder.py`、`loader.py` の分岐。ltx-core からの移植。bf16 では encoder と同じく形を固定してコンパイル）。upstream のモデルファイルを読むときの動作は変えません。出力の設定タグは、変換したファイル（メタデータ `converted_from` を持つ）のとき `weights_release` の代わりに `weights_source` で出所を書きます（ファイル名は upstream のものと同じため）。
- **制限**: frozen build では使えない（平文のモデルを読むのは開発インストールだけ）。`--ltx-fast` には `--quant nvfp4` で変換した NVFP4 のファイルが要る（較正なしの最近接丸め、画質は Windows で確認）。conv decoder にタイル分割は無い。window の decode と encode は、GPU の空きに収まる見積もりなら 1 回で行い、収まらなければ時間方向に 16 フレームずつ分けて行う（decode は 1280x736 で 8.6 GiB が 3.0 GiB、[ltx_kukkiri.md](ltx_kukkiri.md) の「既知の制限」）。
- **状態**: v0.12.4 ベース（2026-11-27）で、Linux（RTX 5080）と Windows（RTX 5060 Ti）の両方で変換と、512 px と 768 px（`--ltx-large-canvas`）の canvas での実行が完走し、ユーザー目視で合格（Linux は 1080p の 30 秒素材で LTX 部分 40 秒 / 102 秒、VRAM 最大 13.3 GB。Windows は GUI からの 6242 フレームも完走）。kukkiri の transformer の出力は diffusion VAE でも decode でき、conv decoder との PSNR は 45 dB。Linux（2026-12-03）で conv decoder のコンパイルにより、1080p の 6242 フレーム（56 window、`--ltx-fast`）で compose 段が 66.4 秒から 53.4 秒に縮み、前後の出力の差は Y の PSNR 53.7 dB でユーザー目視合格。v0.13.0 ベース（Linux、2026-12-06、RTX 5080）では、`alpha2` の名前にした変換済みフォルダーで、480p（890 フレーム）が 35 秒、1080p（899 フレーム）が 38 秒、`--ltx-large-canvas` が 93 秒、`--ltx-fast` が 44 秒（カード全体のピークは 10.2 GB、ほかは 13.2〜14.1 GB）で完走し、`alpha1` の名前のままのフォルダーは `--ltx-previous-models` で完走、付けなければ案内のエラーで止まることを確認した（出力の目視は未実施）。`kiyo-ltx-v1.1` は v0.13.1 ベース（Linux、2026-12-14、RTX 5080）で、変換（INT8 の誤差 0.0143、NVFP4 は 0.0999）と、480p と 1080p の 30 秒素材の 7 構成（512 px、768 px、`rtx-super-res`、`relayvsr`、`--ltx-fast`、`--ltx-auto-split 0`）が完走した。denoise と decode の時間、VRAM の最大は v1 と同じで、v1 の出力との差は輝度の PSNR で 42.7〜45.7 dB（v1 どうしの 2 回の実行は 46〜50 dB）。`--lora-strength 0.8` で変換したモデルも完走した（強さ 1 の出力と 46.1 dB）。v1.1 の出力は利用者が v1 の出力と目視で比べ、この 2 本の素材では大きな違いは無かった。Windows（2026-12-14、RTX 5060 Ti）でも、変換（INT8 の誤差 0.0144、NVFP4 は 0.1023）と 6 構成（480p で 512 px、`relayvsr`、`--ltx-fast`、1080p で 512 px、768 px、`rtx-super-res`）が完走し、出力は利用者の目視で v1 と同等だった。`kiyo-ltx-v1.2`（Linux、2026-12-17、RTX 5080）は、変換（INT8 の誤差 0.0143、NVFP4 は 0.0998）と v1.1 と同じ 7 構成が完走し、時間は v1.1 と同じ、出力の差は輝度の PSNR で 42.5〜45.8 dB。9 本の素材での v1.1 との数値比較は [ltx_kukkiri.md](ltx_kukkiri.md#状態) にある。利用者のブラインドの目視では 7 本が同等、2 本で違いが見えた（優劣は付けていない）。Windows（2026-12-17、RTX 5060 Ti）でも、変換（INT8 の誤差 0.0144、NVFP4 は 0.1021）と v1.1 と同じ 6 構成が完走し、時間は v1.1 と同じ、出力の差は輝度の PSNR で 42.4〜45.7 dB、出力は利用者の目視で問題なく Linux と同等だった（v1.1 との優劣は比べていない）。 テスト: `tests/test_ltx_position_fps_modi.py`、`test_ltx_conv_vae_modi.py`、`test_convert_kukkiri_ltx_modi.py`、`test_settings_tag_modi.py`。

### 3.7 自前 LTX モデルの学習（`scripts/ltx_lora_training/`）

jasna の LTX 経路はモデルフォルダの平文 safetensors を読み込みます（`--restoration-model-path`、またはファイル名どおりに `model_weights/ltx-restore/` へ置く）。この道具はそのモデルを作ります。ltx-core の LTX-2.3 bundle 形式（使ったチェックポイントは Sulphur-2-base）から jasna の transformer ファイルへの変換器（テンソルの改名と除去、Gemma 3 とチェックポイント自身の projection・connector で固定キャプションを `prompt_context` として埋め込み、ゼロの `keyframes_abs_pos_embedding`、LoRA 融合、ConvRot W8A8 または bf16）、公開の LTX-2.5 DiffVAE を組み合わせるバンドル作成、jasna 自身の camera 幾何で切ったモザイク/原画の 121 フレーム window ペアで IC-LoRA を学習する Musubi Tuner（LTX-2 fork）向けの補助（ペアの dump は作者の lada-ex fork 側）、そして window 単位の推論確認です。手順書: [ltx_lora_training.md](ltx_lora_training.md)。

- **コード**: `scripts/ltx_lora_training/` のみで、ランタイムは変更なし。素のチェックポイントも変換して動きますが参照を写すだけで、復元能力を足すのは IC-LoRA です。
- **状態**（Linux、RTX 5080、2026-10-30）: 公開した変換器は作者の既存モデルをビット一致で再現。rank 32 の IC-LoRA は 11〜12 s/step、VRAM 12.6 GB、RAM 32 GB で学習。INT8 と bf16 のモデルがどちらも jasna で動く（bf16 は torch.compile 経路で大半のブロックをホスト RAM からストリーミングし、window あたり約 2 倍遅い）。モデルはモザイクを復元するがリリース版より柔らかく、作者の目視では kukkiri の重み（[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）のほうがよく復元します。学習済みの重みは公開しない。Windows と ARM64 は未検証。`v0.13.0` ベースでは未実行です。

### 3.8 LTX のフレーム全体の復元（`--ltx-full-frame`）

通常の LTX の処理は、検出器が見つけたモザイクだけを復元します。`--ltx-full-frame`（CLI のみ、既定オフ、2026-12-20）は検出を行わず、場面ごとにフレーム全体を元の解像度のまま LTX に渡し、すべての画素を LTX の出力で置き換えます。検出器が拾わない加工（ぼかしなど）が画面に掛かった動画のためのオプションで、考え方は kukkiri の `--full-frame` と同じです。使い方、時間と VRAM の実測は [ltx_kukkiri.md の 6 節](ltx_kukkiri.md#6-フレーム全体を復元する--ltx-full-frame)にあります。

- **処理**: scan は検出器を呼ばず、場面の切り替わりだけを探して、場面ごとに 1 本のトラックを作ります。フレームは縮小せず、下と右を補って長方形の canvas に載せます（1280x720 は 1280x736、960x720 は 1024x736、640x480 は 768x480）。canvas は 32 の倍数で、1 フレームのトークン数が 8 の倍数になり（native block の INT8 カーネルの制約）、高さが正方形の canvas（256、512、768）に重ならない最小のものです。encode、denoise、decode、compose は通常の経路をそのまま通ります。compose にはフレーム全体の輪郭を渡すので、マスクは全面 1、色合わせの補正は 0 になり、全画素が置き換わります。
- **コード**: `jasna/ltx/full_frame.py`（canvas の規則、場面ごとの計画、速度の記録の鍵、`--segments` の decode 予算、検査と警告）、`cli_modi` の引数と検査。window の encode と decode の分割は `jasna/models/ltx_vae/window_encode_modi.py` と `conv_video_decoder.py` にあり、全画面に限らず LTX の処理全体で働きます。upstream のファイルへの変更は、そこを呼ぶ数行です（`ltx/restore.py` の `scan_span`、`ltx/encode_pass.py` の window のバッファの幅、`ltx/camera.py` の `CropFrame.canvas_hw`、`ltx_job.py`、`pipeline.py`、`session_config.py`、`job_resume.py`、`settings_tag.py`。分割のための変更は `ltx/inference.py`、`models/ltx_vae/loader.py`、`models/ltx_vae/video_encoder.py` の塊の間の引き継ぎ、denoise の予約のための変更は `ltx/sampler.py` の引数 `activation_reserve`）。LTX だけのジョブでは検出器を読み込みません。速度の記録は canvas の大きさごとの別の項目に保存し、再開の指紋と出力の設定タグにはオプションの印が入ります。
- **720p を超える動画**（2026-12-30）: 1280x736 の canvas までは、16 GB の GPU で window を 1 回で encode、decode できます。それより大きい動画は警告を出して続けます。window が 1 回で VRAM に収まらないときは、encode と decode を 16 フレームずつに分けます。denoise では、枠が 1280x736 を超えるときだけ、作業分として空けておく VRAM を固定の 3 GiB から枠の大きさに合わせた量（1920x1088 で 5.1 GiB）に増やし、その分 VRAM に常駐させる transformer block を減らします。変更の前は、1920x1080 は encode でメモリ不足になって止まりました。
- **制限**: 確認したのは 16 GB の GPU で 1920x1080 までです。`--secondary-restoration`、`--ltx-large-canvas`、`--segments auto`、`--upscale-order before`、VR の動画とは併用できません。`--ltx-auto-split` は指定が無ければ 0 になります。すべての画素が生成した画素に置き換わり、加工の無い部分も描き直されます。GUI にはありません。
- **状態**（Linux、RTX 5080、2026-12-20、`kiyo-ltx-v1.2`）: 480p と 720p の 6 本（359 から 2869 フレーム）が完走し、フレーム数は期待どおりでした。1280x720 では denoise が 4.33 秒 / window-step（512 px の canvas は 0.82 秒）、カード全体の VRAM の最大は 13.8 から 15.5 GB です。`--segments` の範囲指定（1 範囲と 2 範囲）も完走しました。利用者は、製品コードにする前の試作の出力 9 本を、kukkiri 本体（Windows、`kiyo-ltx-v1.1`、`--full-frame`）の出力と目視で比べ、同等の水準でした。製品コードは試作と同じ計画を作り、続けて実行した 1 組では出力の全フレームがビット単位で一致しました。オプションを付けない実行は、LTX を使わない 3 構成の出力が変更の前とビット単位で一致し、LTX の 5 構成の差は輝度の PSNR で平均 46.8 から 51.6 dB でした（同じ版を 2 回実行したときの差は 46 から 50 dB）。
- **状態**（Linux、RTX 5080、2026-12-30、分割の変更の後）: 1280x720 の 17 分の動画（30,509 フレーム）が 3,904 秒で完走しました。window は 1 回で encode、decode され、時間は変更の前と 1% 以内で一致しました。1920x1080 の 20 秒（602 フレーム）は 250 秒で完走し、全 window が 16 フレームずつの encode と decode になり、48 ブロック中 32 ブロックが常駐しました（denoise は 14.68 秒 / window-step）。1920x1080 の 17 分の動画（31,446 フレーム）は 13,066 秒で完走し、1 フレームあたりの時間は 1280x720 の約 3.2 倍でした。プロセスの VRAM の最大は 14.2 GiB です。分割した encode と decode の出力（1920x1080 の 20 秒と 17 分の 2 本）は、利用者の目視で問題がありませんでした（2026-12-31）。
- **状態**（Windows、RTX 5080、ドライバ 621.47、2026-12-31、`kiyo-ltx-v1.2`）: 1280x720 の 2 本（360 と 663 フレーム）が 59 秒と 98 秒で完走し、window は 1 回で encode、decode されました（denoise は 4.19 から 4.28 秒 / window-step）。1920x1080 の 20 秒（602 フレーム）は 267 から 271 秒で完走し、全 window が 16 フレームずつの encode と decode になり、48 ブロック中 35 ブロックが常駐しました（denoise は 16.1 秒 / window-step）。window あたりの時間は、1920x1080 の denoise を除いて、Linux の値との差が 4% 以内でした。1920x1080 の denoise は Linux（14.7 秒）より約 1 割長く、原因は確かめていません。共有 GPU メモリへの退避で起きるような大きな速度の低下は、どの実行にも見えませんでした。512 px と 768 px の canvas の通常のジョブは、分割の変更の前のコードと時間が 2% 以内で一致しました。`--segments` の範囲指定と `--ltx-fast` も完走しました。追加、変更した 3 つのテストファイルは 288 件が通りました。出力は利用者の目視で問題なく、Linux と同等でした。RTX 5060 Ti では実行していません。
- テスト: `tests/test_ltx_full_frame_modi.py`、`tests/test_ltx_conv_vae_modi.py`、`tests/test_ltx_window_encode_modi.py`。

---

## 4. 動画全体の処理

### 4.1 フレーム生成

upstream は 0.12.2 で NVIDIA RTX Video Frame Generation による 2x のフレーム生成を入れました（`--frame-generation 2x`、Output タブ、LTX ジョブも対象）。このフォークはその配管の上に、4x、RIFE バックエンド、RTX の品質モードを足しています: `--frame-generation {none,2x,4x}`、`--frame-generation-backend {rtx,rife}`、`--frame-generation-rtx-mode`、`--frame-generation-model-path`。ファイル出力のみ。

- **配管（upstream のもの）**: `Pipeline._frame_writer` がパイプラインの `FrameWriter` を包みます。writer は PTS を倍率倍にし、エンコーダは元の time base を倍率で割る（`frame_generation` は倍率。upstream の `True` は 2x のまま）ので、生成フレームの PTS はどの time base でも整数に収まります。最後のフレームは繰り返して `N` フレームを `N * M` にし、尺を保ちます。ビットレート上限は倍率に応じて上がります。v0.13.0 からは、フレームを表示順に並べ直す upstream の `EncodeOrder` を通してから隣り合う 2 枚を補間します。`jasna/frame_generation.py` に writer（`FrameGenerationWriter`。`interpolate()` を持つ生成器か upstream の中点 callable）と、modi の RTX 生成器を upstream の効果と同じく既定 stream で走らせる `RtxFrameGeneration` があります。
- **バックエンド**（`--frame-generation-backend`、`jasna/framegen/`）:
  - `rtx`（既定。upstream と同じ）: nvvfx `VideoFrameGeneration` による NVIDIA RTX Video Frame Generation。重み不要。compute capability 8.9 以上（Ada / RTX 40 以降。SDK は Turing/Ampere で動かない）限定で、満たさなければ `rife` を案内します。Linux はドライバ 570.190+ / 580.82+ / 590.44+。`--frame-generation-rtx-mode {low,medium,high}`（既定 `medium`。`high` は約 6 倍遅く利得はわずか）は modi が upstream の効果に足したものです。RTX 5080 の実測（v0.11 ベース）: 生成 1 フレームあたり 1080p で 1.53 ms（RIFE fp16 は 10.1 ms。2160p は 2.51 対 48.3 ms）、補間 PSNR は RIFE 比 +0.7 dB（1080p）/ +1.6 dB（2160p）。RIFE との目視比較は合格。
  - `rife`: blend-encode スレッド上で全解像度の RIFE を PyTorch 実行、既定 fp16（`--fp16` に追従。float32 グリッドを焼き込んだ外部 TorchScript は検出して fp32 へ）。TorchScript チェックポイント（推奨）か、同梱 RIFE 4.6 `IFNet`（`jasna/models/rife/`）への state_dict を読みます。重みは `--frame-generation-model-path` か `model_weights/rife.pth`。**同梱しません**（Practical-RIFE の重みは非商用条項）。`scripts/make_rife_torchscript.py` が Practical-RIFE の checkout を変換します（4.25 で確認）。対応 GPU すべてで動くので、Turing / Ampere はこちらを使います。
- **復元済みの動画に後から掛ける**: upstream の `--restoration-model-name none` を使います（`jasna --input restored.mkv --output out.mkv --restoration-model-name none --frame-generation 2x`）。`0.12.4+modi` までの独立コマンド `jasna-postprocess` は外しました（[付録 C](#付録-c-0124modi-からの統廃合)）。
- **GUI**: **Output** タブの upstream の**フレーム生成**行に 4x を足しました。バックエンド行（Advanced 表示）、RTX モードと RIFE 重みの行（Expert 表示）は modi のものです。RTX 40 以降でない GPU では RIFE だけを提示し、フレーム生成自体は使えます（upstream は機能ごと灰色にします）。
- **制約**: `--stream` と `--segments` は不可（upstream の規則）。`swiftvr-inline`、LTX ジョブの `relayvsr`、`--upscale swiftvr` / `relayvsr` とは併用不可（フレーム生成は `--restoration-model-name none` の別パスで）。`swiftvr-distill` とは併用できます。
- **状態**: upstream の `test_frame_generation.py` の隣に `tests/test_frame_generation_modi.py`、`test_rife_frame_generator.py`、`test_rtx_frame_generator.py`。v0.13.0 ベース（Linux、2026-12-06）: 1080p 300 フレームの素材で RTX 2x が 600、4x が 1200、RIFE 2x が 600 フレーム（`--video-encoder cpu` でも 600）、`--restoration-model-name none` の RTX と RIFE がそれぞれ 600、LTX（trial、kukkiri）との併用も期待どおりの枚数でした。 詳細は [frame_generation.md](frame_generation.md)。

### 4.2 SwiftVR / RelayVSR の全画面アップスケール（`--upscale swiftvr` / `relayvsr`）

upstream の `--upscale`（`span`、`realplksr`、`rtx-super-res`、`dlss5`）に、フレーム全体を SwiftVR または RelayVSR で拡大する 2 つを足しています。どちらも自分の venv で動く worker を出力段に入れます。使い方、仕組み、実測は [worker_upscale.md](worker_upscale.md) にあります。

- **SwiftVR**（`--upscale swiftvr`）: フレームをタイルに、動画を 89 フレームの窓（16 フレーム重ね）に分け、1 つの窓の 1 つのタイルを 1 回の呼び出しにします。`--upscale-swiftvr-tile`（既定 1.25 メガピクセル）、`--upscale-swiftvr-window`（既定 89）。
- **RelayVSR**（`--upscale relayvsr`）: フレームを順に 1 枚ずつ流し、K/V キャッシュを動画の終わりまで保ちます。fork [sh202603/RelayVSR](https://github.com/sh202603/RelayVSR)（ブランチ `windows-support`）の checkout と重みが要ります（`--relayvsr-*`）。
- **RelayVSR の重みの先読み**（`--relayvsr-wan-offload auto|on|off`、既定 `auto`、2026-12-07）: Wan の重みをホストメモリに固定して置き、計算の 1 ブロック先を GPU へ送ります。出力は画素単位で同じで、時間も変わらず（差は 2% 以内）、worker の VRAM が `fp8` で 3.7 GiB 減ります（ホストメモリを 4.1 GiB 固定）。`auto` は 20 GB 未満の GPU で、checkout が対応し（`d21ecae` 以降）、ホストメモリが空いているときに有効にします。16 GB の Linux で OOM になっていた「1080p 入力の LTX + 2160p」が完走するようになりました。LTX window の `--secondary-restoration relayvsr` にも効きます。
- **RelayVSR の INT8 での高速化**（`--relayvsr-fast auto|on|off`、既定 `auto`、2026-12-26）: worker を RelayVSR 自身の `--fast` の設定（Wan と Flash の INT8 の重みと attention、近くのトークンが共有する attention の窓、window が共有するフレームのデコードを 1 回にする）で動かします。fork の `a2e5896` 以降が要ります。`auto` は checkout が対応していれば使い、対応していなければ `--relayvsr-wan-weights` の重みで動きます。worker がモデルを読み込めなかったときも同じ重みで読み直します（`on` ではどちらもエラー）。640×480 の 388 秒を LTX と同じジョブで拡大した実測では、拡大を含む段の時間が 2 倍で 0.44〜0.55 倍、4 倍で 0.37〜0.41 倍になりました（RTX 5080、Linux）。Windows（RTX 5060 Ti、2026-12-26）でも既定の `auto` で INT8 の設定が動き、`--relayvsr-fast off` に対して 2 倍で 0.55〜0.65 倍、4 倍で 0.37 倍でした。出力はわずかに変わります。既定の `auto` では checkout を更新した時点で切り替わるので、前と同じ出力がほしいときは `--relayvsr-fast off` を付けます。`--upscale-order before` の保存済みデータは、この設定が効くかどうかにも従います。LTX window の `--secondary-restoration relayvsr` にも効きます（compose が 0.69 倍）。
- **RelayVSR の K/V キャッシュの置き場所**: `--relayvsr-kv-cache auto` は、jasna が動画の開始後に使う VRAM の見込み（出力の画素数と LTX のデコードから決める）を worker に渡し、その分を残して収まるときだけ GPU に置きます。「LTX 一次かつ 20 GB 未満ならホストメモリ」の固定の規則はこれに置き換えました。Windows では、worker はカード全体の空き（NVML）で判定し、jasna の見込みが 0 のときも判定します（2026-12-14）。WDDM の `cudaMemGetInfo` はほかのプロセスの使用分を数えないので、それまでは jasna 本体の使用分が見えず、判定が Linux より甘くなっていました。
- **高さ**: upstream が v0.13.0 で `--upscale-height` を 480〜4320 の偶数に広げたので、`0.12.4+modi` が独自に足していた 720 はその範囲に含まれます。
- **制約**: `--secondary-restoration`（`none` 以外）と `--frame-generation` は拒否します（worker が復元と同じ GPU に同居するため）。`--segments` と `--stream` は upstream の `--upscale` の規則で不可。GUI には出ません。LTX 一次では worker と window の decode が交互に走り（`share_gpu_turn`）、収まらない見込みの組み合わせ（RelayVSR の重みを GPU に置いたまま 2560×1920 以上を生成する）は開始時に警告します。
- **復元済みの動画に後から掛ける**: `--restoration-model-name none` を使います。worker が復元と VRAM を分け合わないので、同居では 16 GB に収まらない組み合わせも通ります。
- **LTX の復元の前に拡大する**（`--upscale-order after|before`、既定 `after`、2026-12-19）: LTX モデルと `--upscale relayvsr` の組み合わせで、`before` は元動画を先に RelayVSR で拡大して保存済みデータの中に置き、LTX の scan は元動画のフレームで検出し、encode と compose は拡大済みのフレームを読みます。復元された部分は RelayVSR を通りません。検出を元動画で行うのは、RelayVSR がモザイクのブロックを描き変え、拡大後のフレームでは検出が途切れるためです（4 本中 2 本でトラックが 8 → 22 本、16 → 57 本に分かれました。bicubic で同じ大きさにした動画では 9 本と 17 本です）。拡大が終わると worker を止めてから LTX を開くので、worker と LTX は同居しません。中断したジョブは拡大済みの動画を使い回して再開します。既定の `after` の動作と出力は変わりません。
- **コード**: `session_factory.worker_upscale_writer` / `worker_upscale_ltx_warning` / `relayvsr_wan_offload` / `relayvsr_fast` / `relayvsr_reserve_bytes`、`cli_modi` の引数と検査、`jasna/upscale/{clip_writer,swiftvr,stream_writer,relayvsr,first}.py`、`pipeline._upscale_first`、`LtxSpan.scan_frames`、`jasna/restorer/{swiftvr_frame_worker,relayvsr_frame_worker,relayvsr_common}.py`。
- **状態**: v0.12.4 ベースで Linux（RTX 5080）と Windows（RTX 5060 Ti、2026-11-28）で BasicVSR++ 一次と LTX 一次の完走を確認し、Windows の出力は利用者の目視で Linux と同等でした。v0.13.0 ベース（Linux、2026-12-06、RTX 5080）: 480p 890 フレームを 1080p へ、BasicVSR++ と同じ実行で `swiftvr` も `relayvsr` も 44 秒（カード全体のピーク 12.1 GB と 12.9 GB）。`--restoration-model-name none` で 1080p 300 フレームを 1440p へ、`swiftvr` が 93 秒、`relayvsr` が 63 秒。kukkiri の LTX + `relayvsr`（480p を 720p へ）は 67 秒、13.4 GB。`--frame-generation` との併用は起動時に拒否されます。出力の目視は未実施です。Windows（2026-12-06、RTX 5080）でも同じ 5 構成が完走しました: 480p から 1080p は `swiftvr` が 77 秒、`relayvsr` が 80 秒（カード全体のピーク 13.6 GB と 13.7 GB）、`none` での 1440p は 106 秒と 92 秒、kukkiri の LTX + `relayvsr` は 88 秒。frozen build は未検証。RelayVSR の重みの先読みと K/V キャッシュの判定（2026-12-07）は Linux（RTX 5080）で 6 構成を先読みの有無で比べ、worker 単体でフレームのハッシュの一致を確認し、新しく通るようになった 2 つの出力は利用者の目視で問題ありませんでした。Windows（2026-12-07、同じ RTX 5080）でも 8 構成を先読みの有無で比べ、時間は変わらず VRAM の最大値が減り（BasicVSR++ の 1080p で 13.3 GiB から 8.1 GiB）、worker 単体のハッシュも一致し、出力は利用者の目視で問題ありませんでした。Linux で OOM になった「1080p 入力の LTX + 2160p」は、Windows では先読みなしでも完走しました。

---

## 5. GUI

このフォークが設定パネルに足している項目です。それぞれにツールチップがあり、対応する CLI オプションがあります。

- **Output** タブ: upstream の**フレーム生成**行に 4x を追加。バックエンド（Advanced 表示）、RTX モードと RIFE 重み（Expert 表示）の行。
- **二次復元**: RTX Super Res の**強さ**スライダーと**高ビットレートモデル**スイッチ。LTX ジョブでは deblur の `none` を `low` に写します（[3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res)）。
- GUI に出ないもの: SwiftVR、SwiftVR distill、RelayVSR（二次復元と `--upscale`）。
- **保存済みのプリセット**: `0.12.4+modi` 以前のビルドが保存したプリセットは読み込めます。外した項目（FP8、ビデオバックエンドなど）のキーは読み込み時に捨てます。

---

## 6. このブランチで保持しているバグ修正

`modi` で修正し、upstream には無いバグ。upstream が後から自前で直したものは[付録 A](#付録-a-upstream-に吸収されたまたは-drop-した変更)にあります。

- **一次復元のバッファ保持レース**（`jasna/restorer/restoration_pipeline.py`）: TRT runner の永続出力バッファの view を保持したまま別スレッドで後から uint8 へコピーアウトしており、その前に次クリップの推論が同バッファを上書きすると、復元領域が別クリップのデータになっていました。`primary_raw = self.restorer.raw_process(...).clone()` で、バッファが再利用される前に一次 stream 上でコピーアウトします。Linux の「チャンク移動」（issue #2 / upstream #158）のもう一方の原因（デコーダ側）は upstream v0.6.2 の stream 同期が直しており、この復元側の箇所はそれとは独立です。
- **Windows で LTX の読み込み中に RAM が約 12 GiB 跳ね上がる**（`jasna/ltx/model_files.py`、`plain_io_reader.py`、2026-12-17）: 平文の重みファイルを `safe_open` でメモリマップすると、Windows では、開いている間ファイルの大きさ（INT8 の transformer で約 12.5 GiB）のコミットが増え、読んだページも閉じるまで常駐メモリに残ります。Windows では、マップせずに各テンソルを read / seek でコピー先へ直接読むようにしました（[9](#9-windows-on-arm) の Windows on ARM 用の経路を Windows 全体に広げたもの）。途中で切れたファイルは、`safe_open` と同じく開いた時点で拒否します。Linux はメモリマップのままです。実測（RTX 5060 Ti、RAM 64 GB、`kiyo-ltx-v1.1`、480p 890 フレーム、キャッシュに載った状態で 4 回と 3 回）: RAM のピークの増加分は 15.9〜17.2 GiB から 5.0 GiB に、コミットのピークの増加分は 30〜31 GiB から 18 GiB に減り、transformer の読み込みは 3.6〜4.0 秒から 3.2〜3.3 秒、全体の時間は約 83 秒から約 82 秒でした。RAM に置けるブロックの数はコミットの残りから決めるので、RAM やページファイルが少ない PC で「LTX needs … more free RAM」のエラーも出にくくなります。読んだ内容は、INT8 と NVFP4 の transformer と VAE の全テンソルで、メモリマップで読んだ場合と一致しました。ファイルがキャッシュに載っていないとき（PC の再起動直後など）の読み込み時間は測っていません。
- **外部 worker が jasna のライブラリディレクトリを継承していた**（`jasna/restorer/worker_env.py`、2026-10-16）: SwiftVR と RelayVSR の worker は自前の torch と cuDNN で動きますが、`LD_LIBRARY_PATH` を継承すると、新しい torch の worker が jasna 側の cuDNN サブライブラリを読んで最初の畳み込みで死ぬことがありました（`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`）。`external_worker_env()` が全 worker の環境を作り、`PYTHONPATH` を落とし、`LD_LIBRARY_PATH` からこのインタプリタの配下にある項目を除きます。
- **Linux/X11 で初回ウィザードが空表示になる**: 初回ウィザードは upstream の `grab_modal()` を 250 ms 遅らせて呼びます（`jasna/gui/wizard.py`）。ウィジェットの描画より先にモーダルグラブを掛けると、一部の X11 ウィンドウマネージャでリサイズ不可の `CTkToplevel` が空のまま残るためです。
- **学習器が保存した BasicVSR++ チェックポイントの読み込み**（`jasna/models/basicvsrpp/inference.py`）: mmengine の学習器が保存したチェックポイント（元の Lada のリリース、自前の fine-tune）は学習ログのオブジェクトを含み、upstream の `weights_only=True` の読み込みでは拒否されます。このフォークは警告を出して `weights_only=False` で読み直します。信頼できるファイルにだけ使ってください。この読み直しは mmengine のクラスを復元するので、mmengine が要ります。upstream は v0.13.1 で mmengine を依存から外したので、必要な人だけが入れます（`uv pip install mmengine==0.10.7`。パッチは不要。ビルドガイド 5.4 節）。入っていなければ、入れ方を示すエラーで止まります。テンソルだけの通常の重みは mmengine なしで読めます。テンソルだけのファイルへの変換は [models.md の付録 A](models.md#付録-a-weights_onlytrue-で読めない復元モデルを変換する)。

---

## 7. ビルド・依存・パッケージング

- **`pyproject.toml` の差分はバージョン文字列だけです**（`0.13.2+modi`）。依存、extra、console script は upstream v0.13.2 と同じです（v0.13.2 が v0.13.1 から変えたのも版数の行だけです）。v0.13.1 で upstream は mmengine を依存から外し、dev extra に ruff を足しました。GPU スタックのピンは v0.13.0 から変わっていません（torch 2.12.1+cu130 / torchvision 0.27.1 / torch-tensorrt 2.12.0 / tensorrt 10.16.1.11 / nvidia-vfx 0.2.0.0 / comfy-kitchen 0.2.38 / `av==18.1.1` / `opencv-python` 5.1 系 / `python_vali==4.8.8`）。`0.12.4+modi` にあった `nvidia-rtx` extra、`jasna-postprocess` の console script、FP8 バックエンド用の `nvidia-cudnn-frontend` / `triton-windows`、optional の `torchcodec` は `0.13.0+modi` で外しました。
- **VALI フォーク wheel**: `python_vali` 4.8.8 は PyPI に無く、jasna の VALI デコーダはフォークにしかない `DecodeSingleSurfaceAsyncDetailed` を使います。そのため両 OS のビルドガイドとも、先に Kruk2 氏の VALI フォーク wheel をビルドし、`--find-links` でインストールに渡します。v0.13.2 でもフォークのピンは `fc39271` のままで、`0.12.4+modi` 以降でビルドした wheel をそのまま使えます。
- **`model_weights/` の自動解決**（`jasna/model_weights_resolver.py`）: 環境変数 `JASNA_MODEL_WEIGHTS_DIR`、パッケージ親フォールバック、ロギング。upstream の `engine_paths.model_weights_dir()` の呼び出し箇所もここを通ります。
- **mmengine と同梱パッチ**: upstream は v0.13.1 で mmengine を依存から外し、`patches/fix_loading_mmengine_weights_on_torch26_and_higher.diff` も削除しました。このフォークも同じで、ビルドガイドからパッチを当てる手順を外しました。mmengine が要るのは、トレーナーが保存した BasicVSR++ の checkpoint を読むときだけです（[6](#6-このブランチで保持しているバグ修正)。ビルドガイド 5.4 節のオプション手順）。`0.13.0+modi` の venv に入っている mmengine は、残っていても動作に影響しません。
- **スクリプト**: `scripts/build_nuitka.py`（フォーク独自の Windows 向け Nuitka バンドル。RIFE 重みは `--bundle-rife` 指定時のみ同梱、worker スクリプトは実ファイルとして複製。[frozen_build.md](frozen_build.md)）、`scripts/make_rife_torchscript.py`、`scripts/ltx_lora_training/`、`scripts/check_setup.py`（ソースからのセットアップ全体の検査。ビルドガイド 7.1 節）、[`scripts/agent_skills/`](../../scripts/agent_skills/README.md)（Windows のビルドガイドを AI エージェントに実行させるスキルの見本。英語版と日本語版。リポジトリからは読み込まれず、使う人が自分のスキル置き場へコピーする。Windows では未実行）。
- **LTX の native block の事前ビルド**（`scripts/build_ltx_native.py`）: `0.13.0+modi` でこのフォークが足したスクリプトを、upstream が v0.13.1 で取り込みました（`207b6a99`。Visual Studio 2026 を避ける処理が加わっています）。このフォークの差分は無くなりました（[付録 A](#付録-a-upstream-に吸収されたまたは-drop-した変更)）。`scripts/check_setup.py` が、block がソース、torch、GPU に合わなくなると警告する点はフォークのままです。v0.13.1 は native block のソースを変えたので、`0.13.0+modi` で事前ビルドした block は作り直します（[building_windows.md の 6.5 節](building_windows.md#65-オプション-ltx-の-native-block-を先にビルドする)）。v0.13.2 がソースに加えたのはライセンスのヘッダーだけですが、検査はファイルの内容で照合するので、`0.13.1+modi` で事前ビルドした block にも警告が出ます。6.5 節をやり直すと消えます。
- **upstream のアプリ内更新との関係**: upstream は v0.13.0 でアプリ内更新（`jasna --update`、GUI の更新案内、`jasna/updater.py`）を入れました。更新ファイルは upstream のリリースの版と完全一致で照合されるので、`+modi` の版には適用されません。このフォークでは `jasna --update` は「fork のビルドなので git で更新する」という案内を出して終了し、CLI の新版通知も出しません（`update_check.is_fork_build`）。更新は git とビルドガイドの手順で行います。
- **ビルドガイド**: [building_linux.md](building_linux.md) と [building_windows.md](building_windows.md)。`0.13.0+modi` で両ガイドを作り直しました。各手順を「実行するコマンド」と「合格の確認」の組にし、冒頭に手順の一覧と所要時間を置き、対話が要る箇所（管理者権限のインストーラ、ライセンスの同意、ダウンロードの認証）を印で区別しています。人が上から順に読んでも、AI エージェントに手順ごとに実行と確認をさせても進められる構成です。`0.13.1+modi` では、5.4 節（mmengine のパッチ）をオプションの手順（トレーナーの checkpoint を読む人だけが mmengine を入れる）に替え、9 節を「`0.13.0+modi` からの更新」に書き換えました。`0.13.2+modi` では 9 節を「`0.13.1+modi` からの更新」に書き換え、`0.13.0+modi` からの更新を 9.6 節、`0.12.4+modi` 以前からの更新を 9.7 節に移しました。各ガイドはベースごとの検証を付録 B に記録しています。
- **upstream に戻したもの**: `_preload_tensorrt_runtime()`（`jasna/upscale/nvvfx_effects.py`）は upstream の実装のままです。`0.12.4+modi` までは TensorRT-RTX フレーバー向けに `tensorrt_libs` が無い環境を許す差分がありました。
- **ライセンスの表記（SPDX ヘッダー）**: upstream は v0.13.2 で、自分のソースファイルの先頭に `SPDX-FileCopyrightText: Kruk2 and contributors` と `SPDX-License-Identifier: AGPL-3.0-only` の 2 行を入れました。このフォークだけにあるソースファイル（82 個。テストとスクリプトを含む）には、同じ形式で著作権者を `sh202603 and contributors` とした 2 行を入れました。upstream のファイルをフォークが変更したものは、upstream のヘッダーのままです。第三者のコードに由来するファイルは元の表記を保ちます（RIFE の 3 ファイルは `hzwer / Practical-RIFE contributors` と `MIT AND AGPL-3.0`）。LTX-2.5 から移植した `jasna/models/ltx_vae/conv_video_decoder.py` には入れていません（upstream も `jasna/models/ltx_vae/` のファイルにはヘッダーを入れていません）。リポジトリのライセンス（AGPL-3.0）は変わりません。ヘッダーの有無を調べるテストや CI は、upstream にもこのフォークにもありません。
- **lint**: upstream が v0.13.1 で入れた ruff の検査（`F` / `E9` / `B`）を、フォークのコードにも通しています（残るのは素の v0.13.2 と同じ 2 件）。
- **Windows on ARM**: 利用者の PR の内容を取り込みました（[9](#9-windows-on-arm)）。x64 では、LTX のモデルファイルの読み方（[6](#6-このブランチで保持しているバグ修正)）を除き、環境変数で選ばない限り動作は変わりません。
- **既知の未対応**: frozen バンドルは `v0.13.2` ベースで未検証です。VALI フォーク wheel は frozen バンドル内で未検証。`--device` で 2 枚目以降の GPU を選んだときの外部 worker（SwiftVR、RelayVSR）は未検証です（v0.13.0 は `--device` を `CUDA_VISIBLE_DEVICES` の絞り込みで実現するようになり、worker はその環境を継承します）。

---

## 8. 機能の組み合わせ

✓ 併用可（起動時に拒否されない）、✗ 起動時に拒否、warn = 警告して実行、none = `--restoration-model-name none` の別パスなら可。

| 機能 | `--stream` | `--segments` | `--frame-generation` | `--upscale`（upstream の 4 モデル） | `--ltx-auto-split` | LTX 一次 | BasicVSR++ 一次 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `swiftvr-inline`（二次復元） | ✗ | ✓ | ✗（none） | ✗（none） | 自動で 0（0 より大きい値の明示は ✗） | ✓（window の描き直し） | ✓ |
| `swiftvr-distill`（二次復元） | 未検証 | 未検証 | ✓ | ✓ | 自動で 0（0 より大きい値の明示は ✗） | ✓（window の描き直し） | ✓ |
| `relayvsr`（二次復元） | ✗ | 未検証 | ✗（none） | ✗（none） | 自動で 0（0 より大きい値の明示は ✗） | ✓（window の描き直し） | ✗ |
| LTX の `rtx-super-res`（window の鮮明化） | ✗ | ✓ | ✓ | ✓ | ✓（LTX の window だけ） | ✓ | upstream の二次復元 |
| `--frame-generation 4x`、`rife` バックエンド | ✗ | ✗ | 該当なし | ✓ | ✓ | ✓ | ✓ |
| `--upscale swiftvr` / `relayvsr` | ✗ | ✗ | ✗（none） | 該当なし | ✓ | ✓（warn あり） | ✓ |
| `--ltx-full-frame`（LTX のフレーム全体の復元） | ✗ | ✓（範囲指定。`auto` は ✗） | 未検証 | 未検証（`--upscale-order before` は ✗） | 自動で 0（0 より大きい値の明示は ✗） | ✓（二次復元と `--ltx-large-canvas` は ✗） | ✗ |

補足: LTX 一次は upstream の規則で `--stream` 不可。`--ltx-auto-split` は v0.13.1 から既定で有効ですが、LTX の window を描き直す 3 種を選ぶと、指定が無ければ自動で無効になります（0 より大きい値の明示はエラー）。`--upscale swiftvr` / `relayvsr` はどの二次復元とも併用できません。`rtx` フレーム生成バックエンドは compute capability 8.9 以上。`swiftvr-inline` と `--ltx-large-canvas` は 20 GB 未満の GPU で拒否。`relayvsr` も、重みの先読み（`--relayvsr-wan-offload`）が効いていなければ拒否。

---

## 9. Windows on ARM

[PR #8](https://github.com/sh202603/jasna/pull/8)（wangshishuifeng1 氏。issue [#7](https://github.com/sh202603/jasna/issues/7)）の内容を、`0.13.1+modi` で取り込みました。NVIDIA の GB10 系 GPU（RTX Spark N1X）を載せた Windows on ARM（arm64）の PC で、ソースから動かすための変更です。

- **このフォークでは実機で確認していません。** 検証機は x64 だけです。Windows on ARM での動作は、PR の作者の報告（RTX Spark N1X で 512 px の LTX の短い素材が完走）によります。壊れた場合は issue #7 で受けます。
- **x64 の動作は、LTX のモデルファイルの読み方を除いて変えていません。** 読み方は 2026-12-17 に Windows 全体で直接読み込みにしました（[6](#6-このブランチで保持しているバグ修正)）。ほかの項目は、下の表の環境変数を設定しない限り働きません。`tests/test_windows_arm64_modi.py` が、それらが既定で無効なことと、Windows on ARM の経路を Linux x64 で強制したときの動作を確かめます。
- **upstream との関係**: upstream は v0.13.1 で Linux の ARM64（DGX Spark）に対応しました。Windows on ARM について、v0.13.2 の upstream の development.md は「ネイティブの Windows ARM64 のビルドは予定していない」「ソースから個々の部品を試せるが、モザイクの検出は使えない」としています（upstream の issue [#1018](https://github.com/Kruk2/jasna/issues/1018)。NVIDIA 向けの検出は 2 種とも TensorRT が要り、TensorRT 11 系の ARM64 の wheel ではエンジンのビルドが失敗した、とあります）。v0.13.1 の同じ文書にあった「検出の対応は別の PR で進めている」という記述は無くなりました。このフォークは、下の表の `JASNA_RFDETR_BACKEND` で検出を TensorRT 以外で動かせるので、Windows on ARM でも検出から出力まで通して実行する経路があります。upstream との差はこの点です。

| 項目 | 働く条件 | 内容 |
| --- | --- | --- |
| `JASNA_RFDETR_BACKEND=onnxruntime` | 環境変数（OS を問わない） | RF-DETR の検出を、TensorRT のエンジンではなく ONNX Runtime（CPU）で実行します。エンジンのコンパイルも飛ばします。`onnxruntime` は依存に入れていないので、使う人が入れます。TensorRT のエンジンを作れない環境のための経路で、検出は TensorRT より遅くなります |
| `JASNA_RFDETR_BACKEND=torch` | 環境変数（OS を問わない） | RF-DETR を素の torch のモデルで実行します（upstream が AMD 向けに持つ runner）。`.pt` の重みが要ります。このフォークでは未検証です |
| `JASNA_LTX_KERNELS=torch` | 環境変数（OS を問わない） | LTX の VAE の融合 kernel（Triton）を使わず、素の torch の参照実装で実行します。Triton の launch 設定が収まらない GPU のための退避路です |
| GB10 向けの Triton launch 設定 | 自動: Windows on ARM で、capability が 12.0 か 12.1、名前に Spark か GB10 を含む GPU | Q/K/V の block の行数を半分にして、この環境の共有メモリの上限（99 KB）に収めます。Linux の GB10（DGX Spark）は upstream の設定のままです |
| safetensors の素のファイル読み込み | 自動: LTX のモデルファイルは Windows 全体（x64 も）、変換スクリプトの入力は Windows on ARM | LTX のモデルファイル（`jasna/ltx/model_files.py`、`plain_io_reader.py`）と変換スクリプトの入力（`scripts/ltx_lora_training/safetensors_io.py`）を、メモリマップではなく read / seek で読みます。Windows on ARM では大きなファイルのマップで落ち、x64 では読み込み中に RAM とコミットがファイルの大きさだけ増えるためです（[6](#6-このブランチで保持しているバグ修正)） |

- **取り込まなかったもの**: CPU エンコーダへの切り替え（環境変数 `JASNA_CPU_ENCODER`）。upstream の `--video-encoder cpu` が同じ役割です。ffprobe の版の判定を 8 以上に緩める変更も入れていません（upstream と同じく major 8 が要ります）。
- **PR から変えた点**: ONNX Runtime の runner は、モデルの入力の型と動的な軸を読むように直しました（PR のままでは fp16 のモデルにも fp32 を渡していました）。`JASNA_RFDETR_BACKEND` が TensorRT のエンジンの確認を飛ばすのは RF-DETR のモデルだけにしました（PR のままでは YOLO のモデルでも飛ばし、エンジンが無いまま実行に進んでいました）。GB10 の launch 設定と素のファイル読み込みは、PR では全 OS で働いていましたが、Windows on ARM に限りました。AMD の GPU が NVIDIA の表を引くこと、Linux の GB10 が upstream の計測した設定から外れること、x64 がメモリマップを使わなくなることを避けるためです。このうちモデルファイルの読み込みは、RAM の増加を計測したうえで、2026-12-17 に Windows 全体に広げました。
- **コード**: `jasna/mosaic/onnxruntime_runner.py`、`jasna/mosaic/rfdetr.py` と `jasna/engine_compiler.py`（バックエンドの切り替え）、`jasna/accelerator.py`（`JASNA_LTX_KERNELS`）、`jasna/models/ltx_vae/diffusion_triton.py`（`nvidia_launch`）、`jasna/ltx/plain_io_reader.py`、`jasna/ltx/model_files.py`。
- **確認した範囲**（Linux x64、RTX 5080、2026-12-14）: `JASNA_RFDETR_BACKEND=onnxruntime` で、同梱のテストクリップ 300 フレームが完走しました。検出が CPU で動くので 89〜105 秒かかります（TensorRT の検出では 6〜16 秒）。出力は TensorRT の検出の出力と輝度の PSNR で平均 45.5 dB（最小 34.0 dB）の差で、検出の数値の差がマスクの差になったものです。`JASNA_LTX_KERNELS=torch` では、kukkiri の重みで 45 フレームの素材が完走しました。Windows on ARM でだけ働く 2 項目は、テストで経路を強制して確かめただけです。`JASNA_RFDETR_BACKEND=torch` と、Windows on ARM の実機での動作は確認していません。

---

## 付録 A: upstream に吸収された、または drop した変更

もはや本ブランチの差分ではない旧 modi 変更です。最終列のリベースで除き、以後は upstream の実装に従っています。

| 旧 modi 変更 | upstream 側の対応 | 除いたリベース |
| --- | --- | --- |
| ブレンドマスク生成の分離 box blur（密な `K×K` 畳み込みを 1D 2 パスに） | 同等実装 `f8c4048`「Reapply separable conv」 | v0.6.2 |
| デコーダの `torch.cuda.synchronize()` バリアと opt-in の `--decoder nvdec`（Linux の「チャンク移動」、issue #2 / upstream #158） | `cf33bcf`「sync decoder cuda stream」がデコーダの stream 同期を再導入。復元側のレースはここで修正を保持（[6](#6-このブランチで保持しているバグ修正)） | v0.6.2 |
| torch 2.12 スタック、BT.601 色空間、`onnx` 依存 | upstream が独立に実装 | v0.6.2 |
| `_preload_tensorrt_runtime` の名前と YOLO export の `CUDA_VISIBLE_DEVICES` 退避/復元 | upstream `6545b78` / `5b3ca34` がブランチの修正と収束。名前は upstream。CPU export は upstream も実装した（下の行） | v0.6.2 直後 |
| フォルダ毎ファイルバナー `[i/N] Processing <in> -> <out>` | `2f3a87e` が画像+動画合算カウンタ付きの同じバナーを追加 | v0.7.2 |
| 出力フォーマットの柔軟化: `--codec` / `--bit-depth`、`chw_rgb_to_surface`、BT.601/2020 タグ付け、mkvmerge+ffmpeg remux、`docs/CODECS_AND_COLORSPACE_*` | PyAV エンコーダが `--codec {hevc,h264,av1}`、BT.601/709/2020 × full/limited × NV12/P010 一式、H.273 のインライン付与を実装し mkvmerge を廃止。`--bit-depth` は廃止（hevc/av1 → 10-bit、h264 → 8-bit） | v0.8.0 |
| `python_vali` / `PyNvVideoCodec` 向け Windows DLL ロード補助 | PyAV メディア層がそれらをランタイムから撤去 | v0.8.0 |
| NVENC 入力ピッチ整列（256 バイトのステージングバッファ。[#230](https://github.com/Kruk2/jasna/issues/230) として報告） | `bb6e36e`「fix(encoder): align NVENC input pitch」（16 バイト整列、ゼロ埋め、テスト） | v0.8.1 |
| Linux ドライバ最小 580 / `os_utils` のプラットフォーム分岐 | `041eded` | v0.8.1 |
| `--mp4-fast-start`（改名後 `--fmp4`）と StreamingEncoder の broken-pipe 修正 | 本フォークの提案 [#244](https://github.com/Kruk2/jasna/issues/244) から `cda1068` / `229403f` として採用 | v0.9.0 |
| NVENC 非対応オプション組み合わせの黙殺修正 | `af9374b` | d7a99bd |
| VR 空間メタデータ注入と `--mp4-fast-start` の VR180 フォールバック | upstream が `media/spatial_metadata.py` を削除 | d7a99bd |
| TRT 静的 shape bind / YOLO チャンク分割の OOB 修正（illegal access / Xid 31） | dynamic-batch エンジンと `TrtRunner` の self-pad、`c662ed5` + `c79fb88` | v0.9.0 |
| VR fisheye の mask 合成ゴースト修正 | 対象の全フレーム fisheye warp が領域単位の投影再設計で消滅 | v0.9.0 |
| RTX Super Res の TensorRT 衝突に対する `libnvinfer.so.10` 先読み | `nvidia-vfx` 0.2.0.0 が TensorRT を同梱しなくなり構造的に消滅。no-op として残す | 2026-10-03 |
| 復元プレビューからの `run_restoration_pass()` 抽出（A/B 比較と共用） | upstream 自前の共有関数 `b0e5e5c`「run every restoration pass through one function」。A/B はそれを使う | v0.11.1 |
| ビルドガイドに記載していた in-code の `DECODE_BACKEND` トグル | upstream はデコードバックエンドを `JASNA_DECODE_BACKEND` だけで選ぶ（`a3429ecb`） | v0.11.1 |
| stage スレッドが死んだときの pipeline ハング（最初のエラーで cancel、フレームキューを abort） | `be0bd354` が最初のエラーで自前の `stop_event` により全 stage を止める（テスト付き） | v0.12.1 |
| このフォークの LTX window 鮮明化（`CanvasSharpener`、`ltx_sharpen` の配線、`RtxSuperresSecondaryRestorer.prepare()`、`compose.doubled`） | `b508fdab` の LTX RTX Super Res（`LtxSuperRes`、`upscaled_crop`）。modi の方針はその上に載せた（[3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res)） | v0.12.1 |
| フォルダ一括でフレーム生成の generator を共有する構成と、writer が借用 generator を close していた不具合の修正 | generator は upstream の配管（`Pipeline._frame_writer`）が動画ごとに作り、writer が閉じる。共有していた `jasna-postprocess` は外した | v0.13.0 |
| frozen build 向けの YOLO ONNX CPU エクスポート | upstream も CPU でエクスポートする（`d523f2c0`）。フォークの差分は注釈だけになっていたので外した | v0.13.0 |
| mmengine パッチの `weights_only=False`（学習チェックポイント形式の BasicVSR++ 重みを読むため） | upstream の復元モデルの読み込みが mmengine を通らなくなった。学習チェックポイントの読み込みは `inference.py` の修正に移した（[6](#6-このブランチで保持しているバグ修正)） | v0.13.0 |
| `--upscale-height 720` の追加 | upstream が `--upscale-height` を 480〜4320 の偶数に広げた（GUI は 1080 / 1440 / 2160 と任意の値） | v0.13.0 |
| 後処理 CLI `jasna-postprocess`（復元を通さない全画面アップスケールとフレーム生成） | upstream の `--restoration-model-name none`。対応は[付録 C](#付録-c-0124modi-からの統廃合) | v0.13.0 |
| `scripts/build_ltx_native.py`（Windows での LTX の native block の事前ビルド） | upstream が取り込んだ（`207b6a99`。Visual Studio 2026 を避ける処理を追加） | v0.13.1 |
| LTX の torch.compile 経路の recompile 上限を 256 にする修正（短い window が 5 種類そろうと上限 64 を超えて止まる） | `79990857` が上限を 512 にした（`tensor_utils._raise_recompile_limits`） | v0.13.1 |
| venv の mmengine に当てるパッチ（`patches/fix_loading_mmengine_weights_on_torch26_and_higher.diff`）とその手順 | upstream が mmengine を依存から外し、パッチを削除した（`681095e6`、`efdcfb33`）。トレーナーの checkpoint の読み込みはパッチなしの mmengine で動く（[6](#6-このブランチで保持しているバグ修正)） | v0.13.1 |

---

## 付録 B: リベース履歴

各ベースへのリベースで取り込んだ upstream の主変更と本フォークの対応の記録（新しい順）。

### `v0.13.2` ベース（2026-12-20 取り込み）

upstream は v0.13.2 をリリースした（v0.13.1 `c00df37b` から 92 コミット）。差分の大半は、ソースファイル 538 個への SPDX ヘッダーの追加（`9e95b636`、`8650dcb7`）と、非公開の submodule（`jasna/protection`）を進める 20 コミットである。主要点: **LTX の window のデコードが、メモリ計画の割り当て（`decode budget`）を VRAM の上限にするようになった**（`FreeVramBudget(device, grant)`。実測の空きと割り当ての小さいほうを使う）。デコードの分割は canvas の大きさごとに持ち、問題なくデコードできた window が続くと元に戻る。**LTX のトラックが分かれる箇所と合流する箇所を 12 フレームのフェードでつなぐ**（`Track.fade_in` / `fade_out`）。BasicVSR++ でも、1 つのモザイクが 2 つに分かれたときに crop を 1 つに保つ（`ClipTracker._split_crop`）。動画全体の encode は、window の無い 10 秒以上の区間を seek で飛ばす（scan が pts を保存する）。デコードの結果に非有限値があればエラーで止める。メモリ計画は、video decoder、受け渡し中のフレーム、フレーム生成、RTX Super Res にも数値を持つようになった。`--scan-interval`、scan の報告の `boxes`、GUI の範囲を指定した scan、プリセットごとの出力ファイル名のパターン、Linux の KDE のファイルダイアログ、LTX のモデル一覧の v1 / v2 の表記、ログからメモリの判断を集計する `scripts/memory_report.py`。`docs/en/development.md` の Windows on Arm の記述が書き直された（[9](#9-windows-on-arm)）。GPU スタックのピン、VALI フォークの版（`fc39271`）、TensorRT エンジンのファイル名、LTX のモデルファイルは変わっていない。`pyproject.toml` の変更は版数の行だけである。

fork 側: 履歴を作り直さず、v0.13.2 を `modi` に merge した（衝突 10 ファイル、どれも数行）。それまでの先端はタグ `modi-v0131-final`（`27230b8b`）に残る。**追従**: (1) `restore_video` に、upstream の `decode_grant` とフォークの `scan_frames` の両方を通した。(2) `--upscale-order before` のジョブでは、`decode budget` を、拡大した後のフレームの大きさで、upscaler を数えずに作った計画から取る（`Pipeline._memory_plan`。LTX が読むのは拡大済みのフレームで、拡大は LTX が GPU に載る前に終わっている）。(3) GUI のフレーム生成モデルの参照ボタンを、upstream の `ask_open_file` に替えた（upstream が `tkinter.filedialog` の import を外したので、そのままでは押した時点で例外になる）。(4) 学習用の推論スクリプト `ltx_window_infer.py` は、ジョブの計画を持たないので、カードの全容量を上限として渡す。(5) compose の呼び出しから、upstream が廃止した `batch_size` を外した。**SPDX ヘッダー**: フォークだけのソース 82 個に、著作権者を `sh202603 and contributors` としたヘッダーを入れた（[7](#7-ビルド依存パッケージング)）。**ビルドガイド**: 9 節を `0.13.1+modi` からの更新手順（fast-forward の `git pull`）に書き換え、`0.13.0+modi` からの更新を 9.6 節に移した。**環境**: 既存の venv の更新で入れ替わったのは jasna 自身だけで、VALI フォーク wheel の再ビルドは不要だった。

**検証**（Linux、RTX 5080、Ubuntu 26.04、ドライバ 620.70.10、2026-12-20）: 全テストで、modi だけの失敗は GUI の表示の既知 1 件（Tk 以外は modi 1 failed / 6358 passed / 141 skipped、素の v0.13.2 1 failed / 5818 passed / 145 skipped で、失敗は両方とも `test_locales.py` の同じ 1 件。GUI のテスト 5 ファイルは modi 1 failed / 165 passed、素の v0.13.2 164 passed）。ruff は追跡しているファイルに対して素の v0.13.2 と同じ 2 件。既存の TensorRT エンジンは再コンパイルなしで使われた。CLI は 68 ケースが期待どおり: v0.13.1 ベースの 62 ケースに、`--scan-interval`（`--scan-output` と組み合わせた実行と、単独での拒否）、`kiyo-ltx-v1.2` の 512 px と 768 px、`--upscale-order before` と同じ構成の `after` を足したもの。メモリ計画の行はすべて `within` で、`scripts/memory_report.py` の集計でも、計画を超えた判断と警告は 0 件だった。LTX を使わない 13 構成の出力は `0.13.1+modi` とビット単位で一致し、kukkiri の重みの 8 構成は PSNR 46.6〜62.3 dB だった（[付録 E](#付録-e-0131modi-からの変化)）。`--upscale-order before` は 5 本の素材が完走し、映像と音声のパケット数が入力と一致した。`0.13.1+modi` の出力との差は PSNR 53.6〜58.4 dB で、1 本を同じ日に同じ条件で `0.13.1+modi` でも測ると、所要時間は変わらなかった（[worker_upscale.md](worker_upscale.md#0132modi-での実測)）。拡大の途中と LTX の途中で 1 回ずつ中断して再開すると、3 回目の実行は拡大をやり直さずに 890 フレームを出力し、保存済みデータを消した。LTX の中断と再開（trial、開始から 12 秒で SIGINT）は、再開した実行が 300 フレームを出力して進行状況のフォルダーを消す。`0.13.1+modi` が保存した進行状況は使えず、端末でない実行は終了コード 1 で止まって保存分を残す（付録 E）。ビルドガイドの 9 節は、`0.13.1+modi` の clone で 9.1 節の `git pull --ff-only` が fast-forward で進むこと（自分のコミットがあると止まること）、既存の venv で 9.2 節のコマンドが jasna 自身だけを入れ替えること、更新後に `check_setup.py` が exit 0 になり 7.2 節の実行が 5 秒で 300 フレームを出すことを確かめた。利用者が 6 本の出力（`--upscale-order before` と `after` の同じ素材、計画のトラック数が変わった 1280×720 の素材、音声のある素材を高さ 1440 に拡大したもの、kukkiri の 480p と 1080p）を目視し、問題は無かった。**未検証**: GUI の操作（フレーム生成モデルの参照ボタンを含む）、新しい作業フォルダーでのセットアップ、1 つのモザイクが 2 つに分かれる素材での upstream の新しいつなぎ方、Nuitka バンドル、スキルの見本（Windows の結果は次の段落）。

**検証（Windows）**（Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.40、2026-12-20。`0.13.1+modi` の環境をビルドガイドの 9 節で更新）: 全テストは GUI テスト込みで、modi だけの失敗は GUI の表示の既知 1 件（modi 7 failed / 7210 passed、素の v0.13.2 10 failed / 6612 passed / 57 errors）。既存のエンジンは再コンパイルなしで使われた。CLI は、v0.13.1 ベースと同じ 37 ケースに、kukkiri の 11 ケースと `--upscale-order` の 3 ケースを足して、すべて期待どおりだった。メモリ計画の行はすべて `within` で、`scripts/memory_report.py` の超過と警告は 0 件。LTX を使わない 15 構成の出力は `0.13.1+modi` と全フレームが一致した。`--upscale-order before` は、1080p と 1440p への拡大が完走し、拡大の途中と LTX の途中での中断と再開も Linux と同じ動作だった（[worker_upscale.md](worker_upscale.md#before-の-windows-での実測)）。LTX の中断と再開も通った。`0.13.1+modi` が保存した進行状況は使えず、端末では置き換えの確認が出る。`N` なら保存分が残り、`y` なら最初から処理する。GUI は、起動、既定の設定での処理（300 フレーム）、フレーム生成 2x（RTX、600 フレーム）、フレーム生成モデルの参照ボタン（選択とキャンセル）を確認した。利用者が 7 本の出力（`--upscale-order` の 3 本、kukkiri の 480p と 1080p、`rtx-super-res` と `relayvsr` の二次復元）を目視し、問題は無かった。**速度**: 同じ venv と素材で `0.13.1+modi` と交互に 18 構成を 2〜3 回ずつ実行し、`0.13.2+modi` のコードによる低下は見られなかった。LTX の 512 px では、初め `0.13.2+modi` が 1〜3 秒長かった。LTX の速度の記録が版ごとに別で、`0.13.2+modi` の記録がまだ無かったためで、記録ができた後に測り直すと差は消えた（ビルドガイドの [9.4 節](building_windows.md#9-0131modi-からの更新)）。**検証で直したもの**: テストの fixture `fake_job_pipelines` が、checkout の `model_weights` にある本物の `rfdetr-v6.onnx` の更新時刻を書き換えていた。LTX の保存分は重みの更新時刻も照合するので、テストを流すと中断中の LTX ジョブが再開できなくなる。fixture が一時フォルダーの中だけを触るようにした。**未検証（Windows）**: 新しい作業フォルダーでのセットアップと 5.4 節、GUI の範囲を指定した scan とプリセットごとの出力ファイル名のパターン、1 つのモザイクが 2 つに分かれる素材、Nuitka バンドル、スキルの見本に沿った作業。

### `v0.13.1` ベース（2026-12-14 取り込み）

upstream は v0.13.1 をリリースした（v0.13.0 `1ed86474` から 286 コミット）。主要点: **Linux ARM64（DGX Spark）への対応**、**`--ltx-auto-split` の既定を有効（9）に変更**、`--ltx-previous-models` を廃止してモデル名 `ltx-v1` / `ltx-4step-v1` に置き換え、**`--segments auto`**（モザイクのある場面だけを復元する）、**`--split-encode`**、`--restoration-model-name none` だけの実行が再エンコードになったこと、ジョブ開始時の**メモリ計画**のログ、**mmengine を依存から外し、同梱していた mmengine パッチを削除**、dev extra への ruff の追加と pytest の `--strict-markers`、LTX の native block のソースの変更、`main.py` と `pipeline.py` の分割（`ltx_job.py`、`smart_render.py`、`segment_job.py`、`gpu_memory.py`）、locales の移動（`jasna/gui/locales` → `jasna/locales`）、オプションの衝突を `session_config.option_problems` の 1 つの表にまとめたこと。このフォークから、native block の事前ビルド `scripts/build_ltx_native.py`（`207b6a99`）と recompile 上限の修正（`79990857`）が取り込まれた。GPU スタックのピン、VALI フォークの版（`fc39271`）、TensorRT エンジンのファイル名は変わっていない。

fork 側: v0.13.1 を merge で取り込み（衝突 29 ファイル）、全テストの失敗集合が素の v0.13.1 と一致することを確かめてから、同じ内容になるように v0.13.1 の上へ機能単位のコミットとして積み直した。これまでの履歴（v0.13.0 + 23 コミット）はタグ `modi-v0130-final` に残る。**追従**: LTX の window を描き直す二次復元は、upstream が既定で有効にした auto split と併用できないので、`--ltx-auto-split` の指定が無ければ自動で 0 にして 1 行で知らせるようにした（`cli_modi.default_ltx_auto_split`。[3.4](#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)）。fork の起動時の検査は、upstream と同じ usage エラー（終了コード 2）と `session_factory` の capability の検査に載せ替えた。`alpha1` の名前のフォルダーへの案内は `--restoration-model-name ltx-v1` を示す。学習器が保存した BasicVSR++ のチェックポイントの読み直しは残し、mmengine が無いときは入れ方を示すエラーにした（[6](#6-このブランチで保持しているバグ修正)）。`scripts/build_ltx_native.py` と recompile 上限は upstream のものに置き換え、同じ内容になった fork のテスト 2 本（`test_build_ltx_native_modi.py`、`test_tensor_utils_modi.py`）を外した。fork のコードにも upstream の ruff の規則を通した。**PR #8 の取り込み**: 利用者の PR（Windows on ARM でソースから動かすための変更）を、作者を保ったまま cherry-pick で載せ、x64 に効く箇所を Windows on ARM に限る修正を足した（[9](#9-windows-on-arm)）。**RelayVSR の fork**: 先端が `d21ecae` から `3decc41` になった（jasna 側のコード変更は無い。計測は [worker_upscale.md](worker_upscale.md)）。**ビルドガイド**: 5.4 節（mmengine のパッチ）をオプションの手順に変え、9 節を `0.13.0+modi` からの更新手順に書き換え、`scripts/check_setup.py` は mmengine のパッチの検査をやめた（既定の復元モデルが学習器の保存した形式で mmengine が無い場合だけ FAIL）。**環境**: 既存の venv の更新で入れ替わったのは jasna 自身と ruff だけで、VALI フォーク wheel の再ビルドは不要だった。既存の venv の mmengine は残る。

**検証**（Linux、RTX 5080、Ubuntu 26.04、ドライバ 620.70.10、2026-12-14）: 全テストの失敗集合は素の v0.13.1 と比べて、modi だけの失敗が GUI の表示の既知 1 件（Tk 以外は modi 3 failed / 6117 passed / 137 skipped、素の v0.13.1 3 failed / 5629 passed で失敗集合が一致。GUI のテスト 5 ファイルは modi 1 failed / 161 passed、素の v0.13.1 160 passed）。ruff は追跡しているファイルに対して素の v0.13.1 と同じ 2 件。既存の TensorRT エンジンは再コンパイルなしで使われた。CLI は 62 ケースが期待どおり: v0.13.0 ベースの 55 ケースに、`--segments auto`、`--split-encode`、`--ltx-auto-split 0` を明示した LTX（trial と kukkiri）、`ltx-v1`（`alpha1` の名前だけのフォルダー）、PR #8 の 2 つのスイッチ（`JASNA_RFDETR_BACKEND=onnxruntime`、`JASNA_LTX_KERNELS=torch`）を足し、`--ltx-previous-models` を外したもの。`--restoration-model-name none` だけの実行は 300 フレームの再エンコードになった。LTX の window を描き直す 3 種は auto split を自動で 0 にした旨の行を出し、`--ltx-auto-split 10` との併用は拒否される。BasicVSR++ の 6 構成の出力は `0.13.0+modi` とビット単位で一致した（[付録 D](#付録-d-0130modi-からの変化)）。LTX の中断と再開（trial、denoise の開始時に SIGINT）は、再開した実行が scan と encode を飛ばして 300 フレームを出力し、進行状況のフォルダーを消す。`0.13.0+modi` で中断したジョブの進行状況は使えず、置き換えの確認かエラーになる（付録 D）。ビルドガイドは、新しい作業フォルダーで 2 節から 7.2 節のコードブロックを順に実行して確認した（mmengine の無い venv ができ、既定の復元モデルが 287 MB の full 版のこの機械では `check_setup.py` が FAIL で 5.4 節を案内し、5.4 節の後は exit 0、テストクリップ 300 フレーム）。RelayVSR の fork の `3decc41` は、`d21ecae` と出力が全フレームでビット単位に一致し（`--upscale relayvsr` の 2 構成）、時間もほぼ同じだった（[worker_upscale.md](worker_upscale.md#fork-の-3decc41-での実測)）。**未検証**: Windows on ARM の実機、`JASNA_RFDETR_BACKEND=torch`、出力の目視（kukkiri の v1 と v1.1 の比較を除く）、Nuitka バンドル、スキルの見本（Windows の結果は次の段落）。

**検証（Windows）**（Windows 11、RTX 5060 Ti 16 GB、ドライバ 621.40、2026-12-14。`0.13.0+modi` の環境をビルドガイドの 9 節で更新）: 全テストは GUI テスト込みで、modi だけの失敗が GUI の表示の既知 1 件と、v0.13.1 の新しいテスト 1 件（`test_gui_update_check.py`。下の修正 2）。`tests/test_windows_arm64_modi.py` は 14 件とも通り、既定の実行は TensorRT の検出と Triton の LTX kernel のままだった。既存のエンジンは再コンパイルなしで使われた。CLI は BasicVSR++、二次復元、フレーム生成、全画面アップスケール、`--segments`（`auto` を含む）、`--split-encode`、GOP の途中で切った素材、復元なし、LTX trial の 37 ケースが期待どおりで、メモリ計画の行はすべて `within` だった。`--ltx-previous-models`、LTX での `--rtx-scale 4`、window の描き直しと `--ltx-auto-split 9` の併用は拒否され、`--update` は fork build の案内を出す。LTX の中断（denoise の開始時）と再開は、再開した実行が 300 フレームを出力して進行状況のフォルダーを消した。`0.13.0+modi` が保存した進行状況は、端末では置き換えの確認が出て `N` で抜けられ、端末でない実行は終了コード 1 で止まる（保存分は残る）。kukkiri の v1 は 17 ケース（`alpha1` の名前のフォルダーの案内と `ltx-v1`、512 px と 768 px、`--ltx-fast`、二次復元 4 種、auto split、フレーム生成、`--upscale relayvsr`）、`kiyo-ltx-v1.1` は変換（INT8 は誤差 0.0144 で 36 秒、NVFP4 は 0.1023 で 26 秒）と 6 ケースが完走し、v1 と v1.1 の出力は利用者の目視で同等だった。RelayVSR の fork `3decc41` で、RelayVSR を使う 4 ケースが完走した。GUI は、起動、既定の設定での処理（300 フレーム）、`0.13.0+modi` のプリセットの読み込み、LTX のモデル一覧（v1 付きの 5 種）、LTX を選んだときの「大きなモザイクだけ LTX」（既定のプリセットでオン、9%。`0.13.0+modi` で保存したプリセットは保存したときの値のまま）と二次復元の一覧、フレーム生成 2x（RTX、600 フレーム）を利用者の操作で確認した。**検証で直したもの**: (1) RelayVSR worker の K/V キャッシュの判定が、Windows では jasna 本体の使用分を見ていなかった。WDDM の `cudaMemGetInfo` はほかのプロセスの使用分を数えない（別のプロセスが 4 GiB と 8 GiB を確保しても値が変わらないことを確かめた）。Windows ではカード全体の空き（NVML）で判定するようにした（[4.2](#42-swiftvr--relayvsr-の全画面アップスケール--upscale-swiftvr--relayvsr)、[worker_upscale.md](worker_upscale.md)）。(2) アプリ内更新が入らなかったことを次の起動で知らせる upstream のテストが、フォークの版数 `0.13.1+modi` では更新の記録の形式に合わずに落ちた。フォークはアプリ内更新に到達しないので、テストの中だけ版数をリリースの形式にした。**未検証（Windows）**: 新しい作業フォルダーでのセットアップと 5.4 節、Nuitka バンドル、`JASNA_RFDETR_BACKEND`、スキルの見本に沿った作業（`preflight.ps1` だけを PowerShell 5.1 と 7 で実行）、RelayVSR の判定が修正で変わる中間の大きさの出力。

### `v0.13.0` ベース（2026-12-06 取り込み）

upstream は v0.13.0 をリリースした（`d59f7e96` から 155 コミット）。主要点: **復元モデルなし**（`--restoration-model-name none`。検出も復元もせず、動画全体の処理だけを掛ける）、`--upscale-height` を 480〜4320 の偶数に拡張、**インターレース解除**（`--deinterlace fast|double`、全デコードバックエンド共通の 1 ループに整理）、エンコーダの sink 化と **`--video-encoder gpu|cpu`**、`ffv1` / `prores`、標準出力への Y4M（`--output -`）、**`--ltx-auto-split` の方式変更**（区間を別ジョブに分けるのをやめ、同じ LTX ジョブの中で小さなモザイクを BasicVSR++ へ回す。値はしきい値の整数）、`--retarget-high-fps` の 3 値化（`auto` / `on` / `off`、既定 `auto` は LTX のときだけ 60 → 30 fps）、LTX モデルの更新（branch `0.13.0`、2-step と 4-step の transformer は `alpha2`、全 window 共通のノイズ seed、短い track に短い window）、`--device` を `CUDA_VISIBLE_DEVICES` の絞り込みで実現、**アプリ内更新**（`--update`、GUI の案内）、依存の更新（`av==18.1.1`、`opencv-python` 5.1 系）。

fork 側: リベースと同時に機能を統廃合した（[付録 C](#付録-c-0124modi-からの統廃合)）。手順は、(1) v0.12.4 ベースの上で外す機能を削り、テストの失敗集合が削る前と同じことを確かめる、(2) その状態に v0.13.0 を取り込む（衝突 31 ファイル。削る前の試算は 37 ファイル）、(3) 取り込んだ結果と同じ内容になるように、v0.13.0 の上へ機能単位のコミットとして積み直す、の 3 段。これまでの履歴（v0.12.4 + 192 コミット）はタグ `modi-v0124-final` に残る。**追従**: フレーム生成の writer を upstream の表示順バッファ（`EncodeOrder`）に載せた。エンコーダの sink 構成とインターレース解除（フィールドレート）に倍率の計算を合わせた。設定タグ、`SessionConfig`、GUI のセッション設定に upstream の新しい項目（`frame_rate`、`deinterlace`、`encoder_vendor`）を通した。LTX の window の描き直しは、upstream の新しい compose（`references` の受け渡し、`_restored_window`）に載せ、`--ltx-auto-split` との併用を起動時に拒否するようにした（[3.4](#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)）。LTX ジョブの `--rtx-scale 4` は auto split の有無によらず拒否する（[3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res)）。`--upscale-height 720` の独自追加は upstream の範囲指定に置き換えた。upstream のアプリ内更新は fork のビルドに適用されないので、CLI の案内を止めた（[7](#7-ビルド依存パッケージング)）。kukkiri の変換済みフォルダーは transformer のファイル名を `alpha2` に改名する必要がある（[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）。**環境**: venv の更新で入れ替わったのは `av`（18.1.0 → 18.1.1）と `opencv-python`（4.13 → 5.1）だけで、VALI フォーク wheel の再ビルドと mmengine パッチの当て直しは不要だった（Linux）。**検証**（Linux、RTX 5080）: 全テストの失敗集合は素の v0.13.0 と比べて、modi だけの失敗が GUI の表示の既知 1 件（Tk 以外は modi 22 failed / 4190 passed、素の v0.13.0 22 failed / 3753 passed で失敗集合が一致。GUI のテスト 5 ファイルは modi 2 failed / 142 passed、素の v0.13.0 1 failed / 141 passed）。CLI は 55 ケースが期待どおり: BasicVSR++ の base / `--fmp4` / `rtx-super-res`（`--rtx-strength`、`--rtx-highbitrate` 付きも）/ `swiftvr-distill` / `swiftvr-inline` の scale 2 と 4、フレーム生成（RTX 2x と 4x、RIFE、CPU エンコーダ、distill との併用）、`--upscale`（`rtx-super-res` の 1440p と 720p、二次復元やフレーム生成との併用、`swiftvr`、`relayvsr`、worker とフレーム生成の併用拒否）、LUT 付き `--segments`、GOP 途中カットの VALI と PyAV（各 122 フレーム）、`--restoration-model-name none`（単独は「することが無い」で終了、フレーム生成、`--upscale` の 4 種）、LTX trial（hop 104 と 88、フレーム生成、`rtx-super-res` 付きで全 window が 2 倍 + deblur `low`、全体アップスケール）、kukkiri の重み（`alpha1` の名前のままでは案内のエラー、`--ltx-previous-models`、`alpha2` の名前で 512 px と 768 px、`rtx-super-res`、`swiftvr-distill`、`swiftvr-inline`、`relayvsr`、45 フレームの短い素材での 3 種、`--ltx-auto-split` の素と `rtx-super-res` 付き、`--ltx-fast`、フレーム生成、`--upscale relayvsr`）、拒否 3 件（`--rtx-scale 4`、auto split + `swiftvr-inline`、単独の `none`）。LTX の中断と再開もやり直して確認した（denoise 中に SIGINT、13 window 中 4 つが保存済み。再開した実行は scan と encode を飛ばして 300 フレームを出力し、進行状況のフォルダーを消す）。 既存の TensorRT エンジンは再コンパイルなしで使われた。`swiftvr-inline` のカード全体のピークは scale 2 が 10.6 GB、scale 4 が 12.8 GB（FP8 バックエンドが無くなったので、v0.12.4 ベースより jasna 側が増える）。ビルドガイドは、新しい作業フォルダーで手順のコードブロックを順に実行して確認した（クローン、venv、VALI wheel のビルド、インストール、mmengine パッチ、`check_setup.py`、テストクリップ。2 回目の実行は何も変えずに 6 秒で終わる）。**検証**（Windows 11、RTX 5080、ドライバ 621.40、2026-12-06）: ビルドガイドの 9 節で `0.12.4+modi` の環境を更新し、既存の TensorRT エンジンは再コンパイルなしで使われた。全テストの失敗集合は素の v0.13.0 が 80 件、modi が 81 件で、modi だけの失敗は GUI の表示の既知 1 件と `test_ltx_vae.py::test_releasing_the_cache_between_stages_lowers_the_reserved_peak` の 2 件（後者は Windows の modi の全体実行でだけ出る、実行順に依存する VRAM 計測のテストで、原因は未特定。既知の差に加えた。詳細は [building_windows.md の付録 B](building_windows.md#付録-b-本セットアップの履歴)）。廃止したオプション 6 つは `unrecognized arguments` か `invalid choice` で拒否され、`--update` は fork の案内を出して終了する。CLI は 49 ケースが期待どおり（Linux の 55 ケースのうち、`--fmp4`、45 フレームの短い素材の 3 種、`--ltx-fast`、再開の実行を除いたもの。再開は別に確認した）。`swiftvr-inline` のカード全体のピークは scale 2 が 11.9 GB、scale 4 が 14.7 GB で、16 GB のカードに収まった。LTX の中断と再開は、止める時点を変えて 2 回確認した（再開した実行は scan と encode を飛ばして 300 フレームを出力し、進行状況のフォルダーを消す）。kukkiri の変換済みフォルダーは、`alpha1` の名前のままでは案内のエラー、`--ltx-previous-models` と改名後は完走。kukkiri の出力 5 本（素、`rtx-super-res`、`swiftvr-inline`、`relayvsr`、`--ltx-auto-split`）は利用者の目視で問題なく、Linux と同等だった。GUI は利用者が実操作で確認した（起動、既定の設定での処理、以前のベースのプリセットの読み込み、Upscale / Output / Model タブの行の増減、A/B 比較とチェックポイント選択が無いこと、更新の案内）。ビルドガイドは、新しい作業フォルダーで S2〜S8 のコードブロックを順に実行して確認した（スキルの見本に従った。エンジンの初回コンパイルは約 4 分）。**未検証**: Linux での出力の目視（数値とフレーム数の確認まで）、Nuitka バンドル、GPU が複数ある PC での外部 worker。

### `v0.12.4` ベース（2026-11-27 取り込み）

upstream は v0.12.4 をリリースした（`4a424c58` から 108 コミット。upstream が履歴を書き換えたため過去のタグのハッシュが変わり、v0.12.3 ベースは `f652800a` から `4a424c58` になった）。主要点: 動作を変えない**大きなモジュールの分割**（`main.py` を `cli_parser.py`、`system_requirements.py`、`cli_downloads.py` に。`ltx/restore.py` と `plan.py` を `tracks`、`windows`、`spans`、`compose_pass`、`encode_pass`、`progress` に。`video_encoder.py` を `encoder_options.py` と `source_streams.py` に。区間エディター、メインウィンドウ、プレイヤー、設定パネルを小さなモジュールに。使われていなかった同梱の mmagic コードを削除）、**GPU アーキテクチャを含むエンジン名**（`.sm120.linux`。GPU が 1 枚の PC では、旧名のエンジンが読み込めれば改名して使い続ける）、LTX の高速化（window のエンコード中に次の window を decode して送る、Blackwell での NVFP4 のペア詰め、メモリ不足後に decode タイルを縮小、12 GB カードで大きいモザイクを鮮明に）、デコードの修正（MPEG-TS の seek とフレーム数、NVIDIA での VC-1 のソフトウェアデコード、NVDEC の深い reorder への余裕、decoder を閉じるときのフリーズ）、8K 以上での lookahead 縮小、エンジンファイルの一括書き込み、AMD の修正。

fork 側: modi の 167 コミットを `d59f7e96` に一度の rebase で再生（skip も空も無し）。手動の停止は 25 回。modi のコミットが変更していたコードを upstream が別の場所へ移していた箇所では、再生時は upstream のファイルを残し、変更は新しい構成に合わせて書いた追従コミット 1 本に入れた。対象は `main.py`、`ltx/restore.py`、`ltx/super_res.py`、RTX Super Res の復元器、区間エディター、2 つのプレイヤー、設定セクション 2 つ。**追従**: fork のコマンドラインオプション、その検査、`SessionConfig` の項目は新設の `jasna/cli_modi.py` にまとめ、`cli_parser.py` と `main.py` は印を付けた箇所からそれを呼ぶ（今後 upstream がこの 2 ファイルを変えても、fork のコードとぶつかる範囲が小さい）。RTX Super Res の復元器と LTX window の鮮明化は upstream の `SuperResChain`（`upscale/nvvfx_effects.py`）に載せ、`strength` と `highbitrate` は既定値では動画全体の `--upscale` を upstream のままにする。TensorRT-RTX のエンジンは GPU アーキテクチャの後ろにタグを付ける（`.sm120.rtx.linux`）。オフラインの FlashVSR / SwiftVR の再合成は新しい `BlendBuffer` に追従。mmengine の学習器が保存した BasicVSR++ チェックポイント（元の Lada のリリース、fine-tune）は upstream の weights-only の読み込みでは拒否されるので、ここでは警告を出して読み込む。`make_bundle.py` は、削除された `JASNA_LTX_VAE_*` を使わない。**検証**（Linux、RTX 5080）: Tk を使うテストを除いた全テストで、素の v0.12.4 に無い失敗は無し（modi 4 失敗 / 4159 合格 / 47 エラー、素 5 / 3341 / 47。共通の失敗は、この機械での LTX native block のビルドと、protection モジュールが要るテスト）。CLI の end-to-end は 36 ケース合格（v0.12.3 の行列。`jasna-framegen` の代わりに `jasna-postprocess` のフレーム生成と拡大）。**検証**（Windows 11、RTX 5060 Ti、2026-11-27）: 全テストは GUI のテストを含めて固まらずに完走した（modi 41 失敗 / 4855 合格 / 47 エラー、素 13 / 4016 / 47）。modi だけの失敗 31 件のうち 28 件は、upstream のモジュール分割に追従していなかったテスト側の不備で（GUI の処理系の偽パイプラインが fork の `video_decode_backend` / `video_encode_backend` を受けない 26 件、A/B 比較のテストが分割前の属性を見ていた 2 件）、修正した。1 件は旧名のままの `rfdetr-v5` エンジン（素の側でも同じに落ちる）、1 件は RTX フレーム生成の無い GPU で `frame_generation` を無効にする upstream の前提（fork は RIFE があるので有効のまま。テストの対象から外した）。残る 1 件は既知の表示の差で、RTX フレーム生成を使えない GPU では、フレーム生成のバックエンドが既定の `rtx` から `rife` に切り替わるため、既定プリセットが「変更あり」と表示される（`test_the_gpus_detection_batch_size_does_not_mark_the_preset_modified`。動作には影響しない）。CLI の end-to-end は 37 ケース合格（上の行列と、`--upscale` の併用拒否 2 件、音声付きの `--ltx-crop-vsr`）、LTX の中断と再開も合格。GUI はユーザーの実操作で合格した（Upscale タブの 2 区分、フレーム生成の行、FP8 の行、区間エディターの A/B 比較、kukkiri の重みでの LTX）。詳細は [building_windows.md](building_windows.md) 付録 B。frozen build はこのベースでは未検証。

### `v0.12.3` ベース（2026-11-15 取り込み）

upstream は v0.12.3 をリリースした（`12510264` から 146 コミット）。主要点: **動画全体のアップスケール**（`--upscale span|realplksr|rtx-super-res|dlss5`、`--upscale-height 1080|1440|2160`。完成フレームをエンコーダの直前で拡大するので出力解像度が上がる。Upscale タブは「修復した部分」と「動画全体」に分かれた）、LTX の高速化（compose の GPU カーネル化、VAE encoder / decoder の fp16、ジョブ開始と同時の LTX ワーカー起動）、GUI のキュー復元と新版通知、`{log}` 付きの完了後コマンド、GPU 全体のピークメモリのログ、SoC GPU の NVML 不一致対策（#722）、fragmented MP4 の AC-3、`profile=main` の 8-bit HEVC、再開時の入力照合を内容ベースに。ほかは AMD（MIOpen のチューニング）。

**全体アップスケールと二次復元の関係。** 両者は別の段で、重複しない。二次復元（`--secondary-restoration`。`rtx-super-res`、`swiftvr-*`、`flashvsr-inline` など）はモザイク領域のクロップを一次復元の後・合成の前に鮮明にするもので、出力解像度は変えない。全体アップスケールは合成後のフレーム全体を拡大する。併用でき、`rtx-super-res` は両方に現れるが別インスタンスで、引数も別（二次復元は `--rtx-*`、全体は `--upscale-rtx-*`）。本フォークの `--rtx-strength` / `--rtx-highbitrate` は二次復元と LTX の鮮明化だけに効き、全体アップスケールには効かない（全体側の `--upscale-strength` は plain な拡大との混合）。

fork 側: modi の 159 コミットを `f652800a` に一度の rebase で再生（skip も空も無し）。停止は 11 回で、大半は両者が同じ位置に行を足したもの。新コミットは本 docs のほかに 2 本。**追従**: フレーム生成は upstream の順序（拡大してから生成）に合わせ、modi の生成器（RTX / RIFE、2x / 4x）を拡大後のサイズで作る。エンコーダ工場は拡大後の寸法とビットレートを受け取る（torchcodec エンコーダも同じ）。`--upscale` は、フレーム writer を通らない `--ltx-crop-vsr`、同じ引数で各 phase を再実行する offline の `flashvsr` / `swiftvr`、常駐ワーカーの横で未検証の `seedvr2` / `flashvsr-inline` / `swiftvr-inline` とは併用できない（エラーで止める）。`--ltx-crop-vsr` の scan は upstream が必須にした `frame_numbers` を渡す。新版通知の版数比較は `0.12.3+modi` の release 部分で比べる。Windows の DLL 探索は upstream の一覧（`FROZEN_PACKAGE_DLL_DIRECTORIES`）に `torchcodec` と `tensorrt_rtx_libs` を足す形に。About ダイアログは upstream が削除したので、その描画修正は落とした。**環境**: ピンの変更なし、エンジンの再コンパイルなし、VALI の再ビルドなし（`fc39271`）。`span` と `realplksr` の重みは upstream のリリースパッケージに同梱されるもので、ソース実行では別途 `model_weights/` に置く。検証（Linux、RTX 5080、2026-11-15）: この機械の表示環境では Tk のテストが不定期に固まるため、GUI のテスト（`tests/test_gui_*.py`、`tests/test_segment_editor*.py`、Tk ウィンドウの fixture を使うテスト）を両側で外して比較した。modi は 3 failed / 3944 passed / 46 errors、素の v0.12.3 は 3 / 3252 / 46 で、失敗集合は完全一致（protection に依存する 3 件と、gcc-15 での LTX native block ビルド 46 件）。デコーダのテスト 1 本（`test_batch_written_after_queued_work_of_a_non_default_consumer_stream[pyav-sw]`）は素の upstream でも不定期に固まり、素の側では外した（modi 側では合格）。CLI e2e は合格: v0.12.2 ベースの行列（BasicVSR++ の FP8 有無、torchcodec、fMP4、RTX Super Res、SwiftVR distill / offline、SeedVR2、フレーム生成、`--segments` の LUT 有無、GOP 途中カットの VALI と PyAV、`--ltx-crop-vsr` の両バックエンド、`--ltx-trial` 各種、LTX の中断と再開、`jasna-framegen`）に加えて、`--upscale rtx-super-res`（1080p を 2560x1440 へ）の単体、二次復元 `rtx-super-res` 併用、RTX と RIFE のフレーム生成併用（60 fps、尺は同じ）、torchcodec エンコード、LTX、および併用拒否 2 件。`--ltx-crop-vsr` は音声付き素材で音声 1391 パケットが全部残る。LTX の GPU テスト 36 件合格。LTX は trial 重みのみ。`span` / `realplksr` / `dlss5` は未検証（重みとランタイムが手元に無い）。検証（Windows 11、RTX 5080、2026-11-15〜16）: 全テストは GUI のテストを含めて固まらずに完走し、modi は 8 failed / 4545 passed / 46 errors、素の v0.12.3 は 8 / 3831 / 46 で、失敗集合 54 件は完全一致。CLI 32 ケース（上の行列と、`--upscale` の併用 6 件・拒否 4 件）、LTX の中断と再開、実重みの LTX（全体アップスケール付きを含む）が合格。GUI はユーザーの実操作で合格した（Upscale タブの 2 区分、全体アップスケール 2160p とフレーム生成 2x の併用、キューの復元、Simple / Advanced / Expert の modi の行、A/B 比較）。詳細は [building_windows.md](building_windows.md) 付録 B。frozen build はこのベースでは未検証。

### `v0.12.2` ベース（2026-11-07 取り込み）

upstream は v0.12.2 をリリースした（`1242b947` から 159 コミット、うち 12 は protection の pin）。主要点: **設定画面の simple / advanced / expert 表示**（Basic と Advanced Processing のセクションは Detection と Processing になり、各行が自分を見せる最低の表示レベルを宣言する。区間エディターの seed プレビューとズームキャンバスは独立モジュールへ。`SessionCache` がプレビューワーカーとプロセッサで session を共有）、**RTX Video Frame Generation による 2x フレーム生成**（`--frame-generation`。BasicVSR++ と LTX）、**復元設定を全出力の comment タグへ**（`settings_tag.py`）、デコーダ選択の設定化（`SessionConfig.decode_backend`、Expert 表示の **Video Decoder**。CLI は `JASNA_DECODE_BACKEND` のまま）、**VR180 の左右と上下で LTX**（`StereoLayout`。SBS 専用の `crop_eye_width` / `x_bounds` / `SbsDetectionAdapter` / `is_sbs` は廃止）、LTX の VAE encoder / decoder 選択と `--ltx-overlap`、twin（右目）と共有検出のトラック修正、検出枠のスパイクに対するカメラの緩和、6 GB / 8 GB のデコード予算、VRAM の確保プローブ、Ctrl+C と SIGTERM での全ワーカー停止と停止ジョブの出力をそこで閉じる処理（`VideoEncoder.abort()`）、出力が入力を上書きしない保護、`--segments` の VFR 対応、NVENC の B フレーム上限、VALI の seek 時刻を µs に切り捨て（#709）、cuvid の予備サーフェス、トレイアイコン（`pystray` / `jeepney`）、online activation の選択、`--denoise-step`・`--enable-crossfade`・`--experimental-ltx-less-overlap` の廃止（denoise は常に二次復元の前、crossfade は常時 ON、`--ltx-overlap` はフレーム数）。

fork 側: modi の 153 コミットを `12510264` に一度の rebase で再生（skip も空も無し）。停止は 15 回で、大半は `pipeline_threads.py`（upstream の `PassContext`）、upstream が書き直した GUI セクション、modi のテストが載っていたテストファイル。新コミットは本 docs のほかに 3 本。**追従**: modi の torchcodec 選択は `video_decode_backend` / `video_encode_backend`（`--video-decode-backend` / `--video-encode-backend`）に改名した。upstream の `Pipeline.decode_backend` が VALI / PyAV の選択を指すようになり、同名のまま黙って衝突していたため。`PassContext.open_reader` は modi の `make_video_reader` を通る。エンコーダ工場は設定タグとフレーム生成の倍率を両エンコーダへ渡す（torchcodec エンコーダはタグを書き、固定フレームレートを倍率倍し、`abort()` を持つ）。`--ltx-crop-vsr` は `video_frames(decode_backend=)`、`scan_span(stereo=)`、`composite_frame(projector=)` に追従。A/B 比較は `StereoLayout` API に追従。プレーヤーの EMA / sub-engine 検査は `SessionCache` の build 内へ（明示的に選んだ checkpoint のときだけ）。FP8 トグルは Processing タブの expert 行へ。safe border のクロップは upstream の 4 要素の目境界に追従。`--ltx-crop-vsr` は設定タグ（`ltx_crop_vsr` キー付き）を書き、writer の `finish()` を呼ぶ（upstream の `close()` は未完了の出力を abort するようになり、元動画の音声の残りが落ちるため）。offline の phase 3 は既定のコーデックを使う（upstream の `--codec` 既定が `None` になったため）。**フレーム生成**（[4.1](#41-フレーム生成)）: modi の writer、バックエンド、GUI 行を upstream の `--frame-generation` 配管に載せ替えた。`--frame-gen*` は廃止、プリセットは移行する。**テスト**: upstream と衝突した 7 ファイルの modi テストは `tests/test_*_modi.py` へ。方針が違う 3 行だけ upstream のテストを変えた（エンコーダは倍率を受け取る、`4x` は正しい選択肢、RTX フレーム生成の無い GPU は機能でなくバックエンドを固定する）。`conftest.py` は各テストの後に root のログレベルを戻す。**環境**: `jeepney`（Linux）/ `pystray`（Windows）が新しい実行時依存（`uv pip install -e .[dev,nvidia]`）。他のピンは不変、エンジンの再コンパイル無し、VALI の再ビルド無し（`fc39271`）。任意の torchcodec extra は Linux で 0.17.0+cu130 を試した。検証（Linux、RTX 5080、2026-11-07、torchcodec 0.17.0）: モデル重みありの全テストを、同じ deselect の素の v0.12.2 と比べると modi は 21 failed / 4162 passed / 46 errors、upstream は 23 / 3457 / 46。modi だけの失敗は 1 件で、素の upstream でも単独実行で落ちる区間エディターのレイアウトテスト。残りは gcc-15 での LTX native block ビルド、protection、表示環境、素の upstream でも落ちる feather テスト。キューのレイアウトテスト 2 本は Tk 内で固まるので両側で deselect した（1 本は素の upstream で signal timeout を過ぎても止まらなかった）。CLI e2e は合格: BasicVSR++ の FP8 有無、torchcodec（設定タグ含む）、fMP4、RTX Super Res、SwiftVR distill / offline、SeedVR2、フレーム生成（[4.1](#41-フレーム生成)。2x の torchcodec エンコードと `jasna-framegen` も）、`--segments` の LUT 有無、GOP 途中カットの MP4 を VALI と PyAV で（各 122 フレーム）、`--ltx-crop-vsr` の両バックエンド（音声付き素材で音声 1276 パケットが全部残る）、`--ltx-trial` の overlap 17 と 33 と `rtx-super-res`、LTX の中断と再開。GPU テスト 21 件合格。LTX は trial 重みのみ。GUI はユーザーの目視確認に合格した（Simple / Advanced / Expert 表示の modi の行、A/B 比較、FP8 トグル）。このベースの Windows は未検証。

### `v0.12.1` ベース（2026-11-02 取り込み）

upstream は v0.12.1 をリリースした（`cf8a968c` から 437 コミット）。主要点: **LTX の RTX Super Res**（`b508fdab`。compose が拡大する window を ×2、GUI と auto split を含む）、**1-step LTX モデル**（`ltx-basic`、`LtxModelName` の `distilled1`）、VAE decoder の選択（full / half / max）と decoder カーネル融合（upstream の測定で LTX 2-step が 5090 で 0.11.3 比約 30 % 速い）、RTX 50 の INT8 prompt cross-attention、リリースごとのブランチでのモデル再配布、crossfade の先頭 9 フレームの修正、6 GB カード対応、範囲ジョブと auto split をまとめる `build_job_pipeline` / `SegmentJob`、`job_models` と `SessionConfig.model_path`、`max_gap` と `min_duration` を取る `scan_span` / `plan_video`（LTX の track の gap が `--max-detection-gap` に従う）、全フレームへのカラー LUT（frame writer から `apply_lut` が消え、LUT 指定の区間ジョブはコピー区間も再エンコード）、確信度の高い空ボックスを捨てる RF-DETR、stage 落ちでの全停止（`be0bd354`）、ストリーミングの LUT、ベンダーごとの `--batch-size` 既定、AMD（ROCm）対応、手動有効化の削除、`tests/factories.py` と共有 fixture へのテストスイートの書き直し。`safetensors>=0.6` が新規、VALI フォークの pin は `fc39271`（負の preroll seek。GOP 途中で切った MP4 向け）へ進んだ。

fork 側: modi の 145 コミットを `1242b947` に再生（`ee20d5fc` は skip、upstream の `be0bd354` が置き換える。upstream の旧設定パネルテスト用 fake の `c5e85a96` は空になった）、このフォーク自前の LTX window 鮮明化の 3 コミットは再生せず、docs と LTX 学習道具のコミットは cherry-pick した。衝突の大半はテストファイル（upstream 側を採用）で、ほかは `build_pipeline` の呼び出し（`build_job_pipeline` へ。modi のフレーム生成と video backend の引数も取る）、`jasna/trt/__init__.py`（upstream の関数内 `import tensorrt` をこのフォークの規約どおり `jasna.trt._backend` 経由に）、upstream の `cudagraphs` 引数の隣の FP8 upsample、`video_session_config`（upstream の LTX 二次復元の規則に modi のモデル上書き）、`docs/{en,ja}/cli.md` の行。新規コミットは 2 本: upstream の LTX super resolution の上の modi の鮮明化方針（[3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res)）と、API 追従（`FrameGenerationWriter`・framegen CLI の writer・torchcodec エンコーダの `FrameWriter` 契約、`--ltx-crop-vsr` の scan の `max_gap` / `min_duration`、オフライン FlashVSR 第 3 段の batch size）。**テスト**: upstream が書き直した・削除したファイルにあった modi のテストは、upstream の factories に載る modi 専用ファイル（`tests/test_*_modi.py`、`test_trt_rtx_utils.py`、`test_trt_rtx_runner.py`）へ移した。このベース以降、modi はテストをこの種のファイルにだけ足す。検証（Linux、RTX 5080、2026-11-02、VALI フォーク wheel `fc39271`）: 重みありの全テストを同じ deselect と timeout で素の v0.12.1 と比べ、modi 16 failed / 3884 passed / 46 errors、upstream 18 / 3187 / 46。失敗集合の差は表示に依存する Tk のレイアウトテストだけ（modi だけ 2 件、upstream だけ 4 件。modi だけの 2 件は素の upstream でも単独実行で落ちる）で、残りは protection、gcc-15 での native LTX block のビルド、表示環境。1 回目の実行では upstream の pipeline テストと TensorRT 無しの import テストに modi だけの失敗が出たが、modi の配線が原因だったので直した（native の reader / encoder クラスを video backend 層に渡す、`jasna.trt` の関数内で TensorRT を import する形に戻す）。CLI e2e 行列（23 ケース）は完走: FP8 あり・なしの BasicVSR++、torchcodec、fMP4、RTX Super Res、SwiftVR distill / offline、SeedVR2、RIFE と RTX のフレーム生成、LUT あり・なしの `--segments`（LUT がコピー区間にも乗る）、GOP 途中で切った MP4 の VALI と PyAV（各 122 フレーム）、`--ltx-crop-vsr` の両 backend、両 hop の `--ltx-trial`、`rtx-super-res` 付きの `--ltx-trial`（`deblur=low`、`512x512 -> 1024x1024`、profile 鍵 `decode free VRAM+rtx`）、LTX の中断（denoise 中の SIGINT）と再開、`jasna-framegen`、LTX + frame-gen の拒否。LTX の GPU テストも合格。ここでは LTX は trial 重みでしか動かないので、upstream の新しい LTX モデル、VAE のモード、実重みでの再開はこのフォークでは未検証。検証（Windows 11、RTX 5080、2026-11-03、VALI フォーク wheel `fc39271` をこの機械でビルド）: 全テストを同じ deselect で素の v0.12.1 と比べ、modi 17 failed / 3872 passed / 46 errors、upstream 17 / 3177 / 46 で、失敗集合は完全一致（protection、Linux 前提のテスト、表示環境、`cl` が PATH に無いための native LTX block のビルド）。CLI 12 ケース（BasicVSR++、RTX Super Res、SwiftVR distill、RTX のフレーム生成、LUT 付き `--segments`、GOP 途中カットの VALI と PyAV（各 122 フレーム）、`--ltx-crop-vsr rtx-super-res`、`--ltx-trial` とその `rtx-super-res` 付き、`--rtx-scale 4` の拒否、`jasna-framegen`）、LTX の中断（denoise 中の Ctrl-C）と再開、自前学習の LTX モデルでの素の実行と `rtx-super-res` 付きの実行（ユーザー目視合格）、GUI の LTX 二次復元（deblur none が low に写る）が合格。

### `v0.11.3` ベース（2026-10-22 取り込み）

upstream は v0.11.3 をリリースした（`b623466f` から 51 コミット、うち 9 は protection の pin 更新）。主要点: **LTX モデルが 2 つ増えた**（2-step の student が「標準画質」で既定になり CLI の `ltx` に、4-step の student が「良好画質」`ltx-4step` に、従来の `ltx` は `ltx-8step`「高画質」に、`ltx-undistilled` は「最高画質」のまま。`LtxModelName` に `distilled2` / `distilled4` が増え `LTX_DEFAULT_MODEL` は `distilled2`）、**LTX VAE の高速化**（window の decode を別 thread・別 stream で compose と重ね、encode の host バッファを再利用、decode 予算は GPU の総 VRAM から `segment_decode_budget(total_bytes)` で決め、プランは動画長に線形）、compose の所要見積りを crop メガピクセル単位で学習（`speed.Work.crop_megapixels`）し進捗バーが後退しない、**scene cut 検出が重複フレームを無視**（30 fps の 60 fps 化や 3:2 プルダウンで偽カットが出なくなる。こうした素材では BasicVSR++ のクリップ境界も変わる）、NVIDIA の `dilate_ellipse` を 61x61 畳み込みから厳密な行・列走査へ（同一画素、0.78 → 0.16 ms）、**PyAV の FFmpeg ログフックを切る**（途中で閉じたマルチスレッドのソフトウェアデコーダがデッドロックしない）、全 `av.open` に `metadata_errors="replace"`（UTF-8 でないタグを持つ動画が開ける）、VC-1 は VALI でなく FFmpeg の NVDEC hwaccel でデコード、デコーダがフレームバッチを書く前に呼び出し側の stream を待つ、ストリーミングの修正（throttle 停止、非 AAC 音声をブラウザ向けに再エンコード、最終セグメントの配信）、GUI の停止確認と処理中ウィンドウを閉じるときの確認、ZFS を対応ディスク形式に追加、LTX の所要時間表を標準画質基準に更新。`protection` のポインタは `c084d22e` から `f700c41f` へ（当方では従来どおり未初期化）。

fork 側: modi の 139 コミットを `cf8a968c` の上に 1 回で再生した。衝突はバージョン行 2 箇所、`session_config.py`（modi の `seedvr2` と新しい `LtxModelName` が隣接）、`tests/test_blending.py`（modi がテストを追記した位置で upstream がモック名を `conv` から `scan` へ改名）、`docs/{en,ja}/cli.md` の `--restoration-model-name` 行。追従は 1 件: 本フォークが足した 3 箇所の `av.open`（`ltx/refine.py`、`media/torchcodec_encoder.py`、`benchmark/fp8_upsample_ab.py`）を upstream と同じ `metadata_errors="replace"` で開くようにし、upstream のテスト factory の非 UTF-8 サンプルでテストを追加した。エンジンの再コンパイルも VALI の再ビルドも venv の変更も不要。検証（Linux、RTX 5080、2026-10-22）: モデル重みのある checkout での全テストを、同じ deselect と timeout で素の upstream `cf8a968c` と比較し（今回は両側とも重みあり）、失敗は全く同じ 125 件（protection、gcc-15 での native LTX ビルド、表示環境）。10 秒のテストクリップで modi 機能の CLI 実走が全て完走（BasicVSR++ の FP8 あり/なし、torchcodec、fMP4、RTX Super Res、SwiftVR distill、SwiftVR offline、SeedVR2、RIFE と RTX のフレーム生成、`--segments`、30 秒プローブ素材での `--ltx-crop-vsr swiftvr-distill`（既定 hop で 9 window）、両方の hop での `--ltx-trial`（103 秒と 68 秒）、LTX + frame-gen の拒否）。`--ltx-crop-vsr` の GPU テスト合格。

### `v0.11.2` ベース（2026-10-18 取り込み）

upstream は v0.11.2 をリリースした（`2fc3e899` から 23 コミット、うち 13 は protection の pin 更新）。主要点: **LTX の less-overlap モード**（`--experimental-ltx-less-overlap`、既定 ON。121 フレームの window の送り幅が 88 から 104 になり、隣接 window が共有する latent は 4 枚から 2 枚、長い track では window 数が約 13% 減る。`--no-experimental-ltx-less-overlap` で v0.11.1 の出力に戻る。`SessionConfig.ltx_window_hop` が必須フィールドとして増え、`plan_video()` が `window_hop` を取る）、**LTX ストリーム重みの正確なサイズでの page-lock**（torch の 2 の冪に切り上げる pinned allocator をやめて `cuMemHostRegister` を直接使う。Windows は `RAM/2 − 2 GiB` の予算内で page-lock し、超えた分は警告を出して pageable RAM で続行するので、8 GB GPU + 16 GB RAM でも LTX が load できる）、**comfy-kitchen 0.2.38**（vendored SageAttention を再取り込み。カーネルの変更は SM 8.9 未満のみで、Ada 以降は bit 一致）、起動時の **HDD インストール警告**（Linux は sysfs の `rotational`、Windows は `IOCTL_STORAGE_QUERY_PROPERTY`。判定できないときは黙る）、INT8 attention のロード失敗理由の表示（#510）、LTX worker の停止タイムアウトでなく本当の失敗を報告（#513、protection）、README と About からの「JAV」の削除、activation における「新しい PC」の定義。`protection` のポインタは `64f4a12c` から `c084d22e` へ（当方では従来どおり未初期化）。

fork 側: modi の 134 コミットを `b623466f` の上に 1 回で再生した。衝突はバージョン行 2 箇所と `gui/video_session.py` の import ブロック（modi が並べ替えた import の隣に upstream が `window_hop` の import を追加）だけ。追従は 2 箇所: `--ltx-crop-vsr` の scan は upstream の `scan_span` を呼び、これが `window_hop` を必須にしたので、`scan_source()` / `run_refine()` が hop を受け取り、pipeline が `SessionConfig.ltx_window_hop` を渡す（GPU 専用の CLI テストで発覚。転送を固定する CPU テストを追加）。`tests/test_ltx_refine.py` の plan は `window_hop=WINDOW_HOP`（88）で作り、期待値を変えない。したがって refine はコマンドラインで選んだ hop に従う（`0.12.4+modi` の `ltx_crop_vsr.md` 参照）。エンジンの再コンパイルも VALI の再ビルドも不要で、venv は `comfy-kitchen` を 0.2.36 から 0.2.38 に上げるだけ。検証（Linux、RTX 5080、2026-10-18）: モデル重みのある checkout での全テストを、同じ deselect と timeout で素の upstream `b623466f` と比較し、失敗は upstream と同じ箇所だけ（protection、gcc-15 での native LTX ビルド、表示環境、ultralytics）。10 秒のテストクリップで modi 機能の CLI 実走（BasicVSR++ の FP8 あり/なし、torchcodec、fMP4、RTX Super Res、SwiftVR distill、SwiftVR offline、SeedVR2、RIFE と RTX のフレーム生成、`--segments`、30 秒プローブ素材での `--ltx-crop-vsr swiftvr-distill`、両方の hop での `--ltx-trial`、LTX + frame-gen の拒否）。HDD 判定は本機（NVMe）で False。`comfy-kitchen` 0.2.38 を既存 venv に入れ、kitchen 関連テスト合格。既知の罠: `model_weights/` の**無い** checkout で全テストを流すと `tests/test_fp8_upsample.py::test_fp8_forward_parity_small` で pytest プロセスごと abort する（`cudnn.create_handle()` が abort、exit 134）。v0.11.1 ベースでも同じで新規ではなく、単体では再現しない。

### `v0.11.1` ベース（2026-10-16 取り込み）

upstream は v0.11.0 と v0.11.1 をリリースした（v0.10.0 から 382 コミット）。主要点: **LTX-2.5 拡散復元モデル**（`--restoration-model-name ltx` / `ltx-undistilled`。scan・prepare・denoise・compose の 4 パス、ライセンス推論は worker プロセス、comfy-kitchen の INT8 SageAttention を vendored した native C++/CUDA transformer block（SM 7.5〜12.0 で qualified）、`--ltx-fast`、`--ltx-large-canvas`、`--ltx-seed`、`--ltx-trial`、`--ltx-auto-split`、区間エディターの range 単位のモデルと seed、「大きなモザイクだけ LTX」、GUI からのモデルダウンロード（hf-mirror フォールバック）、残り時間の学習型 speed profile）、**支援者の有効化フロー更新**と**クラウド GPU ガイド**（RunPod、Vast、Docker）、中国向け閑魚の販売者、**README の「はじめに / 上級者向け」分割**と en/ja/zh 全ユーザードキュメントのやさしい英語への書き直し、韓国語・タイ語訳の完成、そして LTX 前の**コアリファクタの波**: `SessionConfig` 全フィールド必須化と `Pipeline` のそこからの構築、`run_restoration_pass()` の一本化、`NvidiaVideoReader/Encoder` → `VideoReader/Encoder`、パッケージ再エクスポートと遅延 alias の廃止、デコードバックエンドの `JASNA_DECODE_BACKEND` 一本化、BasicVSR++ のエンジンコンパイルを `basicvsrpp_sub_engines` へ統合、GUI の worker コールバックをメインスレッドの poller 経由に、区間エディターのセクション分割、v0.8.0 プリセット移行の削除。メディア修正: VC-1 WMV のタイムスタンプ、AAC の二重 ADTS ヘッダ、`hvc1`/`hev1` タグ、DTS の nudging、コンテナが収容できない音声の再エンコード、VALI のスリープ中ディスク待ち。ビルド: torch 2.12.1 / torchvision 0.27.1、フォークビルドでなく PyPI の PyAV 18.1.0、ROCm 10.0、`comfy-kitchen==0.2.36`（`--ltx-trial` にも必須）、`ultralytics>=8.4.96`（onnxruntime 無しの YOLO export、Windows の安全なチェックポイント読み込み）。ほか post-export 修正（Windows のプレースホルダ引用、Linux の `systemctl poweroff`）、Windows の CJK/タイ語 UI フォント、ログパネルの上限、キューのページング。

fork 側: リベースは 2 段階で、段階 1 は `19af9ed`（リファクタの波の末尾。タグ `modi-v0111-stage1`）、段階 2 は `2fc3e899` へ、modi の 118 コミットを再生した。upstream が LTX 期に書き直したファイル（main、session config/factory、GUI の session/processor、locales、tests）は最後に 1 回の 3-way merge で仕上げた。適合: modi の `run_restoration_pass` 抽出は upstream の `b0e5e5c` のために **drop**。stage 例外ハングの修正は upstream の `_run_pass` 上に再実装。**SeedVR2 を upstream の復元モデル選択に統合**（`CLI_RESTORATION_MODELS`、`_DEFAULT_RESTORATION_MODELS` の既定 LoRA、`provide_restoration_models` が BasicVSR++ のスロットに構築）。`AppSettings.restoration_model` は upstream のモデル選択になり、modi プレーヤーのチェックポイント stem は `restoration_checkpoint` へ移動しプリセットを移行。フレーム生成は CLI では LTX と併用拒否、GUI では LTX ジョブでスキップ。エンジン off は `compile_basicvsrpp=False` 経由に（`disable_basicvsrpp_tensorrt` kwarg は廃止）。upstream の改名に追随（`UnsupportedVideoError`、`frame_image`、`default_restoration_model_path(model_name)`、`SegmentEditorState` の新必須フィールド）。`fp8_upsample_ab` は PSNR/SSIM をローカルで計算（vendored mmagic の metric モジュールが削除されたため）。`nvidia-vfx 0.2.0.0` を upstream の `comfy-kitchen` の隣に固定。`.md` の衝突は upstream 側を採ったため、共有ドキュメントへの modi 追記（`cli.md` の行、`gui.md` のプレーヤー注記、`models.md` の RTX 注記、en/zh の `segments.md` の A/B 節）は本書の再構成と同時に再追加した。検証（Linux、RTX 5080）: 同じ deselect と timeout で素の upstream と比較した full suite は modi 3442 passed / 45 failed / 86 errors、upstream 2827 / 41 / 86 で、残る失敗はすべて upstream でも失敗する（protection 依存、native block のビルド、表示環境、ultralytics 版）。modi 機能の e2e CLI 実走は完走し、見つかった 1 件は `worker_env.py` として修正（[6](#6-このブランチで保持しているバグ修正)）。venv は torch 2.12.1 / torchvision 0.27.1 / ultralytics 8.4.178 へ更新。VALI フォーク wheel は Kruk2 upstream/main `0e5c01e`（4.8.8 + ASF/VC-1 タイムスタンプ修正 + decoder-open の GIL 解放）で再ビルドし、両デコードパスが VALI を通り出力は PyAV-hw と md5 一致。エンジンの再コンパイルは不要（エンジン層は無変更）。検証（Windows 11、RTX 5060 Ti、2026-10-16）: full suite は modi 3449 passed / 40 failed / 86 errors、素の upstream 2798 / 38 / 86 で、modi だけの失敗はテスト側の不備 2 件（`ltx_crop_vsr` 属性を欠く Pipeline の組み立てと、子プロセスへ漏れた `JASNA_MAIN_PID`）だったので修正した。VALI フォーク wheel `0e5c01e` は Windows でもビルドでき、両デコードパスの出力は md5 一致、既存の `.win` エンジンはそのまま使われた。modi 機能の CLI 実走 15 系統、`--ltx-crop-vsr` 4 本、GUI（v0.10.0 期プリセットの移行を含む）が合格。外部 worker（SwiftVR、FlashVSR、SeedVR2）の起動に DLL の問題はなく、`worker_env.py` の Windows 版の対策は不要だった。

### `v0.10.0` ベース（2026-08-13 取り込み）

上流 v0.10.0 の主要点: **VLC ベースの復元動画プレイヤー**（`gui/video_player.py` / `gui/raw_player.py` 新設。出力ファイルを作らず復元フレームを全画面再生・シーク。`python-vlc==3.0.21203` がコア依存に追加され、音声再生には 64bit の libVLC 3 = VLC 本体が別途必要。音声なし素材は VLC なしでも SoftwareClock で再生可）、キューの右クリック操作、**動画単位の post-export コマンド**（`--post-export-video-command`、`{input}`/`{output}` 等のプレースホルダ）、**CQ 値のリテラル化**（`media/encoder_quality.py` 新設、`--cq` フラグ、ソース連動ビットレート上限は低ビットレート素材で低 CQ を頭打ちにする仕様）、**章・字幕・データストリームの保存**（`media/container_utils.py` 新設、`_setup_audio` 系は `_setup_source_streams` 系にリネーム）、**`JASNA_DECODE_BACKEND` 環境変数**（`auto`/`vali`/`pyav-hw`/`pyav-sw`。modi の `--video-backend` の下位層で、`native` 選択時にこの連鎖が働く直交レイヤ）、フレームレートの**近接ロック retarget**（±0.5%、59.94fps → 29.97fps を実測確認）、streaming writer 再起動のデッドロック修正、TVAI denoise オプション、AMD 対応強化（AMF smart rendering 等）。**エンジン系（`trt/`、`mosaic/`、restorer の TRT 系）と GPU スタックのピンは無変更**で、既存エンジンキャッシュはそのまま有効。modi 側の適合: `nvidia-rtx` extra の `python_vali` ピンを上流 `nvidia` extra と同じ 4.8.8 に統一。ここで見つかった既知の未対応（どちらの機能も `0.13.0+modi` で外したので、今は該当しない）: torchcodec エンコーダは字幕・データストリームを脱落させ CQ 既定 25 のまま、オフライン FlashVSR は動画単位の `--post-export-video-command` を実行しない。

### `v0.9.1` ベース（2026-07-30 取り込み）

上流は v0.9.0 と v0.9.1 を連続リリースした（計 88 コミット）。主要点: **rfdetr-v6 世代の検出器**（デフォルト `rfdetr-v6` @576px/閾値 0.35、4K 向け `rfdetr-v6-large`、VR 向け `rfdetr-vr-v1` + スタジオ別ルーティング）と **dynamic-batch TensorRT エンジン**（`.bs1-N` 命名。固定バッチ機は `TrtRunner` 内で self-pad）、**VR 投影の全面再設計**（新設 `vr_projection.py` によるモザイク領域単位の raw/fisheye/gnomonic conditioning。全フレーム fisheye warp は消滅）、**CUDA カーネル融合 4 種**（RGB→NV12/P010、bilateral denoise、`.cube` LUT、検出前処理。ビルド済み `.fatbin` を同梱）、**VALI NVDEC デコードバックエンドの復活**（VALI → PyAV-hw → PyAV-sw のエスカレーション。Kruk2 氏の corruption-tolerant な `python_vali` フォーク wheel が前提で、素の PyPI wheel では PyAV にフォールバック）、**`--sharpen`**（エンコード前 CAS）、**`--scene-detection`**、ソース連動の**ビットレート上限**、pts 単調クランプ、そして**本フォークの提案（[#244](https://github.com/Kruk2/jasna/issues/244)）から採用された `--fmp4` と StreamingEncoder の broken-pipe 修正**（upstream `cda1068`/`229403f`）。v0.9.1 ではさらに **preprocess/upsample sub-engines の固定バッチ化**（`preprocess_b60` / `upsample_dyn_b30`。`--max-clip-size` 変更での再コンパイルが不要になり、ベース VRAM は解像度に応じて 1.5〜3.5GB 減）、**loop body の CUDA graphs 既定 ON**（kill switch `JASNA_TRT_CUDAGRAPHS=0`）、色変換のゼロアロケーション化（`media/yuv_scratch.py`）、Windows 静的 DPI scaling（`customtkinter==6.0.0` 固定）。本フォーク側では 3 系統を**上流実装採用のため drop**（付録 A）: fmp4 実装一式 + streaming 修正、TRT 静的 shape bind / YOLO チャンク分割の OOB 修正、VR fisheye の mask 合成ゴースト修正。適合対応: `--video-backend` は上流のデコード連鎖の**上位層**として再定義（`native` = 上流の VALI→PyAV エスカレーション。`torchcodec` は従来どおり）、`make_video_encoder` は `--sharpen`/`--fmp4` をパススルー（torchcodec エンコーダでは CAS を適格性ゲート、fmp4 を警告）、**`--fp8-recon` は固定バッチ upsample 前提に再構成**（cuDNN グラフのバケットはクリップサイズでなく固定 `UPSAMPLE_BATCH=30` 上限に）。当時は PyAV wheel を PyAV main から再ビルドする必要があった（エンコーダが `CudaContext(cuda_stream=...)` で CUDA stream を渡すため。後に PyPI 18.1.0 で不要化）。TRT エンジンは初回に全再コンパイル。

### `d7a99bd` ベース（2026-07-23 取り込み）

上流は 4 つの構造リファクタを行った: ①**ドキュメントの per-language 化**（`docs/{en,ja,zh}/` にトピック別ファイル、README から旧セクションを移設）、②**GUI ロケールの言語別分割**（`gui/locales/{en,zh,ja,ko,th}.py`）と **CLI ヘルプ共有テーブル**（`jasna/cli_help.py`、GUI ツールチップが参照）、③**CLI/GUI 共通の composition root**（`session_config.py` / `session_factory.py`）、④**SettingsPanel のセクションモジュール分割**（`gui/settings_sections/`）。加えて **VR 空間メタデータ注入の削除**（`media/spatial_metadata.py` ごと撤去。本フォークは追従し、旧 `--mp4-fast-start` の VR180 フォールバックも不要化）、vendored mmagic の inference-only 化、`patch_frozen_torch` のエントリポイント移動、**時間方向の検出フィルタ**（`--max-detection-gap` / `--min-detection-duration`）、RTX Super-Res の入力サイズ設定、AV1 の NVDEC デコード修正、セグメント用ワーキングディレクトリ設定。本フォークの対応: **`--mp4-fast-start` を `--fmp4` に改名**（後方互換なし。preset キーも `fmp4`）。NVENC 非対応オプションの黙殺修正は upstream `af9374b` に取り込まれたため **drop**。modi の GUI 追加（フレーム生成、動画バックエンド、FP8、fmp4）はセクションモジュールへ移植し、flashvsr-inline は `SessionConfig` 拡張 + `session_factory._build_secondary_restorer` 分岐として、フレーム生成/動画バックエンドは `build_pipeline` のパススルー引数として composition root に載せ替えた。modi 独自ドキュメントも `docs/{en,ja}/` の小文字トピック名へ再配置（zh 版は作らない）。

### `v0.8.1` ベース（2026-07-19 取り込み）

上流は **AMD ROCm 対応（実験的、Linux）** を追加した: `jasna/accelerator.py`（vendor/capabilities 判定）、検出の onnxruntime-migraphx 実行（`mosaic/migraphx_runner.py`）、AMF ハードウェアデコード/エンコード、ROCm 向け cumsum ベース box blur（`_prefix_box_blur`）。それに伴い **pyproject の依存が extras に分割**され（`nvidia` = torch cu130 + TensorRT + nvidia-vfx / `amd` = torch + migraphx）、ソース実行の dev インストールは `uv pip install -e .[dev,nvidia]` になった。`requires-python` は **>=3.12** に緩和。本フォークが報告した **NVENC 入力ピッチ整列バグ（[Kruk2/jasna#230](https://github.com/Kruk2/jasna/issues/230)）は upstream `bb6e36e` で修正**され、Linux ドライバ最小 580 化も upstream `041eded` が実装したため、対応するローカル 2 コミットは**このリベースで drop し upstream 版を採用**した（付録 A）。ほか GUI 区間プレビューの HiDPI 修正（#229）、リリースビルド整備（分割 Linux アーカイブ、libnvJitLink.so.13 同梱、Windows AMD リリース）。

### `v0.8.0` ベース（2026-07-18 取り込み）

上流はメディア層を **PyAV（NVDEC/NVENC）へ全面移行**し（`python_vali` / `PyNvVideoCodec` をランタイムから撤去、**mkvmerge 依存も削除**）、**AV1/H264 エンコード**・**BT.601/709/2020 × full/limited × 8/10-bit** の色空間/ビット深度対応・**ソフトウェアデコードフォールバック**・**アナモルフィック（SAR）対応**を実装した。さらに**区間エディター + スマートレンダリング**（`--segments`）、**復元プレビュー再生**、**マスク提案エディタ**（明示的な Submit 時のみ、フレーム+マスクを暗号化して上流の Cloudflare Worker へ送信）、**VR180 復元**（`--vr-mode`）、**高 FPS リターゲット**（`--retarget-high-fps`、60→30 間引き）、多数の Linux GUI 修正が入った。ドライバ要件は Windows 610+ / Linux 580+。ここで初めてリベース方針を明文化: **重複機能は upstream 優先**。本フォークの「柔軟な出力」は upstream 実装に全面置換して drop（`--bit-depth` フラグも廃止。付録 A）、torchcodec バックエンドは新メディア層に合わせて意味論を再定義した。

### `v0.7.2` ベース（2026-06-18 取り込み）

**ベースを `v0.7.2` へ更新。** 以下のコミット別の突き合わせ記録は当初の `v0.6.2` 期リベース向けに書かれたものだが、それらの upstream 修正（デコーダ stream 同期、分離畳み込み、validate-model-name、onnx export、trt load）は現在のベースにも引き継がれており（upstream は v0.7.0 リリース時に `main` を force-push して SHA を書き換えたが、機能は維持）、収束関係は今も成立する。`v0.7.1` ベースで既に入っていたのは upstream の **サポーター向けモデル**（SD 1.5 画像復元、unet-4x）とモデル暗号化/Nuitka 周りで、本フォークはそのコードを **inert（動作しない形）** のまま同梱する（[1](#1-この公開ビルドの範囲)）。ビルドは upstream に合わせて PyInstaller から Nuitka へ移行したが、パッケージングツールは非公開のため、公開での利用経路はソースからの実行。

**新規分:** 上流の**エクスポート後アクション**（`--post-export-action shutdown|command`, `--post-export-command`）、**検出モデルレジストリ / モデルファクトリ**（`jasna/mosaic/detection_registry.py`）、**出力パターン**のファイル名テンプレート（`--output-pattern "{original}_restored.mp4"`）、CLI/GUI のフォルダ処理改善（画像+動画を合算した `[i/N]` カウンタ）、起動時間の最適化（`restorer/__init__.py` の遅延 import）、GUI/Windows 修正。サポーターの `jasna/protection` サブモジュールのポインタも追従（公開フォークでは空のまま）。modi 独自の CLI フォルダ毎ファイルバナーは上流に**吸収された**（`2f3a87e`）ため drop（付録 A）。

### `v0.6.2` 期の突き合わせ（初期リベース）

upstream に取り込まれていた変更はこのリベースで drop した: **分離畳み込みブラー**（upstream `f8c4048`）、**torch 2.12 スタック**、そして `v0.6.2` で新たに入った **issue #2 のカクつきを直すデコーダの stream 同期**（`cf33bcf`「sync decoder cuda stream」）。これにより、本ブランチ独自のデコーダ同期バリアと opt-in の `--decoder nvdec` バックエンドは**冗長になったため削除**し、別系統の一次復元のバッファ保持修正のみを残した（[6](#6-このブランチで保持しているバグ修正)）。**BT.601 カラースペース**も upstream が独自実装したため突き合わせ済み。upstream `v0.6.2` は **HAGS チェックを削除**し、**`onnx` を依存に追加**している。

`v0.6.2` 後の upstream 3 コミット（2026-06-09 取込）も同様に突き合わせ済み: `b55b501`「validate model name」は modi 未改変ファイルのためそのまま取込。`5b3ca34`「ultralytics onnx export fix」（`CUDA_VISIBLE_DEVICES` の退避/復元）は本ブランチの YOLO CPU export 修正と収束。upstream の退避/復元を採用しつつ、frozen build 対策の `half=False, device="cpu"` は本ブランチ側を維持。`6545b78`「linux trt load fix」（nvvfx より先に pip `tensorrt_libs` をプリロード）は本ブランチの既存修正と収束。関数名は upstream の `_preload_tensorrt_runtime` を採用し、実装は本ブランチの防御版を維持。upstream 追加のテストは両ファイルとも modi 実装に対してそのまま通る。

---

## 付録 C: `0.12.4+modi` からの統廃合

`0.13.0+modi` では、v0.13.0 へのリベースと同時にフォークの機能を整理しました。使う機会が減った機能と、upstream の機能と重なる機能を外し、残す機能の保守に絞るためです。外した機能のコード、テスト、ドキュメントは、タグ `modi-v0124-final` に残っています。

### C.1 外した機能

| 外した機能 | 旧オプション | 理由 | 代わり |
| --- | --- | --- | --- |
| SeedVR2 + LoRA 一次復元 | `--restoration-model-name seedvr2`、`--seedvr2-*` | 使う機会が減った（LTX の重みが使えるようになった） | LTX モデル（kukkiri の重み。[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）。SeedVR2 そのものが必要なら旧版にとどまる |
| FlashVSR 二次復元（オフライン 3 段、inline） | `--secondary-restoration flashvsr` / `flashvsr-inline`、`--flashvsr-*` | 使う機会が減った。同じ役割の SwiftVR のほうが速い | `--secondary-restoration swiftvr-inline`（[3.1](#31-swiftvr-二次復元)） |
| SwiftVR のオフライン 3 段 | `--secondary-restoration swiftvr`、`--swiftvr-bundle-dir`、`--swiftvr-keep-bundle` | FlashVSR のオフライン実行部を共用していた | `swiftvr-inline`。12 GB 級の GPU や FP8 非対応の GPU でオフライン 3 段が必要なら旧版にとどまる |
| LTX 出力の鮮明化（2 パス） | `--ltx-crop-vsr swiftvr` / `swiftvr-distill` / `rtx-super-res` | kukkiri の重みで LTX を直接実行できるようになり、使う機会がほぼ無くなった | LTX ジョブの `--secondary-restoration rtx-super-res` / `swiftvr-inline` / `swiftvr-distill` / `relayvsr`（1 パス。[3.3](#33-ltx-の-window-の鮮明化--secondary-restoration-rtx-super-res)、[3.4](#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)）。公式リリースが復元した動画を後から鮮明化する用途には代わりが無い |
| torchcodec 動画バックエンド | `--video-backend`、`--video-decode-backend`、`--video-encode-backend` | LTX で明確な利点が無い | 既定のバックエンド（VALI / PyAV）。オプションは指定するとエラーになる |
| cuDNN FP8 の upsample バックエンド | `--fp8-recon` / `--no-fp8-recon` | 保守する経路を減らす | BasicVSR++ は TensorRT 経路だけで動く。ピーク VRAM は FP8 より 0.9〜1.7 GB 多い |
| TensorRT-RTX フレーバー | `nvidia-rtx` extra | 保守する経路を減らす（標準 TensorRT より検出が遅かった） | 標準 TensorRT（`nvidia` extra）。`model_weights/` の `.rtx` 付きのエンジンは使われないので削除してよい |
| A/B モデル比較 | 区間エディターの **A/B 比較…** | 独自実装をやめる | upstream の復元プレビュー。モデルの比較は設定を変えて 2 回処理する |
| 動画プレーヤーの復元チェックポイント選択 | プレーヤーの設定カード | 使っていない | プレーヤーは既定の BasicVSR++ 重みを使う。別の重みは CLI の `--restoration-model-path` で |
| 後処理 CLI | `jasna-postprocess`（旧 `jasna-framegen`） | upstream の `--restoration-model-name none` と重なる | [C.2](#c2-旧コマンドとの対応) |
| `--upscale-height 720` の独自追加 | `--upscale-height 720` | upstream が 480〜4320 の偶数を受け付ける | そのまま `--upscale-height 720`（CLI） |

残した機能は [2. 機能一覧](#2-機能一覧) のとおりです。

### C.2 旧コマンドとの対応

| `0.12.4+modi` | `0.13.0+modi` |
| --- | --- |
| `jasna-postprocess --input A --output B --upscale rtx-super-res --upscale-height 2160` | `jasna --input A --output B --restoration-model-name none --upscale rtx-super-res --upscale-height 2160` |
| `jasna-postprocess --input A --output B --upscale swiftvr --swiftvr-repo R` | `jasna --input A --output B --restoration-model-name none --upscale swiftvr --swiftvr-repo R` |
| `jasna-postprocess --input A --output B --upscale relayvsr --relayvsr-repo R` | `jasna --input A --output B --restoration-model-name none --upscale relayvsr --relayvsr-repo R` |
| `jasna-postprocess --input A --output B --frame-generation 2x` | `jasna --input A --output B --restoration-model-name none --frame-generation 2x --frame-generation-backend rife`（本体のバックエンドの既定は `rtx`。旧コマンドの既定は `rife` だった） |
| 復元 → `--ltx-crop-vsr swiftvr` の 2 パス（LTX が動く環境） | `jasna ... --restoration-model-name ltx --secondary-restoration swiftvr-inline --swiftvr-repo R`（1 パス） |
| `--secondary-restoration flashvsr-inline --flashvsr-repo F` | `--secondary-restoration swiftvr-inline --swiftvr-repo R` |
| `--secondary-restoration swiftvr`（オフライン 3 段） | `--secondary-restoration swiftvr-inline` |
| `--video-backend ...`、`--fp8-recon` | 指定を外す |
| `uv pip install -e .[dev,nvidia-rtx]` | `uv pip install -e .[dev,nvidia]` |

`--restoration-model-name none` は本体の出力設定をそのまま使うので、`jasna-postprocess` には無かった LUT、シャープ、フレームレートの変換も使えます。

### C.3 既定の動作の変化

更新すると、同じコマンドでも結果が変わる点です。最初の 4 つは upstream v0.13.0 の変更、残りはこのフォークの変更です。

- **`--ltx-auto-split`**: 値はしきい値の整数になり（`0` で無効）、区間を別ジョブに分ける代わりに、同じ LTX ジョブの中で小さなモザイクを BasicVSR++ へ回します。回されたモザイクには二次復元が掛かりません。
- **`--retarget-high-fps`**: `auto` / `on` / `off` の 3 値になり、既定の `auto` は LTX のときだけ 60 fps の動画を 30 fps にします。元のレートを保つには `--retarget-high-fps off` を付けます。
- **LTX のモデルと出力**: リリース版のモデルが更新され、全 window が同じノイズ seed を使い、短い track には短い window が割り当てられます。`0.12.4+modi` の出力とはビット単位で一致しません。保存済みの LTX の進行状況は引き継がれません。
- **kukkiri の変換済みフォルダー**: transformer のファイル名を `alpha1` から `alpha2` に改名します（[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）。
- **LTX の window の描き直し（`swiftvr-inline` / `swiftvr-distill` / `relayvsr`）と `--ltx-auto-split`**: 併用を起動時に拒否します。`0.12.4+modi` では、auto split の BasicVSR++ 区間にだけ二次復元を掛ける形で通していました。
- **LTX ジョブの `--rtx-scale 4`**: `--ltx-auto-split` の有無によらず拒否します。
- **`swiftvr-inline` の VRAM**: FP8 の自動有効化が無くなり、jasna 側のピークが 0.9〜1.7 GB 増えます。16 GB の上限に近い構成（scale 4、1080p 以上）は VRAM 不足になる可能性があります。その場合は `--swiftvr-scale 2` を使います。
- **TensorRT エンジン**: 標準 TensorRT のエンジンの名前は変わらないので、再コンパイルは起きません。

### C.4 `0.12.4+modi` にとどまる

次のどれかを使っている場合は、更新せずに `0.12.4+modi` を使い続けてください。

- SeedVR2 一次復元、FlashVSR 二次復元、SwiftVR のオフライン 3 段
- `--ltx-crop-vsr`（公式リリースが復元した動画の鮮明化を含む）
- torchcodec バックエンド、`--fp8-recon`、TensorRT-RTX フレーバー
- 区間エディターの A/B モデル比較、プレーヤーの復元チェックポイント選択

```bash
git fetch origin --tags
git checkout modi-v0124-final
```

このタグは `0.12.4+modi` の最後の状態（upstream v0.12.4 ベース）です。セットアップと各機能の使い方は、そのタグの `docs/` にあるビルドガイドと各ドキュメントに従います。venv は `0.12.4+modi` のもの（`av==18.1.0`、`opencv-python` 4 系）をそのまま使い、`0.13.0+modi` 用に更新した venv とは共用しないでください。このタグには今後の修正と upstream の更新は入りません。

両方を使い分けたい場合は、`git worktree add ../jasna-0124 modi-v0124-final` で別のディレクトリに取り出し、そちらに専用の venv を作ります。`model_weights/` は `JASNA_MODEL_WEIGHTS_DIR` で共有できます。

---

## 付録 D: `0.13.0+modi` からの変化

`0.13.1+modi` は upstream v0.13.1 へのリベースで、フォークの機能は外していません。更新すると、同じコマンドや設定でも結果が変わる点をまとめます。`0.13.1+modi` から先の変化は[付録 E](#付録-e-0131modi-からの変化)です。更新の手順はビルドガイドの 9.6 節（[Linux](building_linux.md#96-0130modi-から更新する)、[Windows](building_windows.md#96-0130modi-から更新する)）にあります。

### D.1 upstream v0.13.1 による変化

- **`--ltx-auto-split` が既定で有効（9）**: LTX のジョブで、動画の高さの 9 % 未満のモザイクは BasicVSR++ が復元します（1080p より高い動画は 1080p として数えます）。回されたモザイクには二次復元が掛かりません。`0.13.0+modi` と同じく全部のモザイクを LTX で復元するには `--ltx-auto-split 0` を付けます。GUI では「大きなモザイクだけ LTX」の設定です。
- **`--ltx-previous-models` の廃止**: 指定すると `unrecognized arguments` で止まります。旧名（`alpha1`）のファイルを読むには、モデル名 `--restoration-model-name ltx-v1`（2-step）か `ltx-4step-v1`（4-step）を使います。GUI では、Expert 表示のモデルの一覧にある「v1」付きのモデルです。kukkiri の変換済みフォルダーを `alpha2` に改名してあれば、何も変える必要はありません。
- **mmengine**: 依存から外れました。テンソルだけの通常の BasicVSR++ の重みはそのまま読めます。トレーナーが保存した checkpoint を読む場合だけ、mmengine を自分で入れます（[6](#6-このブランチで保持しているバグ修正)）。Lada の当初のリリースにあった 287 MB の full 版（`lada_mosaic_restoration_model_generic_v1.2.pth`）もこの形式です。これを既定のファイルとして置いている場合、既存の venv は mmengine が残っているので動き続けますが、venv を作り直すと既定の実行が止まります。mmengine を入れるか、78 MB の通常版に置き換えてください。
- **LTX ジョブの `--temporal-overlap`**: 既定以外の値を付けると、効果が無いという警告が出ます（実行は続きます）。
- **`--restoration-model-name none` だけの実行**: `0.13.0+modi` では「することが無い」というエラーで終了していましたが、動画を再エンコードするようになりました。
- **LTX の native block**: ソースが変わりました。Linux は次の LTX の実行で自動的にビルドし直します。Windows で `scripts/build_ltx_native.py` を使っていた場合は、もう一度実行します。
- **中断した LTX ジョブの再開**: `0.13.0+modi` が保存した進行状況（`.<出力名>.jasna-resume`）は使えません。保存分には版と設定の指紋が入っていて、`0.13.1+modi` はそれが合わないと `Saved progress no longer matches the input, settings or app version` を出します。端末では、保存分を捨てて最初からやり直すかを尋ねます。スクリプトやリダイレクトでの実行はエラーで止まるので、フォルダーを消してからやり直します（Linux で、kukkiri の重みのジョブを `0.13.0+modi` の denoise 中に止めて確認。`--ltx-auto-split 0` を付けても同じ）。更新の前に、中断中のジョブは終わらせておくことを勧めます。同じ版の中での中断と再開は従来どおり動きます。
- **出力**: BasicVSR++ の出力は `0.13.0+modi` とビット単位で一致します（Linux、RTX 5080 で、素の復元、`rtx-super-res`、`swiftvr-distill`、RTX フレーム生成、`--upscale rtx-super-res`、`--segments` の 6 構成を全フレーム比較）。LTX の出力は一致しません。kukkiri の重みの 480p の素材（890 フレーム、`swiftvr-distill` と `relayvsr` の描き直し付き）で、`0.13.0+modi` との差は輝度の PSNR で平均 42 dB 前後でした。同じ版で同じコマンドを 2 回実行したときの差は 46〜50 dB です。
- **追加された機能**（このフォークでもそのまま使えます）: `--segments auto`（モザイクのある場面だけを復元する）、`--split-encode`（複数の NVENC エンコーダに分けてエンコードする）、ジョブ開始時のメモリ計画のログ、Linux ARM64（DGX Spark）。

### D.2 このフォークの変化

- **LTX の window の描き直し（`swiftvr-inline` / `swiftvr-distill` / `relayvsr`）**: `--ltx-auto-split` の指定が無ければ自動で 0 にし、その旨を 1 行表示します。`0.13.0+modi` のコマンドはそのまま動きます。0 より大きい値を明示するとエラーになる点は変わりません（[3.4](#34-ltx-の-window-を描き直す二次復元swiftvr-inline--swiftvr-distill--relayvsr)）。
- **`alpha1` の名前のままの kukkiri のフォルダー**: エラーの案内が、改名か `--restoration-model-name ltx-v1` になりました（[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）。
- **kukkiri の `kiyo-ltx-v1.1`**: 変換スクリプトに `--kiyo v1.1`（共有の transformer と v1.1 の LoRA から変換する）と `--lora-strength`（LoRA を足す強さ）を足しました。`--kiyo` を付けなければ、これまでどおり v1 を変換します。v1 を変換したファイルの設定タグ（`weights_source`）は変わりません（[3.6](#36-kukkiri-の-ltx-重みltx_kukkirimd)）。2026-12-17 に `--kiyo v1.2` も足しました。
- **トレーナーが保存した BasicVSR++ の checkpoint**: mmengine が入っていないと、入れ方を示すエラーで止まります。
- **Windows on ARM**: 利用者の PR の内容を取り込みました（[9](#9-windows-on-arm)）。x64 で変わるのは、次の項目の LTX の読み込みだけです。
- **Windows での LTX の読み込み**（2026-12-17）: モデルファイルをメモリマップせずに読むので、読み込み中の RAM の山（約 12 GiB）が無くなります。読む内容は同じです（[6](#6-このブランチで保持しているバグ修正)）。
- **`scripts/check_setup.py`**: mmengine のパッチの検査をやめ、mmengine の有無を情報として表示します。既定の復元モデルがトレーナーの保存した形式で、かつ mmengine が無い場合だけ FAIL にします。
- **`--upscale-order before`**（2026-12-19）: LTX モデルと `--upscale relayvsr` の組み合わせで、拡大を復元の前に行えるようになりました。指定しなければ動作も出力も変わらず、保存済みデータもそのまま再開できます（[4.2](#42-swiftvr--relayvsr-の全画面アップスケール--upscale-swiftvr--relayvsr)）。
- **TensorRT エンジン**: 名前は変わらないので、再コンパイルは起きません。
- **venv**: 入れ替わるのは jasna 自身と、dev extra に加わった ruff だけです。VALI フォーク wheel の再ビルドは要りません。
- **Windows の RelayVSR の K/V キャッシュ**（`--relayvsr-kv-cache auto`）: worker がカード全体の空き（NVML）で置き場所を決めるようになりました。jasna 本体の使用分が見えるので、`0.13.0+modi` では GPU に置いていた大きさのキャッシュを、ホストメモリに置くことがあります（出力は同じです。[4.2](#42-swiftvr--relayvsr-の全画面アップスケール--upscale-swiftvr--relayvsr)）。

### D.3 `0.13.0+modi` に戻す

`0.13.0+modi` の最後の状態はタグ `modi-v0130-final` です。外した機能は無いので、通常は戻す理由がありません。不具合の切り分けなどで戻す手順は、ビルドガイドの 9.6 節の末尾にあります。

---

## 付録 E: `0.13.1+modi` からの変化

`0.13.2+modi` は、`0.13.1+modi` に upstream v0.13.2 を merge したものです。フォークの機能もオプションも外していません。更新すると、同じコマンドや設定でも結果が変わる点をまとめます。更新の手順はビルドガイドの 9 節（[Linux](building_linux.md#9-0131modi-からの更新)、[Windows](building_windows.md#9-0131modi-からの更新)）にあります。

### E.1 upstream v0.13.2 による変化

- **LTX のトラックの継ぎ目**: 1 つのモザイクが 2 つに分かれる箇所と、2 つが 1 つに合流する箇所で、動く側のトラックを 12 フレームのフェードでつなぎます。
- **LTX の window のデコード**: 使う VRAM の上限が、実測の空きだけでなく、ジョブ開始時のメモリ計画の割り当て（`decode budget`）でも抑えられます。デコードの分割は canvas の大きさごとに決まり、問題なくデコードできた window が続くと元に戻ります。
- **BasicVSR++**: 1 つのモザイクが途中で 2 つに分かれたとき、分かれた後も crop を 1 つに保ちます。そういう場面のある素材では出力が変わります。
- **出力**: LTX を使わない 13 構成（素の復元、`--fmp4`、`rtx-super-res`、`swiftvr-distill`、RTX フレーム生成、`--upscale rtx-super-res`、`--segments` の範囲指定と `auto`、`--split-encode`、復元なしの再エンコード、GOP の途中で切った素材、`--upscale relayvsr` の復元ありと復元なし）の出力は、`0.13.1+modi` と全フレームがビット単位で一致しました（Linux、RTX 5080）。LTX の出力は一致しません。kukkiri の重みの 8 構成で、`0.13.1+modi` との差は輝度の PSNR で平均 46.6〜62.3 dB でした（480p の 890 フレームの素材で 46.6〜48.8 dB、1080p の 899 フレームの素材で 50.0〜62.3 dB）。同じ版で同じコマンドを 2 回実行したときの差は 46〜50 dB です。
- **中断した LTX ジョブの再開**: `0.13.1+modi` が保存した進行状況（`.<出力名>.jasna-resume`）は使えません。保存分には版が記録されていて、合わないと `Saved progress no longer matches the input, settings or app version` を出します。端末では、保存分を捨てて最初からやり直すかを尋ねます。スクリプトやリダイレクトでの実行はエラーで止まるので、フォルダーを消してからやり直します。更新の前に、中断中のジョブは終わらせておくことを勧めます。
- **動画全体の encode**: モザイクの無い区間が 10 秒以上続くと、その区間を読まずに seek で飛ばします。`--upscale-order before` のジョブは、これまでどおり順に読みます。
- **デコードの結果の検査**: window のデコードの結果に非有限値があると、エラーで止まります。同じコマンドをもう一度実行すると、保存済みの続きから再開します。
- **LTX の native block**: ソースの各ファイルにライセンスのヘッダーが加わりました。処理の内容は同じですが、ビルドはやり直しになります。Linux は次の LTX の実行で自動的にビルドし直します（RTX 5080 で、更新後の最初の trial が 47 秒、2 回目からは 20 秒）。Windows で `scripts/build_ltx_native.py` を使っていた場合は、`check_setup.py` が警告を出します。block はそのまま動き、スクリプトをもう一度実行すると警告は消えます。
- **追加された機能**（このフォークでもそのまま使えます）: `--scan-interval`（`--scan-output` と組み合わせて、検出を掛ける間隔を秒で指定する）、scan の報告の検出枠（`boxes`）、GUI の範囲を指定した scan とプリセットごとの出力ファイル名のパターン、Linux の KDE のファイルダイアログ、`scripts/memory_report.py`（ログからメモリの判断を集計する）。

### E.2 このフォークの変化

- **`--upscale-order before`**: LTX の window のデコードに使える VRAM の上限（`decode budget`）を、拡大した後のフレームの大きさで作ったメモリ計画から取るようになりました（upscaler は数えません）。コマンド、処理の順序、中間ファイルは変わりません。4 本の素材で、出力のフレーム数とタイムスタンプは `0.13.1+modi` と同じでした。画素の差は PSNR 53.6〜58.4 dB で、`0.13.1+modi` を 2 回実行したときの差（55.8 dB）と同じ水準です。所要時間は、1 本を同じ条件で測ると `0.13.1+modi` と変わりませんでした（[worker_upscale.md](worker_upscale.md#0132modi-での実測)）。
- **`--upscale-order before` と Lada YOLO の検出**（2026-12-27 修正）: `--detection-model` に Lada YOLO のモデル（`lada-yolo-v2` など）を指定した `--upscale-order before` のジョブで、モザイクが復元されずに残っていました。YOLO の検出器が、検出した領域を拡大後の大きさではなく元動画の大きさの座標で返していたので、復元する領域が拡大後のフレームの左上に 1/2 の大きさで置かれていました。RF-DETR のモデル（既定）と `--upscale-order after` にはこの問題はなく、動作も出力も変わりません。該当する組み合わせで作った出力は、作り直しが要ります。修正の前に中断したジョブは、保存済みの検出結果が誤ったまま再開されるので、保存済みデータ（`.<出力名>.jasna-resume`）を消してからやり直します。640×480、59 分の素材を 960p にした出力に同じ検出器を掛け直すと、検出のあるフレームは修正の前が 48.4%、修正の後が 10.0% でした（入力は 58.5%。Linux、RTX 5080）。
- **`--relayvsr-fast`**（2026-12-26 追加、既定 `auto`）: RelayVSR の worker を INT8 の設定で動かすオプションです（[4.2](#42-swiftvr--relayvsr-の全画面アップスケール--upscale-swiftvr--relayvsr)）。RelayVSR の checkout が `a2e5896` より前なら、動作も保存済みデータの照合も変わりません。checkout を `a2e5896` 以降へ `git pull` で更新すると（依存の変更は無く、`uv sync` のやり直しは要りません）、`--upscale relayvsr` と `--secondary-restoration relayvsr` は指定が無くても INT8 の設定で動きます。速くなり、出力がわずかに変わり、`--upscale-order before` の途中のジョブは保存済みデータと合わなくなります。`--relayvsr-fast off` で更新の前と同じ動作になります。
- **ソースファイルのライセンスの表記**: フォークだけのソースファイルに SPDX ヘッダーを入れました（[7](#7-ビルド依存パッケージング)）。動作は変わりません。
- **`--ltx-full-frame`**（2026-12-20）: LTX モデルで、モザイクを検出せずにフレーム全体を復元できるようになりました。指定しなければ動作は変わらず、LTX を使わない構成の出力は変更の前とビット単位で一致しました。保存済みデータもそのまま再開できます（[3.8](#38-ltx-のフレーム全体の復元--ltx-full-frame)）。
- **LTX の window の encode と decode の分割**（2026-12-30）: window の encode と conv decoder の decode は、GPU の空きに 1 回で収まらない見積もりのとき、時間方向に 16 フレームずつ分けて計算するようになりました。`--ltx-full-frame` の 1920x1080 が 16 GB の GPU で処理できます。空きが足りるときの動作は変わりません（[3.8](#38-ltx-のフレーム全体の復元--ltx-full-frame)）。
- **GUI のフレーム生成モデルの参照ボタン**: upstream のファイルダイアログの関数を使うようになりました（Linux の KDE では KDE のダイアログが開きます）。
- **TensorRT エンジン**: 名前は変わらないので、再コンパイルは起きません。
- **venv**: 入れ替わるのは jasna 自身だけです。VALI フォーク wheel の再ビルドは要りません。
- **kukkiri の変換済みフォルダー、RelayVSR と SwiftVR の checkout**: そのまま使えます。
- **Windows on ARM**: コードの変更はありません。upstream の文書の記述との関係を [9](#9-windows-on-arm) に書き足しました。

### E.3 `0.13.1+modi` に戻す

`0.13.1+modi` の最後の状態はタグ `modi-v0131-final` です。依存は同じなので、戻す手順はビルドガイドの 9.5 節のコマンドだけです。
