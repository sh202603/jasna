# SwiftVR / RelayVSR の全画面アップスケール（`--upscale swiftvr` / `relayvsr`、`+modi`）

`--upscale swiftvr` と `--upscale relayvsr` は、フレーム全体を SwiftVR または RelayVSR で拡大する。
upstream の `--upscale`（`span`、`realplksr`、`rtx-super-res`、`dlss5`）に、このフォークが足した選択肢である。
どちらも自分の venv で動く worker を、復元パイプラインの出力段に入れる。
他の upscaler より桁違いに遅いので、短い動画、抜粋、低解像度の素材に向く。

> `0.12.4+modi` までの独立コマンド `jasna-postprocess` は `0.13.0+modi` で廃止した。
> 復元済みの動画に後から掛けるには、upstream が v0.13.0 で足した `--restoration-model-name none` を使う（「[復元済みの動画に後から掛ける](#復元済みの動画に後から掛ける)」）。
> 旧コマンドとの対応は [changes_vs_upstream.md の付録 C](changes_vs_upstream.md#付録-c-0124modi-からの統廃合) にある。

## 使い方

```bash
# 復元と拡大を 1 回で（一次は BasicVSR++ でも LTX でもよい）
jasna --input in.mp4 --output out.mp4 \
    --upscale relayvsr --upscale-height 1080 --relayvsr-repo ~/RelayVSR
jasna --input in.mp4 --output out.mp4 \
    --upscale swiftvr --upscale-height 1080 --swiftvr-repo ~/SwiftVR
```

- **高さ**：`--upscale-height` は 480〜4320 の偶数で、幅は縦横比を保つ。入力の高さがこれ以上の動画は拡大しない。
- **オプション**：`--swiftvr-repo`、`--swiftvr-python`、`--swiftvr-model-dir`、`--swiftvr-accel` と `--relayvsr-*` は二次復元と同じ引数を使う。全画面用は `--upscale-swiftvr-tile` と `--upscale-swiftvr-window` である。
- **復元との順序**：LTX モデルと `--upscale relayvsr` の組み合わせでは、`--upscale-order before` で拡大を復元の前に行える（「[LTX の復元の前に拡大する](#ltx-の復元の前に拡大する--upscale-order-before)」）。
- **併用できないもの**：`--secondary-restoration`（`none` 以外すべて）と `--frame-generation`。worker が復元と同じ GPU に同居するので、VRAM を分け合う相手を置かない。`--upscale` 全般の制約（`--segments`、`--stream`）もそのまま掛かる。
- **worker の寿命**：最初に拡大する動画で起動し、フォルダ入力では後続の動画で使い回す。
- **GUI**：選べない。CLI だけである。

### 復元済みの動画に後から掛ける

`--restoration-model-name none` は、モザイクの検出も復元も行わず、動画全体の処理（`--upscale`、`--frame-generation` など）だけを掛ける upstream の機能である。
復元をやり直さずに拡大したいとき、拡大の設定やコーデックだけを変えて出し直したいときに使う。

```bash
# パス 1: 復元のみ（もう一度エンコードするので高ビットレートで出す）
jasna --input in.mp4 --output restored.mkv --encoder-settings cq=16

# パス 2: SwiftVR を全画面に掛ける
jasna --input restored.mkv --output out.mkv --restoration-model-name none \
    --upscale swiftvr --upscale-height 2160 --swiftvr-repo ~/SwiftVR

# パス 2: RelayVSR を全画面に掛ける
jasna --input restored.mkv --output out.mkv --restoration-model-name none \
    --upscale relayvsr --upscale-height 2160 --relayvsr-repo ~/RelayVSR
```

worker が復元と VRAM を分け合わないので、復元と同居させると 16 GB に収まらない組み合わせ（「[LTX 一次との同居](#ltx-一次との同居)」）もこの 2 パスなら通る。

## SwiftVR の全画面適用（`--upscale swiftvr`）

[SwiftVR](swiftvr.md) は、二次復元で 256px のモザイククロップに使っている one-step の拡散型動画復元モデルである。
`--upscale swiftvr` はこれをフレーム全体に掛ける。
他の upscaler より桁違いに遅く、1080p を 2160p にする場合で RTX 5060 Ti は毎秒約 1.9 フレームである（「[実測](#実測)」）。
短い動画や抜粋に向く。

### 必要なもの

二次復元の SwiftVR と同じ checkout、チェックポイント、venv を使う。
用意の手順は [swiftvr.md](swiftvr.md#必要なもの) にある。

| オプション | 既定 | 意味 |
|---|---|---|
| `--swiftvr-repo` | （必須） | fork `sh202603/SwiftVR` の checkout。 |
| `--swiftvr-python` | `<repo>/.venv` の Python | SwiftVR venv の Python。 |
| `--swiftvr-model-dir` | `<repo>/checkpoints` | チェックポイント。 |
| `--swiftvr-accel` / `--no-swiftvr-accel` | on | FP8 DiT と torch.compile。使えない部品は worker が外して警告する。 |
| `--upscale-swiftvr-tile` | `1.25` | 1 タイルの出力画素数の上限（メガピクセル）。VRAM を決める。 |
| `--upscale-swiftvr-window` | `89` | 1 回の呼び出しで復元するフレーム数。 |

### 仕組み

SwiftVR の VRAM は 1 回の呼び出しの出力画素数で決まり、4K のフレームを 1 枚で処理する構成はコンシューマ GPU に収まらない。
また、jasna が使う `restore_clip()` は呼び出しをまたいで状態を持たない。
そこで、フレームを空間方向にタイルへ、動画を時間方向に窓へ分け、「1 つの窓の 1 つのタイル」を 1 回の呼び出しにする。

- **タイル**：フレームを均等な長方形に割る。枚数は、1 タイルの出力が `--upscale-swiftvr-tile` 以下になる最小の数で、隣り合うタイルは出力で 96px 以上重なる。1080p の 2 倍では 4 列 2 行の 8 タイル（各 528×576）になり、処理する画素はフレームの 1.12 倍である。重なった部分は線形の重みで混ぜる。
- **窓**：89 フレームを 1 窓とし、隣の窓と 16 フレーム重ねる。重なりの先頭 5 フレームは前の窓、末尾 5 フレームは次の窓の結果を使い、中央の 6 フレームを線形に混ぜる。窓の先頭は過去の文脈なしで生成されるので、その部分を出力に入れないための重なりである。本体の clip の境界と同じ数値にしてある。
- **倍率**：SwiftVR は 2 倍か 4 倍しか出せない。目標の高さが入力の 2.5 倍以下なら 2 倍、それを超えれば 4 倍で生成し、端数は bicubic のリサイズで合わせる。1080p から 1440p は 2 倍で生成して縮めるので、出力の画素数に対して生成が 2.25 倍多い。
- **色補正**：混ぜ終えたフレーム全体に、入力フレームの bicubic 拡大を参照とする wavelet 補正を掛ける。二次復元の SwiftVR と同じ関数で、常に有効である（検証用の上書きは `JASNA_SWIFTVR_COLOR_FIX`）。

タイルと色補正は SwiftVR venv で動く worker（`jasna/restorer/swiftvr_frame_worker.py`）が行い、窓の重ねとクロスフェードは jasna 側の writer（`jasna/upscale/clip_writer.py`）が行う。
worker は 1 回だけ起動し、フォルダ入力では全動画で使い回す。
フレームサイズや倍率が変わると、torch.compile の再コンパイルがその動画の最初の窓で走る。

### 実測

Windows 11、RTX 5060 Ti 16 GB、2026-11-17。
`0.12.4+modi` の `jasna-postprocess`（復元なしで worker だけを動かす構成。現在の `--restoration-model-name none` に当たる）で測った。
SwiftVR fork `137de20`、FP8 と torch.compile あり、タイルと窓は既定値。
GPU 全体のピークは `nvidia-smi` の 0.5 秒ポーリングの最大値で、デスクトップ常駐（約 3.5 GB）を含む。

| 入力 | 出力 | 倍率とタイル | 1 窓の時間 | GPU 全体のピーク |
|---|---|---|---|---|
| 1080p、180 フレーム | 3840×2160 | 2 倍、4×2（528×576） | 89 フレームで復元 33.7 秒 + 合成と転送 5.5 秒 | 15.3 GB |
| 720p、60 フレーム | 2560×1440 | 2 倍、2×2（672×384） | 60 フレームで復元 10.3 秒 + 合成と転送 1.9 秒 | 未計測 |
| 480p、60 フレーム | 2562×1440 | 4 倍、3×2（304×256） | 60 フレームで復元 49.5 秒（再コンパイルを含む）+ 合成と転送 2.9 秒 | 未計測 |

- 1080p から 2160p は、1 窓が約 39 秒で 73 フレーム進むので、定常で毎秒約 1.9 フレームになる。30 fps の 1 分に約 16 分かかる。
- worker の起動は、モデルの読込が約 6.5 秒、warmup が 7〜41 秒だった。warmup の幅は torch.compile のキャッシュの有無による。
- GPU 全体のピーク 15.3 GB は 16 GB の上限に近い。デスクトップの常駐が大きい環境や 12 GB 級では `--upscale-swiftvr-tile` を下げる（タイルが増えて遅くなる）。
- 出力のフレーム数と音声のパケット数は、3 本とも入力と一致した。
- 720p と 480p の行は 1 回のフォルダ入力で続けて処理したもので、倍率とタイル形状が変わっても同じ worker で完走した。

1080p の出力で継ぎ目を数値で調べた。

- **窓の境界**：出力のフレーム間差を入力のフレーム間差で割った比は、重なりの区間で平均 0.995（最大 1.009）、それ以外で平均 0.997（最大 1.021）だった。境界での跳ねは無い。この指標は被写体の動きが支配的な粗いもので、質感の食い違いまでは測れない。
- **タイルの境界**：入力の bicubic 拡大との差（生成された細部の量）は、重なりの帯 4 本のうち 3 本で周囲より約 9% 小さく、残り 1 本は周囲と同じだった。2 つのタイルの生成結果を平均するので、帯の中は細部がやや減る。

利用者がこの 1080p から 2160p の出力を目視し、問題なしと判断した。
別の実素材 1 本（720p から 1080p、1763 フレーム）も毎秒 4.3 フレームで完走し、仕上がりは良好だった。

## RelayVSR の全画面適用（`--upscale relayvsr`）

[RelayVSR](https://github.com/kopperx/RelayVSR) は、ストリーミング型の動画超解像モデルである。
大きいモデル（Wan）が数フレームおきのキーフレームを復元し、小さいデコーダーがキーフレームの間のフレームを埋める。
`--upscale relayvsr` はこれをフレーム全体に掛ける。
RTX 5060 Ti で 1080p を 2160p にする場合、既定の設定で毎秒約 1.7 フレームである（「[RelayVSR の実測](#relayvsr-の実測)」）。

### RelayVSR に必要なもの

RelayVSR は jasna と別の torch（2.10、CUDA 12.8）に固定されているので、自分の venv で動かす。

1. fork [sh202603/RelayVSR](https://github.com/sh202603/RelayVSR)（`windows-support` ブランチ）を clone する。上流には jasna が使う `build_stream()` と 2 倍の重みの対応が無い。重みの先読み（`--relayvsr-wan-offload`）は 2026-12-06 の `d21ecae` 以降に入っているので、それより前の checkout は `git pull` で更新する。現在の先端は `3decc41`（2026-12-07）で、jasna から見た動作は `d21ecae` と同じである（「[fork の `3decc41` での実測](#fork-の-3decc41-での実測)」）。
2. checkout の中で `uv sync --locked --extra cu128` を実行する。
3. 重みを `weights/` に置く。倍率ごとに別の組で、使う倍率の組だけあればよい。

| 倍率 | ファイル | 入手 |
|---|---|---|
| 2 倍 | `wan_x2.safetensors`、`flash_x2.safetensors` | `uvx hf download lightx2v/RelayVSR_X2 wan_x2.safetensors flash_x2.safetensors --local-dir weights` |
| 4 倍 | `wan.safetensors`、`flash.safetensors` | `uvx hf download kopper/RelayVSR wan.safetensors flash.safetensors --local-dir weights` |

| オプション | 既定 | 意味 |
|---|---|---|
| `--relayvsr-repo` | （必須） | fork `sh202603/RelayVSR` の checkout。 |
| `--relayvsr-python` | `<repo>/.venv` の Python | RelayVSR venv の Python。 |
| `--relayvsr-weights-dir` | `<repo>/weights` | 重みの置き場所。 |
| `--relayvsr-window-size` | `16` | キーフレームの間隔 + 1。大きいほど速いが、動きの速い場面で入力から離れやすい。 |
| `--relayvsr-wan-weights` | `fp8` | `fp8`、`bf16`。`fp8` は RTX 40 以降が要り、使えなければ警告して `bf16` で動く。`bf16` は RelayVSR の基準の出力になる。 |
| `--relayvsr-kv-cache` | `auto` | `auto`、`gpu`、`cpu`。Wan の K/V キャッシュの置き場所。`auto` は、jasna が動画の開始後に使う VRAM を残して収まるときだけ GPU に置く。 |
| `--relayvsr-kv-cache-dtype` | `native` | `native`、`int8`。`int8` はキャッシュを半分にし、出力がわずかに変わる。 |
| `--relayvsr-wan-offload` | `auto` | `auto`、`on`、`off`。Wan の重みをホストメモリに置き、GPU へ先読みで送る（「[重みの先読み](#重みの先読み--relayvsr-wan-offload)」）。出力は変わらず、worker の VRAM が減る。 |

### RelayVSR の仕組み

- **状態は動画全体で続く**：RelayVSR は Wan の K/V キャッシュを動画の最後まで持ち続ける。SwiftVR のように動画を窓へ切り直すと文脈を捨てることになるので、タイルも窓の重ねもクロスフェードも使わず、フレームを 1 枚ずつ順に渡す。
- **出力は遅れて出る**：フレームは、その後ろのキーフレームができてから出力される。最初は 16 フレームを読んでから 16 フレームがまとめて出て、以後は 15 フレームごとに 15 フレームが出る（`--relayvsr-window-size 16` のとき）。jasna 側の writer（`jasna/upscale/stream_writer.py`）は、まだ出てきていないフレームの pts を順に持っておく。
- **倍率**：RelayVSR は 2 倍か 4 倍しか出せず、倍率は重みの組で決まる。選び方は SwiftVR と同じで、目標の高さが入力の 2.5 倍以下なら 2 倍、それを超えれば 4 倍で生成し、端数は bicubic のリサイズで合わせる。
- **メモリは生成する画素数で決まる**：支配的なのは K/V キャッシュで、2160p を生成するとき bf16 で約 12 GB になる。`auto` は動画の開始時に GPU の空きを見て、収まらなければホストメモリに置く（出力は同じである）。
- **K/V キャッシュの置き場所は jasna の取り分を引いて決める**：worker が空きを見るのは動画の先頭で、その後に jasna 側で増える VRAM（エンコーダー、出力フレーム、LTX では window のデコード）は見えない。そこで jasna が動画ごとにその見込みを worker へ渡し、worker はキャッシュがその分を残して収まるときだけ GPU に置く。見込みは実測から決めた値で、出力の画素数に比例する分と、LTX のデコードの分（512 px の window で 2.5 GiB、768 px で 7.0 GiB）に 1 GiB の余裕を足す。`gpu` と `cpu` を明示したときは、この判定をしない。Windows では、worker は空きをカード全体の値（NVML）で見て、jasna の見込みが 0 のときも判定する（2026-12-14 から）。WDDM の `cudaMemGetInfo` はほかのプロセスの使用分を数えず、jasna 本体の使用分が見えないためである（[Windows での先読みの実測](#windows-での先読みの実測)）。
- **2160p を超える生成**：720p から 2160p は 4 倍で 5120×2880 を生成して縮める。1440p から 2160p も 2 倍で同じ大きさになる。キャッシュは 2160p の約 1.8 倍になるので、該当する動画では開始時に警告を表示する。この組み合わせは実測していない。

worker（`jasna/restorer/relayvsr_frame_worker.py`）は RelayVSR venv で 1 回だけ起動し、フォルダ入力では全動画で使い回す。
倍率が変わる動画では、worker がもう一方の重みの組を読み直す（本機で約 8 秒）。

### RelayVSR の実測

Windows 11、RTX 5060 Ti 16 GB、2026-11-17。
SwiftVR の実測と同じく `0.12.4+modi` の `jasna-postprocess` で測った。
RelayVSR fork `77be23e`。
速度は worker が 1 本の動画に掛けた時間から出したもので、デコード、転送、エンコードを含む。
GPU 全体のピークは `nvidia-smi` の 0.5 秒ポーリングの最大値で、デスクトップ常駐（約 3.0 GB）を含む。

1920×1080 の 151 フレームを 3840×2160 にした結果（2 倍）。

| 設定（既定からの変更） | 速度 | K/V キャッシュ | GPU 全体のピーク |
|---|---|---|---|
| なし（`fp8`、`auto`、`native`、窓 16） | 1.69 fps | ホストメモリ | 13.2 GiB |
| `--relayvsr-window-size 32` | 2.38 fps | ホストメモリ | 11.9 GiB |
| `--relayvsr-kv-cache-dtype int8` | 0.72 fps | GPU（`auto` が選択） | 15.6 GiB |
| `--relayvsr-kv-cache gpu --relayvsr-kv-cache-dtype int8` | 0.73 fps | GPU | 15.6 GiB |
| 上に加えて `--relayvsr-window-size 32`、`--upscale-strength 0.8` | 0.86 fps | GPU | 15.5 GiB |

- **本機では既定が最速である**：K/V キャッシュを GPU に置いた 3 行は、GPU 全体が 16 GB の上限に達して既定より遅くなった。`int8` を付けただけの行も、キャッシュが小さくなったことで `auto` が GPU を選び、同じ結果になった。`auto` は動画の開始時の空きしか見ないので、その後に増える分（jasna 側のエンコーダーなど）とデスクトップの常駐が大きい環境では見積もりが外れる。RelayVSR の README が 16 GB 向けに勧める `fp8`、`gpu`、`int8` の組は、本機の jasna 経由では勧められない。
- **窓を大きくすると速いが、入力から離れる**：出力を 1080p に縮めて入力と比べた PSNR は、窓 16 で平均 34.3 dB（最小 26.8 dB）、窓 32 で平均 29.7 dB（最小 20.4 dB）だった。下がるのは動きの速い区間である。素材 1 本だけの数値で、見た目の良し悪しは判定していない。
- **フォルダ入力**：1440×1080（2 倍、1.56 fps）と 720×540（4 倍、2.12 fps）の各 48 フレームを続けて処理し、倍率が変わっても同じ worker で完走した。どちらも 2880×2160 を生成し、ピークは 13.9 GiB だった。
- **起動**：重みの読込は約 7 秒、worker の起動から最初の動画の開始までは約 10 秒だった。
- **worker を通しても画素は変わらない**：360×270 の 33 フレームで、RelayVSR の `build_stream()` を直接回した結果と worker 経由の結果が全フレーム、全画素で一致した。
- 出力のフレーム数と音声のパケット数は、すべての実行で入力と一致した。フレームを 1 枚ずらして比べると PSNR は 23.1 dB に落ちるので、フレームの順序も入力と合っている。

### SwiftVR との比較

同じ日、同じ機材で、ネイティブ 1080p の復元済み動画 180 フレームを両方で 2160p にした。
エンコードはどちらも `cq=16` で、RelayVSR の GPU 全体のピークが上の表より低いのは、デスクトップの常駐が約 1.75 GiB だったためである。

| | SwiftVR（既定） | RelayVSR（既定） | RelayVSR 窓 32 | RelayVSR `bf16` |
|---|---|---|---|---|
| 処理速度（起動を除く） | 1.81 fps | 1.74 fps | 2.38 fps | 0.79 fps |
| 起動（読込と warmup） | 34.9 秒 | 7.1 秒 | 7.1 秒 | 6.4 秒 |
| 全体の時間 | 155 秒 | 119 秒 | 91 秒 | 244 秒 |
| GPU 全体のピーク | 13.3 GiB | 12.1 GiB | 12.3 GiB | 15.2 GiB |
| worker のホストメモリのピーク | 19.5 GiB | 17.7 GiB | 17.7 GiB | 19.6 GiB |
| 入力との一致（出力を縮めた PSNR、平均 / 最小） | 37.3 / 32.9 dB | 36.4 / 33.8 dB | 33.8 / 18.5 dB | 36.3 / 33.8 dB |
| 鮮鋭度（ラプラシアン分散、bicubic 比） | 41.9 | 8.1 | 7.5 | 8.3 |

- **速度と VRAM は既定同士でほぼ同じである**：差は起動で、RelayVSR は torch.compile の warmup が無い分だけ約 28 秒早く始まる。
- **ホストメモリはどちらも 20 GiB 近く使う**：RelayVSR は K/V キャッシュがホスト側に置かれるため、SwiftVR は 1 窓分のタイルの結果を CPU に持つためである。
- **高周波の量は SwiftVR が約 5 倍多い**：数値で最も大きい違いである。入力への一致は同程度だった。
- **窓 32 は一部のフレームが入力から大きく離れる**：最小が 18.5 dB まで落ちた。既定の 16 を勧める。
- **`bf16` は 16 GB では遅い**：VRAM が上限近くまで埋まり、速度が半分以下になった。指標は `fp8` とほぼ同じである。

利用者がこの比較の出力を目視し、SwiftVR と RelayVSR の仕上がりは同等と判断した。

## LTX の復元の前に拡大する（`--upscale-order before`）

`--upscale relayvsr` を LTX モデルと使うとき、既定（`after`）では LTX が元の解像度で復元し、復元済みのフレームを RelayVSR が拡大する。
`--upscale-order before` はこの順序を入れ替え、拡大済みのフレームの上で LTX に復元させる。
復元された部分は、そのあと RelayVSR を通らない。

```bash
jasna --input in.mp4 --output out.mp4 --restoration-model-name ltx \
    --upscale relayvsr --upscale-height 1080 --relayvsr-repo ~/RelayVSR --upscale-order before
```

### 処理の順序

ジョブは次の 3 段で進む。

1. **拡大**：元動画をモザイクが残ったまま RelayVSR で拡大し、ジョブの保存済みデータ（`.<出力名>.jasna-resume`）の中に中間ファイルとして書く。終わると worker を止め、VRAM を LTX に明け渡す。
2. **検出**：LTX の scan は元動画のフレームでモザイクを検出し、検出結果を拡大後の大きさに写す。トラック、crop、canvas は拡大後の座標で計画する。
3. **復元**：encode と compose は中間ファイルのフレームを読む。出力のタイムスタンプと音声は元動画のものを使う。

検出だけ元動画で行うのは、RelayVSR がモザイクのブロックを描き変え、拡大後のフレームでは検出が途切れるためである。
4 本の素材で、元動画、RelayVSR で拡大した動画、bicubic で同じ大きさにした動画のそれぞれに scan を掛けて比べた（Linux、RTX 5080、`rfdetr-v6`、2026-12-19）。

| 素材 | scan の対象 | 検出のあるフレーム | トラック数 | 元動画の検出枠との IoU（平均） |
|---|---|---|---|---|
| 720×480、890 フレーム | 元動画 | 890 | 2 | |
| | RelayVSR で 1620×1080 | 890 | 2 | 0.94 |
| | bicubic で 1620×1080 | 890 | 2 | 0.99 |
| 852×480、767 フレーム | 元動画 | 767 | 2 | |
| | RelayVSR で 1916×1080 | 767 | 2 | 0.91 |
| | bicubic で 1916×1080 | 767 | 2 | 0.98 |
| 1280×720、662 フレーム | 元動画 | 661 | 8 | |
| | RelayVSR で 1920×1080 | 610 | 22 | 0.37 |
| | bicubic で 1920×1080 | 662 | 9 | 0.94 |
| 640×480、11,641 フレーム | 元動画 | 9,224 | 16 | |
| | RelayVSR で 1440×1080 | 8,853 | 57 | 0.84 |
| | bicubic で 1440×1080 | 9,231 | 17 | 0.99 |

bicubic の動画では検出がほぼ元どおり残るので、途切れの原因はフレームの大きさではなく RelayVSR の描き変えである。

### 実測

Linux、RTX 5080 16 GB、2026-12-19。
LTX は kukkiri の `kiyo-ltx-v1.1`（canvas 512 px）、出力は HEVC の `cq=16`、worker の設定は既定値である。
壁時計はプロセスの起動から終了までで、GPU 全体のピークは `nvidia-smi` の 0.5 秒ポーリングの最大値（デスクトップの常駐約 1.6 GiB を含む）である。

| 素材 | `after` の壁時計 | `before` の壁時計 | うち拡大 | うち LTX | GPU 全体のピーク（`after` / `before`） | 中間ファイル |
|---|---|---|---|---|---|---|
| 720×480、890 フレーム（29.7 秒） | 66.6 秒 | 68.3 秒 | 31.0 秒 | 34.0 秒 | 13.77 / 13.79 GiB | 51 MB |
| 852×480、767 フレーム（25.6 秒） | 64.5 秒 | 63.3 秒 | 30.7 秒 | 29.6 秒 | 13.56 / 13.57 GiB | 36 MB |
| 1280×720、662 フレーム（26.5 秒） | 110.6 秒 | 97.4 秒 | 53.0 秒 | 41.3 秒 | 13.95 / 13.91 GiB | 20 MB |
| 640×480、11,641 フレーム（388.5 秒） | 596.2 秒 | 617.5 秒 | 302.8 秒 | 311.5 秒 | 14.26 / 14.20 GiB | 586 MB |

どの実行でも K/V キャッシュは GPU に置かれた。
720×480 の `before` はテスト一式の直後にも 1 回測っており、そのときは 85.4 秒（拡大 45.1 秒）だった。
4 本とも、出力のフレーム数と映像のタイムスタンプは `after` の出力と一致し、音声のある 640×480 の素材では音声のパケット数（12,137）も入力と一致した。

利用者が、同じ 4 本について `before` に当たる処理の出力と `after` の出力を、左右を伏せて並べた動画で見比べた。

- 720×480：ほぼ同等で、`before` のほうが自然。`after` は若干シャープすぎる。
- 852×480：ほぼ同等で、`before` のほうが指の描画が若干シャープ。利用者の好みは `before`。
- 1280×720：区別がつかない。
- 640×480（6 分 28 秒）：ほぼ同等で、`before` のほうが自然。`before` には一瞬モザイク様のものが現れる場面があった（許容範囲との判断）。

この目視は、検出だけを元動画に差し替えた試作の出力で行った。
`--upscale-order before` の出力と試作の出力の差は、4 本で PSNR 50.4〜55.4 dB である（LTX の出力は実行ごとにわずかに変わるので、画素単位では一致しない）。

### `0.13.2+modi` での実測

Linux、RTX 5080 16 GB、2026-12-20。
構成は上の表と同じである。

`0.13.2+modi` から、LTX の window のデコードに使える VRAM の上限（メモリ計画の `decode budget`）を、拡大後のフレームの大きさで作った計画から取る。
拡大は LTX が GPU に載る前に終わっているので、計画に upscaler は数えない。
720×480 を 1620×1080 に拡大するジョブでは、計画が数える video decoder と受け渡し中のフレームが 34 MiB から 173 MiB になる。
ログの `memory decision decode budget` の行の `plan=` は、`before` の実行で 11,964〜12,256 MiB、拡大を使わない同じ LTX の構成で 12,640 MiB だった。
`before` のジョブは、ジョブ開始時のメモリ計画の行（`memory plan ...`）を出さない。

| 素材 | `before` の壁時計 | うち拡大 | うち LTX | GPU 全体のピーク | `0.13.1+modi` の出力との PSNR |
|---|---|---|---|---|---|
| 720×480、890 フレーム | 73.2 秒 | 35.2 秒 | 34.7 秒 | 13.84 GiB | 53.6 dB、56.1 dB（2 回） |
| 852×480、767 フレーム | 69.7 秒 | 36.4 秒 | 30.1 秒 | 13.63 GiB | 56.2 dB、58.4 dB（2 回） |
| 1280×720、662 フレーム | 107.7 秒 | 59.1 秒 | 45.1 秒 | 13.94 GiB | 54.7 dB |
| 640×480、11,641 フレーム | 650.9 秒 | 316.4 秒 | 313.5 秒 | 14.32 GiB | 54.8 dB |

720×480 の `after` は 72.2 秒（LTX の段 68.1 秒）だった。
下の 2 本は、テスト一式の直後に 1 回だけ測った値である。

壁時計は 12-19 の表より 5〜33 秒長い。
852×480 の素材を同じ日に同じ条件で `0.13.1+modi` でも流すと 71.4 秒（拡大 37.9 秒、LTX 30.2 秒）で、`0.13.2+modi` の 69.7 秒と変わらなかった。
ほかの 3 本は `0.13.1+modi` で測り直していない。
この日は worker の重みの読み込みに 6.6〜9.0 秒かかっていて（12-19 は 2.5 秒）、worker が 767 フレームを処理する時間は 26.6 秒（`0.13.1+modi`）と 27.3 秒（`0.13.2+modi`）で、12-19 の 26.4 秒と変わらない。
`0.13.1+modi` の 2 回の実行（12-19 と 12-20）の出力の差は PSNR 55.8 dB で、表の右端の値と同じ水準である。

1280×720 の素材は、LTX の計画が 9 トラック、16 window になった（`0.13.1+modi` では 8 トラック、15 window）。

4 本とも映像のパケット数は入力と一致した。
映像のタイムスタンプの入力との差は 3 本で 0.0 ms、640×480 の素材で全フレーム一律の 33 ms であり、`0.13.1+modi` の出力と同じである。
640×480 の素材の音声のパケット数（12,137）も入力と一致した。

音声のある 1920×1080 の素材（899 フレーム）を、高さ 1440 に拡大する構成でも 1 回流した。
worker は K/V キャッシュをホストメモリーに置き、壁時計は 215 秒（拡大 170.1 秒、LTX 39.3 秒）だった。
出力は 2560×1440 の 899 フレームで、音声のパケット数（1,454）は入力と一致した。
この素材の音声は映像より 1.046 秒早く始まり、`.mkv` の出力は両方のストリームを同じだけ後ろへずらして音声を 0 秒から始める。
音声の開始を基準にすると、映像のタイムスタンプは入力と 0.5 ms 以内で一致し、拡大を使わない既定の構成の出力とも同じだった。

拡大の途中と LTX の途中で 1 回ずつ SIGINT で止めて再開した（720×480 の素材）。
1 回目の中断のあとには書きかけの中間ファイルだけが残り、2 回目の実行は拡大を最初からやり直した（35.5 秒）。
3 回目の実行は `Reusing the upscaled video saved for this job (890 frames)` を出して拡大を飛ばし、890 フレームを出力して保存済みデータを消した。

### 中間ファイル

- **形式**：HEVC（NVENC は `cq=16`）で、ビットレートの上限は元動画のビットレートに連動させず、1 画素 1 フレームあたり 1 ビット（1080p の 30 fps で約 62 Mbit/s）にしてある。上の実測の素材では、動画 1 分あたり 45〜103 MB だった。
- **置き場所と寿命**：ジョブの保存済みデータの中（`render/upscaled/`）に置き、ジョブが完了すると保存済みデータごと消える。`--working-directory` を指定していれば、その下になる。
- **再開**：拡大が終わったあとで中断したジョブは、同じコマンドで中間ファイルを使い回して LTX から再開する。拡大の途中で中断した場合は、拡大を最初からやり直す。
- **設定を変えたとき**：コーデックや CQ のような出力側の設定を変えても、中間ファイルと LTX の保存済みデータは使い回す。`--upscale-height`、`--upscale-strength`、`--relayvsr-window-size`、`--relayvsr-wan-weights`、`--relayvsr-kv-cache-dtype` を変えると保存済みデータと合わなくなり、破棄するかを尋ねる。
- **画質への影響**：復元されない部分も、中間ファイルと出力で 2 回エンコードされる。中間ファイルと出力（`cq=16`）の差は、復元されない領域の輝度で PSNR 50.1〜52.8 dB だった（上の 4 本、試作での計測）。

### `before` の制約

- `--upscale relayvsr` と LTX モデルの組み合わせだけで使える。`--upscale swiftvr`、BasicVSR++、`--restoration-model-name none` では起動時にエラーになる。
- `--upscale` の制約（`--secondary-restoration`、`--frame-generation`、`--segments`、`--stream` と併用できない）はそのまま掛かる。
- worker は動画ごとに起動し直す。拡大が終わるたびに止めて VRAM を LTX に渡すためで、フォルダ入力では動画 1 本につき重みの読み込み（本機で 2.6 秒）が加わる。
- LTX は拡大後の大きさで計画するので、同じモザイクでも crop が大きくなる。元動画では 512 px の canvas に収まっていたモザイクが、`--ltx-large-canvas` の対象（crop が 640 px 超）になることがある。
- 検出の輪郭を広げる幅は画素数で固定（20 px）なので、拡大後のフレームでは相対的に狭くなる。bicubic の動画での輪郭の面積は、元動画の 0.78〜0.92 倍だった。
- 測っていないもの：Windows、VR、2160p への拡大、768 px の canvas、小さいモザイクを BasicVSR++ へ回す `--ltx-auto-split` の経路、公式の LTX 重み、NVENC 以外のエンコーダーでの中間ファイル。

## 復元との同居

以下は、復元と同じ実行の中で worker を動かしたときの実測である（`0.12.4+modi`）。

### 同居の実測

Linux、RTX 5080 16 GB、2026-11-28。
一次復元は BasicVSR++（二次復元なし）、入力は 640×480 の 1,950 フレーム（65 秒）、worker の設定は既定値である。
壁時計はプロセスの起動から終了までで、エンジンとモデルの読込を含む。
GPU 全体のピークは `nvidia-smi` の 0.5 秒ポーリングの最大値で、デスクトップの常駐（約 2.3 GiB）を含む。

| `--upscale` | 出力 | 壁時計 | GPU 全体のピーク |
|---|---|---|---|
| なし | 640×480 | 11.5 秒 | 5.2 GiB |
| `rtx-super-res` | 1440×1080 | 12.4 秒 | 5.6 GiB |
| `swiftvr` | 960×720 | 92.7 秒 | 14.4 GiB |
| `swiftvr` | 1440×1080 | 71.6 秒 | 14.5 GiB |
| `relayvsr` | 1440×1080 | 64.7 秒 | 13.0 GiB |
| `swiftvr` | 2880×2160 | 303.7 秒 | 15.0 GiB |
| `relayvsr` | 2880×2160 | 219.7 秒 | 14.0 GiB |

- 7 ケースとも完走し、出力は全件 1,950 フレームだった。
- `swiftvr` の 2160p は 16 GB の上限に達し、jasna 側の VRAM 退避が 21 回（計 697 MiB）働いた。それ以外のケースでは退避は起きていない。余裕が無い環境では `--upscale-swiftvr-tile` を下げるか、`--restoration-model-name none` で 2 パスに分ける。
- `relayvsr` の K/V キャッシュは、1080p では GPU、2160p ではホストメモリに置かれた（`auto`）。
- `swiftvr` の 720p は 1080p と同じ 2 倍（1280×960）を生成して縮めるので、速くならない。720p の壁時計が長いのは、最初のケースで worker の warmup が長かった（26 秒）ためである。
- 画質と 1080p 入力は測っていない。

### Windows の実測

Windows、RTX 5060 Ti 16 GB、2026-11-28。
入力は 720×480 の 890 フレームと 1920×1080 の 899 フレーム（どちらも約 30 秒）、worker の設定は既定値である。
LTX は kukkiri の重みで、どちらの素材も window は 9 個である。
GPU 全体のピークは同じ 0.5 秒ポーリングの最大値で、ほかのアプリの 1.2〜2.2 GiB を含む。

| 一次 | 入力 | `--upscale` | 出力 | 壁時計 | うち compose | GPU 全体のピーク |
|---|---|---|---|---|---|---|
| BasicVSR++ | 720×480 | なし | 720×480 | 39 秒 | | 4.7 GiB |
| BasicVSR++ | 720×480 | `rtx-super-res` | 1080×720 | 33 秒 | | 5.0 GiB |
| BasicVSR++ | 720×480 | `relayvsr` | 1620×1080 | 117 秒 | | 13.4 GiB |
| BasicVSR++ | 720×480 | `swiftvr` | 1620×1080 | 167 秒 | | 13.0 GiB |
| LTX | 720×480 | なし | 720×480 | 112 秒 | 25.2 秒 | 14.6 GiB |
| LTX | 720×480 | `relayvsr` | 1080×720 | 190 秒 | 117.1 秒 | 13.3 GiB |
| LTX | 720×480 | `relayvsr` | 1620×1080 | 173 秒 | 99.4 秒 | 13.2 GiB |
| LTX | 720×480 | `swiftvr` | 1620×1080 | 194 秒 | 121.5 秒 | 14.1 GiB |
| LTX | 720×480 | `swiftvr` | 3240×2160 | 394 秒 | 321.8 秒 | 15.1 GiB |
| LTX | 720×480 | `relayvsr` | 3240×2160 | 398 秒 | 324.5 秒 | 15.1 GiB |
| LTX | 1920×1080 | `relayvsr` | 3840×2160 | 534 秒 | 456.9 秒 | 15.3 GiB |
| LTX、768 px の window | 1920×1080 | `relayvsr` | 3840×2160 | 635 秒 | 483.3 秒 | 15.5 GiB |

- 12 ケースとも完走し、出力のフレーム数は入力と一致した。
- compose の秒数は、同じ素材の Linux（RTX 5080）の 2.1〜2.6 倍だった。「なし」に対する比は `relayvsr` の 1080p で 3.9 倍で、Linux の 4.0 倍と同じである。
- LTX 一次の `relayvsr` の 2160p は、Linux では 720×480（4 倍）と 1920×1080（2 倍）のどちらも OOM で失敗したが、Windows では完走した。違いの原因は調べていない。
- LTX 一次で 1920×1080 を `swiftvr` で 2160p にするケースは、10 分で打ち切った（Linux では 277.7 秒で完走）。エラーは出ていない。
- `relayvsr` の K/V キャッシュは、BasicVSR++ 一次では GPU、LTX 一次ではホストメモリに置かれた。
- フォルダ入力（BasicVSR++ 一次、`relayvsr` の 1080p、2 本）では、worker は 1 回だけ起動し、2 本目で使い回された。
- 利用者が 720×480 入力の出力（BasicVSR++ 一次と LTX 一次、`relayvsr` と `swiftvr`）を目視し、問題は無く Linux の出力と同等と判断した。画質の数値評価は行っていない。

### LTX 一次との同居

LTX では、worker は compose パスで LTX window の VAE デコードと同じ GPU を使う。
両方のピークが重なると 16 GB では足りないので、次の 2 つを行う。

- **交互に使う**：window のデコードと worker の処理は同時に走らない。デコードは終わるたびに確保した VRAM を返す（`jasna/ltx/compose_pass.py` の `share_gpu_turn`）。
- **RelayVSR の K/V キャッシュ**：worker は動画の先頭で置き場所を決めるが、その時点では後のデコードが使う VRAM が見えない。`--relayvsr-kv-cache auto` では、jasna がデコードの分を見込みとして worker に渡し、worker はその分を残して収まるときだけ GPU に置く（「[RelayVSR の仕組み](#relayvsr-の仕組み)」）。`gpu` を明示すれば GPU に置く。
- **RelayVSR の重みの先読み**：VRAM が 20 GB 未満のカードでは、既定で Wan の重みをホストメモリから先読みで送る。worker が持つ VRAM が減り、下の表で失敗している組み合わせも完走する（「[重みの先読み](#重みの先読み--relayvsr-wan-offload)」）。

以下の表は、先読みと K/V キャッシュの見込みを入れる前（`0.12.4+modi`）の実測である。
当時は 20 GB 未満のカードで K/V キャッシュを常にホストメモリに置いていた。

同じ機材と素材、一次は kukkiri の重みの LTX（512 px の window が 22 個）、2026-11-28。

| `--upscale` | 出力 | 壁時計 | うち compose | GPU 全体のピーク |
|---|---|---|---|---|
| なし | 640×480 | 84.3 秒 | 23.2 秒 | 13.4 GiB |
| `relayvsr` | 1440×1080 | 137.1 秒 | 80.6 秒 | 14.0 GiB |
| `swiftvr` | 1440×1080 | 158.3 秒 | 93.8 秒 | 14.1 GiB |
| `swiftvr` | 2880×2160 | 367.3 秒 | 308.6 秒 | 15.3 GiB |
| `relayvsr` | 2880×2160 | 失敗 | | 15.4 GiB |

- 「なし」のピークは denoise のもので、LTX は空いている VRAM を transformer のブロックの常駐に使う。
- `relayvsr` の 2160p（4 倍、2560×1920 を生成）は、481 フレーム目で jasna 側が OOM になった。その時点で jasna が 6.1 GiB、worker が 6.9 GiB を使っていた。重みを GPU に置いたまま 2560×1920 以上を生成する組み合わせは、開始時に警告を出す。先読みを有効にするか、高さを下げるか、`swiftvr` を使うか、`--restoration-model-name none` で 2 パスに分ける。
- 交互に使う仕組みと K/V キャッシュのホストメモリ置きを入れる前は、`relayvsr` の 1080p だけが完走し、他の 3 ケースは OOM で失敗した。
- この機材では、768 px の window（`--ltx-large-canvas`）と画質は測っていない。1080p 入力と 768 px の window の Windows での実測は「[Windows の実測](#windows-の実測)」にある。

#### 長尺の実績

Linux（RTX 5080）で、640×480（29.97 fps）の 233,520 フレーム（2 時間 9 分 52 秒）を、kukkiri の重みの LTX と `--upscale relayvsr --upscale-height 720` で 1 回に処理した（2026-11-28）。
LTX の window は 512 px が 2,053 個で、native blocks はビルドせず `torch.compile` の経路で動かした。
段の名前は LTX の進捗表示のものである。

| 段 | 時間 | 速度 |
|---|---|---|
| scan | 476.8 秒 | 490.0 フレーム/秒 |
| encode | 912.9 秒 | 256.0 フレーム/秒 |
| denoise | 3,560.1 秒 | 0.86 秒/window-step |
| compose（RelayVSR を含む） | 8,242.9 秒 | 28.3 フレーム/秒 |
| 合計 | 13,192.7 秒（3 時間 39 分 53 秒） | 動画の長さの 1.69 倍 |

- 出力は 960×720 の 233,520 フレームで、入力と同数だった。
- worker は 1 回の起動で最後まで動き、K/V キャッシュはホストメモリに置かれた。
- GPU 全体のピークは jasna のログで 14,253 MiB（13.9 GiB）だった。同じ 1280×960 を生成する短い計測（上の表の 1080p 出力、14.0 GiB）と同じ水準で、長さに応じて増えてはいない。
- RelayVSR が動く compose が、全体の 62% を占めた。

## 重みの先読み（`--relayvsr-wan-offload`）

RelayVSR の worker は、Wan の重みを GPU に常駐させる。
先読みを有効にすると、重みをホストメモリに固定して置き、あるブロックの計算中に次のブロックを GPU へ送る。
GPU に載る重みは 2 ブロック分だけになり、出力は変わらない。
`--upscale relayvsr` と `--secondary-restoration relayvsr` の両方に効く。

| 値 | 動作 |
|---|---|
| `auto`（既定） | VRAM が 20 GB 未満の GPU で、checkout が先読みに対応し、ホストメモリの空きが固定する量の 2 倍以上あるときに有効にする。満たさないときは重みを GPU に置いて動き、理由をログに出す。 |
| `on` | 常に有効にする。checkout が対応していなければ起動時にエラーになる。 |
| `off` | 重みを GPU に置く。 |

- **固定するホストメモリ**：`fp8` で 4.1 GiB、`bf16` で 8.1 GiB。worker が動画と動画の間に持つ VRAM は、`fp8` で 4.9 GiB から 1.2 GiB、`bf16` で 8.9 GiB から 1.5 GiB になる。
- **読込時のピークも下がる**：重みを GPU に置く場合、worker は読込の間に 9〜10 GiB を使う。先読みでは 1.5 GiB 以内だった（0.5 秒ポーリング）。
- **固定を拒否されたとき**：OS がメモリの固定を拒否すると、警告を出してページング可能なメモリから送る。出力は同じで、キーフレームが約 2 倍遅くなる（RelayVSR 側の実測）。
- **`auto` が 20 GB 以上で無効な理由**：その大きさのカードでの同居を測っていないためである。`on` で有効にできる。

### 先読みの実測

Linux、RTX 5080 16 GB、ホストメモリ 64 GB、2026-12-07、`0.13.0+modi`、RelayVSR fork `d21ecae`。
入力は「[同居の実測](#同居の実測)」と同じ 640×480 の 1,950 フレームと、1920×1080 の 899 フレームである。
LTX は kukkiri の重みで、window は 512 px（22 個と 9 個）である。
worker の設定は既定値（`fp8`）で、先読みなしは `--relayvsr-wan-offload off` を付けた。
各ケースを 2〜3 回測り、表には最小と最大を書く。
GPU 全体のピークは `nvidia-smi` の 0.5 秒ポーリングの最大値で、デスクトップの常駐（0.8〜1.2 GiB）を含む。
LTX の行のピークは worker が起動した後（compose パス）のものである。denoise のピークは 13.4〜13.6 GiB で、先読みの有無で変わらない。

| 一次 | 入力 | 出力 | 先読みなし | 先読みあり（既定） |
|---|---|---|---|---|
| BasicVSR++ | 640×480 | 1440×1080 | 64.5〜65.3 秒、11.5〜11.6 GiB | 65.3〜66.0 秒、7.2〜7.6 GiB |
| BasicVSR++ | 640×480 | 2880×2160 | 210.0〜213.1 秒、12.7〜12.9 GiB | 212.0〜212.4 秒、8.8〜9.0 GiB |
| LTX | 640×480 | 1440×1080 | 125.6〜151.3 秒、12.2〜12.3 GiB | 126.0〜126.4 秒、9.7〜9.9 GiB |
| LTX | 640×480 | 2880×2160 | 271.1〜271.4 秒、14.6〜14.8 GiB | 272.4〜273.3 秒、10.9〜11.1 GiB |
| LTX | 1920×1080 | 3840×2160 | 失敗（OOM、2 回とも） | 200.3〜201.0 秒、12.8〜13.0 GiB |
| LTX、`--secondary-restoration relayvsr` | 640×480 | 640×480 | 127.5〜129.1 秒、12.2〜12.5 GiB | 129.3〜131.1 秒、7.2 GiB |

- **時間は変わらない**：完走したケースの差は 2% 以内だった。LTX の 1080p の 151.3 秒は 1 回目だけの値で、2 回目は 125.6 秒である。
- **1080p 入力の LTX と 2160p が通る**：先読みなしは 2 回とも compose パスで OOM になった。「[Windows の実測](#windows-の実測)」で Linux だけ失敗すると書いた組み合わせである。
- **出力は画素単位で同じである**：worker を直接動かし、10 本の動画（2 倍 3 本、4 倍 1 本、512×512 の 24 フレーム 6 本）を続けて流した。`fp8` と `bf16`、K/V キャッシュの `auto`、`cpu`、`int8` の 4 通りを 2 回ずつ測り、先読みの有無で全フレームのハッシュが一致した。jasna を通した出力同士は比べていない。
- **短い動画は少し遅くなる**：同じ検証で、512×512 の 24 フレームは `fp8` で 0.70 秒から 0.73 秒、`bf16` で 0.84 秒から 0.97 秒になった。倍率が変わるときの重みの読み直しは約 1 秒延びた。
- **ホストメモリ**：worker の常駐メモリのピークは、K/V キャッシュがホストメモリにあるケースで固定した重みの分だけ増えた（2880×2160 で 9.4 GiB から 13.5 GiB）。3840×2160 では 18.2 GiB だった。K/V キャッシュが GPU にあるケースでは 8.2〜8.8 GiB から 6.7 GiB に減った。
- **K/V キャッシュの置き場所**：既定の先読みありでは、1440×1080 の 2 行が GPU、2160p の 3 行がホストメモリ、二次復元の行が GPU だった。置き場所を変えても時間は変わらなかった。BasicVSR++ の 1080p は GPU で 65.3〜66.0 秒、`--relayvsr-kv-cache cpu` で 65.6 秒（ピーク 5.6 GiB）、LTX の 1080p は GPU で 126.0〜126.4 秒、ホストメモリで 126.9〜127.1 秒（ピーク 7.9 GiB）である。
- **jasna の取り分を引く判定の効果**：この判定を入れる前は、BasicVSR++ の 2880×2160 で `auto` が K/V キャッシュを GPU に置き、GPU 全体のピークが 14.9〜15.3 GiB に上がった（211.0〜211.6 秒）。判定を入れた後はホストメモリに置かれ、表の 8.8〜9.0 GiB になった。本機では、K/V キャッシュを GPU に置いて速くなるケースは無かった。

### ほかのプログラムが VRAM を使っているとき

2026-11-28 の失敗（「[LTX 一次との同居](#ltx-一次との同居)」）は、デスクトップの常駐が約 2.3 GiB の状態で起きた。
今回は常駐が 0.8〜1.2 GiB で、その条件では先読みなしでも LTX の 2880×2160 が完走した（上の表）。
そこで、別のプロセスに 1.8 GiB を持たせて常駐を 2.9 GiB にし、同じケースを 1 回ずつ測った。

| ケース | 先読みなし | 先読みあり（既定） |
|---|---|---|
| LTX、640×480 を 2880×2160 | 失敗（OOM） | 274.8 秒、13.0 GiB |
| LTX、1920×1080 を 3840×2160 | 測っていない | 202.2 秒、14.9 GiB |
| BasicVSR++、640×480 を 2880×2160 | 測っていない | 215.5 秒、10.8 GiB |
| LTX（768 px の window）、`--secondary-restoration relayvsr`、1920×1080 | 失敗（OOM） | 134.4 秒、15.3 GiB |

- 先読みなしの 2 件は、どちらも compose パスの開始から 12 秒以内に jasna 側が OOM になった。その時点で worker は 5.0 GiB（768 px の window）と 7.1 GiB（2880×2160）、jasna は window のデコードで 7.8 GiB と 5.6 GiB を使っていた。
- **768 px の window と `--secondary-restoration relayvsr`**：この組み合わせは 20 GB 未満の GPU で起動を拒否していた。先読みが有効なときは通すようにした（先読みが無効なら従来どおり拒否する）。常駐が 0.8〜1.2 GiB のときは 134.2〜135.5 秒、ピーク 14.5〜14.6 GiB だった（3 回）。window のデコードは空いている VRAM を使うので、ピークは上限に近い。
- 3840×2160 を生成する行のピークは 14.9 GiB で、16 GB のカードの上限まで 1 GiB である。常駐がこれより大きい環境では測っていない。

### Windows での先読みの実測

Windows 11、同じ RTX 5080 16 GB（Linux と dual boot）、ホストメモリ 64 GB、2026-12-07、`0.13.0+modi`（`41ee197b`）、RelayVSR fork `d21ecae`。
入力は 720×480 の 890 フレームと、1920×1080 の 899 フレームである。
LTX は kukkiri の重みで、native block を使った。
各ケースを 1 回測った（`b1080` の先読みなしは 2 回目の値）。
GPU 全体のピークは `nvidia-smi` の 0.5 秒ポーリングの最大値で、デスクトップの常駐（1.6〜1.8 GiB、`bf16` の行は 1.2 GiB）を含む。
LTX の行のピークは全体の最大で、denoise の分も含む。

| 一次 | 出力 | 先読みなし | 先読みあり（既定） |
|---|---|---|---|
| BasicVSR++ | 1620×1080 | 49.1 秒、13.3 GiB | 48.6 秒、8.1 GiB |
| BasicVSR++ | 3240×2160 | 130.6 秒、13.3 GiB | 129.6 秒、9.2 GiB |
| LTX | 1620×1080 | 77.5 秒、14.8 GiB | 76.5 秒、13.1 GiB |
| LTX | 3240×2160 | 162.6 秒、15.1 GiB | 162.6 秒、13.2 GiB |
| LTX（1920×1080 入力） | 3840×2160 | 212.5 秒、15.2 GiB | 216.3 秒、13.3 GiB |
| LTX、`--secondary-restoration relayvsr` | 720×480 | 78.0 秒、13.9 GiB | 77.4 秒、13.1 GiB |
| LTX（768 px の window）、`--secondary-restoration relayvsr` | 1920×1080 | 起動時に拒否 | 153.9 秒、15.0 GiB |
| BasicVSR++、`bf16` の重み | 1620×1080 | 53.0 秒、13.7 GiB | 52.5 秒、8.0 GiB |

- **時間は変わらない**：対になるケースの差は 2% 以内だった。同じ素材の Linux の実行より 12〜20 秒（8〜33%）長いが、先読みの有無によらない。
- **jasna を通した出力も一致した**：先読みの有無の対 8 組のうち 7 組で、符号化後の映像ストリームがビット単位で一致した（`bf16` の対は K/V キャッシュの置き場所が違っても一致）。LTX の 3240×2160 の対だけが違い、差は全フレームで PSNR 48〜55 dB だった。LTX の出力は同じコマンドでも実行ごとに 2 通りのどちらかになることがあり、その差と同じ大きさなので、先読みによる差ではないと見ている（同じ条件の繰り返しでは確かめていない）。
- **メモリの固定は Windows でも通った**：ページング可能なメモリから送る警告は一度も出なかった。worker 単体の一致検証（Linux と同じ 4 通り）も、全フレームのハッシュが一致した。
- **1080p 入力の LTX と 2160p は、先読みなしでも完走した**：Linux では OOM になった組み合わせで、開始時の警告は出る。K/V キャッシュがホストメモリに回り、ピークは 15.2 GiB で上限に近い。
- **K/V キャッシュの置き場所**：LTX の 1620×1080 の先読みなしが GPU だった（Linux はホストメモリ）。ほかの行は Linux と同じだった。ただし、worker が読んだ空き VRAM は、同じ素材の Linux の実行より 2.2〜3.2 GiB 大きかった（3240×2160 の先読みありで 13.8 GiB、Linux は 10.6〜11.6 GiB）。2026-12-14 に、Windows（WDDM）の `cudaMemGetInfo` がほかのプロセスの使用分を数えないことを確かめた（RTX 5060 Ti。別のプロセスが 4 GiB と 8 GiB を確保しても、読み値は 14.81 GiB のまま変わらず、`nvidia-smi` の使用量だけが増えた。自分のプロセスの確保は読み値に出る）。つまり Windows では、Linux ならホストメモリへ回す大きさのキャッシュを GPU に置いていた。worker は Windows ではカード全体の空き（NVML）で判定するように直した（[K/V キャッシュの置き場所は jasna の取り分を引いて決める](#relayvsr-の仕組み)）。この表の置き場所は修正前のものである。
- 768 px の window と `--secondary-restoration relayvsr` の先読みなし、古い checkout での `on` は、Linux と同じ文言で起動時に拒否された。古い checkout での `auto` は重みを GPU に置いて完走した。
- フォルダー入力（2 本）では worker が 1 回だけ起動し、2 本とも先読みで動いた。
- 利用者が、先読みで新しく通るようになった 2 つの出力と、BasicVSR++ の 1620×1080 の先読みの有無の対を目視し、問題は無いと判断した（2026-12-07）。

### fork の `3decc41` での実測

Linux、RTX 5080 16 GB、ホストメモリ 64 GB、2026-12-14、`0.13.1+modi`。
RelayVSR の fork の先端は、`d21ecae` の後に 3 コミット進んで `3decc41` になった（トークン列の contiguous 化、Wan block の要素ごとの演算の融合、README の更新）。
jasna 側のコード変更は無い。
同じ venv で 2 つの版のソースを切り替え、既定の設定（`fp8`、K/V `auto`、先読み `auto`）で 2 回ずつ実行した。
時間は jasna のプロセス全体の壁時計で、GPU はカード全体のピーク（`nvidia-smi` の 0.5 秒ポーリング）である。

| 構成 | `d21ecae` | `3decc41` | GPU 全体のピーク |
|---|---|---|---|
| `--upscale relayvsr`（BasicVSR++ と同じ実行）、720×480 の 890 フレームを 1620×1080 に | 38.4 秒、37.7 秒 | 41.3 秒、37.5 秒 | 7.4〜7.7 GiB |
| `--restoration-model-name none --upscale relayvsr`、1920×1080 の 300 フレームを 2560×1440 に（3840×2160 を生成して縮める） | 64.1 秒、61.4 秒 | 58.9 秒、58.5 秒 | 7.1〜7.3 GiB |
| LTX（kukkiri の重み）と `--secondary-restoration relayvsr`、720×480 の 890 フレーム | 71.4 秒、66.0 秒 | 70.1 秒、65.4 秒 | 13.7 GiB |

- **出力は 2 つの版で同じである**：上の 2 行は、全フレームがビット単位で一致した。3 行目は LTX の出力が実行ごとに揺れるので比べていない。
- **時間はほぼ同じである**：1 行目と 3 行目は、同じ版の 2 回の差（3〜5 秒）の中に収まる。生成する画素が最も多い 2 行目は、`3decc41` が 5〜8 % 短い。VRAM と worker のホストメモリは変わらない。
- `d21ecae` 以降の checkout は、更新しなくても同じ結果になる。

Windows（RTX 5060 Ti 16 GB、2026-12-14、`0.13.1+modi`）では、`3decc41` で RelayVSR を使う 4 構成が既定の設定で完走し、フレーム数は期待どおりだった。新旧の版の比較はしていない。各 1 回の計測で、時間はプロセス全体の壁時計、GPU はカード全体のピーク（ほかのアプリの約 2 GiB を含む）である。右の列は、上の K/V キャッシュの判定を NVML に直した後の実行である。

| 構成 | 修正前 | 修正後 |
|---|---|---|
| `--upscale relayvsr`（BasicVSR++ と同じ実行）、720×480 の 890 フレームを 1620×1080 に | 130 秒、9.1 GiB | 95 秒、8.5 GiB |
| `--restoration-model-name none --upscale relayvsr`、1920×1080 の 300 フレームを 2560×1440 に | 151 秒、8.4 GiB | 139 秒、7.8 GiB |
| LTX（kukkiri の重み）と `--upscale relayvsr`、720×480 の 890 フレームを 1080×720 に | 157 秒、13.3 GiB | 171 秒、13.5 GiB |
| LTX（kukkiri の重み）と `--secondary-restoration relayvsr`、720×480 の 890 フレーム | 173 秒、13.9 GiB | 実行していない |

- **`--upscale` の K/V キャッシュの置き場所は、修正の前後で同じだった**（上から GPU、ホストメモリ、GPU）。2 行目の判定の行は、修正前は空きを 14.0 GiB、修正後は 12.4 GiB（カード全体）と読んだ。
- 1 行目の修正前と修正後の 35 秒の差は、置き場所が同じなので修正によるものではないと見ている。原因は確かめていない。
- Linux より長いのは GPU の違い（RTX 5060 Ti と RTX 5080）による。

K/V キャッシュの置き場所を `--relayvsr-kv-cache gpu` と `cpu` で明示して、同じ 3 構成を `3decc41` で 1 回ずつ実行した。
各欄は、時間、GPU 全体のピーク、worker のホストメモリ（RSS）のピークの順である。

| 構成 | 重み | `gpu` | `cpu` |
|---|---|---|---|
| `--upscale`、1620×1080 | `fp8` | 36.9 秒、7.65 GiB、6.7 GiB | 37.2 秒、5.76 GiB、8.6 GiB |
| | `bf16` | 41.0 秒、7.69 GiB、10.7 GiB | 44.6 秒、6.02 GiB、12.6 GiB |
| `none` と `--upscale`、2560×1440 | `fp8` | VRAM 不足で失敗 | 58.3 秒、7.21 GiB、18.2 GiB |
| | `bf16` | VRAM 不足で失敗 | 66.3 秒、7.43 GiB、22.2 GiB |
| LTX と二次復元 | `fp8` | 65.2 秒、13.71 GiB、6.7 GiB | 69.1 秒、13.91 GiB、8.6 GiB |
| | `bf16` | 71.7 秒、13.92 GiB、10.7 GiB | 76.6 秒、13.91 GiB、12.6 GiB |

- **置き場所で出力は変わらない**：1620×1080 の `fp8` で、`gpu` と `cpu` の出力は全フレームがビット単位で一致した。
- **`fp8` の `--upscale` は、置き場所で時間が変わらない**：差は 0.3 秒で、`cpu` は GPU が 1.9 GiB 減り、ホストメモリが 1.9 GiB 増える。`bf16` は `cpu` が 3.6 秒（9 %）長い。
- **LTX の window では `cpu` が 4〜5 秒（6〜7 %）長く出た**：ただし、同じ構成を 2 回実行したときの差（上の表で 4.7 秒）と同じ大きさで、1 回ずつの計測では差があるとは言い切れない。GPU 全体のピークは LTX 側で決まるので、置き場所では変わらない。
- **3840×2160 を生成する構成で `gpu` を明示すると VRAM 不足で失敗する**：K/V キャッシュが 11.2 GiB になるためである。`auto` はこの構成でホストメモリを選ぶ。

### 測っていないもの

- VRAM が 8〜12 GB のカードと、20 GB 以上のカード。
- `bf16` の重みでの LTX との同居（BasicVSR++ の 1 ケースを Windows で測っただけ）。
- OS がメモリの固定を拒否する環境。
- ホストメモリが足りず `auto` が先読みを止める場面。
- Windows で、K/V キャッシュの判定が NVML への修正で変わる中間の出力（720p 入力の LTX を 1440p へ、など）の実行。読み値がほかのプロセスの使用分を含まないことは 2026-12-14 に確かめて直した。

利用者が、先読みで新しく通るようになった 2 つの出力（LTX で 1920×1080 を 3840×2160 にしたものと、768 px の window を `--secondary-restoration relayvsr` で描き直したもの）を目視し、問題は無いと判断した（2026-12-07）。

## 挙動と制約

- `--upscale swiftvr` と `--upscale relayvsr` は `--frame-generation` と併用できない（起動時エラー）。4K の生成器と worker の同居を測っていないためで、必要なら `--restoration-model-name none` で 2 回に分けて実行する。
- 拡大そのものは中断から再開できない。`swiftvr` や `relayvsr` の長時間ジョブを止めると、拡大は最初からやり直しになる（RelayVSR の `--resume` は RelayVSR のコマンドの機能で、ここからは使えない）。`--upscale-order before` で拡大が終わっていれば、その結果は再開で使い回す。
- CLI のみで、GUI には出ない。
- 「[重みの先読み](#重みの先読み--relayvsr-wan-offload)」より前の実測は `0.12.4+modi` のもので、先読みは入っていない。`0.13.0+modi` での再計測は [changes_vs_upstream.md の付録 B](changes_vs_upstream.md#付録-b-リベース履歴) に書く。

## 実装

- `jasna/session_factory.py`：`worker_upscale_writer`（worker の起動と writer の組み立て）、`worker_upscale_ltx_warning`、`relayvsr_wan_offload`（先読みを使うかの判定）、`relayvsr_reserve_bytes`（K/V キャッシュの判定に渡す jasna の取り分）。`jasna/pipeline.py` の `_frame_writer` が出力段に入れる。
- `jasna/cli_modi.py`：`--upscale` の選択肢と `--upscale-swiftvr-*` の引数、起動時の検査（`_check_worker_upscale`）。
- `jasna/upscale/first.py`：`--upscale-order before` の拡大（中間ファイルの作成、再利用、読み戻し）。`jasna/pipeline.py` の `_upscale_first` が呼び、`_run_ltx` が中間ファイルのフレームと scan 用の元動画のフレームを LTX に渡す。scan の読み込み元は `LtxSpan.scan_frames`（`jasna/ltx/spans.py`）、保存済みデータとの照合は `jasna/job_resume.py` にある。
- `jasna/upscale/clip_writer.py`：`ClipUpscaler` プロトコルと `ClipUpscaleWriter`（窓、重なり、クロスフェード）。
- `jasna/upscale/swiftvr.py`：`SwiftvrWorker`（worker の起動と wire）、`SwiftvrClipUpscaler`、倍率の選択。
- `jasna/restorer/swiftvr_frame_worker.py`：SwiftVR venv で動く worker（タイルの割り付け、合成、色補正）。モデルの扱いは `swiftvr_inline_worker.py` を path で読んで共有する。
- `jasna/upscale/stream_writer.py`：`StreamUpscaler` プロトコルと `StreamUpscaleWriter`（遅れて出るフレームと pts の対応）。
- `jasna/upscale/relayvsr.py`：`RelayvsrWorker`（worker の起動と wire）、`RelayvsrStreamUpscaler`。
- `jasna/restorer/relayvsr_frame_worker.py`：RelayVSR venv で動く worker。動画のフレームを stdin から読むジェネレーターとして `stream.frames()` に渡す。wire の定義はこのファイルの冒頭にある。
- `jasna/restorer/relayvsr_common.py`：`--relayvsr-*` のパスの検査、倍率ごとの重みの組、checkout が先読みに対応しているかの検査。
- テスト：`tests/test_frame_upscale_modi.py`、`test_clip_upscale_writer.py`、`test_swiftvr_frame_worker.py`、`test_upscale_swiftvr.py`、`test_stream_upscale_writer.py`、`test_upscale_relayvsr.py`、`test_relayvsr_frame_worker.py`、`test_upscale_first_modi.py`（いずれも CPU）。
