# local_BeamingCGH

JasperDisplay SLM、Basler a2A5320-23ucPRO、520 nmレーザーを用いる、自由空間ホログラムの Camera-in-the-loop (CITL) 実験コードです。

## 最初に: Python環境

通常の `python` が古いPythonを指す場合があります。以下のどちらかで `citl_lpips` 環境を使ってください。

```powershell
# condaが使える場合
conda activate citl_lpips

# condaが見つからない場合（確実な実行方法）
& "$env:USERPROFILE\miniconda3\envs\citl_lpips\python.exe" <スクリプト名> <引数>
```

例:

```powershell
& "$env:USERPROFILE\miniconda3\envs\citl_lpips\python.exe" live_zoneplate_align.py --z 1.0
```

## 主要なコード

| ファイル | 用途 | 使う場面 |
|---|---|---|
| `live_zoneplate_align.py` | ゾーンプレートまたは既存CGHをSLMに表示しつつカメラをライブ表示 | 光学系の位置・角度・焦点を合わせる |
| `run_hw_auto.py` | 画像ごとの位相直接最適化CITL | Peng et al.型のper-image CITLを行う |
| `run_model_pipeline.py` | 多数画像で伝搬モデルを学習するCITL | 学習済みモデルで新しいCGHを作る |
| `run_model_citl.py` | 小規模な旧モデル較正CITL | 簡易確認・旧実験の再現 |
| `create_cgh.py` | カメラを使わず、画像から理想CGHを計算・保存 | 通常のCGHを生成してSLM表示したいとき |
| `capture_cgh.py` | 保存済みCGHをSLMに出して1枚撮影 | CGHを手動で比較・再撮影する |
| `run_sim_test.py` | 仮想カメラでのCITL動作確認 | 実機なしでコードを確認する |
| `citl/config.py` | 共通設定 | 反復数、SLM、カメラの既定値を変える |

## 1. 光学系のライブ調整: `live_zoneplate_align.py`

カメラ映像を **ESCまたはqを押すまで** 表示し続けます。SLMには選択したパターンを表示し続けます。

```powershell
python live_zoneplate_align.py --z 1.0
```

操作:

| キー | 内容 |
|---|---|
| `f` | ゾーンプレート / 指定CGH / フラット位相を順に切替 |
| `c` | 指定CGHを表示（`--cgh`を与えた場合） |
| `[` / `]` | ゾーンプレートの設計距離を5 mm変更 |
| `+` / `-` | カメラ露光を変更 |
| `a` | 自動露出 |
| `s` | 現在のカメラ画像を`alignment_snapshots/`へ保存 |
| `ESC` または `q` | 終了 |

保存済みCGHを、z=1mのライブ映像と一緒に確認する例:

```powershell
python live_zoneplate_align.py --z 1.0 --cgh phases/0801_sgd_asm.png
```

このツールはCGHを計算しません。先に`create_cgh.py`等で作った位相画像を`--cgh`で渡します。

## 2. 理想CGHの生成: `create_cgh.py`

カメラやCITLは使わず、入力画像からシミュレーションのみで8 bit位相CGHを作ります。通常のCGHをまずSLMに出して光学系を確認したいときに使います。

```powershell
# 0801.pngから、z=1.0mのSGD-ASM CGHを300回で生成
python create_cgh.py --input targets/valid/0801.png --output phases/0801_sgd_asm.png --z 1.0 --algorithm sgd --propagation asm --iters 300
```

主な引数:

| 引数 | 内容 |
|---|---|
| `--input <画像>` | CGH化したいターゲット画像 |
| `--output <PNG>` | 保存する8 bit位相CGH |
| `--z <m>` | 伝搬距離 |
| `--algorithm sgd` / `gs` | SGDまたはGerchberg-Saxton法 |
| `--propagation asm` / `fresnel` | 伝搬モデル |
| `--iters <回数>` | 最適化反復数 |
| `--preset neural-holography` | Peng et al.に近い2倍パディングASM設定（既定値） |

生成した後は、ライブ確認または個別撮影に使えます。

```powershell
python live_zoneplate_align.py --z 1.0 --cgh phases/0801_sgd_asm.png
python capture_cgh.py phases/0801_sgd_asm.png --auto-exposure --align
```

## 3. 位相直接最適化CITL: `run_hw_auto.py`

Peng et al. (2020) の per-image CITL に相当します。以下を自動で行います。

1. フレネルレンズを使った伝搬距離zの較正
2. 5点スポットを使ったカメラ・SLMホモグラフィの較正
3. シミュレーションのみでopen-loop CGHを生成
4. SLM表示とカメラ撮像を繰り返して、位相を直接補正

```powershell
# 例: 1.0m、4fなし、0801を使う
python run_hw_auto.py --z 1.0 --z-range 0.05 --tag z1000mm_no4f --target targets/valid/0801.png
```

| 引数 | 内容 |
|---|---|
| `--target <画像パス>` | 再生したいターゲット。省略時は内蔵文字画像 |
| `--z <m>` | おおよそのカメラ距離 |
| `--z-range <m>` | z探索の半幅。1mなら`0.05`程度を推奨 |
| `--tag <名前>` | 結果フォルダに付ける実験条件名 |
| `--sim-iters <回数>` | open-loopの反復数。未指定時は`config.py` |
| `--citl-iters <回数>` | CITL反復数。未指定時は`config.py` |

出力先:

```text
results/hw_auto_<日時>_<tag>/
  target_intensity.png       # ターゲット
  phase_openloop.png         # open-loop CGH
  capture_openloop.png       # open-loopの実機撮像
  phase_citl_best.png        # CITL補正後CGH
  capture_citl_best.png      # CITL補正後の実機撮像
  citl_log.csv               # 各反復の損失・PSNR
  log.txt                    # 実験ログ
```

## 4. モデル較正CITL: `run_model_pipeline.py`

多数の位相・実測画像ペアで、物理伝搬モデルとCNN補正を学習するオフラインCITLです。

```text
Step 1: 学習画像からCGH位相プールを生成（GPUのみ）
Step 2: 全位相をSLMに表示してカメラで一括撮像（実機）
Step 3: 位相・実測画像ペアでモデル学習（GPUのみ）
Step 5: 未学習画像でnaiveと較正モデルを比較（実機）
```

標準例（`targets/train`の先頭200枚、各300反復）:

```powershell
# Step 1
python run_model_pipeline.py phases --work model_data/exp200 --n-images 200 --sgd-iters 300

# Step 2
python run_model_pipeline.py capture --work model_data/exp200

# Step 3
python run_model_pipeline.py train --work model_data/exp200 --epochs 30

# Step 5
python run_model_pipeline.py eval --work model_data/exp200
```

距離や4f有無などの条件を変えたときは、`--work`を必ず別名にしてください。

```powershell
python run_model_pipeline.py phases --work model_data/exp200_z1000mm_no4f --n-images 200 --sgd-iters 300
```

評価を1画像に限定する例:

```powershell
# targets/valid_0801/には0801.pngだけを置く
python run_model_pipeline.py eval --work model_data/exp200_z1000mm_no4f --targets-dir targets/valid_0801
```

出力先:

```text
model_data/<work名>/
  phases/              # Step 1のCGH位相
  caps/                # Step 2のカメラデータ
  model.pt             # Step 3の学習済みモデル
  capture_meta.json    # 撮像時の露光等
  eval/                # Step 5の評価結果
    <id>_phase_naive.png
    <id>_naive.png
    <id>_phase_calibrated.png
    <id>_calibrated.png
    run_config.json
```

## 5. 小規模モデル較正: `run_model_citl.py`

`run_model_citl.py`は、少数の位相パターンを撮像して物理パラメータ中心の伝搬モデルを学習する、初期の簡易実装です。通常の本実験には、500枚規模の学習データを扱える`run_model_pipeline.py`を使ってください。

```powershell
# 実機なしでパイプライン確認
python run_model_citl.py --sim

# 小規模な実機較正・評価
python run_model_citl.py --epochs 200 --cgh-iters 500

# 既存データセットを再利用して学習・評価だけ行う
python run_model_citl.py --dataset-dir results/model_citl_hw_XXXX/dataset --epochs 200
```

| 引数 | 内容 |
|---|---|
| `--sim` | 仮想カメラのみで実行 |
| `--z <m>` | 使用する伝搬距離を指定 |
| `--dataset-dir <フォルダ>` | 既に撮像済みのデータセットを再利用 |
| `--epochs <回数>` | モデル学習エポック数（既定200） |
| `--cgh-iters <回数>` | 評価CGHの最適化回数（既定500） |

## 6. 保存済みCGHを個別撮影: `capture_cgh.py`

```powershell
python capture_cgh.py model_data/exp200/eval/0801_phase_calibrated.png --auto-exposure --align
```

出力は`camera_capture/`へ保存されます。ファイル名には日時とCGHファイル名が入ります。

| 引数 | 内容 |
|---|---|
| `--auto-exposure` | 撮影前に自動露出を行う |
| `--exposure <us>` | 露光を指定する |
| `--align` | `H_citl.json`でSLM座標系に整列して保存する |

## 7. 名前が似たスクリプトの使い分け

| 目的 | 使うファイル | カメラループ | 出力 |
|---|---|---|---|
| 光学系の手動調整 | `live_zoneplate_align.py` | ライブ映像のみ | 必要時にスナップショット |
| 通常の理想CGHを作る | `create_cgh.py` | なし | 位相PNG |
| 既存CGHを1枚撮影 | `capture_cgh.py` | 1回 | `camera_capture/`の撮像PNG |
| 1画像ごとにCITL位相補正 | `run_hw_auto.py` | 各反復であり | `results/hw_auto_*/` |
| 多数画像でモデル自体を学習 | `run_model_pipeline.py` | Step 2のみあり | `model_data/<work>/` |
| 小規模・旧式のモデル較正 | `run_model_citl.py` | あり | `results/model_citl_*/` |

## 8. 補助・旧スクリプト

| ファイル | 内容 |
|---|---|
| `run_sim_test.py` | 実機なしの仮想カメラによるCITL確認。実機品質評価には使わない |
| `make_targets.py` | 内蔵ターゲット画像を生成 |
| `run_calibration.py` | 手動クリック式の旧ホモグラフィ較正 |
| `run_focus_scan.py` | 手動指定範囲でzを走査する補助ツール |
| `run_citl.py` | 初期版per-image CITL。通常は`run_hw_auto.py`を使用 |
| `run_model_citl.py` | 小規模な旧モデル較正。通常は`run_model_pipeline.py`を使用 |

## 共通設定: `citl/config.py`

主に変更する設定:

| 設定 | 内容 |
|---|---|
| `OpticsConfig.wavelength_m` | レーザー波長（現在520nm） |
| `OpticsConfig.prop_dist_m` | 初期z値。実験本体では自動較正値が優先される |
| `SLMConfig.monitor_index` | SLMを表示するモニタ番号 |
| `SLMConfig.flip_h`, `flip_v` | SLMの物理的反転への補正 |
| `CameraConfig.exposure_us` | 開始露光。実験中は自動調整される場合がある |
| `CameraConfig.avg_frames` | 平均するカメラフレーム数 |
| `CITLConfig.sim_iters`, `sim_lr` | open-loop CGHの反復数・学習率 |
| `CITLConfig.citl_iters`, `citl_lr` | per-image CITLの反復数・学習率 |
| `CITLConfig.target_height_px` | SLM座標上のターゲット高さ |

## 重要なフォルダ

| パス | 内容 | GitHub |
|---|---|---|
| `targets/train/` | モデル学習用画像 | 除外（大容量） |
| `targets/valid/` | 評価用の未学習画像 | 含める |
| `H_citl.json` | 現在のカメラ位置のz・ホモグラフィ | 除外。位置を動かしたら再作成 |
| `results/` | per-image CITL実験結果 | 除外（大容量） |
| `model_data/` | モデル較正データ・学習済みモデル | 除外（大容量） |
| `camera_capture/` | 手動撮影画像 | 除外 |

## 注意

- カメラ、SLM、ビームスプリッタ、4f系を動かした後は、z・ホモグラフィを再較正してください。
- 条件を変えた実験は、per-image CITLでは`--tag`、モデル較正では`--work`を変えて保存先を分けてください。
- 4fフィルタなしではゼロ次光・高次回折光が再生像に重なります。
- 各実験フォルダの`log.txt`や`run_config.json`を、条件と数値結果の記録として残してください。
