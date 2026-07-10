# local_BeamingCGH — Camera-in-the-loop CGH 最適化

Basler a2A5320-23uc + JasperDisplay SLM (1920×1080, 6.4 µm) + 520 nm レーザーの
レンズレス構成（SLM → EBS1 ビームスプリッタ → カメラセンサ直接）で、
**Camera-in-the-loop (CITL) SGD** により CGH の実表示品質を改善する実験コード。

## ベースライン手法

**Peng et al., "Neural Holography with Camera-in-the-loop Training" (SIGGRAPH Asia 2020)**
の CITL-SGD をベースラインとして実装:

1. 順伝播: 位相 φ → 帯域制限 ASM 自由空間伝搬 → シミュレーション振幅 `a_sim`
2. 実機: 量子化した φ を SLM 表示 → カメラ撮像 → ホモグラフィ整列 → 実測振幅 `a_cap`
3. straight-through 置換 `a_hybrid = a_sim + (a_cap − a_sim).detach()` で
   損失は実測値で評価しつつ、勾配はシミュレータ経由で φ に逆伝播
4. Adam で φ を更新（8bit 量子化も straight-through で微分可能化）

NN の事前学習が不要で、単一ターゲット画像の品質を実機ループだけで改善できる。
ゼロ次光（未変調反射光）や LUT 非線形・照明ムラなどのモデル誤差は、
コヒーレントな成分である限り CITL ループが位相側で部分的に補償する。

## 構成

```
citl/config.py       全設定（伝搬距離・露光・反復回数など）
citl/propagation.py  帯域制限 ASM 伝搬 (PyTorch, CUDA)
citl/hardware.py     SLM 表示 (OpenCV fullscreen) / Basler 撮像 / ホモグラフィ整列
citl/optimize.py     sim-SGD (open-loop) と CITL-SGD
run_calibration.py   ホモグラフィ校正（矩形枠 CGH を表示 → 四隅クリック）
run_focus_scan.py    伝搬距離 z の較正スキャン（CITL 前に必須）
run_citl.py          実機 CITL 実験本体
run_sim_test.py      実機なしの検証（モデル誤差入り仮想カメラで CITL の効果を確認）
make_targets.py      テスト用ターゲット生成
```

## 使い方

```powershell
conda activate citl_lpips

# 0. 実機なしでパイプライン検証
python run_sim_test.py

# 1. citl/config.py の prop_dist_m をノギス実測の光路長に設定
#    （SLM面 → BS → カメラセンサ面 [m]。カメラのフランジバック ~17.5mm+センサ位置も含める）

# 2. ホモグラフィ校正（SLM に矩形枠を表示 → 撮像画像で四隅を TL→TR→BR→BL クリック → s）
python run_calibration.py

# 3. z の精密較正（実測値 ±2cm を粗スキャン → 最良値 ±4mm を細スキャン）
python run_focus_scan.py --z-min 0.18 --z-max 0.22 --z-step 0.002
python run_focus_scan.py --z-min 0.196 --z-max 0.204 --z-step 0.0005

# 4. CITL 実験
python make_targets.py
python run_citl.py --target targets/text_citl.png --z <較正したz>
python run_citl.py --target targets/text_citl.png --z 0.201 --citl-iters 200
```

結果は `results/<timestamp>/` に保存される:
open-loop / CITL の位相・撮像画像、損失曲線、ROI 内 PSNR ログ。

## 実機で重要な注意点

- **伝搬距離 `prop_dist_m`（最重要）**: レンズレス構成では z 誤差は高周波成分の
  位相回転として効くため、**1〜2 mm ずれるだけで CITL の代理勾配の方向が壊れて
  損失が発散する**（シミュレーションで確認済み）。必ず `run_focus_scan.py` で
  0.5 mm 精度まで較正してから CITL を回すこと。CITL が吸収できるのは
  LUT 非線形・照明ムラ・ゼロ次光・小さな収差などのコヒーレントなモデル誤差。
- **露光**: `run_citl.py` が自動調整するが、飽和すると `sqrt(I)` の置換が壊れるので
  ハイライトが飽和しない露光にする（99.9 percentile < 0.95 を維持）。
- **ゼロ次光**: 4f フィルタなしのため未変調光が重なる。損失は ROI（デフォルトで中央 50%）
  のみで評価し、`citl/config.py` の `target_shift` でターゲットを軸外にずらすことも可能。
- **SLM の 2π グレーレベル** (`two_pi_gray`): LUT が 520 nm で校正済みなら 255。
  ずれていても LUT 誤差として CITL がある程度補償する。
- **表示規約**: 既存 `beaming-cgh_eval` と同じく上下左右反転して送出
  (`SLMConfig.flip_h/flip_v`)。反転規約が異なる場合は校正のワープ確認画像
  `calib_warped.png` で白枠が ROI と一致するかを確認する。

## モデル較正 CITL（Peng et al. 2020 §5、run_model_citl.py）

per-image CITL と別系統として、パラメタライズド伝搬モデル
（光源複素振幅・位相 LUT・ゼロ次光混入率 β・伝搬距離補正 dz・ターゲット面振幅・
カメラ MTF ぼけ）を「表示位相→実撮像」ペア集合で較正する方式も実装済み
（[citl/model.py](citl/model.py) + [run_model_citl.py](run_model_citl.py)）。

```powershell
python run_model_citl.py --sim    # 実機なし検証
python run_model_citl.py          # 実機（要 H_citl.json、z_cal を自動読込）
python run_model_citl.py --dataset-dir results/model_citl_hw_XXXX/dataset  # 再学習のみ
```

実験結果（2026-07 実機）:
- シミュレーション検証では仮想カメラに仕込んだ真値（β=0.15, dz=+0.5mm）を
  ほぼ完全に回収し、end-to-end +16〜18 dB。
- 実機ではモデルの予測精度は naive ASM 比 20〜33 倍改善するが、
  そのモデルを通した CGH 最適化の実機ゲインは text +0.2 dB / rings -0.9 dB と
  中立〜負にとどまる。残差誤差が非構造的なコヒーレントスペックル
  （SLM 表面・ダスト・エタロン縞）で、低次元の物理パラメータでは表現できない
  ことが原因。Peng et al. が CNN 項を併用した理由と整合する。
- **本セットアップでは per-image CITL（run_hw_auto.py, +1.3〜1.4 dB）が有効な方式。**

## 大規模データセット版モデル較正（Choi et al. 2021 方式、run_model_pipeline.py）

数百枚の画像データセット（`targets/train/`）を用いた CNN 込みモデル較正。
物理パラメータ + ターゲット面 CNN（軽量 U-Net、`citl/model.py` の `TargetCNN`）。
各ステップは独立したサブコマンドで、成果物はワークスペースに保存される:

```powershell
# Step1: 位相プール生成（画像ごとに naive SGD の最終位相。GPU のみ）
python run_model_pipeline.py phases --work model_data/exp1 --n-images 200 --sgd-iters 300
# Step2: 一括撮像（実機、露光固定・中断再開可）
python run_model_pipeline.py capture --work model_data/exp1
# Step3: 学習（early stopping 付き。epoch 4-5 で val 最良になる傾向）
python run_model_pipeline.py train --work model_data/exp1 --epochs 30
# Step5: 評価（targets/valid の held-out 画像で naive vs 較正モデル）
python run_model_pipeline.py eval --work model_data/exp1
# 各コマンドは --sim で実機なし検証可能
```

実験結果（2026-07、200 枚・SGD300 回・218 ペア、model_data/exp200）:
- val 予測損失 naive 比 39.2 倍改善、blur_sigma=1.25px と物理範囲に自然収束
- **held-out 3 画像で naive 比 平均 +3.52 dB（+3.2〜+3.8、全画像で改善、目視でも劇的）**
- per-image CITL（+1.3〜1.4 dB）を上回り、かつ較正後はカメラ不要で任意画像に適用可能

## 発展（次のステップ）

- 較正データへのモデル最適化位相の追加（Peng 式交互データ拡張、Step4）
- 学習画像を 200→500 枚に拡大、CNN の容量チューニング
- 損失に LPIPS を追加（`citl_lpips` 環境に導入済み）
- HoloNet 型の直接推論 NN を較正済みモデルで学習（リアルタイム CGH 生成）
