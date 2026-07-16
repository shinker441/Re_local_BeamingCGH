# -*- coding: utf-8 -*-
"""
CITL 実験の共通設定。

実機に合わせて必ず確認する項目:
  - PROP_DIST_M : SLM面からカメラセンサ面までの光路長 [m]（BS経由の実測値に置き換える）
  - SLM_MONITOR_INDEX : SLM が接続されているモニタ番号（screeninfo の列挙順）
  - EXPOSURE_US : レーザー強度に合わせて飽和しない値に調整
"""

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class OpticsConfig:
    wavelength_m: float = 520e-9          # レーザー波長
    # Thorlabs EXULUS-4K1/M SLM 画素ピッチ（JasperDisplay 6.4um から変更、2026-07 換装）
    # 出典: https://www.thorlabs.com/thorproduct.cfm?partnumber=EXULUS-4K1
    slm_pitch_m: float = 3.74e-6
    slm_res: tuple = (2160, 3840)         # (H, W) 4K UHD (旧: 1080, 1920)
    # SLM面 → カメラセンサ面の伝搬距離 [m]。BS経由の光路長を実測して設定すること。
    # SLM換装によりカメラ相対位置が変わっている可能性が高いので要再較正。
    prop_dist_m: float = 0.20
    # 位相2πに対応するグレーレベル。
    # EXULUS-4K1 の仕様上の位相範囲は「2π at 633nm」であり、複屈折による
    # 位相遅延は波長にほぼ反比例するため、実験波長520nmでは同じグレー値でも
    # 633nm換算より大きい位相振幅になる（633/520 ≈ 1.22倍の2π相当が乗る）。
    # このため 255 では 2π を超えて折り返す可能性が高く、実機でのLUT較正
    # （またはメーカー提供の520nm用LUTファイル）で確認するまでは暫定値。
    two_pi_gray: float = 255.0
    # 照明ビームの1/e^2半径 [m]。None なら一様振幅を仮定。
    beam_waist_m: float = None


@dataclass
class SLMConfig:
    # SLM モニタ (screeninfo 列挙順)。EXULUS-4K1/M 換装後は再確認が必要
    # （新しいディスプレイとしてOSに認識される順序が変わっている可能性がある）。
    monitor_index: int = 1
    # flip_h/flip_v/invert は JasperDisplay 機での実測に基づく値。
    # EXULUS-4K1/M は別ハードウェア・別ドライバのため未検証。
    # slm_test_display.py --auto-check や目視で像の向きを確認して補正すること。
    flip_h: bool = True
    flip_v: bool = True
    invert: bool = False                  # 255-x 反転（既存 capture_batch.py の規約は True だが
                                          # 本パイプラインは位相を直接生成するため False）
    settle_ms: int = 120                  # 表示後の安定待ち
    display_pump_ms: int = 10


@dataclass
class CameraConfig:
    cam_index: int = 0
    cam_serial: str = ""
    exposure_us: float = 8000.0
    gain: float = 0.0
    avg_frames: int = 10                   # 撮像平均枚数（ノイズ低減）
    discard_frames: int = 2               # SLM更新直後の捨て撮り
    timeout_ms: int = 2000
    # 520nm なので Bayer カラー機ではGチャンネルを使う
    use_green_channel: bool = True
    # 撮像系の実効ガンマ既知なら線形化に使う（Basler は Gamma=1 に設定するので通常 1.0）
    gamma: float = 1.0


@dataclass
class CITLConfig:
    # ---- シミュレーション事前最適化 (open-loop SGD) ----
    sim_iters: int = 500
    sim_lr: float = 0.05
    # ---- Camera-in-the-loop SGD (Peng et al. 2020) ----
    citl_iters: int = 150
    citl_lr: float = 0.02
    # 損失を評価する ROI（ターゲット掲載領域）。(top, left, height, width) を SLM 解像度グリッド上で指定。
    # None なら中央 50% 領域。
    roi: tuple = None
    # ターゲットを置く中心オフセット (dy, dx) [pixel]。ゼロ次光を避けたい場合に少しずらす。
    target_shift: tuple = (0, 0)
    # ターゲット画像の表示サイズ（SLMグリッド上の高さpixel）
    target_height_px: int = 540
    save_every: int = 10                  # 中間結果保存間隔


@dataclass
class Config:
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    slm: SLMConfig = field(default_factory=SLMConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    citl: CITLConfig = field(default_factory=CITLConfig)
    h_json_path: Path = BASE_DIR / "H_citl.json"
    results_dir: Path = BASE_DIR / "results"
