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
    slm_pitch_m: float = 6.4e-6           # JasperDisplay SLM 画素ピッチ
    slm_res: tuple = (1080, 1920)         # (H, W)
    # SLM面 → カメラセンサ面の伝搬距離 [m]。BS経由の光路長を実測して設定すること。
    prop_dist_m: float = 0.20
    # 位相2πに対応するグレーレベル。SLMのLUTが校正済みなら255。
    two_pi_gray: float = 255.0
    # 照明ビームの1/e^2半径 [m]。None なら一様振幅を仮定。
    beam_waist_m: float = None


@dataclass
class SLMConfig:
    monitor_index: int = 1                # SLM モニタ (screeninfo 列挙順)
    flip_h: bool = True                   # 既存セットアップの表示反転規約に合わせる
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
