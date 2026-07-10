# -*- coding: utf-8 -*-
"""共通ユーティリティ: 位相エンコード・ターゲット準備・評価指標。"""

from pathlib import Path

import cv2
import numpy as np
import torch


def phase_to_u8(phase: torch.Tensor, two_pi_gray: float = 255.0) -> np.ndarray:
    """位相 [rad] → SLM 表示用 uint8 画像 (0..two_pi_gray が 0..2π)。"""
    ph = torch.remainder(phase.detach(), 2 * np.pi)
    g = ph / (2 * np.pi) * two_pi_gray
    return g.round().clamp(0, 255).byte().cpu().numpy()


def quantize_phase_st(phase: torch.Tensor, two_pi_gray: float = 255.0) -> torch.Tensor:
    """8bit 量子化を straight-through 推定で微分可能に適用した位相を返す。"""
    ph = torch.remainder(phase, 2 * np.pi)
    g = ph / (2 * np.pi) * two_pi_gray
    q = g.round().clamp(0, 255) / two_pi_gray * (2 * np.pi)
    return ph + (q - ph).detach()


def make_target(img_path, slm_res, target_height_px, target_shift=(0, 0)) -> np.ndarray:
    """ターゲット画像を読み込み、SLM解像度キャンバスの指定位置に配置した
    振幅ターゲット (float32, 0..1) を返す。"""
    h, w = slm_res
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(str(img_path))
    scale = target_height_px / img.shape[0]
    tw = int(round(img.shape[1] * scale))
    img = cv2.resize(img, (tw, target_height_px), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((h, w), np.float32)
    cy, cx = h // 2 + target_shift[0], w // 2 + target_shift[1]
    y0, x0 = cy - target_height_px // 2, cx - tw // 2
    y0, x0 = max(y0, 0), max(x0, 0)
    y1, x1 = min(y0 + target_height_px, h), min(x0 + tw, w)
    canvas[y0:y1, x0:x1] = img[:y1 - y0, :x1 - x0].astype(np.float32) / 255.0

    # 強度ターゲット → 振幅ターゲット
    return np.sqrt(canvas)


def default_roi(slm_res, roi=None):
    """(top, left, height, width) の ROI。未指定なら中央 50%。"""
    h, w = slm_res
    if roi is not None:
        return roi
    return (h // 4, w // 4, h // 2, w // 2)


def crop_roi(x, roi):
    t, l, rh, rw = roi
    return x[..., t:t + rh, l:l + rw]


def psnr(a: np.ndarray, b: np.ndarray, max_val: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(max_val ** 2 / mse)


def scale_to_target(recon: np.ndarray, target: np.ndarray) -> float:
    """最小二乗スケール s = <t,r>/<r,r>。"""
    denom = float(np.sum(recon ** 2)) + 1e-12
    return float(np.sum(target * recon)) / denom


def save_gray01(path: Path, img01: np.ndarray):
    cv2.imwrite(str(path), np.clip(img01 * 255.0, 0, 255).astype(np.uint8))
