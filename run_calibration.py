#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ホモグラフィ校正:
  1. 白い矩形枠ターゲットの CGH をシミュレーション SGD で計算
  2. SLM に表示して撮像
  3. 撮像画像上で再生像の矩形の四隅を TL→TR→BR→BL の順にクリック
  4. カメラ座標 → SLM グリッド(1920x1080) のホモグラフィ H を H_citl.json に保存

使い方:
  conda activate citl_lpips
  python run_calibration.py
"""

import json
import time

import cv2
import numpy as np
import torch

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.optimize import sgd_cgh
from citl.utils import phase_to_u8, default_roi
from citl.hardware import Hardware

CALIB_WINDOW = "Homography Calibration (click TL,TR,BR,BL / s=save r=reset q=quit)"


def make_calib_target(slm_res, roi):
    """ROI の外周に白枠を描いた振幅ターゲット。四隅がクリック基準になる。"""
    h, w = slm_res
    t, l, rh, rw = roi
    canvas = np.zeros((h, w), np.float32)
    th = 12  # 枠線太さ
    canvas[t:t + rh, l:l + rw] = 0.0
    canvas[t:t + th, l:l + rw] = 1.0
    canvas[t + rh - th:t + rh, l:l + rw] = 1.0
    canvas[t:t + rh, l:l + th] = 1.0
    canvas[t:t + rh, l + rw - th:l + rw] = 1.0
    return np.sqrt(canvas), (t, l, rh, rw)


def click_four_points(img_u8):
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((int(x), int(y)))

    cv2.namedWindow(CALIB_WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(CALIB_WINDOW, on_mouse)
    while True:
        disp = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
        for i, (x, y) in enumerate(pts):
            cv2.circle(disp, (x, y), 6, (0, 255, 255), -1)
            cv2.putText(disp, str(i + 1), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(CALIB_WINDOW, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyWindow(CALIB_WINDOW)
            return None
        if key == ord("r"):
            pts.clear()
        if key == ord("s") and len(pts) == 4:
            cv2.destroyWindow(CALIB_WINDOW)
            return pts


def main():
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    slm_res = cfg.optics.slm_res
    roi = default_roi(slm_res, cfg.citl.roi)

    # 1. 校正用 CGH をシミュレーションで計算
    target_amp_np, (t, l, rh, rw) = make_calib_target(slm_res, roi)
    target_amp = torch.from_numpy(target_amp_np).to(device)
    prop = ASMPropagation(slm_res, cfg.optics.slm_pitch_m,
                          cfg.optics.wavelength_m, cfg.optics.prop_dist_m,
                          device=device)
    print("[CALIB] computing calibration CGH (sim SGD)...")
    phase, _ = sgd_cgh(target_amp, prop, roi,
                       num_iters=cfg.citl.sim_iters, lr=cfg.citl.sim_lr,
                       two_pi_gray=cfg.optics.two_pi_gray)
    phase_u8 = phase_to_u8(phase, cfg.optics.two_pi_gray)

    # 2. 表示・撮像
    hw = Hardware(cfg, require_homography=False)
    try:
        hw.auto_exposure(phase_u8)
        hw.slm.show(phase_u8)
        intensity = hw.camera.capture_intensity()
    finally:
        hw.close()

    img_u8 = np.clip(intensity * 255, 0, 255).astype(np.uint8)
    # 視認性のためのガンマ補正（クリック用表示のみ）
    disp = np.clip((intensity ** 0.45) * 255, 0, 255).astype(np.uint8)

    cv2.imwrite("calib_capture.png", img_u8)
    print("[CALIB] captured -> calib_capture.png")
    print("[CALIB] 再生像の白枠の四隅を TL→TR→BR→BL の順にクリックし、s で保存")

    pts = click_four_points(disp)
    if pts is None:
        print("[CALIB] canceled")
        return

    # 3. カメラ座標 → SLM グリッド座標
    src = np.array(pts, np.float32)
    dst = np.array([[l, t], [l + rw - 1, t], [l + rw - 1, t + rh - 1],
                    [l, t + rh - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    payload = {
        "H": H.tolist(),
        "src_pts": src.tolist(),
        "dst_pts": dst.tolist(),
        "roi": [t, l, rh, rw],
        "slm_res": list(slm_res),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(cfg.h_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[CALIB] Saved -> {cfg.h_json_path}")

    # 確認用ワープ画像
    warped = cv2.warpPerspective(intensity, H, (slm_res[1], slm_res[0]))
    cv2.imwrite("calib_warped.png", np.clip(warped * 255, 0, 255).astype(np.uint8))
    print("[CALIB] warped preview -> calib_warped.png（白枠が ROI に一致していればOK）")


if __name__ == "__main__":
    main()
