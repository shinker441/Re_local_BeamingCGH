#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
伝搬距離 z の較正スキャン。

レンズレス構成では ASM の z が 1〜2 mm ずれるだけで CITL の代理勾配が壊れるため、
実験前に z を精密に求める必要がある。本スクリプトは候補 z ごとに簡易 CGH を計算し、
SLM 表示 → 撮像 → ROI 内でターゲットとの相関を評価して最良の z を報告する。

使い方（例: ノギス実測 20cm ± 2cm を 2mm 刻みで粗スキャン → 0.5mm 刻みで細スキャン）:
  conda activate citl_lpips
  python run_focus_scan.py --z-min 0.18 --z-max 0.22 --z-step 0.002
  python run_focus_scan.py --z-min 0.196 --z-max 0.204 --z-step 0.0005

事前に run_calibration.py でホモグラフィを作成しておくこと。
"""

import argparse

import numpy as np
import torch

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.optimize import sgd_cgh
from citl.utils import phase_to_u8, make_target, default_roi, scale_to_target, psnr
from citl.hardware import Hardware
from make_targets import generate_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-min", type=float, required=True)
    ap.add_argument("--z-max", type=float, required=True)
    ap.add_argument("--z-step", type=float, required=True)
    ap.add_argument("--target", default=None, help="評価用ターゲット（省略で内蔵文字）")
    ap.add_argument("--iters", type=int, default=200, help="各 z の CGH 計算反復数")
    args = ap.parse_args()

    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    slm_res = cfg.optics.slm_res
    roi = default_roi(slm_res, cfg.citl.roi)
    t, l, rh, rw = roi

    target_path = args.target or generate_targets()[0]
    target_amp_np = make_target(target_path, slm_res, cfg.citl.target_height_px)
    target_amp = torch.from_numpy(target_amp_np).to(device)
    tgt_int = target_amp_np[t:t + rh, l:l + rw] ** 2

    zs = np.arange(args.z_min, args.z_max + args.z_step / 2, args.z_step)
    print(f"[SCAN] {len(zs)} candidates: {zs[0]:.4f} .. {zs[-1]:.4f} m")

    hw = Hardware(cfg, require_homography=True)
    results = []
    try:
        exposure_set = False
        prev_phase = None
        for z in zs:
            prop = ASMPropagation(slm_res, cfg.optics.slm_pitch_m,
                                  cfg.optics.wavelength_m, float(z), device=device)
            phase, _ = sgd_cgh(target_amp, prop, roi, num_iters=args.iters,
                               lr=cfg.citl.sim_lr, init_phase=prev_phase,
                               two_pi_gray=cfg.optics.two_pi_gray, verbose=False)
            prev_phase = phase  # 隣接 z の初期値に流用して収束を速める
            phase_u8 = phase_to_u8(phase, cfg.optics.two_pi_gray)

            if not exposure_set:
                hw.auto_exposure(phase_u8)
                exposure_set = True

            cap = hw.display_and_capture(phase_u8)
            c = cap[t:t + rh, l:l + rw]
            s = scale_to_target(c, tgt_int)
            p = psnr(np.clip(s * c, 0, 1), tgt_int)
            # 相関係数（スケール不変の一致度）
            corr = float(np.corrcoef(c.ravel(), tgt_int.ravel())[0, 1])
            results.append((float(z), p, corr))
            print(f"[SCAN] z={z*1000:8.2f} mm  PSNR={p:6.2f} dB  corr={corr:.4f}")
    finally:
        hw.close()

    best = max(results, key=lambda r: r[2])
    print(f"\n[BEST] z = {best[0]*1000:.2f} mm  (PSNR {best[1]:.2f} dB, corr {best[2]:.4f})")
    print("citl/config.py の OpticsConfig.prop_dist_m をこの値に設定するか、")
    print(f"run_citl.py に --z {best[0]:.4f} を指定してください。")


if __name__ == "__main__":
    main()
