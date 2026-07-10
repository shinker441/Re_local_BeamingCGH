#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Camera-in-the-loop CGH 最適化の実機実験
(ベースライン: Peng et al., "Neural Holography with Camera-in-the-loop Training",
 SIGGRAPH Asia 2020 の CITL-SGD)

手順:
  1. シミュレーション SGD で初期位相を計算（open-loop ベースライン）
  2. 初期位相を表示・撮像（比較用）
  3. CITL-SGD: 各反復で 表示→撮像→振幅置換→誤差逆伝播→位相更新
  4. 結果（位相・撮像・損失曲線・PSNR）を results/<timestamp>/ に保存

使い方:
  conda activate citl_lpips
  python run_citl.py --target targets/target.png
  python run_citl.py --target targets/target.png --z 0.25 --citl-iters 200

事前に run_calibration.py でホモグラフィを作成しておくこと。
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.optimize import sgd_cgh, citl_sgd
from citl.utils import (phase_to_u8, make_target, default_roi, crop_roi,
                        psnr, scale_to_target, save_gray01)
from citl.hardware import Hardware


def eval_capture(cap_intensity, target_amp_np, roi):
    """撮像強度 → ROI 内 PSNR（強度領域, 最小二乗スケール後）"""
    t, l, rh, rw = roi
    cap = cap_intensity[t:t + rh, l:l + rw]
    tgt = (target_amp_np[t:t + rh, l:l + rw]) ** 2  # 振幅→強度
    s = scale_to_target(cap, tgt)
    return psnr(np.clip(s * cap, 0, 1), tgt), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="ターゲット画像パス")
    ap.add_argument("--z", type=float, default=None, help="伝搬距離 [m]（実測値）")
    ap.add_argument("--sim-iters", type=int, default=None)
    ap.add_argument("--citl-iters", type=int, default=None)
    ap.add_argument("--citl-lr", type=float, default=None)
    args = ap.parse_args()

    cfg = Config()
    if args.z is not None:
        cfg.optics.prop_dist_m = args.z
    if args.sim_iters is not None:
        cfg.citl.sim_iters = args.sim_iters
    if args.citl_iters is not None:
        cfg.citl.citl_iters = args.citl_iters
    if args.citl_lr is not None:
        cfg.citl.citl_lr = args.citl_lr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    slm_res = cfg.optics.slm_res
    roi = default_roi(slm_res, cfg.citl.roi)

    out_dir = cfg.results_dir / time.strftime("%Y%m%d_%H%M%S")
    (out_dir / "captures").mkdir(parents=True, exist_ok=True)
    (out_dir / "phases").mkdir(parents=True, exist_ok=True)

    # ---- ターゲット準備 ----
    target_amp_np = make_target(args.target, slm_res,
                                cfg.citl.target_height_px, cfg.citl.target_shift)
    target_amp = torch.from_numpy(target_amp_np).to(device)
    save_gray01(out_dir / "target_intensity.png", target_amp_np ** 2)

    prop = ASMPropagation(slm_res, cfg.optics.slm_pitch_m,
                          cfg.optics.wavelength_m, cfg.optics.prop_dist_m,
                          device=device)

    # ---- 1. open-loop（シミュレーションのみ）SGD ----
    print(f"[1/3] simulation SGD ({cfg.citl.sim_iters} iters, z={cfg.optics.prop_dist_m} m)")
    phase_init, sim_losses = sgd_cgh(
        target_amp, prop, roi, num_iters=cfg.citl.sim_iters, lr=cfg.citl.sim_lr,
        two_pi_gray=cfg.optics.two_pi_gray)
    phase_u8_init = phase_to_u8(phase_init, cfg.optics.two_pi_gray)
    cv2.imwrite(str(out_dir / "phase_openloop.png"), phase_u8_init)

    # ---- 2. 実機接続・初期評価 ----
    hw = Hardware(cfg, require_homography=True)
    try:
        print("[2/3] auto exposure & open-loop capture")
        hw.auto_exposure(phase_u8_init)
        cap0 = hw.display_and_capture(phase_u8_init)
        psnr0, _ = eval_capture(cap0, target_amp_np, roi)
        save_gray01(out_dir / "capture_openloop.png", cap0)
        print(f"[EVAL] open-loop PSNR (ROI, intensity) = {psnr0:.2f} dB")

        # ---- 3. CITL-SGD ----
        print(f"[3/3] CITL-SGD ({cfg.citl.citl_iters} iters)")
        log_rows = []

        def save_cb(it, phase, cap_intensity, loss):
            if it % cfg.citl.save_every == 0 or it == cfg.citl.citl_iters - 1:
                p, _ = eval_capture(cap_intensity, target_amp_np, roi)
                log_rows.append([it, loss, p])
                save_gray01(out_dir / "captures" / f"iter{it:04d}.png", cap_intensity)
                cv2.imwrite(str(out_dir / "phases" / f"iter{it:04d}.png"),
                            phase_to_u8(phase, cfg.optics.two_pi_gray))
                print(f"[EVAL] iter {it:4d} PSNR = {p:.2f} dB")

        phase_final, info = citl_sgd(
            phase_init, target_amp, prop, roi,
            capture_fn=hw.display_and_capture,
            num_iters=cfg.citl.citl_iters, lr=cfg.citl.citl_lr,
            two_pi_gray=cfg.optics.two_pi_gray, save_callback=save_cb)

        # ---- 最良位相で最終評価 ----
        best_u8 = phase_to_u8(info["best_phase"], cfg.optics.two_pi_gray)
        cap_final = hw.display_and_capture(best_u8)
        psnr_final, _ = eval_capture(cap_final, target_amp_np, roi)
        cv2.imwrite(str(out_dir / "phase_citl_best.png"), best_u8)
        save_gray01(out_dir / "capture_citl_best.png", cap_final)
        print(f"[EVAL] CITL best PSNR (ROI, intensity) = {psnr_final:.2f} dB "
              f"(open-loop: {psnr0:.2f} dB)")
    finally:
        hw.close()

    # ---- ログ保存 ----
    with open(out_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iter", "camera_loss", "psnr_db"])
        w.writerows(log_rows)
    np.save(out_dir / "citl_losses.npy", np.array(info["losses"]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(info["losses"], label="camera loss")
        ax[0].plot(info["sim_losses"], label="sim loss", alpha=0.6)
        ax[0].set_xlabel("iteration"); ax[0].set_yscale("log"); ax[0].legend()
        rows = np.array(log_rows)
        if len(rows):
            ax[1].plot(rows[:, 0], rows[:, 2], "o-")
            ax[1].axhline(psnr0, ls="--", c="gray", label="open-loop")
            ax[1].set_xlabel("iteration"); ax[1].set_ylabel("PSNR [dB]"); ax[1].legend()
        fig.tight_layout()
        fig.savefig(out_dir / "curves.png", dpi=120)
    except Exception as e:
        print("[WARN] plot failed:", e)

    print(f"[DONE] results -> {out_dir}")


if __name__ == "__main__":
    main()
