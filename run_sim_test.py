#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
実機なしで CITL パイプラインを検証するシミュレーションテスト。

「仮想カメラ」= 最適化に使う理想モデルとは意図的にずらした物理モデル:
  - 伝搬距離の誤差 (+dz)
  - SLM 位相応答の非線形 LUT 誤差
  - ガウシアン照明（最適化側は一様照明を仮定）
  - 未変調成分（ゼロ次光相当）の混入
  - センサノイズ・ガンマ

open-loop SGD の結果よりも CITL 後の「実測」PSNR が向上すれば、
勾配置換ループが正しく機能している。

使い方:
  conda activate citl_lpips
  python run_sim_test.py
"""

import numpy as np
import torch

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.optimize import sgd_cgh, citl_sgd
from citl.utils import default_roi, psnr, scale_to_target, save_gray01, make_target
from make_targets import generate_targets


class VirtualCamera:
    """モデル誤差を持つ仮想実機。phase_u8 を受け取り撮像強度を返す。"""

    def __init__(self, cfg, device):
        o = cfg.optics
        self.two_pi_gray = o.two_pi_gray
        self.device = device
        # 意図的なモデル誤差: 伝搬距離 +0.5mm
        # 注意: レンズレス構成では z 誤差は高周波成分の位相回転として効くため
        # 数 mm ずれると CITL の代理勾配が壊れる（run_focus_scan.py で較正する）。
        self.prop = ASMPropagation(o.slm_res, o.slm_pitch_m, o.wavelength_m,
                                   o.prop_dist_m + 0.0005, device=device)
        h, w = o.slm_res
        # ガウシアン照明（最適化側は一様を仮定 → 誤差要因）
        y = (torch.arange(h, device=device) - h / 2) * o.slm_pitch_m
        x = (torch.arange(w, device=device) - w / 2) * o.slm_pitch_m
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        self.src_amp = torch.exp(-(xx ** 2 + yy ** 2) / (6.0e-3) ** 2)
        # 位相 LUT 非線形誤差
        self.lut_gamma = 1.12
        # 未変調成分（ゼロ次光相当）の割合
        self.zero_order_frac = 0.15

    def __call__(self, phase_u8: np.ndarray) -> np.ndarray:
        g = torch.from_numpy(phase_u8.astype(np.float32)).to(self.device)
        # 非線形 LUT: g/255 → (g/255)^gamma * 2π
        ph = (g / self.two_pi_gray).clamp(0, 1) ** self.lut_gamma * (2 * np.pi)
        modulated = self.src_amp * torch.exp(1j * ph)
        unmodulated = self.src_amp * self.zero_order_frac
        field = (1 - self.zero_order_frac) * modulated + unmodulated
        with torch.no_grad():
            recon = self.prop(field)
            intensity = recon.abs() ** 2
            intensity = intensity / intensity.max().clamp_min(1e-12)
            intensity = intensity + 0.002 * torch.randn_like(intensity)
        return intensity.clamp(0, 1).cpu().numpy().astype(np.float32)


def main():
    cfg = Config()
    cfg.citl.sim_iters = 400
    cfg.citl.citl_iters = 120
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    slm_res = cfg.optics.slm_res
    roi = default_roi(slm_res, cfg.citl.roi)
    t, l, rh, rw = roi

    target_path = generate_targets()[0]
    target_amp_np = make_target(target_path, slm_res, cfg.citl.target_height_px)
    target_amp = torch.from_numpy(target_amp_np).to(device)
    tgt_int = target_amp_np[t:t + rh, l:l + rw] ** 2

    prop = ASMPropagation(slm_res, cfg.optics.slm_pitch_m, cfg.optics.wavelength_m,
                          cfg.optics.prop_dist_m, device=device)
    vcam = VirtualCamera(cfg, device)

    def measured_psnr(cap):
        c = cap[t:t + rh, l:l + rw]
        s = scale_to_target(c, tgt_int)
        return psnr(np.clip(s * c, 0, 1), tgt_int)

    # ---- open-loop ----
    print("== open-loop SGD ==")
    phase_init, _ = sgd_cgh(target_amp, prop, roi, num_iters=cfg.citl.sim_iters,
                            lr=cfg.citl.sim_lr, two_pi_gray=cfg.optics.two_pi_gray)
    from citl.utils import phase_to_u8
    cap0 = vcam(phase_to_u8(phase_init, cfg.optics.two_pi_gray))
    p0 = measured_psnr(cap0)
    print(f"open-loop measured PSNR = {p0:.2f} dB")

    # ---- CITL ----
    print("== CITL-SGD ==")
    phase_final, info = citl_sgd(phase_init, target_amp, prop, roi,
                                 capture_fn=vcam,
                                 num_iters=cfg.citl.citl_iters, lr=cfg.citl.citl_lr,
                                 two_pi_gray=cfg.optics.two_pi_gray, verbose=False)
    cap1 = vcam(phase_to_u8(info["best_phase"], cfg.optics.two_pi_gray))
    p1 = measured_psnr(cap1)
    print(f"CITL measured PSNR = {p1:.2f} dB (open-loop: {p0:.2f} dB, "
          f"gain {p1 - p0:+.2f} dB)")

    save_gray01("sim_test_openloop.png", cap0)
    save_gray01("sim_test_citl.png", cap1)
    save_gray01("sim_test_target.png", target_amp_np ** 2)
    print("saved: sim_test_target.png / sim_test_openloop.png / sim_test_citl.png")

    assert p1 > p0, "CITL did not improve over open-loop — check pipeline"
    print("[PASS] CITL improves measured quality in simulation")


if __name__ == "__main__":
    main()
