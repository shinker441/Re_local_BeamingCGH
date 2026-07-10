#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CITL によるパラメタライズド伝搬モデルの較正実験
(Peng et al., "Neural Holography with Camera-in-the-loop Training",
 SIGGRAPH Asia 2020, §5 のモデル学習を CNN なしの物理パラメータ版で実装)

per-image CITL (run_hw_auto.py) が「1枚の画像のために毎回カメラループを回す」のに対し、
本手法は「一度だけ較正データを撮像してモデルを学習し、以後はカメラなしで
任意画像の CGH を高品質に最適化できる」ことを狙う。

手順:
  1. 位相パターンのプール生成（複数ターゲットの SGD 途中経過 + ランダム位相）
  2. 全パターンを SLM 表示 → 撮像（データセット収集、露光固定）
  3. CalibratedPropagation の物理パラメータを学習（train/val 分割、val は
     学習に使っていないターゲット由来のパターンで汎化を確認）
  4. 評価: [naive ASM で最適化した CGH] vs [較正モデルで最適化した CGH] を
     それぞれ実機表示・撮像して PSNR 比較（カメラループはどちらも使わない）

使い方:
  conda activate citl_lpips
  python run_model_citl.py --sim          # 実機なしで全パイプライン検証
  python run_model_citl.py                # 実機実験（要: H_citl.json）
  python run_model_citl.py --dataset-dir results/model_citl_XXXX/dataset
                                          # 撮像済みデータセットを再利用して学習のみ
"""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.model import CalibratedPropagation
from citl.utils import (phase_to_u8, quantize_phase_st, make_target,
                        default_roi, psnr, scale_to_target, save_gray01)
from make_targets import generate_targets

TWO_PI = 2 * np.pi


# ---------------------------------------------------------------- helpers
def scaled_mse(a_pred, a_meas, mask):
    """マスク内で最小二乗スケール込みの振幅 MSE。"""
    r = a_pred * mask
    t = a_meas * mask
    s = (t * r).sum() / (r * r).sum().clamp_min(1e-12)
    return torch.mean((s * r - t) ** 2)


def eval_roi_psnr(cap_intensity, target_amp_np, roi):
    t, l, rh, rw = roi
    c = cap_intensity[t:t + rh, l:l + rw]
    tgt = target_amp_np[t:t + rh, l:l + rw] ** 2
    s = scale_to_target(c, tgt)
    return psnr(np.clip(s * c, 0, 1), tgt)


def sgd_phase_snapshots(target_amp, prop, roi, snap_iters, lr, two_pi_gray,
                        device):
    """プレーン ASM で SGD 最適化しつつ、指定反復で位相 u8 のスナップショットを取る。
    Peng et al. と同様に「最適化途中の位相」を較正データに使う（実際に表示される
    CGH に近い統計を持つパターン群が得られる）。"""
    phase = (TWO_PI * torch.rand_like(target_amp)).requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    snaps = []
    n_iter = max(snap_iters)
    for it in range(1, n_iter + 1):
        opt.zero_grad()
        ph_q = quantize_phase_st(phase, two_pi_gray)
        a = prop(torch.exp(1j * ph_q)).abs()
        t, l, rh, rw = roi
        r = a[t:t + rh, l:l + rw]
        tg = target_amp[t:t + rh, l:l + rw]
        s = (tg * r).sum() / (r * r).sum().clamp_min(1e-12)
        loss = torch.mean((s * r - tg) ** 2)
        loss.backward()
        opt.step()
        if it in snap_iters:
            snaps.append(phase_to_u8(phase, two_pi_gray))
    return snaps


def random_smooth_phase(slm_res, sigma, rng):
    """ガウシアン平滑化したランダム位相（滑らかな波面誤差に近い統計）。"""
    h, w = slm_res
    noise = rng.standard_normal((h, w)).astype(np.float32)
    if sigma > 0:
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    noise = (noise - noise.min()) / max(noise.max() - noise.min(), 1e-9)
    return (noise * 255).astype(np.uint8)


def optimize_cgh(forward_amp, target_amp, roi, num_iters, lr, two_pi_gray,
                 device, init_g=None):
    """任意の順伝播 forward_amp(g_float)->amplitude を通した CGH 最適化。
    g は位相の線形写像（0..255）で、8bit 量子化を straight-through で通す。
    init_g: 初期位相を与える u8 画像。較正モデル経由の最適化では naive 解を
    初期値にすることで、モデルの学習不足領域（ランダム初期値が迷い込みやすい）
    を悪用した見かけ上の最適化を抑える。"""
    if init_g is not None:
        phase = (torch.from_numpy(init_g.astype(np.float32)).to(device)
                 / two_pi_gray * TWO_PI).requires_grad_(True)
    else:
        phase = (TWO_PI * torch.rand_like(target_amp)).requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    t, l, rh, rw = roi
    tg = target_amp[t:t + rh, l:l + rw]
    for it in range(num_iters):
        opt.zero_grad()
        g = torch.remainder(phase, TWO_PI) / TWO_PI * two_pi_gray
        g = g + (g.round().clamp(0, 255) - g).detach()
        a = forward_amp(g)
        r = a[t:t + rh, l:l + rw]
        s = (tg * r).sum() / (r * r).sum().clamp_min(1e-12)
        loss = torch.mean((s * r - tg) ** 2)
        loss.backward()
        opt.step()
    return phase_to_u8(phase.detach(), two_pi_gray)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true",
                    help="実機の代わりに VirtualCamera でパイプライン検証")
    ap.add_argument("--z", type=float, default=None,
                    help="伝搬距離 [m]。省略時は H_citl.json の z_cal → config の順")
    ap.add_argument("--dataset-dir", default=None,
                    help="撮像済みデータセットを再利用（撮像をスキップ）")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--cgh-iters", type=int, default=500)
    args = ap.parse_args()

    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    o = cfg.optics
    slm_res = o.slm_res
    h, w = slm_res
    roi = default_roi(slm_res, cfg.citl.roi)
    rng = np.random.default_rng(0)

    # ---- z の決定 ----
    z = args.z
    if z is None and not args.sim and Path(cfg.h_json_path).exists():
        with open(cfg.h_json_path, "r", encoding="utf-8") as f:
            z = json.load(f).get("z_cal")
    if z is None:
        z = o.prop_dist_m
    z = float(z)

    tag = "sim" if args.sim else "hw"
    out_dir = cfg.results_dir / f"model_citl_{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    ds_dir = Path(args.dataset_dir) if args.dataset_dir else out_dir / "dataset"
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "log.txt", "w", encoding="utf-8")

    def p(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    p(f"[SETUP] mode={tag}  z={z*1000:.2f} mm  device={device}")

    # ---- 実機 or 仮想カメラ ----
    if args.sim:
        from run_sim_test import VirtualCamera
        vcam = VirtualCamera(cfg, device)
        capture_fn = vcam
        valid_mask_np = np.ones((h, w), np.float32)
        hw = None
    else:
        from citl.hardware import Hardware
        hw = Hardware(cfg, require_homography=True)
        capture_fn = hw.display_and_capture
        raw = hw.camera.capture_intensity()
        valid_mask_np = cv2.warpPerspective(
            np.ones_like(raw), hw.H, (w, h), flags=cv2.INTER_NEAREST)
        valid_mask_np = (valid_mask_np > 0.5).astype(np.float32)
    valid_mask = torch.from_numpy(valid_mask_np).to(device)

    try:
        prop_naive = ASMPropagation(slm_res, o.slm_pitch_m, o.wavelength_m, z,
                                    device=device)
        target_paths = generate_targets()  # [text, gratings, rings]
        targets_amp = {tp.stem: torch.from_numpy(
            make_target(tp, slm_res, cfg.citl.target_height_px)).to(device)
            for tp in target_paths}

        # ================= 1. 位相プール生成 =================
        snap_iters = [20, 45, 80, 130, 200, 290, 400, 500]
        train_phases, val_phases = [], []
        if args.dataset_dir is None:
            p("[1] generating phase pool (SGD snapshots + random phases)")
            # train: text + gratings の SGD 途中経過
            for name in ("text_citl", "gratings"):
                snaps = sgd_phase_snapshots(
                    targets_amp[name], prop_naive, roi, snap_iters,
                    cfg.citl.sim_lr, o.two_pi_gray, device)
                train_phases += snaps
                p(f"    {name}: {len(snaps)} snapshots")
            # train: ランダム位相（平滑 + 一様、多スケール×複数実現）
            for sigma in (0, 0, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16, 24, 32,
                          48, 64):
                train_phases.append(random_smooth_phase(slm_res, sigma, rng))
            # val: rings（学習に使わないターゲット）の SGD 途中経過 + ランダム
            val_snaps = sgd_phase_snapshots(
                targets_amp["rings"], prop_naive, roi,
                [45, 130, 290, 500], cfg.citl.sim_lr, o.two_pi_gray, device)
            val_phases += val_snaps
            for sigma in (2.5, 10, 40):
                val_phases.append(random_smooth_phase(slm_res, sigma, rng))
            p(f"[1] train={len(train_phases)} val={len(val_phases)} patterns")

            # ================= 2. 撮像 =================
            p("[2] capturing dataset")
            if hw is not None:
                hw.auto_exposure(train_phases[len(snap_iters) - 1])  # 収束済CGHで露光決定
            (ds_dir / "phases").mkdir(parents=True, exist_ok=True)
            (ds_dir / "caps").mkdir(parents=True, exist_ok=True)
            if hw is not None:
                # 再利用時に同じ露光で評価できるよう記録する
                with open(ds_dir / "meta.json", "w", encoding="utf-8") as f:
                    json.dump({"exposure_us": hw.camera.cfg.exposure_us}, f)

            def capture_set(phases, prefix):
                caps = []
                for i, g in enumerate(phases):
                    inten = capture_fn(g)
                    caps.append(inten.astype(np.float32))
                    cv2.imwrite(str(ds_dir / "phases" / f"{prefix}{i:03d}.png"), g)
                    np.save(ds_dir / "caps" / f"{prefix}{i:03d}.npy",
                            inten.astype(np.float16))
                    if (i + 1) % 10 == 0:
                        p(f"    {prefix}: {i+1}/{len(phases)}")
                return caps

            train_caps = capture_set(train_phases, "train")
            val_caps = capture_set(val_phases, "val")
        else:
            p(f"[1-2] loading dataset from {ds_dir}")
            meta_path = ds_dir / "meta.json"
            if hw is not None and meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    exp_us = json.load(f)["exposure_us"]
                hw.camera.set_exposure(exp_us)
                p(f"    restored dataset exposure: {exp_us:.0f} us")
            elif hw is not None:
                # 旧データセット（露光未記録）: 収束済CGH相当のパターンで再調整
                p("    [WARN] dataset has no exposure record; re-running "
                  "auto exposure (cross-run PSNR comparison may shift)")
            def load_set(prefix):
                phases, caps = [], []
                for f in sorted((ds_dir / "phases").glob(f"{prefix}*.png")):
                    phases.append(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
                    caps.append(np.load(ds_dir / "caps" / f"{f.stem}.npy")
                                .astype(np.float32))
                return phases, caps
            train_phases, train_caps = load_set("train")
            val_phases, val_caps = load_set("val")
            p(f"    train={len(train_phases)} val={len(val_phases)}")

        # tensor 化（振幅 = sqrt(強度)）
        def to_tensors(phases, caps):
            gs = [torch.from_numpy(g.astype(np.float32)).to(device)
                  for g in phases]
            amps = [torch.from_numpy(np.sqrt(np.clip(c, 0, None))).to(device)
                    for c in caps]
            return gs, amps
        train_g, train_a = to_tensors(train_phases, train_caps)
        val_g, val_a = to_tensors(val_phases, val_caps)

        # ================= 3. モデル学習 =================
        p(f"[3] training CalibratedPropagation ({args.epochs} epochs)")
        model = CalibratedPropagation(slm_res, o.slm_pitch_m, o.wavelength_m,
                                      z, o.two_pi_gray, device=device).to(device)
        opt = torch.optim.Adam(model.param_groups())

        def val_loss_fn(m):
            with torch.no_grad():
                losses = [float(scaled_mse(m.predict_amp(g), a, valid_mask))
                          for g, a in zip(val_g, val_a)]
            return float(np.mean(losses))

        # 学習前（= naive ASM 相当）の val 損失
        with torch.no_grad():
            naive_val = float(np.mean(
                [float(scaled_mse(prop_naive(
                    torch.exp(1j * (g / o.two_pi_gray * TWO_PI))).abs(),
                    a, valid_mask)) for g, a in zip(val_g, val_a)]))
        p(f"    naive-ASM val loss = {naive_val:.6e}")

        best_val, best_state = float("inf"), None
        hist = []
        idx = np.arange(len(train_g))
        for ep in range(args.epochs):
            rng.shuffle(idx)
            tr_losses = []
            for i in idx:
                opt.zero_grad()
                a_pred = model.predict_amp(train_g[i])
                loss = scaled_mse(a_pred, train_a[i], valid_mask)
                # 恒等写像への正則化 + LUT 平滑化（model hacking 対策）
                loss = loss + model.reg_loss()
                loss.backward()
                opt.step()
                tr_losses.append(float(loss))
            vl = val_loss_fn(model)
            hist.append([ep, float(np.mean(tr_losses)), vl])
            if vl < best_val:
                best_val = vl
                best_state = copy.deepcopy(model.state_dict())
            if ep % 5 == 0 or ep == args.epochs - 1:
                p(f"    epoch {ep:3d}  train {np.mean(tr_losses):.6e}  "
                  f"val {vl:.6e}")
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / "calibrated_model.pt")
        with open(out_dir / "train_hist.csv", "w", newline="",
                  encoding="utf-8") as f:
            cw = csv.writer(f)
            cw.writerow(["epoch", "train_loss", "val_loss"])
            cw.writerows(hist)
        beta = float(torch.sigmoid(model.beta_logit))
        dz = float(model.dz_mm)
        blur_sigma = float(torch.exp(model.log_blur_sigma).clamp(0.3, 2.5))
        p(f"[3] best val loss = {best_val:.6e} "
          f"(naive {naive_val:.6e}, {naive_val/best_val:.2f}x better)")
        p(f"    learned: beta(zero-order)={beta:.4f}  dz={dz:+.3f} mm  "
          f"blur_sigma={blur_sigma:.2f} px")

        # ================= 4. end-to-end 評価 =================
        # naive ASM / 較正モデル それぞれを通して CGH を最適化し、実機で比較。
        # どちらも最適化中はカメラを一切使わない。
        p(f"[4] end-to-end eval (CGH opt {args.cgh_iters} iters, no camera "
          "in the loop)")
        results = {}
        for name in ("text_citl", "rings"):
            ta = targets_amp[name]
            ta_np = ta.cpu().numpy()
            g_naive = optimize_cgh(
                lambda g: prop_naive(
                    torch.exp(1j * (g / o.two_pi_gray * TWO_PI))).abs(),
                ta, roi, args.cgh_iters, cfg.citl.sim_lr, o.two_pi_gray, device)
            # 較正モデル経由の最適化は naive 解を初期値にする（model hacking 対策）
            g_cal = optimize_cgh(
                lambda g: model.predict_amp(g),
                ta, roi, args.cgh_iters, cfg.citl.sim_lr, o.two_pi_gray, device,
                init_g=g_naive)

            cap_n = capture_fn(g_naive)
            cap_c = capture_fn(g_cal)
            pn = eval_roi_psnr(cap_n, ta_np, roi)
            pc = eval_roi_psnr(cap_c, ta_np, roi)
            results[name] = (pn, pc)
            save_gray01(out_dir / "eval" / f"{name}_naive.png", cap_n)
            save_gray01(out_dir / "eval" / f"{name}_calibrated.png", cap_c)
            cv2.imwrite(str(out_dir / "eval" / f"{name}_phase_naive.png"), g_naive)
            cv2.imwrite(str(out_dir / "eval" / f"{name}_phase_calibrated.png"), g_cal)
            held = " (held-out target)" if name == "rings" else ""
            p(f"    {name}{held}: naive {pn:.2f} dB -> calibrated {pc:.2f} dB "
              f"({pc-pn:+.2f} dB)")

        # ---- サマリー保存 ----
        summary = {
            "mode": tag, "z_m": z, "epochs": args.epochs,
            "cgh_iters": args.cgh_iters,
            "n_train": len(train_g), "n_val": len(val_g),
            "val_loss_naive": naive_val, "val_loss_calibrated": best_val,
            "beta_zero_order": beta, "dz_mm": dz, "blur_sigma_px": blur_sigma,
            "psnr": {k: {"naive_db": v[0], "calibrated_db": v[1],
                         "gain_db": v[1] - v[0]} for k, v in results.items()},
        }
        with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        p("=" * 60)
        for k, (pn, pc) in results.items():
            p(f"[RESULT] {k}: naive {pn:.2f} dB -> calibrated {pc:.2f} dB "
              f"(gain {pc-pn:+.2f} dB)")
        p(f"[RESULT] results -> {out_dir}")
    finally:
        if hw is not None:
            hw.close()
        log_f.close()


if __name__ == "__main__":
    main()
