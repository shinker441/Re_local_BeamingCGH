#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
実機 CITL の全自動検証スクリプト（手動クリック不要）。

手順:
  0. フラット位相を表示して基準（ゼロ次光のみ）を撮像。レーザーが暗ければ中断。
  1. フレネルレンズ位相を表示し、集光スポットのピーク強度で z を粗→細スキャン較正
  2. レンズ中心を SLM グリッド上の既知 5 点に置いてスポットを撮像し、
     重心検出 → カメラ座標→SLMグリッドのホモグラフィを自動算出
  3. open-loop SGD の CGH を表示・撮像（ベースライン PSNR）
  4. CITL-SGD を実行し、PSNR の向上を確認

結果は results/hw_auto_<timestamp>/ に保存。

使い方:
  conda activate citl_lpips
  python run_hw_auto.py            # 全自動
  python run_hw_auto.py --z 0.20   # z 既知ならスキャン範囲を ±1cm に短縮
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2
import numpy as np
import torch

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.optimize import sgd_cgh, citl_sgd
from citl.utils import (phase_to_u8, make_target, default_roi, psnr,
                        scale_to_target, save_gray01)
from citl.hardware import Hardware
from make_targets import generate_targets


# ---------------------------------------------------------------- lens phase
def max_alias_free_aperture(pitch, wavelength, z_min):
    """z 候補群の最小 z でもエイリアシングしない開口半径 [m]。
    z が大きいほどこの限界は緩くなる（z_min が最も厳しい）ので、
    z_min を基準に固定開口を決めれば全 z 候補で一貫してエイリアシングフリー。"""
    return 0.95 * z_min * wavelength / (2 * pitch)


def fresnel_lens_u8(slm_res, pitch, wavelength, z, center_px, two_pi_gray=255.0,
                    aperture_radius_m=None):
    """(cy, cx) を中心に距離 z で集光するフレネルレンズ位相の uint8 画像。

    aperture_radius_m: 開口半径を z に依らず固定する場合に指定する。
    未指定（None）の場合は従来通り z ごとにエイリアシング限界から計算するが、
    これだと z が大きい候補ほど開口が広がり集光エネルギーが増えるため、
    「合焦度」と「開口サイズ」が交絡し焦点探索の精度を悪化させる。
    z 較正スキャンでは必ず固定値を渡すこと。
    """
    h, w = slm_res
    cy, cx = center_px
    y = (np.arange(h) - cy) * pitch
    x = (np.arange(w) - cx) * pitch
    yy, xx = np.meshgrid(y, x, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    phase = -np.pi / (wavelength * z) * r2
    if aperture_radius_m is None:
        aperture_radius_m = 0.95 * z * wavelength / (2 * pitch)  # 縞周期2px の限界
    mask = r2 < aperture_radius_m ** 2
    g = np.mod(phase, 2 * np.pi) / (2 * np.pi) * two_pi_gray
    g = np.where(mask, g, 0.0)
    return np.round(g).clip(0, 255).astype(np.uint8)


def spot_metric_and_pos(cap, ref, blur_sigma=3):
    """基準（フラット位相）との差分から集光スポットのピーク値と位置を返す。"""
    diff = cv2.GaussianBlur(np.clip(cap - ref, 0, None), (0, 0), blur_sigma)
    pos = np.unravel_index(int(np.argmax(diff)), diff.shape)
    peak = float(diff[pos])
    bg = float(np.median(diff))
    return peak - bg, (int(pos[1]), int(pos[0]))  # metric, (x, y)


def centroid_around(img, xy, win=25):
    """(x,y) 近傍の重心（サブピクセル）"""
    x, y = xy
    h, w = img.shape
    x0, x1 = max(x - win, 0), min(x + win + 1, w)
    y0, y1 = max(y - win, 0), min(y + win + 1, h)
    p = np.clip(img[y0:y1, x0:x1], 0, None)
    p = p - p.min()
    tot = p.sum() + 1e-12
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return (float((xs * p).sum() / tot), float((ys * p).sum() / tot))


def make_saturation_safe_capture(hw, p, hi=0.97, backoff=0.6, max_tries=4):
    """CITL 反復中、最適化が再生像を明るくして撮像が飽和しても自動で露光を
    下げて撮り直すラッパー。

    open-loop 開始時の auto_exposure は「その時点の暗い再生像」に合わせて
    露光を固定するが、CITL は再生像の輝度・コントラストを積極的に上げていく
    ため、途中で飽和に転じることがある。一度飽和すると撮像が実質的に
    定数（真っ白）になり、勾配情報が失われて最適化が破綻する
    （2026-07-09 実験: iter20 は正常な再生像だったが iter30 以降は
    全面飽和で損失が完全に固定値へ張り付いた）。"""
    def capture(phase_u8):
        inten = hw.display_and_capture(phase_u8)
        tries = 0
        while float(inten.max()) > hi and tries < max_tries:
            new_exp = max(hw.camera.cfg.exposure_us * backoff,
                          getattr(hw.camera, "exposure_min", 16.0))
            if new_exp >= hw.camera.cfg.exposure_us - 1e-6:
                break  # 露光下限に到達、これ以上は下げられない
            p(f"    [SAT] capture saturated (max={inten.max():.3f}) -> "
              f"exposure {hw.camera.cfg.exposure_us:.0f} -> {new_exp:.0f} us")
            hw.camera.set_exposure(new_exp)
            inten = hw.display_and_capture(phase_u8)
            tries += 1
        return inten
    return capture


def spot_exposure(hw, lens_u8, p, lo=0.35, hi=0.92, max_tries=10):
    """集光スポットが飽和しない露光に調整する（最大値基準）。
    カメラの実機最小露光（hw.camera.exposure_min）を下限として使う。
    set_exposure() はクランプ済みの値を cfg.exposure_us に反映するので、
    ここでの比較は「実際に適用された値」で行われる。"""
    floor = getattr(hw.camera, "exposure_min", 20.0)
    for _ in range(max_tries):
        hw.slm.show(lens_u8)
        cap = hw.camera.capture_intensity()
        mx = float(cap.max())
        exp = hw.camera.cfg.exposure_us
        if mx > hi:
            new_exp = max(exp * 0.35, floor)
            if new_exp >= exp - 1e-6:
                p(f"    [WARN] spot max={mx:.3f} で露光下限 {exp:.1f}us でも飽和。"
                  "NDフィルタ等でレーザー光を減光してください（このまま続行）。")
                break
            p(f"    [EXP] spot max={mx:.3f} (saturated) -> exposure {new_exp:.0f} us")
            hw.camera.set_exposure(new_exp)
        elif mx < lo:
            new_exp = min(exp * 2.5, 500000.0)
            if new_exp <= exp + 1e-6:
                break
            p(f"    [EXP] spot max={mx:.3f} (dim) -> exposure {new_exp:.0f} us")
            hw.camera.set_exposure(new_exp)
        else:
            p(f"    [EXP] spot max={mx:.3f}, exposure={exp:.0f} us (OK)")
            break
    return hw.camera.cfg.exposure_us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=None,
                    help="おおよその伝搬距離 [m]（既知なら指定してスキャン短縮）")
    ap.add_argument("--z-range", type=float, default=0.01,
                    help="--z 指定時の粗スキャン半幅 [m]（手動で光学系を動かした直後は"
                        "広めに、例: 0.05）")
    ap.add_argument("--tag", default="",
                    help="結果フォルダ名・ログに付与する条件タグ（例: z1000mm_no4f）")
    ap.add_argument("--sim-iters", type=int, default=None,
                    help="未指定時は config.py の CITLConfig.sim_iters を使う")
    ap.add_argument("--sim-lr", type=float, default=None,
                    help="未指定時は config.py の CITLConfig.sim_lr を使う")
    ap.add_argument("--citl-iters", type=int, default=None,
                    help="未指定時は config.py の CITLConfig.citl_iters を使う")
    ap.add_argument("--citl-lr", type=float, default=None,
                    help="未指定時は config.py の CITLConfig.citl_lr を使う")
    ap.add_argument("--target", default=None)
    ap.add_argument("--calibration-only", action="store_true",
                    help="z/H の自動校正だけを行い、CGH/CITL 最適化は実行しない。")
    ap.add_argument("--calibration-output", default=None,
                    help="校正結果JSONの保存先。省略時は従来どおり H_citl.json。")
    args = ap.parse_args()

    cfg = Config()
    sim_iters = args.sim_iters if args.sim_iters is not None else cfg.citl.sim_iters
    sim_lr = args.sim_lr if args.sim_lr is not None else cfg.citl.sim_lr
    citl_iters = args.citl_iters if args.citl_iters is not None else cfg.citl.citl_iters
    citl_lr = args.citl_lr if args.citl_lr is not None else cfg.citl.citl_lr
    device = "cuda" if torch.cuda.is_available() else "cpu"
    o = cfg.optics
    slm_res = o.slm_res
    h, w = slm_res
    roi = default_roi(slm_res, cfg.citl.roi)
    t, l, rh, rw = roi

    tag_suffix = f"_{args.tag}" if args.tag else ""
    out_dir = cfg.results_dir / f"hw_auto_{time.strftime('%Y%m%d_%H%M%S')}{tag_suffix}"
    (out_dir / "captures").mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "log.txt", "w", encoding="utf-8")

    def p(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    if args.tag:
        p(f"[COND] tag = {args.tag}")
    p(f"[COND] --z={args.z}  --z-range={args.z_range}  target={args.target}")

    hw = Hardware(cfg, require_homography=False)
    try:
        # ---------------- 0. レーザー確認・基準撮像 ----------------
        flat = np.zeros((h, w), np.uint8)
        center = (h // 2, w // 2)

        # z 較正で使うフレネルレンズの開口半径は z 非依存の固定値にする。
        # z に比例して開口が広がる設計だと「合焦度」と「開口サイズ(集光エネルギー)」が
        # 交絡し、実際には合焦していない大きな z ほど見かけ上明るくなって
        # 誤った z がベストと判定されてしまう。スキャン範囲内で最も z が小さい候補
        # （＝最も開口が狭く制約がきつい）を基準に固定することで全候補で
        # エイリアシングフリーかつ開口サイズが揃った公平な比較になる。
        z_scan_min = (args.z - args.z_range) if args.z is not None else 0.08
        aperture_r = max_alias_free_aperture(o.slm_pitch_m, o.wavelength_m, z_scan_min)
        p(f"[0] fixed lens aperture radius = {aperture_r*1000:.2f} mm "
          f"(alias-free at z_min={z_scan_min*1000:.1f} mm)")

        lens_c = fresnel_lens_u8(slm_res, o.slm_pitch_m, o.wavelength_m,
                                 args.z or 0.20, center, o.two_pi_gray,
                                 aperture_radius_m=aperture_r)
        spot_exposure(hw, lens_c, p)      # スポットが飽和しない露光へ（最大値基準）
        hw.slm.show(flat)
        ref = hw.camera.capture_intensity()
        save_gray01(out_dir / "captures" / "ref_flat.png", ref)
        p(f"[0] flat-phase capture: mean={ref.mean():.4f} max={ref.max():.4f} "
          f"exposure={hw.camera.cfg.exposure_us:.0f}us")
        if ref.max() < 0.02:
            hw.camera.set_exposure(100000.0)
            hw.slm.show(flat)
            ref2 = hw.camera.capture_intensity()
            if ref2.max() < 0.02:
                p("[ABORT] 撮像がほぼ真っ暗です。レーザーが点灯しているか、"
                  "カメラに光が届いているか確認してください。")
                return

        # ---------------- 1. z 合焦スキャン ----------------
        if args.z is not None:
            zr = args.z_range
            z_list = np.arange(args.z - zr, args.z + zr + zr / 5, zr / 5)
        else:
            z_list = np.arange(0.08, 0.401, 0.01)
        p(f"[1] coarse z scan: {z_list[0]:.3f}..{z_list[-1]:.3f} m ({len(z_list)} pts)")

        def scan(zs):
            res = []
            for z in zs:
                u8 = fresnel_lens_u8(slm_res, o.slm_pitch_m, o.wavelength_m,
                                     float(z), center, o.two_pi_gray,
                                     aperture_radius_m=aperture_r)
                hw.slm.show(u8)
                cap = hw.camera.capture_intensity()
                m, pos = spot_metric_and_pos(cap, ref)
                res.append((float(z), m, pos, cap))
                p(f"    z={z*1000:7.1f} mm  peak={m:.4f}  at {pos}")
            return res

        coarse = scan(z_list)
        z_best, m_best, pos_best, cap_best = max(coarse, key=lambda r: r[1])
        save_gray01(out_dir / "captures" / "focus_coarse_best.png", cap_best)
        if m_best < 0.03:
            p(f"[ABORT] 集光スポットが検出できません (peak={m_best:.4f})。"
              "レーザー/光軸/露光を確認してください。")
            return
        p(f"[1] coarse best: z={z_best*1000:.1f} mm (peak={m_best:.4f})")

        # 合焦点でスポットが飽和していると z の弁別ができないため、
        # 最良 z のレンズで露光を再調整し、同露光で基準を撮り直してから再スキャン
        lens_best = fresnel_lens_u8(slm_res, o.slm_pitch_m, o.wavelength_m,
                                    z_best, center, o.two_pi_gray,
                                    aperture_radius_m=aperture_r)
        spot_exposure(hw, lens_best, p)
        hw.slm.show(flat)
        ref = hw.camera.capture_intensity()

        # 山登り方式: 最良点がスキャン境界に張り付く限り範囲を延長する
        z_c, m_fine, cap_fine = z_best, m_best, cap_best
        for step in (0.005, 0.001, 0.0005):
            # 合焦が進むとスポットが明るくなり飽和して z の弁別ができなくなるため、
            # 各レベルの開始時に露光を再調整して基準を撮り直す
            lens_c2 = fresnel_lens_u8(slm_res, o.slm_pitch_m, o.wavelength_m,
                                      z_c, center, o.two_pi_gray,
                                      aperture_radius_m=aperture_r)
            spot_exposure(hw, lens_c2, p, lo=0.35, hi=0.85)
            hw.slm.show(flat)
            ref = hw.camera.capture_intensity()
            for _ in range(12):  # 延長回数の上限
                zs = np.arange(z_c - 4 * step, z_c + 4 * step + step / 2, step)
                # 物理的に妥当な範囲のみに制限する安全域（0.2m系にも1m系にも
                # 対応できるよう広めに取る。特定距離を前提に狭くしないこと）
                zs = zs[(zs > 0.03) & (zs < 5.0)]
                res = scan(zs)
                z_new, m_new, _, cap_new = max(res, key=lambda r: r[1])
                at_edge = (abs(z_new - zs[0]) < step / 2) or (abs(z_new - zs[-1]) < step / 2)
                z_c, m_fine, cap_fine = z_new, m_new, cap_new
                if not at_edge:
                    break
                p(f"    (best at scan edge -> extending around z={z_c*1000:.1f} mm)")
            p(f"[1] step {step*1000:.1f} mm -> z={z_c*1000:.2f} mm (peak={m_fine:.4f})")
        z_cal = z_c
        save_gray01(out_dir / "captures" / "focus_fine_best.png", cap_fine)
        p(f"[1] calibrated z = {z_cal*1000:.2f} mm")

        # ---------------- 2. ホモグラフィ自動校正 ----------------
        p("[2] auto homography from 5 focal spots")
        H_mat = None
        for frac in (0.30, 0.20, 0.12):
            dy, dx = int(h * frac), int(w * frac)
            targets_slm = [(h // 2, w // 2),
                           (h // 2 - dy, w // 2 - dx), (h // 2 - dy, w // 2 + dx),
                           (h // 2 + dy, w // 2 + dx), (h // 2 + dy, w // 2 - dx)]
            cam_pts, ok = [], True
            for (cy, cx) in targets_slm:
                u8 = fresnel_lens_u8(slm_res, o.slm_pitch_m, o.wavelength_m,
                                     z_cal, (cy, cx), o.two_pi_gray,
                                     aperture_radius_m=aperture_r)
                hw.slm.show(u8)
                cap = hw.camera.capture_intensity()
                m, pos = spot_metric_and_pos(cap, ref)
                if m < 0.1 * m_fine:  # スポットがセンサ外/減衰
                    p(f"    spot at slm({cy},{cx}) too weak (peak={m:.4f}) "
                      f"-> retry smaller frac")
                    ok = False
                    break
                diff = cv2.GaussianBlur(np.clip(cap - ref, 0, None), (0, 0), 3)
                cxy = centroid_around(diff, pos)
                cam_pts.append(cxy)
                p(f"    slm(y={cy},x={cx}) -> cam({cxy[0]:.1f},{cxy[1]:.1f}) peak={m:.4f}")
            if ok:
                src = np.array(cam_pts, np.float32)
                dst = np.array([(x, y) for (y, x) in targets_slm], np.float32)
                H_mat, _ = cv2.findHomography(src, dst)
                # 残差確認
                proj = cv2.perspectiveTransform(src[None], H_mat)[0]
                res = np.linalg.norm(proj - dst, axis=1)
                p(f"    homography residuals [SLM px]: {np.round(res, 1)}")
                if res.max() > 30:
                    p("    [WARN] residual > 30 px - 校正精度が低い可能性")
                break
        if H_mat is None:
            p("[ABORT] ホモグラフィ校正に失敗しました。")
            return
        h_output = (Path(args.calibration_output) if args.calibration_output
                    else Path(cfg.h_json_path))
        h_output.parent.mkdir(parents=True, exist_ok=True)
        calibration = {
            "H": H_mat.tolist(), "auto": True, "z_cal": z_cal,
            "exposure_us": float(hw.camera.cfg.exposure_us),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "run_hw_auto calibration",
        }
        with open(h_output, "w", encoding="utf-8") as f:
            json.dump(calibration, f, indent=2)
        hw.H = np.array(H_mat, np.float64)
        p(f"[2] saved calibration -> {h_output}")
        if args.calibration_only:
            p("[DONE] calibration-only: skipping open-loop and CITL optimisation")
            return

        # ---------------- 3. open-loop ベースライン ----------------
        target_path = args.target or generate_targets()[0]
        target_amp_np = make_target(target_path, slm_res, cfg.citl.target_height_px)
        target_amp = torch.from_numpy(target_amp_np).to(device)
        tgt_int = target_amp_np[t:t + rh, l:l + rw] ** 2
        save_gray01(out_dir / "target_intensity.png", target_amp_np ** 2)

        prop = ASMPropagation(slm_res, o.slm_pitch_m, o.wavelength_m, z_cal,
                              device=device)
        p(f"[3] open-loop SGD ({sim_iters} iters, lr={sim_lr}, z={z_cal*1000:.2f} mm)")
        phase_init, _ = sgd_cgh(target_amp, prop, roi, num_iters=sim_iters,
                                lr=sim_lr, two_pi_gray=o.two_pi_gray,
                                verbose=False)
        phase_u8_init = phase_to_u8(phase_init, o.two_pi_gray)
        cv2.imwrite(str(out_dir / "phase_openloop.png"), phase_u8_init)

        hw.auto_exposure(phase_u8_init)   # 拡散像用に露光再調整
        safe_capture = make_saturation_safe_capture(hw, p)
        cap0 = safe_capture(phase_u8_init)
        c0 = cap0[t:t + rh, l:l + rw]
        s0 = scale_to_target(c0, tgt_int)
        psnr0 = psnr(np.clip(s0 * c0, 0, 1), tgt_int)
        save_gray01(out_dir / "capture_openloop.png", cap0)
        p(f"[3] open-loop PSNR (ROI, intensity) = {psnr0:.2f} dB")

        # ---------------- 4. CITL ----------------
        p(f"[4] CITL-SGD ({citl_iters} iters, lr={citl_lr})")
        rows = []

        def save_cb(it, phase, cap_int, loss):
            c = cap_int[t:t + rh, l:l + rw]
            s = scale_to_target(c, tgt_int)
            pv = psnr(np.clip(s * c, 0, 1), tgt_int)
            rows.append([it, loss, pv])
            if it % 10 == 0 or it == citl_iters - 1:
                save_gray01(out_dir / "captures" / f"citl_iter{it:04d}.png", cap_int)
                p(f"    iter {it:4d}  camera-loss {loss:.5e}  PSNR {pv:.2f} dB")

        phase_final, info = citl_sgd(
            phase_init, target_amp, prop, roi,
            capture_fn=safe_capture,
            num_iters=citl_iters, lr=citl_lr,
            two_pi_gray=o.two_pi_gray, save_callback=save_cb, verbose=False)

        best_u8 = phase_to_u8(info["best_phase"], o.two_pi_gray)
        cap1 = safe_capture(best_u8)
        c1 = cap1[t:t + rh, l:l + rw]
        s1 = scale_to_target(c1, tgt_int)
        psnr1 = psnr(np.clip(s1 * c1, 0, 1), tgt_int)
        cv2.imwrite(str(out_dir / "phase_citl_best.png"), best_u8)
        save_gray01(out_dir / "capture_citl_best.png", cap1)

        with open(out_dir / "citl_log.csv", "w", newline="", encoding="utf-8") as f:
            cw = csv.writer(f)
            cw.writerow(["iter", "camera_loss", "psnr_db"])
            cw.writerows(rows)

        p("=" * 60)
        p(f"[RESULT] open-loop PSNR = {psnr0:.2f} dB")
        p(f"[RESULT] CITL     PSNR = {psnr1:.2f} dB  (gain {psnr1 - psnr0:+.2f} dB)")
        p(f"[RESULT] z = {z_cal*1000:.2f} mm, results -> {out_dir}")
    finally:
        hw.close()
        log.close()


if __name__ == "__main__":
    main()
