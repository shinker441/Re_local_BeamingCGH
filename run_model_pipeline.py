#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大規模画像データセットを用いたモデル較正 CITL パイプライン
(ベースライン: Choi et al., "Neural 3D Holography", SIGGRAPH Asia 2021 の
 オフライン CNNprop 学習方式。物理パラメータ + ターゲット面 CNN)

Step 1/2/3/5 を独立サブコマンドとして実行する（各ステップの成果物は
ワークスペースディレクトリに保存され、次ステップが読み込む）:

  # Step 1: 位相プール生成（GPU のみ、実機不要）
  python run_model_pipeline.py phases --work model_data/exp1 --n-images 200 --sgd-iters 300

  # Step 2: 一括撮像（実機。--sim で仮想カメラ検証も可）
  python run_model_pipeline.py capture --work model_data/exp1

  # Step 3: モデル学習（GPU のみ、実機不要）
  python run_model_pipeline.py train --work model_data/exp1 --epochs 30

  # Step 5: 評価（実機。targets/valid の画像で naive vs 較正モデルを比較）
  python run_model_pipeline.py eval --work model_data/exp1

ワークスペース構成:
  work/
    phases/pool_XXXX.png     表示する位相パターン（u8）
    phases_meta.json         各パターンの由来・train/val 分割・z など
    caps/pool_XXXX.npy       撮像強度（float16, SLM グリッド整列済み）
    capture_meta.json        露光・撮像日時
    mask.npy                 カメラ視野の有効領域マスク
    model.pt                 学習済みモデル
    train_hist.csv           学習曲線
    eval/                    評価結果（画像・run_config.json）
"""

import argparse
import copy
import csv
import json
import subprocess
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
# Step 1 の初期CGHだけは Peng et al. の理想モデルと同一の実装を使う。
# 以降の撮像・モデル較正・評価の経路には使用しない。
from create_cgh import (NEURAL_IMAGE_RES, NEURAL_ROI_RES, NeuralHolographyASM,
                        central_roi, neural_holography_target,
                        phase_to_u8_neural)

TWO_PI = 2 * np.pi
BASE = Path(__file__).resolve().parent


# ================================================================ 共通
def calibration_path(work):
    return Path(work) / "optical_calibration.json"


def load_optical_calibration(work, required=False):
    path = calibration_path(work)
    if not path.exists():
        if required:
            raise RuntimeError(
                f"Optical calibration not found: {path}\n"
                "Run `run_model_pipeline.py prepare` (or `calibrate`) first.")
        return None
    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)
    if "z_cal" not in result or "H" not in result:
        raise RuntimeError(f"Invalid optical calibration file: {path}")
    return result


def resolve_z(cfg, z_arg, sim, work=None):
    if z_arg is not None:
        return float(z_arg)
    if not sim and work is not None:
        calibration = load_optical_calibration(work)
        if calibration is not None:
            return float(calibration["z_cal"])
    if not sim and Path(cfg.h_json_path).exists():
        with open(cfg.h_json_path, "r", encoding="utf-8") as f:
            z = json.load(f).get("z_cal")
        if z is not None:
            return float(z)
    return float(cfg.optics.prop_dist_m)


def scaled_mse(a_pred, a_meas, mask):
    r = a_pred * mask
    t = a_meas * mask
    dims = tuple(range(r.dim() - 2, r.dim()))
    s = (t * r).sum(dims, keepdim=True) / \
        (r * r).sum(dims, keepdim=True).clamp_min(1e-12)
    return torch.mean((s * r - t) ** 2)


def eval_roi_psnr(cap_intensity, target_amp_np, roi):
    t, l, rh, rw = roi
    c = cap_intensity[t:t + rh, l:l + rw]
    tgt = target_amp_np[t:t + rh, l:l + rw] ** 2
    s = scale_to_target(c, tgt)
    return psnr(np.clip(s * c, 0, 1), tgt)


def make_capture_fn(cfg, sim, device, calibration=None):
    """(capture_fn, valid_mask, hw) を返す。sim=True なら VirtualCamera。"""
    h, w = cfg.optics.slm_res
    if sim:
        from run_sim_test import VirtualCamera
        vcam = VirtualCamera(cfg, device)
        return vcam, np.ones((h, w), np.float32), None
    from citl.hardware import Hardware
    # H は条件ごとの work/optical_calibration.json を優先する。これにより
    # 0.2 m と 1.0 m の実験が同じグローバル H_citl.json を共有しない。
    hw = Hardware(cfg, require_homography=calibration is None)
    if calibration is not None:
        hw.H = np.asarray(calibration["H"], dtype=np.float64)
        if calibration.get("exposure_us") is not None:
            hw.camera.set_exposure(float(calibration["exposure_us"]))
        print(f"[HW] Loaded work calibration: z={float(calibration['z_cal'])*1000:.2f} mm")
    raw = hw.camera.capture_intensity()
    mask = cv2.warpPerspective(np.ones_like(raw), hw.H, (w, h),
                               flags=cv2.INTER_NEAREST)
    mask = (mask > 0.5).astype(np.float32)
    return hw.display_and_capture, mask, hw


# ================================================================ Optical calibration
def cmd_calibrate(args):
    """Reuse run_hw_auto's z scan, 5-spot H fit and spot exposure adjustment.

    The numerical CGH/model/CITL routines are not run here.  The resulting
    calibration belongs to this work directory, rather than H_citl.json.
    """
    if args.sim:
        raise RuntimeError("Hardware optical calibration cannot run with --sim.")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    output = calibration_path(work)
    command = [sys.executable, str(BASE / "run_hw_auto.py"),
               "--calibration-only", "--calibration-output", str(output)]
    if args.z is not None:
        command.extend(["--z", str(args.z)])
    command.extend(["--z-range", str(args.z_range)])
    print("[calibrate] running z/H/exposure auto-calibration", flush=True)
    subprocess.run(command, cwd=str(BASE), check=True)
    calibration = load_optical_calibration(work, required=True)
    print(f"[calibrate] saved {output}: z={float(calibration['z_cal'])*1000:.2f} mm, "
          f"exposure={float(calibration.get('exposure_us', 0)):.0f} us", flush=True)


def cmd_prepare(args):
    """Run optical calibration, then generate the Step 1 phase pool at z_cal."""
    cmd_calibrate(args)
    # ``--z`` is a calibration-search centre for prepare.  Step 1 must use
    # the fitted z_cal written by cmd_calibrate, not that approximate centre.
    phase_args = copy.copy(args)
    phase_args.z = None
    cmd_phases(phase_args)


def cmd_all(args):
    """Run calibration and all model-CITL pipeline steps in order."""
    if args.sim:
        raise RuntimeError(
            "`all --sim` is not supported because automatic optical calibration "
            "requires the real camera and SLM. Run the individual simulated steps instead.")
    cmd_calibrate(args)
    phase_args = copy.copy(args)
    # As in prepare, use the measured z_cal rather than the scan-centre --z.
    phase_args.z = None
    phase_args.batch = args.phase_batch
    cmd_phases(phase_args)
    cmd_capture(args)
    train_args = copy.copy(args)
    train_args.batch = args.train_batch
    cmd_train(train_args)
    cmd_eval(args)


# ================================================================ Step 1
def sgd_cgh_batch(targets_amp, prop, roi, num_iters, lr, lr_s):
    """Peng et al. 型の理想モデルSGDを複数画像で並列に実行する。

    ``create_cgh.py --preset neural-holography`` と同じ、未量子化位相・
    学習可能な輝度スケール・ROI振幅MSEである。量子化は最終PNG保存時だけ
    に適用する。Step 1 でのみ使用する。
    """
    t, l, rh, rw = roi
    phase = (-0.5 + torch.rand_like(targets_amp)).requires_grad_(True)
    tg = targets_amp[:, t:t + rh, l:l + rw]
    scale = tg.mean((1, 2), keepdim=True).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": phase},
        {"params": scale, "lr": lr_s},
    ], lr=lr)
    for _ in range(num_iters):
        opt.zero_grad(set_to_none=True)
        a = prop(torch.exp(1j * phase)).abs()
        r = a[:, t:t + rh, l:l + rw]
        loss = torch.mean((scale * r - tg) ** 2)
        loss.backward()
        opt.step()
    return [phase_to_u8_neural(phase[i]) for i in range(phase.shape[0])]


def random_smooth_phase(slm_res, sigma, rng):
    h, w = slm_res
    noise = rng.standard_normal((h, w)).astype(np.float32)
    if sigma > 0:
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    noise = (noise - noise.min()) / max(noise.max() - noise.min(), 1e-9)
    return (noise * 255).astype(np.uint8)


def fresnel_lens_phase(slm_res, pitch, wavelength, z, center_px, two_pi_gray):
    h, w = slm_res
    cy, cx = center_px
    y = (np.arange(h) - cy) * pitch
    x = (np.arange(w) - cx) * pitch
    yy, xx = np.meshgrid(y, x, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    r_ap = 0.95 * 0.08 * wavelength / (2 * pitch)
    g = np.mod(-np.pi / (wavelength * z) * r2, TWO_PI) / TWO_PI * two_pi_gray
    return np.where(r2 < r_ap ** 2, g, 0.0).round().astype(np.uint8)


def cmd_phases(args):
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    o = cfg.optics
    slm_res = o.slm_res
    if tuple(slm_res) != NEURAL_IMAGE_RES:
        raise ValueError("Step 1 Peng preset requires a 1080x1920 SLM grid.")
    roi = central_roi(slm_res, NEURAL_ROI_RES)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    work = Path(args.work)
    z = resolve_z(cfg, args.z, args.sim, work)
    (work / "phases").mkdir(parents=True, exist_ok=True)

    img_files = sorted(Path(args.train_dir).glob("*.png"))[:args.n_images]
    if not img_files:
        raise RuntimeError(f"no images in {args.train_dir}")
    print(f"[phases] {len(img_files)} images, Peng-ideal SGD "
          f"(iters={args.sgd_iters}, lr={args.sgd_lr}, lr_s={args.sgd_lr_s}), "
          f"z={z*1000:.2f} mm, batch={args.batch}")

    prop = NeuralHolographyASM(slm_res, o.slm_pitch_m, o.wavelength_m, z,
                               device=device)
    meta = {"z": z, "sgd_iters": args.sgd_iters, "n_images": len(img_files),
            "train_dir": str(args.train_dir), "seed": args.seed,
            "phase_generator": "Peng ideal SGD / neural-holography preset",
            "sgd_lr": args.sgd_lr, "sgd_lr_s": args.sgd_lr_s,
            "roi": list(roi),
            "target_preprocessing": (
                "sRGB green -> linear intensity -> amplitude; "
                "centre crop/pad 880x1600 then 1080x1920; no resize"),
            "patterns": {}}

    # val 分割: 末尾 val_frac 分の画像由来の位相を val に回す
    n_val_img = max(1, int(len(img_files) * args.val_frac))
    val_start = len(img_files) - n_val_img

    idx = 0
    t0 = time.time()
    for b0 in range(0, len(img_files), args.batch):
        batch_files = img_files[b0:b0 + args.batch]
        tas = torch.stack([
            torch.from_numpy(neural_holography_target(f, channel=1)).to(device)
            for f in batch_files])
        phases = sgd_cgh_batch(tas, prop, roi, args.sgd_iters,
                               args.sgd_lr, args.sgd_lr_s)
        for f, ph in zip(batch_files, phases):
            name = f"pool_{idx:04d}.png"
            cv2.imwrite(str(work / "phases" / name), ph)
            split = "val" if (b0 + batch_files.index(f)) >= val_start else "train"
            meta["patterns"][name] = {"src": f.name, "kind": "cgh",
                                      "iters": args.sgd_iters, "split": split}
            idx += 1
        done = min(b0 + args.batch, len(img_files))
        el = time.time() - t0
        print(f"[phases] {done}/{len(img_files)}  "
              f"({el:.0f}s, {el/done:.1f}s/img)", flush=True)

    # 補助パターン（LUT・dz・beta の同定性確保）
    aux_specs = ([("aux-rand", s) for s in
                  (0, 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)]
                 + [("aux-lens", None)] * 4)
    n_aux_val = 4
    for i, (kind, sigma) in enumerate(aux_specs):
        if kind == "aux-rand":
            ph = random_smooth_phase(slm_res, sigma, rng)
        else:
            cy = int(slm_res[0] * (0.35 + 0.3 * rng.random()))
            cx = int(slm_res[1] * (0.35 + 0.3 * rng.random()))
            ph = fresnel_lens_phase(slm_res, o.slm_pitch_m, o.wavelength_m,
                                    z, (cy, cx), o.two_pi_gray)
        name = f"pool_{idx:04d}.png"
        cv2.imwrite(str(work / "phases" / name), ph)
        split = "val" if i >= len(aux_specs) - n_aux_val else "train"
        meta["patterns"][name] = {"src": None, "kind": kind,
                                  "sigma": sigma, "split": split}
        idx += 1

    n_tr = sum(1 for v in meta["patterns"].values() if v["split"] == "train")
    n_va = len(meta["patterns"]) - n_tr
    with open(work / "phases_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[phases] done: {idx} patterns (train={n_tr}, val={n_va}) "
          f"-> {work/'phases'}")


# ================================================================ Step 2
def cmd_capture(args):
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(args.work)
    with open(work / "phases_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    names = sorted(meta["patterns"].keys())
    (work / "caps").mkdir(exist_ok=True)

    calibration = None if args.sim else load_optical_calibration(work, required=True)
    capture_fn, mask, hw = make_capture_fn(cfg, args.sim, device, calibration)
    np.save(work / "mask.npy", mask)
    try:
        if hw is not None:
            # 収束済み CGH（最初の train CGH パターン）で露光を決めて以後固定
            first_cgh = next(n for n in names
                             if meta["patterns"][n]["kind"] == "cgh")
            ph = cv2.imread(str(work / "phases" / first_cgh),
                            cv2.IMREAD_GRAYSCALE)
            hw.auto_exposure(ph)
            exposure = hw.camera.cfg.exposure_us
            # The first CGH is the relevant exposure reference for all
            # training captures.  Persist it for Step 5 as well.
            calibration["capture_exposure_us"] = float(exposure)
            with open(calibration_path(work), "w", encoding="utf-8") as f:
                json.dump(calibration, f, indent=2)
        else:
            exposure = None
        print(f"[capture] {len(names)} patterns, exposure={exposure}")

        t0 = time.time()
        n_skip = 0
        for i, name in enumerate(names):
            out = work / "caps" / (Path(name).stem + ".npy")
            if out.exists() and not args.overwrite:
                n_skip += 1
                continue
            ph = cv2.imread(str(work / "phases" / name), cv2.IMREAD_GRAYSCALE)
            inten = capture_fn(ph)
            np.save(out, inten.astype(np.float16))
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                print(f"[capture] {i+1}/{len(names)} ({el:.0f}s)", flush=True)
        with open(work / "capture_meta.json", "w", encoding="utf-8") as f:
            json.dump({"exposure_us": exposure, "sim": args.sim,
                       "calibration_file": str(calibration_path(work)) if calibration else None,
                       "captured_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        print(f"[capture] done ({n_skip} skipped as existing)")
    finally:
        if hw is not None:
            hw.close()


# ================================================================ Step 3
def cmd_train(args):
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    o = cfg.optics
    work = Path(args.work)
    with open(work / "phases_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    z = meta["z"]
    mask = torch.from_numpy(np.load(work / "mask.npy")).to(device)

    def load_split(split):
        gs, amps = [], []
        for name, info in sorted(meta["patterns"].items()):
            if info["split"] != split:
                continue
            cap_f = work / "caps" / (Path(name).stem + ".npy")
            if not cap_f.exists():
                continue
            g = cv2.imread(str(work / "phases" / name), cv2.IMREAD_GRAYSCALE)
            gs.append(torch.from_numpy(g.astype(np.float32)))
            c = np.load(cap_f).astype(np.float32)
            amps.append(torch.from_numpy(np.sqrt(np.clip(c, 0, None))))
        return gs, amps

    train_g, train_a = load_split("train")
    val_g, val_a = load_split("val")
    print(f"[train] pairs: train={len(train_g)} val={len(val_g)}  "
          f"z={z*1000:.2f} mm  cnn_ch={args.cnn_channels}  "
          f"batch={args.batch}  epochs={args.epochs}")
    if not train_g:
        raise RuntimeError("no training pairs (run capture first)")

    model = CalibratedPropagation(
        o.slm_res, o.slm_pitch_m, o.wavelength_m, z, o.two_pi_gray,
        device=device, cnn_channels=args.cnn_channels).to(device)
    opt = torch.optim.Adam(model.param_groups())

    prop_naive = ASMPropagation(o.slm_res, o.slm_pitch_m, o.wavelength_m, z,
                                device=device)

    def batch_iter(gs, amps, batch, shuffle=True):
        order = np.random.permutation(len(gs)) if shuffle else np.arange(len(gs))
        for b0 in range(0, len(order), batch):
            sel = order[b0:b0 + batch]
            yield (torch.stack([gs[i] for i in sel]).to(device),
                   torch.stack([amps[i] for i in sel]).to(device))

    def val_loss_fn():
        losses = []
        with torch.no_grad():
            for gb, ab in batch_iter(val_g, val_a, args.batch, shuffle=False):
                losses.append(float(scaled_mse(model.predict_amp(gb), ab, mask)))
        return float(np.mean(losses))

    with torch.no_grad():
        nv = []
        for gb, ab in batch_iter(val_g, val_a, args.batch, shuffle=False):
            a = prop_naive(torch.exp(1j * (gb / o.two_pi_gray * TWO_PI))).abs()
            nv.append(float(scaled_mse(a, ab, mask)))
        naive_val = float(np.mean(nv))
    print(f"[train] naive-ASM val loss = {naive_val:.6e}")

    best_val, best_state, hist = float("inf"), None, []
    patience_left = args.patience
    t0 = time.time()
    for ep in range(args.epochs):
        tr = []
        for gb, ab in batch_iter(train_g, train_a, args.batch):
            opt.zero_grad()
            loss = scaled_mse(model.predict_amp(gb), ab, mask)
            loss = loss + model.reg_loss()
            loss.backward()
            opt.step()
            tr.append(float(loss))
        vl = val_loss_fn()
        hist.append([ep, float(np.mean(tr)), vl])
        star = ""
        if vl < best_val:
            best_val, best_state = vl, copy.deepcopy(model.state_dict())
            patience_left = args.patience
            star = " *"
        else:
            patience_left -= 1
        print(f"[train] epoch {ep:3d}  train {np.mean(tr):.6e}  "
              f"val {vl:.6e}  ({(time.time()-t0)/60:.1f} min){star}", flush=True)
        if patience_left <= 0:
            print(f"[train] early stop (no val improvement for "
                  f"{args.patience} epochs)")
            break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "z": z,
                "cnn_channels": args.cnn_channels}, work / "model.pt")
    with open(work / "train_hist.csv", "w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["epoch", "train_loss", "val_loss"])
        cw.writerows(hist)
    beta = float(torch.sigmoid(model.beta_logit))
    dz = float(model.dz_mm)
    sig = float(torch.exp(model.log_blur_sigma).clamp(0.3, 2.5))
    print(f"[train] best val = {best_val:.6e} "
          f"(naive {naive_val:.6e}, {naive_val/best_val:.2f}x better)")
    print(f"[train] learned: beta={beta:.4f}  dz={dz:+.3f} mm  "
          f"blur_sigma={sig:.2f} px  -> {work/'model.pt'}")


# ================================================================ Step 5
def neural_gray_from_phase(phase):
    """Continuous phase -> neural-holography SLM gray convention (0..255)."""
    return torch.remainder(phase + np.pi, TWO_PI) / TWO_PI * 255.0


def optimize_cgh_peng(forward_amp, target_amp, roi, num_iters, lr=8e-3,
                      lr_s=2e-3, init_phase=None):
    """Peng-style ideal CGH optimiser, with an interchangeable forward model.

    This is deliberately shared by the naive-ASM and calibrated-model paths.
    The only difference between them is ``forward_amp``.  It matches the
    phase/scale/ROI objective used by ``create_cgh.py``: continuous phase
    during optimisation and 8-bit quantisation only for the final SLM image.
    """
    device = target_amp.device
    if init_phase is None:
        phase = (-0.5 + torch.rand_like(target_amp)).requires_grad_(True)
    else:
        phase = init_phase.detach().clone().requires_grad_(True)
    t, l, rh, rw = roi
    tg = target_amp[t:t + rh, l:l + rw]
    scale = tg.mean().detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": phase},
        {"params": scale, "lr": lr_s},
    ], lr=lr)
    for _ in range(num_iters):
        opt.zero_grad(set_to_none=True)
        a = forward_amp(phase)
        r = a[t:t + rh, l:l + rw]
        loss = torch.mean((scale * r - tg) ** 2)
        loss.backward()
        opt.step()
    return phase.detach(), phase_to_u8_neural(phase)


def cmd_eval(args):
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    o = cfg.optics
    slm_res = o.slm_res
    work = Path(args.work)

    ckpt = torch.load(work / "model.pt", map_location=device,
                      weights_only=False)
    z = ckpt["z"]
    model = CalibratedPropagation(
        slm_res, o.slm_pitch_m, o.wavelength_m, z, o.two_pi_gray,
        device=device, cnn_channels=ckpt["cnn_channels"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if tuple(slm_res) != NEURAL_IMAGE_RES:
        raise ValueError("Peng-style Step 5 evaluation requires a 1080x1920 SLM grid.")
    roi = central_roi(slm_res, NEURAL_ROI_RES)
    prop_naive = NeuralHolographyASM(
        slm_res, o.slm_pitch_m, o.wavelength_m, z, device=device)

    eval_dir = work / (f"eval_{args.eval_tag}" if args.eval_tag else "eval")
    eval_dir.mkdir(exist_ok=True)
    targets = sorted(Path(args.targets_dir).glob("*.png"))
    if not targets:
        raise RuntimeError(f"no images in {args.targets_dir}")
    print(f"[eval] {len(targets)} targets from {args.targets_dir}, "
          f"z={z*1000:.2f} mm, cgh_iters={args.cgh_iters}")

    calibration = None if args.sim else load_optical_calibration(work, required=True)
    capture_fn, _, hw = make_capture_fn(cfg, args.sim, device, calibration)
    try:
        if hw is not None:
            cm = work / "capture_meta.json"
            exp_us = None
            if cm.exists():
                with open(cm, "r", encoding="utf-8") as f:
                    exp_us = json.load(f).get("exposure_us")
            if exp_us:
                hw.camera.set_exposure(exp_us)
                print(f"[eval] restored exposure {exp_us:.0f} us")
            elif calibration.get("capture_exposure_us") is not None:
                exp_us = float(calibration["capture_exposure_us"])
                hw.camera.set_exposure(exp_us)
                print(f"[eval] restored calibrated capture exposure {exp_us:.0f} us")

        results = {}
        for tp in targets:
            # Same target definition as create_cgh.py and Step 1.
            ta_np = neural_holography_target(tp, channel=1)
            ta = torch.from_numpy(ta_np).to(device)
            phase_naive, g_naive = optimize_cgh_peng(
                lambda phase: prop_naive(torch.exp(1j * phase)).abs(),
                ta, roi, args.cgh_iters)
            _, g_cal = optimize_cgh_peng(
                lambda phase: model.predict_amp(neural_gray_from_phase(phase)),
                ta, roi, args.cgh_iters, init_phase=phase_naive)
            cap_n = capture_fn(g_naive)
            cap_c = capture_fn(g_cal)
            pn = eval_roi_psnr(cap_n, ta_np, roi)
            pc = eval_roi_psnr(cap_c, ta_np, roi)
            results[tp.stem] = {"naive_db": pn, "calibrated_db": pc,
                                "gain_db": pc - pn}
            save_gray01(eval_dir / f"{tp.stem}_target.png", ta_np ** 2)
            save_gray01(eval_dir / f"{tp.stem}_naive.png", cap_n)
            save_gray01(eval_dir / f"{tp.stem}_calibrated.png", cap_c)
            cv2.imwrite(str(eval_dir / f"{tp.stem}_phase_naive.png"), g_naive)
            cv2.imwrite(str(eval_dir / f"{tp.stem}_phase_calibrated.png"), g_cal)
            print(f"[eval] {tp.stem}: naive {pn:.2f} dB -> "
                  f"calibrated {pc:.2f} dB ({pc-pn:+.2f} dB)", flush=True)

        gains = [v["gain_db"] for v in results.values()]
        summary = {"z_m": z, "cgh_iters": args.cgh_iters, "sim": args.sim,
                   "cgh_generator": "Peng-style ideal SGD; naive/model differ only in forward model",
                   "targets_dir": str(args.targets_dir), "results": results,
                   "mean_gain_db": float(np.mean(gains))}
        with open(eval_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("=" * 60)
        print(f"[RESULT] mean gain = {np.mean(gains):+.2f} dB  -> {eval_dir}")
    finally:
        if hw is not None:
            hw.close()


# ================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("calibrate", help="z/H/initial exposure の自動校正のみ")
    p0.add_argument("--work", required=True)
    p0.add_argument("--z", type=float, default=None,
                    help="既知の概略z [m]。指定時はこの近傍を走査する。")
    p0.add_argument("--z-range", type=float, default=0.01,
                    help="--z 指定時の走査半幅 [m]")
    p0.add_argument("--sim", action="store_true")
    p0.set_defaults(fn=cmd_calibrate)

    pp = sub.add_parser("prepare", help="自動光学校正後に Step1 位相プールを生成")
    pp.add_argument("--work", required=True)
    pp.add_argument("--train-dir", default=str(BASE / "targets" / "train"))
    pp.add_argument("--n-images", type=int, default=200)
    pp.add_argument("--sgd-iters", type=int, default=300)
    pp.add_argument("--sgd-lr", type=float, default=8e-3)
    pp.add_argument("--sgd-lr-s", type=float, default=2e-3)
    pp.add_argument("--batch", type=int, default=4)
    pp.add_argument("--val-frac", type=float, default=0.1)
    pp.add_argument("--z", type=float, default=None)
    pp.add_argument("--z-range", type=float, default=0.01)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--sim", action="store_true")
    pp.set_defaults(fn=cmd_prepare)

    pa = sub.add_parser("all", help="校正からStep 5評価までを連続実行")
    pa.add_argument("--work", required=True)
    pa.add_argument("--train-dir", default=str(BASE / "targets" / "train"))
    pa.add_argument("--targets-dir", default=str(BASE / "targets" / "valid"))
    pa.add_argument("--n-images", type=int, default=200)
    pa.add_argument("--sgd-iters", type=int, default=300)
    pa.add_argument("--sgd-lr", type=float, default=8e-3)
    pa.add_argument("--sgd-lr-s", type=float, default=2e-3)
    pa.add_argument("--phase-batch", type=int, default=4)
    pa.add_argument("--val-frac", type=float, default=0.1)
    pa.add_argument("--z", type=float, default=None)
    pa.add_argument("--z-range", type=float, default=0.01)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--overwrite", action="store_true",
                    help="Step 2で既存の撮像ファイルも取り直す")
    pa.add_argument("--epochs", type=int, default=30)
    pa.add_argument("--train-batch", type=int, default=2)
    pa.add_argument("--cnn-channels", type=int, default=16)
    pa.add_argument("--patience", type=int, default=8)
    pa.add_argument("--cgh-iters", type=int, default=500)
    pa.add_argument("--eval-tag", default="",
                    help="評価出力フォルダの接尾辞（例: pengideal）")
    pa.add_argument("--sim", action="store_true")
    pa.set_defaults(fn=cmd_all)

    p1 = sub.add_parser("phases", help="Step1: 位相プール生成")
    p1.add_argument("--work", required=True)
    p1.add_argument("--train-dir", default=str(BASE / "targets" / "train"))
    p1.add_argument("--n-images", type=int, default=200)
    p1.add_argument("--sgd-iters", type=int, default=300)
    p1.add_argument("--sgd-lr", type=float, default=8e-3,
                    help="Peng ideal-SGD phase learning rate")
    p1.add_argument("--sgd-lr-s", type=float, default=2e-3,
                    help="Peng ideal-SGD brightness-scale learning rate")
    p1.add_argument("--batch", type=int, default=4)
    p1.add_argument("--val-frac", type=float, default=0.1)
    p1.add_argument("--z", type=float, default=None)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--sim", action="store_true")
    p1.set_defaults(fn=cmd_phases)

    p2 = sub.add_parser("capture", help="Step2: 一括撮像")
    p2.add_argument("--work", required=True)
    p2.add_argument("--sim", action="store_true")
    p2.add_argument("--overwrite", action="store_true")
    p2.set_defaults(fn=cmd_capture)

    p3 = sub.add_parser("train", help="Step3: モデル学習")
    p3.add_argument("--work", required=True)
    p3.add_argument("--epochs", type=int, default=30)
    p3.add_argument("--batch", type=int, default=2)
    p3.add_argument("--cnn-channels", type=int, default=16)
    p3.add_argument("--patience", type=int, default=8)
    p3.set_defaults(fn=cmd_train)

    p5 = sub.add_parser("eval", help="Step5: 実機評価")
    p5.add_argument("--work", required=True)
    p5.add_argument("--targets-dir", default=str(BASE / "targets" / "valid"))
    p5.add_argument("--cgh-iters", type=int, default=500)
    p5.add_argument("--eval-tag", default="",
                    help="評価出力フォルダの接尾辞（例: pengideal）")
    p5.add_argument("--sim", action="store_true")
    p5.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
