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

TWO_PI = 2 * np.pi
BASE = Path(__file__).resolve().parent


# ================================================================ 共通
def resolve_z(cfg, z_arg, sim):
    if z_arg is not None:
        return float(z_arg)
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


def make_capture_fn(cfg, sim, device):
    """(capture_fn, valid_mask, hw) を返す。sim=True なら VirtualCamera。"""
    h, w = cfg.optics.slm_res
    if sim:
        from run_sim_test import VirtualCamera
        vcam = VirtualCamera(cfg, device)
        return vcam, np.ones((h, w), np.float32), None
    from citl.hardware import Hardware
    hw = Hardware(cfg, require_homography=True)
    raw = hw.camera.capture_intensity()
    mask = cv2.warpPerspective(np.ones_like(raw), hw.H, (w, h),
                               flags=cv2.INTER_NEAREST)
    mask = (mask > 0.5).astype(np.float32)
    return hw.display_and_capture, mask, hw


# ================================================================ Step 1
def sgd_cgh_batch(targets_amp, prop, roi, num_iters, lr, two_pi_gray):
    """複数ターゲットを一括で SGD 最適化（GPU 並列化で高速化）。
    targets_amp: (B, H, W)。戻り値: 各ターゲットの位相 u8 のリスト。"""
    t, l, rh, rw = roi
    phase = (TWO_PI * torch.rand_like(targets_amp)).requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    tg = targets_amp[:, t:t + rh, l:l + rw]
    for _ in range(num_iters):
        opt.zero_grad()
        ph_q = quantize_phase_st(phase, two_pi_gray)
        a = prop(torch.exp(1j * ph_q)).abs()
        r = a[:, t:t + rh, l:l + rw]
        s = (tg * r).sum((1, 2), keepdim=True) / \
            (r * r).sum((1, 2), keepdim=True).clamp_min(1e-12)
        loss = torch.mean((s * r - tg) ** 2)
        loss.backward()
        opt.step()
    return [phase_to_u8(phase[i], two_pi_gray) for i in range(phase.shape[0])]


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
    roi = default_roi(slm_res, cfg.citl.roi)
    rng = np.random.default_rng(args.seed)
    z = resolve_z(cfg, args.z, args.sim)

    work = Path(args.work)
    (work / "phases").mkdir(parents=True, exist_ok=True)

    img_files = sorted(Path(args.train_dir).glob("*.png"))[:args.n_images]
    if not img_files:
        raise RuntimeError(f"no images in {args.train_dir}")
    print(f"[phases] {len(img_files)} images, sgd_iters={args.sgd_iters}, "
          f"z={z*1000:.2f} mm, batch={args.batch}")

    prop = ASMPropagation(slm_res, o.slm_pitch_m, o.wavelength_m, z,
                          device=device)
    meta = {"z": z, "sgd_iters": args.sgd_iters, "n_images": len(img_files),
            "train_dir": str(args.train_dir), "seed": args.seed,
            "patterns": {}}

    # val 分割: 末尾 val_frac 分の画像由来の位相を val に回す
    n_val_img = max(1, int(len(img_files) * args.val_frac))
    val_start = len(img_files) - n_val_img

    idx = 0
    t0 = time.time()
    for b0 in range(0, len(img_files), args.batch):
        batch_files = img_files[b0:b0 + args.batch]
        tas = torch.stack([
            torch.from_numpy(make_target(f, slm_res,
                                         cfg.citl.target_height_px)).to(device)
            for f in batch_files])
        phases = sgd_cgh_batch(tas, prop, roi, args.sgd_iters,
                               cfg.citl.sim_lr, o.two_pi_gray)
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

    capture_fn, mask, hw = make_capture_fn(cfg, args.sim, device)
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
def optimize_cgh(forward_amp, target_amp, roi, num_iters, lr, two_pi_gray,
                 init_g=None):
    device = target_amp.device
    if init_g is not None:
        phase = (torch.from_numpy(init_g.astype(np.float32)).to(device)
                 / two_pi_gray * TWO_PI).requires_grad_(True)
    else:
        phase = (TWO_PI * torch.rand_like(target_amp)).requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    t, l, rh, rw = roi
    tg = target_amp[t:t + rh, l:l + rw]
    for _ in range(num_iters):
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


def cmd_eval(args):
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    o = cfg.optics
    slm_res = o.slm_res
    roi = default_roi(slm_res, cfg.citl.roi)
    work = Path(args.work)

    ckpt = torch.load(work / "model.pt", map_location=device,
                      weights_only=False)
    z = ckpt["z"]
    model = CalibratedPropagation(
        slm_res, o.slm_pitch_m, o.wavelength_m, z, o.two_pi_gray,
        device=device, cnn_channels=ckpt["cnn_channels"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    prop_naive = ASMPropagation(slm_res, o.slm_pitch_m, o.wavelength_m, z,
                                device=device)

    eval_dir = work / "eval"
    eval_dir.mkdir(exist_ok=True)
    targets = sorted(Path(args.targets_dir).glob("*.png"))
    if not targets:
        raise RuntimeError(f"no images in {args.targets_dir}")
    print(f"[eval] {len(targets)} targets from {args.targets_dir}, "
          f"z={z*1000:.2f} mm, cgh_iters={args.cgh_iters}")

    capture_fn, _, hw = make_capture_fn(cfg, args.sim, device)
    try:
        if hw is not None:
            cm = work / "capture_meta.json"
            if cm.exists():
                with open(cm, "r", encoding="utf-8") as f:
                    exp_us = json.load(f).get("exposure_us")
                if exp_us:
                    hw.camera.set_exposure(exp_us)
                    print(f"[eval] restored exposure {exp_us:.0f} us")

        results = {}
        for tp in targets:
            ta_np = make_target(tp, slm_res, cfg.citl.target_height_px)
            ta = torch.from_numpy(ta_np).to(device)
            g_naive = optimize_cgh(
                lambda g: prop_naive(
                    torch.exp(1j * (g / o.two_pi_gray * TWO_PI))).abs(),
                ta, roi, args.cgh_iters, cfg.citl.sim_lr, o.two_pi_gray)
            g_cal = optimize_cgh(
                lambda g: model.predict_amp(g),
                ta, roi, args.cgh_iters, cfg.citl.sim_lr, o.two_pi_gray,
                init_g=g_naive)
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

    p1 = sub.add_parser("phases", help="Step1: 位相プール生成")
    p1.add_argument("--work", required=True)
    p1.add_argument("--train-dir", default=str(BASE / "targets" / "train"))
    p1.add_argument("--n-images", type=int, default=200)
    p1.add_argument("--sgd-iters", type=int, default=300)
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
    p5.add_argument("--sim", action="store_true")
    p5.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
