#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SLM_test.py — JasperDisplay SLM に CGH を表示し、Basler カメラの映像を確認する。

このフォルダの他コード（citl パッケージ等）には依存しない自己完結スクリプト。
pypylon と OpenCV を直接使う。

必要環境:
    opencv, pypylon, numpy が入った citl_lpips 環境。
    base 環境などで実行した場合は自動で citl_lpips の python に切り替えて
    再実行するので、conda activate を忘れても動く。

使い方:
    python SLM_test.py phases\\0.2_SGDASM300_0801.png
    python SLM_test.py phases\\0.2_SGDASM300_0801.png --slm-monitor 1 --exposure 20000

操作キー（カメラプレビューのウィンドウを選択した状態で）:
    q / ESC : 終了
    + / -   : 露光を 1.5 倍 / 1/1.5 倍
    a       : 自動露光を1回（明るさの99.9%点を約0.75に合わせる）
    n       : コントラスト自動伸長表示の ON/OFF（暗い像を見えるようにする）
    s       : 現在のカメラ画像を SLM_test_captures/ に保存
"""

import argparse
import ctypes
import ctypes.wintypes
import os
import subprocess
import sys
import time
from pathlib import Path


def _reexec_in_citl_env():
    """cv2/pypylon が無い環境（base など）で起動された場合、citl_lpips 環境の
    python で自分自身を実行し直す。conda activate の付け忘れで毎回
    ModuleNotFoundError になるのを防ぐ。"""
    env_python = (Path(os.environ.get("USERPROFILE", "")) / "miniconda3" /
                  "envs" / "citl_lpips" / "python.exe")
    if not env_python.exists():
        print("[SLM_test] ERROR: cv2/pypylon が見つからず、citl_lpips 環境も"
              f"見つかりません: {env_python}\n"
              "  conda activate citl_lpips してから実行してください。")
        sys.exit(1)
    if Path(sys.executable).resolve() == env_python.resolve():
        # すでに citl_lpips で動いているのにインポート失敗 = 環境自体が壊れている
        print("[SLM_test] ERROR: citl_lpips 環境で cv2/pypylon をインポート"
              "できません。環境を確認してください。")
        sys.exit(1)
    print(f"[SLM_test] cv2/pypylon が無い環境です。citl_lpips 環境で再実行します:"
          f"\n  {env_python}")
    sys.exit(subprocess.call([str(env_python), os.path.abspath(__file__)]
                             + sys.argv[1:]))


try:
    import cv2
    import numpy as np
    from pypylon import pylon
except ModuleNotFoundError:
    _reexec_in_citl_env()

SLM_WINDOW = "SLM"
PREVIEW_WINDOW = "Camera preview  (q:quit  +/-:exposure  a:auto  n:normalize  s:save)"


# ----------------------------------------------------------------- monitors
def list_monitors():
    """Windows API でモニタの位置とサイズを列挙する。"""
    monitors = []

    MonitorEnumProc = ctypes.WINFUNCTYPE(
        ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
        ctypes.POINTER(ctypes.wintypes.RECT), ctypes.c_double)

    def callback(hmon, hdc, lprect, lparam):
        r = lprect.contents
        monitors.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return 1

    ctypes.windll.user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(callback), 0)
    return monitors


# ----------------------------------------------------------------- SLM 表示
def show_on_slm(cgh_u8, monitor):
    """CGH をフルスクリーンで SLM モニタに表示する。

    他のウィンドウ（最大化された UWP アプリや2枚目タスクバー等）が SLM
    モニタ上に居座って CGH を隠すことがあるため、TOPMOST（常に最前面）に
    固定する。2026-07-16 に「表示しているはずの CGH がパネルに出ない」原因
    が、まさに SLM モニタ全面を覆う別ウィンドウだったことが判明している。
    """
    x, y, w, h = monitor
    if cgh_u8.shape != (h, w):
        print(f"[SLM_test] CGH {cgh_u8.shape[1]}x{cgh_u8.shape[0]} を "
              f"SLM {w}x{h} にリサイズします")
        cgh_u8 = cv2.resize(cgh_u8, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.namedWindow(SLM_WINDOW, cv2.WINDOW_NORMAL)
    cv2.moveWindow(SLM_WINDOW, x, y)
    cv2.setWindowProperty(SLM_WINDOW, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)
    cv2.imshow(SLM_WINDOW, cgh_u8)
    cv2.waitKey(50)  # 描画反映

    # 常に最前面へ固定（HWND_TOPMOST=-1）
    hwnd = ctypes.windll.user32.FindWindowW(None, SLM_WINDOW)
    if hwnd:
        SWP_NOACTIVATE = 0x0010
        ctypes.windll.user32.SetWindowPos(hwnd, -1, x, y, w, h, SWP_NOACTIVATE)
        cv2.waitKey(50)
    else:
        print("[SLM_test] WARNING: SLM ウィンドウの TOPMOST 設定に失敗")


# ----------------------------------------------------------------- カメラ
def open_camera(exposure_us):
    factory = pylon.TlFactory.GetInstance()
    devices = factory.EnumerateDevices()
    if not devices:
        raise RuntimeError("Basler カメラが見つかりません（pylon 接続を確認）")
    cam = pylon.InstantCamera(factory.CreateDevice(devices[0]))
    cam.Open()
    print(f"[SLM_test] camera: {cam.GetDeviceInfo().GetModelName()}")

    for name, val in (("ExposureAuto", "Off"), ("GainAuto", "Off"),
                      ("BalanceWhiteAuto", "Off")):
        try:
            getattr(cam, name).SetValue(val)
        except Exception:
            pass
    try:
        cam.Gamma.SetValue(1.0)
    except Exception:
        pass

    exp_min = float(cam.ExposureTime.GetMin())
    exp_max = float(cam.ExposureTime.GetMax())
    cam.ExposureTime.SetValue(float(np.clip(exposure_us, exp_min, exp_max)))

    conv = pylon.ImageFormatConverter()
    conv.OutputPixelFormat = pylon.PixelType_Mono8
    cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    return cam, conv, (exp_min, exp_max)


def grab(cam, conv, timeout_ms):
    res = cam.RetrieveResult(int(timeout_ms), pylon.TimeoutHandling_ThrowException)
    try:
        if not res.GrabSucceeded():
            raise RuntimeError("grab failed")
        return conv.Convert(res).GetArray()  # mono8
    finally:
        res.Release()


def set_exposure(cam, value_us, limits):
    v = float(np.clip(value_us, *limits))
    cam.ExposureTime.SetValue(v)
    return v


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="SLM に CGH を表示して Basler カメラの映像を確認する")
    ap.add_argument("cgh", help="SLM に表示する 8bit CGH 画像（グレースケール）")
    ap.add_argument("--slm-monitor", type=int, default=1,
                    help="SLM のモニタ番号（0=メイン, 1=2枚目。既定 1）")
    ap.add_argument("--exposure", type=float, default=10000.0,
                    help="初期露光 [us]（既定 10000）")
    ap.add_argument("--preview-scale", type=float, default=0.4,
                    help="プレビュー縮小率（既定 0.4）")
    args = ap.parse_args()

    # --- CGH 読み込み ---
    cgh_path = Path(args.cgh)
    cgh = cv2.imread(str(cgh_path), cv2.IMREAD_GRAYSCALE)
    if cgh is None:
        print(f"[SLM_test] ERROR: CGH を読めません: {cgh_path}")
        sys.exit(1)
    print(f"[SLM_test] CGH: {cgh_path}  ({cgh.shape[1]}x{cgh.shape[0]})")

    # --- モニタ列挙・SLM 選択 ---
    monitors = list_monitors()
    print(f"[SLM_test] detected monitors: {monitors}")
    if args.slm_monitor >= len(monitors):
        print(f"[SLM_test] ERROR: モニタ {args.slm_monitor} がありません。"
              f"検出数 = {len(monitors)}（SLM の接続/表示設定を確認）")
        sys.exit(1)
    slm_mon = monitors[args.slm_monitor]
    print(f"[SLM_test] SLM monitor {args.slm_monitor}: "
          f"pos=({slm_mon[0]},{slm_mon[1]}) size={slm_mon[2]}x{slm_mon[3]}")

    # --- SLM 表示 ---
    show_on_slm(cgh, slm_mon)

    # --- カメラ ---
    cam, conv, exp_limits = open_camera(args.exposure)
    exposure = float(cam.ExposureTime.GetValue())
    save_dir = Path(__file__).resolve().parent / "SLM_test_captures"
    save_dir.mkdir(exist_ok=True)

    normalize = False
    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
    print("[SLM_test] q/ESC で終了")

    try:
        while True:
            try:
                frame = grab(cam, conv,
                             timeout_ms=max(2000, exposure / 1000 * 3 + 500))
            except Exception as e:
                print(f"[SLM_test] grab error: {e}")
                if (cv2.waitKey(100) & 0xFF) in (27, ord("q")):
                    break
                continue

            peak = float(np.percentile(frame, 99.9)) / 255.0
            mean = float(frame.mean()) / 255.0

            if normalize:
                lo, hi = np.percentile(frame, (1, 99.9))
                view8 = np.clip((frame.astype(np.float32) - lo) /
                                max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            else:
                view8 = frame
            view = cv2.cvtColor(view8, cv2.COLOR_GRAY2BGR)

            txt = (f"exp={exposure:.0f}us  mean={mean:.3f}  p99.9={peak:.3f}"
                   f"  {'NORM' if normalize else 'RAW'}")
            cv2.putText(view, txt, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(view, txt, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 1, cv2.LINE_AA)
            if peak >= 0.98:
                cv2.putText(view, "SATURATED", (16, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2,
                            cv2.LINE_AA)

            if args.preview_scale != 1.0:
                view = cv2.resize(view, None, fx=args.preview_scale,
                                  fy=args.preview_scale,
                                  interpolation=cv2.INTER_AREA)
            cv2.imshow(PREVIEW_WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key in (ord("+"), ord("=")):
                exposure = set_exposure(cam, exposure * 1.5, exp_limits)
                print(f"[SLM_test] exposure = {exposure:.0f} us")
            elif key in (ord("-"), ord("_")):
                exposure = set_exposure(cam, exposure / 1.5, exp_limits)
                print(f"[SLM_test] exposure = {exposure:.0f} us")
            elif key == ord("a"):
                factor = float(np.clip(0.75 / max(peak, 1e-3), 0.25, 4.0))
                exposure = set_exposure(cam, exposure * factor, exp_limits)
                print(f"[SLM_test] auto exposure = {exposure:.0f} us")
            elif key == ord("n"):
                normalize = not normalize
            elif key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out = save_dir / f"{stamp}_{cgh_path.stem}.png"
                cv2.imwrite(str(out), frame)
                print(f"[SLM_test] saved {out}")
    finally:
        try:
            cam.StopGrabbing()
            cam.Close()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
