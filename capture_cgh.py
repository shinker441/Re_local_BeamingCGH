#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
指定した CGH 位相画像を SLM に表示し、カメラで撮影して camera_capture/ に保存する。

使い方:
  conda activate citl_lpips
  python capture_cgh.py <CGHファイルパス>
  python capture_cgh.py model_data/exp200/eval/0801_phase_calibrated.png
  python capture_cgh.py phases/some.png --auto-exposure
  python capture_cgh.py phases/some.png --exposure 20000
  python capture_cgh.py phases/some.png --align   # H_citl.json で SLM グリッドに整列してから保存

保存ファイル名: camera_capture/<実行日時>_<CGHファイル名(拡張子なし)>.png
"""

import argparse
import time
from pathlib import Path

import cv2

from citl.config import Config
from citl.hardware import Hardware
from citl.utils import save_gray01

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "camera_capture"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cgh_path", help="表示する CGH 位相画像ファイル（グレースケール u8）")
    ap.add_argument("--exposure", type=float, default=None,
                    help="露光[us]を明示指定（省略時は config.py の既定値のまま）")
    ap.add_argument("--auto-exposure", action="store_true",
                    help="表示後に自動で露光を調整してから撮影する")
    ap.add_argument("--align", action="store_true",
                    help="H_citl.json のホモグラフィで SLM グリッドに整列してから保存する"
                        "（未指定ならカメラの生の視野をそのまま保存）")
    args = ap.parse_args()

    cgh_path = Path(args.cgh_path)
    if not cgh_path.exists():
        raise FileNotFoundError(f"CGH file not found: {cgh_path}")

    phase_u8 = cv2.imread(str(cgh_path), cv2.IMREAD_GRAYSCALE)
    if phase_u8 is None:
        raise RuntimeError(f"failed to read image as grayscale: {cgh_path}")

    cfg = Config()
    OUT_DIR.mkdir(exist_ok=True)

    hw = Hardware(cfg, require_homography=args.align)
    try:
        if args.exposure is not None:
            hw.camera.set_exposure(args.exposure)
            print(f"[capture_cgh] exposure set to {args.exposure:.0f} us")
        if args.auto_exposure:
            exp = hw.auto_exposure(phase_u8)
            print(f"[capture_cgh] auto exposure -> {exp:.0f} us")

        capture = hw.display_and_capture(phase_u8, aligned=args.align)
    finally:
        hw.close()

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"{ts}_{cgh_path.stem}.png"
    save_gray01(out_path, capture)
    print(f"[capture_cgh] {cgh_path.name} -> displayed & captured -> {out_path}")


if __name__ == "__main__":
    main()
