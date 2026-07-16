#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plain live camera viewer for the Basler camera. No SLM control.

Use this when the CGH is displayed on the SLM by its own native driver
(e.g. the Thorlabs EXULUS software) and you just want to watch the camera.

Keys (with the preview window focused):
  q / ESC   quit
  - / +     exposure down / up (x1.5)
  a         one-shot auto exposure (aim p99.9 ~ 0.75, unsaturated)
  n         toggle contrast-stretched view (makes faint spots visible)
  g         toggle green-channel-only view (520 nm laser)
  s         save the current frame to alignment_snapshots/

Example:
  python camera_view.py
  python camera_view.py --exposure 20000 --preview-scale 0.4
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from citl.config import Config
from citl.hardware import BaslerCamera

BASE = Path(__file__).resolve().parent
WINDOW = "Basler live view"


def normalise_u8(gray_f, lo_pct=1.0, hi_pct=99.9):
    """Contrast-stretch a float image to 0..255 for display."""
    lo = float(np.percentile(gray_f, lo_pct))
    hi = float(np.percentile(gray_f, hi_pct))
    stretched = np.clip((gray_f - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (stretched * 255.0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Plain Basler live viewer (no SLM).")
    ap.add_argument("--exposure", type=float, default=None,
                    help="Initial exposure [us]; default: config.py value.")
    ap.add_argument("--preview-scale", type=float, default=0.35,
                    help="Preview display scale (camera frame is ~16 Mpix).")
    ap.add_argument("--normalise", action="store_true",
                    help="Start with the contrast-stretched view.")
    ap.add_argument("--green", action="store_true",
                    help="Start with the green-channel-only view.")
    args = ap.parse_args()

    cfg = Config()
    if args.exposure is not None:
        cfg.camera.exposure_us = args.exposure

    snapshot_dir = BASE / "alignment_snapshots"
    snapshot_dir.mkdir(exist_ok=True)

    cam = BaslerCamera(cfg.camera)
    if args.exposure is not None:
        cam.set_exposure(args.exposure)
        cam.cfg.timeout_ms = max(2000, int(args.exposure / 1000 * 3) + 500)

    normalised = bool(args.normalise)
    green_only = bool(args.green)
    last_frame = None
    fail_count = 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print("[camview] q/ESC quit  -/+ exposure  a auto  n normalise  "
          "g green  s save")
    try:
        while True:
            try:
                frame = cam.grab_frame_bgr()
                last_frame = frame
                fail_count = 0
                stale = False
            except Exception as e:
                # A single grab timeout must not kill the viewer: keep showing
                # the last frame and keep accepting keys.
                fail_count += 1
                if fail_count == 1 or fail_count % 30 == 0:
                    print(f"[camview] grab failed ({fail_count}): {e}")
                if last_frame is None:
                    if (cv2.waitKey(30) & 0xFF) in (27, ord("q")):
                        break
                    continue
                frame = last_frame
                stale = True

            green_f = frame[:, :, 1].astype(np.float32) / 255.0
            peak = float(np.percentile(green_f, 99.9))
            mean = float(green_f.mean())

            if green_only:
                base = green_f
            else:
                base = frame[:, :, 1].astype(np.float32) / 255.0  # G for metrics
            if normalised:
                view = cv2.cvtColor(normalise_u8(green_f), cv2.COLOR_GRAY2BGR)
            elif green_only:
                view = cv2.cvtColor((green_f * 255).astype(np.uint8),
                                    cv2.COLOR_GRAY2BGR)
            else:
                view = frame.copy()

            h, w = view.shape[:2]
            cv2.drawMarker(view, (w // 2, h // 2), (0, 255, 255),
                           markerType=cv2.MARKER_CROSS, markerSize=38, thickness=2)
            lines = [
                f"exposure = {cam.cfg.exposure_us:.0f} us   mean = {mean:.3f}"
                f"   p99.9 = {peak:.3f}",
                f"view: {'NORM' if normalised else ('GREEN' if green_only else 'BGR')}"
                "   n norm  g green  -/+ exposure  a auto  s save  q quit",
            ]
            if stale:
                lines.append("[no new frame - retrying]")
            for i, line in enumerate(lines):
                y = 32 + 30 * i
                cv2.putText(view, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(view, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                            (255, 255, 255), 1, cv2.LINE_AA)
            if peak >= 0.98:
                cv2.putText(view, "SATURATED: lower exposure", (16, h - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2,
                            cv2.LINE_AA)

            if args.preview_scale != 1.0:
                view = cv2.resize(view, None, fx=args.preview_scale,
                                  fy=args.preview_scale,
                                  interpolation=cv2.INTER_AREA)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            elif key in (ord("-"), ord("_")):
                cam.set_exposure(cam.cfg.exposure_us / 1.5)
                cam.cfg.timeout_ms = max(2000, int(cam.cfg.exposure_us / 1000 * 3) + 500)
                print(f"[camview] exposure={cam.cfg.exposure_us:.0f} us")
            elif key in (ord("+"), ord("=")):
                cam.set_exposure(cam.cfg.exposure_us * 1.5)
                cam.cfg.timeout_ms = max(2000, int(cam.cfg.exposure_us / 1000 * 3) + 500)
                print(f"[camview] exposure={cam.cfg.exposure_us:.0f} us")
            elif key == ord("a"):
                factor = float(np.clip(0.75 / max(peak, 1e-3), 0.25, 4.0))
                cam.set_exposure(cam.cfg.exposure_us * factor)
                cam.cfg.timeout_ms = max(2000, int(cam.cfg.exposure_us / 1000 * 3) + 500)
                print(f"[camview] auto exposure={cam.cfg.exposure_us:.0f} us")
            elif key == ord("n"):
                normalised = not normalised
            elif key == ord("g"):
                green_only = not green_only
            elif key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                raw_path = snapshot_dir / f"{stamp}_camview_raw.png"
                norm_path = snapshot_dir / f"{stamp}_camview_norm.png"
                cv2.imwrite(str(raw_path), frame)
                cv2.imwrite(str(norm_path), normalise_u8(green_f))
                print(f"[camview] saved {raw_path.name} (+ {norm_path.name})")
    finally:
        try:
            cv2.destroyWindow(WINDOW)
        except Exception:
            pass
        cam.close()


if __name__ == "__main__":
    main()
