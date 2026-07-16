#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Live alignment aid: display a zone plate or a CGH and preview the Basler image.

Needs the citl_lpips conda env (opencv, pypylon):
    conda activate citl_lpips
    python live_zoneplate_align.py --z 1.0

CGH display:
    live_zoneplate_align.py --z 1.0 --cgh phases/0801_sgd_asm.png

The displayed pattern is a phase-only Fresnel lens (zone plate) designed to
focus at ``--z``.  This is deliberately independent of CGH optimisation and
is intended for manual alignment of the SLM, beam splitter and camera.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from citl.config import Config
from citl.hardware import BaslerCamera, SLMDisplay


PREVIEW_WINDOW = "Zone plate alignment - camera preview"


def zone_plate_u8(slm_res, pitch_m, wavelength_m, z_m, two_pi_gray):
    """Return a full-aperture phase Fresnel zone plate for on-axis focus at z."""
    height, width = slm_res
    y = (np.arange(height, dtype=np.float64) - (height - 1) / 2.0) * pitch_m
    x = (np.arange(width, dtype=np.float64) - (width - 1) / 2.0) * pitch_m
    yy, xx = np.meshgrid(y, x, indexing="ij")
    phase = -np.pi * (xx * xx + yy * yy) / (wavelength_m * z_m)
    gray = np.mod(phase, 2.0 * np.pi) / (2.0 * np.pi) * two_pi_gray
    return np.rint(gray).clip(0, 255).astype(np.uint8)


def green01(frame_bgr):
    return frame_bgr[:, :, 1].astype(np.float32) / 255.0


def annotate(frame, z_m, exposure_us, mode, snapshot_dir):
    """Return display-ready preview plus simple fitting metrics."""
    green = green01(frame)
    peak = float(np.percentile(green, 99.9))
    # A high-pass sharpness measure; compare it while making mechanical tweaks.
    gray8 = frame[:, :, 1]
    sharpness = float(cv2.Laplacian(gray8, cv2.CV_64F).var())
    mean = float(green.mean())

    view = frame.copy()
    h, w = view.shape[:2]
    cv2.drawMarker(view, (w // 2, h // 2), (0, 255, 255),
                   markerType=cv2.MARKER_CROSS, markerSize=38, thickness=2)
    lines = [
        f"{mode.upper()}  z = {z_m * 1000:.1f} mm",
        f"exposure = {exposure_us:.0f} us   mean = {mean:.3f}   p99.9 = {peak:.3f}",
        f"sharpness (Laplacian variance) = {sharpness:.1f}",
        "[ / ] z -/+ 5 mm   - / + exposure   a auto exposure",
        "f cycle zone/CGH/flat   c show CGH   s save frame   q or ESC quit",
    ]
    for i, line in enumerate(lines):
        y = 32 + 30 * i
        cv2.putText(view, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if peak >= 0.98:
        cv2.putText(view, "SATURATED: lower exposure", (16, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv2.LINE_AA)
    return view, peak


def main():
    ap = argparse.ArgumentParser(
        description="Display a zone plate on the SLM and show a live Basler preview.")
    ap.add_argument("--z", type=float, default=1.0,
                    help="Zone-plate design distance in metres (e.g. 1.0).")
    ap.add_argument("--cgh", type=str, default=None,
                    help="Optional 8-bit phase CGH image to display on the SLM.")
    ap.add_argument("--exposure", type=float, default=None,
                    help="Initial camera exposure in microseconds; default: config.py value.")
    ap.add_argument("--preview-scale", type=float, default=0.5,
                    help="Display scale for the preview window (default: 0.5).")
    ap.add_argument("--slm-monitor", type=int, default=None,
                    help="Windows display index for the SLM (0=primary, 1=second). "
                         "Overrides citl/config.py for this run only.")
    args = ap.parse_args()
    if args.z <= 0:
        ap.error("--z must be positive")

    cfg = Config()
    if args.slm_monitor is not None:
        if args.slm_monitor < 0:
            ap.error("--slm-monitor must be non-negative")
        cfg.slm.monitor_index = args.slm_monitor
    if args.exposure is not None:
        cfg.camera.exposure_us = args.exposure
    o = cfg.optics
    snapshot_dir = Path(__file__).resolve().parent / "alignment_snapshots"
    snapshot_dir.mkdir(exist_ok=True)

    cgh_phase = None
    cgh_path = None
    if args.cgh is not None:
        cgh_path = Path(args.cgh).expanduser().resolve()
        cgh_phase = cv2.imread(str(cgh_path), cv2.IMREAD_GRAYSCALE)
        if cgh_phase is None:
            raise FileNotFoundError(f"CGH image not found or unreadable: {cgh_path}")
        if cgh_phase.shape != tuple(o.slm_res):
            print(f"[ALIGN] resizing CGH {cgh_phase.shape[::-1]} -> "
                  f"{o.slm_res[1]}x{o.slm_res[0]}")
            cgh_phase = cv2.resize(cgh_phase, (o.slm_res[1], o.slm_res[0]),
                                   interpolation=cv2.INTER_NEAREST)

    slm = SLMDisplay(cfg.slm, o.slm_res)
    camera = BaslerCamera(cfg.camera)
    z_m = float(args.z)
    mode = "cgh" if cgh_phase is not None else "zoneplate"

    def display_pattern():
        if mode == "zoneplate":
            phase = zone_plate_u8(o.slm_res, o.slm_pitch_m, o.wavelength_m,
                                  z_m, o.two_pi_gray)
        elif mode == "cgh":
            phase = cgh_phase
        else:
            phase = np.zeros(o.slm_res, dtype=np.uint8)
        slm.show(phase)

    try:
        cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
        display_pattern()
        print(f"[ALIGN] mode={mode}, z={z_m * 1000:.1f} mm")
        if cgh_path is not None:
            print(f"[ALIGN] CGH={cgh_path}")
        print("[ALIGN] press q or ESC to quit")
        while True:
            frame = camera.grab_frame_bgr()
            preview, peak = annotate(frame, z_m, camera.cfg.exposure_us,
                                     mode, snapshot_dir)
            if args.preview_scale != 1.0:
                preview = cv2.resize(preview, None, fx=args.preview_scale,
                                     fy=args.preview_scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(PREVIEW_WINDOW, preview)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key in (ord("["), ord("{")):
                z_m = max(0.001, z_m - 0.005)
                display_pattern()
                print(f"[ALIGN] zone plate z={z_m * 1000:.1f} mm")
            elif key in (ord("]"), ord("}")):
                z_m += 0.005
                display_pattern()
                print(f"[ALIGN] zone plate z={z_m * 1000:.1f} mm")
            elif key in (ord("-"), ord("_")):
                camera.set_exposure(camera.cfg.exposure_us / 1.5)
                print(f"[ALIGN] exposure={camera.cfg.exposure_us:.0f} us")
            elif key in (ord("+"), ord("=")):
                camera.set_exposure(camera.cfg.exposure_us * 1.5)
                print(f"[ALIGN] exposure={camera.cfg.exposure_us:.0f} us")
            elif key == ord("a"):
                # Use the current displayed image.  One adjustment per key press keeps
                # manual alignment responsive and avoids repeated SLM settling delays.
                factor = float(np.clip(0.75 / max(peak, 1e-3), 0.25, 4.0))
                camera.set_exposure(camera.cfg.exposure_us * factor)
                print(f"[ALIGN] auto exposure={camera.cfg.exposure_us:.0f} us")
            elif key == ord("f"):
                modes = ["zoneplate"]
                if cgh_phase is not None:
                    modes.append("cgh")
                modes.append("flat")
                mode = modes[(modes.index(mode) + 1) % len(modes)]
                display_pattern()
                print(f"[ALIGN] mode={mode}")
            elif key == ord("c") and cgh_phase is not None:
                mode = "cgh"
                display_pattern()
                print(f"[ALIGN] mode=cgh, CGH={cgh_path}")
            elif key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                path = snapshot_dir / f"{stamp}_{mode}_z{z_m * 1000:.1f}mm.png"
                cv2.imwrite(str(path), frame)
                print(f"[ALIGN] saved {path}")
    finally:
        try:
            cv2.destroyWindow(PREVIEW_WINDOW)
        except Exception:
            pass
        slm.close()
        camera.close()


if __name__ == "__main__":
    main()
