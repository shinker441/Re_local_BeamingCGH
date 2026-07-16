# -*- coding: utf-8 -*-
"""
実機インターフェース: JasperDisplay SLM (OpenCV フルスクリーン表示) と
Basler a2A5320-23uc (pypylon) の制御、ホモグラフィによる撮像画像→SLMグリッド整列。

表示規約（既存 beaming-cgh_eval/capture_batch.py と同一）:
  - SLM はモニタ index=1 にフルスクリーン表示
  - 送出時に上下左右反転 (flip_h/flip_v)
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from pypylon import pylon

try:
    import screeninfo
except Exception:
    screeninfo = None

SLM_WINDOW = "SLM Display"


class SLMDisplay:
    def __init__(self, cfg_slm, slm_res):
        self.cfg = cfg_slm
        self.slm_res = slm_res  # (H, W)
        self.monitor_index = 0
        self.monitor_geometry = None
        cv2.namedWindow(SLM_WINDOW, cv2.WINDOW_NORMAL)

        # On Windows, moving an already-fullscreen OpenCV window is unreliable:
        # it may remain on the primary monitor.  Create a normal window, show it
        # once, move it to the selected display, then enter fullscreen.
        cv2.imshow(SLM_WINDOW, np.zeros(tuple(slm_res), dtype=np.uint8))
        cv2.waitKey(1)
        if screeninfo is not None:
            mons = screeninfo.get_monitors()
            idx = self.cfg.monitor_index if self.cfg.monitor_index < len(mons) else 0
            m = mons[idx]
            self.monitor_index = idx
            self.monitor_geometry = (m.x, m.y, m.width, m.height)
            cv2.resizeWindow(SLM_WINDOW, m.width, m.height)
            cv2.moveWindow(SLM_WINDOW, m.x, m.y)
            cv2.waitKey(1)
            print(f"[SLM] output monitor={idx} at ({m.x},{m.y}), {m.width}x{m.height}")
            if (m.height, m.width) != tuple(slm_res):
                print(f"[SLM] WARNING: monitor {idx} is {m.width}x{m.height}, "
                      f"expected {slm_res[1]}x{slm_res[0]}")
        else:
            print("[SLM] WARNING: could not enumerate displays; using the primary display")
        cv2.setWindowProperty(SLM_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(1)

        # SLM ウィンドウを常に最前面（TOPMOST）に固定する。最大化された別アプリ
        # や2枚目モニタのタスクバーが SLM 上に重なると、フルスクリーン表示して
        # いるつもりでも実際のパネルには CGH が届かない（2026-07-16 に実際に発生:
        # SLM モニタ全面を覆う UWP ウィンドウのせいで位相変調が「効かない」ように
        # 見えていた）。
        try:
            import ctypes
            hwnd = ctypes.windll.user32.FindWindowW(None, SLM_WINDOW)
            if hwnd:
                SWP_NOACTIVATE = 0x0010
                if self.monitor_geometry is not None:
                    x, y, w, h = self.monitor_geometry
                else:
                    x, y = 0, 0
                    w, h = slm_res[1], slm_res[0]
                ctypes.windll.user32.SetWindowPos(
                    hwnd, -1, x, y, w, h, SWP_NOACTIVATE)  # -1 = HWND_TOPMOST
                cv2.waitKey(1)
            else:
                print("[SLM] WARNING: TOPMOST 設定失敗（ウィンドウが見つからない）")
        except Exception as e:
            print(f"[SLM] WARNING: TOPMOST 設定失敗: {e}")

    def show(self, phase_u8: np.ndarray):
        """phase_u8: (H, W) uint8 のSLM位相画像を表示し、安定待ちする。"""
        img = phase_u8
        if self.cfg.invert:
            img = 255 - img
        if self.cfg.flip_h and self.cfg.flip_v:
            img = cv2.flip(img, -1)
        elif self.cfg.flip_h:
            img = cv2.flip(img, 1)
        elif self.cfg.flip_v:
            img = cv2.flip(img, 0)
        cv2.imshow(SLM_WINDOW, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        cv2.waitKey(max(1, self.cfg.display_pump_ms))
        time.sleep(self.cfg.settle_ms / 1000.0)

    def close(self):
        try:
            cv2.destroyWindow(SLM_WINDOW)
        except Exception:
            pass


class BaslerCamera:
    def __init__(self, cfg_cam):
        self.cfg = cfg_cam
        factory = pylon.TlFactory.GetInstance()
        devices = factory.EnumerateDevices()
        if not devices:
            raise RuntimeError("No Basler devices found")
        dev = devices[0]
        if cfg_cam.cam_serial:
            dev = next(d for d in devices if d.GetSerialNumber() == cfg_cam.cam_serial)
        elif 0 <= cfg_cam.cam_index < len(devices):
            dev = devices[cfg_cam.cam_index]
        self.cam = pylon.InstantCamera(factory.CreateDevice(dev))
        self.cam.Open()
        print("[CAM] Model:", self.cam.GetDeviceInfo().GetModelName())

        for attr, val in [("ExposureAuto", "Off"), ("GainAuto", "Off"),
                          ("BalanceWhiteAuto", "Off")]:
            try:
                getattr(self.cam, attr).SetValue(val)
            except Exception:
                pass
        # 強度の線形性を確保（CITL では I ∝ 画素値 が前提）
        try:
            self.cam.Gamma.SetValue(1.0)
        except Exception:
            pass

        # カメラの実際の露光可変範囲を取得（機種依存。取得失敗時は保守的な既定値）
        try:
            self.exposure_min = float(self.cam.ExposureTime.GetMin())
            self.exposure_max = float(self.cam.ExposureTime.GetMax())
            print(f"[CAM] ExposureTime range: {self.exposure_min:.1f} - "
                  f"{self.exposure_max:.1f} us")
        except Exception as e:
            print(f"[CAM] ExposureTime range not readable ({e}); "
                  "falling back to 20-1e6 us")
            self.exposure_min, self.exposure_max = 20.0, 1e6

        self.set_exposure(cfg_cam.exposure_us)
        try:
            self.cam.Gain.SetValue(float(cfg_cam.gain))
        except Exception:
            pass

        def try_pf(pf):
            try:
                self.cam.PixelFormat.SetValue(pf)
                return True
            except Exception:
                return False
        ok = try_pf("BGR8") or try_pf("RGB8") or try_pf("BayerRG8") or \
            try_pf("BayerBG8") or try_pf("BayerGB8") or try_pf("BayerGR8") or \
            try_pf("Mono8")
        print("[CAM] PixelFormat:", self.cam.PixelFormat.GetValue() if ok else "unknown")

        self.converter = pylon.ImageFormatConverter()
        self.converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
        self.converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    def set_exposure(self, exposure_us: float):
        lo = getattr(self, "exposure_min", 20.0)
        hi = getattr(self, "exposure_max", 1e6)
        clamped = float(np.clip(exposure_us, lo, hi))
        try:
            self.cam.ExposureTime.SetValue(clamped)
            self.cfg.exposure_us = clamped
        except Exception as e:
            # 失敗を握りつぶすと「設定したつもり」で実際は変わらないまま
            # ログだけが誤った値を報告し続けるバグの元になるので必ず表示する
            print(f"[CAM] set_exposure({exposure_us}) -> {clamped} failed: {e}")

    def _grab_one(self) -> np.ndarray:
        res = self.cam.RetrieveResult(self.cfg.timeout_ms,
                                      pylon.TimeoutHandling_ThrowException)
        if not res.GrabSucceeded():
            res.Release()
            raise RuntimeError("Grab failed")
        img = self.converter.Convert(res).GetArray()  # BGR uint8
        res.Release()
        return img

    def grab_frame_bgr(self) -> np.ndarray:
        """ライブプレビュー用の低遅延な単発グラブ（平均化・捨て撮りなし）。"""
        return self._grab_one()

    def capture_intensity(self) -> np.ndarray:
        """捨て撮り→平均撮像し、強度画像 (float32, 0..1) を返す。
        520nm レーザーなので G チャンネルを使用。"""
        for _ in range(max(0, self.cfg.discard_frames)):
            self._grab_one()
        acc = None
        for _ in range(max(1, self.cfg.avg_frames)):
            fr = self._grab_one().astype(np.float32)
            acc = fr if acc is None else acc + fr
        frame = acc / max(1, self.cfg.avg_frames)
        if self.cfg.use_green_channel and frame.ndim == 3:
            gray = frame[:, :, 1]
        elif frame.ndim == 3:
            gray = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = frame
        intensity = gray / 255.0
        if self.cfg.gamma != 1.0:
            intensity = np.power(np.clip(intensity, 0, 1), self.cfg.gamma)
        return intensity

    def close(self):
        try:
            self.cam.StopGrabbing()
            self.cam.Close()
        except Exception:
            pass


class Hardware:
    """SLM表示 → 撮像 → ホモグラフィ整列 を1メソッドにまとめた実機ラッパ。"""

    def __init__(self, cfg, require_homography=True):
        self.cfg = cfg
        self.slm = SLMDisplay(cfg.slm, cfg.optics.slm_res)
        self.camera = BaslerCamera(cfg.camera)
        self.H = None
        if Path(cfg.h_json_path).exists():
            with open(cfg.h_json_path, "r", encoding="utf-8") as f:
                self.H = np.array(json.load(f)["H"], dtype=np.float64)
            print(f"[HW] Loaded homography: {cfg.h_json_path}")
        elif require_homography:
            raise RuntimeError(
                f"Homography not found: {cfg.h_json_path}\n"
                "先に run_calibration.py を実行してください。")

    def display_and_capture(self, phase_u8: np.ndarray, aligned=True) -> np.ndarray:
        """位相画像を表示して撮像。aligned=True なら SLM 解像度グリッドに
        ワープした強度画像 (float32, 0..1) を返す。"""
        self.slm.show(phase_u8)
        intensity = self.camera.capture_intensity()
        if aligned:
            if self.H is None:
                raise RuntimeError("Homography not loaded")
            h, w = self.cfg.optics.slm_res
            intensity = cv2.warpPerspective(intensity, self.H, (w, h),
                                            flags=cv2.INTER_LINEAR)
        return intensity

    def auto_exposure(self, phase_u8: np.ndarray, target_max=0.85, max_tries=15):
        """飽和しない露光時間に自動調整する。"""
        for _ in range(max_tries):
            self.slm.show(phase_u8)
            inten = self.camera.capture_intensity()
            peak = float(np.percentile(inten, 99.9))
            if 0.55 < peak < 0.95:
                break
            factor = target_max / max(peak, 1e-3)
            factor = float(np.clip(factor, 0.3, 3.0))
            new_exp = float(np.clip(self.camera.cfg.exposure_us * factor, 20.0, 500000.0))
            print(f"[HW] auto_exposure: peak={peak:.3f} -> exposure {new_exp:.0f} us")
            self.camera.set_exposure(new_exp)
        return self.camera.cfg.exposure_us

    def close(self):
        self.slm.close()
        self.camera.close()
