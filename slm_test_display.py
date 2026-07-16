#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SLM単体のハード切り分けスクリプト（表示確認 + カメラによる自動検証）。

citl/hardware.py の抽象化（反転設定・settle待ち等）を経由しない生の
OpenCV フルスクリーン表示で SLM に画像を出しつつ、Basler カメラで
実際に光が変化しているかを自動判定する。

SLM は位相のみを変調する素子なので、送った画像がそのまま「写真」として
カメラに写るわけではない（コヒーレント光の回折/干渉パターンとして写る）。
そのため判定は「表示内容を切り替えたときにカメラ画像が“同じ内容の
撮り直し”よりも有意に変化するか」という統計的な差分検定で行う。
これなら光学系のアライメント精度に関係なく、パネル自体が実際に
書き換わっているかを確認できる。

使い方:
  # 自動検証（推奨）: flat とチェッカーを交互表示し、露光を自動で振りながら
  # カメラで有意差が検出できるまで（=SLMが動いていると確認できるまで）自動で
  # 試行する。結論が出たら自動終了する。
  python slm_test_display.py --auto-check

  # 指定した画像 vs flat で自動検証
  python slm_test_display.py --auto-check model_data\\exp200\\phases\\pool_0000.png

  # カメラなし・目視のみの単純表示（従来モード、ESC/qで終了）
  python slm_test_display.py --pattern white
  python slm_test_display.py model_data\\exp200\\phases\\pool_0000.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    # バックグラウンド実行・リダイレクト時は標準出力がブロックバッファリング
    # されるため、診断メッセージが即座に見えるよう行バッファに固定する。
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import screeninfo
except Exception:
    screeninfo = None

BASE = Path(__file__).resolve().parent
WIN = "SLM Test Display (ESC/q to quit)"


def find_sample_cgh():
    for pattern in ("model_data/*/phases/pool_0000.png",
                    "model_data/*/phases/*.png",
                    "results/*/phase_*.png"):
        hits = sorted(BASE.glob(pattern))
        if hits:
            return hits[0]
    return None


def make_test_pattern(kind, h, w):
    if kind == "white":
        return np.full((h, w), 255, np.uint8)
    if kind == "black":
        return np.zeros((h, w), np.uint8)
    if kind == "checker":
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        return (((xx // 40) + (yy // 40)) % 2 * 255).astype(np.uint8)
    if kind == "stripes":
        row = ((np.arange(w) // 10) % 2 * 255).astype(np.uint8)
        return np.tile(row, (h, 1))
    raise ValueError(kind)


def detect_slm_monitor(args):
    mons = screeninfo.get_monitors() if screeninfo else []
    print(f"[slm_test] screeninfo detected {len(mons)} monitor(s):")
    for i, m in enumerate(mons):
        print(f"    [{i}] pos=({m.x},{m.y}) size={m.width}x{m.height}")
    if not mons:
        print("[slm_test] WARNING: screeninfo が1台もモニタを検出していません。"
              "OS側がSLMをディスプレイとして認識できていない可能性があります。")

    if args.monitor is not None:
        idx = args.monitor
    else:
        try:
            from citl.config import Config
            idx = Config().slm.monitor_index
        except Exception:
            idx = 1
    print(f"[slm_test] using monitor index = {idx}")

    if idx >= len(mons):
        print(f"[slm_test] WARNING: monitor index {idx} は検出範囲外です "
              f"({len(mons)} 台しか検出されていません)。")
        return None
    mon = mons[idx]
    print(f"[slm_test] SLM monitor reports {mon.width}x{mon.height} "
          "(JasperDisplay SLM は 1920x1080 のはず)")
    return mon


def show_fullscreen(img_u8, mon):
    """単発表示用（プログラム開始時に1回だけ呼ぶ想定）。
    ウィンドウ生成・フルスクリーン化を毎回やり直すと Windows の描画更新が
    不安定になることがあるため、繰り返し表示するループでは使わないこと
    （そちらは SLMDisplay クラスを使う。__main__ 末尾のコメント参照）。"""
    if img_u8.ndim == 2:
        img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    if mon is not None:
        cv2.moveWindow(WIN, mon.x, mon.y)
    cv2.imshow(WIN, img_u8)
    cv2.waitKey(50)


# ==================================================================
# カメラによる自動検証
# ==================================================================
def capture_avg_green(cam, n=5):
    """平均化した緑チャンネル強度 (float, 0..255) を返す。"""
    acc = None
    for _ in range(n):
        fr = cam.grab_frame_bgr().astype(np.float32)
        acc = fr if acc is None else acc + fr
    frame = acc / n
    return frame[:, :, 1]  # 520nm -> Gch


def auto_check(pattern_a_u8, pattern_b_u8, label_a, label_b, cfg,
               exposures_us, avg_frames=5, min_ratio=3.0, min_abs_diff=0.5,
               save_dir=None):
    """pattern_a と pattern_b を交互に表示しカメラで撮像。
    「A→B の差」が「A→A(撮り直し=ノイズ床)の差」より十分大きいかを
    複数露光で確認し、有意差が検出でき次第打ち切って結果を返す。

    表示は citl.hardware.SLMDisplay を使う（ウィンドウ生成・フルスクリーン化は
    一度だけ行い、以後は imshow の再描画のみ）。show_fullscreen() のように
    毎回ウィンドウを作り直すと Windows 側の描画更新が不安定になり、
    「実際には画面が切り替わっていないのに切り替えたつもり」になって
    誤ったFAIL判定を出すことがある（2026-07 EXULUS-4K1 切り分け時に発覚）。
    """
    from citl.hardware import BaslerCamera, SLMDisplay

    slm = SLMDisplay(cfg.slm, cfg.optics.slm_res)
    cam = BaslerCamera(cfg.camera)
    result = {"pass": False, "details": []}
    try:
        for exp_us in exposures_us:
            cam.set_exposure(exp_us)
            cam.cfg.timeout_ms = max(2000, int(exp_us / 1000 * 3) + 500)

            slm.show(pattern_a_u8)
            a1 = capture_avg_green(cam, avg_frames)

            slm.show(pattern_b_u8)
            b = capture_avg_green(cam, avg_frames)

            slm.show(pattern_a_u8)
            a2 = capture_avg_green(cam, avg_frames)

            noise_floor = float(np.mean(np.abs(a2 - a1)))
            signal = float(np.mean(np.abs(b - a1)))
            peak = float(max(a1.max(), b.max(), a2.max()))
            mean_a1, mean_b = float(a1.mean()), float(b.mean())
            ratio = signal / max(noise_floor, 1e-6)
            passed = (signal > min_abs_diff) and (ratio > min_ratio)

            detail = {
                "exposure_us": exp_us, "peak": peak, "noise_floor": noise_floor,
                "signal": signal, "ratio": ratio, "passed": passed,
            }
            result["details"].append(detail)
            print(f"[auto_check] exposure={exp_us:>7.0f}us  peak={peak:6.1f}/255  "
                  f"mean_a={mean_a1:6.2f} mean_b={mean_b:6.2f}  "
                  f"noise_floor={noise_floor:6.3f}  {label_a}->{label_b}_diff="
                  f"{signal:6.3f}  ratio={ratio:5.2f}x  "
                  f"{'PASS' if passed else '...'}")

            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / f"exp{exp_us:.0f}us_a1_{label_a}.png"),
                            np.clip(a1, 0, 255).astype(np.uint8))
                cv2.imwrite(str(save_dir / f"exp{exp_us:.0f}us_b_{label_b}.png"),
                            np.clip(b, 0, 255).astype(np.uint8))

            if passed:
                result["pass"] = True
                result["exposure_us"] = exp_us
                break
        return result
    finally:
        cam.close()
        slm.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default=None,
                    help="表示 / 検証する画像パス。省略時は phases/ から自動で1枚探す"
                        "（--auto-check 未指定時のみ使用）")
    ap.add_argument("--pattern", choices=["image", "white", "black",
                                          "checker", "stripes"],
                    default="image",
                    help="image以外を指定するとファイル不要のテストパターンを"
                        "その場生成して表示する")
    ap.add_argument("--monitor", type=int, default=None,
                    help="SLMのモニタ番号（screeninfo列挙順）")
    ap.add_argument("--auto-check", action="store_true",
                    help="カメラでSLMの応答を自動検証するモード。結論が出たら"
                        "自動終了する（ESC待ちなし）")
    ap.add_argument("--exposures", default="500,2000,8000,30000,100000,300000,800000",
                    help="--auto-check で試す露光[us]のカンマ区切りリスト")
    ap.add_argument("--avg-frames", type=int, default=5,
                    help="--auto-check の1測定あたりの平均フレーム数")
    ap.add_argument("--save-frames", action="store_true",
                    help="各露光で撮像したフレームをPNGとして"
                        "alignment_snapshots/debug_<timestamp>/ に保存する"
                        "（目視で実際に何が写っているか確認するため）")
    args = ap.parse_args()

    from citl.config import Config
    cfg = Config()
    mon = detect_slm_monitor(args)
    h, w = (mon.height, mon.width) if mon else cfg.optics.slm_res
    if args.monitor is not None:
        # SLMDisplay 内部が参照する設定値にも CLI 指定を反映させる
        # （--auto-check の表示は SLMDisplay 経由で行うため）。
        cfg.slm.monitor_index = args.monitor

    if args.auto_check:
        # ---- 検証する2パターンを決める ----
        if args.image:
            path = Path(args.image)
            if not path.exists():
                print(f"[slm_test] 画像が見つかりません: {path}")
                sys.exit(1)
            pat_b = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if pat_b is None:
                print(f"[slm_test] 画像の読み込みに失敗: {path}")
                sys.exit(1)
            if pat_b.shape != (h, w):
                pat_b = cv2.resize(pat_b, (w, h), interpolation=cv2.INTER_NEAREST)
            label_b = path.name
        else:
            pat_b = make_test_pattern("checker", h, w)
            label_b = "checker"
        pat_a = make_test_pattern("black", h, w)
        label_a = "flat"

        exposures = [float(x) for x in args.exposures.split(",") if x.strip()]
        print(f"[auto_check] comparing '{label_a}' vs '{label_b}' "
              f"across {len(exposures)} exposures")
        print(f"[auto_check] laser / camera / SLM をすべて起動した状態にして"
              f"おいてください。")

        save_dir = None
        if args.save_frames:
            import time as _time
            save_dir = (BASE / "alignment_snapshots" /
                       f"debug_{_time.strftime('%Y%m%d_%H%M%S')}")
            print(f"[auto_check] saving frames to {save_dir}")

        result = auto_check(pat_a, pat_b, label_a, label_b, cfg,
                            exposures, args.avg_frames, save_dir=save_dir)

        print("=" * 60)
        if result["pass"]:
            print(f"[RESULT] PASS: exposure={result['exposure_us']:.0f}us で "
                  f"'{label_a}' -> '{label_b}' の切り替えによる有意な変化を"
                  "カメラが検出しました。")
            print("[RESULT] SLMパネルは実際に書き換わっており、光を変調して"
                  "います（パネル・ドライバ・光路の導通は生きています）。")
            print("[RESULT] 目視で何も見えない場合は、パネル故障ではなく"
                  "アライメント・焦点・露光・観察位置の問題である可能性が"
                  "高いです。")
        else:
            peaks = [d["peak"] for d in result["details"]]
            print(f"[RESULT] FAIL: 試した全ての露光（{exposures}）で "
                  f"'{label_a}' -> '{label_b}' の有意な変化を検出できませんでした。")
            print(f"[RESULT] 各露光でのピーク輝度: "
                  f"{[f'{p:.1f}' for p in peaks]} (0-255)")
            if max(peaks) < 5.0:
                print("[RESULT] ピーク輝度が全露光でほぼ0です。カメラに"
                      "光がほとんど届いていません。まず以下を確認してください:")
                print("    - レーザーの電源・出力が入っているか")
                print("    - ビームスプリッタ・SLM・カメラの光路に遮蔽物がないか")
                print("    - カメラのレンズキャップ/フィルタが付いたままでないか")
            else:
                print("[RESULT] カメラには光が届いている（ピーク輝度が0でない）"
                      "のに、SLMの表示内容を切り替えても変化がありません。")
                print("[RESULT] これはSLMパネルが表示内容を更新できていない"
                      "（ハード故障・入力切替設定・ドライバ側の問題）ことを"
                      "強く示唆します。")
            sys.exit(1)
        return

    # ---- 従来モード: 単純表示して目視確認（ESC/qで終了） ----
    if args.pattern != "image":
        img = make_test_pattern(args.pattern, h, w)
        print(f"[slm_test] displaying generated pattern: {args.pattern}")
    else:
        path = Path(args.image) if args.image else find_sample_cgh()
        if path is None or not path.exists():
            print("[slm_test] 画像が見つかりません。--pattern white 等で"
                  "ファイル不要のテストをまず試すか、パスを明示指定してください。")
            sys.exit(1)
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[slm_test] 画像の読み込みに失敗: {path}")
            sys.exit(1)
        print(f"[slm_test] displaying: {path}")

    print(f"[slm_test] image stats: shape={img.shape} "
          f"mean={img.mean():.1f} min={int(img.min())} max={int(img.max())}")
    show_fullscreen(img, mon)
    print("[slm_test] window shown. ESC または q で終了します。")

    while True:
        key = cv2.waitKey(50) & 0xFF
        if key in (27, ord('q')):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
