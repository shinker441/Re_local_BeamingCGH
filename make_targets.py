#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""テスト用ターゲット画像を targets/ に生成する。"""

from pathlib import Path

import cv2
import numpy as np

TARGETS_DIR = Path(__file__).resolve().parent / "targets"


def generate_targets():
    TARGETS_DIR.mkdir(exist_ok=True)
    paths = []

    # 1. 文字ターゲット（解像感の確認に良い）
    img = np.zeros((512, 512), np.uint8)
    cv2.putText(img, "CITL", (60, 220), cv2.FONT_HERSHEY_DUPLEX, 4.5, 255, 14)
    cv2.putText(img, "520nm", (70, 400), cv2.FONT_HERSHEY_DUPLEX, 3.5, 255, 10)
    p = TARGETS_DIR / "text_citl.png"
    cv2.imwrite(str(p), img)
    paths.append(p)

    # 2. 格子縞（周波数応答の確認）
    img = np.zeros((512, 512), np.uint8)
    for i, period in enumerate([64, 32, 16, 8]):
        y0 = i * 128
        xs = np.arange(512)
        stripe = ((xs // (period // 2)) % 2 * 255).astype(np.uint8)
        img[y0:y0 + 128, :] = stripe[None, :]
    p = TARGETS_DIR / "gratings.png"
    cv2.imwrite(str(p), img)
    paths.append(p)

    # 3. 同心円（等方性の確認）
    yy, xx = np.mgrid[-256:256, -256:256]
    r = np.sqrt(xx ** 2 + yy ** 2)
    img = (((r // 32) % 2) * 255).astype(np.uint8)
    p = TARGETS_DIR / "rings.png"
    cv2.imwrite(str(p), img)
    paths.append(p)

    return paths


if __name__ == "__main__":
    for p in generate_targets():
        print("generated:", p)
