# -*- coding: utf-8 -*-
"""
帯域制限付き角スペクトル法 (band-limited ASM, Matsushima & Shimobaba 2009) による
自由空間伝搬。レンズレス構成（SLM → BS → カメラセンサ直接）の順方向モデル。
"""

import numpy as np
import torch
import torch.nn as nn


class ASMPropagation(nn.Module):
    """SLM面の複素場をカメラセンサ面まで距離 z 伝搬させる。

    2倍ゼロパディングで循環畳み込みの折り返しを回避し、
    エイリアシングを防ぐ帯域制限を伝達関数に適用する。
    """

    def __init__(self, shape, pitch, wavelength, z, device="cuda", dtype=torch.float32):
        super().__init__()
        h, w = shape
        self.shape = (h, w)
        self.pad_h, self.pad_w = h // 2, w // 2
        hp, wp = h + 2 * self.pad_h, w + 2 * self.pad_w

        fy = np.fft.fftfreq(hp, d=pitch)
        fx = np.fft.fftfreq(wp, d=pitch)
        fxx, fyy = np.meshgrid(fx, fy)

        k = 2 * np.pi / wavelength
        arg = 1.0 - (wavelength * fxx) ** 2 - (wavelength * fyy) ** 2
        prop_mask = arg > 0  # エバネッセント成分を除去
        kz = k * np.sqrt(np.maximum(arg, 0.0))
        H = np.exp(1j * kz * z) * prop_mask

        # 帯域制限 (Matsushima 2009): 有限開口でのエイリアシング防止
        f_limit_x = 1.0 / (wavelength * np.sqrt((2 * z / (wp * pitch)) ** 2 + 1))
        f_limit_y = 1.0 / (wavelength * np.sqrt((2 * z / (hp * pitch)) ** 2 + 1))
        H *= (np.abs(fxx) < f_limit_x) & (np.abs(fyy) < f_limit_y)

        H_t = torch.from_numpy(H.astype(np.complex64)).to(device)
        self.register_buffer("H", H_t)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """field: (..., H, W) complex64 → 伝搬後の複素場 (..., H, W)"""
        f = torch.nn.functional.pad(
            field, (self.pad_w, self.pad_w, self.pad_h, self.pad_h))
        F = torch.fft.fft2(f)
        out = torch.fft.ifft2(F * self.H)
        return out[..., self.pad_h:self.pad_h + self.shape[0],
                   self.pad_w:self.pad_w + self.shape[1]]
