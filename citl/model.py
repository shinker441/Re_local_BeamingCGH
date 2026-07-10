# -*- coding: utf-8 -*-
"""
パラメタライズド伝搬モデル (Peng et al., SIGGRAPH Asia 2020, §5 の CNN なし版)。

理想 ASM 伝搬に対して、実機の系統誤差を表す学習可能な物理パラメータを追加する:

  - 光源の複素振幅   : src_amp, src_phase（低解像度パラメータ→バイリニア補間。
                        照明ムラ・コリメート残差・SLM面までの収差を吸収）
  - 位相 LUT         : グレー値 g(0..255) → 位相 の 256 エントリ補正テーブル
                        （SLM の非線形応答・2πグレー値ずれを吸収）
  - 未変調光の混入率 : beta（フィルファクタ・ゼロ次光。4f フィルタなしの本セットアップ
                        で最も重要なモデル誤差）
  - 伝搬距離補正     : dz_mm（z 較正の残差を吸収。周波数領域で exp(i·kz·dz) を乗算）
  - ターゲット面補正 : tgt_amp（センサ面での振幅の系統誤差・ビネッティング。
                        伝搬後の位相補正は振幅損失に寄与しないため持たない）

「表示した位相画像 → カメラ実測振幅」のペア集合で全パラメータを一括学習した後は、
カメラなしでこのモデルを通して CGH を最適化するだけで実機品質が改善する。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _upsample(p, size):
    return F.interpolate(p, size=size, mode="bilinear", align_corners=False)[0, 0]


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True))

    def forward(self, x):
        return self.net(x)


class TargetCNN(nn.Module):
    """ターゲット面の振幅残差を学習する軽量 U-Net（3 レベル）。
    Choi et al. 2021 "Neural 3D Holography" の CNNprop（ターゲット面 CNN）の
    簡略版。物理モデルでは表現できない構造的な残差（スペックル統計・
    固定パターンの干渉ゴースト等）を吸収する。入出力とも振幅 1ch。"""

    def __init__(self, ch=16):
        super().__init__()
        self.enc1 = _ConvBlock(1, ch)
        self.enc2 = _ConvBlock(ch, ch * 2)
        self.enc3 = _ConvBlock(ch * 2, ch * 4)
        self.dec2 = _ConvBlock(ch * 4 + ch * 2, ch * 2)
        self.dec1 = _ConvBlock(ch * 2 + ch, ch)
        self.out = nn.Conv2d(ch, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)   # 初期状態では恒等（残差 0）
        nn.init.zeros_(self.out.bias)

    def forward(self, a):
        # a: (B, 1, H, W) 振幅 → 残差 (B, 1, H, W)
        e1 = self.enc1(a)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat(
            [F.interpolate(e3, size=e2.shape[-2:], mode="bilinear",
                           align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat(
            [F.interpolate(d2, size=e1.shape[-2:], mode="bilinear",
                           align_corners=False), e1], dim=1))
        return self.out(d1)


class CalibratedPropagation(nn.Module):
    def __init__(self, slm_res, pitch, wavelength, z, two_pi_gray=255.0,
                 device="cuda", src_down=32, tgt_down=32, cnn_channels=0):
        super().__init__()
        h, w = slm_res
        self.shape = (h, w)
        self.two_pi_gray = float(two_pi_gray)
        self.pad_h, self.pad_w = h // 2, w // 2
        hp, wp = h + 2 * self.pad_h, w + 2 * self.pad_w

        fy = np.fft.fftfreq(hp, d=pitch)
        fx = np.fft.fftfreq(wp, d=pitch)
        fxx, fyy = np.meshgrid(fx, fy)
        k = 2 * np.pi / wavelength
        arg = 1.0 - (wavelength * fxx) ** 2 - (wavelength * fyy) ** 2
        prop_mask = arg > 0
        kz = k * np.sqrt(np.maximum(arg, 0.0))
        Hb = np.exp(1j * kz * z) * prop_mask
        f_lx = 1.0 / (wavelength * np.sqrt((2 * z / (wp * pitch)) ** 2 + 1))
        f_ly = 1.0 / (wavelength * np.sqrt((2 * z / (hp * pitch)) ** 2 + 1))
        Hb *= (np.abs(fxx) < f_lx) & (np.abs(fyy) < f_ly)

        self.register_buffer(
            "H_base", torch.from_numpy(Hb.astype(np.complex64)).to(device))
        self.register_buffer(
            "kz", torch.from_numpy(kz.astype(np.float32)).to(device))

        # ---- 学習パラメータ（すべて初期値で理想 ASM + 微小ゼロ次光に一致）----
        hs, ws = max(h // src_down, 8), max(w // src_down, 8)
        ht, wt = max(h // tgt_down, 8), max(w // tgt_down, 8)
        self.src_amp_log = nn.Parameter(torch.zeros(1, 1, hs, ws))
        self.src_phase = nn.Parameter(torch.zeros(1, 1, hs, ws))
        self.tgt_amp_log = nn.Parameter(torch.zeros(1, 1, ht, wt))
        # LUT: 位相 = 2π·g/two_pi_gray + lut_delta[g]（線形からの差分を学習）
        self.lut_delta = nn.Parameter(torch.zeros(256))
        # ゼロ次光混入率 beta = sigmoid(beta_logit)。init ≈ 0.05
        self.beta_logit = nn.Parameter(torch.tensor(-3.0))
        # 伝搬距離補正 [mm]
        self.dz_mm = nn.Parameter(torch.tensor(0.0))
        # カメラ MTF 相当の強度領域ガウシアンぼけ [SLM グリッド px]
        # （画素開口・デモザイク・ホモグラフィ補間によるスペックル平均化を表す。
        #   シミュレーションが予測する鮮明なスペックルと実測のぼけた
        #   スペックルの乖離は位相最適化の最適解そのものを変えるため重要）
        self.log_blur_sigma = nn.Parameter(torch.tensor(0.0))  # init σ=1px
        # ターゲット面 CNN（cnn_channels=0 で無効 = 物理パラメータのみ）
        self.cnn = TargetCNN(cnn_channels) if cnn_channels > 0 else None

        self.register_buffer(
            "lut_base",
            torch.linspace(0, 255, 256) / self.two_pi_gray * (2 * np.pi))

    def lut_phase(self, g):
        """グレー値 g (float, 0..255) → 位相 [rad]。線形補間で g に対して微分可能。"""
        lut = self.lut_base + self.lut_delta
        g = g.clamp(0.0, 255.0)
        g0 = g.floor().long().clamp(0, 255)
        g1 = (g0 + 1).clamp(0, 255)
        w1 = g - g0.to(g.dtype)
        return lut[g0] * (1.0 - w1) + lut[g1] * w1

    def forward(self, g):
        """g: SLM に送るグレー値画像 (H, W) または (B, H, W) float tensor (0..255)。
        戻り値: センサ面の複素場（入力と同形状）。振幅は .abs() で取る。"""
        h, w = self.shape
        src_amp = torch.exp(_upsample(self.src_amp_log, (h, w)))
        src_phase = _upsample(self.src_phase, (h, w))
        phi = self.lut_phase(g)
        beta = torch.sigmoid(self.beta_logit)

        # 変調光 + 未変調光（どちらも同じ光源場・同じ伝搬を通る）
        field = src_amp * torch.exp(1j * src_phase) * (
            (1.0 - beta) * torch.exp(1j * phi) + beta)

        f = F.pad(field, (self.pad_w, self.pad_w, self.pad_h, self.pad_h))
        Fk = torch.fft.fft2(f)
        H_total = self.H_base * torch.exp(1j * self.kz * (self.dz_mm * 1e-3))
        out = torch.fft.ifft2(Fk * H_total)
        out = out[..., self.pad_h:self.pad_h + h, self.pad_w:self.pad_w + w]

        tgt_amp = torch.exp(_upsample(self.tgt_amp_log, (h, w)))
        return out * tgt_amp

    def predict_amp(self, g):
        """カメラで観測される振幅の予測。強度領域で学習可能なぼけと、
        有効なら CNN 残差補正を適用する。学習・CGH 最適化の両方でこちらを使う。
        g: (H, W) または (B, H, W)。戻り値も同形状。"""
        single = g.dim() == 2
        if single:
            g = g[None]
        intensity = self.forward(g).abs() ** 2  # (B, H, W)
        # 物理上限 2.5px（カメラ画素開口 + デモザイク + ホモグラフィ補間の合算値）。
        # 上限を緩くすると「予測不能なスペックルとの MSE を下げる言い訳」として
        # ぼけが非物理的に成長し、高周波を軽視した CGH 最適化が実機で破綻する。
        sigma = torch.exp(self.log_blur_sigma).clamp(0.3, 2.5)
        half = 6
        x = torch.arange(-half, half + 1, device=intensity.device,
                         dtype=intensity.dtype)
        k1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
        k1d = k1d / k1d.sum()
        img = intensity[:, None]  # (B, 1, H, W)
        img = F.conv2d(img, k1d.view(1, 1, 1, -1), padding=(0, half))
        img = F.conv2d(img, k1d.view(1, 1, -1, 1), padding=(half, 0))
        amp = torch.sqrt(img.clamp_min(0.0))
        if self.cnn is not None:
            amp = (amp + self.cnn(amp)).clamp_min(0.0)
        amp = amp[:, 0]
        return amp[0] if single else amp

    def param_groups(self, lr_maps=1e-2, lr_lut=2e-3, lr_scalar=1e-2,
                     lr_cnn=1e-3):
        """種類ごとに学習率を分けた Adam 用パラメータグループ。"""
        groups = [
            {"params": [self.src_amp_log, self.src_phase,
                        self.tgt_amp_log], "lr": lr_maps},
            {"params": [self.lut_delta], "lr": lr_lut},
            {"params": [self.beta_logit, self.dz_mm,
                        self.log_blur_sigma], "lr": lr_scalar},
        ]
        if self.cnn is not None:
            groups.append({"params": self.cnn.parameters(), "lr": lr_cnn})
        return groups

    def reg_loss(self, w_maps=3e-4, w_lut=1e-3):
        """恒等写像（理想 ASM）からの逸脱を抑える正則化。

        学習データが少ないとき、振幅マップがモデル族で表現できない誤差
        （スペックル等）まで吸収してしまい、そのモデルを通した CGH 最適化が
        偽の構造を悪用して実機品質を悪化させる（model hacking）。
        マップを恒等側に引き戻すことでこれを緩和する。"""
        reg = w_maps * (torch.mean(self.src_amp_log ** 2)
                        + torch.mean(self.src_phase ** 2)
                        + torch.mean(self.tgt_amp_log ** 2))
        reg = reg + w_lut * torch.mean(torch.diff(self.lut_delta) ** 2)
        return reg
