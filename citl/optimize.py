# -*- coding: utf-8 -*-
"""
CGH 位相最適化。

- sgd_cgh   : シミュレーションのみの open-loop SGD（初期解の生成）
- citl_sgd  : Camera-in-the-loop SGD
              (Peng et al., "Neural Holography with Camera-in-the-loop Training",
               SIGGRAPH Asia 2020 のベースライン手法)

CITL の勾配は、順伝播で得たシミュレーション振幅 a_sim をカメラ実測振幅 a_cap に
値だけ置き換える straight-through 置換
    a_hybrid = a_sim + (a_cap - a_sim).detach()
で得る。損失は実測値で評価され、勾配はシミュレータ経由で位相に流れる。
"""

import numpy as np
import torch

from .utils import phase_to_u8, quantize_phase_st, crop_roi, scale_to_target


def _make_source_amp(slm_res, pitch, beam_waist_m, device):
    """照明振幅。beam_waist_m 指定時はガウシアン、None なら一様。"""
    h, w = slm_res
    if beam_waist_m is None:
        return torch.ones(h, w, device=device)
    y = (torch.arange(h, device=device) - h / 2) * pitch
    x = (torch.arange(w, device=device) - w / 2) * pitch
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.exp(-(xx ** 2 + yy ** 2) / beam_waist_m ** 2)


def _loss_scaled_mse(a_recon, a_target, roi):
    """ROI 内で最小二乗スケール込みの MSE。"""
    r = crop_roi(a_recon, roi)
    t = crop_roi(a_target, roi)
    s = (t * r).sum() / (r * r).sum().clamp_min(1e-12)
    return torch.mean((s * r - t) ** 2), s


def sgd_cgh(target_amp: torch.Tensor, prop, roi, num_iters=500, lr=0.05,
            init_phase=None, source_amp=None, two_pi_gray=255.0, verbose=True):
    """シミュレーションのみの SGD 位相最適化。戻り値: (phase [rad], loss履歴)。"""
    device = target_amp.device
    if init_phase is None:
        phase = (2 * np.pi * torch.rand_like(target_amp)).requires_grad_(True)
    else:
        phase = init_phase.clone().detach().requires_grad_(True)
    if source_amp is None:
        source_amp = torch.ones_like(target_amp)

    opt = torch.optim.Adam([phase], lr=lr)
    losses = []
    for it in range(num_iters):
        opt.zero_grad()
        ph_q = quantize_phase_st(phase, two_pi_gray)
        field = source_amp * torch.exp(1j * ph_q)
        recon = prop(field)
        a_sim = recon.abs()
        loss, _ = _loss_scaled_mse(a_sim, target_amp, roi)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if verbose and (it % 100 == 0 or it == num_iters - 1):
            print(f"[SIM-SGD] iter {it:4d}  loss {loss:.6e}")
    return phase.detach(), losses


def citl_sgd(init_phase: torch.Tensor, target_amp: torch.Tensor, prop, roi,
             capture_fn, num_iters=150, lr=0.02, source_amp=None,
             two_pi_gray=255.0, save_callback=None, verbose=True):
    """Camera-in-the-loop SGD (Peng et al. 2020)。

    capture_fn(phase_u8) -> 撮像強度 (H,W) float32 ndarray (SLMグリッド整列済み, 0..1)

    戻り値: (phase, dict(losses, sim_losses, best_phase, best_loss))
    """
    device = target_amp.device
    phase = init_phase.clone().detach().requires_grad_(True)
    if source_amp is None:
        source_amp = torch.ones_like(target_amp)

    opt = torch.optim.Adam([phase], lr=lr)
    losses, sim_losses = [], []
    best_loss, best_phase = float("inf"), init_phase.clone().detach()

    for it in range(num_iters):
        opt.zero_grad()
        ph_q = quantize_phase_st(phase, two_pi_gray)
        field = source_amp * torch.exp(1j * ph_q)
        recon = prop(field)
        a_sim = recon.abs()

        # ---- 実機撮像（表示される量子化済み位相と同一の画像を送出） ----
        phase_u8 = phase_to_u8(phase, two_pi_gray)
        cap_intensity = capture_fn(phase_u8)
        a_cap = torch.from_numpy(
            np.sqrt(np.clip(cap_intensity, 0.0, None)).astype(np.float32)).to(device)

        # ---- straight-through 振幅置換 ----
        a_hybrid = a_sim + (a_cap - a_sim).detach()

        loss, s = _loss_scaled_mse(a_hybrid, target_amp, roi)
        loss.backward()
        opt.step()

        with torch.no_grad():
            sim_loss, _ = _loss_scaled_mse(a_sim, target_amp, roi)
        losses.append(float(loss))
        sim_losses.append(float(sim_loss))

        if float(loss) < best_loss:
            best_loss = float(loss)
            best_phase = phase.clone().detach()

        if verbose:
            print(f"[CITL] iter {it:4d}  camera-loss {loss:.6e}  sim-loss {sim_loss:.6e}")
        if save_callback is not None:
            save_callback(it, phase.detach(), cap_intensity, float(loss))

    return phase.detach(), {
        "losses": losses, "sim_losses": sim_losses,
        "best_phase": best_phase, "best_loss": best_loss,
    }
