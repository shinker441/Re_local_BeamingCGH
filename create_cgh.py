#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create an ideal, phase-only CGH from an image.

The default ``neural-holography`` preset reproduces the ideal SGD calculation
used by computational-imaging/neural-holography (Peng et al., 2020):

* 2x padded, band-limited ASM;
* green-channel sRGB -> linear-intensity -> amplitude target conversion;
* centred 880 x 1600 optimisation ROI within a 1080 x 1920 SLM grid;
* unquantised phase optimisation with a jointly learned brightness scale;
* 8-bit quantisation only when saving the final phase image.

This file is deliberately independent of the CITL routines.  Changing it does
not alter camera-in-the-loop optimisation or calibrated-model training.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from citl.config import Config
from citl.propagation import ASMPropagation
from citl.utils import default_roi, make_target, phase_to_u8, quantize_phase_st


TWO_PI = 2.0 * np.pi
NEURAL_IMAGE_RES = (1080, 1920)
NEURAL_ROI_RES = (880, 1600)


class NeuralHolographyASM(torch.nn.Module):
    """ASM matching propagation_ASM.py in neural-holography.

    The reference code calls this model ``ASM`` even though it applies the
    Matsushima-Shimobaba band-limit.  This class mirrors its 2x zero padding,
    frequency sampling, band-limit, FFT shifts and orthonormal FFT convention.
    """

    def __init__(self, shape, pitch, wavelength, z, device="cuda"):
        super().__init__()
        height, width = shape
        padded_h, padded_w = 2 * height, 2 * width
        y_extent = pitch * float(padded_h)
        x_extent = pitch * float(padded_w)
        fy = np.linspace(-1 / (2 * pitch) + 0.5 / (2 * y_extent),
                         1 / (2 * pitch) - 0.5 / (2 * y_extent), padded_h)
        fx = np.linspace(-1 / (2 * pitch) + 0.5 / (2 * x_extent),
                         1 / (2 * pitch) - 0.5 / (2 * x_extent), padded_w)
        fxx, fyy = np.meshgrid(fx, fy)
        h_exp = TWO_PI * np.sqrt(1 / wavelength ** 2 - (fxx ** 2 + fyy ** 2))
        h_exp = h_exp * z
        fy_max = 1 / np.sqrt((2 * z * (1 / y_extent)) ** 2 + 1) / wavelength
        fx_max = 1 / np.sqrt((2 * z * (1 / x_extent)) ** 2 + 1) / wavelength
        h_filter = ((np.abs(fxx) < fx_max) & (np.abs(fyy) < fy_max)).astype(np.float32)
        h = h_filter * np.exp(1j * h_exp)
        h = np.fft.ifftshift(h)
        self.register_buffer("H", torch.from_numpy(h.astype(np.complex64)).to(device))
        self.shape = shape
        self.pad_h = height // 2
        self.pad_w = width // 2

    def forward(self, field):
        padded = F.pad(field, (self.pad_w, self.pad_w, self.pad_h, self.pad_h))
        spectrum = torch.fft.fftn(torch.fft.ifftshift(padded, dim=(-2, -1)),
                                  dim=(-2, -1), norm="ortho")
        propagated = torch.fft.fftshift(
            torch.fft.ifftn(self.H * spectrum, dim=(-2, -1), norm="ortho"),
            dim=(-2, -1))
        return propagated[..., self.pad_h:self.pad_h + self.shape[0],
                          self.pad_w:self.pad_w + self.shape[1]]


class FresnelPropagation(torch.nn.Module):
    """Paraxial Fresnel propagation using the transfer-function form."""

    def __init__(self, shape, pitch, wavelength, z, device="cuda"):
        super().__init__()
        h, w = shape
        fy = np.fft.fftfreq(h, d=pitch)
        fx = np.fft.fftfreq(w, d=pitch)
        fxx, fyy = np.meshgrid(fx, fy)
        h_tf = np.exp(1j * TWO_PI * z / wavelength) * np.exp(
            -1j * np.pi * wavelength * z * (fxx ** 2 + fyy ** 2))
        self.register_buffer("H", torch.from_numpy(h_tf.astype(np.complex64)).to(device))

    def forward(self, field):
        return torch.fft.ifft2(torch.fft.fft2(field) * self.H)


def central_crop_or_pad(image, target_shape):
    """Centre crop/pad an HxW image with zero padding, as in ImageLoader."""
    target_h, target_w = target_shape
    h, w = image.shape[-2:]
    y0, y1 = max((h - target_h) // 2, 0), min((h + target_h) // 2, h)
    x0, x1 = max((w - target_w) // 2, 0), min((w + target_w) // 2, w)
    cropped = image[y0:y1, x0:x1]
    pad_h, pad_w = max(target_h - cropped.shape[0], 0), max(target_w - cropped.shape[1], 0)
    return np.pad(cropped, ((pad_h // 2, pad_h - pad_h // 2),
                            (pad_w // 2, pad_w - pad_w // 2)), mode="constant")


def neural_holography_target(path, channel, image_res=NEURAL_IMAGE_RES,
                              roi_res=NEURAL_ROI_RES):
    """Peng et al. ``ImageLoader(..., crop_to_homography=True)``.

    The reference ``main.py`` does *not* resize the input target to the
    optimisation ROI.  It centre-crops (or zero-pads) it to the homography
    resolution, then centre-pads it onto the full SLM grid.  Resizing here
    changes the target's spatial scale and was the main discrepancy in the
    previous implementation.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(str(path))
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.shape[2] == 4:
        image = image[..., :3]
    # OpenCV is BGR; neural-holography indexes an RGB image.  Green is unchanged.
    bgr_channel = {0: 2, 1: 1, 2: 0}[channel]
    intensity = image[..., bgr_channel].astype(np.float64)
    if np.issubdtype(image.dtype, np.integer):
        intensity /= np.iinfo(image.dtype).max
    intensity = np.clip(intensity, 0.0, 1.0)
    low = intensity <= 0.04045
    intensity[low] = 25.0 / 323.0 * intensity[low]
    intensity[~low] = ((200.0 * intensity[~low] + 11.0) / 211.0) ** (12.0 / 5.0)
    amplitude = np.sqrt(intensity)
    amplitude = central_crop_or_pad(amplitude, roi_res)
    return central_crop_or_pad(amplitude, image_res).astype(np.float32)


def central_roi(shape, roi_shape):
    h, w = shape
    rh, rw = roi_shape
    return ((h - rh) // 2, (w - rw) // 2, rh, rw)


def make_propagator(name, shape, pitch, wavelength, z, device, preset):
    if name == "asm":
        if preset == "neural-holography":
            return NeuralHolographyASM(shape, pitch, wavelength, z, device)
        return ASMPropagation(shape, pitch, wavelength, z, device=device)
    if name == "fresnel":
        return FresnelPropagation(shape, pitch, wavelength, z, device=device)
    raise ValueError(name)


def neural_sgd(target_amp, prop, roi, iters, lr, lr_s, verbose_every=100):
    """Exact optimisation structure of algorithms.stochastic_gradient_descent."""
    top, left, rh, rw = roi
    target_roi = target_amp[top:top + rh, left:left + rw]
    init_scale = target_roi.mean()
    phase = (-0.5 + torch.rand_like(target_amp)).requires_grad_(True)
    scale = init_scale.detach().clone().requires_grad_(True)
    variables = [{"params": phase}]
    if lr_s > 0:
        variables.append({"params": scale, "lr": lr_s})
    optimizer = torch.optim.Adam(variables, lr=lr)
    mse = torch.nn.MSELoss()
    losses = []
    for i in range(iters):
        optimizer.zero_grad(set_to_none=True)
        # No phase quantisation here: neural-holography quantises only on export.
        recon_amp = prop(torch.exp(1j * phase)).abs()
        recon_roi = recon_amp[top:top + rh, left:left + rw]
        loss = mse(scale * recon_roi, target_roi)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if i % verbose_every == 0 or i == iters - 1:
            print(f"[Neural-SGD] iter {i:4d}/{iters} loss={losses[-1]:.6e} "
                  f"scale={float(scale.detach()):.6f}", flush=True)
    return phase.detach(), losses, float(scale.detach())


@torch.no_grad()
def neural_gs(target_amp, prop, inverse_prop, iters, verbose_every=100):
    phase = -0.5 + torch.rand_like(target_amp)
    slm_field = torch.exp(1j * phase)
    for i in range(iters):
        recon_field = prop(slm_field)
        recon_field = target_amp * torch.exp(1j * torch.angle(recon_field))
        slm_field = inverse_prop(recon_field)
        slm_field = torch.exp(1j * torch.angle(slm_field))
        if i % verbose_every == 0 or i == iters - 1:
            print(f"[Neural-GS] iter {i:4d}/{iters}", flush=True)
    return torch.angle(slm_field), []


def legacy_sgd(target_amp, prop, roi, iters, lr, two_pi_gray):
    """Previous local optimiser, retained only for explicit comparison."""
    phase = (TWO_PI * torch.rand_like(target_amp)).requires_grad_(True)
    optimizer = torch.optim.Adam([phase], lr=lr)
    top, left, rh, rw = roi
    target_roi = target_amp[top:top + rh, left:left + rw]
    losses = []
    for i in range(iters):
        optimizer.zero_grad(set_to_none=True)
        quantized = quantize_phase_st(phase, two_pi_gray)
        recon_roi = prop(torch.exp(1j * quantized)).abs()[top:top + rh, left:left + rw]
        scale = (target_roi * recon_roi).sum() / (recon_roi.square().sum().clamp_min(1e-12))
        loss = ((scale * recon_roi - target_roi) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if i % 100 == 0 or i == iters - 1:
            print(f"[Legacy-SGD] iter {i:4d}/{iters} loss={losses[-1]:.6e}", flush=True)
    return phase.detach(), losses, None


def phase_to_u8_neural(phase):
    """Match utils.phasemap_8bit(final_phase, inverted=False)."""
    return (torch.remainder(phase.detach() + np.pi, TWO_PI) / TWO_PI * 255.0
            ).round().clamp(0, 255).byte().cpu().numpy()


def main():
    cfg = Config()
    optics = cfg.optics
    ap = argparse.ArgumentParser(description="Generate a phase-only CGH.")
    ap.add_argument("--input", required=True, help="Input target image path.")
    ap.add_argument("--output", required=True, help="Output 8-bit phase PNG path.")
    ap.add_argument("--preset", choices=["neural-holography", "legacy"],
                    default="neural-holography",
                    help="Default matches Peng et al.'s ideal SGD implementation.")
    ap.add_argument("--algorithm", choices=["sgd", "gs"], default="sgd")
    ap.add_argument("--propagation", choices=["asm", "fresnel"], default="asm")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--lr", type=float, default=None,
                    help="Default: 0.008 for neural-holography, 0.05 for legacy.")
    ap.add_argument("--lr-s", type=float, default=2e-3,
                    help="Learnable brightness-scale learning rate (neural preset only).")
    ap.add_argument("--z", type=float, default=None, help="Propagation distance [m].")
    ap.add_argument("--wavelength", type=float, default=None, help="Wavelength [nm].")
    ap.add_argument("--pitch-um", type=float, default=None, help="SLM pitch [um].")
    ap.add_argument("--channel", choices=["red", "green", "blue"], default="green")
    ap.add_argument("--seed", type=int, default=None,
                    help="Optional random seed; omit to follow reference random initialisation.")
    args = ap.parse_args()
    if args.iters <= 0:
        ap.error("--iters must be positive")
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    channel = {"red": 0, "green": 1, "blue": 2}[args.channel]
    wavelength = (args.wavelength if args.wavelength is not None
                  else optics.wavelength_m * 1e9) * 1e-9
    pitch = (args.pitch_um if args.pitch_um is not None
             else optics.slm_pitch_m * 1e6) * 1e-6
    z = args.z if args.z is not None else optics.prop_dist_m
    lr = args.lr if args.lr is not None else (8e-3 if args.preset == "neural-holography" else 5e-2)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.preset == "neural-holography":
        if tuple(optics.slm_res) != NEURAL_IMAGE_RES:
            raise ValueError("The neural-holography preset requires a 1080x1920 SLM grid.")
        target_np = neural_holography_target(args.input, channel)
        roi = central_roi(optics.slm_res, NEURAL_ROI_RES)
    else:
        target_np = make_target(args.input, optics.slm_res, cfg.citl.target_height_px)
        roi = default_roi(optics.slm_res, cfg.citl.roi)
    target = torch.from_numpy(target_np).to(device)
    prop = make_propagator(args.propagation, optics.slm_res, pitch, wavelength, z,
                           device, args.preset)

    print(f"device={device} preset={args.preset} algorithm={args.algorithm} "
          f"propagation={args.propagation}")
    print(f"z={z:.6f} m wavelength={wavelength * 1e9:.3f} nm pitch={pitch * 1e6:.3f} um")
    print(f"iters={args.iters} lr={lr} lr_s={args.lr_s} roi={roi} input={args.input}")
    started = time.time()
    if args.algorithm == "sgd":
        if args.preset == "neural-holography":
            phase, losses, scale = neural_sgd(target, prop, roi, args.iters, lr, args.lr_s)
        else:
            phase, losses, scale = legacy_sgd(target, prop, roi, args.iters, lr,
                                               optics.two_pi_gray)
    else:
        inverse = make_propagator(args.propagation, optics.slm_res, pitch,
                                  wavelength, -z, device, args.preset)
        phase, losses = neural_gs(target, prop, inverse, args.iters)
        scale = None

    output = Path(args.output)
    # OpenCV chooses the encoder from the filename extension.  Treat a bare
    # stem (a common command-line usage) as a PNG output rather than failing
    # after the potentially long optimisation has completed.
    image_suffixes = {".png", ".bmp", ".tif", ".tiff"}
    if output.suffix.lower() not in image_suffixes:
        # E.g. ``0801_0.2SGDASM300`` contains a decimal point but does not
        # have an image extension.  Append rather than replace that suffix.
        output = Path(str(output) + ".png")
        print(f"[INFO] --output had no image extension; writing PNG: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    phase_u8 = (phase_to_u8_neural(phase) if args.preset == "neural-holography"
                else phase_to_u8(phase, optics.two_pi_gray))
    cv2.imwrite(str(output), phase_u8)
    with torch.no_grad():
        emitted_phase = torch.from_numpy(phase_u8.astype(np.float32)).to(device)
        emitted_phase = emitted_phase / 255.0 * TWO_PI
        recon_intensity = prop(torch.exp(1j * emitted_phase)).abs().square()
        recon_intensity /= recon_intensity.max().clamp_min(1e-12)
    prediction_path = output.with_name(output.stem + "_predicted_intensity.png")
    target_path = output.with_name(output.stem + "_target_intensity.png")
    cv2.imwrite(str(prediction_path), (recon_intensity.cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
    cv2.imwrite(str(target_path), (np.square(target_np) * 255).clip(0, 255).astype(np.uint8))
    metadata = {
        "input": str(Path(args.input).resolve()), "output_phase": str(output.resolve()),
        "preset": args.preset, "algorithm": args.algorithm, "propagation": args.propagation,
        "iters": args.iters, "lr": lr, "lr_s": args.lr_s, "learned_scale": scale,
        "z_m": z, "wavelength_nm": wavelength * 1e9, "pitch_um": pitch * 1e6,
        "channel": args.channel, "roi": list(roi), "slm_res": list(optics.slm_res),
        "target_preprocessing": (
            "Peng ImageLoader: crop_to_homography=True; "
            "centre crop/pad to 880x1600, then centre crop/pad to 1080x1920; no resize"
            if args.preset == "neural-holography" else "local make_target"
        ),
        "phase_encoding": "phasemap_8bit(inverted=False)" if args.preset == "neural-holography" else "legacy",
        "elapsed_s": time.time() - started,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"saved phase: {output}")
    print(f"saved predicted intensity: {prediction_path}")
    print(f"saved target intensity: {target_path}")
    print(f"saved settings: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
