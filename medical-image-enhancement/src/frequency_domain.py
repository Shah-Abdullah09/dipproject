from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

from .utils import ensure_gray, to_uint8

FreqFilter = Literal["spectrum", "lowpass", "highpass", "gaussian_lowpass"]


def fft_spectrum(img: np.ndarray) -> np.ndarray:
    """Return log-magnitude spectrum image (uint8) for visualization."""

    gray = ensure_gray(img)
    f = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(f_shift))
    magnitude = magnitude / (magnitude.max() + 1e-12) * 255.0
    return to_uint8(magnitude)


def _circular_mask(shape: Tuple[int, int], radius: int) -> np.ndarray:
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = (x - ccol) ** 2 + (y - crow) ** 2 <= int(radius) ** 2
    return mask.astype(np.float32)


def _gaussian_lowpass_mask(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    """Gaussian low-pass transfer function H(u,v) in a 2D frequency grid.

    H(u,v) = exp(-D(u,v)^2 / (2 * D0^2))
    where D0 is the cutoff frequency.
    """

    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    d2 = (x - ccol) ** 2 + (y - crow) ** 2
    d0 = float(max(1.0, cutoff))
    return np.exp(-d2 / (2.0 * (d0**2))).astype(np.float32)


def apply_frequency_filter(img: np.ndarray, kind: FreqFilter, radius: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Apply frequency-domain visualization or filtering.

    Returns:
      (reconstructed_image_uint8, spectrum_uint8)

    For kind='spectrum', returns (original_gray, spectrum).
    """

    gray = ensure_gray(img)
    spectrum = fft_spectrum(gray)

    mode = kind.lower().strip()
    if mode == "spectrum":
        return gray, spectrum

    f = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f)

    r = max(1, int(radius))
    low = _circular_mask(gray.shape, r)
    if mode == "lowpass":
        mask = low
    elif mode == "highpass":
        mask = 1.0 - low
    elif mode == "gaussian_lowpass":
        mask = _gaussian_lowpass_mask(gray.shape, cutoff=float(r))
    else:
        raise ValueError(f"Unsupported frequency filter: {kind}")

    f_filtered = f_shift * mask
    f_ishift = np.fft.ifftshift(f_filtered)
    img_back = np.fft.ifft2(f_ishift)

    recon = to_uint8(np.abs(img_back))
    spectrum_f = np.log1p(np.abs(f_filtered))
    spectrum_f = spectrum_f / (spectrum_f.max() + 1e-12) * 255.0
    return recon, to_uint8(spectrum_f)
