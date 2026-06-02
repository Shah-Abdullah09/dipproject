from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from scipy.signal import wiener


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def _ensure_odd(ksize: int) -> int:
    return ksize if ksize % 2 == 1 else ksize + 1


def mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    k = _ensure_odd(ksize)
    return cv2.blur(img, (k, k))


def gaussian_filter(img: np.ndarray, ksize: int = 3, sigma: float = 0.0) -> np.ndarray:
    k = _ensure_odd(ksize)
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    k = _ensure_odd(ksize)
    return cv2.medianBlur(img, k)


def wiener_filter(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    k = _ensure_odd(ksize)
    filtered = wiener(img.astype(np.float32), mysize=(k, k))
    return _to_uint8(filtered)


def bilateral_filter(
    img: np.ndarray,
    ksize: int = 5,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    k = _ensure_odd(ksize)
    return cv2.bilateralFilter(img, d=k, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def frequency_low_pass_filter(img: np.ndarray, radius: int = 30) -> np.ndarray:
    f = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f)

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = (x - ccol) ** 2 + (y - crow) ** 2 <= radius**2

    f_shift_filtered = f_shift * mask
    f_ishift = np.fft.ifftshift(f_shift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    return _to_uint8(np.abs(img_back))


def nlm_filter(img: np.ndarray, h: float = 0.12, patch_size: int = 5, patch_distance: int = 6) -> np.ndarray:
    from skimage.restoration import denoise_nl_means, estimate_sigma

    img_f = img.astype(np.float32) / 255.0
    sigma = float(np.mean(estimate_sigma(img_f, channel_axis=None)))
    den = denoise_nl_means(
        img_f,
        h=max(h * sigma, 1e-6),
        patch_size=patch_size,
        patch_distance=patch_distance,
        fast_mode=True,
        channel_axis=None,
    )
    return _to_uint8(den * 255.0)


def wavelet_denoise_filter(img: np.ndarray, mode: str = "soft", wavelet: str = "db1") -> np.ndarray:
    from skimage.restoration import denoise_wavelet

    img_f = img.astype(np.float32) / 255.0
    den = denoise_wavelet(
        img_f,
        channel_axis=None,
        mode=mode,
        wavelet=wavelet,
        convert2ycbcr=False,
        rescale_sigma=True,
    )
    return _to_uint8(den * 255.0)


def total_variation_filter(img: np.ndarray, weight: float = 0.08) -> np.ndarray:
    from skimage.restoration import denoise_tv_chambolle

    img_f = img.astype(np.float32) / 255.0
    den = denoise_tv_chambolle(img_f, weight=weight, channel_axis=None)
    return _to_uint8(den * 255.0)


def get_classical_filters() -> dict[str, Callable[..., np.ndarray]]:
    return {
        "mean": mean_filter,
        "gaussian": gaussian_filter,
        "median": median_filter,
        "wiener": wiener_filter,
        "bilateral": bilateral_filter,
        "freq_lowpass": frequency_low_pass_filter,
    }


def get_optional_filters() -> dict[str, Callable[..., np.ndarray]]:
    return {
        "nlm": nlm_filter,
        "wavelet": wavelet_denoise_filter,
        "tv": total_variation_filter,
    }
