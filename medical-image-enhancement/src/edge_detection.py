from __future__ import annotations

import cv2
import numpy as np

from .utils import ensure_gray, ensure_odd, to_uint8


def _nearest_valid_cv_ksize(ksize: int) -> int:
    """OpenCV derivatives typically support ksize in {1,3,5,7}."""

    k = ensure_odd(ksize)
    valid = [1, 3, 5, 7]
    return min(valid, key=lambda v: abs(v - k))


def sobel_edges(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    gray = ensure_gray(img).astype(np.float32)
    k = _nearest_valid_cv_ksize(ksize)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=k)
    mag = cv2.magnitude(gx, gy)
    mag = mag / (mag.max() + 1e-12) * 255.0
    return to_uint8(mag)


def canny_edges(img: np.ndarray, threshold1: int = 50, threshold2: int = 150, aperture_size: int = 3) -> np.ndarray:
    gray = ensure_gray(img)
    a = _nearest_valid_cv_ksize(aperture_size)
    t1 = max(0, int(threshold1))
    t2 = max(t1 + 1, int(threshold2))
    return cv2.Canny(gray, t1, t2, apertureSize=a, L2gradient=True)


def laplacian_edges(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    gray = ensure_gray(img).astype(np.float32)
    k = _nearest_valid_cv_ksize(ksize)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=k)
    lap = np.abs(lap)
    lap = lap / (lap.max() + 1e-12) * 255.0
    return to_uint8(lap)
