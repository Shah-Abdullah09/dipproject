from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from .utils import ensure_gray, ensure_odd, to_uint8

MorphOp = Literal["erode", "dilate", "open", "close"]


def mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    k = ensure_odd(ksize)
    return cv2.blur(ensure_gray(img), (k, k))


def gaussian_filter(img: np.ndarray, ksize: int = 3, sigma: float = 0.0) -> np.ndarray:
    k = ensure_odd(ksize)
    return cv2.GaussianBlur(ensure_gray(img), (k, k), sigmaX=float(sigma))


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    k = ensure_odd(ksize)
    return cv2.medianBlur(ensure_gray(img), k)


def morphological(img: np.ndarray, op: MorphOp, ksize: int = 3, iterations: int = 1) -> np.ndarray:
    src = ensure_gray(img)
    k = ensure_odd(ksize)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    it = max(1, int(iterations))

    name = op.lower().strip()
    if name == "erode":
        return cv2.erode(src, kernel, iterations=it)
    if name == "dilate":
        return cv2.dilate(src, kernel, iterations=it)
    if name == "open":
        return cv2.morphologyEx(src, cv2.MORPH_OPEN, kernel, iterations=it)
    if name == "close":
        return cv2.morphologyEx(src, cv2.MORPH_CLOSE, kernel, iterations=it)
    raise ValueError(f"Unsupported morphological op: {op}")


def sharpen_unsharp(img: np.ndarray, ksize: int = 5, amount: float = 1.0, sigma: float = 0.0) -> np.ndarray:
    """Unsharp masking: sharpen = img*(1+amount) - blur*amount."""

    src = ensure_gray(img)
    k = ensure_odd(ksize)
    blur = cv2.GaussianBlur(src, (k, k), sigmaX=float(sigma))
    sharpened = cv2.addWeighted(src, 1.0 + float(amount), blur, -float(amount), 0)
    return to_uint8(sharpened)


def adjust_brightness_contrast(img: np.ndarray, brightness: float = 0.0, contrast: float = 1.0) -> np.ndarray:
    """brightness in [-100..100] (roughly), contrast as a multiplier (e.g. 1.0 no change)."""

    src = ensure_gray(img).astype(np.float32)
    out = src * float(contrast) + float(brightness)
    return to_uint8(out)
