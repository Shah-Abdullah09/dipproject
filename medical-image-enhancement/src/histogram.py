from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .utils import ensure_gray, to_uint8


def histogram(img: np.ndarray, bins: int = 256) -> tuple[np.ndarray, np.ndarray]:
    gray = ensure_gray(img)
    hist, bin_edges = np.histogram(gray.ravel(), bins=bins, range=(0, 256))
    return hist.astype(np.float64), bin_edges


def equalize_hist(img: np.ndarray) -> np.ndarray:
    """Histogram equalization for grayscale images."""

    gray = ensure_gray(img)
    return cv2.equalizeHist(gray)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    gray = ensure_gray(img)
    t = max(2, int(tile_grid_size))
    c = max(0.1, float(clip_limit))
    clahe_obj = cv2.createCLAHE(clipLimit=c, tileGridSize=(t, t))
    return clahe_obj.apply(gray)


def contrast_stretch(img: np.ndarray, low_percent: float = 2.0, high_percent: float = 98.0) -> np.ndarray:
    """Percentile-based contrast stretching (robust min-max)."""

    gray = ensure_gray(img).astype(np.float32)
    lo = float(np.percentile(gray, low_percent))
    hi = float(np.percentile(gray, high_percent))
    if hi - lo <= 1e-12:
        return to_uint8(gray)
    stretched = (gray - lo) / (hi - lo)
    stretched = np.clip(stretched * 255.0, 0, 255)
    return to_uint8(stretched)


def compare_contrast(img_before: np.ndarray, img_after: np.ndarray) -> dict[str, float]:
    """Simple contrast comparison using standard deviation."""

    b = ensure_gray(img_before).astype(np.float32)
    a = ensure_gray(img_after).astype(np.float32)
    return {
        "std_before": float(np.std(b)),
        "std_after": float(np.std(a)),
        "std_ratio": float(np.std(a) / (np.std(b) + 1e-12)),
    }
