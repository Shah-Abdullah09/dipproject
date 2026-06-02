from __future__ import annotations

from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def ensure_gray(img: np.ndarray) -> np.ndarray:
    """Ensure a 2D grayscale uint8 image.

    - If input is BGR/RGB-like (H,W,3), converts using OpenCV BGR->GRAY.
    - If input is already 2D, returns it as uint8 (clipped).
    """

    if img is None:
        raise ValueError("Image is None")
    def _normalize_to_u8(gray: np.ndarray) -> np.ndarray:
        if gray.dtype == np.uint8:
            return gray
        g = gray.astype(np.float32)
        g_min = float(np.min(g))
        g_max = float(np.max(g))
        if g_max - g_min <= 1e-12:
            return np.zeros_like(gray, dtype=np.uint8)
        g = (g - g_min) / (g_max - g_min) * 255.0
        return to_uint8(g)

    if img.ndim == 2:
        return _normalize_to_u8(img)

    if img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return _normalize_to_u8(gray)

    if img.ndim == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        return _normalize_to_u8(gray)

    raise ValueError(f"Unsupported image shape: {img.shape}")


def ensure_odd(value: int) -> int:
    v = int(value)
    return v if v % 2 == 1 else v + 1


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def gather_image_files(root: str | Path, max_images: int | None = None) -> list[Path]:
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"Input folder does not exist: {base}")

    paths = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    paths = sorted(paths)
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def timestamp_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
