from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def resize_image(img: np.ndarray, size: int | Tuple[int, int]) -> np.ndarray:
    if isinstance(size, int):
        width = height = size
    else:
        width, height = size
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def normalize_image(img: np.ndarray) -> np.ndarray:
    img_float = img.astype(np.float32)
    min_val = float(img_float.min())
    max_val = float(img_float.max())
    if max_val - min_val <= 1e-12:
        return np.zeros_like(img, dtype=np.uint8)
    img_norm = (img_float - min_val) / (max_val - min_val)
    return np.clip(img_norm * 255.0, 0, 255).astype(np.uint8)


def load_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Invalid or unreadable image: {path}")
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), img)
    if not ok:
        raise IOError(f"Failed to write image: {output_path}")


def preprocess_image(
    src_path: str | Path,
    resize: int | Tuple[int, int] = 256,
    normalize: bool = True,
) -> np.ndarray:
    img = load_gray(src_path)
    img = resize_image(img, resize)
    if normalize:
        img = normalize_image(img)
    return img


def preprocess_and_save(
    src_path: str | Path,
    dst_path: str | Path,
    resize: int | Tuple[int, int] = 256,
    normalize: bool = True,
) -> None:
    img = preprocess_image(src_path, resize=resize, normalize=normalize)
    save_image(dst_path, img)


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def gather_images(dataset_dir: str | Path, max_samples: int | None = None) -> list[Path]:
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset not found: {root}")
    files = [p for p in root.rglob("*") if p.is_file() and is_supported_image(p)]
    files = sorted(files)
    if max_samples is not None:
        files = files[:max_samples]
    return files


def preprocess_dataset(
    image_paths: Iterable[Path],
    output_root: str | Path,
    dataset_root: str | Path,
    resize: int = 256,
    normalize: bool = True,
) -> int:
    out_root = Path(output_root)
    dataset_root = Path(dataset_root)
    count = 0
    for src in image_paths:
        try:
            relative = src.relative_to(dataset_root)
        except ValueError:
            relative = Path(src.name)
        dst = out_root / relative
        preprocess_and_save(src, dst, resize=resize, normalize=normalize)
        count += 1
    return count
