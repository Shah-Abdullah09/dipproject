from __future__ import annotations

import time
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def mse(img_ref: np.ndarray, img_test: np.ndarray) -> float:
    diff = img_ref.astype(np.float32) - img_test.astype(np.float32)
    return float(np.mean(diff * diff))


def psnr(img_ref: np.ndarray, img_test: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(img_ref, img_test, data_range=255))


def ssim(img_ref: np.ndarray, img_test: np.ndarray) -> float:
    return float(structural_similarity(img_ref, img_test, data_range=255))


def evaluate_pair(img_ref: np.ndarray, img_test: np.ndarray) -> dict[str, float]:
    return {
        "mse": mse(img_ref, img_test),
        "psnr": psnr(img_ref, img_test),
        "ssim": ssim(img_ref, img_test),
    }


def timed_filter_call(func, img, **kwargs):
    start = time.perf_counter()
    out = func(img, **kwargs)
    elapsed = time.perf_counter() - start
    return out, float(elapsed)
