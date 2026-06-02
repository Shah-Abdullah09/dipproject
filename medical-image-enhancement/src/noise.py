from __future__ import annotations

import numpy as np


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def add_gaussian_noise(img: np.ndarray, sigma: float = 15.0, mean: float = 0.0) -> np.ndarray:
    noise = np.random.normal(loc=mean, scale=sigma, size=img.shape)
    return _to_uint8(img.astype(np.float32) + noise)


def add_salt_pepper_noise(img: np.ndarray, amount: float = 0.03, salt_vs_pepper: float = 0.5) -> np.ndarray:
    noisy = img.copy()
    n_total = img.size
    n_salt = int(n_total * amount * salt_vs_pepper)
    n_pepper = int(n_total * amount * (1.0 - salt_vs_pepper))

    rows = np.random.randint(0, img.shape[0], n_salt)
    cols = np.random.randint(0, img.shape[1], n_salt)
    noisy[rows, cols] = 255

    rows = np.random.randint(0, img.shape[0], n_pepper)
    cols = np.random.randint(0, img.shape[1], n_pepper)
    noisy[rows, cols] = 0
    return noisy


def add_speckle_noise(img: np.ndarray, variance: float = 0.02) -> np.ndarray:
    img_f = img.astype(np.float32) / 255.0
    noise = np.random.normal(0.0, np.sqrt(variance), img.shape)
    noisy = img_f + img_f * noise
    return _to_uint8(noisy * 255.0)


def apply_noise(img: np.ndarray, noise_type: str, noise_level: float) -> np.ndarray:
    name = noise_type.lower().strip()
    if name == "gaussian":
        return add_gaussian_noise(img, sigma=noise_level)
    if name in {"salt_pepper", "salt-pepper", "salt_and_pepper"}:
        return add_salt_pepper_noise(img, amount=max(1e-4, min(noise_level, 0.5)))
    if name == "speckle":
        return add_speckle_noise(img, variance=max(1e-5, noise_level))
    raise ValueError(f"Unsupported noise type: {noise_type}")
