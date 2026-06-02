from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_triplet(original: np.ndarray, noisy: np.ndarray, denoised: np.ndarray, out_path: str | Path, title: str = "") -> None:
    p = _ensure_parent(out_path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(noisy, cmap="gray")
    axes[1].set_title("Noisy")
    axes[1].axis("off")
    axes[2].imshow(denoised, cmap="gray")
    axes[2].set_title("Denoised")
    axes[2].axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)


def save_difference_image(reference: np.ndarray, test: np.ndarray, out_path: str | Path) -> None:
    p = _ensure_parent(out_path)
    diff = np.abs(reference.astype(np.float32) - test.astype(np.float32))
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(diff, cmap="magma")
    ax.set_title("Absolute Difference")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)


def save_histogram_comparison(original: np.ndarray, noisy: np.ndarray, denoised: np.ndarray, out_path: str | Path) -> None:
    p = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(original.ravel(), bins=64, alpha=0.5, label="Original", density=True)
    ax.hist(noisy.ravel(), bins=64, alpha=0.5, label="Noisy", density=True)
    ax.hist(denoised.ravel(), bins=64, alpha=0.5, label="Denoised", density=True)
    ax.set_xlabel("Pixel Value")
    ax.set_ylabel("Density")
    ax.set_title("Histogram Comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
