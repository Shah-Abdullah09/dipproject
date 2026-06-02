from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_metrics(metrics_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(metrics_csv)
    required_cols = {"filter", "kernel", "psnr", "ssim", "processing_time_sec"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {sorted(missing)}")
    return df


def plot_metric_vs_kernel(df: pd.DataFrame, metric: str, out_path: Path, title: str, ylabel: str) -> None:
    pivot = df.groupby(["filter", "kernel"], as_index=False)[metric].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    for filter_name, part in pivot.groupby("filter"):
        part = part.sort_values("kernel")
        ax.plot(part["kernel"], part[metric], marker="o", label=filter_name)
    ax.set_xlabel("Kernel Size")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_filter_bar(df: pd.DataFrame, metric: str, out_path: Path, title: str, ylabel: str) -> None:
    summary = df.groupby("filter", as_index=False)[metric].mean().sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary["filter"], summary[metric])
    ax.set_xlabel("Filter")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark graphs from metrics.csv")
    parser.add_argument("--metrics", default="benchmark_results/metrics.csv")
    parser.add_argument("--out", default="graphs")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics(args.metrics)
    plot_metric_vs_kernel(df, "psnr", out_dir / "psnr_vs_kernel.png", "Average PSNR vs Kernel", "PSNR (dB)")
    plot_metric_vs_kernel(df, "ssim", out_dir / "ssim_vs_kernel.png", "Average SSIM vs Kernel", "SSIM")
    plot_metric_vs_kernel(
        df,
        "processing_time_sec",
        out_dir / "time_vs_kernel.png",
        "Average Processing Time vs Kernel",
        "Time (seconds)",
    )

    plot_filter_bar(df, "psnr", out_dir / "psnr_by_filter.png", "Average PSNR by Filter", "PSNR (dB)")
    plot_filter_bar(df, "ssim", out_dir / "ssim_by_filter.png", "Average SSIM by Filter", "SSIM")
    plot_filter_bar(
        df,
        "processing_time_sec",
        out_dir / "time_by_filter.png",
        "Average Processing Time by Filter",
        "Time (seconds)",
    )
    print(f"Saved graphs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
