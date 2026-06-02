from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _format_table(df: pd.DataFrame) -> str:
    lines = ["| Filter | PSNR | SSIM | Processing Time |", "|---|---:|---:|---:|"]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['filter']} | {row['avg_psnr']:.3f} | {row['avg_ssim']:.4f} | {row['avg_processing_time_sec']:.4f}s |"
        )
    return "\n".join(lines)


def generate_report(metrics_csv: Path, summary_csv: Path, graphs_dir: Path, output_md: Path) -> None:
    metrics = pd.read_csv(metrics_csv)
    summary = pd.read_csv(summary_csv)

    best = summary.sort_values(["avg_psnr", "avg_ssim"], ascending=False).iloc[0]

    report_lines = [
        "# Medical Image Denoising and Performance Evaluation Using Classical Filters",
        "",
        "## Objective",
        "Evaluate classical denoising methods on medical images using synthetic noise without training any AI model.",
        "",
        "## Workflow",
        "Medical Dataset -> Preprocessing -> Add Noise -> Apply Filters -> Compute Metrics -> Compare Results -> Generate Graphs",
        "",
        "## Benchmark Summary",
        f"Total experiments: {len(metrics)}",
        f"Unique images: {metrics['image'].nunique()}",
        f"Noise types: {', '.join(sorted(metrics['noise_type'].unique()))}",
        f"Kernel sizes: {', '.join(str(k) for k in sorted(metrics['kernel'].unique()))}",
        "",
        "## Comparison Table",
        _format_table(summary),
        "",
        "## Best Performing Filter",
        f"Best filter by average PSNR: **{best['filter']}**",
        f"- Average PSNR: {best['avg_psnr']:.3f} dB",
        f"- Average SSIM: {best['avg_ssim']:.4f}",
        f"- Average Processing Time: {best['avg_processing_time_sec']:.4f} s",
        "",
        "## Output Artifacts",
        f"- Metrics CSV: {metrics_csv}",
        f"- Summary CSV: {summary_csv}",
        f"- Graphs folder: {graphs_dir}",
        "",
        "## Notes",
        "This project uses only classical image processing methods: Mean, Gaussian, Median, Wiener, Bilateral, and Frequency-Domain Low-Pass filtering.",
    ]

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate markdown report from benchmark outputs")
    parser.add_argument("--metrics", default="benchmark_results/metrics.csv")
    parser.add_argument("--summary", default="benchmark_results/summary.csv")
    parser.add_argument("--graphs", default="graphs")
    parser.add_argument("--output", default="REPORT.md")
    args = parser.parse_args()

    generate_report(Path(args.metrics), Path(args.summary), Path(args.graphs), Path(args.output))
    print(f"Report generated at: {Path(args.output).resolve()}")
