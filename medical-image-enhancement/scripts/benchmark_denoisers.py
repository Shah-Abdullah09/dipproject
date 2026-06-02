from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.denoise import get_classical_filters, get_optional_filters
from src.metrics import evaluate_pair, timed_filter_call
from src.noise import apply_noise
from src.utils import ensure_dir, gather_image_files
from src.visualization import save_difference_image, save_histogram_comparison, save_triplet


def parse_float_list(text: str) -> list[float]:
    return [float(v.strip()) for v in text.split(",") if v.strip()]


def _build_filter_kwargs(filter_name: str, kernel: int) -> dict:
    if filter_name == "freq_lowpass":
        return {"radius": max(5, kernel * 6)}
    return {"ksize": kernel}


def _normalize_noise_level(noise_type: str, noise_level: float) -> float:
    name = noise_type.lower().strip()
    level = float(noise_level)
    if name in {"salt_pepper", "salt-pepper", "salt_and_pepper"}:
        if level > 1.0:
            level = level / 100.0
        return min(max(level, 0.001), 0.5)
    if name == "speckle":
        if level > 1.0:
            level = level / 1000.0
        return min(max(level, 0.0001), 0.2)
    return level


def run_benchmark(args: argparse.Namespace) -> tuple[Path, Path]:
    dataset = Path(args.dataset)
    output_dir = ensure_dir(args.output)
    denoised_dir = ensure_dir(output_dir / "denoised")
    visual_dir = ensure_dir(output_dir / "visuals")

    image_paths = gather_image_files(dataset, max_images=args.max_images)
    if not image_paths:
        raise RuntimeError(f"No images found under: {dataset}")

    available_filters = get_classical_filters()
    if args.include_optional:
        available_filters.update(get_optional_filters())

    selected_filters = [f.strip() for f in args.filters.split(",") if f.strip()]
    filters = {name: available_filters[name] for name in selected_filters if name in available_filters}
    if not filters:
        raise ValueError("No valid filters selected.")

    noise_types = [n.strip() for n in args.noise_types.split(",") if n.strip()]
    noise_levels = parse_float_list(args.noise_levels)

    metrics_csv = output_dir / "metrics.csv"
    rows: list[dict] = []

    for idx, image_path in enumerate(image_paths):
        original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if original is None:
            continue

        for noise_type in noise_types:
            for noise_level in noise_levels:
                level = _normalize_noise_level(noise_type, noise_level)
                noisy = apply_noise(original, noise_type, level)

                for kernel in args.kernels:
                    for filter_name, filter_func in filters.items():
                        kwargs = _build_filter_kwargs(filter_name, kernel)
                        denoised, elapsed = timed_filter_call(filter_func, noisy, **kwargs)
                        result_metrics = evaluate_pair(original, denoised)

                        rel = image_path.stem
                        out_image = denoised_dir / f"{rel}_{noise_type}_{noise_level}_{filter_name}_k{kernel}.png"
                        cv2.imwrite(str(out_image), denoised)

                        diff_path = visual_dir / f"{rel}_{noise_type}_{noise_level}_{filter_name}_k{kernel}_diff.png"
                        hist_path = visual_dir / f"{rel}_{noise_type}_{noise_level}_{filter_name}_k{kernel}_hist.png"
                        triplet_path = visual_dir / f"{rel}_{noise_type}_{noise_level}_{filter_name}_k{kernel}_triplet.png"

                        if idx < args.visual_samples:
                            save_triplet(original, noisy, denoised, triplet_path, title=f"{filter_name} | {noise_type}={noise_level}")
                            save_difference_image(original, denoised, diff_path)
                            save_histogram_comparison(original, noisy, denoised, hist_path)

                        rows.append(
                            {
                                "image": str(image_path),
                                "noise_type": noise_type,
                                "noise_level": level,
                                "filter": filter_name,
                                "kernel": kernel,
                                "mse": result_metrics["mse"],
                                "psnr": result_metrics["psnr"],
                                "ssim": result_metrics["ssim"],
                                "processing_time_sec": elapsed,
                                "output_image": str(out_image),
                            }
                        )

    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "noise_type",
                "noise_level",
                "filter",
                "kernel",
                "mse",
                "psnr",
                "ssim",
                "processing_time_sec",
                "output_image",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_csv = output_dir / "summary.csv"
    write_summary(rows, summary_csv)
    return metrics_csv, summary_csv


def write_summary(rows: list[dict], summary_csv: Path) -> None:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["filter"], []).append(row)

    summary_rows = []
    for filter_name, values in grouped.items():
        summary_rows.append(
            {
                "filter": filter_name,
                "avg_mse": statistics.mean(v["mse"] for v in values),
                "avg_psnr": statistics.mean(v["psnr"] for v in values),
                "avg_ssim": statistics.mean(v["ssim"] for v in values),
                "avg_processing_time_sec": statistics.mean(v["processing_time_sec"] for v in values),
                "num_samples": len(values),
            }
        )

    summary_rows.sort(key=lambda x: x["avg_psnr"], reverse=True)

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filter",
                "avg_mse",
                "avg_psnr",
                "avg_ssim",
                "avg_processing_time_sec",
                "num_samples",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark classical denoising filters on medical images.")
    parser.add_argument("--dataset", default="preprocessed/test", help="Folder containing images for evaluation")
    parser.add_argument("--output", default="benchmark_results", help="Folder to save metrics and plots")
    parser.add_argument("--filters", default="mean,gaussian,median,wiener,bilateral,freq_lowpass")
    parser.add_argument("--include-optional", action="store_true", help="Include NLM, wavelet, and TV filters")
    parser.add_argument("--noise-types", default="gaussian,salt_pepper,speckle")
    parser.add_argument("--noise-levels", default="10,20,30", help="CSV list. For salt-pepper use values in [0,1]")
    parser.add_argument("--kernels", nargs="+", type=int, default=[3, 5, 7])
    parser.add_argument("--max-images", type=int, default=30)
    parser.add_argument("--visual-samples", type=int, default=5, help="How many images to save visual diagnostics for")
    args = parser.parse_args()

    metrics_csv, summary_csv = run_benchmark(args)
    print(f"Benchmark complete. Metrics: {metrics_csv}")
    print(f"Summary: {summary_csv}")


if __name__ == "__main__":
    main()
