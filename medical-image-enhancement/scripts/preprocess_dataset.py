from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocess import gather_images, preprocess_and_save


def has_train_test_folders(dataset_root: Path) -> bool:
    return (dataset_root / "train").exists() and (dataset_root / "test").exists()


def preprocess_with_existing_split(args: argparse.Namespace) -> tuple[int, int]:
    dataset_root = Path(args.dataset)
    out_root = Path(args.output)
    total_train = 0
    total_test = 0

    for split_name in ("train", "test"):
        split_input = dataset_root / split_name
        split_images = gather_images(split_input)
        if args.max_samples is not None:
            split_images = split_images[: args.max_samples]

        for src in split_images:
            relative = src.relative_to(split_input)
            dst = out_root / split_name / relative
            preprocess_and_save(src, dst, resize=args.resize, normalize=not args.no_normalize)

        if split_name == "train":
            total_train = len(split_images)
        else:
            total_test = len(split_images)

    return total_train, total_test


def preprocess_with_random_split(args: argparse.Namespace) -> tuple[int, int]:
    dataset_root = Path(args.dataset)
    out_root = Path(args.output)

    images = gather_images(dataset_root, max_samples=args.max_samples)
    random.shuffle(images)

    n_train = int(len(images) * args.split)
    train_images = images[:n_train]
    test_images = images[n_train:]

    for src in train_images:
        dst = out_root / "train" / src.name
        preprocess_and_save(src, dst, resize=args.resize, normalize=not args.no_normalize)

    for src in test_images:
        dst = out_root / "test" / src.name
        preprocess_and_save(src, dst, resize=args.resize, normalize=not args.no_normalize)

    return len(train_images), len(test_images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess medical image dataset for denoising benchmarks.")
    parser.add_argument("--dataset", required=True, help="Path to input dataset root")
    parser.add_argument("--output", default="preprocessed", help="Path to save processed dataset")
    parser.add_argument("--resize", type=int, default=256, help="Output image size, e.g. 256 for 256x256")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on number of images")
    parser.add_argument("--split", type=float, default=0.8, help="Train split ratio if dataset has no train/test")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split")
    parser.add_argument("--no-normalize", action="store_true", help="Disable min-max normalization")
    args = parser.parse_args()

    random.seed(args.seed)
    Path(args.output).mkdir(parents=True, exist_ok=True)

    if has_train_test_folders(Path(args.dataset)):
        n_train, n_test = preprocess_with_existing_split(args)
    else:
        n_train, n_test = preprocess_with_random_split(args)

    print(
        f"Preprocessing complete. train={n_train}, test={n_test}, "
        f"resize={args.resize}, output={Path(args.output).resolve()}"
    )


if __name__ == "__main__":
    main()
