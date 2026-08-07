"""Command-line entry point for the image interpolation evaluation pipeline."""

import argparse
from pathlib import Path

from src.pipeline import run_all_images
from src.visualization import save_image_comparison, save_psnr_comparison


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare three image interpolation methods on grayscale images."
    )
    parser.add_argument(
        "--input-dir", type=Path, default=PROJECT_ROOT / "data" / "input"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results"
    )
    parser.add_argument("--scale", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_all_images(args.input_dir, args.output_dir, args.scale)
    result_dirs: list[Path] = []

    for image_path in sorted(args.input_dir.iterdir()):
        if image_path.stem not in metrics:
            continue
        result_dir = args.output_dir / image_path.stem
        result_dirs.append(result_dir)
        save_image_comparison(
            image_path,
            result_dir,
            args.output_dir / "figures" / f"{image_path.stem}_comparison.png",
        )

    save_psnr_comparison(
        result_dirs, args.output_dir / "figures" / "psnr_comparison.png"
    )
    print(f"Processed {len(metrics)} image(s). Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

