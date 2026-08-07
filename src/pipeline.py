"""Batch pipeline connecting image preparation, interpolation, and evaluation."""

from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from src.image_io import create_low_resolution_image, list_input_images, read_image, save_image
from src.interpolation import bicubic_resize, bilinear_resize, nearest_neighbor_resize
from src.metrics import evaluate_image, save_metrics_csv


def _validate_scale(scale: Real) -> float:
    if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real):
        raise TypeError("scale must be greater than 1")
    scale_value = float(scale)
    if not np.isfinite(scale_value) or scale_value <= 1:
        raise ValueError("scale must be a finite number greater than 1")
    return scale_value


def _match_original_shape(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    target_height, target_width = shape
    matched = image[:target_height, :target_width]
    missing_height = target_height - matched.shape[0]
    missing_width = target_width - matched.shape[1]
    if missing_height > 0 or missing_width > 0:
        matched = np.pad(
            matched, ((0, missing_height), (0, missing_width)), mode="edge"
        )
    return matched


def run_single_image(
    image_path: Path, output_dir: Path, scale: Real = 2
) -> list[dict[str, Any]]:
    scale_value = _validate_scale(scale)
    original = read_image(image_path, grayscale=True)
    low_resolution = create_low_resolution_image(original, 1.0 / scale_value)
    save_image(output_dir / "low_resolution.png", low_resolution)

    restored_images = {
        "Nearest Neighbor": nearest_neighbor_resize(low_resolution, scale_value),
        "Bilinear": bilinear_resize(low_resolution, scale_value),
        "Bicubic": bicubic_resize(low_resolution, scale_value),
    }
    filenames = {
        "Nearest Neighbor": "nearest.png",
        "Bilinear": "bilinear.png",
        "Bicubic": "bicubic.png",
    }

    metrics: list[dict[str, Any]] = []
    for name, restored in restored_images.items():
        restored = _match_original_shape(restored, original.shape)
        save_image(output_dir / filenames[name], restored)
        metrics.append(evaluate_image(original, restored, name))

    save_metrics_csv(metrics, output_dir / "metrics.csv")
    return metrics


def run_all_images(
    input_dir: Path, output_dir: Path, scale: Real = 2
) -> dict[str, list[dict[str, Any]]]:
    images = list_input_images(input_dir)
    if not images:
        raise FileNotFoundError(f"no supported images found in {input_dir}")

    results: dict[str, list[dict[str, Any]]] = {}
    for image_path in images:
        results[image_path.stem] = run_single_image(
            image_path, output_dir / image_path.stem, scale
        )
    return results

