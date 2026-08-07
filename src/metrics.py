"""MSE, PSNR, and SSIM evaluation helpers."""

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity


def _validate_pair(original: np.ndarray, processed: np.ndarray) -> None:
    if original.shape != processed.shape:
        raise ValueError(f"image shapes differ: {original.shape} != {processed.shape}")
    if original.size == 0:
        raise ValueError("images must not be empty")


def mse(original: np.ndarray, processed: np.ndarray) -> float:
    _validate_pair(original, processed)
    difference = original.astype(np.float64) - processed.astype(np.float64)
    return float(np.mean(difference**2))


def psnr(original: np.ndarray, processed: np.ndarray) -> float:
    error = mse(original, processed)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / error))


def ssim(original: np.ndarray, processed: np.ndarray) -> float:
    _validate_pair(original, processed)
    return float(structural_similarity(original, processed, data_range=255))


def evaluate_image(
    original: np.ndarray, processed: np.ndarray, name: str
) -> dict[str, Any]:
    return {
        "name": name,
        "mse": mse(original, processed),
        "psnr": psnr(original, processed),
        "ssim": ssim(original, processed),
    }


def save_metrics_csv(metrics: Iterable[Mapping[str, Any]], path: Path) -> None:
    rows = [
        {
            "Algorithm": item["name"],
            "MSE": item["mse"],
            "PSNR": item["psnr"],
            "SSIM": item["ssim"],
        }
        for item in metrics
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["Algorithm", "MSE", "PSNR", "SSIM"]).to_csv(
        path, index=False
    )

