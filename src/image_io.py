"""Image input/output helpers used by the evaluation pipeline."""

from pathlib import Path
from typing import Union

import cv2
import numpy as np


PathLike = Union[str, Path]
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(path: PathLike, grayscale: bool = True) -> np.ndarray:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")

    buffer = np.fromfile(image_path, dtype=np.uint8)
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(buffer, mode)
    if image is None:
        raise ValueError(f"could not decode image: {image_path}")
    return image


def save_image(path: PathLike, image: np.ndarray) -> None:
    output_path = Path(path)
    if not output_path.suffix:
        raise ValueError(f"output path needs an image extension: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(output_path.suffix, image)
    if not success:
        raise ValueError(f"could not encode image: {output_path}")
    encoded.tofile(output_path)


def list_input_images(input_dir: PathLike) -> list[Path]:
    directory = Path(input_dir)
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )


def create_low_resolution_image(image: np.ndarray, scale: float) -> np.ndarray:
    """Downsample an image to build the controlled low-resolution input."""
    if image.size == 0 or image.ndim < 2:
        raise ValueError("image must be a non-empty array")
    if not 0 < scale < 1:
        raise ValueError("downsampling scale must be between 0 and 1")
    height, width = image.shape[:2]
    target_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, target_size)

