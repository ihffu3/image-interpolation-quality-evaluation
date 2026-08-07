"""Nearest-neighbor, bilinear, and bicubic interpolation for grayscale images."""

from numbers import Real

import numpy as np


def _validate_inputs(image: np.ndarray, scale: Real) -> tuple[int, int, float]:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 2 or image.size == 0:
        raise ValueError("image must be a non-empty 2D grayscale array")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError("image must contain numeric pixel values")
    if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real):
        raise TypeError("scale must be a positive number")

    scale_value = float(scale)
    if not np.isfinite(scale_value) or scale_value <= 0:
        raise ValueError("scale must be a finite positive number")
    return image.shape[0], image.shape[1], scale_value


def _output_shape(height: int, width: int, scale: float) -> tuple[int, int]:
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def _map_to_source(target_coordinate: int, scale: float) -> float:
    """Map a target pixel center back to the continuous source coordinate."""
    return (target_coordinate + 0.5) / scale - 0.5


def nearest_neighbor_resize(image: np.ndarray, scale: Real) -> np.ndarray:
    """Resize a grayscale image by copying the closest source pixel."""
    height, width, scale_value = _validate_inputs(image, scale)
    output_height, output_width = _output_shape(height, width, scale_value)
    output = np.empty((output_height, output_width), dtype=np.uint8)

    for target_y in range(output_height):
        source_y = _map_to_source(target_y, scale_value)
        nearest_y = int(np.floor(source_y + 0.5))
        nearest_y = min(max(nearest_y, 0), height - 1)

        for target_x in range(output_width):
            source_x = _map_to_source(target_x, scale_value)
            nearest_x = int(np.floor(source_x + 0.5))
            nearest_x = min(max(nearest_x, 0), width - 1)
            output[target_y, target_x] = np.uint8(
                np.clip(image[nearest_y, nearest_x], 0, 255)
            )

    return output


def bilinear_resize(image: np.ndarray, scale: Real) -> np.ndarray:
    """Resize a grayscale image using a distance-weighted 2 x 2 neighborhood."""
    height, width, scale_value = _validate_inputs(image, scale)
    output_height, output_width = _output_shape(height, width, scale_value)
    source = image.astype(np.float64, copy=False)
    output = np.empty((output_height, output_width), dtype=np.uint8)

    for target_y in range(output_height):
        source_y = np.clip(_map_to_source(target_y, scale_value), 0.0, height - 1.0)
        y0 = int(np.floor(source_y))
        y1 = min(y0 + 1, height - 1)
        y_fraction = source_y - y0

        for target_x in range(output_width):
            source_x = np.clip(
                _map_to_source(target_x, scale_value), 0.0, width - 1.0
            )
            x0 = int(np.floor(source_x))
            x1 = min(x0 + 1, width - 1)
            x_fraction = source_x - x0

            value = (
                (1.0 - x_fraction) * (1.0 - y_fraction) * source[y0, x0]
                + x_fraction * (1.0 - y_fraction) * source[y0, x1]
                + (1.0 - x_fraction) * y_fraction * source[y1, x0]
                + x_fraction * y_fraction * source[y1, x1]
            )
            output[target_y, target_x] = np.uint8(np.clip(np.rint(value), 0, 255))

    return output


def cubic_kernel(x: float, parameter: float = -0.5) -> float:
    """Return the Catmull-Rom cubic-convolution weight for one coordinate."""
    distance = abs(float(x))
    if distance <= 1.0:
        return (
            (parameter + 2.0) * distance**3
            - (parameter + 3.0) * distance**2
            + 1.0
        )
    if distance < 2.0:
        return (
            parameter * distance**3
            - 5.0 * parameter * distance**2
            + 8.0 * parameter * distance
            - 4.0 * parameter
        )
    return 0.0


def bicubic_resize(image: np.ndarray, scale: Real) -> np.ndarray:
    """Resize a grayscale image using a Catmull-Rom 4 x 4 neighborhood."""
    height, width, scale_value = _validate_inputs(image, scale)
    output_height, output_width = _output_shape(height, width, scale_value)
    source = image.astype(np.float64, copy=False)
    output = np.empty((output_height, output_width), dtype=np.uint8)

    for target_y in range(output_height):
        source_y = _map_to_source(target_y, scale_value)
        y_base = int(np.floor(source_y))

        for target_x in range(output_width):
            source_x = _map_to_source(target_x, scale_value)
            x_base = int(np.floor(source_x))
            value = 0.0

            for y_offset in range(-1, 3):
                neighbor_y = y_base + y_offset
                sample_y = min(max(neighbor_y, 0), height - 1)
                weight_y = cubic_kernel(source_y - neighbor_y)

                for x_offset in range(-1, 3):
                    neighbor_x = x_base + x_offset
                    sample_x = min(max(neighbor_x, 0), width - 1)
                    weight_x = cubic_kernel(source_x - neighbor_x)
                    value += source[sample_y, sample_x] * weight_x * weight_y

            output[target_y, target_x] = np.uint8(np.clip(np.rint(value), 0, 255))

    return output

