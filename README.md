<img src="docs/visual/banner.svg" width="100%" alt="Image interpolation and quality evaluation" />

<p align="center"><a href="#implementation">Methods</a> &nbsp;·&nbsp; <a href="#evaluation">Metrics</a> &nbsp;·&nbsp; <a href="results/figures/peppers_error_maps.png">Error maps</a> &nbsp;·&nbsp; <a href="#usage">Run</a> &nbsp;·&nbsp; <a href="https://github.com/ihffu3">Yuchang Zhu</a></p>

<h1 align="center">Image interpolation and quality evaluation</h1>

<p align="center"><strong>3 interpolation methods</strong> · 2× restoration · MSE, PSNR and SSIM</p>

Nearest-neighbor, bilinear and bicubic interpolation are implemented directly in NumPy. The same evaluation pipeline compares each restored image with the original grayscale reference.

[![Peppers comparison](results/figures/peppers_comparison.png)](results/figures/peppers_comparison.png)

[Compare Mandrill](results/figures/mandrill_comparison.png) · [Explore error maps](results/figures/peppers_error_maps.png) · [Validation records](results/metrics/validation_results.csv)

## Features

- Nearest-neighbor, bilinear, and bicubic interpolation implemented directly with NumPy
- Batch processing for grayscale images with configurable input, output, and scale paths
- MSE, PSNR, and SSIM evaluation against the original high-resolution image
- Saved interpolation outputs, CSV metrics, comparison figures, and validation records

## Implementation

Each target pixel is mapped back to a continuous source coordinate using pixel-center alignment. Nearest-neighbor selects the closest source pixel, bilinear interpolation combines a `2 x 2` neighborhood, and bicubic interpolation uses a Catmull-Rom cubic kernel over a `4 x 4` neighborhood.

OpenCV is used for image I/O and to create the controlled low-resolution input. The three enlargement algorithms themselves do not call OpenCV's resize functions.

## Evaluation

The recorded experiment first reduced each source image to half resolution and then restored it at `2x`. Results were compared with the original grayscale image using MSE, PSNR, and SSIM.

| Image | Method | MSE | PSNR (dB) | SSIM |
| --- | --- | ---: | ---: | ---: |
| Peppers | Nearest neighbor | 67.1210 | 29.8622 | 0.8845 |
| Peppers | Bilinear | 51.8947 | 30.9796 | 0.8861 |
| Peppers | Bicubic | 43.2002 | 31.7759 | 0.8990 |
| Mandrill | Nearest neighbor | 300.3790 | 23.3541 | 0.7546 |
| Mandrill | Bilinear | 313.7351 | 23.1652 | 0.7006 |
| Mandrill | Bicubic | 274.1534 | 23.7509 | 0.7560 |

Bicubic interpolation produced the best overall recorded quality across the two test images. The repository also keeps constant-preservation, identity-scale, output-shape, and weight-normalization checks in [`results/metrics/validation_results.csv`](results/metrics/validation_results.csv). Runtime measurements are retained as local reference data rather than hardware-independent benchmarks.

## Project Structure

```text
.
├── data/
│   └── input/                 # Peppers and Mandrill test images
├── results/
│   ├── figures/               # Comparison and diagnostic plots
│   ├── metrics/               # Aggregated and extended CSV results
│   ├── mandrill/              # Per-method outputs and metrics
│   └── peppers/
├── src/
│   ├── image_io.py
│   ├── interpolation.py       # Core interpolation algorithms
│   ├── metrics.py
│   ├── pipeline.py
│   └── visualization.py
├── main.py
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Usage

Run the recorded `2x` evaluation with the included inputs:

```bash
python main.py
```

Use different directories or another enlargement factor:

```bash
python main.py --input-dir data/input --output-dir results --scale 4
```

Generated images and per-image metrics are written below `results/`. The included Peppers and Mandrill files are the test images used by the original project; confirm their upstream usage terms before redistributing them elsewhere.
