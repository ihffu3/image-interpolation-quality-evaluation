"""Generate compact comparison figures from saved experiment outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.image_io import read_image


def save_image_comparison(
    original_path: Path, result_dir: Path, output_path: Path
) -> None:
    panels = [
        ("Original", read_image(original_path)),
        ("Low resolution", read_image(result_dir / "low_resolution.png")),
        ("Nearest neighbor", read_image(result_dir / "nearest.png")),
        ("Bilinear", read_image(result_dir / "bilinear.png")),
        ("Bicubic", read_image(result_dir / "bicubic.png")),
    ]
    figure, axes = plt.subplots(1, len(panels), figsize=(16, 3.5))
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_psnr_comparison(result_dirs: list[Path], output_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for result_dir in result_dirs:
        table = pd.read_csv(result_dir / "metrics.csv")
        for row in table.to_dict("records"):
            rows.append(
                {
                    "Image": result_dir.name.capitalize(),
                    "Algorithm": row["Algorithm"],
                    "PSNR": row["PSNR"],
                }
            )

    frame = pd.DataFrame(rows)
    pivot = frame.pivot(index="Algorithm", columns="Image", values="PSNR")
    axis = pivot.plot(kind="bar", figsize=(8, 4), rot=0)
    axis.set_ylabel("PSNR (dB)")
    axis.set_title("Interpolation quality comparison")
    axis.grid(axis="y", alpha=0.3)
    figure = axis.get_figure()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

