"""Read one swipe as a sequence of two-dimensional grayscale arrays."""

import re
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from Utils.CapImgCSV import read_capimg_csv


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _frame_key(path: Path):
    # Numeric and text parts alternate. Resolve ties such as 1 vs 01 by name.
    parts = re.split(r"([0-9]+)", path.name.casefold())
    return tuple(int(s) if i % 2 else s for i, s in enumerate(parts)), path.name


def read_image_directory(directory: Union[str, Path]) -> list[np.ndarray]:
    """Read supported image files directly in directory in natural filename order."""
    root = Path(directory)
    paths = sorted(
        (p for p in root.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS and p.is_file()),
        key=_frame_key,
    )
    if not paths:
        raise ValueError(f"{root}: no supported image files")

    frames = []
    for path in paths:
        try:
            with Image.open(path) as image:
                frame = np.array(image.convert("L"))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"{path}: failed to decode image") from exc

        if frames and frame.shape != frames[0].shape:
            raise ValueError(
                f"{path}: expected frame shape {frames[0].shape}, got {frame.shape}"
            )
        frames.append(frame)
    return frames


def load_frames(
    source: Union[str, Path], *, shape: Optional[tuple[int, int]] = None
) -> list[np.ndarray]:
    """Read a swipe directory or a CSV with explicit (width, height) dimensions."""
    path = Path(source)
    if path.is_dir():
        if shape is not None:
            raise ValueError(f"{path}: shape is only valid for CSV input")
        return read_image_directory(path)
    if not path.exists():
        raise FileNotFoundError(f"{path}: input does not exist")
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(f"{path}: expected an image directory or .csv file")
    if shape is None:
        raise ValueError(f"{path}: CSV input requires shape=(width, height)")
    return read_capimg_csv(path, shape)
