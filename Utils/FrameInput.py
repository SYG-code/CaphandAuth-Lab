"""Read one swipe as a sequence of two-dimensional grayscale arrays."""

import re
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image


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
