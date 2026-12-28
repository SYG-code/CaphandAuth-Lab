"""Inspect one captured swipe and optionally export its grayscale frames."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


def _validated_frames(frames) -> list[np.ndarray]:
    images = list(frames)
    if not images:
        raise ValueError("swipe has no frames")
    shape = None
    for index, image in enumerate(images, start=1):
        if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(f"frame {index} must be a two-dimensional uint8 image")
        if image.size == 0:
            raise ValueError(f"frame {index} is empty")
        if shape is None:
            shape = image.shape
        elif image.shape != shape:
            raise ValueError(f"frame {index} has shape {image.shape}; expected {shape}")
    return images


def inspect_frames(frames) -> dict:
    """Report observable frame properties without guessing biometric accuracy."""
    images = _validated_frames(frames)
    details = []
    constant_indices = []
    repeated_indices = []
    previous = None
    for index, image in enumerate(images, start=1):
        minimum = int(image.min())
        maximum = int(image.max())
        constant = minimum == maximum
        repeated = previous is not None and bool(np.array_equal(image, previous))
        if constant:
            constant_indices.append(index)
        if repeated:
            repeated_indices.append(index)
        details.append({
            "index": index,
            "min": minimum,
            "max": maximum,
            "range": maximum - minimum,
            "mean": float(image.mean()),
            "stddev": float(image.std()),
            "zero_fraction": float(np.count_nonzero(image == 0) / image.size),
            "saturated_fraction": float(np.count_nonzero(image == 255) / image.size),
            "constant": constant,
            "same_as_previous": repeated,
        })
        previous = image
    height, width = images[0].shape
    return {
        "frame_count": len(images),
        "width": width,
        "height": height,
        "nonconstant_frame_count": len(images) - len(constant_indices),
        "constant_frames": constant_indices,
        "repeated_frames": repeated_indices,
        "frames": details,
    }


def export_frames(frames, destination, *, drop_constant: bool = False) -> dict:
    """Write PNGs and a manifest into a new directory without replacing user files."""
    images = _validated_frames(frames)
    report = inspect_frames(images)
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"export destination already exists: {target}")
    selected = [
        (index, image) for index, image in enumerate(images, start=1)
        if not drop_constant or index not in report["constant_frames"]
    ]
    if not selected:
        raise ValueError("all frames are constant; there is nothing to export")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".swipe-export-", dir=target.parent) as temporary:
        temporary_path = Path(temporary)
        for index, image in selected:
            Image.fromarray(image).save(temporary_path / f"frame_{index:04d}.png")
        manifest = {
            "schema_version": 1,
            "frame_count": report["frame_count"],
            "width": report["width"],
            "height": report["height"],
            "exported_indices": [index for index, _ in selected],
            "constant_frames": report["constant_frames"],
            "repeated_frames": report["repeated_frames"],
        }
        (temporary_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"export destination already exists: {target}")
        os.replace(temporary_path, target)
    return manifest
