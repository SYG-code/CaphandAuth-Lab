"""Decode flat capacitance records with the legacy per-frame grayscale mapping."""

import re

import numpy as np


def _validate_shape(shape: tuple[int, int]) -> None:
    if (not isinstance(shape, tuple) or len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError("shape must be (width, height) with two positive integers")


def _parse_matrix(field: str) -> list[int]:
    """Accept whitespace-separated sensor values and Java Arrays.toString output."""
    field = field.strip()
    if not (field.startswith("[") and field.endswith("]")):
        raise ValueError("expected a bracketed Matrix of integers")
    body = field[1:-1].strip()
    tokens = [s.strip() for s in body.split(",")] if "," in body else body.split()
    if not tokens or any(not re.fullmatch(r"[+-]?[0-9]+", s) for s in tokens):
        raise ValueError("Matrix must contain only integers separated by spaces or commas")
    return [int(s) for s in tokens]


def _decode_frame(field: str, shape: tuple[int, int]) -> np.ndarray:
    width, height = shape
    values = _parse_matrix(field)
    if len(values) != width * height:
        raise ValueError(
            f"expected {width * height} Matrix values for shape {shape}, got {len(values)}"
        )

    # The capture API uses (width, height). NumPy indexes by (row, column).
    matrix = np.asarray(values, dtype=np.float64).reshape(height, width)
    low, high = matrix.min(), matrix.max()
    if high == low:
        return np.zeros(matrix.shape, dtype=np.uint8)
    return ((matrix - low) / (high - low) * 255).astype(np.uint8)
