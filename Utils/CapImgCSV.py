"""Decode flat capacitance records with the legacy per-frame grayscale mapping."""

import csv
import re
from pathlib import Path
from typing import Union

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


def read_capimg_csv(path: Union[str, Path], shape: tuple[int, int]) -> list[np.ndarray]:
    """Read one frame per CSV record, in file order. shape is (width, height)."""
    path = Path(path)
    _validate_shape(shape)
    frames = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = [s.strip().casefold() for s in next(reader, [])]
            if header.count("matrix") != 1:
                raise ValueError(f"{path}: expected exactly one Matrix column")
            column = header.index("matrix")
            for row in reader:
                if not row:
                    continue
                location = f"{path}, line {reader.line_num}"
                if len(row) != len(header):
                    raise ValueError(
                        f"{location}: expected {len(header)} CSV fields, got {len(row)}. "
                        "Quote Matrix fields containing commas."
                    )
                try:
                    frames.append(_decode_frame(row[column], shape))
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"{location}: invalid Matrix: {exc}") from exc
        except csv.Error as exc:
            raise ValueError(f"{path}, line {reader.line_num}: malformed CSV: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: expected UTF-8 CSV") from exc
    if not frames:
        raise ValueError(f"{path}: no matrix records")
    return frames
