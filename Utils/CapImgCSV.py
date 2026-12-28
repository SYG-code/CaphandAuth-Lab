"""Decode flat capacitance records with the legacy per-frame grayscale mapping."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Union

import numpy as np


class CapImgCSVError(ValueError):
    """A format error with enough detail for the desktop to guide a retry."""

    def __init__(
        self, message: str, *, kind: str, line: int | None = None, value_count: int | None = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.line = line
        self.value_count = value_count


class _MatrixSizeError(ValueError):
    def __init__(self, shape: tuple[int, int], value_count: int):
        super().__init__(f"expected {shape[0] * shape[1]} Matrix values for shape {shape}, got {value_count}")
        self.value_count = value_count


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
        raise _MatrixSizeError(shape, len(values))

    # Subtract in integer space so large, adjacent readings remain distinct.
    low, high = min(values), max(values)
    if high == low:
        return np.zeros((height, width), dtype=np.uint8)
    span = high - low
    gray = np.fromiter(((v - low) / span for v in values), dtype=np.float64, count=len(values))
    return (gray * 255).astype(np.uint8).reshape(height, width)


def read_capimg_csv(path: Union[str, Path], shape: tuple[int, int]) -> list[np.ndarray]:
    """Read one frame per CSV record, in file order. shape is (width, height)."""
    path = Path(path)
    if (
        not isinstance(shape, tuple)
        or len(shape) != 2
        or any(type(n) is not int or n <= 0 for n in shape)
    ):
        raise ValueError(f"{path}: shape must be (width, height) with two positive integers")

    frames = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = [s.strip().casefold() for s in next(reader, [])]
            if header.count("matrix") != 1:
                raise CapImgCSVError(f"{path}: expected exactly one Matrix column", kind="header")
            column = header.index("matrix")
            for row in reader:
                if not row:
                    continue
                location = f"{path}, line {reader.line_num}"
                if len(row) != len(header):
                    raise CapImgCSVError(
                        f"{location}: expected {len(header)} CSV fields, got {len(row)}. "
                        "Quote Matrix fields containing commas.",
                        kind="record", line=reader.line_num,
                    )
                try:
                    frames.append(_decode_frame(row[column], shape))
                except _MatrixSizeError as exc:
                    raise CapImgCSVError(
                        f"{location}: invalid Matrix: {exc}", kind="size",
                        line=reader.line_num, value_count=exc.value_count,
                    ) from exc
                except ValueError as exc:
                    raise CapImgCSVError(
                        f"{location}: invalid Matrix: {exc}", kind="record", line=reader.line_num,
                    ) from exc
        except csv.Error as exc:
            raise CapImgCSVError(
                f"{path}, line {reader.line_num}: malformed CSV: {exc}", kind="record", line=reader.line_num,
            ) from exc
        except UnicodeDecodeError as exc:
            raise CapImgCSVError(f"{path}: expected UTF-8 CSV", kind="encoding") from exc
    if not frames:
        raise CapImgCSVError(f"{path}: no matrix records", kind="empty")
    return frames
