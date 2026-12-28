"""Read numeric CSV features for the command line and desktop app."""

from pathlib import Path

import numpy as np


class FeatureImportError(ValueError):
    """A file-picker import error with instructions for the user."""


def read_features(path, delimiter=",") -> np.ndarray:
    try:
        data = np.loadtxt(path, delimiter=delimiter, ndmin=2, encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read numeric feature CSV {path}: {error}") from error
    if data.size == 0:
        raise ValueError(f"feature CSV {path} has no rows")
    return data


def import_features(path) -> np.ndarray:
    """Recognize supported separators and explain common desktop import errors."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig") as source:
            rows = (line.split("#", 1)[0].strip() for line in source)
            first_row = next(filter(None, rows), "")
        if not first_row:
            raise FeatureImportError("文件为空，请选择含提取后特征的 CSV。")
        delimiter = ";" if ";" in first_row else ","
        columns = (column.strip().strip('"').casefold() for column in first_row.split(delimiter))
        if "matrix" in columns:
            raise FeatureImportError("这是 CapImg 原始采集文件。可在「采集文件」查看，当前操作需要提取后的特征 CSV。")
        try:
            features = read_features(path, delimiter)
        except ValueError as error:
            raise FeatureImportError("无法读取特征。请选择 UTF-8 编码、无表头、每行列数相同的数字 CSV。") from error
    except (OSError, UnicodeError) as error:
        raise FeatureImportError("无法打开文件。请检查文件是否存在，并确认它是 UTF-8 编码的 CSV。") from error
    if not np.isfinite(features).all():
        raise FeatureImportError("特征包含空值或无效数字，请重新导出。")
    return features
