"""Load and inspect an unprocessed CapImg capture."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Utils.CapImgCSV import CapImgCSVError, read_capimg_csv
from .swipe_quality import inspect_frames


DEFAULT_CAPTURE_SHAPE = (37, 49)


class CaptureImportError(ValueError):
    """An import problem with instructions suitable for the desktop."""


@dataclass(frozen=True)
class Capture:
    source: Path
    frames: list[np.ndarray]
    report: dict


def load_capture(source: Path, shape: tuple[int, int] = DEFAULT_CAPTURE_SHAPE) -> Capture:
    source = Path(source)
    width, height = shape
    try:
        frames = read_capimg_csv(source, shape)
    except CapImgCSVError as error:
        if error.kind == "size":
            message = (
                f"第 {error.line} 行包含 {error.value_count} 个读数。"
                f"当前 {width} × {height} 的尺寸需要 {width * height} 个。"
                "请核对设备的宽和高，再点击「重新读取」。"
            )
        elif error.kind == "record":
            message = f"第 {error.line} 行格式有误。请在 CapImg 重新导出 CSV 后再试。"
        else:
            messages = {
                "header": "未找到唯一的 Matrix 列。请选择 CapImg 直接导出的 CSV。",
                "empty": "文件中没有采集帧。请在 CapImg 完成一次滑动后重新导出。",
                "encoding": "文件编码无法读取。请选择 CapImg 导出的 UTF-8 CSV。",
            }
            message = messages[error.kind]
        raise CaptureImportError(message) from error
    except OSError as error:
        raise CaptureImportError("无法打开采集文件。请检查文件位置和读取权限。") from error
    return Capture(source, frames, inspect_frames(frames))
