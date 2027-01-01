"""Load and inspect an unprocessed CapImg capture."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Utils.CapImgCSV import CapImgCSVError, read_capimg_csv
from Utils.FrameInput import read_image_directory
from .swipe_quality import export_frames, inspect_frames


DEFAULT_CAPTURE_SHAPE = (37, 49)


class CaptureError(ValueError):
    """A capture operation failed with an actionable message."""


class CaptureImportError(CaptureError):
    """A file or directory could not be loaded as a capture."""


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


def load_image_capture(source: Path) -> Capture:
    source = Path(source)
    try:
        frames = read_image_directory(source)
    except (OSError, ValueError) as error:
        raise CaptureImportError(
            f"无法读取图像序列。请选择包含同尺寸、可打开图像的文件夹。\n{error}"
        ) from error
    return Capture(source, frames, inspect_frames(frames))


def export_capture(capture: Capture, parent: Path, *, drop_constant: bool = False) -> tuple[Path, int]:
    """Choose a fresh export folder and keep the source frame numbers."""
    if drop_constant and capture.report["nonconstant_frame_count"] == 0:
        raise CaptureError("全部帧的灰度都相同。取消「跳过恒定帧」后可导出全部原始帧。")
    parent = Path(parent)
    stem = f"{capture.source.stem}-frames"
    destination = parent / stem
    number = 2
    while destination.exists() or destination.is_symlink():
        destination = parent / f"{stem}-{number}"
        number += 1
    try:
        manifest = export_frames(capture.frames, destination, drop_constant=drop_constant)
    except OSError as error:
        raise CaptureError("无法保存图片。请检查目标文件夹的写入权限，或换一个位置。") from error
    return destination, len(manifest["exported_indices"])
