"""Offline file checks for the local preview, without importing inference libraries."""

import os
from pathlib import Path

from Utils.Resources import DEFAULT_PATHS, check_resources


def model_issues(paths=DEFAULT_PATHS) -> list[str]:
    """Keep the pipeline's full diagnostics, including paths and LFS instructions."""
    issues = []
    try:
        check_resources(paths, stage="authentication")
    except OSError as exc:
        issues.append(f"请检查以下模型的路径、读取权限和文件内容：\n{exc}")

    # WeakAlign requests torchvision's pretrained ResNet101 in addition to its checkpoint.
    # Check the standard torch.hub location without importing torch or starting a download.
    cache = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "torch"
    home = Path(os.environ.get("TORCH_HOME", cache)).expanduser()
    weights = home / "hub" / "checkpoints" / "resnet101-63fe2227.pth"
    try:
        with weights.open("rb") as stream:
            header = stream.read(64)
    except OSError as exc:
        issues.append(f"帧间对齐 · ResNet101 默认缓存无法读取：\n{weights} ({exc.strerror})")
    else:
        if not header:
            issues.append(f"帧间对齐 · ResNet101 缓存为空：\n{weights}")
        elif header.startswith(b"version https://git-lfs.github.com/spec/"):
            issues.append(f"帧间对齐 · ResNet101 缓存仍是 Git LFS 指针：\n{weights}")
    return issues
