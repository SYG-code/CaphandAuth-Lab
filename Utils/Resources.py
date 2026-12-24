"""Filesystem configuration shared by the experiment and the frame APIs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[1]
_DATA = _ROOT / "dataset"


@dataclass(frozen=True)
class PipelinePaths:
    """Resolve explicit paths once, before the caller changes directory."""

    model_dir: Path = _ROOT / "Models"
    feature_model: Optional[Path] = None
    negative_root: Path = _DATA / "public" / "agg"
    train_root: Path = _DATA / "Authentication" / "train" / "raw"
    test_root: Path = _DATA / "Authentication" / "test" / "raw"

    def __post_init__(self):
        if self.feature_model is None:
            object.__setattr__(self, "feature_model", Path(self.model_dir) / "feature_swin.pth")
        for name in ("model_dir", "feature_model", "negative_root", "train_root", "test_root"):
            object.__setattr__(self, name, Path(getattr(self, name)).expanduser().resolve())

    @property
    def detector(self):
        return self.model_dir / "yolov8.onnx"

    @property
    def backbone(self):
        return self.model_dir / "nanotrack_backbone_sim.onnx"

    @property
    def tracker_head(self):
        return self.model_dir / "nanotrack_head_sim.onnx"

    @property
    def alignment(self):
        return self.model_dir / "weakalign_resnet101_affine_tps.pth.tar"


DEFAULT_PATHS = PipelinePaths()


def check_resources(paths=DEFAULT_PATHS, *, stage="experiment"):
    """Report all missing inputs for the requested stage before inference."""
    if stage not in ("authentication", "registration", "experiment"):
        raise ValueError(f"Unknown pipeline stage: {stage}")
    problems = []
    for name in ("detector", "backbone", "tracker_head", "alignment", "feature_model"):
        path = getattr(paths, name)
        try:
            with path.open("rb") as stream:
                header = stream.read(64)
        except OSError as exc:
            problems.append(f"{name}: {path} ({exc.strerror})")
            continue
        if not header:
            problems.append(f"{name}: {path} (empty model)")
        elif header.startswith(b"version https://git-lfs.github.com/spec/"):
            problems.append(f"{name}: {path} (Git LFS pointer, run git lfs pull)")

    directories = []
    if stage != "authentication":
        directories.append("negative_root")
    if stage == "experiment":
        directories.extend(("train_root", "test_root"))
    for name in directories:
        path = getattr(paths, name)
        if not path.is_dir():
            problems.append(f"{name}: {path} (expected directory)")
    if problems:
        raise FileNotFoundError("Unavailable pipeline resources:\n  " + "\n  ".join(problems))
