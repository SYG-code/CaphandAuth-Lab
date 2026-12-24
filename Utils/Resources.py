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
