import os
import PIL.Image as Image
import numpy as np
from torch.utils.data import Dataset
from typing import Callable, Dict, List, Optional, Tuple, Union
from torchvision.datasets import ImageFolder

from Utils.FrameInput import load_frames, read_image_directory

__all__ = ["ImageDataset", "MultiFolder", "default_loader", "load_frames", "read_image_directory"]


class ImageDataset(Dataset):
    def __init__(
        self, 
        frames: List[np.ndarray], 
        transform: Optional[Callable]
    ) -> None:
        super().__init__()
        self.frames = frames
        self.transform = transform

    def __getitem__(self, index) -> np.ndarray:
        img = self.frames[index]
        img = self.transform(img)
        return img

    def __len__(self) -> int:
        return len(self.frames)


def default_loader(path: str) -> Image.Image:
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("L")


class MultiFolder(ImageFolder):
    def __init__(
            self,
            roots: Dict[str, Union[str, List[str]]],
            **kwargs
    ):
        super().__init__(roots,
                         loader=default_loader,
                         **kwargs)

    def make_dataset(
            self,
            directory: Dict[str, Union[str, List[str]]],
            class_to_idx: Dict[str, int],
            extensions: Optional[Tuple[str, ...]] = None,
            is_valid_file: Optional[Callable[[str], bool]] = None,
            allow_empty: bool = False,
    ) -> List[Tuple[str, int]]:
        samples = []
        for label, paths in directory.items():
            start = len(samples)
            paths = paths if isinstance(paths, list) else [paths]
            for path in paths:
                for root, dirs, files in os.walk(path):
                    for filename in files:
                        file_path = os.path.join(root, filename)
                        if extensions and not filename.lower().endswith(extensions):
                            continue
                        if is_valid_file and not is_valid_file(file_path):
                            continue
                        samples.append((file_path, class_to_idx[label]))
            if not allow_empty and len(samples) == start:
                raise FileNotFoundError(f"No supported images for {label} in {paths}")
        return samples
    
    def find_classes(self, directory: Dict[str, Union[str, List[str]]]) -> Tuple[List[str], Dict[str, int]]:
        classes = []
        class_to_idx = {}
        for label in directory:
            if label in classes:
                raise KeyError(f"Labels should be unique. {label} is duplicated.")
            classes.append(label)
            class_to_idx[label] = len(class_to_idx)
        return classes, class_to_idx
