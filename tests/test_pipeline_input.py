"""Exercise the real pipeline imports when the optional inference stack is present."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image


_PIPELINE_MODULES = ("cv2", "torch", "torchvision", "sklearn", "scipy", "matplotlib")


@unittest.skipUnless(
    all(find_spec(name) for name in _PIPELINE_MODULES), "requires pipeline dependencies"
)
class PipelineInputTests(unittest.TestCase):
    def test_legacy_directory_and_explicit_csv_shape(self):
        from pipeline import batch_read
        from Utils.Dataset import ImageDataset, load_frames

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = np.array([[0, 255, 85], [85, 170, 0]], dtype=np.uint8)
            Image.fromarray(expected).save(root / "frame.png")
            csv = root / "recording.csv"
            csv.write_text('Matrix\n"[0, 3, 1, 1, 2, 0]"\n')

            for frames in (
                batch_read(str(root)),
                batch_read(csv, shape=(3, 2)),
                load_frames(csv, shape=(3, 2)),
            ):
                np.testing.assert_array_equal(frames, [expected])
                dataset = ImageDataset(frames, transform=lambda frame: frame)
                np.testing.assert_array_equal(dataset[0], expected)
