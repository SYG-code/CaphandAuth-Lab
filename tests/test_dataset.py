import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from Utils.FrameInput import read_image_directory


class ImageDirectoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "滑动序列"
        self.root.mkdir()

    def save(self, name, value, size=(3, 2)):
        Image.new("L", size, value).save(self.root / name)

    def test_natural_order_and_filtering(self):
        for i in (10, 2, 1):
            self.save(f"frame{i}.PNG", i)
        (self.root / "notes.txt").write_text("ignored")
        (self.root / "nested.png").mkdir()
        self.save("nested.png/0.png", 0)

        frames = read_image_directory(str(self.root))
        self.assertEqual([f[0, 0] for f in frames], [1, 2, 10])
        for frame in frames:
            self.assertEqual(frame.shape, (2, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_equal_numbers_use_filename_as_tiebreaker(self):
        self.save("1.png", 1)
        self.save("01.png", 2)
        self.assertEqual([f[0, 0] for f in read_image_directory(self.root)], [2, 1])

    def test_supported_formats(self):
        for extension in ("jpg", "jpeg", "png", "bmp", "tif", "tiff"):
            self.save("frame." + extension, 128)
        self.assertEqual(len(read_image_directory(self.root)), 6)

    def test_empty_directory(self):
        with self.assertRaisesRegex(ValueError, "滑动序列.*no supported image"):
            read_image_directory(self.root)

    def test_missing_directory(self):
        with self.assertRaises(FileNotFoundError):
            read_image_directory(self.root / "missing")

    def test_corrupt_image_identifies_file(self):
        self.save("1.png", 1)
        (self.root / "2.png").write_bytes(b"not a png")
        self.save("3.png", 3)
        with self.assertRaisesRegex(ValueError, r"2\.png.*failed to decode"):
            read_image_directory(self.root)

    def test_inconsistent_dimensions(self):
        self.save("1.png", 1)
        self.save("2.png", 2, size=(2, 3))
        with self.assertRaisesRegex(ValueError, r"2\.png.*\(2, 3\).*\(3, 2\)"):
            read_image_directory(self.root)

    def test_color_input_becomes_single_channel(self):
        Image.new("RGB", (3, 2), (91, 91, 91)).save(self.root / "color.png")
        frame, = read_image_directory(self.root)
        np.testing.assert_array_equal(frame, np.full((2, 3), 91, dtype=np.uint8))
