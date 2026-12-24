import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from Utils.FrameInput import load_frames


class FrameImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.csv = self.root / "录制.CSV"

    def test_three_frames_match_hand_computed_pixels(self):
        # Independent reference pixels catch a common transpose/flip in both loaders.
        expected = [
            [[0, 51, 102], [153, 204, 255]],
            [[255, 0, 204], [51, 153, 102]],
            [[0, 0, 255], [255, 0, 255]],
        ]
        for number, index in [(10, 2), (1, 0), (2, 1)]:
            image = Image.fromarray(np.array(expected[index], dtype=np.uint8))
            image.save(self.images / f"frame{number}.png")

        with self.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Index", "Matrix", "TimeStamp"])
            writer.writerow([3, "[ -10  0 10 20 30 40 ]", 10])
            writer.writerow([2, "[5, 0, 4, 1, 3, 2]", 5])
            writer.writerow([1, "[100 100 300 300 100 300]", 0])

        for frames in (load_frames(self.images), load_frames(str(self.csv), shape=(3, 2))):
            self.assertIsInstance(frames, list)
            self.assertEqual(len(frames), 3)
            for index, frame in enumerate(frames):
                self.assertEqual(frame.shape, (2, 3))
                self.assertEqual(frame.dtype, np.uint8)
                np.testing.assert_array_equal(frame, expected[index])

    def test_csv_shape_is_required_even_with_size_column(self):
        self.csv.write_text("Matrix,Size\n[1 2],2\n")
        with self.assertRaisesRegex(ValueError, "requires shape"):
            load_frames(self.csv)

    def test_directory_rejects_csv_shape(self):
        with self.assertRaisesRegex(ValueError, "only valid for CSV"):
            load_frames(self.images, shape=(3, 2))

    def test_wrong_source_type(self):
        path = self.root / "recording.json"
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "recording.json.*directory or .csv"):
            load_frames(path)

    def test_missing_source(self):
        with self.assertRaisesRegex(FileNotFoundError, "missing"):
            load_frames(self.root / "missing")

    def test_sensor_dimensions_are_not_swapped(self):
        # Synthetic markers at the end of the first row and start of the next.
        values = ["0"] * (37 * 49)
        values[36], values[37], values[-1] = "5", "10", "15"
        self.csv.write_text("Matrix\n[" + " ".join(values) + "]\n")
        frame, = load_frames(self.csv, shape=(37, 49))
        self.assertEqual(frame.shape, (49, 37))
        self.assertEqual((frame[0, 36], frame[1, 0], frame[-1, -1]), (85, 170, 255))
        self.assertEqual(np.count_nonzero(frame), 3)
