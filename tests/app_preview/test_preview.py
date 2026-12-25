import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.preview import FramePreview, synthetic_frames


class SyntheticFrameTests(unittest.TestCase):
    def test_example_is_a_reproducible_moving_grayscale_sequence(self):
        frames = synthetic_frames()
        self.assertGreater(len(frames), 1)
        for frame in frames:
            self.assertEqual(frame.shape, (49, 37))
            self.assertEqual(frame.dtype, np.uint8)
        self.assertFalse(np.array_equal(frames[0], frames[-1]))
        np.testing.assert_array_equal(frames, synthetic_frames())


class FramePreviewTests(unittest.TestCase):
    def setUp(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        self.viewer = FramePreview(root)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "图像序列"
        self.directory.mkdir()

    def choose(self, path):
        with patch("app.preview.filedialog.askdirectory", return_value=str(path)):
            self.viewer.choose_directory()

    def test_natural_order_navigation_and_return_to_example(self):
        for number in (10, 1, 2):
            Image.new("L", (3, 2), number).save(self.directory / f"{number}.png")
        self.choose(self.directory)
        self.assertEqual(self.viewer.source["text"], str(self.directory))
        self.assertIn("1 / 3", self.viewer.info["text"])
        self.assertIn("3 × 2", self.viewer.info["text"])
        self.assertTrue(self.viewer.previous.instate(["disabled"]))
        for value in (1, 2, 10):
            self.assertEqual(self.viewer.image.getpixel((0, 0)), value)
            self.viewer.next.invoke()
        self.assertTrue(self.viewer.next.instate(["disabled"]))
        self.viewer.previous.invoke()
        self.assertEqual(self.viewer.image.getpixel((0, 0)), 2)
        self.viewer.show_example()
        self.assertIn("合成示例", self.viewer.source["text"])
        self.assertEqual(self.viewer.index, 0)
        self.assertEqual(self.viewer.image.size, (37, 49))

    def test_single_frame_and_cancel(self):
        Image.new("L", (5, 4)).save(self.directory / "1.png")
        self.choose(self.directory)
        self.choose("")
        self.assertEqual(self.viewer.source["text"], str(self.directory))
        self.assertTrue(self.viewer.previous.instate(["disabled"]))
        self.assertTrue(self.viewer.next.instate(["disabled"]))

    def test_input_errors_identify_path_and_keep_previous_preview(self):
        self.viewer.next.invoke()
        previous = self.viewer.image
        with patch("app.preview.messagebox.showerror") as error:
            self.choose(self.directory)
            self.assertIn(str(self.directory), error.call_args.args[1])
            Image.new("L", (5, 4)).save(self.directory / "1.png")
            bad = self.directory / "2.png"
            bad.write_bytes(b"bad image")
            self.choose(self.directory)
            self.assertIn(str(bad), error.call_args.args[1])
            Image.new("L", (2, 3)).save(bad)
            self.choose(self.directory)
            self.assertIn(str(bad), error.call_args.args[1])
            self.assertIn("expected frame shape", error.call_args.args[1])
            self.assertEqual(error.call_count, 3)
        self.assertIs(self.viewer.image, previous)
        self.assertIn("合成示例", self.viewer.source["text"])
