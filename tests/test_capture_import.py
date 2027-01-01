import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from caphandauth.capture_import import CaptureImportError, export_capture, load_capture, load_image_capture


class CaptureImportTests(unittest.TestCase):
    def test_default_orientation_and_flagged_frames(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "采集.csv"
            varying = " ".join(str(value) for value in range(37 * 49))
            constant = " ".join(["7"] * (37 * 49))
            path.write_text(f"Matrix\n[{varying}]\n[{constant}]\n[{constant}]\n", encoding="utf-8-sig")
            capture = load_capture(path)
            self.assertEqual(capture.frames[0].shape, (49, 37))
            self.assertEqual(capture.report["constant_frames"], [2, 3])
            self.assertEqual(capture.report["repeated_frames"], [3])

    def test_size_error_reports_the_row_and_accepts_a_corrected_shape(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "swipe.csv"
            path.write_text('Matrix\n"[1, 2, 3, 4, 5, 6]"\n', encoding="utf-8")
            with self.assertRaisesRegex(CaptureImportError, r"第 2 行包含 6 个读数.*重新读取"):
                load_capture(path)
            capture = load_capture(path, (3, 2))
            self.assertEqual(capture.frames[0].tolist(), [[0, 51, 102], [153, 204, 255]])

    def test_wrong_file_type_has_an_actionable_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            path.write_text("0.1,0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(CaptureImportError, "Matrix.*CapImg"):
                load_capture(path)

    def test_image_sequence_export_keeps_order_and_preserves_existing_export(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "swipe"
            source.mkdir()
            for filename, pixels in (("10.png", [5, 7]), ("2.png", [3, 3]), ("1.png", [2, 1])):
                frame = Image.new("L", (2, 1))
                frame.putdata(pixels)
                frame.save(source / filename)
            capture = load_image_capture(source)
            self.assertEqual(capture.report["constant_frames"], [2])
            first, count = export_capture(capture, root, drop_constant=True)
            self.assertEqual(count, 2)
            manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["exported_indices"], [1, 3])
            self.assertFalse((first / "frame_0002.png").exists())
            with Image.open(first / "frame_0003.png") as frame:
                self.assertEqual(list(frame.getdata()), [5, 7])

            second, count = export_capture(capture, root)
            self.assertNotEqual(first, second)
            self.assertEqual(count, 3)
            self.assertTrue((second / "frame_0002.png").exists())
            self.assertFalse((first / "frame_0002.png").exists())
