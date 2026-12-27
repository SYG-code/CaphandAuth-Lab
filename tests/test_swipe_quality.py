import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from caphandauth.swipe_quality import export_frames, inspect_frames


FRAMES = [
    np.array([[0, 10], [20, 30]], dtype=np.uint8),
    np.zeros((2, 2), dtype=np.uint8),
    np.zeros((2, 2), dtype=np.uint8),
    np.array([[0, 20], [40, 60]], dtype=np.uint8),
]
ROOT = Path(__file__).resolve().parents[1]


class SwipeQualityTests(unittest.TestCase):
    def test_reports_constant_and_consecutive_identical_frames(self):
        report = inspect_frames(FRAMES)
        self.assertEqual((report["width"], report["height"], report["frame_count"]), (2, 2, 4))
        self.assertEqual(report["constant_frames"], [2, 3])
        self.assertEqual(report["nonconstant_frame_count"], 2)
        self.assertEqual(report["repeated_frames"], [3])
        self.assertEqual(report["frames"][0]["range"], 30)
        self.assertEqual(report["frames"][0]["zero_fraction"], 0.25)

    def test_export_preserves_original_indices_and_pixels(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "swipe"
            manifest = export_frames(FRAMES, output, drop_constant=True)
            self.assertEqual(manifest["exported_indices"], [1, 4])
            self.assertEqual(sorted(path.name for path in output.iterdir()), [
                "frame_0001.png", "frame_0004.png", "manifest.json",
            ])
            with Image.open(output / "frame_0004.png") as image:
                self.assertEqual(np.array(image).tolist(), FRAMES[3].tolist())
            self.assertEqual(json.loads((output / "manifest.json").read_text(encoding="utf-8")), manifest)
            with self.assertRaises(FileExistsError):
                export_frames(FRAMES, output)

    def test_rejects_invalid_frames_and_empty_export(self):
        with self.assertRaisesRegex(ValueError, "no frames"):
            inspect_frames([])
        with self.assertRaisesRegex(ValueError, "uint8"):
            inspect_frames([np.ones((2, 2), dtype=np.float32)])
        with self.assertRaisesRegex(ValueError, "shape"):
            inspect_frames([FRAMES[0], np.zeros((3, 2), dtype=np.uint8)])
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "nothing to export"):
                export_frames([FRAMES[1]], Path(directory) / "swipe", drop_constant=True)
            self.assertFalse((Path(directory) / "swipe").exists())

    def test_cli_reads_capimg_csv_and_exports_selected_pngs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "capture.csv"
            source.write_text(
                'Index,Matrix\n1,"[0 1 2 3]"\n2,"[4 4 4 4]"\n3,"[4 4 4 4]"\n',
                encoding="utf-8",
            )
            output = root / "converted"
            environment = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / "pycache"))
            command = [sys.executable, "-m", "caphandauth", "inspect-swipe", str(source)]
            missing_shape = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True)
            self.assertEqual(missing_shape.returncode, 2)
            self.assertIn("requires shape", missing_shape.stderr)

            inspected = subprocess.run(
                command + ["--width", "2", "--height", "2", "--export", str(output), "--drop-constant"],
                cwd=ROOT, env=environment, text=True, capture_output=True,
            )
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            report = json.loads(inspected.stdout)
            self.assertEqual(report["constant_frames"], [2, 3])
            self.assertEqual(report["repeated_frames"], [3])
            self.assertEqual(report["exported_indices"], [1])
            with Image.open(output / "frame_0001.png") as image:
                self.assertEqual(np.array(image).tolist(), [[0, 85], [170, 255]])

    def test_cli_reads_image_directory_without_model_dependencies(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Image.fromarray(FRAMES[0]).save(root / "1.png")
            Image.fromarray(FRAMES[0]).save(root / "2.png")
            environment = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / "pycache"))
            inspected = subprocess.run(
                [sys.executable, "-m", "caphandauth", "inspect-swipe", str(root)],
                cwd=ROOT, env=environment, text=True, capture_output=True,
            )
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            self.assertEqual(json.loads(inspected.stdout)["repeated_frames"], [2])


if __name__ == "__main__":
    unittest.main()
