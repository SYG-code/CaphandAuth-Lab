import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from Utils.Resources import DEFAULT_PATHS, PipelinePaths, check_resources


class ResourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.paths = PipelinePaths(
            model_dir="models", feature_model="custom.pth", negative_root="negative",
            train_root="train", test_root="test",
        )
        self.paths.model_dir.mkdir()
        os.chdir(self.paths.model_dir)

    def test_paths_survive_change_of_directory(self):
        self.assertEqual(DEFAULT_PATHS.model_dir, Path(__file__).resolve().parents[1] / "Models")
        self.assertEqual(self.paths.feature_model, self.root / "custom.pth")
        for path in (self.paths.detector, self.paths.backbone, self.paths.tracker_head,
                     self.paths.alignment, self.paths.feature_model):
            path.write_bytes(b"model")
        check_resources(self.paths, stage="authentication")
        with self.assertRaisesRegex(FileNotFoundError, "negative_root"):
            check_resources(self.paths, stage="registration")
        (self.root / "negative").mkdir()
        check_resources(self.paths, stage="registration")
        (self.root / "train").mkdir()
        (self.root / "test").mkdir()
        check_resources(self.paths)

    def test_one_report_for_missing_invalid_and_unfetched_resources(self):
        self.paths.detector.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        self.paths.alignment.touch()
        self.paths.test_root.touch()
        with self.assertRaises(FileNotFoundError) as raised:
            check_resources(self.paths)
        report = str(raised.exception)
        for name in ("detector", "backbone", "tracker_head", "alignment", "feature_model",
                     "negative_root", "train_root", "test_root"):
            self.assertIn(str(getattr(self.paths, name)), report)
        self.assertIn("git lfs pull", report)
        self.assertIn("empty model", report)

    def test_cli_preflight_without_site_packages_from_another_directory(self):
        script = Path(__file__).resolve().parents[1] / "pipeline.py"
        args = [
            sys.executable, "-S", str(script), "--check-only", "--users", "3", "4",
            "--model-dir", str(self.paths.model_dir), "--feature-model", str(self.paths.feature_model),
            "--negative-root", str(self.paths.negative_root), "--train-root", str(self.paths.train_root),
            "--test-root", str(self.paths.test_root),
        ]
        self.paths.train_root.mkdir()
        self.paths.test_root.mkdir()
        failure = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(failure.returncode, 2)
        for name in ("custom.pth", "negative_root", "registration swipe", "control"):
            self.assertIn(name, failure.stderr)
        self.assertEqual(failure.stderr.count("no authentication sequence"), 2)

        for model in (self.paths.detector, self.paths.backbone, self.paths.tracker_head,
                      self.paths.alignment, self.paths.feature_model):
            model.write_bytes(b"stand-in")
        self.paths.negative_root.mkdir()
        for user in ("3", "4"):
            (self.paths.train_root / user / "d_q_c_di").mkdir(parents=True)
            (self.paths.test_root / user / "control" / "trial").mkdir(parents=True)
        success = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertIn("2 user", success.stdout)
        self.assertFalse(Path("test.log").exists())
