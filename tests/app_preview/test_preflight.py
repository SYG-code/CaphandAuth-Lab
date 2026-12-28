import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Utils.Resources import PipelinePaths
from app.preflight import model_issues


class ModelPreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.paths = PipelinePaths(model_dir=root)
        self.cache = root / "hub" / "checkpoints" / "resnet101-63fe2227.pth"
        env = patch.dict(os.environ, TORCH_HOME=str(root))
        env.start()
        self.addCleanup(env.stop)
        self.models = (self.paths.detector, self.paths.backbone, self.paths.tracker_head,
                       self.paths.alignment, self.paths.feature_model)

    def test_reports_missing_empty_and_lfs_files_together(self):
        self.paths.detector.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        self.paths.backbone.touch()
        report = "\n".join(model_issues(self.paths))
        for path in (*self.models, self.cache):
            self.assertIn(str(path), report)
        self.assertIn("git lfs pull", report)
        self.assertIn("empty model", report)
        self.assertNotIn("negative_root", report)
        self.assertFalse(self.cache.exists())

    def test_cache_is_checked_separately_without_loading_models(self):
        for path in self.models:
            path.write_bytes(b"stand-in")
        self.cache.parent.mkdir(parents=True)
        self.cache.touch()
        self.assertIn("缓存为空", model_issues(self.paths)[0])
        self.cache.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        self.assertIn("Git LFS", model_issues(self.paths)[0])
        self.cache.write_bytes(b"stand-in")
        self.assertEqual(model_issues(self.paths), [])
