"""Exercise both APIs with synthetic images and tiny CPU models."""

from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import pipeline

_STACK = ("torch", "torchvision", "cv2", "matplotlib", "sklearn", "scipy")


@unittest.skipUnless(all(find_spec(name) for name in _STACK), "requires inference dependencies")
class PipelineResultTests(unittest.TestCase):
    def setUp(self):
        import torch

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.paths = pipeline.PipelinePaths(model_dir=root, negative_root=root / "negatives")
        for path in (self.paths.detector, self.paths.alignment, self.paths.backbone, self.paths.tracker_head):
            path.write_bytes(b"stand-in")
        torch.save(torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1)), self.paths.feature_model)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(root)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cpu = patch("torch.cuda.is_available", return_value=False)
        cpu.start()
        self.addCleanup(cpu.stop)

        def identity(frames, *, paths):
            self.assertEqual(paths, self.paths)
            return frames

        sr = patch("Utils.SuperResolution.super_resolution", side_effect=identity)
        sr.start()
        self.addCleanup(sr.stop)

    def test_order_and_inclusive_boundary_across_batches(self):
        import torch

        class Scores(torch.nn.Module):
            def forward(self, x):
                return x - 1

        values = [0, 2, 1] * 22
        frames = [torch.full((1, 1, 1), float(value)) for value in values]
        with patch("Utils.FeatureExtraction.transform_val", return_value=torch.as_tensor):
            result = pipeline.authentication_result(frames, Scores(), 0, paths=self.paths)
            legacy = pipeline.authentication(frames, Scores(), 0, paths=self.paths)
        self.assertEqual(result.scores, (-1., 1., 0.) * 22)
        self.assertEqual(result.threshold, 0.)
        self.assertEqual(result.decisions, (False, True, True) * 22)
        self.assertEqual(result.accepted_count, 44)
        self.assertAlmostEqual(result.acceptance_rate, 2 / 3)
        for timings in (result.timings, legacy):
            self.assertIsInstance(timings, tuple)
            self.assertEqual(len(timings), 2)
            self.assertTrue(all(t >= 0 for t in timings))

    def test_registration_and_authentication_with_real_svm(self):
        from PIL import Image
        from Utils.ParameterSelection import parameter_selection

        self.paths.negative_root.mkdir()
        Image.new("L", (8, 8), color=0).save(self.paths.negative_root / "negative.png")
        frames = [np.full((8, 8), i, np.uint8) for i in range(180, 190)]

        def small_search(features, grid, clf, n_jobs, feature_net, device, negative_root):
            self.assertEqual(negative_root, self.paths.negative_root)
            return parameter_selection(features, {"nu": [0.1]}, clf, 1, feature_net, device,
                                       negative_root=negative_root)

        with patch("Utils.ParameterSelection.parameter_selection", side_effect=small_search):
            reg = pipeline.register_result([frames[:5], frames[5:]], "svm", paths=self.paths)
        self.assertEqual(reg.occ_name, "svm")
        self.assertEqual(reg.sample_count, len(frames))
        self.assertTrue(np.isfinite(reg.threshold))
        self.assertEqual(len(reg.timings), 3)
        with patch("pipeline.register_result", return_value=reg):
            clf, threshold, timings = pipeline.register([frames], "svm", paths=self.paths)
        self.assertIs(clf, reg.classifier)
        self.assertEqual((threshold, timings), (reg.threshold, reg.timings))
        result = pipeline.authentication_result(frames, clf, threshold, paths=self.paths)
        self.assertEqual(len(result.scores), len(frames))
        self.assertEqual(result.decisions, tuple(s >= threshold for s in result.scores))

    def test_calibration_uses_enrolled_class_and_excludes_infinite_sentinel(self):
        from Utils.ParameterSelection import calculate_eer, calculate_fpr_tpr

        roc = calculate_fpr_tpr([0, 0, 1, 1], [0.8, 0.6, 0.4, 0.2])
        self.assertEqual(calculate_eer(*roc), (0., 0.6))
        tied = calculate_fpr_tpr([0, 1], [-0.5, -0.5])
        self.assertEqual(calculate_eer(*tied)[1], -0.5)

    def test_invalid_inputs_fail_before_loading_models(self):
        with self.assertRaisesRegex(ValueError, "frame"):
            pipeline.authentication_result([], None, 0)
        with self.assertRaisesRegex(ValueError, "swipes"):
            pipeline.register_result([[]], "svm")
        with self.assertRaisesRegex(ValueError, "occ_name"):
            pipeline.register_result([[1]], "unknown")
