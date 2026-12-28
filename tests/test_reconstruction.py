import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from Utils.Resources import PipelinePaths
from Utils.SuperResolution import Aggregate, Track, super_resolution


class FrameValidationTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((3, 4), dtype=np.uint8)

    @patch('Utils.SuperResolution.YOLOv8')
    def test_bad_input_identifies_frame_before_detection(self, detector):
        for invalid in (None, 'bad', self.frame[:0], self.frame[:, :, None],
                        self.frame.astype(np.float64), self.frame.T):
            with self.subTest(invalid=repr(invalid)):
                with self.assertRaisesRegex(ValueError, 'Frame 1'):
                    super_resolution([self.frame, invalid])
        detector.assert_not_called()

    @patch('Utils.SuperResolution.cv2.TrackerNano_create')
    def test_direct_tracking_rejects_inconsistent_sizes(self, create):
        with self.assertRaisesRegex(ValueError, 'Frame 1.*shape'):
            Track([self.frame, self.frame.T], Mock())
        create.assert_not_called()

    def test_bad_crop_identifies_frame_before_alignment(self):
        for invalid in (None, 42, self.frame[:, :0], self.frame.astype(bool)):
            with self.subTest(invalid=repr(invalid)):
                with self.assertRaisesRegex(ValueError, 'Frame 1'):
                    Aggregate([self.frame, invalid], 1)

    def test_empty_iterator_fails_before_detection(self):
        with self.assertRaisesRegex(ValueError, 'must not be empty'):
            super_resolution(iter(()))


class AggregationParameterTests(unittest.TestCase):
    def setUp(self):
        self.frames = [np.zeros((2, 3), dtype=np.uint8), np.ones((3, 2), dtype=np.uint8)]

    def test_invalid_sizes_fail_before_alignment(self):
        aggregate = Aggregate(self.frames, 1)
        for value in (True, 0, -1, 1.5, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'Magnification'):
                    Aggregate(self.frames, value)
                with self.assertRaisesRegex(ValueError, 'Alignment window'):
                    aggregate.aligned_dataset(value)

    def test_seed_must_index_a_frame(self):
        for seed in (True, 0.5, 2, -3):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, 'Seed'):
                    Aggregate(self.frames, 1, seed=seed)
        for seed in (None, -1, np.int64(1)):
            with self.subTest(seed=seed):
                aggregate = Aggregate(self.frames, 2, seed=seed)
                self.assertEqual(aggregate.seed_frame.shape, (6, 4))


class AggregationPixelTests(unittest.TestCase):
    def setUp(self):
        # The rectangular crop is centered in a 4x5 canvas, with odd padding.
        small = np.array([[20, 40], [60, 80]], dtype=np.uint8)
        large = np.full((4, 5), 100, dtype=np.uint8)
        self.aggregate = Aggregate([small, large], 1, seed=0)
        self.aggregate.align_model = Mock()
        self.aggregate.align_model.transform.side_effect = self.identity

    def identity(self, sources, target, flexible=True):
        self.assertEqual(tuple(target.shape), (3, 4, 5))
        batch = torch.stack(sources)
        self.assertEqual(batch.dtype, torch.float32)
        self.assertTrue(torch.equal(batch[:, 0], batch[:, 2]))
        return batch.permute(0, 2, 3, 1).numpy()

    def test_full_alignment_returns_the_selected_seed_region(self):
        result = self.aggregate.img_align(flexible=False)
        np.testing.assert_allclose(result, [[60, 70], [80, 90]])
        self.assertEqual(result.dtype, np.float32)
        sources, target, flexible = self.aggregate.align_model.transform.call_args.args
        self.assertIs(target, sources[0])
        self.assertFalse(flexible)

    def test_partial_window_uses_only_remaining_frames(self):
        results = self.aggregate.aligned_dataset(4)
        self.assertEqual(len(results), 2)
        expected = np.full((4, 5), 50, dtype=np.uint8)
        expected[1:3, 1:3] = [[60, 70], [80, 90]]
        np.testing.assert_array_equal(results[0], expected)
        np.testing.assert_array_equal(results[1], np.full((4, 5), 100))
        self.assertEqual(results[0].dtype, np.uint8)

    def test_wrong_batch_size_and_nonfinite_pixels_do_not_become_images(self):
        transform = self.aggregate.align_model.transform
        transform.side_effect = None
        transform.return_value = np.zeros((1, 4, 5, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'aligned shape'):
            self.aggregate.img_align()
        transform.return_value = np.full((2, 4, 5, 3), np.nan, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.aggregate.aligned_dataset(2)


class ReconstructionTests(unittest.TestCase):
    @patch('Utils.SuperResolution.cv2.TrackerNano_Params', create=True)
    @patch('Utils.SuperResolution.cv2.TrackerNano_create', create=True)
    @patch('Utils.SuperResolution.YOLOv8')
    def test_only_valid_crops_reach_the_alignment_windows(self, detector, create, params):
        frames = [np.full((4, 5), value, dtype=np.uint8) for value in (20, 50, 70, 100)]
        detector.return_value.detect_box.return_value = (0, 0, 32, 32)
        create.return_value.update.side_effect = [
            (True, (1, 1, 2, 2)),
            (False, (0, 0, 2, 2)),
            (True, (5, 0, 1, 1)),
            (True, (-1, 3, 2, 2)),
        ]
        paths = PipelinePaths(model_dir='custom-models')
        module = Mock()
        module.WeakAlign.return_value.transform.side_effect = (
            lambda sources, target, flexible: torch.stack(sources).permute(0, 2, 3, 1).numpy()
        )
        with patch.dict('sys.modules', {'Utils.WeakAlign.WeakAlign': module}):
            results = super_resolution(frames, paths=paths)

        detector.assert_called_once_with(model_path=str(paths.detector))
        self.assertEqual(params.return_value.backbone, str(paths.backbone))
        self.assertEqual(params.return_value.neckhead, str(paths.tracker_head))
        module.WeakAlign.assert_called_once_with(model_path=paths.alignment)
        self.assertEqual(len(results), 2)
        # At 8x scale, the final 1x1 crop occupies the middle 8x8 pixels.
        first = np.full((16, 16), 10, dtype=np.uint8)
        first[4:12, 4:12] = 60
        last = np.zeros((16, 16), dtype=np.uint8)
        last[4:12, 4:12] = 100
        np.testing.assert_array_equal(results[0], first)
        np.testing.assert_array_equal(results[1], last)
