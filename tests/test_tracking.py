import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np

from Utils.SuperResolution import Aggregate, Track, crop_tracking_frame, super_resolution
from Utils.Resources import PipelinePaths


class TrackingTests(unittest.TestCase):
    def test_crop_regions(self):
        frame = np.arange(30, dtype=np.uint8).reshape(5, 6)
        np.testing.assert_array_equal(crop_tracking_frame(frame, True, (1, 1, 3, 2)), frame[1:3, 1:4])
        np.testing.assert_array_equal(crop_tracking_frame(frame, True, (-2, 3, 5, 4)), frame[3:5, :3])
        self.assertIsNone(crop_tracking_frame(frame, True, (7, 1, 2, 2)))
        self.assertIsNone(crop_tracking_frame(frame, False, (1, 1, 2, 2)))

    def test_tracking_preserves_valid_frame_order(self):
        track = Track.__new__(Track)
        track.frames = [np.full((4, 5), n, dtype=np.uint8) for n in range(4)]
        track.tracker = Mock()
        track.tracker.update.side_effect = [(True, (1, 1, 2, 2)), (False, (0, 0, 1, 1)),
                                            (True, (8, 0, 1, 1)), (True, (-1, 0, 3, 2))]
        crops = track.tracking()
        np.testing.assert_array_equal(crops[0], track.frames[0][1:3, 1:3])
        np.testing.assert_array_equal(crops[1], track.frames[3][:2, :2])
        self.assertEqual(len(crops), 2)

    def test_all_failed(self):
        track = Track.__new__(Track)
        track.frames = [np.zeros((3, 3), dtype=np.uint8)]
        track.tracker = Mock()
        track.tracker.update.return_value = (False, (0, 0, 1, 1))
        with self.assertRaisesRegex(ValueError, 'no valid'):
            track.tracking()

    def test_empty_sequences_fail_before_loading_models(self):
        with self.assertRaisesRegex(ValueError, 'must not be empty'):
            super_resolution([])
        with self.assertRaisesRegex(ValueError, 'nonempty grayscale'):
            Aggregate([], 8)

    def test_invalid_boxes(self):
        frame = np.zeros((3, 4), dtype=np.uint8)
        for box in [None, (0, 0, 0, 2), (0, 0, -1, 2), (float('nan'), 0, 1, 1), (1, 2)]:
            with self.subTest(box=box):
                self.assertIsNone(crop_tracking_frame(frame, True, box))

    @patch('Utils.SuperResolution.Aggregate')
    @patch('Utils.SuperResolution.Track')
    @patch('Utils.SuperResolution.YOLOv8')
    def test_pipeline_forwards_configured_paths(self, detector, tracker, aggregate):
        frames = [np.zeros((3, 4), dtype=np.uint8)]
        paths = PipelinePaths(model_dir=Path('custom-models'))
        tracker.return_value.tracking.return_value = frames
        result = super_resolution(frames, paths=paths)
        detector.assert_called_once_with(model_path=str(paths.detector))
        tracker.assert_called_once_with(frames, detector.return_value, paths=paths)
        aggregate.assert_called_once_with(frames, 8, paths=paths)
        self.assertIs(result, aggregate.return_value.aligned_dataset.return_value)


if __name__ == '__main__':
    unittest.main()
