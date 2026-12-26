import unittest
from unittest.mock import Mock, patch

import numpy as np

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
