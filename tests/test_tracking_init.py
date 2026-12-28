import unittest
from unittest.mock import Mock, patch

import numpy as np

from Utils.SuperResolution import Track


class TrackingInitializationTests(unittest.TestCase):
    def setUp(self):
        self.frames = [np.zeros((5, 6), dtype=np.uint8)]
        self.detector = Mock()

    @patch('Utils.SuperResolution.cv2.TrackerNano_create')
    def test_invalid_detection_fails_before_tracker_creation(self, create):
        for box in ([0, 0, 0, 0], [200, 0, 32, 32], None, [float('nan'), 0, 1, 1]):
            with self.subTest(box=box):
                self.detector.detect_box.return_value = box
                with self.assertRaisesRegex(ValueError, 'initial bounding box'):
                    Track(self.frames, self.detector)
        create.assert_not_called()

    @patch('Utils.SuperResolution.cv2.TrackerNano_create')
    def test_initial_box_is_clipped_to_frame(self, create):
        self.detector.detect_box.return_value = [-32, 16, 80, 64]
        create.return_value.init.return_value = None
        Track(self.frames, self.detector)
        self.assertEqual(create.return_value.init.call_args.args[1], (0, 1, 3, 4))

    @patch('Utils.SuperResolution.cv2.TrackerNano_create')
    def test_explicit_initialization_failure(self, create):
        self.detector.detect_box.return_value = [0, 0, 32, 32]
        create.return_value.init.return_value = False
        with self.assertRaisesRegex(ValueError, 'initialization failed'):
            Track(self.frames, self.detector)


if __name__ == '__main__':
    unittest.main()
