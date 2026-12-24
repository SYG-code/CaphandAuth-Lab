import unittest
from unittest.mock import patch

import numpy as np

from Utils.SuperResolution import Yolo, YOLOv8


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.detector = YOLOv8.__new__(YOLOv8)
        self.detector.input = np.zeros((10, 10, 3), dtype=np.uint8)
        self.detector.INPUT_WIDTH = self.detector.INPUT_HEIGHT = 10
        self.detector.CONFIDENCE_THRESHOLD = 0.6
        self.detector.SCORE_THRESHOLD = 0.25
        self.detector.NMS_THRESHOLD = 0.4
        self.detector.offset_w = self.detector.offset_h = 0
        self.detector.box = [1, 1, 2, 2]

    def test_low_or_nonfinite_confidence_clears_old_detection(self):
        for score in (0.2, float('nan')):
            with self.subTest(score=score):
                self.detector.preds = np.array([[[5], [5], [2], [2], [score]]], dtype=np.float32)
                self.detector.wrap_detection()
                self.assertEqual(self.detector.box, [0, 0, 0, 0])

    def test_highest_confidence_is_passed_to_nms(self):
        self.detector.preds = np.array([[[4, 5], [4, 5], [2, 4], [2, 4], [0.7, 0.9]]], dtype=np.float32)
        with patch('Utils.SuperResolution.cv2.dnn.NMSBoxes', return_value=np.array([0])) as nms:
            self.detector.wrap_detection()
        np.testing.assert_array_equal(self.detector.box, [3, 3, 4, 4])
        self.assertAlmostEqual(nms.call_args.args[1][0], 0.9, places=6)

    def test_empty_nms_discards_detection(self):
        self.detector.preds = np.array([[[5], [5], [2], [2], [0.9]]], dtype=np.float32)
        with patch('Utils.SuperResolution.cv2.dnn.NMSBoxes', return_value=()):
            self.detector.wrap_detection()
        self.assertEqual(self.detector.box, [0, 0, 0, 0])


class LegacyDetectionTests(unittest.TestCase):
    def test_low_confidence_clears_previous_result(self):
        detector = Yolo.__new__(Yolo)
        detector.input = np.zeros((10, 10, 3), dtype=np.uint8)
        detector.INPUT_WIDTH = detector.INPUT_HEIGHT = 10
        detector.CONFIDENCE_THRESHOLD = 0.6
        detector.offset_w = detector.offset_h = 0
        detector.box = [1, 1, 2, 2]
        detector.preds = np.array([[[5, 5, 2, 2, 0.2]]], dtype=np.float32)
        detector.wrap_detection()
        self.assertEqual(detector.box, [0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
