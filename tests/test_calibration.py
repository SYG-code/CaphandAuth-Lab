import unittest

import numpy as np

from caphandauth.calibration import calibrate_threshold


class CalibrationTests(unittest.TestCase):
    def test_tied_impostor_scores_are_excluded_together(self):
        result = calibrate_threshold([0.8, 0.7, 0.1], [-0.3, 0.2, 0.4, 0.4], max_observed_far=0.25)
        self.assertGreater(result.threshold, 0.4)
        self.assertEqual(result.observed_far, 0.0)
        self.assertEqual(result.observed_frr, 1 / 3)
        self.assertEqual((result.genuine_count, result.impostor_count), (3, 4))

    def test_uses_lowest_threshold_meeting_observed_far_limit(self):
        result = calibrate_threshold([0.8, 0.7, 0.1], [-0.3, 0.2, 0.4, 0.4], max_observed_far=0.5)
        self.assertGreater(result.threshold, 0.2)
        self.assertLess(result.threshold, 0.4)
        self.assertEqual(result.observed_far, 0.5)
        self.assertEqual(result.observed_frr, 1 / 3)

    def test_boundary_rates_are_supported(self):
        none = calibrate_threshold([0.5], [-1.0, 0.0], max_observed_far=0)
        self.assertEqual(none.observed_far, 0)
        all_allowed = calibrate_threshold([0.5], [-1.0, 0.0], max_observed_far=1)
        self.assertEqual(all_allowed.observed_far, 1)
        self.assertEqual(all_allowed.observed_frr, 0)

    def test_rejects_invalid_validation_data(self):
        with self.assertRaisesRegex(ValueError, "genuine scores"):
            calibrate_threshold([], [0.0], max_observed_far=0)
        with self.assertRaisesRegex(ValueError, "impostor scores"):
            calibrate_threshold([0.0], [np.nan], max_observed_far=0)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            calibrate_threshold([0.0], [1.0], max_observed_far=-0.1)


if __name__ == "__main__":
    unittest.main()
