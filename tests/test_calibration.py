import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory

import numpy as np

from caphandauth.calibration import calibrate_threshold, preview_profile_calibration, save_profile_calibration
from caphandauth.svm_profiles import ProfileChangedError, delete_profile, fit_profile, load_profile, save_profile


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

    def test_decimal_limit_keeps_the_last_permitted_row(self):
        impostors = np.arange(100)
        result = calibrate_threshold([90], impostors, max_observed_far=0.29)
        self.assertEqual(result.observed_far, 0.29)
        stricter = calibrate_threshold([90], impostors, max_observed_far=np.nextafter(0.29, 0))
        self.assertEqual(stricter.observed_far, 0.28)

    def test_rejects_invalid_validation_data(self):
        with self.assertRaisesRegex(ValueError, "genuine scores"):
            calibrate_threshold([], [0.0], max_observed_far=0)
        with self.assertRaisesRegex(ValueError, "impostor scores"):
            calibrate_threshold([0.0], [np.nan], max_observed_far=0)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            calibrate_threshold([0.0], [1.0], max_observed_far=-0.1)


class SavedCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.profile = fit_profile(
            "alice", "encoder-v1", [[0, 0], [0.1, 0], [0, 0.1], [-0.1, 0], [0, -0.1]], threshold=1.0,
        )
        self.preview = preview_profile_calibration(self.profile, [[0, 0]], [[3, 3]], max_observed_far=0)

    def test_preview_is_read_only_until_applied(self):
        with TemporaryDirectory() as directory:
            path = save_profile(directory, self.profile)
            previous = path.read_bytes()
            preview = preview_profile_calibration(self.profile, [[0, 0]], [[3, 3]], max_observed_far=0)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual((preview.current_frr, preview.result.observed_frr), (1, 0))
            save_profile_calibration(directory, preview)
            profile = load_profile(directory, "alice", extractor_id="encoder-v1")
            self.assertEqual(profile.threshold, preview.result.threshold)
            self.assertTrue(profile.verify([[0, 0]])[0])
            self.assertFalse(profile.verify([[3, 3]])[0])
            np.testing.assert_array_equal(profile.support_vectors, self.profile.support_vectors)

    def test_a_stale_preview_cannot_replace_a_retrained_or_deleted_profile(self):
        with TemporaryDirectory() as directory:
            changed = replace(self.profile, intercept=self.profile.intercept + 0.5)
            path = save_profile(directory, changed)
            previous = path.read_bytes()
            with self.assertRaises(ProfileChangedError):
                save_profile_calibration(directory, self.preview)
            self.assertEqual(path.read_bytes(), previous)

            delete_profile(directory, "alice")
            with self.assertRaises(ProfileChangedError):
                save_profile_calibration(directory, self.preview)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
