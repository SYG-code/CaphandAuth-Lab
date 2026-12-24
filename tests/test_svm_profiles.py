import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.svm import OneClassSVM

from caphandauth.svm_profiles import (
    SVMProfile,
    delete_profile,
    fit_profile,
    list_profiles,
    load_profile,
    profile_from_estimator,
    save_profile,
)


TRAINING = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [-0.1, 0.0], [0.0, -0.1]])
PROBES = np.array([[0.0, 0.0], [0.03, 0.02], [2.0, 2.0]])


class SVMProfileTests(unittest.TestCase):
    def test_exported_scores_match_sklearn_for_supported_kernels(self):
        for kernel in ("linear", "poly", "rbf"):
            with self.subTest(kernel=kernel):
                estimator = OneClassSVM(kernel=kernel, nu=0.1, degree=2, gamma="scale").fit(TRAINING)
                profile = profile_from_estimator("alice", "encoder-v1", estimator)
                assert_allclose(profile.scores(PROBES), estimator.decision_function(PROBES).ravel(), atol=1e-10)
                wrapper = type("ProjectClassifier", (), {"clf": estimator})()
                assert_allclose(profile_from_estimator("alice", "encoder-v1", wrapper).scores(PROBES), profile.scores(PROBES))

    def test_fit_save_reload_verify_and_revoke(self):
        profile = fit_profile("alice", "encoder-v1", TRAINING)
        self.assertTrue(profile.verify(PROBES)[1])
        self.assertFalse(profile.verify(PROBES)[-1])
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(list_profiles(directory), [])
            path = save_profile(directory, profile)
            self.assertTrue(path.is_file())
            self.assertEqual(list_profiles(directory), ["alice"])
            loaded = load_profile(directory, "alice", extractor_id="encoder-v1")
            assert_allclose(loaded.scores(PROBES), profile.scores(PROBES), atol=1e-12)
            assert_array_equal(loaded.verify(PROBES), profile.verify(PROBES))
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                save_profile(directory, profile)
            with self.assertRaisesRegex(ValueError, "extractor ID mismatch"):
                load_profile(directory, "alice", extractor_id="different-encoder")
            delete_profile(directory, "alice")
            self.assertEqual(list_profiles(directory), [])

    def test_invalid_inputs_and_archive_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "user_id"):
            fit_profile("../escape", "encoder-v1", TRAINING)
        with self.assertRaisesRegex(ValueError, "NaN"):
            fit_profile("alice", "encoder-v1", [[0.0, 0.0], [np.nan, 0.0]])
        profile = fit_profile("alice", "encoder-v1", TRAINING)
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            profile.verify([[0.0, 0.0, 0.0]])
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "alice.npz").write_bytes(b"not an archive")
            with self.assertRaisesRegex(ValueError, "invalid profile archive"):
                load_profile(directory, "alice", extractor_id="encoder-v1")

    def test_custom_threshold_is_applied_inclusively(self):
        initial = fit_profile("alice", "encoder-v1", TRAINING)
        boundary = float(initial.scores(PROBES[:1])[0])
        profile = fit_profile("alice", "encoder-v1", TRAINING, threshold=boundary)
        self.assertTrue(profile.verify(PROBES[:1])[0])
        stricter = fit_profile("alice", "encoder-v1", TRAINING, threshold=boundary + 1)
        self.assertFalse(stricter.verify(PROBES[:1])[0])

    def test_object_arrays_are_normalized_to_numeric_before_save(self):
        profile = SVMProfile(
            user_id="alice",
            extractor_id="encoder-v1",
            kernel="linear",
            gamma=1.0,
            degree=3,
            coef0=0.0,
            threshold=0.0,
            intercept=0.0,
            support_vectors=np.array([[1, 2]], dtype=object),
            dual_coef=np.array([1], dtype=object),
        )
        self.assertEqual(profile.support_vectors.dtype, np.float64)
        with tempfile.TemporaryDirectory() as directory:
            save_profile(directory, profile)
            load_profile(directory, "alice", extractor_id="encoder-v1")


if __name__ == "__main__":
    unittest.main()
