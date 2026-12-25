import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from caphandauth.swipe_verification import decide_swipe
from caphandauth.svm_profiles import fit_profile, save_profile


ROOT = Path(__file__).resolve().parents[1]
TRAINING = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [-0.1, 0.0], [0.0, -0.1]])


class SwipeDecisionTests(unittest.TestCase):
    def test_threshold_equality_and_required_fraction(self):
        accepted = decide_swipe([0.5, 0.5, 0.2], threshold=0.5,
                                minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertTrue(accepted.accepted)
        self.assertEqual((accepted.frame_count, accepted.passed_frames), (3, 2))
        rejected = decide_swipe([0.5, 0.5, 0.2], threshold=0.5,
                                minimum_frames=3, minimum_pass_fraction=0.75)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "below_required_fraction")

    def test_short_capture_is_rejected(self):
        result = decide_swipe([0.9, 0.8], threshold=0,
                              minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "insufficient_frames")

    def test_extra_failing_frames_cannot_satisfy_a_fixed_pass_fraction(self):
        result = decide_swipe([0.9, 0.8] + [-0.1] * 18, threshold=0,
                              minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertFalse(result.accepted)
        self.assertEqual(result.passed_frames, 2)

    def test_invalid_policy_and_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            decide_swipe([0.5], threshold=0, minimum_frames=0, minimum_pass_fraction=0.5)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            decide_swipe([0.5], threshold=0, minimum_frames=True, minimum_pass_fraction=0.5)
        with self.assertRaisesRegex(ValueError, "minimum_pass_fraction"):
            decide_swipe([0.5], threshold=0, minimum_frames=1, minimum_pass_fraction=0)
        with self.assertRaisesRegex(ValueError, "scores must"):
            decide_swipe([np.nan], threshold=0, minimum_frames=1, minimum_pass_fraction=0.5)
        with self.assertRaisesRegex(ValueError, "scores must"):
            decide_swipe([], threshold=0, minimum_frames=1, minimum_pass_fraction=0.5)


class SwipeCLITests(unittest.TestCase):
    def test_whole_swipe_accept_reject_and_error_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            features = root / "swipe.csv"
            save_profile(profiles, fit_profile("alice", "encoder-v1", TRAINING))
            np.savetxt(features, [[0.03, 0.02], [2.0, 2.0], [0.03, 0.02]], delimiter=",")

            def run(minimum_frames, fraction, extractor="encoder-v1"):
                environment = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / "pycache"))
                return subprocess.run(
                    [sys.executable, "-m", "caphandauth", "verify-swipe",
                     "--user", "alice", "--extractor-id", extractor,
                     "--features", str(features), "--profiles", str(profiles),
                     "--min-frames", str(minimum_frames), "--min-pass-fraction", str(fraction)],
                    cwd=ROOT, env=environment, text=True, capture_output=True, check=False,
                )

            accepted = run(3, 0.5)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertEqual(json.loads(accepted.stdout)["passed_frames"], 2)
            self.assertTrue(json.loads(accepted.stdout)["accepted"])

            rejected = run(3, 0.75)
            self.assertEqual(rejected.returncode, 1, rejected.stderr)
            self.assertEqual(json.loads(rejected.stdout)["reason"], "below_required_fraction")

            short = run(4, 0.5)
            self.assertEqual(short.returncode, 1, short.stderr)
            self.assertEqual(json.loads(short.stdout)["reason"], "insufficient_frames")

            mismatch = run(3, 0.5, extractor="other-encoder")
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("extractor ID mismatch", mismatch.stderr)


if __name__ == "__main__":
    unittest.main()
