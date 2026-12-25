from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from caphandauth.identification import identify_swipe
from caphandauth.svm_profiles import fit_profile, save_profile


ROOT = Path(__file__).resolve().parents[1]
TRAINING = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [-0.1, 0.0], [0.0, -0.1]])
SWIPE = np.array([[0.03, 0.02], [0.03, 0.02], [0.03, 0.02]])


class IdentificationTests(unittest.TestCase):
    def setUp(self):
        self.alice = fit_profile("alice", "encoder-v1", TRAINING)
        self.bob = replace(self.alice, user_id="bob")

    def test_unique_no_match_and_ambiguous_are_distinct(self):
        unique = identify_swipe([self.alice, replace(self.bob, threshold=100.0)], SWIPE,
                                minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertEqual((unique.status, unique.matched_user_id, unique.candidate_count),
                         ("identified", "alice", 1))

        ambiguous = identify_swipe([self.alice, self.bob], SWIPE,
                                   minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertEqual((ambiguous.status, ambiguous.matched_user_id, ambiguous.candidate_count),
                         ("ambiguous", None, 2))

        no_match = identify_swipe([replace(self.alice, threshold=100.0),
                                   replace(self.bob, threshold=100.0)], SWIPE,
                                  minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertEqual((no_match.status, no_match.matched_user_id), ("no_match", None))

    def test_incomplete_swipe_and_incompatible_profiles(self):
        short = identify_swipe([self.alice], SWIPE[:2],
                               minimum_frames=3, minimum_pass_fraction=0.5)
        self.assertEqual(short.status, "insufficient_frames")
        with self.assertRaisesRegex(ValueError, "no profiles"):
            identify_swipe([], SWIPE, minimum_frames=3, minimum_pass_fraction=0.5)
        with self.assertRaisesRegex(ValueError, "duplicate user"):
            identify_swipe([self.alice, self.alice], SWIPE,
                           minimum_frames=3, minimum_pass_fraction=0.5)
        with self.assertRaisesRegex(ValueError, "same feature extractor"):
            identify_swipe([self.alice, replace(self.bob, extractor_id="other")], SWIPE,
                           minimum_frames=3, minimum_pass_fraction=0.5)
        wrong_dimension = fit_profile("dave", "encoder-v1", np.column_stack((TRAINING, np.zeros(5))))
        with self.assertRaisesRegex(ValueError, "feature dimension mismatch"):
            identify_swipe([self.alice, wrong_dimension], SWIPE,
                           minimum_frames=3, minimum_pass_fraction=0.5)

    def test_cli_filters_other_extractors_and_returns_distinct_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            features = root / "swipe.csv"
            np.savetxt(features, SWIPE, delimiter=",")
            save_profile(profiles, self.alice)
            save_profile(profiles, replace(self.bob, threshold=100.0))
            save_profile(profiles, replace(self.alice, user_id="carol", extractor_id="other-encoder"))

            def run(extractor="encoder-v1", minimum_frames=3):
                environment = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / "pycache"))
                return subprocess.run(
                    [sys.executable, "-m", "caphandauth", "identify",
                     "--extractor-id", extractor, "--features", str(features),
                     "--profiles", str(profiles), "--min-frames", str(minimum_frames),
                     "--min-pass-fraction", "0.5"],
                    cwd=ROOT, env=environment, text=True, capture_output=True, check=False,
                )

            identified = run()
            self.assertEqual(identified.returncode, 0, identified.stderr)
            self.assertEqual(json.loads(identified.stdout)["matched_user_id"], "alice")
            self.assertEqual(json.loads(identified.stdout)["profile_count"], 2)

            save_profile(profiles, self.bob, replace=True)
            ambiguous = run()
            self.assertEqual(ambiguous.returncode, 1, ambiguous.stderr)
            self.assertEqual(json.loads(ambiguous.stdout)["status"], "ambiguous")
            self.assertIsNone(json.loads(ambiguous.stdout)["matched_user_id"])

            save_profile(profiles, replace(self.alice, threshold=100.0), replace=True)
            save_profile(profiles, replace(self.bob, threshold=100.0), replace=True)
            no_match = run()
            self.assertEqual(no_match.returncode, 1, no_match.stderr)
            self.assertEqual(json.loads(no_match.stdout)["status"], "no_match")

            short = run(minimum_frames=4)
            self.assertEqual(short.returncode, 1, short.stderr)
            self.assertEqual(json.loads(short.stdout)["status"], "insufficient_frames")

            missing = run(extractor="unknown-encoder")
            self.assertEqual(missing.returncode, 2)
            self.assertIn("no profiles for this extractor", missing.stderr)

            (profiles / "broken.npz").write_bytes(b"not a profile")
            corrupt = run()
            self.assertEqual(corrupt.returncode, 2)
            self.assertIn("invalid profile archive", corrupt.stderr)


if __name__ == "__main__":
    unittest.main()
