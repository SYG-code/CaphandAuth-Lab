import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAINING = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [-0.1, 0.0], [0.0, -0.1]])
PROBES = np.array([[0.03, 0.02], [2.0, 2.0]])


class ProfileCLITests(unittest.TestCase):
    def test_enroll_verify_list_and_delete_across_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            enroll_csv = root / "enrollment.csv"
            verify_csv = root / "attempts.csv"
            profiles = root / "profiles"
            np.savetxt(enroll_csv, TRAINING, delimiter=",")
            np.savetxt(verify_csv, PROBES, delimiter=",")

            def run(*arguments):
                environment = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / "pycache"))
                return subprocess.run(
                    [sys.executable, "-m", "caphandauth", *arguments],
                    cwd=ROOT, env=environment, text=True, capture_output=True, check=False,
                )

            enrolled = run("enroll", "--user", "alice", "--extractor-id", "encoder-v1",
                           "--features", str(enroll_csv), "--profiles", str(profiles))
            self.assertEqual(enrolled.returncode, 0, enrolled.stderr)
            self.assertEqual(json.loads(enrolled.stdout)["enrollment_rows"], len(TRAINING))
            self.assertTrue((profiles / "alice.npz").exists())

            verified = run("verify", "--user", "alice", "--extractor-id", "encoder-v1",
                           "--features", str(verify_csv), "--profiles", str(profiles))
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertEqual([row["accepted"] for row in json.loads(verified.stdout)["results"]], [True, False])

            mismatch = run("verify", "--user", "alice", "--extractor-id", "other-encoder",
                           "--features", str(verify_csv), "--profiles", str(profiles))
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("extractor ID mismatch", mismatch.stderr)

            listing = run("list", "--profiles", str(profiles))
            self.assertEqual(json.loads(listing.stdout), {"users": ["alice"]})

            deleted = run("delete", "--user", "alice", "--profiles", str(profiles))
            self.assertEqual(deleted.returncode, 0, deleted.stderr)
            self.assertEqual(json.loads(run("list", "--profiles", str(profiles)).stdout), {"users": []})

    def test_calibration_updates_the_saved_decision_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            enrollment = root / "enrollment.csv"
            genuine = root / "genuine.csv"
            impostor = root / "impostor.csv"
            overlapping_impostor = root / "overlapping_impostor.csv"
            wrong_dimension = root / "wrong_dimension.csv"
            attempt = root / "attempt.csv"
            np.savetxt(enrollment, TRAINING, delimiter=",")
            np.savetxt(genuine, [[0.0, 0.0], [0.03, 0.02]], delimiter=",")
            np.savetxt(impostor, [[2.0, 2.0], [3.0, 3.0]], delimiter=",")
            np.savetxt(overlapping_impostor, [[0.0, 0.0]], delimiter=",")
            np.savetxt(wrong_dimension, [[1.0, 2.0, 3.0]], delimiter=",")
            np.savetxt(attempt, [[0.0, 0.0]], delimiter=",")

            def run(*arguments):
                environment = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / "pycache"))
                return subprocess.run(
                    [sys.executable, "-m", "caphandauth", *arguments],
                    cwd=ROOT, env=environment, text=True, capture_output=True, check=False,
                )

            enrolled = run("enroll", "--user", "alice", "--extractor-id", "encoder-v1",
                           "--features", str(enrollment), "--profiles", str(profiles))
            self.assertEqual(enrolled.returncode, 0, enrolled.stderr)

            common = ("--user", "alice", "--extractor-id", "encoder-v1", "--profiles", str(profiles))
            invalid = run("calibrate", *common, "--genuine", str(genuine),
                          "--impostor", str(genuine), "--max-observed-far", "0")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("must differ", invalid.stderr)

            calibrated = run("calibrate", *common, "--genuine", str(genuine),
                             "--impostor", str(impostor), "--max-observed-far", "0")
            self.assertEqual(calibrated.returncode, 0, calibrated.stderr)
            report = json.loads(calibrated.stdout)
            self.assertEqual(report["observed_far"], 0)
            self.assertLess(report["threshold"], 0)

            verified = run("verify", *common, "--features", str(attempt))
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertEqual(json.loads(verified.stdout)["threshold"], report["threshold"])
            self.assertTrue(json.loads(verified.stdout)["results"][0]["accepted"])

            bad_dimensions = run("calibrate", *common, "--genuine", str(genuine),
                                 "--impostor", str(wrong_dimension), "--max-observed-far", "0")
            self.assertEqual(bad_dimensions.returncode, 2)
            self.assertIn("feature dimension mismatch", bad_dimensions.stderr)
            unchanged = run("verify", *common, "--features", str(attempt))
            self.assertEqual(json.loads(unchanged.stdout)["threshold"], report["threshold"])

            recalibrated = run("calibrate", *common, "--genuine", str(genuine),
                               "--impostor", str(overlapping_impostor), "--max-observed-far", "0")
            self.assertEqual(recalibrated.returncode, 0, recalibrated.stderr)
            rejected = run("verify", *common, "--features", str(attempt))
            self.assertEqual(rejected.returncode, 0, rejected.stderr)
            self.assertFalse(json.loads(rejected.stdout)["results"][0]["accepted"])


if __name__ == "__main__":
    unittest.main()
