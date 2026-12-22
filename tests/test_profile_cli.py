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


if __name__ == "__main__":
    unittest.main()
