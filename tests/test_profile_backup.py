from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from caphandauth.calibration import preview_profile_calibration, save_profile_calibration
from caphandauth.profile_backup import (
    ProfileBackupError, conflicting_profiles, create_profile_backup, read_profile_backup, restore_profile_backup,
)
from caphandauth.svm_profiles import fit_profile, load_profile, publish_new_file, save_profile


TRAINING = [[0, 0], [0.1, 0], [0, 0.1], [-0.1, 0], [0, -0.1]]
GENUINE = [[0.03, 0.02]]
OTHER = [[3, 3]]


class ProfileBackupTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = self.root / "old-computer"
        self.recovered = self.root / "new-computer"
        self.backup_path = self.root / "档案.caphandbackup"
        self.alice = fit_profile("alice", "sensor-one", TRAINING, threshold=1)
        self.bob = replace(self.alice, user_id="bob", extractor_id="sensor-two")
        save_profile(self.original, self.alice)
        save_profile(self.original, self.bob)

    def test_restoring_on_a_fresh_directory_preserves_calibrated_threshold_and_decisions(self):
        preview = preview_profile_calibration(self.alice, GENUINE, OTHER, max_observed_far=0)
        save_profile_calibration(self.original, preview)
        (self.original / "raw_capture.csv").write_text("Matrix\n[1 2]\n", encoding="utf-8")
        self.assertEqual(create_profile_backup(self.original, self.backup_path), 2)
        with zipfile.ZipFile(self.backup_path) as archive:
            self.assertEqual(set(archive.namelist()), {"manifest.json", "alice.npz", "bob.npz"})
        backup = read_profile_backup(self.backup_path)
        self.assertFalse(self.recovered.exists())
        result = restore_profile_backup(backup, self.recovered)
        self.assertEqual(result.restored, ("alice", "bob"))
        self.assertEqual(result.skipped, ())
        for user_id in result.restored:
            self.assertEqual((self.original / f"{user_id}.npz").read_bytes(),
                             (self.recovered / f"{user_id}.npz").read_bytes())
        restored = load_profile(self.recovered, "alice", extractor_id="sensor-one")
        self.assertEqual(restored.threshold, preview.result.threshold)
        self.assertEqual(restored.verify(GENUINE + OTHER).tolist(), [True, False])

    def test_existing_backup_and_case_insensitive_profile_collision_are_preserved(self):
        create_profile_backup(self.original, self.backup_path)
        old_backup = self.backup_path.read_bytes()
        with self.assertRaises(ProfileBackupError):
            create_profile_backup(self.original, self.backup_path)
        self.assertEqual(self.backup_path.read_bytes(), old_backup)

        existing = save_profile(self.recovered, replace(self.alice, user_id="ALICE", threshold=0.42))
        original_bytes = existing.read_bytes()
        backup = read_profile_backup(self.backup_path)
        self.assertEqual(conflicting_profiles(backup, self.recovered), ("alice",))
        result = restore_profile_backup(backup, self.recovered)
        self.assertEqual(result.restored, ("bob",))
        self.assertEqual(result.skipped, ("alice",))
        self.assertEqual(existing.read_bytes(), original_bytes)

    def test_damaged_or_unexpected_members_reject_entire_backup(self):
        create_profile_backup(self.original, self.backup_path)
        with zipfile.ZipFile(self.backup_path) as archive:
            originals = {name: archive.read(name) for name in archive.namelist()}
        for filename, payload in (("bob.npz", b"invalid"), ("outside/alice.npz", originals["alice.npz"]),
                                  ("ALICE.npz", originals["alice.npz"])):
            with self.subTest(filename=filename):
                with zipfile.ZipFile(self.backup_path, "w") as archive:
                    for name, data in {**originals, filename: payload}.items():
                        archive.writestr(name, data)
                with self.assertRaises(ProfileBackupError):
                    read_profile_backup(self.backup_path)
                self.assertFalse(self.recovered.exists())

    def test_inconsistent_numeric_array_and_unknown_version_are_rejected(self):
        create_profile_backup(self.original, self.backup_path)
        with zipfile.ZipFile(self.backup_path) as archive:
            originals = {name: archive.read(name) for name in archive.namelist()}
        with zipfile.ZipFile(BytesIO(originals["bob.npz"])) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        malformed = BytesIO()
        np.lib.format.write_array_header_1_0(
            malformed, {"descr": "<f8", "fortran_order": False, "shape": (2, 2)},
        )
        members["support_vectors.npy"] = malformed.getvalue() + b"\0" * 8
        profile = BytesIO()
        with zipfile.ZipFile(profile, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        bad_manifest = json.loads(originals["manifest.json"])
        bad_manifest["version"] = 99
        for edits in ({"bob.npz": profile.getvalue()}, {"manifest.json": json.dumps(bad_manifest).encode("utf-8")}):
            with self.subTest(names=edits.keys()):
                with zipfile.ZipFile(self.backup_path, "w") as archive:
                    for name, data in {**originals, **edits}.items():
                        archive.writestr(name, data)
                with self.assertRaises(ProfileBackupError):
                    read_profile_backup(self.backup_path)
                self.assertFalse(self.recovered.exists())

    def test_restore_rechecks_collisions_and_can_resume_a_partial_write(self):
        save_profile(self.original, replace(self.bob, user_id="charlie"))
        create_profile_backup(self.original, self.backup_path)
        backup = read_profile_backup(self.backup_path)
        self.assertEqual(conflicting_profiles(backup, self.recovered), ())
        alice_file = save_profile(self.recovered, self.alice)
        before = alice_file.read_bytes()
        def publish(temporary, target):
            if target.name == "charlie.npz":
                raise OSError("disk write failed")
            publish_new_file(temporary, target)

        with patch("caphandauth.profile_backup.publish_new_file", side_effect=publish):
            with self.assertRaisesRegex(ProfileBackupError, "已写入 1"):
                restore_profile_backup(backup, self.recovered)
        self.assertTrue((self.recovered / "bob.npz").exists())
        self.assertFalse((self.recovered / "charlie.npz").exists())
        self.assertEqual(alice_file.read_bytes(), before)
        self.assertEqual(restore_profile_backup(backup, self.recovered).restored, ("charlie",))
