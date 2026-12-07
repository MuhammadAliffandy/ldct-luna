import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk

from scripts.prepare_ldct_pairs import prepare
from scripts.split_ldct_patients import split_manifest


class CohortTests(unittest.TestCase):
    def test_review_reused_only_for_same_files_metadata_and_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            rows = []
            for uid, dose, frame in [("low", "low", "frame1"), ("full", "full", "frame2")]:
                rows.append({"series_uid": uid, "dose_hint": dose, "eligible": True, "patient_id": "C002",
                    "study_uid": "study1", "frame_of_reference_uid": frame, "kernel": "B50f", "slice_thickness": "1.5"})
                sitk.WriteImage(sitk.GetImageFromArray(np.full((8, 8, 8), -700, np.int16)), str(root / "images" / f"{uid}.nii.gz"))
            (root / "inventory.json").write_text(json.dumps(rows))
            self.assertEqual(len(prepare(root, [("low", "full")], "Limited smoke-test review")), 1)
            repeated = prepare(root)
            self.assertEqual(len(repeated), 1)
            self.assertEqual(repeated[0]["review_note"], "Limited smoke-test review")
            report = json.loads((root / "pairing_assessment.json").read_text())[0]
            self.assertTrue(report["previous_review_reused"])
            rows[1]["kernel"] = "B70f"
            (root / "inventory.json").write_text(json.dumps(rows))
            self.assertFalse(prepare(root))
            rows[1]["kernel"] = "B50f"
            (root / "inventory.json").write_text(json.dumps(rows))
            sitk.WriteImage(sitk.GetImageFromArray(np.full((8, 8, 8), -650, np.int16)), str(root / "images/full.nii.gz"))
            self.assertFalse(prepare(root))
            report = json.loads((root / "pairing_assessment.json").read_text())[0]
            self.assertTrue(report["previous_review_stale"])

    def test_old_review_migrates_and_new_patient_is_not_implicitly_reviewed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            rows = []
            for patient in ("C002", "C012"):
                for dose in ("low", "full"):
                    uid = f"{patient}_{dose}"
                    rows.append({"series_uid": uid, "dose_hint": dose, "eligible": True, "patient_id": patient,
                        "study_uid": patient, "frame_of_reference_uid": dose, "kernel": "B50f", "slice_thickness": "1.5"})
                    sitk.WriteImage(sitk.GetImageFromArray(np.full((8, 8, 8), -700, np.int16)), str(root / "images" / f"{uid}.nii.gz"))
            (root / "inventory.json").write_text(json.dumps(rows))
            prepare(root, [("C002_low", "C002_full")], "C002 review only")
            (root / "frame_uid_reviews.json").unlink()
            pairs = prepare(root)
            self.assertEqual([p["patient_id"] for p in pairs], ["C002"])
            self.assertTrue((root / "frame_uid_reviews.json").exists())
            reports = json.loads((root / "pairing_assessment.json").read_text())
            pending = next(r for r in reports if r["metadata_low"]["patient_id"] == "C012")
            self.assertFalse(pending["frame_uid_exception_reviewed"])

    def test_patient_split_keeps_smoke_patient_in_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, output = root / "accepted.csv", root / "splits/pilot.csv"
            rows = [{"patient_id": patient, "split": "train", "low_image": "images/a.nii.gz", "full_image": "images/b.nii.gz"}
                    for patient in ("C002", "C012", "C016", "C019", "C021", "C002")]
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            report = split_manifest(manifest, output, keep_train=["C002"])
            self.assertIn("C002", report["train_patient_ids"])
            self.assertEqual(len(report["val_patient_ids"]), 1)
            self.assertFalse(set(report["train_patient_ids"]) & set(report["val_patient_ids"]))
            repeated = split_manifest(manifest, output, keep_train=["C002"])
            self.assertEqual(report, repeated)
            with output.open() as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["low_image"], str((root / "images/a.nii.gz").resolve()))
            with self.assertRaises(ValueError):
                split_manifest(manifest, output, validation_patients=5)


if __name__ == "__main__":
    unittest.main()
