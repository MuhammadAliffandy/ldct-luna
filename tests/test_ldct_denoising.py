import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk
import torch

from scripts.prepare_ldct_pairs import assess_pair, match_reason, prepare
from scripts.train_ldct_denoising import PatchSampler, ResidualUNet3D, read_pairs


class DenoisingTests(unittest.TestCase):
    def metadata(self, uid, dose):
        return {"patient_id": "C001", "study_uid": "study1", "frame_of_reference_uid": "frame1",
                "kernel": "B30f", "slice_thickness": "1.0", "series_uid": uid,
                "eligible": True, "dose_hint": dose}

    def test_pairing_requires_reconstruction_and_geometry_match(self):
        a = sitk.Image([8, 8, 8], sitk.sitkInt16)
        b = sitk.Image(a)
        low, full = self.metadata("low", "low"), self.metadata("full", "full")
        self.assertEqual(match_reason(low, full, a, b), "")
        self.assertIn("patient", match_reason(low, {**full, "patient_id": "C002"}, a, b))
        self.assertIn("study", match_reason(low, {**full, "study_uid": "different"}, a, b))
        self.assertIn("kernel", match_reason(low, {**full, "kernel": "B70f"}, a, b))
        self.assertIn("missing", match_reason(low, {**full, "frame_of_reference_uid": ""}, a, b))
        b.SetOrigin((0.1, 0, 0))
        self.assertIn("GetOrigin", match_reason(low, full, a, b))

    def test_frame_exception_is_pair_specific_and_cannot_skip_other_checks(self):
        image = sitk.Image([8, 8, 8], sitk.sitkInt16)
        low, full = self.metadata("low", "low"), {**self.metadata("full", "full"), "frame_of_reference_uid": "frame2"}
        report = assess_pair(low, full, image, image)
        self.assertTrue(report["same_grid"])
        self.assertEqual(len(report["blocking_reasons"]), 1)
        self.assertIn("frame_of_reference_uid", report["blocking_reasons"][0])
        self.assertFalse(assess_pair(low, full, image, image, True)["blocking_reasons"])
        shifted = sitk.Image(image)
        shifted.SetOrigin((1, 0, 0))
        report = assess_pair(low, {**full, "kernel": "B70f"}, image, shifted, True)
        self.assertFalse(report["same_grid"])
        self.assertTrue(any("kernel" in reason for reason in report["blocking_reasons"]))
        self.assertTrue(any("GetOrigin" in reason for reason in report["blocking_reasons"]))

    def test_preparation_rejects_ambiguous_targets_and_smoke_has_no_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "images"
            images.mkdir()
            volume = sitk.GetImageFromArray(np.full((8, 8, 8), -800, np.int16))
            rows = [self.metadata("low", "low"), self.metadata("full", "full")]
            for row in rows:
                sitk.WriteImage(volume, str(images / f'{row["series_uid"]}.nii.gz'))
            (root / "inventory.json").write_text(json.dumps(rows))
            pairs = prepare(root)
            self.assertEqual(len(pairs), 1)
            manifest = root / "denoising_pairs.csv"
            train, val = read_pairs(manifest, smoke=True)
            self.assertEqual(len(train), 1)
            self.assertFalse(val)
            with self.assertRaisesRegex(ValueError, "separate train/val"):
                read_pairs(manifest, smoke=False)
            rows[1]["frame_of_reference_uid"] = "frame2"
            (root / "inventory.json").write_text(json.dumps(rows))
            self.assertFalse(prepare(root))
            report = json.loads((root / "pairing_assessment.json").read_text())[0]
            self.assertTrue(report["same_grid"])
            self.assertTrue(Path(report["qc_file"]).is_file())
            with self.assertRaisesRegex(ValueError, "review-note"):
                prepare(root, [("low", "full")])
            self.assertFalse(prepare(root, [("other", "full")], "Test of a different pair"))
            accepted = prepare(root, [("low", "full")], "Synthetic fixture: identical volume and acquisition")
            self.assertTrue(accepted[0]["frame_uid_exception_reviewed"])
            sampler = PatchSampler((12, 8, 8))
            x, y = sampler.sample(train[0], np.random.default_rng(42))
            self.assertEqual(tuple(x.shape), (1, 1, 12, 8, 8))
            self.assertTrue(torch.equal(x, y))
            self.assertAlmostEqual(float(x.min()), -1.0)
            rows[1]["frame_of_reference_uid"] = "frame1"
            rows.append(self.metadata("full2", "full"))
            sitk.WriteImage(volume, str(images / "full2.nii.gz"))
            (root / "inventory.json").write_text(json.dumps(rows))
            self.assertFalse(prepare(root))

    def test_patient_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "low.nii.gz", root / "full.nii.gz"
            source.touch()
            target.touch()
            row = {"patient_id": "C001", "low_image": str(source), "full_image": str(target), "split": "train"}
            manifest = root / "pairs.csv"
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=row.keys())
                writer.writeheader()
                writer.writerows([row, {**row, "split": "val"}])
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_pairs(manifest, smoke=False)

    def test_model_starts_as_identity_and_can_update(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model = ResidualUNet3D()
            x = torch.randn(1, 1, 9, 10, 11)
            prediction = model(x)
            self.assertTrue(torch.equal(prediction, x))
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loss = (prediction - (x + 0.1)).abs().mean()
            loss.backward()
            self.assertGreater(float(model.output.bias.grad.abs().sum()), 0)
            optimizer.step()
            self.assertFalse(torch.equal(model(x), x))
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
