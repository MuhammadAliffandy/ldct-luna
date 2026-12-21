import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk
import torch

from scripts.evaluate_ldct_run import check_geometry, patient_means, volume_metrics


class EvaluationTests(unittest.TestCase):
    def test_metrics_match_known_errors_and_are_chunk_independent(self):
        reference = np.zeros((9, 12, 13), np.float32)
        first = volume_metrics(reference+100, reference+50, reference, chunk_depth=1)
        second = volume_metrics(reference+100, reference+50, reference, chunk_depth=8)
        self.assertEqual(first, second)
        region = first["all_voxels"]
        self.assertEqual(region["input"]["mae_hu"], 100)
        self.assertEqual(region["denoised"]["rmse_hu"], 50)
        self.assertEqual(region["denoised"]["bias_hu"], 50)
        self.assertAlmostEqual(region["psnr_gain_db"], 20*math.log10(2))
        self.assertEqual(region["mae_reduction_percent"], 50)
        self.assertEqual(first["output_change_from_input"]["mae_hu_in_window"], 50)

    def test_identity_empty_region_and_nonfinite_values_are_explicit(self):
        reference = np.full((2, 3, 4), -1000, np.float32)
        report = volume_metrics(reference, reference, reference)
        self.assertIsNone(report["all_voxels"]["denoised"]["psnr_db"])
        self.assertTrue(report["all_voxels"]["denoised"]["exact_match_in_window"])
        self.assertTrue(report["output_change_from_input"]["same_as_input_within_0_001_hu"])
        self.assertEqual(report["reference_gt_minus950_hu"]["denoised"]["voxels"], 0)
        self.assertIsNone(report["reference_gt_minus950_hu"]["mae_reduction_hu"])
        corrupt = reference.copy(); corrupt[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            volume_metrics(reference, corrupt, reference)

    def test_geometry_rejects_shift_even_when_array_shape_agrees(self):
        source = sitk.GetImageFromArray(np.zeros((4, 5, 6), np.float32))
        shifted = sitk.Image(source)
        shifted.SetOrigin((1, 0, 0))
        with self.assertRaisesRegex(ValueError, "geometry mismatch"):
            check_geometry(source, shifted)

    def test_aggregate_gives_each_patient_equal_weight(self):
        reference = np.zeros((2, 3, 4), np.float32)
        cases = [{"patient_id": patient, "metrics": volume_metrics(reference+100, reference+error, reference)}
                 for patient, error in (("A", 25), ("A", 75), ("B", 100))]
        result = patient_means(cases)
        self.assertEqual(result["all_voxels"]["denoised"]["mae_hu"]["mean"], 75)
        self.assertEqual(result["all_voxels"]["denoised"]["mae_hu"]["patients_with_finite_metric"], 2)

    def test_cpu_cli_uses_frozen_validation_prediction_and_flags_checkpoint_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            run, images = root / "run", root / "images"
            (run / "model").mkdir(parents=True)
            (run / "predictions").mkdir()
            images.mkdir()
            rows = []
            for patient, split in (("C002", "train"), ("C016", "val")):
                low, full = images / f"{patient}_low.nii.gz", images / f"{patient}_full.nii.gz"
                sitk.WriteImage(sitk.GetImageFromArray(np.full((9, 12, 13), 100, np.float32)), str(low))
                sitk.WriteImage(sitk.GetImageFromArray(np.zeros((9, 12, 13), np.float32)), str(full))
                rows.append({"patient_id": patient, "low_uid": patient+"low", "full_uid": patient+"full",
                             "low_image": str(low), "full_image": str(full), "split": split})
            manifest = run / "training_manifest.csv"
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            fingerprint = hashlib.sha256(json.dumps(sorted(rows, key=lambda r: (r["low_uid"], r["low_image"])), sort_keys=True).encode()).hexdigest()
            checkpoint = run / "model/best.pth"
            torch.save({"architecture": "small_residual_unet3d", "normalization": "HU_clip_1000_div_1000",
                        "manifest_fingerprint": fingerprint, "smoke_test": False, "epoch": 99,
                        "epoch_complete": True, "validation_complete": True, "best_val_psnr": 32.127}, checkpoint)
            (run / "model/metrics.jsonl").write_text(
                '{"epoch":73,"epoch_complete":true,"val_patch_psnr_db":32.2}\n'
                '{"epoch":99,"epoch_complete":true,"val_patch_psnr_db":32.127}\n')
            prediction = run / "predictions/denoised.nii.gz"
            sitk.WriteImage(sitk.GetImageFromArray(np.full((9, 12, 13), 50, np.float32)), str(prediction))
            (run / "predictions/metrics.json").write_text(json.dumps({"patient_id": "C016", "low_uid": "C016low",
                "checkpoint": str(checkpoint), "checkpoint_epoch": 99, "manifest": str(manifest),
                "patch_zyx": [64, 128, 128], "overlap": 0.5}))
            output = root / "evaluation"
            original = checkpoint.read_bytes()
            result = subprocess.run([sys.executable, "-I", "-u", str(Path(__file__).resolve().parents[1] / "scripts/evaluate_ldct_run.py"),
                                     "--run-dir", str(run), "--output", str(output)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            report = json.loads((output / "evaluation_report.json").read_text())
            self.assertEqual(report["state"], "complete_with_warnings")
            self.assertEqual(report["validation_patient_ids"], ["C016"])
            self.assertEqual(report["completed_cases"], 1)
            self.assertFalse(report["checkpoint_selection"]["matches_log"])
            self.assertEqual(report["cases"][0]["metrics"]["all_voxels"]["denoised"]["mae_hu"], 50)
            self.assertEqual(report["checkpoint_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertTrue((output / "case_001/comparison_lung.png").is_file())
            self.assertTrue((output / "case_001/comparison_soft_tissue.png").is_file())


if __name__ == "__main__":
    unittest.main()
