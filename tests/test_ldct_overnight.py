from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from scripts.ldct_alignment import screen_alignment
from scripts.prepare_ldct_pairs import prepare
from scripts.run_ldct_overnight import NightRun, WIB, idle_gpu, keep_complete_copies, next_morning


def phantom():
    z, y, x = np.indices((80, 80, 80))
    body = ((x-40)**2/30**2 + (y-40)**2/24**2 + (z-40)**2/32**2) < 1
    volume = np.full((80, 80, 80), -1000, np.float32)
    volume[body] = 40
    for cx in (28, 52):
        lung = ((x-cx)**2/8**2 + (y-40)**2/15**2 + (z-40)**2/23**2) < 1
        volume[lung] = -800
    volume[(x-40)**2+(y-53)**2 < 16] = 300
    return volume


class AlignmentTests(unittest.TestCase):
    def test_noisy_same_image_passes_and_translation_fails(self):
        volume = phantom()
        a = sitk.GetImageFromArray(volume)
        b = sitk.GetImageFromArray(volume + np.random.default_rng(42).normal(0, 50, volume.shape).astype(np.float32))
        self.assertTrue(screen_alignment(a, b)["passed"])
        shifted = sitk.GetImageFromArray(np.roll(volume, 12, axis=2))
        self.assertFalse(screen_alignment(a, shifted)["passed"])
        flat = sitk.GetImageFromArray(np.full_like(volume, -700))
        self.assertFalse(screen_alignment(flat, flat)["passed"])

    def test_automatic_screen_is_not_recorded_as_human_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            rows = []
            for dose in ("low", "full"):
                rows.append({"series_uid": dose, "dose_hint": dose, "eligible": True,
                             "patient_id": "C003", "study_uid": "study", "frame_of_reference_uid": dose,
                             "kernel": "B50f", "slice_thickness": "1.5"})
                sitk.WriteImage(sitk.GetImageFromArray(phantom()), str(root / "images" / f"{dose}.nii.gz"))
            (root / "inventory.json").write_text(json.dumps(rows))
            pairs = prepare(root, auto_screen_frame=True)
            self.assertEqual(len(pairs), 1)
            self.assertTrue(pairs[0]["frame_uid_exception_auto_screened"])
            self.assertFalse(pairs[0]["frame_uid_exception_reviewed"])
            self.assertFalse(json.loads((root / "frame_uid_reviews.json").read_text()))
            self.assertFalse(prepare(root))
            rows[1]["kernel"] = "B70f"
            (root / "inventory.json").write_text(json.dumps(rows))
            self.assertFalse(prepare(root, auto_screen_frame=True))


class OvernightTests(unittest.TestCase):
    def test_pipeline_builds_fresh_split_and_exports_case_result(self):
        import csv
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work, local, run = root / "work", root / "local", root / "run"
            work.mkdir(); local.mkdir()
            args = SimpleNamespace(run_dir=run, work_dir=work, local_root=local, source="fixture:dataset",
                patients=20, stop_at=time.time()+3600, acquisition_hours=0.1, gpu="auto")
            rows = [{"patient_id": p, "low_uid": p+"low", "full_uid": p+"full", "low_image": "/fixture/low.nii.gz",
                     "full_image": "/fixture/full.nii.gz", "split": "train"} for p in ("C002", "C012", "C016")]
            calls = []
            class FixtureRun(NightRun):
                def step(self, name, command, deadline, attempts=1):
                    calls.append((name, command))
                    if name == "pair_screen":
                        with (work / "denoising_pairs.csv").open("w", newline="") as handle:
                            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                            writer.writeheader(); writer.writerows(rows)
                    if name == "training":
                        model = run / "model"
                        (model / "latest.pth").write_bytes(b"mock checkpoint, not model weights")
                        (model / "metrics.jsonl").write_text('{"epoch":1,"val_patch_psnr_db":25}\n')
                    if name == "inference":
                        prediction = run / "predictions"
                        prediction.mkdir()
                        (prediction / "metrics.json").write_text('{"fixture": true}')
                    return True
            runner = FixtureRun(args)
            with patch("scripts.run_ldct_overnight.keep_complete_copies", return_value={}), \
                    patch("scripts.run_ldct_overnight.idle_gpu", return_value="0"):
                runner.pipeline()
            self.assertEqual(runner.status["state"], "finished")
            self.assertEqual(runner.status["mode"], "multipatient_exploratory_validation")
            self.assertEqual(runner.status["training_epochs_logged"], 1)
            training = next(command for name, command in calls if name == "training")
            self.assertNotIn("--resume", training)
            self.assertNotIn("--smoke-test", training)
            inference = next(command for name, command in calls if name == "inference")
            self.assertNotEqual(inference[inference.index("--low-uid")+1], "C002low")
            calls.clear()
            args.source = str(root / "mount")
            run = root / "mounted_run"
            args.run_dir = run
            with patch("scripts.run_ldct_overnight.keep_complete_copies", return_value={}), \
                    patch("scripts.run_ldct_overnight.idle_gpu", return_value="0"):
                FixtureRun(args).pipeline()
            self.assertNotIn("--copy", next(command for name, command in calls if name == "stage_low"))
            full = next(command for name, command in calls if name == "stage_full")
            self.assertIn("--copy", full)
            self.assertIn("--include-low", full)

    def test_next_morning_uses_jakarta_time(self):
        early = datetime(2026, 12, 8, 0, 30, tzinfo=WIB)
        self.assertEqual(next_morning(early), datetime(2026, 12, 8, 8, tzinfo=WIB))
        later = datetime(2026, 12, 8, 9, tzinfo=WIB)
        self.assertEqual(next_morning(later), datetime(2026, 12, 9, 8, tzinfo=WIB))

    def test_existing_manifest_skips_acquisition_and_preserves_split(self):
        import csv
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "existing.csv"
            rows = [{"patient_id": "C002", "split": "train"}, {"patient_id": "C012", "split": "val"}]
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            args = SimpleNamespace(run_dir=root / "run", work_dir=root / "work", local_root=root / "local",
                stop_at=time.time()+3600, patients=2, existing_manifest=manifest)
            runner = NightRun(args)
            with patch.object(runner, "step", side_effect=AssertionError("acquisition must not run")), \
                    patch.object(runner, "train") as training:
                runner.pipeline()
            training.assert_called_once_with(root / "run/training_manifest.csv", smoke=False)
            self.assertTrue(runner.status["acquisition_skipped"])
            self.assertEqual(runner.status["matched_patient_ids"], ["C002", "C012"])

    def test_gpu_selection_respects_visibility_and_activity(self):
        result = subprocess.CompletedProcess([], 0, stdout="0, GPU-a, 9000, 50\n1, GPU-b, 10, 0\n")
        with patch("scripts.run_ldct_overnight.subprocess.run", return_value=result), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            self.assertIsNone(idle_gpu())
        with patch("scripts.run_ldct_overnight.subprocess.run", return_value=result), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-b"}):
            self.assertEqual(idle_gpu(), "1")

    def test_incomplete_copy_is_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            local, work = root / "local", root / "work"
            folder = local / "case"
            folder.mkdir(parents=True)
            work.mkdir()
            (folder / "a.dcm").write_bytes(b"abc")
            item = {"destination": str(folder), "files": 2, "bytes": 6}
            (local / "staging_plan.json").write_text(json.dumps({"series": [item]}))
            (work / "inventory.json").write_text(json.dumps([{"series_uid": "a", "files": [str(folder / "a.dcm")], "eligible": True}]))
            (work / "series.csv").write_text("series_uid,eligible\na,True\n")
            result = keep_complete_copies(local, work)
            self.assertFalse(next(iter(result.values()))["complete_by_count_and_size"])
            self.assertFalse(json.loads((work / "inventory.json").read_text())[0]["eligible"])

    def test_deadline_terminates_child_and_records_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(run_dir=Path(temporary), stop_at=time.time()+60, patients=20)
            runner = NightRun(args)
            result = runner.step("slow", [sys.executable, "-c", "import time; time.sleep(20)"], time.time()+0.1)
            self.assertFalse(result)
            self.assertTrue(runner.status["events"][0]["timed_out"])
            self.assertTrue((Path(temporary) / "status.json").exists())


if __name__ == "__main__":
    unittest.main()
