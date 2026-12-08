import csv
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

from scripts import train_ldct_denoising as train


class TrainingRecoveryTests(unittest.TestCase):
    def fixtures(self, root):
        rows = []
        for index, split in [(1, "train"), (2, "val")]:
            low, full = root / f"low{index}.nii.gz", root / f"full{index}.nii.gz"
            volume = np.random.default_rng(index).normal(-600, 50, (8, 8, 8)).astype(np.float32)
            sitk.WriteImage(sitk.GetImageFromArray(volume), str(low))
            sitk.WriteImage(sitk.GetImageFromArray(volume * 0.95), str(full))
            rows.append({"patient_id": f"C00{index}", "low_uid": f"low{index}", "full_uid": f"full{index}",
                         "low_image": str(low), "full_image": str(full), "split": split})
        manifest = root / "pairs.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader(); writer.writerows(rows)
        return rows, manifest

    def setUp(self):
        self.threads = torch.get_num_threads()
        self.handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)

    def test_sampler_uses_readonly_raw_disk_cache_and_patch_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, _ = self.fixtures(root)
            sampler = train.PatchSampler((12, 8, 8), root / "cache")
            x, y = sampler.sample(rows[0], np.random.default_rng(42))
            self.assertEqual(tuple(x.shape), (1, 1, 12, 8, 8))
            self.assertEqual(len(list((root / "cache").glob("*.npy"))), 2)
            arrays = next(iter(sampler.cache.values()))
            self.assertTrue(all(isinstance(a, np.memmap) and not a.flags.writeable for a in arrays))
            self.assertLess(float(arrays[0].mean()), -100)
            self.assertGreater(float(x.max()), -1)
            self.assertEqual(float(x.min()), -1)

    def test_real_cpu_cli_train_validation_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, manifest = self.fixtures(root)
            output = root / "model"
            args = ["train", "--device", "cpu", "--manifest", str(manifest), "--output", str(output),
                    "--epochs", "1", "--steps", "2", "--patch", "8", "8", "8", "--checkpoint-every", "1"]
            with patch.object(sys, "argv", args):
                train.main()
            state = torch.load(output / "latest.pth", map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], 1)
            self.assertTrue(state["validation_complete"])
            self.assertTrue((output / "best.pth").exists())
            args[args.index("--epochs")+1] = "2"
            with patch.object(sys, "argv", args + ["--resume"]):
                train.main()
            state = torch.load(output / "latest.pth", map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(len((output / "metrics.jsonl").read_text().splitlines()), 2)

    def test_completed_training_is_saved_before_validation_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, manifest = self.fixtures(root)
            output = root / "model"
            args = ["train", "--device", "cpu", "--manifest", str(manifest), "--output", str(output),
                    "--epochs", "1", "--steps", "2", "--patch", "8", "8", "8"]
            with patch.object(sys, "argv", args), patch.object(train, "evaluate", side_effect=RuntimeError("validation fixture failure")), \
                    self.assertRaisesRegex(RuntimeError, "validation fixture"):
                train.main()
            state = torch.load(output / "latest.pth", map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], 1)
            self.assertFalse(state["validation_complete"])


if __name__ == "__main__":
    unittest.main()
