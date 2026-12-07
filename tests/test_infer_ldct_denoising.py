import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.infer_ldct_denoising import comparison_metrics, comparison_preview, predict_volume


class InferenceTests(unittest.TestCase):
    def test_identity_covers_borders_and_padding_and_preserves_outside_hu(self):
        volume = np.linspace(-1400, 1600, 3*9*11, dtype=np.float32).reshape(3, 9, 11)
        original = volume.copy()
        result = predict_volume(torch.nn.Identity(), volume, (8, 8, 8), torch.device("cpu"))
        self.assertEqual(result.shape, volume.shape)
        np.testing.assert_allclose(result, volume, atol=1e-3)
        np.testing.assert_array_equal(volume, original)

    def test_overlapping_tiles_apply_known_residual_consistently(self):
        class Offset(torch.nn.Module):
            def forward(self, x):
                return x + 0.1
        volume = np.full((9, 10, 11), -600, np.float32)
        result = predict_volume(Offset(), volume, (8, 8, 8), torch.device("cpu"))
        np.testing.assert_allclose(result, -500, atol=1e-3)

    def test_metrics_compare_identical_voxels_and_fixed_hu_range(self):
        target = np.zeros((4, 4, 4), np.float32)
        result = comparison_metrics(target + 100, target + 50, target)
        self.assertEqual(result["input"]["mae_hu"], 100)
        self.assertEqual(result["denoised"]["mae_hu"], 50)
        self.assertEqual(result["mae_reduction_hu"], 50)
        self.assertAlmostEqual(result["denoised"]["psnr_db"] - result["input"]["psnr_db"], 20*math.log10(2))
        self.assertIsNone(comparison_metrics(target, target, target)["input"]["psnr_db"])

    def test_preview_is_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "comparison.png"
            volume = np.zeros((8, 16, 16), np.float32)
            comparison_preview(volume, volume, volume, target)
            with Image.open(target) as image:
                self.assertEqual(image.size, (1280, 1050))


if __name__ == "__main__":
    unittest.main()
