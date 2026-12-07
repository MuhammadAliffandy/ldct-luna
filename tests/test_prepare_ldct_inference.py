import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import SimpleITK as sitk

from scripts import prepare_ldct_inference as prepare


class InferencePreparationTests(unittest.TestCase):
    def test_preview_preserves_voxel_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "ct.nii.gz"
            volume = np.full((3, 128, 128), -1000, dtype=np.int16)
            volume[1, 1, 2] = 0
            sitk.WriteImage(sitk.GetImageFromArray(volume), str(image))
            overview = prepare.preview(image, root / "preview")
            self.assertTrue(overview.is_file())
            output = prepare.preview(image, root / "preview", 1)
            with Image.open(output) as frame:
                self.assertEqual(frame.size, (168, 168))
                self.assertEqual(frame.getpixel((42, 41)), (230, 230, 230))
                self.assertEqual(frame.getpixel((41, 42)), (60, 60, 60))
            with self.assertRaises(ValueError):
                prepare.preview(image, root / "preview", 3)

    def test_download_validated_before_final_file_is_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "weights/model.pth"
            data = b"checkpoint fixture"
            response = io.BytesIO(data)
            response.headers = {"Content-Length": str(len(data))}
            with patch.object(prepare, "CHECKPOINT_SHA256", hashlib.sha256(data).hexdigest()), \
                    patch.object(prepare.urllib.request, "urlopen", return_value=response) as fetch:
                prepare.download_checkpoint(target)
                prepare.download_checkpoint(target)
                fetch.assert_called_once()
            self.assertEqual(target.read_bytes(), data)
            self.assertFalse(target.with_suffix(".partial").exists())

    def test_bad_download_does_not_publish_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "model.pth"
            response = io.BytesIO(b"bad file")
            response.headers = {}
            with patch.object(prepare.urllib.request, "urlopen", return_value=response), \
                    self.assertRaisesRegex(ValueError, "SHA256"):
                prepare.download_checkpoint(target)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
