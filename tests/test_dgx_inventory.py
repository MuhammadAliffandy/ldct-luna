import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from scripts.dgx_ldct import inventory, is_projection_directory


class InventoryTests(unittest.TestCase):
    def write_series(self, directory, description):
        directory.mkdir(parents=True)
        uid = generate_uid()
        for index in range(2):
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = CTImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            path = directory / f"{index}.dcm"
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID = CTImageStorage
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.SeriesInstanceUID = uid
            ds.PatientID = "C001"
            ds.Modality = "CT"
            ds.SeriesDescription = description
            ds.Rows = ds.Columns = 16
            ds.save_as(path, enforce_file_format=True)
        return uid

    def run_inventory(self, root, output, include=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            inventory(SimpleNamespace(root=str(root), output=str(output), include_projections=include))
        return json.loads(stdout.getvalue()), stderr.getvalue()

    def test_filter_preserves_collection_wrappers(self):
        for name in ["LDCT_and_Projection_Data_Chest", "ldct_and_projection_data",
                     "LDCT-and-Projection-data_v07_20260520_Chest", "DICOM_NBIA"]:
            self.assertFalse(is_projection_directory(name), name)
        for name in ["1-Low Dose Projections-81735", "1-Full Dose Projections-31861",
                     "projections", "Low_Dose_Projections"]:
            self.assertTrue(is_projection_directory(name), name)

    def test_nested_collection_keeps_ct_and_skips_only_projection_series(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "source", Path(temporary) / "output"
            wrapper = root / "DICOM_NBIA" / "LDCT-and-Projection-data_v07_20260520_Chest"
            ct_uid = self.write_series(wrapper / "C001" / "study" / "Low Dose Images", "Low Dose Images")
            projection = wrapper / "C001" / "study" / "1-Low Dose Projections-81735"
            self.write_series(projection, "Low Dose Projections")
            summary, _ = self.run_inventory(root, output)
            self.assertEqual(summary["eligible_ct"], 1)
            self.assertEqual(summary["files_checked"], 2)
            self.assertEqual(summary["projection_directories_skipped"], 1)
            self.assertEqual(json.loads((output / "inventory.json").read_text())[0]["series_uid"], ct_uid)
            self.assertEqual((output / "skipped_projection_directories.txt").read_text(), str(projection.resolve()))
            summary, _ = self.run_inventory(root, output, include=True)
            self.assertEqual(summary["series"], 2)
            self.assertEqual(summary["eligible_ct"], 1)

    def test_zero_series_emits_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "source", Path(temporary) / "output"
            root.mkdir()
            (root / "not_dicom.bin").write_bytes(b"not dicom")
            summary, warning = self.run_inventory(root, output)
            self.assertEqual(summary["files_checked"], 1)
            self.assertEqual(summary["non_dicom_files"], 1)
            self.assertIn("does not establish that the dataset is empty", warning)


if __name__ == "__main__":
    unittest.main()
