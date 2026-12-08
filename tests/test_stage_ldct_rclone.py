import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import stage_ldct_rclone as stage
from scripts import stage_ldct_counterparts as counterparts


class StagingTests(unittest.TestCase):
    def test_mount_copy_and_counterparts_work_without_rclone(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, destination = base / "mount", base / "local"
            for patient in ("C001", "C002", "C003"):
                for series in ("1-Low Dose Images-A", "2-Low Dose Images-B", "1-Full Dose Images-C", "1-Low Dose Projections-D"):
                    folder = source / "LDCT-and-Projection-data" / patient / "study" / series
                    folder.mkdir(parents=True)
                    (folder / "sample.dcm").write_bytes(b"fixture")
            def filesystem_only(command, **kwargs):
                self.assertEqual(command[0], "findmnt")
                return subprocess.CompletedProcess(command, 0, stdout="xfs\n", stderr="")
            arguments = ["stage", "--source", str(source), "--destination", str(destination),
                         "--patient-limit", "2"]
            with patch.object(sys, "argv", arguments), patch.object(stage.shutil, "which", return_value=None), \
                    patch.object(stage.subprocess, "run", side_effect=filesystem_only), \
                    contextlib.redirect_stdout(io.StringIO()):
                stage.main()
                self.assertFalse(list(destination.rglob("sample.dcm")))
                with patch.object(sys, "argv", ["counterparts", "--local-root", str(destination), "--copy", "--include-low"]):
                    counterparts.main()
                    mtimes = {p: p.stat().st_mtime_ns for p in destination.rglob("sample.dcm")}
                    counterparts.main()
            self.assertEqual(len(mtimes), 4)
            self.assertTrue(all(p.stat().st_mtime_ns == stamp for p, stamp in mtimes.items()))
            self.assertFalse(any("Projections" in str(p) for p in mtimes))
            self.assertFalse(any("C003" in str(p) for p in mtimes))
            self.assertEqual(len(list(source.rglob("sample.dcm"))), 12)
            plan = json.loads((destination / "staging_plan.json").read_text())
            self.assertEqual([s["patient_folder_hint"] for s in plan["series"]], ["C001", "C002"])

    def test_mount_rerun_replaces_partial_and_retains_previous_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, destination = base / "mount", base / "local"
            folder = source / "C002" / "1-Low Dose Images-A"
            folder.mkdir(parents=True)
            (folder / "sample.dcm").write_bytes(b"fixture")
            target = destination / folder.relative_to(source)
            target.mkdir(parents=True)
            (target / "sample.dcm.ldct-partial").write_bytes(b"fi")
            prior = {"destination": str(destination / "C001/old"), "source": "fixture:old", "files": 1, "bytes": 7}
            (destination / "staging_plan.json").write_text(json.dumps({"series": [prior]}))
            with patch.object(sys, "argv", ["stage", "--source", str(source), "--destination", str(destination), "--copy"]), \
                    patch.object(stage.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="xfs\n")), \
                    contextlib.redirect_stdout(io.StringIO()):
                stage.main()
            self.assertEqual((target / "sample.dcm").read_bytes(), b"fixture")
            self.assertFalse((target / "sample.dcm.ldct-partial").exists())
            self.assertEqual(len(json.loads((destination / "staging_plan.json").read_text())["series"]), 2)

    def test_mount_rejects_overlapping_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            with patch.object(sys, "argv", ["stage", "--source", str(source), "--destination", str(source / "output")]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                stage.main()

    @unittest.skipUnless(shutil.which("rclone"), "rclone not installed")
    def test_patient_limit_selects_unique_folder_patients(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, destination = base / "source", base / "destination"
            for patient, series in [("C001", "1-Low Dose Images-A"), ("C001", "2-Low Dose Images-B"), ("C002", "1-Low Dose Images-A")]:
                directory = source / patient / series
                directory.mkdir(parents=True)
                (directory / "sample.dcm").write_bytes(b"fixture")
            real_run = subprocess.run
            def run(command, **kwargs):
                if command[0] == "findmnt":
                    return subprocess.CompletedProcess(command, 0, stdout="xfs\n", stderr="")
                return real_run(command, **kwargs)
            arguments = ["stage", "--source", ":local:"+str(source), "--destination", str(destination),
                         "--patient-limit", "2", "--copy"]
            with patch.object(sys, "argv", arguments), patch.object(stage.subprocess, "run", side_effect=run), \
                    patch.dict("os.environ", {"RCLONE_CONFIG": str(base / "empty.conf"), "LDCT_RCLONE_QUIET": "1"}), \
                    contextlib.redirect_stdout(io.StringIO()):
                stage.main()
            selected = json.loads((destination / "staging_plan.json").read_text())["series"]
            self.assertEqual([r["patient_folder_hint"] for r in selected], ["C001", "C002"])
            self.assertEqual(len(list(destination.rglob("sample.dcm"))), 2)

    def test_remote_join(self):
        self.assertEqual(stage.remote_join("clara_drive:", "dataset/C001"), "clara_drive:dataset/C001")
        self.assertEqual(stage.remote_join("clara_drive:dataset/", "C001"), "clara_drive:dataset/C001")

    @unittest.skipUnless(shutil.which("rclone"), "rclone not installed")
    def test_actual_copy_with_local_rclone_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, destination = base / "source", base / "destination"
            wrapper = source / "LDCT-and-Projection-data_v07_20260520_Chest" / "C001"
            low = wrapper / "1-Low Dose Images-12345"
            projection = wrapper / "1-Low Dose Projections-81735"
            full = wrapper / "1-Full Dose Images-23456"
            for directory in (low, full, projection):
                directory.mkdir(parents=True)
                (directory / "sample.dcm").write_bytes(b"fixture")
            real_run = subprocess.run
            calls = []

            def run(command, **kwargs):
                calls.append(command)
                if command[0] == "findmnt":
                    return subprocess.CompletedProcess(command, 0, stdout="xfs\n", stderr="")
                return real_run(command, **kwargs)

            arguments = ["stage", "--source", ":local:" + str(source), "--destination", str(destination),
                         "--series-limit", "1", "--copy"]
            with patch.object(sys, "argv", arguments), patch.object(stage.subprocess, "run", side_effect=run), \
                    patch.dict("os.environ", {"RCLONE_CONFIG": str(base / "empty.conf")}), \
                    contextlib.redirect_stdout(io.StringIO()):
                stage.main()
            plan = json.loads((destination / "staging_plan.json").read_text())
            self.assertEqual(len(plan["series"]), 1)
            self.assertEqual(plan["series"][0]["dose_hint"], "low")
            copied = list(destination.rglob("sample.dcm"))
            self.assertEqual(len(copied), 1)
            self.assertEqual(copied[0].read_bytes(), b"fixture")
            self.assertFalse(any("Projections" in part for command in calls for part in command))
            self.assertTrue((projection / "sample.dcm").exists())


if __name__ == "__main__":
    unittest.main()
