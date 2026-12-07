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


class StagingTests(unittest.TestCase):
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
