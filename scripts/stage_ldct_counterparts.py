"""Find full-dose image siblings for the LDCT pilot already staged locally."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_ldct_rclone import image_dose, rclone_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=Path("~/raid/Clara/ldct_local"))
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()
    local = args.local_root.expanduser().resolve()
    staging = json.loads((local / "staging_plan.json").read_text())
    candidates = {}
    for low in staging["series"]:
        if low["dose_hint"] != "low":
            continue
        parent = low["source"].rsplit("/", 1)[0]
        for child in rclone_json("lsjson", parent, "--dirs-only"):
            name = child["Name"]
            if not child.get("IsDir") or image_dose(name) != "full":
                continue
            if name in {".", ".."} or "/" in name:
                raise ValueError("Invalid series folder name")
            relative = PurePosixPath(low["relative_path"]).parent / name
            target = (local / str(relative)).resolve()
            if not target.is_relative_to(local):
                raise ValueError("Destination escapes the local dataset root")
            source = parent + "/" + name
            size = rclone_json("size", source, "--json")
            if size["count"] and size["bytes"]:
                candidates[source] = {"source": source, "destination": str(target),
                                      "bytes": size["bytes"], "files": size["count"]}
    plan = {"status": "candidates_only_pairing_requires_dicom_and_geometry_checks", "series": list(candidates.values())}
    (local / "counterpart_plan.json").write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan, indent=2), flush=True)
    if not candidates:
        raise SystemExit("No nonempty full-dose image sibling found. Inspect remote reconstruction folders; do not use projection data as an image target.")
    if not args.copy:
        print("Plan only. Repeat with --copy to stage the full-dose candidates.")
        return
    fs = subprocess.run(["findmnt", "-T", str(local), "-n", "-o", "FSTYPE"],
                        text=True, capture_output=True, check=True).stdout.strip()
    if "fuse" in fs or "rclone" in fs:
        raise ValueError("Local-root must be disk storage, outside the rclone mount")
    required = sum(s["bytes"] for s in candidates.values()) * 1.1 + 1024**3
    if shutil.disk_usage(local).free < required:
        raise ValueError(f"Need at least {required/1024**3:.2f} GiB free (conservative full-copy check)")
    for item in candidates.values():
        subprocess.run(["rclone", "copy", item["source"], item["destination"],
                        "--transfers", "8", "--checkers", "8", "--progress", "--stats", "5s"], check=True)
    print("Full-dose candidates staged. Re-run inventory and convert --dose all before pairing.")


if __name__ == "__main__":
    main()
