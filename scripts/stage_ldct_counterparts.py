"""Find full-dose image siblings for the LDCT pilot already staged locally."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_ldct_rclone import copy_source, image_dose, local_source, source_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=Path("~/raid/Clara/ldct_local"))
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--include-low", action="store_true", help="Copy each low/full candidate group together from a mounted source")
    args = parser.parse_args()
    local = args.local_root.expanduser().resolve()
    staging = json.loads((local / "staging_plan.json").read_text())
    if args.include_low and not local_source(staging["source"]):
        parser.error("--include-low requires a filesystem source")
    candidates = {}
    lows = []
    for low in staging["series"]:
        if low["dose_hint"] != "low":
            continue
        low_source = (str(Path(staging["source"]) / low["relative_path"])
                      if local_source(staging["source"]) else low["source"])
        lows.append({**low, "source": low_source})
        parent = low_source.rsplit("/", 1)[0]
        for child in source_json("lsjson", parent, "--dirs-only"):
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
            size = source_json("size", source, "--json")
            if size["count"] and size["bytes"]:
                candidates[source] = {"source": source, "destination": str(target),
                                      "bytes": size["bytes"], "files": size["count"]}
    plan = {"status": "candidates_only_pairing_requires_dicom_and_geometry_checks", "series": list(candidates.values())}
    if (local / "counterpart_plan.json").exists():
        previous = json.loads((local / "counterpart_plan.json").read_text()).get("series", [])
        merged = {item["destination"]: item for item in previous}
        merged.update({item["destination"]: item for item in candidates.values()})
        plan["series"] = list(merged.values())
    temporary_plan = local / "counterpart_plan.partial.json"
    temporary_plan.write_text(json.dumps(plan, indent=2))
    temporary_plan.replace(local / "counterpart_plan.json")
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
    copies = list(candidates.values())
    if args.include_low:
        copies = []
        for low in lows:
            siblings = [item for item in candidates.values()
                        if item["source"].rsplit("/", 1)[0] == low["source"].rsplit("/", 1)[0]]
            if siblings:
                copies.extend([low, *siblings])
    copies = list({item["destination"]: item for item in copies}.values())
    required = sum(s["bytes"] for s in copies) * 1.1 + 1024**3
    if shutil.disk_usage(local).free < required:
        raise ValueError(f"Need at least {required/1024**3:.2f} GiB free (conservative full-copy check)")
    for number, item in enumerate(copies, 1):
        print(f'Copying folder {number}/{len(copies)}: {item["source"]}', flush=True)
        copy_source(item["source"], item["destination"], item["bytes"])
    print("Full-dose candidates staged. Re-run inventory and convert --dose all before pairing.")


if __name__ == "__main__":
    main()
