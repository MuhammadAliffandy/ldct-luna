"""Find full-dose image siblings for the LDCT pilot already staged locally."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_ldct_rclone import atomic_json, copy_source, folder_details, local_source, read_candidate, source_json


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
    errors, unmatched, copied = [], [], []
    def snapshot():
        atomic_json(local / "counterpart_status.json", {
            "errors": errors, "unmatched_low_candidates": unmatched,
            "candidate_full_folders": len(candidates), "copied_folders": copied})
    snapshot()
    for low in staging["series"]:
        if low["dose_hint"] != "low":
            continue
        low_source = low["source"]
        if args.include_low and not local_source(low_source):
            unmatched.append({"source": low_source, "reason": "Legacy remote entry retained locally; not accessed in mount mode"})
            snapshot()
            continue
        lows.append({**low, "source": low_source})
        parent = low_source.rsplit("/", 1)[0]
        children = read_candidate("list", parent, lambda: source_json("lsjson", parent, "--dirs-only"), errors)
        if children is None:
            snapshot()
            continue
        found = False
        for child in children:
            name = child["Name"]
            if not child.get("IsDir"):
                continue
            if name in {".", ".."} or "/" in name:
                raise ValueError("Invalid series folder name")
            relative = PurePosixPath(low["relative_path"]).parent / name
            target = (local / str(relative)).resolve()
            if not target.is_relative_to(local):
                raise ValueError("Destination escapes the local dataset root")
            source = parent + "/" + name
            details = read_candidate("classify", source, lambda: folder_details(source), errors)
            if details is None or details.get("dose_hint") != "full":
                continue
            low_metadata = low.get("classification_metadata", {})
            if any(low_metadata.get(key) and details.get(key) and low_metadata[key] != details[key]
                   for key in ("patient_id", "study_uid")):
                continue
            size = read_candidate("size", source, lambda: source_json("size", source, "--json"), errors)
            if size is None:
                continue
            if size["count"] and size["bytes"]:
                candidates[source] = {"source": source, "destination": str(target),
                                      "bytes": size["bytes"], "files": size["count"],
                                      "classification_metadata": details}
                found = True
        if not found:
            unmatched.append({"source": low_source, "reason": "No readable nonempty full-dose sibling candidate in the same study folder"})
        snapshot()
    plan = {"status": "candidates_only_pairing_requires_dicom_and_geometry_checks", "series": list(candidates.values())}
    if (local / "counterpart_plan.json").exists():
        previous = json.loads((local / "counterpart_plan.json").read_text()).get("series", [])
        merged = {item["destination"]: item for item in previous}
        merged.update({item["destination"]: item for item in candidates.values()})
        plan["series"] = list(merged.values())
    atomic_json(local / "counterpart_plan.json", plan)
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
    copy_failures = 0
    for number, item in enumerate(copies, 1):
        print(f'Copying folder {number}/{len(copies)}: {item["source"]}', flush=True)
        if read_candidate("copy", item["source"], lambda: copy_source(item["source"], item["destination"], item["bytes"]), errors):
            copied.append(item["destination"])
        else:
            copy_failures += 1
        snapshot()
    print(f"Copy attempts finished: {len(copied)}/{len(copies)} folders completed. Re-run inventory and convert --dose all before pairing.")
    if copy_failures:
        raise SystemExit("Some copies failed; inspect counterpart_status.json and exclude incomplete local series.")


if __name__ == "__main__":
    main()
