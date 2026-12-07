"""Stage a small reconstructed-CT pilot directly from an rclone remote."""

import argparse
from collections import deque
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess


def remote_join(root, relative):
    return root.rstrip("/") + ("" if root.endswith(":") else "/") + relative


def is_projection(name):
    normalized = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return normalized in {"projection", "projections"} or bool(
        re.search(r"\b(?:low|full) dose projections?\b", normalized))


def image_dose(name):
    normalized = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    match = re.search(r"\b(low|full) dose images?\b", normalized)
    return match.group(1) if match else None


def rclone_json(*arguments):
    flags = ["--contimeout", "10s", "--timeout", "60s", "--retries", "2", "--low-level-retries", "2"]
    if os.environ.get("LDCT_RCLONE_QUIET") == "1":
        flags += ["--log-level", "ERROR"]
    result = subprocess.run(["rclone", *arguments, *flags], check=True, text=True, stdout=subprocess.PIPE,
                            timeout=int(os.environ.get("LDCT_RCLONE_TIMEOUT", "180")))
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Direct remote dataset root, e.g. gdrive:LDCT_and_Projection_Data_Chest")
    parser.add_argument("--destination", default="~/raid/Clara/ldct_local")
    parser.add_argument("--series-limit", type=int, default=3)
    parser.add_argument("--patient-limit", type=int, help="Select one nonempty image folder per C### patient folder")
    parser.add_argument("--dose", choices=["low", "full", "all"], default="low")
    parser.add_argument("--max-directories", type=int, default=3000)
    parser.add_argument("--copy", action="store_true", help="Transfer the selected series; otherwise only write a plan")
    args = parser.parse_args()
    if not shutil.which("rclone"):
        parser.error("rclone is not installed or not on PATH")
    if args.source.startswith(("/", "~")) or ":" not in args.source:
        parser.error("Use a direct rclone remote path, not the mounted filesystem path")
    if args.series_limit < 1 or args.max_directories < 1:
        parser.error("series-limit and max-directories must be positive")
    if args.patient_limit is not None and args.patient_limit < 1:
        parser.error("patient-limit must be positive")
    destination = Path(args.destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    mount = subprocess.run(["findmnt", "-T", str(destination), "-n", "-o", "FSTYPE"],
                           text=True, capture_output=True, check=True)
    fs_type = mount.stdout.strip()
    if "fuse" in fs_type or "rclone" in fs_type:
        parser.error(f"Destination is on {fs_type}. Choose DGX disk storage, outside the Drive mount")
    print(f"Destination filesystem: {fs_type}; free={shutil.disk_usage(destination).free / 1024**3:.2f} GiB", flush=True)
    queue = deque([""])
    selected = []
    selected_patients = set()
    limit = args.patient_limit or args.series_limit
    visited = 0
    while queue and len(selected) < limit and visited < args.max_directories:
        relative = queue.popleft()
        current = args.source if not relative else remote_join(args.source, relative)
        visited += 1
        print(f"Listing directory {visited}: {relative or '.'}", flush=True)
        dose = image_dose(PurePosixPath(relative).name)
        if dose and (args.dose == "all" or dose == args.dose):
            patient = next((part.upper() for part in PurePosixPath(relative).parts if re.fullmatch(r"C\d{3}", part, re.I)), None)
            if args.patient_limit and (not patient or patient in selected_patients):
                continue
            size = rclone_json("size", current, "--json")
            if size["count"] and size["bytes"]:
                selected.append({"relative_path": relative, "source": current,
                                 "destination": str(destination / relative), "dose_hint": dose,
                                 "files": size["count"], "bytes": size["bytes"]})
                selected[-1]["patient_folder_hint"] = patient
                selected_patients.add(patient)
                print(f'Selected {len(selected)}/{limit}: {relative} ({size["bytes"]/1024**3:.2f} GiB)', flush=True)
            continue
        if dose:
            continue
        children = rclone_json("lsjson", current, "--dirs-only")
        for child in sorted(children, key=lambda item: item["Name"], reverse=True):
            if child.get("IsDir") and not is_projection(child["Name"]):
                if child["Name"] in {".", ".."} or "/" in child["Name"]:
                    raise ValueError(f'Unexpected directory name: {child["Name"]!r}')
                path = str(PurePosixPath(relative) / child["Name"])
                queue.appendleft(path)
    if not selected:
        raise SystemExit("No matching nonempty '*Low Dose Images*' folders found. Check source, dose and directory names; no image pixels were downloaded.")
    plan = {"source": args.source, "filesystem": fs_type, "directories_listed": visited,
            "planned_bytes": sum(s["bytes"] for s in selected), "series": selected}
    (destination / "staging_plan.json").write_text(json.dumps(plan, indent=2))
    print(f'Plan: {len(selected)} folders; total={plan["planned_bytes"]/1024**3:.2f} GiB', flush=True)
    if not args.copy:
        print("Plan only. Review staging_plan.json, then repeat with --copy.")
        return
    required = int(plan["planned_bytes"] * 1.1) + 1024**3
    if shutil.disk_usage(destination).free < required:
        raise SystemExit(f"Not enough destination space: conservative requirement {required/1024**3:.2f} GiB. This check includes the full selected set even on a rerun.")
    for index, item in enumerate(selected, 1):
        print(f'Transferring selected folder {index}/{len(selected)}: {item["relative_path"]}', flush=True)
        subprocess.run(["rclone", "copy", item["source"], item["destination"],
                        "--transfers", "8", "--checkers", "8", "--progress", "--stats", "5s"], check=True)
    print(f"Staging finished. Run the DICOM inventory with --root {destination}")


if __name__ == "__main__":
    main()
