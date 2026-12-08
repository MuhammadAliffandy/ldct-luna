"""Stage reconstructed CT from an rclone remote or an existing filesystem mount."""

import argparse
from collections import deque
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time


def local_source(source):
    return source.startswith(("/", "~", "./", "../"))


def checked_files(root):
    def failed(error):
        raise error
    for current, directories, names in os.walk(root, onerror=failed):
        for name in directories + names:
            if (Path(current) / name).is_symlink():
                raise ValueError(f"Symlink in source series: {Path(current) / name}")
        for name in sorted(names):
            path = Path(current) / name
            if not path.is_file():
                raise ValueError(f"Not a regular source file: {path}")
            yield path


def source_json(operation, source, *flags):
    if not local_source(source):
        return rclone_json(operation, source, *flags)
    root = Path(source).expanduser()
    if operation == "lsjson":
        with os.scandir(root) as entries:
            return [{"Name": entry.name, "IsDir": True} for entry in entries
                    if entry.is_dir(follow_symlinks=False)]
    if operation == "size":
        sizes = [path.stat().st_size for path in checked_files(root)]
        return {"count": len(sizes), "bytes": sum(sizes)}
    raise ValueError(f"Unsupported filesystem operation: {operation}")


def atomic_json(path, value):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def read_candidate(operation, source, callback, errors):
    for attempt in range(2):
        try:
            return callback()
        except (OSError, subprocess.SubprocessError) as error:
            if attempt == 0:
                print(f"Retrying {operation}: {source}: {error}", flush=True)
                time.sleep(1)
                continue
            errors.append({"operation": operation, "source": source, "error": str(error),
                           "errno": getattr(error, "errno", None), "attempts": 2})
            print(f"WARNING: skipped unreadable {operation}: {source}: {error}", flush=True)
    return None


def folder_details(source):
    name = PurePosixPath(source).name
    dose = image_dose(name)
    if dose:
        return {"dose_hint": dose, "classification": "folder name"}
    uid_match = re.fullmatch(r"(?:CT_)?(\d+(?:\.\d+)+)", name)
    if not local_source(source) or not uid_match:
        return {}
    import pydicom
    tags = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPClassUID",
            "Modality", "SeriesDescription", "ImageType", "Rows", "Columns"]
    samples = []
    with os.scandir(source) as entries:
        for entry in entries:
            if entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() not in {
                    ".json", ".csv", ".txt", ".log", ".zip", ".png", ".jpg", ".part", ".ldct-partial"}:
                samples.append(Path(entry.path))
                if len(samples) == 3:
                    break
    for path in samples:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
        except (pydicom.errors.InvalidDicomError, ValueError, EOFError):
            continue
        description = str(ds.get("SeriesDescription", ""))
        image_type = "\\".join(ds.get("ImageType", [])).upper()
        if (str(ds.get("Modality", "")) != "CT" or str(ds.get("SOPClassUID", "")) not in {
                "1.2.840.10008.5.1.4.1.1.2", "1.2.840.10008.5.1.4.1.1.2.1"}
                or "projection" in description.lower() or any(s in image_type for s in ("LOCALIZER", "SCOUT"))
                or int(ds.get("Rows", 0)) < 2 or int(ds.get("Columns", 0)) < 2):
            return {"rejected": "Header sample is not a reconstructed diagnostic CT image"}
        patient = str(ds.get("PatientID", "")).upper()
        study, uid = str(ds.get("StudyInstanceUID", "")), str(ds.get("SeriesInstanceUID", ""))
        hints = {p.upper() for p in Path(source).parts if re.fullmatch(r"C\d{3}", p, re.I)}
        parent = PurePosixPath(source).parent.name
        if (uid != uid_match.group(1) or not study or not re.fullmatch(r"C\d{3}", patient)
                or (hints and hints != {patient})
                or (re.fullmatch(r"\d+(?:\.\d+)+", parent) and parent != study)):
            return {"rejected": "Header patient/study/series does not agree with the UID folder layout"}
        return {"dose_hint": image_dose(description), "classification": "DICOM header sample",
                "patient_id": patient, "study_uid": study, "series_uid": uid,
                "description": description, "header_file": str(path)}
    return {"rejected": "No readable DICOM header in the sampled files"} if samples else {}


def copy_source(source, destination, expected_bytes):
    if not local_source(source):
        subprocess.run(["rclone", "copy", source, str(destination), "--transfers", "8",
                        "--checkers", "8", "--progress", "--stats", "5s"], check=True)
        return True
    root, destination = Path(source).expanduser(), Path(destination)
    completed = reused = 0
    last = 0
    for path in checked_files(root):
        target = destination / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        info = path.stat()
        if target.is_symlink():
            raise ValueError(f"Symlink at destination: {target}")
        partial = target.with_name(target.name + ".ldct-partial")
        if partial.is_symlink():
            raise ValueError(f"Symlink at temporary destination: {partial}")
        if target.exists() and target.stat().st_size == info.st_size and abs(target.stat().st_mtime-info.st_mtime) < 1:
            partial.unlink(missing_ok=True)
            completed += info.st_size
            reused += 1
            continue
        with path.open("rb") as incoming, partial.open("wb") as outgoing:
            while chunk := incoming.read(8*1024**2):
                outgoing.write(chunk)
                completed += len(chunk)
                if time.monotonic()-last >= 5:
                    print(f"Copy {100*completed/max(expected_bytes, 1):.1f}% | {completed/1024**3:.3f}/{expected_bytes/1024**3:.3f} GiB | {path.name}", flush=True)
                    last = time.monotonic()
        after = path.stat()
        if partial.stat().st_size != info.st_size or (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
            raise ValueError(f"Source changed or incomplete read: {path}")
        os.utime(partial, ns=(info.st_atime_ns, info.st_mtime_ns))
        partial.replace(target)
    if completed != expected_bytes:
        raise ValueError(f"Source listing changed: expected {expected_bytes} bytes, read/reused {completed}")
    print(f"Folder complete: 100% | {completed/1024**3:.3f} GiB; {reused} unchanged files reused", flush=True)
    return True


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
    parser.add_argument("--source", required=True, help="Rclone remote or absolute mounted dataset path")
    parser.add_argument("--destination", default="~/raid/Clara/ldct_local")
    parser.add_argument("--series-limit", type=int, default=3)
    parser.add_argument("--patient-limit", type=int, help="Select one nonempty image folder per C### patient folder")
    parser.add_argument("--dose", choices=["low", "full", "all"], default="low")
    parser.add_argument("--max-directories", type=int, default=3000)
    parser.add_argument("--copy", action="store_true", help="Transfer the selected series; otherwise only write a plan")
    args = parser.parse_args()
    mounted = local_source(args.source)
    if not mounted and not shutil.which("rclone"):
        parser.error("rclone is not installed or not on PATH")
    if mounted:
        args.source = str(Path(args.source).expanduser().resolve(strict=True))
    elif ":" not in args.source:
        parser.error("Use an rclone remote or absolute mounted filesystem path")
    if args.series_limit < 1 or args.max_directories < 1:
        parser.error("series-limit and max-directories must be positive")
    if args.patient_limit is not None and args.patient_limit < 1:
        parser.error("patient-limit must be positive")
    destination = Path(args.destination).expanduser().resolve()
    if mounted and (destination.is_relative_to(Path(args.source)) or Path(args.source).is_relative_to(destination)):
        parser.error("Source and destination directories must not overlap")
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
    errors, rejected = [], []
    def snapshot():
        atomic_json(destination / "discovery_status.json", {
            "source": args.source, "directories_listed": visited, "selected_count": len(selected),
            "target": limit, "target_reached": len(selected) >= limit,
            "pending_directories": len(queue), "directory_limit_reached": bool(queue and visited >= args.max_directories),
            "scan_complete_without_errors": not queue and not errors,
            "series": selected, "errors": errors, "rejected_candidates": rejected})
    snapshot()
    while queue and len(selected) < limit and visited < args.max_directories:
        relative = queue.popleft()
        current = args.source if not relative else remote_join(args.source, relative)
        visited += 1
        print(f"Listing directory {visited}: {relative or '.'}", flush=True)
        details = read_candidate("classify", current, lambda: folder_details(current), errors)
        if details is None:
            snapshot()
            continue
        if details.get("rejected"):
            rejected.append({"source": current, "reason": details["rejected"]})
            snapshot()
            continue
        dose = details.get("dose_hint")
        if details.get("classification") == "DICOM header sample" and not dose:
            rejected.append({"source": current, "reason": "CT header has no recognized low/full-dose image description",
                             "description": details.get("description", "")})
            snapshot()
            continue
        if dose and (args.dose == "all" or dose == args.dose):
            patient = details.get("patient_id") or next((part.upper() for part in PurePosixPath(relative).parts if re.fullmatch(r"C\d{3}", part, re.I)), None)
            if args.patient_limit and (not patient or patient in selected_patients):
                continue
            size = read_candidate("size", current, lambda: source_json("size", current, "--json"), errors)
            if size is None:
                snapshot()
                continue
            if size["count"] and size["bytes"]:
                selected.append({"relative_path": relative, "source": current,
                                 "destination": str(destination / relative), "dose_hint": dose,
                                 "files": size["count"], "bytes": size["bytes"]})
                selected[-1]["patient_folder_hint"] = patient
                selected[-1]["classification_metadata"] = details
                selected_patients.add(patient)
                print(f'Selected {len(selected)}/{limit}: {relative} ({size["bytes"]/1024**3:.2f} GiB)', flush=True)
                snapshot()
            continue
        if dose:
            continue
        children = read_candidate("list", current, lambda: source_json("lsjson", current, "--dirs-only"), errors)
        if children is None:
            snapshot()
            continue
        for child in sorted(children, key=lambda item: item["Name"], reverse=True):
            if child.get("IsDir") and not is_projection(child["Name"]):
                if child["Name"] in {".", ".."} or "/" in child["Name"]:
                    raise ValueError(f'Unexpected directory name: {child["Name"]!r}')
                path = str(PurePosixPath(relative) / child["Name"])
                queue.appendleft(path)
        if visited % 20 == 0:
            snapshot()
    snapshot()
    if not selected:
        raise SystemExit("No matching nonempty CT image candidates found. Inspect discovery_status.json for read errors/rejected headers; this does not establish that the source dataset is empty.")
    plan = {"source": args.source, "filesystem": fs_type, "directories_listed": visited,
            "planned_bytes": sum(s["bytes"] for s in selected), "series": selected, "discovery_errors": list(errors)}
    if mounted and (destination / "staging_plan.json").exists():
        previous = json.loads((destination / "staging_plan.json").read_text()).get("series", [])
        merged = {item["destination"]: item for item in previous}
        merged.update({item["destination"]: item for item in selected})
        plan["series"] = list(merged.values())
    atomic_json(destination / "staging_plan.json", plan)
    print(f'Plan: {len(selected)} folders; total={plan["planned_bytes"]/1024**3:.2f} GiB', flush=True)
    print(f"Discovery read errors: {len(errors)}; see discovery_status.json. Source completeness is unverified.", flush=True)
    if not args.copy:
        print("Plan only. Review staging_plan.json, then repeat with --copy.")
        return
    required = int(plan["planned_bytes"] * 1.1) + 1024**3
    if shutil.disk_usage(destination).free < required:
        raise SystemExit(f"Not enough destination space: conservative requirement {required/1024**3:.2f} GiB. This check includes the full selected set even on a rerun.")
    copy_failures = 0
    transfer_start = len(errors)
    for index, item in enumerate(selected, 1):
        print(f'Transferring selected folder {index}/{len(selected)}: {item["relative_path"]}', flush=True)
        outcome = read_candidate("copy", item["source"],
                                 lambda: copy_source(item["source"], item["destination"], item["bytes"]), errors)
        if outcome is None:
            copy_failures += 1
            snapshot()
    atomic_json(destination / "staging_plan.json", {**plan, "transfer_errors": errors[transfer_start:]})
    print(f"Copy attempts finished: {len(selected)-copy_failures}/{len(selected)} folders completed. Run inventory with --root {destination}")
    if copy_failures:
        raise SystemExit("Some source folders could not be copied. Inspect discovery_status.json; incomplete local series must remain excluded.")


if __name__ == "__main__":
    main()
