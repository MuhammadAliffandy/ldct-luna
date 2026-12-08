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


def copy_source(source, destination, expected_bytes):
    if not local_source(source):
        subprocess.run(["rclone", "copy", source, str(destination), "--transfers", "8",
                        "--checkers", "8", "--progress", "--stats", "5s"], check=True)
        return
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
            size = source_json("size", current, "--json")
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
        children = source_json("lsjson", current, "--dirs-only")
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
    if mounted and (destination / "staging_plan.json").exists():
        previous = json.loads((destination / "staging_plan.json").read_text()).get("series", [])
        merged = {item["destination"]: item for item in previous}
        merged.update({item["destination"]: item for item in selected})
        plan["series"] = list(merged.values())
    temporary_plan = destination / "staging_plan.partial.json"
    temporary_plan.write_text(json.dumps(plan, indent=2))
    temporary_plan.replace(destination / "staging_plan.json")
    print(f'Plan: {len(selected)} folders; total={plan["planned_bytes"]/1024**3:.2f} GiB', flush=True)
    if not args.copy:
        print("Plan only. Review staging_plan.json, then repeat with --copy.")
        return
    required = int(plan["planned_bytes"] * 1.1) + 1024**3
    if shutil.disk_usage(destination).free < required:
        raise SystemExit(f"Not enough destination space: conservative requirement {required/1024**3:.2f} GiB. This check includes the full selected set even on a rerun.")
    for index, item in enumerate(selected, 1):
        print(f'Transferring selected folder {index}/{len(selected)}: {item["relative_path"]}', flush=True)
        copy_source(item["source"], item["destination"], item["bytes"])
    print(f"Staging finished. Run the DICOM inventory with --root {destination}")


if __name__ == "__main__":
    main()
