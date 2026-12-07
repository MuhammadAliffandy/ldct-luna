"""Inventory, convert, and run prompted segmentation on DGX LDCT data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import pydicom

CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
CT_ENHANCED = "1.2.840.10008.5.1.4.1.1.2.1"
DEFAULT_ROOT = "~/raid/Clara/new_drive/LDCT_and_Projection_Data_Chest"


def is_projection_directory(name):
    normalized = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return normalized in {"projection", "projections"} or bool(
        re.search(r"\b(?:low|full) dose projections?\b", normalized)
    )


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def inventory(args):
    root = Path(args.root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset folder does not exist: {root}")
    if out == root or root in out.parents:
        raise SystemExit("Choose an output directory outside the source dataset.")
    out.mkdir(parents=True, exist_ok=True)
    series, labels, errors = {}, [], []
    processed = duplicate = directories = non_dicom = 0
    skipped_paths, symlink_paths = [], []
    tags = ["SeriesInstanceUID", "StudyInstanceUID", "PatientID", "Modality",
            "SOPClassUID", "SOPInstanceUID", "SeriesDescription", "ImageType",
            "Rows", "Columns", "NumberOfFrames", "ConvolutionKernel",
            "SliceThickness", "ImagePositionPatient", "ImageOrientationPatient", "FrameOfReferenceUID"]
    def walk_error(error):
        errors.append({"path": str(error.filename), "error": str(error)})

    for directory, dirs, files in os.walk(root, onerror=walk_error):
        directories += 1
        symlink_paths.extend(str(Path(directory) / d) for d in dirs
                             if (Path(directory) / d).is_symlink())
        if not args.include_projections:
            removed = [d for d in dirs if is_projection_directory(d)]
            skipped_paths.extend(str(Path(directory) / d) for d in removed)
            dirs[:] = [d for d in dirs if d not in removed]
        for name in files:
            path = Path(directory) / name
            lower = name.lower()
            if any(word in lower for word in ("mask", "label", "segmentation", "annotation")):
                labels.append(str(path))
            if path.suffix.lower() in {".csv", ".xlsx", ".xls", ".nii", ".gz", ".nrrd", ".mha", ".mhd", ".json", ".txt", ".log", ".zip", ".jpg", ".png", ".tcia"}:
                continue
            processed += 1
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
            except pydicom.errors.InvalidDicomError:
                non_dicom += 1
                continue
            except Exception as error:
                errors.append({"path": str(path), "error": str(error)})
                continue
            uid = str(ds.get("SeriesInstanceUID", ""))
            if not uid:
                continue
            sop = str(ds.get("SOPClassUID", ""))
            if sop == "1.2.840.10008.5.1.4.1.1.66.4":
                labels.append(str(path))
            description = str(ds.get("SeriesDescription", ""))
            image_type = "\\".join(ds.get("ImageType", []))
            reconstructed = (sop in {CT_STORAGE, CT_ENHANCED}
                             and "projection" not in description.lower()
                             and not any(s in image_type.upper() for s in ("LOCALIZER", "SCOUT")))
            row = series.setdefault(uid, {
                "series_uid": uid, "patient_id": str(ds.get("PatientID", "")),
                "study_uid": str(ds.get("StudyInstanceUID", "")),
                "frame_of_reference_uid": str(ds.get("FrameOfReferenceUID", "")),
                "description": description, "sop_class_uid": sop,
                "modality": str(ds.get("Modality", "")), "kernel": str(ds.get("ConvolutionKernel", "")),
                "slice_thickness": str(ds.get("SliceThickness", "")),
                "rows": int(ds.get("Rows", 0)), "columns": int(ds.get("Columns", 0)),
                "dose_hint": "unknown", "reconstructed_ct": reconstructed,
                "files": [], "sops": set(), "bytes": 0, "frames": 0,
            })
            instance = str(ds.get("SOPInstanceUID", ""))
            if instance and instance in row["sops"]:
                duplicate += 1
                continue
            row["sops"].add(instance)
            row["files"].append(str(path))
            row["bytes"] += path.stat().st_size
            row["frames"] += int(ds.get("NumberOfFrames", 1))
            if processed % 1000 == 0:
                print(f"Checked {processed:,} files; {len(series)} series", flush=True)
    rows = []
    for uid, row in sorted(series.items()):
        del row["sops"]
        desc = row["description"].lower()
        if "low dose" in desc or "low-dose" in desc:
            row["dose_hint"] = "low"
        elif "full dose" in desc or "full-dose" in desc:
            row["dose_hint"] = "full"
        row["file_count"] = len(row["files"])
        row["gib"] = round(row["bytes"] / 1024**3, 4)
        row["eligible"] = row["reconstructed_ct"] and row["frames"] > 1
        rows.append(row)
    (out / "inventory.json").write_text(json.dumps(rows, indent=2))
    fields = ["series_uid", "patient_id", "study_uid", "description", "modality", "sop_class_uid",
              "dose_hint", "kernel", "slice_thickness", "rows", "columns", "file_count", "frames", "gib", "eligible"]
    write_csv(out / "series.csv", rows, fields)
    (out / "label_candidates.txt").write_text("\n".join(sorted(set(labels))) + "\n")
    (out / "read_errors.json").write_text(json.dumps(errors, indent=2))
    (out / "skipped_projection_directories.txt").write_text("\n".join(skipped_paths))
    (out / "symlink_directories.txt").write_text("\n".join(symlink_paths))
    print(json.dumps({"source": str(root), "series": len(rows),
                      "directories_scanned": directories, "files_checked": processed,
                      "non_dicom_files": non_dicom,
                      "eligible_ct": sum(r["eligible"] for r in rows),
                      "unique_dicom_gib": round(sum(r["bytes"] for r in rows) / 1024**3, 2),
                      "duplicate_instances_skipped": duplicate, "projection_directories_skipped": len(skipped_paths),
                      "symlink_directories_not_followed": len(symlink_paths),
                      "label_candidates_unverified": len(set(labels)), "read_errors": len(errors),
                      "output": str(out)}, indent=2))
    if not rows:
        print("No DICOM series found. Check files_checked, read_errors.json, "
              "skipped_projection_directories.txt and symlink_directories.txt. "
              "This does not establish that the dataset is empty.", file=sys.stderr)


def convert(args):
    import numpy as np
    import SimpleITK as sitk

    out = Path(args.output).expanduser().resolve()
    rows = json.loads((out / "inventory.json").read_text())
    selected = [r for r in rows if r["eligible"] and (args.dose == "all" or r["dose_hint"] == args.dose)]
    selected = selected[:args.limit] if args.limit else selected
    images = out / "images"
    images.mkdir(exist_ok=True)
    manifest, failures = [], []
    for i, row in enumerate(selected, 1):
        path = images / f'{row["series_uid"]}.nii.gz'
        try:
            if row["sop_class_uid"] != CT_STORAGE:
                raise ValueError("Enhanced CT needs a separate frame geometry review; not converted automatically")
            slices = []
            for filename in row["files"]:
                ds = pydicom.dcmread(filename, stop_before_pixels=True,
                                     specific_tags=["ImagePositionPatient", "ImageOrientationPatient"])
                orientation = np.array(ds.ImageOrientationPatient, dtype=float)
                normal = np.cross(orientation[:3], orientation[3:])
                if slices and not np.allclose(orientation, slices[0][2], atol=1e-4):
                    raise ValueError("Inconsistent slice orientation")
                slices.append((float(np.dot(ds.ImagePositionPatient, normal)), filename, orientation))
            slices.sort(key=lambda s: s[0])
            steps = np.diff([s[0] for s in slices])
            if len(steps) == 0 or np.min(steps) <= 1e-4:
                raise ValueError("Too few slices or duplicate positions")
            if not np.allclose(steps, np.median(steps), rtol=0.05, atol=0.05):
                raise ValueError("Irregular slice spacing or missing slices; review before training")
            if not path.exists():
                reader = sitk.ImageSeriesReader()
                reader.SetFileNames([s[1] for s in slices])
                image = reader.Execute()
                temp = images / f'{row["series_uid"]}.partial.nii.gz'
                sitk.WriteImage(image, str(temp), True)
                temp.replace(path)
            patient = row["patient_id"]
            # All studies/dose variants of one patient stay in the same split.
            split = "val" if patient and int(hashlib.sha256(patient.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
            manifest.append({"patient_id": patient, "series_uid": row["series_uid"], "dose_hint": row["dose_hint"],
                             "image": str(path), "label": "", "split": split})
            print(f"[{i}/{len(selected)}] {path.name}", flush=True)
        except Exception as error:
            failures.append({"series_uid": row["series_uid"], "error": str(error)})
            print(f'Skipped {row["series_uid"]}: {error}', flush=True)
    manifest_path = out / "training_manifest_template.csv"
    write_csv(manifest_path, manifest, ["patient_id", "series_uid", "dose_hint", "image", "label", "split"])
    (out / "conversion_errors.json").write_text(json.dumps(failures, indent=2))
    print(f"Converted {len(manifest)}; skipped {len(failures)}. Fill labels in a COPY of {manifest_path}.")


def infer(args):
    import numpy as np
    import SimpleITK as sitk

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.services.sam_med3d_engine import SAMMed3DEngine

    image = sitk.ReadImage(str(Path(args.image).expanduser()))
    engine = SAMMed3DEngine(Path(args.checkpoint).expanduser())
    mask = engine.segment(image, tuple(args.point))
    label = sitk.GetImageFromArray(mask.astype(np.uint8))
    label.CopyInformation(image)
    target = Path(args.mask_output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(label, str(target), True)
    print(f"Prediction for review (not an expert label): {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("inventory")
    scan.add_argument("--root", default=DEFAULT_ROOT)
    scan.add_argument("--output", default="~/raid/Clara/ldct_work")
    scan.add_argument("--include-projections", action="store_true")
    scan.set_defaults(func=inventory)
    prepare = sub.add_parser("convert")
    prepare.add_argument("--output", default="~/raid/Clara/ldct_work")
    prepare.add_argument("--dose", choices=["low", "full", "all"], default="low")
    prepare.add_argument("--limit", type=int, default=5)
    prepare.set_defaults(func=convert)
    predict = sub.add_parser("infer")
    predict.add_argument("--image", required=True)
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--point", nargs=3, type=int, required=True, metavar=("Z", "Y", "X"))
    predict.add_argument("--mask-output", required=True)
    predict.set_defaults(func=infer)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
