"""Match reconstructed low/full-dose volumes using metadata and physical grids."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def match_reason(low, full, image_low, image_full):
    if not low.get("patient_id") or low["patient_id"] != full.get("patient_id"):
        return "different or missing patient ID"
    if not low.get("study_uid") or low["study_uid"] != full.get("study_uid"):
        return "different or missing study UID; acquisition relationship needs review"
    for key in ("frame_of_reference_uid", "kernel", "slice_thickness"):
        if not low.get(key) or not full.get(key):
            return f"missing {key}; metadata review required"
        if str(low[key]).strip() != str(full[key]).strip():
            return f"different {key}"
    if image_low.GetSize() != image_full.GetSize():
        return "different volume size"
    for getter in ("GetSpacing", "GetOrigin", "GetDirection"):
        if not np.allclose(getattr(image_low, getter)(), getattr(image_full, getter)(), rtol=0, atol=1e-4):
            return f"different {getter}; registration review required"
    return ""


def prepare(work):
    inventory = json.loads((work / "inventory.json").read_text())
    images = work / "images"
    lows = [r for r in inventory if r["eligible"] and r["dose_hint"] == "low"]
    fulls = [r for r in inventory if r["eligible"] and r["dose_hint"] == "full"]
    pairs, review = [], []
    for low in lows:
        low_path = images / f'{low["series_uid"]}.nii.gz'
        if not low_path.exists():
            review.append({"low_uid": low["series_uid"], "reason": "low-dose volume not converted"})
            continue
        a = sitk.ReadImage(str(low_path))
        matches = []
        for full in fulls:
            if full.get("patient_id") != low.get("patient_id"):
                continue
            full_path = images / f'{full["series_uid"]}.nii.gz'
            reason = "full-dose volume not converted"
            if full_path.exists():
                b = sitk.ReadImage(str(full_path))
                reason = match_reason(low, full, a, b)
            if reason:
                review.append({"low_uid": low["series_uid"], "full_uid": full["series_uid"], "reason": reason})
            else:
                matches.append((full, full_path))
        if len(matches) != 1:
            review.append({"low_uid": low["series_uid"], "reason": f"expected one unambiguous matching target; found {len(matches)}"})
            continue
        full, full_path = matches[0]
        split = "val" if int(hashlib.sha256(low["patient_id"].encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
        pairs.append({"patient_id": low["patient_id"], "low_uid": low["series_uid"], "full_uid": full["series_uid"],
                      "low_image": str(low_path), "full_image": str(full_path), "split": split})
    with (work / "denoising_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "low_uid", "full_uid", "low_image", "full_image", "split"])
        writer.writeheader()
        writer.writerows(pairs)
    (work / "pairing_review.json").write_text(json.dumps(review, indent=2))
    summary = {"matched_pairs": len(pairs), "patients": len({r["patient_id"] for r in pairs}),
               "train_pairs": sum(r["split"] == "train" for r in pairs), "val_pairs": sum(r["split"] == "val" for r in pairs),
               "review_items": len(review), "manifest": str(work / "denoising_pairs.csv"),
               "task": "paired 3D denoising, low-dose input / full-dose reference",
               "note": "Metadata/grid agreement is necessary; review image correspondence before interpreting training results."}
    (work / "denoising_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("~/raid/Clara/ldct_work"))
    args = parser.parse_args()
    if not prepare(args.work_dir.expanduser().resolve()):
        raise SystemExit("No verified candidate pair. Read pairing_review.json; do not start paired training.")
