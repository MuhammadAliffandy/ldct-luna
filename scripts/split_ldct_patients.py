"""Write a reproducible patient-level train/validation manifest from accepted pairs."""

import argparse
import csv
import json
from pathlib import Path
import random


def split_manifest(manifest, output, validation_patients=1, keep_train=(), seed=42):
    if manifest.resolve() == output.resolve():
        raise ValueError("Choose a separate output file to preserve the accepted-pair manifest")
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if not rows or not fields or "split" not in fields or any(not r.get("patient_id") for r in rows):
        raise ValueError("Need nonempty accepted pairs with patient_id and split columns")
    ids = sorted({r["patient_id"] for r in rows})
    keep_train = set(keep_train)
    if keep_train - set(ids):
        raise ValueError(f"Requested training patients are absent: {sorted(keep_train - set(ids))}")
    eligible = [patient for patient in ids if patient not in keep_train]
    if validation_patients < 1 or validation_patients >= len(ids) or validation_patients > len(eligible):
        raise ValueError("Need independent patients for both splits; review more pairs before splitting")
    random.Random(seed).shuffle(eligible)
    val = set(eligible[:validation_patients])
    for row in rows:
        row["split"] = "val" if row["patient_id"] in val else "train"
        for key in ("low_image", "full_image"):
            if key in row:
                path = Path(row[key]).expanduser()
                row[key] = str((path if path.is_absolute() else manifest.parent / path).resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {"manifest": str(output), "seed": seed, "train_patient_ids": sorted(set(ids) - val),
              "val_patient_ids": sorted(val), "train_pairs": sum(r["split"] == "train" for r in rows),
              "val_pairs": sum(r["split"] == "val" for r in rows),
              "note": "Pilot validation split; not an independent final test cohort. Train fresh weights for this split."}
    output.with_suffix(".split.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-patients", type=int, default=1)
    parser.add_argument("--keep-train-patient", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_manifest(args.manifest.expanduser().resolve(), args.output.expanduser().resolve(),
                   args.validation_patients, args.keep_train_patient, args.seed)
