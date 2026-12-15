#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
data_root="${LDCT_FULL_DATA_ROOT:-$HOME/raid/Clara/ldct_full_dataset_v1}"
manifest="$data_root/04_MANIFESTS/draft_split_v2/trainval_manifest.csv"

[[ -x "$ldct_python" ]] || { echo "CPython environment not found: $ldct_python" >&2; exit 1; }
[[ -f "$manifest" ]] || { echo "Train/validation manifest not found: $manifest" >&2; exit 1; }

"$ldct_python" - "$manifest" <<'PY'
import csv
import sys
from pathlib import Path
import SimpleITK as sitk

manifest = Path(sys.argv[1]).expanduser().resolve(strict=True)
with manifest.open(newline="") as handle:
    reader = csv.DictReader(handle)
    fields = set(reader.fieldnames or [])
    required = {"patient_id", "split", "low_image", "full_image"}
    missing = required - fields
    if missing:
        raise SystemExit(f"Manifest missing columns: {', '.join(sorted(missing))}")
    rows = list(reader)

if not rows:
    raise SystemExit("Manifest has no rows")
if any(row["split"] not in {"train", "val"} for row in rows):
    raise SystemExit("Trainval manifest must contain only train/val rows. Keep test patients out.")

patient_split = {}
for row in rows:
    patient = row["patient_id"].strip()
    if not patient:
        raise SystemExit("Manifest has an empty patient_id")
    old_split = patient_split.setdefault(patient, row["split"])
    if old_split != row["split"]:
        raise SystemExit(f"Patient {patient} leaks across train/val")

counts = {split: len({p for p, assigned in patient_split.items() if assigned == split}) for split in ("train", "val")}
if counts != {"train": 35, "val": 8}:
    raise SystemExit(f"Expected 35 train + 8 val patients; found {counts}")

def header(path_text):
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = manifest.parent / path
    path = path.resolve(strict=True)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    if reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1:
        raise SystemExit(f"Expected scalar 3D NIfTI: {path}")
    return path, (reader.GetSize(), reader.GetSpacing(), reader.GetOrigin(), reader.GetDirection())

for row in rows:
    low_path, low_geometry = header(row["low_image"])
    full_path, full_geometry = header(row["full_image"])
    if low_path == full_path:
        raise SystemExit(f"Low/full paths are identical for patient {row['patient_id']}")
    if low_geometry[0] != full_geometry[0] or any(
        any(abs(a - b) > 1e-4 for a, b in zip(left, right))
        for left, right in zip(low_geometry[1:], full_geometry[1:])
    ):
        raise SystemExit(f"Low/full geometry mismatch for patient {row['patient_id']}")

print(f"Manifest preflight passed: {counts['train']} train patients, {counts['val']} validation patients, {len(rows)} pairs")
print("All referenced low/full 3D volumes exist and have matching geometry.")
print("Test split was not read or included in this training manifest.")
PY

export LDCT_PYTHON="$ldct_python"
export LDCT_WORK_ROOT="${LDCT_WORK_ROOT:-$HOME/raid/Clara/ldct_work}"

bash "$repo_root/scripts/start_ldct_overnight.sh" \
  --existing-manifest "$manifest" \
  --gpu "${LDCT_GPU:-auto}" \
  --hours "${LDCT_TUNING_HOURS:-6}" \
  --epochs "${LDCT_EPOCHS:-100}" \
  --steps "${LDCT_STEPS_PER_EPOCH:-200}" \
  --lr "${LDCT_LR:-1e-4}" \
  --patch "${LDCT_PATCH_Z:-64}" "${LDCT_PATCH_Y:-128}" "${LDCT_PATCH_X:-128}" \
  --patches-per-pair "${LDCT_PATCHES_PER_PAIR:-8}"
