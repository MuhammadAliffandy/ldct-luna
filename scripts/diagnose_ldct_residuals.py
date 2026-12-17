"""Break down held-out validation errors using saved LDCT predictions on CPU."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_ldct_run import check_geometry, digest


REGIONS = ("reference_le_minus950", "low_gradient", "mid_gradient", "high_gradient")
METHODS = ("input", "baseline", "hard_patches")


def read_cases(report_path):
    report = json.loads(report_path.read_text())
    if report.get("failures") or report.get("completed_cases") != 8:
        raise ValueError(f"Expected eight completed validation cases in {report_path}")
    indexed = {}
    for case in report["cases"]:
        key = (case["patient_id"], case["low_uid"])
        if case["split"] != "val" or key in indexed:
            raise ValueError(f"Expected distinct validation pairs in {report_path}")
        indexed[key] = case
    if len(indexed) != 8 or len({patient for patient, _ in indexed}) != 8:
        raise ValueError(f"Expected one pair per validation patient in {report_path}")
    return report, indexed


def analyze_pair(baseline, candidate):
    base_files, new_files = baseline["files"], candidate["files"]
    for key in ("input", "reference"):
        if base_files[key]["sha256"] != new_files[key]["sha256"]:
            raise ValueError(f"{key} differs for {baseline['patient_id']}")
    files = [base_files["input"], base_files["denoised"], new_files["denoised"], base_files["reference"]]
    images = []
    for item in files:
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"File changed since evaluation: {path}")
        images.append(sitk.ReadImage(str(path)))
    for img in images:
        check_geometry(images[-1], img)
    arrays = [sitk.GetArrayViewFromImage(img) for img in images]
    reference = arrays[-1]
    spacing = images[-1].GetSpacing()[::-1]
    if min(reference.shape) < 2:
        raise ValueError("Gradient analysis requires at least two voxels along each axis")

    counts = np.zeros(len(REGIONS), dtype=np.int64)
    abs_sums = np.zeros((len(REGIONS), len(METHODS)), dtype=np.float64)
    signed_sums = np.zeros_like(abs_sums)
    for z in range(0, len(reference), 8):
        stop = min(z + 8, len(reference))
        halo_start, halo_stop = max(0, z - 1), min(len(reference), stop + 1)
        halo = reference[halo_start:halo_stop].astype(np.float32)
        core = slice(z - halo_start, stop - halo_start)
        gradient_sq = np.zeros_like(halo[core])
        for axis, step in enumerate(spacing):
            gradient = np.gradient(halo, step, axis=axis)[core]
            gradient_sq += np.square(gradient)
        region = np.select(
            [halo[core] <= -950, gradient_sq < 25**2, gradient_sq < 100**2],
            [0, 1, 2], default=3,
        ).ravel()
        counts += np.bincount(region, minlength=len(REGIONS))
        target = np.clip(reference[z:stop].astype(np.float64), -1000, 1000)
        for i, volume in enumerate(arrays[:-1]):
            error = (np.clip(volume[z:stop].astype(np.float64), -1000, 1000) - target).ravel()
            abs_sums[:, i] += np.bincount(region, weights=np.abs(error), minlength=len(REGIONS))
            signed_sums[:, i] += np.bincount(region, weights=error, minlength=len(REGIONS))

    total = int(counts.sum())
    expected = (
        baseline["metrics"]["all_voxels"]["input"]["mae_hu"],
        baseline["metrics"]["all_voxels"]["denoised"]["mae_hu"],
        candidate["metrics"]["all_voxels"]["denoised"]["mae_hu"],
    )
    if not np.allclose(abs_sums.sum(axis=0) / total, expected, rtol=0, atol=0.001):
        raise ValueError(f"Recorded MAE was not reproduced for {baseline['patient_id']}")
    return {
        "patient_id": baseline["patient_id"],
        "regions": {
            label: {
                "voxels": int(counts[j]),
                "voxel_fraction": float(counts[j] / total),
                "methods": {
                    method: {
                        "mae_hu": float(abs_sums[j, i] / counts[j]) if counts[j] else None,
                        "bias_hu": float(signed_sums[j, i] / counts[j]) if counts[j] else None,
                        "contribution_to_volume_mae_hu": float(abs_sums[j, i] / total),
                    }
                    for i, method in enumerate(METHODS)
                },
            } for j, label in enumerate(REGIONS)
        },
    }


def aggregate(cases):
    result = {}
    for region in REGIONS:
        result[region] = {}
        for method in METHODS:
            records = [case["regions"][region]["methods"][method] for case in cases]
            summary = {}
            for key in ("mae_hu", "bias_hu", "contribution_to_volume_mae_hu"):
                values = [record[key] for record in records if record[key] is not None]
                summary[key] = float(np.mean(values)) if values else None
            result[region][method] = summary
    return result


def print_summary(title, regions):
    print(f"\n{title}. Contribution to whole-volume MAE in HU.")
    print(f"{'Region':<23} {'LDCT':>9} {'L1':>9} {'Hard patches':>14} {'Delta vs L1':>13}")
    for region in REGIONS:
        raw, old, new = (
            regions[region][method]["contribution_to_volume_mae_hu"] for method in METHODS
        )
        print(f"{region:<23} {raw:9.2f} {old:9.2f} {new:14.2f} {new - old:+13.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="Completed hard-patches comparison directory")
    args = parser.parse_args()
    job = args.job.resolve(strict=True)
    target = job / "residual_diagnosis.json"
    if target.exists():
        raise SystemExit(f"Diagnosis already exists: {target}")
    baseline, old_cases = read_cases(job / "baseline_eval/evaluation_report.json")
    candidate, new_cases = read_cases(job / "candidate_eval/evaluation_report.json")
    for key in ("manifest_sha256", "protocol"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Mismatched {key} between evaluations")
    if old_cases.keys() != new_cases.keys():
        raise ValueError("Baseline and candidate cases differ")
    cases = []
    for index, key in enumerate(sorted(old_cases), 1):
        print(f"Analyzing {key[0]} ({index}/{len(old_cases)})", flush=True)
        cases.append(analyze_pair(old_cases[key], new_cases[key]))
    means = aggregate(cases)
    report = {
        "protocol": {
            "region": "Reference <= -950 HU, then gradient magnitude groups for reference > -950 HU",
            "gradient": "Native-grid, unsmoothed reference finite differences in HU/mm",
            "gradient_thresholds_hu_per_mm": [25, 100],
            "error_window_hu": [-1000, 1000],
            "contribution": "Sum of absolute error in region divided by all voxels in that patient's volume",
            "aggregation": "Equal-weight mean per patient; regional contributions sum to whole-volume MAE",
        },
        "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
        "candidate_checkpoint_sha256": candidate["checkpoint_sha256"],
        "cases": cases,
        "patient_means": means,
    }
    with target.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print_summary("Mean across validation patients", means)
    for case in cases:
        if case["patient_id"] in {"C030", "C280"}:
            print_summary(case["patient_id"], {key: value["methods"] for key, value in case["regions"].items()})
    print(f"\nReport: {target}")


if __name__ == "__main__":
    main()
