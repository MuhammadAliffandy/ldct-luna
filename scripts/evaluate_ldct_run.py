"""Evaluate a frozen LDCT checkpoint on native-grid validation or test volumes."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8*1024**2), b""):
            value.update(block)
    return value.hexdigest()


def file_signature(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def check_geometry(reference, candidate):
    if candidate.GetDimension() != 3 or candidate.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D volume")
    if reference.GetSize() != candidate.GetSize() or any(
            not np.allclose(getattr(reference, key)(), getattr(candidate, key)(), rtol=0, atol=1e-4)
            for key in ("GetSpacing", "GetOrigin", "GetDirection")):
        raise ValueError("Native geometry mismatch; evaluator does not register or resample volumes")


def volume_metrics(source, prediction, reference, chunk_depth=8):
    if source.ndim != 3 or min(source.shape) < 1 or source.shape != prediction.shape or source.shape != reference.shape:
        raise ValueError("Expected three same-shaped scalar 3D arrays")
    totals = {region: {name: np.zeros(4, dtype=np.float64) for name in ("input", "denoised")}
              for region in ("all_voxels", "reference_gt_minus950_hu")}
    change_sum, change_max, changed_voxels = 0.0, 0.0, 0
    outside = {name: 0 for name in ("input", "denoised", "reference")}
    for z in range(0, source.shape[0], chunk_depth):
        block = slice(z, z+chunk_depth)
        raw = {"input": source[block], "denoised": prediction[block], "reference": reference[block]}
        for name, array in raw.items():
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite HU values in {name}")
            outside[name] += int(np.count_nonzero((array < -1000) | (array > 1000)))
        clipped = {name: np.clip(array.astype(np.float64), -1000, 1000) for name, array in raw.items()}
        change = np.abs(clipped["denoised"]-clipped["input"])
        change_sum += float(change.sum())
        change_max = max(change_max, float(change.max()))
        changed_voxels += int(np.count_nonzero(change > 1e-3))
        masks = {"all_voxels": None, "reference_gt_minus950_hu": raw["reference"] > -950}
        for name in ("input", "denoised"):
            error = clipped[name]-clipped["reference"]
            for region, mask in masks.items():
                values = error if mask is None else error[mask]
                totals[region][name] += [values.size, np.abs(values).sum(),
                                        np.square(values).sum(), values.sum()]
    result = {}
    for region, models in totals.items():
        result[region] = {}
        for name, (count, absolute, squared, signed) in models.items():
            mse = squared/count if count else None
            result[region][name] = {"voxels": int(count),
                "mae_hu": float(absolute/count) if count else None,
                "rmse_hu": math.sqrt(mse) if count else None,
                "bias_hu": float(signed/count) if count else None,
                "psnr_db": 10*math.log10(2000**2/mse) if mse else None,
                "exact_match_in_window": bool(count and mse == 0)}
        a, b = result[region]["input"], result[region]["denoised"]
        reduction = a["mae_hu"]-b["mae_hu"] if a["voxels"] else None
        result[region]["mae_reduction_hu"] = reduction
        result[region]["mae_reduction_percent"] = 100*reduction/a["mae_hu"] if a["mae_hu"] else None
        result[region]["psnr_gain_db"] = b["psnr_db"]-a["psnr_db"] if a["psnr_db"] is not None and b["psnr_db"] is not None else None
    result["output_change_from_input"] = {
        "mae_hu_in_window": change_sum/source.size,
        "max_abs_hu_in_window": change_max,
        "fraction_voxels_changed_above_0_001_hu": changed_voxels/source.size,
        "same_as_input_within_0_001_hu": changed_voxels == 0}
    result["outside_window_voxels"] = outside
    return result


def preview(source, prediction, reference, spacing, target, window):
    planes = [(0, int((source.shape[0]-1)*fraction)) for fraction in (0.25, 0.5, 0.75)]
    planes += [(1, source.shape[1]//2), (2, source.shape[2]//2)]
    canvas = Image.new("RGB", (1280, 350*len(planes)), "black")
    draw = ImageDraw.Draw(canvas)
    for row, (axis, index) in enumerate(planes):
        a, b, c = [np.take(volume, index, axis=axis).astype(np.float32)
                   for volume in (source, prediction, reference)]
        panels = [np.clip((volume-window[0])/(window[1]-window[0]), 0, 1)*255 for volume in (a, b, c)]
        panels.append(np.clip(np.abs(b-c)/200, 0, 1)*255)
        plane_spacing = np.delete(np.asarray(spacing)[::-1], axis)
        for column, (label, panel) in enumerate(zip(("LDCT input", "Denoised", "Full-dose reference", "Abs error 0-200 HU"), panels)):
            physical = np.asarray(panel.shape)*plane_spacing
            size = np.maximum(1, np.rint(physical[::-1]/physical.max()*320)).astype(int)
            tile = Image.fromarray(panel.astype(np.uint8)).convert("RGB").resize(tuple(size))
            canvas.paste(tile, (320*column, 350*row+28))
            draw.text((320*column+3, 350*row+4), f"{'ZYX'[axis]}={index} {label}", fill="white")
    canvas.save(target)


def patient_means(cases):
    result = {}
    for region in ("all_voxels", "reference_gt_minus950_hu"):
        result[region] = {}
        for model in ("input", "denoised"):
            result[region][model] = {}
            for metric in ("mae_hu", "rmse_hu", "psnr_db", "bias_hu"):
                by_patient = defaultdict(list)
                for case in cases:
                    value = case["metrics"][region][model][metric]
                    if value is not None:
                        by_patient[case["patient_id"]].append(value)
                values = [float(np.mean(items)) for items in by_patient.values()]
                result[region][model][metric] = {"mean": float(np.mean(values)) if values else None,
                                                "patients_with_finite_metric": len(values)}
    return result


def cached_prediction(run, row, checkpoint, checkpoint_epoch, manifest, patch=(64, 128, 128)):
    folder = run / "predictions"
    prediction, report_path = folder / "denoised.nii.gz", folder / "metrics.json"
    if not prediction.is_file() or not report_path.is_file():
        return None
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        return None
    if (report.get("patient_id") != row["patient_id"] or report.get("low_uid") != row["low_uid"]
            or report.get("checkpoint_epoch") != checkpoint_epoch
            or report.get("patch_zyx") != list(patch)
            or report.get("overlap") != 0.5
            or Path(report.get("checkpoint", "")).resolve() != checkpoint.resolve()
            or Path(report.get("manifest", "")).resolve() != manifest.resolve()
            or checkpoint.stat().st_mtime_ns > report_path.stat().st_mtime_ns
            or prediction.stat().st_mtime_ns > report_path.stat().st_mtime_ns):
        return None
    if any(Path(row[key]).stat().st_mtime_ns > report_path.stat().st_mtime_ns for key in ("low_image", "full_image")):
        return None
    return prediction


def evaluate_run(args):
    import torch
    from train_ldct_denoising import ARCHITECTURE_WIDTHS, read_pairs
    run = args.run_dir.expanduser().resolve(strict=True)
    manifest, checkpoint = run / "training_manifest.csv", run / "model/best.pth"
    rows, _ = read_pairs(manifest, smoke=True)
    selected = [row for row in rows if row["split"] == "val"]
    if not selected:
        raise ValueError("Frozen run has no validation cases; do not report training cases as validation")
    checkpoint_signature = file_signature(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    fingerprint = hashlib.sha256(json.dumps(sorted(rows, key=lambda r: (r.get("low_uid", ""), r["low_image"])), sort_keys=True).encode()).hexdigest()
    if state.get("manifest_fingerprint") != fingerprint or state.get("smoke_test") is not False:
        raise ValueError("Checkpoint is not bound to this non-smoke train/validation manifest")
    if state.get("architecture") not in ARCHITECTURE_WIDTHS or state.get("normalization") != "HU_clip_1000_div_1000":
        raise ValueError("Unsupported checkpoint architecture/normalization")
    if not state.get("epoch_complete") or not state.get("validation_complete"):
        raise ValueError("Expected a checkpoint with a completed epoch and validation")
    if args.expected_epoch is not None and state["epoch"] != args.expected_epoch:
        raise ValueError(f"Expected checkpoint epoch {args.expected_epoch}, found {state['epoch']}")
    test_mode = args.test_manifest is not None
    inference_manifest = manifest
    if test_mode:
        inference_manifest = args.test_manifest.expanduser().resolve(strict=True)
        selected, _ = read_pairs(inference_manifest, smoke=True, test_only=True)
        ids = lambda cohort: {row["patient_id"].strip().casefold() for row in cohort}
        paths = lambda cohort: {Path(row[key]).resolve() for row in cohort for key in ("low_image", "full_image")}
        uids = lambda cohort: {row[key] for row in cohort for key in ("low_uid", "full_uid") if row.get(key)}
        if len(selected) != 7 or len(ids(selected)) != 7 or len(paths(selected)) != 14:
            raise ValueError("Expected one distinct pair per patient for seven test patients")
        if len({row.get("low_uid") for row in selected if row.get("low_uid")}) != 7:
            raise ValueError("Expected seven distinct test low_uid values")
        if ids(selected) & ids(rows) or paths(selected) & paths(rows) or uids(selected) & uids(rows):
            raise ValueError("Test cohort overlaps the frozen train/validation manifest")
    inference_manifest_hash = digest(inference_manifest)
    output = args.output.expanduser().resolve() if args.output else run / "evaluations" / (
        datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    if output == run or any(output.is_relative_to(Path(row[key]).resolve().parent) for row in rows + selected for key in ("low_image", "full_image")):
        raise ValueError("Evaluation output must be separate from the run root and source image folders")
    output.mkdir(parents=True, exist_ok=args.resume_output)
    prior_report = output / "evaluation_report.json"
    prior = json.loads(prior_report.read_text()) if args.resume_output and prior_report.exists() else None
    (output / "training_manifest.csv").write_bytes(manifest.read_bytes())
    if test_mode:
        (output / "test_manifest.csv").write_bytes(inference_manifest.read_bytes())
        with (output / "test_manifest_resolved.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
            writer.writeheader()
            writer.writerows(selected)
    checkpoint_hash = digest(checkpoint)
    if file_signature(checkpoint) != checkpoint_signature:
        raise ValueError("Checkpoint changed during loading; evaluate a completed run")
    report = {"state": "running", "run_dir": str(run), "output": str(output),
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": state["epoch"],
        "manifest_sha256": digest(manifest), "architecture": state["architecture"],
        "train_patient_ids": sorted({r["patient_id"] for r in rows if r["split"] == "train"}),
        "validation_patient_ids": sorted({r["patient_id"] for r in rows if r["split"] == "val"}),
        "evaluation_role": "Held-out test for frozen checkpoint" if test_mode else "Checkpoint-selection validation",
        "protocol": {"window_hu": [-1000, 1000], "psnr_range_hu": 2000,
            "regions": ["all voxels", "reference HU > -950; fixed intensity mask, not organ segmentation"],
            "resampling": False, "aggregation": "Mean cases within patient, then equal-weight mean across patients",
            "inference_patch_zyx": list(args.patch), "inference_overlap": 0.5,
            "preview": "Native array planes with physical aspect ratio; no radiological reorientation",
            "provenance": "Files hashed at evaluation time; legacy inference reports were not hash-bound at creation"},
        "cases": [], "failures": [], "warnings": []}
    if test_mode:
        report.update(test_patient_ids=sorted({row["patient_id"] for row in selected}),
                      test_manifest_sha256=inference_manifest_hash)
    if prior:
        for key in ("checkpoint_sha256", "manifest_sha256", "protocol", "test_manifest_sha256"):
            if prior.get(key) != report.get(key):
                raise ValueError(f"Cannot resume evaluation with different {key}")
        report["cases"] = prior["cases"]
        for case in report["cases"]:
            if any(digest(Path(item["path"])) != item["sha256"] for item in case["files"].values()):
                raise ValueError("Previously evaluated files changed")
    log = run / "model/metrics.jsonl"
    records = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    scores = [row for row in records if row.get("epoch_complete") and row.get("val_patch_psnr_db") is not None]
    if scores:
        best = max(scores, key=lambda row: row["val_patch_psnr_db"])
        report["checkpoint_selection"] = {"logged_best_epoch": best["epoch"], "logged_best_patch_psnr_db": best["val_patch_psnr_db"],
            "checkpoint_best_patch_psnr_db": state.get("best_val_psnr"),
            "matches_log": best["epoch"] == state["epoch"] and math.isclose(best["val_patch_psnr_db"], state.get("best_val_psnr", -math.inf), abs_tol=1e-6)}
        if not report["checkpoint_selection"]["matches_log"]:
            report["warnings"].append("Saved best checkpoint disagrees with the peak validation PSNR in metrics.jsonl; evaluated the saved file without changing it")
    print(f'Full-volume {"test" if test_mode else "validation"}: {len(selected)} pairs; checkpoint epoch: {state["epoch"]}', flush=True)
    for warning in report["warnings"]:
        print(f"WARNING: {warning}", flush=True)
    path = output / "evaluation_report.json"
    def save():
        temporary = path.with_suffix(".partial.json")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(path)
    save()
    completed = {(case["patient_id"], case["low_uid"]) for case in report["cases"]}
    for number, row in enumerate(selected, 1):
        if (row["patient_id"], row["low_uid"]) in completed:
            print(f'Reusing completed case: {row["patient_id"]}', flush=True)
            continue
        print(f'Evaluating {number}/{len(selected)}: {row["patient_id"]} {row["low_uid"]}', flush=True)
        try:
            case_dir = output / f"case_{number:03d}"
            case_dir.mkdir(exist_ok=args.resume_output)
            prediction = None if test_mode else cached_prediction(run, row, checkpoint, state["epoch"], manifest, args.patch)
            reused = prediction is not None
            if prediction is None:
                if not args.infer_missing:
                    raise ValueError("No matching cached prediction; rerun with --infer-missing")
                from run_ldct_overnight import idle_gpu
                gpu = idle_gpu(args.gpu, max_used_mib=args.gpu_max_used_mib) if args.device == "cuda" else ""
                if args.device == "cuda" and gpu is None:
                    raise RuntimeError("No idle permitted GPU for missing inference; existing jobs were left running")
                command = [sys.executable, "-I", "-u", str(Path(__file__).with_name("infer_ldct_denoising.py")),
                    "--manifest", str(output / "test_manifest_resolved.csv" if test_mode else manifest),
                    "--checkpoint", str(checkpoint), "--low-uid", row["low_uid"],
                    "--output", str(case_dir / "inference"), "--patch", *map(str, args.patch),
                    "--device", args.device]
                if test_mode:
                    command.append("--test-manifest")
                with (case_dir / "inference.log").open("w") as handle:
                    subprocess.run(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                                   stdout=handle, stderr=subprocess.STDOUT, check=True,
                                   timeout=900 if args.device == "cuda" else 7200)
                prediction = case_dir / "inference/denoised.nii.gz"
            print("Checking native geometry and computing volume metrics", flush=True)
            paths = {"input": Path(row["low_image"]), "denoised": prediction, "reference": Path(row["full_image"])}
            signatures = {name: file_signature(p) for name, p in paths.items()}
            images = [sitk.ReadImage(str(p)) for p in paths.values()]
            for image in images:
                check_geometry(images[2], image)
            arrays = [sitk.GetArrayViewFromImage(image) for image in images]
            metrics = volume_metrics(*arrays)
            for label, window in (("lung", (-1350, 150)), ("soft_tissue", (-160, 240))):
                preview(*arrays, images[0].GetSpacing(), case_dir / f"comparison_{label}.png", window)
            print("Hashing source, prediction and reference for the evaluation record", flush=True)
            files = {name: {"path": str(p), "sha256": digest(p), "size_bytes": signatures[name][2]} for name, p in paths.items()}
            if any(file_signature(p) != signatures[name] for name, p in paths.items()) or file_signature(checkpoint) != checkpoint_signature:
                raise ValueError("A source/prediction/checkpoint changed during evaluation; case excluded")
            case = {"patient_id": row["patient_id"], "low_uid": row["low_uid"], "split": row["split"],
                "prediction_reused": reused, "frame_uid_exception_reviewed": row.get("frame_uid_exception_reviewed"),
                "frame_uid_exception_auto_screened": row.get("frame_uid_exception_auto_screened"), "review_note": row.get("review_note"),
                "files": files,
                "size_xyz": list(images[0].GetSize()), "spacing_xyz_mm": list(images[0].GetSpacing()),
                "metrics": metrics, "preview_directory": str(case_dir)}
            report["cases"].append(case)
            m = metrics["all_voxels"]
            print(f'{row["patient_id"]}: MAE {m["input"]["mae_hu"]:.3f} -> {m["denoised"]["mae_hu"]:.3f} HU; PSNR {m["input"]["psnr_db"]} -> {m["denoised"]["psnr_db"]}', flush=True)
            del arrays, images
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            report["failures"].append({"patient_id": row["patient_id"], "low_uid": row["low_uid"], "error": str(error)})
            print(f'Case failed: {error}', flush=True)
        save()
    if digest(inference_manifest) != inference_manifest_hash:
        report["failures"].append({"error": "Inference manifest changed during evaluation"})
    report.update(state="partial" if report["failures"] else "complete_with_warnings" if report["warnings"] else "complete",
                  expected_cases=len(selected), completed_cases=len(report["cases"]),
                  patient_means=patient_means(report["cases"]))
    save()
    if not report["failures"]:
        for region, models in report["patient_means"].items():
            print(region, flush=True)
            for metric in ("psnr_db", "mae_hu", "rmse_hu"):
                before, after = (models[name][metric]["mean"] for name in ("input", "denoised"))
                if before is not None and after is not None:
                    print(f"  {metric}: {before:.3f} -> {after:.3f}", flush=True)
    print(f'Evaluation {report["state"]}; report: {path}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test-manifest", type=Path, help="Evaluate a frozen seven-patient test split")
    parser.add_argument("--expected-epoch", type=int, help="Require this epoch in the saved best checkpoint")
    parser.add_argument("--infer-missing", action="store_true", help="Infer missing cases using an idle permitted GPU")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume-output", action="store_true", help="Reuse verified completed cases in the output")
    parser.add_argument("--gpu-max-used-mib", type=int, default=2048,
                        help="Exclusive upper bound on used GPU memory before inference")
    parser.add_argument("--patch", type=int, nargs=3, default=(64, 128, 128), metavar=("Z", "Y", "X"),
                        help="Inference window size in voxels")
    args = parser.parse_args()
    if args.gpu_max_used_mib <= 0:
        parser.error("--gpu-max-used-mib must be positive")
    if min(args.patch) < 4:
        parser.error("Patch dimensions must be at least 4")
    if evaluate_run(args)["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
