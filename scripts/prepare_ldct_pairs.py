"""Match reconstructed low/full-dose volumes using metadata and physical grids."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk

METADATA_KEYS = ("patient_id", "study_uid", "frame_of_reference_uid", "kernel", "slice_thickness", "description")


def image_binding(path, row):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    image = sitk.ReadImage(str(path))
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(),
            "metadata": {k: row.get(k, "") for k in METADATA_KEYS},
            "geometry": {name: list(getattr(image, name)()) for name in
                         ("GetSize", "GetSpacing", "GetOrigin", "GetDirection")}}


def save_review_cache(work, cache):
    temporary = work / "frame_uid_reviews.partial.json"
    temporary.write_text(json.dumps(list(cache.values()), indent=2))
    temporary.replace(work / "frame_uid_reviews.json")


def archive_reviews(work, inventory):
    path = work / "frame_uid_reviews.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    cache = {(e["low_uid"], e["full_uid"]): e for e in entries}
    assessment_path = work / "pairing_assessment.json"
    if not assessment_path.exists():
        return cache
    by_uid = {r["series_uid"]: r for r in inventory}
    for old in json.loads(assessment_path.read_text()):
        if not old.get("frame_uid_exception_reviewed") or old.get("blocking_reasons") or not old.get("review_note", "").strip():
            continue
        key = old["low_uid"], old["full_uid"]
        if key in cache:
            continue
        bindings = []
        for role, uid in zip(("low", "full"), key):
            image = work / "images" / f"{uid}.nii.gz"
            # Old reports had no file hash. Only migrate unchanged files that
            # predate that report and still match its metadata and geometry.
            if uid not in by_uid or not image.exists() or image.stat().st_mtime_ns > assessment_path.stat().st_mtime_ns:
                break
            binding = image_binding(image, by_uid[uid])
            previous_geometry = {"GetSize": old["geometry"]["size_xyz"][role],
                **{k: old["geometry"][k][role] for k in ("GetSpacing", "GetOrigin", "GetDirection")}}
            if binding["metadata"] != old[f"metadata_{role}"] or binding["geometry"] != previous_geometry:
                break
            bindings.append(binding)
        if len(bindings) == 2:
            cache[key] = {"low_uid": key[0], "full_uid": key[1], "low": bindings[0], "full": bindings[1],
                          "review_note": old["review_note"], "scope": "original review note retained; not upgraded to full-volume validation"}
    save_review_cache(work, cache)
    return cache

def assess_pair(low, full, image_low, image_full, reviewed_frame_pair=False):
    issues = []
    if not low.get("patient_id") or low["patient_id"] != full.get("patient_id"):
        issues.append("different or missing patient ID")
    if not low.get("study_uid") or low["study_uid"] != full.get("study_uid"):
        issues.append("different or missing study UID; acquisition relationship needs review")
    frame_mismatch = False
    for key in ("frame_of_reference_uid", "kernel", "slice_thickness"):
        if not low.get(key) or not full.get(key):
            issues.append(f"missing {key}; metadata review required")
        elif str(low[key]).strip() != str(full[key]).strip():
            if key == "frame_of_reference_uid":
                frame_mismatch = True
            else:
                issues.append(f"different {key}")
    geometry = {}
    same_grid = True
    if image_low.GetSize() != image_full.GetSize():
        issues.append("different volume size")
        same_grid = False
    geometry["size_xyz"] = {"low": list(image_low.GetSize()), "full": list(image_full.GetSize())}
    for getter in ("GetSpacing", "GetOrigin", "GetDirection"):
        a, b = getattr(image_low, getter)(), getattr(image_full, getter)()
        geometry[getter] = {"low": list(a), "full": list(b), "max_abs_difference": float(np.max(np.abs(np.asarray(a) - b)))}
        if not np.allclose(a, b, rtol=0, atol=1e-4):
            issues.append(f"different {getter}; registration review required")
            same_grid = False
    if frame_mismatch and not reviewed_frame_pair:
        issues.insert(0, "different frame_of_reference_uid; pair-specific acquisition/alignment review required")
    return {"blocking_reasons": issues, "same_grid": same_grid, "geometry": geometry,
            "frame_uid_mismatch": frame_mismatch,
            "frame_uid_exception_reviewed": frame_mismatch and reviewed_frame_pair,
            "metadata_low": {k: low.get(k, "") for k in METADATA_KEYS},
            "metadata_full": {k: full.get(k, "") for k in METADATA_KEYS}}


def match_reason(low, full, image_low, image_full, reviewed_frame_pair=False):
    return "; ".join(assess_pair(low, full, image_low, image_full, reviewed_frame_pair)["blocking_reasons"])


def export_pair_qc(a, b, target):
    from PIL import Image, ImageDraw

    low, full = sitk.GetArrayFromImage(a), sitk.GetArrayFromImage(b)
    planes = [(f"axial Z={z}", low[z], full[z]) for z in np.unique(
        np.linspace(0, low.shape[0]-1, 5, dtype=int)[1:-1])]
    y, x = low.shape[1] // 2, low.shape[2] // 2
    planes.extend([(f"coronal Y={y}", low[:, y, :], full[:, y, :]),
                   (f"sagittal X={x}", low[:, :, x], full[:, :, x])])
    canvas = Image.new("RGB", (4 * 256, len(planes) * 290), "black")
    draw = ImageDraw.Draw(canvas)
    mae = []
    for row, (name, p, q) in enumerate(planes):
        p, q = p.astype(np.float32), q.astype(np.float32)
        mae.append(float(np.abs(p-q).mean()))
        window = lambda v: np.rint(np.clip((v + 1000) / 1500, 0, 1) * 255).astype(np.uint8)
        yy, xx = np.indices(p.shape)
        checker = (yy // 32 + xx // 32) % 2 == 0
        panels = [window(p), window(q), np.where(checker, window(p), window(q)),
                  np.rint(np.clip(np.abs(p-q)/200, 0, 1)*255).astype(np.uint8)]
        for column, (title, panel) in enumerate(zip(["Low", "Full", "Checkerboard", "Abs diff 0-200 HU"], panels)):
            tile = Image.fromarray(panel).convert("RGB")
            tile.thumbnail((256, 256))
            canvas.paste(tile, (column*256, row*290+30))
            draw.text((column*256+3, row*290+3), f"{name} {title}", fill="white")
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target)
    return {"qc_file": str(target), "qc_plane_mean_absolute_difference_hu": float(np.mean(mae)),
            "qc_note": "Sparse native-index planes; not proof of registration. Review full volumes and acquisition provenance."}


def prepare(work, reviewed_frame_pairs=(), review_note="", auto_screen_frame=False):
    reviewed_frame_pairs = set(tuple(pair) for pair in reviewed_frame_pairs)
    if reviewed_frame_pairs and not review_note.strip():
        raise ValueError("Supply --review-note documenting acquisition/alignment review for the exact pair")
    inventory = json.loads((work / "inventory.json").read_text())
    review_cache = archive_reviews(work, inventory)
    bindings = {}
    def binding(row):
        uid = row["series_uid"]
        if uid not in bindings:
            bindings[uid] = image_binding(work / "images" / f"{uid}.nii.gz", row)
        return bindings[uid]
    images = work / "images"
    lows = [r for r in inventory if r["eligible"] and r["dose_hint"] == "low"]
    fulls = [r for r in inventory if r["eligible"] and r["dose_hint"] == "full"]
    pairs, review, assessments = [], [], []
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
                key = low["series_uid"], full["series_uid"]
                explicit_review = key in reviewed_frame_pairs
                stored = review_cache.get(key)
                reused_review = bool(stored and stored["low"] == binding(low) and stored["full"] == binding(full))
                reviewed = explicit_review or reused_review
                note = review_note if explicit_review else stored["review_note"] if reused_review else ""
                assessment = assess_pair(low, full, a, b, reviewed)
                assessment.update(low_uid=low["series_uid"], full_uid=full["series_uid"],
                                  review_note=note, previous_review_reused=reused_review,
                                  previous_review_stale=bool(stored and not reused_review),
                                  frame_uid_exception_auto_screened=False)
                frame_only = assessment["blocking_reasons"] and all(
                    reason.startswith("different frame_of_reference_uid;") for reason in assessment["blocking_reasons"])
                if auto_screen_frame and frame_only and assessment["same_grid"]:
                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from ldct_alignment import screen_alignment
                    screen = screen_alignment(a, b)
                    assessment["automated_alignment_screen"] = screen
                    if screen["passed"]:
                        assessment["blocking_reasons"] = []
                        assessment["frame_uid_exception_auto_screened"] = True
                        note = "Automated exploratory alignment screen passed; not human-reviewed or full-volume registration proof."
                        assessment["review_note"] = note
                if assessment["same_grid"]:
                    target = work / "pair_qc" / f'{low["series_uid"]}__{full["series_uid"]}.png'
                    assessment.update(export_pair_qc(a, b, target))
                assessments.append(assessment)
                reason = "; ".join(assessment["blocking_reasons"])
            if reason:
                review.append({"low_uid": low["series_uid"], "full_uid": full["series_uid"], "reason": reason})
            else:
                matches.append((full, full_path, assessment["frame_uid_exception_reviewed"], note,
                                assessment["frame_uid_exception_auto_screened"]))
        if len(matches) != 1:
            review.append({"low_uid": low["series_uid"], "reason": f"expected one unambiguous matching target; found {len(matches)}"})
            continue
        full, full_path, frame_exception, note, automatic_frame = matches[0]
        if frame_exception:
            key = low["series_uid"], full["series_uid"]
            review_cache[key] = {"low_uid": key[0], "full_uid": key[1], "low": binding(low), "full": binding(full),
                                 "review_note": note, "scope": "original review note retained; not upgraded to full-volume validation"}
        split = "val" if int(hashlib.sha256(low["patient_id"].encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
        pairs.append({"patient_id": low["patient_id"], "low_uid": low["series_uid"], "full_uid": full["series_uid"],
                      "low_image": str(low_path), "full_image": str(full_path), "split": split,
                      "frame_uid_exception_reviewed": frame_exception,
                      "frame_uid_exception_auto_screened": automatic_frame,
                      "review_note": note if frame_exception or automatic_frame else ""})
    with (work / "denoising_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "low_uid", "full_uid", "low_image", "full_image", "split",
                                                   "frame_uid_exception_reviewed", "frame_uid_exception_auto_screened", "review_note"])
        writer.writeheader()
        writer.writerows(pairs)
    (work / "pairing_review.json").write_text(json.dumps(review, indent=2))
    (work / "pairing_assessment.json").write_text(json.dumps(assessments, indent=2))
    save_review_cache(work, review_cache)
    with (work / "pair_qc_index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "low_uid", "full_uid", "same_grid", "blocking_reasons", "qc_file"])
        writer.writeheader()
        for item in assessments:
            writer.writerow({"patient_id": item["metadata_low"]["patient_id"], "low_uid": item["low_uid"],
                "full_uid": item["full_uid"], "same_grid": item["same_grid"],
                "blocking_reasons": "; ".join(item["blocking_reasons"]), "qc_file": item.get("qc_file", "")})
    print("Pair diagnostics:")
    for item in assessments:
        print(json.dumps({key: item[key] for key in ("low_uid", "full_uid", "same_grid", "blocking_reasons")}, indent=2))
        if item.get("qc_file"):
            print(f'Pair preview: {item["qc_file"]}')
    summary = {"matched_pairs": len(pairs), "patients": len({r["patient_id"] for r in pairs}),
               "train_pairs": sum(r["split"] == "train" for r in pairs), "val_pairs": sum(r["split"] == "val" for r in pairs),
               "review_items": len(review), "manifest": str(work / "denoising_pairs.csv"),
               "available_low_dose_patients": sorted({r["patient_id"] for r in lows if r.get("patient_id")}),
               "matched_patient_ids": sorted({r["patient_id"] for r in pairs}),
               "reused_frame_reviews": sum(r.get("previous_review_reused", False) for r in assessments),
               "automatically_screened_pairs": sum(r["frame_uid_exception_auto_screened"] for r in pairs),
               "task": "paired 3D denoising, low-dose input / full-dose reference",
               "note": "Metadata/grid agreement is necessary; review image correspondence before interpreting training results."}
    (work / "denoising_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("~/raid/Clara/ldct_work"))
    parser.add_argument("--reviewed-frame-pair", nargs=2, action="append", default=[], metavar=("LOW_UID", "FULL_UID"),
                        help="Exact pair whose different frame UIDs have been reviewed; other checks remain mandatory")
    parser.add_argument("--review-note", default="")
    parser.add_argument("--archive-reviews-only", action="store_true", help="Bind existing reviewed decisions before inventory/conversion is repeated")
    parser.add_argument("--auto-screen-frame-mismatch", action="store_true", help="Exploratory automated image alignment screening; does not claim human review")
    args = parser.parse_args()
    if args.archive_reviews_only:
        work = args.work_dir.expanduser().resolve()
        cache = archive_reviews(work, json.loads((work / "inventory.json").read_text()))
        print(f"Stored {len(cache)} pair-specific review records; notes and original review scope retained")
        raise SystemExit(0)
    if not prepare(args.work_dir.expanduser().resolve(), args.reviewed_frame_pair, args.review_note, args.auto_screen_frame_mismatch):
        raise SystemExit("No verified candidate pair. Read pairing_review.json; do not start paired training.")
