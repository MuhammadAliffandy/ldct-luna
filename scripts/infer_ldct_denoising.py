"""Run the trained residual U-Net on a volume and compare with its full-dose reference."""

import argparse
from contextlib import nullcontext
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ldct_denoising import ARCHITECTURE_WIDTHS, ResidualUNet3D, build_model, read_pairs


def starts(length, patch, overlap):
    stride = max(1, int(patch * (1 - overlap)))
    return sorted(set([*range(0, length - patch + 1, stride), length - patch]))


def predict_volume(model, source_hu, patch, device, overlap=0.5):
    if source_hu.ndim != 3 or min(patch) < 4 or not 0 <= overlap < 1:
        raise ValueError("Expected a 3D volume, patch dimensions >=4 and overlap in [0,1)")
    normalized = np.clip(source_hu.astype(np.float32), -1000, 1000) / 1000
    padding = [(0, max(0, p - n)) for p, n in zip(patch, normalized.shape)]
    normalized = np.pad(normalized, padding, constant_values=-1)
    accumulation = np.zeros_like(normalized)
    total_weight = np.zeros_like(normalized)
    axes = [np.maximum(np.hanning(p), 0.01).astype(np.float32) for p in patch]
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    positions = list(itertools.product(*(starts(n, p, overlap) for n, p in zip(normalized.shape, patch))))
    model.eval()
    started = time.monotonic()
    with torch.inference_mode():
        for index, position in enumerate(positions, 1):
            region = tuple(slice(start, start + p) for start, p in zip(position, patch))
            tile = torch.from_numpy(normalized[region].copy())[None, None].to(device)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
            with amp:
                result = model(tile)
            result = result[0, 0].float().cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError("Model produced non-finite predictions")
            accumulation[region] += result * weight
            total_weight[region] += weight
            if index % 10 == 0 or index == len(positions):
                elapsed = time.monotonic() - started
                eta = elapsed / index * (len(positions) - index)
                print(f"Inference {index}/{len(positions)} ({100*index/len(positions):.1f}%) ETA {eta:.0f}s", flush=True)
    result = (accumulation / total_weight).clip(-1, 1) * 1000
    result = result[tuple(slice(0, n) for n in source_hu.shape)]
    outside = (source_hu < -1000) | (source_hu > 1000)
    result[outside] = source_hu[outside]
    return result


def comparison_metrics(source, prediction, reference):
    reference = np.clip(reference.astype(np.float32), -1000, 1000)
    metrics = {}
    for name, array in (("input", source), ("denoised", prediction)):
        error = np.clip(array.astype(np.float32), -1000, 1000) - reference
        mae = float(np.mean(np.abs(error), dtype=np.float64))
        mse = float(np.mean(error * error, dtype=np.float64))
        metrics[name] = {"mae_hu": mae, "psnr_db": 10 * math.log10(2000**2 / mse) if mse > 0 else None,
                         "exact_match_in_window": mse == 0}
    metrics["mae_reduction_hu"] = metrics["input"]["mae_hu"] - metrics["denoised"]["mae_hu"]
    return metrics


def comparison_preview(source, prediction, reference, target):
    indices = np.unique(np.linspace(0, source.shape[0] - 1, 5, dtype=int)[1:-1])
    canvas = Image.new("RGB", (4 * 320, len(indices) * 350), "black")
    draw = ImageDraw.Draw(canvas)
    for row, z in enumerate(indices):
        window = lambda a: np.rint(np.clip((a.astype(np.float32) + 1350) / 1500, 0, 1) * 255).astype(np.uint8)
        panels = [window(source[z]), window(prediction[z]), window(reference[z]),
                  np.rint(np.clip(np.abs(prediction[z] - reference[z])/200, 0, 1)*255).astype(np.uint8)]
        for column, (title, panel) in enumerate(zip(["LDCT input", "Denoised", "Full-dose reference", "Abs error 0-200 HU"], panels)):
            tile = Image.fromarray(panel).convert("RGB")
            tile.thumbnail((320, 320))
            canvas.paste(tile, (column*320, row*350+28))
            draw.text((column*320+3, row*350+4), f"Z={z} {title}", fill="white")
    canvas.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("~/raid/Clara/ldct_work"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, help="Optional frozen pair/split manifest for this run")
    parser.add_argument("--test-manifest", action="store_true", help="Read a test-only manifest for inference")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--low-uid", help="Select a pair when the manifest contains more than one")
    parser.add_argument("--patch", nargs=3, type=int, default=[64, 128, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    work = args.work_dir.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve() if args.manifest else work / "denoising_pairs.csv"
    rows, _ = read_pairs(manifest, smoke=True, test_only=args.test_manifest)
    selected = [r for r in rows if not args.low_uid or r["low_uid"] == args.low_uid]
    if len(selected) != 1:
        parser.error("Select exactly one pair with --low-uid")
    row = selected[0]
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else work / "runs/denoising_smoke/latest.pth"
    output = args.output.expanduser().resolve() if args.output else work / "results" / row["low_uid"]
    if min(args.patch) < 4 or not 0 <= args.overlap < 1:
        parser.error("Patch dimensions >=4 and overlap in [0,1) required")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("This DGX inference configuration requires CUDA with BF16 support")
    source, reference = sitk.ReadImage(row["low_image"]), sitk.ReadImage(row["full_image"])
    if source.GetDimension() != 3 or source.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D CT")
    if source.GetSize() != reference.GetSize() or any(not np.allclose(getattr(source, f)(), getattr(reference, f)(), rtol=0, atol=1e-4)
            for f in ("GetSpacing", "GetOrigin", "GetDirection")):
        raise ValueError("Image/reference geometry mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("architecture") not in ARCHITECTURE_WIDTHS or state.get("normalization") != "HU_clip_1000_div_1000":
        raise ValueError("Checkpoint architecture or normalization is incompatible")
    device = torch.device(args.device)
    model = build_model(state["architecture"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    array = sitk.GetArrayFromImage(source).astype(np.float32)
    target = sitk.GetArrayFromImage(reference).astype(np.float32)
    if not np.isfinite(array).all() or not np.isfinite(target).all():
        raise ValueError("Input/reference contains non-finite values")
    prediction = predict_volume(model, array, tuple(args.patch), device, args.overlap)
    output.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(prediction.astype(np.float32))
    image.CopyInformation(source)
    temp = output / "denoised.partial.nii.gz"
    sitk.WriteImage(image, str(temp), True)
    temp.replace(output / "denoised.nii.gz")
    comparison_preview(array, prediction, target, output / "comparison.png")
    report = {"patient_id": row["patient_id"], "low_uid": row["low_uid"], "checkpoint": str(checkpoint),
              "manifest": str(manifest), "manifest_split": row.get("split"),
              "checkpoint_epoch": state["epoch"], "smoke_checkpoint": state["smoke_test"],
              "checkpoint_epoch_complete": state.get("epoch_complete", True),
              "checkpoint_steps_completed": state.get("steps_completed_in_epoch"),
              "evaluation_role": "descriptive case comparison; no held-out performance claim",
              "metric_domain": "all voxels on the same native grid, HU clipped to [-1000,1000]; PSNR range=2000 HU",
              "outside_window_output": "source HU retained outside [-1000,1000]",
              "patch_zyx": args.patch, "overlap": args.overlap, "device": args.device,
              "frame_uid_exception_reviewed": row.get("frame_uid_exception_reviewed", ""),
              "frame_uid_exception_auto_screened": row.get("frame_uid_exception_auto_screened", ""),
              "review_note": row.get("review_note", ""),
              **comparison_metrics(array, prediction, target)}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
